"""Aether Smoke — Apple Metal GPU Fluid Engine Bridge & Uniform-Voxel Sparse OpenVDB Writer."""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import openvdb
except ImportError:
    openvdb = None


class SimParams(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int32), ("ny", ctypes.c_int32), ("nz", ctypes.c_int32),
        ("dt", ctypes.c_float), ("voxel_size", ctypes.c_float), ("time", ctypes.c_float),
        ("buoyancy", ctypes.c_float), ("smoke_weight", ctypes.c_float),
        ("vorticity", ctypes.c_float), ("curl_strength", ctypes.c_float),
        ("curl_scale", ctypes.c_float), ("curl_speed", ctypes.c_float),
        # Multi-Scale Fluid Micro-Solvers
        ("disturbance", ctypes.c_float), ("disturb_scale", ctypes.c_float),
        ("shredding", ctypes.c_float), ("wisp_sharpen", ctypes.c_float),
        ("turb_cool_boost", ctypes.c_float),
        ("density_dissolve", ctypes.c_float), ("temp_cooling", ctypes.c_float),
        ("fuel_burn_rate", ctypes.c_float), ("flame_decay", ctypes.c_float),
        ("heat_release", ctypes.c_float), ("soot_yield", ctypes.c_float),
        ("expansion", ctypes.c_float), ("vel_damping", ctypes.c_float),
        ("wind_x", ctypes.c_float), ("wind_y", ctypes.c_float), ("wind_z", ctypes.c_float),
        ("wind_gust", ctypes.c_float),
        ("closed_floor", ctypes.c_int32), ("closed_walls", ctypes.c_int32),
        ("sor_omega", ctypes.c_float), ("rb_parity", ctypes.c_int32),
        ("tx_cnt", ctypes.c_int32), ("ty_cnt", ctypes.c_int32), ("tz_cnt", ctypes.c_int32),
    ]


class EmitterData(ctypes.Structure):
    _fields_ = [
        ("cx", ctypes.c_float), ("cy", ctypes.c_float), ("cz", ctypes.c_float),
        ("rx", ctypes.c_float), ("ry", ctypes.c_float), ("rz", ctypes.c_float),
        ("vx", ctypes.c_float), ("vy", ctypes.c_float), ("vz", ctypes.c_float),
        ("radial_vel", ctypes.c_float),
        ("density", ctypes.c_float), ("temperature", ctypes.c_float), ("fuel", ctypes.c_float),
        ("noise_amp", ctypes.c_float), ("noise_scale", ctypes.c_float), ("shape", ctypes.c_int32),
    ]


class ColliderInfo(ctypes.Structure):
    _fields_ = [
        ("tri_start", ctypes.c_int32),
        ("tri_count", ctypes.c_int32),
        ("is_closed", ctypes.c_int32),
        ("thickness", ctypes.c_float),
        ("vel_scale", ctypes.c_float),
        ("pad0", ctypes.c_float),
        ("pad1", ctypes.c_float),
        ("pad2", ctypes.c_float),
        ("aabb_min", ctypes.c_float * 4),
        ("aabb_max", ctypes.c_float * 4),
        ("cur_to_prev", ctypes.c_float * 16),
    ]


class TriData(ctypes.Structure):
    _fields_ = [
        ("v0", ctypes.c_float * 4),
        ("v1", ctypes.c_float * 4),
        ("v2", ctypes.c_float * 4),
    ]


_LIB = None
_SHADER_PATH = None


def _load_metal_lib():
    global _LIB, _SHADER_PATH
    if _LIB is not None:
        return _LIB, _SHADER_PATH
    bin_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    dylib = os.path.join(bin_dir, "libaether_metal.dylib")
    if not os.path.isfile(dylib):
        raise RuntimeError(f"Aether Metal library not found: {dylib}")
    metallib = os.path.join(bin_dir, "aether_smoke.metallib")
    metal_src = os.path.join(bin_dir, "aether_smoke.metal")
    _SHADER_PATH = metallib if os.path.isfile(metallib) else metal_src

    lib = ctypes.CDLL(dylib)
    lib.aether_device_name.restype = ctypes.c_char_p
    lib.aether_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p]
    lib.aether_create.restype = ctypes.c_void_p
    lib.aether_reset.argtypes = [ctypes.c_void_p]
    lib.aether_set_solid.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.aether_set_source_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.aether_voxelize_colliders.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ColliderInfo), ctypes.c_int32,
        ctypes.POINTER(TriData), ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.aether_step.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(SimParams), ctypes.POINTER(EmitterData),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    for fn in (
        "aether_get_density_ptr", "aether_get_flame_ptr", "aether_get_temp_ptr",
        "aether_get_vx_ptr", "aether_get_vy_ptr", "aether_get_vz_ptr",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p]
        f.restype = ctypes.POINTER(ctypes.c_float)
    lib.aether_destroy.argtypes = [ctypes.c_void_p]
    _LIB = lib
    return _LIB, _SHADER_PATH


def get_gpu_device_name() -> str:
    try:
        lib, _ = _load_metal_lib()
        return lib.aether_device_name().decode("utf-8", errors="ignore")
    except Exception:
        return "Metal Unavailable"


def _write_vdb_frame(path: str, d_xyz: np.ndarray, fl_xyz: np.ndarray | None,
                     voxel_size: float, origin: tuple[float, float, float]) -> int:
    """Write a Cycles + EEVEE optimized uniform-voxel FOG_VOLUME OpenVDB frame.

    Guarantees:
      - Uniform isotropic cubic voxels (required for fast NanoVDB / EEVEE 3D texture loading)
      - Explicit FOG_VOLUME gridClass and 0.0 background
      - Strict NaN/Inf sanitization and [0, 10] non-negative clamping
      - Only exports needed grids ('density', plus 'flame' when fire/emission is active)
    """
    if openvdb is None:
        raise RuntimeError("Blender openvdb module is not available")

    xform = openvdb.createLinearTransform(voxelSize=float(voxel_size))
    xform.postTranslate(tuple(float(v) for v in origin))

    # Sanitize & clamp strictly to finite non-negative values (prevents any GPU raymarch hang!)
    d_clean = np.nan_to_num(d_xyz, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(d_clean, 0.0, 10.0, out=d_clean)

    grids = []
    gd = openvdb.FloatGrid(0.0)
    gd.name = "density"
    gd.gridClass = openvdb.GridClass.FOG_VOLUME
    gd.transform = xform
    gd.copyFromArray(d_clean, tolerance=0.008)
    grids.append(gd)

    if fl_xyz is not None:
        fl_clean = np.nan_to_num(fl_xyz, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(fl_clean, 0.0, 10.0, out=fl_clean)
        if float(fl_clean.max()) > 0.02:
            gf = openvdb.FloatGrid(0.0)
            gf.name = "flame"
            gf.gridClass = openvdb.GridClass.FOG_VOLUME
            gf.transform = xform
            gf.copyFromArray(fl_clean, tolerance=0.015)
            grids.append(gf)

    openvdb.write(path, grids=grids)
    return os.path.getsize(path)


def splat_source_mask(points: np.ndarray, nx: int, ny: int, nz: int) -> np.ndarray:
    """Max-splat (N, 4) [u, v, w, weight] grid-normalized points into a (nz, ny, nx) 0..1 emission mask.

    Each point stamps a 3x3x3 tent (1.0 at its voxel, 0.5 at neighbours), so the mask stays close to the
    local field value regardless of how densely the surface was sampled."""
    mask = np.zeros((nz, ny, nx), dtype=np.float32)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    pts = pts[pts[:, 3] > 1e-4]
    if len(pts) == 0:
        return mask
    ix = np.floor(pts[:, 0] * nx).astype(np.int64)
    iy = np.floor(pts[:, 1] * ny).astype(np.int64)
    iz = np.floor(pts[:, 2] * nz).astype(np.int64)
    w = np.clip(pts[:, 3], 0.0, 1.0)
    flat = mask.reshape(-1)
    for oz in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                x, y, z = ix + ox, iy + oy, iz + oz
                ok = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
                if not ok.any():
                    continue
                k = 1.0 if (ox, oy, oz) == (0, 0, 0) else 0.5
                np.maximum.at(flat, (z[ok] * ny + y[ok]) * nx + x[ok], w[ok] * k)
    return mask


class AetherMetalSession:
    """Interactive Metal GPU fluid simulation session with zero-copy unified memory & async VDB export."""

    def __init__(self, nx: int, ny: int, nz: int, voxel_size: float,
                 origin: tuple[float, float, float]):
        self.lib, shader_path = _load_metal_lib()
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.voxel_size = float(voxel_size)
        self.origin = tuple(float(v) for v in origin)
        self.handle = self.lib.aether_create(self.nx, self.ny, self.nz, shader_path.encode("utf-8"))
        if not self.handle:
            raise RuntimeError("Failed to initialize Apple Metal GPU fluid solver")
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.futures = []

    def set_solid_mask(self, mask_zyx: np.ndarray):
        arr = np.ascontiguousarray(mask_zyx, dtype=np.uint8)
        self.lib.aether_set_solid(self.handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def set_source_mask(self, mask_zyx: np.ndarray | None):
        if mask_zyx is None:
            self.lib.aether_set_source_mask(self.handle, ctypes.POINTER(ctypes.c_float)())
            return
        arr = np.ascontiguousarray(mask_zyx, dtype=np.float32)
        self.lib.aether_set_source_mask(self.handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def voxelize_colliders(
        self,
        collider_entries: list[dict],
        dt_frame: float,
        vel_scale: float = 1.5,
    ):
        """Voxelize arbitrary static/moving/rotating meshes + exact rigid-body velocities on Metal GPU.

        Each entry in collider_entries has:
          - local_tris: np.ndarray of shape (N, 3, 3) float32 (local-space triangle vertices)
          - is_closed: bool (True for solid closed volumes, False for open thin surfaces like planes)
          - mat_curr: np.ndarray (4, 4) float32 (domain-local transform at current frame)
          - mat_prev: np.ndarray (4, 4) float32 (domain-local transform at previous frame)
        """
        if not collider_entries:
            self.lib.aether_voxelize_colliders(
                self.handle,
                ctypes.POINTER(ColliderInfo)(), 0,
                ctypes.POINTER(TriData)(), 0,
                float(self.origin[0]), float(self.origin[1]), float(self.origin[2]),
                float(self.voxel_size), float(dt_frame),
            )
            return

        thickness = float(self.voxel_size) * 0.90
        infos = []
        tri_chunks = []
        tri_cursor = 0

        for entry in collider_entries:
            ltris = entry["local_tris"]
            if ltris is None or len(ltris) == 0:
                continue
            m_curr = np.asarray(entry["mat_curr"], dtype=np.float32)
            m_prev = np.asarray(entry["mat_prev"], dtype=np.float32)

            # Transform triangles into domain-local meters (vectorized!)
            rot = m_curr[:3, :3]
            trans = m_curr[:3, 3]
            wtris = np.einsum("ijk,lk->ijl", ltris, rot) + trans  # (N, 3, 3)

            # Pad AABB by thickness + half voxel
            pad = thickness + 0.5 * self.voxel_size
            pts_flat = wtris.reshape(-1, 3)
            bmin = pts_flat.min(axis=0) - pad
            bmax = pts_flat.max(axis=0) + pad

            # Exact point velocity mapping: T = M_prev @ inv(M_curr)
            try:
                m_inv = np.linalg.inv(m_curr.astype(np.float64))
                c2p = (m_prev.astype(np.float64) @ m_inv).astype(np.float32)
            except np.linalg.LinAlgError:
                c2p = np.eye(4, dtype=np.float32)

            # Pack TriData (N, 3, 4) float32 with w=0
            n_tri = int(wtris.shape[0])
            chunk = np.zeros((n_tri, 3, 4), dtype=np.float32)
            chunk[:, :, :3] = wtris
            tri_chunks.append(chunk)

            # Column-major 4x4 for Metal float4x4
            c2p_colmaj = np.ascontiguousarray(c2p.T.reshape(16), dtype=np.float32)

            ci = ColliderInfo()
            ci.tri_start = tri_cursor
            ci.tri_count = n_tri
            ci.is_closed = 1 if entry.get("is_closed", True) else 0
            ci.thickness = thickness
            ci.vel_scale = float(entry.get("vel_scale", vel_scale))
            for k in range(3):
                ci.aabb_min[k] = float(bmin[k])
                ci.aabb_max[k] = float(bmax[k])
            ci.aabb_min[3] = 0.0
            ci.aabb_max[3] = 0.0
            for k in range(16):
                ci.cur_to_prev[k] = float(c2p_colmaj[k])
            infos.append(ci)
            tri_cursor += n_tri

        if not infos or tri_cursor == 0:
            self.lib.aether_voxelize_colliders(
                self.handle,
                ctypes.POINTER(ColliderInfo)(), 0,
                ctypes.POINTER(TriData)(), 0,
                float(self.origin[0]), float(self.origin[1]), float(self.origin[2]),
                float(self.voxel_size), float(dt_frame),
            )
            return

        col_arr = (ColliderInfo * len(infos))(*infos)
        all_tris = np.ascontiguousarray(np.concatenate(tri_chunks, axis=0), dtype=np.float32)
        self.lib.aether_voxelize_colliders(
            self.handle,
            col_arr, len(infos),
            all_tris.ctypes.data_as(ctypes.POINTER(TriData)), tri_cursor,
            float(self.origin[0]), float(self.origin[1]), float(self.origin[2]),
            float(self.voxel_size), float(dt_frame),
        )

    def reset(self):
        self.lib.aether_reset(self.handle)

    def write_vdb_sync(self, filepath: str, export_fire: bool = True) -> int:
        """Immediately write a single uniform-voxel FOG_VOLUME OpenVDB frame (used by Live Interactive mode)."""
        shape_zyx = (self.nz, self.ny, self.nx)
        d_ptr = self.lib.aether_get_density_ptr(self.handle)
        d_zyx = np.ctypeslib.as_array(d_ptr, shape=shape_zyx)
        d_xyz = np.ascontiguousarray(d_zyx.transpose(2, 1, 0), dtype=np.float32)

        fl_xyz = None
        if export_fire:
            fl_ptr = self.lib.aether_get_flame_ptr(self.handle)
            fl_zyx = np.ctypeslib.as_array(fl_ptr, shape=shape_zyx)
            fl_xyz = np.ascontiguousarray(fl_zyx.transpose(2, 1, 0), dtype=np.float32)

        return _write_vdb_frame(filepath, d_xyz, fl_xyz, self.voxel_size, self.origin)

    def step(self, params: SimParams, emitters: list[EmitterData],
             pressure_iters: int = 18, substeps: int = 1):
        n_em = len(emitters)
        if n_em > 0:
            em_arr = (EmitterData * n_em)(*emitters)
            em_ptr = ctypes.cast(em_arr, ctypes.POINTER(EmitterData))
        else:
            em_ptr = ctypes.POINTER(EmitterData)()
        self.lib.aether_step(
            self.handle, ctypes.byref(params), em_ptr,
            int(n_em), int(pressure_iters), int(substeps),
        )

    def queue_vdb_export(self, filepath: str, export_fire: bool = True):
        """Snapshot unified-memory fields and write sparse OpenVDB on a background worker thread."""
        shape_zyx = (self.nz, self.ny, self.nx)
        d_ptr = self.lib.aether_get_density_ptr(self.handle)
        d_zyx = np.ctypeslib.as_array(d_ptr, shape=shape_zyx)
        d_xyz = np.ascontiguousarray(d_zyx.transpose(2, 1, 0), dtype=np.float32)

        fl_xyz = None
        if export_fire:
            fl_ptr = self.lib.aether_get_flame_ptr(self.handle)
            fl_zyx = np.ctypeslib.as_array(fl_ptr, shape=shape_zyx)
            fl_xyz = np.ascontiguousarray(fl_zyx.transpose(2, 1, 0), dtype=np.float32)

        fut = self.pool.submit(_write_vdb_frame, filepath, d_xyz, fl_xyz, self.voxel_size, self.origin)
        self.futures.append(fut)

    def wait_exports(self) -> int:
        total_bytes = 0
        for f in self.futures:
            total_bytes += int(f.result())
        self.futures.clear()
        return total_bytes

    def close(self):
        try:
            self.wait_exports()
        finally:
            self.pool.shutdown(wait=True)
            if self.handle:
                self.lib.aether_destroy(self.handle)
                self.handle = None


def extract_collider_mesh_data(obj, depsgraph, max_tris: int = 4096) -> tuple[np.ndarray, bool]:
    """Extract local-space triangulated mesh (N, 3, 3) float32 + is_closed flag from a Blender mesh.

    Runs inside Blender without loading Metal. Handles closed solids (cubes, spheres, characters)
    AND thin open surfaces (planes, walls, grids).
    """
    import bmesh

    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    try:
        mesh.calc_loop_triangles()
        n_verts = len(mesh.vertices)
        n_tris = len(mesh.loop_triangles)
        if n_verts == 0 or n_tris == 0:
            return np.zeros((0, 3, 3), dtype=np.float32), False

        # Quick watertight check via bmesh edge face-count
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        open_edges = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        is_closed = (len(bm.faces) >= 4 and open_edges == 0)
        bm.free()

        coords = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        verts = coords.reshape(n_verts, 3)

        tri_idx = np.empty(n_tris * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri_idx)
        tri_idx = tri_idx.reshape(n_tris, 3)

        # If mesh is very dense (e.g. sculpted high-poly), stride-sample cleanly to keep GPU <2ms
        if n_tris > max_tris:
            step = max(1, n_tris // max_tris)
            tri_idx = tri_idx[::step][:max_tris]
            # Stride-sampled dense mesh: fall back to shell-only if parity could break
            is_closed = False

        local_tris = np.ascontiguousarray(verts[tri_idx], dtype=np.float32)
        return local_tris, is_closed
    finally:
        ev.to_mesh_clear()


def voxelize_collider_objects(collider_objs, domain_obj, nx: int, ny: int, nz: int,
                              domain_size: tuple[float, float, float]) -> np.ndarray:
    """Fast voxelization of Blender mesh obstacles into a uint8 (nz, ny, nx) solid mask."""
    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    if not collider_objs:
        return mask

    import bpy
    from mathutils import Vector

    deps = bpy.context.evaluated_depsgraph_get()
    dom_mw = domain_obj.matrix_world
    dom_inv = dom_mw.inverted()
    dx, dy, dz = domain_size

    for obj in collider_objs:
        if obj is None or obj.type != "MESH" or obj.data is None:
            continue
        ev = obj.evaluated_get(deps)
        mw = obj.matrix_world
        corners_local = [dom_inv @ (mw @ Vector(c)) for c in obj.bound_box]
        c_arr = np.array([[c.x, c.y, c.z] for c in corners_local], dtype=np.float64)
        cmin, cmax = c_arr.min(axis=0), c_arr.max(axis=0)

        ix0 = max(0, int(np.floor((cmin[0] + 0.5 * dx) / dx * nx)))
        ix1 = min(nx, int(np.ceil((cmax[0] + 0.5 * dx) / dx * nx)) + 1)
        iy0 = max(0, int(np.floor((cmin[1] + 0.5 * dy) / dy * ny)))
        iy1 = min(ny, int(np.ceil((cmax[1] + 0.5 * dy) / dy * ny)) + 1)
        iz0 = max(0, int(np.floor(cmin[2] / dz * nz)))
        iz1 = min(nz, int(np.ceil(cmax[2] / dz * nz)) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue

        obj_inv = mw.inverted()
        for iz in range(iz0, iz1):
            pz = (iz + 0.5) / nz * dz
            for iy in range(iy0, iy1):
                py = (iy + 0.5) / ny * dy - 0.5 * dy
                for ix in range(ix0, ix1):
                    px = (ix + 0.5) / nx * dx - 0.5 * dx
                    p_obj = obj_inv @ (dom_mw @ Vector((px, py, pz)))
                    ok, loc, norm, _ = ev.closest_point_on_mesh(p_obj)
                    if ok and (p_obj - loc).dot(norm) <= 0.0:
                        mask[iz, iy, ix] = 1
    return mask
