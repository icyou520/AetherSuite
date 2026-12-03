"""OpenVDB volume primitives for Aether Procedural: SDF & Fog grids, polygonization, smooth/reshape/combine, sampling."""

import numpy as np

from .geo import Geo, triangles

try:
    import openvdb as _vdb
except ImportError:
    _vdb = None


def available():
    return _vdb is not None


class Volume:
    """Named OpenVDB FloatGrid wrapper (SDF level-set or Fog density volume)."""
    __slots__ = ("grid", "name", "kind", "voxel_size")

    def __init__(self, grid, name="surface", kind="SDF", voxel_size=0.05):
        self.grid = grid
        self.name = name
        self.kind = kind  # "SDF" | "FOG"
        self.voxel_size = float(voxel_size)

    def copy(self):
        return Volume(self.grid.deepCopy(), self.name, self.kind, self.voxel_size)

    @property
    def active_voxels(self):
        return int(self.grid.activeVoxelCount())

    def bbox_index(self):
        if self.active_voxels == 0:
            return (0, 0, 0), (-1, -1, -1)
        return self.grid.evalActiveVoxelBoundingBox()

    def bbox_world(self):
        lo, hi = self.bbox_index()
        if hi[0] < lo[0]:
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        vs = self.voxel_size
        return np.array(lo, np.float32) * vs, np.array(hi, np.float32) * vs

    def to_dense(self, pad=0):
        """(arr[nx,ny,nz] float32, origin_ijk tuple) covering active voxels (+ optional pad)."""
        lo, hi = self.bbox_index()
        if hi[0] < lo[0]:
            return np.zeros((0, 0, 0), np.float32), (0, 0, 0)
        lo = tuple(int(a) - pad for a in lo)
        hi = tuple(int(b) + pad for b in hi)
        dim = tuple(b - a + 1 for a, b in zip(lo, hi))
        arr = np.full(dim, float(self.grid.background), np.float32)
        self.grid.copyToArray(arr, ijk=lo)
        return arr, lo

    @classmethod
    def from_dense(cls, arr, ijk, voxel_size, background, name="surface", kind="SDF", tol=1e-4):
        g = _vdb.FloatGrid(float(background))
        g.transform = _vdb.createLinearTransform(float(voxel_size))
        g.name = name
        g.gridClass = _vdb.GridClass.LEVEL_SET if kind == "SDF" else _vdb.GridClass.FOG_VOLUME
        g.copyFromArray(np.ascontiguousarray(arr, np.float32), ijk=tuple(int(x) for x in ijk), tolerance=tol)
        if kind == "SDF":
            try:
                g.signedFloodFill()
            except Exception:
                pass
        return cls(g, name, kind, voxel_size)

    def to_polygons(self, isovalue=0.0, adaptivity=0.0):
        """Polygonize an SDF or fog volume into a Geo."""
        if self.active_voxels == 0:
            return Geo()
        iso = float(isovalue)
        if self.kind == "FOG" and iso == 0.0:
            iso = 0.5
        pts, tris, quads = self.grid.convertToPolygons(iso, float(adaptivity))
        if not len(pts):
            return Geo()
        prims = []
        if len(tris):
            prims.extend(tris.tolist())
        if len(quads):
            prims.extend(quads.tolist())
        return Geo(np.asarray(pts, np.float32), prims, closed=True)

    def preview_geo(self):
        """Fast viewport display preview when a node outputs a bare VDB."""
        if self.kind == "SDF":
            return self.to_polygons(0.0, 0.05)
        # Fog volume: show iso-surface at 0.25 if any, else active points
        g = self.to_polygons(0.25, 0.1)
        return g if g.npoints else points_from_volume(self, spacing=self.voxel_size * 2.0)


def from_polygons(geo, voxel_size=0.05, half_width=3.0, kind="SDF", name="surface"):
    """Convert polygon Geo into an OpenVDB SDF or Fog Volume."""
    if _vdb is None:
        raise RuntimeError("openvdb is not available in this Blender build")
    vs = max(float(voxel_size), 1e-4)
    tris, _tv, _tp = triangles(geo)
    if not len(tris):
        return Volume(_vdb.FloatGrid(vs * half_width if kind == "SDF" else 0.0), name, kind, vs)
    xform = _vdb.createLinearTransform(vs)
    grid = _vdb.FloatGrid.createLevelSetFromPolygons(
        np.ascontiguousarray(geo.P, np.float32),
        triangles=np.ascontiguousarray(tris, np.int32),
        transform=xform,
        halfWidth=max(float(half_width), 1.5),
    )
    grid.name = name
    if kind == "FOG":
        vol = Volume(grid, name, "SDF", vs)
        arr, lo = vol.to_dense()
        bw = max(float(grid.background), vs)
        fog = np.clip(0.5 - arr / (2.0 * bw), 0.0, 1.0)
        fog[arr <= -bw] = 1.0
        fog[arr >= bw] = 0.0
        return Volume.from_dense(fog, lo, vs, 0.0, name=name, kind="FOG", tol=1e-4)
    return Volume(grid, name, "SDF", vs)


def smooth(vol, iterations=2, strength=0.5):
    """Iterative 3D 6-neighbor mean/Gaussian smoothing on a Volume."""
    arr, lo = vol.to_dense(pad=1)
    if not arr.size:
        return vol.copy()
    bg = float(vol.grid.background)
    w = float(np.clip(strength, 0.0, 1.0))
    for _ in range(max(int(iterations), 0)):
        nb = (arr[:-2, 1:-1, 1:-1] + arr[2:, 1:-1, 1:-1] +
              arr[1:-1, :-2, 1:-1] + arr[1:-1, 2:, 1:-1] +
              arr[1:-1, 1:-1, :-2] + arr[1:-1, 1:-1, 2:]) * (1.0 / 6.0)
        arr[1:-1, 1:-1, 1:-1] = arr[1:-1, 1:-1, 1:-1] * (1.0 - w) + nb * w
    return Volume.from_dense(arr, lo, vol.voxel_size, bg, name=vol.name, kind=vol.kind)


def _widen_band(vol, width):
    """Rebuild an SDF so its narrow band reaches at least `width` world units on both sides."""
    if float(vol.grid.background) >= width or vol.active_voxels == 0:
        return vol
    pts, tris, quads = vol.grid.convertToPolygons(0.0, 0.0)
    if not len(pts):
        return vol
    kw = {"transform": vol.grid.transform, "halfWidth": width / vol.voxel_size + 1.5}
    if len(tris):
        kw["triangles"] = np.ascontiguousarray(tris, np.int32)
    if len(quads):
        kw["quads"] = np.ascontiguousarray(quads, np.int32)
    grid = _vdb.FloatGrid.createLevelSetFromPolygons(np.ascontiguousarray(pts, np.float32), **kw)
    grid.name = vol.name
    return Volume(grid, vol.name, "SDF", vol.voxel_size)


def reshape(vol, mode="DILATE", offset=0.1):
    """Dilate, erode, close, or open an SDF volume by world offset."""
    if vol.kind != "SDF":
        return vol.copy()
    off = float(offset)
    if abs(off) < 1e-7:
        return vol.copy()
    if mode in ("DILATE", "ERODE"):
        vol = _widen_band(vol, abs(off) + 2.0 * vol.voxel_size)
    pad = max(2, int(np.ceil(abs(off) / vol.voxel_size)) + 2)
    arr, lo = vol.to_dense(pad=pad)
    if not arr.size:
        return vol.copy()
    bg = float(vol.grid.background)
    if mode == "DILATE":
        arr = np.clip(arr - abs(off), -bg, bg)
    elif mode == "ERODE":
        arr = np.clip(arr + abs(off), -bg, bg)
    elif mode == "CLOSE":
        v1 = reshape(vol, "DILATE", abs(off))
        return reshape(v1, "ERODE", abs(off))
    elif mode == "OPEN":
        v1 = reshape(vol, "ERODE", abs(off))
        return reshape(v1, "DILATE", abs(off))
    return Volume.from_dense(arr, lo, vol.voxel_size, bg, name=vol.name, kind="SDF")


def combine(va, vb, op="UNION", blend=0.1):
    """Combine two VDB volumes (SDF Union/Intersect/Difference/Smooth Union, or Add/Multiply)."""
    vs = va.voxel_size
    bg = float(va.grid.background)
    la, ha = va.bbox_index()
    lb, hb = vb.bbox_index()
    if ha[0] < la[0]:
        return vb.copy()
    if hb[0] < lb[0]:
        return va.copy()
    # Map vb bbox into va's voxel index space if voxel sizes differ
    if abs(vb.voxel_size - vs) > 1e-6:
        wlb, whb = vb.bbox_world()
        lb = tuple(int(np.floor(x / vs)) - 2 for x in wlb)
        hb = tuple(int(np.ceil(x / vs)) + 2 for x in whb)
    lo = tuple(min(a, b) - 1 for a, b in zip(la, lb))
    hi = tuple(max(a, b) + 1 for a, b in zip(ha, hb))
    dim = tuple(b - a + 1 for a, b in zip(lo, hi))
    A = np.full(dim, bg, np.float32)
    va.grid.copyToArray(A, ijk=lo)
    B = np.full(dim, float(vb.grid.background), np.float32)
    if abs(vb.voxel_size - vs) <= 1e-6:
        vb.grid.copyToArray(B, ijk=lo)
    else:
        # Sample vb at va voxel world coords
        acc = vb.grid.getConstAccessor()
        ratio = vs / vb.voxel_size
        xs = np.round((np.arange(lo[0], hi[0] + 1)) * ratio).astype(np.int32)
        ys = np.round((np.arange(lo[1], hi[1] + 1)) * ratio).astype(np.int32)
        zs = np.round((np.arange(lo[2], hi[2] + 1)) * ratio).astype(np.int32)
        for ix, gx in enumerate(xs):
            for iy, gy in enumerate(ys):
                for iz, gz in enumerate(zs):
                    B[ix, iy, iz] = acc.getValue((int(gx), int(gy), int(gz)))
    if op == "UNION":
        C = np.minimum(A, B)
    elif op == "INTERSECT":
        C = np.maximum(A, B)
    elif op == "DIFFERENCE":
        C = np.maximum(A, -B)
    elif op == "SMOOTH_UNION":
        k = max(float(blend), 1e-5)
        h = np.clip(0.5 + 0.5 * (B - A) / k, 0.0, 1.0)
        C = B * (1.0 - h) + A * h - k * h * (1.0 - h)
    elif op == "ADD":
        C = A + B
    elif op == "MULTIPLY":
        C = A * B
    else:
        C = np.minimum(A, B)
    if va.kind == "SDF":
        C = np.clip(C, -bg, bg)
    return Volume.from_dense(C, lo, vs, bg, name=va.name, kind=va.kind)


def points_from_volume(vol, spacing=0.1, jitter=0.0, seed=0, iso=0.0):
    """Fill the interior of an SDF (val <= iso) or Fog (val > iso) volume with points."""
    wlo, whi = vol.bbox_world()
    if np.all(whi <= wlo):
        return Geo()
    sp = max(float(spacing), 1e-4)
    xs = np.arange(wlo[0], whi[0] + sp * 0.5, sp, dtype=np.float32)
    ys = np.arange(wlo[1], whi[1] + sp * 0.5, sp, dtype=np.float32)
    zs = np.arange(wlo[2], whi[2] + sp * 0.5, sp, dtype=np.float32)
    if not (len(xs) and len(ys) and len(zs)):
        return Geo()
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    if jitter > 0.0:
        rng = np.random.default_rng(int(seed))
        P = P + rng.uniform(-0.5, 0.5, P.shape).astype(np.float32) * (sp * float(jitter))
    # Sample via dense array (fast vectorized lookup)
    arr, lo = vol.to_dense()
    if not arr.size:
        return Geo()
    ijk = np.round(P / vol.voxel_size).astype(np.int64) - np.array(lo, np.int64)
    inside = np.all((ijk >= 0) & (ijk < np.array(arr.shape)), axis=1)
    P = P[inside]
    ijk = ijk[inside]
    if not len(P):
        return Geo()
    vals = arr[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    keep = (vals <= float(iso)) if vol.kind == "SDF" else (vals > float(iso))
    out = Geo(P[keep])
    out.point[vol.name] = vals[keep].astype(np.float32)
    return out
