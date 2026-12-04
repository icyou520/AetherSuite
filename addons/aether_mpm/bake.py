"""Blender side of the MPM solver: objects -> particles -> GPU engine -> per-frame cache -> playback outputs.

Particles fill each Material object's volume (2x2x2 per cell); Mesh outputs follow the original vertices,
which ride the simulated grid as passive markers."""

import concurrent.futures
import math
import os
import shutil
import tempfile
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector

from . import anim, engine, fieldmask, materials, wind

COLL = "Aether MPM Output"
PREFIX = "AM_"
MAX_PARTICLES = 16_000_000
MAX_CELLS = 64_000_000
CHUNK = 32          # substeps per engine call (one GPU submission)
SDF_MAX = 96        # collider distance grid cells along its longest side
Q = 65535.0         # positions are cached as uint16 over the domain box


def cache_root():
    if bpy.data.filepath:
        return os.path.join(os.path.splitext(bpy.data.filepath)[0] + "_aether_cache", "mpm")
    return os.path.join(tempfile.gettempdir(), "aether_mpm")


def role_objects(scene, role):
    return [o for o in scene.objects if o.type == "MESH" and o.aether_mpm.role == role]


def domain_object(scene):
    d = role_objects(scene, "DOMAIN")
    return d[0] if d else None


def world_box(ob):
    M = ob.matrix_world
    pts = np.array([(M @ Vector(c))[:] for c in ob.bound_box])
    return pts.min(0), pts.max(0)


def grid_info(scene):
    """(domain lo, domain hi, dx, grid dims, grid origin) or None. The grid reaches 3 cells past the domain on
    every side, so its walls sit exactly on the Domain box faces."""
    dom = domain_object(scene)
    if dom is None:
        return None
    lo, hi = world_box(dom)
    s = scene.aether_mpm
    dx = float((hi - lo).max()) / max(8, s.resolution)
    inner = np.maximum(np.ceil((hi - lo) / dx - 1e-6).astype(int), 2)
    dims = tuple(int(d) + 7 for d in inner)
    return lo, hi, dx, dims, lo - 3.0 * dx


def _gravity(scene):
    s = scene.aether_mpm
    g = np.array(scene.gravity[:] if scene.use_gravity else (0.0, 0.0, 0.0), np.float64)
    return g * s.gravity


def _fps(scene):
    return scene.render.fps / scene.render.fps_base


# --------------------------------------------------------------------------- geometry

def _nearest_vertex(ob, P):
    """Index of the closest original-mesh vertex (where the field is baked) for each world point."""
    from mathutils import kdtree
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world, np.float64)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    kd = kdtree.KDTree(len(co))
    for i, c in enumerate(co):
        kd.insert(c, i)
    kd.balance()
    return np.array([kd.find(p)[1] for p in P.tolist()], np.int64)


def _world_mesh(ob, dg):
    """Evaluated mesh as world-space vertices and triangles."""
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        nv, nt = len(me.vertices), len(me.loop_triangles)
        co = np.empty(nv * 3, np.float64)
        me.vertices.foreach_get("co", co)
        tri = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
    finally:
        ev.to_mesh_clear()
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world, np.float64)
    co = co @ M[:3, :3].T + M[:3, 3]
    return co, tri.reshape(-1, 3)


def _closed(tri):
    if not len(tri):
        return False
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _u, cnt = np.unique(e, axis=0, return_counts=True)
    return bool((cnt == 2).all())


def _parity(bvh, lo, axis, a_vals, b_vals, c_vals, eps):
    """Inside mask (len(a), len(b), len(c)) from even-odd crossings of rays along `axis` (c runs along it)."""
    from mathutils import Vector
    others = [i for i in range(3) if i != axis]
    d = [0.0, 0.0, 0.0]
    d[axis] = 1.0
    dvec = Vector(d)
    start = float(lo[axis]) - 10 * eps - 1e-4
    out = np.zeros((len(a_vals), len(b_vals), len(c_vals)), bool)
    for i, a in enumerate(a_vals):
        for j, b in enumerate(b_vals):
            p = [0.0, 0.0, 0.0]
            p[others[0]], p[others[1]], p[axis] = a, b, start
            o = Vector(p)
            hits = []
            for _ in range(256):
                loc, _n, _f, _d = bvh.ray_cast(o, dvec)
                if loc is None:
                    break
                hits.append(loc[axis])
                o = loc + dvec * eps
            if len(hits) >= 2:
                out[i, j] = (np.searchsorted(np.array(hits), c_vals) % 2) == 1
    return out


def fill(co, tri, h, seed=0):
    """Jittered lattice (spacing h) of points inside the mesh, world space. Open or messy meshes (imports with
    holes, doubled faces) are decided by a majority vote of rays along X, Y and Z."""
    from mathutils.bvhtree import BVHTree
    if not len(tri):
        return np.zeros((0, 3), np.float32)
    lo, hi = co.min(0), co.max(0)
    ax = [np.arange(lo[a] + h / 2, hi[a], h) for a in range(3)]
    if any(len(v) == 0 for v in ax):
        ax = [v if len(v) else np.array([(lo[a] + hi[a]) / 2]) for a, v in enumerate(ax)]
    bvh = BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)
    eps = 1e-6 * float((hi - lo).max()) + 1e-7
    xs, ys, zs = ax
    inside = _parity(bvh, lo, 2, xs, ys, zs, eps)                       # (x, y, z)
    if not _closed(tri):
        vx = _parity(bvh, lo, 0, ys, zs, xs, eps).transpose(2, 0, 1)    # (y, z, x) -> (x, y, z)
        vy = _parity(bvh, lo, 1, xs, zs, ys, eps).transpose(0, 2, 1)    # (x, z, y) -> (x, y, z)
        inside = (inside.astype(np.int8) + vx + vy) >= 2
    idx = np.argwhere(inside)
    pts = np.column_stack([xs[idx[:, 0]], ys[idx[:, 1]], zs[idx[:, 2]]])
    pts += np.random.default_rng(seed).uniform(-0.45, 0.45, pts.shape) * h
    return pts.astype(np.float32)


def estimate_count(co, tri, h):
    """Rough particle count for a fill at spacing h (bounding volume times a typical fill ratio)."""
    if not len(co):
        return 0
    ext = co.max(0) - co.min(0)
    return int(np.prod(np.maximum(ext / h, 1.0)) * 0.6)


def collider_sdf(ob, dg, dx):
    """Signed distance on an object-local grid: (data[z, y, x], origin, spacing) or None. Open meshes (planes,
    shells) get a skin about a cell thick."""
    import bmesh
    from mathutils.bvhtree import BVHTree
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    ev.to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if not bm.faces:
        bm.free()
        return None
    closed = all(e.is_manifold for e in bm.edges)
    co = np.array([v.co[:] for v in bm.verts], np.float64)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    scale = float(np.mean([abs(c) for c in ob.matrix_world.to_scale()])) or 1.0
    ext0 = float((co.max(0) - co.min(0)).max())
    h = max(dx / scale, ext0 / (SDF_MAX - 6), 1e-5)
    lo, hi = co.min(0) - 3 * h, co.max(0) + 3 * h
    dims = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
    sx, sy, sz = (int(d) for d in dims)
    xs, ys, zs = (lo[a] + np.arange(dims[a]) * h for a in range(3))
    dist = np.empty((sz, sy, sx), np.float32)
    find = bvh.find_nearest
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            row = dist[k, j]
            for i, x in enumerate(xs):
                r = find(Vector((x, y, z)))
                row[i] = r[3] if r[3] is not None else 1e3
    if closed:
        inside = np.zeros((sz, sy, sx), bool)
        up = Vector((0.0, 0.0, 1.0))
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                hits = []
                o = Vector((x + 1.37e-4 * h, y + 2.11e-4 * h, lo[2] - h))
                for _ in range(64):
                    loc, _n, _i, _d = bvh.ray_cast(o, up)
                    if loc is None:
                        break
                    hits.append(loc.z)
                    o = Vector((o.x, o.y, loc.z + 1e-5 * h + 1e-7))
                if len(hits) >= 2:
                    inside[:, j, i] = (np.searchsorted(np.array(hits), zs) % 2) == 1
        dist[inside] *= -1.0
    else:
        dist -= 0.75 * dx / scale
    return dist, (float(lo[0]), float(lo[1]), float(lo[2])), float(h)


def _m34(M):
    return [float(M[r][c]) for r in range(3) for c in range(4)]


# low-poly meshes are cut finer so they can bend smoothly (vertex count per Quality)
MARKERS_MIN = {"PREVIEW": 3000, "MEDIUM": 6000, "HIGH": 15000, "ULTRA": 40000}


def _mesh_snapshot(ob, dg, min_verts=6000):
    """A copy of the evaluated mesh in world space: the Mesh output's topology, UVs and materials."""
    import bmesh
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    me.transform(ob.matrix_world)
    me.name = PREFIX + ob.name
    if 0 < len(me.vertices) < min_verts and len(me.polygons):
        bm = bmesh.new()
        bm.from_mesh(me)
        while len(bm.verts) < min_verts:
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        bm.to_mesh(me)
        bm.free()
    return me


# --------------------------------------------------------------------------- bake (generator, one frame per yield)

class Source:
    """One Material object or Emitter and its particles."""

    def __init__(self, ob, index, points, h):
        self.ob, self.index, self.h = ob, index, h
        self.p = ob.aether_mpm
        self.points = points
        self.kind = self.p.output if self.p.output != "AUTO" else materials.default_output(self.p)
        self.markers = None
        self.mesh = None
        self.m0 = 0
        self.field = None
        self.heat = None


_active = None  # the bake in progress: a second one would delete its cache folder (and in MPM resize its GPU buffers)
BUSY = "A bake is already running: let it finish or press Esc to stop it first"


def busy():
    return _active is not None


def release(b=None):
    global _active
    if b is None or _active is b:
        _active = None


class Bake:
    def __init__(self, context):
        global _active
        if _active is not None:
            raise RuntimeError(BUSY)
        self._setup(context)
        _active = self

    def _setup(self, context):
        self.scene = scene = context.scene
        s = self.s = scene.aether_mpm
        self.ctx_frame = scene.frame_current
        info = grid_info(scene)
        if info is None:
            raise RuntimeError("No Domain box: any blue preset adds one, or mark a box as Domain")
        self.lo, self.hi, self.dx, self.dims, self.origin = info
        if int(np.prod(self.dims)) > MAX_CELLS:
            raise RuntimeError(f"Grid {self.dims[0]}×{self.dims[1]}×{self.dims[2]} is too large; lower the resolution")
        self.f0, self.f1 = s.frame_start, max(s.frame_end, s.frame_start)
        self.fps = _fps(scene)
        self.frame_dt = 1.0 / self.fps
        bodies = role_objects(scene, "MATERIAL")
        emitters = role_objects(scene, "EMITTER")
        colliders = role_objects(scene, "COLLIDER")
        if not bodies and not emitters:
            raise RuntimeError("Nothing to simulate: apply a blue preset, or mark a mesh as Material or Emitter")
        scene.frame_set(self.f0)
        dg = context.evaluated_depsgraph_get()
        self.h = self.dx / max(1, s.particle_density)
        h = self.h

        # particles: fill every source; emitters keep their fill (local space) to re-emit
        self.sources, self.emitters = [], []
        total, est = 0, 0
        meshes = {}
        for ob in bodies + emitters:
            co, tri = _world_mesh(ob, dg)
            meshes[ob.name] = (co, tri)
            est += estimate_count(co, tri, h)
        if est > MAX_PARTICLES * 2:
            raise RuntimeError(f"About {est / 1e6:.0f} million particles: lower the resolution or the particle "
                               "density (Solver)")
        for ob in bodies + emitters:
            co, tri = meshes[ob.name]
            pts = fill(co, tri, h, seed=len(self.sources) + 1)
            if not len(pts):
                # no inside (a plane or a single surface): a thin layer of particles on the surface instead
                pts = co.astype(np.float32)[:: max(1, len(co) // 20000)]
            src = Source(ob, len(self.sources), pts, h)
            self.sources.append(src)
            if ob.aether_mpm.role == "EMITTER":
                inv = np.array(ob.matrix_world.inverted(), np.float64)
                src.local = (pts @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32)
                self.emitters.append(src)
            else:
                total += len(pts)
            if src.kind == "MESH" and ob.aether_mpm.role == "MATERIAL":
                src.mesh = _mesh_snapshot(ob, dg, MARKERS_MIN[s.quality])
                n = len(src.mesh.vertices)
                src.markers = np.empty(n * 3, np.float32)
                src.mesh.vertices.foreach_get("co", src.markers)
                src.markers = src.markers.reshape(-1, 3)

        # emitters: a fresh fill each time the last one has moved one emitter-length away
        cap = total
        for e in self.emitters:
            p = e.p
            v = self._emit_velocity(e)
            speed = float(np.linalg.norm(v))
            length = self._emit_length(e, v)
            e.layer = None
            if speed > 0.05:
                # fill once, then feed thin layers at the back face so the stream stays continuous
                layer = min(length, max(2.0 * h, 0.25 * speed * self.frame_dt))
                pr = e.points @ (v / speed)
                back = np.flatnonzero(pr < pr.min() + layer - 1e-9)
                if layer < length and len(back):
                    e.layer = back
                    e.interval = layer / speed
                else:
                    e.interval = max(length, 2.0 * h) / speed
            else:
                e.interval = self.frame_dt
            e.first = True
            e.next_t = (max(p.emit_start, self.f0) - self.f0) * self.frame_dt
            e.end_t = (min(p.emit_end, self.f1) - self.f0 + 1) * self.frame_dt
            shots = int(math.ceil(max(0.0, e.end_t - e.next_t) / e.interval)) + 1
            cap += len(e.points) + shots * (len(e.layer) if e.layer is not None else len(e.points))
        self.cap = int(min(max(cap, 1), MAX_PARTICLES))

        self.nm = sum(len(src.markers) for src in self.sources if src.markers is not None)
        self.colliders = []
        sdfs = []
        off = 0
        for ob in colliders:
            r = collider_sdf(ob, dg, self.dx)
            if r is None:
                continue
            data, org, hh = r
            self.colliders.append((ob, off, data.shape, org, hh))
            sdfs.append(data.ravel())
            off += data.size
        sdf = np.concatenate(sdfs) if sdfs else np.zeros(1, np.float32)

        self.eng = engine.shared(gpu=s.use_gpu)
        eng = self.eng
        eng.alloc(self.cap, max(self.nm, 1), self.dims, len(sdf), len(self.sources), max(1, len(self.colliders)))
        eng.SDF[:] = sdf
        self.wave, self.visc_dt = 0.0, 1e9
        rho_max = 0.0
        self.heat = False
        self.damage = False
        for src in self.sources:
            c = materials.params(src.p, eng.mats[src.index])
            self.wave = max(self.wave, c)
            mu = materials.viscosity_of(src.p)
            if mu > 0:
                self.visc_dt = min(self.visc_dt, 0.12 * src.p.density * self.dx ** 2 / mu)
            rho_max = max(rho_max, src.p.density)
            self.heat |= src.p.use_melt or bool(src.p.heat_attribute.strip())
            self.damage |= src.p.use_damage
        self.heat |= any(ob.aether_mpm.heater for ob, *_ in self.colliders)

        self.n = 0
        self.m = 0
        edges = []
        for src in self.sources:
            if src.p.role == "MATERIAL":
                p0 = self.n
                self._add(src, src.points, self._start_velocity(src, src.points))
                self._field_setup(src, p0, self.n)
                self._heat_setup(src, p0, self.n)
            if src.markers is not None:
                src.m0 = self.m
                k = len(src.markers)
                eng.MX[self.m:self.m + k, :3] = src.markers
                eng.MX[self.m:self.m + k, 3] = 1.0
                ed = np.empty(len(src.mesh.edges) * 2, np.int64)
                src.mesh.edges.foreach_get("vertices", ed)
                edges.append(ed.reshape(-1, 2) + self.m)
                self.m += k
        self.edges = np.concatenate(edges) if edges else None
        if self.nm == 0:
            eng.MX[:, 3] = -1.0

        sp = self.sp = engine.StepParams()
        sp.nx, sp.ny, sp.nz = self.dims
        sp.dx, sp.inv_dx = self.dx, 1.0 / self.dx
        sp.frame_dt = self.frame_dt
        sp.origin[:] = tuple(float(v) for v in self.origin)
        sp.gravity[:] = tuple(float(v) for v in _gravity(scene))
        sp.damping = s.damping
        sp.use_ground, sp.ground_z, sp.ground_friction = 1, float(self.lo[2]), s.floor_friction
        sp.ambient_temp, sp.cooling = s.air_temperature, s.air_cooling if self.heat else 0.0
        sp.m_ref = rho_max * self.dx ** 3
        sp.n_markers = self.m
        sp.n_colliders = len(self.colliders)

        self.wind = wind.series(scene, self.f0, self.f1)
        self.moving = [ob for ob, *_ in self.colliders if anim.is_animated(ob)]
        self.folder = os.path.join(cache_root(), time.strftime("bake_%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.t0 = time.time()
        self.frames_done = 0
        self.steps = 0
        self.gpu_ms = 0.0
        self.vmax = 0.5
        self._writer = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._pending = None
        self._static()

    # ----------------------------------------------------------------- particles
    def _emit_velocity(self, src):
        v = np.array(src.p.velocity, np.float64)
        return v

    def _emit_length(self, src, v):
        sp = float(np.linalg.norm(v))
        if sp < 1e-6:
            return self.h
        d = v / sp
        pr = src.points @ d
        return float(pr.max() - pr.min()) + self.h if len(pr) else self.h

    def _start_velocity(self, src, pts):
        v = np.tile(np.array(src.p.velocity, np.float32), (len(pts), 1))
        if src.p.inherit_motion and anim.is_animated(src.ob):
            v += anim.start_velocity(self.scene, src.ob, pts.astype(np.float64), self.f0).astype(np.float32)
        return v

    def _add(self, src, pts, vel):
        eng, n = self.eng, self.n
        k = min(len(pts), self.cap - n)
        if k <= 0:
            return 0
        sl = slice(n, n + k)
        eng.X[sl, :3] = pts[:k]
        eng.X[sl, 3] = self.h ** 3
        eng.V[sl, :3] = vel[:k]
        eng.V[sl, 3] = src.p.temperature
        eng.C[sl] = 0.0
        eng.F[sl] = 0.0
        eng.F[sl, 0] = eng.F[sl, 4] = eng.F[sl, 8] = 1.0
        eng.S[sl] = 0.0
        eng.S[sl, 0] = 0.0 if (src.p.model == "SAND" or src.p.use_damage) else 1.0
        eng.S[sl, 2] = 1.0
        eng.M[sl] = src.index
        self.n += k
        eng.invalidate()
        return k

    def _field_setup(self, src, p0, p1):
        """Field Activate: the particles hold their place (riding the object's animation) until the field
        reaches the nearest vertex of the mesh."""
        src.field = None
        ob, p = src.ob, src.p
        nv = len(ob.data.vertices)
        if p.field_mode != "ACTIVATE" or p1 <= p0 or \
                fieldmask.weights(ob, self.f0, nv, layer=p.field_layer) is None:
            return
        rest = self.eng.X[p0:p1, :3].astype(np.float64)
        M0 = np.array(ob.matrix_world, np.float64)
        src.field = dict(sl=slice(p0, p1), near=_nearest_vertex(ob, rest), nv=nv, thr=p.field_threshold,
                         layer=p.field_layer,
                         rest=rest, M0inv=np.linalg.inv(M0), M=M0, reached=np.zeros(p1 - p0, bool))
        self._field_update(src, self.f0)

    def _field_update(self, src, f):
        """Release the particles the field has reached by frame f; the rest move to where the object
        puts them over the coming frame."""
        eng, fd = self.eng, src.field
        w = fieldmask.weights(src.ob, f, fd["nv"], layer=fd["layer"])
        if w is not None:
            fd["reached"] |= w[fd["near"]] > fd["thr"]
        Mn = np.array(src.ob.matrix_world, np.float64)
        Dp, Dn = fd["M"] @ fd["M0inv"], Mn @ fd["M0inv"]
        fd["M"] = Mn
        sl, held = fd["sl"], ~fd["reached"]
        eng.M[sl] = np.where(held, src.index + engine.HELD, src.index)
        if held.any():
            idx = np.flatnonzero(held) + sl.start
            r = fd["rest"][held]
            a = r @ Dp[:3, :3].T + Dp[:3, 3]
            b = r @ Dn[:3, :3].T + Dn[:3, 3]
            eng.X[idx, :3] = a
            eng.V[idx, :3] = (b - a) / self.frame_dt
            eng.C[idx] = 0.0
        eng.invalidate()

    def _heat_setup(self, src, p0, p1):
        """Heat Attribute: each particle follows the attribute on the mesh vertex it started nearest to (loose
        vertices count, so a mesh can carry interior heat points)."""
        src.heat = None
        name = src.p.heat_attribute.strip()
        me = getattr(src.ob, "data", None)
        if not name or p1 <= p0 or me is None or not hasattr(me, "attributes"):
            return
        a = me.attributes.get(name)
        if a is None or a.domain != "POINT" or a.data_type != "FLOAT":
            print(f"[Aether MPM] {src.ob.name}: no float point attribute '{name}'")
            return
        rest = self.eng.X[p0:p1, :3].astype(np.float64)
        src.heat = dict(sl=slice(p0, p1), near=_nearest_vertex(src.ob, rest), name=name, nv=len(me.vertices))
        self._heat_update(src)

    def _heat_update(self, src):
        """Warm the particles toward their vertex's current Heat Attribute value (heats only, never cools)."""
        hd = src.heat
        me = src.ob.data
        a = me.attributes.get(hd["name"])
        if a is None or len(me.vertices) != hd["nv"]:
            return
        vals = np.empty(hd["nv"], np.float32)
        a.data.foreach_get("value", vals)
        target = vals[hd["near"]]
        T = self.eng.V[hd["sl"], 3]
        k = 1.0 - math.exp(-4.0 * max(src.p.heat_rate, 0.0) * self.frame_dt)
        up = target > T
        if up.any():
            T[up] += (target[up] - T[up]) * k
            self.eng.invalidate()

    def _emit(self, src):
        M = np.array(src.ob.matrix_world, np.float32)
        local = src.local if (src.first or src.layer is None) else src.local[src.layer]
        src.first = False
        pts = local @ M[:3, :3].T + M[:3, 3]
        lo, hi = self.lo + 0.5 * self.dx, self.hi - 0.5 * self.dx
        pts = pts[((pts >= lo) & (pts <= hi)).all(1)]
        v = np.tile(np.array(src.p.velocity, np.float32), (len(pts), 1))
        if src.p.inherit_motion and anim.is_animated(src.ob):
            v += getattr(src, "anim_v", np.zeros(3, np.float32))
        self._add(src, pts, v)

    # ----------------------------------------------------------------- colliders
    def _matrices(self):
        return {ob.name: ob.matrix_world.copy() for ob, *_ in self.colliders}

    def _set_colliders(self, prev, now):
        eng = self.eng
        for i, (ob, off, shape, org, hh) in enumerate(self.colliders):
            p = ob.aether_mpm
            c = eng.cols[i]
            M0, M1 = prev[ob.name], now[ob.name]
            c.M0[:], c.M1[:] = _m34(M0), _m34(M1)
            c.I0[:], c.I1[:] = _m34(M0.inverted()), _m34(M1.inverted())
            c.origin[:] = org
            c.h = hh
            c.dims[:] = (shape[2], shape[1], shape[0])
            c.offset = off
            c.friction = p.friction
            c.thickness = 0.25 * self.dx
            c.mode = engine.C_MODES[p.collide_mode]
            c.heats = int(p.heater)
            c.temperature = p.heat_temperature
            c.heat_rate = materials.HEAT_RATE * p.heat_rate

    # ----------------------------------------------------------------- frames
    def _static(self):
        kinds = [src.kind for src in self.sources]
        names = [src.ob.name for src in self.sources]
        np.savez(os.path.join(self.folder, "static.npz"), names=np.array(names), kinds=np.array(kinds),
                 lo=self.lo, hi=self.hi, h=self.h, heat=self.heat, damage=self.damage,
                 m0=np.array([src.m0 for src in self.sources]),
                 nm=np.array([0 if src.markers is None else len(src.markers) for src in self.sources]))

    def _write(self, frame):
        eng, n, m = self.eng, self.n, self.m
        span = np.maximum(self.hi - self.lo, 1e-9).astype(np.float32)
        lo = self.lo.astype(np.float32)

        def q(x):
            return np.clip(np.rint((x - lo) / span * Q), 0, Q).astype(np.uint16)

        M = eng.M[:n]
        data = dict(x=q(eng.X[:n, :3]), o=np.where(M >= engine.HELD, M - engine.HELD, M).astype(np.int16),
                    v=np.linalg.norm(eng.V[:n, :3], axis=1).astype(np.float16))
        if self.heat:
            data["t"] = eng.V[:n, 3].astype(np.float16)
        if self.damage:
            data["d"] = eng.S[:n, 1].astype(np.float16)
        if m:
            self._rejoin_markers()
            data["mk"] = q(eng.MX[:m, :3])
        if self._pending is not None:
            self._pending.result()
        path = os.path.join(self.folder, f"f_{frame:04d}.npz")
        self._pending = self._writer.submit(np.savez, path, **data)

    def _rejoin_markers(self):
        """Markers the material left behind (flagged by the GPU) relax onto the average of their mesh neighbours."""
        mx = self.eng.MX[:self.m]
        lost = mx[:, 3] > 1.5
        if self.edges is None or not lost.any():
            return
        a, b = self.edges[:, 0], self.edges[:, 1]
        x = mx[:, :3].astype(np.float64)
        cnt = np.bincount(a, minlength=len(x)) + np.bincount(b, minlength=len(x))
        fix = lost & (cnt > 0)
        n = len(x)
        for _ in range(8):
            for c in range(3):
                acc = np.bincount(a, x[b, c], n) + np.bincount(b, x[a, c], n)
                x[fix, c] = acc[fix] / cnt[fix]
        mx[:, :3] = x.astype(np.float32)
        mx[lost, 3] = 1.0

    def _flush(self):
        if self._pending is not None:
            self._pending.result()
            self._pending = None
        self._writer.shutdown(wait=True)

    def _dt(self):
        s = self.s
        dt = min(0.4 * self.dx / max(self.wave, 1e-6), self.visc_dt, self.frame_dt,
                 s.cfl * self.dx / max(self.vmax, 1e-3))
        return max(dt, 1e-7)

    def run(self):
        """Yield after each written frame: (frame, frames_total)."""
        scene, eng, sp = self.scene, self.eng, self.sp
        total = self.f1 - self.f0 + 1
        now = self._matrices()
        self._set_colliders(now, now)
        t_abs = 0.0
        for e in self.emitters:
            if e.next_t <= 1e-9 and e.end_t > 0:
                self._emit(e)
                e.next_t += e.interval
        self._write(self.f0)
        self.frames_done = 1
        yield self.f0, total
        for f in range(self.f0 + 1, self.f1 + 1):
            prev = now
            scene.frame_set(f)
            now = self._matrices()
            self._set_colliders(prev, now)
            for src in self.sources:
                if getattr(src, "field", None) is not None:
                    self._field_update(src, f)
                if getattr(src, "heat", None) is not None:
                    self._heat_update(src)
            for e in self.emitters:
                if e.p.inherit_motion and anim.is_animated(e.ob):
                    c = np.array(e.ob.matrix_world.translation, np.float64)[None]
                    e.anim_v = anim.start_velocity(scene, e.ob, c, f)[0].astype(np.float32)
            if self.wind is not None:
                wv, gust = self.wind[f - self.f0]
                sp.wind[:] = tuple(float(v) for v in wind.gusty(wv, gust, t_abs))
                sp.drag = self.s.wind_drag
            else:
                sp.drag = 0.0
            t = 0.0
            while t < self.frame_dt - 1e-9:
                dt = self._dt()
                left = self.frame_dt - t
                stop = left
                for e in self.emitters:
                    if e.next_t < e.end_t:
                        stop = min(stop, max(e.next_t - t_abs, 0.0))
                k = max(1, min(CHUNK, int(math.ceil(stop / dt - 1e-6)))) if stop > 1e-9 else 0
                if k:
                    span = min(stop, k * dt)
                    dt = span / k
                    sp.dt = dt
                    sp.vmax = 0.9 * self.dx / dt
                    if self.s.speed_limit > 0.0:
                        sp.vmax = min(sp.vmax, self.s.speed_limit)
                    sp.n_particles = self.n
                    self.gpu_ms += eng.run(sp, k, t / self.frame_dt, dt / self.frame_dt)
                    self.vmax = max(eng.max_speed(), 0.05)
                    if not math.isfinite(self.vmax):
                        raise RuntimeError("The simulation blew up (NaN): lower the stiffness or raise the "
                                           "resolution")
                    t += span
                    t_abs += span
                    self.steps += k
                for e in self.emitters:
                    while e.next_t < e.end_t and e.next_t <= t_abs + 1e-9:
                        self._emit(e)
                        e.next_t += e.interval
            self._write(f)
            self.frames_done += 1
            yield f, total

    def finish(self, cancelled=False):
        try:
            return self._finish(cancelled)
        finally:
            release(self)

    def _finish(self, cancelled=False):
        scene, s = self.scene, self.s
        self._flush()
        el = time.time() - self.t0
        nf = self.frames_done
        last = self.f0 + nf - 1
        if nf:
            build_outputs(scene, self.folder, self.sources)
        for src in self.sources:
            if src.mesh is not None and src.mesh.users == 0:
                bpy.data.meshes.remove(src.mesh)
        sub = self.steps / max(1, nf - 1)
        dev = self.eng.device if self.eng.gpu else "CPU"
        s.last_stats = (f"{'Stopped' if cancelled else 'Baked'} {nf} frames in {el:.1f}s ({el / max(1, nf):.2f}s/f) · "
                        f"{self.n:,} particles · grid {self.dims[0]}×{self.dims[1]}×{self.dims[2]} · "
                        f"{sub:.0f} substeps/frame · {dev}")
        s.cache_dir = self.folder
        scene.frame_set(self.ctx_frame if self.f0 <= self.ctx_frame <= last else self.f0)
        return s.last_stats


def simulate(context, progress=None):
    b = Bake(context)
    try:
        for f, total in b.run():
            if progress:
                progress(b.frames_done, total)
    except BaseException:
        release(b)
        raise
    return b.finish()


# --------------------------------------------------------------------------- outputs

def _collection(scene):
    c = bpy.data.collections.get(COLL)
    if c is None:
        c = bpy.data.collections.new(COLL)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    return c


def _new_tree(name):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    return ng


def _points_tree(mat_):
    ng = _new_tree("AM_Points")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    rad = N.new("GeometryNodeInputNamedAttribute")
    rad.data_type = "FLOAT"
    rad.inputs["Name"].default_value = "radius"
    L.new(gi.outputs[0], m2p.inputs["Mesh"])
    L.new(rad.outputs["Attribute"], m2p.inputs["Radius"])
    sm = N.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat_
    L.new(m2p.outputs["Points"], sm.inputs["Geometry"])
    L.new(sm.outputs["Geometry"], go.inputs[0])
    return ng


def _surface_tree(mat_, radius, attrs=()):
    """Particles -> fog volume -> smoothed surface; the named particle attributes (temperature, damage) are
    copied onto the surface."""
    ng = _new_tree("AM_Surface")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    m2p.inputs["Radius"].default_value = radius
    L.new(gi.outputs[0], m2p.inputs["Mesh"])
    out = m2p.outputs["Points"]
    try:
        p2v = N.new("GeometryNodePointsToVolume")
        if hasattr(p2v, "resolution_mode"):
            p2v.resolution_mode = "VOXEL_SIZE"
        elif "Resolution Mode" in p2v.inputs:
            for v in ("Size", "VOXEL_SIZE"):
                try:
                    p2v.inputs["Resolution Mode"].default_value = v
                    break
                except (TypeError, ValueError):
                    pass
        p2v.inputs["Density"].default_value = 1.0
        p2v.inputs["Voxel Size"].default_value = radius * 0.7
        p2v.inputs["Radius"].default_value = radius * 2.0
        p2v.name = "ToVolume"
        v2m = N.new("GeometryNodeVolumeToMesh")
        if "Threshold" in v2m.inputs:
            v2m.inputs["Threshold"].default_value = 0.3
        L.new(out, p2v.inputs["Points"])
        L.new(p2v.outputs["Volume"], v2m.inputs["Volume"])
        out = v2m.outputs["Mesh"]
        pos = N.new("GeometryNodeInputPosition")
        blur = N.new("GeometryNodeBlurAttribute")
        blur.data_type = "FLOAT_VECTOR"
        blur.inputs["Iterations"].default_value = 3
        blur.name = "Smooth"
        L.new(pos.outputs["Position"], blur.inputs["Value"])
        setp = N.new("GeometryNodeSetPosition")
        L.new(out, setp.inputs["Geometry"])
        L.new(blur.outputs["Value"], setp.inputs["Position"])
        out = setp.outputs["Geometry"]
        if attrs:
            near = N.new("GeometryNodeSampleNearest")
            near.domain = "POINT"
            L.new(gi.outputs[0], near.inputs["Geometry"])
        for name in attrs:
            temp = N.new("GeometryNodeInputNamedAttribute")
            temp.data_type = "FLOAT"
            temp.inputs["Name"].default_value = name
            si = N.new("GeometryNodeSampleIndex")
            si.data_type = "FLOAT"
            si.domain = "POINT"
            L.new(gi.outputs[0], si.inputs["Geometry"])
            L.new(temp.outputs["Attribute"], si.inputs["Value"])
            L.new(near.outputs["Index"], si.inputs["Index"])
            st = N.new("GeometryNodeStoreNamedAttribute")
            st.data_type = "FLOAT"
            st.domain = "POINT"
            st.inputs["Name"].default_value = name
            L.new(out, st.inputs["Geometry"])
            L.new(si.outputs["Value"], st.inputs["Value"])
            out = st.outputs["Geometry"]
        ss = N.new("GeometryNodeSetShadeSmooth")
        L.new(out, ss.inputs["Geometry"])
        out = ss.outputs["Geometry"]
    except Exception as e:
        print("[Aether MPM] surface nodes:", e)
    sm = N.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat_
    L.new(out, sm.inputs["Geometry"])
    L.new(sm.outputs["Geometry"], go.inputs[0])
    return ng


def _remove(ob):
    data = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if data is not None and data.users == 0 and isinstance(data, bpy.types.Mesh):
        bpy.data.meshes.remove(data)


def _look(src):
    """Material for an output: the preset's shader, or the object's own when Keep Look is on."""
    own = [m for m in src.ob.data.materials if m] if hasattr(src.ob.data, "materials") else []
    if src.p.keep_look and own:
        return own[0]
    return materials.shader(src.p.material)


def build_outputs(scene, folder, sources):
    coll = _collection(scene)
    for src in sources:
        name = PREFIX + src.ob.name
        old = bpy.data.objects.get(name)
        if old is not None:
            _remove(old)
        if src.mesh is not None:
            me = src.mesh
            if not src.p.keep_look or not len(me.materials):
                me.materials.clear()
                me.materials.append(_look(src))
        else:
            me = bpy.data.meshes.new(name)
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        r = 0.5 * src.h
        if src.kind == "POINTS":
            ob.modifiers.new("Aether MPM", "NODES").node_group = _points_tree(_look(src))
        elif src.kind == "SURFACE" or src.mesh is None:
            p = src.p
            attrs = [n for n, on in (("temperature", p.use_melt or p.model == "FLUID" or p.heat_attribute.strip()),
                                     ("damage", p.use_damage)) if on]
            ob.modifiers.new("Aether MPM", "NODES").node_group = _surface_tree(
                _look(src), r * scene.aether_mpm.surface_radius, attrs)
        ob["am_dir"] = folder
        ob["am_obj"] = src.index
        ob["am_kind"] = "MESH" if src.mesh is not None else src.kind
        if src.mesh is not None and src.p.rigid_pieces:
            ob["am_rigid"] = 1
        ob["am_radius"] = r
        src.ob.hide_viewport = src.ob.hide_render = True
        src.ob["am_hidden"] = True
    _cache.clear()
    update(scene)


def apply_display(scene):
    """Push the panel's surface settings into the existing output node trees."""
    s = scene.aether_mpm
    for ob in [o for o in scene.objects if o.get("am_dir")]:
        for m in ob.modifiers:
            ng = m.node_group if m.type == "NODES" else None
            if ng is None:
                continue
            r = float(ob.get("am_radius", 0.005)) * s.surface_radius
            p2v = ng.nodes.get("ToVolume")
            if p2v is not None:
                p2v.inputs["Voxel Size"].default_value = r * 0.7
                p2v.inputs["Radius"].default_value = r * 2.0
                for n in ng.nodes:
                    if n.type == "MESH_TO_POINTS":
                        n.inputs["Radius"].default_value = r
            sm = ng.nodes.get("Smooth")
            if sm is not None:
                sm.inputs["Iterations"].default_value = s.surface_smoothing


# --------------------------------------------------------------------------- playback

_cache = {}


def _abs(p):
    return bpy.path.abspath(p) if p.startswith("//") else p


def _get(key, loader, limit=8):
    if key not in _cache:
        if len(_cache) > limit:
            _cache.clear()
        _cache[key] = loader()
    return _cache[key]


def _set_attr(me, name, vals):
    a = me.attributes.get(name)
    if a is None or a.domain != "POINT" or a.data_type != "FLOAT":
        if a is not None:
            me.attributes.remove(a)
        a = me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.ascontiguousarray(vals, np.float32))


def _frame_path(folder, f):
    path = os.path.join(folder, f"f_{f:04d}.npz")
    if os.path.isfile(path):
        return path
    fs = sorted(int(n[2:6]) for n in os.listdir(folder) if n.startswith("f_") and n.endswith(".npz"))
    if not fs:
        return None
    return os.path.join(folder, f"f_{(fs[0] if f < fs[0] else fs[-1]):04d}.npz")


def _pieces(me):
    """Connected piece id per vertex."""
    n = len(me.vertices)
    lab = np.arange(n)
    e = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    while len(e):
        a, b = lab[e[:, 0]], lab[e[:, 1]]
        m = np.minimum(a, b)
        np.minimum.at(lab, e[:, 0], m)
        np.minimum.at(lab, e[:, 1], m)
        lab = lab[lab]
        if (lab[e[:, 0]] == lab[e[:, 1]]).all():
            break
    return np.unique(lab, return_inverse=True)[1]


def _rigid_fit(me, folder, st, m0, nm, lo, span, co):
    """Rigid Pieces: move each piece's rest shape (first cached frame) onto its markers with the best-fit
    rotation and translation (Kabsch), so sub-cell parts tumble with the flow without stretching."""
    def load():
        fs = sorted(n for n in os.listdir(folder) if n.startswith("f_") and n.endswith(".npz"))
        rest = np.load(os.path.join(folder, fs[0]))["mk"][m0:m0 + nm].astype(np.float64) / Q * span + lo
        return _pieces(me), rest
    lab, rest = _get(("rigid", folder, m0, nm), load, limit=64)
    out = np.empty_like(co)
    for k in range(lab.max() + 1 if len(lab) else 0):
        i = np.flatnonzero(lab == k)
        r, c = rest[i], co[i].astype(np.float64)
        rc, cc = r.mean(0), c.mean(0)
        U, _s, Vt = np.linalg.svd((r - rc).T @ (c - cc))
        d = np.sign(np.linalg.det(U @ Vt))
        R = (U @ np.diag((1.0, 1.0, d)) @ Vt).T
        out[i] = (r - rc) @ R.T + cc
    return out


def update(scene):
    f = scene.frame_current
    for ob in [o for o in scene.objects if o.get("am_dir") and o.type == "MESH"]:
        folder = _abs(ob["am_dir"])
        if not os.path.isdir(folder):
            continue
        try:
            st = _get(("static", folder), lambda: dict(np.load(os.path.join(folder, "static.npz"))))
            path = _frame_path(folder, f)
            if path is None:
                continue
            fr = _get(("frame", path), lambda: dict(np.load(path)), limit=12)
        except Exception as e:
            print("[Aether MPM] cache:", e)
            continue
        lo = st["lo"].astype(np.float32)
        span = np.maximum(st["hi"] - st["lo"], 1e-9).astype(np.float32)
        k = int(ob["am_obj"])
        me = ob.data
        if ob.get("am_kind") == "MESH":
            m0, nm = int(st["m0"][k]), int(st["nm"][k])
            if "mk" not in fr or len(me.vertices) != nm:
                continue
            co = fr["mk"][m0:m0 + nm].astype(np.float32) / Q * span + lo
            if ob.get("am_rigid"):
                co = _rigid_fit(me, folder, st, m0, nm, lo, span, co)
            me.vertices.foreach_set("co", co.ravel())
            me.update()
            continue
        sel = np.flatnonzero(fr["o"] == k)
        x = fr["x"][sel].astype(np.float32) / Q * span + lo
        if len(me.vertices) != len(sel):
            me.clear_geometry()
            me.vertices.add(len(sel))
        if len(sel):
            me.vertices.foreach_set("co", x.ravel())
            _set_attr(me, "radius", np.full(len(sel), float(ob.get("am_radius", 0.005)), np.float32))
            _set_attr(me, "speed", fr["v"][sel].astype(np.float32))
            if "t" in fr:
                _set_attr(me, "temperature", fr["t"][sel].astype(np.float32))
            if "d" in fr:
                _set_attr(me, "damage", fr["d"][sel].astype(np.float32))
        me.update()


@persistent
def frame_handler(scene, *_):
    if scene.aether_mpm.baking:
        return
    try:
        update(scene)
    except Exception as e:
        print("[Aether MPM] playback:", e)


# --------------------------------------------------------------------------- clear

def clear(scene, delete_files=True):
    if _active is not None:
        raise RuntimeError(BUSY)
    s = scene.aether_mpm
    folders = set()
    for ob in [o for o in bpy.data.objects if o.get("am_dir")]:
        folders.add(_abs(ob["am_dir"]))
        _remove(ob)
    for ob in bpy.data.objects:
        if ob.get("am_hidden"):
            ob.hide_viewport = ob.hide_render = False
            del ob["am_hidden"]
    c = bpy.data.collections.get(COLL)
    if c is not None and not c.all_objects:
        bpy.data.collections.remove(c)
    for ng in [g for g in bpy.data.node_groups if g.name.startswith(("AM_Points", "AM_Surface"))]:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
    if delete_files:
        root = os.path.abspath(cache_root())
        for f in folders:
            if os.path.abspath(f).startswith(root) and os.path.isdir(f):
                shutil.rmtree(f, ignore_errors=True)
    _cache.clear()
    s.last_stats = ""
    s.cache_dir = ""
