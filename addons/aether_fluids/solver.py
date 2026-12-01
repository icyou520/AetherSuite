"""FLIP simulation state (numpy arrays shared with the C kernel), mesh SDFs and per-frame output."""

import ctypes
import math

import numpy as np

from . import kernel
from .kernel import dp, fp, u8

SOLID_FAR = 1.0e3


# --------------------------------------------------------------------------- mesh SDF (object local space)

class SDF:
    """Signed distance on a local-space grid; samp layout a[i + sx*(j + sy*k)] -> numpy shape (sz, sy, sx)."""

    def __init__(self, data, origin, spacing, scale, lo, hi):
        self.data = np.ascontiguousarray(data, np.float32)
        self.origin = origin
        self.spacing = spacing
        self.scale = scale
        self.lo, self.hi = lo, hi

    @property
    def dims(self):
        sz, sy, sx = self.data.shape
        return sx, sy, sz


def mesh_sdf(ob, depsgraph, dx_world, max_dim=72):
    """Distance from BVH nearest-point queries, sign from +Z ray parity (robust for closed meshes)."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    ev.to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if not bm.verts:
        bm.free()
        return None
    co = np.array([v.co[:] for v in bm.verts], np.float64)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    scale = float(np.mean([abs(c) for c in ob.matrix_world.to_scale()])) or 1.0
    h = dx_world / scale
    lo, hi = co.min(0) - 2.5 * h, co.max(0) + 2.5 * h
    ext = hi - lo
    h = max(h, float(ext.max()) / (max_dim - 1))
    dims = np.maximum(np.ceil(ext / h).astype(int) + 1, 2)
    sx, sy, sz = (int(d) for d in dims)
    xs = lo[0] + np.arange(sx) * h
    ys = lo[1] + np.arange(sy) * h
    zs = lo[2] + np.arange(sz) * h
    dist = np.empty((sz, sy, sx), np.float32)
    find = bvh.find_nearest
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            row = dist[k, j]
            for i, x in enumerate(xs):
                r = find(Vector((x, y, z)))
                row[i] = r[3] if r[3] is not None else 1e3
    inside = np.zeros((sz, sy, sx), bool)
    up = Vector((0.0, 0.0, 1.0))
    z0 = lo[2] - h
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            hits = []
            o = Vector((x + 1.37e-4 * h, y + 2.11e-4 * h, z0))
            for _ in range(64):
                loc, _n, _idx, _d = bvh.ray_cast(o, up)
                if loc is None:
                    break
                hits.append(loc.z)
                o = Vector((o.x, o.y, loc.z + 1e-5 * h + 1e-7))
            if len(hits) >= 2:
                cnt = np.searchsorted(np.array(hits), zs)
                inside[:, j, i] = (cnt % 2) == 1
    dist[inside] *= -1.0
    return SDF(dist, (float(lo[0]), float(lo[1]), float(lo[2])), float(h), scale, lo, hi)


def nearest_vertex_grid(ob, depsgraph, sdf):
    """Index of the nearest evaluated-mesh vertex for every SDF sample (same layout as sdf.data), and the
    vertex count, so per-vertex values (Aether Fields) can be looked up for particles inside the object."""
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    if nv == 0:
        return None, 0
    kd = KDTree(nv)
    for i, c in enumerate(co.reshape(nv, 3)):
        kd.insert(c, i)
    kd.balance()
    sx, sy, sz = sdf.dims
    h, (ox, oy, oz) = sdf.spacing, sdf.origin
    idx = np.empty((sz, sy, sx), np.int32)
    find = kd.find
    for k in range(sz):
        for j in range(sy):
            row = idx[k, j]
            for i in range(sx):
                row[i] = find(Vector((ox + i * h, oy + j * h, oz + k * h)))[1]
    return idx, nv


def sdf_cell_lookup(sdf, grid, minv, x):
    """Values of `grid` (shaped like sdf.data) at world points x through the world->local matrix minv."""
    M = minv.reshape(4, 4)
    loc = x @ M[:3, :3].T.astype(np.float32) + M[:3, 3].astype(np.float32)
    sx, sy, sz = sdf.dims
    i = np.clip(np.rint((loc[:, 0] - sdf.origin[0]) / sdf.spacing), 0, sx - 1).astype(np.int64)
    j = np.clip(np.rint((loc[:, 1] - sdf.origin[1]) / sdf.spacing), 0, sy - 1).astype(np.int64)
    k = np.clip(np.rint((loc[:, 2] - sdf.origin[2]) / sdf.spacing), 0, sz - 1).astype(np.int64)
    return grid[k, j, i]


# --------------------------------------------------------------------------- simulation

class FluidSim:
    def __init__(self, lo, hi, dx, open_mask=32, cap=200000, ww_cap=0):
        self.lib = kernel.load()
        self.dx = float(dx)
        dims = np.maximum(np.ceil((np.asarray(hi) - np.asarray(lo)) / dx - 1e-6).astype(int), 2)
        self.nx, self.ny, self.nz = (int(d) for d in dims)
        self.lo = np.asarray(lo, np.float64)
        nx, ny, nz = self.nx, self.ny, self.nz
        nc = nx * ny * nz
        f32 = lambda *s: np.zeros(s, np.float32)
        self.a = dict(
            u=f32(nz, ny, nx + 1), v=f32(nz, ny + 1, nx), w=f32(nz + 1, ny, nx),
            uo=f32(nz, ny, nx + 1), vo=f32(nz, ny + 1, nx), wo=f32(nz + 1, ny, nx),
            mu=f32(nz, ny, nx + 1), mv=f32(nz, ny + 1, nx), mw=f32(nz + 1, ny, nx),
            fu=np.zeros((nz, ny, nx + 1), np.uint8), fv=np.zeros((nz, ny + 1, nx), np.uint8),
            fw=np.zeros((nz + 1, ny, nx), np.uint8),
            solid=np.full((nz, ny, nx), SOLID_FAR, np.float32), sv=f32(nz, ny, nx, 3),
            flag=np.zeros((nz, ny, nx), np.uint8), occ=f32(nz, ny, nx))
        for k in ("p", "r", "z", "s", "q", "pre", "diag"):
            self.a[k] = np.zeros(nc, np.float64)
        g = kernel.Grid()
        g.nx, g.ny, g.nz, g.open = nx, ny, nz, int(open_mask)
        g.dx, g.ox, g.oy, g.oz = self.dx, *map(float, self.lo)
        ptype = dict(kernel.Grid._fields_)
        for k, arr in self.a.items():
            setattr(g, k, arr.ctypes.data_as(ptype[k]))
        self.g = g
        self.gp = ctypes.byref(g)
        self.x = np.zeros((cap, 3), np.float32)
        self.v = np.zeros((cap, 3), np.float32)
        self.T = np.ones(cap, np.float32)
        self.lock = np.zeros(cap, np.float32)
        self.n = 0
        self.freeze = -1e9
        self.visc_iters = 0
        self.ww_cap = int(ww_cap)
        self.wx = np.zeros((max(self.ww_cap, 1), 3), np.float32)
        self.wv = np.zeros((max(self.ww_cap, 1), 3), np.float32)
        self.wl = np.zeros(max(self.ww_cap, 1), np.float32)
        self.wt = np.zeros(max(self.ww_cap, 1), np.uint8)
        self.wn = 0
        self.seed = 1
        self.pcg_iters = 0

    @property
    def cells(self):
        return self.nx * self.ny * self.nz

    def _grow(self, need):
        if need <= len(self.x):
            return
        cap = max(need, int(len(self.x) * 1.6))
        for k in ("x", "v"):
            old = getattr(self, k)
            new = np.zeros((cap, 3), np.float32)
            new[:self.n] = old[:self.n]
            setattr(self, k, new)
        T = np.ones(cap, np.float32)
        T[:self.n] = self.T[:self.n]
        self.T = T
        lk = np.zeros(cap, np.float32)
        lk[:self.n] = self.lock[:self.n]
        self.lock = lk

    # ------------------------------------------------------------------ boundary objects
    def clear_solid(self):
        self.a["solid"].fill(SOLID_FAR)
        self.a["sv"].fill(0.0)

    def raster(self, sdf, minv_now, m_prev, dt):
        sx, sy, sz = sdf.dims
        self.lib.raster_collider(self.gp, fp(sdf.data), sx, sy, sz, sdf.spacing, *sdf.origin,
                                 dp(minv_now), dp(m_prev), sdf.scale, max(dt, 1e-6))

    def _cell_range(self, sdf, m_world):
        corners = np.array([[x, y, z, 1.0] for x in (sdf.lo[0], sdf.hi[0]) for y in (sdf.lo[1], sdf.hi[1])
                            for z in (sdf.lo[2], sdf.hi[2])])
        M = m_world.reshape(4, 4)
        w = (corners @ M.T)[:, :3]
        a = np.floor((w.min(0) - self.lo) / self.dx).astype(int)
        b = np.ceil((w.max(0) - self.lo) / self.dx).astype(int)
        hi = (self.nx, self.ny, self.nz)
        a = [int(np.clip(a[i], 0, hi[i])) for i in range(3)]
        b = [int(np.clip(b[i], 0, hi[i])) for i in range(3)]
        return a, b

    def emit(self, sdf, m_world, minv, vel, temp=1.0, lock=0.0):
        a, b = self._cell_range(sdf, m_world)
        cells = max(0, b[0] - a[0]) * max(0, b[1] - a[1]) * max(0, b[2] - a[2])
        if not cells:
            return 0
        self._grow(self.n + cells * 8)
        sx, sy, sz = sdf.dims
        self.seed += 1
        n0 = self.n
        self.n = self.lib.emit(self.gp, self.n, len(self.x), fp(self.x), fp(self.v), fp(sdf.data), sx, sy, sz,
                               sdf.spacing, *sdf.origin, dp(minv), float(vel[0]), float(vel[1]), float(vel[2]),
                               a[0], b[0], a[1], b[1], a[2], b[2], self.seed)
        self.T[n0:self.n] = temp
        self.lock[n0:self.n] = lock
        return self.n - n0

    def keep_new(self, n0, keep):
        """Drop particles n0.. whose `keep` flag is False (keep has length n - n0)."""
        idx = n0 + np.flatnonzero(keep)
        m = len(idx)
        for arr in (self.x, self.v, self.T, self.lock):
            arr[n0:n0 + m] = arr[idx]
        self.n = n0 + m

    # ------------------------------------------------------------------ stepping
    def max_speed(self):
        return self.lib.max_speed(self.n, fp(self.v)) if self.n else 0.0

    def mark(self):
        self.lib.mark(self.gp, self.n, fp(self.x))

    def step(self, dt, gravity, flip=0.95, iters=200, tol=1e-4, layers=4, cvisc=None, pflip=None, visc_iters=300):
        L = self.lib
        L.mark(self.gp, self.n, fp(self.x))
        L.p2g(self.gp, self.n, fp(self.x), fp(self.v), layers)
        L.forces(self.gp, dt, *gravity)
        if cvisc is not None:
            self.visc_iters = L.viscosity(self.gp, fp(cvisc), dt, visc_iters, 1e-3)
        self.pcg_iters = L.project(self.gp, iters, tol, layers)
        L.g2p(self.gp, self.n, fp(self.x), fp(self.v), flip, fp(pflip) if pflip is not None else None)
        self.n = L.advect(self.gp, self.n, fp(self.x), fp(self.v), fp(self.T), fp(self.lock), dt, self.freeze)

    # ------------------------------------------------------------------ viscosity, heat, melting
    def lin(self, x=None):
        x = self.x[:self.n] if x is None else x
        ijk = np.floor((x - self.lo) / self.dx).astype(np.int64)
        np.clip(ijk[:, 0], 0, self.nx - 1, out=ijk[:, 0])
        np.clip(ijk[:, 1], 0, self.ny - 1, out=ijk[:, 1])
        np.clip(ijk[:, 2], 0, self.nz - 1, out=ijk[:, 2])
        return ijk[:, 0] + self.nx * (ijk[:, 1] + self.ny * ijk[:, 2])

    def melt(self, Tm, soft):
        """Liquid fraction per particle: 0 frozen .. 1 melted."""
        t = np.clip((self.T[:self.n] - (Tm - soft)) / (2 * soft + 1e-9), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    def material_fields(self, nu_liquid, nu_solid, flip, Tm=0.5, soft=0.1, heat=False):
        """Per-cell viscosity (geometric mean of particles) and per-particle FLIP ratio."""
        if self.n == 0:
            return None, None
        if not heat:
            if nu_liquid <= 0:
                return None, None
            return np.full(self.cells, nu_liquid, np.float32), None
        m = self.melt(Tm, soft)
        lo_nu = math.log(max(nu_liquid, 1e-7))
        hi_nu = math.log(max(nu_solid, nu_liquid, 1e-7))
        lognu = hi_nu + (lo_nu - hi_nu) * m
        lin = self.lin()
        cnt = np.bincount(lin, minlength=self.cells)
        s = np.bincount(lin, lognu, minlength=self.cells)
        cv = np.full(self.cells, max(nu_liquid, 1e-7), np.float64)
        has = cnt > 0
        cv[has] = np.exp(s[has] / cnt[has])
        pflip = (flip * m * m).astype(np.float32)
        return cv.astype(np.float32), pflip

    def drop_frozen(self, dt, gravity):
        """Frozen material that rests on nothing (no collider, no closed domain floor) falls as one rigid piece,
        so a meltable object placed in the air lands before it melts. Call with only colliders rasterised."""
        n = self.n
        idx = np.nonzero(self.lock[:n] > 0.5)[0]
        if not len(idx):
            self.fall_v = np.zeros(3)
            return
        xs = self.x[idx]
        touch = self.a["solid"].ravel()[self.lin(xs)] < 0.75 * self.dx
        if not (self.g.open & 16):
            touch |= xs[:, 2] - self.lo[2] < 0.3 * self.dx
        if touch.any():
            self.fall_v = np.zeros(3)
            return
        self.fall_v = getattr(self, "fall_v", np.zeros(3)) + np.asarray(gravity, np.float64) * dt
        d = self.fall_v * dt
        step = float(np.linalg.norm(d))
        if step > 0.5 * self.dx:
            d *= 0.5 * self.dx / step
        if not (self.g.open & 16):
            d[2] = max(d[2], self.lo[2] + 0.25 * self.dx - float(xs[:, 2].min()))
        self.x[idx] += d.astype(np.float32)
        self.v[idx] = self.fall_v.astype(np.float32)

    def raster_frozen(self, freeze_T):
        """Particles colder than freeze_T stay put and act as a solid (phi -dx/2 inside, +dx/2 shell).
        A cold particle only locks when it is already locked, touches a collider or sits next to a locked
        cell, so drips that cool in flight keep falling and freeze where they land."""
        self.freeze = freeze_T
        n = self.n
        if n == 0:
            return
        cold = self.T[:n] < freeze_T
        if not cold.any():
            self.lock[:n] = 0
            return
        lin = self.lin()
        shp = (self.nz, self.ny, self.nx)
        held = cold & (self.lock[:n] > 0.5)
        near = np.zeros(self.cells, bool)
        near[lin[held]] = True
        n3 = near.reshape(shp)
        grown = n3.copy()
        grown[1:] |= n3[:-1]; grown[:-1] |= n3[1:]
        grown[:, 1:] |= n3[:, :-1]; grown[:, :-1] |= n3[:, 1:]
        grown[:, :, 1:] |= n3[:, :, :-1]; grown[:, :, :-1] |= n3[:, :, 1:]
        touch = self.a["solid"].ravel()[lin] < 1.5 * self.dx
        fz = cold & (held | grown.ravel()[lin] | touch)
        self.lock[:n] = fz
        if not fz.any():
            return
        cells = np.zeros(self.cells, bool)
        cells[lin[fz]] = True
        c3 = cells.reshape(shp)
        shell = np.zeros_like(c3)
        shell[1:] |= c3[:-1]; shell[:-1] |= c3[1:]
        shell[:, 1:] |= c3[:, :-1]; shell[:, :-1] |= c3[:, 1:]
        shell[:, :, 1:] |= c3[:, :, :-1]; shell[:, :, :-1] |= c3[:, :, 1:]
        sol = self.a["solid"]
        h = 0.5 * self.dx
        np.minimum(sol, np.where(shell, h, SOLID_FAR).astype(np.float32), out=sol)
        sol[c3] = -h
        self.a["sv"][c3] = 0.0

    def heat(self, dt, kappa, t_air, air_coupling, collider_mask, heater, max_iter=20):
        """Explicit heat diffusion on the grid; air and heaters are boundary temperatures; colliders insulate.
        Particle temperatures get the grid change (FLIP-style, keeps sub-cell detail)."""
        n = self.n
        if n == 0 or kappa <= 0:
            return
        lin = self.lin()
        nc = self.cells
        cnt = np.bincount(lin, minlength=nc)
        T0 = np.bincount(lin, self.T[:n], minlength=nc)
        liq = cnt > 0
        T0[liq] /= cnt[liq]
        shp = (self.nz, self.ny, self.nx)
        L3 = liq.reshape(shp)
        # boundary kinds on a padded grid: weight and value per cell
        W = np.full((self.nz + 2, self.ny + 2, self.nx + 2), 0.0)
        V = np.zeros_like(W)
        inner = (slice(1, -1),) * 3
        Wi = np.where(collider_mask.reshape(shp), 0.0, air_coupling)
        Vi = np.full(shp, t_air)
        if heater is not None:
            hm = ~np.isnan(heater.reshape(shp))
            Wi = np.where(hm, 1.0, Wi)
            Vi = np.where(hm, np.nan_to_num(heater.reshape(shp)), Vi)
        Wi = np.where(L3, 1.0, Wi)
        W[inner] = Wi
        V[inner] = Vi
        o = self.g.open
        sides = ((0, 0, 1), (0, -1, 2), (1, 0, 4), (1, -1, 8), (2, 0, 16), (2, -1, 32))
        for ax, idx, bit in sides:
            if o & bit:
                sl = [slice(1, -1)] * 3
                sl[2 - ax] = idx
                W[tuple(sl)] = air_coupling
                V[tuple(sl)] = t_air
        beta_total = kappa * dt / (self.dx * self.dx)
        steps = int(min(max_iter, max(1, math.ceil(beta_total / 0.16))))
        beta = min(beta_total / steps, 0.16)
        Tp = V.copy()
        T = T0.reshape(shp).copy()
        nbr = ((slice(0, -2), slice(1, -1), slice(1, -1)), (slice(2, None), slice(1, -1), slice(1, -1)),
               (slice(1, -1), slice(0, -2), slice(1, -1)), (slice(1, -1), slice(2, None), slice(1, -1)),
               (slice(1, -1), slice(1, -1), slice(0, -2)), (slice(1, -1), slice(1, -1), slice(2, None)))
        for _ in range(steps):
            Tp[inner][L3] = T[L3]
            lap = np.zeros(shp)
            for s in nbr:
                lap += W[s] * (Tp[s] - T)
            T = np.where(L3, T + beta * lap, T)
        dT = (T.ravel() - T0)
        self.T[:n] += dT[lin].astype(np.float32)

    def blow(self, wind_vel, dt, spray_drag):
        """Scene wind: sea-surface shear stress (drag coefficient 1.3e-3) on the liquid's free surface layer,
        and the spray's own drag pulling it toward the moving air instead of still air."""
        w = np.asarray(wind_vel, np.float32)
        n = self.n
        if n:
            f = self.a["flag"]
            air = f == 0
            surf = np.zeros_like(air)
            surf[:-1] |= air[1:]
            surf[1:] |= air[:-1]
            surf[:, :-1] |= air[:, 1:]
            surf[:, 1:] |= air[:, :-1]
            surf[:, :, :-1] |= air[:, :, 1:]
            surf[:, :, 1:] |= air[:, :, :-1]
            surf &= f == 1
            sel = surf.ravel()[self.lin()]
            if sel.any():
                dv = w - self.v[:n][sel]
                a = 1.204 * 1.3e-3 * np.linalg.norm(dv, axis=1)[:, None] * dv / (1000.0 * self.dx)
                self.v[:n][sel] += (a * dt).astype(np.float32)
        if self.wn and spray_drag > 0:
            spray = self.wt[:self.wn] == 0
            self.wv[:self.wn][spray] += np.float32(min(1.0, spray_drag * dt)) * w

    def whitewater(self, params):
        if self.ww_cap <= 0:
            return
        self.seed += 1
        P = np.ascontiguousarray(params, np.float64)
        self.wn = self.lib.whitewater(self.gp, dp(P), self.wn, self.ww_cap, fp(self.wx), fp(self.wv), fp(self.wl),
                                      u8(self.wt), self.seed)

    # ------------------------------------------------------------------ surface
    def surface(self, detail=2, radius=0.8, kernel_r=2.0, pad=3, scalar=None):
        """Level set + velocity (+ optional per-particle scalar) on a tight grid around the particles;
        returns (phi, vel, origin, spacing, scalar_grid)."""
        dxs = self.dx / max(1, int(detail))
        spacing = 0.5 * self.dx
        r, R = radius * spacing, kernel_r * spacing
        if self.n == 0:
            return None
        P = self.x[:self.n]
        lo = np.floor((P.min(0) - R) / dxs - pad) * dxs
        hi = np.ceil((P.max(0) + R) / dxs + pad) * dxs
        dims = np.maximum(np.round((hi - lo) / dxs).astype(int) + 1, 2)
        sx, sy, sz = (int(d) for d in dims)
        phi = np.empty((sx, sy, sz), np.float32)
        vel = np.empty((sx, sy, sz, 3), np.float32)
        acc = np.empty(sx * sy * sz * 8, np.float32)
        sc = None
        if scalar is not None:
            scalar = np.ascontiguousarray(scalar, np.float32)
            sc = np.empty((sx, sy, sz), np.float32)
        self.lib.levelset(self.n, fp(self.x), fp(self.v), sx, sy, sz, dxs, float(lo[0]), float(lo[1]), float(lo[2]),
                          r, R, fp(phi), fp(vel), fp(acc), fp(scalar) if sc is not None else None,
                          fp(sc) if sc is not None else None)
        return phi, vel, lo, dxs, sc


def _shell(inside, width):
    """Inside voxels within `width` (6-connected) steps of an outside voxel."""
    core = inside.copy()
    for _ in range(width):
        e = core.copy()
        e[1:] &= core[:-1]; e[:-1] &= core[1:]
        e[:, 1:] &= core[:, :-1]; e[:, :-1] &= core[:, 1:]
        e[:, :, 1:] &= core[:, :, :-1]; e[:, :, :-1] &= core[:, :, 1:]
        e[0] = e[-1] = False
        e[:, 0] = e[:, -1] = False
        e[:, :, 0] = e[:, :, -1] = False
        core = e
    return inside & ~core


def write_vdb(path, surf, band, scalar_name="solid"):
    import openvdb as vdb

    def xf(lo, dxs):
        t = vdb.createLinearTransform(float(dxs))
        t.postTranslate(tuple(float(c) for c in lo))
        return t

    s = vdb.FloatGrid(float(band))
    s.name = "surface"
    s.gridClass = vdb.GridClass.LEVEL_SET
    v = vdb.Vec3SGrid((0.0, 0.0, 0.0))
    v.name = "velocity"
    grids = [s, v]
    if surf is not None:
        phi, vel, lo, dxs, sc = surf
        # beyond a two-voxel shell the interior is set to exactly -band so prune() folds it into tiles
        keep = _shell(phi < 0, 2) | (phi >= 0)
        phi = np.where(keep, phi, np.float32(-band))
        active = keep & (phi < band)
        vel = np.where(active[..., None], vel, np.float32(0))
        s.transform = xf(lo, dxs)
        s.copyFromArray(phi, tolerance=float(band) * 1e-3)
        v.transform = xf(lo, dxs)
        v.copyFromArray(vel, tolerance=(1e-3, 1e-3, 1e-3))
        s.prune()
        if sc is not None:
            g = vdb.FloatGrid(0.0)
            g.name = scalar_name
            g.transform = xf(lo, dxs)
            g.copyFromArray(np.where(active, sc, np.float32(0)), tolerance=1e-3)
            grids.append(g)
    vdb.write(path, grids=grids)


def lerp_mat(a, b, t):
    return np.ascontiguousarray(a + (b - a) * t)


def inv(m):
    return np.ascontiguousarray(np.linalg.inv(m.reshape(4, 4)).ravel())


def substeps(vmax, dx, dt_frame, cfl, min_sub, max_sub):
    n = math.ceil(max(vmax, 1e-6) * dt_frame / (cfl * dx))
    return int(min(max(n, min_sub), max_sub))
