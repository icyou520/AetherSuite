"""Unified XPBD point/constraint solver (Aether Weaver): cloth, balloons, softbodies, hair, grains, rigid pieces.

All objects share one point table and one constraint table, so everything collides with everything."""

from collections import defaultdict

import numpy as np

from . import air, wind
from .kernel import dp, fp, hash_size, ip, load, u8

STRETCH, BEND, STRUT, GLUE = 0, 1, 2, 3
GEO_SLACK = 2.5
BIG = 1 << 31
COLOR_MIN = 40000  # constraint count above which distance rows are solved graph-coloured in parallel


def _h01(keys):
    x = (keys.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (x & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


class Obj:
    """One simulated object. kind: CLOTH, BALLOON, SOFTBODY, HAIR, GRAINS, RIGID."""

    def __init__(self, kind, **kw):
        self.kind = kind
        self.tris = None          # (T, 3) global point indices (surface kinds)
        self.tri_src = None       # (T,) source triangle id (UV / material lookup)
        self.edges = None         # hair edges (global)
        self.broken = set()       # torn orig pairs (cloth / balloon)
        self.topo = 0
        self.pressure = 0.0       # inflation factor (0 = off)
        self.V0 = 0.0
        self.lam_p = np.zeros(1)
        self.popped = False
        self.pieces = None        # rigid: piece id per point (global array slice)
        self.spread = None        # Spread instance over this object's original points
        self.effect = "NONE"
        self.rest_scale = 1.0     # animatable rest-length multiplier (shrink / grow)
        self.stiff_w = None       # per original point stiffness weight (painted), None = uniform
        self.stiff_min = 1.0      # stiffness scale where the painted weight is 0
        self.mass_scale = 1.0     # collision-only mass multiplier (layering: heavier wins contacts)
        self.damp = 0.0           # extra per-object velocity damping (1/s)
        self.fluid = None         # dict(h, rho0, eps, tens, visc) for FLUID objects
        self.shape = 0.0          # softbody shape-match stiffness per iteration
        self.gas = None           # fill-gas density (kg/m³) of a pressurised shell, None = no buoyancy
        self.__dict__.update(kw)


class Collider:
    def __init__(self, sdf, mode, friction, thickness, ob):
        self.sdf, self.mode, self.friction, self.thickness, self.ob = sdf, mode, friction, thickness, ob
        self.M = self.Mprev = self.Minv = None


class Weaver:
    def __init__(self):
        self.lib = load()
        z3 = np.zeros((0, 3), np.float32)
        self.x, self.xp, self.v, self.R = z3.copy(), z3.copy(), z3.copy(), z3.copy()
        self.mass = np.zeros(0, np.float64)
        self.rad = np.zeros(0, np.float32)
        self.fric = np.zeros(0, np.float32)
        self.group = np.zeros(0, np.int32)
        self.part = np.zeros(0, np.int32)
        self.orig = np.zeros(0, np.int32)
        self.kin = np.zeros(0, bool)      # per original point
        self.objs = []
        self.selfc = []
        self.coh = []
        self.C = None
        self.n0 = 0
        self.torn = 0
        self.broken_glue = 0
        self.time = 0.0

    # ------------------------------------------------------------------ building

    @property
    def n(self):
        return len(self.x)

    def add_points(self, P, mass, rad, fric, gid, part=None):
        k = len(P)
        start = self.n
        P = np.asarray(P, np.float32)
        self.x = np.ascontiguousarray(np.concatenate([self.x, P]))
        self.xp = self.x.copy()
        self.v = np.ascontiguousarray(np.concatenate([self.v, np.zeros_like(P)]))
        self.R = np.ascontiguousarray(np.concatenate([self.R, P]))
        self.mass = np.concatenate([self.mass, np.broadcast_to(mass, k).astype(np.float64)])
        self.rad = np.concatenate([self.rad, np.broadcast_to(rad, k).astype(np.float32)])
        self.fric = np.concatenate([self.fric, np.broadcast_to(fric, k).astype(np.float32)])
        self.group = np.concatenate([self.group, np.full(k, gid, np.int32)])
        base = int(self.part.max()) + 1 if len(self.part) else 0
        pr = np.zeros(k, np.int32) if part is None else np.asarray(part, np.int32)
        self.part = np.concatenate([self.part, (base + pr).astype(np.int32)])
        self.orig = np.concatenate([self.orig, np.arange(start, start + k, dtype=np.int32)])
        self.kin = np.concatenate([self.kin, np.zeros(k, bool)])
        self.n0 = self.n
        return np.arange(start, start + k)

    def add_object(self, o, selfc=True, cohesion=0.0):
        o.gid = len(self.objs)
        self.objs.append(o)
        self.selfc.append(bool(selfc))
        self.coh.append(float(cohesion))
        return o

    def _empty_C(self):
        return dict(i=np.zeros((0, 2), np.int32), L0=np.zeros(0, np.float32), comp0=np.zeros(0, np.float32),
                    cmul=np.zeros(0, np.float32), brk=np.zeros(0, np.float32), pthr=np.zeros(0, np.float32),
                    prate=np.zeros(0, np.float32), kind=np.zeros(0, np.int8), obj=np.zeros(0, np.int32))

    def add_constraints(self, o, kind, pairs, comp, cmul=1.0, brk=0.0, pthr=0.0, prate=0.0, L0=None):
        pairs = np.asarray(pairs, np.int32).reshape(-1, 2)
        if not len(pairs):
            return
        if L0 is None:
            L0 = np.linalg.norm(self.R[pairs[:, 0]] - self.R[pairs[:, 1]], axis=1)
        m = len(pairs)
        if o.stiff_w is not None and kind != GLUE:
            wv = 0.5 * (o.stiff_w[self.orig[pairs[:, 0]] - o.p0] + o.stiff_w[self.orig[pairs[:, 1]] - o.p0])
            comp = np.broadcast_to(comp, m) / np.maximum(o.stiff_min + (1.0 - o.stiff_min) * wv, 1e-4)
        new = dict(i=pairs, L0=np.asarray(L0, np.float32), comp0=np.broadcast_to(comp, m).astype(np.float32),
                   cmul=np.broadcast_to(cmul, m).astype(np.float32), brk=np.broadcast_to(brk, m).astype(np.float32),
                   pthr=np.broadcast_to(pthr, m).astype(np.float32), prate=np.broadcast_to(prate, m).astype(np.float32),
                   kind=np.full(m, kind, np.int8), obj=np.full(m, o.gid, np.int32))
        C = self.C or self._empty_C()
        self.C = {k: np.ascontiguousarray(np.concatenate([C[k], new[k]])) for k in C}

    def _drop(self, mask):
        keep = ~mask
        self.C = {k: np.ascontiguousarray(v[keep]) for k, v in self.C.items()}

    # ------------------------------------------------------------------ surface topology (cloth tearing)

    def cloth_constraints(self, o):
        """(Re)build stretch + bend rows of a cloth/balloon/softbody object from its triangles."""
        if self.C is not None:
            self._drop((self.C["obj"] == o.gid) & ((self.C["kind"] == STRETCH) | (self.C["kind"] == BEND)))
        t = o.tris
        n = self.n
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
        opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        es = np.sort(e, 1)
        key = es[:, 0] * n + es[:, 1]
        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        E = np.stack([uniq // n, uniq % n], 1).astype(np.int32)
        oa, ob_ = self.orig[E[:, 0]], self.orig[E[:, 1]]
        okey = np.minimum(oa, ob_).astype(np.int64) * BIG + np.maximum(oa, ob_)
        broken = np.isin(okey, np.fromiter(o.broken, np.int64, len(o.broken))) if o.broken else np.zeros(len(E), bool)
        interior = cnt == 2
        brk = np.zeros(len(E), np.float32)
        if o.tear:
            weak = np.maximum(o.weak[oa - o.p0], o.weak[ob_ - o.p0]) if o.weak is not None else 0.0
            thr = o.tear_strain * (1.0 + o.tear_var * (_h01(okey) * 2 - 1)) * (1.0 - 0.6 * weak)
            # sliver edges (remesh / triangulation leftovers) reach huge strains from tiny wobbles: never seed tears
            el = np.linalg.norm(self.R[E[:, 0]] - self.R[E[:, 1]], axis=1)
            sliver = el < 0.25 * float(np.median(el)) if len(el) else np.zeros(0, bool)
            brk = np.where(interior & ~broken & ~sliver, thr, 0.0).astype(np.float32)
        self.add_constraints(o, STRETCH, E, 1.0 / o.stretch, cmul=o.compress, brk=brk, pthr=o.plastic_thr,
                             prate=o.plastic_rate)
        order = np.argsort(inv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        sel = np.nonzero(interior & ~broken)[0]
        a = opp[order[starts[sel]]]
        b = opp[order[starts[sel] + 1]]
        ok = a != b
        if ok.any():
            self.add_constraints(o, BEND, np.stack([a[ok], b[ok]], 1), 1.0 / max(o.bend, 1e-6), cmul=1.0,
                                 pthr=o.plastic_thr, prate=o.plastic_rate)
        o.edge_okey = okey
        o.topo += 1

    def _append_copies(self, src):
        src = np.asarray(src, np.int64)
        for name in ("x", "xp", "v", "R"):
            setattr(self, name, np.ascontiguousarray(np.concatenate([getattr(self, name), getattr(self, name)[src]])))
        for name in ("mass", "rad", "fric", "group", "part", "orig"):
            setattr(self, name, np.concatenate([getattr(self, name), getattr(self, name)[src]]))

    def _split(self, o, verts):
        t = o.tris
        orig = self.orig.tolist()
        rows, cols = np.nonzero(np.isin(t, verts))
        fans = defaultdict(list)
        for r, c in zip(rows.tolist(), cols.tolist()):
            fans[int(t[r, c])].append(r)
        new = []
        for v, tl in fans.items():
            if len(tl) < 2:
                continue
            ov = orig[v]
            parent = {f: f for f in tl}

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            km = defaultdict(list)
            for f in tl:
                for k in t[f].tolist():
                    if k != v:
                        km[k].append(f)
            for k, fs in km.items():
                if len(fs) == 2:
                    ok_ = orig[k]
                    if min(ov, ok_) * BIG + max(ov, ok_) not in o.broken:
                        ra, rb = find(fs[0]), find(fs[1])
                        if ra != rb:
                            parent[ra] = rb
            groups = defaultdict(list)
            for f in tl:
                groups[find(f)].append(f)
            for g in list(groups.values())[1:]:
                nv = self.n + len(new)
                new.append(v)
                orig.append(ov)
                for f in g:
                    row = t[f]
                    row[row == v] = nv
        if new:
            self._append_copies(new)
            # masses of split copies: share the source's mass by triangle area
            self._remass(o)

    def _remass(self, o):
        t = o.tris
        a, b, c = (self.R[t[:, k]] for k in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        used = np.unique(t)
        m = np.zeros(self.n)
        np.add.at(m, t.ravel(), np.repeat(area * o.density / 3.0, 3))
        self.mass[used] = np.maximum(m[used], 1e-7)

    def tear(self, o, rows):
        okeys = None
        i = self.C["i"][rows]
        oa, ob_ = self.orig[i[:, 0]], self.orig[i[:, 1]]
        okeys = np.minimum(oa, ob_).astype(np.int64) * BIG + np.maximum(oa, ob_)
        o.broken.update(okeys.tolist())
        self.torn += len(rows)
        self._split(o, np.unique(i.ravel()))
        self.cloth_constraints(o)
        if o.pressure > 0 and not o.popped:
            o.popped = True
            o.shred = True

    def burn_tris(self, o, s_orig):
        """Delete triangles whose three corners are fully spread (burnt holes)."""
        sv = s_orig[self.orig[o.tris]]
        gone = (sv >= 1.0).all(1)
        if gone.any():
            o.tris = np.ascontiguousarray(o.tris[~gone])
            o.tri_src = o.tri_src[~gone]
            self.cloth_constraints(o)
            if o.pressure > 0:
                o.popped = True
            return int(gone.sum())
        return 0

    # ------------------------------------------------------------------ rigid pieces (shape matching)

    def setup_rigid(self, o, idx, pieces, stiffness=1.0):
        o.r_idx = np.asarray(idx, np.int64)
        o.r_piece = np.unique(pieces, return_inverse=True)[1]
        o.r_np = int(o.r_piece.max()) + 1
        m = self.mass[o.r_idx]
        o.r_m = m
        M = np.bincount(o.r_piece, m, o.r_np)
        o.r_M = M
        c0 = np.stack([np.bincount(o.r_piece, m * self.R[o.r_idx, k], o.r_np) for k in range(3)], 1) / M[:, None]
        o.r_q = self.R[o.r_idx] - c0[o.r_piece]
        o.r_stiff = stiffness

    def setup_fluid(self, o, h, tension, viscosity, eps=1.0):
        """Rest density from the initial packing (interior particles), workspaces for the slice o.p0..p0+n."""
        n = o.n_orig
        sl = self.x[o.p0:o.p0 + n]
        nb = hash_size(n)
        f = dict(h=h, tens=tension, visc=viscosity, nb=nb, cs=np.zeros(nb + 1, np.int32), order=np.zeros(n, np.int32),
                 pc=np.zeros(n, np.int32), lam=np.zeros(n, np.float32), dx=np.zeros(3 * n, np.float32))
        rho = np.zeros(n, np.float32)
        self.lib.pbf_density(n, fp(np.ascontiguousarray(sl)), h, fp(rho), nb, ip(f["cs"]), ip(f["order"]), ip(f["pc"]))
        f["rho0"] = float(np.percentile(rho, 90)) if n else 1.0
        f["eps"] = eps / (h * h)
        o.fluid = f

    def _fluid_pass(self, o, w):
        f, n = o.fluid, o.n_orig
        xs = self.x[o.p0:o.p0 + n]
        self.lib.pbf(n, fp(xs), fp(w[o.p0:o.p0 + n]), f["h"], f["rho0"], f["eps"], f["tens"], f["nb"], ip(f["cs"]),
                     ip(f["order"]), ip(f["pc"]), fp(f["lam"]), fp(f["dx"]))

    def shape_match(self, o):
        idx, pc, n = o.r_idx, o.r_piece, o.r_np
        x = self.x[idx].astype(np.float64)
        m = o.r_m
        c = np.stack([np.bincount(pc, m * x[:, k], n) for k in range(3)], 1) / o.r_M[:, None]
        p = x - c[pc]
        A = np.zeros((n, 3, 3))
        np.add.at(A, pc, (m[:, None, None] * p[:, :, None] * o.r_q[:, None, :]))
        U, _S, Vt = np.linalg.svd(A)
        d = np.sign(np.linalg.det(U @ Vt))
        U[:, :, 2] *= d[:, None]
        Rm = U @ Vt
        goal = np.einsum("pij,pj->pi", Rm[pc], o.r_q) + c[pc]
        free = self.mass_w[idx] > 0
        self.x[idx[free]] += (o.r_stiff * (goal[free] - x[free])).astype(np.float32)

    # ------------------------------------------------------------------ dynamics

    def finalize(self):
        if self.C is None:
            self.C = self._empty_C()
        self.update_w()

    def update_w(self):
        w = (1.0 / np.maximum(self.mass, 1e-9)).astype(np.float32)
        w[self.kin[self.orig]] = 0.0
        self.mass_w = w
        ms = np.array([o.mass_scale for o in self.objs], np.float32)
        self.mass_wc = np.ascontiguousarray(w / ms[self.group]) if len(ms) and (ms != 1).any() else w

    def drape_rest(self):
        """The current (draped / settled) shape becomes the rest shape."""
        self.R = np.ascontiguousarray(self.x.copy())
        C = self.C
        if len(C["L0"]):
            keep = C["kind"] != GLUE
            cur = np.linalg.norm(self.x[C["i"][:, 0]] - self.x[C["i"][:, 1]], axis=1).astype(np.float32)
            C["L0"][keep] = cur[keep]
        for o in self.objs:
            if getattr(o, "r_idx", None) is not None:
                self.setup_rigid(o, o.r_idx, o.r_piece, o.r_stiff)
            if o.V0 > 0 and o.tris is not None and len(o.tris):
                a, b, c = (self.x[o.tris[:, k]].astype(np.float64) for k in range(3))
                o.V0 = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)) / max(o.pressure, 1e-6)

    def set_kinematic(self, kin):
        if not np.array_equal(kin, self.kin):
            self.kin = kin.copy()
            self.update_w()

    def spread_values(self):
        s = np.zeros(self.n0, np.float32)
        for o in self.objs:
            if o.spread is not None:
                s[o.p0:o.p0 + o.n_orig] = o.spread.value(self.time)
        return s

    def effects(self, s):
        """Per-constraint compliance / plasticity / crack mask after spread effects (s: spread per orig point)."""
        C = self.C
        comp, pthr, prate = C["comp0"].copy(), C["pthr"].copy(), C["prate"].copy()
        crack = np.zeros(len(comp), bool)
        if len(comp):
            m = np.maximum(s[self.orig[C["i"][:, 0]]], s[self.orig[C["i"][:, 1]]])
            for o in self.objs:
                if o.spread is None:
                    continue
                rows = C["obj"] == o.gid
                mo = m[rows]
                if o.effect == "MELT":
                    comp[rows] *= (1.0 + (o.melt_soft - 1.0) * mo ** 2).astype(np.float32)
                    pthr[rows] *= (1.0 - mo).astype(np.float32)
                    prate[rows] += (o.melt_flow * mo).astype(np.float32)
                elif o.effect == "CRACK":
                    crack[rows] = (mo >= o.crack_at) & (C["kind"][rows] != BEND)
        return dict(comp=comp, pthr=pthr, prate=prate, crack=crack)

    def _coloring(self):
        """Constraint colouring for the parallel distance solve, rebuilt whenever the table is replaced."""
        idx = self.C["i"]
        cache = getattr(self, "_colors", None)
        if cache is None or cache[0] is not idx:
            nc = len(idx)
            order = np.empty(nc, np.int32)
            cstart = np.zeros(65, np.int32)
            ncol = self.lib.color_constraints(nc, ip(idx), self.n, ip(order), ip(cstart))
            cache = (idx, order, cstart, ncol)
            self._colors = cache
        return cache[1:]

    def step(self, dt, gravity, damping, iters, colliders, ground, wind, targets, thickness, max_tears,
             effects, max_speed=80.0, soft=None, sleep=0.0):
        L = self.lib
        n = self.n
        w = self.mass_w
        wc = self.mass_wc
        C = self.C
        gassed = [o for o in self.objs if o.gas is not None and not o.popped and o.tris is not None and len(o.tris)]
        v_pre = {o.gid: self.v[self.group == o.gid].copy() for o in gassed}
        if wind is not None:
            k = np.array([*wind["vel"], wind["drag"], wind["lift"], wind["gust"], wind["freq"], self.time], np.float64)
            wv = np.asarray(wind["vel"], np.float64)
            for o in self.objs:
                if o.tris is not None and o.kind in ("CLOTH", "BALLOON") and len(o.tris):
                    L.aero(len(o.tris), ip(o.tris), fp(self.x), fp(self.v), fp(w), dp(k), dt)
                elif o.kind not in ("CLOTH", "BALLOON") and wv.any():
                    self._body_drag(o, wv, wind["gust"], dt)
        for o in gassed:
            self._buoyancy(o, v_pre[o.gid], gravity, dt, wind is None)
        L.predict(n, fp(self.x), fp(self.xp), fp(self.v), fp(w), *gravity, dt, damping)
        if targets is not None:
            self.x[targets[0]] = targets[1]
        comp = effects["comp"]
        prs = [o for o in self.objs if o.pressure > 0 and not o.popped and o.tris is not None and len(o.tris)]
        for o in prs:
            o.lam_p[:] = 0
        grad = np.zeros(3 * n) if prs else None
        lam = np.zeros(len(C["L0"]), np.float32)
        L0 = C["L0"]
        rs = np.array([o.rest_scale for o in self.objs], np.float32)
        if len(L0) and (rs != 1).any():
            L0 = np.ascontiguousarray(L0 * np.where(C["kind"] == GLUE, 1.0, rs[C["obj"]]).astype(np.float32))
        rigid = [o for o in self.objs if getattr(o, "r_idx", None) is not None]
        fluids = [o for o in self.objs if o.fluid is not None]
        pts = any(self.selfc) or len(self.objs) > 1
        if pts:
            nb = hash_size(n)
            cs = np.zeros(nb + 1, np.int32)
            order = np.zeros(n, np.int32)
            pc = np.zeros(n, np.int32)
            group = np.ascontiguousarray(self.group)
            selfc = np.array(self.selfc, np.uint8)
            coh = np.array(self.coh, np.float32)
            cell = float(2.0 * self.rad.max() * 1.3) if n else 0.1
        colors = self._coloring() if len(lam) >= COLOR_MIN else None
        for it in range(iters):
            if colors is not None:
                L.distance_colored(len(lam), ip(C["i"]), fp(L0), fp(comp), fp(C["cmul"]), fp(self.x), fp(w), dt,
                                   fp(lam), ip(colors[0]), ip(colors[1]), colors[2])
            elif len(lam):
                L.distance(len(lam), ip(C["i"]), fp(L0), fp(comp), fp(C["cmul"]), fp(self.x), fp(w), dt, fp(lam))
            if soft is not None:
                si, sp, sk = soft
                self.x[si] += (sk[:, None] * (sp - self.x[si])).astype(np.float32)
            for o in fluids:
                self._fluid_pass(o, w)
            for o in prs:
                L.pressure(len(o.tris), ip(o.tris), fp(self.x), fp(w), o.V0 * o.pressure, o.p_comp, dt,
                           dp(o.lam_p), dp(grad))
            for o in rigid:
                self.shape_match(o)
            if pts and (it % 2 == 0 or fluids):
                L.collide_points(n, fp(self.x), fp(self.xp), fp(wc), fp(self.rad), ip(group), ip(self.part), u8(selfc),
                                 fp(self.R),
                                 1.6, fp(self.fric), fp(coh), 0.25, cell, nb, ip(cs), ip(order), ip(pc))
            for c in colliders:
                if c.mode == "CUT":
                    continue
                g = c.sdf
                sx, sy, sz = g.dims
                L.collide_sdf(n, fp(self.x), fp(self.xp), fp(w), fp(self.rad), None, fp(g.data), sx, sy, sz,
                              g.spacing, *g.origin, dp(c.Minv), dp(c.M), dp(c.Mprev), g.scale,
                              c.thickness + thickness, c.friction)
            if ground is not None:
                L.ground(n, fp(self.x), fp(self.xp), fp(w), fp(self.rad), ground[0], thickness, ground[1])
        for o in rigid:
            self.shape_match(o)
        L.velocities(n, fp(self.x), fp(self.xp), fp(self.v), fp(w), dt, max_speed)
        for o in fluids:
            f = o.fluid
            if f["visc"] > 0:
                sl = slice(o.p0, o.p0 + o.n_orig)
                L.xsph(o.n_orig, fp(self.x[sl]), fp(self.v[sl]), f["h"], f["visc"], f["nb"], ip(f["cs"]),
                       ip(f["order"]), ip(f["pc"]), fp(f["dx"]))
        damped = [o for o in self.objs if o.damp > 0]
        if damped:
            dk = np.array([np.exp(-o.damp * dt) for o in self.objs], np.float32)
            dk[[o.gid for o in self.objs if o.damp <= 0]] = 1.0
            self.v *= dk[self.group][:, None]
        if sleep > 0:
            sp_ = np.einsum("ij,ij->i", self.v, self.v)
            self.v[sp_ < sleep * sleep] = 0.0
        for o in self.objs:
            if o.popped and o.kind == "BALLOON":
                # shredded rubber is nearly massless: air drag eats the recoil within a few frames
                sel = (self.orig >= o.p0) & (self.orig < o.p0 + o.n_orig)
                vs = self.v[sel] * np.float32(np.exp(-14.0 * dt))
                sp = np.linalg.norm(vs, axis=1, keepdims=True)
                self.v[sel] = vs * np.minimum(1.0, 4.0 / np.maximum(sp, 1e-9)).astype(np.float32)
        self.time += dt
        if not len(lam):
            return
        # plasticity: rest lengths creep toward the current length past a strain threshold
        cur = np.zeros(len(lam), np.float32)
        L.strain(len(lam), ip(C["i"]), fp(L0), fp(self.x), fp(cur))
        for o in self.objs:
            if getattr(o, "shred", False):
                # a popped balloon: stored stretch rips through the rubber
                rows = (C["obj"] == o.gid) & (C["kind"] == STRETCH) & (C["brk"] > 0)
                C["brk"][rows] = np.maximum(0.02, 0.45 * cur[rows])
                o.shred = False
        pthr, prate = effects["pthr"], effects["prate"]
        pl = (prate > 0) & (np.abs(cur) > pthr)
        if pl.any():
            f = np.minimum(1.0, prate[pl] * dt)
            C["L0"][pl] *= (1.0 + cur[pl] * f).astype(np.float32)
        # breaking: tension-equivalent strain or gross stretch past the per-constraint threshold
        brk = C["brk"]
        cand = np.zeros(len(lam), bool)
        has = brk > 0
        if has.any():
            force = -lam * comp / (dt * dt * np.maximum(L0, 1e-9))
            eff = np.maximum(force, cur / GEO_SLACK)
            cand = has & (eff > brk)
        cand |= effects["crack"]
        cand |= self._blade_cuts(colliders, thickness)
        if not cand.any():
            return
        rows = np.nonzero(cand)[0]
        if len(rows) > max_tears:
            rows = rows[np.argsort(-(cur[rows]))[:max_tears]]
        tear_objs = defaultdict(list)
        drop = np.zeros(len(lam), bool)
        for r in rows.tolist():
            o = self.objs[C["obj"][r]]
            if C["kind"][r] == STRETCH and o.kind in ("CLOTH", "BALLOON"):
                tear_objs[o.gid].append(r)
            elif C["kind"][r] != BEND:
                drop[r] = True
        if drop.any():
            self.broken_glue += int((drop & (C["kind"] == GLUE)).sum())
            self._drop(drop)
            # rows of cloth tears index the pre-drop table; remap
            keep_idx = np.cumsum(~drop) - 1
            tear_objs = {g: [int(keep_idx[r]) for r in rs] for g, rs in tear_objs.items()}
        for g, rs in tear_objs.items():
            self.tear(self.objs[g], np.array(rs))
        self.update_w()

    def _body_drag(self, o, wind_vel, gust, dt):
        """Whole-body quadratic air drag toward the wind for volume kinds (softbody, grains, hair, liquid, rigid):
        frontal area is the bounding box projected across the relative wind, hair counts as porous."""
        sel = np.nonzero((self.group == o.gid) & (self.mass_w > 0))[0]
        if len(sel) < 2:
            return
        m = self.mass[sel].astype(np.float64)
        M = float(m.sum())
        x = self.x[sel]
        dx, dy, dz = np.maximum(x.max(0) - x.min(0), 1e-3).astype(np.float64)
        vcom = (self.v[sel].astype(np.float64) * m[:, None]).sum(0) / M
        rel = vcom - wind.gusty(wind_vel, gust, self.time, o.gid)
        sp = np.linalg.norm(rel)
        if sp < 1e-6:
            return
        r = np.abs(rel) / sp
        area = (r[0] * dy * dz + r[1] * dx * dz + r[2] * dx * dy) * np.pi / 4
        V = dx * dy * dz * np.pi / 6
        if o.kind == "HAIR":
            area *= 0.3
        elif o.kind == "SOFTBODY":
            M = max(M, 1000.0 * V)  # shell softbodies carry surface mass only; the filled body weighs like water
        self.v[sel] += (air.drag(V, M, rel, area) * dt).astype(np.float32)

    def _buoyancy(self, o, v_pre, gravity, dt, own_drag):
        """Gas-filled shell: buoyancy, fill-gas mass and added air mass replace plain gravity on the skin.
        Surface drag already applied by `aero` moved only the skin, so its share is rescaled to the full inertia."""
        idx = np.nonzero(self.group == o.gid)[0]
        free = self.mass_w[idx] > 0
        sel = idx[free]
        if not len(sel):
            return
        m = self.mass[sel][:, None]
        Ms = float(m.sum())
        a, b, c = (self.x[o.tris[:, k]].astype(np.float64) for k in range(3))
        V = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))
        v_aero = (self.v[sel] * m).sum(0) / Ms
        dv_aero = v_aero - (v_pre[free] * m).sum(0) / Ms
        acc = air.accel(gravity, Ms, V, o.gas, v_aero if own_drag else None)
        share = Ms / (Ms + (o.gas + 0.5 * air.AIR) * V)
        g = np.asarray(gravity, np.float64)
        self.v[sel] += ((acc - g) * dt + (share - 1.0) * dv_aero).astype(np.float32)

    def _blade_cuts(self, colliders, thickness):
        C = self.C
        out = np.zeros(len(C["L0"]), bool)
        blades = [c for c in colliders if c.mode == "CUT"]
        if not blades:
            return out
        cut = np.zeros(len(C["L0"]), np.uint8)
        for c in blades:
            g = c.sdf
            sx, sy, sz = g.dims
            self.lib.cut_edges(len(cut), ip(C["i"]), fp(self.x), u8(cut), fp(g.data), sx, sy, sz, g.spacing,
                               *g.origin, dp(c.Minv), g.scale, c.thickness + thickness)
        return (cut > 0) & (C["kind"] != BEND)
