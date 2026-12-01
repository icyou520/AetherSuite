"""XPBD cloth with tearing by vertex splitting (numpy orchestration around the C kernel)."""

from collections import defaultdict

import numpy as np

from .kernel import dp, fp, ip, load, u8

GEO_SLACK = 2.5
FIELD_TEAR = 0.02


def _h01(keys):
    x = (keys.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (x & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


class Piece:
    """Per-cloth material settings (one per source object)."""

    def __init__(self, density=0.15, stretch=3000.0, bend=0.15, compress=0.3, friction=0.5, tear=False,
                 tear_strain=0.25, tear_var=0.4, self_collide=False):
        self.__dict__.update(locals())
        del self.__dict__["self"]


class Collider:
    def __init__(self, sdf, mode, friction, thickness, name):
        self.sdf, self.mode, self.friction, self.thickness, self.name = sdf, mode, friction, thickness, name
        self.M = self.Mprev = self.Minv = None


class Cloth:
    def __init__(self, X0, tris, tri_piece, pieces, weak=None):
        """X0 (V,3) rest/start world positions of source vertices; tris (T,3) into X0; tri_piece (T,) piece index."""
        self.lib = load()
        self.X0 = np.ascontiguousarray(X0, np.float32)
        V = len(X0)
        self.tris = np.ascontiguousarray(tris, np.int32)
        self.tri_piece = np.asarray(tri_piece, np.int32)
        self.pieces = pieces
        self.weak = np.zeros(V, np.float32) if weak is None else np.asarray(weak, np.float32)
        self.orig = np.arange(V, dtype=np.int32)
        self.x = self.X0.copy()
        self.xp = self.X0.copy()
        self.v = np.zeros_like(self.x)
        self.kin = np.zeros(V, bool)  # per source vertex
        self.field_cut = np.zeros(V, bool)
        self.broken = set()
        self.torn_edges = 0
        self.topo = 0
        a, b, c = (self.X0[self.tris[:, k]] for k in range(3))
        self.rest_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        self.vpiece = np.zeros(V, np.int32)
        self.vpiece[self.tris.ravel()] = np.repeat(self.tri_piece, 3)
        self.rebuild()

    # ------------------------------------------------------------------ topology

    @property
    def n(self):
        return len(self.x)

    def rebuild(self):
        t, n, V = self.tris, self.n, len(self.X0)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
        opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        ft = np.tile(np.arange(len(t)), 3)
        es = np.sort(e, 1)
        key = es[:, 0] * n + es[:, 1]
        uniq, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        E = np.stack([uniq // n, uniq % n], 1).astype(np.int32)
        o = self.orig
        oa, ob = o[E[:, 0]], o[E[:, 1]]
        okey = np.minimum(oa, ob).astype(np.int64) * V + np.maximum(oa, ob)
        piece = self.tri_piece[ft[first]]
        self.E = np.ascontiguousarray(E)
        self.E_okey = okey
        self.L0 = np.linalg.norm(self.X0[oa] - self.X0[ob], axis=1).astype(np.float32)
        self.Ecomp = np.array([1.0 / max(p.stretch, 1e-6) for p in self.pieces], np.float32)[piece]
        tear_on = np.array([p.tear for p in self.pieces], bool)[piece]
        broken = np.isin(okey, np.fromiter(self.broken, np.int64, len(self.broken))) if self.broken else \
            np.zeros(len(okey), bool)
        self.interior = cnt == 2
        self.E_orig = (oa, ob)
        self._intact = self.interior & ~broken
        self._breakable = self._intact & tear_on
        base = np.array([p.tear_strain for p in self.pieces], np.float32)[piece]
        var = np.array([p.tear_var for p in self.pieces], np.float32)[piece]
        weak = np.maximum(self.weak[oa], self.weak[ob])
        self._thr = (base * (1.0 + var * (_h01(okey) * 2 - 1)) * (1.0 - 0.6 * weak)).astype(np.float32)
        self._apply_field()
        self.Epiece = piece
        # bending: opposite vertices across interior, unbroken edges
        order = np.argsort(inv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        sel = np.nonzero(self.interior & ~broken)[0]
        a = opp[order[starts[sel]]]
        b = opp[order[starts[sel] + 1]]
        ok = a != b
        a, b, sel = a[ok], b[ok], sel[ok]
        self.B = np.ascontiguousarray(np.stack([a, b], 1).astype(np.int32))
        self.BL0 = np.linalg.norm(self.X0[o[a]] - self.X0[o[b]], axis=1).astype(np.float32)
        self.Bcomp = np.array([1.0 / max(p.bend, 1e-6) for p in self.pieces], np.float32)[piece[sel]]
        # masses from rest areas
        m = np.zeros(n, np.float64)
        dens = np.array([p.density for p in self.pieces])[self.tri_piece]
        np.add.at(m, t.ravel(), np.repeat(self.rest_area * dens / 3.0, 3))
        self.mass = np.maximum(m, 1e-7)
        self.update_w()
        self.lamE = np.zeros(len(E), np.float32)
        self.lamB = np.zeros(len(self.B), np.float32)
        self.strainE = np.zeros(len(E), np.float32)
        self.cutE = np.zeros(len(E), np.uint8)
        self.topo += 1

    def _apply_field(self):
        oa, ob = self.E_orig
        f = (self.field_cut[oa] | self.field_cut[ob]) & self._intact
        self.breakable = self._breakable | f
        self.thr = np.where(f, self._thr * FIELD_TEAR, self._thr).astype(np.float32)

    def set_field_cut(self, cut_orig):
        """Edges touching source vertices in cut_orig (V,) lose almost all tear strength; latched once set."""
        cut = self.field_cut | cut_orig
        if not np.array_equal(cut, self.field_cut):
            self.field_cut = cut
            self._apply_field()

    def update_w(self):
        w = (1.0 / self.mass).astype(np.float32)
        w[self.kin[self.orig]] = 0.0
        self.w = w

    def _split(self, verts):
        """Split each vertex whose triangle fan is disconnected by broken edges into one copy per fan."""
        t = self.tris
        o = self.orig.tolist()
        mask = np.isin(t, verts)
        rows, cols = np.nonzero(mask)
        fans = defaultdict(list)
        for r, c in zip(rows.tolist(), cols.tolist()):
            fans[int(t[r, c])].append(r)
        V = len(self.X0)
        new = []
        for v, tl in fans.items():
            if len(tl) < 2:
                continue
            ov = int(o[v])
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
                    ok_ = int(o[k])
                    key = min(ov, ok_) * V + max(ov, ok_)
                    if key not in self.broken:
                        ra, rb = find(fs[0]), find(fs[1])
                        if ra != rb:
                            parent[ra] = rb
            groups = defaultdict(list)
            for f in tl:
                groups[find(f)].append(f)
            if len(groups) < 2:
                continue
            for g in list(groups.values())[1:]:
                nv = self.n + len(new)
                new.append(v)
                o.append(ov)
                for f in g:
                    row = t[f]
                    row[row == v] = nv
        if not new:
            return 0
        src = np.array(new, np.int64)
        self.x = np.ascontiguousarray(np.concatenate([self.x, self.x[src]]))
        self.xp = np.ascontiguousarray(np.concatenate([self.xp, self.xp[src]]))
        self.v = np.ascontiguousarray(np.concatenate([self.v, self.v[src]]))
        self.orig = np.concatenate([self.orig, self.orig[src]]).astype(np.int32)
        return len(new)

    def tear(self, idx):
        if len(idx) == 0:
            return 0
        self.broken.update(self.E_okey[idx].tolist())
        self.torn_edges += len(idx)
        verts = np.unique(self.E[idx].ravel())
        self._split(verts)
        self.rebuild()
        return len(idx)

    # ------------------------------------------------------------------ dynamics

    def set_kinematic(self, kin_orig):
        if not np.array_equal(kin_orig, self.kin):
            self.kin = kin_orig.copy()
            self.update_w()

    def step(self, dt, gravity, damping, iters, colliders, ground, wind, targets=None, thickness=0.01,
             self_radius=0.0, max_tears=64, time=0.0, max_speed=60.0, soft=None):
        L = self.lib
        n = self.n
        if wind is not None:
            k = np.array([*wind["vel"], wind["drag"], wind["lift"], wind["gust"], wind["freq"], time], np.float64)
            L.aero(len(self.tris), ip(self.tris), fp(self.x), fp(self.v), fp(self.w), dp(k), dt)
        L.predict(n, fp(self.x), fp(self.xp), fp(self.v), fp(self.w), *gravity, dt, damping)
        if targets is not None:
            idx, pos = targets
            self.x[idx] = pos
        self.lamE[:] = 0
        self.lamB[:] = 0
        comp = float(self.pieces[0].compress) if self.pieces else 0.3
        selfc = self_radius > 0 and any(p.self_collide for p in self.pieces)
        if selfc:
            nb = 1 << max(10, int(np.ceil(np.log2(max(2 * n, 2)))))
            cs = np.zeros(nb + 1, np.int32)
            order = np.zeros(n, np.int32)
            pc = np.zeros(n, np.int32)
        for it in range(iters):
            L.distance(len(self.E), ip(self.E), fp(self.L0), fp(self.Ecomp), 1, fp(self.x), fp(self.w), dt,
                       fp(self.lamE), comp)
            if len(self.B):
                L.distance(len(self.B), ip(self.B), fp(self.BL0), fp(self.Bcomp), 1, fp(self.x), fp(self.w), dt,
                           fp(self.lamB), 1.0)
            if soft is not None:
                si, sp, sk = soft
                self.x[si] += (sk * (sp - self.x[si])).astype(np.float32)
            if selfc and it % 2 == 0:
                L.self_collide(n, fp(self.x), fp(self.w), ip(self.orig), fp(self.X0), self_radius, 1.6, ip(cs), nb,
                               ip(order), ip(pc))
            for c in colliders:
                if c.mode == "CUT":
                    continue
                g = c.sdf
                sx, sy, sz = g.dims
                L.collide_sdf(n, fp(self.x), fp(self.xp), fp(self.w), None, fp(g.data), sx, sy, sz, g.spacing,
                              *g.origin, dp(c.Minv), dp(c.M), dp(c.Mprev), g.scale, c.thickness + thickness,
                              c.friction)
            if ground is not None:
                L.ground(n, fp(self.x), fp(self.xp), fp(self.w), ground[0], thickness, ground[1])
        L.velocities(n, fp(self.x), fp(self.xp), fp(self.v), fp(self.w), dt, max_speed)
        # tearing: most-strained breakable edges past their threshold, plus blade cuts
        torn = 0
        cand = np.zeros(0, np.int64)
        if self.breakable.any():
            # tension-equivalent strain (XPBD force -lambda/dt² over edge stiffness) or gross geometric stretch:
            # residual stretch of an unconverged stiff solve stays under GEO_SLACK x the threshold
            L.strain(len(self.E), ip(self.E), fp(self.L0), fp(self.x), fp(self.strainE))
            force = -self.lamE * self.Ecomp / (dt * dt * np.maximum(self.L0, 1e-9))
            np.maximum(force, self.strainE / GEO_SLACK, out=self.strainE)
            over = np.nonzero(self.breakable & (self.strainE > self.thr))[0]
            if len(over) > max_tears:
                over = over[np.argsort(self.strainE[over] - self.thr[over])[-max_tears:]]
            cand = over
        blades = [c for c in colliders if c.mode == "CUT"]
        if blades:
            self.cutE[:] = 0
            for c in blades:
                g = c.sdf
                sx, sy, sz = g.dims
                L.cut_edges(len(self.E), ip(self.E), fp(self.x), u8(self.cutE), fp(g.data), sx, sy, sz, g.spacing,
                            *g.origin, dp(c.Minv), g.scale, c.thickness + thickness)
            cut = np.nonzero((self.cutE > 0) & self.interior &
                             ~np.isin(self.E_okey, np.fromiter(self.broken, np.int64, len(self.broken))))[0]
            cand = np.union1d(cand, cut)
        if len(cand):
            torn = self.tear(cand)
        return torn
