"""Particle Source: sample emission points on objects (local space, cached per frame) and build new particles."""

import bpy
import numpy as np

from . import fieldmask, sim


class SourceCache:
    """Local-space emission geometry of one source object for the current frame."""

    def __init__(self, src, depsgraph):
        ob = src.object
        self.src = src
        self.kind = src.emit_from if ob is not None and ob.type == "MESH" else "POINT"
        self.tri = None
        if self.kind == "POINT":
            return
        ev = ob.evaluated_get(depsgraph)
        own = src.mask == "SWEEP"
        me = ob.data.copy() if own else ev.to_mesh()
        if src.mask == "FIELD" and len(me.vertices) != len(ob.data.vertices):
            ev.to_mesh_clear()
            me, own = ob.data.copy(), True
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        w = np.ones(len(co))
        if src.mask == "VGROUP" and src.vgroup in ob.vertex_groups:
            gi = ob.vertex_groups[src.vgroup].index
            w = np.zeros(len(co))
            for v in me.vertices:
                for g in v.groups:
                    if g.group == gi:
                        w[v.index] = g.weight
        self.co, self.vw = co, w
        if len(me.loop_triangles):
            t = np.empty(len(me.loop_triangles) * 3, np.int64)
            me.loop_triangles.foreach_get("vertices", t)
            self.tri = t.reshape(-1, 3)
            a, b, c = co[self.tri[:, 0]], co[self.tri[:, 1]], co[self.tri[:, 2]]
            cr = np.cross(b - a, c - a)
            self.area = 0.5 * np.linalg.norm(cr, axis=1)
            self.nrm = cr / (np.linalg.norm(cr, axis=1, keepdims=True) + 1e-12)
            self.tw = w[self.tri].mean(1)
            self.cent = (a + b + c) / 3
        if own:
            bpy.data.meshes.remove(me)
        else:
            ev.to_mesh_clear()
        self.lo, self.hi = co.min(0), co.max(0)
        if self.kind == "VOLUME":
            from mathutils.bvhtree import BVHTree
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(ob.evaluated_get(depsgraph).data)
            self.bvh = BVHTree.FromBMesh(bm)
            bm.free()
            if src.mask == "FIELD":
                from mathutils.kdtree import KDTree
                self.kd = KDTree(len(co))
                for i, c in enumerate(co):
                    self.kd.insert(c, i)
                self.kd.balance()

    def field(self, frame):
        """Per-vertex birth probability from the Aether Field at a (sub)frame, or None when not masked by a field."""
        s = self.src
        if s.mask != "FIELD" or frame is None:
            return None
        n = len(self.co) if self.kind != "POINT" else None
        w = fieldmask.weights(s.object, frame, nverts=n, layer=s.field_layer)
        if w is None:
            return np.zeros(n or 1)
        return 1.0 - s.field_amount * (1.0 - w.astype(np.float64))

    def _sweep_w(self, pts, progress):
        s = self.src
        ax = "XYZ".index(s.sweep_axis)
        span = max(self.hi[ax] - self.lo[ax], 1e-9)
        u = (pts[:, ax] - self.lo[ax]) / span
        if s.sweep_reverse:
            u = 1.0 - u
        band = max(s.sweep_band, 1e-3)
        return ((u <= progress) & (u >= progress - band)).astype(np.float64)

    def sample(self, rng, m, progress, fw=None):
        """Return local points (m,3), local normals (m,3); may return fewer when masks are empty.
        fw: per-vertex birth probability (Aether Field) that thins the candidates."""
        if self.kind == "POINT":
            if fw is not None:
                m = int((rng.random(m) < fw.mean()).sum())
            return np.zeros((m, 3)), np.tile([[0, 0, 1.0]], (m, 1))
        if self.kind == "VERTS":
            w = self.vw.copy()
            if self.src.mask == "SWEEP":
                w *= self._sweep_w(self.co, progress)
            if w.sum() <= 0:
                return np.zeros((0, 3)), np.zeros((0, 3))
            idx = rng.choice(len(self.co), m, p=w / w.sum())
            if fw is not None:
                idx = idx[rng.random(m) < fw[idx]]
            p = self.co[idx]
            nrm = p - (self.lo + self.hi) / 2
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
            return p, nrm
        if self.kind == "FACES" and self.tri is not None:
            w = self.area * self.tw
            if self.src.mask == "SWEEP":
                w = w * self._sweep_w(self.cent, progress)
            if w.sum() <= 0:
                return np.zeros((0, 3)), np.zeros((0, 3))
            ti = rng.choice(len(w), m, p=w / w.sum())
            r1, r2 = rng.random(m), rng.random(m)
            s = np.sqrt(r1)
            b0, b1 = 1 - s, s * (1 - r2)
            b2 = 1 - b0 - b1
            t = self.tri[ti]
            p = self.co[t[:, 0]] * b0[:, None] + self.co[t[:, 1]] * b1[:, None] + self.co[t[:, 2]] * b2[:, None]
            if fw is not None:
                keep = rng.random(m) < fw[t[:, 0]] * b0 + fw[t[:, 1]] * b1 + fw[t[:, 2]] * b2
                return p[keep], self.nrm[ti][keep]
            return p, self.nrm[ti]
        if self.kind == "VOLUME":
            from mathutils import Vector
            out = []
            tries = 0
            while len(out) < m and tries < 8:
                cand = self.lo + rng.random((max(64, 2 * (m - len(out))), 3)) * (self.hi - self.lo)
                if self.src.mask == "SWEEP":
                    cand = cand[self._sweep_w(cand, progress) > 0]
                for c in cand:
                    loc, nrm, _i, _d = self.bvh.find_nearest(Vector(c))
                    if loc is not None and (Vector(c) - loc).dot(nrm) < 0:
                        out.append(c)
                        if len(out) >= m:
                            break
                tries += 1
            if not out:
                return np.zeros((0, 3)), np.zeros((0, 3))
            p = np.array(out)
            if fw is not None:
                near = np.array([self.kd.find(c)[1] for c in p], np.int64)
                p = p[rng.random(len(p)) < fw[near]]
            nrm = p - (self.lo + self.hi) / 2
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
            return p, nrm
        return np.zeros((0, 3)), np.zeros((0, 3))


def emit(ps, cache, count, M, Mprev, dt, progress, rng, frac_dt=0.0, frame=None):
    """Create `count` particles from a source with world matrices M (now) and Mprev (one substep ago)."""
    s = cache.src
    if count <= 0:
        return
    lp, ln = cache.sample(rng, count, progress, cache.field(frame))
    m = len(lp)
    if m == 0:
        return
    M4, P4 = M.reshape(4, 4), Mprev.reshape(4, 4)
    h = np.c_[lp, np.ones(m)]
    wp = (h @ M4.T)[:, :3]
    prev = (h @ P4.T)[:, :3]
    nmat = np.linalg.inv(M4[:3, :3]).T
    wn = ln @ nmat.T
    wn /= np.linalg.norm(wn, axis=1, keepdims=True) + 1e-12
    dirs = sim.cone(rng, wn, s.spread)
    speed = s.speed_normal * (1.0 + s.speed_var * (rng.random(m) * 2 - 1))
    V = dirs * speed[:, None] + np.asarray(s.velocity)[None, :]
    if s.inherit:
        V += (wp - prev) / max(dt, 1e-6) * s.inherit
    if frac_dt > 0:
        wp = wp + V * (rng.random(m) * frac_dt)[:, None]
    col = sim.colors(rng, m, s.color_mode, s.color[:3], s.hue_min, s.hue_max, s.saturation, s.value)
    ps.add(wp, V, sim.vary(rng, m, s.life, s.life_var), sim.vary(rng, m, s.size, s.size_var), col, gen=0,
           drag=np.full(m, s.drag, np.float32), rng=rng)
