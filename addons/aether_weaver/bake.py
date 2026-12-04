"""Bake: Blender objects -> unified Weaver solver -> per-frame cache -> playback (meshes, strands, grains)."""

import os
import tempfile
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import air, anim, fieldmask, materials, sdf, solver, spread, wind
from .kernel import fp, hash_size, ip

COLL = "Aether Weaver Output"
PREFIX = "AV_"


def cache_root():
    if bpy.data.filepath:
        base = os.path.splitext(bpy.path.abspath(bpy.data.filepath))[0] + "_aether_cache"
        return os.path.join(base, "weaver")
    return os.path.join(tempfile.gettempdir(), "aether_weaver")


def mat(m):
    return np.ascontiguousarray(np.array([list(r) for r in m], np.float64))


def _weights(ob, me, name):
    w = np.zeros(len(me.vertices), np.float32)
    g = ob.vertex_groups.get(name) if name and ob.type == "MESH" else None
    if g is None:
        return w
    gi = g.index
    for v in me.vertices:
        for e in v.groups:
            if e.group == gi:
                w[v.index] = e.weight
    return w


def _pairs(lib, P, dist, part=None, cross=False, cap=4_000_000):
    P = np.ascontiguousarray(P, np.float32)
    n = len(P)
    if n < 2:
        return np.zeros((0, 2), np.int32)
    nb = hash_size(n)
    cs, order, pc = np.zeros(nb + 1, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    part = np.ascontiguousarray(part if part is not None else np.zeros(n), np.int32)
    out = np.zeros(2 * min(cap, 40 * n), np.int32)
    k = lib.pairs_within(n, fp(P), ip(part), int(cross), dist, len(out) // 2, ip(out), nb, ip(cs), ip(order), ip(pc))
    return out[:2 * k].reshape(-1, 2)


def _weld(co):
    """(rep, inv) merging vertices that sit on the same spot, or None. Imports split vertices along UV and
    normal seams (glTF, game assets); left split, a cloth or softbody falls apart along every seam."""
    n = len(co)
    if n < 2:
        return None
    size = float((co.max(0) - co.min(0)).max()) or 1.0
    q = np.round(co / (1e-6 * size)).astype(np.int64)
    _u, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    if len(first) == n:
        return None
    order = np.argsort(first)
    remap = np.empty(len(first), np.int64)
    remap[order] = np.arange(len(first))
    return first[order], remap[inv.ravel()]


def _mesh_data(ob, dg, weld=False):
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    M = mat(ob.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T.astype(np.float32) + M[:3, 3].astype(np.float32)
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    loops = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    uv = np.zeros((nt * 3, 2), np.float32)
    if me.uv_layers.active is not None and nt:
        u = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", u)
        uv = u.reshape(-1, 2)[loops]
    mi = np.empty(nt, np.int32)
    me.loop_triangles.foreach_get("material_index", mi)
    sm = np.empty(nt, bool)
    me.loop_triangles.foreach_get("use_smooth", sm)
    ed = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ed)
    nrm = np.zeros(len(me.vertices) * 3, np.float32)
    if len(me.vertices) and len(me.polygons):
        if hasattr(me, "vertex_normals"):
            me.vertex_normals.foreach_get("vector", nrm)
        else:
            me.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3) @ np.linalg.inv(M[:3, :3]).astype(np.float32)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    groups = {g.name: _weights(ob, me, g.name) for g in getattr(ob, "vertex_groups", [])}
    ev.to_mesh_clear()
    tri, uv, ed = tri.reshape(-1, 3), uv.reshape(-1, 3, 2), ed.reshape(-1, 2)
    nsrc = len(co)
    rep, inv = np.arange(nsrc), np.arange(nsrc)
    w = _weld(co) if weld else None
    if w is not None:
        rep, inv = w
        co, nrm = co[rep], nrm[rep]
        tri = inv[tri].astype(np.int32)
        ok = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
        tri, uv, mi, sm = tri[ok], uv[ok], mi[ok], sm[ok]
        ed = np.unique(np.sort(inv[ed], 1), axis=0).astype(np.int32)
        ed = ed[ed[:, 0] != ed[:, 1]]
        for k, gw in groups.items():
            merged = np.zeros(len(rep), np.float32)
            np.maximum.at(merged, inv, gw)
            groups[k] = merged
    return dict(co=co, tri=tri, uv=uv, mi=mi, sm=sm, edges=ed, nrm=nrm, groups=groups, rep=rep, inv=inv,
                nsrc=nsrc)


FILL_MIN, FILL_MAX = 2000, 250_000


def _fill_volume(ob, dg, r):
    """Jittered lattice of grain centres inside a closed mesh (world space) and the radius used: the
    requested radius, grown or shrunk so any object size fills with FILL_MIN..FILL_MAX particles."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    import bmesh
    ev = ob.evaluated_get(dg)
    bm = bmesh.new()
    bm.from_mesh(ev.to_mesh())
    ev.to_mesh_clear()
    bm.transform(ob.matrix_world)
    bvh = BVHTree.FromBMesh(bm)
    co = np.array([v.co[:] for v in bm.verts])
    bm.free()
    if not len(co):
        return np.zeros((0, 3), np.float32), r
    lo, hi = co.min(0), co.max(0)
    ext = float(max(hi - lo))
    eps = 1e-6 * ext + 1e-7
    up = Vector((0.0, 0.0, 1.0))
    z0 = float(lo[2]) - 0.01 * ext - eps

    def spans(x, y):
        """Inside intervals along the vertical line through (x, y) (even-odd crossings)."""
        zs, o = [], Vector((x, y, z0))
        for _ in range(64):
            loc, _n, _i, _d = bvh.ray_cast(o, up)
            if loc is None:
                break
            zs.append(loc.z)
            o = Vector((x, y, loc.z + eps))
        return list(zip(zs[0::2], zs[1::2]))

    def columns(h):
        xs = np.arange(lo[0] + h / 2, hi[0], h)
        ys = np.arange(lo[1] + h / 2, hi[1], h)
        return [(x, y, spans(x, y)) for x in xs for y in ys]

    hc = ext / 96.0
    vin = sum(b - a for _x, _y, sp in columns(hc) for a, b in sp) * hc * hc
    if vin > 0:
        r = float(np.clip(r, 0.5 * (vin / FILL_MAX) ** (1 / 3), 0.5 * (vin / FILL_MIN) ** (1 / 3)))
    h = 2.0 * r
    zl = np.arange(lo[2] + r, hi[2], h)
    pts = []
    for x, y, sp in columns(h):
        for a, b in sp:
            z = zl[np.searchsorted(zl, a, "right"):np.searchsorted(zl, b, "left")]
            if len(z):
                pts.append(np.column_stack([np.full(len(z), x), np.full(len(z), y), z]))
    G = np.concatenate(pts) if pts else np.zeros((0, 3))
    G += np.random.default_rng(7).uniform(-0.08, 0.08, G.shape) * h
    return G.astype(np.float32), r


def _struts(ob, dg, co, nrm, inv):
    """Softbody struts: each surface vertex connects to the nearest vertex of the face hit by an inward ray
    (inv maps the evaluated mesh's vertices to the welded points)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    import bmesh
    ev = ob.evaluated_get(dg)
    bm = bmesh.new()
    bm.from_mesh(ev.to_mesh())
    ev.to_mesh_clear()
    bm.transform(ob.matrix_world)
    bm.faces.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)
    pairs = []
    for i in range(len(co)):
        o = Vector(co[i]) - Vector(nrm[i]) * 1e-4
        loc, _n, fi, _d = bvh.ray_cast(o, -Vector(nrm[i]))
        if loc is None or fi is None:
            continue
        best = int(inv[min(bm.faces[fi].verts, key=lambda v: (v.co - loc).length).index])
        if best != i:
            pairs.append((i, best))
    bm.free()
    if not pairs:
        return np.zeros((0, 2), np.int32)
    p = np.sort(np.array(pairs, np.int32), 1)
    return np.unique(p, axis=0)


def _volume(P, tri):
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _edges_of(tri):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


_active = None  # the bake in progress: a second one would delete its cache folder (and in MPM resize its GPU buffers)
BUSY = "A bake is already running: let it finish or press Esc to stop it first"


def _nearest_vertex(ob, P):
    """Index of the closest original-mesh vertex (where the field is baked) for each world point."""
    from mathutils import Vector, kdtree
    me = ob.data
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float64)
    me.vertices.foreach_get("co", co)
    M = mat(ob.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    if len(P) == nv and np.allclose(co, P, atol=1e-4):
        return np.arange(nv)
    kd = kdtree.KDTree(nv)
    for i, c in enumerate(co):
        kd.insert(c, i)
    kd.balance()
    return np.array([kd.find(Vector(p))[1] for p in np.asarray(P, np.float64)], np.int64)


def field_hold(m, f):
    """Which of a field mover's points are held at frame f: Pin follows the field, Activate holds
    until the field has reached (and never re-holds; a rigid piece goes once any of it is reached)."""
    activate, thr, nf, layer = m["field"]
    w = fieldmask.weights(m["ob"], f, nf, layer=layer)
    if w is None:
        return ~m["reached"] if activate else np.zeros(len(m["idx"]), bool)
    hit = w[m["fidx"]] > thr
    if not activate:
        return hit
    m["reached"] |= hit
    pc = m["pieces"]
    if pc is not None:
        m["reached"] = (np.bincount(pc, m["reached"].astype(float), pc.max() + 1) > 0)[pc]
    return ~m["reached"]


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
        s = self.s = scene.aether_weaver
        self.ctx_frame = scene.frame_current
        self.f0, self.f1 = s.frame_start, max(s.frame_start + 1, s.frame_end)
        items = [it for it in s.objects if it.enabled and it.object is not None]
        if not items:
            raise RuntimeError("Add a Weaver object (select it and press + in Objects)")
        clear(scene)
        scene.frame_set(self.f0)
        self.fps = scene.render.fps / scene.render.fps_base
        dg = context.evaluated_depsgraph_get()
        V = self.V = solver.Weaver()
        lib = V.lib
        self.items = []
        self.static = {}
        self.notes = []
        movers = []
        for k, it in enumerate(items):
            ob = it.object
            kind = it.kind
            d = _mesh_data(ob, dg, weld=kind in ("CLOTH", "BALLOON", "SOFTBODY", "HAIR"))
            src = dict(src=d["rep"], nsrc=d["nsrc"])
            o = solver.Obj(kind, name=ob.name, item=it, tear=it.use_tear and kind in ("CLOTH", "BALLOON"),
                           tear_strain=it.tear_strain, tear_var=it.tear_var, stretch=it.stretch, bend=it.bend,
                           compress=it.compress, density=it.density, plastic_thr=it.plastic_thr,
                           plastic_rate=it.plastic_rate, weak=None)
            o.rest_scale, o.mass_scale, o.damp = it.rest_scale, it.mass_scale, it.obj_damping
            o.stiff_min = it.stiff_min
            if it.stiff_group and it.stiff_group in d["groups"] and kind not in ("GRAINS", "FLUID"):
                o.stiff_w = d["groups"][it.stiff_group]
            selfc = it.self_collision
            coh = 0.0
            if kind == "FLUID":
                P, r = self._fill(ob, dg, it.thickness, "fluid particles")
                m = it.density * (2.0 * r) ** 3
                idx = V.add_points(P, m, r, it.friction, k, part=np.arange(len(P)))
                selfc = False
                V.add_object(o, selfc=False)
                o.p0, o.n_orig = int(idx[0]), len(P)
                V.setup_fluid(o, 4.0 * r, it.surface_tension, it.viscosity)
                graph = _pairs(lib, P, 2.6 * r)
                pins_src = np.zeros(len(P), bool)
            elif kind == "GRAINS":
                P, r = self._fill(ob, dg, it.thickness, "grains")
                rr = r * (1.0 - it.radius_var * np.random.default_rng(k + 5).random(len(P)))
                m = it.density * (4.0 / 3.0) * np.pi * rr ** 3
                idx = V.add_points(P, m, rr, it.friction, k, part=np.arange(len(P)))
                coh = it.cohesion
                graph = _pairs(lib, P, 2.6 * r)
                if it.use_glue:
                    gd = it.glue_distance or 3.6 * r
                    V.add_object(o, selfc=True, cohesion=coh)
                    V.add_constraints(o, solver.GLUE, _pairs(lib, P, gd) + idx[0], 1.0 / it.glue_stiffness,
                                      brk=it.glue_strength)
                else:
                    V.add_object(o, selfc=True, cohesion=coh)
                pins_src = np.zeros(len(P), bool)
                o.p0, o.n_orig = int(idx[0]), len(P)
            else:
                co = d["co"]
                nv = len(co)
                if kind == "HAIR":
                    E = d["edges"]
                    seg = np.linalg.norm(co[E[:, 0]] - co[E[:, 1]], axis=1)
                    mm = np.zeros(nv)
                    np.add.at(mm, E.ravel(), np.repeat(seg * it.density / 2.0, 2))
                    rad = self._radius(ob, it.thickness, seg, grow=False)
                    idx = V.add_points(co, np.maximum(mm, 1e-7), rad, it.friction, k)
                    V.add_object(o, selfc=selfc)
                    o.p0, o.n_orig = int(idx[0]), nv
                    o.edges = E + idx[0]
                    V.add_constraints(o, solver.STRETCH, o.edges, 1.0 / it.stretch, cmul=it.compress,
                                      pthr=it.plastic_thr, prate=it.plastic_rate)
                    nbrs = [[] for _ in range(nv)]
                    for a, b in E.tolist():
                        nbrs[a].append(b)
                        nbrs[b].append(a)
                    bp = [(nb[0], nb[1]) for nb in nbrs if len(nb) == 2]
                    if bp:
                        V.add_constraints(o, solver.BEND, np.array(bp, np.int32) + idx[0], 1.0 / max(it.bend, 1e-6),
                                          pthr=it.plastic_thr, prate=it.plastic_rate)
                    graph = E
                else:
                    tri = d["tri"]
                    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
                    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
                    mm = np.zeros(nv)
                    if kind == "RIGID":
                        mm[:] = 1.0
                    else:
                        np.add.at(mm, tri.ravel(), np.repeat(area * it.density / 3.0, 3))
                    rad = self._radius(ob, it.thickness, np.linalg.norm(a - b, axis=1), grow=kind != "RIGID")
                    idx = V.add_points(co, np.maximum(mm, 1e-7), rad, it.friction, k)
                    V.add_object(o, selfc=selfc)
                    o.tris = np.ascontiguousarray(tri + idx[0], np.int32)
                    o.tri_src = np.arange(len(tri))
                    o.p0, o.n_orig = int(idx[0]), nv
                    o.weak = d["groups"].get(it.weak_group) if it.weak_group else None
                    graph = _edges_of(tri)
                    if kind in ("CLOTH", "BALLOON", "SOFTBODY"):
                        V.cloth_constraints(o)
                    if kind == "SOFTBODY":
                        st = _struts(ob, dg, co, d["nrm"], d["inv"])
                        V.add_constraints(o, solver.STRUT, st + idx[0], 1.0 / it.strut_stiffness,
                                          pthr=it.plastic_thr, prate=it.plastic_rate)
                    if kind in ("SOFTBODY", "BALLOON") and it.shape_stiffness > 0:
                        V.setup_rigid(o, idx, np.zeros(nv, np.int64), it.shape_stiffness)
                    if kind in ("BALLOON", "SOFTBODY") and it.use_pressure:
                        o.V0 = abs(_volume(co, tri))
                        o.pressure = it.inflation
                        o.p_comp = 1e-7 / it.pressure_stiffness
                        o.gas = air.GAS.get(it.fill)
                        if _volume(co, tri) < 0:
                            o.tris = np.ascontiguousarray(o.tris[:, ::-1])
                    if kind == "RIGID":
                        # loose parts -> pieces
                        par = np.arange(nv)

                        def find(x):
                            while par[x] != x:
                                par[x] = par[par[x]]
                                x = par[x]
                            return x

                        for u, w_ in graph.tolist():
                            ru, rw = find(u), find(w_)
                            if ru != rw:
                                par[ru] = rw
                        piece = np.array([find(i) for i in range(nv)])
                        pid = np.unique(piece, return_inverse=True)[1]
                        # piece mass from bounding volume
                        npc = pid.max() + 1
                        lo = np.full((npc, 3), np.inf)
                        hi = np.full((npc, 3), -np.inf)
                        np.minimum.at(lo, pid, co)
                        np.maximum.at(hi, pid, co)
                        vol = np.prod(np.maximum(hi - lo, 1e-3), 1)
                        cnt = np.bincount(pid, minlength=npc)
                        V.mass[idx] = (vol * it.density / cnt)[pid]
                        V.part[idx] = V.part[idx[0]] + pid
                        V.setup_rigid(o, idx, pid)
                        o.pieces = pid
                        if it.use_glue:
                            gd = it.glue_distance or max(2.5 * it.thickness, 0.02)
                            gd = min(gd, max(2.5 * rad, 0.05 * float((co.max(0) - co.min(0)).max())))
                            gp = _pairs(lib, co, gd, part=pid, cross=True)
                            V.add_constraints(o, solver.GLUE, gp + idx[0], 1.0 / it.glue_stiffness,
                                              brk=it.glue_strength)
                            graph = np.concatenate([graph, gp]) if len(gp) else graph
                pins_src = d["groups"].get(it.pin_group, np.zeros(nv)) > 0.5 if it.pin_group else np.zeros(nv, bool)
                o.p0, o.n_orig = int(idx[0]), nv
                self.static[f"uv_{k}"] = d["uv"]
                self.static[f"mi_{k}"] = d["mi"]
                self.static[f"sm_{k}"] = d["sm"]
            V.selfc[o.gid] = selfc if kind != "GRAINS" else True
            V.coh[o.gid] = coh
            if it.follow_anim > 0:
                f = it.follow_anim
                k_it = 0.0 if f >= 1.0 else 1.0 - (1.0 - f) ** (1.0 / max(1, s.substeps * s.iterations))
                movers.append(dict(ob=ob, idx=np.arange(o.n_orig) + o.p0, local=np.arange(o.n_orig),
                                   release=it.follow_release, deform=kind not in ("GRAINS", "FLUID"),
                                   soft=k_it, follow=True, M0inv=np.linalg.inv(mat(ob.matrix_world)), **src))
            if pins_src.any():
                loc = np.nonzero(pins_src)[0]
                movers.append(dict(ob=ob, idx=loc + o.p0, local=loc, release=0, deform=it.pin_match,
                                   soft=it.pin_stiffness if it.pin_soft else 0.0,
                                   M0inv=np.linalg.inv(mat(ob.matrix_world)), **src))
            has_field = ob.type == "MESH"
            nf = len(ob.data.vertices) if has_field else 0
            fl = it.field_layer
            if has_field and it.field_mode in ("ACTIVATE", "PIN", "BOTH") and \
                    fieldmask.weights(ob, self.f0, nf, layer=fl) is not None:
                act = it.field_mode == "ACTIVATE"
                loc = np.arange(o.n_orig)
                movers.append(dict(ob=ob, idx=loc + o.p0, local=loc, release=0,
                                   deform=kind not in ("GRAINS", "FLUID") and act,
                                   soft=it.pin_stiffness if (it.pin_soft and not act) else 0.0,
                                   M0inv=np.linalg.inv(mat(ob.matrix_world)),
                                   field=(act, it.field_threshold, nf, fl),
                                   fidx=_nearest_vertex(ob, V.R[o.p0:o.p0 + o.n_orig]),
                                   reached=np.zeros(o.n_orig, bool),
                                   pieces=o.pieces if kind == "RIGID" else None, **src))
            field_spread = has_field and it.field_mode in ("SPREAD", "BOTH") and kind not in ("GRAINS", "FLUID") \
                and fieldmask.weights(ob, self.f0, nf, layer=fl) is not None
            if it.use_spread or field_spread:
                Pl = V.R[o.p0:o.p0 + o.n_orig]
                if field_spread:
                    o.spread = spread.FieldSpread(ob, o.n_orig, self.f0, self.fps / max(s.time_scale, 1e-6),
                                                  keep=it.effect != "MELT", layer=fl,
                                                  idx=_nearest_vertex(ob, Pl), nsrc=nf)
                else:
                    o.spread = spread.Spread(Pl, graph, it.spread_speed, it.spread_noise, it.noise_scale,
                                             it.spread_ramp, seed=k + 1)
                o.effect = it.effect
                o.melt_soft, o.melt_flow, o.crack_at = it.melt_softness, it.melt_flow, it.crack_at
                o.hold = it.hold
                t0 = (it.spread_start - self.f0) / self.fps
                o.t_start = t0
                seeds = []
                if it.seed_group and kind != "GRAINS":
                    seeds = np.nonzero(d["groups"].get(it.seed_group, np.zeros(o.n_orig)) > 0.5)[0].tolist()
                if it.seed_count:
                    rs = np.random.default_rng(k + 11)
                    seeds += rs.integers(0, o.n_orig, it.seed_count).tolist()
                if seeds:
                    o.spread.ignite(seeds, t0)
                o.seed_ob = it.seed_object
                o.seed_r = it.seed_radius
            self.items.append(dict(it=it, ob=ob, o=o, kind=kind, groups=d["groups"]))
        for h in s.handles:
            if not (h.enabled and h.target is not None and h.object is not None):
                continue
            rec = next((r for r in self.items if r["ob"] == h.target), None)
            if rec is None or h.group not in rec["groups"]:
                continue
            sel = np.nonzero(rec["groups"][h.group] > 0.5)[0] + rec["o"].p0
            if len(sel):
                movers.append(dict(ob=h.object, idx=sel, release=h.release, deform=False, handle=True,
                                   soft=h.stiffness if h.stiffness < 1.0 else 0.0,
                                   M0inv=np.linalg.inv(mat(h.object.matrix_world))))
        for m in movers:
            m["base"] = V.R[m["idx"]].copy()
            m["slot"] = np.full(V.n0, -1, np.int64)
            m["slot"][m["idx"]] = np.arange(len(m["idx"]))
        self.movers = movers
        self._stitch()
        V.finalize()
        self.inherit = []
        for r in self.items:
            o, it = r["o"], r["it"]
            if it.inherit_motion and anim.is_animated(r["ob"]):
                sl = slice(o.p0, o.p0 + o.n_orig)
                self.inherit.append((sl, anim.start_velocity(scene, r["ob"], V.x[sl], self.f0, s.time_scale)))
                V.v[sl] = self.inherit[-1][1]
        own = {r["ob"] for r in self.items}
        self.colliders = []
        for c in s.colliders:
            if not (c.enabled and c.object is not None and c.object.type == "MESH") or c.object in own:
                continue
            g = sdf.mesh_sdf(c.object, dg)
            if g is not None:
                col = solver.Collider(g, c.mode, c.friction, c.thickness, c.object)
                self.colliders.append(col)
        self.seed_sdf = {}
        for r in self.items:
            o = r["o"]
            if o.spread is not None and o.seed_ob is not None and o.seed_ob.type == "MESH":
                self.seed_sdf[o.gid] = sdf.mesh_sdf(o.seed_ob, dg, max_dim=48)
        self.folder = os.path.join(cache_root(), time.strftime("bake_%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        meta = dict(names=np.array([r["ob"].name for r in self.items]), kinds=np.array([r["kind"] for r in self.items]),
                    p0=np.array([r["o"].p0 for r in self.items]), n=np.array([r["o"].n_orig for r in self.items]),
                    rad=V.rad[:V.n0])
        for r in self.items:
            if r["kind"] == "HAIR":
                meta[f"edges_{r['o'].gid}"] = r["o"].edges
        np.savez(os.path.join(self.folder, "static.npz"), **meta, **self.static)
        self.written = {}
        self.t0 = time.time()
        self.frames_done = 0
        self.steps_done = 0

    def _stitch(self):
        """Stitch / attach: points of an object glue to the nearest point of another Weaver object."""
        from mathutils import kdtree
        V = self.V
        for rec in self.items:
            it, o = rec["it"], rec["o"]
            other = next((r for r in self.items if r["ob"] == it.stitch_object and r is not rec), None)
            if other is None or it.stitch_distance <= 0:
                continue
            ob_ = other["o"]
            B = V.R[ob_.p0:ob_.p0 + ob_.n_orig]
            kd = kdtree.KDTree(len(B))
            for i, p in enumerate(B):
                kd.insert(p, i)
            kd.balance()
            A = np.arange(o.n_orig)
            if it.stitch_group and it.stitch_group in rec["groups"]:
                A = np.nonzero(rec["groups"][it.stitch_group] > 0.5)[0]
            pairs, L0 = [], []
            for a in A.tolist():
                ga = o.p0 + a
                _co, j, dist = kd.find(V.R[ga])
                if j is None or dist > it.stitch_distance:
                    continue
                gb = ob_.p0 + j
                rr = float(V.rad[ga] + V.rad[gb])
                pairs.append((ga, gb))
                L0.append(rr if it.stitch_pull else max(dist, rr))
            if pairs:
                V.add_constraints(o, solver.GLUE, np.array(pairs, np.int32), 1.0 / it.stitch_stiffness,
                                  brk=it.stitch_strength, L0=np.array(L0, np.float32))
                rec["stitches"] = len(pairs)

    # ------------------------------------------------------------------ per frame

    def _mover_positions(self, dg):
        """World target position of every mover point at the current frame (aligned with mover['idx'])."""
        V = self.V
        out = []
        for m in self.movers:
            if m["deform"]:
                ev = m["ob"].evaluated_get(dg)
                me = ev.to_mesh()
                co = np.empty(len(me.vertices) * 3, np.float32)
                me.vertices.foreach_get("co", co)
                ev.to_mesh_clear()
                M = mat(m["ob"].matrix_world)
                co = co.reshape(-1, 3)
                if "src" in m:
                    if len(co) == m["nsrc"]:
                        out.append((co[m["src"][m["local"]]] @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
                        continue
                elif len(co) > m["local"].max():
                    out.append((co[m["local"]] @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
                    continue
            Dm = mat(m["ob"].matrix_world) @ m["M0inv"]
            m["Dprev"], m["D"] = m.get("D", Dm), Dm
            out.append((m["base"] @ Dm[:3, :3].T.astype(np.float32) + Dm[:3, 3].astype(np.float32)))
        return out

    def _forces(self, dt):
        s, V = self.s, self.V
        free = V.mass_w > 0
        if s.turbulence > 0:
            p = V.x / s.turb_scale
            t = V.time * s.turb_speed
            f = np.stack([np.sin(p[:, 1] * 1.7 + t) + 0.5 * np.sin(p[:, 2] * 2.9 - 1.3 * t + 1.1),
                          np.sin(p[:, 2] * 1.9 - 0.8 * t + 2.0) + 0.5 * np.sin(p[:, 0] * 3.1 + 1.7 * t),
                          np.sin(p[:, 0] * 2.1 + 1.1 * t + 4.0) + 0.5 * np.sin(p[:, 1] * 2.7 - t)], 1)
            V.v[free] += (s.turbulence * dt * f[free]).astype(np.float32)
        if s.attractor is not None and (s.attract_strength or s.attract_swirl):
            M = mat(s.attractor.matrix_world)
            d = M[:3, 3].astype(np.float32) - V.x
            r = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            fall = np.clip(1.0 - r / s.attract_radius, 0.0, 1.0)
            acc = s.attract_strength * fall * d / r
            if s.attract_swirl:
                ax = M[:3, 2].astype(np.float32)
                ax /= np.linalg.norm(ax) + 1e-9
                acc += s.attract_swirl * fall * np.cross(ax, d) / r
            V.v[free] += (dt * acc[free]).astype(np.float32)

    def _substep(self, k, S, dt, Pp, Pn, Cp, Cn, active, wind, ground, g):
        s, V = self.s, self.V
        a1 = (k + 1) / S
        for ci, col in enumerate(self.colliders):
            M1 = Cp[ci] + (Cn[ci] - Cp[ci]) * a1
            M0 = Cp[ci] + (Cn[ci] - Cp[ci]) * (k / S)
            col.M = np.ascontiguousarray(M1.ravel())
            col.Mprev = np.ascontiguousarray(M0.ravel())
            col.Minv = np.ascontiguousarray(np.linalg.inv(M1).ravel())
        self._ignite()
        for r in self.items:
            if r["o"].spread is not None:
                r["o"].spread.advance(V.time)
        sv = V.spread_values()
        kin = np.zeros(V.n0, bool)
        owner = np.full(V.n0, -1, np.int64)
        sowner = np.full(V.n0, -1, np.int64)
        for mi in active:
            m = self.movers[mi]
            idx = m["idx"] if "mask" not in m else m["idx"][m["mask"]]
            if m["soft"] > 0:
                sowner[idx] = mi
            else:
                kin[idx] = True
                owner[idx] = mi
                sowner[idx] = -1
        hold = np.zeros(V.n0, bool)
        for r in self.items:
            o = r["o"]
            if o.spread is not None and o.hold:
                sl = slice(o.p0, o.p0 + o.n_orig)
                h = sv[sl] <= 0
                if o.kind == "RIGID":
                    reached = np.bincount(o.pieces, (~h).astype(float), o.pieces.max() + 1) > 0
                    h = ~reached[o.pieces]
                hold[sl] = h
        V.set_kinematic(kin | hold)

        def gather(mask, own):
            gidx = np.nonzero(mask[V.orig])[0]
            og = V.orig[gidx]
            pos = V.R[gidx].copy()
            ow = own[og]
            for mi in np.unique(ow[ow >= 0]):
                sel = ow == mi
                P = Pp[mi] + (Pn[mi] - Pp[mi]) * a1
                pos[sel] = P[self.movers[mi]["slot"][og[sel]]]
            return gidx, pos, ow

        targets = None
        if (kin | hold).any():
            gi, pos, _ = gather(kin | hold, owner)
            targets = (gi, pos)
        soft = None
        if (sowner >= 0).any():
            gi, pos, ow = gather(sowner >= 0, sowner)
            sk = np.array([m["soft"] for m in self.movers], np.float32)[ow]
            soft = (gi, pos, sk)
        self._forces(dt)
        V.step(dt, g, s.damping, s.iterations, self.colliders, ground, wind, targets, s.thickness,
               s.max_breaks, V.effects(sv), soft=soft, sleep=s.sleep)
        for r in self.items:
            o = r["o"]
            if o.spread is not None and o.effect == "BURN" and o.tris is not None:
                V.burn_tris(o, sv)

    def _ignite(self):
        V = self.V
        t = V.time
        for r in self.items:
            o = r["o"]
            if o.spread is None or o.seed_ob is None or t < o.t_start:
                continue
            P = V.x[o.p0:o.p0 + o.n_orig]
            M = mat(o.seed_ob.matrix_world)
            if o.gid in self.seed_sdf and self.seed_sdf[o.gid] is not None:
                g = self.seed_sdf[o.gid]
                Minv = np.linalg.inv(M)
                lp = P @ Minv[:3, :3].T + Minv[:3, 3]
                f = (lp - np.array(g.origin)) / g.spacing
                ijk = np.clip(np.round(f).astype(int), 0, np.array(g.dims) - 1)
                inside = (f >= 0).all(1) & (f <= np.array(g.dims) - 1).all(1)
                dist = np.where(inside, g.data[ijk[:, 2], ijk[:, 1], ijk[:, 0]] * g.scale, 1e9)
            else:
                dist = np.linalg.norm(P - M[:3, 3], axis=1)
            hit = np.nonzero(dist < o.seed_r)[0]
            if len(hit):
                o.spread.ignite(hit, t)

    def _wind(self):
        s = self.s
        scene_wind = wind.sample(self.scene)
        if not s.use_wind and scene_wind is None:
            if s.air_drag <= 0:
                return None
            return dict(vel=(0.0, 0.0, 0.0), drag=s.air_drag, lift=s.air_lift, gust=0.0, freq=0.0)
        d, gust = np.zeros(3), 0.0
        if s.use_wind:
            d = np.array(s.wind_vector, np.float64)
            d = d / (np.linalg.norm(d) + 1e-12) * s.wind_speed
            gust = s.gust
        if scene_wind is not None:
            d, gust = d + scene_wind[0], max(gust, scene_wind[1])
        return dict(vel=d, drag=s.air_drag, lift=s.air_lift, gust=gust, freq=s.gust_freq)

    def _write(self, f, svals):
        V = self.V
        for r in self.items:
            o = r["o"]
            if o.tris is not None and self.written.get(o.gid) != o.topo:
                np.savez(os.path.join(self.folder, f"t_{o.gid}_{o.topo:05d}.npz"), tris=o.tris, src=o.tri_src)
                self.written[o.gid] = o.topo
        topo = np.array([r["o"].topo for r in self.items], np.int32)
        np.savez(os.path.join(self.folder, f"v_{f:04d}.npz"), X=V.x, orig=V.orig, S=svals.astype(np.float16),
                 topo=topo)

    def run(self):
        scene, s, V = self.scene, self.s, self.V
        S = max(1, s.substeps)
        dt = s.time_scale / self.fps / S
        total = self.f1 - self.f0 + 1
        ground = (s.ground_height, s.ground_friction) if s.use_ground else None
        g = tuple(s.gravity)
        dg = lambda: bpy.context.evaluated_depsgraph_get()
        Cm = lambda: [mat(c.ob.matrix_world) for c in self.colliders]

        def animate():
            for r in self.items:
                o, it = r["o"], r["it"]
                if o.V0 > 0:
                    o.pressure = it.inflation
                o.rest_scale = it.rest_scale

        def field_masks(f, Pp=None, Pn=None):
            for mi, m in enumerate(self.movers):
                if "field" not in m:
                    continue
                h = field_hold(m, f)
                new = h & ~m.get("mask", h)
                m["mask"] = h
                if new.any() and not m["field"][0]:
                    # caught by the field: held where it is now, not snapped back to its start place
                    x = V.x[m["idx"][new]].astype(np.float64)
                    Di = np.linalg.inv(m["Dprev"])
                    m["base"][new] = x @ Di[:3, :3].T + Di[:3, 3]
                    if Pp is not None:
                        D = m["D"]
                        Pp[mi][new] = x
                        Pn[mi][new] = m["base"][new] @ D[:3, :3].T + D[:3, 3]

        Pn, Cn = self._mover_positions(dg()), Cm()
        animate()
        field_masks(self.f0)
        if s.preroll > 0:
            act = [mi for mi, m in enumerate(self.movers) if not m.get("handle")]
            for _ in range(s.preroll):
                for k in range(S):
                    self._substep(k, S, dt, Pn, Pn, Cn, Cn, act, self._wind(), ground, g)
            V.v[:] = 0.0
            for sl, vel in self.inherit:
                V.v[sl] = vel
            if s.drape_rest:
                V.drape_rest()
            V.time = 0.0
            for m in self.movers:
                if not m["deform"]:
                    m["base"] = V.x[m["idx"]].copy()
            Pn = self._mover_positions(dg())
        self._write(self.f0, V.spread_values())
        self.frames_done = self.steps_done = 1
        yield self.f0, total
        for f in range(self.f0 + 1, self.f1 + 1):
            Pp, Cp = Pn, Cn
            scene.frame_set(f)
            Pn, Cn = self._mover_positions(dg()), Cm()
            wind = self._wind()
            animate()
            field_masks(f, Pp, Pn)
            active = [mi for mi, m in enumerate(self.movers) if not m["release"] or f < m["release"]]
            for k in range(S):
                self._substep(k, S, dt, Pp, Pn, Cp, Cn, active, wind, ground, g)
            self._write(f, V.spread_values())
            self.frames_done += 1
            self.steps_done += 1
            yield f, total

    def _radius(self, ob, thickness, edge_len, grow):
        """Collision radius of a mesh's points: the thickness, at least a third of an edge on surfaces (so
        coarse meshes don't let things through) and at most one edge: a radius much wider than the edges makes
        every point overlap thousands of its neighbours (small, dense imports) and the collision search stalls."""
        if not len(edge_len):
            return thickness
        el = float(np.median(edge_len))
        rad = max(thickness, 0.35 * el) if grow else thickness
        rad = min(rad, max(el, 1e-5))
        if rad < 0.75 * thickness:
            self.notes.append(f"{ob.name}: collision thickness {rad * 1000:.2g} mm (its edges are finer than "
                              f"the preset's {thickness * 1000:g} mm)")
        return rad

    def _fill(self, ob, dg, r, what):
        P, ru = _fill_volume(ob, dg, r)
        if not len(P):
            raise RuntimeError(f"{ob.name}: no {what} fit inside (it needs a closed surface)")
        if abs(ru - r) > 0.01 * r:
            self.notes.append(f"{ob.name}: {what} {2000 * ru:.2g} mm across to fit its size "
                              f"({len(P):,}; the preset's {2000 * r:g} mm would need "
                              f"{'too many' if ru > r else 'too few'})")
        return P, ru

    def finish(self, cancelled=False):
        try:
            return self._finish(cancelled)
        finally:
            release(self)

    def _finish(self, cancelled=False):
        s, scene, V = self.s, self.scene, self.V
        el = time.time() - self.t0
        nf = self.frames_done
        if nf:
            build_outputs(scene, self.folder)
        s.cache_dir = self.folder
        extra = ""
        if V.torn:
            extra += f" · {V.torn:,} torn"
        if V.broken_glue:
            extra += f" · {V.broken_glue:,} glue broken"
        s.last_stats = (f"{'Stopped' if cancelled else 'Baked'} {nf} frames in {el:.1f}s ({el / max(1, nf):.2f}s/f)"
                        f" · {V.n:,} points{extra}" + "".join(f" · {n}" for n in self.notes))
        last = self.f0 + nf - 1
        scene.frame_set(self.ctx_frame if self.f0 <= self.ctx_frame <= last else self.f0)
        return s.last_stats


def simulate(context):
    b = Bake(context)
    try:
        for _ in b.run():
            pass
    except BaseException:
        release(b)
        raise
    return b.finish()


# --------------------------------------------------------------------------- output

def _abs(p):
    return bpy.path.abspath(p) if p.startswith("//") else p


def smooth_ok(me, max_faces=40_000, max_valence=16):
    """Subdivision only for coarse meshes: on dense imports, and where many edges meet (UV-sphere poles),
    a Subdivision Surface takes seconds and gigabytes on every frame change. Dense meshes look smooth anyway."""
    if len(me.polygons) > max_faces:
        return False
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    return not len(ev) or int(np.bincount(ev).max()) <= max_valence


def refresh_modifiers(scene):
    s = scene.aether_weaver
    for it in s.objects:
        if it.object is None:
            continue
        out = bpy.data.objects.get(PREFIX + it.object.name)
        if out is None or it.kind in ("GRAINS", "HAIR", "FLUID"):
            continue
        sol = out.modifiers.get("Thickness")
        if it.render_thickness > 0:
            sol = sol or out.modifiers.new("Thickness", "SOLIDIFY")
            sol.thickness, sol.offset = it.render_thickness, 0.0
        elif sol is not None:
            out.modifiers.remove(sol)
        sub = out.modifiers.get("Smooth")
        if it.smooth and smooth_ok(out.data):
            sub = sub or out.modifiers.new("Smooth", "SUBSURF")
            sub.levels, sub.render_levels = 1, 2
        elif sub is not None:
            out.modifiers.remove(sub)
        if sub is not None and sol is not None and list(out.modifiers).index(sub) > list(out.modifiers).index(sol):
            out.modifiers.move(list(out.modifiers).index(sub), 0)


def _points_tree(name, mat_, radius_attr=True):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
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


def _fluid_tree(name, mat_, radius):
    """Particles -> fog volume -> smooth surface mesh (falls back to spheres if the volume nodes are missing)."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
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
        p2v.inputs["Voxel Size"].default_value = radius * 0.6
        p2v.inputs["Radius"].default_value = radius * 2.2
        v2m = N.new("GeometryNodeVolumeToMesh")
        if "Threshold" in v2m.inputs:
            v2m.inputs["Threshold"].default_value = 0.3
        L.new(out, p2v.inputs["Points"])
        L.new(p2v.outputs["Volume"], v2m.inputs["Volume"])
        out = v2m.outputs["Mesh"]
        pos = N.new("GeometryNodeInputPosition")
        blur = N.new("GeometryNodeBlurAttribute")
        blur.data_type = "FLOAT_VECTOR"
        blur.inputs["Iterations"].default_value = 4
        L.new(pos.outputs["Position"], blur.inputs["Value"])
        sp = N.new("GeometryNodeSetPosition")
        L.new(out, sp.inputs["Geometry"])
        L.new(blur.outputs["Value"], sp.inputs["Position"])
        out = sp.outputs["Geometry"]
        ss = N.new("GeometryNodeSetShadeSmooth")
        L.new(out, ss.inputs["Geometry"])
        out = ss.outputs["Geometry"]
    except Exception:
        pass
    sm = N.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat_
    L.new(out, sm.inputs["Geometry"])
    L.new(sm.outputs["Geometry"], go.inputs[0])
    return ng


def _hair_tree(name, mat_, radius):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2c = N.new("GeometryNodeMeshToCurve")
    circ = N.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 6
    circ.inputs["Radius"].default_value = radius
    c2m = N.new("GeometryNodeCurveToMesh")
    L.new(gi.outputs[0], m2c.inputs["Mesh"])
    L.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    L.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    sm = N.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat_
    L.new(c2m.outputs["Mesh"], sm.inputs["Geometry"])
    L.new(sm.outputs["Geometry"], go.inputs[0])
    return ng


def build_outputs(scene, folder):
    s = scene.aether_weaver
    coll = bpy.data.collections.get(COLL) or bpy.data.collections.new(COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    st = np.load(os.path.join(folder, "static.npz"))
    for k, (name, kind) in enumerate(zip(st["names"].tolist(), st["kinds"].tolist())):
        src = bpy.data.objects.get(name)
        out_name = PREFIX + name
        old = bpy.data.objects.get(out_name)
        if old is not None:
            me_old = old.data
            bpy.data.objects.remove(old, do_unlink=True)
            if me_old.users == 0:
                bpy.data.meshes.remove(me_old)
        me = bpy.data.meshes.new(out_name)
        ob = bpy.data.objects.new(out_name, me)
        coll.objects.link(ob)
        it = next((x for x in s.objects if x.object == src), None)
        srcmats = [m for m in src.data.materials if m] if src is not None and hasattr(src.data, "materials") else []
        if kind in ("GRAINS", "HAIR", "FLUID"):
            m_ = srcmats[0] if srcmats else materials.default(kind)
            r_ = it.thickness if it else 0.005
            if kind == "FLUID" and "rad" in st and "p0" in st:
                r_ = float(st["rad"][int(st["p0"][k])])
            ng = {"GRAINS": lambda: _points_tree("AV_Grains", m_), "HAIR": lambda: _hair_tree("AV_Hair", m_, r_),
                  "FLUID": lambda: _fluid_tree("AV_Fluid", m_, r_)}[kind]()
            mod = ob.modifiers.new("Weaver", "NODES")
            mod.node_group = ng
        else:
            for m_ in srcmats or [materials.default(kind)]:
                me.materials.append(m_)
        ob["av_dir"] = folder
        ob["av_obj"] = k
        ob["av_topo"] = -1
        if src is not None:
            src.hide_viewport = src.hide_render = True
            src["av_hidden"] = True
    update(scene)
    refresh_modifiers(scene)


_cache = {}


def _get(key, loader, limit=40):
    if key not in _cache:
        if len(_cache) > limit:
            _cache.clear()
        _cache[key] = loader()
    return _cache[key]


def _rebuild_surface(me, used, local, uv, mi, sm):
    me.clear_geometry()
    nt = len(local)
    me.vertices.add(len(used))
    me.loops.add(nt * 3)
    me.polygons.add(nt)
    me.loops.foreach_set("vertex_index", local.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
    if nt:
        me.polygons.foreach_set("material_index", mi)
        me.polygons.foreach_set("use_smooth", sm)
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv.reshape(-1).astype(np.float32))


def _set_attr(me, name, vals, dtype="FLOAT"):
    a = me.attributes.get(name)
    if a is None or a.domain != "POINT":
        if a is not None:
            me.attributes.remove(a)
        a = me.attributes.new(name, dtype, "POINT")
    a.data.foreach_set("value", vals)


def update(scene):
    f = scene.frame_current
    for ob in [o for o in bpy.data.objects if o.get("av_dir")]:
        folder = _abs(ob["av_dir"])
        if not os.path.isdir(folder):
            continue
        st = _get(("static", folder), lambda: dict(np.load(os.path.join(folder, "static.npz"))))
        path = os.path.join(folder, f"v_{f:04d}.npz")
        if not os.path.isfile(path):
            fs = sorted(int(n[2:6]) for n in os.listdir(folder) if n.startswith("v_"))
            if not fs:
                continue
            path = os.path.join(folder, f"v_{(fs[0] if f < fs[0] else fs[-1]):04d}.npz")
        fr = _get(("frame", path), lambda: dict(np.load(path)), limit=6)
        X, orig, S, topo = fr["X"], fr["orig"], fr["S"], fr["topo"]
        k = int(ob["av_obj"])
        kind = str(st["kinds"][k])
        p0, n0 = int(st["p0"][k]), int(st["n"][k])
        me = ob.data
        if kind in ("GRAINS", "HAIR", "FLUID"):
            used = np.arange(p0, p0 + n0)
            if len(me.vertices) != n0:
                me.clear_geometry()
                me.vertices.add(n0)
                if kind == "HAIR":
                    E = st[f"edges_{k}"] - p0
                    me.edges.add(len(E))
                    me.edges.foreach_set("vertices", E.ravel().astype(np.int32))
            me.vertices.foreach_set("co", X[used].ravel())
            if kind == "GRAINS":
                _set_attr(me, "radius", st["rad"][used].astype(np.float32))
        else:
            tp = int(topo[k])
            tpath = os.path.join(folder, f"t_{k}_{tp:05d}.npz")
            T = _get(("topo", tpath), lambda: dict(np.load(tpath)))
            used, local = np.unique(T["tris"], return_inverse=True)
            if ob.get("av_topo") != tp or len(me.vertices) != len(used):
                srcs = T["src"]
                _rebuild_surface(me, used, local.reshape(-1, 3).astype(np.int32), st[f"uv_{k}"][srcs],
                                 st[f"mi_{k}"][srcs], st[f"sm_{k}"][srcs])
                ob["av_topo"] = tp
            me.vertices.foreach_set("co", X[used].ravel())
        _set_attr(me, "spread", S[orig[used]].astype(np.float32))
        me.update()


@persistent
def frame_handler(scene, *_):
    if scene.aether_weaver.baking:
        return
    update(scene)


def clear(scene):
    if _active is not None:
        raise RuntimeError(BUSY)
    for ob in [o for o in bpy.data.objects if o.get("av_dir")]:
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for ob in bpy.data.objects:
        if ob.get("av_hidden"):
            ob.hide_viewport = ob.hide_render = False
            del ob["av_hidden"]
    c = bpy.data.collections.get(COLL)
    if c is not None and not c.objects:
        bpy.data.collections.remove(c)
    _cache.clear()
