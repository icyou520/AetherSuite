"""Blender side: objects -> lattices -> solver -> PC2 caches played back by Mesh Cache modifiers."""

import os
import struct
import tempfile
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import air, fieldmask, lattice, solver, wind

MOD_NAME = "Aether Softbody"
SKIN = 0.012  # kg/m², inflated latex (a 28 cm party balloon weighs about 3 g)


def _mesh_arrays(ob, evaluated=False, depsgraph=None):
    if evaluated:
        ev = ob.evaluated_get(depsgraph)
        me = ev.to_mesh()
    else:
        me = ob.data
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    t = np.empty(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("vertices", t)
    out = v.reshape(-1, 3), t.reshape(-1, 3)
    if evaluated:
        ob.evaluated_get(depsgraph).to_mesh_clear()
    return out


def _world(M, p):
    M = np.array(M)
    return p @ M[:3, :3].T + M[:3, 3]


def _volume(v, t):
    """Enclosed volume, or None for an open / non-manifold surface (the lattice volume is used instead)."""
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    _u, cnt = np.unique(e, axis=0, return_counts=True)
    if len(cnt) == 0 or (cnt != 2).any():
        return None
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def cache_dir():
    if bpy.data.filepath:
        base = os.path.splitext(bpy.data.filepath)[0] + "_aether_cache"
        return os.path.join(base, "softbody")
    d = os.path.join(tempfile.gettempdir(), "aether_softbody")
    os.makedirs(d, exist_ok=True)
    return d


def write_pc2(path, frames, start):
    frames = np.asarray(frames, np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, frames.shape[1], float(start), 1.0, frames.shape[0]))
        f.write(frames.tobytes())


def _attach(ob, path, start):
    mod = ob.modifiers.get(MOD_NAME)
    if mod is None:
        mod = ob.modifiers.new(MOD_NAME, "MESH_CACHE")
    ob.modifiers.move(ob.modifiers.find(mod.name), 0)
    mod.cache_format = "PC2"
    mod.filepath = bpy.path.relpath(path) if bpy.data.filepath else path
    mod.frame_start = start
    mod.frame_scale = 1.0
    mod.play_mode = "SCENE"
    mod.time_mode = "FRAME"
    mod.deform_mode = "OVERWRITE"
    mod.interpolation = "LINEAR"
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    ob["as_cache"] = mod.filepath


def _sdf(ob, depsgraph, res=48):
    v, t = _mesh_arrays(ob, True, depsgraph)
    lo, hi = v.min(0), v.max(0)
    pad = max(float((hi - lo).max()) * 0.1, 0.05)
    return sdf_grid(v, t, lo - pad, hi + pad, float((hi - lo + 2 * pad).max() / res))


def sdf_grid(v, t, lo, hi, cell):
    bvh = BVHTree.FromPolygons([tuple(p) for p in v], [tuple(x) for x in t])
    n = np.maximum(np.ceil((hi - lo) / cell).astype(int) + 1, 2)
    ijk = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    pts = lo + ijk * cell
    d = np.empty(len(pts))
    for i, p in enumerate(pts):
        pv = Vector(p)
        loc, nrm, _f, dist = bvh.find_nearest(pv)
        d[i] = dist if (pv - loc).dot(nrm) >= 0 else -dist
    return d.reshape(tuple(n)), lo, cell


def _matrices(objs, scene, f0, f1):
    out = {ob.name: [] for ob in objs}
    keep = scene.frame_current
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        for ob in objs:
            out[ob.name].append(np.array(ob.matrix_world))
    scene.frame_set(keep)
    return {k: np.array(v) for k, v in out.items()}


def _pin_mask(ob, lat, vw, group, h, extra=None):
    vg = ob.vertex_groups.get(group) if group else None
    mask = np.zeros(len(lat["X"]), bool)
    pinned = set() if extra is None else set(np.nonzero(extra)[0].tolist())
    if vg is not None:
        for v in ob.data.vertices:
            for g in v.groups:
                if g.group == vg.index and g.weight > 0.5:
                    pinned.add(v.index)
    pinned = sorted(pinned)
    if not pinned:
        return mask
    kd = KDTree(len(pinned))
    for i, vi in enumerate(pinned):
        kd.insert(Vector(vw[vi]), i)
    kd.balance()
    for i, x in enumerate(lat["X"]):
        if kd.find(Vector(x))[2] < 0.9 * h:
            mask[i] = True
    return mask


def material_of(ob):
    p = ob.aether_soft
    return dict(E=p.stiffness_kpa * 1000.0, nu=p.poisson, rho=p.density, damping=p.damping,
                internal_damping=p.internal_damping, friction=p.friction, restitution=p.bounce,
                yield_=p.plastic_yield, creep=p.plastic_creep)


def simulate(context, progress=None):
    scene = context.scene
    s = scene.aether_softbody
    dg = context.evaluated_depsgraph_get()
    softs = [o for o in scene.objects if o.type == "MESH" and o.aether_soft.role == "SOFT" and o.visible_get()]
    cols = [o for o in scene.objects if o.type == "MESH" and o.aether_soft.role == "COLLIDER" and o.visible_get()]
    if not softs:
        raise RuntimeError("No soft bodies: select meshes and press Make Soft")
    f0, f1 = s.frame_start, s.frame_end
    for o in softs:
        m = o.modifiers.get(MOD_NAME)
        if m:
            m.show_viewport = m.show_render = False
    scene.frame_set(f0)
    mats = _matrices(softs + cols, scene, f0, f1)
    rng = np.random.default_rng(7)

    bodies = []
    t0 = time.time()
    for o in softs:
        p = o.aether_soft
        vl, tris = _mesh_arrays(o)
        M0 = mats[o.name][0]
        vw = _world(M0, vl)
        lat = lattice.build(vw, tris, p.resolution)
        mtid, mw = lattice.embed(lat, vw)
        spacing = lat["h"] * 0.6
        sp = lattice.sample_surface(vw, tris, spacing, rng)
        stid, sw = lattice.embed(lat, sp)
        mat = material_of(o)
        mat["yield"] = mat.pop("yield_")
        b = solver.Body(o.name, lat, mat, mtid, mw, stid, sw, sp, _volume(vw, tris),
                        _pin_mask(o, lat, vw, p.pin_group, lat["h"]))
        b.field = None
        if p.field_mode != "NONE" and fieldmask.weights(o, f0, len(vl), layer=p.field_layer) is not None:
            kd = KDTree(len(vw))
            for i, v in enumerate(vw):
                kd.insert(Vector(v), i)
            kd.balance()
            near = np.array([kd.find(Vector(x))[1] for x in lat["X"]], np.int64)
            b.field = dict(activate=p.field_mode == "ACTIVATE", thr=p.field_threshold, nv=len(vl), near=near,
                           layer=p.field_layer,
                           cell=lat["tets"][mtid], used=mw > 1e-6, reached=np.zeros(len(vl), bool),
                           static=b.pin_mask.copy())
        b.sp_radius = 0.5 * spacing
        if p.fill != "NONE":
            a, bb, c = vw[tris[:, 0]], vw[tris[:, 1]], vw[tris[:, 2]]
            b.gas = air.GAS[p.fill]
            b.skin_mass = SKIN * 0.5 * float(np.linalg.norm(np.cross(bb - a, c - a), axis=1).sum())
        if len(softs) > 1:
            h = lat["h"]
            b.rest_sdf = sdf_grid(vw, tris, vw.min(0) - 2 * h, vw.max(0) + 2 * h,
                                  max(h * 0.5, float((vw.max(0) - vw.min(0)).max() + 4 * h) / 72))
        b.pin_mats = mats[o.name]
        b.ob, b.M = o, mats[o.name]
        b.follow = p.follow_anim
        b.follow_until = (p.follow_release - f0) if p.follow_release > f0 else np.inf
        bodies.append(b)
    colliders = []
    for o in cols:
        sdf, lo, cell = _sdf(o, dg)
        colliders.append(solver.Collider(sdf, lo, cell, mats[o.name], o.aether_soft.friction, o.aether_soft.bounce))

    cfg = dict(substeps=s.substeps, iterations=s.iterations, gravity=-9.81 * s.gravity, floor=s.use_floor,
               floor_z=s.floor_height, self_collision=s.self_collision, thickness=s.thickness,
               wind=wind.series(scene, f0, f1))
    world = solver.World(bodies, colliders, cfg)
    fps = scene.render.fps / scene.render.fps_base

    def field_pins(f, k):
        for bi, b in enumerate(bodies):
            fd = b.field
            if fd is None:
                continue
            w = fieldmask.weights(b.ob, f, fd["nv"], layer=fd["layer"])
            if w is None:
                continue
            # a lattice node is held while any mesh vertex it carries is held, so no held vertex drifts
            held = w > fd["thr"]
            if fd["activate"]:
                fd["reached"] |= held
                held = ~fd["reached"]
            pin = held[fd["near"]]
            pin[fd["cell"][held][fd["used"][held]]] = True
            world.set_pins(bi, fd["static"] | pin, k)

    field_pins(f0, 0)
    for bi, b in enumerate(bodies):
        p = b.ob.aether_soft
        extra = None
        if p.inherit_motion and len(b.M) > 1:
            off = world.body_off[bi][0]
            X = world.x[off:off + len(b.lat["X"])]
            D = b.M[1] @ np.linalg.inv(b.M[0])
            extra = (X @ D[:3, :3].T + D[:3, 3] - X) * fps
        world.set_initial_velocity(bi, p.velocity, p.spin, extra)
    setup = time.time() - t0

    frames = [[world.mesh_positions(bi)] for bi in range(len(bodies))]
    t1 = time.time()
    n = f1 - f0
    for k in range(n):
        field_pins(f0 + k + 1, k)
        world.step_frame(k, fps)
        for bi in range(len(bodies)):
            frames[bi].append(world.mesh_positions(bi))
        if progress:
            progress(k + 1, n)
    solve = time.time() - t1

    folder = cache_dir()
    for bi, b in enumerate(bodies):
        local = []
        for k, P in enumerate(frames[bi]):
            Mi = np.linalg.inv(b.M[min(k, len(b.M) - 1)])
            local.append(P @ Mi[:3, :3].T + Mi[:3, 3])
        safe = bpy.path.clean_name(b.ob.name)
        path = os.path.join(folder, f"{safe}.pc2")
        write_pc2(path, local, f0)
        _attach(b.ob, path, f0)
        m = b.ob.modifiers.get(MOD_NAME)
        m.show_viewport = m.show_render = True
    scene.frame_set(scene.frame_current)
    stats = dict(bodies=len(bodies), points=world.N, tets=len(world.tets), edges=len(world.edges),
                 frames=n, setup=setup, solve=solve, ms_per_frame=1000 * solve / max(n, 1))
    s.last_stats = (f"{stats['points']} pts · {stats['tets']} tets · "
                    f"{stats['ms_per_frame']:.0f} ms/frame · {solve:.1f}s")
    return stats


def clear(scene):
    for o in scene.objects:
        m = o.modifiers.get(MOD_NAME)
        if m:
            o.modifiers.remove(m)
        if "as_cache" in o:
            del o["as_cache"]
