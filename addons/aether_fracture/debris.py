"""Secondary debris: break detection from baked RBD, ballistic chip sim, GN instancing."""

import math
import os

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent

POINTS_NAME = "AF_Debris"
CHIPS = "AF_DebrisChips"
GN_NAME = "AF_DebrisInstancer"
N_VARIANTS = 6

_cache = {}


# --------------------------------------------------------------------------- events

def detect_events(xf, objs, bonds, fps, f0, sep_m=0.01):
    """Bond breaks (seam separation) + hard impacts (sudden velocity change)."""
    F, N = xf.shape[:2]
    events = []
    if bonds:
        I = np.array([b[0] for b in bonds])
        J = np.array([b[1] for b in bonds])
        A = np.array([b[2] for b in bonds])
        C = np.array([list(b[3]) + [1.0] for b in bonds])
        inv0 = np.linalg.inv(xf[0])
        ci = np.einsum("bij,bj->bi", inv0[I], C)
        cj = np.einsum("bij,bj->bi", inv0[J], C)
        broken = np.full(len(bonds), -1)
        for f in range(1, F):
            pi = np.einsum("bij,bj->bi", xf[f][I], ci)[:, :3]
            pj = np.einsum("bij,bj->bi", xf[f][J], cj)[:, :3]
            sep = np.linalg.norm(pi - pj, axis=1)
            new = (broken < 0) & (sep > sep_m)
            for b in np.nonzero(new)[0]:
                broken[b] = f
                p = 0.5 * (pi[b] + pj[b])
                vi = _point_vel(xf, I[b], f, ci[b], fps)
                vj = _point_vel(xf, J[b], f, cj[b], fps)
                events.append((f, p, 0.5 * (vi + vj), float(A[b])))
        n_broken = int((broken >= 0).sum())
    else:
        n_broken = 0
    pos = xf[:, :, :3, 3]
    vel = np.diff(pos, axis=0) * fps
    acc = np.linalg.norm(np.diff(vel, axis=0), axis=2)
    sizes = np.array([max(o.dimensions) for o in objs])
    for f, i in zip(*np.nonzero(acc > 2.5)):
        events.append((int(f) + 1, pos[f + 1, i] - np.array([0, 0, sizes[i] * 0.3]),
                       vel[f + 1, i] * 0.3, float(sizes[i] ** 2 * 0.15)))
    events.sort(key=lambda e: e[0])
    return events, n_broken


def _point_vel(xf, i, f, c_local, fps):
    a = (xf[f - 1][i] @ c_local)[:3]
    b = (xf[f][i] @ c_local)[:3]
    return (b - a) * fps


# --------------------------------------------------------------------------- particles

def simulate(events, cfg, fps, F, ground_z=0.0, seed=0):
    rng = np.random.default_rng(seed)
    max_d = int(cfg["max_debris"])
    if max_d <= 0 or not events:
        return None
    w = np.array([e[3] for e in events]) * cfg["debris_per_m2"]
    want = np.clip(np.round(w), 0, 40).astype(int)
    if want.sum() > max_d:
        want = np.floor(want * max_d / want.sum()).astype(int)
    D = int(want.sum())
    if D == 0:
        return None
    spawn = np.zeros(D, dtype=np.int32)
    p = np.zeros((D, 3))
    v = np.zeros((D, 3))
    k = 0
    for (f, pe, ve, _), n in zip(events, want):
        if n == 0:
            continue
        spawn[k:k + n] = f
        p[k:k + n] = pe + rng.normal(0, 0.02, (n, 3))
        d = rng.normal(0, 1, (n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        v[k:k + n] = ve + d * cfg["debris_spread_ms"] * rng.uniform(0.3, 1.0, (n, 1))
        k += n
    lmin, lmax = math.log(cfg["debris_min_m"]), math.log(cfg["debris_max_m"])
    size = np.exp(lmin + (lmax - lmin) * rng.random(D) ** 2.2)
    q = rng.normal(0, 1, (D, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w_ang = rng.normal(0, 1, (D, 3)) * (6.0 + 30.0 * (cfg["debris_min_m"] / size)[:, None] ** 0.3)
    var = rng.integers(0, N_VARIANTS, D).astype(np.int32)

    P = np.zeros((F, D, 3), dtype=np.float32)
    Q = np.zeros((F, D, 4), dtype=np.float32)
    S = np.zeros((F, D), dtype=np.float32)
    sub = 4
    dt = 1.0 / (fps * sub)
    g = np.array([0.0, 0.0, -9.81])
    drag = 0.6 + 0.02 / size
    rest_z = ground_z + size * 0.35
    alive = np.zeros(D, dtype=bool)
    for f in range(F):
        alive |= spawn <= f
        if alive.any():
            a = alive
            for _ in range(sub):
                v[a] += g * dt
                v[a] *= (1.0 - np.minimum(drag[a] * dt, 0.5))[:, None]
                p[a] += v[a] * dt
                hit = a & (p[:, 2] < rest_z) & (v[:, 2] < 0)
                if hit.any():
                    p[hit, 2] = rest_z[hit]
                    v[hit, 2] *= -0.12
                    v[hit, :2] *= 0.35
                    w_ang[hit] *= 0.5
                ang = np.linalg.norm(w_ang[a], axis=1)
                if ang.size:
                    axis = w_ang[a] / (ang[:, None] + 1e-9)
                    h = 0.5 * ang * dt
                    dq = np.concatenate([np.cos(h)[:, None], axis * np.sin(h)[:, None]], axis=1)
                    Q_a = q[a]
                    q[a] = _qmul(dq, Q_a)
            grounded = alive & (p[:, 2] <= rest_z + 1e-3) & (np.linalg.norm(v, axis=1) < 0.15)
            v[grounded] = 0.0
            w_ang[grounded] = 0.0
        P[f] = p
        Q[f] = q
        S[f] = np.where(alive, size, 0.0)
    return {"pos": P, "rot": Q, "scale": S, "var": var}


def _qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=1)


def save_cache(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **data)
    _cache.pop(path, None)


def cache_dir():
    if bpy.data.filepath:
        return bpy.path.abspath("//aether_fracture_cache")
    return os.path.join(bpy.app.tempdir or "/tmp", "aether_fracture_cache")


# --------------------------------------------------------------------------- chips & GN

def make_chips(interior_mat, elong, seed=0):
    coll = bpy.data.collections.get(CHIPS) or bpy.data.collections.new(CHIPS)
    for o in list(coll.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    rng = np.random.default_rng(seed)
    flat = elong > 2.0 and elong < 4.0
    for k in range(N_VARIANTS):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
        for vert in bm.verts:
            vert.co *= rng.uniform(0.6, 1.15)
        if flat:
            sc = (rng.uniform(0.8, 1.3), rng.uniform(0.6, 1.0), 0.12)
        else:
            sc = (max(1.0, elong) * rng.uniform(0.8, 1.2), rng.uniform(0.7, 1.0), rng.uniform(0.5, 0.9))
        bmesh.ops.scale(bm, vec=sc, verts=bm.verts)
        bmesh.ops.convex_hull(bm, input=bm.verts)
        me = bpy.data.meshes.new(f"AF_Chip_{k}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(interior_mat)
        o = bpy.data.objects.new(me.name, me)
        o.location = (0, 0, 0)
        coll.objects.link(o)
    return coll


def _gn_tree(chips):
    ng = bpy.data.node_groups.get(GN_NAME)
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(GN_NAME, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    L = ng.links
    gin = N.new("NodeGroupInput")
    gout = N.new("NodeGroupOutput")
    inst = N.new("GeometryNodeInstanceOnPoints")
    coll = N.new("GeometryNodeCollectionInfo")
    coll.inputs["Collection"].default_value = chips
    coll.inputs["Separate Children"].default_value = True
    coll.inputs["Reset Children"].default_value = True
    a_var = N.new("GeometryNodeInputNamedAttribute")
    a_var.data_type = "INT"
    a_var.inputs["Name"].default_value = "af_var"
    a_rot = N.new("GeometryNodeInputNamedAttribute")
    a_rot.data_type = "QUATERNION"
    a_rot.inputs["Name"].default_value = "af_rot"
    a_sc = N.new("GeometryNodeInputNamedAttribute")
    a_sc.data_type = "FLOAT"
    a_sc.inputs["Name"].default_value = "af_scale"
    cmp = N.new("FunctionNodeCompare")
    cmp.data_type = "FLOAT"
    cmp.operation = "GREATER_THAN"
    cmp.inputs["B"].default_value = 0.0
    L.new(gin.outputs[0], inst.inputs["Points"])
    L.new(coll.outputs[0], inst.inputs["Instance"])
    inst.inputs["Pick Instance"].default_value = True
    L.new(a_var.outputs["Attribute"], inst.inputs["Instance Index"])
    L.new(a_rot.outputs["Attribute"], inst.inputs["Rotation"])
    L.new(a_sc.outputs["Attribute"], inst.inputs["Scale"])
    L.new(a_sc.outputs["Attribute"], cmp.inputs["A"])
    L.new(cmp.outputs["Result"], inst.inputs["Selection"])
    L.new(inst.outputs["Instances"], gout.inputs[0])
    return ng


def build_points_object(scene, data, path, f0, fx, chips):
    D = data["pos"].shape[1]
    me = bpy.data.meshes.new(POINTS_NAME)
    me.vertices.add(D)
    me.attributes.new("af_var", "INT", "POINT").data.foreach_set("value", data["var"])
    me.attributes.new("af_rot", "QUATERNION", "POINT")
    me.attributes.new("af_scale", "FLOAT", "POINT")
    ob = bpy.data.objects.new(POINTS_NAME, me)
    fx.objects.link(ob)
    ob["af_cache"] = path
    ob["af_frame_start"] = f0
    mod = ob.modifiers.new("AF Debris", "NODES")
    mod.node_group = _gn_tree(chips)
    update_points(ob, scene.frame_current)
    return ob


def _load(path):
    path = bpy.path.abspath(path)
    rec = _cache.get(path)
    if rec is None and os.path.exists(path):
        z = np.load(path)
        rec = {k: z[k] for k in z.files}
        _cache[path] = rec
    return rec


def update_points(ob, frame):
    rec = _load(ob.get("af_cache", ""))
    me = ob.data
    if rec is None or len(me.vertices) != rec["pos"].shape[1]:
        return
    F = rec["pos"].shape[0]
    f = min(max(int(frame) - int(ob.get("af_frame_start", 1)), 0), F - 1)
    me.vertices.foreach_set("co", rec["pos"][f].ravel())
    me.attributes["af_rot"].data.foreach_set("value", rec["rot"][f].ravel())
    me.attributes["af_scale"].data.foreach_set("value", rec["scale"][f])
    me.update()


@persistent
def frame_handler(scene, depsgraph=None):
    ob = scene.objects.get(POINTS_NAME)
    if ob is not None and ob.type == "MESH":
        update_points(ob, scene.frame_current)


def register():
    if frame_handler not in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.append(frame_handler)


def unregister():
    if frame_handler in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(frame_handler)
