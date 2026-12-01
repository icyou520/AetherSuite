"""Bake field layers over a mesh object, remap them into output masks, and play them back each frame.

Each layer has its own folder (layer.cache). The object carries ob["afd_layers"] = {layer name: folder}
for the simulations, and ob["afd_dir"] = the active layer's folder (what a sim reads when it names no layer)."""

import json
import os
import re
import shutil
import tempfile
import time

import bpy
import numpy as np

from . import fieldmask, solvers
from .params import PARAMS, prop_name

PREVIEW = "Field Preview"


# --------------------------------------------------------------------------- folders + layers

def cache_root():
    fp = bpy.data.filepath
    if fp:
        d = os.path.join(os.path.dirname(fp), os.path.splitext(os.path.basename(fp))[0] + "_aether_cache", "fields")
    else:
        d = os.path.join(tempfile.gettempdir(), "aether_fields")
    os.makedirs(d, exist_ok=True)
    return d


def _safe(name):
    return re.sub(r"[^\w\-. ]+", "_", name).strip() or "field"


def layer_dir(ob, layer):
    return os.path.join(cache_root(), _safe(ob.name), _safe(layer.name))


def attr_name(layer):
    return layer.output_name or layer.name


def active(ob):
    f = ob.aether_field
    if not f.layers:
        return None
    return f.layers[min(max(f.index, 0), len(f.layers) - 1)]


def sync(ob):
    """Publish the layer folders on the object for the simulations (only writes when something changed)."""
    f = ob.aether_field
    lays = {l.name: l.cache for l in f.layers if l.cache}
    cur = ob.get("afd_layers")
    if cur is None or dict(cur) != lays:
        if lays:
            ob["afd_layers"] = lays
        elif "afd_layers" in ob:
            del ob["afd_layers"]
    a = active(ob)
    d = a.cache if a is not None and a.cache else next(iter(lays.values()), "")
    if ob.get("afd_dir", "") != d:
        if d:
            ob["afd_dir"] = d
        elif "afd_dir" in ob:
            del ob["afd_dir"]


def _remove_dir(d):
    d = bpy.path.abspath(d) if d else ""
    if d and os.path.isdir(d) and os.path.isfile(os.path.join(d, "meta.json")):
        shutil.rmtree(d, ignore_errors=True)


def clear_layer(ob, layer):
    _remove_dir(layer.cache)
    layer.cache = ""
    me = ob.data
    a = me.attributes.get(attr_name(layer))
    if a is not None:
        me.attributes.remove(a)
    vg = ob.vertex_groups.get(attr_name(layer))
    if vg is not None:
        ob.vertex_groups.remove(vg)


def clear(ob):
    for l in ob.aether_field.layers:
        clear_layer(ob, l)
    a = ob.data.color_attributes.get(PREVIEW)
    if a is not None:
        ob.data.color_attributes.remove(a)
    for k in ("afd_dir", "afd_layers"):
        if k in ob:
            del ob[k]


# --------------------------------------------------------------------------- mesh + seeds

def mesh_arrays(ob):
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    nr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nr)
    nr = nr.reshape(n, 3)
    ed = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", ed)
    mw = np.array(ob.matrix_world, np.float32)
    co_w = co @ mw[:3, :3].T + mw[:3, 3]
    nr_w = nr @ np.linalg.inv(mw[:3, :3])
    nr_w /= np.maximum(np.linalg.norm(nr_w, axis=1, keepdims=True), 1e-9)
    return co_w, ed.reshape(-1, 2), nr_w


def _tris(ob):
    me = ob.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def _projector(co, tris):
    """Closest point on the (world-space) surface and its normal."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(c) for c in co.tolist()], tris.tolist(), all_triangles=True)

    def project(p):
        loc, nrm, _i, _d = bvh.find_nearest(Vector(p))
        if loc is None:
            return np.asarray(p, np.float64), np.array((0.0, 0.0, 1.0))
        return np.array(loc, np.float64), np.array(nrm, np.float64)

    return project


def _path_normals(G, P):
    """Outward surface normal (world) at each path point, oriented by the nearest vertex normal."""
    from mathutils import kdtree
    kd = kdtree.KDTree(G.n)
    for k, c in enumerate(G.co):
        kd.insert(c, k)
    kd.balance()
    proj = getattr(G, "project", None)
    N = np.zeros((len(P), 3), np.float64)
    for k, p in enumerate(P):
        vn = G.normals[kd.find(p)[1]]
        n = proj(p)[1] if proj is not None else vn
        N[k] = n if np.dot(n, vn) >= 0 else -n
    return N


def group_weights(ob, name):
    vg = ob.vertex_groups.get(name)
    n = len(ob.data.vertices)
    w = np.zeros(n, np.float32)
    if vg is None:
        return w
    gi = vg.index
    for v in ob.data.vertices:
        for g in v.groups:
            if g.group == gi:
                w[v.index] = g.weight
                break
    return w


def _animated(o):
    while o is not None:
        if o.animation_data and (o.animation_data.action or o.animation_data.drivers):
            return True
        if o.constraints:
            return True
        o = o.parent
    return False


def make_sources(context, ob, s, G):
    """Return sources(frame) -> float32[n] for the layer's seed settings."""
    n = G.n
    mode = s.seed_mode
    rng = np.random.default_rng(s.seed_random)
    if mode == "NONE":
        z = np.zeros(n, np.float32)
        return lambda f: z
    if mode == "VGROUP":
        w = group_weights(ob, s.seed_group)
        return lambda f: w
    if mode == "RANDOM":
        w = np.zeros(n, np.float32)
        r = max(s.seed_radius, G.h * 1.5)
        for c in G.co[rng.choice(n, min(n, max(1, s.seed_count)), replace=False)]:
            d = np.linalg.norm(G.co - c, axis=1)
            np.maximum(w, np.clip((r - d) / (r * 0.3), 0.0, 1.0), out=w)
        return lambda f: w
    if mode in ("HIGHEST", "LOWEST"):
        z = G.co[:, 2]
        lo, hi = float(z.min()), float(z.max())
        band = max((hi - lo) * s.seed_band, G.h * 1.5)
        w = (z >= hi - band) if mode == "HIGHEST" else (z <= lo + band)
        w = w.astype(np.float32)
        return lambda f: w
    if mode == "OBJECT":
        so = s.seed_object
        if so is None:
            z = np.zeros(n, np.float32)
            return lambda f: z
        scene = context.scene
        anim = _animated(so)
        radius = s.seed_radius

        def at(f):
            if anim and scene.frame_current != f:
                scene.frame_set(int(f))
            c = np.array(so.matrix_world.translation, np.float32)
            r = radius * max(so.matrix_world.to_scale())
            d = np.linalg.norm(G.co - c, axis=1)
            return np.clip((r - d) / max(r * 0.25, G.h), 0.0, 1.0).astype(np.float32)

        if not anim:
            w = at(scene.frame_current)
            return lambda f: w
        return at
    z = np.zeros(n, np.float32)
    return lambda f: z


def solver_params(s):
    return {key: getattr(s, prop_name(s.solver, key)) for key, *_ in PARAMS[s.solver]}


# --------------------------------------------------------------------------- bake

def frame_range(scene, s):
    f0, f1 = (scene.frame_start, scene.frame_end) if s.use_scene_range else (s.frame_start, s.frame_end)
    return f0, max(f1, f0)


def bake(context, ob, layer=None, progress=None):
    s = layer if layer is not None else active(ob)
    if s is None:
        raise RuntimeError("No field layer to bake")
    scene = context.scene
    f0, f1 = frame_range(scene, s)
    frames = list(range(f0, f1 + 1))
    keep = scene.frame_current
    t = time.time()
    co, ed, nr = mesh_arrays(ob)
    if len(ed) == 0:
        raise RuntimeError("The mesh has no edges")
    G = solvers.Graph(co, ed, nr, seed=s.seed_random)
    G.tris = _tris(ob)
    if len(G.tris):
        G.project = _projector(co, G.tris)
    src = make_sources(context, ob, s, G)
    chans = [c[0] for c in solvers.CHANNELS[s.solver]]
    out = {c: np.zeros((len(frames), G.n), np.uint8) for c in chans}
    fps = scene.render.fps / scene.render.fps_base
    gen = solvers.simulate(s.solver, G, solver_params(s), frames, fps, src)
    for k, res in enumerate(gen):
        for c in chans:
            out[c][k] = np.clip(res[c] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if progress:
            progress(k / len(frames))
    if scene.frame_current != keep:
        scene.frame_set(keep)

    d = layer_dir(ob, s)
    _remove_dir(d)
    if s.cache and os.path.normpath(bpy.path.abspath(s.cache)) != os.path.normpath(d):
        _remove_dir(s.cache)
    os.makedirs(d, exist_ok=True)
    for c in chans:
        np.save(os.path.join(d, f"ch_{c}.npy"), out[c])
    paths = getattr(G, "paths", None)
    if paths is not None and len(paths["P"]):
        # paths are stored in the object's local space, birth as a scene frame
        Mi = np.linalg.inv(np.array(ob.matrix_world, np.float64))
        P = paths["P"].astype(np.float64) @ Mi[:3, :3].T + Mi[:3, 3]
        scale = float(np.cbrt(abs(np.linalg.det(Mi[:3, :3])))) or 1.0
        N = _path_normals(G, paths["P"]) @ np.linalg.inv(Mi[:3, :3])
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        np.savez(os.path.join(d, "paths.npz"), P=P.astype(np.float32), birth=(f0 + paths["T"] * fps).astype(np.float32),
                 parent=paths["parent"], W=(paths["W"] * scale).astype(np.float32), gen=paths["gen"],
                 N=N.astype(np.float32))
    meta = dict(start=f0, frames=len(frames), verts=G.n, solver=s.solver, version=2, layer=s.name,
                solver_label=dict((x[0], x[1]) for x in solvers.SOLVERS)[s.solver], seconds=round(time.time() - t, 2),
                paths=bool(paths is not None and len(paths["P"])))
    s.cache = bpy.path.relpath(d) if bpy.data.filepath else d
    remap(ob, s, meta, G)
    sync(ob)
    return meta


def remap(ob, s, meta=None, G=None):
    """Rebuild mask.npy from the raw channel with the output settings (no re-solve)."""
    d = bpy.path.abspath(s.cache) if s.cache else ""
    if not d or (not os.path.isfile(os.path.join(d, "meta.json")) and meta is None):
        return False
    if meta is None:
        with open(os.path.join(d, "meta.json")) as fh:
            meta = json.load(fh)
    chans = solvers.CHANNELS[meta["solver"]]
    ch = s.channel if any(c[0] == s.channel for c in chans) else chans[0][0]
    p = os.path.join(d, f"ch_{ch}.npy")
    if not os.path.isfile(p):
        return False
    raw = np.load(p).astype(np.float32) * (1.0 / 255.0)
    lo, hi = s.low, max(s.high, s.low + 1e-3)
    m = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    if s.contrast != 1.0:
        m = m ** (1.0 / max(s.contrast, 1e-3))
    if s.invert:
        m = 1.0 - m
    if s.smooth > 0:
        if G is None and meta["verts"] == len(ob.data.vertices):
            co, ed, nr = mesh_arrays(ob)
            G = solvers.Graph(co, ed, nr)
        if G is not None:
            for k in range(len(m)):
                m[k] = G.smooth(m[k], s.smooth)
    m = np.clip(m * s.strength, 0.0, 1.0)
    np.save(os.path.join(d, "mask.npy"), (m * 255.0 + 0.5).astype(np.uint8))
    meta["channel"] = ch
    meta["channel_label"] = next(c[1] for c in chans if c[0] == ch)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return True


def load_paths(layer):
    d = bpy.path.abspath(layer.cache) if layer.cache else ""
    p = os.path.join(d, "paths.npz")
    if not d or not os.path.isfile(p):
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- playback

def ramp(w, color):
    c = np.array(color, np.float32)
    lo = np.array((0.04, 0.04, 0.05), np.float32)
    rgb = lo + (c - lo) * w[:, None] + np.clip(w[:, None] - 0.75, 0, 1) * 2.0 * (1.0 - c)
    return np.concatenate([np.clip(rgb, 0, 1), np.ones((len(w), 1), np.float32)], 1)


def layer_weights(ob, layer, frame):
    if not layer.cache:
        return None
    return fieldmask.weights(ob, frame, layer=layer.name)


def apply(ob, frame):
    """Write every baked layer's value into its attribute (and vertex group), preview colors for the active one."""
    if ob.mode == "EDIT" or ob.type != "MESH":
        return
    me = ob.data
    act = active(ob)
    wrote = False
    for l in ob.aether_field.layers:
        w = layer_weights(ob, l, frame)
        if w is None:
            continue
        name = attr_name(l)
        a = me.attributes.get(name)
        if a is None or a.domain != "POINT" or a.data_type != "FLOAT":
            if a is not None:
                me.attributes.remove(a)
            a = me.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", w)
        wrote = True
        if l.write_group:
            vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
            q = np.round(w * 32.0).astype(np.int32)
            zero = np.flatnonzero(q == 0).tolist()
            if zero:
                vg.remove(zero)
            for level in np.unique(q[q > 0]):
                vg.add(np.flatnonzero(q == level).tolist(), float(level) / 32.0, "REPLACE")
        if l == act and l.preview:
            pa = me.color_attributes.get(PREVIEW)
            if pa is None:
                pa = me.color_attributes.new(PREVIEW, "FLOAT_COLOR", "POINT")
            pa.data.foreach_set("color", ramp(w, l.color).ravel())
            if me.color_attributes.active_color_name != PREVIEW:
                me.color_attributes.active_color = pa
    if wrote:
        me.update()


def apply_all(scene):
    f = scene.frame_current + scene.frame_subframe
    for ob in scene.objects:
        if ob.type == "MESH" and ob.aether_field.enabled and ob.aether_field.layers:
            try:
                sync(ob)
                apply(ob, f)
            except Exception as e:
                print("Aether Fields:", ob.name, e)
