"""Tools every Aether panel shares (copied into each add-on):

Remove Sim       puts an object (and, when it was the last one, the add-on's scene settings) back exactly as
                 they were before the first blue preset was applied.
Make Real Size   scales an object to the size of the real thing its preset simulates, keeping it on what it
                 rests on, and re-applies the preset.
Check Scene      lists the problems that silently spoil a sim (holes, mirrored scale, giant objects, starting
                 under the ground or inside a collider, nothing to land on...).
Add Wind         one Blender Wind field every Aether solver reads (see wind.py).
Export           Alembic (meshes and points), the VDB sequence (volumes), or a self-contained copy baked to
                 shape keys / keyframes that plays without the add-on."""

import glob
import json
import os
import shutil

import bmesh
import bpy
import numpy as np
from bpy.props import StringProperty
from mathutils import Matrix, Vector

from . import anim, colliders, wind

STORE = "aether_qol"
EXPORTS = "Aether Exports"

ID_COLL = {"Object": "objects", "Material": "materials", "Collection": "collections", "Image": "images",
           "Mesh": "meshes", "Text": "texts", "NodeTree": "node_groups", "Camera": "cameras", "Light": "lights",
           "Action": "actions", "Volume": "volumes", "Curve": "curves", "World": "worlds", "Texture": "textures"}

# (typical size m, smallest and largest size that still behaves like the real thing) per add-on and preset
TYPICAL = {
    "softbody": dict(BALLOON=(0.3, 0.12, 0.9), JELLO=(0.12, 0.04, 0.5), GUMMY=(0.03, 0.01, 0.15),
                     SILICONE=(0.1, 0.02, 0.5), RUBBER=(0.07, 0.02, 0.4), FOAM=(0.3, 0.05, 1.5),
                     FLESH=(0.3, 0.05, 1.5), CLAY=(0.1, 0.02, 0.6)),
    "cloth": dict(SILK=(1.2, 0.2, 5.0), COTTON=(1.2, 0.2, 5.0), DENIM=(1.0, 0.2, 4.0), LEATHER=(0.8, 0.1, 3.0),
                  RUBBER=(0.5, 0.05, 3.0), PAPER=(0.3, 0.05, 1.5), PLASTIC=(1.0, 0.1, 5.0)),
    "weaver": dict(CLOTH=(1.2, 0.2, 5.0), BALLOON=(0.3, 0.12, 0.9), BALLOON_POP=(0.3, 0.12, 0.9),
                   PILLOW=(0.6, 0.3, 1.2), JELLY=(0.12, 0.04, 0.5), WAX=(0.15, 0.04, 0.6), HAIR=(0.3, 0.05, 2.0),
                   SAND=(0.3, 0.05, 3.0), WET_SAND=(0.3, 0.05, 3.0), CRUMBLE=(0.3, 0.05, 3.0),
                   BURN=(1.0, 0.2, 4.0), SHRINK_WRAP=(0.5, 0.05, 3.0), GOO=(0.15, 0.03, 0.6),
                   WATER=(0.3, 0.05, 3.0)),
    "fluids": dict(WATER=(0.5, 0.05, 5.0), HONEY=(0.1, 0.02, 0.5), OIL=(0.2, 0.03, 1.0), SLIME=(0.15, 0.03, 0.8),
                   LAVA=(1.0, 0.2, 20.0), CHOCOLATE=(0.1, 0.02, 0.4), ICE_CREAM=(0.08, 0.02, 0.3),
                   WAX=(0.15, 0.04, 0.6)),
    "fracture": dict(CONCRETE=(1.0, 0.15, 6.0), BRICK=(1.5, 0.3, 6.0), GLASS=(0.6, 0.05, 3.0),
                     WOOD=(1.0, 0.1, 5.0), MARBLE=(0.6, 0.1, 3.0)),
    "smoke": dict(CAMPFIRE=(0.8, 0.2, 3.0), CIGARETTE=(0.09, 0.01, 0.4), EXPLOSION=(2.0, 0.3, 20.0),
                  OIL_FIRE=(2.0, 0.3, 10.0), DRY_ICE=(0.5, 0.1, 3.0), STEAM_JET=(0.2, 0.03, 1.5),
                  ROCKET_PLUME=(1.0, 0.1, 10.0), CANDLE_SNUFF=(0.1, 0.01, 0.4), DUST_IMPACT=(0.5, 0.05, 5.0)),
    "mpm": dict(JELLY=(0.15, 0.03, 1.0), RUBBER=(0.1, 0.02, 1.0), SNOW=(0.3, 0.05, 5.0), WET_SNOW=(0.3, 0.05, 5.0),
                SAND=(0.4, 0.05, 5.0), WET_SAND=(0.4, 0.05, 5.0), WATER=(0.5, 0.05, 5.0), HONEY=(0.1, 0.01, 0.5),
                MUD=(0.5, 0.05, 5.0), TOOTHPASTE=(0.03, 0.005, 0.3), CLAY=(0.15, 0.02, 1.0), DOUGH=(0.15, 0.02, 1.0),
                SLIME=(0.15, 0.02, 1.0), METAL=(0.2, 0.02, 2.0), FOAM=(0.3, 0.03, 2.0), LAVA=(1.0, 0.1, 20.0),
                CHOCOLATE=(0.1, 0.02, 0.5), WAX=(0.15, 0.03, 0.6), BRITTLE=(0.5, 0.05, 5.0)),
}


class Config:
    """What the shared tools need to know about one add-on.

    targets(context)  objects its blue preset operator changes
    clear(context)    deletes its bake (or None)
    outputs(scene)    objects its bake produced (for export)
    frames(scene)     (first, last) frame it simulates
    ground(scene)     (enabled, height) of its ground, or None when it has no ground of its own
    label_of(pid)     a preset's display name
    volume            presets that fill the inside of the mesh (need a closed surface)
    floaters          presets that rise rather than fall
    extra(context, obs) add-on specific (level, text) issues"""

    def __init__(self, key, label, prefix, scene_attr, preset_op, targets, obj_attrs=(), clear=None,
                 outputs=None, frames=None, ground=None, label_of=None, volume=(), floaters=(), extra=None):
        self.key, self.label, self.prefix, self.scene_attr = key, label, prefix, scene_attr
        self.preset_op, self.targets, self.obj_attrs, self.clear = preset_op, targets, tuple(obj_attrs), clear
        self.outputs, self.ground, self.label_of, self.extra = outputs, ground, label_of, extra
        self.frames = frames or (lambda scene: (scene.frame_start, scene.frame_end))
        self.volume, self.floaters = set(volume), set(floaters)


# --------------------------------------------------------------------------- settings snapshots

def _snap(pg):
    """Plain, JSON-safe copy of a PropertyGroup: values, ID pointers (by name), nested groups, collections."""
    out = {}
    for prop in pg.bl_rna.properties:
        k = prop.identifier
        if k == "rna_type":
            continue
        if prop.type == "POINTER":
            v = getattr(pg, k)
            if isinstance(v, bpy.types.PropertyGroup):
                out[k] = ["GROUP", _snap(v)]
            elif not prop.is_readonly and (v is None or isinstance(v, bpy.types.ID)):
                out[k] = ["ID", v.name if v is not None else None, prop.fixed_type.identifier]
            continue
        if prop.type == "COLLECTION":
            base = getattr(getattr(prop, "fixed_type", None), "base", None)
            if base is not None and base.identifier == "PropertyGroup":
                out[k] = ["COLL", [_snap(it) for it in getattr(pg, k)]]
            continue
        if prop.is_readonly:
            continue
        if pg.is_property_set(k):
            v = pg[k]
            out[k] = ["SET", v.to_list() if hasattr(v, "to_list") else v]
        else:
            out[k] = ["UNSET"]
    return out


def _restore(pg, snap):
    for k, rec in snap.items():
        kind = rec[0]
        try:
            if kind == "GROUP":
                _restore(getattr(pg, k), rec[1])
            elif kind == "COLL":
                items = getattr(pg, k)
                items.clear()
                for s in rec[1]:
                    _restore(items.add(), s)
            elif kind == "SET":
                pg[k] = rec[1]
            elif kind == "UNSET":
                pg.property_unset(k)
            elif kind == "ID":
                coll = getattr(bpy.data, ID_COLL.get(rec[2], ""), None)
                v = coll.get(rec[1]) if coll is not None and rec[1] else None
                if v is None:
                    pg.property_unset(k)
                else:
                    try:
                        pg[k] = v
                    except TypeError:
                        setattr(pg, k, v)
        except (TypeError, KeyError, AttributeError, ValueError, RuntimeError):
            pass


def _object_lists(pg):
    """(collection, pointer attribute) for each of the scene settings' lists whose items point at an object."""
    out = []
    for prop in pg.bl_rna.properties:
        if prop.type != "COLLECTION":
            continue
        items = getattr(pg, prop.identifier)
        rna = getattr(prop, "fixed_type", None)
        attr = None
        for p in getattr(rna, "properties", ()):
            if p.type == "POINTER" and getattr(p.fixed_type, "identifier", "") == "Object":
                attr = p.identifier
                break
        if attr is not None:
            out.append((prop.identifier, items, attr))
    return out


def _members(pg):
    return {name: [getattr(it, attr).name for it in items if getattr(it, attr) is not None]
            for name, items, attr in _object_lists(pg)}


# --------------------------------------------------------------------------- records on IDs

def _get(idb, key):
    g = idb.get(STORE) if idb is not None else None
    if g is None or key not in g:
        return None
    return json.loads(g[key])


def _put(idb, key, val):
    if idb.get(STORE) is None:
        idb[STORE] = {}
    idb[STORE][key] = json.dumps(val)


def _drop(idb, key):
    g = idb.get(STORE)
    if g is not None and key in g:
        del g[key]
        if not len(g.keys()):
            del idb[STORE]


def applied(ob, cfg):
    """The preset id this add-on applied to the object, '' when it has one with no id, None when none."""
    st = _get(ob, cfg.key)
    return None if st is None else (st.get("pid") or "")


def sim_objects(scene, cfg):
    return [o for o in scene.objects if _get(o, cfg.key) is not None]


def _obj_state(ob, cfg):
    try:
        hidden = ob.hide_get()
    except RuntimeError:
        hidden = False
    st = {"mods": [m.name for m in getattr(ob, "modifiers", ())], "rb": ob.rigid_body is not None,
          "vis": [ob.hide_viewport, ob.hide_render, hidden, ob.display_type],
          "pg": {a: _snap(getattr(ob, a)) for a in cfg.obj_attrs if hasattr(ob, a)}}
    data = getattr(ob, "data", None)
    if data is not None and hasattr(data, "materials"):
        st["data_mats"] = [m.name if m else None for m in data.materials]
        st["slots"] = [[sl.link, sl.material.name if sl.link == "OBJECT" and sl.material else None]
                       for sl in ob.material_slots]
    return st


def _other_pg(ob, cfg):
    return json.dumps({a: _snap(getattr(ob, a)) for a in cfg.obj_attrs if hasattr(ob, a)})


def before(context, cfg, obs):
    """Everything a blue preset may change, taken just before it runs."""
    scene = context.scene
    return dict(scene=_snap(getattr(scene, cfg.scene_attr)),
                members=_members(getattr(scene, cfg.scene_attr)),
                objects=[o.name for o in bpy.data.objects], materials=[m.name for m in bpy.data.materials],
                others={o.name: _other_pg(o, cfg) for o in scene.objects} if cfg.obj_attrs else {},
                targets={o.name: _obj_state(o, cfg) for o in obs if _get(o, cfg.key) is None})


def after(context, cfg, rec, pid, obs):
    """Store what the preset changed so Remove Sim can undo it; returns size warnings for the targets."""
    scene = context.scene
    names = {o.name for o in obs}
    store = _get(scene, cfg.key) or {"scene": rec["scene"], "others": {}, "created": [], "mats": []}
    for o in scene.objects:
        if o.name in names or o.name not in rec["others"] or o.name in store["others"]:
            continue
        if _other_pg(o, cfg) != rec["others"][o.name]:
            store["others"][o.name] = json.loads(rec["others"][o.name])
    had = set(rec["objects"])
    store["created"] += [o.name for o in bpy.data.objects if o.name not in had and o.name not in names]
    had = set(rec["materials"])
    store["mats"] += [m.name for m in bpy.data.materials if m.name not in had]
    _put(scene, cfg.key, store)
    warnings = []
    for o in obs:
        st = _get(o, cfg.key)
        if st is None:
            st = rec["targets"].get(o.name)
            if st is None:
                continue
            st["lists"] = [p for p, lst in rec["members"].items() if o.name in lst]
        st["pid"] = pid
        _put(o, cfg.key, st)
        w = size_warning(o, cfg, pid)
        if w:
            warnings.append(w)
    return warnings


def tracked(cfg):
    """Decorator for a blue preset operator's execute: records the state for Remove Sim, warns about size."""
    def deco(fn):
        def execute(self, context):
            obs = list(cfg.targets(context))
            rec = before(context, cfg, obs)
            res = fn(self, context)
            if "FINISHED" in res:
                for w in after(context, cfg, rec, self.pid, obs):
                    self.report({"WARNING"}, w)
            return res
        return execute
    return deco


def _remove_object(ob):
    data = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if data is not None and data.users == 0:
        kind = data.bl_rna.identifier
        coll = getattr(bpy.data, ID_COLL.get(kind, "curves" if "Curve" in kind else "pointclouds"
                                             if kind == "PointCloud" else ""), None)
        if coll is not None:
            coll.remove(data)


def remove(context, cfg, ob):
    """Undo the add-on's blue presets on one object; when it was the last, also restore the add-on's scene
    settings, the scene objects it made colliders and anything the presets created. Returns False if the
    object had no preset from this add-on."""
    st = _get(ob, cfg.key)
    if st is None:
        return False
    scene = context.scene
    pg = getattr(scene, cfg.scene_attr)
    if cfg.clear is not None:
        cfg.clear(context)
    for a, snap in st["pg"].items():
        if hasattr(ob, a):
            _restore(getattr(ob, a), snap)
    keep = set(st["mods"])
    for m in [m for m in ob.modifiers if m.name not in keep]:
        ob.modifiers.remove(m)
    if not st["rb"] and ob.rigid_body is not None:
        with context.temp_override(object=ob, active_object=ob, selected_objects=[ob],
                                   selected_editable_objects=[ob]):
            bpy.ops.rigidbody.object_remove()
    if "data_mats" in st and ob.data is not None:
        mats = ob.data.materials
        mats.clear()
        for n in st["data_mats"]:
            mats.append(bpy.data.materials.get(n) if n else None)
        for sl, (link, n) in zip(ob.material_slots, st["slots"]):
            sl.link = link
            if link == "OBJECT":
                sl.material = bpy.data.materials.get(n) if n else None
    hv, hr, hg, dt = st["vis"]
    ob.hide_viewport, ob.hide_render, ob.display_type = hv, hr, dt
    try:
        ob.hide_set(hg)
    except RuntimeError:
        pass
    was_in = set(st.get("lists", ()))
    for name, items, attr in _object_lists(pg):
        if name in was_in:
            continue
        for i in reversed(range(len(items))):
            if getattr(items[i], attr) == ob:
                items.remove(i)
    _drop(ob, cfg.key)
    store = _get(scene, cfg.key)
    if store is None:
        return True
    if not sim_objects(scene, cfg):
        for n, snaps in store["others"].items():
            o = bpy.data.objects.get(n)
            for a, snap in (snaps.items() if o is not None else ()):
                if hasattr(o, a):
                    _restore(getattr(o, a), snap)
        _restore(pg, store["scene"])
        for n in store["created"]:
            o = bpy.data.objects.get(n)
            if o is not None and o.get(STORE) is None:
                _remove_object(o)
        _drop(scene, cfg.key)
    for n in store["mats"]:
        m = bpy.data.materials.get(n)
        if m is not None and m.users == 0:
            bpy.data.materials.remove(m)
    return True


# --------------------------------------------------------------------------- real-world size

def world_box(ob):
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def size_of(ob):
    lo, hi = world_box(ob)
    return max(hi - lo)


def _label(cfg, pid):
    try:
        return cfg.label_of(pid) if cfg.label_of else pid.title()
    except (KeyError, TypeError):
        return pid.title().replace("_", " ")


def size_check(ob, cfg, pid):
    """(size, typical) when the object is outside the size range its preset behaves like, else None."""
    t = TYPICAL.get(cfg.key, {}).get(pid or "")
    if t is None or ob is None:
        return None
    size = size_of(ob)
    if size <= 1e-6 or t[1] <= size <= t[2]:
        return None
    return size, t[0]


def size_warning(ob, cfg, pid):
    c = size_check(ob, cfg, pid)
    if c is None:
        return ""
    size, typ = c
    how = "a giant" if size > typ else "a tiny"
    return (f"{ob.name} is {size:.2f} m across; a real {_label(cfg, pid).lower()} is about {typ:g} m, so it "
            f"will behave like {how} one. Make Real Size scales it to {typ:g} m")


def make_real_size(context, cfg, ob):
    """Scale the object to its preset's real size about the bottom centre, then re-apply the preset."""
    pid = applied(ob, cfg)
    c = size_check(ob, cfg, pid)
    if c is None:
        return None
    size, typ = c
    f = typ / size
    lo, hi = world_box(ob)
    pivot = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    S = Matrix.Translation(pivot) @ Matrix.Scale(f, 4) @ Matrix.Translation(-pivot)
    if anim.is_animated(ob):
        # the animation owns the transform: scale the geometry instead, about the same point
        if ob.data is None or ob.data.users > 1 or not hasattr(ob.data, "transform"):
            raise RuntimeError(f"{ob.name} is animated and its mesh is shared: scale it in its animation")
        Mi = ob.matrix_world.inverted()
        ob.data.transform(Mi @ S @ ob.matrix_world)
        ob.data.update()
    else:
        ob.matrix_world = S @ ob.matrix_world
    context.view_layer.update()
    keep_sel, keep_act = list(context.selected_objects), context.view_layer.objects.active
    for o in keep_sel:
        o.select_set(False)
    ob.hide_viewport = False
    ob.hide_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    try:
        mod, name = cfg.preset_op.split(".")
        getattr(getattr(bpy.ops, mod), name)(pid=pid)
    finally:
        ob.select_set(False)
        for o in keep_sel:
            o.select_set(True)
        context.view_layer.objects.active = keep_act
    return size, typ


# --------------------------------------------------------------------------- scene check

HEAVY, LIGHT = 100_000, 60_000


def make_lighter(context, ob, target=LIGHT):
    """Decimate ob's own mesh in place (same datablock, so materials, UVs and presets stay attached).
    Returns (vertices before, after)."""
    me = ob.data
    if me.shape_keys is not None:
        raise RuntimeError(f"{ob.name} has shape keys: apply or remove them first")
    n = len(me.vertices)
    if n <= target:
        return None
    tmp_me = me.copy()
    tmp = bpy.data.objects.new("_aether_lighter", tmp_me)
    context.scene.collection.objects.link(tmp)
    try:
        m = tmp.modifiers.new("Decimate", "DECIMATE")
        m.ratio = target / n
        ev = tmp.evaluated_get(context.evaluated_depsgraph_get())
        bm = bmesh.new()
        bm.from_mesh(ev.to_mesh())
        ev.to_mesh_clear()
        bm.to_mesh(me)
        bm.free()
    finally:
        bpy.data.objects.remove(tmp)
        bpy.data.meshes.remove(tmp_me)
    me.update()
    return n, len(me.vertices)


def _open_edges(me):
    if not len(me.polygons):
        return 0
    ei = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("edge_index", ei)
    cnt = np.bincount(ei, minlength=len(me.edges))
    return int((cnt == 1).sum())


def _box_overlap(a, b, eps):
    lo = [max(a[0][i], b[0][i]) for i in range(3)]
    hi = [min(a[1][i], b[1][i]) for i in range(3)]
    d = [hi[i] - lo[i] for i in range(3)]
    if min(d) <= 0:
        return 0.0
    vol = lambda bx: float(np.prod([max(bx[1][i] - bx[0][i], eps) for i in range(3)]))
    return float(np.prod(d)) / max(1e-12, min(vol(a), vol(b)))


def issues(context, cfg):
    """[(level, text)] with level ERROR / WARNING / INFO."""
    scene = context.scene
    out = []
    obs = sim_objects(scene, cfg)
    if not obs:
        obs = [o for o in cfg.targets(context)]
        if not obs:
            return [("INFO", f"Nothing to check: select an object and click a blue {cfg.label} preset")]
    cols = colliders.scene_colliders(context, obs)
    ground = cfg.ground(scene) if cfg.ground else None
    for ob in obs:
        pid = applied(ob, cfg) or ""
        size = size_of(ob)
        lo, hi = world_box(ob)
        if ob.type == "MESH":
            me = ob.data
            if not len(me.polygons) and pid in cfg.volume:
                out.append(("ERROR", f"{ob.name} has no faces: this preset fills a closed surface"))
            elif pid in cfg.volume:
                # small holes (Suzanne's eyes) fill fine; a shell that is mostly open has no inside
                n = _open_edges(me)
                if n > 0.1 * len(me.edges):
                    out.append(("WARNING", f"{ob.name} is an open shell ({n} border edges): it has no clear "
                                           "inside to fill. Close it or add a Remesh modifier"))
            if len(me.vertices) > HEAVY:
                out.append(("INFO", f"{ob.name} has {len(me.vertices):,} vertices: it sims slowly. Make Lighter "
                                    f"(Tools) cuts it to about {LIGHT:,}"))
        if ob.matrix_world.determinant() < 0:
            out.append(("WARNING", f"{ob.name} is mirrored (negative scale): inside and outside swap. Apply "
                                   "Scale (Ctrl A) and recalculate normals"))
        w = size_warning(ob, cfg, pid)
        if w:
            out.append(("WARNING", w))
        moving = anim.is_animated(ob)
        if ground is not None and not moving and pid not in cfg.floaters:
            on, h = ground
            if on and lo.z < h - 0.02 * size:
                out.append(("WARNING", f"{ob.name} starts {h - lo.z:.2f} m below the ground (z {h:g}): it gets "
                                       "shoved out. Move it up"))
            if not on:
                under = [c for c in cols if c != ob and _box_overlap(
                    ((lo.x, lo.y, -1e9), (hi.x, hi.y, 1e9)), world_box(c), 1e-3) > 0
                    and world_box(c)[1].z <= lo.z + 0.05 * size]
                if not under:
                    out.append(("WARNING", f"{ob.name} has nothing under it and the ground is off: it falls "
                                           "forever"))
        for c in cols:
            if c == ob:
                continue
            if _box_overlap((lo, hi), world_box(c), 1e-3 * max(size, 1e-3)) > 0.25:
                out.append(("WARNING", f"{ob.name} starts inside {c.name}: they get pushed apart violently"))
    f0, f1 = cfg.frames(scene)
    fps = scene.render.fps / scene.render.fps_base
    if f1 - f0 + 1 < fps:
        out.append(("INFO", f"The sim is only {f1 - f0 + 1} frames ({(f1 - f0 + 1) / fps:.1f} s)"))
    if cfg.extra is not None:
        out += cfg.extra(context, obs)
    w = wind.describe(scene)
    if w:
        out.append(("INFO", w + " blows on this sim"))
    if not any(lv in ("ERROR", "WARNING") for lv, _t in out):
        out.insert(0, ("INFO", f"No problems found ({len(obs)} object(s))"))
    return out


# --------------------------------------------------------------------------- export

def _frames(cfg, scene):
    f0, f1 = cfg.frames(scene)
    return int(f0), int(max(f0, f1))


def _outputs(cfg, scene):
    return [o for o in (cfg.outputs(scene) if cfg.outputs else []) if o is not None and o.name in scene.objects]


def _kind(ob, dg):
    """'MESH' or 'POINTS' for what the object evaluates to now, None while it is empty."""
    gs = ob.evaluated_get(dg).evaluated_geometry()
    me, pc = gs.mesh, gs.pointcloud
    if me is not None and len(me.vertices):
        return "MESH"
    if pc is not None and len(pc.points):
        return "POINTS"
    ipc = gs.instances_pointcloud()
    if ipc is not None and len(ipc.points):
        return "POINTS"
    return None


def _point_outputs(context, obs, f0, f1):
    """Names of outputs that evaluate to point clouds (Alembic and shape keys need a mesh, so these export
    through a vertices proxy), and names that are empty on every frame. Frames are scanned from the end
    because emitters start empty. Leaves the scene on the frame it was on."""
    scene = context.scene
    keep = scene.frame_current
    todo = {o.name: o for o in obs}
    points = set()
    for f in range(f1, f0 - 1, -1):
        if not todo:
            break
        scene.frame_set(f)
        dg = context.evaluated_depsgraph_get()
        for name, o in list(todo.items()):
            k = _kind(o, dg)
            if k is not None:
                if k == "POINTS":
                    points.add(name)
                del todo[name]
    scene.frame_set(keep)
    return points, set(todo)


def _points_proxy(context, ob):
    """A mesh object with one vertex per evaluated point or instanced particle of `ob`, in world space."""
    ng = bpy.data.node_groups.new(f"{ob.name} Points Export", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    info = ng.nodes.new("GeometryNodeObjectInfo")
    info.transform_space = "RELATIVE"
    info.inputs["Object"].default_value = ob
    i2p = ng.nodes.new("GeometryNodeInstancesToPoints")
    join = ng.nodes.new("GeometryNodeJoinGeometry")
    p2v = ng.nodes.new("GeometryNodePointsToVertices")
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(info.outputs["Geometry"], i2p.inputs["Instances"])
    ng.links.new(i2p.outputs["Points"], join.inputs["Geometry"])
    ng.links.new(info.outputs["Geometry"], join.inputs["Geometry"])
    ng.links.new(join.outputs["Geometry"], p2v.inputs["Points"])
    ng.links.new(p2v.outputs["Mesh"], out.inputs[0])
    px = bpy.data.objects.new(f"{ob.name} Points", bpy.data.meshes.new(f"{ob.name} Points"))
    context.scene.collection.objects.link(px)
    px.modifiers.new("Points", "NODES").node_group = ng
    return px


def _drop_proxy(px):
    ng = px.modifiers[0].node_group
    me = px.data
    bpy.data.objects.remove(px, do_unlink=True)
    bpy.data.meshes.remove(me)
    bpy.data.node_groups.remove(ng)


def export_alembic(context, cfg, path):
    """Write the bake's meshes / points to an .abc (and copy any VDB volumes next to it). Returns a summary."""
    scene = context.scene
    obs = _outputs(cfg, scene)
    if not obs:
        raise RuntimeError("Nothing baked yet: press Simulate first")
    f0, f1 = _frames(cfg, scene)
    path = bpy.path.abspath(path)
    if not path.lower().endswith(".abc"):
        path += ".abc"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    said = []
    vols = [o for o in obs if o.type == "VOLUME"]
    if vols:
        folder = os.path.splitext(path)[0] + "_vdb"
        n = export_vdb(vols, folder)
        said.append(f"{n} VDB file(s) to {folder}")
    geo = [o for o in obs if o.type != "VOLUME"]
    if geo:
        keep_sel, keep_act = list(context.selected_objects), context.view_layer.objects.active
        hidden = [o for o in geo if o.hide_get() or o.hide_viewport]
        for o in hidden:
            o.hide_viewport = False
            o.hide_set(False)
        points, _ = _point_outputs(context, geo, f0, f1)
        proxies = {o.name: _points_proxy(context, o) for o in geo if o.name in points}
        pick = [proxies.get(o.name, o) for o in geo]
        for o in keep_sel:
            o.select_set(False)
        for o in pick:
            o.select_set(True)
        try:
            kw = dict(filepath=path, start=f0, end=f1, selected=True, uvs=True, normals=True)
            try:
                bpy.ops.wm.alembic_export(as_background_job=False, **kw)
            except TypeError:
                bpy.ops.wm.alembic_export(**kw)
        finally:
            for px in proxies.values():
                _drop_proxy(px)
            for o in geo:
                o.select_set(False)
            for o in hidden:
                o.hide_set(True)
            for o in keep_sel:
                o.select_set(True)
            context.view_layer.objects.active = keep_act
        pts = f" ({len(proxies)} as points)" if proxies else ""
        said.append(f"{len(geo)} object(s){pts}, frames {f0}-{f1} to {path}")
    return "Exported " + " and ".join(said)


def export_vdb(vols, folder):
    os.makedirs(folder, exist_ok=True)
    n = 0
    for v in vols:
        src = bpy.path.abspath(v.data.filepath)
        d = os.path.dirname(src)
        files = sorted(glob.glob(os.path.join(d, "*.vdb"))) if v.data.is_sequence else [src]
        for f in files:
            if os.path.isfile(f) and not os.path.basename(f).startswith("_live_"):
                shutil.copy2(f, os.path.join(folder, os.path.basename(f)))
                n += 1
    return n


def _export_collection(scene):
    c = bpy.data.collections.get(EXPORTS)
    if c is None:
        c = bpy.data.collections.new(EXPORTS)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    return c


def bake_keys(context, cfg):
    """Copy the bake into plain objects: deforming meshes become shape keys, moving rigid pieces keyframes.
    The copies play without the add-on; the sim's own outputs are hidden. Returns a summary."""
    scene = context.scene
    obs = [o for o in _outputs(cfg, scene) if o.type == "MESH"]
    if not obs:
        raise RuntimeError("Nothing to bake: press Simulate first (volumes export as VDB instead)")
    f0, f1 = _frames(cfg, scene)
    keep = scene.frame_current
    point_names, empty = _point_outputs(context, obs, f0, f1)
    points = [o for o in obs if o.name in point_names]
    obs = [o for o in obs if o not in points and o.name not in empty]
    if not obs:
        raise RuntimeError("The result is points (particles, grains, spray): export Alembic instead" if points
                           else "The bake is empty on every frame")
    frames = {o.name: [] for o in obs}
    first = {}
    changing = [o.name for o in points]
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        dg = context.evaluated_depsgraph_get()
        for o in obs:
            if o.name not in frames:
                continue
            e = o.evaluated_get(dg)
            if f == f0:
                first[o.name] = bpy.data.meshes.new_from_object(e)
            me = e.to_mesh()
            P = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", P)
            e.to_mesh_clear()
            seq = frames[o.name]
            if seq and len(P) != len(seq[0][0]):
                changing.append(o.name)
                del frames[o.name]
                continue
            seq.append((P, np.array(e.matrix_world, np.float64)))
    scene.frame_set(keep)
    if not frames:
        for me in first.values():
            bpy.data.meshes.remove(me)
        raise RuntimeError("The result changes its topology (tearing, splashing or emitting): export Alembic "
                           "instead")
    coll = _export_collection(scene)
    pref = context.preferences.edit
    interp = pref.keyframe_new_interpolation_type
    pref.keyframe_new_interpolation_type = "LINEAR"
    n_keys = n_moves = 0
    try:
        for name, seq in frames.items():
            src = bpy.data.objects[name]
            me = first.pop(name)
            me.name = f"{name} Baked"
            ob = bpy.data.objects.new(f"{name} Baked", me)
            coll.objects.link(ob)
            Ps = [p for p, _m in seq]
            if all(np.allclose(Ps[0], p, atol=1e-6) for p in Ps[1:]):
                ob.rotation_mode = "QUATERNION"
                q_prev = None
                for i, (_p, M) in enumerate(seq):
                    loc, rot, sca = Matrix(M.tolist()).decompose()
                    if q_prev is not None and q_prev.dot(rot) < 0:
                        rot.negate()
                    q_prev = rot
                    ob.location, ob.rotation_quaternion, ob.scale = loc, rot, sca
                    for path in ("location", "rotation_quaternion", "scale"):
                        ob.keyframe_insert(path, frame=f0 + i)
                n_moves += 1
            else:
                W = [(p.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype(np.float32).ravel() for p, M in seq]
                me.vertices.foreach_set("co", W[0])
                me.update()
                ob.shape_key_add(name="Basis", from_mix=False)
                for i in range(1, len(W)):
                    k = ob.shape_key_add(name=f"frame {f0 + i}", from_mix=False)
                    k.data.foreach_set("co", W[i])
                    f = f0 + i
                    for fr, val in ((f - 1, 0.0), (f, 1.0), (f + 1, 0.0)):
                        if f0 <= fr <= f1:
                            k.value = val
                            k.keyframe_insert("value", frame=fr)
                n_keys += 1
            src.hide_viewport = src.hide_render = True
    finally:
        pref.keyframe_new_interpolation_type = interp
        for me in first.values():
            bpy.data.meshes.remove(me)
    parts = [f"{n_keys} deforming mesh(es) to shape keys"] if n_keys else []
    parts += [f"{n_moves} moving piece(s) to keyframes"] if n_moves else []
    tail = f"; {len(changing)} are points or change topology, export Alembic for those" if changing else ""
    return f"Baked {' and '.join(parts)} in '{EXPORTS}' (sim outputs hidden){tail}"


# --------------------------------------------------------------------------- UI and operators

def draw_alerts(layout, context, cfg):
    """Size and weight warnings for the active object (shown above the folded Tools section)."""
    p = cfg.prefix
    ob = context.active_object
    pid = applied(ob, cfg) if ob is not None else None
    c = size_check(ob, cfg, pid) if pid is not None else None
    heavy = ob is not None and ob.type == "MESH" and len(ob.data.vertices) > HEAVY
    if c is None and not heavy:
        return
    box = layout.box()
    col = box.column(align=True)
    if c is not None:
        size, typ = c
        col.label(text=f"{ob.name} is {size:.2f} m; a real {_label(cfg, pid).lower()} is ~{typ:g} m",
                  icon="ERROR")
        col.label(text=f"so it behaves like {'a giant' if size > typ else 'a tiny'} one", icon="BLANK1")
        col.operator(f"{p}.real_size", text=f"Make Real Size ({typ:g} m)", icon="FULLSCREEN_EXIT"
                     if size > typ else "FULLSCREEN_ENTER")
    if heavy:
        if c is not None:
            col.separator()
        col.label(text=f"{ob.name}: {len(ob.data.vertices):,} vertices sim slowly", icon="INFO")
        col.operator(f"{p}.make_lighter", text=f"Make Lighter (~{LIGHT:,})", icon="MOD_DECIM")


def draw(layout, context, cfg, closed=True):
    draw_alerts(layout, context, cfg)
    header, body = layout.panel(f"{cfg.key}_aether_tools", default_closed=closed)
    header.label(text="Tools", icon="TOOL_SETTINGS")
    if body is not None:
        draw_body(body, context, cfg)


def draw_body(layout, context, cfg):
    p = cfg.prefix
    col = layout.box().column(align=True)
    ob = context.active_object
    if ob is not None and applied(ob, cfg) is not None:
        col.operator(f"{p}.remove_sim", text=f"Remove Sim from {ob.name}", icon="X")
        col.separator()
    row = col.row(align=True)
    row.operator(f"{p}.check_scene", icon="VIEWZOOM")
    row.operator(f"{p}.add_wind", icon="FORCE_WIND")
    for w in wind.fields(context.scene)[:3]:
        r = col.row(align=True)
        r.prop(w.field, "strength", text=f"{w.name} m/s")
        r.prop(w.field, "noise", text="Gust")
    row = col.row(align=True)
    row.operator(f"{p}.export_alembic", icon="EXPORT")
    row.operator(f"{p}.bake_keys", icon="SHAPEKEY_DATA")


def classes(cfg):
    p = cfg.prefix

    class RemoveSim(bpy.types.Operator):
        bl_idname = f"{p}.remove_sim"
        bl_label = "Remove Sim"
        bl_description = (f"Undo the {cfg.label} preset on the active object: its material, look, settings and "
                          "list entries go back to how they were. Removing the last one also restores the "
                          f"{cfg.label} scene settings, colliders and anything the presets added")
        bl_options = {"REGISTER", "UNDO"}

        @classmethod
        def poll(cls, context):
            return context.active_object is not None and applied(context.active_object, cfg) is not None

        def execute(self, context):
            ob = context.active_object
            remove(context, cfg, ob)
            self.report({"INFO"}, f"{ob.name} is back to how it was before {cfg.label}")
            return {"FINISHED"}

    class RealSize(bpy.types.Operator):
        bl_idname = f"{p}.real_size"
        bl_label = "Make Real Size"
        bl_description = ("Scale the active object to the size of the real thing its preset simulates (it keeps "
                          "resting where it is) and set the preset up again for that size")
        bl_options = {"REGISTER", "UNDO"}

        @classmethod
        def poll(cls, context):
            ob = context.active_object
            return ob is not None and size_check(ob, cfg, applied(ob, cfg)) is not None

        def execute(self, context):
            ob = context.active_object
            try:
                r = make_real_size(context, cfg, ob)
            except RuntimeError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            if r is None:
                self.report({"INFO"}, f"{ob.name} is already a realistic size")
                return {"CANCELLED"}
            self.report({"INFO"}, f"{ob.name}: {r[0]:.2f} m -> {r[1]:g} m and set up again")
            return {"FINISHED"}

    class MakeLighter(bpy.types.Operator):
        bl_idname = f"{p}.make_lighter"
        bl_label = "Make Lighter"
        bl_description = (f"Decimate the active mesh to about {LIGHT:,} vertices so it sims much faster; its "
                          "shape, materials and preset stay. Ctrl Z brings the full mesh back")
        bl_options = {"REGISTER", "UNDO"}

        @classmethod
        def poll(cls, context):
            ob = context.active_object
            return ob is not None and ob.type == "MESH" and len(ob.data.vertices) > LIGHT

        def execute(self, context):
            ob = context.active_object
            try:
                r = make_lighter(context, ob)
            except RuntimeError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, f"{ob.name}: {r[0]:,} -> {r[1]:,} vertices")
            return {"FINISHED"}

    class CheckScene(bpy.types.Operator):
        bl_idname = f"{p}.check_scene"
        bl_label = "Check Scene"
        bl_description = ("Look for what silently spoils this sim: holes in volume objects, mirrored scale, "
                          "objects far from real size, starting under the ground or inside a collider, nothing "
                          "to land on, a very short frame range")

        def execute(self, context):
            found = issues(context, cfg)
            bad = [t for lv, t in found if lv in ("ERROR", "WARNING")]
            for lv, t in found:
                self.report({"WARNING" if lv == "ERROR" else lv}, t)
            if context.window is not None and not bpy.app.background:
                def body(menu, _context):
                    for lv, t in found:
                        menu.layout.label(text=t, icon={"ERROR": "CANCEL", "WARNING": "ERROR"}.get(lv, "INFO"))
                title = f"{cfg.label}: {len(bad)} problem(s)" if bad else f"{cfg.label}: all good"
                context.window_manager.popup_menu(body, title=title, icon="ERROR" if bad else "CHECKMARK")
            return {"FINISHED"}

    class AddWind(bpy.types.Operator):
        bl_idname = f"{p}.add_wind"
        bl_label = "Add Wind"
        bl_description = ("Add a Wind object at the 3D cursor. Every Aether sim (smoke, cloth, weaver, soft "
                          "bodies, particles, fluid spray, fracture) feels it: the arrow is the direction, "
                          "Strength the speed in m/s, Noise the gusts")
        bl_options = {"REGISTER", "UNDO"}

        def execute(self, context):
            ob = wind.add(context)
            for o in context.selected_objects:
                o.select_set(False)
            ob.select_set(True)
            context.view_layer.objects.active = ob
            self.report({"INFO"}, f"{ob.name}: {ob.field.strength:g} m/s along its arrow; rotate it to aim")
            return {"FINISHED"}

    class ExportAlembic(bpy.types.Operator):
        bl_idname = f"{p}.export_alembic"
        bl_label = "Export Alembic"
        bl_description = ("Write the baked result to an Alembic (.abc) file any app can read; smoke volumes are "
                          "copied as a VDB sequence next to it")
        filepath: StringProperty(subtype="FILE_PATH")
        filter_glob: StringProperty(default="*.abc", options={"HIDDEN"})

        @classmethod
        def poll(cls, context):
            return bool(_outputs(cfg, context.scene))

        def invoke(self, context, event):
            if not self.filepath:
                base = bpy.path.abspath("//") if bpy.data.filepath else os.path.expanduser("~")
                self.filepath = os.path.join(base, f"{cfg.key}_bake.abc")
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}

        def execute(self, context):
            try:
                msg = export_alembic(context, cfg, self.filepath)
            except RuntimeError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, msg)
            return {"FINISHED"}

    class BakeKeys(bpy.types.Operator):
        bl_idname = f"{p}.bake_keys"
        bl_label = "Bake to Keys"
        bl_description = ("Copy the result into plain objects that play without the add-on: deforming meshes "
                          "become shape keys, moving pieces keyframes. Results that change topology need "
                          "Alembic")
        bl_options = {"REGISTER", "UNDO"}

        @classmethod
        def poll(cls, context):
            return any(o.type == "MESH" for o in _outputs(cfg, context.scene))

        def execute(self, context):
            try:
                msg = bake_keys(context, cfg)
            except RuntimeError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, msg)
            return {"FINISHED"}

    out = (RemoveSim, RealSize, MakeLighter, CheckScene, AddWind, ExportAlembic, BakeKeys)
    tag = p.upper().replace(".", "_")
    for c in out:
        c.__name__ = c.__qualname__ = f"{tag}_OT_{c.bl_idname.split('.')[1]}"
    return out
