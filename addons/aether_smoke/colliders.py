"""Which scene objects an object preset should collide with (copied into each add-on)."""

# outputs and helpers the Aether add-ons generate
GENERATED = ("AV_", "AC_", "AP_", "AF_", "AFL_", "Aether_", "AS_", "AM_")


def _sim_owned(ob, scene):
    """True when another Aether simulation drives this object (it is a source, not a solid obstacle)."""
    fl = getattr(ob, "aether_fluid", None)
    if fl is not None and fl.role not in ("NONE", "COLLIDER"):
        return True
    mp = getattr(ob, "aether_mpm", None)
    if mp is not None and mp.role not in ("NONE", "COLLIDER"):
        return True
    sb = getattr(ob, "aether_soft", None)
    if sb is not None and sb.role == "SOFT":
        return True
    for attr, coll in (("aether_weaver", "objects"), ("aether_cloth", "cloths")):
        s = getattr(scene, attr, None)
        if s is not None and any(e.object == ob for e in getattr(s, coll)):
            return True
    sm = getattr(scene, "aether_smoke", None)
    if sm is not None and ob in (sm.volume_obj, sm.emitter_obj):
        return True
    return False


def add_to_list(coll, obs):
    """Append objects to a sim's collider list (skipping ones already in it); returns how many were added."""
    have = {e.object for e in coll}
    n = 0
    for o in obs:
        if o not in have:
            e = coll.add()
            e.object, e.name = o, o.name
            n += 1
    return n


def lowest_z(obs):
    from mathutils import Vector
    zs = [(o.matrix_world @ Vector(c)).z for o in obs for c in o.bound_box]
    return min(zs) if zs else 0.0


def scene_colliders(context, exclude=()):
    """Visible solid meshes the selected objects should hit: everything in the scene except the targets,
    generated sim outputs and objects other simulations already drive."""
    scene = context.scene
    skip = set(exclude)
    out = []
    for ob in context.view_layer.objects:
        if ob in skip or ob.type != "MESH" or not ob.visible_get() or ob.name.startswith(GENERATED):
            continue
        if not ob.data.polygons or ob.display_type in ("WIRE", "BOUNDS") or _sim_owned(ob, scene):
            continue
        out.append(ob)
    return out
