"""Apply a preset's settings to the user's own objects without adding anything to their scene.

The preset scene is built in a hidden scratch scene, its settings are read, and every datablock the build created
is deleted again. Shared verbatim by the Aether add-ons."""

import bpy

ID_COLLECTIONS = ("objects", "meshes", "curves", "materials", "lights", "cameras", "worlds", "node_groups",
                  "images", "textures", "actions", "collections", "particles", "fonts", "grease_pencils",
                  "lattices", "metaballs", "volumes", "pointclouds", "speakers", "sounds", "texts")

# scene-level settings that describe the shot or the user's setup rather than the effect
SCENE_SKIP = {"preset", "frame_start", "frame_end", "cache_dir", "last_stats", "baking", "progress", "stats",
              "use_ground", "ground_height", "use_floor", "floor_height", "running", "status"}


def _all_ids():
    out = set()
    for name in ID_COLLECTIONS:
        coll = getattr(bpy.data, name, None)
        if coll is not None:
            out.update(i.as_pointer() for i in coll)
    out.update(s.as_pointer() for s in bpy.data.scenes)
    return out


def preview(context, build, prefix, read):
    """Builds the preset off-screen and returns read(scratch_scene) (plain data); the user's scene is untouched.
    build(context, ...) is called with the scratch scene as context.scene; prefix guards the user's own preset
    collections, whose names the builder would otherwise reuse."""
    real = context.scene
    hidden = [c for c in bpy.data.collections if c.name.startswith(prefix)]
    names = [c.name for c in hidden]
    for c in hidden:
        c.name = "\u2063keep" + c.name
    before = _all_ids()
    tmp = bpy.data.scenes.new("\u2063AetherPresetScratch")
    win = context.window
    try:
        if win is not None:
            win.scene = tmp
            build(bpy.context)
        else:
            with context.temp_override(scene=tmp, view_layer=tmp.view_layers[0]):
                build(bpy.context)
        return read(tmp)
    finally:
        if win is not None:
            win.scene = real
        new = [i for name in ID_COLLECTIONS for i in getattr(bpy.data, name, ()) if i.as_pointer() not in before]
        new = [i for i in new if i is not tmp]
        bpy.data.batch_remove(new)
        bpy.data.scenes.remove(tmp)
        for c, n in zip(hidden, names):
            c.name = n


def snapshot(pg, skip=()):
    """Plain copy of a PropertyGroup's set values (so it survives the scratch scene being deleted)."""
    out = {}
    for prop in pg.bl_rna.properties:
        k = prop.identifier
        if k == "rna_type" or k in skip:
            continue
        if prop.type == "POINTER":
            v = getattr(pg, k)
            if isinstance(v, bpy.types.PropertyGroup):
                out[k] = ("GROUP", snapshot(v))
            continue
        if prop.type in {"COLLECTION", "STRING"} or prop.is_readonly:
            continue
        if pg.is_property_set(k):
            v = pg[k]
            out[k] = ("SET", v.to_list() if hasattr(v, "to_list") else v)
        else:
            out[k] = ("UNSET", None)
    return out


def restore(pg, snap):
    for k, (kind, v) in snap.items():
        if kind == "GROUP":
            restore(getattr(pg, k), v)
        elif kind == "SET":
            try:
                pg[k] = v
            except (TypeError, KeyError):
                pass
        else:
            pg.property_unset(k)


def selected_meshes(context, types=("MESH",)):
    return [o for o in context.selected_objects if o.type in types and not o.name.startswith("\u2063")]
