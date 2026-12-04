bl_info = {
    "name": "Aether Suite",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "One home for Aether Smoke, Fracture, Motion, Softbody, MPM, Fluids, Particles, Cloth, Weaver, Splash and Tessera: enable together, reset, "
                   "save your own defaults, keep simulation caches with the .blend on save, bridge any sim into another as a mesh, and manage bakes on disk",
    "category": "Interface",
}

import json
import os
import shutil
import tempfile

import addon_utils
import bpy

from . import ui_icon
from . import preset_ui
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, StringProperty

from . import bakes, bridge, search

# module, label, scene property, icon
TOOLS = (
    ("aether_track", "Aether Track", "aether_track", "CAMERA_DATA"),
    ("aether_fields", "Aether Fields", "aether_fields", "FORCE_FORCE"),
    ("aether_smoke", "Aether Smoke", "aether_smoke", "MOD_FLUIDSIM"),
    ("aether_fluids", "Aether Fluids", "aether_fluids", "MOD_OCEAN"),
    ("aether_particles", "Aether Particles", "aether_particles", "PARTICLES"),
    ("aether_cloth", "Aether Cloth", "aether_cloth", "MOD_CLOTH"),
    ("aether_weaver", "Aether Weaver", "aether_weaver", "MOD_SOFT"),
    ("aether_softbody", "Aether Softbody", "aether_softbody", "MOD_SOFT"),
    ("aether_mpm", "Aether MPM", "aether_mpm", "PARTICLES"),
    ("aether_fracture", "Aether Fracture", "aether_fracture", "MOD_EXPLODE"),
    ("aether_motion", "Aether Motion", "aether_motion", "MOD_ARRAY"),
    ("aether_splash", "Aether Splash", "aether_splash", "BRUSH_DATA"),
    ("aether_clouds", "Aether Clouds", "aether_clouds", "OUTLINER_OB_VOLUME"),
    ("remesher_blender", "Tessera Remesher", "remesher", "MOD_REMESH"),
    ("aether_procedural", "Aether Procedural", "aether_procedural", "NODETREE"),
)
LEAD = ("preset_category", "preset_id", "preset", "liquid", "quality")
RUNTIME = {"last_stats", "cache_dir", "baking", "progress"}


def _prefs():
    a = bpy.context.preferences.addons.get(__package__)
    return a.preferences if a else None


def _defaults_path():
    d = bpy.utils.user_resource("CONFIG", path="aether_suite", create=True)
    return os.path.join(d, "my_defaults.json")


def _read_defaults():
    try:
        with open(_defaults_path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_defaults(data):
    with open(_defaults_path(), "w") as f:
        json.dump(data, f, indent=1)


def _enabled(module):
    return addon_utils.check(module)[1]


def _settings(scene, prop):
    return getattr(scene, prop, None)


# --------------------------------------------------------------------------- settings <-> dict

def _is_id_pointer(p):
    t = p.fixed_type
    while t is not None:
        if t.identifier == "ID":
            return True
        t = t.base
    return False


def _props(pg):
    for p in pg.bl_rna.properties:
        if p.identifier in ("rna_type", *RUNTIME) or p.is_readonly or p.type == "COLLECTION":
            continue
        if p.type == "POINTER" and _is_id_pointer(p):
            continue
        yield p


def _ordered(pg):
    props = list(_props(pg))
    lead = [p for name in LEAD for p in props if p.identifier == name]
    return lead + [p for p in props if p not in lead]


def dump(pg):
    out = {}
    for p in _props(pg):
        v = getattr(pg, p.identifier)
        if p.type == "POINTER":
            out[p.identifier] = dump(v)
        elif isinstance(v, (set, frozenset)):
            out[p.identifier] = sorted(v)
        elif hasattr(v, "__len__") and not isinstance(v, str):
            out[p.identifier] = list(v)
        else:
            out[p.identifier] = v
    return out


def load(pg, data):
    """Lead (preset) props first, so their update callbacks don't overwrite the rest."""
    n = 0
    for p in _ordered(pg):
        if p.identifier not in data:
            continue
        v = data[p.identifier]
        try:
            if p.type == "POINTER":
                n += load(getattr(pg, p.identifier), v)
            else:
                setattr(pg, p.identifier, set(v) if p.type == "ENUM" and p.is_enum_flag else v)
                n += 1
        except (TypeError, ValueError, AttributeError):
            pass
    return n


def reset(pg):
    for p in _ordered(pg):
        if p.type == "POINTER":
            reset(getattr(pg, p.identifier))
        else:
            pg.property_unset(p.identifier)
    for p in _ordered(pg):
        if p.identifier in LEAD:
            try:
                setattr(pg, p.identifier, getattr(pg, p.identifier))
            except (TypeError, ValueError):
                pass


# --------------------------------------------------------------------------- caches on save

def _temp_roots():
    roots = {tempfile.gettempdir(), bpy.app.tempdir, "/tmp", "/private/tmp", "/private/var/folders"}
    return [os.path.realpath(r) for r in roots if r]


def _is_temp(path):
    rp = os.path.realpath(path)
    return any(rp.startswith(r + os.sep) or rp == r for r in _temp_roots())


def _relocate_caches(target):
    folder = os.path.dirname(target)
    store = os.path.join(folder, os.path.splitext(os.path.basename(target))[0] + "_aether_cache")
    moved = 0
    for vol in bpy.data.volumes:
        fp = bpy.path.abspath(vol.filepath)
        if not fp or not _is_temp(fp) or not os.path.exists(fp):
            continue
        src = os.path.dirname(fp)
        dst = os.path.join(store, os.path.basename(src))
        shutil.copytree(src, dst, dirs_exist_ok=True)
        vol.filepath = bpy.path.relpath(os.path.join(dst, os.path.basename(fp)), start=folder)
        moved += 1
    for ob in bpy.data.objects:
        p = ob.get("af_cache")
        if not p:
            continue
        fp = bpy.path.abspath(p)
        if _is_temp(fp) and os.path.exists(fp):
            dst = os.path.join(store, "fracture", os.path.basename(fp))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(fp, dst)
            fp = dst
            moved += 1
        ob["af_cache"] = bpy.path.relpath(fp, start=folder)
    for ob in bpy.data.objects:
        for mod in ob.modifiers:
            if mod.type != "MESH_CACHE" or mod.name != "Aether Softbody" or not mod.filepath:
                continue
            fp = bpy.path.abspath(mod.filepath)
            if _is_temp(fp) and os.path.exists(fp):
                dst = os.path.join(store, "softbody", os.path.basename(fp))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(fp, dst)
                fp = dst
                moved += 1
            mod.filepath = bpy.path.relpath(fp, start=folder)
            ob["as_cache"] = mod.filepath
    for ob in bpy.data.objects:
        for key in ("afl_ww_dir", "afl_cache", "ap_dir", "ac_dir", "av_dir"):
            p = ob.get(key)
            if not p:
                continue
            fp = bpy.path.abspath(p).rstrip(os.sep)
            if _is_temp(fp) and os.path.isdir(fp):
                dst = os.path.join(store, os.path.basename(fp))
                shutil.copytree(fp, dst, dirs_exist_ok=True)
                fp = dst
                moved += 1
            ob[key] = bpy.path.relpath(fp, start=folder)
    return moved


def _pack_audio():
    n = 0
    for sc in bpy.data.scenes:
        se = sc.sequence_editor
        if se is None:
            continue
        for st in se.strips_all:
            snd = getattr(st, "sound", None)
            if snd is not None and snd.packed_file is None and st.name.startswith("MG_Audio"):
                try:
                    snd.pack()
                    n += 1
                except RuntimeError:
                    pass
    return n


@persistent
def _on_save_pre(filepath, *_):
    pr = _prefs()
    if pr is None or not filepath:
        return
    moved = _relocate_caches(filepath) if pr.keep_caches else 0
    packed = _pack_audio() if pr.pack_audio else 0
    if moved or packed:
        print(f"[Aether Suite] saved with {moved} cache(s) beside the .blend and {packed} song(s) packed")


@persistent
def _on_load_post(*_):
    pr = _prefs()
    if pr is None or not pr.auto_apply or bpy.data.filepath:
        return
    saved = _read_defaults()
    for module, _label, prop, _icon in TOOLS:
        if prop in saved:
            for sc in bpy.data.scenes:
                pg = _settings(sc, prop)
                if pg is not None:
                    load(pg, saved[prop])


# --------------------------------------------------------------------------- operators

def _targets(context, tool):
    out = []
    for module, label, prop, _icon in TOOLS:
        if tool in ("ALL", module):
            pg = _settings(context.scene, prop)
            if pg is not None:
                out.append((module, label, prop, pg))
    return out


class AS_OT_enable_all(bpy.types.Operator):
    bl_idname = "aether_suite.enable_all"
    bl_label = "Enable All & Remember"
    bl_description = "Enable every Aether tool and save Preferences, so they load in every future session"

    def execute(self, context):
        missing = []
        for module, label, _prop, _icon in TOOLS:
            if _enabled(module):
                continue
            try:
                addon_utils.enable(module, default_set=True, persistent=True)
            except Exception:
                missing.append(label)
        if not _enabled(__package__):
            addon_utils.enable(__package__, default_set=True, persistent=True)
        bpy.ops.wm.save_userpref()
        if missing:
            self.report({"WARNING"}, "Not installed: " + ", ".join(missing))
        else:
            self.report({"INFO"}, "All Aether tools enabled and remembered")
        return {"FINISHED"}


class AS_OT_reset(bpy.types.Operator):
    bl_idname = "aether_suite.reset"
    bl_label = "Reset Settings"
    bl_description = "Restore factory settings in this scene"
    bl_options = {"REGISTER", "UNDO"}
    tool: StringProperty(default="ALL")

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        for _m, label, _p, pg in _targets(context, self.tool):
            reset(pg)
        self.report({"INFO"}, "Settings reset to factory defaults")
        return {"FINISHED"}


class AS_OT_save_defaults(bpy.types.Operator):
    bl_idname = "aether_suite.save_defaults"
    bl_label = "Save as My Defaults"
    bl_description = "Remember these settings; new files start with them (stored in your Blender config)"
    tool: StringProperty(default="ALL")

    def execute(self, context):
        data = _read_defaults()
        names = []
        for _m, label, prop, pg in _targets(context, self.tool):
            data[prop] = dump(pg)
            names.append(label)
        _write_defaults(data)
        self.report({"INFO"}, "Saved defaults: " + ", ".join(names))
        return {"FINISHED"}


class AS_OT_load_defaults(bpy.types.Operator):
    bl_idname = "aether_suite.load_defaults"
    bl_label = "Load My Defaults"
    bl_description = "Apply your saved defaults to this scene"
    bl_options = {"REGISTER", "UNDO"}
    tool: StringProperty(default="ALL")

    def execute(self, context):
        data = _read_defaults()
        done = [label for _m, label, prop, pg in _targets(context, self.tool) if prop in data and load(pg, data[prop])]
        self.report({"INFO"} if done else {"WARNING"},
                    ("Loaded: " + ", ".join(done)) if done else "No saved defaults yet")
        return {"FINISHED"}


class AS_OT_forget_defaults(bpy.types.Operator):
    bl_idname = "aether_suite.forget_defaults"
    bl_label = "Forget My Defaults"
    bl_description = "Delete saved defaults so new files use factory settings again"
    tool: StringProperty(default="ALL")

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        data = _read_defaults()
        for module, _label, prop, _icon in TOOLS:
            if self.tool in ("ALL", module):
                data.pop(prop, None)
        _write_defaults(data)
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

class AS_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    auto_apply: BoolProperty(name="Start New Files With My Defaults", default=True,
                             description="Automatically load your saved Aether Suite defaults whenever a new .blend file is created")
    keep_caches: BoolProperty(name="Keep Simulation Caches With .blend", default=True,
                              description="On save, copy smoke and liquid VDBs, whitewater, fracture debris and softbody caches out of temp folders "
                                          "into <file>_aether_cache next to the .blend")
    pack_audio: BoolProperty(name="Pack Motion Songs Into .blend", default=True,
                             description="Automatically embed Aether Motion audio files inside the saved .blend file so scenes remain portable")

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "auto_apply")
        col.prop(self, "keep_caches")
        col.prop(self, "pack_audio")
        col.label(text=f"Defaults file: {_defaults_path()}", icon="FILE")


def _tool_buttons(row, module):
    for op, icon in (("aether_suite.reset", "LOOP_BACK"), ("aether_suite.save_defaults", "FILE_TICK"),
                     ("aether_suite.load_defaults", "IMPORT")):
        row.operator(op, text="", icon=icon).tool = module


class AS_PT_suite(bpy.types.Panel):
    bl_label = "Aether Suite"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("suite")
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("suite", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("suite"))

    def draw(self, context):
        L = self.layout
        pr = _prefs()
        saved = _read_defaults()

        box = L.box()
        box.label(text="Tools", icon="PLUGIN")
        col = box.column(align=True)
        for module, label, prop, icon in TOOLS:
            row = col.row(align=True)
            on = _enabled(module)
            row.label(text=label + ("  ★" if prop in saved else ""), icon=icon if on else "CHECKBOX_DEHLT")
            if on and _settings(context.scene, prop) is not None:
                _tool_buttons(row, module)
            elif not on:
                row.label(text="off")
        row = box.row(align=True)
        row.operator("aether_suite.enable_all", icon="CHECKMARK")
        box.prop(context.preferences, "use_preferences_save", text="Auto-Save Preferences")

        box = L.box()
        box.label(text="All Tools", icon="SETTINGS")
        row = box.row(align=True)
        row.operator("aether_suite.reset", text="Reset", icon="LOOP_BACK").tool = "ALL"
        row.operator("aether_suite.save_defaults", text="Save Mine", icon="FILE_TICK").tool = "ALL"
        row.operator("aether_suite.load_defaults", text="Load Mine", icon="IMPORT").tool = "ALL"
        box.operator("aether_suite.forget_defaults", icon="TRASH").tool = "ALL"
        if pr is not None:
            box.prop(pr, "auto_apply")

        box = L.box()
        box.label(text="Saving", icon="FILE_BLEND")
        if pr is not None:
            box.prop(pr, "keep_caches")
            box.prop(pr, "pack_audio")
        box.operator("wm.save_mainfile", text="Save Project", icon="FILE_TICK")
        if not bpy.data.filepath:
            box.label(text="Unsaved file: caches live in a temp folder", icon="ERROR")


CLASSES = (AS_Preferences, AS_OT_enable_all, AS_OT_reset, AS_OT_save_defaults, AS_OT_load_defaults,
           AS_OT_forget_defaults, AS_PT_suite)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bridge.register()
    bakes.register()
    search.register()
    bpy.app.handlers.save_pre.append(_on_save_pre)
    bpy.app.handlers.load_post.append(_on_load_post)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    for h, fn in ((bpy.app.handlers.save_pre, _on_save_pre), (bpy.app.handlers.load_post, _on_load_post)):
        if fn in h:
            h.remove(fn)
    search.unregister()
    bakes.unregister()
    bridge.unregister()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
