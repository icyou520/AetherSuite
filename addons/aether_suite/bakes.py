"""Bake housekeeping: see how much disk each Aether sim's bakes use, delete them, and reveal them in Finder."""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

import bpy

from . import ui_icon
from bpy.props import StringProperty

# key, label, icon, scene settings, clear operator, object keys pointing at bake folders/files, main panel
TOOLS = (
    ("fluids", "Fluids", "MOD_OCEAN", "aether_fluids", "aether_fluids.clear", ("afl_cache", "afl_ww_dir"), "AFL_PT_fluids"),
    ("smoke", "Smoke", "MOD_FLUIDSIM", "aether_smoke", None, (), "AETHER_PT_main"),
    ("particles", "Particles", "PARTICLES", "aether_particles", "aether_particles.clear", ("ap_dir",), "AP_PT_main"),
    ("cloth", "Cloth", "MOD_CLOTH", "aether_cloth", "aether_cloth.clear", ("ac_dir",), "AC_PT_main"),
    ("weaver", "Weaver", "MOD_SOFT", "aether_weaver", "aether_weaver.clear", ("av_dir",), "AV_PT_main"),
    ("softbody", "Softbody", "MOD_SOFT", "aether_softbody", "aether_softbody.clear", ("as_cache",), "AS_PT_softbody"),
    ("mpm", "MPM", "PARTICLES", "aether_mpm", "aether_mpm.clear", ("am_dir",), "AM_PT_main"),
    ("fracture", "Fracture", "MOD_EXPLODE", "aether_fracture", "aether_fracture.clear", ("af_cache",), "AF_PT_panel"),
)
TOOL = {t[0]: t for t in TOOLS}
PANEL_TOOL = {t[6]: t[0] for t in TOOLS}
BAKE_EXT = (".vdb", ".npz", ".npy", ".pc2", ".mdd", ".bin", ".json", ".abc", ".ply", ".obj")
TMP = tempfile.gettempdir()

_size_cache = {}


# --------------------------------------------------------------------------- where bakes live

def _blend_store():
    if not bpy.data.filepath:
        return None
    return os.path.splitext(bpy.path.abspath(bpy.data.filepath))[0] + "_aether_cache"


def _smoke_dirs(scene):
    s = getattr(scene, "aether_smoke", None)
    v = s.volume_obj if s is not None else None
    if v is None:
        return []
    if s.cache_dir and s.cache_dir.strip():
        return [bpy.path.abspath(s.cache_dir.strip())]
    if bpy.data.filepath:
        return [os.path.join(os.path.dirname(bpy.path.abspath(bpy.data.filepath)), f"aether_cache_{v.name}")]
    return [os.path.join(TMP, f"aether_cache_{v.name}")]


def root(scene, key):
    """Folder where this tool writes new bakes for the open file."""
    if key == "smoke":
        d = _smoke_dirs(scene)
        return d[0] if d else None
    if key == "fracture":
        if bpy.data.filepath:
            return bpy.path.abspath("//aether_fracture_cache")
        return os.path.join(bpy.app.tempdir or TMP, "aether_fracture_cache")
    store = _blend_store()
    return os.path.join(store, key) if store else os.path.join(TMP, f"aether_{key}")


def _abs(p):
    return os.path.normpath(bpy.path.abspath(p)).rstrip(os.sep) if p else ""


SHARED_TEMP = ("fluids", "particles", "cloth", "weaver", "softbody", "mpm")


def _root_is_shared(key):
    """Unsaved files of every session bake into one temp folder per tool; only its subfolders are ours."""
    return not bpy.data.filepath and key in SHARED_TEMP


def paths(scene, key):
    """Every bake folder or file of this tool that the open file uses or writes to."""
    r = root(scene, key)
    out = [] if _root_is_shared(key) or r is None else [r]
    t = TOOL[key]
    s = getattr(scene, t[3], None)
    cd = getattr(s, "cache_dir", "") if s is not None and key != "smoke" else ""
    if cd:
        out.append(_abs(cd))
    for ob in bpy.data.objects:
        for k in t[5]:
            p = ob.get(k)
            if isinstance(p, str) and p:
                out.append(_abs(p))
        if key == "softbody":
            out += [_abs(m.filepath) for m in ob.modifiers
                    if m.type == "MESH_CACHE" and m.name == "Aether Softbody" and m.filepath]
    if key in ("fluids", "smoke"):
        vols = []
        if key == "smoke" and s is not None and s.volume_obj is not None and s.volume_obj.type == "VOLUME":
            vols = [s.volume_obj.data]
        elif key == "fluids":
            vols = [v for v in bpy.data.volumes if v.name.startswith("AFL_")]
        out += [os.path.dirname(_abs(v.filepath)) for v in vols if v.filepath]
    out = [os.path.normpath(p) for p in out if p]
    keep = []
    for p in sorted(set(out), key=len):
        if not any(p.startswith(k + os.sep) for k in keep):
            keep.append(p)
    return keep


def temp_leftovers(scene):
    """Bakes from earlier unsaved sessions sitting in the temp folder that this file doesn't use."""
    used = {p for key in TOOL for p in paths(scene, key)}
    found = []
    for k in SHARED_TEMP:
        d = os.path.join(TMP, f"aether_{k}")
        if os.path.isdir(d):
            found += [os.path.join(d, f) for f in os.listdir(d)]
    found += glob.glob(os.path.join(TMP, "aether_cache_*"))

    def in_use(p):
        return any(u == p or u.startswith(p + os.sep) or p.startswith(u + os.sep) for u in used)

    return [p for p in found if os.path.exists(p) and not in_use(p)]


# --------------------------------------------------------------------------- disk

def _walk_size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    total = 0
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def size(p, ttl=4.0):
    now = time.monotonic()
    hit = _size_cache.get(p)
    if hit and now - hit[0] < ttl:
        return hit[1]
    n = _walk_size(p) if os.path.exists(p) else 0
    _size_cache[p] = (now, n)
    return n


def tool_size(scene, key):
    return sum(size(p) for p in paths(scene, key))


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024.0


def _protected(p):
    p = os.path.realpath(p)
    home = os.path.realpath(os.path.expanduser("~"))
    blend_dir = os.path.realpath(os.path.dirname(bpy.path.abspath(bpy.data.filepath))) if bpy.data.filepath else ""
    return p in ("/", home, blend_dir, os.path.realpath(TMP)) or p.count(os.sep) < 3


def delete(p):
    """Remove a bake folder or file; folders not named like an Aether cache only lose their bake files."""
    if not os.path.exists(p) or _protected(p):
        return 0
    n = size(p, ttl=0)
    named = "aether" in os.path.basename(p).lower() or "aether" in os.path.basename(os.path.dirname(p)).lower()
    if os.path.isfile(p):
        if named or p.lower().endswith(BAKE_EXT):
            os.remove(p)
        else:
            n = 0
    elif named:
        shutil.rmtree(p, ignore_errors=True)
    else:
        n = 0
        for f in os.listdir(p):
            fp = os.path.join(p, f)
            if os.path.isfile(fp) and f.lower().endswith(BAKE_EXT):
                n += os.path.getsize(fp)
                os.remove(fp)
    _size_cache.pop(p, None)
    return n


def reveal(p):
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    if sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        bpy.ops.wm.path_open(filepath=p)


def where(scene, key):
    """The folder to show in Finder: the one holding this file's current bake if there is one."""
    r = root(scene, key) or (os.path.dirname(bpy.path.abspath(bpy.data.filepath)) if bpy.data.filepath else TMP)
    ps = [p for p in paths(scene, key) if p != r] + [r]
    for p in ps:
        if os.path.exists(p):
            return p if os.path.isdir(p) else os.path.dirname(p)
    return r


def _enabled_tools(scene):
    return [t for t in TOOLS if getattr(scene, t[3], None) is not None]


def clear_tool(context, key):
    scene = context.scene
    t = TOOL[key]
    s = getattr(scene, t[3], None)
    if s is not None and getattr(s, "baking", False):
        raise RuntimeError(f"{t[1]} is baking: stop it first")
    targets = paths(scene, key)
    freed = sum(size(p, ttl=0) for p in targets)
    if t[4]:
        mod, op = t[4].split(".")
        fn = getattr(getattr(bpy.ops, mod), op)
        if fn.poll():
            fn()
    if key == "smoke" and s is not None and s.volume_obj is not None and s.volume_obj.type == "VOLUME":
        s.volume_obj.data.filepath = ""
        s.volume_obj.data.is_sequence = False
    for p in targets:
        delete(p)
    return freed - sum(size(p, ttl=0) for p in targets)


# --------------------------------------------------------------------------- operators

class AS_OT_delete_bakes(bpy.types.Operator):
    bl_idname = "aether_suite.delete_bakes"
    bl_label = "Delete Bakes"
    bl_description = "Delete the baked simulation files from disk and clear the baked result from the scene"
    bl_options = {"REGISTER", "UNDO"}
    tool: StringProperty(default="ALL")

    def _keys(self, context):
        return [t[0] for t in _enabled_tools(context.scene)] if self.tool == "ALL" else [self.tool]

    def invoke(self, context, event):
        n = sum(tool_size(context.scene, k) for k in self._keys(context))
        what = "all Aether bakes" if self.tool == "ALL" else f"{TOOL[self.tool][1]} bakes"
        try:
            return context.window_manager.invoke_confirm(
                self, event, title=f"Delete {what}?", message=f"Frees {human(n)}. You can re-bake any time.",
                confirm_text="Delete", icon="WARNING")
        except TypeError:
            return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        freed, failed = 0, []
        for k in self._keys(context):
            try:
                freed += clear_tool(context, k)
            except RuntimeError as e:
                failed.append(str(e))
        _size_cache.clear()
        for a in context.screen.areas if context.screen else ():
            a.tag_redraw()
        msg = f"Deleted bakes, freed {human(freed)}"
        self.report({"WARNING"} if failed else {"INFO"}, msg + ("; " + "; ".join(failed) if failed else ""))
        return {"FINISHED"}


class AS_OT_delete_temp_bakes(bpy.types.Operator):
    bl_idname = "aether_suite.delete_temp_bakes"
    bl_label = "Clear Old Temp Bakes"
    bl_description = "Delete bakes left in the temp folder by earlier unsaved sessions (this file's bakes are kept)"

    def invoke(self, context, event):
        n = sum(size(p) for p in temp_leftovers(context.scene))
        try:
            return context.window_manager.invoke_confirm(
                self, event, title="Clear old temp bakes?", message=f"Frees {human(n)} from unsaved sessions.",
                confirm_text="Delete", icon="WARNING")
        except TypeError:
            return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        freed = sum(delete(p) for p in temp_leftovers(context.scene))
        _size_cache.clear()
        self.report({"INFO"}, f"Freed {human(freed)}")
        return {"FINISHED"}


class AS_OT_show_bakes(bpy.types.Operator):
    bl_idname = "aether_suite.show_bakes"
    bl_label = "Show in Finder"
    bl_description = "Open the folder where these bakes are stored"
    tool: StringProperty(default="ALL")

    def execute(self, context):
        if self.tool == "ALL":
            p = _blend_store() or TMP
            if bpy.data.filepath and not os.path.exists(p):
                p = os.path.dirname(bpy.path.abspath(bpy.data.filepath))
        elif self.tool == "TEMP":
            p = TMP
        else:
            p = where(context.scene, self.tool)
        reveal(p)
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

def _tool_row(layout, scene, key, label=None, icon="NONE"):
    n = tool_size(scene, key)
    row = layout.row(align=True)
    sub = row.row(align=True)
    sub.active = n > 0
    sub.label(text=f"{label}  {human(n)}" if label else (f"Bakes  {human(n)}" if n else "No bakes"), icon=icon)
    row.operator("aether_suite.show_bakes", text="", icon="FILE_FOLDER", emboss=False).tool = key
    trash = row.row(align=True)
    trash.enabled = n > 0
    trash.operator("aether_suite.delete_bakes", text="", icon="TRASH", emboss=False).tool = key


class AS_PT_bakes(bpy.types.Panel):
    bl_label = "Bakes"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("bakes")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("bakes", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("bakes"))

    def draw(self, context):
        scene = context.scene
        L = self.layout
        tools = _enabled_tools(scene)
        col = L.column(align=True)
        total = 0
        for key, label, icon, *_ in tools:
            total += tool_size(scene, key)
            _tool_row(col, scene, key, label, icon)
        if not tools:
            col.label(text="No Aether sims enabled", icon="INFO")

        row = L.row(align=True)
        sub = row.row(align=True)
        sub.enabled = total > 0
        sub.operator("aether_suite.delete_bakes", text=f"Delete All  ({human(total)})", icon="TRASH").tool = "ALL"
        row.operator("aether_suite.show_bakes", text="", icon="FILE_FOLDER").tool = "ALL"

        old = sum(size(p) for p in temp_leftovers(scene))
        if old:
            row = L.row(align=True)
            row.active = False
            row.label(text=f"Old temp bakes  {human(old)}", icon="TIME")
            row.operator("aether_suite.show_bakes", text="", icon="FILE_FOLDER", emboss=False).tool = "TEMP"
            row.operator("aether_suite.delete_temp_bakes", text="", icon="TRASH", emboss=False)
        if not bpy.data.filepath:
            r = L.row()
            r.active = False
            r.label(text="Unsaved: bakes are in a temp folder", icon="INFO")


def _panel_footer(self, context):
    key = PANEL_TOOL.get(type(self).__name__) or PANEL_TOOL.get(getattr(self, "bl_idname", ""))
    if key is None or getattr(context.scene, TOOL[key][3], None) is None:
        return
    col = self.layout.column()
    col.separator(factor=0.5)
    _tool_row(col, context.scene, key, icon="FILE_CACHE")


def _hook_panels():
    for name in PANEL_TOOL:
        cls = getattr(bpy.types, name, None)
        if cls is None:
            continue
        try:
            fns = cls._dyn_ui_initialize()
        except Exception:
            continue
        if _panel_footer not in fns:
            fns.append(_panel_footer)
    return 3.0


def _unhook_panels():
    for name in PANEL_TOOL:
        cls = getattr(bpy.types, name, None)
        if cls is not None:
            try:
                cls.remove(_panel_footer)
            except Exception:
                pass


CLASSES = (AS_OT_delete_bakes, AS_OT_delete_temp_bakes, AS_OT_show_bakes, AS_PT_bakes)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.app.timers.register(_hook_panels, first_interval=0.5, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_hook_panels):
        bpy.app.timers.unregister(_hook_panels)
    _unhook_panels()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
