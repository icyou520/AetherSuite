"""Global search across every Aether add-on (and Tessera): settings, option values, operators and panels.

The index is discovered at runtime from the registered classes, so new controls are searchable automatically.
Picking a result pins it under the search field (editable / clickable right there) and focuses its panel,
hiding the other Aether panels until "Show All"."""

import sys
import time

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, StringProperty

from . import ui_icon

TOOL_LABEL = {
    "suite": "Suite", "track": "Track", "fields": "Fields", "smoke": "Smoke", "fluids": "Fluids", "particles": "Particles", "cloth": "Cloth",
    "weaver": "Weaver", "softbody": "Softbody", "mpm": "MPM", "fracture": "Fracture", "motion": "Motion", "splash": "Splash",
    "clouds": "Clouds", "tessera": "Tessera", "bridge": "Sim Bridge", "bakes": "Bakes",
}
SKIP = {"rna_type", "name", "last_stats", "cache_dir", "baking", "progress"}
MAX_PINS = 6
MAX_RESULTS = 60
OWNERS = (("SCENE", bpy.types.Scene), ("OBJECT", bpy.types.Object))
OWNER_NOTE = {"SCENE": "", "OBJECT": " (object)"}


def tool_of(module):
    parts = module.split(".")
    if parts[0] == "aether_suite":
        return parts[1] if len(parts) > 1 and parts[1] in ("bridge", "bakes") else "suite"
    if parts[0] == "remesher_blender":
        return "tessera"
    if parts[0].startswith("aether_") and parts[0][7:] in TOOL_LABEL:
        return parts[0][7:]
    return None


def tool_icon(tool):
    return {"icon": "MOD_REMESH"} if tool == "tessera" else {"icon_value": ui_icon.icon(tool)}


# --------------------------------------------------------------------------- index

class Entry:
    __slots__ = ("key", "label", "desc", "tool", "hay")

    def __init__(self, key, label, desc, tool, extra=""):
        self.key, self.label, self.desc, self.tool = key, label, desc or "", tool
        self.hay = f"{label} {desc} {TOOL_LABEL[tool]} {extra}".lower()


_cache = {"t": 0.0, "entries": [], "by_label": {}, "by_key": {}}


def _group_class(prop, owner_inst=None):
    # add-ons may reuse a class name, so prefer the class of the live data over a lookup by name
    if owner_inst is not None:
        val = getattr(owner_inst, prop.identifier, None)
        if isinstance(val, bpy.types.PropertyGroup):
            return type(val)
    try:
        return bpy.types.PropertyGroup.bl_rna_get_subclass_py(prop.fixed_type.identifier)
    except Exception:
        return None


def _annotation(cls, ident):
    for c in cls.__mro__:
        a = c.__dict__.get("__annotations__", {})
        if ident in a:
            return a[ident]
    return None


def _enum_items(cls, q, inst, context):
    items = [(i.identifier, i.name, i.description) for i in q.enum_items]
    if items or inst is None:
        return items
    ann = _annotation(cls, q.identifier)
    fn = getattr(ann, "keywords", {}).get("items")
    try:
        raw = fn(inst, context) if callable(fn) else (fn or ())
        return [(it[0], it[1], it[2] if len(it) > 2 else "") for it in raw if it and it[0]]
    except Exception:
        return []


def resolve(context, owner, path):
    data = context.scene if owner == "SCENE" else context.active_object
    parts = path.split(".")
    for p in parts[:-1]:
        data = getattr(data, p, None) if data is not None else None
    return data, parts[-1]


def _walk(context, out, owner, path, cls, tool, group_label, depth):
    inst, _ = resolve(context, owner, path + ".x")
    for q in cls.bl_rna.properties:
        k = q.identifier
        if k in SKIP or k.startswith(("show_", "_")) or q.is_hidden or q.is_readonly:
            continue
        p = f"{path}.{k}"
        if q.type == "POINTER":
            sub = _group_class(q, inst)
            if sub is not None and depth < 2:
                _walk(context, out, owner, p, sub, tool, q.name, depth + 1)
            continue
        if q.type == "COLLECTION":
            continue
        where = TOOL_LABEL[tool] + (f" › {group_label}" if group_label else "") + OWNER_NOTE[owner]
        out.append(Entry(f"P|{owner}|{p}|{tool}", f"{q.name}  ·  {where}", q.description, tool, k))
        if q.type == "ENUM" and not q.is_enum_flag:
            for ident, name, desc in _enum_items(cls, q, inst, context):
                out.append(Entry(f"E|{owner}|{p}|{tool}|{ident}", f"• {name}  ·  {where} › {q.name}", desc, tool,
                                 f"{k} {q.name}"))


def build(context, max_age=2.0):
    if time.time() - _cache["t"] < max_age and _cache["entries"]:
        return _cache["entries"]
    out = []
    for cls in bpy.types.Panel.__subclasses__():
        if getattr(cls, "bl_category", "") == "Aether" and not getattr(cls, "bl_parent_id", "") \
                and cls.__name__ != "AS_PT_search":
            tool = tool_of(cls.__module__)
            if tool:
                out.append(Entry(f"T|{tool}", f"▣ {TOOL_LABEL[tool]} panel", f"Show only the {TOOL_LABEL[tool]} panel",
                                 tool, "panel tool"))
    for owner, T in OWNERS:
        inst = context.scene if owner == "SCENE" else (context.active_object or next(iter(bpy.data.objects), None))
        for p in T.bl_rna.properties:
            if p.type != "POINTER":
                continue
            cls = _group_class(p, inst)
            tool = tool_of(cls.__module__) if cls else None
            if tool:
                _walk(context, out, owner, p.identifier, cls, tool, "", 0)
    for cls in bpy.types.Operator.__subclasses__():
        tool = tool_of(cls.__module__)
        idname = getattr(cls, "bl_idname", "")
        if not tool or not idname or "INTERNAL" in getattr(cls, "bl_options", set()) \
                or idname.startswith("aether_suite.search"):
            continue
        label = getattr(cls, "bl_label", "") or idname
        desc = getattr(cls, "bl_description", "") or (cls.__doc__ or "").strip()
        out.append(Entry(f"O|{idname}|{tool}", f"▶ {label}  ·  {TOOL_LABEL[tool]}", desc, tool, idname))

    seen = {}
    for e in out:
        n = seen.get(e.label, 0)
        seen[e.label] = n + 1
        if n:
            e.label = f"{e.label} ({n + 1})"
    _cache.update(t=time.time(), entries=out, by_label={e.label: e for e in out}, by_key={e.key: e for e in out})
    return out


def find(context, text, limit=MAX_RESULTS):
    words = text.lower().split()
    entries = build(context)
    if not words:
        return entries[:limit]
    scored = []
    for e in entries:
        if not all(w in e.hay for w in words):
            continue
        lab = e.label.lower().lstrip("▶•▣ ")
        s = 0 if lab.startswith(words[0]) else 1 if words[0] in lab else 2
        s += 0.5 * (e.key[0] == "E")
        scored.append((s, len(e.label), e))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored[:limit]]


# --------------------------------------------------------------------------- acting on a result

def _redraw(context):
    for area in (context.screen.areas if context.screen else ()):
        if area.type == "VIEW_3D":
            area.tag_redraw()


def pin(s, key):
    for i, p in enumerate(s.pins):
        if p.key == key:
            s.pins.remove(i)
            break
    s.pins.add().key = key
    s.pins.move(len(s.pins) - 1, 0)
    while len(s.pins) > MAX_PINS:
        s.pins.remove(len(s.pins) - 1)


def act(context, e):
    s = context.window_manager.aether_search
    kind = e.key[0]
    if kind == "E":
        _k, owner, path, tool, ident = e.key.split("|", 4)
        data, attr = resolve(context, owner, path)
        if data is not None:
            try:
                setattr(data, attr, ident)
            except Exception as ex:
                print("Aether search:", ex)
        pin(s, f"P|{owner}|{path}|{tool}")
    elif kind != "T":
        pin(s, e.key)
    if s.focus_on_pick or kind == "T":
        s.focus = e.tool
    _redraw(context)


# --------------------------------------------------------------------------- properties

def _search(self, context, edit_text):
    return [(e.label, e.desc[:200]) for e in find(context, edit_text)]


def _query_changed(self, context):
    text = self.query
    if not text:
        return
    e = _cache["by_label"].get(text)
    if e is None:
        hits = find(context, text, 1)
        e = hits[0] if hits else None
    self["query"] = ""
    if e is not None:
        act(context, e)


class AS_SearchPin(bpy.types.PropertyGroup):
    key: StringProperty(description="Identifier of a pinned Aether Search shortcut")


_view_items = []


def _view_enum(self, context):
    global _view_items
    items = [("ALL", "All Tools", "Show every Aether panel", "COLLAPSEMENU", 0)]
    for tool in TOOL_LABEL:
        if tool in ("suite", "tessera", "bridge", "bakes") or f"aether_{tool}" not in sys.modules:
            continue
        items.append((tool, TOOL_LABEL[tool], f"Show only the {TOOL_LABEL[tool]} panel",
                      ui_icon.icon(tool), len(items)))
    _view_items = items
    return items


def _view_get(self):
    return next((it[4] for it in _view_items if it[0] == self.focus), 0)


def _view_set(self, value):
    self.focus = next((it[0] for it in _view_items if it[4] == value and it[0] != "ALL"), "")


class AS_SearchState(bpy.types.PropertyGroup):
    query: StringProperty(name="Search", search=_search, update=_query_changed, options={"SKIP_SAVE"},
                          description="Find any setting, option or action in the Aether add-ons")
    focus: StringProperty(name="Focus", description="Tool whose panel is shown alone")
    view: EnumProperty(name="Show", items=_view_enum, get=_view_get, set=_view_set,
                       description="Show every Aether panel, or just one tool's")
    focus_on_pick: BoolProperty(name="Focus Panel on Pick", default=True,
                                description="Picking a result hides the other Aether panels until Show All")
    pins: CollectionProperty(type=AS_SearchPin)


# --------------------------------------------------------------------------- operators

_popup_items = []


def _popup_enum(self, context):
    global _popup_items
    _popup_items = [(e.key, e.label, e.desc[:200], ui_icon.icon(e.tool) if e.tool != "tessera" else 0, i)
                    for i, e in enumerate(build(context))]
    return _popup_items


class AS_OT_search_popup(bpy.types.Operator):
    bl_idname = "aether_suite.search_popup"
    bl_label = "Search Aether"
    bl_description = "Search every Aether setting, option and action (Ctrl Alt F in the 3D View)"
    bl_property = "item"
    bl_options = {"REGISTER", "UNDO"}

    item: EnumProperty(items=_popup_enum)

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        e = _cache["by_key"].get(self.item)
        if e is None:
            return {"CANCELLED"}
        act(context, e)
        return {"FINISHED"}


class AS_OT_search_focus(bpy.types.Operator):
    bl_idname = "aether_suite.search_focus"
    bl_label = "Focus Panel"
    bl_description = "Show only this tool's panel (empty: show all panels)"
    bl_options = {"INTERNAL"}

    tool: StringProperty()

    def execute(self, context):
        context.window_manager.aether_search.focus = self.tool
        _redraw(context)
        return {"FINISHED"}


class AS_OT_search_unpin(bpy.types.Operator):
    bl_idname = "aether_suite.search_unpin"
    bl_label = "Remove"
    bl_description = "Remove this result (-1: clear all)"
    bl_options = {"INTERNAL"}

    index: bpy.props.IntProperty(default=-1)

    def execute(self, context):
        s = context.window_manager.aether_search
        if self.index < 0:
            s.pins.clear()
        elif self.index < len(s.pins):
            s.pins.remove(self.index)
        _redraw(context)
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

def _draw_pin(layout, context, i, key):
    kind = key[0]
    parts = key.split("|")
    tool = parts[-1]
    if tool not in TOOL_LABEL:
        return
    row = layout.row(align=True)
    row.label(text="", **tool_icon(tool))
    if kind == "P":
        data, attr = resolve(context, parts[1], parts[2])
        if data is not None and hasattr(data, attr):
            row.prop(data, attr)
        else:
            row.label(text=f"{parts[2].split('.')[-1]}: needs an active object")
    elif kind == "O":
        e = _cache["by_key"].get(key)
        text = e.label[2:].split("  ·  ")[0] if e else parts[1]
        row.operator(parts[1], text=text)
    sub = row.row(align=True)
    sub.operator("aether_suite.search_focus", text="", icon="ZOOM_SELECTED", emboss=False).tool = tool
    sub.operator("aether_suite.search_unpin", text="", icon="X", emboss=False).index = i


class AS_PT_search(bpy.types.Panel):
    bl_label = "Search"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = 0
    bl_options = {"HIDE_HEADER"}

    def draw(self, context):
        lay = self.layout
        s = context.window_manager.aether_search
        if not _view_items:
            _view_enum(s, context)
        col = lay.column(align=True)
        row = col.row(align=True)
        row.scale_y = 1.2
        if s.focus and s.focus not in [it[0] for it in _view_items[1:]]:
            row.label(text=f"Showing {TOOL_LABEL.get(s.focus, s.focus)} only", **tool_icon(s.focus))
        else:
            row.prop(s, "view", text="")
        if s.focus:
            row.operator("aether_suite.search_focus", text="", icon="X").tool = ""
        row = col.row(align=True)
        try:
            row.prop(s, "query", text="", icon="VIEWZOOM", placeholder="Search Aether…")
        except TypeError:
            row.prop(s, "query", text="", icon="VIEWZOOM")
        row.prop(s, "focus_on_pick", text="", icon="ZOOM_SELECTED" if s.focus_on_pick else "ZOOM_PREVIOUS")
        if s.pins:
            if not _cache["by_key"]:
                build(context)
            col = lay.column(align=True)
            for i, p in enumerate(s.pins):
                _draw_pin(col, context, i, p.key)
            r = lay.row()
            r.alignment = "RIGHT"
            r.operator("aether_suite.search_unpin", text="Clear", icon="TRASH", emboss=False).index = -1


CLASSES = (AS_SearchPin, AS_SearchState, AS_OT_search_popup, AS_OT_search_focus, AS_OT_search_unpin, AS_PT_search)
_keymaps = []


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.aether_search = bpy.props.PointerProperty(type=AS_SearchState)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
        kmi = km.keymap_items.new(AS_OT_search_popup.bl_idname, "F", "PRESS", ctrl=True, alt=True)
        _keymaps.append((km, kmi))


def unregister():
    for km, kmi in _keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _keymaps.clear()
    del bpy.types.WindowManager.aether_search
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
