"""Shared building blocks for every Aether panel. This file is shared verbatim by the Aether add-ons.

Blue "Apply to Selected" presets only change the selected objects (settings and look).
Orange "Demo Scenes" build something new: their own objects, camera and lights.
The green Go button (Simulate / Bake / Track ...) is the one action each panel exists for."""

import ctypes
import sys
import types

import bpy

OBJECT_ICON = "COLLECTION_COLOR_05"
SCENE_ICON = "COLLECTION_COLOR_02"
GO_RGBA = (38, 150, 72, 255)

# Blender has no per-button colour. A pressed operator button draws with the theme's
# wcol_tool.inner_sel, which is read while the region draws, so the Go button swaps that
# colour to green for the sidebar draw it appears in and puts it back in the region's
# POST_PIXEL callback (with a timer as a fallback). The struct offset is verified against
# the RNA values before anything is written; if it doesn't match, Go buttons stay blue.
_OFF_INNER, _OFF_INNER_SEL = 8, 12


def _shared():
    mod = sys.modules.get("_aether_ui_shared")
    if mod is None:
        mod = types.ModuleType("_aether_ui_shared")
        mod.state = {"owners": {}, "handle": None, "handle_owner": None, "saved": None, "ok": None}
        sys.modules["_aether_ui_shared"] = mod
    return mod.state


def _wcol():
    return bpy.context.preferences.themes[0].user_interface.wcol_tool


def _layout_ok(st):
    if st["ok"] is None:
        try:
            w = _wcol()
            raw = (ctypes.c_ubyte * 28).from_address(w.as_pointer())

            def eq(off, col):
                return list(raw[off:off + 3]) == [round(c * 255) for c in col[:3]]

            st["ok"] = (eq(0, w.outline) and eq(_OFF_INNER, w.inner) and eq(_OFF_INNER_SEL, w.inner_sel)
                        and eq(20, w.text) and eq(24, w.text_sel))
        except Exception:
            st["ok"] = False
    return st["ok"]


def _restore(*_args):
    st = _shared()
    saved = st["saved"]
    if saved is not None:
        addr, data = saved
        (ctypes.c_ubyte * 4).from_address(addr)[:] = list(data)
        st["saved"] = None
    return None


def _green():
    """Make pressed buttons green for the rest of this region's draw. False when unavailable."""
    st = _shared()
    if st["saved"] is not None:
        return True
    if bpy.app.background or not _layout_ok(st):
        return False
    addr = _wcol().as_pointer() + _OFF_INNER_SEL
    raw = (ctypes.c_ubyte * 4).from_address(addr)
    st["saved"] = (addr, bytes(raw))
    raw[:] = GO_RGBA
    if not bpy.app.timers.is_registered(_restore):
        bpy.app.timers.register(_restore, first_interval=0.0)
    return True


def register():
    st = _shared()
    st["owners"][__name__] = _restore
    if st["handle"] is None and not bpy.app.background:
        st["handle"] = bpy.types.SpaceView3D.draw_handler_add(_restore, (), "UI", "POST_PIXEL")
        st["handle_owner"] = __name__


def unregister():
    st = _shared()
    _restore()
    st["owners"].pop(__name__, None)
    if st["handle_owner"] == __name__:
        bpy.types.SpaceView3D.draw_handler_remove(st["handle"], "UI")
        st["handle"] = st["handle_owner"] = None
        if st["owners"]:
            name, fn = next(iter(st["owners"].items()))
            st["handle"] = bpy.types.SpaceView3D.draw_handler_add(fn, (), "UI", "POST_PIXEL")
            st["handle_owner"] = name
    if bpy.app.timers.is_registered(_restore):
        bpy.app.timers.unregister(_restore)


# --------------------------------------------------------------------------- building blocks

def go(layout, op, text=None, icon="PLAY"):
    """The panel's main action as a big green button. Returns the operator properties."""
    kw = {} if text is None else {"text": text}
    return layout.operator(op, icon=icon, depress=_green(), **kw)


def go_row(layout, scale=1.7):
    row = layout.row(align=True)
    row.scale_y = scale
    return row


def sim_bar(layout, op, clear_op=None, data=None, quality="quality", frames=None, text="Simulate", icon="PLAY",
            stats=""):
    """Top-of-panel action card: quality, frame range, green Go button (+ clear), last result."""
    box = layout.box()
    col = box.column(align=True)
    if data is not None and quality:
        col.row(align=True).prop(data, quality, expand=True)
    if data is not None and frames:
        row = col.row(align=True)
        row.prop(data, frames[0], text="Start")
        row.prop(data, frames[1], text="End")
    box.separator(factor=0.3)
    row = go_row(box)
    props = go(row, op, text, icon)
    if clear_op:
        row.operator(clear_op, text="", icon="TRASH")
    stats_line(box, stats)
    return props


def stats_line(layout, stats):
    if not stats:
        return
    parts = [p for p in stats.split(" · ") if p]
    col = layout.column(align=True)
    col.scale_y = 0.85
    col.label(text=parts[0], icon="TIME")
    if len(parts) > 1:
        col.label(text="  ·  ".join(parts[1:]), icon="BLANK1")


def baking(layout, progress, stop_op, text="Baking"):
    box = layout.box()
    row = box.row()
    row.scale_y = 1.5
    row.progress(factor=progress, text=f"{text}  {int(progress * 100)}%")
    box.operator(stop_op, text="Stop (keeps the frames done)", icon="CANCEL")


def section(layout, key, title, icon="NONE", closed=False):
    """Collapsible section; returns its body layout or None when folded."""
    header, body = layout.panel(key, default_closed=closed)
    header.label(text=title, icon=icon)
    return body


def section_split(layout, key, title, icon="NONE", closed=False):
    """Like section(), with property-split (label | value) columns."""
    body = section(layout, key, title, icon, closed)
    if body is None:
        return None
    col = body.column()
    col.use_property_split = True
    col.use_property_decorate = False
    return col


def hint(layout, text, icon="INFO"):
    row = layout.row()
    row.alignment = "CENTER"
    row.enabled = False
    row.label(text=text, icon=icon)


# --------------------------------------------------------------------------- preset grids

def _grid(layout, columns):
    return layout.grid_flow(row_major=True, columns=columns, even_columns=True, even_rows=True, align=True)


def _names(objs):
    if not objs:
        return ""
    return objs[0].name if len(objs) == 1 else f"{objs[0].name} + {len(objs) - 1} more"


def object_presets(layout, op, items, targets, need="Select a mesh", title="Apply to Selected",
                   columns=2, default_closed=True):
    """items: (id, label) pairs; op takes a `pid` string. targets: the objects the presets will change."""
    header, body = layout.panel("aether_object_presets", default_closed=default_closed)
    header.label(text=f"{title}  ·  {len(items)} looks" if len(items) > 4 else title, icon=OBJECT_ICON)
    if body is None:
        return
    box = body.box()
    if targets:
        box.label(text=f"Turns {_names(targets)} into:", icon="RESTRICT_SELECT_OFF")
    else:
        box.label(text=need, icon="ERROR")
    grid = _grid(box, columns)
    grid.enabled = bool(targets)
    for pid, label in items:
        grid.operator(op, text=label, icon=OBJECT_ICON).pid = pid


def scene_grid(layout, op, items, note="Builds a full example: new objects, camera, lights", columns=2):
    box = layout.box()
    if note:
        box.label(text=note, icon="INFO")
    grid = _grid(box, columns)
    for pid, label in items:
        grid.operator(op, text=label, icon=SCENE_ICON).pid = pid


def scene_presets(layout, op, items, title="Demo Scenes",
                  note="Builds a full example: new objects, camera, lights", columns=2, default_closed=True):
    header, body = layout.panel("aether_scene_presets", default_closed=default_closed)
    header.label(text=title, icon=SCENE_ICON)
    if body is not None:
        scene_grid(body, op, items, note, columns)


def tail_panels(prefix, parent, poll=None, tools=None, scene_op=None, scene_items=None):
    """Folded "Tools" and "Demo Scenes" sub-panels that close a panel built from sub-panels.
    tools(layout, context) draws the Tools body; scene_items() returns (id, label) pairs."""
    base = {"bl_space_type": "VIEW_3D", "bl_region_type": "UI", "bl_category": "Aether",
            "bl_parent_id": parent, "bl_options": {"DEFAULT_CLOSED"}}
    if poll is not None:
        base["poll"] = classmethod(lambda cls, context: poll(context))
    out = []
    if tools is not None:
        out.append(type(f"{prefix}_PT_tail_tools", (bpy.types.Panel,), dict(
            base, bl_label="Tools",
            draw_header=lambda self, context: self.layout.label(icon="TOOL_SETTINGS"),
            draw=lambda self, context: tools(self.layout, context))))
    if scene_op is not None:
        out.append(type(f"{prefix}_PT_tail_scenes", (bpy.types.Panel,), dict(
            base, bl_label="Demo Scenes",
            draw_header=lambda self, context: self.layout.label(icon=SCENE_ICON),
            draw=lambda self, context: scene_grid(self.layout, scene_op, scene_items()))))
    return tuple(out)
