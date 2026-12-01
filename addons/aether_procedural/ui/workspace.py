"""'Aether Procedural' workspace layout: Scene View | Parameters over Network, playbar below.
Auto-installed into the top workspace tab bar on startup and file load so it is always ready without an N-panel."""

import time

import bpy
from bpy.app.handlers import persistent

from ..trees import TREE
from .ops import obj_network

NAME = "Aether Procedural"
_MSGBUS_OWNER = object()
_SUPPRESS = {"until": 0.0}


def _win_region(a):
    return next((r for r in a.regions if r.type == "WINDOW"), None)


def rebuild(win):
    """Scene View left (~58%), Parameters top-right, Network bottom-right, playbar below; True on success."""
    scr = win.screen
    tree = obj_network()
    try:
        for a in [a for a in scr.areas if a.type in ("OUTLINER", "PROPERTIES", "NODE_EDITOR")]:
            with bpy.context.temp_override(window=win, screen=scr, area=a, region=_win_region(a)):
                bpy.ops.screen.area_close()
        view = max((a for a in scr.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height, default=None)
        if view is None:
            return False
        before = set(a.as_pointer() for a in scr.areas)
        with bpy.context.temp_override(window=win, screen=scr, area=view, region=_win_region(view)):
            bpy.ops.screen.area_split(direction="VERTICAL", factor=0.58)
        new = [a for a in scr.areas if a.as_pointer() not in before]
        if len(new) != 1:
            return False
        net = new[0]
        net.ui_type = TREE
        before = set(a.as_pointer() for a in scr.areas)
        with bpy.context.temp_override(window=win, screen=scr, area=net, region=_win_region(net)):
            bpy.ops.screen.area_split(direction="HORIZONTAL", factor=0.55)
        new = [a for a in scr.areas if a.as_pointer() not in before]
        if len(new) != 1:
            return False
        par = new[0]
        s = net.spaces.active
        s.node_tree = tree
        par.ui_type = "PROPERTIES"
        try:
            par.spaces.active.context = "TOOL"
        except Exception:
            pass
        return True
    except Exception as e:
        print("[Aether Procedural] workspace rebuild fell back to the Layout arrangement:", e)
        return False


def configure(ws, win=None):
    """Turn a Layout-style screen into the Aether Procedural pane arrangement."""
    tree = obj_network()
    if win is not None and win.workspace == ws and rebuild(win):
        _view_setup(win.screen)
        return
    for scr in ws.screens:
        areas = sorted(scr.areas, key=lambda a: (a.x, -a.y))
        right = [a for a in areas if a.type in ("OUTLINER", "PROPERTIES")]
        right.sort(key=lambda a: -a.y)
        if len(right) >= 2:
            top, bottom = right[0], right[1]
            top.ui_type = "PROPERTIES"
            try:
                top.spaces.active.context = "TOOL"
            except Exception:
                pass
            bottom.ui_type = TREE
            s = bottom.spaces.active
            s.node_tree = tree
            s.show_region_ui = False
        else:
            for a in scr.areas:
                if a.type == "PROPERTIES":
                    a.ui_type = TREE
                    a.spaces.active.node_tree = tree
                    break
        _view_setup(scr)


def polish(win):
    """After the new panes have drawn once: hide the network sidebar and frame the nodes."""
    try:
        for a in win.screen.areas:
            if a.type == "NODE_EDITOR" and a.spaces.active.tree_type == TREE:
                a.spaces.active.show_region_ui = False
                if a.spaces.active.node_tree is None:
                    a.spaces.active.node_tree = obj_network()
                reg = _win_region(a)
                with bpy.context.temp_override(window=win, screen=win.screen, area=a, region=reg):
                    bpy.ops.node.view_all()
            elif a.type == "PROPERTIES":
                a.tag_redraw()
    except Exception as e:
        print("[Aether Procedural] workspace polish skipped:", e)
    return None


def _view_setup(scr):
    for a in scr.areas:
        if a.type == "VIEW_3D":
            for s in a.spaces:
                if s.type == "VIEW_3D":
                    s.shading.type = "SOLID"
                    s.overlay.show_wireframes = False


def _finish_active(ws, win):
    """Apply the full 58%/42% split when Aether Procedural becomes the active workspace."""
    if win.workspace != ws:
        return
    if ws.get("apr_needs_split") or not ws.get("apr_configured"):
        ws["apr_needs_split"] = False
        ws["apr_configured"] = True
        configure(ws, win)
        bpy.app.timers.register(lambda: polish(win), first_interval=0.2)
    else:
        for a in win.screen.areas:
            if a.type == "NODE_EDITOR" and a.spaces.active.tree_type == TREE and a.spaces.active.node_tree is None:
                a.spaces.active.node_tree = obj_network()


def ensure_workspace(activate=False):
    """Make sure the 'Aether Procedural' workspace tab exists in the top bar without disturbing the active tab."""
    wm = getattr(bpy.context, "window_manager", None)
    if bpy.app.background or wm is None or not wm.windows:
        return None
    win = wm.windows[0]
    prev = win.workspace
    ws = bpy.data.workspaces.get(NAME)
    if ws is None:
        base = bpy.data.workspaces.get("Layout") or prev
        before = set(bpy.data.workspaces)
        try:
            with bpy.context.temp_override(window=win, workspace=base):
                bpy.ops.workspace.duplicate()
        except Exception as e:
            print("[Aether Procedural] could not auto-create workspace:", e)
            return None
        new = [w for w in bpy.data.workspaces if w not in before]
        if not new:
            return None
        ws = new[0]
        ws.name = NAME
        ws["apr_needs_split"] = True
        if not activate and prev is not None:
            _SUPPRESS["until"] = time.monotonic() + 0.25

            def _restore():
                if win.workspace == ws and prev.name in bpy.data.workspaces:
                    win.workspace = prev
                return None

            if win.workspace != prev:
                win.workspace = prev
            bpy.app.timers.register(_restore, first_interval=0.02)
    if activate:
        win.workspace = ws
        bpy.app.timers.register(lambda: (_finish_active(ws, win), None)[1], first_interval=0.05)
    elif win.workspace == ws and ws.get("apr_needs_split"):
        bpy.app.timers.register(lambda: (_finish_active(ws, win), None)[1], first_interval=0.05)
    return ws


def _on_workspace_switch():
    if time.monotonic() < _SUPPRESS["until"]:
        return
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        ws = win.workspace
        if ws is not None and ws.name == NAME:
            if ws.get("apr_needs_split") or not ws.get("apr_configured"):
                bpy.app.timers.register(lambda w=win, s=ws: (_finish_active(s, w), None)[1], first_interval=0.05)
            else:
                for a in win.screen.areas:
                    if a.type == "NODE_EDITOR" and a.spaces.active.tree_type == TREE \
                            and a.spaces.active.node_tree is None:
                        a.spaces.active.node_tree = obj_network()


def _subscribe():
    try:
        bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    except Exception:
        pass
    if bpy.app.background:
        return
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.Window, "workspace"),
        owner=_MSGBUS_OWNER,
        args=(),
        notify=_on_workspace_switch,
    )


def _startup_install(tries=0):
    if bpy.app.background:
        return None
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None or not wm.windows:
        if tries < 25:
            bpy.app.timers.register(lambda: _startup_install(tries + 1), first_interval=0.2)
        return None
    _subscribe()
    ensure_workspace(activate=False)
    return None


@persistent
def _on_load(*_):
    if not bpy.app.background:
        bpy.app.timers.register(lambda: _startup_install(0), first_interval=0.1)


class APR_OT_workspace(bpy.types.Operator):
    """Switch to the Aether Procedural workspace"""
    bl_idname = "aether_procedural.workspace"
    bl_label = "Aether Procedural Workspace"

    def execute(self, context):
        ws = ensure_workspace(activate=True)
        if ws is None:
            self.report({"ERROR"}, "Could not create the workspace")
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (APR_OT_workspace,)


_COLLAPSED_BUILTIN = {}
_BUILTIN_TOOL_PANELS = (
    ("VIEW3D_PT_active_tool_duplicate", 200, True),
    ("VIEW3D_PT_active_tool", 201, True),
    ("VIEW3D_PT_tools_object_options", 202, True),
    ("VIEW3D_PT_tools_object_options_transform", 202, False),
    ("WORKSPACE_PT_main", 203, True),
    ("WORKSPACE_PT_addons", 204, True),
    ("WORKSPACE_PT_custom_props", 205, True),
)


def _collapse_builtin_panels():
    """Push Blender's built-in Active Tool / Options / Workspace panels below Aether Parameters and default them closed."""
    for name, order, close in _BUILTIN_TOOL_PANELS:
        cls = getattr(bpy.types, name, None)
        if cls is None:
            continue
        orig_opts = set(getattr(cls, "bl_options", set()))
        orig_order = getattr(cls, "bl_order", 0)
        new_opts = (orig_opts | {"DEFAULT_CLOSED"}) if close else set(orig_opts)
        if close and "HIDE_HEADER" in new_opts:
            new_opts.discard("HIDE_HEADER")
        try:
            _COLLAPSED_BUILTIN[name] = (orig_opts, orig_order)
            bpy.utils.unregister_class(cls)
            cls.bl_options = new_opts
            cls.bl_order = order
            bpy.utils.register_class(cls)
        except Exception:
            _COLLAPSED_BUILTIN.pop(name, None)


def _restore_builtin_panels():
    for name, (orig_opts, orig_order) in list(_COLLAPSED_BUILTIN.items()):
        cls = getattr(bpy.types, name, None)
        if cls is not None:
            try:
                bpy.utils.unregister_class(cls)
                cls.bl_options = set(orig_opts)
                cls.bl_order = orig_order
                bpy.utils.register_class(cls)
            except Exception:
                pass
    _COLLAPSED_BUILTIN.clear()


def register():
    _collapse_builtin_panels()
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    if not bpy.app.background:
        bpy.app.timers.register(lambda: _startup_install(0), first_interval=0.15)


def unregister():
    _restore_builtin_panels()
    try:
        bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    except Exception:
        pass
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
