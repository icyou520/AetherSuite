"""Aether network-editor hotkeys (active only in Aether Procedural networks; elsewhere events pass through)."""

import bpy

_items = []

KEYS = (
    ("aether_procedural.tab_menu", "TAB", "PRESS", {}, {}),
    ("aether_procedural.dive", "I", "PRESS", {}, {}),
    ("aether_procedural.dive", "RET", "PRESS", {}, {}),
    ("aether_procedural.dive", "LEFTMOUSE", "DOUBLE_CLICK", {}, {}),
    ("aether_procedural.up", "U", "PRESS", {}, {}),
    ("aether_procedural.flag", "Q", "PRESS", {}, {"flag": "flag_bypass"}),
    ("aether_procedural.flag", "E", "PRESS", {}, {"flag": "flag_template"}),
    ("aether_procedural.flag", "R", "PRESS", {}, {"flag": "flag_display"}),
    ("aether_procedural.flag", "T", "PRESS", {}, {"flag": "flag_render"}),
    ("aether_procedural.layout", "L", "PRESS", {}, {}),
    ("aether_procedural.home", "H", "PRESS", {}, {}),
    ("aether_procedural.parameter_pane", "P", "PRESS", {}, {}),
    ("aether_procedural.node_info", "MIDDLEMOUSE", "PRESS", {}, {}),
    ("aether_procedural.flag_click", "LEFTMOUSE", "PRESS", {}, {}),
    ("aether_procedural.wire_drag", "LEFTMOUSE", "PRESS", {}, {}),
    ("aether_procedural.wire_drag", "LEFTMOUSE", "PRESS", {"alt": True}, {}),
    ("aether_procedural.duplicate_drag", "LEFTMOUSE", "CLICK_DRAG", {"alt": True}, {}),
    ("aether_procedural.wire_cut", "Y", "PRESS", {}, {}),
    ("aether_procedural.port_hover", "MOUSEMOVE", "ANY", {}, {}),
    ("aether_procedural.delete_reconnect", "BACK_SPACE", "PRESS", {}, {}),
    ("aether_procedural.delete_reconnect", "X", "PRESS", {"ctrl": True}, {}),
    ("aether_procedural.quick_merge", "M", "PRESS", {"shift": True}, {}),
    ("aether_procedural.quick_null", "N", "PRESS", {"shift": True}, {}),
    ("aether_procedural.swap_inputs", "R", "PRESS", {"shift": True}, {}),
    ("aether_procedural.network_box", "O", "PRESS", {"shift": True}, {}),
    ("aether_procedural.node_color", "C", "PRESS", {}, {}),
    ("aether_procedural.disconnect_node", "U", "PRESS", {"shift": True}, {}),
    ("aether_procedural.shake_move", "LEFTMOUSE", "CLICK_DRAG", {}, {}),
    ("aether_procedural.find_node", "F", "PRESS", {"ctrl": True}, {}),
    ("aether_procedural.node_help", "F1", "PRESS", {}, {}),
    ("aether_procedural.spreadsheet_popup", "S", "PRESS", {"ctrl": True, "shift": True}, {}),
    ("aether_procedural.sticky_note", "S", "PRESS", {"shift": True}, {}),
    ("aether_procedural.quickmark_save", "ONE", "PRESS", {"ctrl": True}, {"slot": 1}),
    ("aether_procedural.quickmark_save", "TWO", "PRESS", {"ctrl": True}, {"slot": 2}),
    ("aether_procedural.quickmark_save", "THREE", "PRESS", {"ctrl": True}, {"slot": 3}),
    ("aether_procedural.quickmark_save", "FOUR", "PRESS", {"ctrl": True}, {"slot": 4}),
    ("aether_procedural.quickmark_save", "FIVE", "PRESS", {"ctrl": True}, {"slot": 5}),
    ("aether_procedural.quickmark_jump", "ONE", "PRESS", {}, {"slot": 1}),
    ("aether_procedural.quickmark_jump", "TWO", "PRESS", {}, {"slot": 2}),
    ("aether_procedural.quickmark_jump", "THREE", "PRESS", {}, {"slot": 3}),
    ("aether_procedural.quickmark_jump", "FOUR", "PRESS", {}, {"slot": 4}),
    ("aether_procedural.quickmark_jump", "FIVE", "PRESS", {}, {"slot": 5}),
)


def register():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    km = kc.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    for idname, key, value, mods, props in KEYS:
        kmi = km.keymap_items.new(idname, key, value, **mods)
        for k, v in props.items():
            setattr(kmi.properties, k, v)
        _items.append((km, kmi))


def unregister():
    for km, kmi in _items:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _items.clear()
