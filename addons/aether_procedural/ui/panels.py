"""Parameter pane (Properties > Tool tab and network sidebar) and network pane headers (breadcrumbs, auto-cook)."""

import bpy

from .. import cook
from ..trees import TREE
from . import util


def active_network(context):
    """(space, tree) of the first Aether network editor on screen."""
    sp = util.apr_editor(context)
    if sp is not None:
        return sp, sp.edit_tree
    scr = context.screen
    if scr is None:
        return None, None
    for a in scr.areas:
        if a.type == "NODE_EDITOR":
            s = a.spaces.active
            if s.tree_type == TREE and s.edit_tree is not None:
                return s, s.edit_tree
    return None, None


def draw_parameters(layout, context):
    sp, tree = active_network(context)
    if tree is None:
        layout.operator("aether_procedural.workspace", icon="NODETREE")
        return
    n = tree.nodes.active
    if n is None or not hasattr(n, "draw_params"):
        layout.label(text=f"{tree.apr_path}: select a node", icon="INFO")
        return
    n.draw_params(layout, context)


class APR_PT_parameters(bpy.types.Panel):
    # The Properties editor's Tool tab shows the 3D View sidebar's "Tool" category
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Tool"
    bl_label = "Parameters"
    bl_order = 0
    bl_options = {"HIDE_HEADER"}

    @classmethod
    def poll(cls, context):
        return active_network(context)[1] is not None

    def draw(self, context):
        draw_parameters(self.layout, context)


class APR_PT_parameters_sidebar(bpy.types.Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Parameters"
    bl_label = "Parameters"

    @classmethod
    def poll(cls, context):
        return util.apr_editor(context) is not None

    def draw(self, context):
        draw_parameters(self.layout, context)


class APR_PT_spares(bpy.types.Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Parameters"
    bl_label = "Spare Parameters"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        sp = util.apr_editor(context)
        return sp is not None and sp.edit_tree.nodes.active is not None and hasattr(sp.edit_tree.nodes.active, "spares")

    def draw(self, context):
        draw_spares(self.layout, util.apr_editor(context).edit_tree.nodes.active)


def draw_spares(layout, n):
    layout.label(text="Read with ch(\"name\") in expressions and wrangles")
    for i, s in enumerate(n.spares):
        r = layout.row(align=True)
        r.prop(s, "name", text="")
        r.prop(s, "kind", text="")
        r.prop(s, {"FLOAT": "f", "INT": "i", "VECTOR": "v", "COLOR": "c", "STRING": "s"}[s.kind], text="")
        op = r.operator("aether_procedural.spare_remove", text="", icon="X")
        op.node, op.index = n.name, i
    layout.operator("aether_procedural.spare_add", icon="ADD").node = n.name
    op = layout.operator("aether_procedural.ramp_add", text="Add Ramp Parameter", icon="IPO_BEZIER")
    op.node, op.tree = n.name, n.id_data.name


class APR_OT_spare_add(bpy.types.Operator):
    """Add a spare parameter to this node"""
    bl_idname = "aether_procedural.spare_add"
    bl_label = "Add Spare Parameter"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()

    def execute(self, context):
        sp, tree = active_network(context)
        n = tree.nodes.get(self.node) if tree else None
        if n is None:
            return {"CANCELLED"}
        s = n.spares.add()
        names = {x.name for x in n.spares}
        i = 1
        while f"parm{i}" in names:
            i += 1
        s.name = f"parm{i}"
        return {"FINISHED"}


class APR_OT_spare_remove(bpy.types.Operator):
    """Remove this spare parameter"""
    bl_idname = "aether_procedural.spare_remove"
    bl_label = "Remove Spare Parameter"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        sp, tree = active_network(context)
        n = tree.nodes.get(self.node) if tree else None
        if n is None:
            return {"CANCELLED"}
        n.spares.remove(self.index)
        return {"FINISHED"}


def node_header(self, context):
    sp = context.space_data
    if sp.tree_type != TREE:
        return
    lay = self.layout
    t = sp.edit_tree
    if t is None:
        lay.operator("aether_procedural.open_network", icon="NODETREE")
        return
    # Clickable network breadcrumb bar: /obj > geometry1 > dopnetwork1
    row = lay.row(align=True)
    if len(sp.path) > 1:
        row.operator("aether_procedural.up", text="", icon="FILE_PARENT")
    for idx, item in enumerate(sp.path):
        nt = item.node_tree
        seg = nt.apr_path.rsplit("/", 1)[-1] if nt else "?"
        if idx == 0:
            seg = nt.apr_path if nt else "/obj"
        op = row.operator("aether_procedural.jump_path", text=seg, depress=(idx == len(sp.path) - 1))
        op.depth = idx + 1
    row = lay.row(align=True)
    row.operator("aether_procedural.pane_tab", text="Network", depress=True).ui_type = TREE
    row.operator("aether_procedural.pane_tab", text="Spreadsheet").ui_type = "SPREADSHEET"
    auto = cook.STATE["auto_cook"]
    row = lay.row(align=True)
    row.alert = (not auto) and cook.STATE["dirty"]
    row.operator("aether_procedural.toggle_autocook", text="Auto" if auto else "Manual",
                 icon="PLAY" if auto else "PAUSE", depress=auto)
    row.operator("aether_procedural.recook", text="", icon="FILE_REFRESH")
    lay.prop(context.scene, "apr_show_perf", text="", icon="TIME")
    lay.prop(context.scene, "apr_node_tooltips", text="", icon="QUESTION")
    lay.prop(context.scene, "apr_show_dep_lines", text="", icon="CON_TRACKTO")
    lay.operator("aether_procedural.spreadsheet_popup", text="", icon="SPREADSHEET")
    lay.menu("APR_MT_starter_rigs", text="Rigs", icon="PRESET")
    lay.operator("aether_procedural.layout", text="", icon="SNAP_GRID")


def spreadsheet_header(self, context):
    if not context.window.workspace.name.startswith("Aether Procedural"):
        return
    row = self.layout.row(align=True)
    row.operator("aether_procedural.pane_tab", text="Network").ui_type = TREE
    row.operator("aether_procedural.pane_tab", text="Spreadsheet", depress=True).ui_type = "SPREADSHEET"


class APR_PT_visualizer(bpy.types.Panel):
    """Viewport Visualizer popover: Attribute Heatmap, Vector Arrows, Group Highlight"""
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_label = "Aether Visualizer"

    def draw(self, context):
        sc = context.scene
        lay = self.layout
        lay.ui_units_x = 12
        lay.prop(sc, "apr_vis_mode", text="Mode")
        mode = getattr(sc, "apr_vis_mode", "OFF")
        if mode != "OFF":
            lay.prop(sc, "apr_vis_class", expand=True)
        if mode == "ATTR":
            lay.prop(sc, "apr_vis_attr")
            lay.prop(sc, "apr_vis_palette")
        elif mode == "VEC":
            lay.prop(sc, "apr_vis_attr", text="Vector")
            lay.prop(sc, "apr_vis_scale")
        elif mode == "GROUP":
            lay.prop(sc, "apr_vis_group")


def view3d_header(self, context):
    if not context.window.workspace.name.startswith("Aether Procedural"):
        return
    sc = context.scene
    row = self.layout.row(align=True)
    row.prop(sc, "apr_point_numbers", text="", icon="LINENUMBERS_ON")
    row.prop(sc, "apr_show_gizmos", text="", icon="GIZMO")
    if getattr(sc, "apr_show_gizmos", True):
        row.prop(sc, "apr_gizmo_mode", text="")
    vis_on = getattr(sc, "apr_vis_mode", "OFF") != "OFF"
    row.popover("APR_PT_visualizer", text="", icon="SHADING_RENDERED" if vis_on else "HIDE_OFF")
    row.operator("aether_procedural.recook", text="", icon="FILE_REFRESH")


class APR_OT_pane_tab(bpy.types.Operator):
    """Switch this pane between the network editor and the geometry spreadsheet"""
    bl_idname = "aether_procedural.pane_tab"
    bl_label = "Pane Tab"
    ui_type: bpy.props.StringProperty()

    def execute(self, context):
        a = context.area
        prev = a.spaces.active
        tree = prev.node_tree if a.type == "NODE_EDITOR" else None
        a.ui_type = self.ui_type
        if self.ui_type == TREE:
            from .ops import obj_network
            s = a.spaces.active
            if s.node_tree is None:
                s.node_tree = tree or obj_network()
        elif self.ui_type == "SPREADSHEET":
            s = a.spaces.active
            try:
                s.object_eval_state = "EVALUATED"
            except Exception:
                pass
        elif self.ui_type == "PROPERTIES":
            try:
                a.spaces.active.context = "TOOL"
            except Exception:
                pass
        return {"FINISHED"}


def draw_ramps(layout, n):
    for ri, r in enumerate(n.ramps):
        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text=r.name, icon="IPO_BEZIER")
        hdr.prop(r, "kind", text="")
        if n.bl_idname != "APR_SOP_attribramp":
            rm = hdr.operator("aether_procedural.ramp_remove", text="", icon="X", emboss=False)
            rm.node, rm.tree, rm.ramp_index = n.name, n.id_data.name, ri
        prow = box.row(align=True)
        for pid, lbl in (("LINEAR", "Lin"), ("EASE", "Ease"), ("BELL", "Bell"), ("INVERT", "Inv"), ("HEAT", "Heat")):
            op = prow.operator("aether_procedural.ramp_preset", text=lbl)
            op.node, op.tree, op.ramp_index, op.preset = n.name, n.id_data.name, ri, pid
        box.separator(factor=0.15)
        for si, st in enumerate(r.stops):
            row = box.row(align=True)
            row.prop(st, "pos", text="Pos")
            row.prop(st, "col" if r.kind == "COLOR" else "val", text="")
            row.prop(st, "interp", text="")
            if len(r.stops) > 1:
                ds = row.operator("aether_procedural.ramp_stop_remove", text="", icon="REMOVE", emboss=False)
                ds.node, ds.tree, ds.ramp_index, ds.stop_index = n.name, n.id_data.name, ri, si
        box.separator(factor=0.1)
        add = box.operator("aether_procedural.ramp_stop_add", text="Add Stop", icon="ADD")
        add.node, add.tree, add.ramp_index = n.name, n.id_data.name, ri


def _resolve_node(context, tree_name, node_name):
    t = bpy.data.node_groups.get(tree_name) if tree_name else active_network(context)[1]
    return (t, t.nodes.get(node_name)) if t and node_name else (t, t.nodes.active if t else None)


class APR_OT_ramp_add(bpy.types.Operator):
    """Add a chramp() ramp parameter to this node"""
    bl_idname = "aether_procedural.ramp_add"
    bl_label = "Add Ramp Parameter"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()

    def execute(self, context):
        from .. import params as PR
        t, n = _resolve_node(context, self.tree, self.node)
        if n is None:
            return {"CANCELLED"}
        names = {r.name for r in n.ramps}
        i = 1
        while f"ramp{i}" in names:
            i += 1
        PR.ensure_ramp(n, f"ramp{i}", "FLOAT")
        cook.schedule(t)
        return {"FINISHED"}


class APR_OT_ramp_remove(bpy.types.Operator):
    """Remove this ramp parameter"""
    bl_idname = "aether_procedural.ramp_remove"
    bl_label = "Remove Ramp"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    ramp_index: bpy.props.IntProperty()

    def execute(self, context):
        t, n = _resolve_node(context, self.tree, self.node)
        if n is None or self.ramp_index >= len(n.ramps):
            return {"CANCELLED"}
        n.ramps.remove(self.ramp_index)
        cook.schedule(t)
        return {"FINISHED"}


class APR_OT_ramp_stop_add(bpy.types.Operator):
    """Add a control point to this ramp"""
    bl_idname = "aether_procedural.ramp_stop_add"
    bl_label = "Add Ramp Stop"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    ramp_index: bpy.props.IntProperty()

    def execute(self, context):
        t, n = _resolve_node(context, self.tree, self.node)
        if n is None or self.ramp_index >= len(n.ramps):
            return {"CANCELLED"}
        r = n.ramps[self.ramp_index]
        s = r.stops.add()
        s.pos, s.val, s.col, s.interp = 0.5, 0.5, (0.5, 0.5, 0.5), "LINEAR"
        cook.schedule(t)
        return {"FINISHED"}


class APR_OT_ramp_stop_remove(bpy.types.Operator):
    """Remove a control point from this ramp"""
    bl_idname = "aether_procedural.ramp_stop_remove"
    bl_label = "Remove Ramp Stop"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    ramp_index: bpy.props.IntProperty()
    stop_index: bpy.props.IntProperty()

    def execute(self, context):
        t, n = _resolve_node(context, self.tree, self.node)
        if n is None or self.ramp_index >= len(n.ramps):
            return {"CANCELLED"}
        r = n.ramps[self.ramp_index]
        if self.stop_index < len(r.stops) and len(r.stops) > 1:
            r.stops.remove(self.stop_index)
        cook.schedule(t)
        return {"FINISHED"}


class APR_OT_ramp_preset(bpy.types.Operator):
    """Apply a quick curve/color preset to this ramp"""
    bl_idname = "aether_procedural.ramp_preset"
    bl_label = "Ramp Preset"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    ramp_index: bpy.props.IntProperty()
    preset: bpy.props.StringProperty()

    def execute(self, context):
        t, n = _resolve_node(context, self.tree, self.node)
        if n is None or self.ramp_index >= len(n.ramps):
            return {"CANCELLED"}
        r = n.ramps[self.ramp_index]
        if self.preset == "INVERT":
            for s in r.stops:
                s.pos = round(1.0 - s.pos, 5)
            cook.schedule(t)
            return {"FINISHED"}
        r.stops.clear()
        specs = {
            "LINEAR": [(0.0, 0.0, (0.0, 0.0, 0.0), "LINEAR"), (1.0, 1.0, (1.0, 1.0, 1.0), "LINEAR")],
            "EASE": [(0.0, 0.0, (0.0, 0.0, 0.0), "SMOOTH"), (1.0, 1.0, (1.0, 1.0, 1.0), "SMOOTH")],
            "BELL": [(0.0, 0.0, (0.0, 0.0, 0.0), "SMOOTH"), (0.5, 1.0, (1.0, 1.0, 1.0), "SMOOTH"),
                     (1.0, 0.0, (0.0, 0.0, 0.0), "SMOOTH")],
            "HEAT": [(0.0, 0.0, (0.05, 0.06, 0.25), "LINEAR"), (0.35, 0.35, (0.68, 0.14, 0.32), "LINEAR"),
                     (0.7, 0.7, (0.96, 0.56, 0.12), "LINEAR"), (1.0, 1.0, (0.99, 0.97, 0.72), "LINEAR")],
        }.get(self.preset, [])
        if self.preset == "HEAT":
            r.kind = "COLOR"
        for pos, val, col, interp in specs:
            s = r.stops.add()
            s.pos, s.val, s.col, s.interp = pos, val, col, interp
        cook.schedule(t)
        return {"FINISHED"}


# --------------------------------------------------------------------- Presets & Digital Assets
class APR_MT_presets(bpy.types.Menu):
    """Save or load parameter presets for this node type"""
    bl_idname = "APR_MT_presets"
    bl_label = "Node Presets"

    def draw(self, context):
        from .. import assets
        _, tree = active_network(context)
        n = tree.nodes.active if tree else None
        if n is None:
            return
        lay = self.layout
        op = lay.operator("aether_procedural.preset_save", text="Save Preset...", icon="ADD")
        op.node, op.tree = n.name, tree.name
        presets = assets.list_presets(n.bl_idname)
        if presets:
            lay.separator()
            for pname, path in presets:
                ld = lay.operator("aether_procedural.preset_load", text=pname, icon="PRESET")
                ld.node, ld.tree, ld.filepath = n.name, tree.name, path


class APR_OT_preset_save(bpy.types.Operator):
    """Save the active node's parameters as a reusable preset"""
    bl_idname = "aether_procedural.preset_save"
    bl_label = "Save Node Preset"
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    preset_name: bpy.props.StringProperty(name="Preset Name", default="Default", description="Name for the saved parameter preset file")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from .. import assets
        _, n = _resolve_node(context, self.tree, self.node)
        if n is None:
            return {"CANCELLED"}
        path = assets.save_preset(n, self.preset_name)
        self.report({"INFO"}, f"Saved preset '{self.preset_name}' ({path})")
        return {"FINISHED"}


class APR_OT_preset_load(bpy.types.Operator):
    """Load a saved parameter preset onto this node"""
    bl_idname = "aether_procedural.preset_load"
    bl_label = "Load Node Preset"
    bl_options = {"UNDO", "INTERNAL"}
    node: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    filepath: bpy.props.StringProperty()

    def execute(self, context):
        from .. import assets
        _, n = _resolve_node(context, self.tree, self.node)
        if n is None:
            return {"CANCELLED"}
        assets.load_preset(n, self.filepath)
        return {"FINISHED"}


def _promote_items(self, context):
    t = bpy.data.node_groups.get(self.tree) if self.tree else active_network(context)[1]
    sub = t.nodes.get(self.subnet) if t else None
    if sub is None or sub.child is None:
        return [("NONE", "No Child Nodes", "")]
    items = []
    for cn in sub.child.nodes:
        if not hasattr(cn, "parm_names"):
            continue
        for pn in cn.parm_names():
            prop = cn.bl_rna.properties.get(pn)
            if prop and prop.type in ("FLOAT", "INT", "STRING") and not prop.is_readonly:
                items.append((f"{cn.name}:{pn}", f"{cn.name} -> {prop.name}", ""))
    return items or [("NONE", "No Promotable Parameters", "")]


class APR_OT_asset_promote(bpy.types.Operator):
    """Promote a child node parameter to this Subnetwork's top-level Digital Asset interface"""
    bl_idname = "aether_procedural.asset_promote"
    bl_label = "Promote Child Parameter"
    bl_options = {"UNDO"}
    subnet: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    target: bpy.props.EnumProperty(name="Parameter", items=_promote_items, description="Child node parameter to expose on this Subnetwork's top-level Digital Asset interface")
    spare_name: bpy.props.StringProperty(name="Interface Name", default="", description="Optional custom label for the promoted parameter (blank uses the parameter's name)")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from .. import assets
        _, sub = _resolve_node(context, self.tree, self.subnet)
        if sub is None or sub.child is None or ":" not in self.target:
            return {"CANCELLED"}
        cname, pname = self.target.split(":", 1)
        cn = sub.child.nodes.get(cname)
        if cn is None:
            return {"CANCELLED"}
        sp = assets.promote_param(sub, cn, pname, self.spare_name or None)
        self.report({"INFO"}, f'Promoted {cname}.{pname} as "{sp.name}"')
        return {"FINISHED"}


class APR_OT_asset_save(bpy.types.Operator):
    """Save this Subnetwork as a reusable Aether Digital Asset (appears in Tab > Digital Assets)"""
    bl_idname = "aether_procedural.asset_save"
    bl_label = "Save Digital Asset (ADA)"
    subnet: bpy.props.StringProperty()
    tree: bpy.props.StringProperty()
    asset_name: bpy.props.StringProperty(name="Asset Name", default="", description="Name of the saved Digital Asset (appears under Tab > Digital Assets)")

    def invoke(self, context, event):
        _, sub = _resolve_node(context, self.tree, self.subnet)
        if sub is not None and not self.asset_name:
            self.asset_name = sub.asset_name or sub.name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from .. import assets
        _, sub = _resolve_node(context, self.tree, self.subnet)
        if sub is None or sub.child is None:
            return {"CANCELLED"}
        path = assets.save_asset(sub, self.asset_name or sub.asset_name or sub.name)
        self.report({"INFO"}, f"Saved Digital Asset to {path}")
        return {"FINISHED"}


class APR_OT_add_asset(bpy.types.Operator):
    """Instantiate a saved Aether Digital Asset in the active SOP network"""
    bl_idname = "aether_procedural.add_asset"
    bl_label = "Add Digital Asset"
    bl_options = {"UNDO"}
    filepath: bpy.props.StringProperty(description="File path of the saved .json Digital Asset to instantiate")

    @classmethod
    def description(cls, context, properties):
        import os
        nm = os.path.splitext(os.path.basename(properties.filepath or ""))[0] or "Digital Asset"
        return f"Instantiate saved Digital Asset '{nm}' as a Subnetwork node in the active SOP network"

    def execute(self, context):
        from .. import assets
        sp, tree = active_network(context)
        if tree is None:
            return {"CANCELLED"}
        loc = tuple(sp.cursor_location) if sp else (0.0, 0.0)
        n = assets.load_asset(tree, self.filepath, location=loc)
        for o in tree.nodes:
            o.select = False
        n.select = True
        tree.nodes.active = n
        return {"FINISHED"}


CLASSES = (APR_PT_parameters, APR_PT_parameters_sidebar, APR_PT_spares, APR_PT_visualizer,
           APR_OT_spare_add, APR_OT_spare_remove,
           APR_OT_ramp_add, APR_OT_ramp_remove, APR_OT_ramp_stop_add, APR_OT_ramp_stop_remove, APR_OT_ramp_preset,
           APR_MT_presets, APR_OT_preset_save, APR_OT_preset_load, APR_OT_asset_promote, APR_OT_asset_save, APR_OT_add_asset,
           APR_OT_pane_tab)


def register():
    bpy.types.NODE_HT_header.append(node_header)
    bpy.types.SPREADSHEET_HT_header.append(spreadsheet_header)
    bpy.types.VIEW3D_HT_header.append(view3d_header)


def unregister():
    for h, f in ((bpy.types.NODE_HT_header, node_header), (bpy.types.SPREADSHEET_HT_header, spreadsheet_header),
                 (bpy.types.VIEW3D_HT_header, view3d_header)):
        try:
            h.remove(f)
        except Exception:
            pass
