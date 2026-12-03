"""Network operators: create the /scene network, dive in / go up, expressions, recook."""

import bpy
from bpy.props import StringProperty

from .. import cook
from ..trees import TREE


def obj_network(create=True):
    t = bpy.data.node_groups.get("/scene")
    if t is None and create:
        t = bpy.data.node_groups.new("/scene", TREE)
        t.apr_context = "SCENE"
        t.apr_path = "/scene"
    if t is not None and not t.use_fake_user:
        t.use_fake_user = True
    return t


def apr_space(context):
    s = context.space_data
    return s if s and s.type == "NODE_EDITOR" and s.tree_type == TREE else None


def edit_tree(context):
    s = apr_space(context)
    return s.edit_tree if s else None


def find_node(context, name):
    t = edit_tree(context)
    if t is None:
        return None
    return t.nodes.get(name) if name else t.nodes.active


class APR_OT_dive(bpy.types.Operator):
    """Dive inside the node's network (I)"""
    bl_idname = "aether_procedural.dive"
    bl_label = "Dive Inside"
    node: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return apr_space(context) is not None

    def invoke(self, context, event):
        if event.type == "LEFTMOUSE" and not self.node:
            from .util import node_at
            n, _ = node_at(context, event)
            if n is None or getattr(n, "child", None) is None:
                return {"PASS_THROUGH"}
            self.node = n.name
        return self.execute(context)

    def execute(self, context):
        n = find_node(context, self.node)
        if n is None or getattr(n, "child", None) is None:
            return {"PASS_THROUGH"}
        s = apr_space(context)
        s.path.append(n.child, node=n)
        return {"FINISHED"}


class APR_OT_up(bpy.types.Operator):
    """Go up one network level (U)"""
    bl_idname = "aether_procedural.up"
    bl_label = "Up a Level"

    @classmethod
    def poll(cls, context):
        s = apr_space(context)
        return s is not None and len(s.path) > 1

    def execute(self, context):
        apr_space(context).path.pop()
        return {"FINISHED"}


class APR_OT_expr_toggle(bpy.types.Operator):
    """Toggle expression mode for this parameter ($F, ch(), sin() in degrees ...)"""
    bl_idname = "aether_procedural.expr_toggle"
    bl_label = "Toggle Expression"
    bl_options = {"UNDO", "INTERNAL"}
    node: StringProperty()
    param: StringProperty()
    tree: StringProperty()

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None:
            return {"CANCELLED"}
        for e in n.exprs:
            if e.param == self.param:
                e.enabled = not e.enabled
                cook.schedule(t)
                return {"FINISHED"}
        e = n.exprs.add()
        e.param = self.param
        v = getattr(n, self.param)
        e.text = repr(round(v, 6)) if isinstance(v, float) else (repr(tuple(round(x, 6) for x in v)) if hasattr(v, "__len__") else repr(v))
        cook.schedule(t)
        return {"FINISHED"}


class APR_OT_recook(bpy.types.Operator):
    """Force a full recook of every procedural network"""
    bl_idname = "aether_procedural.recook"
    bl_label = "Force Recook"

    def execute(self, context):
        cook.CACHE.clear()
        cook.WRITTEN.clear()
        cook.cook_all(context.scene)
        return {"FINISHED"}


class APR_OT_open_network(bpy.types.Operator):
    """Show the /scene network in this node editor"""
    bl_idname = "aether_procedural.open_network"
    bl_label = "Open Scene Network"

    def execute(self, context):
        t = obj_network()
        s = context.space_data
        if s and s.type == "NODE_EDITOR":
            s.tree_type = TREE
            s.node_tree = t
        return {"FINISHED"}


PARM_CLIP = {"tree": "", "node": "", "param": ""}


def _rel_parm_path(dst_node, src_tree_name, src_node_name, src_param):
    """Compute a relative ch() path from dst_node to (src_tree_name, src_node_name, src_param)."""
    dst_tree = dst_node.id_data
    src_tree = bpy.data.node_groups.get(src_tree_name)
    if src_tree is None:
        return f"../{src_node_name}/{src_param}"
    if src_tree == dst_tree:
        if src_node_name == dst_node.name:
            return src_param
        return f"../{src_node_name}/{src_param}"
    # Check if src_node is an ancestor container (e.g. parent subnet)
    p = cook.parent_node(dst_tree)
    up = ".."
    for _ in range(8):
        if p is None:
            break
        if p.id_data == src_tree and p.name == src_node_name:
            return f"{up}/{src_param}"
        if p.id_data == src_tree:
            return f"{up}/../{src_node_name}/{src_param}"
        up += "/.."
        p = cook.parent_node(p.id_data)
    base = src_tree.apr_path.rstrip("/")
    return f"{base}/{src_node_name}/{src_param}"


class APR_OT_copy_parm(bpy.types.Operator):
    """Copy parameter reference (Copy Parameter)"""
    bl_idname = "aether_procedural.copy_parm"
    bl_label = "Copy Parameter"
    bl_options = {"INTERNAL"}
    node: StringProperty()
    param: StringProperty()
    tree: StringProperty()

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        if t is None or self.node not in t.nodes:
            return {"CANCELLED"}
        PARM_CLIP["tree"] = t.name
        PARM_CLIP["node"] = self.node
        PARM_CLIP["param"] = self.param
        try:
            context.window_manager.clipboard = f"{t.apr_path.rstrip('/')}/{self.node}/{self.param}"
        except Exception:
            pass
        self.report({"INFO"}, f"Copied {self.node}/{self.param}")
        return {"FINISHED"}


class APR_OT_paste_ref(bpy.types.Operator):
    """Paste relative channel reference ch("../node/parm") (Paste Relative References)"""
    bl_idname = "aether_procedural.paste_ref"
    bl_label = "Paste Relative Reference"
    bl_options = {"UNDO", "INTERNAL"}
    node: StringProperty()
    param: StringProperty()
    tree: StringProperty()

    def execute(self, context):
        if not PARM_CLIP.get("param"):
            return {"CANCELLED"}
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None:
            return {"CANCELLED"}
        rel = _rel_parm_path(n, PARM_CLIP["tree"], PARM_CLIP["node"], PARM_CLIP["param"])
        e = next((x for x in n.exprs if x.param == self.param), None)
        if e is None:
            e = n.exprs.add()
            e.param = self.param
        e.text = f'ch("{rel}")'
        e.enabled = True
        cook.schedule(t)
        self.report({"INFO"}, f'Linked {self.param} -> ch("{rel}")')
        return {"FINISHED"}


def compact_indices(indices):
    """Turn sorted/unsorted int indices into a compact group pattern string, e.g. '0-3 7 9-11'."""
    nums = sorted(set(int(i) for i in indices))
    if not nums:
        return ""
    ranges = []
    start = prev = nums[0]
    for x in nums[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = x
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return " ".join(ranges)


class APR_OT_pick_group(bpy.types.Operator):
    """Fill this group parameter from the 3D viewport's currently selected vertices or faces"""
    bl_idname = "aether_procedural.pick_group"
    bl_label = "Selection to Group"
    bl_options = {"UNDO", "INTERNAL"}
    node: StringProperty()
    param: StringProperty(default="group")
    tree: StringProperty()

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None or self.param not in n.bl_rna.properties:
            return {"CANCELLED"}
        ob = context.active_object
        if ob is None or ob.type != "MESH":
            # Fall back to enclosing scene node's output mesh
            p = cook.parent_node(t)
            while p is not None and p.bl_idname != "APR_SCN_geo":
                p = cook.parent_node(p.id_data)
            ob = getattr(p, "out_object", None) if p is not None else None
        if ob is None or ob.type != "MESH":
            self.report({"WARNING"}, "Select a mesh in the 3D Viewport first")
            return {"CANCELLED"}
        elem = getattr(n, "elem", getattr(n, "run_over", "point"))
        if self.param.startswith("group") and n.bl_idname in ("APR_GEO_extrude", "APR_GEO_bevel",
                                                              "APR_GEO_material", "APR_GEO_subdivide"):
            elem = "prim"
        if ob.mode == "EDIT":
            import bmesh
            bm = bmesh.from_edit_mesh(ob.data)
            idx = [f.index for f in bm.faces if f.select] if elem == "prim" else [v.index for v in bm.verts if v.select]
        else:
            idx = ([p.index for p in ob.data.polygons if p.select] if elem == "prim"
                   else [v.index for v in ob.data.vertices if v.select])
        pat = compact_indices(idx)
        setattr(n, self.param, pat)
        cook.schedule(t)
        self.report({"INFO"}, f"Group '{self.param}' = '{pat}' ({len(idx)} {elem}s)")
        return {"FINISHED"}


OPEN_SECTIONS = {}


def _sec_key(node, section):
    try:
        return (node.id_data.as_pointer(), node.name, section)
    except Exception:
        return (0, getattr(node, "name", ""), section)


def _primary_section(node):
    if hasattr(node, "_section_groups"):
        groups = node._section_groups()
        if groups:
            return groups[0][0]
    return None


def _default_open(node, section):
    """Primary (most important) section starts open; secondary, Selection, Advanced, Options, and Node & Flags start collapsed."""
    return section is not None and section == _primary_section(node)


def is_section_open(node, section):
    """Return whether a parameter section is expanded (primary section open by default; secondary/advanced collapsed)."""
    k = _sec_key(node, section)
    if k in OPEN_SECTIONS:
        return bool(OPEN_SECTIONS[k])
    return _default_open(node, section)


def _all_section_names(node):
    names = [title for title, _ in node._section_groups()] if hasattr(node, "_section_groups") else []
    if len(getattr(node, "ramps", ())):
        names.append("Ramps")
    from ..trees import APR_Node
    if type(node).draw_extra is not APR_Node.draw_extra:
        names.append("Options")
    names.append("Node & Flags")
    return names


def are_all_sections_open(node):
    names = _all_section_names(node)
    return bool(names) and all(is_section_open(node, s) for s in names)


class APR_OT_toggle_section(bpy.types.Operator):
    """Expand or collapse this parameter section"""
    bl_idname = "aether_procedural.toggle_section"
    bl_label = "Toggle Section"
    bl_options = {"INTERNAL"}
    node: StringProperty(description="Node owning this parameter section")
    tree: StringProperty(description="Network tree containing the node")
    section: StringProperty(description="Parameter section title to expand or collapse")

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None:
            return {"CANCELLED"}
        k = _sec_key(n, self.section)
        OPEN_SECTIONS[k] = not is_section_open(n, self.section)
        return {"FINISHED"}


class APR_OT_toggle_all_sections(bpy.types.Operator):
    """Expand or collapse all parameter sections on this node at once"""
    bl_idname = "aether_procedural.toggle_all_sections"
    bl_label = "Expand / Collapse All Sections"
    bl_options = {"INTERNAL"}
    node: StringProperty(description="Target node name")
    tree: StringProperty(description="Network tree containing the node")

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None:
            return {"CANCELLED"}
        target = not are_all_sections_open(n)
        for sec in _all_section_names(n):
            OPEN_SECTIONS[_sec_key(n, sec)] = target
        return {"FINISHED"}


class APR_OT_vec_lock(bpy.types.Operator):
    """Lock all vector axes (X, Y, Z) together so changing any one axis updates all axes at once"""
    bl_idname = "aether_procedural.vec_lock"
    bl_label = "Lock Axes Together"
    bl_options = {"INTERNAL"}
    node: StringProperty(description="Node owning the vector parameter")
    param: StringProperty(description="Vector parameter identifier to lock/unlock")
    tree: StringProperty(description="Network tree containing the node")

    def execute(self, context):
        from .. import params as PR
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None or not hasattr(n, self.param):
            return {"CANCELLED"}
        now = not PR.is_vec_locked(n, self.param)
        PR.set_vec_locked(n, self.param, now)
        return {"FINISHED"}


class APR_OT_reset_parm(bpy.types.Operator):
    """Reset this parameter back to its default value and disable any expression on it"""
    bl_idname = "aether_procedural.reset_parm"
    bl_label = "Reset Parameter to Default"
    bl_options = {"UNDO", "INTERNAL"}
    node: StringProperty(description="Node owning the parameter")
    param: StringProperty(description="Parameter identifier to reset")
    tree: StringProperty(description="Network tree containing the node")

    def execute(self, context):
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None or self.param not in n.bl_rna.properties:
            return {"CANCELLED"}
        for e in n.exprs:
            if e.param == self.param:
                e.enabled = False
        prop = n.bl_rna.properties[self.param]
        try:
            if prop.type == "POINTER":
                setattr(n, self.param, None)
            elif getattr(prop, "array_length", 0) > 0:
                setattr(n, self.param, tuple(prop.default_array))
            else:
                setattr(n, self.param, prop.default)
        except Exception:
            pass
        cook.schedule(t)
        return {"FINISHED"}


class APR_OT_parm_menu(bpy.types.Operator):
    """Parameter actions: Expression, Copy/Paste Reference, Axis Lock, and Reset to Default"""
    bl_idname = "aether_procedural.parm_menu"
    bl_label = "Parameter Actions"
    bl_options = {"INTERNAL"}
    node: StringProperty(description="Node owning the parameter")
    param: StringProperty(description="Parameter identifier")
    tree: StringProperty(description="Network tree containing the node")

    def execute(self, context):
        from .. import params as PR
        t = bpy.data.node_groups.get(self.tree) if self.tree else edit_tree(context)
        n = t.nodes.get(self.node) if t else None
        if n is None or self.param not in n.bl_rna.properties:
            return {"CANCELLED"}
        prop = n.bl_rna.properties[self.param]
        animatable = prop.type in ("FLOAT", "INT", "BOOLEAN") and getattr(prop, "is_animatable", True)
        is_vec = prop.type in ("FLOAT", "INT") and getattr(prop, "array_length", 0) > 1 and prop.subtype != "COLOR"
        is_group = prop.type == "STRING" and (self.param == "group" or self.param.startswith("group"))
        expr = next((x for x in n.exprs if x.param == self.param and x.enabled), None)
        tname, nname, pname = t.name, n.name, self.param

        def draw_menu(self_menu, _ctx):
            lay = self_menu.layout
            if animatable:
                op = lay.operator(
                    "aether_procedural.expr_toggle",
                    text="Switch Back to Value" if expr else "Edit Expression (f(x))",
                    icon="SCRIPTPLUGINS" if expr else "DRIVER_TRANSFORM",
                )
                op.node, op.param, op.tree = nname, pname, tname
                cp = lay.operator("aether_procedural.copy_parm", text="Copy Parameter", icon="COPYDOWN")
                cp.node, cp.param, cp.tree = nname, pname, tname
                if PARM_CLIP.get("param"):
                    ps = lay.operator(
                        "aether_procedural.paste_ref",
                        text=f"Paste Reference ({PARM_CLIP['node']}/{PARM_CLIP['param']})",
                        icon="PASTEDOWN",
                    )
                    ps.node, ps.param, ps.tree = nname, pname, tname
                lay.separator()
            if is_vec:
                locked = PR.is_vec_locked(n, pname)
                lk = lay.operator(
                    "aether_procedural.vec_lock",
                    text="Unlock Axes" if locked else "Lock Axes Together",
                    icon="UNLINKED" if locked else "LINKED",
                )
                lk.node, lk.param, lk.tree = nname, pname, tname
                lay.separator()
            if is_group:
                pk = lay.operator("aether_procedural.pick_group", text="Pick from 3D Selection", icon="EYEDROPPER")
                pk.node, pk.param, pk.tree = nname, pname, tname
                lay.separator()
            rs = lay.operator("aether_procedural.reset_parm", text="Reset to Default", icon="LOOP_BACK")
            rs.node, rs.param, rs.tree = nname, pname, tname

        context.window_manager.popup_menu(draw_menu, title=prop.name, icon="PREFERENCES")
        return {"FINISHED"}


CLASSES = (APR_OT_dive, APR_OT_up, APR_OT_expr_toggle, APR_OT_copy_parm, APR_OT_paste_ref,
           APR_OT_pick_group, APR_OT_toggle_section, APR_OT_toggle_all_sections, APR_OT_vec_lock,
           APR_OT_reset_parm, APR_OT_parm_menu, APR_OT_recook, APR_OT_open_network)
