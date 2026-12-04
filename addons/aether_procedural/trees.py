"""Network tree (scene / geometry / dynamics contexts), geometry socket and the procedural node base class."""

import re

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty

from . import params as PR

TREE = "APR_NetworkTree"
CONTEXTS = [("SCENE", "Scene", "Scene level: geometry containers"),
            ("GEO", "Geometry", "Geometry network"),
            ("DYN", "Dynamics", "Dynamics network")]


def _tree_update(self, context):
    from . import cook
    cook.schedule(self)


class APR_NetworkTree(bpy.types.NodeTree):
    """Aether Procedural network (scene / geometry / dynamics)"""
    bl_idname = TREE
    bl_label = "Aether Procedural"
    bl_icon = "NODETREE"

    apr_context: EnumProperty(items=CONTEXTS, default="SCENE", description="Network context of this tree (scene, geometry or dynamics)")
    apr_path: StringProperty(default="/scene", description="Hierarchical network path (e.g. /scene/geo1)")

    def update(self):
        from . import cook
        cook.schedule(self)


class APR_GeoSocket(bpy.types.NodeSocket):
    bl_idname = "APR_GeoSocket"
    bl_label = "Geometry"

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return (0.78, 0.78, 0.78, 1.0)

    @classmethod
    def draw_color_simple(cls):
        return (0.78, 0.78, 0.78, 1.0)


class APR_DataSocket(bpy.types.NodeSocket):
    """Dynamics data wire (objects, solvers, forces)."""
    bl_idname = "APR_DataSocket"
    bl_label = "Data"

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return (0.35, 0.75, 0.95, 1.0)

    @classmethod
    def draw_color_simple(cls):
        return (0.35, 0.75, 0.95, 1.0)


def _exclusive(flag):
    def update(self, context):
        if getattr(self, flag) and "SCENE" not in self.CONTEXTS:
            for n in self.id_data.nodes:
                if n != self and getattr(n, flag, False):
                    setattr(n, flag, False)
        PR.touch(self, context)
    return update


def _bypass_update(self, context):
    if self.flag_bypass:
        if self.use_custom_color and not self.get("apr_bypass_saved"):
            self["apr_color"] = tuple(self.color)
        self["apr_bypass_saved"] = True
        self.use_custom_color = True
        self.color = (0.55, 0.5, 0.12)
    else:
        saved = self.get("apr_color")
        if saved is not None:
            self.use_custom_color = True
            self.color = tuple(saved)
        else:
            self.use_custom_color = False
        if "apr_bypass_saved" in self:
            del self["apr_bypass_saved"]
    PR.touch(self, context)


def ensure_vertical(tree):
    """Hide Blender's native left/right sockets so nodes display compactly with top/bottom ports."""
    if tree is None:
        return
    for n in tree.nodes:
        if not hasattr(n, "CONTEXTS"):
            continue
        for s in n.inputs:
            if s.enabled:
                s.enabled = False
        for s in n.outputs:
            if s.enabled:
                s.enabled = False


_COMP = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}


class APR_Node:
    """Mixin for every Aether Procedural node."""
    CONTEXTS = ("GEO",)
    CATEGORY = "Misc"
    INPUTS = ("Input 1",)
    MULTI = False
    OUTPUTS = ("Output",)
    PARAMS = ()
    TIME_DEP = False
    CHILD = None
    SOCKET = "APR_GeoSocket"
    DESCRIPTION = ""
    bl_width_default = 156

    flag_display: BoolProperty(name="Display", description="Display flag (blue): this node's output is shown",
                               update=_exclusive("flag_display"))
    flag_render: BoolProperty(name="Render", description="Render flag (purple): this node's output is rendered",
                              update=_exclusive("flag_render"))
    flag_bypass: BoolProperty(name="Bypass", description="Bypass flag (yellow): pass input 1 through unchanged",
                              update=_bypass_update)
    flag_template: BoolProperty(name="Template", description="Template flag (pink): draw as wireframe reference",
                                update=PR.touch)
    exprs: CollectionProperty(type=PR.APR_Expr)
    spares: CollectionProperty(type=PR.APR_Spare)
    ramps: CollectionProperty(type=PR.APR_Ramp)
    spare_index: IntProperty(description="Active spare parameter index in the UI list")
    child: PointerProperty(type=bpy.types.NodeTree, description="Child geometry or dynamics network owned by this container node")
    comment: StringProperty(name="Comment", description="Optional note displayed in the Parameters panel for documentation")

    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == TREE and ntree.apr_context in cls.CONTEXTS

    # ------------------------------------------------------------- lifecycle
    def init(self, context):
        for i, nm in enumerate(self.INPUTS):
            sock_type = self.SOCKET if not isinstance(nm, tuple) else nm[1]
            label = nm if not isinstance(nm, tuple) else nm[0]
            if self.MULTI and i == 0:
                s = self.inputs.new(sock_type, label, use_multi_input=True)
            else:
                s = self.inputs.new(sock_type, label)
            s.enabled = False
        for nm in self.OUTPUTS:
            sock_type = self.SOCKET if not isinstance(nm, tuple) else nm[1]
            label = nm if not isinstance(nm, tuple) else nm[0]
            s = self.outputs.new(sock_type, label)
            s.enabled = False
        self.name = unique_name(self.id_data, base_name(self.bl_label))
        if self.CHILD:
            self.child = new_child_tree(self.id_data, self.name, self.CHILD)
            self.setup_child()
        if not any(getattr(n, "flag_display", False) for n in self.id_data.nodes if n != self):
            self.flag_display = True
            self.flag_render = True
        self.on_init()

    def on_init(self):
        pass

    def setup_child(self):
        pass

    def copy(self, node):
        if node.child:
            self.child = node.child.copy()
            self.child.name = child_path(self.id_data, self.name)
        self.on_copy(node)

    def on_copy(self, node):
        pass

    def free(self):
        from . import cook
        cook.forget(self)
        self.on_free()

    def on_free(self):
        pass

    def draw_label(self):
        return self.name

    def draw_buttons(self, context, layout):
        from . import cook
        e = cook.entry(self)
        if e and e.error:
            layout.label(text=e.error[:40], icon="ERROR")
        self.draw_node(context, layout)

    def draw_node(self, context, layout):
        pass

    def draw_buttons_ext(self, context, layout):
        self.draw_params(layout, context)

    # ------------------------------------------------------------- params
    @classmethod
    def parm_names(cls):
        out = []
        for p in cls.PARAMS:
            if isinstance(p, tuple):
                out.extend(p[1])
            else:
                out.append(p)
        return out

    def expr_for(self, name):
        for e in self.exprs:
            if e.param == name and e.enabled and e.text.strip():
                return e
        return None

    def _fcurve(self, prop):
        from . import cook
        return cook.fcurve_for(self, prop)

    def _spare_value(self, name):
        for s in getattr(self, "spares", ()):
            if s.name == name:
                return True, s.value()
        base, c = name[:-1], name[-1:]
        if c in _COMP:
            for s in getattr(self, "spares", ()):
                if s.name == base:
                    v = s.value()
                    return True, (v[_COMP[c]] if isinstance(v, tuple) else v)
        return False, None

    def parm_value(self, name, ctx, depth=0):
        from . import expr as X
        if not hasattr(self, name) or name not in self.bl_rna.properties:
            ok, sv = self._spare_value(name)
            if ok:
                return sv
            base, c = name[:-1], name[-1:]
            if base in self.bl_rna.properties and c in _COMP:
                v = self.parm_value(base, ctx, depth)
                return v[_COMP[c]] if isinstance(v, tuple) else v
            alias = {"t": "translate", "r": "rotate", "s": "scale"}.get(base)
            if alias and alias in self.bl_rna.properties and c in _COMP:
                return self.parm_value(alias, ctx, depth)[_COMP[c]]
            raise X.ExprError(f"{self.name} has no parameter '{name}'")
        e = self.expr_for(name)
        if e is not None:
            v = X.evaluate(e.text, self, ctx, depth)
            cur = getattr(self, name)
            if hasattr(cur, "__len__") and not isinstance(cur, str):
                if isinstance(v, (int, float)):
                    v = (float(v),) * len(cur)
                return tuple(v)
            if isinstance(cur, bool):
                return bool(v)
            if isinstance(cur, int):
                return int(v)
            if isinstance(cur, float):
                return float(v)
            return v
        v = getattr(self, name)
        if self.id_data.animation_data is not None:
            fcs = self._fcurve(name)
            if fcs:
                if hasattr(v, "__len__") and not isinstance(v, str):
                    vals = list(v)
                    for fc in fcs:
                        if fc.array_index < len(vals):
                            vals[fc.array_index] = fc.evaluate(ctx.frame)
                    return tuple(vals)
                return type(v)(fcs[0].evaluate(ctx.frame)) if isinstance(v, (int, float)) else v
        if hasattr(v, "__len__") and not isinstance(v, str) and not isinstance(v, bpy.types.ID):
            return tuple(v)
        return v

    def eval_params(self, ctx):
        out = {}
        for n in self.parm_names():
            out[n] = self.parm_value(n, ctx)
        return out

    def is_time_dependent(self, p):
        from . import expr as X
        if self.TIME_DEP:
            return True
        return any(X.is_time_dependent(e.text) for e in self.exprs if e.enabled)

    def extra_key(self, ctx, p):
        return None

    def cook(self, ctx, ins, p):
        return ins.first()

    # ------------------------------------------------------------- UI
    # Automatic priority classification for flat PARAMS lists:
    # Important creative controls stay on TOP; Selection filters and Advanced/Output knobs move to the BOTTOM.
    _SELECTION_PARAMS = frozenset({
        "group", "group_type", "source_group", "target_group", "negate", "keep_points",
        "hit_group", "seam_group", "fill_group", "inside_group", "outside_group",
        "front_group", "back_group", "side_group", "outer_group", "inner_group", "rim_group",
        "mask_attr", "mask_layer", "use_mask",
    })
    _ADVANCED_PARAMS = frozenset({
        "seed", "order", "pivot", "shear", "clamp_overlap", "min_angle", "preserve_boundary",
        "pin_boundary", "keep_original", "keep_vdb", "delete_original", "compute_restlength",
        "write_orient", "write_curveu", "write_uv", "copy_number", "copy_attr", "transfer_attrs",
        "use_point_attrs", "dist_attr", "name_prefix", "name_attr", "by_name", "max_iterations",
        "max_frames", "max_points", "max_debris", "live_ram", "cache_dir", "initial",
        "half_width", "adaptivity", "remove_unused", "area_eps", "missing", "strict",
        "uv", "uv_smooth", "crease", "boundary", "weighting", "cusp", "output_pos",
        "flip_normals", "miter_limit", "angle_limit", "triangulate", "profile_factor",
        "smooth_falloff", "relax_iterations", "lacunarity", "roughness", "center_noise",
        "pack", "compute_normals", "compute_uv",
    })
    _KEEP_SELECTION_PRIMARY = frozenset({
        "APR_GEO_groupcreate", "APR_GEO_groupexpr", "APR_GEO_groupcombine", "APR_GEO_grouppromote",
        "APR_GEO_removegroup", "APR_GEO_delete", "APR_GEO_attribcreate", "APR_GEO_attribdelete",
        "APR_GEO_attribpromote", "APR_GEO_attribcopy", "APR_GEO_attribramp", "APR_GEO_attribscript",
        "APR_GEO_attribrandomize", "APR_GEO_attribnoise", "APR_GEO_attribadjust", "APR_GEO_attribblur",
        "APR_GEO_attribtransfer", "APR_GEO_color",
    })

    def _section_groups(self):
        """Organize self.PARAMS into clean priority-ordered [(title, [param_names...])] sections.

        Curated tuple sections are preserved in order; flat parameter lists automatically
        elevate primary creative controls to the top and tuck Selection & Advanced knobs below.
        """
        has_tuples = any(isinstance(p, tuple) for p in self.PARAMS)
        if has_tuples:
            groups = []
            flat = []
            for p in self.PARAMS:
                if isinstance(p, tuple):
                    if flat:
                        groups.append((self.bl_label if not groups else "Parameters", flat))
                        flat = []
                    groups.append((p[0], list(p[1])))
                else:
                    flat.append(p)
            if flat:
                groups.append((self.bl_label if not groups else "More", flat))
            return groups

        names = list(self.PARAMS)
        if not names:
            return []

        keep_sel = (self.CATEGORY == "Group" or self.bl_idname in self._KEEP_SELECTION_PRIMARY)
        if len(names) <= 4:
            # Small nodes stay in a single tidy top card, still ordering core knobs before group/seed
            def _rank(p):
                if not keep_sel and p in self._SELECTION_PARAMS:
                    return 1
                if p in self._ADVANCED_PARAMS:
                    return 2
                return 0
            ordered = sorted(names, key=_rank)
            return [(self.bl_label, ordered)]

        primary, selection, advanced = [], [], []
        for n in names:
            if not keep_sel and n in self._SELECTION_PARAMS:
                selection.append(n)
            elif n in self._ADVANCED_PARAMS:
                advanced.append(n)
            else:
                primary.append(n)
        if not primary:
            primary, selection, advanced = names, [], []
        groups = [(self.bl_label, primary)]
        if selection:
            groups.append(("Selection", selection))
        if advanced:
            groups.append(("Advanced", advanced))
        return groups

    def _draw_section_header(self, box, title, is_open, right_text=""):
        srow = box.row(align=True)
        left = srow.row(align=True)
        left.alignment = "LEFT"
        sec_op = left.operator(
            "aether_procedural.toggle_section",
            text=title,
            icon="DISCLOSURE_TRI_DOWN" if is_open else "DISCLOSURE_TRI_RIGHT",
            emboss=False,
        )
        sec_op.node, sec_op.tree, sec_op.section = self.name, self.id_data.name, title
        if right_text:
            right = srow.row(align=True)
            right.alignment = "RIGHT"
            right.enabled = False
            right.label(text=right_text)

    def draw_params(self, layout, context):
        from . import cook
        from .ui import ops as OP, panels as P

        col = layout.column(align=False)

        # ---- 1. Clean Top Identity Bar (Node Type, Editable Name, Quick Utilities) ----
        hdr_box = col.box()
        hdr = hdr_box.row(align=True)
        hdr.scale_y = 1.05
        title_row = hdr.row(align=True)
        title_row.label(text="", icon=getattr(self, "bl_icon", "NODE") or "NODE")
        title_row.prop(self, "name", text="")
        util_row = hdr.row(align=True)
        util_row.menu("APR_MT_presets", text="", icon="PRESET")
        hlp = util_row.operator("aether_procedural.node_help", text="", icon="QUESTION")
        hlp.node, hlp.tree = self.name, self.id_data.name
        all_open = OP.are_all_sections_open(self)
        tog = util_row.operator(
            "aether_procedural.toggle_all_sections",
            text="",
            icon="DISCLOSURE_TRI_DOWN" if all_open else "DISCLOSURE_TRI_RIGHT",
        )
        tog.node, tog.tree = self.name, self.id_data.name

        # ---- 2. Contextual Status Banners (only shown when attention is needed) ----
        e = cook.entry(self)
        if self.flag_bypass and self.CONTEXTS != ("SCENE",):
            byp = col.box()
            brow = byp.row(align=True)
            brow.label(text="Bypassed (passing Input 1 through)", icon="FORWARD")
            brow.prop(self, "flag_bypass", text="Resume", toggle=True)
        if e:
            if e.error:
                b = col.box()
                b.alert = True
                for line in e.error.splitlines()[:6]:
                    b.label(text=line, icon="ERROR")
            for w in e.warnings[:4]:
                wb = col.box()
                wb.label(text=w, icon="INFO")

        # ---- 3. Primary Container Action (Dive Inside for Geometry / Dynamics / Subnet / Solver) ----
        if self.CHILD:
            col.separator(factor=0.25)
            drow = col.row()
            drow.scale_y = 1.15
            drow.operator("aether_procedural.dive", text="Dive Inside (I)", icon="FILE_PARENT").node = self.name

        # ---- 4. Priority-Ordered Parameter Sections (Important on Top -> Secondary/Advanced Below) ----
        for title, names in self._section_groups():
            vis_names = [n for n in names if self.parm_visible(n)]
            if not vis_names:
                continue
            col.separator(factor=0.25)
            is_open = OP.is_section_open(self, title)
            box = col.box()
            self._draw_section_header(box, title, is_open)
            if is_open:
                body = box.column(align=False)
                body.use_property_split = True
                body.use_property_decorate = False
                for n in vis_names:
                    self.draw_parm(body, n)

        # ---- 5. Ramps & Node-Specific Options ----
        if len(self.ramps):
            col.separator(factor=0.25)
            r_open = OP.is_section_open(self, "Ramps")
            rbox = col.box()
            self._draw_section_header(rbox, "Ramps", r_open, right_text=f"{len(self.ramps)}")
            if r_open:
                rbox.separator(factor=0.1)
                P.draw_ramps(rbox, self)

        if type(self).draw_extra is not APR_Node.draw_extra:
            col.separator(factor=0.25)
            x_open = OP.is_section_open(self, "Options")
            xbox = col.box()
            self._draw_section_header(xbox, "Options", x_open)
            if x_open:
                xbox.separator(factor=0.1)
                xbody = xbox.column(align=False)
                self.draw_extra(xbody, context)

        # ---- 6. Non-Important Housekeeping Footer at the Very Bottom (Collapsed by Default) ----
        col.separator(factor=0.45)
        f_open = OP.is_section_open(self, "Node & Flags")
        fbox = col.box()
        status_bits = []
        if e and e.geo is not None and not e.error:
            status_bits.append(f"{e.geo.npoints} pts")
            if e.ms:
                status_bits.append(f"{e.ms:.1f} ms")
        elif self.flag_display:
            status_bits.append("Display")
        self._draw_section_header(fbox, "Node & Flags", f_open, right_text=" · ".join(status_bits))
        if f_open:
            fbox.separator(factor=0.1)
            flags = fbox.row(align=True)
            flags.prop(self, "flag_display", text="Display", toggle=True, icon="HIDE_OFF")
            if self.CONTEXTS != ("SCENE",):
                flags.prop(self, "flag_render", text="Render", toggle=True, icon="RESTRICT_RENDER_OFF")
                flags.prop(self, "flag_template", text="Template", toggle=True, icon="MOD_WIREFRAME")
                flags.prop(self, "flag_bypass", text="Bypass", toggle=True, icon="FORWARD")
            fbox.separator(factor=0.15)
            meta = fbox.column(align=False)
            meta.use_property_split = True
            meta.use_property_decorate = False
            meta.prop(self, "comment", text="Comment")
            info = fbox.row()
            info.enabled = False
            path_txt = f"{self.id_data.apr_path}/{self.name}"
            if e and e.geo is not None and not e.error:
                path_txt += f"  ({e.geo.npoints} pts, {e.geo.nprims} prims, {e.ms:.1f} ms)"
            info.label(text=path_txt, icon="INFO")

    def parm_visible(self, name):
        return True

    def draw_parm(self, layout, name):
        if not self.parm_visible(name):
            return
        from . import params as PR
        e = next((x for x in self.exprs if x.param == name), None)
        has_expr = bool(e is not None and e.enabled)
        prop = self.bl_rna.properties[name]
        is_vec = prop.type in ("FLOAT", "INT") and getattr(prop, "array_length", 0) > 1 and prop.subtype != "COLOR"
        is_group = prop.type == "STRING" and (name == "group" or name.startswith("group"))

        if is_vec and not has_expr:
            # Clean split-aligned stacked vector (enables drag-across-XYZ) + uniform 1-icon right gutter
            locked = PR.is_vec_locked(self, name)
            outer = layout.row(align=True)
            vcol = outer.column(align=True)
            vcol.prop(self, name)
            gutter = outer.column(align=True)
            lk = gutter.operator(
                "aether_procedural.vec_lock",
                text="",
                icon="LINKED" if locked else "UNLINKED",
                depress=locked,
                emboss=locked,
            )
            lk.node, lk.param, lk.tree = self.name, name, self.id_data.name
            mn = gutter.operator("aether_procedural.parm_menu", text="", icon="THREE_DOTS", emboss=False)
            mn.node, mn.param, mn.tree = self.name, name, self.id_data.name
            return

        row = layout.row(align=True)
        ctrl = row.row(align=True)
        if has_expr:
            ctrl.prop(e, "text", text=prop.name, icon="SCRIPTPLUGINS")
        elif _has_slider(prop):
            ctrl.prop(self, name, slider=True)
        else:
            ctrl.prop(self, name)

        # Uniform 1-icon trailing action gutter so EVERY parameter row aligns on the exact same right edge
        if is_group and not has_expr:
            pk = row.operator("aether_procedural.pick_group", text="", icon="EYEDROPPER", emboss=False)
            pk.node, pk.param, pk.tree = self.name, name, self.id_data.name
        else:
            mn = row.operator(
                "aether_procedural.parm_menu",
                text="",
                icon="SCRIPTPLUGINS" if has_expr else "THREE_DOTS",
                depress=has_expr,
                emboss=has_expr,
            )
            mn.node, mn.param, mn.tree = self.name, name, self.id_data.name

    def draw_extra(self, layout, context):
        pass


# --------------------------------------------------------------------- naming / children
def _has_slider(prop):
    if prop.type not in ("FLOAT", "INT") or getattr(prop, "array_length", 0) > 0 or prop.subtype == "COLOR":
        return False
    lo, hi = prop.soft_min, prop.soft_max
    return -1e6 < lo < hi < 1e6


def base_name(label):
    return re.sub(r"[^a-z0-9_]", "", label.lower().replace(" ", ""))


def unique_name(tree, base):
    names = {n.name for n in tree.nodes}
    i = 1
    while f"{base}{i}" in names:
        i += 1
    return f"{base}{i}"


def child_path(tree, name):
    return f"{tree.apr_path.rstrip('/')}/{name}"


def new_child_tree(parent, name, context):
    t = bpy.data.node_groups.new(child_path(parent, name), TREE)
    t.apr_context = context
    t.apr_path = child_path(parent, name)
    return t


class Inputs:
    """Cooked inputs of a node: per socket, a list of Geo (multi-input sockets can hold many)."""

    def __init__(self, lists):
        self.lists = lists

    def __getitem__(self, i):
        lst = self.lists[i] if i < len(self.lists) else []
        return lst[0] if lst else None

    def all(self, i=0):
        return self.lists[i] if i < len(self.lists) else []

    def first(self):
        from .geo import Geo
        g = self[0]
        return g if g is not None else Geo()

    def connected(self, i):
        return bool(self.all(i))


class APR_ObjSocket(bpy.types.NodeSocket):
    """scene parenting wire (Parent -> Child transform hierarchy)."""
    bl_idname = "APR_ObjSocket"
    bl_label = "Transform"

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return (0.48, 0.85, 0.56, 1.0)

    @classmethod
    def draw_color_simple(cls):
        return (0.48, 0.85, 0.56, 1.0)


CLASSES = (APR_NetworkTree, APR_GeoSocket, APR_DataSocket, APR_ObjSocket)
