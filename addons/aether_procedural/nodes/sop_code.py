"""Attribute Wrangle (Aether Script snippets compiled to numpy, or plain Python) and its helper operators."""

import hashlib

import bpy
import numpy as np

from .. import cook as C
from .. import params as PR
from ..geo import Geo, parse_group
from ..trees import APR_Node

RUN_OVER = [("point", "Points", ""), ("prim", "Primitives", ""), ("vertex", "Vertices", ""),
            ("detail", "Detail (only once)", "")]

EXAMPLES = {
    "AX": "@P.z += sin(@P.x * 4 + @Time * 3) * chf(\"amp\");",
    "PYTHON": "# geo: Geo (P, point, prim, vertex, detail dicts of numpy arrays)\n"
              "geo.P[:, 2] += np.sin(geo.P[:, 0] * 4 + time * 3) * ch('amp')\n",
}


def code_of(node):
    if node.text is not None:
        return node.text.as_string()
    return node.snippet


class APR_SOP_attribwrangle(APR_Node, bpy.types.Node):
    """Run an Aether Script snippet over every point / prim / vertex (vectorized), or Python on the whole geometry"""
    bl_idname = "APR_SOP_attribwrangle"
    bl_label = "Attribute Wrangle"
    bl_icon = "SCRIPT"
    CATEGORY = "Code"
    INPUTS = ("Input 1", "Input 2", "Input 3", "Input 4")
    PARAMS = (
        ("Wrangle", ["run_over", "snippet"]),
        ("Source & Filter", ["group", "language", "text"]),
    )
    run_over: PR.E("Run Over", RUN_OVER, desc="Element domain iterated over by Aether Script: Points, Primitives, Vertices, or once for Detail")
    group: PR.S("Group", desc="Optional point or primitive group restricting which elements the wrangle modifies")
    language: PR.E("Language", [("AX", "Aether Script (AX)", "Vectorized Aether Script syntax: @P, @Cd, if, for, ch()..."),
                                ("PYTHON", "Python", "geo, inputs, np, frame, time, ch()")], desc="Choose vectorized Aether Script (AX) or full Python numpy scripting")
    snippet: PR.S("Aether Script", EXAMPLES["AX"], desc="Code (use the Text Editor button for multi-line code)")
    text: bpy.props.PointerProperty(type=bpy.types.Text, name="Text", update=PR.touch,
                                    description="Text datablock holding the code (overrides the snippet)")

    def on_init(self):
        s = self.spares.add()
        s.name, s.kind, s.f = "amp", "FLOAT", 0.1

    def is_time_dependent(self, p):
        src = code_of(self)
        return super().is_time_dependent(p) or any(t in src for t in ("@Time", "@Frame", "frame", "time", "$F"))

    def extra_key(self, ctx, p):
        src = code_of(self)
        if self.text is not None:
            C.REFS.setdefault("texts", {})[self.text.name] = hashlib.md5(src.encode()).hexdigest()
        return (hashlib.md5(src.encode()).hexdigest(), tuple((s.name, s.kind, repr(s.value())) for s in self.spares))

    def draw_parm(self, layout, name):
        if name == "snippet":
            code_col = layout.column(align=True)
            code_col.use_property_split = False
            if self.text is not None:
                box = code_col.box()
                lines = self.text.as_string().splitlines()
                for ln in lines[:14]:
                    box.label(text=ln or " ")
                if len(lines) > 14:
                    box.label(text=f"... {len(lines) - 14} more lines")
            else:
                code_col.prop(self, "snippet", text="")
            code_col.separator(factor=0.2)
            row = code_col.row(align=True)
            row.operator("aether_procedural.wrangle_edit", icon="TEXT").node = self.name
            row.operator("aether_procedural.wrangle_spares", icon="ADD").node = self.name
            return
        super().draw_parm(layout, name)

    def draw_extra(self, layout, context):
        if self.spares:
            col = layout.column(align=False)
            col.use_property_split = True
            col.use_property_decorate = False
            for s in self.spares:
                col.prop(s, {"FLOAT": "f", "INT": "i", "VECTOR": "v", "COLOR": "c", "STRING": "s"}[s.kind],
                         text=s.name)

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        src = code_of(self)
        inputs = [ins[i] for i in range(4)]
        inputs[0] = inputs[0] if inputs[0] is not None else Geo()
        if p["language"] == "PYTHON":
            return self._python(src, g, inputs, ctx)
        from .. import ax_script
        cls = p["run_over"]
        mask = None
        if p["group"].strip() and cls in ("point", "prim"):
            mask = parse_group(g, p["group"], cls)
        try:
            out, R = ax_script.run_snippet(src, g, cls, inputs, self, ctx, mask)
        except ax_script.ScriptError as e:
            raise C.NodeError(f"Aether Script {e}")
        for w in R.warnings:
            ctx.warn(self, w)
        if R.missing:
            ctx.warn(self, "missing ch(): " + ", ".join(R.missing) + "  (click Create Spare Parameters)")
        return out

    def _python(self, src, g, inputs, ctx):
        def ch(name):
            for s in self.spares:
                if s.name == name:
                    return s.value()
            n, prop = C.resolve_parm(self, name)
            if n is not None and prop in n.bl_rna.properties:
                return n.parm_value(prop, ctx)
            raise C.NodeError(f"ch(): no parameter '{name}'")
        ns = {"geo": g, "inputs": inputs, "np": np, "Geo": Geo, "frame": ctx.frame, "time": ctx.frame / ctx.fps,
              "fps": ctx.fps, "ch": ch, "node": self, "bpy": bpy}
        try:
            exec(compile(src, f"<{self.name}>", "exec"), ns)
        except C.NodeError:
            raise
        except Exception as e:
            import traceback
            tb = traceback.extract_tb(e.__traceback__)
            line = next((f.lineno for f in reversed(tb) if f.filename == f"<{self.name}>"), "?")
            raise C.NodeError(f"Python line {line}: {type(e).__name__}: {e}")
        out = ns.get("geo")
        if not isinstance(out, Geo):
            raise C.NodeError("Python: 'geo' must stay a Geo object")
        return out


def _node(context, name):
    from ..ui.panels import active_network
    sp, tree = active_network(context)
    return tree.nodes.get(name) if tree else None


class APR_OT_wrangle_edit(bpy.types.Operator):
    """Edit this wrangle's code in a Text Editor (multi-line); the node recooks as you type"""
    bl_idname = "aether_procedural.wrangle_edit"
    bl_label = "Edit in Text Editor"
    node: bpy.props.StringProperty(description="Target Attribute Wrangle node name")

    def execute(self, context):
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        if n.text is None:
            t = bpy.data.texts.new(f"{n.id_data.apr_path}/{n.name}")
            code = n.snippet if n.language == "AX" or n.snippet != EXAMPLES["AX"] else EXAMPLES["PYTHON"]
            t.from_string(code.replace("; ", ";\n") if "\n" not in code else code)
            n.text = t
        target = None
        for a in context.screen.areas:
            if a.type == "TEXT_EDITOR":
                target = a
                break
        if target is None:
            for a in context.screen.areas:
                if a.type == "PROPERTIES":
                    target = a
                    break
        if target is None:
            target = context.area
        target.ui_type = "TEXT_EDITOR"
        sp = target.spaces.active
        sp.text = n.text
        sp.show_line_numbers = True
        sp.show_syntax_highlight = True
        return {"FINISHED"}


class APR_OT_wrangle_spares(bpy.types.Operator):
    """Create spare parameters for every ch("name") used in the code"""
    bl_idname = "aether_procedural.wrangle_spares"
    bl_label = "Create Spare Parameters"
    bl_options = {"UNDO"}
    node: bpy.props.StringProperty(description="Target Attribute Wrangle node name")

    def execute(self, context):
        from .. import ax_script
        n = _node(context, self.node)
        if n is None:
            return {"CANCELLED"}
        have = {s.name for s in n.spares}
        have_r = {r.name for r in n.ramps}
        added = 0
        for name, kind in ax_script.spare_names(code_of(n)):
            if kind == "RAMP":
                if name not in have_r:
                    PR.ensure_ramp(n, name, "FLOAT")
                    have_r.add(name)
                    added += 1
            elif name not in have:
                s = n.spares.add()
                s.name, s.kind = name, kind
                have.add(name)
                added += 1
        self.report({"INFO"}, f"Added {added} spare parameter(s)")
        return {"FINISHED"}


def text_editor_header(self, context):
    if not context.window.workspace.name.startswith("Aether Procedural"):
        return
    st = context.space_data
    if st.text is None or "/" not in st.text.name:
        return
    self.layout.operator("aether_procedural.pane_tab", text="Back to Parameters",
                         icon="PROPERTIES").ui_type = "PROPERTIES"


CLASSES = (APR_SOP_attribwrangle, APR_OT_wrangle_edit, APR_OT_wrangle_spares)


def register():
    bpy.types.TEXT_HT_header.append(text_editor_header)


def unregister():
    try:
        bpy.types.TEXT_HT_header.remove(text_editor_header)
    except Exception:
        pass
