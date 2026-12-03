"""Aether Sims & Shader Bridge nodes: Sim Mask Export (procedural attributes -> Aether Cloth/Weaver/Fracture/Smoke
vertex-group masks) and Shader Attribute (auto-wires Cycles/EEVEE Principled BSDF to geometry attributes)."""

import bpy
import numpy as np

from .. import cook as C
from .. import params as PR
from ..geo import Geo, parse_group
from ..trees import APR_Node


# --------------------------------------------------------------------- 1. Sim Mask Export
class APR_GEO_simmask(APR_Node, bpy.types.Node):
    """Export any procedural point attribute or group as a 0..1 Vertex Group mask for Aether Cloth (pin/tear), Weaver, Fracture (glue), and Smoke (emit)"""
    bl_idname = "APR_GEO_simmask"
    bl_label = "Sim Mask Export"
    bl_icon = "GROUP_VERTEX"
    CATEGORY = "Aether"
    PARAMS = (
        ("Source", ["source_type", "src_attr", "src_group"]),
        ("Remap", ["low", "high", "gamma", "invert"]),
        ("Target Mask", ["mask_role", "custom_name", "preview_cd"]),
    )
    source_type: PR.E(
        "Source Type",
        [("ATTR", "Point Attribute", "Read a numeric point attribute (e.g. mask, height, flow, weight, Cd)"),
         ("GROUP", "Point Group", "Convert a boolean point group (or index pattern) to 0/1 mask weights")],
        "ATTR",
        desc="Whether the exported simulation mask is driven by a point attribute or a point group",
    )
    src_attr: PR.S("Source Attribute", "mask", desc="Point attribute name sampled when Source Type is Point Attribute")
    src_group: PR.S("Source Group", "", desc="Point group or index pattern used when Source Type is Point Group")
    low: PR.F("Input Low", 0.0, desc="Values at or below Input Low map to weight 0.0")
    high: PR.F("Input High", 1.0, desc="Values at or above Input High map to weight 1.0")
    gamma: PR.F("Gamma", 1.0, min=0.05, max=10.0, desc="Power curve shaping the mask transition (< 1 expands, > 1 sharpens)")
    invert: PR.B("Invert", False, desc="Invert the 0..1 mask weights (1 - weight)")
    mask_role: PR.E(
        "Sim Role",
        [("pin", "Pin (Cloth / Weaver)", "Export vertex group 'pin' (auto-detected by Sim Object for Aether Cloth & Weaver)"),
         ("tear", "Tear Weakness (Cloth)", "Export vertex group 'tear' for cloth tearing masks"),
         ("glue", "Glue Strength (Fracture)", "Export vertex group 'glue' for Aether Fracture bonds"),
         ("emit", "Emission Mask (Smoke / Particles)", "Export vertex group 'emit' for emission density masks"),
         ("CUSTOM", "Custom Vertex Group", "Export under the Custom Name entered below")],
        "pin",
        desc="Target simulation mask role and vertex group name written onto output & simulation meshes",
    )
    custom_name: PR.S("Custom Name", "sim_mask", desc="Vertex group name used when Sim Role is Custom Vertex Group")
    preview_cd: PR.B("Preview as Cd", False, desc="Tint vertex colors (`Cd`) with the exported mask so you can inspect it in the viewport")

    def parm_visible(self, name):
        if name == "src_attr":
            return self.source_type == "ATTR"
        if name == "src_group":
            return self.source_type == "GROUP"
        if name == "custom_name":
            return self.mask_role == "CUSTOM"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        out = g.copy(deep=True)
        n = out.npoints

        if p["source_type"] == "GROUP":
            w = parse_group(out, p["src_group"], "point").astype(np.float32) if p["src_group"].strip() else np.ones(n, np.float32)
        else:
            aname = p["src_attr"].strip() or "mask"
            arr = out.point.get(aname)
            if arr is None or len(arr) != n:
                w = np.zeros(n, np.float32)
            else:
                a = np.asarray(arr, np.float32)
                w = np.linalg.norm(a, axis=1) if a.ndim > 1 else a.reshape(-1)

        lo, hi = float(p["low"]), float(p["high"])
        denom = hi - lo if abs(hi - lo) > 1e-7 else 1e-7
        w = np.clip((w - lo) / denom, 0.0, 1.0)
        if p["invert"]:
            w = 1.0 - w
        w = np.power(np.clip(w, 0.0, 1.0), float(p["gamma"])).astype(np.float32)

        vg_name = (p["custom_name"].strip() or "sim_mask") if p["mask_role"] == "CUSTOM" else p["mask_role"]
        attr_key = f"vg_{vg_name}"
        out.point[attr_key] = w
        out.point[vg_name] = w

        # Register into detail["apr_vgroups"] so meshio.write_vertex_groups & Sim Object export it
        existing = []
        if "apr_vgroups" in out.detail:
            existing = [str(x) for x in np.asarray(out.detail["apr_vgroups"], object).reshape(-1).tolist()]
        entry = f"{vg_name}:{attr_key}"
        existing = [x for x in existing if not x.startswith(vg_name + ":")]
        existing.append(entry)
        out.detail["apr_vgroups"] = np.array(existing, object)

        if p["preview_cd"]:
            out.point["Cd"] = np.stack([w, w * 0.45 + 0.1, 1.0 - w], axis=1).astype(np.float32)
        return out


# --------------------------------------------------------------------- 2. Shader Attribute Auto-Bridge
def build_attribute_material(mat_name, color_attr="Cd", roughness_attr="", emission_attr="",
                             metallic_attr="", emission_strength=2.0, base_roughness=0.45):
    """Create or update a Cycles/EEVEE Principled BSDF material wired to procedural mesh attributes."""
    mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = float(base_roughness)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    y = 220
    if color_attr:
        an = nt.nodes.new("ShaderNodeAttribute")
        an.attribute_name = color_attr
        an.location = (-260, y)
        # Scalar attributes use Fac through ColorRamp or direct Color for Cd
        if color_attr == "Cd":
            nt.links.new(an.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            cr = nt.nodes.new("ShaderNodeValToRGB")
            cr.location = (-60, y)
            cr.color_ramp.elements[0].color = (0.08, 0.16, 0.34, 1.0)
            cr.color_ramp.elements[1].color = (0.96, 0.72, 0.22, 1.0)
            nt.links.new(an.outputs["Fac"], cr.inputs["Fac"])
            nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
        y -= 200

    if roughness_attr and "Roughness" in bsdf.inputs:
        an = nt.nodes.new("ShaderNodeAttribute")
        an.attribute_name = roughness_attr
        an.location = (-260, y)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-60, y)
        mr.inputs["To Min"].default_value = 0.08
        mr.inputs["To Max"].default_value = 0.92
        nt.links.new(an.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
        y -= 200

    if metallic_attr and "Metallic" in bsdf.inputs:
        an = nt.nodes.new("ShaderNodeAttribute")
        an.attribute_name = metallic_attr
        an.location = (-260, y)
        nt.links.new(an.outputs["Fac"], bsdf.inputs["Metallic"])
        y -= 200

    if emission_attr and "Emission Color" in bsdf.inputs:
        an = nt.nodes.new("ShaderNodeAttribute")
        an.attribute_name = emission_attr
        an.location = (-260, y)
        nt.links.new(an.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)

    return mat


class APR_GEO_shaderattrib(APR_Node, bpy.types.Node):
    """Auto-build and assign a Cycles/EEVEE Principled BSDF shader wired to geometry attributes (Cd, flow, sediment, curvature, mask, etc.)"""
    bl_idname = "APR_GEO_shaderattrib"
    bl_label = "Shader Attribute"
    bl_icon = "NODE_MATERIAL"
    CATEGORY = "Aether"
    PARAMS = (
        ("Material", ["mat_name", "base_roughness", "emission_strength"]),
        ("Wired Attributes", ["color_attr", "roughness_attr", "metallic_attr", "emission_attr"]),
    )
    mat_name: PR.S("Material Name", "APR_Procedural_Mat", desc="Blender material created or updated with ShaderNodeAttribute links")
    base_roughness: PR.F("Base Roughness", 0.42, min=0.0, max=1.0, desc="Default Principled BSDF roughness when Roughness Attribute is empty")
    emission_strength: PR.F("Emission Strength", 2.5, min=0.0, smax=50.0, desc="Emission strength when Emission Attribute is wired")
    color_attr: PR.S("Base Color Attr", "Cd", desc="Geometry attribute wired into Base Color (empty = default gray)")
    roughness_attr: PR.S("Roughness Attr", "", desc="Optional scalar geometry attribute wired into Roughness (e.g. flow, sediment, curvature)")
    metallic_attr: PR.S("Metallic Attr", "", desc="Optional scalar geometry attribute wired into Metallic")
    emission_attr: PR.S("Emission Attr", "", desc="Optional geometry attribute wired into Emission Color (e.g. cost, flow, mask)")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        out = g.copy(deep=True)
        mname = p["mat_name"].strip() or "APR_Procedural_Mat"
        mat = build_attribute_material(
            mname,
            color_attr=p["color_attr"].strip(),
            roughness_attr=p["roughness_attr"].strip(),
            emission_attr=p["emission_attr"].strip(),
            metallic_attr=p["metallic_attr"].strip(),
            emission_strength=p["emission_strength"],
            base_roughness=p["base_roughness"],
        )
        out.detail["materials"] = np.array([mat.name], object)
        out.prim["material_index"] = np.zeros(out.nprims, np.int32)
        return out


class APR_OT_wire_shader_attrs(bpy.types.Operator):
    """Auto-wire a Cycles/EEVEE material to the active geometry node's cooked attributes (Cd, flow, curvature, etc.)"""
    bl_idname = "aether_procedural.wire_shader_attrs"
    bl_label = "Auto-Wire Shader Attributes"
    bl_options = {"UNDO"}

    def execute(self, context):
        from ..ui import panels
        _, tree = panels.active_network(context)
        if tree is None:
            return {"CANCELLED"}
        n = tree.nodes.active or C.display_node(tree)
        if n is None:
            return {"CANCELLED"}
        e = C.entry(n)
        g = e.geo if e is not None else None
        color_attr = "Cd"
        rough_attr = ""
        if g is not None:
            if "Cd" in g.point or "Cd" in g.prim:
                color_attr = "Cd"
            elif "height" in g.point:
                color_attr = "height"
            elif "mask" in g.point:
                color_attr = "mask"
            if "flow" in g.point:
                rough_attr = "flow"
            elif "curvature" in g.point:
                rough_attr = "curvature"
        mat = build_attribute_material(f"APR_{n.name}_Mat", color_attr=color_attr, roughness_attr=rough_attr)
        if n.bl_idname == "APR_GEO_material" and hasattr(n, "material1"):
            n.material1 = mat
        C.schedule(tree)
        self.report({"INFO"}, f"Wired material '{mat.name}' to attribute '{color_attr}'")
        return {"FINISHED"}


CLASSES = (
    APR_GEO_simmask,
    APR_GEO_shaderattrib,
    APR_OT_wire_shader_attrs,
)
