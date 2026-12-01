"""Fabric shaders (Principled with sheen, procedural weave/grain where it helps)."""

import bpy

# base colour, roughness, sheen, sheen tint, extra
LOOKS = {
    "SILK": ((0.55, 0.04, 0.06), 0.28, 0.6, (1.0, 0.7, 0.7), "satin"),
    "COTTON": ((0.85, 0.83, 0.78), 0.85, 0.5, (1, 1, 1), "weave"),
    "DENIM": ((0.08, 0.15, 0.32), 0.9, 0.4, (0.7, 0.8, 1.0), "weave"),
    "LEATHER": ((0.22, 0.1, 0.05), 0.45, 0.0, (1, 1, 1), "grain"),
    "RUBBER": ((0.6, 0.08, 0.05), 0.35, 0.0, (1, 1, 1), ""),
    "PAPER": ((0.9, 0.88, 0.82), 0.9, 0.1, (1, 1, 1), "grain"),
    "PLASTIC": ((0.8, 0.85, 0.9), 0.1, 0.0, (1, 1, 1), "clear"),
}


def fabric_material(kind, color=None):
    look = LOOKS.get(kind, LOOKS["COTTON"])
    base, rough, sheen, tint, extra = look
    if color is not None:
        base = color
    name = f"AC_{kind.title()}" + ("" if color is None else "_" + "".join(f"{int(c * 255):02x}" for c in color))
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*base, 1.0)
    b.inputs["Roughness"].default_value = rough
    if "Sheen Weight" in b.inputs:
        b.inputs["Sheen Weight"].default_value = sheen
        b.inputs["Sheen Tint"].default_value = (*tint, 1.0)
    if extra == "clear":
        b.inputs["Transmission Weight"].default_value = 0.85
        b.inputs["Alpha"].default_value = 0.6
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED"
    if extra in ("weave", "grain", "satin"):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-900, 0)
        if extra == "weave":
            tex = nt.nodes.new("ShaderNodeTexWave")
            tex.inputs["Scale"].default_value = 140.0
            tex.inputs["Distortion"].default_value = 1.5
            nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        else:
            tex = nt.nodes.new("ShaderNodeTexNoise")
            tex.inputs["Scale"].default_value = 60.0 if extra == "grain" else 6.0
            nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        tex.location = (-700, 0)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (-400, -200)
        bump.inputs["Strength"].default_value = 0.15 if extra != "satin" else 0.0
        nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.location = (-400, 200)
        ins = [i for i in mix.inputs if i.type == "RGBA"]
        ins[0].default_value = (*base, 1.0)
        ins[1].default_value = tuple(min(1.0, c * 1.4 + 0.03) for c in base) + (1.0,)
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MULTIPLY"
        mx.inputs[1].default_value = 0.25
        mx.location = (-550, 300)
        nt.links.new(tex.outputs["Fac"], mx.inputs[0])
        nt.links.new(mx.outputs[0], mix.inputs[0])
        nt.links.new(next(o for o in mix.outputs if o.type == "RGBA"), b.inputs["Base Color"])
    m.diffuse_color = (*base, 1.0)
    return m
