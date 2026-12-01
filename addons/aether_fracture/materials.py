"""Procedural exterior / fractured-interior shaders driven by rest-position attribute."""

import bpy

REST_ATTR = "af_rest"

# name: (exterior spec, interior spec)
SPECS = {
    "CONCRETE": (
        dict(lo=(0.27, 0.265, 0.25), hi=(0.47, 0.455, 0.43), scale=3.0, rough=0.88,
             bump=0.25, bump_scale=55.0, pores=(26.0, (0.18, 0.17, 0.16))),
        dict(lo=(0.46, 0.44, 0.41), hi=(0.66, 0.63, 0.58), scale=6.0, rough=0.96,
             bump=0.55, bump_scale=40.0, pores=(16.0, (0.22, 0.21, 0.19))),
    ),
    "BRICK": (
        dict(lo=(0.30, 0.09, 0.05), hi=(0.52, 0.19, 0.10), scale=9.0, rough=0.85,
             bump=0.3, bump_scale=80.0, tint=0.35),
        dict(lo=(0.58, 0.27, 0.16), hi=(0.74, 0.40, 0.26), scale=14.0, rough=0.95,
             bump=0.5, bump_scale=90.0, tint=0.2),
    ),
    "GLASS": (
        dict(lo=(0.92, 0.97, 0.96), hi=(0.92, 0.97, 0.96), scale=1.0, rough=0.0,
             transmission=1.0, ior=1.52),
        dict(lo=(0.62, 0.86, 0.76), hi=(0.62, 0.86, 0.76), scale=1.0, rough=0.04,
             transmission=1.0, ior=1.52),
    ),
    "WOOD": (
        dict(lo=(0.30, 0.17, 0.08), hi=(0.52, 0.33, 0.17), scale=6.0, rough=0.6,
             bump=0.15, bump_scale=60.0, stretch=0.04),
        dict(lo=(0.62, 0.45, 0.27), hi=(0.80, 0.63, 0.42), scale=10.0, rough=0.85,
             bump=0.45, bump_scale=120.0, stretch=0.03),
    ),
    "MARBLE": (
        dict(lo=(0.55, 0.54, 0.52), hi=(0.93, 0.92, 0.90), scale=1.6, rough=0.22,
             bump=0.03, bump_scale=30.0, veins=True, sss=0.08),
        dict(lo=(0.78, 0.77, 0.75), hi=(0.92, 0.91, 0.89), scale=12.0, rough=0.7,
             bump=0.35, bump_scale=140.0, sss=0.05),
    ),
}


def _bsdf(nt):
    return next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")


def _build(name, spec, grain_axis):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type not in {"BSDF_PRINCIPLED", "OUTPUT_MATERIAL"}:
            nt.nodes.remove(n)
    bsdf = _bsdf(nt)
    L = nt.links
    bsdf.inputs["Roughness"].default_value = spec["rough"]

    if spec.get("transmission"):
        bsdf.inputs["Base Color"].default_value = (*spec["lo"], 1.0)
        bsdf.inputs["Transmission Weight"].default_value = spec["transmission"]
        bsdf.inputs["IOR"].default_value = spec["ior"]
        return mat

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = REST_ATTR
    vec = attr.outputs["Vector"]
    if spec.get("stretch"):
        mp = nt.nodes.new("ShaderNodeMapping")
        sc = [1.0, 1.0, 1.0]
        sc[grain_axis] = spec["stretch"]
        mp.inputs["Scale"].default_value = sc
        L.new(vec, mp.inputs["Vector"])
        vec = mp.outputs["Vector"]

    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = spec["scale"]
    tex.inputs["Detail"].default_value = 8.0
    tex.inputs["Roughness"].default_value = 0.6
    if spec.get("veins"):
        tex.inputs["Distortion"].default_value = 5.0
    L.new(vec, tex.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*spec["lo"], 1.0)
    ramp.color_ramp.elements[1].color = (*spec["hi"], 1.0)
    if spec.get("veins"):
        ramp.color_ramp.elements[0].position = 0.46
        ramp.color_ramp.elements[1].position = 0.52
    else:
        ramp.color_ramp.elements[0].position = 0.3
        ramp.color_ramp.elements[1].position = 0.7
    L.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    color = ramp.outputs["Color"]

    if spec.get("pores"):
        vs, pc = spec["pores"]
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = vs
        L.new(vec, vor.inputs["Vector"])
        pr = nt.nodes.new("ShaderNodeValToRGB")
        pr.color_ramp.elements[0].position = 0.08
        pr.color_ramp.elements[1].position = 0.22
        L.new(vor.outputs["Distance"], pr.inputs["Fac"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["B"].default_value = (*pc, 1.0)
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        L.new(pr.outputs["Color"], inv.inputs[1])
        L.new(inv.outputs[0], mix.inputs["Factor"])
        L.new(color, mix.inputs["A"])
        color = mix.outputs["Result"]

    if spec.get("tint"):
        info = nt.nodes.new("ShaderNodeObjectInfo")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 1.0 - spec["tint"]
        mr.inputs["To Max"].default_value = 1.0 + spec["tint"] * 0.5
        L.new(info.outputs["Random"], mr.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        comb = nt.nodes.new("ShaderNodeCombineColor")
        for k in ("Red", "Green", "Blue"):
            L.new(mr.outputs["Result"], comb.inputs[k])
        L.new(color, mul.inputs["A"])
        L.new(comb.outputs["Color"], mul.inputs["B"])
        color = mul.outputs["Result"]

    L.new(color, bsdf.inputs["Base Color"])
    if spec.get("sss"):
        bsdf.inputs["Subsurface Weight"].default_value = spec["sss"]
        bsdf.inputs["Subsurface Radius"].default_value = (0.05, 0.04, 0.03)

    if spec.get("bump"):
        bn = nt.nodes.new("ShaderNodeTexNoise")
        bn.inputs["Scale"].default_value = spec["bump_scale"]
        bn.inputs["Detail"].default_value = 6.0
        L.new(vec, bn.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = spec["bump"]
        bump.inputs["Distance"].default_value = 0.01
        L.new(bn.outputs["Fac"], bump.inputs["Height"])
        L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_pair(kind, grain_axis=0):
    ext, inn = SPECS.get(kind, SPECS["CONCRETE"])
    return (_build(f"AF_{kind.title()}_Exterior", ext, grain_axis),
            _build(f"AF_{kind.title()}_Interior", inn, grain_axis))


def simple(name, color, rough=0.5, metallic=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    b = _bsdf(mat.node_tree)
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    return mat
