"""Liquid types: physical settings (kinematic viscosity in m²/s) and their shaders.

The surface mesh carries a "solid" attribute (0 melted .. 1 frozen) when Melting is on;
shaders use it to blend frozen and melted looks and to drive lava glow."""

import bpy

# visc: liquid viscosity; solid: viscosity of the mushy (half-melted) state; flip: FLIP ratio
LIQUIDS = {
    "WATER": dict(label="Water", visc=0.0, solid=1.0, flip=0.95, ww=True,
                  color=(0.8, 0.93, 1.0), trans=1.0, rough=0.02, rough_solid=0.02, ior=1.333,
                  absorb=(0.55, 0.85, 0.9), density=0.6),
    "OCEAN": dict(label="Ocean", visc=0.0, solid=1.0, flip=0.97, ww=True,
                  color=(0.1, 0.33, 0.37), trans=1.0, rough=0.03, rough_solid=0.03, ior=1.34,
                  absorb=(0.04, 0.3, 0.36), density=5.0),
    "OIL": dict(label="Oil", visc=4e-4, solid=1.0, flip=0.8, ww=False,
                color=(1.0, 0.82, 0.35), trans=1.0, rough=0.04, rough_solid=0.04, ior=1.47,
                absorb=(0.95, 0.7, 0.12), density=6.0),
    "HONEY": dict(label="Honey", visc=0.02, solid=1.0, flip=0.2, ww=False,
                  color=(1.0, 0.6, 0.15), trans=1.0, rough=0.03, rough_solid=0.3, ior=1.5,
                  absorb=(0.95, 0.5, 0.06), density=9.0),
    "CHOCOLATE": dict(label="Chocolate", visc=0.01, solid=1.5, flip=0.3, ww=False,
                      color=(0.09, 0.035, 0.018), trans=0.0, rough=0.28, rough_solid=0.55, ior=1.4,
                      subsurface=0.15),
    "ICE_CREAM": dict(label="Ice Cream", visc=0.02, solid=1.5, flip=0.3, ww=False,
                      color=(0.98, 0.8, 0.82), trans=0.0, rough=0.2, rough_solid=0.65, ior=1.4,
                      subsurface=0.5),
    "WAX": dict(label="Wax", visc=0.008, solid=4.0, flip=0.4, ww=False,
                color=(0.95, 0.9, 0.78), trans=0.0, rough=0.15, rough_solid=0.4, ior=1.45,
                subsurface=0.7),
    "LAVA": dict(label="Lava", visc=0.08, solid=3.0, flip=0.15, ww=False,
                 color=(0.05, 0.035, 0.03), trans=0.0, rough=0.5, rough_solid=0.9, ior=1.5,
                 glow=(1.0, 0.28, 0.03), glow_strength=12.0),
    "SLIME": dict(label="Slime", visc=0.03, solid=1.0, flip=0.4, ww=False,
                  color=(0.45, 1.0, 0.25), trans=0.7, rough=0.08, rough_solid=0.08, ior=1.4,
                  absorb=(0.35, 0.9, 0.15), density=12.0),
}


def enum_items():
    return [(k, v["label"], "") for k, v in LIQUIDS.items()] + [("CUSTOM", "Custom", "Keep your own settings")]


def _input(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def liquid_material(kind):
    spec = LIQUIDS.get(kind, LIQUIDS["WATER"])
    name = "AFL_" + spec["label"].replace(" ", "")
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 100)
    bsdf.inputs["Base Color"].default_value = (*spec["color"], 1.0)
    _input(bsdf, "IOR").default_value = spec["ior"]
    t = _input(bsdf, "Transmission Weight", "Transmission")
    if t is not None:
        t.default_value = spec["trans"]
    if spec.get("subsurface"):
        s = _input(bsdf, "Subsurface Weight", "Subsurface")
        if s is not None:
            s.default_value = spec["subsurface"]
    # frozen <-> melted blend from the "solid" attribute
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "solid"
    attr.location = (-500, 0)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-300, 0)
    mr.inputs["To Min"].default_value = spec["rough"]
    mr.inputs["To Max"].default_value = spec["rough_solid"]
    nt.links.new(attr.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    if spec.get("glow"):
        inv = nt.nodes.new("ShaderNodeMapRange")
        inv.location = (-300, -250)
        inv.inputs["To Min"].default_value = spec["glow_strength"]
        inv.inputs["To Max"].default_value = 0.0
        nt.links.new(attr.outputs["Fac"], inv.inputs["Value"])
        ec = _input(bsdf, "Emission Color", "Emission")
        ec.default_value = (*spec["glow"], 1.0)
        nt.links.new(inv.outputs["Result"], _input(bsdf, "Emission Strength"))
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    if spec.get("absorb"):
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        vol.location = (100, -350)
        vol.inputs["Color"].default_value = (*spec["absorb"], 1.0)
        vol.inputs["Density"].default_value = spec["density"]
        nt.links.new(vol.outputs[0], out.inputs["Volume"])
    m.diffuse_color = (*spec["color"], 0.6 if spec["trans"] > 0.5 else 1.0)
    if spec["trans"] > 0.5:
        for a, val in (("surface_render_method", "BLENDED"), ("use_screen_refraction", True),
                       ("use_raytrace_refraction", True)):
            if hasattr(m, a):
                try:
                    setattr(m, a, val)
                except (TypeError, AttributeError):
                    pass
    return m
