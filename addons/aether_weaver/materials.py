"""Default Weaver materials; spread-aware ones read the 'spread' point attribute (0 -> 1 as the front passes)."""

import bpy

BASE = {
    "CLOTH": ((0.8, 0.78, 0.72), 0.8, 0.5),
    "BALLOON": ((0.8, 0.05, 0.08), 0.25, 0.0),
    "SOFTBODY": ((0.2, 0.75, 0.3), 0.15, 0.0),
    "HAIR": ((0.12, 0.07, 0.04), 0.4, 0.0),
    "GRAINS": ((0.76, 0.62, 0.42), 0.95, 0.0),
    "RIGID": ((0.5, 0.48, 0.45), 0.8, 0.0),
    "FLUID": ((0.35, 0.6, 0.9), 0.05, 0.0),
}


def _new(name):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m, None, None
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    return m, nt, b


def default(kind):
    m, nt, b = _new(f"AV_{kind.title()}")
    if nt is None:
        return m
    col, rough, sheen = BASE.get(kind, BASE["CLOTH"])
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    if sheen and "Sheen Weight" in b.inputs:
        b.inputs["Sheen Weight"].default_value = sheen
    if kind == "SOFTBODY":
        b.inputs["Transmission Weight"].default_value = 0.6
        b.inputs["Subsurface Weight"].default_value = 0.4
    if kind == "BALLOON":
        b.inputs["Coat Weight"].default_value = 0.6
    if kind == "FLUID":
        b.inputs["Transmission Weight"].default_value = 0.85
        b.inputs["IOR"].default_value = 1.33
    m.diffuse_color = (*col, 1)
    return m


def _spread(nt, loc=(-900, 0)):
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_type = "GEOMETRY"
    a.attribute_name = "spread"
    a.location = loc
    return a.outputs["Fac"]


def _ramp(nt, src, stops, loc):
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.location = loc
    els = r.color_ramp.elements
    for i, (pos, col) in enumerate(stops):
        e = els[i] if i < len(els) else els.new(pos)
        e.position, e.color = pos, (*col, 1) if len(col) == 3 else col
    nt.links.new(src, r.inputs[0])
    return r


def spread_material(name, base, mode, rough=0.6):
    """mode: BURN (char + ember front), MELT (wax glow while soft), CRACK (hot cracks), GLOW (front only)."""
    m, nt, b = _new(name)
    if nt is None:
        return m
    s = _spread(nt)
    b.inputs["Roughness"].default_value = rough
    em_col, em_str = None, None
    if mode == "BURN":
        col = _ramp(nt, s, [(0.0, base), (0.55, (0.25, 0.12, 0.05)), (0.85, (0.02, 0.015, 0.01))], (-600, 200))
        glow = _ramp(nt, s, [(0.0, (0, 0, 0)), (0.55, (0, 0, 0)), (0.8, (1.0, 0.35, 0.05)), (1.0, (1.0, 0.6, 0.15))],
                     (-600, -200))
        em_col, em_str = glow.outputs["Color"], 6.0
    elif mode == "MELT":
        col = _ramp(nt, s, [(0.0, base), (1.0, tuple(min(1.0, c * 1.15 + 0.05) for c in base))], (-600, 200))
        glow = _ramp(nt, s, [(0.0, (0, 0, 0)), (0.3, (0.4, 0.12, 0.02)), (1.0, (0.15, 0.04, 0.0))], (-600, -200))
        em_col, em_str = glow.outputs["Color"], 1.5
        if "Subsurface Weight" in b.inputs:
            b.inputs["Subsurface Weight"].default_value = 0.5
    elif mode == "CRACK":
        col = _ramp(nt, s, [(0.0, base), (1.0, tuple(c * 0.7 for c in base))], (-600, 200))
        glow = _ramp(nt, s, [(0.0, (0, 0, 0)), (0.05, (1.0, 0.3, 0.05)), (0.5, (0, 0, 0))], (-600, -200))
        em_col, em_str = glow.outputs["Color"], 4.0
    else:
        col = _ramp(nt, s, [(0.0, base), (1.0, base)], (-600, 200))
        glow = _ramp(nt, s, [(0.0, (0, 0, 0)), (0.5, (0.2, 0.8, 1.0)), (1.0, (0, 0, 0))], (-600, -200))
        em_col, em_str = glow.outputs["Color"], 3.0
    nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(em_col, b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = em_str
    m.diffuse_color = (*base, 1)
    return m


def solid(name, color, rough=0.5, metal=0.0, **extra):
    m, nt, b = _new(name)
    if nt is None:
        return m
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    for k, v in extra.items():
        if k in b.inputs:
            b.inputs[k].default_value = v
    m.diffuse_color = (*color, 1)
    return m
