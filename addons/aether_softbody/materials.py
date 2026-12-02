"""Physical material library (SI values from literature) and matching shaders."""

import bpy

# E kPa, Poisson, density kg/m³, air drag 1/s, viscosity (retardation time) ms, friction, bounce, yield, creep, look
PHYSICAL = {
    "JELLO":    dict(stiffness_kpa=3.0, poisson=0.49, density=1030, damping=0.05, internal_damping=1.5,
                     friction=0.6, bounce=0.05, plastic_yield=0.0, plastic_creep=0.0, look="JELLO"),
    "GUMMY":    dict(stiffness_kpa=40.0, poisson=0.47, density=1200, damping=0.05, internal_damping=2.5,
                     friction=0.8, bounce=0.2, plastic_yield=0.0, plastic_creep=0.0, look="GUMMY"),
    "SILICONE": dict(stiffness_kpa=60.0, poisson=0.48, density=1100, damping=0.05, internal_damping=2.0,
                     friction=0.9, bounce=0.3, plastic_yield=0.0, plastic_creep=0.0, look="SILICONE"),
    "RUBBER":   dict(stiffness_kpa=600.0, poisson=0.47, density=1150, damping=0.02, internal_damping=0.15,
                     friction=0.9, bounce=0.8, plastic_yield=0.0, plastic_creep=0.0, look="RUBBER"),
    "FOAM":     dict(stiffness_kpa=20.0, poisson=0.15, density=35, damping=0.4, internal_damping=10.0,
                     friction=0.9, bounce=0.05, plastic_yield=0.0, plastic_creep=0.0, look="FOAM"),
    "FLESH":    dict(stiffness_kpa=15.0, poisson=0.48, density=1060, damping=0.1, internal_damping=4.0,
                     friction=0.7, bounce=0.05, plastic_yield=0.0, plastic_creep=0.0, look="FLESH"),
    "CLAY":     dict(stiffness_kpa=120.0, poisson=0.42, density=1800, damping=0.2, internal_damping=15.0,
                     friction=1.0, bounce=0.0, plastic_yield=0.01, plastic_creep=0.6, look="CLAY"),
    "BALLOON":  dict(stiffness_kpa=8.0, poisson=0.49, density=90, damping=0.05, internal_damping=0.8,
                     friction=0.5, bounce=0.5, plastic_yield=0.0, plastic_creep=0.0, fill="HELIUM", look="BALLOON"),
}

LOOKS = {
    # base colour, roughness, transmission, subsurface weight, subsurface radius scale, sheen, coat, ior
    "JELLO":    ((0.85, 0.05, 0.08), 0.05, 0.92, 0.0, 0.0, 0.0, 0.6, 1.36),
    "GUMMY":    ((1.0, 0.55, 0.05), 0.15, 0.7, 0.3, 0.02, 0.0, 0.4, 1.45),
    "SILICONE": ((0.2, 0.75, 0.85), 0.35, 0.0, 0.5, 0.02, 0.0, 0.0, 1.41),
    "RUBBER":   ((0.9, 0.12, 0.08), 0.45, 0.0, 0.0, 0.0, 0.0, 0.2, 1.52),
    "FOAM":     ((0.92, 0.88, 0.7), 0.95, 0.0, 0.2, 0.01, 0.6, 0.0, 1.4),
    "FLESH":    ((0.85, 0.55, 0.45), 0.4, 0.0, 0.6, 0.03, 0.0, 0.15, 1.4),
    "CLAY":     ((0.62, 0.36, 0.22), 0.8, 0.0, 0.1, 0.005, 0.0, 0.0, 1.45),
    "BALLOON":  ((0.1, 0.35, 0.95), 0.2, 0.0, 0.0, 0.0, 0.0, 0.8, 1.45),
    "FLOOR":    ((0.18, 0.18, 0.2), 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.45),
    "COLLIDER": ((0.55, 0.56, 0.6), 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 1.45),
}


def _set(bsdf, names, value):
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def shader(look):
    name = f"AS_{look.title()}"
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    col, rough, trans, sss, rad, sheen, coat, ior = LOOKS[look]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    _set(bsdf, ("Base Color",), (*col, 1.0))
    _set(bsdf, ("Roughness",), rough)
    _set(bsdf, ("Transmission Weight", "Transmission"), trans)
    _set(bsdf, ("Subsurface Weight", "Subsurface"), sss)
    _set(bsdf, ("Subsurface Scale",), rad)
    _set(bsdf, ("Subsurface Radius",), (1.0, 0.35, 0.2))
    _set(bsdf, ("Sheen Weight", "Sheen"), sheen)
    _set(bsdf, ("Coat Weight", "Clearcoat"), coat)
    _set(bsdf, ("IOR",), ior)
    mat.diffuse_color = (*col, 1.0)
    return mat


def apply_physical(ob, key):
    p = ob.aether_soft
    p.fill = "NONE"
    for k, v in PHYSICAL[key].items():
        if k != "look":
            setattr(p, k, v)
    look = PHYSICAL[key]["look"]
    # Only assign a look when the mesh has no material yet.
    if not any(m for m in ob.data.materials):
        ob.data.materials.append(shader(look))
