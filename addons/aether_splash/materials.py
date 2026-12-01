"""Liquid looks: one Principled material per splash object so each can have its own colour."""

import bpy

# id, label, base colour, roughness, transmission, ior, subsurface, coat, emission strength
LOOKS = {
    "WATER": ("Water", (0.8, 0.92, 1.0), 0.02, 1.0, 1.333, 0.0, 0.0, 0.0),
    "MILK": ("Milk", (0.95, 0.94, 0.9), 0.25, 0.0, 1.35, 0.6, 0.3, 0.0),
    "COFFEE": ("Coffee", (0.11, 0.045, 0.015), 0.05, 0.3, 1.34, 0.2, 0.5, 0.0),
    "PAINT": ("Paint", (0.75, 0.05, 0.04), 0.35, 0.0, 1.5, 0.0, 0.6, 0.0),
    "HONEY": ("Honey", (1.0, 0.55, 0.08), 0.04, 0.85, 1.5, 0.3, 0.0, 0.0),
    "CHOCOLATE": ("Chocolate", (0.12, 0.05, 0.025), 0.3, 0.0, 1.45, 0.25, 0.4, 0.0),
    "INK": ("Ink", (0.01, 0.01, 0.015), 0.08, 0.0, 1.45, 0.0, 0.8, 0.0),
    "BLOOD": ("Blood", (0.25, 0.005, 0.01), 0.1, 0.0, 1.4, 0.4, 0.6, 0.0),
    "SLIME": ("Slime", (0.25, 0.9, 0.12), 0.1, 0.6, 1.4, 0.4, 0.3, 0.0),
    "LAVA": ("Lava", (1.0, 0.25, 0.02), 0.6, 0.0, 1.5, 0.0, 0.0, 6.0),
}
LOOK_ITEMS = [(k, v[0], "") for k, v in LOOKS.items()]


def _bsdf(mat):
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def _set(bsdf, names, value):
    for n in names:
        s = bsdf.inputs.get(n)
        if s is not None:
            s.default_value = value
            return


def make(ob, look, color=None):
    """Create or update the object's own splash material."""
    lab, base, rough, trans, ior, sss, coat, emit = LOOKS[look]
    color = tuple(color) if color is not None else base
    name = f"Splash {lab} · {ob.name}"
    mat = ob.get("as_mat") and bpy.data.materials.get(ob["as_mat"])
    if not mat:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
    elif mat.name != name and not mat.name.startswith(name):
        mat.name = name
    ob["as_mat"] = mat.name
    b = _bsdf(mat)
    _set(b, ("Base Color",), (*color[:3], 1.0))
    _set(b, ("Roughness",), rough)
    _set(b, ("Transmission Weight", "Transmission"), trans)
    _set(b, ("IOR",), ior)
    _set(b, ("Subsurface Weight", "Subsurface"), sss)
    _set(b, ("Subsurface Radius",), (color[0] * 0.5 + 0.1, color[1] * 0.5 + 0.1, color[2] * 0.5 + 0.1))
    _set(b, ("Coat Weight", "Clearcoat"), coat)
    _set(b, ("Emission Color", "Emission"), (*color[:3], 1.0))
    _set(b, ("Emission Strength",), emit)
    mat.diffuse_color = (*color[:3], 1.0 if trans < 0.5 else 0.6)
    mat.roughness = rough
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "use_screen_refraction"):
        mat.use_screen_refraction = trans > 0.3
    mat["as_look"] = look
    return mat
