"""Grow real geometry from a field layer with generated Geometry Nodes, live with the frame:
  Vines    - tubes (and leaves) along a Vines / Branching layer's paths, extending as the paths are born
  Scatter  - moss clumps, crystals, mushrooms, thorns, barnacles or fur that appear and swell where the field is
  Coating  - a skin (moss carpet, ice, slime, rust, snow) that thickens where the field is

The growth object is parented to the surface with no offset, so the surface's local space is its local space.
Its settings live on the Geometry Nodes modifier (exposed inputs)."""

import math

import bpy
import numpy as np
from bpy.props import EnumProperty

MOD = "Aether Growth"

# style: label, icon, instance shape, material, defaults
SCATTER = {
    "MOSS": ("Moss Clumps", "OUTLINER_OB_POINTCLOUD", dict(density=4000.0, size=0.012, size_rand=0.5, tilt=0.3)),
    "CRYSTALS": ("Crystals", "MESH_ICOSPHERE", dict(density=150.0, size=0.05, size_rand=0.6, tilt=0.6)),
    "MUSHROOMS": ("Mushrooms", "MESH_CONE", dict(density=250.0, size=0.06, size_rand=0.5, tilt=0.25)),
    "THORNS": ("Thorns / Spikes", "MESH_CONE", dict(density=400.0, size=0.03, size_rand=0.5, tilt=0.35)),
    "BARNACLES": ("Barnacles / Pebbles", "MESH_UVSPHERE", dict(density=900.0, size=0.015, size_rand=0.6, tilt=0.2)),
    "FUR": ("Fur / Grass", "OUTLINER_DATA_CURVES", dict(density=12000.0, size=0.03, size_rand=0.5, tilt=0.5)),
}
COATING = {
    "MOSS_CARPET": ("Moss Carpet", "OUTLINER_OB_POINTCLOUD", dict(thickness=0.006, noise=0.9, noise_scale=40.0)),
    "ICE": ("Ice", "FREEZE", dict(thickness=0.01, noise=0.25, noise_scale=8.0)),
    "SLIME": ("Slime", "MOD_FLUIDSIM", dict(thickness=0.005, noise=0.5, noise_scale=6.0)),
    "RUST_CRUST": ("Rust Crust", "MOD_NOISE", dict(thickness=0.0015, noise=1.0, noise_scale=60.0)),
    "SNOW": ("Snow", "WORLD", dict(thickness=0.03, noise=0.5, noise_scale=5.0)),
}
VINES = {
    "IVY": ("Ivy (vines + leaves)", "OUTLINER_OB_CURVES", dict(leaves=0.8, leaf_size=0.035)),
    "BARE": ("Bare Vines (roots, veins)", "SNAP_NORMAL", dict(leaves=0.0, leaf_size=0.03)),
}

# material name: base color, roughness, extra principled inputs
MATS = {
    "Bark": ((0.13, 0.08, 0.04), 0.8, {}),
    "Leaf": ((0.06, 0.25, 0.04), 0.5, {"Subsurface Weight": 0.3}),
    "Root": ((0.35, 0.25, 0.15), 0.85, {}),
    "MOSS": ((0.12, 0.3, 0.05), 0.9, {"Subsurface Weight": 0.2}),
    "CRYSTALS": ((0.6, 0.8, 1.0), 0.05, {"Transmission Weight": 0.9, "IOR": 1.55}),
    "MUSHROOMS": ((0.75, 0.55, 0.35), 0.6, {"Subsurface Weight": 0.3}),
    "THORNS": ((0.18, 0.12, 0.08), 0.6, {}),
    "BARNACLES": ((0.7, 0.68, 0.62), 0.7, {}),
    "FUR": ((0.35, 0.3, 0.2), 0.7, {}),
    "MOSS_CARPET": ((0.1, 0.28, 0.04), 0.95, {"Subsurface Weight": 0.2}),
    "ICE": ((0.8, 0.92, 1.0), 0.05, {"Transmission Weight": 0.85, "IOR": 1.31}),
    "SLIME": ((0.3, 0.7, 0.1), 0.1, {"Subsurface Weight": 0.5}),
    "RUST_CRUST": ((0.35, 0.12, 0.04), 0.95, {}),
    "SNOW": ((0.95, 0.96, 1.0), 0.6, {"Subsurface Weight": 0.4}),
}


def growth_of(ob):
    return dict(ob["afd_growth"]) if ob is not None and ob.get("afd_growth") else None


def material(key):
    name = f"Aether {key.replace('_', ' ').title()}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except AttributeError:
        pass
    col, rough, extra = MATS[key]
    m.diffuse_color = col + (1.0,)
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt else None
    if bsdf is not None:
        vals = {"Base Color": col + (1.0,), "Roughness": rough, "Subsurface Radius": (0.02, 0.02, 0.01)}
        vals.update(extra)
        for k, v in vals.items():
            s = bsdf.inputs.get(k)
            if s is not None:
                try:
                    s.default_value = v
                except (TypeError, ValueError):
                    pass
    return m


# --------------------------------------------------------------------------- node building helpers

class _B:
    """Small helper for building node trees by socket name (only enabled sockets are matched)."""

    def __init__(self, ng):
        self.ng = ng
        self.x = 0

    def node(self, idname, **props):
        n = self.ng.nodes.new(idname)
        n.location = (self.x, 0)
        self.x += 180
        for k, v in props.items():
            self.set(n, k, v)
        return n

    @staticmethod
    def set(n, prop, value):
        p = n.bl_rna.properties.get(prop)
        if p is None:
            print(f"Aether Fields: {n.bl_idname} has no '{prop}'")
            return
        if p.type == "ENUM":
            ids = [i.identifier for i in p.enum_items]
            for v in (value if isinstance(value, (tuple, list)) else (value,)):
                if v in ids:
                    setattr(n, prop, v)
                    return
            return
        setattr(n, prop, value)

    @staticmethod
    def _pick(socks, name, k):
        if isinstance(name, int):
            return [s for s in socks if s.enabled][name]
        for nm in (name if isinstance(name, tuple) else (name,)):
            found = [s for s in socks if s.name == nm and s.enabled]
            if len(found) > k:
                return found[k]
        raise IndexError(f"no enabled socket {name!r} on {socks[0].node.bl_idname if len(socks) else '?'}")

    @classmethod
    def i(cls, n, name, k=0):
        return cls._pick(n.inputs, name, k)

    @classmethod
    def o(cls, n, name=0, k=0):
        return cls._pick(n.outputs, name, k)

    def link(self, a, b):
        self.ng.links.new(a, b)

    def val(self, sock, v):
        sock.default_value = v
        return sock

    def math(self, op, a, b=None):
        n = self.node("ShaderNodeMath", operation=op)
        for k, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[k].default_value = x
            else:
                self.link(x, n.inputs[k])
        return n.outputs[0]

    def map(self, v, fmin, fmax, tmin=0.0, tmax=1.0, interp=None):
        n = self.node("ShaderNodeMapRange", clamp=True)
        if interp:
            self.set(n, "interpolation_type", interp)
        for name, x in (("Value", v), ("From Min", fmin), ("From Max", fmax), ("To Min", tmin), ("To Max", tmax)):
            s = self.i(n, name)
            if isinstance(x, (int, float)):
                s.default_value = x
            else:
                self.link(x, s)
        return self.o(n, "Result")

    def vscale(self, vec, f):
        n = self.node("ShaderNodeVectorMath", operation="SCALE")
        self.link(vec, n.inputs[0])
        s = self.i(n, "Scale")
        if isinstance(f, (int, float)):
            s.default_value = f
        else:
            self.link(f, s)
        return self.o(n, "Vector")

    def attr(self, name_sock_or_str):
        n = self.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
        s = self.i(n, "Name")
        if isinstance(name_sock_or_str, str):
            s.default_value = name_sock_or_str
        else:
            self.link(name_sock_or_str, s)
        return self.o(n, "Attribute")

    def rand(self, lo, hi, seed, k=0, vector=False):
        n = self.node("FunctionNodeRandomValue", data_type="FLOAT_VECTOR" if vector else "FLOAT")
        for name, x in (("Min", lo), ("Max", hi)):
            s = self.i(n, name)
            if isinstance(x, (int, float, tuple)):
                s.default_value = x
            else:
                self.link(x, s)
        sd = self.i(n, "Seed")
        if isinstance(seed, int):
            sd.default_value = seed + k
        else:
            self.link(self.math("ADD", seed, float(k)), sd)
        return self.o(n, "Value")

    def surface(self, obj_sock):
        n = self.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
        self.link(obj_sock, self.i(n, "Object"))
        return self.o(n, "Geometry")

    def transform(self, geo, t=(0, 0, 0), s=(1, 1, 1)):
        n = self.node("GeometryNodeTransform")
        self.link(geo, self.i(n, "Geometry"))
        self.i(n, "Translation").default_value = t
        self.i(n, "Scale").default_value = s
        return self.o(n, "Geometry")

    def set_mat(self, geo, mat):
        n = self.node("GeometryNodeSetMaterial")
        self.link(geo, self.i(n, "Geometry"))
        self.i(n, "Material").default_value = mat
        return self.o(n, "Geometry")

    def smooth(self, geo):
        n = self.node("GeometryNodeSetShadeSmooth")
        self.link(geo, self.i(n, ("Mesh", "Geometry")))
        return self.o(n, ("Mesh", "Geometry"))


def _tree(name, sockets):
    """New modifier node group with the given (name, type, default, min, max, description) inputs."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    try:
        ng.is_modifier = True
    except AttributeError:
        pass
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for nm, typ, d, lo, hi, desc in sockets:
        s = ng.interface.new_socket(nm, in_out="INPUT", socket_type=typ)
        s.description = desc
        if d is not None:
            s.default_value = d
        if lo is not None and hasattr(s, "min_value"):
            s.min_value = lo
        if hi is not None and hasattr(s, "max_value"):
            s.max_value = hi
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    b = _B(ng)
    gi = b.node("NodeGroupInput")
    go = b.node("NodeGroupOutput")
    return ng, b, gi, go


def _aligned_rotation(b, base_rot, tilt, seed):
    """base rotation (normal-aligned) turned randomly about its own axis and tilted by up to `tilt` radians."""
    e = b.node("ShaderNodeCombineXYZ")
    b.link(b.rand(b.math("MULTIPLY", tilt, -1.0), tilt, seed, 11), b.i(e, "X"))
    b.link(b.rand(b.math("MULTIPLY", tilt, -1.0), tilt, seed, 12), b.i(e, "Y"))
    b.link(b.rand(0.0, 2 * math.pi, seed, 13), b.i(e, "Z"))
    try:
        er = b.node("FunctionNodeEulerToRotation")
        b.link(b.o(e, "Vector"), b.i(er, "Euler"))
        rr = b.node("FunctionNodeRotateRotation", rotation_space="LOCAL")
        b.link(base_rot, b.i(rr, "Rotation"))
        b.link(b.o(er, "Rotation"), b.i(rr, "Rotate By"))
        return b.o(rr, "Rotation")
    except (RuntimeError, IndexError):
        return base_rot


# --------------------------------------------------------------------------- scatter

def _shape(b, style):
    if style == "MOSS":
        n = b.node("GeometryNodeMeshIcoSphere")
        b.i(n, "Radius").default_value = 1.0
        b.i(n, "Subdivisions").default_value = 2
        return b.transform(b.o(n, "Mesh"), (0, 0, 0.1), (1, 1, 0.5))
    if style == "CRYSTALS":
        n = b.node("GeometryNodeMeshCone")
        b.i(n, "Vertices").default_value = 6
        b.i(n, "Radius Top").default_value = 0.0
        b.i(n, "Radius Bottom").default_value = 0.22
        b.i(n, "Depth").default_value = 1.0
        return b.transform(b.o(n, "Mesh"), (0, 0, 0.4))
    if style == "MUSHROOMS":
        st = b.node("GeometryNodeMeshCylinder")
        b.i(st, "Vertices").default_value = 10
        b.i(st, "Radius").default_value = 0.07
        b.i(st, "Depth").default_value = 0.55
        cap = b.node("GeometryNodeMeshUVSphere")
        b.i(cap, "Segments").default_value = 16
        b.i(cap, "Rings").default_value = 8
        b.i(cap, "Radius").default_value = 0.3
        j = b.node("GeometryNodeJoinGeometry")
        b.link(b.transform(b.o(st, "Mesh"), (0, 0, 0.27)), b.i(j, "Geometry"))
        b.link(b.transform(b.o(cap, "Mesh"), (0, 0, 0.55), (1, 1, 0.45)), b.i(j, "Geometry"))
        return b.o(j, "Geometry")
    if style == "THORNS":
        n = b.node("GeometryNodeMeshCone")
        b.i(n, "Vertices").default_value = 8
        b.i(n, "Radius Top").default_value = 0.0
        b.i(n, "Radius Bottom").default_value = 0.13
        b.i(n, "Depth").default_value = 1.0
        return b.transform(b.o(n, "Mesh"), (0, 0, 0.45))
    if style == "BARNACLES":
        n = b.node("GeometryNodeMeshIcoSphere")
        b.i(n, "Radius").default_value = 1.0
        b.i(n, "Subdivisions").default_value = 1
        return b.transform(b.o(n, "Mesh"), (0, 0, 0.0), (1, 1, 0.55))
    n = b.node("GeometryNodeMeshCone")  # FUR
    b.i(n, "Vertices").default_value = 3
    b.i(n, "Radius Top").default_value = 0.0
    b.i(n, "Radius Bottom").default_value = 0.04
    b.i(n, "Depth").default_value = 1.0
    return b.transform(b.o(n, "Mesh"), (0, 0, 0.48))


def build_scatter(style):
    d = SCATTER[style][2]
    ng, b, gi, go = _tree(f"Aether Scatter {SCATTER[style][0]}", [
        ("Surface", "NodeSocketObject", None, None, None, "The object the field is on"),
        ("Attribute", "NodeSocketString", None, None, None, "Field attribute to follow"),
        ("Density", "NodeSocketFloat", d["density"], 0.0, 1e6, "Pieces per square metre where fully grown"),
        ("Size", "NodeSocketFloat", d["size"], 0.0, 10.0, "Size of each piece"),
        ("Size Random", "NodeSocketFloat", d["size_rand"], 0.0, 1.0, "Random size variation"),
        ("Threshold", "NodeSocketFloat", 0.15, 0.0, 1.0, "Field value where pieces start to appear"),
        ("Grow Range", "NodeSocketFloat", 0.6, 0.01, 1.0, "Field increase from appearing to full size"),
        ("Tilt", "NodeSocketFloat", d["tilt"], 0.0, 1.6, "Random lean away from the surface normal (radians)"),
        ("Seed", "NodeSocketInt", 0, 0, 100000, "Random layout"),
    ])
    g = b.o
    surf = b.surface(g(gi, "Surface"))
    a = b.attr(g(gi, "Attribute"))
    thr = g(gi, "Threshold")
    dens_f = b.map(a, b.math("SUBTRACT", thr, 0.02), b.math("ADD", thr, 0.02))
    dist = b.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM")
    b.link(surf, b.i(dist, "Mesh"))
    if any(s.name == "Density Factor" and s.enabled for s in dist.inputs):
        b.link(g(gi, "Density"), b.i(dist, "Density"))
        b.link(dens_f, b.i(dist, "Density Factor"))
    else:
        b.link(b.math("MULTIPLY", g(gi, "Density"), dens_f), b.i(dist, "Density"))
    b.link(g(gi, "Seed"), b.i(dist, "Seed"))
    a2 = b.attr(g(gi, "Attribute"))
    grow = b.map(a2, thr, b.math("ADD", thr, g(gi, "Grow Range")), interp=("SMOOTHSTEP", "LINEAR"))
    rs = b.rand(b.math("SUBTRACT", 1.0, g(gi, "Size Random")), b.math("ADD", 1.0, g(gi, "Size Random")),
                g(gi, "Seed"), 1)
    scale = b.math("MULTIPLY", b.math("MULTIPLY", g(gi, "Size"), grow), rs)
    rot = _aligned_rotation(b, b.o(dist, "Rotation"), g(gi, "Tilt"), g(gi, "Seed"))
    inst = b.node("GeometryNodeInstanceOnPoints")
    b.link(b.o(dist, "Points"), b.i(inst, "Points"))
    b.link(b.smooth(b.set_mat(_shape(b, style), material(style))), b.i(inst, "Instance"))
    b.link(rot, b.i(inst, "Rotation"))
    b.link(scale, b.i(inst, "Scale"))
    b.link(b.o(inst, "Instances"), go.inputs[0])
    return ng


# --------------------------------------------------------------------------- coating

def build_coating(style):
    d = COATING[style][2]
    ng, b, gi, go = _tree(f"Aether Coating {COATING[style][0]}", [
        ("Surface", "NodeSocketObject", None, None, None, "The object the field is on"),
        ("Attribute", "NodeSocketString", None, None, None, "Field attribute to follow"),
        ("Thickness", "NodeSocketFloat", d["thickness"], 0.0, 1.0, "Thickness where the field is full"),
        ("Threshold", "NodeSocketFloat", 0.3, 0.0, 1.0, "Field value where the coating's edge is"),
        ("Gap", "NodeSocketFloat", 0.0005, 0.0, 0.1, "Lift off the surface (avoids flicker)"),
        ("Lumpiness", "NodeSocketFloat", d["noise"], 0.0, 2.0, "Uneven thickness"),
        ("Lump Size", "NodeSocketFloat", d["noise_scale"], 0.1, 500.0, "Noise frequency (higher = finer lumps)"),
        ("Detail", "NodeSocketInt", 1, 0, 4, "Subdivide the surface first for a smoother edge (slower)"),
        ("Smooth", "NodeSocketInt", 3, 0, 50, "Blur the field on the skin for rounder edges"),
    ])
    g = b.o
    surf = b.surface(g(gi, "Surface"))
    sub = b.node("GeometryNodeSubdivideMesh")
    b.link(surf, b.i(sub, "Mesh"))
    b.link(g(gi, "Detail"), b.i(sub, "Level"))
    blur = b.node("GeometryNodeBlurAttribute", data_type="FLOAT")
    b.link(b.attr(g(gi, "Attribute")), b.i(blur, "Value"))
    b.link(g(gi, "Smooth"), b.i(blur, "Iterations"))
    st = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    b.link(b.o(sub, "Mesh"), b.i(st, "Geometry"))
    b.i(st, "Name").default_value = "afd_coat"
    b.link(b.o(blur, "Value"), b.i(st, "Value"))
    thr = g(gi, "Threshold")
    lo = b.math("MULTIPLY", thr, 0.5)
    dl = b.node("GeometryNodeDeleteGeometry", domain="FACE", mode="ALL")
    b.link(b.o(st, "Geometry"), b.i(dl, "Geometry"))
    cmp = b.node("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN")
    b.link(b.attr("afd_coat"), b.i(cmp, "A"))
    b.link(lo, b.i(cmp, "B"))
    b.link(b.o(cmp, "Result"), b.i(dl, "Selection"))
    # the skin sits Thickness * field above the surface and dips under it below Threshold, so its visible
    # edge follows the field's contour instead of the mesh faces
    pos = b.o(b.node("GeometryNodeInputPosition"), "Position")
    nz = b.node("ShaderNodeTexNoise")
    b.link(pos, b.i(nz, "Vector"))
    b.link(g(gi, "Lump Size"), b.i(nz, "Scale"))
    lump = b.math("ADD", 1.0, b.math("MULTIPLY", b.math("SUBTRACT", b.o(nz, ("Factor", "Fac")), 0.5),
                                     g(gi, "Lumpiness")))
    w = b.map(b.attr("afd_coat"), thr, 1.0, interp=("SMOOTHSTEP", "LINEAR"))
    up = b.math("MAXIMUM", b.math("MULTIPLY", b.math("MULTIPLY", g(gi, "Thickness"), w), lump), 0.0)
    below = b.math("SUBTRACT", 1.0, b.map(b.attr("afd_coat"), lo, thr))
    sink = b.math("MULTIPLY", below, b.math("ADD", b.math("MULTIPLY", g(gi, "Gap"), 4.0), 0.002))
    off = b.math("SUBTRACT", b.math("ADD", up, g(gi, "Gap")), sink)
    sp = b.node("GeometryNodeSetPosition")
    b.link(b.o(dl, "Geometry"), b.i(sp, "Geometry"))
    b.link(b.vscale(b.o(b.node("GeometryNodeInputNormal"), "Normal"), off), b.i(sp, "Offset"))
    out = b.set_mat(b.smooth(b.o(sp, "Geometry")), material(style))
    b.link(out, go.inputs[0])
    return ng


# --------------------------------------------------------------------------- vines

def build_vines(style):
    d = VINES[style][2]
    ng, b, gi, go = _tree(f"Aether Vines {VINES[style][0]}", [
        ("Surface", "NodeSocketObject", None, None, None, "The object the vines grow on (for leaf direction)"),
        ("Thickness", "NodeSocketFloat", 1.0, 0.0, 10.0, "Multiplies the solver's vine thickness"),
        ("Grow Frames", "NodeSocketFloat", 24.0, 1.0, 500.0, "Frames a new piece takes to thicken fully"),
        ("Leaves", "NodeSocketFloat", d["leaves"], 0.0, 1.0, "Share of leaf spots that get a leaf"),
        ("Leaf Size", "NodeSocketFloat", d["leaf_size"], 0.0, 1.0, "Leaf length"),
        ("Leaf Spacing", "NodeSocketFloat", 0.02, 0.002, 1.0, "Distance between leaf spots along a vine"),
        ("Seed", "NodeSocketInt", 0, 0, 100000, "Random leaves"),
    ])
    g = b.o
    m2c = b.node("GeometryNodeMeshToCurve")
    b.link(g(gi, "Geometry"), b.i(m2c, "Mesh"))
    frame = b.o(b.node("GeometryNodeInputSceneTime"), "Frame")
    age = b.math("SUBTRACT", frame, b.attr("birth"))
    dl = b.node("GeometryNodeDeleteGeometry", domain="POINT", mode="ALL")
    b.link(b.o(m2c, "Curve"), b.i(dl, "Geometry"))
    b.link(b.math("LESS_THAN", age, 0.0), b.i(dl, "Selection"))
    curve = b.o(dl, "Geometry")
    grow = b.map(b.math("SUBTRACT", frame, b.attr("birth")), 0.0, g(gi, "Grow Frames"), 0.2, 1.0)
    rad = b.math("MULTIPLY", b.math("MULTIPLY", b.attr("width"), g(gi, "Thickness")), grow)
    scr = b.node("GeometryNodeSetCurveRadius")
    b.link(curve, b.i(scr, "Curve"))
    b.link(rad, b.i(scr, "Radius"))
    prof = b.node("GeometryNodeCurvePrimitiveCircle")
    b.i(prof, "Resolution").default_value = 6
    b.i(prof, "Radius").default_value = 1.0
    c2m = b.node("GeometryNodeCurveToMesh")
    b.link(b.o(scr, "Curve"), b.i(c2m, "Curve"))
    b.link(b.o(prof, "Curve"), b.i(c2m, "Profile Curve"))
    fc = [s for s in c2m.inputs if s.name == "Fill Caps" and s.enabled]
    if fc:
        fc[0].default_value = True
    sc = [s for s in c2m.inputs if s.name == "Scale" and s.enabled]
    if sc:
        b.link(b.o(b.node("GeometryNodeInputRadius"), "Radius"), sc[0])
    stem_mat = material("Bark" if style == "IVY" else "Root")
    tubes = b.set_mat(b.smooth(b.o(c2m, "Mesh")), stem_mat)

    # leaves: spots along the grown curve, lying on the surface, unfolding as they age
    c2p = b.node("GeometryNodeCurveToPoints", mode="LENGTH")
    b.link(curve, b.i(c2p, "Curve"))
    b.link(g(gi, "Leaf Spacing"), b.i(c2p, "Length"))
    leaf_age = b.math("SUBTRACT", b.math("SUBTRACT", frame, b.attr("birth")), 4.0)
    surf = b.surface(g(gi, "Surface"))
    snn = b.node("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
    b.link(surf, b.i(snn, "Mesh"))
    b.link(b.o(b.node("GeometryNodeInputNormal"), "Normal"), b.i(snn, "Value"))
    al = b.node("FunctionNodeAlignRotationToVector", axis="Z")
    b.link(b.o(snn, "Value"), b.i(al, "Vector"))
    rot = _aligned_rotation(b, b.o(al, "Rotation"), 0.5, g(gi, "Seed"))
    keep = b.math("LESS_THAN", b.rand(0.0, 1.0, g(gi, "Seed"), 3), g(gi, "Leaves"))
    sel = b.math("MULTIPLY", keep, b.math("GREATER_THAN", leaf_age, 0.0))
    lscale = b.math("MULTIPLY", b.math("MULTIPLY", g(gi, "Leaf Size"),
                                       b.map(leaf_age, 0.0, g(gi, "Grow Frames"), interp=("SMOOTHSTEP", "LINEAR"))),
                    b.rand(0.6, 1.25, g(gi, "Seed"), 4))
    grid = b.node("GeometryNodeMeshGrid")
    b.i(grid, "Size X").default_value = 1.0
    b.i(grid, "Size Y").default_value = 0.6
    b.i(grid, "Vertices X").default_value = 7
    b.i(grid, "Vertices Y").default_value = 3
    # leaf outline: width follows sin along the length (pointed at both ends), cupped a little
    sep = b.node("ShaderNodeSeparateXYZ")
    b.link(b.o(b.node("GeometryNodeInputPosition"), "Position"), b.i(sep, "Vector"))
    px, py = b.o(sep, "X"), b.o(sep, "Y")
    width = b.math("POWER", b.math("SINE", b.math("MULTIPLY", b.math("ADD", px, 0.5), math.pi)), 0.7)
    cmb = b.node("ShaderNodeCombineXYZ")
    b.link(px, b.i(cmb, "X"))
    b.link(b.math("MULTIPLY", py, width), b.i(cmb, "Y"))
    b.link(b.math("MULTIPLY", b.math("MULTIPLY", py, py), 0.6), b.i(cmb, "Z"))
    shape = b.node("GeometryNodeSetPosition")
    b.link(b.o(grid, "Mesh"), b.i(shape, "Geometry"))
    b.link(b.o(cmb, "Vector"), b.i(shape, "Position"))
    leaf = b.set_mat(b.smooth(b.transform(b.o(shape, "Geometry"), (0.5, 0, 0.08))), material("Leaf"))
    inst = b.node("GeometryNodeInstanceOnPoints")
    b.link(b.o(c2p, "Points"), b.i(inst, "Points"))
    b.link(sel, b.i(inst, "Selection"))
    b.link(leaf, b.i(inst, "Instance"))
    b.link(rot, b.i(inst, "Rotation"))
    b.link(lscale, b.i(inst, "Scale"))
    j = b.node("GeometryNodeJoinGeometry")
    b.link(tubes, b.i(j, "Geometry"))
    b.link(b.o(inst, "Instances"), b.i(j, "Geometry"))
    b.link(b.o(j, "Geometry"), go.inputs[0])
    return ng


def _skeleton(me, paths):
    """Vine skeleton mesh: path points (lifted off the surface by their radius) joined parent -> child."""
    P, par = paths["P"], paths["parent"]
    W = paths["W"]
    if "N" in paths:
        P = P + paths["N"] * W[:, None] * 0.9
    me.clear_geometry()
    n = len(P)
    me.vertices.add(n)
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    kids = np.flatnonzero(par >= 0)
    me.edges.add(len(kids))
    me.edges.foreach_set("vertices", np.stack([par[kids], kids], 1).astype(np.int32).ravel())
    for name, vals in (("birth", paths["birth"]), ("width", W)):
        a = me.attributes.get(name) or me.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", vals.astype(np.float32))
    me.update()


# --------------------------------------------------------------------------- create / refresh

def _inputs(mod):
    return {s.name: s.identifier for s in mod.node_group.interface.items_tree
            if getattr(s, "in_out", "") == "INPUT" and s.item_type == "SOCKET"}


def _slot(mod, ident):
    """The input's struct with a `value` (5.x: mod.properties.inputs.<id>); None where inputs are ID properties."""
    props = getattr(mod, "properties", None)
    ins = getattr(props, "inputs", None) if props is not None else None
    s = getattr(ins, ident, None) if ins is not None else None
    return s if s is not None and hasattr(s, "value") else None


def set_input(mod, name, value):
    ident = _inputs(mod).get(name)
    if ident is None:
        return
    s = _slot(mod, ident)
    if s is not None:
        s.value = value
    else:
        mod[ident] = value


def get_input(mod, name):
    ident = _inputs(mod).get(name)
    if ident is None:
        return None
    s = _slot(mod, ident)
    return s.value if s is not None else mod.get(ident)


def draw_input(layout, mod, name, ident):
    s = _slot(mod, ident)
    if s is not None:
        layout.prop(s, "value", text=name)
    else:
        layout.prop(mod, f'["{ident}"]', text=name)


def create(context, surf, layer, kind, style):
    from . import bake
    labels = {"VINES": VINES, "SCATTER": SCATTER, "COATING": COATING}[kind]
    name = f"{surf.name} {labels[style][0].split(' (')[0]}"
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    coll = surf.users_collection[0] if surf.users_collection else context.scene.collection
    coll.objects.link(ob)
    ob.parent = surf
    ob.matrix_parent_inverse.identity()
    ob["afd_growth"] = {"surface": surf.name, "layer": layer.name, "kind": kind, "style": style}
    if kind == "VINES":
        paths = bake.load_paths(layer)
        if paths is None:
            raise RuntimeError("This layer has no paths: use a Vines or Branching layer (and bake it)")
        _skeleton(me, paths)
        ng = build_vines(style)
    elif kind == "SCATTER":
        ng = build_scatter(style)
    else:
        ng = build_coating(style)
    mod = ob.modifiers.new(MOD, "NODES")
    mod.node_group = ng
    set_input(mod, "Surface", surf)
    set_input(mod, "Attribute", bake.attr_name(layer))
    for m in {n.inputs["Material"].default_value for n in ng.nodes if n.bl_idname == "GeometryNodeSetMaterial"}:
        if m is not None and m.name not in me.materials:
            me.materials.append(m)
    ob.update_tag()
    return ob


def linked(surf, layer=None):
    out = []
    for o in bpy.data.objects:
        g = growth_of(o)
        if g is None:
            continue
        if o.parent == surf or g.get("surface") == surf.name:
            if layer is None or g.get("layer") == layer.name:
                out.append(o)
    return out


def refresh(surf, layer):
    """After a re-bake: new vine paths for this layer's vine objects."""
    from . import bake
    paths = None
    for o in linked(surf, layer):
        if growth_of(o).get("kind") != "VINES":
            continue
        if paths is None:
            paths = bake.load_paths(layer)
            if paths is None:
                return
        _skeleton(o.data, paths)


# --------------------------------------------------------------------------- operators + UI

class AFD_OT_grow(bpy.types.Operator):
    bl_idname = "aether_fields.grow"
    bl_label = "Grow Geometry"
    bl_description = "Grow real geometry from the active field layer (live with the frame)"
    bl_options = {"REGISTER", "UNDO"}

    kind: EnumProperty(items=[("VINES", "Vines", ""), ("SCATTER", "Scatter", ""), ("COATING", "Coating", "")])
    style: EnumProperty(items=[(k, v[0], "", v[1], i) for i, (k, v) in
                               enumerate(list(VINES.items()) + list(SCATTER.items()) + list(COATING.items()))])

    def execute(self, context):
        from . import bake
        surf = context.active_object
        layer = bake.active(surf) if surf is not None and surf.type == "MESH" else None
        if layer is None or not layer.cache:
            self.report({"WARNING"}, "Bake a field layer first")
            return {"CANCELLED"}
        try:
            ob = create(context, surf, layer, self.kind, self.style)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Grew {ob.name} from {layer.name}")
        return {"FINISHED"}


class AFD_OT_select(bpy.types.Operator):
    bl_idname = "aether_fields.select"
    bl_label = "Select"
    bl_description = "Select this object"
    name: bpy.props.StringProperty()

    def execute(self, context):
        ob = bpy.data.objects.get(self.name)
        if ob is None:
            return {"CANCELLED"}
        for o in context.selected_objects:
            o.select_set(False)
        ob.hide_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        return {"FINISHED"}


class AFD_MT_scatter(bpy.types.Menu):
    bl_label = "Scatter"
    bl_idname = "AFD_MT_scatter"

    def draw(self, context):
        for k, v in SCATTER.items():
            op = self.layout.operator("aether_fields.grow", text=v[0], icon=v[1])
            op.kind, op.style = "SCATTER", k


class AFD_MT_coating(bpy.types.Menu):
    bl_label = "Coating"
    bl_idname = "AFD_MT_coating"

    def draw(self, context):
        for k, v in COATING.items():
            op = self.layout.operator("aether_fields.grow", text=v[0], icon=v[1])
            op.kind, op.style = "COATING", k


def draw(layout, context, surf, layer):
    from . import solvers
    if not layer.cache:
        layout.label(text="Bake the layer to grow geometry", icon="INFO")
        return
    if layer.solver in solvers.PATHS:
        r = layout.row(align=True)
        for k, v in VINES.items():
            op = r.operator("aether_fields.grow", text=v[0].split(" (")[0], icon=v[1])
            op.kind, op.style = "VINES", k
    r = layout.row(align=True)
    r.menu("AFD_MT_scatter", icon="OUTLINER_OB_POINTCLOUD")
    r.menu("AFD_MT_coating", icon="MOD_SOLIDIFY")
    for o in linked(surf, layer):
        row = layout.row(align=True)
        row.operator("aether_fields.select", text=o.name, icon="OUTLINER_OB_MESH", emboss=False).name = o.name
        row.prop(o, "hide_viewport", text="", emboss=False)


def draw_growth(layout, ob):
    g = growth_of(ob)
    mod = ob.modifiers.get(MOD)
    layout.label(text=f"Grown from {g.get('surface')} · {g.get('layer')}", icon="OUTLINER_OB_CURVES")
    if ob.parent is not None:
        layout.operator("aether_fields.select", text="Select Surface", icon="RESTRICT_SELECT_OFF").name = ob.parent.name
    if mod is None or mod.node_group is None:
        layout.label(text="Growth modifier missing", icon="ERROR")
        return
    col = layout.column(align=True)
    for nm, ident in _inputs(mod).items():
        if nm in ("Geometry",):
            continue
        try:
            draw_input(col, mod, nm, ident)
        except TypeError:
            pass


CLASSES = (AFD_OT_grow, AFD_OT_select, AFD_MT_scatter, AFD_MT_coating)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
