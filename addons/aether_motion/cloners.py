"""Cloner node groups: generate points, instance a shape collection, tag Motion attributes.

Every cloner writes these instance attributes, which effectors and shaders read:
  mg_id    stable per-clone id (particles keep theirs for life)
  mg_rand  0..1 random per clone
  mg_color base colour (effectors blend into it)
  mg_age   0..1 normalised particle age (0 for static cloners)
"""

import math

from .nodes import G

TAU = 2.0 * math.pi


def _common_inputs(g, shapes=True):
    c = {}
    if shapes:
        c["shapes"] = g.inp("Shapes", "Collection")
        c["pick"] = g.inp("Pick Random Shape", "Bool", True)
    c.update(
        size=g.inp("Clone Size", "Float", 1.0, 0.0),
        color=g.inp("Color", "Color", (0.9, 0.9, 0.9, 1.0)),
        hue=g.inp("Random Hue", "Float", 0.0, 0.0, 1.0, subtype="FACTOR"),
        seed=g.inp("Seed", "Int", 0),
        glow=g.inp("Glow", "Float", 0.0, 0.0, 100.0, desc="Emission strength in the clone's current colour"),
    )
    return c


def _instance(g, c, points, rotation=None, scale=None, age=None):
    """Instance shapes on points (which carry mg_id) and tag attributes."""
    ident = g.attr("mg_id", "INT")
    coll = g.n("GeometryNodeCollectionInfo", ins={"Collection": c["shapes"], "Separate Children": True,
                                                   "Reset Children": True})
    pick_idx = g.rand("INT", 0, 9973, c["seed"], ident)
    sc = c["size"] if scale is None else scale
    ins = {"Points": points, "Instance": g.o(coll), "Pick Instance": c["pick"], "Instance Index": pick_idx,
           "Scale": sc}
    if rotation is not None:
        ins["Rotation"] = rotation
    inst = g.o(g.n("GeometryNodeInstanceOnPoints", ins=ins))
    return _tag(g, c, inst, age)


def _tag(g, c, inst, age=None):
    """Write mg_rand / mg_color / mg_glow / mg_age on instances that already carry mg_id."""
    ident_i = g.attr("mg_id", "INT")
    r = g.rand("FLOAT", 0.0, 1.0, g.m("ADD", c["seed"], 7.0), ident_i)
    inst = g.store(inst, "mg_rand", "FLOAT", "INSTANCE", r)
    hsv = g.n("FunctionNodeCombineColor", mode="HSV")
    g.set(hsv, 0, g.attr("mg_rand", "FLOAT"))
    g.set(hsv, 1, 0.75)
    g.set(hsv, 2, 0.92)
    mix = g.n("ShaderNodeMix", data_type="RGBA", ins={"Factor": c["hue"], "A": c["color"], "B": g.o(hsv)})
    inst = g.store(inst, "mg_color", "FLOAT_COLOR", "INSTANCE", g.o(mix, "Result"))
    inst = g.store(inst, "mg_glow", "FLOAT", "INSTANCE", c["glow"])
    if age is None:
        inst = g.store(inst, "mg_age", "FLOAT", "INSTANCE", 0.0)
    return inst


def _tag_ids(g, points, ident=None):
    if ident is None:
        ident = g.o(g.n("GeometryNodeInputIndex"))
    return g.store(points, "mg_id", "INT", "POINT", ident)


# --------------------------------------------------------------------------- static cloners

def grid():
    g = G("MG Grid Cloner")
    nx = g.inp("Count X", "Int", 10, 1)
    ny = g.inp("Count Y", "Int", 10, 1)
    nz = g.inp("Count Z", "Int", 1, 1)
    sp = g.inp("Spacing", "Vector", (0.25, 0.25, 0.25), subtype="TRANSLATION")
    c = _common_inputs(g)
    nxy = g.m("MULTIPLY", nx, ny)
    count = g.m("MULTIPLY", nxy, nz)
    idx = g.o(g.n("GeometryNodeInputIndex"))
    ix = g.m("FLOORED_MODULO", idx, nx)
    iy = g.m("FLOORED_MODULO", g.m("FLOOR", g.m("DIVIDE", idx, nx)), ny)
    iz = g.m("FLOOR", g.m("DIVIDE", idx, nxy))
    half = g.vec("SCALE", g.vec("SUBTRACT", g.xyz(nx, ny, nz), g.xyz(1, 1, 1)), scale=0.5)
    cell = g.vec("SUBTRACT", g.xyz(ix, iy, iz), half)
    pos = g.vec("MULTIPLY", cell, sp)
    pts = g.o(g.n("GeometryNodePoints", ins={"Count": count, "Position": pos}))
    g.output(_instance(g, c, _tag_ids(g, pts)))
    return g.t


def linear():
    g = G("MG Linear Cloner")
    cnt = g.inp("Count", "Int", 12, 1)
    off = g.inp("Offset", "Vector", (0.25, 0.0, 0.0), subtype="TRANSLATION")
    rstep = g.inp("Rotation Step", "Vector", (0.0, 0.0, 0.0), subtype="EULER")
    sstep = g.inp("Scale Step", "Float", 0.0, -1.0, 1.0)
    c = _common_inputs(g)
    idx = g.o(g.n("GeometryNodeInputIndex"))
    pos = g.vec("SCALE", off, scale=idx)
    rot = g.o(g.n("FunctionNodeEulerToRotation", ins={"Euler": g.vec("SCALE", rstep, scale=idx)}))
    sc = g.m("MULTIPLY", c["size"], g.m("MAXIMUM", g.m("MULTIPLY_ADD", sstep, idx, 1.0), 0.0))
    pts = g.o(g.n("GeometryNodePoints", ins={"Count": cnt, "Position": pos}))
    g.output(_instance(g, c, _tag_ids(g, pts), rot, sc))
    return g.t


def radial():
    g = G("MG Radial Cloner")
    cnt = g.inp("Count", "Int", 24, 1)
    rad = g.inp("Radius", "Float", 1.0, 0.0, subtype="DISTANCE")
    arc = g.inp("Arc", "Float", TAU, 0.0, 10.0 * TAU, subtype="ANGLE",
                desc="Total sweep; more than 360° makes a spiral")
    align = g.inp("Align", "Bool", True)
    c = _common_inputs(g)
    idx = g.o(g.n("GeometryNodeInputIndex"))
    a = g.m("MULTIPLY", idx, g.m("DIVIDE", arc, cnt))
    pos = g.xyz(g.m("MULTIPLY", rad, g.m("COSINE", a)), g.m("MULTIPLY", rad, g.m("SINE", a)), 0.0)
    ang = g.m("MULTIPLY", a, align)
    rot = g.o(g.n("FunctionNodeEulerToRotation", ins={"Euler": g.xyz(0.0, 0.0, ang)}))
    pts = g.o(g.n("GeometryNodePoints", ins={"Count": cnt, "Position": pos}))
    g.output(_instance(g, c, _tag_ids(g, pts), rot))
    return g.t


def object_surface():
    g = G("MG Object Cloner")
    tgt = g.inp("Target", "Object")
    dens = g.inp("Density (per m²)", "Float", 100.0, 0.0)
    verts = g.inp("Use Vertices", "Bool", False)
    align = g.inp("Align to Normal", "Bool", True)
    c = _common_inputs(g)
    info = g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": tgt})
    mesh = g.o(info, "Geometry")
    dist = g.n("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM",
               ins={"Mesh": mesh, "Density": dens, "Seed": c["seed"]})
    face_rot = g.o(dist, "Rotation")
    surf = g.store(g.o(dist, "Points"), "mg_rot", "QUATERNION", "POINT", face_rot)
    vpts = g.o(g.n("GeometryNodeMeshToPoints", mode="VERTICES", ins={"Mesh": mesh}))
    nrm = g.o(g.n("GeometryNodeInputNormal"))
    vrot = g.o(g.n("FunctionNodeAlignRotationToVector", axis="Z", ins={"Vector": nrm}))
    vpts = g.store(vpts, "mg_rot", "QUATERNION", "POINT", vrot)
    pts = g.switch("GEOMETRY", verts, surf, vpts)
    rot = g.switch("ROTATION", align, g.o(g.n("FunctionNodeInputRotation")), g.attr("mg_rot", "QUATERNION"))
    g.output(_instance(g, c, _tag_ids(g, pts), rot))
    return g.t


def spline():
    g = G("MG Spline Cloner")
    crv = g.inp("Curve", "Object")
    cnt = g.inp("Count", "Int", 60, 1)
    align = g.inp("Align to Curve", "Bool", True)
    c = _common_inputs(g)
    info = g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": crv})
    ctp = g.n("GeometryNodeCurveToPoints", mode="COUNT", ins={"Curve": g.o(info, "Geometry"), "Count": cnt})
    pts = g.store(g.o(ctp, "Points"), "mg_rot", "QUATERNION", "POINT", g.o(ctp, "Rotation"))
    rot = g.switch("ROTATION", align, g.o(g.n("FunctionNodeInputRotation")), g.attr("mg_rot", "QUATERNION"))
    g.output(_instance(g, c, _tag_ids(g, pts), rot))
    return g.t


# --------------------------------------------------------------------------- particles

def particles():
    """Simulation-zone emitter in SI units; clones ride the particles."""
    g = G("MG Particle Emitter")
    emitter = g.inp("Emitter", "Object")
    rate = g.inp("Rate (per s)", "Float", 200.0, 0.0)
    life = g.inp("Lifetime (s)", "Float", 2.0, 0.01)
    speed = g.inp("Speed (m/s)", "Float", 3.0, 0.0)
    speed_r = g.inp("Speed Random", "Float", 0.3, 0.0, 1.0, subtype="FACTOR")
    direction = g.inp("Direction", "Vector", (0.0, 0.0, 1.0))
    nfac = g.inp("Normal Factor", "Float", 1.0, 0.0, 1.0, subtype="FACTOR")
    spread = g.inp("Spread", "Float", 0.15, 0.0, 2.0)
    grav = g.inp("Gravity (m/s²)", "Vector", (0.0, 0.0, -9.81), subtype="ACCELERATION")
    drag = g.inp("Drag (1/s)", "Float", 0.1, 0.0)
    use_floor = g.inp("Floor", "Bool", True)
    floor_z = g.inp("Floor Height", "Float", 0.0, subtype="DISTANCE")
    bounce = g.inp("Bounce", "Float", 0.35, 0.0, 1.0, subtype="FACTOR")
    spin = g.inp("Spin (rad/s)", "Float", 4.0, 0.0)
    align_v = g.inp("Align to Velocity", "Bool", False)
    size_r = g.inp("Size Random", "Float", 0.4, 0.0, 1.0, subtype="FACTOR")
    c = _common_inputs(g)

    sim_in = g.n("GeometryNodeSimulationInput")
    sim_out = g.n("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    dt = g.o(sim_in, "Delta Time")
    prev = g.o(sim_in, "Geometry")

    # integrate existing particles
    vel = g.attr("vel", "FLOAT_VECTOR")
    vel = g.vec("ADD", vel, g.vec("SCALE", grav, scale=dt))
    vel = g.vec("SCALE", vel, scale=g.m("MAXIMUM", g.m("SUBTRACT", 1.0, g.m("MULTIPLY", drag, dt)), 0.0))
    p = g.store(prev, "vel", "FLOAT_VECTOR", "POINT", vel)
    p = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": p,
                                                 "Offset": g.vec("SCALE", g.attr("vel", "FLOAT_VECTOR"), scale=dt)}))
    p = g.store(p, "age", "FLOAT", "POINT", g.m("ADD", g.attr("age", "FLOAT"), dt))
    pos = g.o(g.n("GeometryNodeInputPosition"))
    ps = g.sep(pos)
    below = g.o(g.n("FunctionNodeBooleanMath", operation="AND",
                    ins={0: use_floor, 1: g.compare("FLOAT", "LESS_THAN", g.o(ps, "Z"), floor_z)}))
    v = g.attr("vel", "FLOAT_VECTOR")
    vs = g.sep(v)
    vz_up = g.m("MULTIPLY", g.m("ABSOLUTE", g.o(vs, "Z")), bounce)
    fr = 0.8
    v_b = g.xyz(g.m("MULTIPLY", g.o(vs, "X"), fr), g.m("MULTIPLY", g.o(vs, "Y"), fr), vz_up)
    p = g.store(p, "vel", "FLOAT_VECTOR", "POINT", v_b, sel=below)
    ps2 = g.sep(g.o(g.n("GeometryNodeInputPosition")))
    p = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": p, "Selection": below,
                                                 "Position": g.xyz(g.o(ps2, "X"), g.o(ps2, "Y"), floor_z)}))
    dead = g.compare("FLOAT", "GREATER_THAN", g.attr("age", "FLOAT"), life)
    p = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT", ins={"Geometry": p, "Selection": dead}))

    # emit new particles this step
    info = g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": emitter})
    mesh = g.o(info, "Geometry")
    area = g.o(g.n("GeometryNodeAttributeStatistic", data_type="FLOAT", domain="FACE",
                   ins={"Geometry": mesh, "Attribute": g.o(g.n("GeometryNodeInputMeshFaceArea"))}), "Sum")
    dens = g.m("DIVIDE", g.m("MULTIPLY", rate, dt), g.m("MAXIMUM", area, 1e-6))
    frame = g.o(g.time(), "Frame")
    seed_f = g.m("ADD", g.m("MULTIPLY", c["seed"], 7919.0), g.m("MULTIPLY", frame, 13.0))
    dist = g.n("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM",
               ins={"Mesh": mesh, "Density": dens, "Seed": seed_f})
    new = g.o(dist, "Points")
    nrm = g.o(dist, "Normal")
    new = g.store(new, "nrm", "FLOAT_VECTOR", "POINT", nrm)
    idx = g.o(g.n("GeometryNodeInputIndex"))
    jitter = g.rand("FLOAT_VECTOR", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), seed_f, idx)
    base_dir = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": nfac, "A": direction,
                                                                  "B": g.attr("nrm", "FLOAT_VECTOR")}, ), "Result")
    d = g.vec("NORMALIZE", g.vec("ADD", g.vec("NORMALIZE", base_dir), g.vec("SCALE", jitter, scale=spread)))
    sp = g.m("MULTIPLY", speed, g.m("ADD", 1.0, g.m("MULTIPLY", speed_r,
                                                    g.rand("FLOAT", -1.0, 1.0, g.m("ADD", seed_f, 1.0), idx))))
    v0 = g.vec("SCALE", d, scale=sp)
    new = g.store(new, "vel", "FLOAT_VECTOR", "POINT", v0)
    age0 = g.rand("FLOAT", 0.0, 1.0, g.m("ADD", seed_f, 2.0), idx)
    age0 = g.m("MULTIPLY", age0, dt)
    new = g.store(new, "age", "FLOAT", "POINT", age0)
    new = g.o(g.n("GeometryNodeSetPosition", ins={
        "Geometry": new, "Offset": g.vec("SCALE", g.attr("vel", "FLOAT_VECTOR"), scale=g.attr("age", "FLOAT"))}))
    pid = g.rand("INT", 0, 1 << 30, g.m("ADD", seed_f, 3.0), idx)
    new = g.store(new, "mg_id", "INT", "POINT", pid)
    sz = g.m("ADD", 1.0, g.m("MULTIPLY", size_r, g.rand("FLOAT", -1.0, 1.0, g.m("ADD", seed_f, 4.0), idx)))
    new = g.store(new, "size", "FLOAT", "POINT", sz)
    joined = g.n("GeometryNodeJoinGeometry")
    g.t.links.new(p, joined.inputs[0])
    g.t.links.new(new, joined.inputs[0])
    g.t.links.new(g.o(joined), g.sock(sim_out, "Geometry"))
    parts = g.o(sim_out, "Geometry")

    # clones on particles
    a = g.m("DIVIDE", g.attr("age", "FLOAT"), life, clamp=True)
    env = g.m("MULTIPLY", g.smooth(a, 0.0, 0.08), g.smooth(a, 1.0, 0.8))
    scale = g.m("MULTIPLY", g.m("MULTIPLY", c["size"], g.attr("size", "FLOAT")), env)
    ident = g.attr("mg_id", "INT")
    rv = g.rand("FLOAT_VECTOR", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), g.m("ADD", c["seed"], 11.0), ident)
    eul = g.vec("ADD", g.vec("SCALE", rv, scale=math.pi), g.vec("SCALE", rv, scale=g.m(
        "MULTIPLY", spin, g.attr("age", "FLOAT"))))
    rot = g.o(g.n("FunctionNodeEulerToRotation", ins={"Euler": eul}))
    rot = g.o(g.n("FunctionNodeAlignRotationToVector", axis="Z",
                  ins={"Rotation": rot, "Factor": align_v, "Vector": g.attr("vel", "FLOAT_VECTOR")}))
    parts = g.store(parts, "mg_agen", "FLOAT", "POINT", a)
    inst = _instance(g, c, parts, rot, scale, age=True)
    inst = g.store(inst, "mg_age", "FLOAT", "INSTANCE", g.attr("mg_agen", "FLOAT"))
    g.output(inst)
    return g.t


# --------------------------------------------------------------------------- text & fracture

def _clone_material():
    import bpy
    return bpy.data.materials.get("MG_Clone")


def text():
    """One clone per character, pivoting at the glyph's midpoint (spaces make no clone)."""
    g = G("MG Text Cloner")
    txt = g.inp("Text", "String", "AETHER")
    font = g.inp("Font", "Font")
    size = g.inp("Text Size (m)", "Float", 0.5, 0.001, subtype="DISTANCE")
    depth = g.inp("Depth (m)", "Float", 0.06, 0.0, subtype="DISTANCE")
    cs = g.inp("Character Spacing", "Float", 1.0, 0.0)
    ws = g.inp("Word Spacing", "Float", 1.0, 0.0)
    ls = g.inp("Line Spacing", "Float", 1.0, 0.0)
    c = _common_inputs(g, shapes=False)
    s2c = g.n("GeometryNodeStringToCurves", ins={
        "String": txt, "Font": font, "Size": size, "Character Spacing": cs, "Word Spacing": ws,
        "Line Spacing": ls, "Align X": "Center", "Align Y": "Middle"})
    inst = g.o(s2c, "Curve Instances")
    ctr = g.vec("ADD", g.o(g.n("GeometryNodeInputPosition")), g.o(s2c, "Pivot Point"))
    centers = g.o(g.n("GeometryNodeInstancesToPoints", ins={"Instances": inst, "Position": ctr}))
    inst = g.store(inst, "mg_id", "INT", "INSTANCE", g.o(g.n("GeometryNodeInputIndex")))
    fill = g.o(g.n("GeometryNodeFillCurve", ins={"Curve": inst}))
    ext = g.o(g.n("GeometryNodeExtrudeMesh", mode="FACES", ins={"Mesh": fill, "Offset": (0.0, 0.0, 1.0),
                                                                "Offset Scale": depth}))
    join = g.n("GeometryNodeJoinGeometry")
    g.t.links.new(ext, join.inputs[0])
    g.t.links.new(g.o(g.n("GeometryNodeFlipFaces", ins={"Mesh": fill})), join.inputs[0])
    mesh = g.o(g.n("GeometryNodeRealizeInstances", ins={"Geometry": g.o(join)}))

    def center_of(ident):
        return g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT", ins={
            "Geometry": centers, "Value": g.o(g.n("GeometryNodeInputPosition")), "Index": ident}))

    off = g.vec("SUBTRACT", g.xyz(0.0, 0.0, g.m("MULTIPLY", depth, -0.5)), center_of(g.attr("mg_id", "INT")))
    mesh = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": mesh, "Offset": off}))
    mat = _clone_material()
    if mat is not None:
        mesh = g.o(g.n("GeometryNodeSetMaterial", ins={"Geometry": mesh, "Material": mat}))
    split = g.n("GeometryNodeSplitToInstances", domain="FACE",
                ins={"Geometry": mesh, "Group ID": g.attr("mg_id", "INT")})
    chars = g.store(g.o(split, "Instances"), "mg_id", "INT", "INSTANCE", g.o(split, "Group ID"))
    chars = g.o(g.n("GeometryNodeTranslateInstances", ins={
        "Instances": chars, "Translation": center_of(g.attr("mg_id", "INT")), "Local Space": False}))
    chars = g.o(g.n("GeometryNodeScaleInstances", ins={"Instances": chars, "Scale": c["size"]}))
    g.output(_tag(g, c, chars))
    return g.t


def fracture():
    """Voronoi pieces (child objects with origins at their centroids) as clones."""
    g = G("MG Fracture Cloner")
    pieces = g.inp("Pieces", "Collection")
    core_col = g.inp("Core Color", "Color", (1.0, 0.3, 0.05, 1.0), desc="Emission of the cut (inner) faces")
    core = g.inp("Core Glow", "Float", 0.0, 0.0, 100.0, desc="Inner faces only: hidden until the object breaks")
    c = _common_inputs(g, shapes=False)
    info = g.n("GeometryNodeCollectionInfo", transform_space="RELATIVE",
               ins={"Collection": pieces, "Separate Children": True, "Reset Children": False})
    inst = g.store(g.o(info), "mg_id", "INT", "INSTANCE", g.o(g.n("GeometryNodeInputIndex")))
    inst = g.store(inst, "mg_core", "FLOAT", "INSTANCE", core)
    inst = g.store(inst, "mg_core_col", "FLOAT_COLOR", "INSTANCE", core_col)
    inst = g.o(g.n("GeometryNodeScaleInstances", ins={"Instances": inst, "Scale": c["size"]}))
    g.output(_tag(g, c, inst))
    return g.t


BUILDERS = {
    "GRID": grid, "LINEAR": linear, "RADIAL": radial, "OBJECT": object_surface,
    "SPLINE": spline, "PARTICLES": particles, "TEXT": text, "FRACTURE": fracture,
}
