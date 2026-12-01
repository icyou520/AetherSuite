"""Effector node groups (procedural motion effectors and modifiers) with gizmo falloffs.

Each effector is its own modifier stacked after a cloner. A falloff gizmo (an Empty)
defines the weight: sphere / box use the empty's unit radius, linear wipes across
its local Z = 0 plane. Scale the empty to resize the falloff.
"""

import math

from .nodes import G

TAU = 2.0 * math.pi


def _falloff(g, t):
    use = g.inp("Use Falloff", "Bool", False)
    obj = g.inp("Falloff", "Object")
    shape = g.inp("Falloff Shape", "Int", 0, 0, 2, desc="0 Sphere · 1 Box · 2 Linear wipe (local -Z is inside)")
    soft = g.inp("Softness", "Float", 0.5, 0.0, 1.0, subtype="FACTOR")
    inv = g.inp("Invert", "Bool", False)
    strength = g.inp("Strength", "Float", 1.0, 0.0, 10.0, subtype="FACTOR")
    info = g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": obj})
    invm = g.o(g.n("FunctionNodeInvertMatrix", ins={"Matrix": g.o(info, "Transform")}), "Matrix")
    local = g.o(g.n("FunctionNodeTransformPoint", ins={"Vector": t, "Transform": invm}))
    d_sph = g.val("LENGTH", local)
    a = g.sep(g.vec("ABSOLUTE", local))
    d_box = g.m("MAXIMUM", g.m("MAXIMUM", g.o(a, "X"), g.o(a, "Y")), g.o(a, "Z"))
    d_lin = g.m("ADD", g.o(g.sep(local), "Z"), 1.0)
    d = g.switch("FLOAT", g.compare("INT", "EQUAL", shape, 1), d_sph, d_box)
    d = g.switch("FLOAT", g.compare("INT", "EQUAL", shape, 2), d, d_lin)
    w = g.smooth(d, 1.0, g.m("SUBTRACT", 1.0, g.m("MAXIMUM", soft, 1e-3)))
    w = g.switch("FLOAT", use, 1.0, w)
    w = g.switch("FLOAT", inv, w, g.m("SUBTRACT", 1.0, w))
    return g.m("MULTIPLY", w, strength)


def _transform(g):
    it = g.o(g.n("GeometryNodeInstanceTransform"))
    st = g.n("FunctionNodeSeparateTransform", ins={"Transform": it})
    return g.o(st, "Translation"), g.o(st, "Rotation"), g.o(st, "Scale")


def _params(g):
    return dict(
        pos=g.inp("Position", "Vector", (0.0, 0.0, 0.0), subtype="TRANSLATION"),
        rot=g.inp("Rotation", "Vector", (0.0, 0.0, 0.0), subtype="EULER"),
        scl=g.inp("Scale", "Vector", (0.0, 0.0, 0.0)),
        uni=g.inp("Uniform Scale", "Float", 0.0, -1.0, 10.0),
        col=g.inp("Color", "Color", (1.0, 0.35, 0.1, 1.0)),
        colmix=g.inp("Color Mix", "Float", 0.0, 0.0, 1.0, subtype="FACTOR"),
        glow=g.inp("Glow", "Float", 0.0, -100.0, 100.0, desc="Emission added to the clone (negative dims it)"),
    )


def _apply(g, geo, P, t, r, s, w, fv, fs, fc, color=None):
    """t' = t + P·fv·w,  r' = r ∘ euler(R·fv·w),  s' = s·max(1 + (S + U)·fs·w, 0),  glow' = glow + G·fc·w."""
    off = g.vec("SCALE", g.vec("MULTIPLY", P["pos"], fv), scale=w)
    t2 = g.vec("ADD", t, off)
    reul = g.vec("SCALE", g.vec("MULTIPLY", P["rot"], fv), scale=w)
    rby = g.o(g.n("FunctionNodeEulerToRotation", ins={"Euler": reul}))
    r2 = g.o(g.n("FunctionNodeRotateRotation", rotation_space="LOCAL", ins={"Rotation": r, "Rotate By": rby}))
    k = g.m("MULTIPLY", fs, w)
    sv = g.vec("ADD", P["scl"], g.xyz(P["uni"], P["uni"], P["uni"]))
    fac = g.vec("MAXIMUM", g.vec("ADD", g.xyz(1.0, 1.0, 1.0), g.vec("SCALE", sv, scale=k)), g.xyz(0, 0, 0))
    s2 = g.vec("MULTIPLY", s, fac)
    m = g.o(g.n("FunctionNodeCombineTransform", ins={"Translation": t2, "Rotation": r2, "Scale": s2}))
    geo = g.o(g.n("GeometryNodeSetInstanceTransform", ins={"Instances": geo, "Transform": m}))
    cf = g.m("MULTIPLY", g.m("MULTIPLY", w, fc), P["colmix"], clamp=True)
    mix = g.n("ShaderNodeMix", data_type="RGBA",
              ins={"Factor": cf, "A": g.attr("mg_color", "FLOAT_COLOR"), "B": P["col"] if color is None else color})
    geo = g.store(geo, "mg_color", "FLOAT_COLOR", "INSTANCE", g.o(mix, "Result"))
    glow = g.m("MAXIMUM", g.m("ADD", g.attr("mg_glow", "FLOAT"), g.m("MULTIPLY", g.m("MULTIPLY", w, fc), P["glow"])),
               0.0)
    return g.store(geo, "mg_glow", "FLOAT", "INSTANCE", glow)


def _std(name, field_fn):
    """field_fn(g, t) -> (fv, fs, fc) or (fv, fs, fc, color) where color replaces the Color input."""
    g = G(name)
    P = _params(g)
    t, r, s = _transform(g)
    w = _falloff(g, t)
    res = field_fn(g, t)
    g.output(_apply(g, g.geo_in, P, t, r, s, w, *res))
    return g.t


# --------------------------------------------------------------------------- field shapes

def _plain(g, t):
    return g.xyz(1.0, 1.0, 1.0), 1.0, 1.0


def _random(g, t):
    seed = g.inp("Seed", "Int", 1)
    ident = g.attr("mg_id", "INT")
    fv = g.rand("FLOAT_VECTOR", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), seed, ident)
    fs = g.rand("FLOAT", -1.0, 1.0, g.m("ADD", seed, 1.0), ident)
    fc = g.rand("FLOAT", 0.0, 1.0, g.m("ADD", seed, 2.0), ident)
    return fv, fs, fc


def _noise(g, t):
    size = g.inp("Noise Size (m)", "Float", 0.8, 0.001, subtype="DISTANCE")
    speed = g.inp("Speed (m/s)", "Float", 0.3, subtype="VELOCITY")
    detail = g.inp("Detail", "Float", 2.0, 0.0, 15.0)
    sec = g.o(g.time(), "Seconds")
    p = g.vec("ADD", t, g.xyz(0.0, 0.0, g.m("MULTIPLY", sec, speed)))
    p = g.vec("SCALE", p, scale=g.m("DIVIDE", 1.0, size))
    nz = g.n("ShaderNodeTexNoise", noise_dimensions="3D", ins={"Vector": p, "Scale": 1.0, "Detail": detail})
    col = g.o(nz, "Color")
    fv = g.vec("SCALE", g.vec("SUBTRACT", col, g.xyz(0.5, 0.5, 0.5)), scale=3.0)
    fac = g.o(nz, "Factor")
    fs = g.m("MULTIPLY", g.m("SUBTRACT", fac, 0.5), 3.0)
    fc = g.smooth(fac, 0.3, 0.7)
    return fv, fs, fc


def _wave(g, t):
    wl = g.inp("Wavelength (m)", "Float", 1.0, 0.001, subtype="DISTANCE")
    hz = g.inp("Frequency (Hz)", "Float", 0.5)
    dirv = g.inp("Direction", "Vector", (1.0, 0.0, 0.0))
    radial = g.inp("Radial", "Bool", False)
    sec = g.o(g.time(), "Seconds")
    lin = g.val("DOT_PRODUCT", t, g.vec("NORMALIZE", dirv))
    ts = g.sep(t)
    rad = g.val("LENGTH", g.xyz(g.o(ts, "X"), g.o(ts, "Y"), 0.0))
    dist = g.switch("FLOAT", radial, lin, rad)
    ph = g.m("SUBTRACT", g.m("MULTIPLY", g.m("DIVIDE", dist, wl), TAU), g.m("MULTIPLY", g.m("MULTIPLY", sec, hz), TAU))
    f = g.m("SINE", ph)
    f01 = g.m("MULTIPLY_ADD", f, 0.5, 0.5)
    return g.xyz(f, f, f), f01, f01


def _step(g, t):
    rev = g.inp("Reverse", "Bool", False)
    cnt = g.o(g.n("GeometryNodeAttributeDomainSize", component="INSTANCES", ins={"Geometry": g.geo_in}),
              "Instance Count")
    idx = g.o(g.n("GeometryNodeInputIndex"))
    f = g.m("DIVIDE", idx, g.m("MAXIMUM", g.m("SUBTRACT", cnt, 1.0), 1.0))
    f = g.switch("FLOAT", rev, f, g.m("SUBTRACT", 1.0, f))
    return g.xyz(f, f, f), f, f


def _age(g, t):
    a0 = g.inp("Age Start", "Float", 0.4, 0.0, 1.0, subtype="FACTOR", desc="Normalised particle age where the effect begins")
    a1 = g.inp("Age End", "Float", 1.0, 0.0, 1.0, subtype="FACTOR", desc="Normalised particle age where it is full")
    f = g.smooth(g.attr("mg_age", "FLOAT"), a0, a1)
    return g.xyz(f, f, f), f, f


def _audio(g, t):
    from .audio import BANDS, WIDTH
    img = g.inp("Audio", "Image")
    src = g.inp("Source", "Int", 0, 0, 5, desc="0 Spectrum · 1 Level · 2 Bass · 3 Mid · 4 High · 5 Beat")
    spread = g.inp("Spread", "Int", 0, 0, 2, desc="Spectrum mapping: 0 clone order · 1 along X · 2 radial")
    size = g.inp("Spread Size (m)", "Float", 2.0, 0.001, subtype="DISTANCE")
    mirror = g.inp("Mirror", "Bool", False, desc="Bass in the middle, highs at both ends")
    lag = g.inp("Lag (s per m)", "Float", 0.0, 0.0, desc="Older audio further away: ripples and waterfalls")
    lag_axis = g.inp("Lag Axis", "Vector", (0.0, 1.0, 0.0))
    lag_radial = g.inp("Lag Radial", "Bool", False)
    lag_off = g.inp("Lag Offset (m)", "Float", 0.0, subtype="DISTANCE")
    gain = g.inp("Gain", "Float", 1.0, 0.0, 10.0)
    thresh = g.inp("Threshold", "Float", 0.0, 0.0, 0.99, subtype="FACTOR")
    jitter = g.inp("Jitter", "Float", 0.0, 0.0, 1.0, subtype="FACTOR", desc="Per-clone random direction")
    start = g.inp("Start Frame", "Int", 1)
    frames = g.inp("Frames", "Int", 1, 1)
    fps = g.inp("FPS", "Float", 24.0, 1.0)

    ts = g.sep(t)
    rad = g.val("LENGTH", g.xyz(g.o(ts, "X"), g.o(ts, "Y"), 0.0))
    cnt = g.o(g.n("GeometryNodeAttributeDomainSize", component="INSTANCES", ins={"Geometry": g.geo_in}),
              "Instance Count")
    x_ord = g.m("DIVIDE", g.o(g.n("GeometryNodeInputIndex")), g.m("MAXIMUM", g.m("SUBTRACT", cnt, 1.0), 1.0))
    x_lin = g.m("ADD", g.m("DIVIDE", g.o(ts, "X"), size), 0.5)
    x_rad = g.m("DIVIDE", rad, size)
    x = g.switch("FLOAT", g.compare("INT", "EQUAL", spread, 1), x_ord, x_lin)
    x = g.switch("FLOAT", g.compare("INT", "EQUAL", spread, 2), x, x_rad)
    x = g.m("MINIMUM", g.m("MAXIMUM", x, 0.0), 0.9999)
    x = g.switch("FLOAT", mirror, x, g.m("ABSOLUTE", g.m("MULTIPLY_ADD", x, 2.0, -1.0)))
    band = g.m("FLOOR", g.m("MULTIPLY", g.m("MINIMUM", x, 0.9999), BANDS))
    col = g.switch("FLOAT", g.compare("INT", "EQUAL", src, 0), g.m("ADD", src, BANDS - 1), band)
    u = g.m("DIVIDE", g.m("ADD", col, 0.5), WIDTH)

    d_lin = g.val("DOT_PRODUCT", t, g.vec("NORMALIZE", lag_axis))
    d = g.switch("FLOAT", lag_radial, d_lin, rad)
    d = g.m("MAXIMUM", g.m("ADD", d, lag_off), 0.0)
    fr = g.o(g.time(), "Frame")
    row = g.m("SUBTRACT", g.m("SUBTRACT", fr, start), g.m("MULTIPLY", g.m("MULTIPLY", d, lag), fps))
    v = g.m("DIVIDE", g.m("ADD", row, 0.5), frames)
    tex = g.n("GeometryNodeImageTexture", interpolation="Linear", extension="EXTEND",
              ins={"Image": img, "Vector": g.xyz(u, v, 0.0)})
    val = g.o(g.sep(g.o(tex, "Color")), "X")
    val = g.m("DIVIDE", g.m("MAXIMUM", g.m("SUBTRACT", val, thresh), 0.0), g.m("SUBTRACT", 1.0, thresh))
    f = g.m("MULTIPLY", val, gain)
    rdir = g.rand("FLOAT_VECTOR", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), 13, g.attr("mg_id", "INT"))
    dirv = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": jitter, "A": g.xyz(1.0, 1.0, 1.0),
                                                             "B": rdir}), "Result")
    return g.vec("SCALE", dirv, scale=f), f, g.m("MINIMUM", f, 1.0)


def _count(g):
    return g.o(g.n("GeometryNodeAttributeDomainSize", component="INSTANCES", ins={"Geometry": g.geo_in}),
               "Instance Count")


def _group_input(g, name):
    return [o for o in g.gi.outputs if o.name == name][-1]


def _select(g, mode, options):
    """options[k] is chosen when mode == k (float fields)."""
    out = options[0]
    for k, v in enumerate(options[1:], 1):
        out = g.switch("FLOAT", g.compare("INT", "EQUAL", mode, k), out, v)
    return out


def _ease(g, p, mode):
    smooth = g.m("MULTIPLY", g.m("MULTIPLY", p, p), g.m("MULTIPLY_ADD", p, -2.0, 3.0))
    q = g.m("SUBTRACT", p, 1.0)
    back = g.m("ADD", g.m("ADD", 1.0, g.m("MULTIPLY", 2.70158, g.m("POWER", q, 3.0))),
               g.m("MULTIPLY", 1.70158, g.m("MULTIPLY", q, q)))
    n1, d1 = 7.5625, 2.75

    def arc(c, k):
        qq = g.m("SUBTRACT", p, c)
        return g.m("MULTIPLY_ADD", g.m("MULTIPLY", qq, qq), n1, k)

    bounce = arc(2.625 / d1, 0.984375)
    bounce = g.switch("FLOAT", g.compare("FLOAT", "LESS_THAN", p, 2.5 / d1), bounce, arc(2.25 / d1, 0.9375))
    bounce = g.switch("FLOAT", g.compare("FLOAT", "LESS_THAN", p, 2.0 / d1), bounce, arc(1.5 / d1, 0.75))
    bounce = g.switch("FLOAT", g.compare("FLOAT", "LESS_THAN", p, 1.0 / d1), bounce, arc(0.0, 0.0))
    elastic = g.m("MULTIPLY_ADD", g.m("POWER", 2.0, g.m("MULTIPLY", p, -10.0)),
                  g.m("SINE", g.m("MULTIPLY", g.m("MULTIPLY_ADD", p, 10.0, -0.75), TAU / 3.0)), 1.0)
    snap = g.m("GREATER_THAN", p, 1e-4)
    return _select(g, mode, [smooth, back, bounce, elastic, p, snap])


def _stagger(g, t):
    """Per-clone timed animation (After Effects range selector): clones start at the effect and
    ease to rest one after another; Animate Out reverses it. The text animator."""
    start = g.inp("Start (s)", "Float", 0.0, desc="Scene time when the first clone starts")
    dur = g.inp("Duration (s)", "Float", 0.6, 0.001, desc="Animation length of one clone")
    stag = g.inp("Stagger (s)", "Float", 0.06, 0.0, desc="Delay between consecutive clones")
    order = g.inp("Order", "Int", 0, 0, 3, desc="0 First→last · 1 Last→first · 2 Random · 3 Centre out")
    ease = g.inp("Easing", "Int", 0, 0, 5, desc="0 Smooth · 1 Overshoot · 2 Bounce · 3 Elastic · 4 Linear · 5 Snap")
    out = g.inp("Animate Out", "Bool", False, desc="Clones start at rest and ease into the effect")
    jitter = g.inp("Jitter", "Float", 0.0, 0.0, 1.0, subtype="FACTOR", desc="Per-clone random direction")
    seed = g.inp("Seed", "Int", 0)
    n = _count(g)
    idx = g.o(g.n("GeometryNodeInputIndex"))
    last = g.m("MAXIMUM", g.m("SUBTRACT", n, 1.0), 1.0)
    ident = g.attr("mg_id", "INT")
    o = _select(g, order, [
        idx, g.m("SUBTRACT", last, idx), g.m("MULTIPLY", g.rand("FLOAT", 0.0, 1.0, seed, ident), last),
        g.m("ABSOLUTE", g.m("SUBTRACT", idx, g.m("MULTIPLY", g.m("SUBTRACT", n, 1.0), 0.5)))])
    sec = g.o(g.time(), "Seconds")
    p = g.m("DIVIDE", g.m("SUBTRACT", g.m("SUBTRACT", sec, start), g.m("MULTIPLY", o, stag)), dur, clamp=True)
    e = _ease(g, p, ease)
    f = g.switch("FLOAT", out, g.m("SUBTRACT", 1.0, e), e)
    rdir = g.rand("FLOAT_VECTOR", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), g.m("ADD", seed, 5.0), ident)
    dirv = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": jitter, "A": g.xyz(1.0, 1.0, 1.0),
                                                             "B": rdir}), "Result")
    return g.vec("SCALE", dirv, scale=f), f, f


def _push(g, t):
    center = g.inp("Center", "Object", desc="Clones are pushed away from this object (host origin if empty)")
    rnd = g.inp("Randomness", "Float", 0.25, 0.0, 1.0, subtype="FACTOR")
    seed = g.inp("Seed", "Int", 0)
    c = g.o(g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": center}), "Location")
    d = g.vec("NORMALIZE", g.vec("SUBTRACT", t, c))
    rv = g.rand("FLOAT_VECTOR", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), seed, g.attr("mg_id", "INT"))
    dirv = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": rnd, "A": d, "B": rv}), "Result")
    return dirv, 1.0, 1.0


def _color(g, t):
    """Map colours onto clones: Color → Color B → Color C along a gradient, a palette, noise,
    or a target mesh's colour attribute. The gradient value also drives P/R/S."""
    col_b = g.inp("Color B", "Color", (0.1, 0.45, 1.0, 1.0))
    col_c = g.inp("Color C", "Color", (1.0, 0.85, 0.25, 1.0))
    mode = g.inp("Mode", "Int", 0, 0, 5, desc="0 Linear gradient · 1 Radial gradient · 2 Clone order · "
                                              "3 Random palette · 4 Noise · 5 Target's colour attribute")
    dirv = g.inp("Direction", "Vector", (1.0, 0.0, 0.0))
    size = g.inp("Gradient Size (m)", "Float", 2.0, 0.001, subtype="DISTANCE")
    offset = g.inp("Offset", "Float", 0.0, desc="Scrolls the gradient; animate it for colour flow")
    repeat = g.inp("Repeat", "Bool", False, desc="Ping-pong the gradient instead of clamping")
    nsize = g.inp("Noise Size (m)", "Float", 0.6, 0.001, subtype="DISTANCE")
    target = g.inp("Target", "Object", desc="Mode 5: mesh whose colour attribute is sampled at each clone")
    attr_name = g.inp("Attribute", "String", "Color")
    seed = g.inp("Seed", "Int", 0)
    col_a = _group_input(g, "Color")

    lin = g.m("ADD", g.m("DIVIDE", g.val("DOT_PRODUCT", t, g.vec("NORMALIZE", dirv)), size), 0.5)
    rad = g.m("DIVIDE", g.val("LENGTH", t), size)
    ordr = g.m("DIVIDE", g.o(g.n("GeometryNodeInputIndex")), g.m("MAXIMUM", g.m("SUBTRACT", _count(g), 1.0), 1.0))
    pal = g.m("MULTIPLY", g.m("FLOOR", g.m("MULTIPLY", g.rand("FLOAT", 0.0, 1.0, seed, g.attr("mg_id", "INT")),
                                           2.999)), 0.5)
    nz = g.n("ShaderNodeTexNoise", noise_dimensions="3D",
             ins={"Vector": g.vec("SCALE", t, scale=g.m("DIVIDE", 1.0, nsize)), "Scale": 1.0, "Detail": 2.0})
    f = _select(g, mode, [lin, rad, ordr, pal, g.smooth(g.o(nz, "Factor"), 0.3, 0.7)])
    f = g.m("ADD", f, offset)
    pp = g.m("SUBTRACT", 1.0, g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FLOORED_MODULO", f, 2.0), 1.0)))
    f = g.switch("FLOAT", repeat, g.m("MINIMUM", g.m("MAXIMUM", f, 0.0), 1.0), pp)
    f = g.switch("FLOAT", g.compare("INT", "EQUAL", mode, 3), f, pal)
    c1 = g.o(g.n("ShaderNodeMix", data_type="RGBA", ins={"Factor": g.m("MULTIPLY", f, 2.0, clamp=True),
                                                         "A": col_a, "B": col_b}), "Result")
    grad = g.o(g.n("ShaderNodeMix", data_type="RGBA", ins={
        "Factor": g.m("MULTIPLY_ADD", f, 2.0, -1.0, clamp=True), "A": c1, "B": col_c}), "Result")
    info = g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": target})
    named = g.n("GeometryNodeInputNamedAttribute", data_type="FLOAT_COLOR")
    g.t.links.new(attr_name, g.sock(named, "Name"))
    samp = g.n("GeometryNodeSampleNearestSurface", data_type="FLOAT_COLOR",
               ins={"Mesh": g.o(info, "Geometry"), "Value": g.o(named, "Attribute"), "Sample Position": t})
    color = g.switch("RGBA", g.compare("INT", "EQUAL", mode, 5), grad, g.o(samp, "Value"))
    return g.xyz(f, f, f), f, 1.0, color


def _image(g, t):
    """Sample an image projected over the clones: its colour maps onto them and its brightness
    drives P/R/S (pin-art, mosaics, height fields)."""
    img = g.inp("Image", "Image")
    proj = g.inp("Projection", "Int", 0, 0, 2, desc="0 Top (XY) · 1 Front (XZ) · 2 Side (YZ)")
    width = g.inp("Width (m)", "Float", 2.0, 0.001, subtype="DISTANCE")
    height = g.inp("Height (m)", "Float", 2.0, 0.001, subtype="DISTANCE")
    off = g.inp("Offset", "Vector", (0.0, 0.0, 0.0), desc="Pans the image in UV; animate it to scroll")
    chan = g.inp("Channel", "Int", 0, 0, 4, desc="Value that drives P/R/S: 0 Luminance · 1 R · 2 G · 3 B · 4 Alpha")
    inv = g.inp("Invert Values", "Bool", False)
    gamma = g.inp("Contrast", "Float", 1.0, 0.05, 10.0, desc="Exponent on the sampled value")
    tile = g.inp("Tile", "Bool", False, desc="Repeat the image outside its frame")
    ts = g.sep(t)
    x, y, z = g.o(ts, "X"), g.o(ts, "Y"), g.o(ts, "Z")
    a = g.switch("FLOAT", g.compare("INT", "EQUAL", proj, 2), x, y)
    b = g.switch("FLOAT", g.compare("INT", "EQUAL", proj, 0), z, y)
    os_ = g.sep(off)
    u = g.m("ADD", g.m("ADD", g.m("DIVIDE", a, width), 0.5), g.o(os_, "X"))
    v = g.m("ADD", g.m("ADD", g.m("DIVIDE", b, height), 0.5), g.o(os_, "Y"))
    uv = g.xyz(u, v, 0.0)
    clip = g.n("GeometryNodeImageTexture", interpolation="Linear", extension="CLIP", ins={"Image": img, "Vector": uv})
    rep = g.n("GeometryNodeImageTexture", interpolation="Linear", extension="REPEAT", ins={"Image": img, "Vector": uv})
    col = g.switch("RGBA", tile, g.o(clip, "Color"), g.o(rep, "Color"))
    alpha = g.switch("FLOAT", tile, g.o(clip, "Alpha"), g.o(rep, "Alpha"))
    sc = g.n("FunctionNodeSeparateColor", ins={"Color": col})
    lum = g.val("DOT_PRODUCT", col, (0.2126, 0.7152, 0.0722))
    val = _select(g, chan, [lum, g.o(sc, "Red"), g.o(sc, "Green"), g.o(sc, "Blue"), alpha])
    val = g.switch("FLOAT", inv, val, g.m("SUBTRACT", 1.0, val))
    f = g.m("POWER", g.m("MAXIMUM", val, 0.0), gamma)
    return g.xyz(f, f, f), f, alpha, col


def plain():
    return _std("MG Plain Effector", _plain)


def stagger():
    return _std("MG Stagger Effector", _stagger)


def push():
    return _std("MG Push Effector", _push)


def color():
    return _std("MG Color Effector", _color)


def image():
    return _std("MG Image Effector", _image)


def audio():
    return _std("MG Audio Effector", _audio)


def age():
    return _std("MG Age Effector", _age)


def random():
    return _std("MG Random Effector", _random)


def noise():
    return _std("MG Noise Effector", _noise)


def wave():
    return _std("MG Wave Effector", _wave)


def step():
    return _std("MG Step Effector", _step)


def aim():
    g = G("MG Aim Effector")
    target = g.inp("Target", "Object")
    t, r, s = _transform(g)
    w = _falloff(g, t)
    tl = g.o(g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": target}), "Location")
    r2 = g.o(g.n("FunctionNodeAlignRotationToVector", axis="Z",
                 ins={"Rotation": r, "Factor": w, "Vector": g.vec("SUBTRACT", tl, t)}))
    m = g.o(g.n("FunctionNodeCombineTransform", ins={"Translation": t, "Rotation": r2, "Scale": s}))
    g.output(g.o(g.n("GeometryNodeSetInstanceTransform", ins={"Instances": g.geo_in, "Transform": m})))
    return g.t


def delay():
    """Inertia: clones chase their target transform (exponential lag, seconds)."""
    g = G("MG Delay Effector")
    lag = g.inp("Lag (s)", "Float", 0.25, 0.0, 10.0)
    strength = g.inp("Strength", "Float", 1.0, 0.0, 1.0, subtype="FACTOR")
    t, r, s = _transform(g)
    tagged = g.store(g.geo_in, "ds", "FLOAT_VECTOR", "INSTANCE", s)
    tgt = g.o(g.n("GeometryNodeInstancesToPoints", ins={"Instances": tagged, "Position": t}))

    sim_in = g.n("GeometryNodeSimulationInput")
    sim_out = g.n("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    g.t.links.new(tgt, g.sock(sim_in, "Geometry"))
    dt = g.o(sim_in, "Delta Time")
    prev = g.o(sim_in, "Geometry")
    n_prev = g.o(g.n("GeometryNodeAttributeDomainSize", component="POINTCLOUD", ins={"Geometry": prev}), "Point Count")
    n_cur = g.o(g.n("GeometryNodeAttributeDomainSize", component="POINTCLOUD", ins={"Geometry": tgt}), "Point Count")
    same = g.compare("INT", "EQUAL", n_prev, n_cur)
    blend = g.m("SUBTRACT", 1.0, g.m("EXPONENT", g.m("DIVIDE", g.m("MULTIPLY", dt, -1.0),
                                                       g.m("MAXIMUM", lag, 1e-3))))
    blend = g.switch("FLOAT", same, 1.0, blend)
    idx = g.o(g.n("GeometryNodeInputIndex"))
    pp = g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT",
                 ins={"Geometry": prev, "Value": g.o(g.n("GeometryNodeInputPosition")), "Index": idx}))
    ps = g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT",
                 ins={"Geometry": prev, "Value": g.attr("ds", "FLOAT_VECTOR"), "Index": idx}))
    cur_p = g.o(g.n("GeometryNodeInputPosition"))
    np_ = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": blend, "A": pp, "B": cur_p}), "Result")
    ns = g.o(g.n("ShaderNodeMix", data_type="VECTOR",
                 ins={"Factor": blend, "A": ps, "B": g.attr("ds", "FLOAT_VECTOR")}), "Result")
    st = g.store(tgt, "ds", "FLOAT_VECTOR", "POINT", ns)
    st = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": st, "Position": np_}))
    g.t.links.new(st, g.sock(sim_out, "Geometry"))
    state = g.o(sim_out, "Geometry")

    idx2 = g.o(g.n("GeometryNodeInputIndex"))
    lt = g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT",
                 ins={"Geometry": state, "Value": g.o(g.n("GeometryNodeInputPosition")), "Index": idx2}))
    ls = g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT",
                 ins={"Geometry": state, "Value": g.attr("ds", "FLOAT_VECTOR"), "Index": idx2}))
    t2 = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": strength, "A": t, "B": lt}), "Result")
    s2 = g.o(g.n("ShaderNodeMix", data_type="VECTOR", ins={"Factor": strength, "A": s, "B": ls}), "Result")
    m = g.o(g.n("FunctionNodeCombineTransform", ins={"Translation": t2, "Rotation": r, "Scale": s2}))
    g.output(g.o(g.n("GeometryNodeSetInstanceTransform", ins={"Instances": g.geo_in, "Transform": m})))
    return g.t


BUILDERS = {
    "PLAIN": plain, "RANDOM": random, "NOISE": noise, "WAVE": wave, "STEP": step,
    "AIM": aim, "DELAY": delay, "AGE": age, "AUDIO": audio,
    "STAGGER": stagger, "PUSH": push, "COLOR": color, "IMAGE": image,
}
