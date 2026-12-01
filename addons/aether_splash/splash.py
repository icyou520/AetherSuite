"""The Aether Splash node tree: painted curves -> points with a liquid radius profile -> one smooth SDF surface."""

import math

import bpy

from .nodes import G

GROUP = "Aether Splash"
VERSION = 7
STYLES = (("STREAM", "Stream", "A pour, drizzle or flying streak: beads, breaks into drops, sprays", "MOD_FLUIDSIM"),
          ("SMEAR", "Smear / Brush", "Lies on the surface: brush strokes, paint smears, wet streaks and drips", "BRUSH_DATA"),
          ("CROWN", "Crown / Splat", "Draw a circle: a crown splash (or a flat splat) grows there, sized by the circle",
           "MOD_OCEAN"))
STYLE_INDEX = {s[0]: i for i, s in enumerate(STYLES)}

# name, socket type, default, min, max, description, which styles show it ("" = all)
PARAMS = (
    ("Style", "Int", 0, 0, 2, "0 Stream, 1 Smear / Brush, 2 Crown / Splat", "-"),
    ("Thickness", "Float", 0.025, 0.0005, 2.0, "Radius of the liquid body", ""),
    ("Grow", "Float", 1.0, 0.0, 1.0, "How much of the stroke is filled; animate 0 → 1 to pour it in", ""),
    ("Taper Start", "Float", 0.15, 0.0, 1.0, "Share of the stroke that swells in at the start", "STREAM SMEAR"),
    ("Taper End", "Float", 0.3, 0.0, 1.0, "Share of the stroke that thins out at the end", "STREAM SMEAR"),
    ("Pressure", "Float", 1.0, 0.0, 1.0, "How much pen pressure changes the thickness", "STREAM SMEAR"),
    ("Wobble", "Float", 0.15, 0.0, 2.0, "Organic irregularity", ""),
    ("Wobble Scale", "Float", 6.0, 0.1, 100.0, "Size of the irregularities (higher = finer)", ""),
    ("Beads", "Float", 0.2, 0.0, 1.0, "Pearls and swellings along the stream", "STREAM"),
    ("Bead Length", "Float", 5.0, 1.0, 40.0, "Distance between beads, in thicknesses", "STREAM"),
    ("Breakup", "Float", 0.2, 0.0, 1.0, "Share of the stream end that breaks into separate drops", "STREAM"),
    ("Spray", "Float", 0.05, 0.0, 1.0, "Loose droplets thrown off the liquid", "STREAM"),
    ("Spray Spread", "Float", 3.0, 0.0, 30.0, "How far droplets fly, in thicknesses", "STREAM"),
    ("Spray Size", "Float", 0.4, 0.05, 1.5, "Droplet size, relative to the thickness", "STREAM"),
    ("Width", "Float", 0.08, 0.001, 5.0, "Stroke width", "SMEAR"),
    ("Bristles", "Float", 0.0, 0.0, 1.0, "Depth of brush bristle grooves", "SMEAR"),
    ("Bristle Count", "Int", 10, 3, 64, "Bristle rows across the stroke", "SMEAR"),
    ("Ridge", "Float", 0.3, 0.0, 2.0, "Paint piled up along the stroke edges", "SMEAR"),
    ("Drips", "Float", 0.0, 0.0, 1.0, "Runs dripping down slopes and walls", "SMEAR"),
    ("Drip Length", "Float", 0.25, 0.0, 10.0, "Longest drip", "SMEAR"),
    ("Crown Size", "Float", 0.0, 0.0, 20.0, "Crown radius (0 = the size of the circle you drew)", "CROWN"),
    ("Crown Height", "Float", 0.6, 0.0, 3.0, "Wall height, relative to the radius", "CROWN"),
    ("Flare", "Float", 0.4, 0.0, 2.0, "How much the crown opens outward at the top", "CROWN"),
    ("Spikes", "Int", 18, 3, 96, "Number of spikes on the rim", "CROWN"),
    ("Spike Length", "Float", 0.5, 0.0, 4.0, "Spike length, relative to the radius", "CROWN"),
    ("Tilt", "Float", 0.15, 0.0, 1.0, "0 = upright crown, 1 = flat splat on the surface", "CROWN"),
    ("Droplets", "Float", 0.7, 0.0, 1.0, "Droplets pinching off the spike tips", "CROWN"),
    ("Wall", "Float", 0.06, 0.01, 0.4, "Sheet thickness, relative to the radius", "CROWN"),
    ("Pool", "Float", 1.6, 0.0, 6.0, "Puddle under the splash, relative to the radius (0 = none)", "CROWN"),
    ("Seed", "Int", 0, 0, 100000, "Variation", ""),
    ("Detail", "Float", 3.0, 0.5, 12.0, "Surface resolution (voxels per thickness)", "Q"),
    ("Render Detail", "Float", 1.6, 1.0, 4.0, "Extra resolution at render time", "Q"),
    ("Smooth", "Int", 2, 0, 12, "Surface tension: merges and rounds the liquid", "Q"),
    ("Surface", "Object", None, None, None, "Object the strokes were painted on (aligns smears, drips and crowns)", "-"),
    ("Material", "Material", None, None, None, "Look of the liquid", "-"),
)


def _inputs(g):
    I = {}
    for name, kind, d, mn, mx, desc, _ in PARAMS:
        I[name] = g.inp(name, kind, d, mn, mx, desc=desc)
    return I


def _noise_vec(g, pos, scale, seed):
    p = g.vec("ADD", g.vec("SCALE", pos, scale=scale), g.xyz(g.m("MULTIPLY", seed, 1.731), g.m("MULTIPLY", seed, 0.917), 0.0))
    col = g.o(g.n("ShaderNodeTexNoise", ins={"Vector": p, "Scale": 1.0, "Detail": 2.0}), "Color")
    return g.vec("SCALE", g.vec("SUBTRACT", col, g.xyz(0.5, 0.5, 0.5)), scale=2.0)


def _noise_f(g, pos, scale, seed):
    p = g.vec("ADD", g.vec("SCALE", pos, scale=scale), g.xyz(g.m("MULTIPLY", seed, 2.113), 0.0, 0.0))
    fac = g.o(g.n("ShaderNodeTexNoise", ins={"Vector": p, "Scale": 1.0, "Detail": 2.0}), "Factor")
    return g.m("MULTIPLY_ADD", fac, 2.0, -1.0)


def _surface_normal(g, I, pos):
    """Normal of the painted-on surface nearest to pos, or world up when there is none."""
    info = g.n("GeometryNodeObjectInfo", transform_space="RELATIVE", ins={"Object": I["Surface"]})
    nrm = g.o(g.n("GeometryNodeInputNormal"))
    s = g.n("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR",
            ins={"Mesh": g.o(info, "Geometry"), "Value": nrm, "Sample Position": pos})
    return g.switch("VECTOR", g.o(s, "Is Valid"), g.xyz(0, 0, 1), g.vec("NORMALIZE", g.o(s, "Value")))


def _rand(g, lo, hi, ident, seed, salt):
    return g.rand("FLOAT", lo, hi, g.m("ADD", seed, salt), ident)


def _curve_prep(g, I):
    """Resample strokes evenly, record factor / length / profile, trim to Grow."""
    spacing = g.m("MAXIMUM", g.m("MULTIPLY", I["Thickness"], 0.3), 0.0002)
    cur = g.o(g.n("GeometryNodeResampleCurve", ins={"Curve": g.geo_in, "Mode": "Length", "Length": spacing}))
    par = g.n("GeometryNodeSplineParameter")
    f = g.o(par, "Factor")
    cur = g.store(cur, "sp_f", "FLOAT", "POINT", f)
    cur = g.store(cur, "sp_l", "FLOAT", "POINT", g.o(par, "Length"))
    grow = g.m("MAXIMUM", I["Grow"], 0.0001)
    start = g.smooth(f, 0.0, g.m("MAXIMUM", I["Taper Start"], 0.0001), 0.25, 1.0)
    left = g.m("SUBTRACT", grow, f)
    end = g.smooth(left, 0.0, g.m("MAXIMUM", g.m("MULTIPLY", I["Taper End"], grow), 0.0001), 0.2, 1.0)
    rad = g.o(g.n("GeometryNodeInputRadius"))
    press = g.m("ADD", 1.0, g.m("MULTIPLY", I["Pressure"], g.m("SUBTRACT", rad, 1.0)))
    cur = g.store(cur, "sp_w", "FLOAT", "POINT", g.m("MULTIPLY", g.m("MULTIPLY", start, end), g.m("MAXIMUM", press, 0.05)))
    cur = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT",
                  ins={"Geometry": cur, "Selection": g.compare("FLOAT", "GREATER_THAN", f, I["Grow"])}))
    pts = g.n("GeometryNodeCurveToPoints", mode="EVALUATED", ins={"Curve": cur})
    out = g.store(g.o(pts, "Points"), "sp_t", "FLOAT_VECTOR", "POINT", g.o(pts, "Tangent"))
    return g.store(out, "sp_id", "INT", "POINT", g.o(g.n("GeometryNodeInputIndex")))


def _wobble(g, I, geo, amount_scale=4.0):
    pos = g.o(g.n("GeometryNodeInputPosition"))
    off = g.vec("SCALE", _noise_vec(g, pos, I["Wobble Scale"], I["Seed"]),
                scale=g.m("MULTIPLY", g.m("MULTIPLY", I["Wobble"], I["Thickness"]), amount_scale))
    return g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": geo, "Offset": off}))


def _set_radius(g, geo, r, sel=None):
    ins = {"Points": geo, "Radius": r}
    if sel is not None:
        ins["Selection"] = sel
    return g.o(g.n("GeometryNodeSetPointRadius", ins=ins))


# --------------------------------------------------------------------------- styles

def _stream(g, I, pts):
    T = I["Thickness"]
    w = g.attr("sp_w", "FLOAT")
    f = g.m("DIVIDE", g.attr("sp_f", "FLOAT"), g.m("MAXIMUM", I["Grow"], 0.0001))
    pos = g.o(g.n("GeometryNodeInputPosition"))
    phase = g.m("ADD", g.m("DIVIDE", g.m("MULTIPLY", g.attr("sp_l", "FLOAT"), 2 * math.pi),
                           g.m("MAXIMUM", g.m("MULTIPLY", I["Bead Length"], T), 0.0001)),
                g.m("MULTIPLY", _noise_f(g, pos, 2.0, I["Seed"]), 2.5))
    sn = g.m("SINE", phase)
    bead = g.m("ADD", 1.0, g.m("MULTIPLY", I["Beads"], sn))
    brk = g.m("MAXIMUM", I["Breakup"], 0.0001)
    t = g.m("DIVIDE", g.m("SUBTRACT", f, g.m("SUBTRACT", 1.0, brk)), brk, clamp=True)
    t = g.m("MULTIPLY", t, g.compare("FLOAT", "GREATER_THAN", I["Breakup"], 0.0005))
    pts = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT", ins={
        "Geometry": pts,
        "Selection": g.compare("FLOAT", "LESS_THAN", sn, g.m("MULTIPLY_ADD", t, 1.55, -1.01))}))
    r = g.m("MULTIPLY", g.m("MULTIPLY", T, w), g.m("MULTIPLY", bead, g.m("MULTIPLY_ADD", t, 0.6, 1.0)))
    pts = _set_radius(g, pts, r)
    pts = _wobble(g, I, pts)

    sel = g.compare("FLOAT", "LESS_THAN", g.rand("FLOAT", 0.0, 1.0, g.m("ADD", I["Seed"], 11)), I["Spray"])
    dup = g.n("GeometryNodeDuplicateElements", domain="POINT", ins={"Geometry": pts, "Selection": sel, "Amount": 1})
    ident = g.o(g.n("GeometryNodeInputIndex"))
    d = g.vec("NORMALIZE", g.rand("FLOAT_VECTOR", (-1, -1, -1), (1, 1, 1), g.m("ADD", I["Seed"], 12), ident))
    dist = g.m("MULTIPLY", g.m("MULTIPLY", T, I["Spray Spread"]), _rand(g, 0.25, 1.0, ident, I["Seed"], 13))
    spray = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": g.o(dup, "Geometry"),
                                                    "Offset": g.vec("SCALE", d, scale=dist)}))
    spray = _set_radius(g, spray, g.m("MULTIPLY", g.m("MULTIPLY", T, I["Spray Size"]),
                                      _rand(g, 0.4, 1.0, ident, I["Seed"], 14)))
    return _join(g, pts, spray)


def _smear(g, I, pts):
    T = I["Thickness"]
    pos = g.o(g.n("GeometryNodeInputPosition"))
    n = _surface_normal(g, I, pos)
    pts = g.store(pts, "sp_n", "FLOAT_VECTOR", "POINT", n)
    tan = g.attr("sp_t", "FLOAT_VECTOR")
    side = g.vec("NORMALIZE", g.vec("CROSS_PRODUCT", tan, g.attr("sp_n", "FLOAT_VECTOR")))
    pts = g.store(pts, "sp_s", "FLOAT_VECTOR", "POINT", side)
    w = g.attr("sp_w", "FLOAT")
    n_ = g.attr("sp_n", "FLOAT_VECTOR")
    s_ = g.attr("sp_s", "FLOAT_VECTOR")

    rows = g.m("MAXIMUM", I["Bristle Count"], 3)
    dup = g.n("GeometryNodeDuplicateElements", domain="POINT", ins={"Geometry": pts, "Amount": rows})
    k = g.o(dup, "Duplicate Index")
    u = g.m("MULTIPLY_ADD", g.m("DIVIDE", k, g.m("SUBTRACT", rows, 1)), 2.0, -1.0)
    pos = g.o(g.n("GeometryNodeInputPosition"))
    edge = g.m("ADD", 1.0, g.m("MULTIPLY", g.m("MULTIPLY", I["Wobble"], 0.6),
                                _noise_f(g, pos, g.m("MULTIPLY", I["Wobble Scale"], 1.5), I["Seed"])))
    width = g.m("MULTIPLY", g.m("MULTIPLY", I["Width"], w), edge)
    u2 = g.m("MULTIPLY", u, u)
    dome = g.m("ADD", 0.5, g.m("MULTIPLY", 0.5, g.m("SUBTRACT", 1.0, u2)))
    groove = g.m("SUBTRACT", 1.0, g.m("MULTIPLY", g.m("MULTIPLY", I["Bristles"], 0.65),
                                      g.rand("FLOAT", 0.0, 1.0, g.m("ADD", I["Seed"], 21), k)))
    ridge = g.m("ADD", 1.0, g.m("MULTIPLY", I["Ridge"], g.m("MULTIPLY", u2, u2)))
    rr = g.m("MULTIPLY", g.m("MULTIPLY", g.m("MULTIPLY", T, w), dome), g.m("MULTIPLY", groove, ridge))
    off = g.vec("ADD", g.vec("SCALE", s_, scale=g.m("MULTIPLY", g.m("MULTIPLY", u, width), 0.5)),
                g.vec("SCALE", n_, scale=g.m("MULTIPLY", rr, 0.35)))
    rows_geo = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": g.o(dup, "Geometry"), "Offset": off}))
    rows_geo = _set_radius(g, rows_geo, rr)

    sid = g.attr("sp_id", "INT")
    sel = g.compare("FLOAT", "LESS_THAN", g.rand("FLOAT", 0.0, 1.0, g.m("ADD", I["Seed"], 31), sid),
                    g.m("MULTIPLY", I["Drips"], 0.05))
    D = 24
    dd = g.n("GeometryNodeDuplicateElements", domain="POINT", ins={"Geometry": pts, "Selection": sel, "Amount": D})
    t = g.m("DIVIDE", g.o(dd, "Duplicate Index"), D - 1)
    down = g.xyz(0, 0, -1)
    gd = g.vec("SUBTRACT", down, g.vec("SCALE", n_, scale=g.val("DOT_PRODUCT", down, n_)))
    mag = g.val("LENGTH", gd)
    L = g.m("MULTIPLY", g.m("MULTIPLY", I["Drip Length"], _rand(g, 0.25, 1.0, sid, I["Seed"], 32)),
            g.smooth(mag, 0.15, 0.6))
    across = g.m("MULTIPLY", g.m("MULTIPLY", I["Width"], w), _rand(g, -0.45, 0.45, sid, I["Seed"], 33))
    doff = g.vec("ADD", g.vec("ADD", g.vec("SCALE", g.vec("NORMALIZE", gd), scale=g.m("MULTIPLY", L, t)),
                              g.vec("SCALE", s_, scale=across)),
                 g.vec("SCALE", n_, scale=g.m("MULTIPLY", T, 0.3)))
    drips = g.o(g.n("GeometryNodeSetPosition", ins={"Geometry": g.o(dd, "Geometry"), "Offset": doff}))
    dr = g.m("MULTIPLY", g.m("MULTIPLY", g.m("MULTIPLY", T, w), 0.75),
             g.m("MULTIPLY", g.m("MULTIPLY_ADD", t, -0.45, 1.0), g.m("ADD", 1.0, g.m("MULTIPLY", 0.9, g.smooth(t, 0.8, 1.0)))))
    drips = _set_radius(g, drips, dr)
    return _wobble(g, I, _join(g, rows_geo, drips), amount_scale=1.0)


def _crown(g, I):
    T = I["Thickness"]
    curves = g.o(g.n("GeometryNodeResampleCurve", ins={"Curve": g.geo_in, "Mode": "Count", "Count": 64}))
    C = g.o(g.n("GeometryNodeAttributeDomainSize", component="CURVE", ins={"Geometry": curves}), "Spline Count")
    pos = g.o(g.n("GeometryNodeInputPosition"))
    ctr_pt = g.o(g.n("GeometryNodeFieldOnDomain", domain="CURVE", data_type="FLOAT_VECTOR", ins={"Value": pos}))
    dist = g.o(g.n("GeometryNodeFieldOnDomain", domain="POINT", data_type="FLOAT",
                   ins={"Value": g.val("DISTANCE", pos, ctr_pt)}))
    grow = I["Grow"]
    gw = g.smooth(grow, 0.0, 0.6)
    gs = g.smooth(grow, 0.35, 1.0)
    gd = g.smooth(grow, 0.6, 1.0)
    seed = I["Seed"]

    def frame(per):
        i = g.o(g.n("GeometryNodeInputIndex"))
        s = g.m("FLOOR", g.m("DIVIDE", i, per))
        j = g.m("SUBTRACT", i, g.m("MULTIPLY", s, per))
        c = g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="CURVE",
                    ins={"Geometry": curves, "Value": pos, "Index": s}))
        rs = g.o(g.n("GeometryNodeSampleIndex", data_type="FLOAT", domain="CURVE",
                     ins={"Geometry": curves, "Value": dist, "Index": s}))
        R = g.switch("FLOAT", g.compare("FLOAT", "GREATER_THAN", I["Crown Size"], 0.0),
                     g.m("MAXIMUM", rs, g.m("MULTIPLY", T, 4.0)), I["Crown Size"])
        n = _surface_normal(g, I, c)
        ref = g.switch("VECTOR", g.compare("FLOAT", "LESS_THAN", g.m("ABSOLUTE", g.o(g.sep(n), "Z")), 0.9),
                       g.xyz(1, 0, 0), g.xyz(0, 0, 1))
        a = g.vec("NORMALIZE", g.vec("CROSS_PRODUCT", n, ref))
        b = g.vec("CROSS_PRODUCT", n, a)
        sid = g.m("ADD", g.m("MULTIPLY", s, 7919), seed)
        return j, s, sid, c, R, n, a, b

    def radial(a, b, th):
        return g.vec("ADD", g.vec("SCALE", a, scale=g.m("COSINE", th)), g.vec("SCALE", b, scale=g.m("SINE", th)))

    N = I["Spikes"]
    phase = lambda sid: g.rand("FLOAT", 0.0, 2 * math.pi, 41, sid)

    def spike_dir(sid, sp, a, b, n):
        jit = g.rand("FLOAT", -0.3, 0.3, 42, g.m("ADD", g.m("MULTIPLY", sid, 131), sp))
        th = g.m("MULTIPLY", g.m("ADD", g.m("ADD", sp, 0.25), jit), g.m("DIVIDE", 2 * math.pi, N))
        th = g.m("SUBTRACT", th, g.m("DIVIDE", phase(sid), N))
        dr = radial(a, b, th)
        return th, dr

    H = lambda R: g.m("MULTIPLY", g.m("MULTIPLY", I["Crown Height"], R), gw)
    up = g.m("SUBTRACT", 1.0, I["Tilt"])

    # wall: a flared sheet whose rim rises into the spikes
    Aw, Bw = 320, 36
    per = Aw * Bw
    j, s, sid, c, R, n, a, b = frame(per)
    ai = g.m("FLOORED_MODULO", j, Aw)
    v = g.m("DIVIDE", g.m("FLOOR", g.m("DIVIDE", j, Aw)), Bw - 1)
    th = g.m("MULTIPLY", ai, 2 * math.pi / Aw)
    wave = g.m("ADD", 1.0, g.m("MULTIPLY", 0.3, g.m("SINE", g.m("ADD", g.m("MULTIPLY", th, N), phase(sid)))))
    h = H(R)
    v2 = g.m("MULTIPLY", v, v)
    rad = g.m("ADD", g.m("MULTIPLY", R, g.m("ADD", 1.0, g.m("MULTIPLY", I["Flare"], v2))),
              g.m("MULTIPLY", g.m("MULTIPLY", I["Tilt"], h), g.m("MULTIPLY", v, 1.5)))
    z = g.m("MULTIPLY", g.m("MULTIPLY", h, g.m("MULTIPLY", v, wave)), up)
    p = g.vec("ADD", g.vec("ADD", c, g.vec("SCALE", radial(a, b, th), scale=rad)), g.vec("SCALE", n, scale=z))
    wr = g.m("MULTIPLY", g.m("MULTIPLY", R, I["Wall"]), g.m("MULTIPLY_ADD", v, -0.25, 1.0))
    wall = g.o(g.n("GeometryNodePoints", ins={"Count": g.m("MULTIPLY", C, per), "Position": p, "Radius": wr}))
    wall = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT", ins={
        "Geometry": wall, "Selection": g.compare("FLOAT", "LESS_THAN", gw, 0.02)}))

    # spikes rising from the rim, bulbing at the tips
    K = 24
    per = g.m("MULTIPLY", N, K)
    j, s, sid, c, R, n, a, b = frame(per)
    sp = g.m("FLOOR", g.m("DIVIDE", j, K))
    t = g.m("DIVIDE", g.m("SUBTRACT", j, g.m("MULTIPLY", sp, K)), K - 1)
    th, dr = spike_dir(sid, sp, a, b, n)
    h = H(R)
    root_r = g.m("ADD", g.m("MULTIPLY", R, g.m("ADD", 1.0, I["Flare"])), g.m("MULTIPLY", g.m("MULTIPLY", I["Tilt"], h), 1.5))
    root = g.vec("ADD", g.vec("ADD", c, g.vec("SCALE", dr, scale=root_r)), g.vec("SCALE", n, scale=g.m("MULTIPLY", g.m("MULTIPLY", h, 1.3), up)))
    d = g.vec("NORMALIZE", g.vec("ADD", g.vec("SCALE", dr, scale=g.m("ADD", g.m("MULTIPLY_ADD", I["Flare"], 0.5, 0.12), g.m("MULTIPLY", I["Tilt"], 3.0))),
                                 g.vec("SCALE", n, scale=up)))
    rid = g.m("ADD", g.m("MULTIPLY", sid, 131), sp)
    Ls = g.m("MULTIPLY", g.m("MULTIPLY", g.m("MULTIPLY", I["Spike Length"], R), g.rand("FLOAT", 0.45, 1.4, 43, rid)), gs)
    p = g.vec("ADD", root, g.vec("SCALE", d, scale=g.m("MULTIPLY", Ls, t)))
    sr = g.m("MULTIPLY", g.m("MULTIPLY", g.m("MULTIPLY", R, I["Wall"]), g.m("MULTIPLY_ADD", t, -0.35, 0.95)),
             g.m("ADD", 1.0, g.m("MULTIPLY", 0.45, g.smooth(t, 0.75, 1.0))))
    spikes = g.o(g.n("GeometryNodePoints", ins={"Count": g.m("MULTIPLY", C, per), "Position": p, "Radius": sr}))
    spikes = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT", ins={
        "Geometry": spikes, "Selection": g.compare("FLOAT", "LESS_THAN", gs, 0.02)}))

    # droplets pinching off the spike tips
    per = g.m("MULTIPLY", N, 2)
    j, s, sid, c, R, n, a, b = frame(per)
    sp = g.m("FLOOR", g.m("DIVIDE", j, 2))
    m2 = g.m("SUBTRACT", j, g.m("MULTIPLY", sp, 2))
    th, dr = spike_dir(sid, sp, a, b, n)
    h = H(R)
    root_r = g.m("ADD", g.m("MULTIPLY", R, g.m("ADD", 1.0, I["Flare"])), g.m("MULTIPLY", g.m("MULTIPLY", I["Tilt"], h), 1.5))
    root = g.vec("ADD", g.vec("ADD", c, g.vec("SCALE", dr, scale=root_r)), g.vec("SCALE", n, scale=g.m("MULTIPLY", g.m("MULTIPLY", h, 1.3), up)))
    d = g.vec("NORMALIZE", g.vec("ADD", g.vec("SCALE", dr, scale=g.m("ADD", g.m("MULTIPLY_ADD", I["Flare"], 0.5, 0.12), g.m("MULTIPLY", I["Tilt"], 3.0))),
                                 g.vec("SCALE", n, scale=up)))
    rid = g.m("ADD", g.m("MULTIPLY", sid, 131), sp)
    Ls = g.m("MULTIPLY", g.m("MULTIPLY", I["Spike Length"], R), g.rand("FLOAT", 0.45, 1.4, 43, rid))
    did = g.m("ADD", g.m("MULTIPLY", rid, 2), m2)
    along = g.m("ADD", g.m("ADD", 1.2, g.m("MULTIPLY", m2, 0.45)), g.rand("FLOAT", 0.0, 0.3, 44, did))
    p = g.vec("ADD", root, g.vec("SCALE", d, scale=g.m("MULTIPLY", Ls, along)))
    dr_ = g.m("MULTIPLY", g.m("MULTIPLY", R, I["Wall"]), g.rand("FLOAT", 0.9, 1.6, 45, did))
    drops = g.o(g.n("GeometryNodePoints", ins={"Count": g.m("MULTIPLY", C, per), "Position": p, "Radius": dr_}))
    drops = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT", ins={
        "Geometry": drops,
        "Selection": g.compare("FLOAT", "GREATER_THAN", g.rand("FLOAT", 0.0, 1.0, 46, did),
                               g.m("MULTIPLY", I["Droplets"], gd))}))

    # puddle
    P = 6000
    j, s, sid, c, R, n, a, b = frame(P)
    rp = g.m("MULTIPLY", g.m("MULTIPLY", I["Pool"], R), g.m("SQRT", g.m("DIVIDE", g.m("ADD", j, 0.5), P)))
    ang = g.m("MULTIPLY", j, 2.39996323)
    pr = g.m("MULTIPLY", g.m("MULTIPLY", R, I["Wall"]), 1.15)
    p = g.vec("ADD", g.vec("ADD", c, g.vec("SCALE", radial(a, b, ang), scale=rp)),
              g.vec("SCALE", n, scale=g.m("MULTIPLY", pr, -0.3)))
    pool = g.o(g.n("GeometryNodePoints", ins={"Count": g.m("MULTIPLY", C, P), "Position": p, "Radius": pr}))
    pool = g.o(g.n("GeometryNodeDeleteGeometry", domain="POINT", ins={
        "Geometry": pool, "Selection": g.compare("FLOAT", "LESS_THAN", I["Pool"], 0.01)}))
    return _join(g, wall, spikes, drops, pool)


def _join(g, *geos):
    j = g.n("GeometryNodeJoinGeometry")
    for x in reversed(geos):
        g.t.links.new(x, j.inputs[0])
    return g.o(j)


def _surface(g, I, pts):
    """Points -> SDF -> filleted, smoothed liquid mesh."""
    rad = g.o(g.n("GeometryNodeInputRadius"))
    stat = g.n("GeometryNodeAttributeStatistic", data_type="FLOAT", domain="POINT", ins={"Geometry": pts, "Attribute": rad})
    bb = g.n("GeometryNodeBoundBox", ins={"Geometry": pts})
    ext = g.sep(g.vec("SUBTRACT", g.o(bb, "Max"), g.o(bb, "Min")))
    size = g.m("MAXIMUM", g.m("MAXIMUM", g.o(ext, "X"), g.o(ext, "Y")), g.o(ext, "Z"))
    mean = g.m("MAXIMUM", g.o(stat, "Mean"), 0.0001)
    vp = g.o(g.n("GeometryNodeIsViewport"))
    vs_view = g.m("MAXIMUM", g.m("DIVIDE", mean, I["Detail"]), g.m("DIVIDE", size, 320.0))
    vs_rend = g.m("MAXIMUM", g.m("DIVIDE", mean, g.m("MULTIPLY", I["Detail"], I["Render Detail"])), g.m("DIVIDE", size, 900.0))
    vs = g.m("MAXIMUM", g.switch("FLOAT", vp, vs_rend, vs_view), 0.0002)
    sdf = g.o(g.n("GeometryNodePointsToSDFGrid", ins={"Points": pts, "Radius": rad, "Voxel Size": vs}))
    sdf = g.o(g.n("GeometryNodeSDFGridFillet", ins={"Grid": sdf, "Iterations": I["Smooth"]}))
    sdf = g.o(g.n("GeometryNodeSDFGridMean", ins={"Grid": sdf, "Width": 1, "Iterations": I["Smooth"]}))
    mesh = g.o(g.n("GeometryNodeGridToMesh", ins={"Grid": sdf, "Threshold": 0.0, "Adaptivity": 0.0}))
    mesh = g.o(g.n("GeometryNodeSetShadeSmooth", ins={"Mesh": mesh, "Shade Smooth": True}))
    return g.o(g.n("GeometryNodeSetMaterial", ins={"Geometry": mesh, "Material": I["Material"]}))


def build():
    g = G(GROUP)
    I = _inputs(g)
    pts = _curve_prep(g, I)
    stream = _stream(g, I, pts)
    smear = _smear(g, I, pts)
    crown = _crown(g, I)
    is_smear = g.compare("INT", "EQUAL", I["Style"], 1)
    is_crown = g.compare("INT", "EQUAL", I["Style"], 2)
    pts = g.switch("GEOMETRY", is_crown, g.switch("GEOMETRY", is_smear, stream, smear), crown)
    g.output(_surface(g, I, pts))
    g.t["as_ver"] = VERSION
    return g.t


def ensure_group():
    ng = bpy.data.node_groups.get(GROUP)
    if ng is None or ng.get("as_ver") != VERSION:
        ng = build()
    return ng


# --------------------------------------------------------------------------- modifier access

MOD = "Aether Splash"


def modifier(ob):
    if ob is None:
        return None
    m = ob.modifiers.get(MOD)
    return m if m is not None and m.type == "NODES" else None


def slot(mod, name):
    item = next((i for i in mod.node_group.interface.items_tree
                 if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name), None)
    return getattr(mod.properties.inputs, item.identifier) if item is not None else None


def get(mod, name):
    s = slot(mod, name)
    return s.value if s is not None else None


def set_values(mod, values):
    for k, v in values.items():
        s = slot(mod, k)
        if s is not None:
            s.value = v
