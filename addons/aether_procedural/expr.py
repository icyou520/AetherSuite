"""HScript-style parameter expressions: $F, $T, ch("../node/parm"), npoints(0), trig in degrees."""

import math
import re

import numpy as np

_VAR = re.compile(r"\$([A-Z]+)")
TIME_TOKENS = re.compile(r"\$(F|FF|T|SF)\b|\b(F|FF|T)\b")
_cache = {}


def is_time_dependent(text):
    return bool(TIME_TOKENS.search(text or ""))


def _compile(text):
    c = _cache.get(text)
    if c is None:
        src = _VAR.sub(lambda m: "_v_" + m.group(1), text.strip())
        c = compile(src, "<expr>", "eval")
        if len(_cache) > 2000:
            _cache.clear()
        _cache[text] = c
    return c


def _deg(f):
    return lambda x: f(math.radians(x))


def _adeg(f):
    return lambda x: math.degrees(f(x))


def _rand(seed):
    x = math.sin(float(seed) * 12.9898 + 78.233) * 43758.5453
    return x - math.floor(x)


def _fit(v, a, b, c, d):
    t = 0.0 if b == a else (v - a) / (b - a)
    t = min(max(t, 0.0), 1.0)
    return c + (d - c) * t


BASE = {
    "sin": _deg(math.sin), "cos": _deg(math.cos), "tan": _deg(math.tan),
    "asin": _adeg(math.asin), "acos": _adeg(math.acos), "atan": _adeg(math.atan),
    "atan2": lambda y, x: math.degrees(math.atan2(y, x)),
    "sqrt": math.sqrt, "pow": math.pow, "exp": math.exp, "log": math.log, "log10": math.log10,
    "abs": abs, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "round": round, "int": int,
    "float": float, "str": str, "len": len, "rint": round,
    "clamp": lambda v, a, b: min(max(v, a), b), "fit": _fit, "fit01": lambda v, c, d: _fit(v, 0, 1, c, d),
    "lerp": lambda a, b, t: a + (b - a) * t, "smooth": lambda a, b, v: _fit(v, a, b, 0, 1) ** 2 * (3 - 2 * _fit(v, a, b, 0, 1)),
    "rand": _rand, "deg": math.degrees, "rad": math.radians, "noise": None,
    "PI": math.pi, "E": math.e, "pi": math.pi, "True": True, "False": False,
}


def _noise(x, y=0.0, z=0.0):
    from . import noise
    return float(noise.perlin(np.array([[x, y, z]], np.float64))[0])


BASE["noise"] = _noise


class ExprError(Exception):
    pass


def evaluate(text, node, ctx, depth=0):
    from . import cook
    if depth > 16:
        raise ExprError("expression reference loop")
    sc = ctx.scene
    ns = dict(BASE)
    f = ctx.frame
    ns.update({
        "_v_F": int(round(f)), "_v_FF": f, "_v_SF": f, "_v_T": f / ctx.fps, "_v_FPS": ctx.fps,
        "_v_FSTART": sc.frame_start if sc else 1, "_v_FEND": sc.frame_end if sc else 250,
        "_v_RFSTART": sc.frame_start if sc else 1, "_v_RFEND": sc.frame_end if sc else 250,
        "_v_PI": math.pi, "_v_E": math.e, "_v_OS": node.name, "_v_HIP": ctx.hip,
        "F": int(round(f)), "FF": f, "T": f / ctx.fps,
        "_v_ITERATION": ctx.loop[-1][3] if getattr(ctx, "loop", None) else 0,
        "_v_NUMITERATIONS": ctx.loop[-1][4] if getattr(ctx, "loop", None) else 1,
    })

    def ch(path, comp=None):
        n, prop = cook.resolve_parm(node, path)
        if n is None:
            raise ExprError(f"ch(): no parameter '{path}'")
        v = n.parm_value(prop, ctx, depth + 1)
        if comp is not None and isinstance(v, (tuple, list)):
            v = v[comp]
        return v

    def _in(i):
        g = ctx.inputs_of(node, i)
        if g is None:
            raise ExprError(f"input {i} is not connected")
        return g

    def bbox(i, which):
        lo, hi = _in(i).bbox()
        w = which.upper().replace("D_", "")
        return {"XMIN": lo[0], "YMIN": lo[1], "ZMIN": lo[2], "XMAX": hi[0], "YMAX": hi[1], "ZMAX": hi[2],
                "XSIZE": hi[0] - lo[0], "YSIZE": hi[1] - lo[1], "ZSIZE": hi[2] - lo[2]}[w]

    def centroid(i, axis):
        lo, hi = _in(i).bbox()
        return float((lo[axis] + hi[axis]) * 0.5) if isinstance(axis, int) else float(((lo + hi) * 0.5)["XYZ".index(axis.upper()[-1])])

    def detail(i, name, comp=0):
        v = _in(i).detail.get(name)
        if v is None:
            return 0.0
        v = np.asarray(v).reshape(-1)
        return v[comp].item() if v.size > comp else 0.0

    def point(i, ptnum, name, comp=0):
        g = _in(i)
        if name == "P":
            return float(g.P[int(ptnum), comp])
        a = g.point.get(name)
        if a is None:
            return 0.0
        a = a[int(ptnum)]
        return a[comp].item() if np.ndim(a) else a.item()

    def prim(i, primnum, name, comp=0):
        a = _in(i).prim.get(name)
        if a is None:
            return 0.0
        a = a[int(primnum)]
        return a[comp].item() if np.ndim(a) else a.item()

    def chramp(name, u, comp=None):
        from .params import eval_ramp
        r = next((x for x in getattr(node, "ramps", ()) if x.name == name), None)
        v = eval_ramp(r, float(u))
        if comp is not None and isinstance(v, (tuple, list)):
            return v[int(comp)]
        return v

    ns.update({
        "ch": ch, "chf": ch, "chi": lambda p: int(ch(p)), "chs": lambda p: str(ch(p)), "chv": ch, "chramp": chramp,
        "npoints": lambda i=0: _in(i).npoints, "nprims": lambda i=0: _in(i).nprims,
        "npointsgroup": lambda i, g: int(_in(i).pgroups.get(g, np.zeros(0)).sum()),
        "bbox": bbox, "centroid": centroid, "detail": detail, "point": point, "prim": prim,
        "opname": lambda p=".": node.name if p == "." else p.split("/")[-1],
        "padzero": lambda w, v: str(int(v)).zfill(int(w)),
    })
    for sp in getattr(node, "spares", ()):
        ns.setdefault(sp.name, sp.value())
    try:
        return eval(_compile(text), {"__builtins__": {}}, ns)
    except ExprError:
        raise
    except Exception as e:
        raise ExprError(f"{type(e).__name__}: {e}")
