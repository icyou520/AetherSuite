"""Property factories whose updates trigger a recook, plus parameter evaluation (expressions, keyframes)."""

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       IntVectorProperty, PointerProperty, StringProperty)
import numpy as np


# Uniform vector locking: (tree_ptr, node_name, prop_name) -> locked, plus last-seen tuple for delta detection
LOCKED_VECS = set()
_LAST_VEC = {}
_IN_VEC_SYNC = False


def vec_key(node, prop_name):
    try:
        return (node.id_data.as_pointer(), node.name, prop_name)
    except Exception:
        return (0, getattr(node, "name", ""), prop_name)


def is_vec_locked(node, prop_name):
    return vec_key(node, prop_name) in LOCKED_VECS


def set_vec_locked(node, prop_name, locked):
    k = vec_key(node, prop_name)
    if locked:
        LOCKED_VECS.add(k)
        try:
            _LAST_VEC[k] = tuple(getattr(node, prop_name))
        except Exception:
            pass
    else:
        LOCKED_VECS.discard(k)
        _LAST_VEC.pop(k, None)


def _sync_locked_vectors(node):
    """When a locked vector parameter has a single component edited, propagate to all components."""
    global _IN_VEC_SYNC
    if _IN_VEC_SYNC or not LOCKED_VECS or not hasattr(node, "id_data") or node.id_data is None:
        return
    try:
        tptr = node.id_data.as_pointer()
        nname = node.name
    except Exception:
        return
    keys = [k for k in LOCKED_VECS if k[0] == tptr and k[1] == nname]
    if not keys:
        return
    _IN_VEC_SYNC = True
    try:
        for k in keys:
            pname = k[2]
            if not hasattr(node, pname):
                continue
            cur = tuple(getattr(node, pname))
            prev = _LAST_VEC.get(k)
            if prev is None or len(prev) != len(cur):
                _LAST_VEC[k] = cur
                continue
            changed = [i for i in range(len(cur)) if abs(float(cur[i]) - float(prev[i])) > 1e-7]
            if len(changed) == 1:
                idx = changed[0]
                is_int = isinstance(cur[0], int)
                all_eq = all(abs(float(x) - float(prev[0])) <= 1e-6 for x in prev)
                if all_eq or abs(float(prev[idx])) <= 1e-7:
                    synced = tuple(int(cur[idx]) if is_int else float(cur[idx]) for _ in cur)
                else:
                    ratio = float(cur[idx]) / float(prev[idx])
                    if is_int:
                        synced = tuple(max(1, int(round(float(x) * ratio))) for x in prev)
                    else:
                        synced = tuple(float(x) * ratio for x in prev)
                setattr(node, pname, synced)
                _LAST_VEC[k] = tuple(getattr(node, pname))
            elif len(changed) > 1:
                # Multi-component assignment (e.g. script/preset): record without overriding
                _LAST_VEC[k] = cur
    finally:
        _IN_VEC_SYNC = False


def touch(self, context):
    from . import cook
    _sync_locked_vectors(self)
    cook.schedule(getattr(self, "id_data", None))


def _slider_max(default, floor):
    """Slider range for a parameter without one: the first 1-2-5 step at least 4x the default."""
    need = max(abs(default) * 4, floor)
    m = 1
    while True:
        for k in (1, 2, 5):
            if k * m >= need:
                return k * m
        m *= 10


def _slider_range(default, min, max, smin, smax, floor):
    # Soft range only: drag and slider stay inside it, typing and the step ladder can go past.
    if smax is None and max is None:
        smax = _slider_max(default, floor)
        if min is not None and smax <= min:
            smax = None
    if smin is None and min is None and smax is not None:
        smin = -smax if max is None or max > 0 else None
    return smin, smax


def F(name, default=0.0, min=None, max=None, smin=None, smax=None, subtype="NONE", desc="", unit="NONE", step=10):
    kw = dict(name=name, default=default, update=touch, description=desc, subtype=subtype, unit=unit, step=step)
    if subtype not in ("FACTOR", "PERCENTAGE"):
        smin, smax = _slider_range(default, min, max, smin, smax, 1.0)
    for k, v in (("min", min), ("max", max), ("soft_min", smin), ("soft_max", smax)):
        if v is not None:
            kw[k] = v
    return FloatProperty(**kw)


def V(name, default=(0.0, 0.0, 0.0), subtype="XYZ", size=None, min=None, max=None, desc="", unit="NONE"):
    kw = dict(name=name, default=default, size=size or len(default), subtype=subtype, update=touch, description=desc,
              unit=unit)
    if min is not None:
        kw["min"] = min
    if max is not None:
        kw["max"] = max
    return FloatVectorProperty(**kw)


def C(name, default=(1.0, 1.0, 1.0), desc=""):
    return FloatVectorProperty(name=name, default=default, size=len(default), subtype="COLOR", min=0.0, soft_max=1.0,
                               update=touch, description=desc)


def I(name, default=0, min=None, max=None, smin=None, smax=None, desc=""):
    kw = dict(name=name, default=default, update=touch, description=desc)
    smin, smax = _slider_range(default, min, max, smin, smax, 10)
    for k, v in (("min", min), ("max", max), ("soft_min", smin), ("soft_max", smax)):
        if v is not None:
            kw[k] = v
    return IntProperty(**kw)


def IV(name, default=(1, 1, 1), min=None, desc=""):
    kw = dict(name=name, default=default, size=len(default), update=touch, description=desc)
    if min is not None:
        kw["min"] = min
    return IntVectorProperty(**kw)


def B(name, default=False, desc=""):
    return BoolProperty(name=name, default=default, update=touch, description=desc)


def E(name, items, default=None, desc=""):
    items = [(i, i.replace("_", " ").title(), "") if isinstance(i, str) else i for i in items]
    return EnumProperty(name=name, items=items, default=default or items[0][0], update=touch, description=desc)


def S(name, default="", subtype="NONE", desc=""):
    return StringProperty(name=name, default=default, subtype=subtype, update=touch, description=desc)


def O(name, poll=None, desc=""):
    kw = dict(name=name, type=bpy.types.Object, update=touch, description=desc)
    if poll:
        kw["poll"] = poll
    return PointerProperty(**kw)


def M(name, desc=""):
    return PointerProperty(name=name, type=bpy.types.Material, update=touch, description=desc)


def NG(name, poll=None, desc=""):
    kw = dict(name=name, type=bpy.types.NodeTree, update=touch, description=desc)
    if poll:
        kw["poll"] = poll
    return PointerProperty(**kw)


def COL(name, desc=""):
    return PointerProperty(name=name, type=bpy.types.Collection, update=touch, description=desc)


class APR_Expr(bpy.types.PropertyGroup):
    param: StringProperty(description="Parameter identifier controlled by this expression")
    text: StringProperty(name="Expression", update=touch,
                         description="Expression: $F $T $FPS, ch(\"../node/parm\"), npoints(0), sin() in degrees, ...")
    enabled: BoolProperty(default=True, update=touch, description="Evaluate this parameter as an expression instead of a static value")


class APR_Spare(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="amount", update=touch, description="Spare parameter name referenced via ch(\"name\") in Aether Script or expressions")
    kind: EnumProperty(items=[("FLOAT", "Float", ""), ("INT", "Integer", ""), ("VECTOR", "Vector", ""),
                              ("COLOR", "Color", ""), ("STRING", "String", "")], default="FLOAT", update=touch,
                       description="Data type of this spare parameter")
    f: FloatProperty(name="Value", update=touch, description="Float value of this spare parameter")
    i: IntProperty(name="Value", update=touch, description="Integer value of this spare parameter")
    v: FloatVectorProperty(name="Value", size=3, update=touch, description="3D vector value of this spare parameter")
    c: FloatVectorProperty(name="Value", size=3, subtype="COLOR", default=(1, 1, 1), min=0, soft_max=1, update=touch,
                           description="RGB color value of this spare parameter")
    s: StringProperty(name="Value", update=touch, description="String value of this spare parameter")

    def value(self):
        return {"FLOAT": self.f, "INT": self.i, "VECTOR": tuple(self.v), "COLOR": tuple(self.c), "STRING": self.s}[self.kind]


class APR_RampStop(bpy.types.PropertyGroup):
    pos: FloatProperty(name="Pos", default=0.0, min=0.0, max=1.0, update=touch, description="Normalized horizontal position along the ramp (0 = start, 1 = end)")
    val: FloatProperty(name="Value", default=0.0, update=touch, description="Output float value at this ramp stop")
    col: FloatVectorProperty(name="Color", size=3, subtype="COLOR", default=(1.0, 1.0, 1.0), min=0.0, soft_max=1.0,
                             update=touch, description="RGB color at this ramp stop")
    interp: EnumProperty(name="Interp", items=[("LINEAR", "Linear", ""), ("SMOOTH", "Smooth", ""),
                                               ("CONSTANT", "Constant", "")], default="LINEAR", update=touch,
                         description="Interpolation mode from this stop to the next (Linear, Smooth cubic, or Constant step)")


class APR_Ramp(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="ramp", update=touch, description="Ramp name referenced via chramp(\"name\", u) in Aether Script")
    kind: EnumProperty(name="Type", items=[("FLOAT", "Float", "Spline float ramp"),
                                           ("COLOR", "Color", "RGB color ramp")], default="FLOAT", update=touch,
                       description="Choose scalar Float curve or RGB Color gradient ramp")
    stops: CollectionProperty(type=APR_RampStop)

    def key(self):
        return (self.name, self.kind,
                tuple((round(s.pos, 6), round(s.val, 6), tuple(round(c, 5) for c in s.col), s.interp)
                      for s in self.stops))


def ensure_ramp(node, name, kind="FLOAT"):
    for r in node.ramps:
        if r.name == name:
            return r
    r = node.ramps.add()
    r.name = name
    r.kind = kind
    s0 = r.stops.add()
    s0.pos, s0.val, s0.col, s0.interp = 0.0, 0.0, (0.0, 0.0, 0.0), "LINEAR"
    s1 = r.stops.add()
    s1.pos, s1.val, s1.col, s1.interp = 1.0, 1.0, (1.0, 1.0, 1.0), "LINEAR"
    return r


def eval_ramp(ramp, u):
    """Evaluate an APR_Ramp at scalar or numpy array u in [0, 1]."""
    scalar = not isinstance(u, np.ndarray)
    arr = np.clip(np.asarray(u, np.float64), 0.0, 1.0)
    flat = arr.reshape(-1)
    is_col = ramp is not None and ramp.kind == "COLOR"
    if ramp is None or len(ramp.stops) == 0:
        out = np.repeat(flat[:, None], 3, axis=1) if is_col else flat.copy()
        return tuple(float(x) for x in out[0]) if (scalar and is_col) else (float(out[0]) if scalar else out)
    stops = sorted(ramp.stops, key=lambda s: s.pos)
    pos = np.array([s.pos for s in stops], np.float64)
    vals = np.array([tuple(s.col) for s in stops], np.float64) if is_col else np.array([s.val for s in stops], np.float64)
    if len(stops) == 1:
        out = np.repeat(vals[:1], len(flat), axis=0) if is_col else np.full(len(flat), vals[0], np.float64)
    else:
        idx = np.searchsorted(pos, flat, side="right") - 1
        idx = np.clip(idx, 0, len(stops) - 2)
        p0, p1 = pos[idx], pos[idx + 1]
        span = p1 - p0
        t = np.where(span > 1e-12, np.clip((flat - p0) / np.where(span > 1e-12, span, 1.0), 0.0, 1.0), 0.0)
        interps = np.array([0 if s.interp == "LINEAR" else (1 if s.interp == "SMOOTH" else 2) for s in stops])[idx]
        t = np.where(interps == 1, t * t * (3.0 - 2.0 * t), np.where(interps == 2, 0.0, t))
        v0, v1 = vals[idx], vals[idx + 1]
        out = v0 + (v1 - v0) * (t[:, None] if is_col else t)
        below = flat <= pos[0]
        above = flat >= pos[-1]
        if below.any():
            out[below] = vals[0]
        if above.any():
            out[above] = vals[-1]
    if scalar:
        return tuple(float(x) for x in out[0]) if is_col else float(out[0])
    return out.reshape(arr.shape + ((3,) if is_col else ()))


CLASSES = (APR_Expr, APR_Spare, APR_RampStop, APR_Ramp)
