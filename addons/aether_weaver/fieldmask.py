"""Read an Aether Fields bake: a 0..1 value per vertex per frame.

Shared verbatim by every Aether simulation so they can use a field as an emitter or mask without the
Fields add-on being installed. An object can carry several field layers:
    ob["afd_layers"]  {layer name: folder}
    ob["afd_dir"]     folder of the active layer (used when a sim names no layer, or a layer that is gone)
Each folder holds:
    meta.json   {"start": int, "frames": int, "verts": int, ...}
    mask.npy    uint8 [frames, verts]   (final output after the layer's remap settings)"""

import json
import os

import numpy as np

_cache = {}


def _open(d):
    meta_p = os.path.join(d, "meta.json")
    try:
        stamp = os.path.getmtime(meta_p)
    except OSError:
        return None
    hit = _cache.get(d)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    try:
        with open(meta_p) as fh:
            meta = json.load(fh)
        arr = np.load(os.path.join(d, "mask.npy"), mmap_mode="r")
    except (OSError, ValueError):
        return None
    _cache[d] = (stamp, meta, arr)
    return meta, arr


def bpy_path(p):
    try:
        import bpy
        return bpy.path.abspath(p)
    except Exception:
        return p


def _folder(ob, layer=""):
    if ob is None:
        return None
    if layer:
        lays = ob.get("afd_layers")
        if lays is not None and layer in lays:
            return lays[layer]
    return ob.get("afd_dir") or None


def layers(ob):
    """Names of the object's baked field layers."""
    lays = ob.get("afd_layers") if ob is not None else None
    return list(lays.keys()) if lays else ([""] if ob is not None and ob.get("afd_dir") else [])


def has_field(ob, layer=""):
    d = _folder(ob, layer)
    return bool(d) and _open(bpy_path(d)) is not None


def weights(ob, frame, nverts=None, layer=""):
    """float32[verts] for a (possibly fractional) frame, or None if the object has no usable field.
    Frames before / after the bake hold the first / last baked frame."""
    d = _folder(ob, layer)
    if not d:
        return None
    got = _open(bpy_path(d))
    if got is None:
        return None
    meta, arr = got
    if nverts is None and getattr(ob, "type", "") == "MESH":
        nverts = len(ob.data.vertices)
    if nverts is not None and arr.shape[1] != nverts:
        return None
    x = min(max(float(frame) - meta["start"], 0.0), arr.shape[0] - 1)
    a = int(x)
    b = min(a + 1, arr.shape[0] - 1)
    t = x - a
    w = arr[a].astype(np.float32)
    if t > 1e-4 and b != a:
        w += (arr[b].astype(np.float32) - w) * t
    return w * (1.0 / 255.0)


def label(ob, layer=""):
    """Short description for UI, e.g. 'Ivy · Vines · Area'."""
    d = _folder(ob, layer)
    got = _open(bpy_path(d)) if d else None
    if not got:
        return ""
    m = got[0]
    name = m.get("layer", "")
    return " · ".join(x for x in (name, m.get("solver_label", "Field"), m.get("channel_label", "")) if x)


def draw_picker(layout, item, ob, prop="field_layer"):
    """Field box header for a simulation: which of the object's field layers to follow."""
    cur = getattr(item, prop, None)
    layout.label(text=f"Aether Field: {label(ob, cur or '')}", icon="FORCE_FORCE")
    if cur is None:
        return
    if len(layers(ob)) > 1 or cur:
        f = getattr(ob, "aether_field", None)
        if f is not None and hasattr(f, "layers"):
            layout.prop_search(item, prop, f, "layers", text="Layer")
        else:
            layout.prop(item, prop, text="Layer")
