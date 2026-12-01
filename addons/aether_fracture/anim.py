"""Animated-object helpers shared by the Aether solvers (copied into each add-on)."""

import numpy as np


def _has_anim(idb):
    ad = getattr(idb, "animation_data", None)
    return bool(ad and (ad.action or len(ad.drivers) or len(ad.nla_tracks)))


def is_animated(ob, _depth=0):
    """True when the object moves or deforms over time: keyframes, drivers, constraints, an animated
    parent, animated shape keys, or a deforming modifier driven by an animated object (armature, hook...)."""
    if ob is None or _depth > 8:
        return False
    if _has_anim(ob) or len(ob.constraints):
        return True
    if ob.parent is not None and is_animated(ob.parent, _depth + 1):
        return True
    data = getattr(ob, "data", None)
    if data is not None and _has_anim(data):
        return True
    keys = getattr(data, "shape_keys", None) if data is not None else None
    if keys is not None and _has_anim(keys):
        return True
    for m in getattr(ob, "modifiers", ()):
        for attr in ("object", "target"):
            other = getattr(m, attr, None)
            if other is not None and other != ob and is_animated(other, _depth + 1):
                return True
    return False


def scene_range(scene):
    return scene.frame_start, max(scene.frame_start + 1, scene.frame_end)


def start_velocity(scene, ob, points_world, f0, time_scale=1.0):
    """Per-point world velocity (m/s) the object's transform gives `points_world` at frame f0
    (central difference over f0..f0+1; rigid transform only)."""
    fps = scene.render.fps / scene.render.fps_base
    keep = scene.frame_current
    scene.frame_set(f0)
    m0 = np.array(ob.matrix_world, np.float64)
    scene.frame_set(f0 + 1)
    m1 = np.array(ob.matrix_world, np.float64)
    scene.frame_set(keep)
    D = m1 @ np.linalg.inv(m0)
    p = np.asarray(points_world, np.float64)
    moved = p @ D[:3, :3].T + D[:3, 3]
    return ((moved - p) * fps / max(time_scale, 1e-6)).astype(np.float32)
