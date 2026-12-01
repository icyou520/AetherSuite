"""Scene wind shared by the Aether add-ons (copied into each add-on).

A scene wind is an ordinary Blender Wind force field. Every Aether solver reads it the same way:
  arrow (the empty's +Z axis) = direction the air flows
  Strength                    = wind speed in m/s
  Noise                       = gustiness (0 calm .. 1 very gusty)
so one wind object blows smoke, cloth, balloons, particles, spray and rubble together."""

import math

import numpy as np

AIR = 1.204
NAME = "Aether Wind"


def fields(scene, exclude=()):
    """Enabled, visible Wind force fields (on empties) in the scene."""
    out = []
    for ob in scene.objects:
        if ob.type != "EMPTY":
            continue
        fd = ob.field
        if fd is None or fd.type != "WIND" or ob.hide_viewport or ob.name in exclude:
            continue
        try:
            if not ob.visible_get():
                continue
        except RuntimeError:
            pass
        out.append(ob)
    return out


def sample(scene, exclude=()):
    """(velocity m/s as float64[3], gust 0..2) of the scene wind at the current frame, or None when calm."""
    vel = np.zeros(3)
    gust = 0.0
    any_ = False
    for ob in fields(scene, exclude):
        d = np.array(ob.matrix_world.col[2][:3], np.float64)
        n = np.linalg.norm(d)
        if n < 1e-12:
            continue
        vel += d / n * float(ob.field.strength)
        gust = max(gust, min(2.0, max(0.0, float(ob.field.noise))))
        any_ = True
    return (vel, gust) if any_ else None


def series(scene, f0, f1, exclude=()):
    """Per-frame scene wind for frames f0..f1 (list of (vel, gust)), or None when no frame has wind.
    Leaves the scene on the frame it was on."""
    if not fields(scene, exclude):
        return None
    keep = scene.frame_current
    out = []
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        w = sample(scene, exclude)
        out.append(w if w is not None else (np.zeros(3), 0.0))
    scene.frame_set(keep)
    return out


def gusty(vel, gust, t, seed=0.0):
    """Wind velocity with smooth gusts in speed (for solvers without their own gust model)."""
    if gust <= 0.0:
        return np.asarray(vel, np.float64)
    s = 1.0 + gust * 0.5 * (math.sin(1.3 * t + seed) + 0.6 * math.sin(2.9 * t + 1.7 * seed + 1.1)
                           + 0.3 * math.sin(6.1 * t + 0.4 * seed + 2.3))
    return np.asarray(vel, np.float64) * max(0.0, s)


def describe(scene):
    """Short UI text for the scene wind, or ''."""
    w = sample(scene)
    if w is None:
        return ""
    sp = float(np.linalg.norm(w[0]))
    return f"Scene wind {sp:.1f} m/s" + (f", gusts {w[1]:.1f}" if w[1] > 0 else "")


def add(context, speed=6.0, gust=0.3):
    """Create a wind object at the 3D cursor blowing along +X; returns it."""
    import bpy
    bpy.ops.object.effector_add(type="WIND", location=context.scene.cursor.location,
                                rotation=(0.0, math.pi / 2, 0.0))
    ob = context.view_layer.objects.active
    ob.name = NAME
    ob.empty_display_size = 1.5
    ob.field.shape = "PLANE"
    ob.field.strength = speed
    ob.field.noise = gust
    ob.field.flow = 0.0
    ob["aether_wind"] = True
    return ob
