"""Aether Weaver test suite.

Run from the repo root (uses the add-ons in addons/, never your installed copy):
  BLENDER_USER_SCRIPTS=$PWD/tests/scripts /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tests/test_weaver.py
(tests/scripts/addons is a symlink to ../../addons; WT_ONLY=<text> runs only matching cases)

Imports real OBJ / FBX / glTF files plus hand-built transform cases, applies object presets and checks:
  settings   - every selected object gets the preset's values; the panel shows the active object
  alignment  - the bake's first frame sits exactly on the source object (world space)
  sanity     - a short bake with gravity stays finite, lands on the ground, doesn't explode
"""
import math
import os
import sys
import time
import traceback

import addon_utils
import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree

OUT = "/tmp/weaver_test"
os.makedirs(OUT, exist_ok=True)
bpy.context.preferences.use_preferences_save = False
for m in ("aether_weaver", "io_scene_fbx", "io_scene_gltf2"):
    addon_utils.enable(m, default_set=True)
from aether_weaver import bake, presets  # noqa: E402

RESULTS = []
ONLY = os.environ.get("WT_ONLY", "")


def log(*a):
    print("[wt]", *a, flush=True)


def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    log("PASS" if ok else "FAIL", name, detail)


# --------------------------------------------------------------------------- scene helpers

def reset():
    sc = bpy.context.scene
    try:
        bake.clear(sc)
    except Exception:
        pass
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.node_groups, bpy.data.actions):
        for d in list(coll):
            if d.users == 0:
                coll.remove(d)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    s = sc.aether_weaver
    s.objects.clear()
    s.colliders.clear()
    s.handles.clear()
    for p in s.bl_rna.properties:
        if not p.is_readonly and p.identifier not in ("objects", "colliders", "handles", "rna_type"):
            s.property_unset(p.identifier)
    sc.frame_start, sc.frame_end = 1, 250
    sc.frame_set(1)


def select(obs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or obs[0]


def world_verts(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def world_box(ob):
    P = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
    return P.min(0), P.max(0)


def out_verts(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def nearest_err(A, B):
    """Largest distance from a point of A to its nearest point of B."""
    if not len(A) or not len(B):
        return float("inf")
    kd = kdtree.KDTree(len(B))
    for i, p in enumerate(B):
        kd.insert(p, i)
    kd.balance()
    return max(kd.find(p)[2] for p in A)


def monkey(name="Monkey", subdiv=1):
    bpy.ops.mesh.primitive_monkey_add(size=0.5)
    o = bpy.context.active_object
    o.name = name
    if subdiv:
        m = o.modifiers.new("s", "SUBSURF")
        m.levels = subdiv
        bpy.ops.object.modifier_apply(modifier=m.name)
    return o


def cloth_grid(name="Sheet", size=1.0, cuts=24):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=size)
    o = bpy.context.active_object
    o.name = name
    return o


def sphere(name="Ball", r=0.25):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=r)
    o = bpy.context.active_object
    o.name = name
    return o


def cube(name="Block", size=0.4):
    bpy.ops.mesh.primitive_cube_add(size=size)
    o = bpy.context.active_object
    o.name = name
    return o


def strands(name="Strands", n=12, segs=10, length=0.4):
    verts, edges = [], []
    for i in range(n):
        x = (i - n / 2) * 0.03
        for j in range(segs + 1):
            verts.append((x, 0.0, -j * length / segs))
            if j:
                edges.append((len(verts) - 2, len(verts) - 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, edges, [])
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def bricks(name="Bricks"):
    """Loose cubes glued into a wall (Crumble preset)."""
    import bmesh
    bm = bmesh.new()
    for i in range(4):
        for k in range(3):
            r = bmesh.ops.create_cube(bm, size=0.1)
            bmesh.ops.translate(bm, verts=r["verts"], vec=(i * 0.102, 0, k * 0.102))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


SHAPES = dict(CLOTH=cloth_grid, BURN=cloth_grid, SHRINK_WRAP=cloth_grid, BALLOON=sphere, BALLOON_POP=sphere,
              PILLOW=cube, JELLY=monkey, WAX=monkey, HAIR=strands, SAND=cube, WET_SAND=cube, CRUMBLE=bricks,
              GOO=sphere, WATER=cube)


# --------------------------------------------------------------------------- checks

def apply_preset(obs, pid, active=None):
    select(obs, active)
    r = bpy.ops.aether_weaver.object_preset(pid=pid)
    return r


def check_settings(tag, obs, pid, active):
    s = bpy.context.scene.aether_weaver
    _l, _d, kind, values, _look, keys, _m = presets.OBJECT_PRESETS[pid]
    bad = []
    for o in obs:
        e = next((e for e in s.objects if e.object == o), None)
        if e is None:
            bad.append(f"{o.name} not in list")
            continue
        if e.kind != kind:
            bad.append(f"{o.name} kind {e.kind}!={kind}")
        for k, v in values.items():
            got = getattr(e, k)
            if isinstance(v, float) and not math.isclose(got, v, rel_tol=1e-5, abs_tol=1e-7):
                bad.append(f"{o.name}.{k}={got}!={v}")
            elif not isinstance(v, float) and got != v:
                bad.append(f"{o.name}.{k}={got}!={v}")
    act = s.objects[s.object_index].object if 0 <= s.object_index < len(s.objects) else None
    if act != active:
        bad.append(f"panel shows {act and act.name}, active is {active.name}")
    record(f"{tag} settings", not bad, "; ".join(bad[:4]))


def bake_frames(n, gravity=True, ground=True):
    s = bpy.context.scene.aether_weaver
    s.frame_start, s.frame_end = 1, n
    keep = (tuple(s.gravity), s.air_drag, s.use_ground)
    if not gravity:
        s.gravity = (0, 0, 0)
        s.air_drag = 0.0
    if not ground:
        s.use_ground = False
    t = time.time()
    try:
        r = bpy.ops.aether_weaver.simulate()
    finally:
        s.gravity, s.air_drag, s.use_ground = keep
    return r, time.time() - t


def coincident_pairs(S, size):
    """Index pairs of source vertices sitting on the same spot (split seams)."""
    q = np.round(S / (1e-6 * max(size, 1e-3))).astype(np.int64)
    _u, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    pairs = []
    for g in np.nonzero(cnt > 1)[0][:2000]:
        ids = np.nonzero(inv == g)[0]
        pairs += [(ids[0], j) for j in ids[1:]]
    return np.array(pairs, np.int64).reshape(-1, 2)


def check_alignment(tag, obs, pid, src_world):
    kind = presets.OBJECT_PRESETS[pid][2]
    s = bpy.context.scene.aether_weaver
    r, dt = bake_frames(2, gravity=False, ground=False)
    if "FINISHED" not in r:
        record(f"{tag} alignment", False, f"bake failed: {r} {s.last_stats}")
        return
    bpy.context.scene.frame_set(1)
    bad = []
    for o in obs:
        out = bpy.data.objects.get(bake.PREFIX + o.name)
        if out is None:
            bad.append(f"no output for {o.name}")
            continue
        if not np.allclose(np.array(out.matrix_world), np.eye(4)):
            bad.append(f"{out.name} has a transform")
        P = out_verts(out)
        S = src_world[o.name]
        size = float((S.max(0) - S.min(0)).max())
        e = next(e for e in s.objects if e.object == o)
        if kind in ("GRAINS", "FLUID"):
            lo, hi = S.min(0), S.max(0)
            pad = 3 * e.thickness + 0.02 * size
            outside = ((P < lo - pad) | (P > hi + pad)).any(1).sum()
            ctr = np.abs(P.mean(0) - (lo + hi) / 2).max()
            if outside or ctr > 0.15 * size:
                bad.append(f"{o.name}: {outside} pts outside box, centre off {ctr:.3f} m")
        else:
            err = max(nearest_err(P, S), nearest_err(S[::max(1, len(S) // 3000)], P))
            if err > 1e-4 * max(size, 1e-3) + 1e-5:
                bad.append(f"{o.name}: off by {err:.4g} m (size {size:.3g})")
    record(f"{tag} alignment", not bad, "; ".join(bad[:4]) or f"{dt:.1f}s")


def check_sanity(tag, obs, pid, src_world, frames=40):
    kind = presets.OBJECT_PRESETS[pid][2]
    s = bpy.context.scene.aether_weaver
    ground = s.ground_height
    seams = {}
    if kind in ("CLOTH", "BALLOON", "SOFTBODY"):
        for o in obs:
            S = src_world[o.name]
            seams[o.name] = (len(S), coincident_pairs(S, float((S.max(0) - S.min(0)).max())))
    r, dt = bake_frames(frames)
    if "FINISHED" not in r:
        record(f"{tag} sanity", False, f"bake failed: {s.last_stats}")
        return
    bad = []
    lows, highs = {}, {}
    for f in (1, frames):
        bpy.context.scene.frame_set(f)
        for o in obs:
            out = bpy.data.objects.get(bake.PREFIX + o.name)
            P = out_verts(out)
            if not np.isfinite(P).all():
                bad.append(f"{o.name} NaN at {f}")
                continue
            lows.setdefault(o.name, []).append(P[:, 2].min())
            highs.setdefault(o.name, []).append(np.abs(P).max())
    for o in obs:
        nsrc, pairs = seams.get(o.name, (0, np.zeros((0, 2))))
        out = bpy.data.objects.get(bake.PREFIX + o.name)
        if len(pairs) and out is not None and len(out.data.vertices) == nsrc:
            P = out_verts(out)
            gap = float(np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1).max())
            if gap > 1e-3:
                bad.append(f"{o.name} split open along {len(pairs)} seam vertices (gap {gap * 1000:.0f} mm)")
        if o.name not in lows or len(lows[o.name]) < 2:
            continue
        e = next(e for e in s.objects if e.object == o)
        size = float(max(o.dimensions)) or 1.0
        z0, z1 = lows[o.name]
        if z1 < ground - 3 * e.thickness - 0.01:
            bad.append(f"{o.name} sank {ground - z1:.3f} m below ground")
        if highs[o.name][1] > highs[o.name][0] + 10 * size + 10:
            bad.append(f"{o.name} exploded ({highs[o.name][1]:.1f} m)")
        if pid == "BALLOON" and z1 <= z0:
            bad.append("helium balloon did not rise")
        if kind in ("CLOTH", "SOFTBODY", "GRAINS", "FLUID", "RIGID") and pid != "BALLOON" and z1 > z0 + 0.05:
            bad.append(f"{o.name} rose {z1 - z0:.2f} m")
    record(f"{tag} sanity", not bad, "; ".join(bad[:4]) or f"{frames}f {dt:.1f}s · {s.last_stats[:90]}")


def run_case(tag, build, pid, sanity=True):
    if ONLY and ONLY not in tag:
        return
    reset()
    try:
        obs, active = build()
        bpy.context.view_layer.update()
        src = {o.name: world_verts(o) for o in obs}
        r = apply_preset(obs, pid, active)
        if "FINISHED" not in r:
            record(f"{tag} preset", False, str(r))
            return
        bpy.context.view_layer.update()
        src = {o.name: world_verts(o) for o in obs}  # pressure presets can add a remesh modifier
        check_settings(tag, obs, pid, active)
        check_alignment(tag, obs, pid, src)
        if sanity:
            check_sanity(tag, obs, pid, src)
    except Exception as e:
        record(f"{tag} crashed", False, f"{type(e).__name__}: {e}")
        traceback.print_exc()


# --------------------------------------------------------------------------- imports

def export_assets():
    reset()
    m = monkey("ImpMonkey")
    m.location = (0.6, -0.3, 1.2)
    m.rotation_euler = (0.3, 0.2, 0.9)
    g = cloth_grid("ImpSheet")
    g.location = (-0.8, 0.4, 1.5)
    g.rotation_euler = (0.0, 0.4, 0.0)
    b = cube("ImpBlock")
    b.location = (0.0, 1.0, 0.8)
    for o in (m, g, b):
        o.select_set(True)
    bpy.ops.wm.obj_export(filepath=f"{OUT}/assets.obj", export_selected_objects=True, export_materials=False)
    bpy.ops.export_scene.fbx(filepath=f"{OUT}/assets.fbx", use_selection=True)
    bpy.ops.export_scene.fbx(filepath=f"{OUT}/assets_cm.fbx", use_selection=True, global_scale=100.0,
                             apply_scale_options="FBX_SCALE_NONE")
    bpy.ops.export_scene.gltf(filepath=f"{OUT}/assets.glb", use_selection=True, export_format="GLB")


IMPORTERS = {
    "obj": lambda: bpy.ops.wm.obj_import(filepath=f"{OUT}/assets.obj"),
    "fbx": lambda: bpy.ops.import_scene.fbx(filepath=f"{OUT}/assets.fbx"),
    "fbx_cm": lambda: bpy.ops.import_scene.fbx(filepath=f"{OUT}/assets_cm.fbx"),
    "glb": lambda: bpy.ops.import_scene.gltf(filepath=f"{OUT}/assets.glb"),
}


def imported(fmt, want):
    def build():
        before = set(bpy.data.objects)
        IMPORTERS[fmt]()
        new = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in new if o.type == "MESH"]
        log(f"{fmt} imported", [(o.name, tuple(round(v, 3) for v in o.scale),
                                 tuple(round(math.degrees(v)) for v in o.rotation_euler),
                                 o.parent.name if o.parent else None) for o in new])
        pick = [o for o in meshes if want in o.name]
        return pick, pick[0]
    return build


# --------------------------------------------------------------------------- transform cases

def plain(pid):
    def build():
        o = SHAPES[pid](pid.title())
        o.location = (0, 0, 1.0)
        return [o], o
    return build


def parented(pid):
    def build():
        e = bpy.data.objects.new("Rig", None)
        bpy.context.scene.collection.objects.link(e)
        e.location, e.rotation_euler, e.scale = (1.0, 2.0, 1.5), (0.4, -0.3, 1.1), (0.5, 0.5, 0.5)
        o = SHAPES[pid]("Child")
        o.parent = e
        o.location, o.rotation_euler, o.scale = (0.5, 0.0, 0.4), (0.2, 0.0, 0.0), (2.0, 2.0, 2.0)
        return [o], o
    return build


def nonuniform(pid):
    def build():
        o = SHAPES[pid]("Stretched")
        o.location, o.rotation_euler, o.scale = (0.3, -0.2, 1.0), (0.0, 0.0, 0.7), (1.6, 0.6, 1.0)
        return [o], o
    return build


def mirrored(pid):
    def build():
        o = SHAPES[pid]("Mirror")
        o.location, o.scale = (0.0, 0.0, 1.0), (-1.0, 1.0, 1.0)
        return [o], o
    return build


def cm_units(pid):
    """What a centimetre FBX looks like: mesh 100x bigger, object scale 0.01, rotated 90 degrees on X."""
    def build():
        o = SHAPES[pid]("CmImport")
        o.data.transform(Matrix.Scale(100.0, 4))
        o.scale = (0.01, 0.01, 0.01)
        o.rotation_euler = (math.radians(90), 0, 0)
        o.location = (0, 0, 1.0)
        return [o], o
    return build


def delta(pid):
    def build():
        o = SHAPES[pid]("Delta")
        o.delta_location, o.delta_rotation_euler, o.delta_scale = (0.5, 0.5, 1.0), (0.3, 0, 0), (1.3, 1.3, 1.3)
        return [o], o
    return build


def multi(pid):
    def build():
        obs = []
        for i in range(3):
            o = SHAPES[pid](f"Multi{i}")
            o.location = (i * 1.5, 0, 1.0 + i * 0.3)
            o.rotation_euler = (0.2 * i, 0, 0.5 * i)
            obs.append(o)
        return obs, obs[1]
    return build


def curve_hair():
    bpy.ops.curve.primitive_bezier_curve_add()
    o = bpy.context.active_object
    o.name = "HairCurve"
    o.location = (0, 0, 1.0)
    o.rotation_euler = (math.radians(90), 0, 0)
    return [o], o


def reapply_switch():
    """Apply Cloth to A and B, then Jelly to B only: B must become Jelly, A stay Cloth."""
    a, b = cloth_grid("SwitchA"), monkey("SwitchB")
    b.location.x = 1.5
    apply_preset([a, b], "CLOTH", a)
    return [b], b


def pinned_animated_glb():
    """glTF monkey (split seams) as cloth, top band pinned with Match Animation, object keyframed sideways:
    pinned points must sit on the animated mesh at the last frame."""
    if ONLY and ONLY not in "glb pinned animated":
        return
    reset()
    try:
        obs, o = imported("glb", "ImpMonkey")()
        S = world_verts(o)
        top = S[:, 2] > S[:, 2].max() - 0.15 * (S[:, 2].max() - S[:, 2].min())
        vg = o.vertex_groups.new(name="pin")
        vg.add([int(i) for i in np.nonzero(top)[0]], 1.0, "REPLACE")
        sc = bpy.context.scene
        o.keyframe_insert("location", frame=1)
        o.location.x += 0.8
        o.keyframe_insert("location", frame=30)
        sc.frame_set(1)
        apply_preset([o], "CLOTH", o)
        e = sc.aether_weaver.objects[0]
        e.pin_group, e.pin_match = "pin", True
        r, dt = bake_frames(30)
        if "FINISHED" not in r:
            record("glb pinned animated", False, sc.aether_weaver.last_stats)
            return
        o.hide_viewport = False
        sc.frame_set(30)
        want = world_verts(o)[top]
        o.hide_viewport = True
        P = out_verts(bpy.data.objects[bake.PREFIX + o.name])
        err = nearest_err(want, P)
        record("glb pinned animated", err < 1e-3, f"pins off by {err * 1000:.2f} mm at frame 30 ({dt:.1f}s)")
    except Exception as ex:
        record("glb pinned animated crashed", False, f"{type(ex).__name__}: {ex}")
        traceback.print_exc()


def main():
    t0 = time.time()
    export_assets()
    pinned_animated_glb()
    for fmt in IMPORTERS:
        run_case(f"import {fmt} monkey jelly", imported(fmt, "ImpMonkey"), "JELLY")
        run_case(f"import {fmt} sheet cloth", imported(fmt, "ImpSheet"), "CLOTH")
        run_case(f"import {fmt} block sand", imported(fmt, "ImpBlock"), "SAND")
    for pid in presets.OBJECT_PRESETS:
        run_case(f"preset {pid} plain", plain(pid), pid)
    for name, fn in (("parented", parented), ("nonuniform", nonuniform), ("mirrored", mirrored),
                     ("cm_units", cm_units), ("delta", delta), ("multi", multi)):
        for pid in ("CLOTH", "JELLY", "SAND", "WATER", "BALLOON"):
            run_case(f"{name} {pid}", fn(pid), pid, sanity=name in ("cm_units", "multi"))
    run_case("curve hair", curve_hair, "HAIR")
    run_case("reapply switch", reapply_switch, "JELLY")
    reset()
    a, b = cloth_grid("PanelA"), cloth_grid("PanelB")
    b.location.x = 2
    apply_preset([a, b], "CLOTH", b)
    select([a], a)
    import aether_weaver
    aether_weaver.sync_active()
    s = bpy.context.scene.aether_weaver
    shown = s.objects[s.object_index].object
    record("panel follows selection", shown == a, f"selected {a.name}, Objects panel edits {shown.name}")

    npass = sum(1 for r in RESULTS if r[1])
    log(f"SUMMARY {npass}/{len(RESULTS)} passed in {time.time() - t0:.0f}s")
    for n, ok, d in RESULTS:
        if not ok:
            log("  FAILED:", n, "-", d)


try:
    main()
except Exception:
    traceback.print_exc()
sys.stdout.flush()
