"""Scene assembly: pieces, Bullet rigid bodies, MPa glue, anchors, triggers, bake."""

import math
import time

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from . import anim, fieldmask, fracture, materials, wind

ROOT = "AF_Root"
C_PIECES = "AF_Pieces"
C_RB = "AF_RigidBodies"
C_CON = "AF_Glue"
C_FX = "AF_FX"
COLLISION_SHRINK = 0.002


# --------------------------------------------------------------------------- helpers

def _collection(scene, name, parent=None, hide=False):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
    par = parent or scene.collection
    if c.name not in par.children:
        par.children.link(c)
    c.hide_viewport = hide
    c.hide_render = hide
    return c


def _linear_keys(idblock):
    ad = idblock.animation_data
    if not ad or not ad.action:
        return
    for layer in ad.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            if bag:
                for fc in bag.fcurves:
                    for k in fc.keyframe_points:
                        k.interpolation = "LINEAR"


def _constant_keys(idblock):
    ad = idblock.animation_data
    if not ad or not ad.action:
        return
    for layer in ad.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            if bag:
                for fc in bag.fcurves:
                    for k in fc.keyframe_points:
                        k.interpolation = "CONSTANT"


def release_user_body(o, coll):
    """Take a user object out of the fracture's rigid body world, removing the rigid body we gave it."""
    if o.get("af_collider") and o.rigid_body is not None:
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
            bpy.ops.rigidbody.object_remove()
        del o["af_collider"]
    if o.name in coll.objects:
        coll.objects.unlink(o)
    if not o.users_collection:
        bpy.context.scene.collection.objects.link(o)


def add_scene_colliders(scene, obs, friction=0.8):
    """Make the user's other scene meshes solid for the pieces (static mesh colliders; their own rigid bodies
    and animation are kept)."""
    rb_coll = scene.rigidbody_world.collection
    fresh = []
    for o in obs:
        if o.name not in rb_coll.objects:
            had = o.rigid_body is not None
            rb_coll.objects.link(o)
            if not had:
                o["af_collider"] = 1
                fresh.append(o)
    bpy.context.view_layer.update()
    scene.frame_set(scene.frame_current)
    for o in fresh:
        rb = o.rigid_body
        rb.type = "PASSIVE"
        rb.collision_shape = "MESH"
        rb.mesh_source = "FINAL"
        rb.friction = friction
        rb.restitution = 0.0
        rb.collision_margin = 0.001
        rb.kinematic = anim.is_animated(o)
    return len(obs)


def clear(scene, restore_source=True):
    root = bpy.data.objects.get(ROOT)
    src = bpy.data.objects.get(root.get("af_source", "")) if root is not None else None
    for name in (C_CON, C_RB, C_PIECES, C_FX):
        c = bpy.data.collections.get(name)
        if c is None:
            continue
        for o in list(c.all_objects):
            if not o.name.startswith("AF_"):
                # the user's own object (scene collider / custom impactor): detach, never delete
                release_user_body(o, c)
                continue
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
        bpy.data.collections.remove(c)
    root = bpy.data.objects.get(ROOT)
    if root is not None:
        bpy.data.objects.remove(root, do_unlink=True)
    if restore_source and src is not None:
        src.hide_viewport = False
        src.hide_render = False
        src.hide_set(False)
    if scene.rigidbody_world is not None:
        scene.rigidbody_world.point_cache.frame_end = scene.rigidbody_world.point_cache.frame_end
    for m in [m for m in bpy.data.meshes if m.users == 0 and m.name.startswith("AF_")]:
        bpy.data.meshes.remove(m)


# --------------------------------------------------------------------------- aether field

class FieldSampler:
    """The source object's Aether Field at world points (inverse-distance blend of the nearest vertices)."""

    def __init__(self, ob, depsgraph, layer=""):
        from mathutils.kdtree import KDTree
        self.layer = layer
        ev = ob.evaluated_get(depsgraph)
        me = ev.to_mesh()
        verts = me.vertices if len(me.vertices) == len(ob.data.vertices) else ob.data.vertices
        co = np.empty(len(verts) * 3)
        verts.foreach_get("co", co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3) @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
        self.ob, self.n = ob, len(co)
        self.kd = KDTree(self.n)
        for i, c in enumerate(co):
            self.kd.insert(c, i)
        self.kd.balance()

    def frame_weights(self, frame):
        w = fieldmask.weights(self.ob, frame, self.n, layer=self.layer)
        return np.zeros(self.n, np.float32) if w is None else w

    def peak_weights(self, f0, f1):
        return np.max([self.frame_weights(f) for f in range(f0, f1 + 1)], axis=0)

    def near(self, pts, k=4):
        idx = np.zeros((len(pts), k), np.int64)
        wt = np.zeros((len(pts), k))
        for r, p in enumerate(pts):
            for c, (_co, i, d) in enumerate(self.kd.find_n(Vector(p), k)):
                idx[r, c], wt[r, c] = i, 1.0 / (d + 1e-4)
        return idx, wt / np.maximum(wt.sum(1, keepdims=True), 1e-12)

    @staticmethod
    def blend(nb, vw):
        idx, wt = nb
        return (vw[idx] * wt).sum(1)

    @staticmethod
    def reach(nb, vw):
        """Highest value among the nearest surface vertices: a solid piece is in the field if its skin is."""
        return vw[nb[0]].max(1)


def field_release(fs, pts, strength, f0, f1, level=0.5):
    """First frame the field's weakness at each point reaches `level` (-1 = never)."""
    nb = fs.near(pts, 6)
    out = np.full(len(pts), -1)
    for fr in range(f0, f1 + 1):
        out[(out < 0) & (strength * fs.reach(nb, fs.frame_weights(fr)) >= level)] = fr
    return out


def field_glue(fs, bonds, strength, field_frame, f0, f1):
    """Per bond glue weakness 0..1. field_frame 0 = the field animates: every bond it reaches is weak
    (the pieces themselves are held by hold_pieces until the field gets there)."""
    pts = [c for _i, _j, _a, c in bonds]
    if field_frame:
        return strength * fs.reach(fs.near(pts, 6), fs.frame_weights(field_frame))
    reached = field_release(fs, pts, strength, f0, f1) >= 0
    return np.where(reached, strength, strength * fs.reach(fs.near(pts, 6), fs.frame_weights(f0)))


def hold_pieces(objs, release, f0):
    """Keep active pieces kinematic until their release frame (Bullet ignores keyed constraint enabling)."""
    n = 0
    for ob, fr in zip(objs, release):
        if fr <= f0 or ob.rigid_body.type != "ACTIVE" or ob.rigid_body.kinematic:
            continue
        rb = ob.rigid_body
        rb.kinematic = True
        rb.keyframe_insert("kinematic", frame=f0)
        rb.kinematic = False
        rb.keyframe_insert("kinematic", frame=int(fr))
        rb.kinematic = True
        n += 1
    return n


def _world_bounds(ob):
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    return (np.array([min(p[a] for p in pts) for a in range(3)]),
            np.array([max(p[a] for p in pts) for a in range(3)]))


def animation_release(scene, src, f0, f1, ground_z=None, ignore=()):
    """Frame the animated source should turn into physics: two frames before its bounding box first
    touches the ground or another visible mesh, else where its animation stops moving."""
    keep = scene.frame_current
    others = [o for o in scene.objects if o.type == "MESH" and o != src and o not in ignore
              and o.visible_get() and not o.name.startswith("AF_")]
    scene.frame_set(f0)
    boxes = [_world_bounds(o) for o in others]
    last_move, prev = f0, np.array(src.matrix_world)
    hit = None
    for f in range(f0 + 1, f1 + 1):
        scene.frame_set(f)
        m = np.array(src.matrix_world)
        if not np.allclose(m, prev, atol=1e-6):
            last_move = f
        prev = m
        lo, hi = _world_bounds(src)
        if ground_z is not None and lo[2] <= ground_z + 1e-3:
            hit = f
        elif any((lo <= bh).all() and (hi >= bl).all() for bl, bh in boxes):
            hit = f
        if hit is not None:
            break
    scene.frame_set(keep)
    if hit is not None:
        return max(f0 + 1, hit - 2)
    return max(f0 + 1, min(last_move, f1))


def follow_animation(scene, src, objs, f0, release, hold=None):
    """Key every piece to ride along with the source's own animation as a kinematic body until its release
    frame; Bullet then takes over with the velocity the animation had (anchored pieces follow forever)."""
    keep = scene.frame_current
    scene.frame_set(f0)
    inv0 = src.matrix_world.inverted()
    rel = [inv0 @ o.matrix_world for o in objs]
    f1 = scene.frame_end
    until = []
    for k, o in enumerate(objs):
        rb = o.rigid_body
        anchored = rb.type == "PASSIVE"
        if anchored:
            rb.type = "ACTIVE"
        r = f1 + 1 if anchored else max(release, int(hold[k]) if hold is not None and hold[k] > f0 else release)
        until.append(r)
        o.rotation_mode = "QUATERNION"
        rb.kinematic = True
        rb.keyframe_insert("kinematic", frame=f0)
        if r <= f1:
            rb.kinematic = False
            rb.keyframe_insert("kinematic", frame=r)
            rb.kinematic = True
        rb.use_start_deactivated = False
    last = max(min(u, f1) for u in until)
    for f in range(f0, last + 1):
        scene.frame_set(f)
        M = src.matrix_world
        for o, R, u in zip(objs, rel, until):
            if f > u:
                continue
            o.matrix_world = M @ R
            o.keyframe_insert("location", frame=f)
            o.keyframe_insert("rotation_quaternion", frame=f)
    for o in objs:
        _linear_keys(o)
    scene.frame_set(keep)


# --------------------------------------------------------------------------- demo objects

def make_demo(scene, kind, size):
    bm = bmesh.new()
    sx, sy, sz = size
    if kind == "COLUMN":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=sx * 0.5, radius2=sx * 0.5,
                              depth=sz)
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, sz * 0.5))
        for v in bm.verts:
            fl = 1.0 + 0.04 * math.cos(v.co.z / sz * math.pi * 2.0)
            v.co.x *= fl
            v.co.y *= fl
    else:
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
        z0 = {"PANE": 0.75, "PLANK": 0.6}.get(kind, 0.0)
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, sz * 0.5 + z0))
    me = bpy.data.meshes.new(f"AF_Demo_{kind.title()}")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = kind == "COLUMN"
    obj = bpy.data.objects.new(me.name, me)
    scene.collection.objects.link(obj)
    return obj


def make_props(scene, kind, lo, hi, cfg, fx):
    """Supports & frames that sell scale (passive colliders)."""
    out = []
    mat = materials.simple("AF_Steel_Dark", (0.06, 0.06, 0.065), 0.4, 1.0)
    if kind == "PLANK":
        for x in (lo[0] + 0.06, hi[0] - 0.06):
            o = _box(f"AF_Support", (x, 0.5 * (lo[1] + hi[1]), 0.5 * lo[2]),
                     (0.14, (hi[1] - lo[1]) * 1.4, lo[2]), mat, fx)
            out.append(o)
    if kind == "PANE":
        t = 0.05
        cy = 0.5 * (lo[1] + hi[1])
        dy = 0.08
        w, h = hi[0] - lo[0], hi[2] - lo[2]
        cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
        for (px, pz, sx, sz) in ((cx, hi[2] + t * 0.5 - 0.02, w + 2 * t, t),
                                 (cx, lo[2] - t * 0.5 + 0.02, w + 2 * t, t),
                                 (lo[0] - t * 0.5 + 0.02, cz, t, h),
                                 (hi[0] + t * 0.5 - 0.02, cz, t, h)):
            out.append(_box("AF_Frame", (px, cy, pz), (sx, dy, sz), mat, fx))
        out.append(_box("AF_Stand", (cx, cy, 0.5 * (lo[2] - t)), (0.12, 0.3, lo[2] - t), mat, fx))
    return out


def _box(name, center, size, mat, coll):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    o.location = center
    coll.objects.link(o)
    return o


# --------------------------------------------------------------------------- build

def build_pieces(scene, src_obj, cfg, coll):
    dg = bpy.context.evaluated_depsgraph_get()
    bm_src = fracture.source_bmesh(src_obj, dg)
    lo, hi = fracture.bounds(bm_src)
    grain = int(np.argmax(hi - lo))
    ext_mat, int_mat = materials.make_pair(cfg["material"], grain)

    src_mats = [m for m in src_obj.data.materials if m is not None] if src_obj.get("af_demo") is None else []
    mats = src_mats if src_mats else [ext_mat]
    interior_idx = len(mats)
    if not src_mats:
        for f in bm_src.faces:
            f.material_index = 0

    t0 = time.perf_counter()
    wm = bpy.context.window_manager
    wm.progress_begin(0, 100)
    try:
        pieces, bonds, impact = fracture.fracture(bm_src, cfg, interior_idx,
                                                  progress=lambda f: wm.progress_update(int(100 * f)))
    finally:
        wm.progress_end()
    t_cut = time.perf_counter() - t0
    bm_src.free()

    shrink = min(COLLISION_SHRINK, 0.004 * float(max(hi - lo)))
    objs = []
    for i, pc in enumerate(pieces):
        bm = pc["bm"]
        me = bpy.data.meshes.new(f"AF_Piece_{i:03d}")
        bm.to_mesh(me)
        bm.free()
        com = pc["com"]
        n = len(me.vertices)
        rest = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", rest)
        attr = me.attributes.new(materials.REST_ATTR, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", rest)
        me.transform(Matrix.Translation(-com))
        for m in mats:
            me.materials.append(m)
        me.materials.append(int_mat)
        ob = bpy.data.objects.new(me.name, me)
        ob.location = com
        coll.objects.link(ob)
        # Bullet collides with the shrunk basis (touching hulls + margin pop apart);
        # the shape key carries the full-size jagged visual mesh.
        full = rest.reshape(-1, 3) - np.array(com, dtype=np.float32)
        nrm = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("normal", nrm)
        me.vertices.foreach_set("co", (full - nrm.reshape(-1, 3) * shrink).ravel())
        ob.shape_key_add(name="Basis", from_mix=False)
        key = ob.shape_key_add(name="AF_Visual", from_mix=False)
        vis = full if pc["disp"] is None else full + pc["disp"]
        key.data.foreach_set("co", vis.astype(np.float32).ravel())
        key.value = 1.0
        ob["af_mass"] = pc["vol"] * cfg["density"]
        objs.append(ob)
    return objs, bonds, impact, (lo, hi), (ext_mat, int_mat), t_cut


def _anchored(ob, lo, hi, cfg):
    mode, band = cfg["anchor"], cfg["anchor_band_m"]
    if mode == "NONE" or band <= 0.0:
        return False
    co = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
    pmin, pmax = co.min(0), co.max(0)
    if mode == "BASE":
        return pmin[2] < lo[2] + band
    t = int(np.argmin(hi - lo))
    axes = [a for a in range(3) if a != t]
    if mode == "BORDER":
        return any(pmin[a] < lo[a] + band or pmax[a] > hi[a] - band for a in axes)
    if mode == "ENDS":
        g = int(np.argmax(hi - lo))
        return pmin[g] < lo[g] + band or pmax[g] > hi[g] - band
    return False


def setup_world(scene, cfg):
    if scene.rigidbody_world is None:
        with bpy.context.temp_override(scene=scene):
            bpy.ops.rigidbody.world_add()
    rbw = scene.rigidbody_world
    rbw.enabled = True
    rbw.collection = _collection(scene, C_RB, hide=False)
    rbw.constraints = _collection(scene, C_CON, hide=True)
    rbw.substeps_per_frame = cfg["substeps"]
    rbw.solver_iterations = cfg["iterations"]
    # split impulse: overlap correction moves bodies apart without adding velocity (no popping / bouncing rubble)
    rbw.use_split_impulse = True
    rbw.time_scale = 1.0
    rbw.effector_weights.gravity = 1.0
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -9.81)
    scene.frame_start = cfg["frame_start"]
    scene.frame_end = cfg["frame_end"]
    rbw.point_cache.frame_start = cfg["frame_start"]
    rbw.point_cache.frame_end = cfg["frame_end"]
    return rbw


def add_rigid_bodies(scene, objs, lo, hi, cfg):
    rb_coll = scene.rigidbody_world.collection
    for ob in objs:
        rb_coll.objects.link(ob)
    bpy.context.view_layer.update()
    scene.frame_set(scene.frame_current)
    n_anchor = 0
    for ob in objs:
        rb = ob.rigid_body
        rb.collision_shape = "CONVEX_HULL"
        rb.mesh_source = "BASE"
        rb.mass = max(ob["af_mass"], 1e-3)
        rb.friction = cfg["friction"]
        rb.restitution = cfg["restitution"]
        rb.use_margin = True
        rb.collision_margin = 0.001
        rb.linear_damping = cfg["lin_damp"]
        rb.angular_damping = cfg["ang_damp"]
        # settled rubble goes to sleep instead of creeping and rocking forever
        rb.use_deactivation = True
        rb.use_start_deactivated = (cfg["trigger"] in {"WRECKING_BALL", "PROJECTILE", "CUSTOM"}
                                    and not cfg.get("field_release"))
        rb.deactivate_linear_velocity = cfg.get("sleep_lin", 0.12)
        rb.deactivate_angular_velocity = cfg.get("sleep_ang", 0.2)
        if _anchored(ob, lo, hi, cfg):
            rb.type = "PASSIVE"
            ob["af_anchor"] = 1
            n_anchor += 1
        else:
            rb.type = "ACTIVE"
    return n_anchor


def add_glue(scene, objs, bonds, cfg, impact=None, weak=None):
    """Fixed constraints whose breaking impulse is glue strength × contact area × substep.

    Bonds within the shatter radius of the impact are never created: a shock front
    breaks them in microseconds, far below Bullet's substep, and Bullet does not
    honour animated constraint enabling during a bake. Aether Field `weak` (0..1 per bond)
    scales the glue down; fully weak bonds are not created.
    """
    con_coll = scene.rigidbody_world.constraints
    if cfg["glue_mpa"] <= 0.0:
        return 0
    dt_sub = 1.0 / (scene.render.fps / scene.render.fps_base * cfg["substeps"])
    r_sh = cfg.get("shatter_radius_m", 0.0)
    empties = []
    for k, (i, j, area, c) in enumerate(bonds):
        if impact is not None and r_sh > 0.0 and (c - impact).length < r_sh:
            continue
        if weak is not None and weak[k] >= 0.99:
            continue
        e = bpy.data.objects.new(f"AF_Glue_{k:04d}", None)
        e.location = c
        e.empty_display_size = 0.02
        con_coll.objects.link(e)
        empties.append((e, i, j, area, k))
    bpy.context.view_layer.update()
    scene.frame_set(scene.frame_current)
    for e, i, j, area, k in empties:
        rc = e.rigid_body_constraint
        rc.type = "FIXED"
        rc.object1 = objs[i]
        rc.object2 = objs[j]
        rc.disable_collisions = True
        rc.use_breaking = True
        rc.breaking_threshold = cfg["glue_mpa"] * 1e6 * area * dt_sub * (1.0 - (weak[k] if weak is not None else 0.0))
        rc.use_override_solver_iterations = True
        rc.solver_iterations = cfg["iterations"]
    return len(empties)


def add_ground(scene, cfg, fx):
    me = bpy.data.meshes.new("AF_Ground")
    bm = bmesh.new()
    # a 1 m slab (top at the ground height): a zero-thickness plane lets thin fast shards tunnel through
    # (Bullet centres a BOX shape on the origin, so the slab is centred and the object sits half a metre down)
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((60, 60, 1, 1)))
    bm.to_mesh(me)
    bm.free()
    me.materials.append(materials.simple("AF_Ground", (0.16, 0.155, 0.15), 0.85))
    g = bpy.data.objects.new("AF_Ground", me)
    g.location.z = cfg.get("ground_z", 0.0) - 0.5
    fx.objects.link(g)
    return g


def make_passive(scene, objs, friction=0.8):
    rb_coll = scene.rigidbody_world.collection
    for o in objs:
        rb_coll.objects.link(o)
    bpy.context.view_layer.update()
    scene.frame_set(scene.frame_current)
    for o in objs:
        o.rigid_body.type = "PASSIVE"
        o.rigid_body.collision_shape = "BOX" if o.name.startswith(("AF_Support", "AF_Frame", "AF_Stand", "AF_Ground")) \
            else "MESH"
        o.rigid_body.friction = friction
        o.rigid_body.restitution = 0.0
        o.rigid_body.collision_margin = 0.001


def add_trigger(scene, cfg, impact, objs, lo, hi, fx, custom_obj=None):
    fps = scene.render.fps / scene.render.fps_base
    f0, fi, f1 = cfg["frame_start"], cfg["impact_frame"], cfg["frame_end"]
    trig = cfg["trigger"]
    d = Vector(cfg["impact_dir"]).normalized()

    if trig in {"WRECKING_BALL", "PROJECTILE"} or (trig == "CUSTOM" and custom_obj is None):
        r = cfg["impactor_radius_m"]
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
        me = bpy.data.meshes.new("AF_Impactor")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(materials.simple("AF_Steel", (0.56, 0.57, 0.58), 0.3, 1.0))
        ball = bpy.data.objects.new("AF_Impactor", me)
        fx.objects.link(ball)
        scene.rigidbody_world.collection.objects.link(ball)
        bpy.context.view_layer.update()
        scene.frame_set(scene.frame_current)
        rb = ball.rigid_body
        rb.type = "ACTIVE"
        rb.kinematic = True
        rb.collision_shape = "SPHERE"
        rb.mass = max(cfg["impactor_mass_kg"], 0.01)
        rb.friction = 0.4
        rb.collision_margin = 0.001
        v = cfg["speed_ms"]
        contact = Vector(impact) - d * r
        depth = cfg["punch_depth_m"]
        if trig == "WRECKING_BALL" and abs(d.z) < 0.5:
            _pendulum(ball, contact, d, v, fps, f0, fi, f1, fx)
            return ball
        start = contact - d * v * (fi - f0) / fps
        ball.location = start
        ball.keyframe_insert("location", frame=f0)
        ball.location = contact
        ball.keyframe_insert("location", frame=fi)
        if trig == "PROJECTILE":
            far = contact + d * depth
            ball.location = far
            ball.keyframe_insert("location", frame=fi + depth / v * fps)
            _linear_keys(ball)
        else:
            t_stop = 2.0 * depth / v
            ball.location = contact + d * depth
            ball.keyframe_insert("location", frame=fi + t_stop * fps)
            _linear_keys(ball)
            bag = ball.animation_data.action.layers[0].strips[0].channelbag(ball.animation_data.action_slot)
            for fc in bag.fcurves:
                k = fc.keyframe_points[-1]
                k.interpolation = "LINEAR"
                kp = fc.keyframe_points[-2]
                kp.interpolation = "BEZIER"
                kp.handle_right_type = "FREE"
                kp.handle_left_type = "FREE"
                dv = (fc.keyframe_points[-1].co.y - kp.co.y)
                dfr = fc.keyframe_points[-1].co.x - kp.co.x
                kp.handle_right = (kp.co.x + dfr / 3.0, kp.co.y + dv * 2.0 / 3.0)
                k.handle_left_type = "FREE"
                k.handle_left = (k.co.x - dfr / 3.0, k.co.y)
            if trig == "WRECKING_BALL":
                _add_cable(ball, d, fx)
        return ball

    if trig == "CUSTOM" and custom_obj is not None:
        if custom_obj.rigid_body is None:
            custom_obj["af_collider"] = 1
        if custom_obj.name not in scene.rigidbody_world.collection.objects:
            scene.rigidbody_world.collection.objects.link(custom_obj)
        bpy.context.view_layer.update()
        scene.frame_set(scene.frame_current)
        rb = custom_obj.rigid_body
        rb.type = "ACTIVE"
        rb.kinematic = True
        rb.collision_shape = "CONVEX_HULL"
        rb.collision_margin = 0.001
        return custom_obj

    if trig == "EXPLOSION":
        masses = np.array([o.rigid_body.mass for o in objs if o.rigid_body.type == "ACTIVE"])
        m_ref = float(np.median(masses)) if len(masses) else 1.0
        with bpy.context.temp_override(scene=scene):
            bpy.ops.object.effector_add(type="FORCE", location=impact)
        f = bpy.context.view_layer.objects.active
        f.name = "AF_Blast"
        for c in list(f.users_collection):
            c.objects.unlink(f)
        fx.objects.link(f)
        f.field.shape = "POINT"
        f.field.falloff_type = "SPHERE"
        f.field.falloff_power = 1.0
        f.field.use_min_distance = True
        f.field.distance_min = cfg["impactor_radius_m"]
        f.field.use_max_distance = True
        f.field.distance_max = cfg["impactor_radius_m"] * 8.0
        s = cfg["speed_ms"] * m_ref * fps * fps
        for fr, val in ((f0, 0.0), (fi, s), (fi + 1, 0.0)):
            f.field.strength = val
            f.field.keyframe_insert("strength", frame=fr)
        _constant_keys(f)
        return f

    if trig == "DROP":
        h = cfg["drop_height_m"]
        piv = Vector(((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]))
        tilt = Matrix.Rotation(math.radians(cfg["tilt_deg"]), 4, "Y") @ Matrix.Rotation(
            math.radians(cfg["tilt_deg"] * 0.4), 4, "X")
        lift = Matrix.Translation(Vector((0, 0, h)) + piv) @ tilt @ Matrix.Translation(-piv)
        for o in objs:
            o.matrix_world = lift @ o.matrix_world
        for e in scene.rigidbody_world.constraints.objects:
            e.matrix_world = lift @ e.matrix_world
        return None
    return None


def _pendulum(ball, contact, d, v, fps, f0, fi, f1, fx, length=6.0):
    """Wrecking ball on a cable: lowest point (max speed v) at the impact frame."""
    g = 9.81
    w = math.sqrt(g / length)
    th_max = min(v / (length * w), math.radians(80.0))
    dh = Vector((d.x, d.y, 0.0)).normalized()
    pivot = contact + Vector((0.0, 0.0, length))
    for fr in range(f0, f1 + 1):
        th = th_max * math.sin(w * (fr - fi) / fps)
        ball.location = pivot + dh * (length * math.sin(th)) - Vector((0, 0, length * math.cos(th)))
        ball.keyframe_insert("location", frame=fr)
    _linear_keys(ball)
    piv = bpy.data.objects.new("AF_Pivot", None)
    piv.location = pivot
    fx.objects.link(piv)
    cab = _add_cable(ball, d, fx)
    con = cab.constraints.new("DAMPED_TRACK")
    con.target = piv
    con.track_axis = "TRACK_Z"


def _add_cable(ball, d, fx):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.02, radius2=0.02, depth=12.0)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, 6.0))
    me = bpy.data.meshes.new("AF_Cable")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(materials.simple("AF_Steel_Dark", (0.06, 0.06, 0.065), 0.4, 1.0))
    cab = bpy.data.objects.new("AF_Cable", me)
    fx.objects.link(cab)
    cab.parent = ball
    return cab


# --------------------------------------------------------------------------- bake & sample

def _wind_weight(scene, rbw):
    """Blender pushes every rigid body with the same force (Strength x weight) whatever its size; Aether wind
    Strength is a speed in m/s, so the weight is set for a typical piece to feel that wind's quadratic drag."""
    fields = wind.fields(scene)
    if not fields:
        return
    speed = max(abs(float(o.field.strength)) for o in fields)
    pieces = [o for o in rbw.collection.objects if o.rigid_body is not None and o.rigid_body.type == "ACTIVE"]
    if not pieces or speed <= 0:
        return
    area = float(np.median([np.prod(sorted(o.dimensions)[1:]) for o in pieces]))
    rbw.effector_weights.wind = 0.5 * wind.AIR * 1.0 * area * speed


def bake(scene):
    rbw = scene.rigidbody_world
    _wind_weight(scene, rbw)
    with bpy.context.temp_override(scene=scene, point_cache=rbw.point_cache):
        bpy.ops.ptcache.free_bake_all()
        bpy.ops.ptcache.bake_all(bake=True)


def sample_transforms(scene, objs, f0, f1):
    F, N = f1 - f0 + 1, len(objs)
    out = np.zeros((F, N, 4, 4), dtype=np.float32)
    for k, fr in enumerate(range(f0, f1 + 1)):
        scene.frame_set(fr)
        for i, o in enumerate(objs):
            out[k, i] = np.array(o.matrix_world)
    return out
