"""Ready-made soft-body shots in real units (metres, kg, seconds)."""

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import materials

QUALITY = {"DRAFT": (6, 3), "STANDARD": (12, 4), "HIGH": (16, 8), "ULTRA": (30, 12)}
# Demo detail per level: lattice resolution scale, extra subdivision levels
DETAIL = {"DRAFT": (0.7, 0), "STANDARD": (1.0, 0), "HIGH": (1.4, 0), "ULTRA": (2.0, 1)}

PRESETS = {
    "JELLO_DROP": ("Jello Drop", "30 cm jello cube (E 3 kPa) falls 60 cm, tilted, and wobbles to rest"),
    "RUBBER_BOUNCE": ("Rubber Bounce", "Spinning 16 cm rubber ball bounces down three steps and off a wall"),
    "SILICONE_RAMP": ("Silicone Ramp", "Silicone Suzanne tumbles down a 30° ramp and squashes into a stop block"),
    "FOAM_CUSHION": ("Foam Cushion", "1.2 kg ball dropped on a 12 cm foam cushion (ν 0.15)"),
    "GUMMY_STACK": ("Gummy Rain", "Five gummy blocks rain down, collide with each other and tumble apart"),
    "HANGING_JELLY": ("Hanging Jelly", "Jelly column pinned at the top, swung left and right"),
    "CLAY_SQUASH": ("Clay Squash", "Clay ball drops, then a press flattens it; plasticity keeps the dent"),
    "FLESH_DRAPE": ("Flesh Drape", "Thick soft-tissue slab falls onto a sphere and sags around it"),
}


# One-click materials for the user's own objects (values and shaders in materials.PHYSICAL / LOOKS)
OBJECT_PRESETS = {
    "BALLOON": ("Balloon", "Helium latex balloon (E 8 kPa): floats up, squashes and bounces off what it hits, "
                "glossy blue"),
    "JELLO": ("Jello", "Wobbly gelatin (E 3 kPa) that jiggles for a long time, glossy and translucent"),
    "GUMMY": ("Gummy", "Firm gummy candy (E 40 kPa) with a soft bounce"),
    "SILICONE": ("Silicone", "Grippy silicone (E 60 kPa) that squashes and springs back"),
    "RUBBER": ("Rubber", "Bouncy rubber ball (E 600 kPa, 80% restitution)"),
    "FOAM": ("Foam", "Squashy foam (35 kg/m³, Poisson 0.15) that soaks up impacts"),
    "FLESH": ("Flesh", "Soft tissue (E 15 kPa) that sags and jiggles"),
    "CLAY": ("Clay", "Heavy modelling clay: dents stay (plastic flow)"),
}


def enum_items():
    return [(k, v[0], v[1]) for k, v in PRESETS.items()]


def describe(pid):
    return PRESETS.get(pid, ("", ""))[1]


# --------------------------------------------------------------------------- helpers

def _purge(name):
    old = bpy.data.collections.get(name)
    if old is not None:
        for o in list(old.all_objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)


def _collection(scene, name):
    _purge(name)
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


def _mesh_object(name, bm, coll, loc=(0, 0, 0), rot=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    ob.rotation_euler = rot
    coll.objects.link(ob)
    return ob


def _box(name, size, coll, cuts=6, bevel=0.0, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:] + bm.verts[:], offset=bevel, segments=3, affect="EDGES")
    if cuts:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    return _mesh_object(name, bm, coll, **kw)


def _sphere(name, r, coll, subdiv=4, **kw):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    return _mesh_object(name, bm, coll, **kw)


def _suzanne(name, size, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bmesh.ops.scale(bm, vec=(size / 2, size / 2, size / 2), verts=bm.verts)
    return _mesh_object(name, bm, coll, **kw)


def _subsurf(ob, levels=1):
    m = ob.modifiers.new("Smooth", "SUBSURF")
    m.levels = m.render_levels = levels


def _soft(ob, phys, res, **over):
    p = ob.aether_soft
    p.role = "SOFT"
    p.physical = phys
    materials.apply_physical(ob, phys)
    p.resolution = res
    for k, v in over.items():
        setattr(p, k, v)
    return ob


def _collider(ob, friction=0.6, bounce=0.1, look="COLLIDER"):
    ob.aether_soft.role = "COLLIDER"
    ob.aether_soft.friction = friction
    ob.aether_soft.bounce = bounce
    ob.data.materials.append(materials.shader(look))
    return ob


def _keys(ob, path, frames_values, interp="BEZIER"):
    for fr, val in frames_values:
        setattr(ob, path, val)
        ob.keyframe_insert(path, frame=fr)
    ad = ob.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            for fc in strip.channelbag(ad.action_slot).fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = interp


def _stage(scene, coll, target=(0, 0, 0.2), dist=2.2, height=0.9, lens=50, cam_at=None):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=6.0)
    ground = _mesh_object("AS_Ground", bm, coll, loc=(0, 0, scene.aether_softbody.floor_height))
    ground.data.materials.append(materials.shader("FLOOR"))

    cam_data = bpy.data.cameras.new("AS_Camera")
    cam_data.lens = lens
    cam = bpy.data.objects.new("AS_Camera", cam_data)
    coll.objects.link(cam)
    t = Vector(target)
    cam.location = Vector(cam_at) if cam_at else t + Vector((dist * 0.7, -dist, height))
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    for name, loc, energy, size, col in (("AS_Key", (2.5, -2.0, 3.5), 350, 2.0, (1.0, 0.96, 0.9)),
                                         ("AS_Rim", (-2.5, 2.5, 2.5), 250, 3.0, (0.8, 0.88, 1.0))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = energy, size, col
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (t - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AS_World")
    w = scene.world
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (0.05, 0.055, 0.065, 1.0)
        bg.inputs[1].default_value = 1.0
    return ground


# --------------------------------------------------------------------------- build

def build(context, pid):
    scene = context.scene
    s = scene.aether_softbody
    for name in [c.name for c in scene.collection.children if c.name.startswith("AS_")]:
        _purge(name)
    coll = _collection(scene, "AS_" + PRESETS[pid][0].replace(" ", ""))
    s.use_floor, s.floor_height, s.gravity, s.self_collision = True, 0.0, 1.0, False
    order = list(QUALITY)
    need = "HIGH" if pid == "FOAM_CUSHION" else "STANDARD"
    s.quality = max(s.quality, need, key=order.index)
    s.frame_start, s.frame_end = 1, 120
    scene.frame_start, scene.frame_end = 1, 120
    scene.frame_set(1)

    if pid == "JELLO_DROP":
        ob = _box("Jello", (0.3, 0.3, 0.3), coll, cuts=5, bevel=0.02, loc=(0, 0, 0.75),
                  rot=(math.radians(18), math.radians(-12), math.radians(25)))
        _soft(ob, "JELLO", 10)
        _subsurf(ob)
        _stage(scene, coll, target=(0, 0, 0.35), dist=2.0, height=0.5)

    elif pid == "RUBBER_BOUNCE":
        s.frame_end = scene.frame_end = 150
        ball = _sphere("RubberBall", 0.08, coll, loc=(-0.8, 0, 0.75))
        _soft(ball, "RUBBER", 7, velocity=(1.1, 0.0, 0.6), spin=(0, 5.0, 0))
        _subsurf(ball)
        for i in range(3):
            h = 0.15 * (3 - i)
            st = _box(f"Step{i}", (0.45, 0.8, h), coll, cuts=0, loc=(-0.7 + 0.45 * i, 0, h / 2))
            _collider(st, 0.7, 0.75)
        wall = _box("Wall", (0.1, 0.8, 0.6), coll, cuts=0, loc=(1.05, 0, 0.3))
        _collider(wall, 0.5, 0.75)
        _stage(scene, coll, target=(0.1, 0, 0.3), cam_at=(0.1, -3.2, 0.9), lens=40)

    elif pid == "SILICONE_RAMP":
        s.frame_end = scene.frame_end = 140
        ramp = _box("Ramp", (1.4, 0.8, 0.05), coll, cuts=0, loc=(-0.35, 0, 0.42), rot=(0, math.radians(30), 0))
        _collider(ramp, 0.35, 0.1)
        m = _suzanne("SiliconeMonkey", 0.28, coll, loc=(-0.78, 0, 0.95), rot=(math.radians(-60), 0, math.radians(90)))
        _soft(m, "SILICONE", 12)
        _subsurf(m)
        stop = _box("Stop", (0.12, 0.8, 0.25), coll, cuts=0, loc=(0.85, 0, 0.125))
        _collider(stop, 0.6, 0.2)
        _stage(scene, coll, target=(0.25, 0, 0.35), cam_at=(0.5, -3.0, 1.0), lens=40)

    elif pid == "FOAM_CUSHION":
        if s.quality == "HIGH":
            s.substeps, s.iterations = 12, 12
        cushion = _box("FoamCushion", (0.5, 0.5, 0.12), coll, cuts=6, bevel=0.025, loc=(0, 0, 0.061))
        _soft(cushion, "FOAM", 16)
        _subsurf(cushion)
        ball = _sphere("HeavyBall", 0.09, coll, loc=(0.02, -0.01, 0.55))
        # 1.2 kg medicine-ball-like: dense, stiff rubber
        _soft(ball, "RUBBER", 6, density=1.2 / (4 / 3 * math.pi * 0.09 ** 3), stiffness_kpa=3000.0,
              bounce=0.2)
        ball.data.materials[0] = materials.shader("BALLOON")
        _subsurf(ball)
        _stage(scene, coll, target=(0, 0, 0.1), dist=1.3, height=0.5)

    elif pid == "GUMMY_STACK":
        s.frame_end = scene.frame_end = 150
        cols = ("GUMMY", "JELLO", "GUMMY", "SILICONE", "JELLO")
        for i in range(5):
            b = _box(f"Gummy{i}", (0.18, 0.12, 0.1), coll, cuts=3, bevel=0.02,
                     loc=(0.04 * math.sin(i * 2.1), 0.03 * math.cos(i * 1.3), 0.12 + 0.13 * i),
                     rot=(0.3 * i, 0.5 * math.sin(i), 0.7 * i))
            _soft(b, cols[i], 7, stiffness_kpa=25.0)
            _subsurf(b)
        _stage(scene, coll, target=(0, 0, 0.15), cam_at=(0.7, -1.6, 0.75), lens=40)

    elif pid == "HANGING_JELLY":
        s.frame_end = scene.frame_end = 160
        s.use_floor = False
        ob = _box("HangingJelly", (0.14, 0.14, 0.55), coll, cuts=6, bevel=0.015, loc=(0, 0, 0.9))
        vg = ob.vertex_groups.new(name="Pin")
        vg.add([v.index for v in ob.data.vertices if v.co.z > 0.24], 1.0, "REPLACE")
        _soft(ob, "JELLO", 14, pin_group="Pin", stiffness_kpa=6.0, internal_damping=1.0)
        _subsurf(ob)
        _keys(ob, "location", [(1, (0, 0, 0.9)), (20, (0.35, 0, 0.9)), (45, (-0.35, 0, 0.9)),
                               (70, (0.25, 0, 0.9)), (90, (0, 0, 0.9))])
        _stage(scene, coll, target=(0, 0, 0.7), dist=1.9, height=0.4)

    elif pid == "CLAY_SQUASH":
        s.frame_end = scene.frame_end = 130
        ball = _sphere("ClayBall", 0.11, coll, loc=(0, 0, 0.5))
        _soft(ball, "CLAY", 10)
        _subsurf(ball)
        press = _box("Press", (0.6, 0.6, 0.08), coll, cuts=0, loc=(0, 0, 0.9))
        _collider(press, 0.8, 0.0)
        _keys(press, "location", [(1, (0, 0, 0.9)), (40, (0, 0, 0.5)), (70, (0, 0, 0.115)),
                                  (85, (0, 0, 0.115)), (115, (0, 0, 0.9))])
        _stage(scene, coll, target=(0, 0, 0.12), dist=1.3, height=0.45)

    elif pid == "FLESH_DRAPE":
        s.frame_end = scene.frame_end = 150
        s.self_collision = True
        sph = _sphere("Sphere", 0.2, coll, subdiv=4, loc=(0.08, 0, 0.2))
        _collider(sph, 0.9, 0.0)
        slab = _box("FleshSlab", (0.6, 0.4, 0.06), coll, cuts=8, bevel=0.01, loc=(0.08, 0, 0.5))
        _soft(slab, "FLESH", 20, stiffness_kpa=8.0)
        _subsurf(slab)
        _stage(scene, coll, target=(0, 0, 0.2), dist=1.6, height=0.6)

    scale, extra = DETAIL[s.quality]
    for o in coll.objects:
        if o.aether_soft.role == "SOFT":
            o.aether_soft.resolution = max(3, round(o.aether_soft.resolution * scale))
            for m in o.modifiers:
                if m.type == "SUBSURF":
                    m.levels += extra
                    m.render_levels += extra
        o.select_set(o.aether_soft.role == "SOFT")
