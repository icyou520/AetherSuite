"""Ready-made MPM shots in real units (metres, seconds)."""

import math

import bmesh
import bpy
from mathutils import Vector

from . import materials

QUALITY = {"PREVIEW": 64, "MEDIUM": 128, "HIGH": 192, "ULTRA": 256}
# Demos are tuned at Medium. Per level: grid scale, extra particles per cell side, surface thickness, smoothing
LEVELS = {"PREVIEW": (0.5, 0, 1.8, 3), "MEDIUM": (1.0, 0, 1.6, 3), "HIGH": (1.4, 0, 1.6, 3),
          "ULTRA": (1.6, 1, 1.6, 3)}


def apply_quality(scene):
    """Quality on a demo scales the demo's own grid and refines its particles and surface; otherwise a fixed grid."""
    from . import bake
    s = scene.aether_mpm
    dom = bake.domain_object(scene)
    base = dom.get("am_base_res") if dom is not None else None
    if not base:
        s.resolution = QUALITY[s.quality]
        return
    scale, extra, radius, smooth = LEVELS[s.quality]
    s.resolution = max(16, round(base * scale))
    s.particle_density = min(3, int(dom.get("am_base_pd", 2)) + extra)
    s.surface_radius, s.surface_smoothing = radius, smooth

PRESETS = {
    "SNOWBALL": ("Snowball Smash", "A packed snowball hits a wall at 5 m/s and bursts into clumps"),
    "SAND_PILE": ("Sand Collapse", "A column of dry sand collapses into a cone at its angle of repose"),
    "DAM_BREAK": ("Dam Break", "A water column collapses down a tank and slams a pillar (~800k particles)"),
    "HONEY_COIL": ("Honey Coil", "A thin stream of honey falls onto a plate and coils like a rope"),
    "JELLY_DROP": ("Jelly Drop", "Jelly cubes and a jelly monkey bounce and wobble down a flight of steps"),
    "METAL_CRUSH": ("Metal Crush", "A hydraulic press squashes an aluminium billet, which bulges and stays dented"),
    "MUD_SLIDE": ("Mud Slide", "A block of mud gives way and flows down a slope around rocks"),
    "LAVA_FLOW": ("Lava Flow", "Glowing lava pours down a slope and crusts over as it cools"),
    "CHOCOLATE_MELT": ("Chocolate Melt", "A chocolate monkey slumps and melts into a pool on a hot plate"),
    "MATERIAL_MIX": ("Material Mix", "Jelly, snow, sand and water drop into one box and pile on each other"),
    "BRITTLE_SMASH": ("Brittle Smash", "A rubber ball smashes a stone pillar, which cracks and crumbles"),
    "CLAY_SPLAT": ("Clay Splat", "A clay ball thrown at the floor flattens and keeps its dent"),
    "TOOTHPASTE": ("Toothpaste", "A moving nozzle squeezes a ribbon of toothpaste onto a brush"),
}

# One-click materials for the user's own objects: (label, description)
OBJECT_PRESETS = {k: (v["label"], d) for k, v, d in (
    ("JELLY", materials.MATERIALS["JELLY"], "Wobbly jelly that bounces and springs back"),
    ("RUBBER", materials.MATERIALS["RUBBER"], "Stiff bouncy rubber"),
    ("SNOW", materials.MATERIALS["SNOW"], "Packed snow that bursts into clumps on impact"),
    ("WET_SNOW", materials.MATERIALS["WET_SNOW"], "Heavy wet snow that squashes and sticks together"),
    ("SAND", materials.MATERIALS["SAND"], "Dry sand that pours and piles into a cone"),
    ("WET_SAND", materials.MATERIALS["WET_SAND"], "Damp sand that holds steep walls and breaks in chunks"),
    ("WATER", materials.MATERIALS["WATER"], "The object becomes a volume of water"),
    ("HONEY", materials.MATERIALS["HONEY"], "Thick honey that slowly slumps, folds and coils"),
    ("MUD", materials.MATERIALS["MUD"], "Mud that holds its shape until it gives way and flows"),
    ("TOOTHPASTE", materials.MATERIALS["TOOTHPASTE"], "A paste that holds ribbons and soft peaks"),
    ("CLAY", materials.MATERIALS["CLAY"], "Clay that dents and flattens permanently"),
    ("DOUGH", materials.MATERIALS["DOUGH"], "Soft dough that sags and stretches"),
    ("SLIME", materials.MATERIALS["SLIME"], "Gooey slime that oozes and spreads"),
    ("METAL", materials.MATERIALS["METAL"], "Soft metal that bends and stays bent"),
    ("FOAM", materials.MATERIALS["FOAM"], "Light foam that squashes and only partly recovers"),
    ("LAVA", materials.MATERIALS["LAVA"], "Hot glowing lava that crusts over as it cools"),
    ("CHOCOLATE", materials.MATERIALS["CHOCOLATE"], "Solid chocolate that melts in warm air or on a heater"),
    ("WAX", materials.MATERIALS["WAX"], "Solid wax that softens, slumps and melts"),
    ("BRITTLE", materials.MATERIALS["BRITTLE"], "Stone that cracks and crumbles into rubble on impact"),
)}

# presets that spread out a lot (the Domain they get is wider)
SPREADS = {"WATER", "HONEY", "MUD", "SAND", "SLIME", "LAVA", "CHOCOLATE", "WAX", "TOOTHPASTE", "BRITTLE"}
MELTS = {"CHOCOLATE", "WAX"}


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


def _mesh_object(name, bm, coll, loc=(0, 0, 0), rot=(0, 0, 0), smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    ob.rotation_euler = rot
    coll.objects.link(ob)
    return ob


def _box(name, size, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    return _mesh_object(name, bm, coll, **kw)


def _rounded_box(name, size, coll, bevel=0.15, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=bm.edges[:] + bm.verts[:], offset=bevel * min(size), segments=3, affect="EDGES")
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _sphere(name, r, coll, subdiv=4, **kw):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _cylinder(name, r, h, coll, segs=48, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r, radius2=r, depth=h)
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _wedge(name, length, width, height, coll, **kw):
    """Ramp rising along +X from 0 to height (closed)."""
    bm = bmesh.new()
    L, W, H = length, width / 2, height
    v = [bm.verts.new(p) for p in ((0, -W, 0), (L, -W, 0), (L, -W, H), (0, W, 0), (L, W, 0), (L, W, H))]
    for f in ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (0, 3, 5, 2)):
        bm.faces.new([v[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _mesh_object(name, bm, coll, **kw)


def _monkey(name, size, coll, **kw):
    """Suzanne made watertight (the eyes are separate shells; the fill handles them by majority vote)."""
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm)
    bmesh.ops.scale(bm, vec=(size / 2, size / 2, size / 2), verts=bm.verts)
    ob = _mesh_object(name, bm, coll, smooth=True, **kw)
    sub = ob.modifiers.new("Subdivision", "SUBSURF")
    sub.levels, sub.render_levels = 1, 2
    return ob


def _shader(name, color, rough=0.6, metal=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
    m.diffuse_color = (*color, 1.0)
    return m


def _paint(ob, name, color, rough=0.6, metal=0.0):
    ob.data.materials.clear()
    ob.data.materials.append(_shader(name, color, rough, metal))
    return ob


def _material(ob, kind, **over):
    p = ob.aether_mpm
    p.role = "MATERIAL"
    p.material = kind
    for k, v in over.items():
        setattr(p, k, v)
    ob.data.materials.clear()
    ob.data.materials.append(materials.shader(kind))
    return ob


def _emitter(ob, kind, velocity, start, end, **over):
    _material(ob, kind, **over)
    p = ob.aether_mpm
    p.role = "EMITTER"
    p.velocity = velocity
    p.emit_start, p.emit_end = start, end
    ob.display_type = "WIRE"
    ob.hide_render = True
    return ob


def _collider(ob, color=(0.42, 0.41, 0.4), friction=0.5, mat="AM_Concrete", **over):
    p = ob.aether_mpm
    p.role = "COLLIDER"
    p.friction = friction
    for k, v in over.items():
        setattr(p, k, v)
    if not ob.data.materials:
        ob.data.materials.append(_shader(mat, color, 0.7))
    return ob


def _domain(coll, lo, hi):
    lo, hi = Vector(lo), Vector(hi)
    ob = _box("AM_Domain", hi - lo, coll, loc=(lo + hi) / 2)
    ob.aether_mpm.role = "DOMAIN"
    ob.display_type = "WIRE"
    ob.hide_render = True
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


def _stage(scene, coll, target, cam_at, lens=40, ground_size=20, ground_z=0.0, bg=(0.32, 0.38, 0.45), bg_str=0.8):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=ground_size / 2)
    ground = _mesh_object("AM_Ground", bm, coll, loc=(target[0], target[1], ground_z - 0.001))
    ground.data.materials.append(_shader("AM_Floor", (0.2, 0.21, 0.22), 0.8))
    cd = bpy.data.cameras.new("AM_Camera")
    cd.lens = lens
    cam = bpy.data.objects.new("AM_Camera", cd)
    coll.objects.link(cam)
    t = Vector(target)
    cam.location = Vector(cam_at)
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    d = (Vector(cam_at) - t).length
    for name, off, energy, size, col in (("AM_Key", (0.6, -0.8, 1.0), 600, 4.0, (1.0, 0.96, 0.9)),
                                         ("AM_Rim", (-1.0, 0.5, 1.1), 300, 1.6, (0.8, 0.88, 1.0))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = energy * (d / 6) ** 2, size * d / 6, col
        lo = bpy.data.objects.new(name, ld)
        lo.location = t + Vector(off) * d * 0.8
        lo.rotation_euler = (t - lo.location).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AM_World")
    w = scene.world
    w.use_nodes = True
    node = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if node is not None:
        node.inputs[0].default_value = (*bg, 1.0)
        node.inputs[1].default_value = bg_str
    return ground


def _glass(coll, lo, hi, t=0.01, skip=("-y",)):
    """Thin see-through tank walls on the Domain faces (looks only; the Domain itself is the container)."""
    m = bpy.data.materials.get("AM_Glass") or bpy.data.materials.new("AM_Glass")
    m.use_nodes = True
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Roughness"].default_value = 0.02
        tw = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
        if tw is not None:
            tw.default_value = 1.0
    m.diffuse_color = (0.8, 0.9, 1.0, 0.15)
    lo, hi = Vector(lo), Vector(hi)
    c, s = (lo + hi) / 2, hi - lo
    walls = {"-x": ((lo.x - t / 2, c.y, c.z), (t, s.y, s.z)), "+x": ((hi.x + t / 2, c.y, c.z), (t, s.y, s.z)),
             "-y": ((c.x, lo.y - t / 2, c.z), (s.x, t, s.z)), "+y": ((c.x, hi.y + t / 2, c.z), (s.x, t, s.z))}
    for k, (loc, size) in walls.items():
        if k in skip:
            continue
        w = _box("AM_Glass" + k, size, coll, loc=loc)
        w.data.materials.append(m)


# --------------------------------------------------------------------------- build

def build(context, pid):
    from . import bake
    scene = context.scene
    s = scene.aether_mpm
    bake.clear(scene)
    for name in [c.name for c in scene.collection.children if c.name.startswith("AM_")]:
        _purge(name)
    coll = _collection(scene, "AM_" + PRESETS[pid][0].replace(" ", ""))
    s.preset = pid
    s.gravity, s.damping, s.floor_friction = 1.0, 0.0, 0.5
    s.air_temperature, s.air_cooling = 0.3, 1.0
    s.particle_density = 2
    s.cfl = 0.5
    s.surface_radius, s.surface_smoothing = 1.6, 3
    fe, res = 96, None

    if pid == "SNOWBALL":
        fe, res = 72, 160
        _domain(coll, (-0.7, -0.45, 0), (0.75, 0.45, 0.8))
        _material(_sphere("Snowball", 0.12, coll, loc=(-0.5, 0, 0.32)), "SNOW", velocity=(9.0, 0, 1.0),
                  theta_s=0.004, hardening=6.0)
        _collider(_box("Wall", (0.12, 0.9, 0.8), coll, loc=(0.62, 0, 0.4)), (0.5, 0.36, 0.3), friction=0.6,
                  mat="AM_Brick")
        _stage(scene, coll, (0.15, 0, 0.25), (0.2, -1.9, 0.75), lens=35, bg=(0.55, 0.65, 0.8))

    elif pid == "SAND_PILE":
        fe = 96
        _domain(coll, (-0.8, -0.8, 0), (0.8, 0.8, 0.6))
        _material(_cylinder("SandColumn", 0.15, 0.42, coll, loc=(0, 0, 0.21)), "SAND")
        _stage(scene, coll, (0, 0, 0.1), (1.4, -1.6, 0.9), lens=40, bg=(0.75, 0.68, 0.55))

    elif pid == "DAM_BREAK":
        fe = 96
        lo, hi = (0, -0.4, 0), (1.6, 0.4, 0.8)
        _domain(coll, lo, hi)
        _material(_box("Water", (0.45, 0.8, 0.6), coll, loc=(0.225, 0, 0.3)), "WATER")
        _collider(_cylinder("Pillar", 0.07, 0.8, coll, loc=(1.05, 0.08, 0.4)), friction=0.2)
        _glass(coll, lo, hi)
        _stage(scene, coll, (0.8, 0, 0.25), (1.9, -1.9, 1.1), lens=35)

    elif pid == "HONEY_COIL":
        fe, res = 150, 96
        s.particle_density = 3
        _domain(coll, (-0.1, -0.1, 0), (0.1, 0.1, 0.24))
        plate = _collider(_cylinder("Plate", 0.095, 0.01, coll, loc=(0, 0, 0.005)), friction=0.8)
        _paint(plate, "AM_Ceramic", (0.92, 0.92, 0.9), 0.15)
        _emitter(_cylinder("Spout", 0.006, 0.012, coll, segs=16, loc=(0, 0, 0.22)), "HONEY", (0, 0, -0.8), 1, 90)
        _stage(scene, coll, (0, 0, 0.08), (0.32, -0.38, 0.26), lens=55, ground_size=2, bg=(0.25, 0.22, 0.2))

    elif pid == "JELLY_DROP":
        fe = 110
        _domain(coll, (-0.55, -0.35, 0), (0.75, 0.35, 0.9))
        for i in range(3):
            h = 0.3 - 0.1 * i
            _collider(_box(f"Step{i}", (0.25, 0.7, h), coll, loc=(-0.425 + 0.25 * i, 0, h / 2)), friction=0.4)
        _material(_rounded_box("JellyCube", (0.14, 0.14, 0.14), coll, loc=(-0.42, -0.12, 0.5), rot=(0.3, 0.2, 0.5)),
                  "JELLY", velocity=(0.6, 0, 0))
        _material(_monkey("JellyMonkey", 0.2, coll, loc=(-0.4, 0.13, 0.72), rot=(0.4, 0, 0.3)), "JELLY",
                  velocity=(0.5, 0, 0))
        _stage(scene, coll, (0.05, 0, 0.2), (0.6, -1.7, 0.85), lens=35)

    elif pid == "METAL_CRUSH":
        fe, res = 96, 84
        _domain(coll, (-0.25, -0.25, 0), (0.25, 0.25, 0.32))
        _material(_cylinder("Billet", 0.075, 0.22, coll, loc=(0, 0, 0.11)), "METAL")
        anvil = _collider(_box("Anvil", (0.6, 0.6, 0.02), coll, loc=(0, 0, 0.01)), friction=0.4)
        _paint(anvil, "AM_Steel", (0.25, 0.25, 0.27), 0.35, 1.0)
        press = _collider(_box("Press", (0.4, 0.4, 0.1), coll, loc=(0, 0, 0.3)), friction=0.4)
        _paint(press, "AM_Steel", (0.25, 0.25, 0.27), 0.35, 1.0)
        _keys(press, "location", [(1, (0, 0, 0.29)), (12, (0, 0, 0.275)), (72, (0, 0, 0.13)), (96, (0, 0, 0.3))],
              interp="LINEAR")
        _stage(scene, coll, (0, 0, 0.12), (0.55, -0.75, 0.42), lens=45, ground_size=4)

    elif pid == "MUD_SLIDE":
        fe = 120
        _domain(coll, (0, -0.45, 0), (2.0, 0.45, 0.9))
        _collider(_wedge("Slope", 1.4, 0.9, 0.55, coll, loc=(1.4, 0, 0), rot=(0, 0, math.pi)), friction=0.6)
        for i, (x, y, r) in enumerate(((0.75, 0.18, 0.07), (1.05, -0.15, 0.06))):
            z = 0.55 * (1.4 - x) / 1.4
            rock = _collider(_sphere(f"Rock{i}", r, coll, subdiv=2, loc=(x, y, z)), (0.3, 0.28, 0.26))
            rock.scale = (1.3, 1.0, 0.8)
        _material(_box("Mud", (0.32, 0.6, 0.22), coll, loc=(0.2, 0, 0.62)), "MUD", velocity=(0.4, 0, 0))
        _stage(scene, coll, (1.0, 0, 0.25), (2.3, -1.9, 1.2), lens=35, bg=(0.5, 0.55, 0.6))

    elif pid == "LAVA_FLOW":
        fe = 150
        s.air_temperature, s.air_cooling = 0.05, 1.2
        _domain(coll, (0, -0.5, 0), (2.2, 0.5, 0.9))
        _collider(_wedge("Slope", 2.2, 1.0, 0.55, coll, loc=(2.2, 0, 0), rot=(0, 0, math.pi)), (0.12, 0.1, 0.1),
                  friction=0.7, mat="AM_Basalt")
        for i, (x, y, r) in enumerate(((0.9, 0.15, 0.08), (1.4, -0.18, 0.07))):
            z = 0.55 * (2.2 - x) / 2.2
            rock = _collider(_sphere(f"Rock{i}", r, coll, subdiv=2, loc=(x, y, z)), (0.12, 0.1, 0.1),
                             mat="AM_Basalt")
            rock.scale = (1.3, 1.0, 0.8)
        _emitter(_box("Vent", (0.12, 0.22, 0.08), coll, loc=(0.12, 0, 0.66)), "LAVA", (0.7, 0, -0.2), 1, 110)
        _stage(scene, coll, (1.1, 0, 0.25), (2.6, -2.1, 1.25), lens=35, bg=(0.05, 0.05, 0.07), bg_str=0.3)

    elif pid == "CHOCOLATE_MELT":
        fe = 160
        s.air_temperature, s.air_cooling = 0.6, 1.0
        _domain(coll, (-0.22, -0.22, 0), (0.22, 0.22, 0.3))
        plate = _collider(_cylinder("HotPlate", 0.2, 0.022, coll, loc=(0, 0, 0.011)), friction=0.5, heater=True,
                          heat_temperature=1.0, heat_rate=1.0)
        _paint(plate, "AM_Steel", (0.25, 0.25, 0.27), 0.3, 1.0)
        _material(_monkey("ChocoMonkey", 0.18, coll, loc=(0, 0, 0.095), rot=(math.radians(-20), 0, 0)), "CHOCOLATE")
        _stage(scene, coll, (0, 0, 0.06), (0.38, -0.5, 0.3), lens=45, ground_size=3, bg=(0.3, 0.25, 0.22))

    elif pid == "MATERIAL_MIX":
        fe = 110
        lo, hi = (-0.4, -0.4, 0), (0.4, 0.4, 1.0)
        _domain(coll, lo, hi)
        _material(_box("SandBlock", (0.3, 0.3, 0.18), coll, loc=(-0.15, -0.15, 0.2)), "SAND")
        _material(_box("WaterBlock", (0.3, 0.3, 0.2), coll, loc=(0.15, 0.15, 0.25)), "WATER")
        _material(_sphere("SnowBall", 0.1, coll, loc=(0.12, -0.14, 0.5)), "WET_SNOW", velocity=(0, 0, -1.0))
        _material(_rounded_box("JellyCube", (0.16, 0.16, 0.16), coll, loc=(-0.1, 0.1, 0.75), rot=(0.4, 0.3, 0.2)),
                  "JELLY")
        _glass(coll, lo, hi, skip=("-y", "+x"))
        _stage(scene, coll, (0, 0, 0.3), (1.1, -1.4, 1.0), lens=40)

    elif pid == "BRITTLE_SMASH":
        fe, res = 72, 160
        _domain(coll, (-0.7, -0.4, 0), (0.6, 0.4, 0.7))
        _material(_box("Pillar", (0.14, 0.14, 0.42), coll, loc=(0.15, 0, 0.21)), "BRITTLE")
        _material(_sphere("Ball", 0.08, coll, loc=(-0.45, 0, 0.3)), "RUBBER", velocity=(7.0, 0, 0.3), density=4000.0)
        _stage(scene, coll, (0.0, 0, 0.2), (0.25, -1.6, 0.6), lens=35)

    elif pid == "CLAY_SPLAT":
        fe = 60
        _domain(coll, (-0.45, -0.35, 0), (0.55, 0.35, 0.6))
        _material(_sphere("ClayBall", 0.08, coll, loc=(-0.25, 0, 0.4)), "CLAY", velocity=(3.5, 0, -5.0))
        _collider(_box("Wall", (0.06, 0.7, 0.6), coll, loc=(0.42, 0, 0.3)), (0.75, 0.75, 0.72), friction=0.8)
        _stage(scene, coll, (0.05, 0, 0.12), (0.3, -1.1, 0.5), lens=40)

    elif pid == "TOOTHPASTE":
        fe, res = 120, 160
        _domain(coll, (-0.12, -0.05, 0), (0.12, 0.05, 0.12))
        brush = _collider(_rounded_box("Brush", (0.2, 0.025, 0.012), coll, loc=(0, 0, 0.006), bevel=0.3),
                          (0.2, 0.45, 0.9), friction=0.9, mat="AM_Plastic")
        brush.aether_mpm.collide_mode = "STICKY"
        nozzle = _emitter(_cylinder("Nozzle", 0.0045, 0.006, coll, segs=16, loc=(-0.07, 0, 0.04)), "TOOTHPASTE",
                          (0, 0, -0.18), 1, 90)
        _keys(nozzle, "location", [(1, (-0.07, 0, 0.04)), (90, (0.07, 0, 0.04))], interp="LINEAR")
        nozzle.aether_mpm.inherit_motion = False
        _stage(scene, coll, (0, 0, 0.02), (0.1, -0.22, 0.12), lens=50, ground_size=1)

    dom = bake.domain_object(scene)
    if dom is not None:
        dom["am_base_res"] = res or QUALITY["MEDIUM"]
        dom["am_base_pd"] = s.particle_density
    apply_quality(scene)
    s.frame_start, s.frame_end = 1, fe
    scene.frame_start, scene.frame_end = 1, fe
    scene.frame_set(1)
