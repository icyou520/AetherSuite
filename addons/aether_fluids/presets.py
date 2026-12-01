"""Ready-made liquid shots in real units (metres, seconds)."""

import math

import bmesh
import bpy
from mathutils import Vector

QUALITY = {"PREVIEW": 64, "MEDIUM": 110, "HIGH": 160, "ULTRA": 240}
# Demos are tuned at Medium. Per level: grid scale, mesh voxels per cell, particle radius, smoothing
LEVELS = {"PREVIEW": (0.55, 1, 0.9, 2), "MEDIUM": (1.0, 2, 0.8, 2), "HIGH": (1.4, 2, 0.75, 2),
          "ULTRA": (1.75, 3, 0.7, 1)}


def apply_quality(scene):
    """Quality on a demo scales the demo's own grid and sharpens its surface; otherwise a fixed grid."""
    from . import bake
    s = scene.aether_fluids
    dom = bake.domain_object(scene)
    base = dom.get("afl_base_res") if dom is not None else None
    if not base:
        s.resolution = QUALITY[s.quality]
        return
    scale, detail, radius, smooth = LEVELS[s.quality]
    s.resolution = max(16, round(base * scale))
    s.surface_detail, s.particle_radius, s.surface_smoothing = detail, radius, smooth

PRESETS = {
    "DAM_BREAK": ("Dam Break", "1.4 m water column collapses down a 4 m tank and slams a pillar"),
    "DROP_SPLASH": ("Drop Splash", "A 60 cm ball of water drops into a pool: crown splash, spray and foam"),
    "FOUNTAIN": ("Fountain", "5.6 m/s arcing jet rises 1.5 m and splashes into a shallow basin"),
    "WAVE_TANK": ("Wave Tank", "Piston paddle drives waves up a sloped beach until they break"),
    "RIVER_ROCKS": ("River Rocks", "Shallow 2.5 m/s river pours over and around rocks; open outflow"),
    "CITY_WAVE": ("City Wave", "Flood wave crashes through a block of buildings"),
    "HONEY_DRIZZLE": ("Honey Drizzle", "Thick honey stream piles and folds onto a pancake stack, then runs down"),
    "OIL_POUR": ("Oil Pour", "Golden oil poured into a bowl, swirling and settling"),
    "SLIME_DROP": ("Slime Drop", "Green slime blob splats on steps and oozes down"),
    "CHOCOLATE_MELT": ("Chocolate Melt", "Chocolate squares melt on a hot plate and pool together"),
    "ICE_CREAM_MELT": ("Ice Cream Melt", "Strawberry scoop melts in warm air and drips down the cone"),
    "WAX_MONKEY": ("Wax Monkey", "Wax Suzanne melts from the hot floor up and slumps into a puddle"),
    "LAVA_FLOW": ("Lava Flow", "Glowing lava pours down a slope and crusts over as it cools"),
    "OCEAN_SWELL": ("Ocean Swell", "Open-sea swell: 1 m waves with cross chop roll endlessly past the camera"),
    "BEACH_BREAK": ("Beach Break", "Swell steepens over a sandy slope, curls, breaks and runs up the beach"),
    "ROCKY_COAST": ("Rocky Coast", "Waves slam into boulders and a cliff, throwing spray and leaving foam"),
    "STORM_PIER": ("Storm Pier", "Heavy storm sea surges through pier pylons and smashes the deck"),
    "BOAT_WAKE": ("Boat Wake", "A hull ploughs through a light chop, leaving a bow wave and wake"),
}

OCEAN = ("OCEAN_SWELL", "BEACH_BREAK", "ROCKY_COAST", "STORM_PIER", "BOAT_WAKE")

LIQUID_OF = {**{k: "OCEAN" for k in OCEAN},"HONEY_DRIZZLE": "HONEY", "OIL_POUR": "OIL", "SLIME_DROP": "SLIME", "CHOCOLATE_MELT": "CHOCOLATE",
             "ICE_CREAM_MELT": "ICE_CREAM", "WAX_MONKEY": "WAX", "LAVA_FLOW": "LAVA"}


# One-click liquids for the user's own objects: role, temperature and the scene's liquid and solver settings,
# read from the demo. id: (label, description, demo, role)
OBJECT_PRESETS = {
    "WATER": ("Water", "The object becomes a volume of splashy water with whitewater", "DROP_SPLASH", "FLUID"),
    "HONEY": ("Honey", "Thick golden honey that piles up and folds", "HONEY_DRIZZLE", "FLUID"),
    "OIL": ("Oil", "Runny golden oil", "OIL_POUR", "FLUID"),
    "SLIME": ("Slime", "Gooey green slime that oozes", "SLIME_DROP", "FLUID"),
    "LAVA": ("Lava", "Glowing lava that crusts over as it cools", "LAVA_FLOW", "FLUID"),
    "CHOCOLATE": ("Melting Chocolate", "A solid chocolate object that melts into a pool", "CHOCOLATE_MELT", "MELT"),
    "ICE_CREAM": ("Melting Ice Cream", "Ice cream that melts in warm air and drips", "ICE_CREAM_MELT", "MELT"),
    "WAX": ("Melting Wax", "Wax that melts from heat and slumps into a puddle", "WAX_MONKEY", "MELT"),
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


def _sphere(name, r, coll, subdiv=3, **kw):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _cylinder(name, r, h, coll, segs=32, **kw):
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


def _lathe(name, profile, coll, segs=48, **kw):
    """Closed solid of revolution around Z from a closed (r, z) polygon that does not touch the axis."""
    bm = bmesh.new()
    vs = [bm.verts.new((r, 0.0, z)) for r, z in profile]
    es = [bm.edges.new((vs[i], vs[(i + 1) % len(vs)])) for i in range(len(vs))]
    bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=segs,
                   use_duplicate=False)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _cone(name, r_bottom, r_top, h, coll, segs=32, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r_bottom, radius2=r_top, depth=h)
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _suzanne(name, size, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm)
    bmesh.ops.scale(bm, vec=(size / 2, size / 2, size / 2), verts=bm.verts)
    return _mesh_object(name, bm, coll, smooth=True, **kw)


def _shader(name, color, rough=0.6):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
    m.diffuse_color = (*color, 1.0)
    return m


def _role(ob, role, **over):
    p = ob.aether_fluid
    p.role = role
    for k, v in over.items():
        setattr(p, k, v)
    if role == "COLLIDER":
        ob.data.materials.append(_shader("AFL_Concrete", (0.42, 0.41, 0.4)))
    elif role in ("FLUID", "EMITTER", "DOMAIN", "MELT"):
        ob.display_type = "WIRE"
        ob.hide_render = True
    return ob


def _domain(coll, lo, hi):
    lo, hi = Vector(lo), Vector(hi)
    ob = _box("AFL_Domain", hi - lo, coll, loc=(lo + hi) / 2)
    return _role(ob, "DOMAIN")


def _keys(ob, path, frames_values, interp="BEZIER", cyclic=False):
    for fr, val in frames_values:
        setattr(ob, path, val)
        ob.keyframe_insert(path, frame=fr)
    ad = ob.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            for fc in strip.channelbag(ad.action_slot).fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = interp
                if cyclic:
                    fc.modifiers.new("CYCLES")


def _stage(scene, coll, target, cam_at, lens=35, ground_size=40, ground_z=0.0):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=ground_size / 2)
    ground = _mesh_object("AFL_Ground", bm, coll, loc=(target[0], target[1], ground_z - 0.002))
    ground.data.materials.append(_shader("AFL_Floor", (0.2, 0.21, 0.22), 0.8))
    cd = bpy.data.cameras.new("AFL_Camera")
    cd.lens = lens
    cam = bpy.data.objects.new("AFL_Camera", cd)
    coll.objects.link(cam)
    t = Vector(target)
    cam.location = Vector(cam_at)
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    d = (Vector(cam_at) - t).length
    for name, off, energy, size, col in (("AFL_Key", (0.6, -0.8, 1.0), 600, 4.0, (1.0, 0.96, 0.9)),
                                         ("AFL_Rim", (-1.0, 0.5, 1.1), 300, 1.6, (0.8, 0.88, 1.0))):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = energy * (d / 6) ** 2, size * d / 6, col
        lo = bpy.data.objects.new(name, ld)
        lo.location = t + Vector(off) * d * 0.8
        lo.rotation_euler = (t - lo.location).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AFL_World")
    w = scene.world
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (0.32, 0.38, 0.45, 1.0)
        bg.inputs[1].default_value = 0.8
    return ground


def _sea(coll, lo, hi, depth, **waves):
    """Ocean water filling the domain floor to `depth`, with room above for the crests."""
    h = depth + 0.5 * waves.get("wave_height", 0.6)
    w = _box("Sea", (hi[0] - lo[0], hi[1] - lo[1], h), coll,
             loc=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + h / 2))
    return _role(w, "FLUID", use_waves=True, **waves)


def _rock(name, r, coll, loc, scale=(1, 1, 1), rot=(0, 0, 0), seed=0):
    import random
    rnd = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r)
    for v in bm.verts:
        v.co *= 1.0 + rnd.uniform(-0.18, 0.18)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True, smooth=1.0)
    for v in bm.verts:
        v.co *= 1.0 + rnd.uniform(-0.04, 0.04)
    ob = _mesh_object(name, bm, coll, loc=loc, rot=rot, smooth=True)
    ob.scale = scale
    _role(ob, "COLLIDER")
    ob.data.materials.clear()
    ob.data.materials.append(_shader("AFL_Rock", (0.16, 0.15, 0.14), 0.85))
    return ob


def _beach(name, coll, x0, length, height, width=24.0, color=(0.76, 0.67, 0.48)):
    """Sloped sand beach rising along +X from x0, wider than the domain, with a flat top behind it."""
    _paint(_role(_wedge(name, length, width, height, coll, loc=(x0, 0, 0)), "COLLIDER"), "AFL_Sand", color)
    _paint(_role(_box(name + "Top", (30.0, width, height), coll, loc=(x0 + length + 15.0, 0, height / 2)),
                 "COLLIDER"), "AFL_Sand", color)


def _paint(ob, name, color, rough=0.8):
    ob.data.materials.clear()
    ob.data.materials.append(_shader(name, color, rough))
    return ob


def _horizon(coll, lo, hi, level, wave_height, wave_length, size=160.0):
    """Sea surface reaching the horizon around the domain, with a hole where the simulation is."""
    from . import materials
    import numpy as np
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    hx, hy = (hi[0] - lo[0]) / 2 - 0.02, (hi[1] - lo[1]) / 2 - 0.02

    def axis(h):
        out = np.geomspace(1.0, size / 2 - h + 1.0, 14) - 1.0 + h
        return np.concatenate([-out[::-1], np.linspace(-h, h, 9)[1:-1], out])

    xs, ys = axis(hx), axis(hy)
    bm = bmesh.new()
    vs = [[bm.verts.new((x, y, 0.0)) for x in xs] for y in ys]
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            if -hx <= xs[i] < hx and -hy <= ys[j] < hy:
                continue
            bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    ob = _mesh_object("AFL_Horizon", bm, coll, loc=(cx, cy, level), smooth=True)
    sub = ob.modifiers.new("Subdivide", "SUBSURF")
    sub.subdivision_type, sub.levels, sub.render_levels = "SIMPLE", 2, 3
    try:
        oc = ob.modifiers.new("Ocean", "OCEAN")
        oc.geometry_mode = "DISPLACE"
        oc.spatial_size = int(max(20, wave_length * 6))
        oc.resolution = 10
        oc.wave_scale = max(0.05, wave_height * 0.35)
        oc.choppiness = 0.8
        oc.wind_velocity = max(4.0, math.sqrt(9.81 * wave_length / (2 * math.pi)) * 1.6)
        oc.wave_alignment = 0.5
        oc.wave_direction = 0.0
        drv = oc.driver_add("time").driver
        drv.expression = "frame / 24"
    except (RuntimeError, TypeError, AttributeError):
        pass
    m = bpy.data.materials.get("AFL_HorizonSea") or bpy.data.materials.new("AFL_HorizonSea")
    m.use_nodes = True
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.025, 0.1, 0.115, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.06
        materials._input(bsdf, "IOR").default_value = 1.34
    m.diffuse_color = (0.025, 0.1, 0.115, 1.0)
    ob.data.materials.append(m)
    return ob


def _ocean_look(scene, ground, ww_scale=1.0):
    s = scene.aether_fluids
    s.use_whitewater = True
    s.ww_emission, s.ww_crest, s.ww_trapped_air = 35.0, 1.2, 1.0
    s.ww_lifetime, s.ww_foam_decay = 3.0, 1.0
    s.ww_size_spray, s.ww_size_foam, s.ww_size_bubble = 0.005 * ww_scale, 0.008 * ww_scale, 0.004 * ww_scale
    for o in scene.collection.all_objects:
        p = getattr(o, "aether_fluid", None)
        if p is not None and p.role == "FLUID" and p.use_waves:
            lo = o.matrix_world @ Vector(o.bound_box[0])
            hi = o.matrix_world @ Vector(o.bound_box[6])
            dom = next(d for d in scene.collection.all_objects if d.aether_fluid.role == "DOMAIN")
            dlo = dom.matrix_world @ Vector(dom.bound_box[0])
            dhi = dom.matrix_world @ Vector(dom.bound_box[6])
            _horizon(o.users_collection[0], dlo, dhi, hi.z - 0.5 * p.wave_height, p.wave_height, p.wave_length)
            break
    ground.data.materials.clear()
    ground.data.materials.append(_shader("AFL_Seabed", (0.1, 0.1, 0.075), 0.9))
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (0.45, 0.6, 0.78, 1.0)
        bg.inputs[1].default_value = 1.0


def _tank_walls(coll, lo, hi, t=0.05, skip=()):
    """Thin glass-like visual walls around the domain (render only, not colliders)."""
    m = _shader("AFL_TankEdge", (0.6, 0.65, 0.7), 0.3)
    lo, hi = Vector(lo), Vector(hi)
    c = (lo + hi) / 2
    s = hi - lo
    walls = {"-x": ((lo.x - t / 2, c.y, c.z), (t, s.y + 2 * t, s.z)),
             "+x": ((hi.x + t / 2, c.y, c.z), (t, s.y + 2 * t, s.z)),
             "-y": ((c.x, lo.y - t / 2, c.z), (s.x, t, s.z)),
             "+y": ((c.x, hi.y + t / 2, c.z), (s.x, t, s.z))}
    for k, (loc, size) in walls.items():
        if k in skip:
            continue
        w = _box("AFL_Wall" + k, size, coll, loc=loc)
        w.data.materials.append(m)
        if k in ("-y", "+x"):
            w.hide_render = True
            w.hide_set(True)


# --------------------------------------------------------------------------- build

def build(context, pid):
    from . import bake
    scene = context.scene
    s = scene.aether_fluids
    bake.clear(scene)
    for name in [c.name for c in scene.collection.children if c.name.startswith("AFL_")]:
        _purge(name)
    coll = _collection(scene, "AFL_" + PRESETS[pid][0].replace(" ", ""))
    s.preset = pid
    s.open_nx = s.open_px = s.open_ny = s.open_py = s.open_nz = False
    s.open_pz = True
    s.gravity = 1.0
    s.liquid = LIQUID_OF.get(pid, "WATER")
    s.use_melting = False
    s.air_temperature, s.air_coupling, s.heat_spread, s.melt_softness = 0.8, 1.0, 2.0, 0.1
    s.frame_start, fe = 1, 120
    res = None

    if pid == "DAM_BREAK":
        lo, hi = (0, -1, 0), (4, 1, 2)
        _domain(coll, lo, hi)
        _role(_box("Water", (1.2, 2.0, 1.4), coll, loc=(0.6, 0, 0.7)), "FLUID")
        _role(_cylinder("Pillar", 0.22, 2.0, coll, loc=(2.7, 0.15, 1.0)), "COLLIDER")
        _tank_walls(coll, lo, hi)
        _stage(scene, coll, (2.0, 0, 0.5), (5.6, -4.6, 3.0))

    elif pid == "DROP_SPLASH":
        fe = 90
        lo, hi = (-1, -1, 0), (1, 1, 1.8)
        _domain(coll, lo, hi)
        _role(_box("Pool", (2.0, 2.0, 0.55), coll, loc=(0, 0, 0.275)), "FLUID")
        _role(_sphere("Drop", 0.3, coll, loc=(0, 0, 1.3)), "FLUID", velocity=(0, 0, -2.5))
        _tank_walls(coll, lo, hi)
        _stage(scene, coll, (0, 0, 0.5), (2.6, -3.0, 1.9), lens=40)

    elif pid == "FOUNTAIN":
        fe = 150
        lo, hi = (-1.5, -1.5, 0), (1.5, 1.5, 2.6)
        _domain(coll, lo, hi)
        _role(_box("Basin", (3.0, 3.0, 0.2), coll, loc=(0, 0, 0.1)), "FLUID")
        _role(_cylinder("Nozzle", 0.13, 0.14, coll, loc=(0, 0, 0.33)), "EMITTER", velocity=(1.1, 0.3, 5.5),
              emit_start=1, emit_end=120)
        _role(_cylinder("Pedestal", 0.2, 0.26, coll, loc=(0, 0, 0.13)), "COLLIDER")
        _tank_walls(coll, lo, (1.5, 1.5, 0.45))
        _stage(scene, coll, (0, 0, 1.0), (3.6, -4.4, 2.2), lens=35)

    elif pid == "WAVE_TANK":
        fe = 180
        lo, hi = (0, -0.6, 0), (6, 0.6, 1.4)
        _domain(coll, lo, hi)
        _role(_box("Water", (6.0, 1.2, 0.45), coll, loc=(3.0, 0, 0.225)), "FLUID")
        paddle = _role(_box("Paddle", (0.12, 1.3, 1.0), coll, loc=(0.2, 0, 0.5)), "COLLIDER")
        _keys(paddle, "location", [(1, (0.15, 0, 0.5)), (24, (0.75, 0, 0.5)), (48, (0.15, 0, 0.5))], cyclic=True)
        _role(_wedge("Beach", 2.6, 1.3, 0.9, coll, loc=(3.45, 0, 0.0)), "COLLIDER")
        _tank_walls(coll, lo, hi)
        _stage(scene, coll, (3.0, 0, 0.4), (6.4, -4.8, 2.6), lens=35)

    elif pid == "RIVER_ROCKS":
        fe = 150
        lo, hi = (0, -1, 0), (6, 1, 1.2)
        _domain(coll, lo, hi)
        s.open_px = True
        _role(_box("Stream", (6.0, 2.0, 0.3), coll, loc=(3.0, 0, 0.15)), "FLUID", velocity=(2.5, 0, 0))
        _role(_box("Inflow", (0.25, 2.0, 0.35), coll, loc=(0.125, 0, 0.175)), "EMITTER", velocity=(2.5, 0, 0),
              emit_start=1, emit_end=fe)
        for i, (x, y, r, sz) in enumerate(((1.8, -0.3, 0.32, 0.8), (2.6, 0.5, 0.26, 0.7), (3.3, -0.55, 0.22, 0.6),
                                           (4.0, 0.1, 0.36, 0.75), (4.9, -0.2, 0.2, 0.9))):
            rock = _sphere(f"Rock{i}", r, coll, subdiv=2, loc=(x, y, r * sz * 0.6))
            rock.scale = (1.15, 0.9, sz)
            rock.rotation_euler = (0.2 * i, 0.3, 0.7 * i)
            _role(rock, "COLLIDER")
        _tank_walls(coll, lo, (6, 1, 0.5), skip=("-x", "+x"))
        _stage(scene, coll, (3.0, 0, 0.2), (6.8, -3.8, 2.6), lens=35)

    elif pid == "CITY_WAVE":
        fe = 150
        lo, hi = (0, -2, 0), (8, 2, 2.5)
        _domain(coll, lo, hi)
        _role(_box("Flood", (1.8, 4.0, 1.8), coll, loc=(0.9, 0, 0.9)), "FLUID")
        import random
        rnd = random.Random(7)
        k = 0
        for gx in range(3):
            for gy in range(4):
                if rnd.random() < 0.15:
                    continue
                w, d, h = rnd.uniform(0.45, 0.7), rnd.uniform(0.45, 0.7), rnd.uniform(0.6, 2.2)
                b = _box(f"Building{k}", (w, d, h), coll, loc=(4.2 + gx * 1.15 + rnd.uniform(-0.1, 0.1),
                                                               -1.45 + gy * 0.97, h / 2))
                _role(b, "COLLIDER")
                k += 1
        _tank_walls(coll, lo, (8, 2, 0.6))
        _stage(scene, coll, (4.5, 0, 0.5), (9.6, -6.4, 4.4), lens=35)

    elif pid == "HONEY_DRIZZLE":
        fe, res = 150, 100
        _domain(coll, (-0.2, -0.2, 0), (0.2, 0.2, 0.45))
        plate = _role(_cylinder("Plate", 0.19, 0.012, coll, segs=48, loc=(0, 0, 0.006)), "COLLIDER")
        for i in range(3):
            pc = _cylinder(f"Pancake{i}", 0.13 - 0.004 * i, 0.022, coll, segs=48, loc=(0.005 * i, 0, 0.023 + 0.022 * i))
            _role(pc, "COLLIDER")
            pc.data.materials.clear()
            pc.data.materials.append(_shader("AFL_Pancake", (0.75, 0.48, 0.2), 0.7))
        plate.data.materials.clear()
        plate.data.materials.append(_shader("AFL_Ceramic", (0.92, 0.92, 0.9), 0.2))
        _role(_cylinder("Spout", 0.013, 0.02, coll, loc=(0.02, 0, 0.4)), "EMITTER", velocity=(0, 0, -0.4),
              emit_start=1, emit_end=55)
        _stage(scene, coll, (0, 0, 0.1), (0.55, -0.6, 0.38), lens=50, ground_size=3)

    elif pid == "OIL_POUR":
        fe, res = 160, 110
        _domain(coll, (-0.3, -0.3, 0), (0.3, 0.3, 0.5))
        prof = [(0.06, 0.0), (0.16, 0.012), (0.24, 0.06), (0.28, 0.15), (0.285, 0.16), (0.27, 0.16),
                (0.255, 0.15), (0.22, 0.07), (0.15, 0.03), (0.06, 0.02)]
        bowl = _role(_lathe("Bowl", prof, coll), "COLLIDER")
        base = _role(_cylinder("BowlBase", 0.08, 0.02, coll, loc=(0, 0, 0.01)), "COLLIDER")
        for o in (bowl, base):
            o.data.materials.clear()
            o.data.materials.append(_shader("AFL_Ceramic", (0.92, 0.92, 0.9), 0.2))
        _role(_cylinder("Spout", 0.02, 0.03, coll, loc=(0.08, 0, 0.44)), "EMITTER", velocity=(-0.25, 0.15, -0.6),
              emit_start=1, emit_end=100)
        _stage(scene, coll, (0, 0, 0.1), (0.75, -0.8, 0.6), lens=45, ground_size=4)

    elif pid == "SLIME_DROP":
        fe, res = 150, 110
        _domain(coll, (-0.5, -0.3, 0), (0.5, 0.3, 0.6))
        for i in range(3):
            h = 0.3 - 0.1 * i
            _role(_box(f"Step{i}", (0.3, 0.6, h), coll, loc=(-0.35 + 0.3 * i, 0, h / 2)), "COLLIDER")
        _role(_sphere("Slime", 0.1, coll, loc=(-0.38, 0, 0.5)), "FLUID", velocity=(0.4, 0, 0))
        _stage(scene, coll, (0, 0, 0.15), (0.9, -1.3, 0.75), lens=40, ground_size=6)

    elif pid == "CHOCOLATE_MELT":
        fe, res = 200, 110
        s.use_melting = True
        s.air_temperature, s.air_coupling, s.heat_spread = 0.45, 0.2, 1.5
        _domain(coll, (-0.25, -0.25, 0), (0.25, 0.25, 0.15))
        plate = _role(_cylinder("HotPlate", 0.22, 0.015, coll, segs=48, loc=(0, 0, 0.0075)), "COLLIDER",
                      heater=True, heat_temperature=1.0)
        plate.data.materials.clear()
        plate.data.materials.append(_shader("AFL_Steel", (0.25, 0.25, 0.27), 0.3))
        for i, (x, y, rz) in enumerate(((-0.07, -0.02, 0.2), (0.07, 0.03, -0.4), (0.0, -0.1, 1.1), (-0.01, 0.1, 0.7))):
            _role(_box(f"Choco{i}", (0.07, 0.07, 0.03), coll, loc=(x, y, 0.031), rot=(0, 0, rz)), "MELT",
                  temperature=0.0)
        _stage(scene, coll, (0, 0, 0.02), (0.38, -0.45, 0.32), lens=50, ground_size=3)

    elif pid == "ICE_CREAM_MELT":
        fe, res = 240, 100
        s.use_melting = True
        s.air_temperature, s.air_coupling, s.heat_spread = 0.62, 0.08, 1.0
        _domain(coll, (-0.12, -0.12, 0), (0.12, 0.12, 0.3))
        plate = _role(_cylinder("Plate", 0.11, 0.008, coll, segs=48, loc=(0, 0, 0.004)), "COLLIDER")
        plate.data.materials.clear()
        plate.data.materials.append(_shader("AFL_Ceramic", (0.92, 0.92, 0.9), 0.2))
        cone = _role(_cone("Cone", 0.006, 0.038, 0.13, coll, loc=(0, 0, 0.09 + 0.065)), "COLLIDER")
        cone.data.materials.clear()
        cone.data.materials.append(_shader("AFL_Wafer", (0.8, 0.55, 0.25), 0.8))
        _role(_sphere("Scoop", 0.042, coll, subdiv=3, loc=(0, 0, 0.255)), "MELT", temperature=0.2)
        _stage(scene, coll, (0, 0, 0.16), (0.36, -0.44, 0.34), lens=45, ground_size=2)

    elif pid == "WAX_MONKEY":
        fe, res = 240, 100
        s.use_melting = True
        s.air_temperature, s.air_coupling, s.heat_spread = 0.43, 0.25, 7.0
        _domain(coll, (-0.35, -0.35, 0), (0.35, 0.35, 0.4))
        floor = _role(_box("HotFloor", (0.7, 0.7, 0.02), coll, loc=(0, 0, 0.01)), "COLLIDER", heater=True,
                      heat_temperature=1.0)
        floor.data.materials.clear()
        floor.data.materials.append(_shader("AFL_Steel", (0.25, 0.25, 0.27), 0.3))
        _role(_suzanne("WaxMonkey", 0.3, coll, loc=(0, 0, 0.16), rot=(math.radians(10), 0, 0)), "MELT",
              temperature=0.0)
        _stage(scene, coll, (0, 0, 0.12), (0.7, -0.85, 0.45), lens=45, ground_size=4)

    elif pid == "LAVA_FLOW":
        fe, res = 200, 120
        s.use_melting = True
        s.air_temperature, s.air_coupling, s.heat_spread, s.melt_softness = 0.15, 0.25, 10.0, 0.12
        _domain(coll, (0, -0.6, 0), (3.0, 0.6, 1.0))
        _role(_wedge("Slope", 3.0, 1.3, 0.7, coll, loc=(3.0, 0, 0), rot=(0, 0, math.pi)), "COLLIDER")
        for i, (x, y, r) in enumerate(((1.0, 0.2, 0.12), (1.6, -0.25, 0.1), (2.2, 0.1, 0.14))):
            z = 0.7 * (3.0 - x) / 3.0
            rock = _role(_sphere(f"Rock{i}", r, coll, subdiv=2, loc=(x, y, z)), "COLLIDER")
            rock.scale = (1.2, 1.0, 0.7)
        _role(_box("Vent", (0.2, 0.35, 0.12), coll, loc=(0.18, 0, 0.75)), "EMITTER", velocity=(1.2, 0, -0.3),
              temperature=1.0, emit_start=1, emit_end=160)
        _stage(scene, coll, (1.5, 0, 0.3), (3.6, -2.6, 1.6), lens=35, ground_size=12)
        w = scene.world
        bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg is not None:
            bg.inputs[0].default_value = (0.05, 0.05, 0.07, 1.0)
            bg.inputs[1].default_value = 0.3

    elif pid == "OCEAN_SWELL":
        fe, res = 150, 160
        lo, hi = (0, -3.5, 0), (14, 3.5, 3.0)
        _domain(coll, lo, hi)
        _sea(coll, lo, hi, 1.4, wave_height=0.8, wave_length=6.0, wave_spread=0.5, wave_count=6,
             wave_chop=0.45, wave_seed=3, wave_absorb=True)
        ground = _stage(scene, coll, (7.5, 0.5, 1.3), (5.5, -5.2, 2.4), lens=28, ground_size=60)
        _ocean_look(scene, ground)

    elif pid == "BEACH_BREAK":
        fe, res = 180, 180
        lo, hi = (0, -4.5, 0), (18, 4.5, 2.6)
        _domain(coll, lo, hi)
        _sea(coll, lo, hi, 1.2, wave_height=0.75, wave_length=8.0, wave_spread=0.15, wave_count=3,
             wave_chop=0.2, wave_seed=5)
        _beach("Beach", coll, 6.0, 12.0, 1.8)
        ground = _stage(scene, coll, (10.0, 0.0, 0.9), (16.8, -2.6, 2.4), lens=30, ground_size=60)
        _ocean_look(scene, ground)

    elif pid == "ROCKY_COAST":
        fe, res = 160, 160
        lo, hi = (0, -4, 0), (14, 4, 3.6)
        _domain(coll, lo, hi)
        _sea(coll, lo, hi, 1.5, wave_height=1.1, wave_length=7.0, wave_angle=0.12, wave_spread=0.4,
             wave_count=5, wave_chop=0.4, wave_seed=11)
        _rock("Cliff", 2.6, coll, (13.6, 0.0, 1.2), scale=(0.9, 2.0, 1.25), seed=1)
        for i, (x, y, r, sc) in enumerate(((9.2, -2.2, 0.7, (1.3, 1.0, 1.4)), (10.4, 1.6, 0.9, (1.2, 1.1, 1.6)),
                                           (8.3, 0.6, 0.55, (1.0, 1.3, 1.5)), (11.3, -0.6, 0.8, (1.1, 1.0, 1.8)),
                                           (7.4, -1.0, 0.4, (1.2, 0.9, 1.6)))):
            _rock(f"Boulder{i}", r, coll, (x, y, r * 0.5), scale=sc, rot=(0.2 * i, 0.1, 0.9 * i), seed=i + 2)
        ground = _stage(scene, coll, (10.0, 0, 1.2), (4.2, -6.2, 3.2), lens=30, ground_size=60)
        _ocean_look(scene, ground)

    elif pid == "STORM_PIER":
        fe, res = 160, 170
        lo, hi = (0, -4, 0), (16, 4, 4.2)
        _domain(coll, lo, hi)
        _sea(coll, lo, hi, 1.8, wave_height=1.5, wave_length=10.0, wave_angle=-0.1, wave_spread=0.6,
             wave_count=7, wave_chop=0.6, wave_seed=21)
        _beach("Shore", coll, 11.0, 5.0, 2.9, color=(0.6, 0.55, 0.42))
        wood = ("AFL_Wood", (0.33, 0.24, 0.16))
        _paint(_role(_box("PierDeck", (9.5, 2.0, 0.22), coll, loc=(9.25, 0, 2.75)), "COLLIDER"), *wood)
        for i in range(6):
            for y in (-0.8, 0.8):
                x = 5.0 + 1.7 * i
                _paint(_role(_cylinder(f"Pylon{i}{'ab'[y > 0]}", 0.14, 2.8, coll, segs=16, loc=(x, y, 1.4)),
                             "COLLIDER"), *wood)
        ground = _stage(scene, coll, (8.5, 0, 1.6), (2.2, -7.2, 3.6), lens=30, ground_size=60)
        _ocean_look(scene, ground, 1.3)
        bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg is not None:
            bg.inputs[0].default_value = (0.25, 0.28, 0.32, 1.0)
            bg.inputs[1].default_value = 0.6

    elif pid == "BOAT_WAKE":
        fe, res = 150, 160
        lo, hi = (0, -3, 0), (14, 3, 2.0)
        _domain(coll, lo, hi)
        _sea(coll, lo, hi, 1.0, wave_height=0.12, wave_length=2.5, wave_angle=1.2, wave_spread=0.8,
             wave_count=6, wave_chop=0.5, wave_seed=8, wave_maker=False, wave_absorb=True)
        hull = _sphere("Hull", 1.0, coll, subdiv=3, loc=(1.6, -0.4, 1.0))
        hull.scale = (1.7, 0.55, 0.45)
        _paint(_role(hull, "COLLIDER"), "AFL_Hull", (0.92, 0.92, 0.9), 0.3)
        _keys(hull, "location", [(1, (1.6, -0.4, 1.0)), (fe, (12.4, -0.4, 1.0))], interp="LINEAR")
        ground = _stage(scene, coll, (7.5, 0, 0.9), (10.5, -6.0, 3.4), lens=30, ground_size=60)
        _ocean_look(scene, ground, 0.8)

    if pid not in OCEAN:
        s.ww_emission, s.ww_crest, s.ww_trapped_air, s.ww_lifetime, s.ww_foam_decay = 60.0, 1.0, 1.0, 2.5, 1.0
        s.ww_size_spray, s.ww_size_foam, s.ww_size_bubble = 0.004, 0.006, 0.003
    if not res:
        res = 150 if pid in ("WAVE_TANK", "RIVER_ROCKS", "CITY_WAVE") else QUALITY["MEDIUM"]
    dom = bake.domain_object(scene)
    if dom is not None:
        dom["afl_base_res"] = res
    apply_quality(scene)
    s.frame_end = fe
    scene.frame_start, scene.frame_end = s.frame_start, fe
    scene.frame_set(1)
