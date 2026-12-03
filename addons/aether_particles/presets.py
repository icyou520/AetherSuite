"""Ready-made particle setups (metres, seconds)."""

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

PRESETS = {
    "SPARKS": ("Grinder Sparks", "Hot streaks spray, bounce off the floor and a steel block, and split on impact"),
    "FIREWORKS": ("Fireworks", "Rockets climb and burst into 350 coloured trails each"),
    "MAGIC": ("Magic Swirl", "Glowing motes spiral around a vortex with curl noise and an attractor"),
    "SNOW": ("Snowfall", "Gusty snow drifts down and sticks to the ground and objects"),
    "RAIN": ("Rain Splash", "Rain streaks hit the ground and a bench and splash into droplets"),
    "DISINTEGRATE": ("Disintegrate", "Suzanne crumbles into ash that blows away as a sweep crosses her"),
    "SWARM": ("Swarm", "1500 boids flock after a moving target (separation, alignment, cohesion)"),
    "TORNADO": ("Tornado", "Debris cards get sucked in, spun and lifted by a vortex"),
    "CONFETTI": ("Confetti", "Two cannons fire spinning confetti that flutters down"),
    "GALAXY": ("Galaxy", "40k stars on two spiral arms orbit and wind up"),
    "SPARKLER": ("Sparkler", "A waved sparkler whose sparks branch three generations deep as they die"),
    "CROSSETTE": ("Crossette Fireworks", "Rockets burst into stars that each burst again (two replicate generations)"),
    "COMET": ("Comet", "A comet's dust tail curves behind while its ion tail streams straight down the solar wind"),
    "BLACK_HOLE": ("Black Hole", "An accretion disk spirals into the event horizon while twin jets fire from the poles"),
    "METEOR_STORM": ("Meteor Storm", "Burning meteors streak in and shatter into bouncing debris on impact"),
    "LEAF_DEVIL": ("Leaf Devil", "A wandering whirlwind sweeps through fallen leaves, lifts them and drops them behind"),
    "SPRINKLER": ("Sprinkler", "A spinning three-arm sprinkler throws curving jets that splash on the ground"),
    "FIZZ": ("Fizz", "Bubbles rise up a glass, pop at the surface and throw droplets that fall back"),
    "MAGNET": ("Iron Filings", "A cloud of metal filings swirls in and coats a magnetised Suzanne"),
    "DEBRIS": ("Debris Blast", "A blast throws rock chunks that shatter into smaller pieces on every impact"),
}


# One-click effects for the user's own objects: the emitter, object-free forces and look of a demo scene.
# id: (label, description, demo it is read from)
OBJECT_PRESETS = {
    "SPARKS": ("Sparks", "Hot sparks spray from the object's origin, bounce and split on impact", "SPARKS"),
    "SPARKLER": ("Sparkler", "Branching sparkler sparks that burst as they die", "SPARKLER"),
    "FIREWORK": ("Firework", "Launches a rocket that bursts into coloured trails", "FIREWORKS"),
    "MAGIC": ("Magic Dust", "Glowing motes drift off the surface on curl noise", "MAGIC"),
    "DISINTEGRATE": ("Disintegrate", "The object crumbles into ash that blows away as a sweep crosses it",
                     "DISINTEGRATE"),
    "SNOW": ("Snowfall", "The object emits gusty snow that drifts down and settles", "SNOW"),
    "RAIN": ("Rain", "The object emits rain streaks that splash into droplets", "RAIN"),
    "CONFETTI": ("Confetti", "Fires a burst of spinning confetti that flutters down", "CONFETTI"),
    "COMET": ("Comet Tails", "A curved dust tail and a straight ion tail stream off the object", "COMET"),
    "METEORS": ("Meteor Shower", "Burning meteors streak down and shatter on impact", "METEOR_STORM"),
    "WATER_JET": ("Water Jet", "A curving water jet that splashes on the ground", "SPRINKLER"),
    "BUBBLES": ("Bubbles", "Fizzy bubbles rise from the surface", "FIZZ"),
    "DEBRIS": ("Rock Debris", "A blast throws rock chunks that shatter into smaller pieces", "DEBRIS"),
}


def enum_items():
    return [(k, v[0], v[1]) for k, v in PRESETS.items()]


def describe(pid):
    return PRESETS.get(pid, ("", ""))[1]


# --------------------------------------------------------------------------- scene helpers

def _purge(name):
    old = bpy.data.collections.get(name)
    if old is not None:
        for o in list(old.all_objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)


def _obj(name, bm, coll, loc=(0, 0, 0), rot=(0, 0, 0), smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    ob.location, ob.rotation_euler = loc, rot
    coll.objects.link(ob)
    return ob


def _empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), kind="SINGLE_ARROW", size=0.5):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type, ob.empty_display_size = kind, size
    ob.location, ob.rotation_euler = loc, rot
    coll.objects.link(ob)
    return ob


def _box(name, size, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    return _obj(name, bm, coll, **kw)


def _plane(name, sx, sy, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    bmesh.ops.scale(bm, vec=(sx, sy, 1), verts=bm.verts)
    return _obj(name, bm, coll, **kw)


def _disk(name, r, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=48, radius=r)
    return _obj(name, bm, coll, **kw)


def _sphere(name, r, coll, subdiv=3, **kw):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    return _obj(name, bm, coll, smooth=True, **kw)


def _monkey(name, size, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bmesh.ops.scale(bm, vec=(size / 2,) * 3, verts=bm.verts)
    return _obj(name, bm, coll, smooth=True, **kw)


def _spiral_arms(name, coll, r0=0.4, r1=4.0, arms=2, turns=1.1, width=0.55):
    bm = bmesh.new()
    seg = 80
    for a in range(arms):
        base = a * 2 * math.pi / arms
        prev = None
        for i in range(seg + 1):
            t = i / seg
            r = r0 + (r1 - r0) * t
            th = base + turns * 2 * math.pi * t
            w = width * (0.4 + t)
            c, s_ = math.cos(th), math.sin(th)
            v1 = bm.verts.new(((r - w / 2) * c, (r - w / 2) * s_, 0))
            v2 = bm.verts.new(((r + w / 2) * c, (r + w / 2) * s_, 0))
            if prev:
                bm.faces.new((prev[0], prev[1], v2, v1))
            prev = (v1, v2)
    bmesh.ops.create_circle(bm, cap_ends=True, segments=32, radius=r0 * 1.6)
    return _obj(name, bm, coll)


def _cyl(name, r1, r2, depth, coll, open_top=False, segments=32, **kw):
    """Cylinder/cone standing on z=0 (object origin at the base)."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=r1, radius2=r2, depth=depth)
    bmesh.ops.translate(bm, vec=(0, 0, depth / 2), verts=bm.verts)
    if open_top:
        top = max(bm.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.delete(bm, geom=[top], context="FACES_ONLY")
    return _obj(name, bm, coll, smooth=True, **kw)


def _ring(name, r0, r1, coll, seg=96, **kw):
    bm = bmesh.new()
    inner = [bm.verts.new((r0 * math.cos(2 * math.pi * i / seg), r0 * math.sin(2 * math.pi * i / seg), 0))
             for i in range(seg)]
    outer = [bm.verts.new((r1 * math.cos(2 * math.pi * i / seg), r1 * math.sin(2 * math.pi * i / seg), 0))
             for i in range(seg)]
    for i in range(seg):
        j = (i + 1) % seg
        bm.faces.new((inner[i], outer[i], outer[j], inner[j]))
    return _obj(name, bm, coll, **kw)


def _rock(name, coll, seed=3, **kw):
    import random
    rnd = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
    for v in bm.verts:
        v.co *= 0.7 + 0.5 * rnd.random()
    bmesh.ops.scale(bm, vec=(1.0, 0.8, 0.65), verts=bm.verts)
    return _obj(name, bm, coll, **kw)


def _parent(child, parent):
    child.parent = parent
    child.matrix_parent_inverse.identity()
    return child


def _glass(name):
    m = _mat(name, (0.95, 0.97, 1.0), 0.02)
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    t = b.inputs.get("Transmission Weight")
    if t is not None:
        t.default_value = 1.0
    b.inputs["IOR"].default_value = 1.45
    b.inputs["Alpha"].default_value = 0.18
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    return m


def _emissive(name, color, strength):
    m = _mat(name, color, 0.5)
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Emission Color"].default_value = (*color, 1.0)
    b.inputs["Emission Strength"].default_value = strength
    return m


def _mat(name, color, rough=0.5, metal=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is not None:
        b.inputs["Base Color"].default_value = (*color, 1.0)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
    m.diffuse_color = (*color, 1.0)
    return m


def _stage(scene, coll, target, cam, lens=35, dark=False, ground=True, ground_size=30):
    if ground:
        g = _plane("AP_Ground", ground_size, ground_size, coll, loc=(target[0], target[1], -0.001))
        g.data.materials.append(_mat("AP_Floor", (0.08, 0.08, 0.09) if dark else (0.25, 0.26, 0.27), 0.7))
    cd = bpy.data.cameras.new("AP_Camera")
    cd.lens = lens
    c = bpy.data.objects.new("AP_Camera", cd)
    coll.objects.link(c)
    c.location = Vector(cam)
    c.rotation_euler = (Vector(target) - c.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = c
    d = (Vector(cam) - Vector(target)).length
    for name, off, e in (("AP_Key", (0.6, -0.8, 1.0), 500), ("AP_Rim", (-0.8, 0.9, 0.7), 350)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = e * (d / 6) ** 2 * (0.15 if dark else 1.0)
        ld.size = d / 2
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(target) + Vector(off) * d * 0.8
        lo.rotation_euler = (Vector(target) - lo.location).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AP_World")
    w = scene.world
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (0.004, 0.005, 0.01, 1) if dark else (0.3, 0.35, 0.42, 1)
        bg.inputs[1].default_value = 1.0


def _set(pg, **kw):
    for k, v in kw.items():
        setattr(pg, k, v)
    return pg


def _src(s, ob, **kw):
    x = s.sources.add()
    x.name = ob.name if ob is not None else "Source"
    x.object = ob
    return _set(x, **kw)


def _force(s, ftype, **kw):
    f = s.forces.add()
    f.type = ftype
    f.name = ftype.title().replace("_", " ")
    return _set(f, **kw)


def _coll(s, ob, rep=None, **kw):
    c = s.colliders.add()
    c.name, c.object = ob.name, ob
    _set(c, **kw)
    if rep:
        _set(c.replicate, enabled=True, **rep)
    return c


def _keys(ob, path, fv, interp="LINEAR", cyclic=False):
    for fr, val in fv:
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


def _dissolve(ob, axis_index, lo, hi, f0, f1):
    """GN modifier deleting faces behind an animated threshold along a local axis."""
    ng = bpy.data.node_groups.new("AP_Dissolve", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    sock = ng.interface.new_socket("Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    pos = N.new("GeometryNodeInputPosition")
    sep = N.new("ShaderNodeSeparateXYZ")
    cmp = N.new("FunctionNodeCompare")
    cmp.data_type, cmp.operation = "FLOAT", "LESS_THAN"
    dele = N.new("GeometryNodeDeleteGeometry")
    dele.domain = "FACE"
    L.new(pos.outputs[0], sep.inputs[0])
    L.new(sep.outputs[axis_index], cmp.inputs[0])
    L.new(gi.outputs["Threshold"], cmp.inputs[1])
    L.new(gi.outputs["Geometry"], dele.inputs["Geometry"])
    L.new(cmp.outputs[0], dele.inputs["Selection"])
    L.new(dele.outputs[0], go.inputs[0])
    mod = ob.modifiers.new("Dissolve", "NODES")
    mod.node_group = ng
    key = sock.identifier
    new_api = hasattr(mod, "properties")
    path = (f'modifiers["Dissolve"].properties.inputs.{key}.value' if new_api
            else f'modifiers["Dissolve"]["{key}"]')
    for fr, v in ((f0, lo), (f1, hi)):
        if new_api:
            getattr(mod.properties.inputs, key).value = v
        else:
            mod[key] = v
        ob.keyframe_insert(path, frame=fr)
    ad = ob.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            for fc in strip.channelbag(ad.action_slot).fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = "LINEAR"


# --------------------------------------------------------------------------- build

def build(context, pid):
    from . import bake
    scene = context.scene
    s = scene.aether_particles
    bake.clear(scene)
    for name in [c.name for c in scene.collection.children if c.name.startswith("AP_")]:
        _purge(name)
    coll = bpy.data.collections.new("AP_" + PRESETS[pid][0].replace(" ", ""))
    scene.collection.children.link(coll)
    s.preset = pid
    s.sources.clear()
    s.forces.clear()
    s.colliders.clear()
    for r in (s.death, s.ground_replicate):
        for p in r.bl_rna.properties:
            if not p.is_readonly:
                r.property_unset(p.identifier)
    s.use_ground, s.ground_height, s.ground_mode, s.ground_bounce, s.ground_friction = True, 0.0, "BOUNCE", 0.3, 0.3
    s.substeps, s.preroll, s.frame_start = 2, 0, 1
    s.shape, s.look, s.size_mult, s.glow, s.streak_length, s.spin = "POINTS", "GLOW", 1.0, 10.0, 0.03, 6.0
    s.align_velocity, s.instance_object = True, None
    fe = 120

    if pid == "SPARKS":
        g = _empty("Grinder", coll, loc=(0, 0, 0.8), rot=(0, math.radians(97), 0))
        _src(s, g, emit_from="POINT", rate=3500, speed_normal=8.0, spread=18, speed_var=0.35, life=1.4, life_var=0.4,
             size=0.004, size_var=0.4, color_mode="CONSTANT", color=(1, 0.6, 0.2))
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.25)
        s.ground_bounce, s.ground_friction = 0.35, 0.35
        _set(s.ground_replicate, enabled=True, count=2, probability=0.5, speed=1.5, spread=1.0, inherit=0.3,
             life=0.35, life_var=0.4, size_scale=0.6)
        block = _box("SteelBlock", (0.3, 1.2, 0.7), coll, loc=(2.0, 0, 0.35))
        block.data.materials.append(_mat("AP_Steel", (0.5, 0.5, 0.52), 0.35, 1.0))
        _coll(s, block, mode="BOUNCE", bounce=0.3, friction=0.3,
              rep=dict(count=2, probability=0.6, speed=1.2, life=0.3, size_scale=0.6))
        s.shape, s.look, s.glow, s.streak_length = "STREAK", "SPARK", 9.0, 0.025
        _stage(scene, coll, (1.0, 0, 0.4), (3.2, -3.6, 1.5), lens=35, dark=True)

    elif pid == "FIREWORKS":
        fe = 150
        s.use_ground = False
        for i, (x, fr) in enumerate(((-4, 1), (0, 18), (4, 34), (-2, 52), (2, 66))):
            la = _empty(f"Launcher{i}", coll, loc=(x, 0, 0), rot=(0, math.radians(6 * (x / 4)), 0))
            _src(s, la, emit_from="POINT", rate=0, burst_count=1, burst_frame=fr, speed_normal=24, spread=4,
                 speed_var=0.1, life=1.3, life_var=0.15, size=0.06, size_var=0.0, color=(1.0, 0.8, 0.5), drag=0.3)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.7, generations="CHILDREN")
        _set(s.death, enabled=True, count=350, speed=9.0, spread=2.0, inherit=0.25, life=1.9, life_var=0.4,
             size_scale=0.45, color_mode="PER_PARENT", hue_min=0.0, hue_max=1.0, max_gen=1, drag=1.5)
        s.shape, s.look, s.glow, s.streak_length = "STREAK", "GLOW", 60.0, 0.04
        _stage(scene, coll, (0, 0, 22), (0, -60, 12), lens=35, dark=True, ground=False)

    elif pid == "MAGIC":
        fe = 150
        s.use_ground = False
        orb = _sphere("Orb", 0.12, coll, loc=(0, 0, 1.0))
        orb.hide_render = True
        _src(s, orb, emit_from="FACES", rate=3000, speed_normal=0.4, spread=30, life=3.0, life_var=0.4, size=0.008,
             size_var=0.5, color_mode="RANDOM", hue_min=0.5, hue_max=0.85, saturation=0.7)
        axis = _empty("VortexAxis", coll, loc=(0, 0, 0), kind="PLAIN_AXES")
        _force(s, "CURL", strength=1.2, frequency=1.5, evolution=0.5, coupling=1.5)
        _force(s, "VORTEX", object=axis, strength=2.5, pull=1.2, lift=0.25, radius=3.0, falloff=0.7, coupling=2.0)
        att = _empty("Attractor", coll, loc=(0, 0, 1.0), kind="SPHERE", size=0.2)
        _force(s, "ATTRACT", object=att, strength=1.5, radius=2.5)
        _force(s, "DRAG", strength=0.4)
        s.look, s.glow = "GLOW", 18.0
        _stage(scene, coll, (0, 0, 1.0), (2.6, -3.0, 1.8), lens=40, dark=True)

    elif pid == "SNOW":
        fe = 200
        s.preroll = 120
        sky = _plane("SnowSky", 10, 10, coll, loc=(0, 0, 4.5))
        sky.hide_render = True
        _src(s, sky, emit_from="FACES", rate=4000, speed_normal=0.0, spread=0, velocity=(0, 0, -1.0), life=14,
             life_var=0.2, size=0.012, size_var=0.5, drag=1.0, frame_start=-200, frame_end=400,
             color_mode="CONSTANT", color=(1, 1, 1))
        _force(s, "WIND", vector=(0.6, 0.25, -0.9), strength=1.0, coupling=1.2, gust=0.8, frequency=0.4, evolution=0.3)
        _force(s, "CURL", strength=0.35, frequency=0.9, evolution=0.3, coupling=0.8)
        s.ground_mode = "STICK"
        mk = _monkey("Monkey", 1.0, coll, loc=(0, 0, 0.5), rot=(math.radians(-15), 0, math.radians(20)))
        mk.data.materials.append(_mat("AP_Stone", (0.3, 0.28, 0.27), 0.8))
        rock = _sphere("Rock", 0.45, coll, subdiv=2, loc=(1.6, 0.9, 0.2))
        rock.data.materials.append(_mat("AP_Stone", (0.3, 0.28, 0.27), 0.8))
        _coll(s, mk, mode="STICK")
        _coll(s, rock, mode="STICK")
        s.look = "SNOW"
        _stage(scene, coll, (0.4, 0, 0.6), (3.6, -4.0, 1.7), lens=35)

    elif pid == "RAIN":
        fe = 100
        s.preroll = 30
        sky = _plane("RainSky", 7, 7, coll, loc=(0, 0, 5))
        sky.hide_render = True
        _src(s, sky, emit_from="FACES", rate=5000, speed_normal=0.0, spread=0, velocity=(0.6, 0, -9.0),
             speed_var=0.0, life=1.6, life_var=0.0, size=0.004, size_var=0.3, frame_start=-50, frame_end=200,
             color_mode="CONSTANT", color=(0.9, 0.95, 1.0))
        _force(s, "GRAVITY")
        s.ground_mode = "KILL"
        _set(s.ground_replicate, enabled=True, count=3, speed=1.3, spread=0.6, inherit=0.0, life=0.35, life_var=0.3,
             size_scale=0.7)
        bench = _box("Bench", (1.6, 0.5, 0.08), coll, loc=(0, 0, 0.5))
        legs = [_box(f"Leg{i}", (0.08, 0.4, 0.46), coll, loc=(x, 0, 0.23)) for i, x in enumerate((-0.7, 0.7))]
        wood = _mat("AP_Wood", (0.35, 0.2, 0.1), 0.6)
        for o in [bench] + legs:
            o.data.materials.append(wood)
        _coll(s, bench, mode="KILL", rep=dict(count=3, speed=1.0, spread=0.6, inherit=0.0, life=0.3, size_scale=0.7))
        s.shape, s.look, s.streak_length = "STREAK", "WATER", 0.012
        _stage(scene, coll, (0, 0, 0.5), (2.6, -3.4, 1.3), lens=35)

    elif pid == "DISINTEGRATE":
        fe = 140
        mk = _monkey("Statue", 1.4, coll, loc=(0, 0, 1.1), rot=(math.radians(-10), 0, 0))
        mk.data.materials.append(_mat("AP_Clay", (0.35, 0.33, 0.31), 0.7))
        xs = [v.co.x for v in mk.data.vertices]
        lo, hi = min(xs), max(xs)
        _dissolve(mk, 0, lo, hi, 20, 100)
        _src(s, mk, emit_from="FACES", rate=30000, speed_normal=0.15, spread=60, life=2.5, life_var=0.5,
             size=0.007, size_var=0.5, frame_start=20, frame_end=100, mask="SWEEP", sweep_axis="X", sweep_band=0.04,
             color_mode="CONSTANT", color=(0.33, 0.31, 0.29), drag=1.2)
        _force(s, "CURL", strength=1.0, frequency=1.6, evolution=0.6, coupling=1.2)
        _force(s, "WIND", vector=(1.6, 0.3, 0.6), strength=1.0, coupling=0.6, gust=0.6, frequency=0.5)
        _force(s, "GRAVITY", strength=0.05)
        s.use_ground = False
        s.look = "DUST"
        _stage(scene, coll, (0.6, 0, 1.1), (2.8, -4.2, 1.6), lens=40)

    elif pid == "SWARM":
        fe = 200
        s.use_ground = False
        box = _box("Spawn", (2, 2, 1), coll, loc=(0, 0, 2))
        box.hide_render = True
        box.display_type = "WIRE"
        _src(s, box, emit_from="VOLUME", rate=0, burst_count=1500, burst_frame=1, speed_normal=2.0, spread=180,
             life=1000, life_var=0.0, size=0.22, size_var=0.25, color_mode="RANDOM", hue_min=0.02, hue_max=0.12,
             saturation=0.7)
        tgt = _empty("Target", coll, kind="SPHERE", size=0.3)
        _keys(tgt, "location", [(1, (4, 0, 2.5)), (50, (0, 4, 1.5)), (100, (-4, 0, 3)), (150, (0, -4, 2)),
                                (200, (4, 0, 2.5))], interp="BEZIER")
        _force(s, "INTERACT", radius=0.7, separation=6.0, alignment=1.5, cohesion=0.6)
        _force(s, "ATTRACT", object=tgt, strength=3.0, radius=0.0)
        _force(s, "SPEED_LIMIT", min_speed=1.5, max_speed=3.5)
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.25, radius2=0.0, depth=1.0)
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(-90), 3, "X"))
        fish = _obj("BoidShape", bm, coll, loc=(0, 0, -50), smooth=False)
        fish.hide_render = True
        fish.hide_set(True)
        s.shape, s.instance_object, s.align_velocity, s.look = "INSTANCE", fish, True, "SOLID"
        _stage(scene, coll, (0, 0, 2), (8, -9, 6), lens=35, ground=False)

    elif pid == "TORNADO":
        fe = 200
        s.preroll = 40
        disk = _disk("DebrisField", 3.0, coll, loc=(0, 0, 0.05))
        disk.hide_render = True
        _src(s, disk, emit_from="FACES", rate=2500, speed_normal=0.5, spread=40, life=6.0, life_var=0.4, size=0.05,
             size_var=0.6, frame_start=-100, frame_end=400, color_mode="CONSTANT", color=(0.3, 0.24, 0.17), drag=1.0)
        axis = _empty("Funnel", coll, kind="PLAIN_AXES")
        _force(s, "VORTEX", object=axis, strength=8.0, pull=2.5, lift=16.0, radius=6.0, falloff=0.7, coupling=2.0)
        _force(s, "SPEED_LIMIT", max_speed=16.0)
        _force(s, "CURL", strength=1.5, frequency=0.5, evolution=0.8, coupling=1.0)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.2)
        s.ground_bounce, s.ground_friction = 0.1, 0.6
        s.shape, s.look, s.spin = "CARD", "DUST", 10.0
        _stage(scene, coll, (0, 0, 3.0), (9, -11, 4), lens=35)

    elif pid == "CONFETTI":
        fe = 180
        for i, (x, ang) in enumerate(((-2.2, 25), (2.2, -25))):
            c = _empty(f"Cannon{i}", coll, loc=(x, 0, 0.3), rot=(0, math.radians(ang), 0))
            _src(s, c, emit_from="POINT", rate=0, burst_count=1500, burst_frame=5 + 6 * i, speed_normal=24.0, spread=18,
                 speed_var=0.35, life=8.0, life_var=0.2, size=0.05, size_var=0.3, color_mode="RANDOM",
                 hue_min=0.0, hue_max=1.0, saturation=0.85, drag=9.0)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=1.0)
        _force(s, "CURL", strength=1.5, frequency=1.0, evolution=0.8, coupling=1.0)
        s.ground_mode, s.ground_friction = "SLIDE", 0.85
        s.shape, s.look, s.spin = "CARD", "CONFETTI", 9.0
        _stage(scene, coll, (0, 0, 2.0), (0.5, -9, 2.5), lens=35)

    elif pid == "GALAXY":
        fe = 200
        s.use_ground = False
        arms = _spiral_arms("Arms", coll)
        arms.hide_render = True
        _src(s, arms, emit_from="FACES", rate=0, burst_count=40000, burst_frame=1, speed_normal=0.0, spread=0,
             life=1000, life_var=0.0, size=0.02, size_var=0.6, color_mode="RANDOM", hue_min=0.55, hue_max=0.95,
             saturation=0.45)
        core = _empty("Core", coll, kind="PLAIN_AXES")
        _force(s, "VORTEX", object=core, strength=2.2, pull=0.0, lift=0.0, radius=0.0, coupling=0.6)
        _force(s, "CURL", strength=0.15, frequency=1.2, evolution=0.2, coupling=0.0)
        s.look, s.glow = "GLOW", 8.0
        _stage(scene, coll, (0, 0, 0), (0, -9, 6), lens=35, dark=True, ground=False)

    elif pid == "SPARKLER":
        fe = 150
        s.ground_mode = "KILL"
        hand = _empty("Hand", coll, loc=(0, 0, 1.0), kind="PLAIN_AXES", size=0.1)
        _keys(hand, "location", [(f, (0.35 * math.sin(2 * math.pi * f / 60), 0.0, 1.0 + 0.18 * math.sin(4 * math.pi * f / 60)))
                                 for f in range(1, fe + 11, 5)], interp="BEZIER")
        stick = _parent(_cyl("Sparkler", 0.004, 0.004, 0.55, coll, segments=8, rot=(0, math.radians(-25), 0)), hand)
        stick.data.materials.append(_mat("AP_Wire", (0.12, 0.12, 0.12), 0.5, 1.0))
        tip = _parent(_empty("Tip", coll, loc=(0, 0, 0.5), kind="PLAIN_AXES", size=0.03), stick)
        _src(s, tip, emit_from="POINT", rate=1800, speed_normal=2.2, spread=180, speed_var=0.5, life=0.13,
             life_var=0.5, size=0.003, size_var=0.3, color_mode="CONSTANT", color=(1, 0.75, 0.4), inherit=0.3)
        _set(s.death, enabled=True, count=3, probability=0.7, speed=1.8, spread=1.0, inherit=0.6, life=0.09,
             life_var=0.5, size_scale=0.75, max_gen=3)
        _force(s, "GRAVITY", strength=0.3)
        _force(s, "DRAG", strength=2.0)
        s.substeps = 3
        s.shape, s.look, s.glow, s.streak_length = "STREAK", "SPARK", 12.0, 0.02
        _stage(scene, coll, (0, 0, 1.25), (0.3, -2.6, 1.45), lens=40, dark=True)

    elif pid == "CROSSETTE":
        fe = 160
        s.use_ground = False
        for i, (x, fr) in enumerate(((-6, 1), (2, 16), (-2, 31), (6, 46))):
            la = _empty(f"Launcher{i}", coll, loc=(x, 0, 0), rot=(0, math.radians(-2 * x), 0))
            _src(s, la, emit_from="POINT", rate=0, burst_count=1, burst_frame=fr, speed_normal=26, spread=3,
                 speed_var=0.05, life=1.2, life_var=0.1, size=0.07, size_var=0.0, color_mode="RANDOM",
                 hue_min=0.0, hue_max=1.0, saturation=0.75, drag=0.3)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.9, generations="CHILDREN")
        _set(s.death, enabled=True, count=36, speed=7.0, spread=2.0, inherit=0.3, life=0.9, life_var=0.35,
             size_scale=0.55, color_mode="INHERIT", max_gen=2, drag=1.2)
        s.shape, s.look, s.glow, s.streak_length = "STREAK", "GLOW", 60.0, 0.04
        _stage(scene, coll, (0, 0, 21), (0, -42, 10), lens=35, dark=True, ground=False)

    elif pid == "COMET":
        fe = 200
        s.use_ground = False
        s.preroll = 30
        nucleus = _sphere("Nucleus", 0.12, coll, subdiv=2)
        nucleus.data.materials.append(_emissive("AP_Coma", (1.0, 0.95, 0.85), 30.0))
        _keys(nucleus, "location", [(-30, (-16, 0, 0.5)), (100, (0, 0, 2.5)), (230, (16, 0, 0.5))], interp="BEZIER")
        _src(s, nucleus, name="Dust Tail", emit_from="FACES", rate=5000, speed_normal=0.3, spread=90, inherit=1.0,
             life=3.5, life_var=0.4, size=0.02, size_var=0.6, color_mode="CONSTANT", color=(1, 0.82, 0.55),
             drag=0.25, frame_start=-100, frame_end=400)
        _src(s, nucleus, name="Ion Tail", emit_from="FACES", rate=4000, speed_normal=0.2, spread=90, inherit=1.0,
             life=2.0, life_var=0.3, size=0.012, size_var=0.5, color_mode="CONSTANT", color=(0.35, 0.6, 1.0),
             drag=3.0, frame_start=-100, frame_end=400)
        _force(s, "WIND", vector=(0.1, 0.2, 1.0), strength=6.0, coupling=0.5, gust=0.8, frequency=0.4, evolution=0.4)
        _force(s, "CURL", strength=0.25, frequency=0.8, evolution=0.3, coupling=0.0)
        s.look, s.glow = "GLOW", 6.0
        _stage(scene, coll, (0, 0, 3.5), (0, -24, 3.5), lens=35, dark=True, ground=False)

    elif pid == "BLACK_HOLE":
        fe = 200
        s.use_ground = False
        s.preroll = 80
        core = _empty("Singularity", coll, rot=(math.radians(12), 0, 0), kind="PLAIN_AXES")
        disk = _parent(_ring("AccretionDisk", 2.4, 4.6, coll), core)
        disk.hide_render = True
        disk.display_type = "WIRE"
        _src(s, disk, emit_from="FACES", rate=7000, speed_normal=0.0, spread=0, life=12, life_var=0.2, size=0.015,
             size_var=0.6, color_mode="RANDOM", hue_min=0.02, hue_max=0.12, saturation=0.8, drag=1.0,
             frame_start=-200, frame_end=400)
        for nm, rx in (("JetNorth", 0.0), ("JetSouth", math.pi)):
            j = _parent(_empty(nm, coll, loc=(0, 0, 0.45 * math.cos(rx)), rot=(rx, 0, 0), kind="SINGLE_ARROW"), core)
            _src(s, j, emit_from="POINT", rate=1500, speed_normal=7.0, spread=3, speed_var=0.2, life=1.6, life_var=0.3,
                 size=0.01, size_var=0.4, color_mode="CONSTANT", color=(0.45, 0.65, 1.0), drag=0.0,
                 frame_start=-200, frame_end=400)
        hole = _parent(_sphere("EventHorizon", 0.35, coll, subdiv=3), core)
        hole.data.materials.append(_mat("AP_Void", (0, 0, 0), 1.0))
        _coll(s, hole, mode="KILL")
        _force(s, "VORTEX", object=core, strength=3.0, pull=1.2, radius=6.0, falloff=0.3, coupling=1.0)
        _force(s, "CURL", strength=0.2, frequency=1.5, evolution=0.3, coupling=0.0)
        s.look, s.glow = "GLOW", 10.0
        _stage(scene, coll, (0, 0, 0), (0, -9, 3.2), lens=35, dark=True, ground=False)

    elif pid == "METEOR_STORM":
        fe = 150
        sky = _plane("MeteorSky", 30, 12, coll, loc=(-14, 0, 30))
        sky.hide_render = True
        _src(s, sky, emit_from="FACES", rate=18, speed_normal=0.0, spread=0, velocity=(14, 0, -26), life=4.0,
             life_var=0.1, size=0.1, size_var=0.4, color_mode="CONSTANT", color=(1, 0.55, 0.25), drag=0.0)
        s.ground_bounce, s.ground_friction = 0.2, 0.8
        _set(s.ground_replicate, enabled=True, count=40, speed=7.0, spread=0.7, inherit=0.15, life=1.6, life_var=0.5,
             size_scale=0.25, max_gen=1, drag=1.0)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.6, generations="CHILDREN")
        s.shape, s.look, s.glow, s.streak_length = "STREAK", "SPARK", 25.0, 0.03
        _stage(scene, coll, (1, 0, 1.0), (6, -18, 4), lens=35, dark=True, ground_size=60)

    elif pid == "LEAF_DEVIL":
        fe = 240
        field = _plane("LeafField", 12, 9, coll, loc=(0, 0, 0.02))
        field.hide_render = True
        _src(s, field, emit_from="FACES", rate=0, burst_count=20000, burst_frame=1, speed_normal=0.0, spread=0,
             life=1000, life_var=0.0, size=0.06, size_var=0.35, color_mode="RANDOM", hue_min=0.0, hue_max=0.12,
             saturation=0.85, value=0.55, drag=6.0)
        devil = _empty("Whirlwind", coll, kind="PLAIN_AXES", size=1.0)
        _keys(devil, "location", [(1, (-6, -1.5, 0)), (120, (0, 1.2, 0)), (240, (6, -1, 0))], interp="BEZIER")
        _force(s, "VORTEX", object=devil, strength=7.0, pull=4.0, lift=28.0, radius=2.6, falloff=1.0, coupling=3.0)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.4)
        _force(s, "CURL", strength=0.6, frequency=0.6, evolution=0.5, coupling=0.15)
        s.ground_mode, s.ground_friction = "SLIDE", 0.9
        s.shape, s.look, s.spin = "CARD", "DUST", 4.0
        _stage(scene, coll, (0, 0, 1.2), (0, -13, 3.5), lens=35)

    elif pid == "SPRINKLER":
        fe = 150
        s.preroll = 24
        base = _cyl("SprinklerBase", 0.12, 0.08, 0.2, coll)
        base.data.materials.append(_mat("AP_Brass", (0.8, 0.6, 0.3), 0.3, 1.0))
        hub = _empty("SprinklerHead", coll, loc=(0, 0, 0.25), kind="PLAIN_AXES", size=0.2)
        _keys(hub, "rotation_euler", [(1, (0, 0, 0)), (73, (0, 0, 2 * math.pi))], interp="LINEAR", cyclic=True)
        for i in range(3):
            a = 2 * math.pi * i / 3
            noz = _parent(_empty(f"Nozzle{i}", coll, loc=(0.12 * math.cos(a), 0.12 * math.sin(a), 0),
                                 rot=(math.radians(60), 0, a), kind="SINGLE_ARROW", size=0.15), hub)
            _src(s, noz, emit_from="POINT", rate=1200, speed_normal=6.5, spread=2.5, speed_var=0.08, life=3.0,
                 size=0.006, size_var=0.4, color_mode="CONSTANT", color=(1, 1, 1), drag=0.6, inherit=1.0,
                 frame_start=-100, frame_end=400)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.15)
        _force(s, "CURL", strength=0.3, frequency=1.5, evolution=0.6, coupling=0.0)
        s.ground_mode = "KILL"
        _set(s.ground_replicate, enabled=True, count=2, probability=0.5, speed=1.0, spread=0.5, inherit=0.0,
             life=0.3, size_scale=0.6)
        s.shape, s.look, s.streak_length = "STREAK", "WATER", 0.02
        lawn = _disk("Lawn", 7.0, coll, loc=(0, 0, 0.001))
        lawn.data.materials.append(_mat("AP_Lawn", (0.04, 0.12, 0.03), 0.9))
        _stage(scene, coll, (0, 0, 0.6), (5, -7, 2.5), lens=35)

    elif pid == "FIZZ":
        fe = 180
        s.preroll = 48
        glass = _cyl("Glass", 0.35, 0.38, 1.0, coll, open_top=True, segments=48)
        glass.data.materials.append(_glass("AP_Glass"))
        bed = _disk("BubbleBed", 0.3, coll, loc=(0, 0, 0.02))
        bed.hide_render = True
        _src(s, bed, emit_from="FACES", rate=900, speed_normal=0.05, spread=20, life=6.0, life_var=0.2, size=0.006,
             size_var=0.6, color_mode="CONSTANT", color=(1, 1, 1), drag=1.0, frame_start=-100, frame_end=400)
        _force(s, "GRAVITY", vector=(0, 0, 2.5), generations="PARENTS")
        _force(s, "GRAVITY", generations="CHILDREN")
        _force(s, "DRAG", strength=2.5, generations="PARENTS")
        _force(s, "CURL", strength=0.15, frequency=4.0, evolution=1.0, coupling=0.0, generations="PARENTS")
        surface = _plane("LiquidSurface", 0.9, 0.9, coll, loc=(0, 0, 0.92))
        surface.hide_render = True
        surface.display_type = "WIRE"
        _coll(s, surface, mode="KILL", rep=dict(count=2, probability=0.5, speed=0.9, spread=0.35, inherit=0.0,
                                                life=0.6, size_scale=0.4, max_gen=1, drag=0.5))
        _coll(s, glass, mode="BOUNCE", bounce=0.2, friction=0.1)
        s.look = "WATER"
        _stage(scene, coll, (0, 0, 0.55), (0, -2.6, 0.95), lens=45)

    elif pid == "MAGNET":
        fe = 180
        mk = _monkey("Magnet", 1.0, coll, loc=(0, 0, 1.0), rot=(math.radians(-10), 0, 0))
        mk.data.materials.append(_mat("AP_Iron", (0.55, 0.55, 0.58), 0.25, 1.0))
        cloud = _sphere("FilingCloud", 2.2, coll, subdiv=2, loc=(0, 0, 1.0))
        cloud.hide_render = True
        cloud.display_type = "WIRE"
        _src(s, cloud, emit_from="VOLUME", rate=0, burst_count=9000, burst_frame=1, speed_normal=0.1, spread=180,
             life=1000, life_var=0.0, size=0.025, size_var=0.4, color_mode="CONSTANT", color=(0.22, 0.22, 0.24))
        _force(s, "ATTRACT", object=mk, strength=5.0, radius=0.0)
        _force(s, "VORTEX", object=mk, strength=1.5, radius=3.0, falloff=1.0, coupling=1.0)
        _force(s, "CURL", strength=0.6, frequency=1.2, evolution=0.4, coupling=0.0)
        _force(s, "DRAG", strength=1.5)
        _coll(s, mk, mode="STICK")
        s.use_ground = False
        s.shape, s.look, s.spin = "CARD", "CONFETTI", 0.0
        _stage(scene, coll, (0, 0, 1.0), (0, -4.6, 1.6), lens=40)

    elif pid == "DEBRIS":
        fe = 150
        charge = _sphere("Charge", 0.3, coll, subdiv=2, loc=(0, 0, 0.5))
        charge.hide_render = True
        charge.display_type = "WIRE"
        _src(s, charge, emit_from="VOLUME", rate=0, burst_count=500, burst_frame=10, speed_normal=11.0, spread=30,
             speed_var=0.5, life=6.0, life_var=0.1, size=0.25, size_var=0.6, color_mode="CONSTANT",
             color=(0.35, 0.3, 0.26), drag=0.4)
        _force(s, "GRAVITY")
        _force(s, "DRAG", strength=0.1)
        rep = dict(count=3, probability=0.7, speed=2.0, spread=0.8, inherit=0.4, life=4.0, life_var=0.2,
                   size_scale=0.45, max_gen=2, drag=0.6)
        s.ground_bounce, s.ground_friction = 0.35, 0.5
        _set(s.ground_replicate, enabled=True, **rep)
        wall = _box("Wall", (0.4, 6, 3), coll, loc=(5, 0, 1.5))
        wall.data.materials.append(_mat("AP_Concrete", (0.45, 0.44, 0.42), 0.9))
        _coll(s, wall, mode="BOUNCE", bounce=0.35, friction=0.4, rep=rep)
        chunk = _rock("Chunk", coll, loc=(0, 0, -50))
        chunk.hide_render = True
        chunk.hide_set(True)
        s.shape, s.instance_object, s.align_velocity, s.look, s.spin = "INSTANCE", chunk, False, "SOLID", 6.0
        _stage(scene, coll, (1, 0, 0.8), (3, -11, 3), lens=35)

    s.frame_end = fe
    scene.frame_start, scene.frame_end = 1, fe
    scene.frame_set(1)
