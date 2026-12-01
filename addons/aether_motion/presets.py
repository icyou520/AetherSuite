"""One-click Motion setups (SI units: m, s, Hz, m/s, m/s²)."""

import math

import bmesh
import bpy

from . import scene as S

PRESETS = {
    "WAVE_GRID": ("Wave Grid", "24 × 24 rounded cubes driven by a radial 0.4 Hz wave"),
    "FALLOFF_REVEAL": ("Falloff Reveal", "A growing sphere falloff tumbles clones into place"),
    "NOISE_FIELD": ("Noise Field", "12³ spheres breathing in a drifting 3D noise field"),
    "RADIAL_BLOOM": ("Radial Bloom", "60 petals stepped into a spiral, swaying in noise"),
    "PARTICLE_FOUNTAIN": ("Particle Fountain", "350 clones/s at 5.5 m/s under real gravity, bouncing"),
    "SURFACE_AIM": ("Surface Aim", "Spikes scattered on a sphere turn to watch an orbiting target"),
    "MAGNET_RIPPLE": ("Magnet Ripple", "A moving magnet lifts tiles; Delay gives springy follow-through"),
    "SPLINE_HELIX": ("Spline Helix", "150 clones stepped along a 3-turn helix with a travelling twist"),
    "TOWER_ASSEMBLY": ("Tower Assembly", "576 bricks fly in and lock into a 1.7 m tower behind a rising wipe"),
    "EMBER_STORM": ("Ember Storm", "600 embers/s rise on 1.2 m/s² buoyancy, swirl, cool and shrink"),
    "DNA_HELIX": ("DNA Helix", "Two 4-turn strands plus 40 base-pair rungs, rotating, with a travelling pulse"),
    "EQUALIZER_CITY": ("Equalizer City", "28 × 28 skyline pumped by noise and a radial beat; a crater roams"),
    "SHOCKWAVE": ("Shockwave", "1296 tiles lifted by an expanding 1.3 m/s ring, springing back with lag"),
    "SPIRAL_GALAXY": ("Spiral Galaxy", "~4000 stars in two log-spiral arms with a warm core, rotating"),
    "DOMINO_RUN": ("Domino Run", "5 lanes × 30 dominoes toppled by a diagonal wipe, hinged at the base"),
    "KINETIC_RAIN": ("Kinetic Rain", "400 hanging spheres + cables driven by two interfering waves, with lag"),
    "TORNADO": ("Tornado", "2200 tumbling debris on a 3 m funnel spinning at 1.5 rev/s, plus ground dust"),
    "FIREWORKS": ("Fireworks", "4 shells: rising spark trails, keyed bursts at 3–4 m/s, drag, droop and burn-out"),
    "MURMURATION": ("Murmuration", "3000 birds flowing in noise and waves, chasing a leader, scattering from a hawk"),
    "CLOCKWORK_MANDALA": ("Clockwork Mandala", "6 counter-rotating rings (252 clones) with a glowing pulse every 1.25 s"),
    "AUDIO_SPECTROGRAM": ("Audio · Spectrogram Waterfall",
                          "32-band spectrum across X; 40 rows of history scroll back one frame per row"),
    "AUDIO_RADIAL_EQ": ("Audio · Radial Equalizer",
                        "Mirrored 96-bar spectrum ring, bass ring, beat core and spark bursts on every beat"),
    "AUDIO_BASS_RIPPLE": ("Audio · Subwoofer Field",
                          "Bass pushes ripples out at 2 m/s; hi-hats jitter tiles; beats flash outward"),
    "AUDIO_BEAT_STORM": ("Audio · Beat Storm",
                         "Spectrum spike ball; particle rate follows loudness, launch speed follows bass"),
    "AUDIO_TUNNEL": ("Audio · Spectrum Tunnel",
                     "Fly-through tunnel: mirrored spectrum around the walls, history streaming away at 4 m/s"),
    "TEXT_TYPEWRITER": ("Text · Typewriter", "Letters pop on one per 0.12 s with a key-strike bounce and a hot flash"),
    "TEXT_CASCADE": ("Text · Cascade Rise", "Letters rise, unfold and overshoot into place, cooling from blue"),
    "TEXT_WAVE": ("Text · Sine Wave", "A 0.7 Hz wave rolls through the letters, lifting, tilting and tinting them"),
    "TEXT_DECODE": ("Text · Decode", "Scrambled, flickering green glyphs resolve behind a left-to-right wipe"),
    "TEXT_EXPLODE": ("Text · Explode", "Letters snap in from the centre, hold, then blast apart and burn out"),
    "TEXT_DROP": ("Text · Drop & Bounce", "Letters fall 1.4 m one after another and bounce to rest"),
    "TEXT_FLIP": ("Text · Flip Reveal", "Letters somersault in, then spin 360° on the vertical to a gold face"),
    "TEXT_GLITCH": ("Text · RGB Glitch", "Digital glitch bursts: sliced jitter plus red/cyan channel splits"),
    "TEXT_TRACKING": ("Text · Tracking In", "Cinematic title: wide letter-spacing eases tight while letters fade up"),
    "TEXT_NEON": ("Text · Neon Sign", "Tubes ignite one by one in random order, flicker, then burn steady"),
    "LASER_SHOW": ("Laser · Show", "Three RGB beam fans that open, scissor and sweep across the stage"),
    "LASER_SCAN": ("Laser · City Scan", "A laser sheet sweeps a dark city; scanned towers light up and lift"),
    "FRACTURE_BURST": ("Fracture · Core Burst", "A sphere shatters into 70 Voronoi pieces with hot cores, then reassembles"),
    "FRACTURE_WALL": ("Fracture · Wall Dissolve", "A wall breaks into 90 pieces that blow away behind a glowing wipe"),
    "COLOR_GRADIENT": ("Color Map · Gradient Flow", "A 3-colour radial gradient flows across 900 spheres; size follows colour"),
    "COLOR_SURFACE": ("Color Map · Painted Surface", "Clones scattered on a painted mesh take its colour attribute"),
    "IMAGE_MOSAIC": ("Image · Pixel Mosaic", "An image becomes a 64 × 40 block height-field, colour from pixels"),
    "IMAGE_PINART": ("Image · Pin Art Wall", "An image pushes 2000 pins out of a wall; a hand presses through them"),
}
AUDIO_PRESETS = {k for k in PRESETS if k.startswith("AUDIO_")}
TEXT_PRESETS = {k for k in PRESETS if k.startswith("TEXT_")}
IMAGE_PRESETS = {"IMAGE_MOSAIC", "IMAGE_PINART"}


def enum_items():
    return [(k, v[0], v[1]) for k, v in PRESETS.items()]


def _keys(ob, path, frames_values, linear=True):
    for fr, val in frames_values:
        setattr(ob, path, val)
        ob.keyframe_insert(path, frame=fr)
    ad = ob.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            for fc in bag.fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = "LINEAR" if linear else "BEZIER"


def _collection(scene, name):
    old = bpy.data.collections.get(name)
    if old is not None:
        for o in list(old.all_objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old)
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


def _mesh_obj(coll, name, build, loc=(0, 0, 0)):
    bm = bmesh.new()
    build(bm)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    coll.objects.link(ob)
    return ob


def _helix_curve(coll, name, radius, turns, height, phase=0.0, z0=0.0, n=240):
    cd = bpy.data.curves.new(name, "CURVE")
    cd.dimensions = "3D"
    sp = cd.splines.new("POLY")
    sp.points.add(n - 1)
    for i in range(n):
        u = i / (n - 1)
        a = phase + u * turns * math.tau
        r = radius(u) if callable(radius) else radius
        sp.points[i].co = (r * math.cos(a), r * math.sin(a), z0 + height * u, 1.0)
    ob = bpy.data.objects.new(name, cd)
    coll.objects.link(ob)
    return ob


def _empty(coll, name, kind="PLAIN_AXES", size=0.2, loc=(0, 0, 0)):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = kind
    e.empty_display_size = size
    e.location = loc
    coll.objects.link(e)
    return e


def _galaxy_points(n=4000, arms=2, r_max=1.6, seed=7):
    import random
    rnd = random.Random(seed)
    pts = []
    for i in range(n):
        if i < n * 0.18:
            r = abs(rnd.gauss(0.0, 0.22))
            a = rnd.uniform(0, math.tau)
            z = rnd.gauss(0.0, 0.06)
        else:
            u = rnd.random() ** 0.7
            r = 0.12 + u * (r_max - 0.12)
            arm = rnd.randrange(arms)
            a = arm * math.tau / arms + math.log(r / 0.12) / math.tan(math.radians(17))
            a += rnd.gauss(0.0, 0.32 * (1.0 - 0.5 * u))
            z = rnd.gauss(0.0, 0.03 * (1.0 - u) + 0.01)
        pts.append((r * math.cos(a), r * math.sin(a), z))
    return pts


def _flock_points(n=3000, size=(2.2, 1.1, 0.5), seed=11):
    import random
    rnd = random.Random(seed)
    pts = []
    while len(pts) < n:
        p = [rnd.uniform(-1, 1) for _ in range(3)]
        if p[0] ** 2 + p[1] ** 2 + p[2] ** 2 <= 1.0:
            pts.append(tuple(c * s for c, s in zip(p, size)))
    return pts


def _icosphere(coll, name, radius, loc, subdiv=2):
    ob = _mesh_obj(coll, name, lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius), loc)
    ob.hide_render = True
    return ob


def _tunnel_mesh(coll, name, radius, length, rings, segs, loc):
    verts, faces = [], []
    for j in range(rings):
        y = length * j / (rings - 1)
        for i in range(segs):
            a = math.tau * i / segs
            verts.append((radius * math.cos(a), y, radius * math.sin(a)))
    for j in range(rings - 1):
        for i in range(segs):
            a, b = j * segs + i, j * segs + (i + 1) % segs
            faces.append((a, b, b + segs, a + segs))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    ob.hide_render = True
    coll.objects.link(ob)
    return ob


def _build_audio(context, pid, scene, shapes, coll, host):
    from . import audio
    A = audio.prepare(scene, context.scene.aether_motion.audio_path)
    frames = list(range(A.start, A.start + A.frames))
    end = A.start + A.frames

    if pid == "AUDIO_SPECTROGRAM":
        nx, ny, sp = 32, 40, 0.1
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": nx, "Count Y": ny, "Spacing": (sp, sp, sp),
                     "Clone Size": 0.85, "Color": (0.02, 0.05, 0.22, 1.0), "Pick Random Shape": False, "Glow": 0.25})
        hist = {"Spread": 1, "Spread Size": nx * sp, "Lag": 1.0 / (A.fps * sp), "Lag Axis": (0, 1, 0),
                "Lag Offset": ny * sp / 2}
        S.add_effector(host, "AUDIO", **A.inputs("SPECTRUM", **hist, **{
            "Scale": (0, 0, 7.0), "Position": (0, 0, 0.3), "Color": (1.0, 0.3, 0.04, 1.0), "Color Mix": 1.0}))
        S.add_effector(host, "AUDIO", **A.inputs("SPECTRUM", **hist, **{
            "Threshold": 0.8, "Gain": 1.6, "Color": (1.0, 0.85, 0.4, 1.0), "Color Mix": 1.0}))
        S.add_effector(host, "AUDIO", **A.inputs("BEAT", **hist, **{
            "Uniform Scale": 0.12, "Color": (0.55, 0.2, 1.0, 1.0), "Color Mix": 0.3}))

    elif pid == "AUDIO_RADIAL_EQ":
        _keys(host, "rotation_euler", [(A.start, (0, 0, 0)), (end, (0, 0, A.frames / A.fps * 0.15))])
        S.add_cloner(host, "RADIAL", shapes["Cubes"], **{"Count": 96, "Radius": 0.95, "Pick Random Shape": False,
                     "Color": (0.05, 0.15, 0.55, 1.0), "Glow": 0.8})
        S.add_effector(host, "PLAIN", **{"Scale": (-0.4, -0.6, -0.6)})
        S.add_effector(host, "AUDIO", **A.inputs("SPECTRUM", **{"Mirror": True, "Scale": (9.0, 0, 0),
                       "Color": (0.1, 0.95, 1.0, 1.0), "Color Mix": 1.0}))
        S.add_effector(host, "AUDIO", **A.inputs("SPECTRUM", **{"Mirror": True, "Threshold": 0.7, "Gain": 2.0,
                       "Color": (1.0, 0.3, 0.7, 1.0), "Color Mix": 1.0}))
        inner = S.new_host(scene, f"{host.name}_Bass", coll)
        _keys(inner, "rotation_euler", [(A.start, (0, 0, 0)), (end, (0, 0, -A.frames / A.fps * 0.3))])
        S.add_cloner(inner, "RADIAL", shapes["Spheres"], **{"Count": 32, "Radius": 0.5, "Clone Size": 0.9,
                     "Color": (1.0, 0.35, 0.1, 1.0), "Glow": 1.0})
        S.add_effector(inner, "AUDIO", **A.inputs("BASS", **{"Uniform Scale": 1.2, "Threshold": 0.3}))
        S.add_effector(inner, "AUDIO", **A.inputs("MID", **{"Position": (0.05, 0.05, 0.05), "Jitter": 1.0}))
        core = S.new_host(scene, f"{host.name}_Core", coll)
        core.location = (0, 0, 0.12)
        S.add_cloner(core, "GRID", shapes["Spheres"], **{"Count X": 1, "Count Y": 1, "Clone Size": 3.2,
                     "Color": (1.0, 0.75, 0.4, 1.0), "Glow": 0.8})
        S.add_effector(core, "AUDIO", **A.inputs("BEAT", **{"Uniform Scale": 0.7, "Color": (1, 1, 1, 1),
                       "Color Mix": 0.8}))
        seed = _icosphere(coll, "MG_EQSparkSeed", 0.18, (0, 0, 0.12))
        sparks = S.new_host(scene, f"{host.name}_Sparks", coll)
        sm = S.add_cloner(sparks, "PARTICLES", shapes["Spheres"], **{
            "Emitter": seed, "Rate": 0.0, "Lifetime": 1.1, "Speed": 3.2, "Speed Random": 0.3, "Normal Factor": 1.0,
            "Spread": 0.1, "Gravity": (0, 0, -2.0), "Drag": 1.6, "Floor": True, "Bounce": 0.3, "Clone Size": 0.1,
            "Color": (1.0, 0.85, 0.5, 1.0), "Glow": 3.0})
        bursts = [(A.start, 0.0)] + [kv for b in A.beats for kv in ((b, 25000.0), (b + 1, 0.0))]
        S.key_input(sparks, sm, "Rate", bursts)
        S.add_effector(sparks, "AGE", **{"Uniform Scale": -1.0, "Color": (0.6, 0.05, 0.2, 1.0), "Color Mix": 1.0,
                       "Age Start": 0.3, "Age End": 1.0})

    elif pid == "AUDIO_BASS_RIPPLE":
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 40, "Count Y": 40, "Spacing": (0.08, 0.08, 0.08),
                     "Clone Size": 0.8, "Pick Random Shape": False, "Color": (0.1, 0.1, 0.12, 1.0), "Glow": 0.3})
        S.add_effector(host, "PLAIN", **{"Scale": (0, 0, -0.6)})
        ripple = {"Lag": 0.5, "Lag Radial": True}
        S.add_effector(host, "AUDIO", **A.inputs("BASS", **ripple, **{"Position": (0, 0, 0.32), "Gain": 1.2,
                       "Threshold": 0.25, "Color": (1.0, 0.4, 0.05, 1.0), "Color Mix": 1.0}))
        S.add_effector(host, "AUDIO", **A.inputs("HIGH", **ripple, **{"Rotation": (0.5, 0.5, 0.5), "Jitter": 1.0,
                       "Threshold": 0.4, "Color": (0.2, 0.8, 1.0, 1.0), "Color Mix": 0.5}))
        S.add_effector(host, "AUDIO", **A.inputs("BEAT", **ripple, **{"Uniform Scale": 0.35,
                       "Color": (1.0, 0.95, 0.85, 1.0), "Color Mix": 0.3}))
        S.add_effector(host, "DELAY", **{"Lag": 0.06})

    elif pid == "AUDIO_BEAT_STORM":
        ball = _icosphere(coll, "MG_StormCore", 0.35, (0, 0, 1.3), 3)
        ball.hide_render = False
        for p in ball.data.polygons:
            p.use_smooth = True
        ball.data.materials.append(S._material())
        spikes = S.new_host(scene, f"{host.name}_Spikes", coll)
        S.add_cloner(spikes, "OBJECT", shapes["Spikes"], **{"Target": ball, "Density": 700.0, "Clone Size": 0.7,
                     "Color": (0.12, 0.05, 0.3, 1.0), "Glow": 0.6})
        S.add_effector(spikes, "AUDIO", **A.inputs("SPECTRUM", **{"Scale": (-0.2, -0.2, 4.5),
                       "Color": (1.0, 0.2, 0.6, 1.0), "Color Mix": 1.0}))
        S.add_effector(spikes, "AUDIO", **A.inputs("BEAT", **{"Uniform Scale": 0.35, "Color": (1, 0.9, 0.7, 1),
                       "Color Mix": 0.5}))
        pm = S.add_cloner(host, "PARTICLES", shapes["Mixed"], **{
            "Emitter": ball, "Rate": 0.0, "Lifetime": 2.2, "Speed": 1.0, "Speed Random": 0.3, "Normal Factor": 1.0,
            "Spread": 0.3, "Gravity": (0, 0, -0.6), "Drag": 0.9, "Floor": True, "Bounce": 0.3, "Spin": 5.0,
            "Clone Size": 0.35, "Random Hue": 0.6, "Glow": 1.2})
        S.key_input_curve(host, pm, "Rate", frames, 30.0 + 2600.0 * A.level ** 2)
        S.key_input_curve(host, pm, "Speed", frames, 0.6 + 4.5 * A.bass)
        S.add_effector(host, "AGE", **{"Uniform Scale": -1.0, "Age Start": 0.5, "Age End": 1.0})
        S.add_effector(host, "AUDIO", **A.inputs("HIGH", **{"Color": (0.3, 0.9, 1.0, 1.0), "Color Mix": 0.45}))
        S.add_effector(host, "NOISE", **{"Position": (0.3, 0.3, 0.3), "Noise Size": 0.7, "Speed": 1.0})

    elif pid == "AUDIO_TUNNEL":
        tube = _tunnel_mesh(coll, "MG_TunnelWall", 1.0, 8.0, 50, 40, (0, -1.0, 1.2))
        S.add_cloner(host, "OBJECT", shapes["Cubes"], **{"Target": tube, "Use Vertices": True, "Clone Size": 0.75,
                     "Pick Random Shape": False, "Color": (0.06, 0.02, 0.18, 1.0), "Glow": 0.35})
        S.add_effector(host, "PLAIN", **{"Scale": (0.3, 0.3, -0.5)})
        flow = {"Spread": 1, "Spread Size": 2.0, "Mirror": True, "Lag": 0.25, "Lag Axis": (0, 1, 0),
                "Lag Offset": 1.0}
        S.add_effector(host, "AUDIO", **A.inputs("SPECTRUM", **flow, **{"Scale": (0, 0, 3.0),
                       "Color": (0.1, 0.8, 1.0, 1.0), "Color Mix": 1.0}))
        S.add_effector(host, "AUDIO", **A.inputs("SPECTRUM", **flow, **{"Threshold": 0.8, "Gain": 2.0,
                       "Color": (1.0, 0.25, 0.65, 1.0), "Color Mix": 1.0}))
        S.add_effector(host, "AUDIO", **A.inputs("BEAT", **flow, **{"Uniform Scale": 0.4,
                       "Color": (1.0, 0.95, 0.9, 1.0), "Color Mix": 0.35}))
        S.add_effector(host, "WAVE", **{"Rotation": (0.0, 0.0, 0.7), "Direction": (0, 1, 0), "Wavelength": 3.0,
                       "Frequency": 0.25})


# --------------------------------------------------------------------------- text

def _text(scene, host, **values):
    """Standing title (text in host XY, host rotated to face -Y); host-local +Y is world up."""
    s = scene.aether_motion
    host.rotation_euler = (math.pi / 2, 0.0, 0.0)
    host.location = (0.0, 0.0, 0.55)
    vals = {"Text": s.text or "AETHER", "Font": s.font or S.default_font(), "Text Size": 0.42, "Depth": 0.07,
            "Color": (0.92, 0.92, 0.9, 1.0)}
    vals.update(values)
    return S.add_cloner(host, "TEXT", None, **vals)


def _wipe(host, mod, coll, name, x0, x1, f0, f1, inside_right=True, width=0.15):
    """Linear wipe gizmo parented to the host, travelling along host X."""
    e = S.add_falloff(host, mod, 2, width, (x0, 0, 0), coll, name)
    e.parent = host
    e.location = (x0, 0.0, 0.0)
    e.rotation_euler = (0.0, -math.pi / 2 if inside_right else math.pi / 2, 0.0)
    _keys(e, "location", [(f0, (x0, 0, 0)), (f1, (x1, 0, 0))])
    return e


def _seed_flicker(host, mod, f0=1, f1=121, step=2, base=0):
    S.key_input(host, mod, "Seed", [(f, base + f) for f in range(f0, f1, step)])


def _backdrop(coll, name, color, size=(4.0, 2.4), y=0.15):
    ob = _mesh_obj(coll, name, lambda bm: bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5),
                   (0.0, y, size[1] / 2))
    ob.rotation_euler = (math.pi / 2, 0.0, 0.0)
    ob.scale = (size[0], size[1], 1.0)
    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    b = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = 0.6
    ob.data.materials.append(mat)
    return ob


def _build_text(context, pid, scene, shapes, coll, host):
    if pid == "TEXT_TYPEWRITER":
        _text(scene, host)
        timing = {"Start": 0.3, "Stagger": 0.12}
        S.add_effector(host, "STAGGER", **timing, **{"Uniform Scale": -1.0, "Duration": 0.01, "Easing": 5})
        S.add_effector(host, "STAGGER", **timing, **{"Position": (0, 0.07, 0), "Uniform Scale": 0.25,
                       "Duration": 0.3, "Easing": 1})
        S.add_effector(host, "STAGGER", **timing, **{"Glow": 6.0, "Color": (1.0, 0.7, 0.3, 1.0), "Color Mix": 1.0,
                       "Duration": 0.6})

    elif pid == "TEXT_CASCADE":
        _text(scene, host)
        timing = {"Start": 0.2, "Stagger": 0.07}
        S.add_effector(host, "STAGGER", **timing, **{"Position": (0, -0.35, 0.15), "Rotation": (-1.4, 0, 0),
                       "Uniform Scale": -1.0, "Duration": 0.75, "Easing": 1})
        S.add_effector(host, "STAGGER", **timing, **{"Color": (0.15, 0.45, 1.0, 1.0), "Color Mix": 1.0,
                       "Glow": 2.0, "Duration": 1.4})

    elif pid == "TEXT_WAVE":
        _text(scene, host)
        S.add_effector(host, "STAGGER", **{"Uniform Scale": -1.0, "Start": 0.0, "Stagger": 0.04, "Duration": 0.4})
        S.add_effector(host, "WAVE", **{"Position": (0, 0.12, 0.05), "Rotation": (0.25, 0, 0.18),
                       "Uniform Scale": 0.12, "Wavelength": 1.4, "Frequency": 0.7,
                       "Color": (0.1, 0.85, 1.0, 1.0), "Color Mix": 0.7})

    elif pid == "TEXT_DECODE":
        _text(scene, host, **{"Color": (0.85, 1.0, 0.9, 1.0)})
        rnd = S.add_effector(host, "RANDOM", **{"Rotation": (math.pi, math.pi, math.pi), "Position": (0, 0.04, 0.12),
                             "Uniform Scale": 0.35, "Color": (0.1, 1.0, 0.3, 1.0), "Color Mix": 1.0, "Glow": 4.0,
                             "Softness": 0.4})
        _seed_flicker(host, rnd)
        _wipe(host, rnd, coll, "MG_DecodeWipe", -1.4, 1.4, 20, 95)

    elif pid == "TEXT_EXPLODE":
        _text(scene, host)
        S.add_effector(host, "STAGGER", **{"Uniform Scale": -1.0, "Start": 0.1, "Stagger": 0.05, "Duration": 0.5,
                       "Order": 3, "Easing": 1})
        S.add_effector(host, "STAGGER", **{"Animate Out": True, "Jitter": 1.0, "Position": (1.6, 1.6, 1.6),
                       "Rotation": (6.0, 6.0, 6.0), "Uniform Scale": -0.8, "Start": 2.6, "Stagger": 0.015,
                       "Duration": 1.4, "Order": 2, "Easing": 4, "Color": (1.0, 0.4, 0.08, 1.0),
                       "Color Mix": 1.0, "Glow": 5.0})

    elif pid == "TEXT_DROP":
        _text(scene, host)
        S.add_effector(host, "STAGGER", **{"Position": (0, 1.4, 0), "Rotation": (0, 0, 0.4), "Start": 0.1,
                       "Stagger": 0.08, "Duration": 1.0, "Easing": 2})
        S.add_effector(host, "STAGGER", **{"Color": (1.0, 0.45, 0.1, 1.0), "Color Mix": 1.0, "Start": 0.1,
                       "Stagger": 0.08, "Duration": 1.6})

    elif pid == "TEXT_FLIP":
        _text(scene, host)
        S.add_effector(host, "STAGGER", **{"Rotation": (math.tau, 0, 0), "Uniform Scale": -1.0, "Start": 0.1,
                       "Stagger": 0.06, "Duration": 0.9, "Easing": 1})
        S.add_effector(host, "STAGGER", **{"Animate Out": True, "Rotation": (0, math.tau, 0), "Start": 2.6,
                       "Stagger": 0.05, "Duration": 0.8, "Easing": 1, "Color": (1.0, 0.72, 0.2, 1.0),
                       "Color Mix": 1.0})

    elif pid == "TEXT_GLITCH":
        bursts = ((15, 26), (47, 52), (70, 86), (101, 105))

        def strength_keys(on, off):
            keys = [(1, off)]
            for a, b in bursts:
                keys += [(a, on), (b, off)]
            return keys

        glitch = {"Position": (0.14, 0.025, 0), "Scale": (0.6, -0.35, 0), "Color": (0.2, 1.0, 1.0, 1.0),
                  "Color Mix": 0.5, "Glow": 1.5}
        layers = ((host, (0.95, 0.95, 0.95, 1.0), 0.0, 0.0, 0),
                  (S.new_host(scene, f"{host.name}_Red", coll), (1.0, 0.05, 0.1, 1.0), -0.03, 0.01, 1),
                  (S.new_host(scene, f"{host.name}_Cyan", coll), (0.0, 0.9, 1.0, 1.0), 0.03, 0.02, 2))
        for h, col, dx, dy, k in layers:
            _text(scene, h, **{"Color": col, "Glow": 0.0 if k == 0 else 2.0})
            h.location = (dx, dy, 0.55)
            rnd = S.add_effector(h, "RANDOM", **glitch)
            _seed_flicker(h, rnd, step=2, base=k * 3)
            S.key_input(h, rnd, "Strength", strength_keys(1.0, 0.0))
            if k:
                hide = S.add_effector(h, "PLAIN", **{"Uniform Scale": -1.0})
                S.key_input(h, hide, "Strength", strength_keys(0.0, 1.0))

    elif pid == "TEXT_TRACKING":
        m = _text(scene, host, **{"Color": (0.95, 0.95, 1.0, 1.0)})
        S.key_input(host, m, "Character Spacing", [(1, 2.6), (75, 1.0)], "BEZIER")
        S.add_effector(host, "STAGGER", **{"Uniform Scale": -1.0, "Position": (0, 0, 0.3), "Start": 0.0,
                       "Stagger": 0.08, "Duration": 1.2, "Order": 3})
        S.add_effector(host, "COLOR", **{"Mode": 2, "Color": (1.0, 1.0, 1.0, 1.0), "Color B": (0.55, 0.75, 1.0, 1.0),
                       "Color C": (1.0, 1.0, 1.0, 1.0), "Color Mix": 1.0})
        _keys(host, "scale", [(1, (0.88, 0.88, 0.88)), (121, (1.0, 1.0, 1.0))])

    elif pid == "TEXT_NEON":
        _text(scene, host, **{"Color": (0.08, 0.03, 0.06, 1.0), "Depth": 0.03})
        _backdrop(coll, "MG_NeonWall", (0.04, 0.04, 0.05, 1.0))
        S.add_effector(host, "STAGGER", **{"Animate Out": True, "Easing": 5, "Order": 2, "Seed": 3, "Start": 0.4,
                       "Stagger": 0.18, "Duration": 0.01, "Glow": 14.0, "Color": (1.0, 0.15, 0.55, 1.0),
                       "Color Mix": 1.0})
        flick = S.add_effector(host, "RANDOM", **{"Glow": -28.0, "Color": (0.08, 0.03, 0.06, 1.0),
                               "Color Mix": 1.0, "Seed": 1})
        S.key_input(host, flick, "Seed", [(f, f * 7) for f in range(1, 121)])
        S.key_input(host, flick, "Strength", [(1, 0.0), (28, 1.0), (58, 0.0), (94, 1.0), (99, 0.0)])


# --------------------------------------------------------------------------- lasers, fracture, colour, image

def default_image():
    """Procedural retro sunset used when no image is chosen in the panel."""
    import numpy as np
    name = "MG_Image_Sunset"
    img = bpy.data.images.get(name)
    if img is not None:
        return img
    w, h = 192, 120
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / (w - 1), y / (h - 1)
    sky = np.stack([0.35 + 0.65 * (1 - v), 0.08 + 0.4 * (1 - v) ** 2, 0.45 - 0.3 * (1 - v)], -1)
    d = np.sqrt(((u - 0.5) * w / h) ** 2 + (v - 0.5) ** 2)
    sun = (d < 0.24) & ~((v < 0.5) & (np.sin(v * 120) > 0.2 + (0.5 - v) * 3))
    sun_col = np.stack([np.ones_like(v), 0.85 - 0.5 * (0.74 - v), 0.3 + 0 * v], -1)
    px = np.where(sun[..., None], sun_col, sky)
    ridge = 0.3 + 0.07 * np.sin(u * 9.0) + 0.04 * np.sin(u * 23.0 + 1.0)
    px = np.where((v < ridge)[..., None], np.array([0.08, 0.02, 0.14], np.float32), px)
    floor = v < 0.18
    grid = floor & ((np.abs(((u - 0.5) / (0.25 + v)) * 6 % 1.0 - 0.5) > 0.44) | (np.sin(1.0 / (v + 0.04) * 3) > 0.92))
    px = np.where(floor[..., None], np.array([0.05, 0.0, 0.08], np.float32), px)
    px = np.where(grid[..., None], np.array([1.0, 0.2, 0.8], np.float32), px)
    rgba = np.concatenate([np.clip(px, 0, 1), np.ones((h, w, 1), np.float32)], -1)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    img.pack()
    img.use_fake_user = True
    return img


def _fan(host, shapes, loc, color, arc, sweep, phase, count=16, length=6.0, down=False):
    """Fan of laser beams from one emitter; tilt keys sweep it across the stage."""
    host.location = loc
    host.rotation_mode = "ZXY"
    tilt = -math.pi / 2 if down else math.pi / 2
    spin = math.pi / 2 - arc * (count - 1) / count / 2

    def rot(a):
        return (tilt, a, spin)

    m = S.add_cloner(host, "RADIAL", shapes["Beams"], **{"Count": count, "Radius": 0.0, "Arc": arc,
                     "Pick Random Shape": False, "Color": color, "Random Hue": 0.04, "Glow": 9.0})
    S.add_effector(host, "PLAIN", **{"Scale": (length - 1.0, 0.0, 0.0)})
    if sweep:
        _keys(host, "rotation_euler", [(1, rot(-sweep * phase)), (60, rot(sweep * phase)), (121, rot(-sweep * phase))],
              False)
    else:
        host.rotation_euler = rot(0.0)
    return m


def _build_extra(context, pid, scene, shapes, coll, host):
    from . import fracture
    s = scene.aether_motion

    if pid == "LASER_SHOW":
        fans = ((-1.4, (1.0, 0.04, 0.04, 1.0), 1.0), (0.0, (0.1, 1.0, 0.2, 1.0), -1.0),
                (1.4, (0.12, 0.3, 1.0, 1.0), 1.0))
        for k, (x, col, ph) in enumerate(fans):
            h = host if k == 0 else S.new_host(scene, f"{host.name}_Fan{k}", coll)
            m = _fan(h, shapes, (x, 0.6, 0.05), col, 1.0, 0.45, ph)
            S.key_input(h, m, "Arc", [(1, 0.05), (30, 1.2), (65, 0.35), (95, 1.4), (121, 0.05)], "BEZIER")
            S.add_effector(h, "WAVE", **{"Rotation": (0, 0, 0.35), "Frequency": 0.3 + 0.15 * k})
            S.add_effector(h, "RANDOM", **{"Rotation": (0, 0, 0.06), "Seed": k})

    elif pid == "LASER_SCAN":
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 22, "Count Y": 22, "Spacing": (0.11, 0.11, 0.11),
                     "Clone Size": 0.85, "Pick Random Shape": False, "Color": (0.05, 0.06, 0.08, 1.0)})
        S.add_effector(host, "RANDOM", **{"Scale": (0, 0, 5.0), "Seed": 3})
        lit = S.add_effector(host, "PLAIN", **{"Scale": (0, 0, 0.4), "Glow": 6.0, "Color": (0.1, 1.0, 0.35, 1.0),
                             "Color Mix": 1.0, "Softness": 0.8})
        band = S.add_falloff(host, lit, 1, 1.0, (0, -1.6, 0.5), coll, "MG_ScanBand")
        band.scale = (3.0, 0.12, 3.0)
        S.add_effector(host, "DELAY", **{"Lag": 0.25})
        sheet = S.new_host(scene, f"{host.name}_Sheet", coll)
        _fan(sheet, shapes, (0, -1.6, 2.6), (0.1, 1.0, 0.3, 1.0), 1.3, 0.0, 1.0, 48, 3.4, True)
        for ob, z in ((sheet, 2.6), (band, 0.5)):
            _keys(ob, "location", [(1, (0, -1.6, z)), (110, (0, 1.6, z))], False)

    elif pid == "FRACTURE_BURST":
        src = _icosphere(coll, "MG_BurstSource", 0.55, (0, 0, 0.8), 3)
        for p in src.data.polygons:
            p.use_smooth = True
        pieces = fracture.fracture(scene, src, 70, 3, "Burst")
        src.hide_viewport = True
        S.add_cloner(host, "FRACTURE", None, **{"Pieces": pieces, "Color": (0.78, 0.74, 0.7, 1.0),
                     "Core Glow": 3.0})
        center = _empty(coll, "MG_BurstCore", "SPHERE", 1.0, (0, 0, 0.8))
        _keys(center, "scale", [(1, (0.01,) * 3), (24, (0.01,) * 3), (50, (2.4,) * 3), (80, (2.4,) * 3),
                                (112, (0.01,) * 3)], False)
        push = S.add_effector(host, "PUSH", **{"Center": center, "Position": (0.75, 0.75, 0.75),
                              "Randomness": 0.3, "Softness": 0.6})
        S.set_inputs(push, **{"Use Falloff": True, "Falloff": center})
        rnd = S.add_effector(host, "RANDOM", **{"Rotation": (math.pi, math.pi, math.pi), "Uniform Scale": -0.25,
                             "Softness": 0.8, "Seed": 2})
        S.set_inputs(rnd, **{"Use Falloff": True, "Falloff": center})
        S.add_effector(host, "DELAY", **{"Lag": 0.12})

    elif pid == "FRACTURE_WALL":
        src = _mesh_obj(coll, "MG_WallSource", lambda bm: bmesh.ops.create_cube(bm, size=1.0), (0, 0, 0.55))
        src.scale = (2.0, 0.14, 1.1)
        pieces = fracture.fracture(scene, src, 90, 5, "Wall")
        src.hide_viewport = src.hide_render = True
        S.add_cloner(host, "FRACTURE", None, **{"Pieces": pieces, "Color": (0.72, 0.62, 0.52, 1.0),
                     "Random Hue": 0.04})
        blow = S.add_effector(host, "PLAIN", **{"Position": (0.4, -1.7, 0.6), "Uniform Scale": -1.0,
                              "Softness": 0.95, "Glow": 3.0, "Color": (1.0, 0.45, 0.1, 1.0), "Color Mix": 1.0})
        wipe = S.add_falloff(host, blow, 2, 0.7, (-1.6, 0, 0.55), coll, "MG_WallWipe")
        wipe.rotation_euler = (0.0, math.pi / 2, 0.0)
        _keys(wipe, "location", [(10, (-1.6, 0, 0.55)), (100, (2.4, 0, 0.55))])
        tumble = S.add_effector(host, "RANDOM", **{"Position": (0.35, 0.35, 0.35), "Rotation": (math.pi,) * 3,
                                "Softness": 0.95, "Seed": 4})
        S.set_inputs(tumble, **{"Use Falloff": True, "Falloff": wipe, "Falloff Shape": 2})
        S.add_effector(host, "DELAY", **{"Lag": 0.1})

    elif pid == "COLOR_GRADIENT":
        S.add_cloner(host, "GRID", shapes["Spheres"], **{"Count X": 30, "Count Y": 30, "Spacing": (0.09, 0.09, 0.09),
                     "Clone Size": 0.9, "Color": (0.5, 0.5, 0.5, 1.0)})
        host.location = (0, 0, 0.18)
        cm = S.add_effector(host, "COLOR", **{"Mode": 1, "Color": (1.0, 0.2, 0.35, 1.0),
                            "Color B": (1.0, 0.8, 0.15, 1.0), "Color C": (0.1, 0.45, 1.0, 1.0),
                            "Gradient Size": 1.3, "Repeat": True, "Color Mix": 1.0, "Uniform Scale": 0.5})
        S.key_input(host, cm, "Offset", [(1, 0.0), (121, -2.0)], "LINEAR")
        S.add_effector(host, "WAVE", **{"Position": (0, 0, 0.12), "Radial": True, "Wavelength": 1.2,
                       "Frequency": 0.4})

    elif pid == "COLOR_SURFACE":
        import colorsys
        monkey = _mesh_obj(coll, "MG_PaintedMonkey", lambda bm: bmesh.ops.create_monkey(bm), (0, 0, 0.8))
        monkey.scale = (0.75, 0.75, 0.75)
        monkey.hide_render = True
        me = monkey.data
        attr = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        for i, vt in enumerate(me.vertices):
            x, y, z = vt.co
            hue = (0.55 + 0.35 * z + 0.15 * math.sin(x * 6.0)) % 1.0
            stripe = 0.35 if math.sin(z * 18.0) > 0.6 else 1.0
            attr.data[i].color = (*colorsys.hsv_to_rgb(hue, 0.85, stripe), 1.0)
        S.add_cloner(host, "OBJECT", shapes["Cubes"], **{"Target": monkey, "Density": 650.0, "Clone Size": 0.4,
                     "Pick Random Shape": False})
        S.add_effector(host, "COLOR", **{"Mode": 5, "Target": monkey, "Attribute": "Color", "Color Mix": 1.0})
        S.add_effector(host, "NOISE", **{"Position": (0.02, 0.02, 0.02), "Uniform Scale": 0.8, "Noise Size": 0.15,
                       "Speed": 0.3})

    elif pid == "IMAGE_MOSAIC":
        img = s.image or default_image()
        nx, ny, sp = 64, 40, 0.04
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": nx, "Count Y": ny, "Spacing": (sp, sp, sp),
                     "Clone Size": 0.38, "Pick Random Shape": False, "Color": (0.1, 0.1, 0.1, 1.0)})
        S.add_effector(host, "IMAGE", **{"Image": img, "Width": nx * sp, "Height": ny * sp, "Scale": (0, 0, 5.0),
                       "Color Mix": 1.0, "Glow": 0.4})
        S.add_effector(host, "STAGGER", **{"Position": (0, 0, 0.6), "Uniform Scale": -1.0, "Order": 2,
                       "Stagger": 0.0012, "Duration": 0.5, "Easing": 1})

    elif pid == "IMAGE_PINART":
        img = s.image or default_image()
        nx, ny, sp = 56, 36, 0.04
        host.rotation_euler = (math.pi / 2, 0.0, 0.0)
        host.location = (0, 0, 0.8)
        S.add_cloner(host, "GRID", shapes["Spheres"], **{"Count X": nx, "Count Y": ny, "Spacing": (sp, sp, sp),
                     "Clone Size": 0.72, "Pick Random Shape": False, "Color": (0.7, 0.72, 0.75, 1.0)})
        S.add_effector(host, "PLAIN", **{"Scale": (0, 0, 2.5)})
        imfx = S.add_effector(host, "IMAGE", **{"Image": img, "Width": nx * sp, "Height": ny * sp,
                              "Position": (0, 0, 0.28), "Color Mix": 0.9, "Softness": 0.9})
        _wipe(host, imfx, coll, "MG_PinReveal", -1.4, 1.4, 1, 60, inside_right=False, width=0.5)
        hand = S.add_effector(host, "PLAIN", **{"Position": (0, 0, 0.35), "Softness": 0.9,
                              "Color": (1.0, 1.0, 1.0, 1.0), "Color Mix": 0.3})
        g = S.add_falloff(host, hand, 0, 0.28, (0, 0, 0), coll, "MG_PinHand")
        g.parent = host
        _keys(g, "location", [(f, (0.8 * math.sin((f - 60) / 60 * math.tau) if f > 60 else -2.0,
                                   0.3 * math.sin((f - 60) / 30 * math.tau) if f > 60 else 0.0, 0.0))
                              for f in range(56, 122, 4)], False)
        S.add_effector(host, "DELAY", **{"Lag": 0.15})


def build(context, pid):
    scene = context.scene
    if pid in AUDIO_PRESETS:
        import os
        path = bpy.path.abspath(scene.aether_motion.audio_path)
        if not scene.aether_motion.audio_path or not os.path.isfile(path):
            raise FileNotFoundError("Choose an audio file (wav, mp3, flac, ogg…) in the Aether Motion panel")
    shapes = S.library(scene)
    coll = _collection(scene, f"MG_{PRESETS[pid][0].replace(' ', '')}")
    host = S.new_host(scene, f"MG_{PRESETS[pid][0].replace(' ', '')}", coll)
    scene.frame_start, scene.frame_end = 1, 120

    if pid in AUDIO_PRESETS:
        _build_audio(context, pid, scene, shapes, coll, host)

    elif pid in TEXT_PRESETS:
        _build_text(context, pid, scene, shapes, coll, host)

    elif pid.split("_")[0] in {"LASER", "FRACTURE", "COLOR", "IMAGE"}:
        _build_extra(context, pid, scene, shapes, coll, host)

    elif pid == "WAVE_GRID":
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 24, "Count Y": 24, "Count Z": 1,
                     "Spacing": (0.12, 0.12, 0.12), "Color": (0.05, 0.35, 0.85, 1.0)})
        S.add_effector(host, "WAVE", **{"Scale": (0, 0, 3.0), "Radial": True,
                       "Wavelength": 1.4, "Frequency": 0.4, "Color": (1.0, 0.42, 0.06, 1.0), "Color Mix": 1.0})

    elif pid == "FALLOFF_REVEAL":
        S.add_cloner(host, "GRID", shapes["Mixed"], **{"Count X": 20, "Count Y": 20, "Spacing": (0.13, 0.13, 0.13),
                     "Random Hue": 0.65})
        plain = S.add_effector(host, "PLAIN", **{"Position": (0, 0, 0.6), "Uniform Scale": -1.0, "Invert": True,
                               "Softness": 0.55})
        rnd = S.add_effector(host, "RANDOM", **{"Rotation": (math.pi, math.pi, math.pi), "Invert": True,
                             "Softness": 0.55})
        g = S.add_falloff(host, plain, 0, 0.01, (0, 0, 0), coll, "MG_RevealFalloff")
        S.set_inputs(rnd, **{"Use Falloff": True, "Falloff": g})
        _keys(g, "scale", [(1, (0.01, 0.01, 0.01)), (90, (2.4, 2.4, 2.4))])

    elif pid == "NOISE_FIELD":
        S.add_cloner(host, "GRID", shapes["Spheres"], **{"Count X": 12, "Count Y": 12, "Count Z": 12,
                     "Spacing": (0.14, 0.14, 0.14), "Color": (0.06, 0.12, 0.7, 1.0)})
        host.location = (0, 0, 0.85)
        S.add_effector(host, "NOISE", **{"Position": (0.07, 0.07, 0.07), "Uniform Scale": 1.1,
                       "Noise Size": 0.7, "Speed": 0.4, "Color": (1.0, 0.55, 0.08, 1.0), "Color Mix": 1.0})

    elif pid == "RADIAL_BLOOM":
        S.add_cloner(host, "RADIAL", shapes["Petals"], **{"Count": 60, "Radius": 0.12, "Arc": math.tau * 3,
                     "Color": (0.95, 0.35, 0.55, 1.0)})
        S.add_effector(host, "STEP", **{"Position": (0, 0, 0.5), "Uniform Scale": 1.6,
                       "Rotation": (0.0, -1.1, 0.0), "Color": (1.0, 0.85, 0.3, 1.0), "Color Mix": 1.0})
        S.add_effector(host, "NOISE", **{"Rotation": (0.5, 0.5, 0.3), "Noise Size": 0.6, "Speed": 0.25})

    elif pid == "PARTICLE_FOUNTAIN":
        em = _mesh_obj(coll, "MG_FountainEmitter",
                       lambda bm: bmesh.ops.create_circle(bm, cap_ends=True, segments=24, radius=0.12),
                       (0, 0, 0.05))
        em.hide_render = True
        S.add_cloner(host, "PARTICLES", shapes["Mixed"], **{
            "Emitter": em, "Rate": 350.0, "Lifetime": 3.0, "Speed": 5.5, "Speed Random": 0.2,
            "Spread": 0.18, "Gravity": (0, 0, -9.81), "Drag": 0.05, "Floor": True, "Floor Height": 0.0,
            "Bounce": 0.35, "Spin": 6.0, "Clone Size": 0.6, "Random Hue": 1.0})

    elif pid == "SURFACE_AIM":
        ball = _mesh_obj(coll, "MG_AimSurface",
                         lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=4, radius=0.7), (0, 0, 1.0))
        for p in ball.data.polygons:
            p.use_smooth = True
        S.add_cloner(host, "OBJECT", shapes["Spikes"], **{"Target": ball, "Density": 220.0,
                     "Color": (0.85, 0.85, 0.9, 1.0)})
        tgt = bpy.data.objects.new("MG_AimTarget", None)
        tgt.empty_display_type = "SPHERE"
        tgt.empty_display_size = 0.08
        coll.objects.link(tgt)
        _keys(tgt, "location", [(f, (1.15 * math.cos(f / 120 * math.tau), 1.15 * math.sin(f / 120 * math.tau),
                                     1.0 + 0.4 * math.sin(f / 60 * math.tau))) for f in range(1, 122, 5)], False)
        S.add_effector(host, "AIM", **{"Target": tgt, "Strength": 0.85})
        grow = S.add_effector(host, "PLAIN", **{"Uniform Scale": 1.4, "Color": (1.0, 0.3, 0.05, 1.0),
                              "Color Mix": 1.0, "Softness": 0.7})
        g = S.add_falloff(host, grow, 0, 1.5, (0, 0, 0), coll, "MG_AimFalloff")
        g.parent = tgt

    elif pid == "MAGNET_RIPPLE":
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 26, "Count Y": 26, "Spacing": (0.1, 0.1, 0.1),
                     "Color": (0.12, 0.12, 0.14, 1.0)})
        mag = S.add_effector(host, "PLAIN", **{"Position": (0, 0, 0.35), "Uniform Scale": 0.6,
                             "Rotation": (0.0, 0.0, 0.8), "Softness": 0.9,
                             "Color": (0.1, 0.8, 1.0, 1.0), "Color Mix": 1.0})
        g = S.add_falloff(host, mag, 0, 0.55, (-1.6, 0, 0), coll, "MG_Magnet")
        _keys(g, "location", [(1, (-1.6, -0.5, 0)), (60, (1.6, 0.5, 0)), (120, (-1.6, -0.5, 0))], False)
        S.add_effector(host, "DELAY", **{"Lag": 0.35})

    elif pid == "SPLINE_HELIX":
        cd = bpy.data.curves.new("MG_Helix", "CURVE")
        cd.dimensions = "3D"
        sp = cd.splines.new("POLY")
        n = 180
        sp.points.add(n - 1)
        for i in range(n):
            a = i / (n - 1) * 3 * math.tau
            sp.points[i].co = (0.5 * math.cos(a), 0.5 * math.sin(a), 0.1 + 1.6 * i / (n - 1), 1.0)
        crv = bpy.data.objects.new("MG_Helix", cd)
        coll.objects.link(crv)
        S.add_cloner(host, "SPLINE", shapes["Cubes"], **{"Curve": crv, "Count": 150, "Clone Size": 0.45,
                     "Color": (0.2, 0.9, 0.55, 1.0)})
        S.add_effector(host, "STEP", **{"Uniform Scale": 0.8, "Color": (0.1, 0.25, 1.0, 1.0), "Color Mix": 1.0})
        S.add_effector(host, "WAVE", **{"Rotation": (0.0, 0.0, math.pi * 0.5), "Wavelength": 0.8,
                       "Frequency": 0.3, "Direction": (0, 0, 1)})

    elif pid == "TOWER_ASSEMBLY":
        host.location = (0, 0, 0.84)
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 6, "Count Y": 6, "Count Z": 16,
                     "Spacing": (0.105, 0.105, 0.105), "Color": (0.55, 0.6, 0.68, 1.0)})
        fly = S.add_effector(host, "PLAIN", **{"Position": (0, 0, 1.1), "Uniform Scale": -0.85, "Invert": True,
                             "Softness": 0.85, "Color": (1.0, 0.45, 0.08, 1.0), "Color Mix": 1.0})
        wipe = S.add_falloff(host, fly, 2, 0.45, (0, 0, -0.1), coll, "MG_TowerWipe")
        _keys(wipe, "location", [(1, (0, 0, -0.1)), (100, (0, 0, 2.2))])
        scatter = S.add_effector(host, "RANDOM", **{"Position": (1.1, 1.1, 0.7), "Rotation": (math.pi,) * 3,
                                 "Invert": True, "Softness": 0.85, "Seed": 4})
        S.set_inputs(scatter, **{"Use Falloff": True, "Falloff": wipe, "Falloff Shape": 2})
        S.add_effector(host, "DELAY", **{"Lag": 0.18})

    elif pid == "EMBER_STORM":
        em = _mesh_obj(coll, "MG_EmberBed",
                       lambda bm: bmesh.ops.create_circle(bm, cap_ends=True, segments=32, radius=0.6),
                       (0, 0, 0.02))
        em.hide_render = True
        S.add_cloner(host, "PARTICLES", shapes["Spheres"], **{
            "Emitter": em, "Rate": 600.0, "Lifetime": 3.0, "Speed": 0.5, "Speed Random": 0.5,
            "Spread": 0.6, "Gravity": (0, 0, 1.2), "Drag": 1.0, "Floor": False, "Spin": 3.0,
            "Clone Size": 0.6, "Size Random": 0.6, "Color": (1.0, 0.45, 0.06, 1.0), "Glow": 3.5})
        cool = S.add_effector(host, "PLAIN", **{"Uniform Scale": -0.8, "Invert": True, "Softness": 1.0,
                              "Color": (0.12, 0.01, 0.005, 1.0), "Color Mix": 1.0})
        band = S.add_falloff(host, cool, 2, 1.5, (0, 0, 0.2), coll, "MG_EmberCooling")
        swirl = S.add_effector(host, "NOISE", **{"Position": (0.45, 0.45, 0.15), "Noise Size": 0.9,
                               "Speed": 0.7, "Invert": True, "Softness": 1.0})
        S.set_inputs(swirl, **{"Use Falloff": True, "Falloff": band, "Falloff Shape": 2})
        S.add_effector(host, "WAVE", **{"Color": (1.0, 0.7, 0.2, 1.0), "Color Mix": 0.35,
                       "Wavelength": 0.35, "Frequency": 1.5, "Direction": (0, 0, 1)})

    elif pid == "DNA_HELIX":
        pivot = _empty(coll, "MG_DNAPivot", "ARROWS", 0.3)
        _keys(pivot, "rotation_euler", [(1, (0, 0, 0)), (121, (0, 0, math.tau * 0.5))])
        rungs_n, height, turns, rad, z0 = 40, 1.8, 4.0, 0.32, 0.1
        for k, (phase, col) in enumerate(((0.0, (0.1, 0.45, 1.0, 1.0)), (math.pi, (0.95, 0.2, 0.45, 1.0)))):
            crv = _helix_curve(coll, f"MG_DNAStrand{k}", rad, turns, height, phase, z0)
            crv.parent = pivot
            crv.hide_render = True
            strand = host if k == 0 else S.new_host(scene, f"{host.name}_Strand{k}", coll)
            strand.parent = pivot
            S.add_cloner(strand, "SPLINE", shapes["Spheres"], **{"Curve": crv, "Count": 90,
                         "Clone Size": 0.55, "Color": col})
            S.add_effector(strand, "WAVE", **{"Uniform Scale": 0.9, "Color": (1.0, 1.0, 0.85, 1.0),
                           "Color Mix": 0.8, "Wavelength": 0.9, "Frequency": 0.6, "Direction": (0, 0, 1)})
        rungs = S.new_host(scene, f"{host.name}_Rungs", coll)
        rungs.parent = pivot
        rungs.location = (0, 0, z0)
        S.add_cloner(rungs, "LINEAR", shapes["Cubes"], **{
            "Count": rungs_n, "Offset": (0, 0, height / (rungs_n - 1)),
            "Rotation Step": (0, 0, turns * math.tau / (rungs_n - 1)), "Color": (0.2, 0.85, 0.6, 1.0)})
        S.add_effector(rungs, "PLAIN", **{"Scale": (5.4, -0.72, -0.72)})
        S.add_effector(rungs, "RANDOM", **{"Color": (1.0, 0.8, 0.15, 1.0), "Color Mix": 1.0, "Seed": 9})
        S.add_effector(rungs, "WAVE", **{"Scale": (0.0, 0.8, 0.8), "Color": (1.0, 1.0, 0.85, 1.0),
                       "Color Mix": 0.8, "Wavelength": 0.9, "Frequency": 0.6, "Direction": (0, 0, 1)})

    elif pid == "EQUALIZER_CITY":
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 28, "Count Y": 28, "Spacing": (0.1, 0.1, 0.1),
                     "Clone Size": 0.9, "Color": (0.08, 0.1, 0.22, 1.0)})
        S.add_effector(host, "RANDOM", **{"Scale": (0, 0, 2.5), "Seed": 3})
        S.add_effector(host, "NOISE", **{"Scale": (0, 0, 3.0), "Noise Size": 0.55, "Speed": 0.9,
                       "Color": (0.95, 0.15, 0.55, 1.0), "Color Mix": 1.0})
        S.add_effector(host, "WAVE", **{"Scale": (0, 0, 2.5), "Radial": True, "Wavelength": 1.1,
                       "Frequency": 0.8, "Color": (0.1, 0.9, 1.0, 1.0), "Color Mix": 0.7})
        crater = S.add_effector(host, "PLAIN", **{"Scale": (0, 0, -0.92), "Softness": 0.7,
                                "Color": (0.03, 0.03, 0.05, 1.0), "Color Mix": 1.0})
        g = S.add_falloff(host, crater, 0, 0.45, (0.8, 0, 0), coll, "MG_Crater")
        _keys(g, "location", [(f, (0.8 * math.cos(f / 120 * math.tau), 0.8 * math.sin(f / 120 * math.tau), 0))
                              for f in range(1, 122, 6)], False)
        S.add_effector(host, "DELAY", **{"Lag": 0.12})

    elif pid == "SHOCKWAVE":
        base = (0.75, 0.77, 0.8, 1.0)
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 36, "Count Y": 36, "Spacing": (0.08, 0.08, 0.08),
                     "Clone Size": 0.75, "Color": base})
        S.add_effector(host, "PLAIN", **{"Scale": (0, 0, -0.55)})
        lift = S.add_effector(host, "PLAIN", **{"Position": (0, 0, 0.32), "Softness": 0.6,
                              "Color": (1.0, 0.4, 0.05, 1.0), "Color Mix": 1.0})
        outer = S.add_falloff(host, lift, 0, 0.01, (0, 0, 0), coll, "MG_WaveFront")
        tilt = S.add_effector(host, "RANDOM", **{"Rotation": (0.5, 0.5, 0.5), "Seed": 5, "Softness": 0.6})
        S.set_inputs(tilt, **{"Use Falloff": True, "Falloff": outer})
        drop = S.add_effector(host, "PLAIN", **{"Position": (0, 0, -0.32), "Softness": 0.6,
                              "Color": base, "Color Mix": 1.0})
        inner = S.add_falloff(host, drop, 0, 0.01, (0, 0, 0), coll, "MG_WaveTail")
        untilt = S.add_effector(host, "RANDOM", **{"Rotation": (-0.5, -0.5, -0.5), "Seed": 5, "Softness": 0.6})
        S.set_inputs(untilt, **{"Use Falloff": True, "Falloff": inner})
        _keys(outer, "scale", [(10, (0.01,) * 3), (70, (3.2,) * 3)])
        _keys(inner, "scale", [(1, (0.01,) * 3), (20, (0.01,) * 3), (80, (3.2,) * 3)])
        S.add_effector(host, "DELAY", **{"Lag": 0.25})

    elif pid == "SPIRAL_GALAXY":
        me = bpy.data.meshes.new("MG_GalaxyStars")
        me.from_pydata(_galaxy_points(), [], [])
        stars = bpy.data.objects.new("MG_GalaxyStars", me)
        coll.objects.link(stars)
        stars.hide_render = True
        host.location = (0, 0, 0.6)
        stars.location = (0, 0, 0.6)
        _keys(stars, "rotation_euler", [(1, (0, 0, 0)), (121, (0, 0, -math.tau * 0.25))])
        S.add_cloner(host, "OBJECT", shapes["Spheres"], **{"Target": stars, "Use Vertices": True,
                     "Align to Normal": False, "Clone Size": 0.16, "Color": (0.45, 0.6, 1.0, 1.0),
                     "Random Hue": 0.12})
        S.add_effector(host, "RANDOM", **{"Uniform Scale": 0.7, "Position": (0.02, 0.02, 0.02), "Seed": 2})
        core = S.add_effector(host, "PLAIN", **{"Uniform Scale": 0.6, "Softness": 1.0,
                              "Color": (1.0, 0.72, 0.3, 1.0), "Color Mix": 1.0})
        S.add_falloff(host, core, 0, 0.75, (0, 0, 0.6), coll, "MG_GalaxyCore")
        S.add_effector(host, "NOISE", **{"Uniform Scale": 0.6, "Noise Size": 0.12, "Speed": 0.4})

    elif pid == "DOMINO_RUN":
        h, tilt = 0.2, 1.45
        host.location = (0, 0, h / 2)
        S.add_cloner(host, "GRID", shapes["Cubes"], **{"Count X": 30, "Count Y": 5, "Spacing": (0.22, 0.3, 0.1),
                     "Color": (0.92, 0.9, 0.84, 1.0), "Pick Random Shape": False})
        S.add_effector(host, "PLAIN", **{"Scale": (-0.75, 0.6, 1.0)})
        S.add_effector(host, "RANDOM", **{"Rotation": (0.0, 0.0, 0.07), "Position": (0.012, 0.02, 0.0), "Seed": 6})
        fall = S.add_effector(host, "PLAIN", **{
            "Rotation": (0.0, tilt, 0.0),
            "Position": (h / 2 * math.sin(tilt), 0.0, h / 2 * (math.cos(tilt) - 1.0) + 0.0125),
            "Softness": 0.92, "Color": (0.85, 0.1, 0.07, 1.0), "Color Mix": 1.0})
        wipe = S.add_falloff(host, fall, 2, 0.3, (-3.8, 0, 0), coll, "MG_DominoWipe")
        wipe.rotation_euler = (0.0, math.pi / 2, 0.22)
        _keys(wipe, "location", [(10, (-3.8, 0, 0)), (110, (3.9, 0, 0))])
        S.add_effector(host, "DELAY", **{"Lag": 0.06})

    elif pid == "KINETIC_RAIN":
        grid = {"Count X": 20, "Count Y": 20, "Spacing": (0.12, 0.12, 0.12)}
        waves = (
            ("WAVE", {"Position": (0, 0, 0.35), "Radial": True, "Wavelength": 1.6, "Frequency": 0.25,
                      "Color": (1.0, 0.55, 0.15, 1.0), "Color Mix": 0.6}),
            ("WAVE", {"Position": (0, 0, 0.18), "Direction": (1.0, 0.4, 0.0), "Wavelength": 1.0,
                      "Frequency": 0.4, "Color": (0.2, 0.6, 1.0, 1.0), "Color Mix": 0.4}),
            ("DELAY", {"Lag": 0.2}),
        )
        host.location = (0, 0, 1.25)
        S.add_cloner(host, "GRID", shapes["Spheres"], **grid, **{"Color": (0.85, 0.78, 0.6, 1.0)})
        cables = S.new_host(scene, f"{host.name}_Cables", coll)
        cables.location = (0, 0, 1.25 + 0.78)
        S.add_cloner(cables, "GRID", shapes["Cubes"], **grid, **{"Pick Random Shape": False,
                     "Color": (0.15, 0.15, 0.17, 1.0)})
        S.add_effector(cables, "PLAIN", **{"Scale": (-0.94, -0.94, 14.0)})
        for kind, vals in waves:
            S.add_effector(host, kind, **vals)
            S.add_effector(cables, kind, **{k: v for k, v in vals.items() if not k.startswith("Color")})
        ceiling = _mesh_obj(coll, "MG_RainCeiling", lambda bm: bmesh.ops.create_cube(bm, size=1.0), (0, 0, 2.8))
        ceiling.scale = (2.6, 2.6, 0.04)
        ceiling.visible_shadow = False

    elif pid == "TORNADO":
        funnel = _helix_curve(coll, "MG_Funnel", lambda u: 0.12 + 0.95 * u ** 1.6, 18, 3.0, n=900)
        funnel.hide_render = True
        _keys(funnel, "rotation_euler", [(1, (0, 0, 0)), (121, (0, 0, -math.tau * 7.5))])
        S.add_cloner(host, "SPLINE", shapes["Mixed"], **{"Curve": funnel, "Count": 2200, "Align to Curve": False,
                     "Clone Size": 0.32, "Color": (0.22, 0.2, 0.18, 1.0), "Random Hue": 0.08})
        S.add_effector(host, "RANDOM", **{"Position": (0.22, 0.22, 0.12), "Rotation": (math.pi,) * 3, "Seed": 3})
        S.add_effector(host, "NOISE", **{"Position": (0.25, 0.25, 0.08), "Noise Size": 0.8, "Speed": 1.5})
        S.add_effector(host, "STEP", **{"Uniform Scale": 0.8, "Color": (0.72, 0.66, 0.56, 1.0), "Color Mix": 1.0})
        S.add_effector(host, "WAVE", **{"Rotation": (math.pi, math.pi, 0.0), "Wavelength": 0.5,
                       "Frequency": 1.0, "Direction": (0, 0, 1)})
        ring = _mesh_obj(coll, "MG_DustRing", lambda bm: bmesh.ops.create_circle(bm, cap_ends=True, segments=32,
                         radius=0.45), (0, 0, 0.02))
        ring.hide_render = True
        dust = S.new_host(scene, f"{host.name}_Dust", coll)
        S.add_cloner(dust, "PARTICLES", shapes["Mixed"], **{
            "Emitter": ring, "Rate": 450.0, "Lifetime": 1.8, "Speed": 1.6, "Speed Random": 0.5, "Spread": 1.3,
            "Gravity": (0, 0, -9.81), "Drag": 0.8, "Floor": True, "Bounce": 0.2, "Spin": 8.0,
            "Clone Size": 0.16, "Color": (0.36, 0.31, 0.26, 1.0)})
        S.add_effector(dust, "NOISE", **{"Position": (0.3, 0.3, 0.05), "Noise Size": 0.5, "Speed": 2.0})
        S.add_effector(dust, "AGE", **{"Uniform Scale": -1.0, "Age Start": 0.6, "Age End": 1.0})

    elif pid == "FIREWORKS":
        shells = (  # burst frame, position, colour, speed (m/s)
            (22, (-1.2, 0.3, 3.0), (1.0, 0.25, 0.1, 1.0), 3.4),
            (40, (1.1, -0.2, 3.4), (0.25, 0.6, 1.0, 1.0), 3.8),
            (58, (0.0, 0.6, 3.8), (1.0, 0.8, 0.25, 1.0), 4.2),
            (76, (-0.4, -0.5, 2.7), (0.85, 0.3, 1.0, 1.0), 3.0),
        )
        for k, (fb, pos, col, spd) in enumerate(shells):
            fl = fb - 20
            core = _icosphere(coll, f"MG_Shell{k}", 0.05, pos)
            stars = host if k == 0 else S.new_host(scene, f"{host.name}_Shell{k}", coll)
            m = S.add_cloner(stars, "PARTICLES", shapes["Spheres"], **{
                "Emitter": core, "Rate": 0.0, "Lifetime": 2.4, "Speed": spd, "Speed Random": 0.12,
                "Normal Factor": 1.0, "Spread": 0.05, "Gravity": (0, 0, -9.81), "Drag": 1.4, "Floor": False,
                "Spin": 0.0, "Clone Size": 0.12, "Size Random": 0.3, "Color": col, "Random Hue": 0.06,
                "Glow": 3.0, "Seed": k})
            S.key_input(stars, m, "Rate", [(1, 0.0), (fb, 60000.0), (fb + 1, 0.0)])
            S.add_effector(stars, "AGE", **{"Color": (1.0, 0.9, 0.7, 1.0), "Color Mix": 0.6,
                           "Age Start": 0.0, "Age End": 0.08, "Invert": True})
            S.add_effector(stars, "AGE", **{"Uniform Scale": -1.0, "Color": (0.08, 0.01, 0.0, 1.0),
                           "Color Mix": 1.0, "Age Start": 0.45, "Age End": 1.0})
            S.add_effector(stars, "NOISE", **{"Position": (0.06, 0.06, 0.06), "Noise Size": 0.3, "Speed": 0.8})
            rocket = _icosphere(coll, f"MG_Rocket{k}", 0.03, (pos[0], pos[1], 0.0), 1)
            _keys(rocket, "location", [(fl, (pos[0] * 0.85, pos[1] * 0.85, 0.0)), (fb, pos)], False)
            trail = S.new_host(scene, f"{host.name}_Trail{k}", coll)
            tm = S.add_cloner(trail, "PARTICLES", shapes["Spheres"], **{
                "Emitter": rocket, "Rate": 0.0, "Lifetime": 0.7, "Speed": 0.25, "Speed Random": 0.8,
                "Spread": 1.0, "Gravity": (0, 0, -1.5), "Drag": 2.0, "Floor": False, "Clone Size": 0.06,
                "Color": (1.0, 0.55, 0.2, 1.0), "Glow": 3.0, "Seed": 10 + k})
            S.key_input(trail, tm, "Rate", [(1, 0.0), (fl, 500.0), (fb, 0.0)])
            S.add_effector(trail, "AGE", **{"Uniform Scale": -1.0, "Color": (0.1, 0.02, 0.0, 1.0),
                           "Color Mix": 1.0, "Age Start": 0.2, "Age End": 1.0})

    elif pid == "MURMURATION":
        me = bpy.data.meshes.new("MG_Flock")
        me.from_pydata(_flock_points(6000), [], [])
        flock = bpy.data.objects.new("MG_Flock", me)
        coll.objects.link(flock)
        flock.hide_render = True
        path = [(f, (2.2 * math.sin(f / 120 * math.tau), 1.2 * math.sin(f / 60 * math.tau),
                     1.9 + 0.35 * math.sin(f / 40 * math.tau))) for f in range(1, 122, 6)]
        _keys(flock, "location", path, False)
        S.add_cloner(host, "OBJECT", shapes["Spikes"], **{"Target": flock, "Use Vertices": True,
                     "Align to Normal": False, "Clone Size": 0.5, "Color": (0.05, 0.05, 0.07, 1.0)})
        S.add_effector(host, "NOISE", **{"Position": (0.7, 0.7, 0.4), "Noise Size": 1.6, "Speed": 0.7,
                       "Color": (0.45, 0.5, 0.62, 1.0), "Color Mix": 0.7})
        S.add_effector(host, "WAVE", **{"Position": (0.0, 0.0, 0.45), "Direction": (1.0, 0.3, 0.0),
                       "Wavelength": 2.6, "Frequency": 0.3})
        leader = _empty(coll, "MG_FlockLeader", "SPHERE", 0.1)
        _keys(leader, "location", [(f, (2.2 * math.sin((f + 12) / 120 * math.tau),
                                        1.2 * math.sin((f + 12) / 60 * math.tau), 2.0)) for f in range(1, 122, 6)],
              False)
        S.add_effector(host, "AIM", **{"Target": leader, "Strength": 0.75})
        scatter = S.add_effector(host, "RANDOM", **{"Position": (0.7, 0.7, 0.7), "Softness": 0.9, "Seed": 8})
        hawk = S.add_falloff(host, scatter, 0, 0.7, (0, 0, 1.9), coll, "MG_Hawk")
        _keys(hawk, "location", [(1, (3.5, -1.5, 2.6)), (50, (0.0, 0.2, 1.9)), (100, (-3.5, 1.5, 1.4))], False)
        S.add_effector(host, "DELAY", **{"Lag": 0.4})

    elif pid == "CLOCKWORK_MANDALA":
        pulse = _empty(coll, "MG_MandalaPulse", "SPHERE", 1.0)
        _keys(pulse, "scale", [(f, (s, s, s)) for c in range(0, 120, 30)
                               for f, s in ((c + 1, 0.05), (c + 30, 1.9))])
        tail = _empty(coll, "MG_MandalaPulseTail", "SPHERE", 1.0)
        tail.parent = pulse
        tail.scale = (0.7, 0.7, 0.7)
        rings = (  # radius, count, shape set, rev per 120 frames, colour, spikes point outward
            (0.22, 12, "Petals", 0.5, (1.0, 0.75, 0.25, 1.0), False),
            (0.42, 24, "Cubes", -0.35, (0.1, 0.65, 0.7, 1.0), False),
            (0.64, 36, "Spikes", 0.25, (1.0, 0.55, 0.2, 1.0), True),
            (0.88, 48, "Spheres", -0.18, (0.15, 0.4, 0.85, 1.0), False),
            (1.12, 60, "Petals", 0.12, (0.95, 0.35, 0.45, 1.0), False),
            (1.38, 72, "Cubes", -0.08, (0.9, 0.85, 0.7, 1.0), False),
        )
        for k, (rad, cnt, shp, rev, col, outward) in enumerate(rings):
            ring = host if k == 0 else S.new_host(scene, f"{host.name}_Ring{k}", coll)
            ring.location = (0, 0, 0.05)
            _keys(ring, "rotation_euler", [(1, (0, 0, 0)), (121, (0, 0, rev * math.tau))])
            S.add_cloner(ring, "RADIAL", shapes[shp], **{"Count": cnt, "Radius": rad, "Clone Size": 0.55 + 0.1 * k,
                         "Color": col, "Glow": 0.4, "Pick Random Shape": False})
            if outward:
                S.add_effector(ring, "PLAIN", **{"Rotation": (0.0, math.pi / 2, 0.0)})
            S.add_effector(ring, "STEP", **{"Color": (col[2], col[0], col[1], 1.0), "Color Mix": 0.5})
            S.add_effector(ring, "WAVE", **{"Uniform Scale": 0.5, "Direction": (1.0, 0.0, 0.0),
                           "Wavelength": rad * 1.2, "Frequency": 0.5 * (1 if k % 2 else -1)})
            beat = S.add_effector(ring, "PLAIN", **{"Position": (0, 0, 0.12), "Uniform Scale": 0.7,
                                  "Softness": 0.5, "Color": (1.0, 0.95, 0.8, 1.0), "Color Mix": 0.4})
            S.set_inputs(beat, **{"Use Falloff": True, "Falloff": pulse})
            settle = S.add_effector(ring, "PLAIN", **{"Position": (0, 0, -0.12), "Uniform Scale": -0.41,
                                    "Softness": 0.5, "Color": col, "Color Mix": 0.4})
            S.set_inputs(settle, **{"Use Falloff": True, "Falloff": tail})

    for o in context.view_layer.objects:
        o.select_set(False)
    host.select_set(True)
    context.view_layer.objects.active = host
    return host
