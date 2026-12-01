"""Ready-made Aether Weaver setups (metres, seconds)."""

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

PRESETS = {
    "SAND_DUMP": ("Sand Dump", "A block of dry sand collapses over Suzanne and settles into a pile"),
    "SAND_CASTLE": ("Sand Castle", "A wet-sand castle crumbles outward from where the crack front starts"),
    "SAND_HAMMOCK": ("Sand Hammock", "Sand pours into a cloth hammock that sags under the weight"),
    "BALLOON_POP": ("Balloon Pop", "A squashed balloon inflates until the rubber tears open"),
    "PILLOWS": ("Pillow Stack", "Pressurised pillows drop and squash onto each other"),
    "JELLY": ("Jelly Suzanne", "A strut softbody Suzanne bounces down a staircase"),
    "HAIR": ("Hair Swing", "Strands on a head swing and settle as it turns"),
    "WAX_MELT": ("Wax Melt", "A heat source melts a wax bust from the top down (spread + melt)"),
    "CRUMBLE_WALL": ("Crumbling Wall", "A cannonball hits a glued brick wall; cracks spread from the impact"),
    "CLOTH_BURN": ("Cloth Burn", "A hanging sheet burns away from one corner with a glowing ember front"),
    "AIR_DANCER": ("Air Dancer", "An inflatable tube man with stitched-on arms inflates and flails in turbulent air"),
    "SHRINK_WRAP": ("Shrink Wrap", "Plastic film drapes over a statue (pre-roll), then its rest length shrinks tight"),
    "TABLECLOTH": ("Tablecloth Trick", "A draped tablecloth is yanked out from under rigid dishes"),
    "GOO_TRAMPOLINE": ("Goo Trampoline", "Two viscous fluid blobs splat onto a soft-centred (painted stiffness) trampoline"),
    "WATER_BALLOON": ("Water Balloon", "A rubber balloon full of fluid drops onto a spike, tears open and splashes"),
}


# One-click materials for the user's own objects, tuned like the demo scenes.
# id: (label, description, kind, settings, look, keyframes {prop: [(frame offset, value)]}, scene minimums)
# look: ("DEFAULT", kind) | ("SOLID", name, color, roughness, extra inputs) | ("SPREAD", name, color, mode, roughness)
_SEED = dict(use_spread=True, seed_count=1, spread_start=10)
OBJECT_PRESETS = {
    "CLOTH": ("Cloth", "Cotton-like cloth that drapes and folds", "CLOTH",
              dict(thickness=0.006, density=0.15, stretch=4000.0, bend=0.03, compress=0.3, friction=0.5,
                   self_collision=True), ("DEFAULT", "CLOTH"), {}, {}),
    "BALLOON": ("Balloon", "Helium party balloon: pressure keeps it round, it floats up and squashes against what it "
                "hits (set Filled With to Air for one that drifts down)", "BALLOON",
                dict(thickness=0.006, density=0.012, stretch=500.0, bend=0.002, compress=1.0, use_pressure=True,
                     inflation=1.2, pressure_stiffness=1.0, self_collision=False, friction=0.4, fill="HELIUM"),
                ("DEFAULT", "BALLOON"), {}, {}),
    "BALLOON_POP": ("Inflate & Pop", "Blows up like a balloon until the rubber tears open", "BALLOON",
                    dict(thickness=0.006, density=0.3, stretch=120.0, bend=0.002, compress=1.0, use_tear=True,
                         tear_strain=1.6, tear_var=0.3, use_pressure=True, self_collision=False, fill="AIR"),
                    ("DEFAULT", "BALLOON"), {"inflation": [(0, 1.0), (110, 9.0)]}, {"max_breaks": 400}),
    "PILLOW": ("Pillow", "Soft pressurised pillow that squashes and plumps back", "BALLOON",
               dict(thickness=0.01, density=0.3, stretch=2500.0, bend=0.02, inflation=1.35, use_pressure=True,
                    self_collision=False, smooth=True),
               ("SOLID", "AV_Pillow", (0.9, 0.88, 0.82), 0.85, {"Sheen Weight": 0.6}), {}, {}),
    "JELLY": ("Jelly", "Wobbly strut softbody that bounces and jiggles", "SOFTBODY",
              dict(thickness=0.01, density=2.0, stretch=600.0, bend=0.05, strut_stiffness=250.0, use_pressure=False,
                   smooth=True, friction=0.4), ("DEFAULT", "SOFTBODY"), {}, {}),
    "WAX": ("Melting Wax", "Wax that softens and slumps as a melt front spreads through it", "SOFTBODY",
            dict(thickness=0.008, density=3.0, stretch=1500.0, bend=0.1, strut_stiffness=800.0, use_pressure=False,
                 smooth=True, friction=0.9, plastic_thr=0.02, effect="MELT", spread_speed=0.05, spread_noise=0.6,
                 noise_scale=6.0, spread_ramp=1.2, melt_softness=5000.0, melt_flow=5.0, **_SEED),
            ("SPREAD", "AV_Wax", (0.85, 0.75, 0.55), "MELT", 0.45), {}, {}),
    "HAIR": ("Hair", "Edges become strands (pin the roots with a vertex group)", "HAIR",
             dict(thickness=0.003, density=0.002, stretch=400.0, bend=0.02, self_collision=False, friction=0.2),
             ("DEFAULT", "HAIR"), {}, {}),
    "SAND": ("Dry Sand", "Fills the object with dry sand that collapses into a pile", "GRAINS",
             dict(thickness=0.014, density=1600.0, friction=0.9), ("DEFAULT", "GRAINS"), {}, {}),
    "WET_SAND": ("Wet Sand", "Clumpy, glued sand that holds its shape and crumbles on impact", "GRAINS",
                 dict(thickness=0.0125, density=1800.0, friction=0.9, cohesion=0.35, use_glue=True,
                      glue_stiffness=4000.0, glue_strength=0.25),
                 ("SOLID", "AV_WetSand_Solid", (0.55, 0.42, 0.26), 0.9, {}), {}, {}),
    "CRUMBLE": ("Crumble Apart", "Glued loose parts that crack apart from a spreading front", "RIGID",
                dict(thickness=0.01, density=1800.0, friction=0.7, use_glue=True, glue_stiffness=20000.0,
                     glue_strength=0.0, glue_distance=0.02, self_collision=True, effect="CRACK", spread_speed=0.5,
                     spread_noise=0.7, noise_scale=3.0, spread_ramp=0.1, crack_at=0.05, hold=True,
                     **dict(_SEED, spread_start=1)),
                ("SPREAD", "AV_Crumble", (0.5, 0.48, 0.45), "CRACK", 0.85), {}, {}),
    "BURN": ("Burning Cloth", "Cloth that burns away from a glowing ember front", "CLOTH",
             dict(thickness=0.006, density=0.12, stretch=3000.0, bend=0.02, self_collision=False, effect="BURN",
                  spread_speed=0.16, spread_noise=0.75, noise_scale=5.0, spread_ramp=0.8, **_SEED),
             ("SPREAD", "AV_Burn", (0.85, 0.8, 0.7), "BURN", 0.8), {}, {}),
    "SHRINK_WRAP": ("Shrink Wrap", "Plastic film that drapes, then shrinks tight over what is under it", "CLOTH",
                    dict(thickness=0.006, density=0.08, stretch=4000.0, bend=0.004, compress=0.2, friction=0.9,
                         self_collision=True, render_thickness=0.002, smooth=True),
                    ("SOLID", "AV_Wrap", (0.85, 0.9, 0.95), 0.08, {"Transmission Weight": 0.85, "Coat Weight": 0.5}),
                    {"rest_scale": [(0, 1.0), (15, 1.0), (100, 0.6)]}, {}),
    "GOO": ("Goo", "Thick, sticky slime (viscous fluid with surface tension)", "FLUID",
            dict(thickness=0.018, density=400.0, viscosity=0.55, surface_tension=0.3, friction=0.5),
            ("SOLID", "AV_Goo", (0.95, 0.25, 0.55), 0.15, {"Subsurface Weight": 0.5, "Coat Weight": 0.6}), {}, {}),
    "WATER": ("Water", "Fills the object with runny position-based water", "FLUID",
              dict(thickness=0.012, density=1000.0, viscosity=0.02, surface_tension=0.08),
              ("DEFAULT", "FLUID"), {}, {}),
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


def _empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), kind="PLAIN_AXES", size=0.2):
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


def _sphere(name, r, coll, subdiv=3, **kw):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    return _obj(name, bm, coll, smooth=True, **kw)


def _cyl(name, r1, r2, depth, coll, segments=32, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=r1, radius2=r2, depth=depth)
    bmesh.ops.translate(bm, vec=(0, 0, depth / 2), verts=bm.verts)
    return _obj(name, bm, coll, smooth=True, **kw)


def _monkey(name, size, coll, **kw):
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bmesh.ops.scale(bm, vec=(size / 2,) * 3, verts=bm.verts)
    return _obj(name, bm, coll, smooth=True, **kw)


def _grid(name, sx, sy, nx, ny, coll, groups=None, vertical=False, seed=1, **kw):
    """Triangulated cloth sheet with random diagonals (ragged tears), UVs and weight-function vertex groups.
    Local plane XY (or XZ when vertical, v running up). groups: {name: f(u, v) -> weight}."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    vs = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            u, v = i / nx, j / ny
            x, y = (u - 0.5) * sx, (v - 0.5) * sy
            vs.append(bm.verts.new((x, 0.0, y) if vertical else (x, y, 0.0)))
    bm.verts.ensure_lookup_table()

    def add(a, b, c):
        f = bm.faces.new((vs[a], vs[b], vs[c]))
        for lp in f.loops:
            k = lp.vert.index
            lp[uvl].uv = ((k % (nx + 1)) / nx, (k // (nx + 1)) / ny)

    for j in range(ny):
        for i in range(nx):
            a, b = j * (nx + 1) + i, j * (nx + 1) + i + 1
            c, d = b + nx + 1, a + nx + 1
            if rnd.random() < 0.5:
                add(a, b, c), add(a, c, d)
            else:
                add(a, b, d), add(b, c, d)
    if vertical:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    ob = _obj(name, bm, coll, smooth=True, **kw)
    for gname, fn in (groups or {}).items():
        g = ob.vertex_groups.new(name=gname)
        for k in range(len(ob.data.vertices)):
            u, v = (k % (nx + 1)) / nx, (k // (nx + 1)) / ny
            wv = float(fn(u, v))
            if wv > 0:
                g.add([k], min(1.0, wv), "REPLACE")
    return ob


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


def _keys(ob, path, fv, interp="BEZIER"):
    for fr, val in fv:
        setattr(ob, path, val)
        ob.keyframe_insert(path, frame=fr)
    ad = ob.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            for fc in strip.channelbag(ad.action_slot).fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = interp


def _parent(child, parent):
    child.parent = parent
    child.matrix_parent_inverse.identity()
    return child


def _stage(scene, coll, target, cam, lens=35, ground=True, ground_size=30, sky=(0.3, 0.35, 0.42)):
    if ground:
        g = _box("AV_Ground", (ground_size, ground_size, 0.02), coll, loc=(target[0], target[1], -0.011))
        g.data.materials.append(_mat("AV_Floor", (0.25, 0.26, 0.27), 0.7))
    cd = bpy.data.cameras.new("AV_Camera")
    cd.lens = lens
    c = bpy.data.objects.new("AV_Camera", cd)
    coll.objects.link(c)
    c.location = Vector(cam)
    c.rotation_euler = (Vector(target) - c.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = c
    d = (Vector(cam) - Vector(target)).length
    for name, off, e in (("AV_Key", (0.6, -0.8, 1.0), 500), ("AV_Rim", (-0.8, 0.9, 0.7), 300)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = e * (d / 6) ** 2
        ld.size = d / 2
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(target) + Vector(off) * d * 0.8
        lo.rotation_euler = (Vector(target) - lo.location).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AV_World")
    w = scene.world
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (*sky, 1)
        bg.inputs[1].default_value = 1.0


def _set(pg, **kw):
    for k, v in kw.items():
        setattr(pg, k, v)
    return pg




def _vobj(s, ob, kind, **kw):
    it = s.objects.add()
    it.name, it.object, it.kind = ob.name, ob, kind
    return _set(it, **kw)


def _collider(s, ob, **kw):
    c = s.colliders.add()
    c.name, c.object = ob.name, ob
    return _set(c, **kw)


def _handle(s, target, group, driver, release=0):
    h = s.handles.add()
    h.name, h.target, h.group, h.object, h.release = group, target, group, driver, release
    return h


def _subcube(name, size, coll, cuts=6, **kw):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    return _obj(name, bm, coll, smooth=True, **kw)


def _castle(coll):
    bm = bmesh.new()

    def box(c, s):
        g = bmesh.ops.create_cube(bm, size=1.0)["verts"]
        bmesh.ops.scale(bm, vec=s, verts=g)
        bmesh.ops.translate(bm, vec=c, verts=g)

    def cyl(c, r, h):
        g = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=r, radius2=r, depth=h)["verts"]
        bmesh.ops.translate(bm, vec=c, verts=g)

    box((0, 0, 0.15), (0.8, 0.8, 0.3))
    for x in (-0.3, 0.3):
        for y in (-0.3, 0.3):
            cyl((x, y, 0.3 + 0.2 + 0.001), 0.1, 0.4)
    box((0, 0, 0.3 + 0.12 + 0.001), (0.3, 0.3, 0.24))
    return _obj("SandCastle", bm, coll)


def _hair_mesh(name, head_r, coll, n=360, segs=12, length=0.35, seed=3):
    rnd = random.Random(seed)
    bm = bmesh.new()
    roots = []
    for i in range(n):
        while True:
            v = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-0.2, 1)))
            if 0.2 < v.length <= 1 and v.z > -0.1 and v.y < 0.55:
                break
        d = v.normalized()
        p0 = d * head_r
        prev = None
        for k in range(segs + 1):
            p = p0 + d * (length * k / segs) * 0.25 + Vector((0, 0, -length * k / segs)) * (0.75 + 0.25 * d.z)
            p += d * 0.003 * k
            vv = bm.verts.new(p)
            if k == 0:
                roots.append(vv)
            if prev is not None:
                bm.edges.new((prev, vv))
            prev = vv
    bm.verts.index_update()
    ob = _obj(name, bm, coll)
    g = ob.vertex_groups.new(name="Root")
    g.add([v.index for v in ob.data.vertices if v.index % (segs + 1) == 0], 1.0, "REPLACE")
    return ob


def _tube(name, r, h, coll, segs=16, rings=24, groups=None, **kw):
    """Closed, triangulated tube along local +Z (base at z = 0) with fan caps.
    groups: {name: f(z01) -> weight} evaluated on the normalised height."""
    bm = bmesh.new()
    ring = []
    for j in range(rings + 1):
        z = h * j / rings
        ring.append([bm.verts.new((r * math.cos(2 * math.pi * i / segs), r * math.sin(2 * math.pi * i / segs), z))
                     for i in range(segs)])
    for j in range(rings):
        for i in range(segs):
            a, b = ring[j][i], ring[j][(i + 1) % segs]
            c, d = ring[j + 1][(i + 1) % segs], ring[j + 1][i]
            bm.faces.new((a, b, c))
            bm.faces.new((a, c, d))
    for j, flip in ((0, True), (rings, False)):
        cen = bm.verts.new((0, 0, h * j / rings))
        for i in range(segs):
            vs = (ring[j][i], ring[j][(i + 1) % segs], cen)
            bm.faces.new(vs[::-1] if flip else vs)
    bm.normal_update()
    ob = _obj(name, bm, coll, smooth=True, **kw)
    for gname, fn in (groups or {}).items():
        g = ob.vertex_groups.new(name=gname)
        for v in ob.data.vertices:
            wv = float(fn(v.co.z / h))
            if wv > 0:
                g.add([v.index], min(1.0, wv), "REPLACE")
    return ob


def _dish(bm, r, h, loc, segs=20):
    """Solid dish with triangle-fan caps (centre points so cloth can't slip through), subdivided for density."""
    g = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=segs, radius1=r, radius2=r * 1.08,
                              depth=h)["verts"]
    bmesh.ops.translate(bm, vec=Vector(loc) + Vector((0, 0, h / 2)), verts=g)
    faces = list({f for v in g for f in v.link_faces})
    edges = list({e for f in faces for e in f.edges})
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)


# --------------------------------------------------------------------------- build

def build(context, pid):
    from . import bake, materials as M
    scene = context.scene
    s = scene.aether_weaver
    bake.clear(scene)
    for name in [c.name for c in scene.collection.children if c.name.startswith("AV_")]:
        _purge(name)
    coll = bpy.data.collections.new("AV_" + PRESETS[pid][0].replace(" ", ""))
    scene.collection.children.link(coll)
    s.preset = pid
    s.objects.clear()
    s.handles.clear()
    s.colliders.clear()
    for k in ("gravity", "damping", "use_ground", "ground_height", "ground_friction", "use_wind", "wind_vector",
              "wind_speed", "gust", "gust_freq", "air_drag", "air_lift", "substeps", "iterations", "thickness",
              "max_breaks", "turbulence", "turb_scale", "turb_speed", "attract_strength", "attract_radius",
              "attract_swirl", "time_scale", "sleep", "preroll", "drape_rest"):
        s.property_unset(k)
    s.attractor = None

    def anim(it, prop, keys):
        i = list(s.objects).index(it)
        for fr, v in keys:
            setattr(it, prop, v)
            scene.keyframe_insert(f'aether_weaver.objects[{i}].{prop}', frame=fr)
    s.frame_start = 1
    fe = 120

    if pid == "SAND_DUMP":
        mk = _monkey("Suzanne", 0.7, coll, loc=(0, 0, 0.32), rot=(math.radians(-20), 0, 0))
        mk.data.materials.append(M.solid("AV_Stone", (0.35, 0.33, 0.31), 0.7))
        blk = _box("SandBlock", (0.6, 0.6, 0.8), coll, loc=(0.05, -0.05, 1.25))
        blk.data.materials.append(M.default("GRAINS"))
        _vobj(s, blk, "GRAINS", thickness=0.014, density=1600.0, friction=0.9)
        _collider(s, mk, friction=0.8)
        s.ground_friction = 1.0
        s.substeps, s.iterations = 4, 10
        _stage(scene, coll, (0, 0, 0.4), (2.2, -2.8, 1.5), lens=40)

    elif pid == "SAND_CASTLE":
        fe = 150
        cs = _castle(coll)
        cs.data.materials.append(M.spread_material("AV_WetSand", (0.55, 0.42, 0.26), "CRACK", 0.9))
        flame = _empty("CrackOrigin", coll, loc=(0.3, -0.3, 0.72), kind="SPHERE", size=0.05)
        _vobj(s, cs, "GRAINS", thickness=0.0125, density=1800.0, friction=0.9, cohesion=0.35, use_glue=True,
              glue_stiffness=4000.0, glue_strength=0.25, use_spread=True, effect="CRACK", seed_object=flame,
              seed_radius=0.08, spread_start=15, spread_speed=0.4, spread_noise=0.7, noise_scale=8.0,
              spread_ramp=0.3, crack_at=0.2)
        s.ground_friction = 1.0
        s.substeps, s.iterations = 4, 10
        _stage(scene, coll, (0, 0, 0.35), (1.7, -2.3, 1.2), lens=40)

    elif pid == "SAND_HAMMOCK":
        fe = 140
        for x in (-1.15, 1.15):
            post = _cyl(f"Post{x:+.0f}", 0.04, 0.04, 1.4, coll, loc=(x, 0, 0))
            post.data.materials.append(M.solid("AV_Wood", (0.3, 0.17, 0.08), 0.6))
        ham = _grid("Hammock", 2.2, 1.0, 66, 30, coll, groups={"Ends": lambda u, v: 1.0 if u < 0.01 or u > 0.99 else 0.0},
                    loc=(0, 0, 1.2))
        ham.data.materials.append(M.default("CLOTH"))
        _vobj(s, ham, "CLOTH", thickness=0.012, density=3.0, stretch=40000.0, bend=0.3, pin_group="Ends",
              self_collision=False)
        blk = _box("Sand", (0.4, 0.3, 0.3), coll, loc=(0.1, 0, 1.55))
        blk.data.materials.append(M.default("GRAINS"))
        _vobj(s, blk, "GRAINS", thickness=0.018, density=300.0, friction=0.8)
        s.substeps, s.iterations = 8, 20
        _stage(scene, coll, (0, 0, 1.0), (1.8, -3.6, 2.0), lens=35)

    elif pid == "BALLOON_POP":
        fe = 140
        b = _sphere("Balloon", 0.25, coll, subdiv=4, loc=(0, 0, 0.6))
        b.scale = (1.0, 1.0, 0.45)
        bpy.context.view_layer.update()
        b.data.transform(b.matrix_basis)
        b.matrix_basis.identity()
        b.location = (0, 0, 0.6)
        b.data.materials.append(M.default("BALLOON"))
        knot = b.vertex_groups.new(name="Knot")
        zmin = min(v.co.z for v in b.data.vertices)
        knot.add([v.index for v in b.data.vertices if v.co.z < zmin + 0.01], 1.0, "REPLACE")
        it = _vobj(s, b, "BALLOON", thickness=0.006, density=0.3, stretch=120.0, bend=0.002, compress=1.0,
                   use_tear=True, tear_strain=1.6, tear_var=0.3, use_pressure=True, self_collision=False,
                   pin_group="Knot")
        s.max_breaks = 400
        for fr, v in ((1, 1.0), (110, 9.0)):
            it.inflation = v
            scene.keyframe_insert(f'aether_weaver.objects[{len(s.objects) - 1}].inflation', frame=fr)
        _stage(scene, coll, (0, 0, 0.75), (1.8, -2.8, 1.1), lens=40)

    elif pid == "PILLOWS":
        for i in range(4):
            p = _subcube(f"Pillow{i}", (0.6, 0.4, 0.12), coll, cuts=7, loc=(0.05 * i, 0.03 * (i % 2), 0.35 + 0.3 * i),
                         rot=(0, 0, math.radians(17 * i)))
            p.data.materials.append(M.solid(f"AV_Pillow{i}", [(0.9, 0.88, 0.82), (0.5, 0.6, 0.75),
                                                              (0.75, 0.5, 0.45), (0.6, 0.7, 0.55)][i], 0.85,
                                            **{"Sheen Weight": 0.6}))
            _vobj(s, p, "BALLOON", thickness=0.01, density=0.3, stretch=2500.0, bend=0.02, inflation=1.35,
                  use_pressure=True, self_collision=False, smooth=True)
        _stage(scene, coll, (0, 0, 0.3), (1.6, -2.2, 1.3), lens=40)

    elif pid == "JELLY":
        fe = 150
        for i in range(4):
            st = _box(f"Step{i}", (1.0, 0.5, 0.25 * (4 - i)), coll, loc=(0, 0.5 * i - 0.75, 0.125 * (4 - i)))
            st.data.materials.append(M.solid("AV_Stone", (0.35, 0.33, 0.31), 0.7))
            _collider(s, st, friction=0.4)
        mk = _monkey("Jelly", 0.5, coll, loc=(0, -0.8, 1.6), rot=(math.radians(-30), 0, 0))
        mk.data.materials.append(M.default("SOFTBODY"))
        _vobj(s, mk, "SOFTBODY", thickness=0.01, density=2.0, stretch=600.0, bend=0.05, strut_stiffness=250.0,
              use_pressure=False, smooth=True, friction=0.4)
        back = _box("Wall", (1.4, 0.2, 1.0), coll, loc=(0, 1.6, 0.5))
        back.data.materials.append(M.solid("AV_Stone", (0.35, 0.33, 0.31), 0.7))
        _collider(s, back, friction=0.4)
        s.gravity = (0, 1.5, -9.81)
        _stage(scene, coll, (0, 0.4, 0.5), (3.0, -1.6, 1.8), lens=35)

    elif pid == "HAIR":
        fe = 150
        head = _sphere("Head", 0.12, coll, subdiv=3, loc=(0, 0, 1.4))
        head.data.materials.append(M.solid("AV_Skin", (0.8, 0.6, 0.5), 0.5, **{"Subsurface Weight": 0.3}))
        _keys(head, "rotation_euler", [(1, (0, 0, 0)), (30, (0, 0, math.radians(70))), (60, (0, 0, math.radians(-60))),
                                        (85, (math.radians(25), 0, 0)), (115, (0, 0, 0))])
        hair = _parent(_hair_mesh("Hair", 0.12, coll), head)
        hair.data.materials.append(M.default("HAIR"))
        _vobj(s, hair, "HAIR", thickness=0.003, density=0.002, stretch=400.0, bend=0.02, pin_group="Root",
              self_collision=False, friction=0.2)
        _collider(s, head, friction=0.2, thickness=0.004)
        s.use_ground = False
        s.damping = 0.6
        _stage(scene, coll, (0, 0, 1.3), (0.9, -1.4, 1.5), lens=45)

    elif pid == "WAX_MELT":
        fe = 180
        plate = _cyl("Plate", 0.45, 0.45, 0.03, coll)
        plate.data.materials.append(M.solid("AV_Plate", (0.85, 0.85, 0.85), 0.2))
        mk = _monkey("Wax", 0.6, coll, loc=(0, 0, 0.36), rot=(math.radians(-15), 0, 0))
        mk.data.materials.append(M.spread_material("AV_Wax", (0.85, 0.75, 0.55), "MELT", 0.45))
        heat = _empty("Heat", coll, loc=(0, -0.05, 0.75), kind="SPHERE", size=0.06)
        _keys(heat, "location", [(1, (0, -0.05, 0.75)), (60, (0, -0.05, 0.6)), (180, (0, -0.05, 0.3))])
        _vobj(s, mk, "SOFTBODY", thickness=0.008, density=3.0, stretch=1500.0, bend=0.1, strut_stiffness=800.0,
              use_pressure=False, smooth=True, friction=0.9, plastic_thr=0.02, plastic_rate=0.0,
              use_spread=True, effect="MELT", seed_object=heat, seed_radius=0.12, spread_start=10,
              spread_speed=0.05, spread_noise=0.6, noise_scale=6.0, spread_ramp=1.2, melt_softness=5000.0,
              melt_flow=5.0)
        _collider(s, plate, friction=0.9)
        _stage(scene, coll, (0, 0, 0.3), (1.2, -1.6, 0.9), lens=40)

    elif pid == "CRUMBLE_WALL":
        fe = 150
        bm = bmesh.new()
        bw, bh, bd = 0.3, 0.15, 0.15
        for row in range(9):
            off = (row % 2) * bw / 2
            for col in range(-4, 5):
                x = col * bw + off
                if abs(x) > 1.35:
                    continue
                g = bmesh.ops.create_cube(bm, size=1.0)["verts"]
                bmesh.ops.scale(bm, vec=(bw * 0.995, bd, bh * 0.995), verts=g)
                bmesh.ops.translate(bm, vec=(x, 0, bh / 2 + row * bh), verts=g)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        wall = _obj("BrickWall", bm, coll)
        wall.data.materials.append(M.spread_material("AV_Brick", (0.55, 0.22, 0.14), "CRACK", 0.85))
        ball = _sphere("Cannonball", 0.18, coll, loc=(0.1, -3.0, 0.75))
        ball.data.materials.append(M.solid("AV_Iron", (0.06, 0.06, 0.06), 0.35, 1.0))
        _keys(ball, "location", [(10, (0.1, -3.0, 0.75)), (25, (0.1, 0.0, 0.72)), (60, (0.1, 2.0, 0.4))],
              interp="LINEAR")
        _vobj(s, wall, "RIGID", thickness=0.01, density=1800.0, friction=0.7, use_glue=True, glue_stiffness=20000.0,
              glue_strength=0.0, glue_distance=0.02, self_collision=True, use_spread=True, effect="CRACK",
              seed_object=ball, seed_radius=0.25, spread_start=1, spread_speed=0.5, spread_noise=0.7,
              noise_scale=3.0, spread_ramp=0.1, crack_at=0.05, hold=True)
        _collider(s, ball, friction=0.4)
        s.ground_friction = 0.9
        _stage(scene, coll, (0, 0, 0.6), (2.0, -4.2, 1.5), lens=35)

    elif pid == "CLOTH_BURN":
        fe = 160
        rod = _cyl("Rod", 0.015, 0.015, 1.8, coll, rot=(0, math.radians(90), 0), loc=(-0.9, 0, 2.02))
        rod.data.materials.append(M.solid("AV_Metal", (0.7, 0.7, 0.72), 0.3, 1.0))
        sheet = _grid("Sheet", 1.4, 1.8, 46, 60, coll, vertical=True, loc=(0, 0, 1.1),
                      groups={"Rod": lambda u, v: 1.0 if v > 0.99 else 0.0,
                              "Ignite": lambda u, v: 1.0 if math.hypot(u - 0.85, v - 0.05) < 0.04 else 0.0})
        sheet.data.materials.append(M.spread_material("AV_Burn", (0.85, 0.8, 0.7), "BURN", 0.8))
        _vobj(s, sheet, "CLOTH", thickness=0.006, density=0.12, stretch=3000.0, bend=0.02, pin_group="Rod",
              self_collision=False, use_spread=True, effect="BURN", seed_group="Ignite", spread_start=10,
              spread_speed=0.16, spread_noise=0.75, noise_scale=5.0, spread_ramp=0.8)
        s.use_wind, s.wind_vector, s.wind_speed, s.gust = True, (0.3, 1.0, 0.4), 1.5, 0.6
        _stage(scene, coll, (0, 0, 1.15), (0.5, -4.6, 1.4), lens=38, sky=(0.06, 0.07, 0.09))

    elif pid == "AIR_DANCER":
        fe = 160
        blower = _box("Blower", (0.5, 0.5, 0.35), coll, loc=(0, 0, 0.175))
        blower.data.materials.append(M.solid("AV_Blower", (0.1, 0.1, 0.12), 0.4))
        nylon = M.solid("AV_Nylon", (0.95, 0.25, 0.05), 0.35, **{"Sheen Weight": 0.4})
        body = _tube("Dancer", 0.16, 2.0, coll, segs=16, rings=32, loc=(0, 0, 0.351),
                     groups={"Base": lambda z: 1.0 if z < 0.01 else 0.0})
        body.data.materials.append(nylon)
        it = _vobj(s, body, "BALLOON", thickness=0.012, density=0.05, stretch=900.0, bend=0.002, compress=1.0,
                   use_pressure=True, pressure_stiffness=3.0, self_collision=False, pin_group="Base", friction=0.3,
                   shape_stiffness=0.02)
        anim(it, "inflation", [(1, 0.25), (45, 1.0)])
        for side in (-1, 1):
            arm = _tube(f"Arm{'L' if side < 0 else 'R'}", 0.065, 0.75, coll, segs=10, rings=14,
                        loc=(0.175 * side, 0, 1.95), rot=(0, math.radians(90 * side), 0),
                        groups={"Shoulder": lambda z: 1.0 if z < 0.08 else 0.0})
            arm.data.materials.append(nylon)
            a = _vobj(s, arm, "BALLOON", thickness=0.01, density=0.05, stretch=700.0, bend=0.001, compress=1.0,
                      use_pressure=True, pressure_stiffness=2.0, self_collision=False, friction=0.3,
                      stitch_object=body, stitch_group="Shoulder", stitch_distance=0.12, stitch_stiffness=4000.0)
            anim(a, "inflation", [(1, 0.25), (55, 1.0)])
        _collider(s, blower, friction=0.6)
        s.gravity = (0, 0, -2.0)
        s.turbulence, s.turb_scale, s.turb_speed = 30.0, 0.7, 2.5
        s.air_drag = 0.6
        s.substeps, s.iterations = 6, 14
        _stage(scene, coll, (0, 0, 1.3), (2.6, -4.4, 1.7), lens=35, sky=(0.42, 0.55, 0.72))

    elif pid == "SHRINK_WRAP":
        fe = 130
        ped = _box("Pedestal", (0.5, 0.5, 0.6), coll, loc=(0, 0, 0.3))
        ped.data.materials.append(M.solid("AV_Marble", (0.85, 0.84, 0.8), 0.3))
        mk = _monkey("Statue", 0.55, coll, loc=(0, 0, 0.84), rot=(math.radians(-10), 0, 0))
        mk.data.materials.append(M.solid("AV_Bronze", (0.55, 0.35, 0.15), 0.35, 1.0))
        film = _grid("Film", 1.7, 1.7, 56, 56, coll, loc=(0, 0, 1.35))
        film.data.materials.append(M.solid("AV_Wrap", (0.85, 0.9, 0.95), 0.08, **{"Transmission Weight": 0.85,
                                                                                    "Coat Weight": 0.5}))
        it = _vobj(s, film, "CLOTH", thickness=0.006, density=0.08, stretch=4000.0, bend=0.004, compress=0.2,
                   friction=0.9, self_collision=True, render_thickness=0.002, smooth=True)
        anim(it, "rest_scale", [(1, 1.0), (15, 1.0), (100, 0.6)])
        _collider(s, ped, friction=0.8, thickness=0.004)
        _collider(s, mk, friction=0.8, thickness=0.004)
        s.preroll = 40
        s.sleep = 0.01
        s.substeps, s.iterations = 6, 14
        _stage(scene, coll, (0, 0, 0.75), (2.0, -2.7, 1.6), lens=38)

    elif pid == "TABLECLOTH":
        fe = 90
        top = _box("TableTop", (1.2, 0.8, 0.06), coll, loc=(0, 0, 0.72))
        wood = M.solid("AV_Wood", (0.35, 0.2, 0.1), 0.5)
        top.data.materials.append(wood)
        for x in (-0.54, 0.54):
            for y in (-0.34, 0.34):
                leg = _box("Leg", (0.06, 0.06, 0.69), coll, loc=(x, y, 0.345))
                leg.data.materials.append(wood)
        cloth = _grid("Tablecloth", 1.7, 1.3, 51, 39, coll, loc=(0, 0, 0.77),
                      groups={"Pull": lambda u, v: 1.0 if v < 0.01 and 0.15 < u < 0.85 else 0.0})
        cloth.data.materials.append(M.solid("AV_Linen", (0.85, 0.12, 0.12), 0.8, **{"Sheen Weight": 0.5}))
        _vobj(s, cloth, "CLOTH", thickness=0.006, density=0.2, stretch=8000.0, bend=0.01, friction=0.03,
              self_collision=False)
        bm = bmesh.new()
        for x, y in ((-0.35, 0.1), (0.0, -0.05), (0.35, 0.12)):
            _dish(bm, 0.1, 0.02, (x, y, 0.79))
        for x, y in ((-0.2, -0.2), (0.2, -0.18), (0.15, 0.25)):
            _dish(bm, 0.035, 0.09, (x, y, 0.79), segs=12)
        dishes = _obj("Dishes", bm, coll, smooth=True)
        dishes.data.materials.append(M.solid("AV_China", (0.95, 0.95, 0.92), 0.15, **{"Coat Weight": 0.6}))
        _vobj(s, dishes, "RIGID", thickness=0.008, density=2400.0, friction=0.1, mass_scale=6.0, self_collision=True)
        yank = _empty("Yank", coll, loc=(0, -0.65, 0.77))
        _keys(yank, "location", [(1, (0, -0.65, 0.77)), (12, (0, -0.65, 0.77)), (19, (0, -2.6, 0.6))],
              interp="LINEAR")
        _handle(s, cloth, "Pull", yank, release=24)
        _collider(s, top, friction=0.3, thickness=0.004)
        s.preroll = 30
        s.substeps, s.iterations = 10, 12
        _stage(scene, coll, (0, 0, 0.7), (2.1, -2.4, 1.6), lens=38)

    elif pid == "GOO_TRAMPOLINE":
        fe = 130
        tramp = _grid("Trampoline", 1.6, 1.6, 48, 48, coll, loc=(0, 0, 0.6),
                      groups={"Rim": lambda u, v: 1.0 if min(u, v, 1 - u, 1 - v) < 0.01 else 0.0,
                              "Stiff": lambda u, v: min(1.0, 2.2 * math.hypot(u - 0.5, v - 0.5)) + 0.001})
        tramp.data.materials.append(M.solid("AV_TrampMat", (0.04, 0.1, 0.35), 0.55, **{"Sheen Weight": 0.3}))
        _vobj(s, tramp, "CLOTH", thickness=0.01, density=0.4, stretch=9000.0, bend=0.02, friction=0.6,
              self_collision=False, pin_group="Rim", stiff_group="Stiff", stiff_min=0.12, mass_scale=8.0)
        for x in (-0.8, 0.8):
            for y in (-0.8, 0.8):
                p = _cyl("Post", 0.025, 0.025, 0.6, coll, loc=(x, y, 0))
                p.data.materials.append(M.solid("AV_Steel", (0.6, 0.6, 0.62), 0.3, 1.0))
        for name, r, loc, col in (("GooPink", 0.2, (-0.05, 0.0, 1.05), (0.95, 0.25, 0.55)),
                                  ("GooGreen", 0.15, (0.22, 0.12, 1.5), (0.35, 0.9, 0.2))):
            g = _sphere(name, r, coll, subdiv=3, loc=loc)
            g.data.materials.append(M.solid(f"AV_{name}", col, 0.15, **{"Subsurface Weight": 0.5,
                                                                        "Coat Weight": 0.6}))
            _vobj(s, g, "FLUID", thickness=0.018, density=400.0, viscosity=0.55, surface_tension=0.3, friction=0.5)
        s.substeps, s.iterations = 10, 10
        _stage(scene, coll, (0, 0, 0.6), (2.1, -2.6, 1.6), lens=38)

    elif pid == "WATER_BALLOON":
        fe = 100
        bal = _sphere("WaterBalloon", 0.2, coll, subdiv=4, loc=(0, 0, 1.0))
        bal.data.materials.append(M.solid("AV_Latex", (0.15, 0.35, 0.95), 0.25, **{"Coat Weight": 0.6,
                                                                                     "Transmission Weight": 0.3}))
        _vobj(s, bal, "BALLOON", thickness=0.004, density=0.3, stretch=500.0, bend=0.001, compress=1.0,
              use_pressure=False, use_tear=True, tear_strain=0.5, tear_var=0.35, self_collision=False,
              mass_scale=15.0, friction=0.4)
        water = _sphere("Water", 0.16, coll, subdiv=3, loc=(0, 0, 1.0))
        water.data.materials.append(M.default("FLUID"))
        _vobj(s, water, "FLUID", thickness=0.012, density=1000.0, viscosity=0.02, surface_tension=0.08)
        spike = _cyl("Spike", 0.05, 0.0, 0.4, coll, segments=16, loc=(0.03, 0.02, 0))
        spike.data.materials.append(M.solid("AV_Steel", (0.6, 0.6, 0.62), 0.25, 1.0))
        _collider(s, spike, friction=0.3, thickness=0.002)
        _collider(s, spike, mode="CUT", thickness=0.004)
        s.max_breaks = 600
        s.substeps, s.iterations = 8, 12
        _stage(scene, coll, (0, 0, 0.4), (1.6, -2.4, 1.0), lens=40)

    s.frame_end = fe
    scene.frame_start, scene.frame_end = 1, fe
    scene.frame_set(1)
