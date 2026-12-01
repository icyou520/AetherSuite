"""Ready-made cloth setups (metres, seconds)."""

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

PRESETS = {
    "FLAG": ("Flag", "A cotton flag pinned to a pole ripples in gusty wind"),
    "STORM_SHRED": ("Storm Shred", "Hurricane gusts shred a flag into ribbons from its weak spots"),
    "TABLECLOTH": ("Tablecloth", "A tablecloth drops onto a table and folds over the edges (self collision)"),
    "SILK_DRAPE": ("Silk Drape", "Red silk falls over Suzanne on a pedestal"),
    "CAPE": ("Cape", "A cape pinned to running shoulders billows from the motion"),
    "CURTAIN_RIP": ("Curtain Rip", "Two hands grab a curtain and rip it apart down the middle"),
    "CANNONBALL": ("Cannonball", "A ball smashes through a stretched denim sheet and tears it open"),
    "BLADE_SLASH": ("Blade Slash", "A blade slices a hanging banner diagonally; the lower half falls"),
    "PAPER_TEAR": ("Paper Tear", "A sheet of paper is pulled apart from a notch, tearing raggedly"),
    "RUBBER_BURST": ("Rubber Burst", "A rising sphere stretches a rubber membrane until it bursts"),
}


# One-click fabrics for the user's own meshes (values in props.FABRICS, shaders in materials.LOOKS)
OBJECT_PRESETS = {
    "SILK": ("Silk", "Light, slippery and flowing (60 g/m²), satin sheen"),
    "COTTON": ("Cotton", "Everyday shirt cotton (150 g/m²) with soft folds"),
    "DENIM": ("Denim", "Heavy, stiff jeans fabric (400 g/m²) with chunky folds"),
    "LEATHER": ("Leather", "Thick, heavy leather (900 g/m²) that holds its shape"),
    "RUBBER": ("Rubber Sheet", "Very stretchy rubber membrane"),
    "PAPER": ("Paper", "Crisp paper that creases and tears"),
    "PLASTIC": ("Plastic Sheet", "Thin clear plastic film"),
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


def _fabric(ob, kind, color=None):
    from . import materials
    ob.data.materials.clear()
    ob.data.materials.append(materials.fabric_material(kind, color))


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
        g = _box("AC_Ground", (ground_size, ground_size, 0.02), coll, loc=(target[0], target[1], -0.011))
        g.data.materials.append(_mat("AC_Floor", (0.25, 0.26, 0.27), 0.7))
    cd = bpy.data.cameras.new("AC_Camera")
    cd.lens = lens
    c = bpy.data.objects.new("AC_Camera", cd)
    coll.objects.link(c)
    c.location = Vector(cam)
    c.rotation_euler = (Vector(target) - c.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = c
    d = (Vector(cam) - Vector(target)).length
    for name, off, e in (("AC_Key", (0.6, -0.8, 1.0), 500), ("AC_Rim", (-0.8, 0.9, 0.7), 300)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = e * (d / 6) ** 2
        ld.size = d / 2
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(target) + Vector(off) * d * 0.8
        lo.rotation_euler = (Vector(target) - lo.location).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(lo)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("AC_World")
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


def _cloth(s, ob, fabric, **kw):
    c = s.cloths.add()
    c.name, c.object = ob.name, ob
    c.fabric = fabric
    return _set(c, **kw)


def _handle(s, cloth, group, driver, release=0):
    h = s.handles.add()
    h.name, h.cloth, h.group, h.object, h.release = group, cloth, group, driver, release
    return h


def _collider(s, ob, **kw):
    c = s.colliders.add()
    c.name, c.object = ob.name, ob
    return _set(c, **kw)


def _spots(seed, n, r):
    rnd = random.Random(seed)
    pts = [(rnd.random(), rnd.random()) for _ in range(n)]
    return lambda u, v: max(max(0.0, 1.0 - math.hypot(u - a, v - b) / r) for a, b in pts)


# --------------------------------------------------------------------------- build

def build(context, pid):
    from . import bake
    scene = context.scene
    s = scene.aether_cloth
    bake.clear(scene)
    for name in [c.name for c in scene.collection.children if c.name.startswith("AC_")]:
        _purge(name)
    coll = bpy.data.collections.new("AC_" + PRESETS[pid][0].replace(" ", ""))
    scene.collection.children.link(coll)
    s.preset = pid
    s.cloths.clear()
    s.handles.clear()
    s.colliders.clear()
    for k in ("gravity", "damping", "use_ground", "ground_height", "ground_friction", "use_wind", "wind_object",
              "wind_vector", "wind_speed", "gust", "gust_freq", "air_drag", "air_lift", "substeps", "iterations",
              "thickness", "self_distance", "max_tears"):
        s.property_unset(k)
    s.frame_start = 1
    fe = 120

    if pid in ("FLAG", "STORM_SHRED"):
        fe = 150
        pole = _cyl("Pole", 0.04, 0.035, 4.2, coll)
        pole.data.materials.append(_mat("AC_Metal", (0.7, 0.7, 0.72), 0.3, 1.0))
        storm = pid == "STORM_SHRED"
        groups = {"Pole": lambda u, v: 1.0 if u < 0.01 else 0.0}
        if storm:
            groups["Weak"] = _spots(4, 7, 0.12)
        flag = _grid("Flag", 2.0, 1.2, 50, 30, coll, groups=groups, vertical=True, loc=(1.05, 0, 3.4))
        _fabric(flag, "COTTON", (0.7, 0.05, 0.05) if not storm else (0.12, 0.2, 0.45))
        _cloth(s, flag, "COTTON", pin_group="Pole", use_tear=storm, tear_strain=0.1, tear_var=0.5,
               weak_group="Weak" if storm else "", thickness=0.002)
        s.use_wind, s.wind_vector = True, (1.0, 0.35, 0.0)
        s.wind_speed, s.gust, s.gust_freq, s.air_drag, s.air_lift = (24.0, 0.8, 1.6, 0.6, 0.3) if storm else \
            (8.0, 0.5, 1.2, 0.6, 0.3)
        s.max_tears = 6
        s.substeps = 10
        if storm:
            for fr, v in ((1, 4.0), (90, 24.0)):
                s.wind_speed = v
                scene.keyframe_insert('aether_cloth.wind_speed', frame=fr)
        _collider(s, pole, friction=0.3)
        _stage(scene, coll, (1.2, 0, 3.0), (2.0, -7.5, 2.4), lens=40)

    elif pid == "TABLECLOTH":
        top = _box("TableTop", (1.6, 1.0, 0.06), coll, loc=(0, 0, 0.75))
        wood = _mat("AC_Wood", (0.3, 0.17, 0.08), 0.5)
        top.data.materials.append(wood)
        for i, (x, y) in enumerate(((-0.72, -0.42), (0.72, -0.42), (-0.72, 0.42), (0.72, 0.42))):
            leg = _box(f"Leg{i}", (0.06, 0.06, 0.72), coll, loc=(x, y, 0.36))
            leg.data.materials.append(wood)
        cl = _grid("Tablecloth", 2.4, 1.8, 64, 48, coll, loc=(0, 0, 1.0))
        _fabric(cl, "COTTON", (0.92, 0.9, 0.85))
        _cloth(s, cl, "COTTON", self_collision=True, thickness=0.002)
        _collider(s, top, friction=0.6)
        _stage(scene, coll, (0, 0, 0.6), (2.6, -3.4, 2.0), lens=35)

    elif pid == "SILK_DRAPE":
        fe = 150
        ped = _cyl("Pedestal", 0.45, 0.4, 0.9, coll)
        ped.data.materials.append(_mat("AC_Marble", (0.85, 0.85, 0.83), 0.25))
        mk = _monkey("Suzanne", 0.9, coll, loc=(0, 0, 1.3), rot=(math.radians(-10), 0, 0))
        mk.data.materials.append(_mat("AC_Bronze", (0.55, 0.35, 0.15), 0.3, 1.0))
        silk = _grid("Silk", 2.0, 2.0, 64, 64, coll, loc=(0, 0, 2.2), rot=(0, 0, math.radians(20)))
        _fabric(silk, "SILK")
        _cloth(s, silk, "SILK", self_collision=True, thickness=0.0015)
        _collider(s, mk, friction=0.4)
        _collider(s, ped, friction=0.4)
        _stage(scene, coll, (0, 0, 1.1), (2.6, -3.4, 2.1), lens=40)

    elif pid == "CAPE":
        fe = 150
        sh = _box("Shoulders", (0.5, 0.25, 0.12), coll, loc=(3, 0, 1.55))
        sh.data.materials.append(_mat("AC_Body", (0.15, 0.15, 0.17), 0.6))
        loc, rot = [], []
        for f in range(1, fe + 6, 5):
            th = 2 * math.pi * 1.3 * (f - 1) / fe
            loc.append((f, (3 * math.cos(th), 3 * math.sin(th), 1.55 + 0.04 * math.sin(f * 0.9))))
            rot.append((f, (0, 0, th)))
        _keys(sh, "location", loc)
        _keys(sh, "rotation_euler", rot)
        body = _parent(_cyl("Body", 0.2, 0.24, 1.45, coll, loc=(0, 0, -1.5)), sh)
        body.data.materials.append(_mat("AC_Body", (0.15, 0.15, 0.17), 0.6))
        head = _parent(_sphere("Head", 0.13, coll, loc=(0, 0, 0.25)), sh)
        head.data.materials.append(_mat("AC_Body", (0.15, 0.15, 0.17), 0.6))
        cape = _grid("Cape", 0.9, 1.35, 30, 44, coll, groups={"Collar": lambda u, v: 1.0 if v > 0.985 else 0.0},
                     vertical=True, loc=(3.0, -0.28, 0.9))
        _fabric(cape, "COTTON", (0.4, 0.03, 0.12))
        _cloth(s, cape, "DENIM", thickness=0.003, stretch=6000.0, bend=0.05, density=0.18)
        s.air_drag, s.air_lift = 0.9, 0.3
        _handle(s, cape, "Collar", sh)
        _collider(s, body, friction=0.2)
        _stage(scene, coll, (1.5, 0, 1.2), (9.0, -3.0, 3.0), lens=32)

    elif pid == "CURTAIN_RIP":
        rod = _cyl("Rod", 0.02, 0.02, 2.8, coll, rot=(0, math.radians(90), 0), loc=(-1.4, 0, 2.82))
        rod.data.materials.append(_mat("AC_Metal", (0.7, 0.7, 0.72), 0.3, 1.0))
        groups = {
            "Rod": lambda u, v: 1.0 if v > 0.99 else 0.0,
            "GripL": lambda u, v: 1.0 if 0.30 < u < 0.42 and 0.42 < v < 0.52 else 0.0,
            "GripR": lambda u, v: 1.0 if 0.58 < u < 0.70 and 0.42 < v < 0.52 else 0.0,
            "Seam": lambda u, v: max(0.0, 1.0 - abs(u - 0.5) / 0.04),
        }
        cur = _grid("Curtain", 2.4, 2.6, 56, 60, coll, groups=groups, vertical=True, loc=(0, 0, 1.5))
        _fabric(cur, "COTTON", (0.75, 0.62, 0.35))
        _cloth(s, cur, "COTTON", pin_group="Rod", use_tear=True, tear_strain=0.2, tear_var=0.4, weak_group="Seam",
               thickness=0.002)
        for side, sgn in (("GripL", -1), ("GripR", 1)):
            e = _empty(side, coll, loc=(0, 0, 0), kind="SPHERE", size=0.08)
            _keys(e, "location", [(15, (0, 0, 0)), (35, (sgn * 0.25, -0.35, -0.05)), (70, (sgn * 1.3, -0.6, -0.25))])
            _handle(s, cur, side, e, release=90)
        s.max_tears = 24
        _stage(scene, coll, (0, 0, 1.4), (0.6, -5.2, 1.6), lens=35)

    elif pid == "CANNONBALL":
        groups = {"Frame": lambda u, v: 1.0 if min(u, v, 1 - u, 1 - v) < 0.01 else 0.0}
        sheet = _grid("Sheet", 3.0, 3.0, 64, 64, coll, groups=groups, loc=(0, 0, 1.2))
        _fabric(sheet, "DENIM")
        _cloth(s, sheet, "DENIM", pin_group="Frame", use_tear=True, tear_strain=0.12, tear_var=0.5,
               thickness=0.003)
        ball = _sphere("Cannonball", 0.28, coll, loc=(0.2, 0.1, 4.0))
        ball.data.materials.append(_mat("AC_Iron", (0.08, 0.08, 0.08), 0.35, 1.0))
        _keys(ball, "location", [(10, (0.2, 0.1, 4.0)), (40, (0.2, 0.1, 0.28))], interp="LINEAR")
        _collider(s, ball, friction=0.3)
        s.max_tears = 40
        _stage(scene, coll, (0, 0, 1.0), (3.2, -4.6, 3.0), lens=35)

    elif pid == "BLADE_SLASH":
        rod = _cyl("Rod", 0.02, 0.02, 2.0, coll, rot=(0, math.radians(90), 0), loc=(-1.0, 0, 3.02))
        rod.data.materials.append(_mat("AC_Metal", (0.7, 0.7, 0.72), 0.3, 1.0))
        ban = _grid("Banner", 1.6, 2.4, 48, 72, coll, groups={"Rod": lambda u, v: 1.0 if v > 0.99 else 0.0},
                    vertical=True, loc=(0, 0, 1.8))
        _fabric(ban, "COTTON", (0.55, 0.06, 0.08))
        _cloth(s, ban, "COTTON", pin_group="Rod", thickness=0.002)
        blade = _box("Blade", (0.03, 1.2, 0.05), coll, loc=(-1.3, 0, 3.0), rot=(0, math.radians(-40), 0))
        blade.data.materials.append(_mat("AC_Steel", (0.85, 0.85, 0.88), 0.15, 1.0))
        _keys(blade, "location", [(20, (-1.3, 0, 3.0)), (30, (1.3, 0, 0.9))], interp="LINEAR")
        _collider(s, blade, mode="CUT", thickness=0.01)
        _stage(scene, coll, (0, 0, 1.6), (0.8, -5.0, 1.9), lens=35)

    elif pid == "PAPER_TEAR":
        fe = 100
        groups = {"HoldL": lambda u, v: 1.0 if 0.12 < u < 0.42 and v > 0.72 else 0.0,
                  "HoldR": lambda u, v: 1.0 if 0.58 < u < 0.88 and v > 0.72 else 0.0,
                  "Notch": lambda u, v: max(0.0, 1.0 - math.hypot((u - 0.5) / 0.03, (v - 1.0) / 0.12))}
        paper = _grid("Paper", 1.0, 0.7, 60, 42, coll, groups=groups, vertical=True, loc=(0, 0, 1.4), seed=7)
        _fabric(paper, "PAPER")
        _cloth(s, paper, "PAPER", use_tear=True, tear_strain=0.08, tear_var=0.4, weak_group="Notch",
               thickness=0.0008, smooth=False)
        for side, sgn in (("HoldL", -1), ("HoldR", 1)):
            pivot = (sgn * 0.23, 0, 1.6)
            e = _empty(side, coll, loc=pivot, kind="SPHERE", size=0.05)
            _keys(e, "location", [(15, pivot), (75, (pivot[0] + sgn * 0.12, sgn * 0.35, pivot[2] - 0.05))])
            _keys(e, "rotation_euler", [(15, (0, 0, 0)), (75, (0, sgn * math.radians(-20), sgn * math.radians(35)))])
            _handle(s, paper, side, e)
        s.iterations, s.substeps, s.max_tears = 16, 10, 6
        _stage(scene, coll, (0, 0, 1.35), (0.4, -2.4, 1.6), lens=40)

    elif pid == "RUBBER_BURST":
        groups = {"Frame": lambda u, v: 1.0 if min(u, v, 1 - u, 1 - v) < 0.01 else 0.0}
        mem = _grid("Membrane", 2.0, 2.0, 56, 56, coll, groups=groups, loc=(0, 0, 1.0))
        _fabric(mem, "RUBBER")
        _cloth(s, mem, "RUBBER", pin_group="Frame", use_tear=True, tear_strain=1.0, tear_var=0.3, thickness=0.004)
        ball = _sphere("Pusher", 0.35, coll, loc=(0, 0, 0.3))
        ball.data.materials.append(_mat("AC_Plastic", (0.9, 0.75, 0.1), 0.3))
        _keys(ball, "location", [(5, (0, 0, 0.3)), (100, (0, 0, 2.6))], interp="LINEAR")
        _collider(s, ball, friction=0.2)
        s.max_tears = 30
        _stage(scene, coll, (0, 0, 1.2), (2.8, -3.8, 2.6), lens=35)

    s.frame_end = fe
    scene.frame_start, scene.frame_end = 1, fe
    scene.frame_set(1)
