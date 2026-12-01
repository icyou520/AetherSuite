"""Scene helpers: shape library, clone material, hosts, effector stacks, falloff gizmos."""

import math

import bmesh
import bpy
from mathutils import Matrix

from . import cloners, effectors

VERSION = 4
LIB = "MG_Library"
MAT = "MG_Clone"
MAT_INNER = "MG_CloneInterior"
SHAPE_SETS = ("Cubes", "Spheres", "Mixed", "Petals", "Spikes", "Beams")


# --------------------------------------------------------------------------- node groups

def ensure_group(kind, effector=False):
    table = effectors.BUILDERS if effector else cloners.BUILDERS
    name = {
        False: {"GRID": "MG Grid Cloner", "LINEAR": "MG Linear Cloner", "RADIAL": "MG Radial Cloner",
                "OBJECT": "MG Object Cloner", "SPLINE": "MG Spline Cloner", "PARTICLES": "MG Particle Emitter",
                "TEXT": "MG Text Cloner", "FRACTURE": "MG Fracture Cloner"},
        True: {k: f"MG {k.title()} Effector" for k in effectors.BUILDERS},
    }[effector][kind]
    ng = bpy.data.node_groups.get(name)
    if ng is None or ng.get("mg_ver") != VERSION:
        ng = table[kind]()
        ng["mg_ver"] = VERSION
        ng["mg_kind"] = kind
        ng["mg_effector"] = effector
    return ng


def set_inputs(mod, **values):
    """Set modifier inputs by interface name (spaces/units in names are matched loosely)."""
    items = {i.name: i for i in mod.node_group.interface.items_tree
             if i.item_type == "SOCKET" and i.in_out == "INPUT"}
    norm = {k.split(" (")[0].lower().replace(" ", "_"): v for k, v in items.items()}
    for key, val in values.items():
        item = items.get(key) or norm.get(key.split(" (")[0].lower().replace(" ", "_"))
        if item is None:
            raise KeyError(f"{mod.node_group.name}: no input '{key}'")
        input_slot(mod, item).value = val


def input_slot(mod, item):
    """Blender 5.x exposes modifier inputs as properties.inputs.<identifier>.value."""
    return getattr(mod.properties.inputs, item.identifier)


def key_input_curve(host, mod, key, frames, values):
    """Bake a dense per-frame curve onto a modifier input (linear keys, written in bulk)."""
    key_input(host, mod, key, [(frames[0], float(values[0]))], "LINEAR")
    item = next(i for i in mod.node_group.interface.items_tree
                if i.item_type == "SOCKET" and i.in_out == "INPUT"
                and i.name.split(" (")[0].lower() == key.split(" (")[0].lower())
    path = input_slot(mod, item).path_from_id("value")
    ad = host.animation_data
    fc = next(fc for layer in ad.action.layers for strip in layer.strips
              for fc in strip.channelbag(ad.action_slot).fcurves if fc.data_path == path)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    co = [c for f, v in zip(frames, values) for c in (float(f), float(v))]
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", [1] * len(frames))
    fc.update()


def key_input(host, mod, key, frames_values, interpolation="CONSTANT"):
    """Keyframe a modifier input by interface name, e.g. a particle Rate burst."""
    for fr, val in frames_values:
        set_inputs(mod, **{key: val})
        item = next(i for i in mod.node_group.interface.items_tree
                    if i.item_type == "SOCKET" and i.in_out == "INPUT"
                    and i.name.split(" (")[0].lower() == key.split(" (")[0].lower())
        path = input_slot(mod, item).path_from_id("value")
        host.keyframe_insert(path, frame=fr)
    ad = host.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            for fc in strip.channelbag(ad.action_slot).fcurves:
                if fc.data_path.startswith(f'modifiers["{mod.name}"]'):
                    for k in fc.keyframe_points:
                        k.interpolation = interpolation


# --------------------------------------------------------------------------- library

def _material():
    mat = bpy.data.materials.get(MAT)
    if mat is not None and mat.get("mg_ver") == VERSION:
        return mat
    if mat is None:
        mat = bpy.data.materials.new(MAT)
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    mat["mg_ver"] = VERSION
    nt = mat.node_tree
    for nd in [nd for nd in nt.nodes if nd.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL")]:
        nt.nodes.remove(nd)
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    col = nt.nodes.new("ShaderNodeAttribute")
    col.attribute_type = "INSTANCER"
    col.attribute_name = "mg_color"
    rnd = nt.nodes.new("ShaderNodeAttribute")
    rnd.attribute_type = "INSTANCER"
    rnd.attribute_name = "mg_rand"
    rough = nt.nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = 0.22
    rough.inputs["To Max"].default_value = 0.45
    nt.links.new(rnd.outputs["Fac"], rough.inputs["Value"])
    nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(rough.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.25
    glow = nt.nodes.new("ShaderNodeAttribute")
    glow.attribute_type = "INSTANCER"
    glow.attribute_name = "mg_glow"
    nt.links.new(col.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(glow.outputs["Fac"], bsdf.inputs["Emission Strength"])
    return mat


def interior_material():
    """Cut faces of fracture pieces: darker, rougher clone colour; emits Core Color × Core Glow plus the clone glow."""
    mat = bpy.data.materials.get(MAT_INNER)
    if mat is not None and mat.get("mg_ver") == VERSION:
        return mat
    if mat is None:
        mat = bpy.data.materials.new(MAT_INNER)
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    mat["mg_ver"] = VERSION
    nt = mat.node_tree
    for nd in [nd for nd in nt.nodes if nd.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL")]:
        nt.nodes.remove(nd)
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def inst_attr(name):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = "INSTANCER"
        a.attribute_name = name
        return a

    def color_mix(blend, a, b):
        m = nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = blend
        m.inputs["Factor"].default_value = 1.0
        ins = [s for s in m.inputs if s.type == "RGBA"]  # Mix has float/vector/colour twins of A and B
        for sock, v in zip(ins, (a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, sock)
            else:
                sock.default_value = v
        return next(s for s in m.outputs if s.type == "RGBA")

    col = inst_attr("mg_color").outputs["Color"]
    nt.links.new(color_mix("MULTIPLY", col, (0.35, 0.33, 0.32, 1.0)), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    glow, core, core_col = inst_attr("mg_glow"), inst_attr("mg_core"), inst_attr("mg_core_col")
    hot = color_mix("MULTIPLY", core_col.outputs["Color"], core.outputs["Fac"])
    lit = color_mix("MULTIPLY", col, glow.outputs["Fac"])
    nt.links.new(color_mix("ADD", hot, lit), bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def _shape(name, build, smooth=True, bevel=0.0):
    ob = bpy.data.objects.get(name)
    if ob is not None:
        return ob
    bm = bmesh.new()
    build(bm)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    me.materials.append(_material())
    ob = bpy.data.objects.new(name, me)
    if bevel > 0.0:
        mod = ob.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.limit_method = "ANGLE"
    return ob


def library(scene):
    root = bpy.data.collections.get(LIB)
    if root is None:
        root = bpy.data.collections.new(LIB)
    if root.name not in scene.collection.children:
        scene.collection.children.link(root)
    _material()
    cube = _shape("MG_Cube", lambda bm: bmesh.ops.create_cube(bm, size=0.1), bevel=0.01)
    sphere = _shape("MG_Sphere", lambda bm: bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=0.05))
    puck = _shape("MG_Puck", lambda bm: bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.05,
                                                               radius2=0.05, depth=0.04), bevel=0.006)

    def torus(bm):
        major, minor = 0.04, 0.016
        ring = []
        for i in range(24):
            a = 2 * math.pi * i / 24
            row = []
            for j in range(12):
                b = 2 * math.pi * j / 12
                r = major + minor * math.cos(b)
                row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), minor * math.sin(b))))
            ring.append(row)
        for i in range(24):
            for j in range(12):
                bm.faces.new((ring[i][j], ring[(i + 1) % 24][j], ring[(i + 1) % 24][(j + 1) % 12],
                              ring[i][(j + 1) % 12]))

    tor = _shape("MG_Torus", torus)

    def petal(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=0.5)
        bmesh.ops.scale(bm, vec=(0.2, 0.07, 0.012), verts=bm.verts)
        bmesh.ops.translate(bm, vec=(0.1, 0, 0), verts=bm.verts)

    pet = _shape("MG_Petal", petal)

    def spike(bm):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.018, radius2=0.0, depth=0.12)
        bmesh.ops.translate(bm, vec=(0, 0, 0.06), verts=bm.verts)

    spk = _shape("MG_Spike", spike)

    def beam(bm):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.004, radius2=0.004, depth=1.0)
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0),
                         matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
        bmesh.ops.translate(bm, vec=(0.5, 0, 0), verts=bm.verts)

    bm_ = _shape("MG_Beam", beam)
    sets = {"Cubes": [cube], "Spheres": [sphere], "Mixed": [cube, sphere, puck, tor],
            "Petals": [pet], "Spikes": [spk], "Beams": [bm_]}
    out = {}
    for key, objs in sets.items():
        c = bpy.data.collections.get(f"MG_Shapes_{key}") or bpy.data.collections.new(f"MG_Shapes_{key}")
        if c.name not in root.children:
            root.children.link(c)
        for o in objs:
            if o.name not in c.objects:
                c.objects.link(o)
        out[key] = c
    lc = _find_layer_collection(bpy.context.view_layer.layer_collection, LIB)
    if lc is not None:
        lc.exclude = True
    return out


def default_font():
    return bpy.data.fonts.get("Bfont Regular") or bpy.data.fonts.load("<builtin>", check_existing=True)


def _find_layer_collection(lc, name):
    if lc.collection.name == name:
        return lc
    for ch in lc.children:
        r = _find_layer_collection(ch, name)
        if r is not None:
            return r
    return None


# --------------------------------------------------------------------------- hosts & stacks

def new_host(scene, name, coll=None):
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    (coll or scene.collection).objects.link(ob)
    ob["mg_host"] = True
    return ob


def add_cloner(host, kind, shapes, **values):
    ng = ensure_group(kind)
    mod = host.modifiers.new(ng.name.replace("MG ", ""), "NODES")
    mod.node_group = ng
    if shapes is not None:
        values["Shapes"] = shapes
    set_inputs(mod, **values)
    return mod


def add_effector(host, kind, **values):
    ng = ensure_group(kind, effector=True)
    mod = host.modifiers.new(ng.name.replace("MG ", ""), "NODES")
    mod.node_group = ng
    if values:
        set_inputs(mod, **values)
    return mod


SHAPE_DISPLAY = {0: "SPHERE", 1: "CUBE", 2: "SINGLE_ARROW"}


def add_falloff(host, mod, shape=0, radius=1.0, location=None, coll=None, name=None):
    e = bpy.data.objects.new(name or f"{host.name}_{mod.name}_Falloff", None)
    e.empty_display_type = SHAPE_DISPLAY.get(shape, "SPHERE")
    e.empty_display_size = 1.0
    e.scale = (radius, radius, radius)
    e.location = location if location is not None else host.location
    (coll or host.users_collection[0]).objects.link(e)
    e.hide_render = True
    e["mg_gizmo"] = True
    set_inputs(mod, **{"Use Falloff": True, "Falloff": e, "Falloff Shape": shape})
    return e


def is_mg(mod):
    return mod.type == "NODES" and mod.node_group is not None and mod.node_group.get("mg_ver") is not None


def clear_all():
    """Delete every Aether Motion host, gizmo, preset/library collection and the data only they used.
    Objects that were fractured are unhidden. Returns the number of objects removed."""
    colls = [c for c in bpy.data.collections if c.name.startswith("MG_")]
    objs = {o for o in bpy.data.objects if o.get("mg_host") or o.get("mg_gizmo")}
    for c in colls:
        objs.update(c.all_objects)
    for o in bpy.data.objects:
        if o.get("mg_fractured") and o not in objs:
            o.hide_viewport = o.hide_render = False
            del o["mg_fractured"]
    data = {o.data for o in objs if o.data is not None}
    n = len(objs)
    bpy.data.batch_remove(list(objs))
    bpy.data.batch_remove(colls)
    data = [d for d in data if d.users == 0]
    groups = [ng for ng in bpy.data.node_groups if ng.get("mg_ver") is not None and ng.users == 0]
    images = [im for im in bpy.data.images if im.name.startswith(("MG_Audio_", "MG_Image_"))]
    bpy.data.batch_remove(data + groups + images)
    bpy.data.batch_remove([m for m in bpy.data.materials if m.name.startswith("MG_") and m.users == 0])
    return n
