"""Sim Bridge: freeze any Aether simulation output into a plain mesh and hand it to another Aether tool."""

import math
import os

import bmesh
import bpy

from . import ui_icon
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from mathutils import Vector

COLL = "Aether Bridge"
MOD = "Aether Bridge"

# id, label, description, icon, scene settings that must exist
SOURCES = (
    ("FLUIDS", "Fluids: Liquid", "The liquid surface from Aether Fluids", "MOD_OCEAN", "aether_fluids"),
    ("SMOKE", "Smoke: Volume", "The smoke volume from Aether Smoke, meshed at a density threshold", "MOD_FLUIDSIM", "aether_smoke"),
    ("PARTICLES", "Particles", "The particle system from Aether Particles", "PARTICLES", "aether_particles"),
    ("CLOTH", "Cloth", "Every cloth output from Aether Cloth", "MOD_CLOTH", "aether_cloth"),
    ("WEAVER", "Weaver", "Every Aether Weaver output (cloth, balloons, softbodies, grains, hair, fluid)", "MOD_SOFT", "aether_weaver"),
    ("SOFTBODY", "Softbody", "Every Aether Softbody object", "MOD_SOFT", "aether_softbody"),
    ("FRACTURE", "Fracture: Pieces", "All fractured pieces, where they are on this frame", "MOD_EXPLODE", "aether_fracture"),
    ("MOTION", "Motion: Clones", "Every Aether Motion cloner, with its clones realized", "MOD_ARRAY", "aether_motion"),
    ("SPLASH", "Splash: Painted Liquid", "Every Aether Splash stroke object", "BRUSH_DATA", "aether_splash"),
)

# id, label, description, icon, needs a closed mesh, auto face budget
TARGETS = (
    ("FRACTURE", "Fracture: Break It", "Shatter it with Aether Fracture", "MOD_EXPLODE", True, 15000),
    ("WEAVER_CLOTH", "Weaver: Cloth", "Simulate the surface as Weaver cloth", "MOD_CLOTH", False, 6000),
    ("WEAVER_BALLOON", "Weaver: Balloon", "Pressurised Weaver shell", "MESH_UVSPHERE", True, 6000),
    ("WEAVER_SOFTBODY", "Weaver: Softbody", "Squishy Weaver softbody", "MOD_SOFT", True, 4000),
    ("WEAVER_GRAINS", "Weaver: Grains", "Fill the shape with Weaver sand grains", "STICKY_UVS_DISABLE", True, 20000),
    ("WEAVER_RIGID", "Weaver: Rigid Pieces", "Each loose part becomes a rigid piece", "MOD_EXPLODE", False, 20000),
    ("WEAVER_FLUID", "Weaver: Fluid", "Fill the shape with Weaver fluid", "MOD_FLUIDSIM", True, 20000),
    ("WEAVER_COLLIDER", "Weaver: Collider", "Weaver objects collide with it", "MOD_PHYSICS", True, 30000),
    ("CLOTH", "Cloth: Cloth", "Simulate the surface with Aether Cloth", "MOD_CLOTH", False, 6000),
    ("CLOTH_COLLIDER", "Cloth: Collider", "Cloth rests on and is pushed by it", "MOD_PHYSICS", False, 30000),
    ("SOFTBODY", "Softbody: Soft", "Make it an Aether Softbody", "MOD_SOFT", True, 8000),
    ("SOFTBODY_COLLIDER", "Softbody: Collider", "Softbodies collide with it", "MOD_PHYSICS", True, 30000),
    ("FLUIDS_FLUID", "Fluids: Liquid Volume", "Its volume becomes liquid at the start", "MOD_FLUIDSIM", True, 50000),
    ("FLUIDS_EMITTER", "Fluids: Emitter", "Pours liquid from its volume", "MOD_FLUIDSIM", True, 50000),
    ("FLUIDS_MELT", "Fluids: Melt", "Solid that melts into liquid", "MOD_FLUIDSIM", True, 50000),
    ("FLUIDS_COLLIDER", "Fluids: Collider", "Liquid collides with it", "MOD_PHYSICS", True, 50000),
    ("SMOKE_EMITTER", "Smoke: Emitter", "Smoke emits from it", "MOD_FLUIDSIM", False, 30000),
    ("SMOKE_COLLIDER", "Smoke: Collider", "Smoke flows around it", "MOD_PHYSICS", False, 30000),
    ("PARTICLES_SOURCE", "Particles: Emit From Surface", "Particles are born on its surface", "PARTICLES", False, 50000),
    ("PARTICLES_COLLIDER", "Particles: Collider", "Particles bounce off it", "MOD_PHYSICS", False, 30000),
)
TARGET_INFO = {t[0]: t for t in TARGETS}
TARGET_SETTINGS = {"FRACTURE": "aether_fracture", "WEAVER": "aether_weaver", "CLOTH": "aether_cloth",
                   "SOFTBODY": "aether_softbody", "FLUIDS": "aether_fluids", "SMOKE": "aether_smoke",
                   "PARTICLES": "aether_particles"}
NEXT_STEP = {"FRACTURE": "Aether Fracture > Fracture & Simulate", "WEAVER": "Aether Weaver > Simulate",
             "CLOTH": "Aether Cloth > Simulate", "SOFTBODY": "Aether Softbody > Simulate",
             "FLUIDS": "Aether Fluids > Simulate", "SMOKE": "Aether Smoke > Simulate",
             "PARTICLES": "Aether Particles > Simulate"}

_ENUM_CACHE = {}


def _target_tool(target):
    return target.split("_")[0]


def _cached(key, items):
    _ENUM_CACHE[key] = items
    return items


def _source_items(self, context):
    items = [("SELECTED", "Selected Objects", "Whatever is selected, at the current frame", "RESTRICT_SELECT_OFF", 0)]
    scene = context.scene if context else None
    for i, (sid, label, desc, icon, prop) in enumerate(SOURCES, 1):
        if scene is not None and getattr(scene, prop, None) is not None and source_objects(scene, sid):
            items.append((sid, label, desc, icon, i))
    return _cached("src", items)


def _target_items(self, context):
    scene = context.scene if context else None
    items = [(tid, label, desc, icon, i) for i, (tid, label, desc, icon, _c, _b) in enumerate(TARGETS, 1)
             if scene is not None and getattr(scene, TARGET_SETTINGS[_target_tool(tid)], None) is not None]
    return _cached("dst", items or [("NONE", "No Aether tools enabled", "", "ERROR", 0)])


class AS_BridgeSettings(bpy.types.PropertyGroup):
    source: EnumProperty(name="From", items=_source_items,
                         description="Which simulation to turn into a mesh")
    target: EnumProperty(name="Send To", items=_target_items,
                         description="Which simulation receives the mesh, and in what role")
    points_as: EnumProperty(name="Points As", default="BLOBBY",
                            items=[("BLOBBY", "Blobby Surface", "Merge nearby points into one smooth surface"),
                                   ("SPHERES", "Spheres", "A small sphere for every point"),
                                   ("VERTS", "Vertices", "Loose vertices only")],
                            description="How point-based sims (particles, grains, whitewater) become geometry")
    point_radius: FloatProperty(name="Point Radius", default=0.02, min=0.0005, soft_max=0.5, unit="LENGTH",
                                description="Radius for points that carry no radius of their own")
    radius_scale: FloatProperty(name="Radius Scale", default=1.0, min=0.05, soft_max=5.0,
                                description="Multiplies each point's own radius")
    smoke_threshold: FloatProperty(name="Smoke Density", default=0.1, min=0.001, soft_max=2.0,
                                   description="Smoke denser than this becomes solid")
    cleanup: EnumProperty(name="Cleanup", default="AUTO",
                          description="Mesh reconstruction mode applied when handing off geometry to another simulator",
                          items=[("AUTO", "Auto", "Rebuild as a closed, even mesh only when the target needs one"),
                                 ("WATERTIGHT", "Always Watertight", "Always voxel-remesh into a closed, even mesh"),
                                 ("NONE", "Keep As Is", "Keep the raw sim surface")])
    auto_budget: BoolProperty(name="Auto Detail", default=True,
                              description="Pick a face count the target sim handles quickly")
    max_faces: IntProperty(name="Max Faces", default=20000, min=0, soft_max=500000,
                           description="Reduce to at most this many faces (0 = no limit)")
    hide_source: BoolProperty(name="Hide Original Sim", default=True,
                              description="Hide the original sim output so only the new mesh shows")
    show_options: BoolProperty(name="Options", default=False, description="Expand or collapse Bridge mesh conversion options")


# --------------------------------------------------------------------------- finding sim outputs

def source_objects(scene, sid):
    obs = list(scene.objects)
    if sid == "FLUIDS":
        return [o for o in obs if o.type == "MESH" and o.name.startswith("AFL_Liquid")]
    if sid == "SMOKE":
        s = getattr(scene, "aether_smoke", None)
        v = s.volume_obj if s is not None else None
        return [v] if v is not None and v.name in scene.objects else []
    if sid == "PARTICLES":
        return [o for o in obs if o.name.startswith("AP_Particles") or "ap_dir" in o]
    if sid == "CLOTH":
        return [o for o in obs if "ac_dir" in o]
    if sid == "WEAVER":
        return [o for o in obs if "av_dir" in o]
    if sid == "SOFTBODY":
        return [o for o in obs if o.type == "MESH" and (any(m.type == "MESH_CACHE" and m.name == "Aether Softbody"
                                                             for m in o.modifiers) or
                                                         getattr(getattr(o, "aether_soft", None), "role", "") == "SOFT")]
    if sid == "FRACTURE":
        c = bpy.data.collections.get("AF_Pieces")
        return [o for o in c.all_objects if o.type == "MESH" and o.name in scene.objects] if c else []
    if sid == "SPLASH":
        return [o for o in obs if o.type == "CURVE" and o.modifiers.get("Aether Splash") is not None]
    if sid == "MOTION":
        return [o for o in obs if any(m.type == "NODES" and m.node_group and m.node_group.name.startswith("MG ")
                                      for m in o.modifiers)]
    return []


# --------------------------------------------------------------------------- geometry

def _bridge_tree(mode):
    name = f"AS Bridge {mode.title()}"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for n, d in (("Radius", 0.02), ("Radius Scale", 1.0), ("Voxel Size", 0.01)):
        it.new_socket(n, in_out="INPUT", socket_type="NodeSocketFloat").default_value = d
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    real = N.new("GeometryNodeRealizeInstances")
    sep = N.new("GeometryNodeSeparateComponents")
    join = N.new("GeometryNodeJoinGeometry")
    L.new(gi.outputs["Geometry"], real.inputs[0])
    L.new(real.outputs[0], sep.inputs[0])
    L.new(sep.outputs["Mesh"], join.inputs[0])

    na = N.new("GeometryNodeInputNamedAttribute")
    na.data_type = "FLOAT"
    na.inputs["Name"].default_value = "radius"
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L.new(na.outputs["Attribute"], mul.inputs[0])
    L.new(gi.outputs["Radius Scale"], mul.inputs[1])
    rad = N.new("GeometryNodeSwitch")
    rad.input_type = "FLOAT"
    L.new(na.outputs["Exists"], rad.inputs["Switch"])
    L.new(gi.outputs["Radius"], rad.inputs["False"])
    L.new(mul.outputs[0], rad.inputs["True"])

    pts = sep.outputs["Point Cloud"]
    if mode == "VERTS":
        p2v = N.new("GeometryNodePointsToVertices")
        L.new(pts, p2v.inputs["Points"])
        L.new(p2v.outputs[0], join.inputs[0])
    elif mode == "SPHERES":
        ico = N.new("GeometryNodeMeshIcoSphere")
        ico.inputs["Radius"].default_value = 1.0
        ico.inputs["Subdivisions"].default_value = 2
        iop = N.new("GeometryNodeInstanceOnPoints")
        L.new(pts, iop.inputs["Points"])
        L.new(ico.outputs["Mesh"], iop.inputs["Instance"])
        L.new(rad.outputs[0], iop.inputs["Scale"])
        r2 = N.new("GeometryNodeRealizeInstances")
        L.new(iop.outputs[0], r2.inputs[0])
        L.new(r2.outputs[0], join.inputs[0])
    else:
        ptv = N.new("GeometryNodePointsToVolume")
        if hasattr(ptv, "resolution_mode"):
            ptv.resolution_mode = "VOXEL_SIZE"
        elif "Resolution Mode" in ptv.inputs:
            ptv.inputs["Resolution Mode"].default_value = "Size"
        L.new(pts, ptv.inputs["Points"])
        L.new(rad.outputs[0], ptv.inputs["Radius"])
        L.new(gi.outputs["Voxel Size"], ptv.inputs["Voxel Size"])
        v2m = N.new("GeometryNodeVolumeToMesh")
        L.new(ptv.outputs[0], v2m.inputs[0])
        L.new(v2m.outputs[0], join.inputs[0])

    circ = N.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 8
    L.new(gi.outputs["Radius"], circ.inputs["Radius"])
    c2m = N.new("GeometryNodeCurveToMesh")
    L.new(sep.outputs["Curve"], c2m.inputs["Curve"])
    L.new(circ.outputs[0], c2m.inputs["Profile Curve"])
    if "Fill Caps" in c2m.inputs:
        c2m.inputs["Fill Caps"].default_value = True
    L.new(c2m.outputs[0], join.inputs[0])

    vtm = N.new("GeometryNodeVolumeToMesh")
    L.new(sep.outputs["Volume"], vtm.inputs[0])
    L.new(vtm.outputs[0], join.inputs[0])
    L.new(join.outputs[0], go.inputs[0])
    return ng


def _set_inputs(ng, values):
    """Modifiers copy group defaults when the group is assigned, so set them first."""
    for i in ng.interface.items_tree:
        if getattr(i, "in_out", "") == "INPUT" and i.name in values:
            i.default_value = values[i.name]


def _world_bounds(ob):
    pts = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
    return pts.min(0), pts.max(0)


def _vdb_mesh(vol, grid, threshold):
    """Mesh the volume's .vdb file directly with OpenVDB (object space), or None when that is not possible."""
    try:
        import openvdb
        path = bpy.path.abspath(vol.grids.frame_filepath or "")
        if not path or not os.path.isfile(path):
            return None
        pts, tris, quads = openvdb.read(path, grid).convertToPolygons(isovalue=float(threshold), adaptivity=0.0)
    except Exception:
        return None
    me = bpy.data.meshes.new("_as_bridge_vol")
    if len(pts) == 0 or (len(tris) == 0 and len(quads) == 0):
        return me
    # OpenVDB faces wind inward: reverse them so normals point outward
    quads = np.ascontiguousarray(quads[:, ::-1], np.int32).ravel()
    tris = np.ascontiguousarray(tris[:, ::-1], np.int32).ravel()
    nq, nt = len(quads) // 4, len(tris) // 3
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", np.ascontiguousarray(pts, np.float32).ravel())
    me.loops.add(len(quads) + len(tris))
    me.loops.foreach_set("vertex_index", np.concatenate([quads, tris]))
    me.polygons.add(nq + nt)
    me.polygons.foreach_set("loop_start", np.concatenate([np.arange(nq, dtype=np.int32) * 4,
                                                          nq * 4 + np.arange(nt, dtype=np.int32) * 3]))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    return me


def _volume_mesh(context, ob, b):
    """Mesh a volume object (smoke) through a temporary Volume to Mesh modifier."""
    vol = ob.evaluated_get(context.evaluated_depsgraph_get()).data
    try:
        vol.grids.load()
    except Exception:
        pass
    names = [g.name for g in vol.grids]
    grid = "density" if "density" in names else (names[0] if names else "density")
    out = _vdb_mesh(vol, grid, b.smoke_threshold)
    if out is not None:
        out.transform(ob.matrix_world)
        return out
    me = bpy.data.meshes.new("_as_bridge_tmp")
    tmp = bpy.data.objects.new("_as_bridge_tmp", me)
    context.scene.collection.objects.link(tmp)
    try:
        m = tmp.modifiers.new("V2M", "VOLUME_TO_MESH")
        m.object = ob
        m.grid_name = grid
        m.threshold = b.smoke_threshold
        m.adaptivity = 0.0
        dg = context.evaluated_depsgraph_get()
        dg.update()
        out = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), depsgraph=dg)
        out.transform(tmp.matrix_world)
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)
        bpy.data.meshes.remove(me)
    return out


def _object_mesh(context, ob, b):
    """World-space mesh of an object's evaluated geometry with instances, points, curves and volumes made solid."""
    if ob.type == "VOLUME":
        return _volume_mesh(context, ob, b)
    if ob.type not in {"MESH", "CURVE", "CURVES", "POINTCLOUD", "SURFACE", "META", "FONT"}:
        return None
    ng = _bridge_tree(b.points_as)
    try:
        mod = ob.modifiers.new(MOD, "NODES")
    except (RuntimeError, TypeError):
        mod = None
    try:
        if mod is not None:
            lo, hi = _world_bounds(ob)
            voxel = max(b.point_radius * b.radius_scale * 0.5, float(np.max(hi - lo)) / 400.0)
            _set_inputs(ng, {"Radius": b.point_radius, "Radius Scale": b.radius_scale, "Voxel Size": voxel})
            mod.node_group = ng
            mod.show_viewport = True
        dg = context.evaluated_depsgraph_get()
        dg.update()
        ev = ob.evaluated_get(dg)
        me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        me.transform(ev.matrix_world)
    finally:
        if mod is not None:
            ob.modifiers.remove(mod)
    return me


def _is_closed(me):
    if not me.polygons:
        return False
    n = len(me.edges)
    ei = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("edge_index", ei)
    counts = np.bincount(ei, minlength=n)
    return bool(np.all(counts == 2))


def _count_parts(me):
    nv = len(me.vertices)
    if nv == 0:
        return 0
    ev = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", ev)
    a, b = ev[0::2], ev[1::2]
    lab = np.arange(nv)
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    return int(np.count_nonzero(lab == np.arange(nv)))


def _strip_loose(me):
    if not me.polygons:
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(me)
    bm.free()


def _apply_modifier(context, ob, kind, **attrs):
    m = ob.modifiers.new("_as_tmp", kind)
    for k, v in attrs.items():
        setattr(m, k, v)
    dg = context.evaluated_depsgraph_get()
    dg.update()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    ob.modifiers.remove(m)
    old = ob.data
    ob.data = new
    new.name = old.name
    if old.users == 0:
        bpy.data.meshes.remove(old)


def _surface_area(me):
    a = np.empty(len(me.polygons), np.float32)
    me.polygons.foreach_get("area", a)
    return float(a.sum())


def _cleanup(context, ob, b, target):
    me = ob.data
    _strip_loose(me)
    info = TARGET_INFO.get(target)
    budget = (info[5] if info else 0) if b.auto_budget else b.max_faces
    if not b.auto_budget and b.cleanup == "WATERTIGHT" and b.max_faces == 0:
        budget = 0
    needs_closed = bool(info and info[4])
    parts = _count_parts(me)
    remesh = b.cleanup == "WATERTIGHT" or (b.cleanup == "AUTO" and needs_closed and
                                           (parts > 8 or not _is_closed(me)))
    did = []
    if remesh and me.polygons:
        dims = np.array(ob.dimensions)
        size = float(dims.max()) or 1.0
        area = _surface_area(me)
        voxel = math.sqrt(area / budget) * 1.1 if budget else size / 150.0
        if parts > 8:
            voxel = min(voxel, 0.5 * math.sqrt(area / parts / math.pi))
        voxel = max(voxel, size / 400.0)
        _apply_modifier(context, ob, "REMESH", mode="VOXEL", voxel_size=voxel, adaptivity=0.0,
                        use_smooth_shade=True)
        n = len(ob.data.polygons)
        if budget and n > budget * 1.2:
            voxel *= math.sqrt(n / budget)
            _apply_modifier(context, ob, "REMESH", mode="VOXEL", voxel_size=voxel, adaptivity=0.0,
                            use_smooth_shade=True)
        did.append(f"watertight ({voxel * 1000:.0f} mm voxels)")
    n = len(ob.data.polygons)
    if budget and n > budget and not remesh:
        ob.data.calc_loop_triangles()
        tris = len(ob.data.loop_triangles)
        _apply_modifier(context, ob, "DECIMATE", decimate_type="COLLAPSE", ratio=max(budget / tris, 0.001))
        did.append(f"reduced {n:,} → {len(ob.data.polygons):,} faces")
    return did


def _join(context, obs):
    if len(obs) == 1:
        return obs[0]
    with context.temp_override(active_object=obs[0], object=obs[0], selected_objects=obs,
                               selected_editable_objects=obs):
        bpy.ops.object.join()
    return obs[0]


def _center_origin(ob):
    me = ob.data
    if not me.vertices:
        return
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    c = (co.min(0) + co.max(0)) * 0.5
    me.vertices.foreach_set("co", (co - c).ravel())
    me.update()
    ob.location = c.tolist()


def _bridge_collection(scene):
    c = bpy.data.collections.get(COLL) or bpy.data.collections.new(COLL)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    return c


def convert(context, b, target=None):
    """Freeze the chosen sim at the current frame into one mesh object; returns (object, notes)."""
    scene = context.scene
    if b.source == "SELECTED":
        srcs = [o for o in context.selected_objects if o.name in scene.objects]
        label = srcs[0].name if len(srcs) == 1 else "Sim"
    else:
        srcs = source_objects(scene, b.source)
        label = next(s[1] for s in SOURCES if s[0] == b.source).split(":")[0]
    srcs = [o for o in srcs if not o.name.startswith("_as_bridge")]
    if not srcs:
        raise RuntimeError("Nothing to convert: select sim objects or bake a sim first")

    coll = _bridge_collection(scene)
    parts = []
    for o in srcs:
        me = _object_mesh(context, o, b)
        if me is None or not me.vertices:
            if me is not None:
                bpy.data.meshes.remove(me)
            continue
        ob = bpy.data.objects.new("_as_bridge_part", me)
        coll.objects.link(ob)
        parts.append(ob)
    if not parts:
        raise RuntimeError("The sim has no geometry on this frame: scrub to a frame where it is visible")

    ob = _join(context, parts)
    ob.name = ob.data.name = f"{label} Mesh f{scene.frame_current}"
    ob["as_bridge_from"] = b.source if b.source != "SELECTED" else ",".join(o.name for o in srcs[:8])
    ob["as_bridge_frame"] = scene.frame_current
    notes = _cleanup(context, ob, b, target)
    _center_origin(ob)
    ob.data.validate()

    if b.hide_source:
        for o in srcs:
            o.hide_set(True)
            o.hide_render = True
    for o in context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    notes.insert(0, f"{len(ob.data.vertices):,} verts, {len(ob.data.polygons):,} faces")
    return ob, notes


# --------------------------------------------------------------------------- send to

def _call(op, context, ob, **kw):
    with context.temp_override(active_object=ob, object=ob, selected_objects=[ob],
                               selected_editable_objects=[ob]):
        op(**kw)


def _add_unique(coll, ob, attr="object"):
    for it in coll:
        if getattr(it, attr) == ob:
            return it
    it = coll.add()
    setattr(it, attr, ob)
    if hasattr(it, "name"):
        it.name = ob.name
    return it


def send(context, ob, target):
    scene = context.scene
    tool = _target_tool(target)
    s = getattr(scene, TARGET_SETTINGS[tool], None)
    if s is None:
        raise RuntimeError(f"Aether {tool.title()} is not enabled")
    if ob is None or ob.type != "MESH":
        raise RuntimeError("Make a mesh active first (Convert to Mesh does that)")
    for o in context.selected_objects:
        o.select_set(False)
    ob.hide_set(False)
    ob.hide_render = False
    ob.select_set(True)
    context.view_layer.objects.active = ob

    if target == "FRACTURE":
        s.use_selected = True
    elif tool == "WEAVER":
        if target == "WEAVER_COLLIDER":
            it = _add_unique(s.colliders, ob)
            it.mode = "COLLIDE"
            s.collider_index = len(s.colliders) - 1
        else:
            it = _add_unique(s.objects, ob)
            it.kind = target.split("_", 1)[1]
            s.object_index = list(s.objects).index(it)
    elif tool == "CLOTH":
        if target == "CLOTH_COLLIDER":
            it = _add_unique(s.colliders, ob)
            it.mode = "COLLIDE"
            s.collider_index = len(s.colliders) - 1
        else:
            _add_unique(s.cloths, ob)
            s.cloth_index = len(s.cloths) - 1
    elif tool == "SOFTBODY":
        _call(bpy.ops.aether_softbody.make, context, ob, role="COLLIDER" if target.endswith("COLLIDER") else "SOFT")
    elif tool == "FLUIDS":
        _call(bpy.ops.aether_fluids.make, context, ob, role=target.split("_", 1)[1])
    elif tool == "SMOKE":
        if target == "SMOKE_EMITTER":
            s.emitter_obj = ob
        else:
            _add_unique(s.colliders, ob, attr="obj")
    elif tool == "PARTICLES":
        if target == "PARTICLES_COLLIDER":
            _add_unique(s.colliders, ob)
            s.collider_index = len(s.colliders) - 1
        else:
            it = _add_unique(s.sources, ob)
            it.emit_from = "FACES"
            s.source_index = len(s.sources) - 1
    ob["as_bridge_to"] = target
    return f"{ob.name} → {TARGET_INFO[target][1]}. Next: {NEXT_STEP[tool]}"


# --------------------------------------------------------------------------- operators & UI

class AS_OT_sim_to_mesh(bpy.types.Operator):
    bl_idname = "aether_suite.sim_to_mesh"
    bl_label = "Convert to Mesh"
    bl_description = "Freeze the chosen sim on the current frame into a plain mesh you can hand to any other sim"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            ob, notes = convert(context, context.scene.aether_bridge)
        except RuntimeError as e:
            self.report({"WARNING"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{ob.name}: " + ", ".join(notes))
        return {"FINISHED"}


class AS_OT_send_to(bpy.types.Operator):
    bl_idname = "aether_suite.send_to"
    bl_label = "Send Active Mesh"
    bl_description = "Hand the active mesh to the chosen sim in the chosen role"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        b = context.scene.aether_bridge
        if b.target not in TARGET_INFO:
            self.report({"WARNING"}, "Enable an Aether simulation tool first")
            return {"CANCELLED"}
        ob = context.active_object
        try:
            msg = send(context, ob, b.target)
        except RuntimeError as e:
            self.report({"WARNING"}, str(e))
            return {"CANCELLED"}
        if TARGET_INFO[b.target][4] and not _is_closed(ob.data):
            msg += "  (mesh is not closed: Convert & Send can make it watertight)"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class AS_OT_convert_send(bpy.types.Operator):
    bl_idname = "aether_suite.convert_send"
    bl_label = "Convert & Send"
    bl_description = "Convert the chosen sim to a mesh, prepared for the target, and hand it over in one click"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        b = context.scene.aether_bridge
        if b.target not in TARGET_INFO:
            self.report({"WARNING"}, "Enable an Aether simulation tool first")
            return {"CANCELLED"}
        try:
            ob, notes = convert(context, b, b.target)
            msg = send(context, ob, b.target)
        except RuntimeError as e:
            self.report({"WARNING"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, msg + "  [" + ", ".join(notes) + "]")
        return {"FINISHED"}


class AS_PT_bridge(bpy.types.Panel):
    bl_label = "Sim Bridge"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("bridge")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("bridge", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("bridge"))

    def draw(self, context):
        b = context.scene.aether_bridge
        L = self.layout
        col = L.column(align=True)
        col.label(text="1. Take a sim (current frame)", icon="TIME")
        col.prop(b, "source", text="")
        col.operator("aether_suite.sim_to_mesh", icon="MESH_DATA")

        col = L.column(align=True)
        col.label(text="2. Bring it into another sim", icon="FORWARD")
        col.prop(b, "target", text="")
        row = col.row(align=True)
        row.scale_y = 1.4
        row.operator("aether_suite.convert_send", icon="PLAY")
        col.operator("aether_suite.send_to", icon="EXPORT")
        if b.target in TARGET_INFO:
            col.label(text="Then: " + NEXT_STEP[_target_tool(b.target)], icon="INFO")

        box = L.box()
        box.prop(b, "show_options", icon="TRIA_DOWN" if b.show_options else "TRIA_RIGHT", emboss=False)
        if b.show_options:
            c = box.column()
            c.prop(b, "cleanup")
            c.prop(b, "auto_budget")
            sub = c.row()
            sub.enabled = not b.auto_budget
            sub.prop(b, "max_faces")
            c.separator()
            c.prop(b, "points_as")
            c.prop(b, "point_radius")
            c.prop(b, "radius_scale")
            c.prop(b, "smoke_threshold")
            c.prop(b, "hide_source")


CLASSES = (AS_BridgeSettings, AS_OT_sim_to_mesh, AS_OT_send_to, AS_OT_convert_send, AS_PT_bridge)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_bridge = PointerProperty(type=AS_BridgeSettings)


def unregister():
    del bpy.types.Scene.aether_bridge
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
