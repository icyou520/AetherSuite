"""Build the Blender scene from a solve: movie clip, animated camera, point cloud, floor.

Hierarchy:  AT_Scene (empty, free for the user to move)
              ├─ AT_Solve (empty, = scale · alignment; managed)  ─ AT_Camera, AT_Points
              └─ AT_Floor (shadow catcher on the ground plane)"""

import json
import os

import bpy
import numpy as np
from mathutils import Matrix

COLL = "Aether Track"
FLIP = np.diag([1.0, -1.0, -1.0])


def load(folder):
    with open(os.path.join(folder, "result.json")) as fh:
        meta = json.load(fh)
    data = dict(np.load(os.path.join(folder, "result.npz")))
    return meta, data


def _collection(scene):
    coll = bpy.data.collections.get(COLL)
    if coll is None:
        coll = bpy.data.collections.new(COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def _obj(coll, name, data=None):
    ob = bpy.data.objects.get(name)
    if ob is not None and (data is not None and ob.data is not None and ob.data.bl_rna != data.bl_rna):
        bpy.data.objects.remove(ob)
        ob = None
    if ob is None:
        ob = bpy.data.objects.new(name, data)
    elif data is not None and ob.data is not data:
        old = ob.data
        ob.data = data
        if old is not None and old.users == 0:
            for coll_ in (bpy.data.cameras, bpy.data.meshes):
                if old.name in coll_ and coll_[old.name] == old:
                    coll_.remove(old)
    for c in list(ob.users_collection):
        if c != coll:
            c.objects.unlink(ob)
    if ob.name not in coll.objects:
        coll.objects.link(ob)
    return ob


def solve_matrix(s, meta, data):
    """AT_Solve world matrix: uniform scale (camera height / raw height) times the floor alignment."""
    k = s.camera_height / max(meta["height_raw"], 1e-9) if not meta["tripod"] else s.tripod_scale
    M = data["M"].copy()
    return Matrix.Diagonal((k, k, k, 1.0)) @ Matrix(M.tolist()), k


def _set_fps(scene, fps):
    for base in (1.0, 1.001):
        val = fps * base
        if abs(val - round(val)) < 0.01:
            scene.render.fps, scene.render.fps_base = int(round(val)), base
            return
    scene.render.fps, scene.render.fps_base = int(round(fps * 1000)), 1000.0


def _write_curves(idb, id_type, name, curves):
    """Replaces idb's animation with LINEAR curves: [(data_path, index, values per frame)]."""
    if not curves:
        if idb.animation_data and idb.animation_data.action:
            idb.animation_data.action = None
        return
    ad = idb.animation_data_create()
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(name)
        ad.action = act
    try:
        fcurves = act.fcurves
        for fc in list(fcurves):
            fcurves.remove(fc)
        new = lambda path, i: fcurves.new(path, index=i)
    except AttributeError:
        # layered actions (Blender 4.4+)
        slot = ad.action_slot or act.slots.new(id_type=id_type, name=idb.name)
        ad.action_slot = slot
        layer = act.layers[0] if act.layers else act.layers.new("Layer")
        strip = layer.strips[0] if layer.strips else layer.strips.new(type="KEYFRAME")
        bag = strip.channelbag(slot, ensure=True)
        for fc in list(bag.fcurves):
            bag.fcurves.remove(fc)
        new = lambda path, i: bag.fcurves.new(path, index=i)
    for path, i, vals in curves:
        n = len(vals)
        fc = new(path, i)
        fc.keyframe_points.add(n)
        co = np.empty(2 * n)
        co[0::2], co[1::2] = np.arange(1, n + 1, dtype=np.float64), vals
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [1] * n)  # LINEAR
        fc.update()


def _camera_curves(cam_ob, R, t):
    n = len(R)
    Rc2w = np.transpose(R, (0, 2, 1)) @ FLIP
    C = -np.einsum("nji,nj->ni", R, t)
    eul = np.zeros((n, 3))
    prev = None
    for i in range(n):
        e = Matrix(Rc2w[i].tolist()).to_euler("XYZ", prev) if prev is not None else Matrix(Rc2w[i].tolist()).to_euler("XYZ")
        eul[i] = e[:]
        prev = e
    cam_ob.rotation_mode = "XYZ"
    _write_curves(cam_ob, "OBJECT", "AT_CameraAction",
                  [("location", i, C[:, i]) for i in range(3)] + [("rotation_euler", i, eul[:, i]) for i in range(3)])


def _lens_curve(cam_data, meta, data):
    f = data["focal_mm"] if meta.get("zoom") and "focal_mm" in data else None
    _write_curves(cam_data, "CAMERA", "AT_LensAction", [("lens", 0, np.asarray(f, np.float64))] if f is not None else [])


def _points_mesh(name, X, colors):
    me = bpy.data.meshes.get(name) or bpy.data.meshes.new(name)
    me.clear_geometry()
    me.vertices.add(len(X))
    me.vertices.foreach_set("co", X.astype(np.float32).ravel())
    attr = me.attributes.get("Col") or me.attributes.new("Col", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([colors, np.ones((len(colors), 1))], 1).astype(np.float32)
    attr.data.foreach_set("color", rgba.ravel())
    me.update()
    return me


def _points_nodes():
    ng = bpy.data.node_groups.get("AT_Points")
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new("AT_Points", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    m2p = ng.nodes.new("GeometryNodeMeshToPoints")
    rad = ng.nodes.new("ShaderNodeValue")
    rad.name = "AT_Radius"
    rad.outputs[0].default_value = 0.01
    setm = ng.nodes.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = _points_material()
    ng.links.new(gi.outputs[0], m2p.inputs["Mesh"])
    ng.links.new(rad.outputs[0], m2p.inputs["Radius"])
    ng.links.new(m2p.outputs[0], setm.inputs[0])
    ng.links.new(setm.outputs[0], go.inputs[0])
    return ng


def _points_material():
    mat = bpy.data.materials.get("AT_Points")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("AT_Points")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    nt.links.new(at.outputs["Color"], bsdf.inputs["Base Color"])
    for name in ("Emission Color", "Emission"):
        if name in bsdf.inputs:
            nt.links.new(at.outputs["Color"], bsdf.inputs[name])
            break
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def build(context, folder):
    scene = context.scene
    s = scene.aether_track
    meta, data = load(folder)
    coll = _collection(scene)
    n = meta["frames"]
    W, H = meta["width"], meta["height"]

    # scene timing / format
    _set_fps(scene, meta["fps"])
    scene.frame_start, scene.frame_end = 1, n
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0

    # movie clip with the solved lens
    clip = None
    for c in bpy.data.movieclips:
        if bpy.path.abspath(c.filepath) == meta["video"]:
            clip = c
            break
    if clip is None:
        clip = bpy.data.movieclips.load(meta["video"])
    clip.frame_start = 1 - meta.get("start", 0)
    tc = clip.tracking.camera
    tc.sensor_width = meta["sensor_mm"]
    tc.units = "MILLIMETERS"
    tc.focal_length = meta["focal_mm"]
    try:
        tc.distortion_model = "POLYNOMIAL"
        tc.k1, tc.k2, tc.k3 = meta["k1"], meta["k2"], 0.0
    except (AttributeError, TypeError):
        pass
    scene.active_clip = clip

    root = _obj(coll, "AT_Scene")
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 0.5
    solve = _obj(coll, "AT_Solve")
    solve.empty_display_type = "PLAIN_AXES"
    solve.empty_display_size = 0.01
    solve.hide_viewport = False
    solve.parent = root
    solve.matrix_parent_inverse = Matrix.Identity(4)
    Ms, k = solve_matrix(s, meta, data)
    solve.matrix_basis = Ms

    # camera
    cam_data = bpy.data.cameras.get("AT_Camera") or bpy.data.cameras.new("AT_Camera")
    cam_data.sensor_fit = "AUTO"
    cam_data.sensor_width = meta["sensor_mm"]
    cam_data.lens = meta["focal_mm"]
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam_data.show_background_images = True
    bg = cam_data.background_images[0] if len(cam_data.background_images) else cam_data.background_images.new()
    bg.source = "MOVIE_CLIP"
    bg.clip = clip
    bg.alpha = 1.0
    bg.display_depth = "BACK"
    bg.frame_method = "FIT"
    try:
        bg.clip_user.use_render_undistorted = False
    except AttributeError:
        pass
    cam = _obj(coll, "AT_Camera", cam_data)
    cam.parent = solve
    cam.matrix_parent_inverse = Matrix.Identity(4)
    _camera_curves(cam, data["R"], data["t"])
    _lens_curve(cam_data, meta, data)
    scene.camera = cam

    # point cloud
    me = _points_mesh("AT_Points", data["X"], data["colors"])
    pts = _obj(coll, "AT_Points", me)
    pts.parent = solve
    pts.matrix_parent_inverse = Matrix.Identity(4)
    mod = pts.modifiers.get("Points") or pts.modifiers.new("Points", "NODES")
    mod.node_group = _points_nodes()
    pts.hide_viewport = not s.show_points
    pts.hide_render = True

    # floor (shadow catcher)
    if s.add_floor and not meta["tripod"]:
        fm = bpy.data.meshes.get("AT_Floor") or bpy.data.meshes.new("AT_Floor")
        if not len(fm.vertices):
            h = 0.5
            fm.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
        floor = _obj(coll, "AT_Floor", fm)
        floor.parent = root
        floor.matrix_parent_inverse = Matrix.Identity(4)
        floor.display_type = "WIRE"
        floor.is_shadow_catcher = True
    else:
        fl = bpy.data.objects.get("AT_Floor")
        if fl is not None:
            bpy.data.objects.remove(fl)
    refresh(context)
    return meta


def refresh(context):
    """Re-apply scale / visibility settings without re-solving."""
    scene = context.scene
    s = scene.aether_track
    if not s.cache_dir or not os.path.exists(os.path.join(s.cache_dir, "result.json")):
        return
    meta, data = load(s.cache_dir)
    solve = bpy.data.objects.get("AT_Solve")
    if solve is None:
        return
    Ms, k = solve_matrix(s, meta, data)
    solve.matrix_basis = Ms
    pts = bpy.data.objects.get("AT_Points")
    if pts is not None:
        pts.hide_viewport = not s.show_points
        mod = pts.modifiers.get("Points")
        rad = mod.node_group.nodes.get("AT_Radius") if mod is not None and mod.node_group else None
        if rad is not None:
            rad.outputs[0].default_value = s.point_size / max(k, 1e-9)
    floor = bpy.data.objects.get("AT_Floor")
    if floor is not None:
        floor.scale = (s.floor_size, s.floor_size, 1.0)


def apply_floor(context, normal, point):
    """New alignment from a user plane (normal, point in solve coordinates)."""
    s = context.scene.aether_track
    meta, data = load(s.cache_dir)
    from .engine import scene as esc
    R, t = data["R"], data["t"]
    C = esc.centers(R, t)
    z = normal / np.linalg.norm(normal)
    if (C.mean(0) - point) @ z < 0:
        z = -z
    fwd = R[0, 2]
    y = fwd - z * (fwd @ z)
    y /= max(np.linalg.norm(y), 1e-9)
    x = np.cross(y, z)
    Q = np.stack([x, y, z])
    origin = C[0] - z * ((C[0] - point) @ z)
    M = np.eye(4)
    M[:3, :3] = Q
    M[:3, 3] = -Q @ origin
    data["M"] = M
    meta["height_raw"] = float(np.median((C - point) @ z))
    meta["floor"] = True
    np.savez(os.path.join(s.cache_dir, "result.npz"), **data)
    with open(os.path.join(s.cache_dir, "result.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    refresh(context)
