"""VDB writing, cache/export folders, volume-to-mesh and mesh file export."""

import os
import re
import tempfile
import time

import bpy

MESH_FORMATS = (
    ("OBJECT", "Blender Object", "Add the mesh to the scene as a new object", "MESH_DATA"),
    ("OBJ", "OBJ", "Wavefront .obj file", "FILE_3D"),
    ("PLY", "PLY", "Stanford .ply file", "FILE_3D"),
    ("STL", "STL", ".stl file", "FILE_3D"),
    ("GLB", "glTF Binary", ".glb file", "FILE_3D"),
)
EXT = {"OBJ": ".obj", "PLY": ".ply", "STL": ".stl", "GLB": ".glb"}


def safe_name(name):
    return re.sub(r"[^\w\-. ]+", "_", name).strip() or "cloud"


def cache_dir():
    """Working VDBs: next to the .blend once saved, else the system temp folder."""
    fp = bpy.data.filepath
    if fp:
        d = os.path.join(os.path.dirname(fp), os.path.splitext(os.path.basename(fp))[0] + "_aether_cache", "clouds")
    else:
        d = os.path.join(tempfile.gettempdir(), "aether_clouds")
    os.makedirs(d, exist_ok=True)
    return d


def default_export_dir():
    if bpy.data.filepath:
        return "//cloud_exports/"
    return os.path.join(os.path.expanduser("~"), "Documents", "Aether Clouds")


def export_dir(raw):
    d = bpy.path.abspath(raw or default_export_dir())
    if raw and raw.startswith("//") and not bpy.data.filepath:
        d = default_export_dir()
    os.makedirs(d, exist_ok=True)
    return d


def unique_path(folder, stem, ext, overwrite):
    path = os.path.join(folder, stem + ext)
    if overwrite:
        return path
    i = 1
    while os.path.exists(path):
        path = os.path.join(folder, f"{stem}_{i:03d}{ext}")
        i += 1
    return path


def make_grid(dens, voxel, origin):
    """dens is [x, y, z]; origin is the world-space centre of voxel (0, 0, 0)."""
    import openvdb

    xform = openvdb.createLinearTransform(voxelSize=float(voxel))
    xform.postTranslate(tuple(float(o) for o in origin))
    g = openvdb.FloatGrid(0.0)
    g.name = "density"
    g.gridClass = openvdb.GridClass.FOG_VOLUME
    g.transform = xform
    g.copyFromArray(dens, tolerance=1e-4)
    return g


def write_vdb(path, dens, voxel, origin, extra=None):
    import openvdb

    meta = {"creator": "Aether Clouds"}
    meta.update(extra or {})
    openvdb.write(path, grids=[make_grid(dens, voxel, origin)], metadata=meta)


def new_cache_path(ob):
    """Fresh name per regeneration so Blender never shows a stale cached grid; the previous file is removed."""
    old = ob.get("acl_vdb", "")
    d = cache_dir()
    path = os.path.join(d, f"{safe_name(ob.name)}_{int(time.time() * 1000) % 100000000}.vdb")
    if old and os.path.isfile(old) and os.path.dirname(os.path.abspath(old)) == os.path.abspath(d) \
            and os.path.basename(old).endswith(".vdb"):
        try:
            os.remove(old)
        except OSError:
            pass
    return path


def volume_mesh(grid, threshold, adaptivity, name="Cloud Mesh"):
    """Mesh (in the cloud's local space) of the iso-surface of its density grid.

    Meshed straight from the grid with OpenVDB: no temporary scene objects or depsgraph updates, which can
    crash Blender while a Cycles viewport is rendering the scene."""
    import numpy as np

    pts, tris, quads = grid.convertToPolygons(isovalue=float(threshold), adaptivity=float(adaptivity))
    me = bpy.data.meshes.new(name)
    if len(pts) == 0 or (len(tris) == 0 and len(quads) == 0):
        return me
    # OpenVDB faces wind inward: reverse them so normals point out of the cloud
    quads = np.ascontiguousarray(quads[:, ::-1], np.int32).ravel()
    tris = np.ascontiguousarray(tris[:, ::-1], np.int32).ravel()
    nq, nt = len(quads) // 4, len(tris) // 3
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", np.ascontiguousarray(pts, np.float32).ravel())
    me.loops.add(len(quads) + len(tris))
    me.loops.foreach_set("vertex_index", np.concatenate([quads, tris]))
    me.polygons.add(nq + nt)
    starts = np.concatenate([np.arange(nq, dtype=np.int32) * 4, nq * 4 + np.arange(nt, dtype=np.int32) * 3])
    me.polygons.foreach_set("loop_start", starts)
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    me.shade_smooth()
    return me


def write_mesh_file(context, ob, fmt, path):
    """Export a single mesh object to OBJ / PLY / STL / GLB using Blender's built-in exporters."""
    vl = context.view_layer
    prev_sel = [o for o in vl.objects if o.select_get()]
    prev_act = vl.objects.active
    for o in prev_sel:
        o.select_set(False)
    ob.select_set(True)
    vl.objects.active = ob
    try:
        if fmt == "OBJ":
            bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, export_materials=False)
        elif fmt == "PLY":
            bpy.ops.wm.ply_export(filepath=path, export_selected_objects=True)
        elif fmt == "STL":
            bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True)
        elif fmt == "GLB":
            bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True)
    finally:
        ob.select_set(False)
        for o in prev_sel:
            if o.name in vl.objects:
                o.select_set(True)
        vl.objects.active = prev_act


def reveal(path):
    import subprocess
    import sys
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path] if os.path.isfile(path) else ["open", path])
    elif sys.platform == "win32":
        os.startfile(path if os.path.isdir(path) else os.path.dirname(path))
    else:
        subprocess.Popen(["xdg-open", path if os.path.isdir(path) else os.path.dirname(path)])
