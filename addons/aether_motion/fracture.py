"""Voronoi fracture for the Fracture cloner.

Each cell is the source clipped by the bisector planes to its neighbouring sites
(nearest first, stopping once no plane can reach the cell). Pieces become objects
in an excluded collection with their origins at their centroids, so effectors
rotate and scale them about their own centre. Cut faces use the interior material.
"""

import random

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import scene as S

EPS = 1e-6
RAY = Vector((1.0, 0.0013, 0.0007)).normalized()


def _inside(bvh, p):
    hits, o = 0, p.copy()
    while hits < 64:
        loc = bvh.ray_cast(o, RAY)[0]
        if loc is None:
            break
        hits += 1
        o = loc + RAY * 1e-5
    return hits % 2 == 1


def _sites(bm, count, seed):
    bvh = BVHTree.FromBMesh(bm)
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    rnd = random.Random(seed)
    out = []
    for _ in range(count * 200):
        if len(out) >= count:
            break
        p = Vector([rnd.uniform(lo[i], hi[i]) for i in range(3)])
        if _inside(bvh, p):
            out.append(p)
    return out


def _cell(src, site, others):
    bm = src.copy()
    for o in sorted(others, key=lambda q: (q - site).length_squared):
        if not bm.verts:
            break
        co, no = (o + site) * 0.5, (o - site).normalized()
        if (co - site).length > max((v.co - site).length for v in bm.verts) + EPS:
            break
        ds = [(v.co - co).dot(no) for v in bm.verts]
        if max(ds) <= EPS:
            continue
        if min(ds) >= -EPS:
            bm.free()
            return None
        res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=EPS,
                                     plane_co=co, plane_no=no, clear_outer=True)
        cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
        if cut:
            for f in bmesh.ops.holes_fill(bm, edges=cut, sides=0)["faces"]:
                f.material_index = 1
                f.smooth = False
    if len(bm.faces) < 4:
        bm.free()
        return None
    return bm


def _purge_collection(name):
    old = bpy.data.collections.get(name)
    if old is None:
        return
    for o in list(old.objects):
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    bpy.data.collections.remove(old)


def fracture(scene, src, pieces=40, seed=0, name=None):
    """Fracture a mesh object into ~pieces Voronoi cells; returns the pieces collection."""
    S.library(scene)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = src.evaluated_get(dg)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    ev.to_mesh_clear()
    bm.transform(ev.matrix_world)  # world space: pieces carry no scale, so effector rotations stay rigid
    for f in bm.faces:
        f.material_index = 0
    sites = _sites(bm, max(2, int(pieces)), seed)

    cname = f"MG_Pieces_{name or src.name}"
    _purge_collection(cname)
    coll = bpy.data.collections.new(cname)
    bpy.data.collections[S.LIB].children.link(coll)
    outer, inner = S._material(), S.interior_material()
    for i, site in enumerate(sites):
        cell = _cell(bm, site, sites[:i] + sites[i + 1:])
        if cell is None:
            continue
        c = sum((v.co for v in cell.verts), Vector()) / len(cell.verts)
        bmesh.ops.translate(cell, vec=-c, verts=cell.verts)
        pm = bpy.data.meshes.new(f"MG_Piece_{i:03d}")
        cell.to_mesh(pm)
        cell.free()
        pm.materials.append(outer)
        pm.materials.append(inner)
        ob = bpy.data.objects.new(pm.name, pm)
        ob.location = c
        coll.objects.link(ob)
    bm.free()
    return coll
