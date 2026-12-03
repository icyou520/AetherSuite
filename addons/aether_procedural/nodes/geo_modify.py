"""Modify / polygon / deform nodes: Extrude, Subdivide, Fuse, Normal, Facet, Reverse, Clean, Noise Displace, Resample,
Sweep, Wire, Smooth, Inflate, Bend."""

import math

import bpy
import numpy as np

from .. import noise as NZ
from .. import params as PR
from ..geo import Geo, parse_group
from ..trees import APR_Node
from .geo_core import group_points


def _nrm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def prim_sel(g, pattern):
    return parse_group(g, pattern, "prim") if (pattern or "").strip() else np.ones(g.nprims, bool)


# --------------------------------------------------------------------- Extrude
def poly_extrude(g, fmask, dist, inset=0.0, divs=1, individual=False, front=True, back=False, side=True,
                 front_group="extrudeFront", side_group="extrudeSide", twist=0.0):
    sizes = g.sizes()
    fmask = np.asarray(fmask, bool) & g.closed & (sizes >= 3)
    if not fmask.any():
        return g
    divs = max(1, int(divs))
    vp = g.vert_prim()
    sel_v = np.repeat(fmask, sizes)
    vids = np.where(sel_v)[0]
    fn = g.prim_normals().astype(np.float64)
    key = vids if individual else g.verts[vids]
    ukeys, kinv = np.unique(key, return_inverse=True)
    ns = len(ukeys)
    slot_pt = g.verts[ukeys] if individual else ukeys
    nslot = np.zeros((ns, 3))
    np.add.at(nslot, kinv, fn[vp[vids]])
    cnt = np.bincount(kinv, minlength=ns)
    nslot = _nrm(nslot)
    base = g.P[slot_pt].astype(np.float64)
    cen = np.zeros((ns, 3))
    np.add.at(cen, kinv, g.prim_centers()[vp[vids]].astype(np.float64))
    cen /= np.maximum(cnt, 1)[:, None]
    base_in = base
    if inset:
        d = cen - base
        L = np.linalg.norm(d, axis=1, keepdims=True)
        base_in = base + d / np.maximum(L, 1e-12) * np.minimum(inset, L)
    N0 = g.npoints
    newP, newsrc = [], []
    for k in range(1, divs + 1):
        t = k / divs
        pos = base + (base_in - base) * t + nslot * (dist * t)
        if twist:
            ang = math.radians(twist) * t
            c = cen + nslot * (dist * t)
            rel = pos - c
            ca, sa = math.cos(ang), math.sin(ang)
            rel = rel * ca + np.cross(nslot, rel) * sa + nslot * np.einsum("ij,ij->i", nslot, rel)[:, None] * (1 - ca)
            pos = c + rel
        newP.append(pos)
        newsrc.append(slot_pt)
    newP = np.concatenate(newP)

    def ring(k, s):
        return slot_pt[s] if k == 0 else N0 + (k - 1) * ns + s

    point_src = np.concatenate([np.arange(N0), np.concatenate(newsrc)])
    P = np.concatenate([g.P.astype(np.float64), newP])
    keep = ~fmask
    kept_prims = np.where(keep)[0]
    kv = np.where(np.repeat(keep, sizes))[0]
    verts, vsrc, psizes, pclosed, psrc, tags = [g.verts[kv]], [kv], [sizes[keep]], [g.closed[keep]], [kept_prims], \
        [np.zeros(len(kept_prims), np.int8)]
    sel_prims = np.where(fmask)[0]
    if front:
        verts.append(ring(divs, kinv))
        vsrc.append(vids)
        psizes.append(sizes[fmask])
        pclosed.append(np.ones(len(sel_prims), bool))
        psrc.append(sel_prims)
        tags.append(np.full(len(sel_prims), 1, np.int8))
    if back:
        vb = []
        for f in sel_prims:
            s, e = g.starts[f], g.starts[f + 1]
            vb.extend(range(e - 1, s - 1, -1))
        vb = np.array(vb, np.int64)
        verts.append(g.verts[vb])
        vsrc.append(vb)
        psizes.append(sizes[fmask])
        pclosed.append(np.ones(len(sel_prims), bool))
        psrc.append(sel_prims)
        tags.append(np.full(len(sel_prims), 3, np.int8))
    if side:
        nxt = g.next_vertex()
        hv = vids
        hn = nxt[vids]
        pos_of = np.full(g.nverts, -1, np.int64)
        pos_of[vids] = np.arange(len(vids))
        sa, sb = kinv, kinv[pos_of[hn]]
        if individual:
            bnd = np.ones(len(hv), bool)
        else:
            a, b = g.verts[hv], g.verts[hn]
            und = np.sort(np.stack([a, b], 1), 1)
            _, inv, counts = np.unique(und, axis=0, return_inverse=True, return_counts=True)
            bnd = counts[inv.reshape(-1)] == 1
        hv, hn, sa, sb = hv[bnd], hn[bnd], sa[bnd], sb[bnd]
        m = len(hv)
        for k in range(divs):
            q = np.stack([ring(k, sa), ring(k, sb), ring(k + 1, sb), ring(k + 1, sa)], 1).reshape(-1)
            verts.append(q)
            vsrc.append(np.stack([hv, hn, hn, hv], 1).reshape(-1))
            psizes.append(np.full(m, 4, np.int64))
            pclosed.append(np.ones(m, bool))
            psrc.append(vp[hv])
            tags.append(np.full(m, 2, np.int8))
    out = g.gather(point_src, np.concatenate(verts), np.concatenate(psizes), np.concatenate(pclosed),
                   np.concatenate(psrc), np.concatenate(vsrc), P=P)
    if "N" in g.point:
        out.point.pop("N", None)
    tag = np.concatenate(tags)
    if front_group:
        out.rgroups[front_group] = tag == 1
    if side_group:
        out.rgroups[side_group] = tag == 2
    return out


class APR_GEO_extrude(APR_Node, bpy.types.Node):
    """Extrude faces along their normals (connected regions or individual faces), with inset and divisions"""
    bl_idname = "APR_GEO_extrude"
    bl_label = "Extrude"
    bl_icon = "MOD_SOLIDIFY"
    CATEGORY = "Polygon"
    PARAMS = (
        ("Extrusion", ["distance", "inset", "divisions", "twist", "split"]),
        ("Selection", ["group"]),
        ("Output", ["output_front", "output_back", "output_side", "front_group", "side_group"]),
    )
    group: PR.S("Group", desc="Primitives to extrude (empty = all)")
    split: PR.E("Extrusion Mode", [("CONNECTED", "Connected Components", "Shared edges stay together"),
                                    ("INDIVIDUAL", "Individual Elements", "Every face extrudes on its own")], desc="Extrude adjacent faces together as one region or separately per face")
    distance: PR.F("Distance", 0.2, desc="Distance to push extruded faces along their normals")
    inset: PR.F("Inset", 0.0, min=0.0, desc="Inward shrink distance toward each face or region center")
    twist: PR.F("Twist", 0.0, desc="Rotation angle in degrees twisted around the extrusion normal")
    divisions: PR.I("Divisions", 1, min=1, smax=20, desc="Number of edge loop subdivisions along the extruded side walls")
    output_front: PR.B("Output Front", True, desc="Keep the extruded front cap polygons")
    output_back: PR.B("Output Back", False, desc="Keep flipped back-cap polygons closing the extrusion base")
    output_side: PR.B("Output Side", True, desc="Generate quad side walls connecting original and extruded faces")
    front_group: PR.S("Front Group", "extrudeFront", desc="Primitive group name assigned to extruded front faces")
    side_group: PR.S("Side Group", "extrudeSide", desc="Primitive group name assigned to extruded side wall faces")

    def cook(self, ctx, ins, p):
        g = ins.first()
        return poly_extrude(g, prim_sel(g, p["group"]), p["distance"], p["inset"], p["divisions"],
                            p["split"] == "INDIVIDUAL", p["output_front"], p["output_back"], p["output_side"],
                            p["front_group"].strip(), p["side_group"].strip(), p["twist"])


# --------------------------------------------------------------------- Subdivide (Blender Subsurf on a carrier)
class APR_GEO_subdivide(APR_Node, bpy.types.Node):
    """Catmull-Clark or simple subdivision (OpenSubdiv, via Blender's Subdivision Surface)"""
    bl_idname = "APR_GEO_subdivide"
    bl_label = "Subdivide"
    bl_icon = "MOD_SUBSURF"
    CATEGORY = "Polygon"
    PARAMS = ("depth", "algorithm", "boundary", "uv_smooth", "crease")
    depth: PR.I("Depth", 1, min=0, max=6, desc="Number of recursive subdivision levels (each level quadruples face count)")
    algorithm: PR.E("Algorithm", [("CATMULL_CLARK", "OpenSubdiv Catmull-Clark", ""), ("SIMPLE", "Simple", "")], desc="Smooth Catmull-Clark surface or flat Simple planar subdivision")
    boundary: PR.E("Boundary", [("ALL", "Smooth Corners", ""), ("PRESERVE_CORNERS", "Keep Corners", "")], desc="How open mesh boundary corners are smoothed during subdivision")
    uv_smooth: PR.E("UV Smooth", [("PRESERVE_BOUNDARIES", "Keep Boundaries", ""), ("NONE", "None", ""),
                                  ("PRESERVE_CORNERS", "Keep Corners", ""), ("SMOOTH_ALL", "All", "")], desc="How UV coordinates are smoothed across subdivided faces")
    crease: PR.F("Edge Crease (all)", 0.0, min=0.0, max=1.0, desc="Uniform crease applied to every edge")

    def cook(self, ctx, ins, p):
        from .. import carrier
        g = ins.first()
        if p["depth"] == 0 or not g.nprims:
            return g

        def setup(ob):
            m = ob.modifiers.new("subd", "SUBSURF")
            m.levels = m.render_levels = p["depth"]
            m.subdivision_type = p["algorithm"]
            m.boundary_smooth = p["boundary"]
            m.uv_smooth = p["uv_smooth"]
            if p["crease"] > 0:
                me = ob.data
                a = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", "FLOAT", "EDGE")
                a.data.foreach_set("value", np.full(len(me.edges), p["crease"], np.float32))
        return carrier.with_modifiers(g, setup)


# --------------------------------------------------------------------- Fuse / Clean
def fuse_points(g, dist=1e-6, mask=None, mode="AVERAGE"):
    n = g.npoints
    if n == 0:
        return g
    mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    label = np.arange(n)
    idx = np.where(mask)[0]
    P = g.P[idx].astype(np.float64)
    if dist <= 1e-9:
        _, first, inv = np.unique(np.round(P, 7), axis=0, return_index=True, return_inverse=True)
        label[idx] = idx[first[inv.reshape(-1)]]
    else:
        q = np.round(P / max(dist * 1e-3, 1e-9))
        _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        rep_local = first[inv.reshape(-1)]
        reps = np.unique(rep_local)
        from mathutils.kdtree import KDTree
        kd = KDTree(len(reps))
        for j, r in enumerate(reps):
            kd.insert(P[r], j)
        kd.balance()
        lab_r = np.full(len(reps), -1, np.int64)
        for j, r in enumerate(reps):
            if lab_r[j] >= 0:
                continue
            for co, k, d in kd.find_range(P[r], dist):
                if lab_r[k] < 0:
                    lab_r[k] = j
        rpos = np.searchsorted(reps, rep_local)
        rmap = reps[lab_r[rpos]]
        label[idx] = idx[rmap]
    uniq, new_of = np.unique(label, return_inverse=True)
    new_of = new_of.reshape(-1)
    if len(uniq) == n:
        return g
    if mode == "AVERAGE":
        acc = np.zeros((len(uniq), 3))
        np.add.at(acc, new_of, g.P.astype(np.float64))
        newP = acc / np.bincount(new_of, minlength=len(uniq))[:, None]
    else:
        newP = g.P[uniq]
    out = g.copy()
    out.P = newP.astype(np.float32)
    out.point = {k: v[uniq] for k, v in g.point.items()}
    out.pgroups = {}
    for k, v in g.pgroups.items():
        m = np.zeros(len(uniq), bool)
        np.logical_or.at(m, new_of, v)
        out.pgroups[k] = m
    out.verts = new_of[g.verts]
    return remove_degenerate(out)


def remove_degenerate(g, area_eps=0.0):
    """Drop repeated consecutive vertices, then prims left with too few vertices."""
    if not g.nverts:
        return g
    prev = np.arange(g.nverts) - 1
    prev[g.starts[:-1]] = g.starts[1:] - 1
    dup = g.verts == g.verts[prev]
    vp = g.vert_prim()
    first = np.zeros(g.nverts, bool)
    first[g.starts[:-1]] = True
    dup &= ~(first & ~g.closed[vp])
    out = g
    if dup.any():
        keepv = ~dup
        sizes = np.bincount(vp[keepv], minlength=g.nprims)
        out = g.copy()
        out.verts = g.verts[keepv]
        out.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        out.vertex = {k: v[keepv] for k, v in g.vertex.items()}
    sizes = out.sizes()
    ok = np.where(out.closed, sizes >= 3, sizes >= 2)
    if area_eps > 0:
        ok &= ~(out.closed & (out.prim_areas() <= area_eps))
    if not ok.all():
        out = out.keep_prims(ok, drop_points=False)
    return out


class APR_GEO_fuse(APR_Node, bpy.types.Node):
    """Merge points closer than a distance (consolidate), or snap them to a grid"""
    bl_idname = "APR_GEO_fuse"
    bl_label = "Fuse"
    bl_icon = "AUTOMERGE_OFF"
    CATEGORY = "Polygon"
    PARAMS = ("group", "mode", "distance", "output_pos", "grid", "remove_unused")
    group: PR.S("Points", desc="Point group to fuse")
    mode: PR.E("Operation", [("CONSOLIDATE", "Consolidate", ""), ("SNAP", "Snap to Grid", "")], desc="Merge points within Snap Distance or snap coordinates onto a regular 3D grid")
    distance: PR.F("Snap Distance", 0.001, min=0.0, desc="Maximum distance between points to merge them into one")
    output_pos: PR.E("Output Positions", [("AVERAGE", "Average Value", ""), ("FIRST", "First Match", "")], desc="Place merged points at the cluster average or at the first point's position")
    grid: PR.V("Grid Spacing", (0.1, 0.1, 0.1), desc="Grid cell spacing along X, Y, Z when snapping to grid")
    remove_unused: PR.B("Remove Unused Points", True, desc="Delete points left unreferenced by any primitive after fusing")

    def parm_visible(self, name):
        if name in ("distance", "output_pos"):
            return self.mode == "CONSOLIDATE"
        if name == "grid":
            return self.mode == "SNAP"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        mask = group_points(g, p["group"], "POINT") if p["group"].strip() else None
        if p["mode"] == "SNAP":
            g = g.copy()
            sp = np.maximum(np.asarray(p["grid"], np.float64), 1e-9)
            P = g.P.astype(np.float64).copy()
            sel = slice(None) if mask is None else mask
            P[sel] = np.round(P[sel] / sp) * sp
            g.P = P.astype(np.float32)
            out = fuse_points(g, 0.0, mask, "FIRST")
        else:
            out = fuse_points(g, p["distance"], mask, p["output_pos"])
        if p["remove_unused"]:
            un = out.unused_points()
            if un.any():
                out = out.keep_points(~un)
        return out


class APR_GEO_clean(APR_Node, bpy.types.Node):
    """Tidy geometry: fuse duplicates, drop degenerate and duplicate prims, remove unused points"""
    bl_idname = "APR_GEO_clean"
    bl_label = "Clean"
    bl_icon = "BRUSH_DATA"
    CATEGORY = "Polygon"
    PARAMS = ("fuse", "distance", "degenerate", "area_eps", "duplicates", "unused")
    fuse: PR.B("Consolidate Points", True, desc="Weld duplicate or coincident points within Fuse Distance")
    distance: PR.F("Fuse Distance", 1e-5, min=0.0, desc="Points closer than this are merged")
    degenerate: PR.B("Remove Degenerate Prims", True, desc="Drop zero-area or collapsed primitives with too few distinct vertices")
    area_eps: PR.F("Zero Area Tolerance", 1e-10, min=0.0, desc="Polygons with area below this threshold are treated as degenerate")
    duplicates: PR.B("Remove Duplicate Prims", True, desc="Delete overlapping primitives that share the exact same vertex set")
    unused: PR.B("Remove Unused Points", True, desc="Delete loose points that are not used by any primitive")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if p["fuse"]:
            g = fuse_points(g, p["distance"])
        if p["degenerate"]:
            g = remove_degenerate(g, p["area_eps"])
        if p["duplicates"] and g.nprims:
            sizes = g.sizes()
            w = int(sizes.max())
            M = np.full((g.nprims, w + 1), -1, np.int64)
            vp = g.vert_prim()
            local = np.arange(g.nverts) - g.starts[vp]
            M[vp, local] = g.verts
            M[:, :w] = np.sort(np.where(M[:, :w] < 0, np.iinfo(np.int64).max, M[:, :w]), 1)
            M[:, w] = g.closed
            _, first = np.unique(M, axis=0, return_index=True)
            keep = np.zeros(g.nprims, bool)
            keep[first] = True
            if not keep.all():
                g = g.keep_prims(keep, drop_points=False)
        if p["unused"]:
            un = g.unused_points()
            if un.any():
                g = g.keep_points(~un)
        return g


# --------------------------------------------------------------------- Normal / Facet / Reverse
def vertex_normals(g, cusp_deg=60.0, weight="AREA"):
    fn = g.prim_normals().astype(np.float64)
    w = g.prim_areas() if weight == "AREA" else np.ones(g.nprims)
    vp = g.vert_prim()
    order = np.argsort(g.verts, kind="stable")
    pts_sorted = g.verts[order]
    starts = np.searchsorted(pts_sorted, np.arange(g.npoints + 1))
    deg = np.diff(starts)
    rep = deg[g.verts]
    v_idx = np.repeat(np.arange(g.nverts), rep)
    local = np.arange(len(v_idx)) - np.repeat(np.cumsum(rep) - rep, rep)
    other_v = order[starts[g.verts[v_idx]] + local]
    fa, fb = vp[v_idx], vp[other_v]
    cosc = math.cos(math.radians(cusp_deg))
    ok = np.einsum("ij,ij->i", fn[fa], fn[fb]) >= cosc - 1e-9
    ok |= fa == fb
    acc = np.zeros((g.nverts, 3))
    np.add.at(acc, v_idx[ok], fn[fb[ok]] * w[fb[ok], None])
    out = _nrm(acc)
    bad = np.linalg.norm(acc, axis=1) < 1e-12
    out[bad] = fn[vp[bad]]
    return out.astype(np.float32)


class APR_GEO_normal(APR_Node, bpy.types.Node):
    """Compute normals on points, vertices (with cusp angle) or primitives"""
    bl_idname = "APR_GEO_normal"
    bl_label = "Normal"
    bl_icon = "NORMALS_VERTEX"
    CATEGORY = "Polygon"
    PARAMS = ("add_to", "cusp", "weighting", "reverse")
    add_to: PR.E("Add Normals To", [("POINT", "Points", ""), ("VERTEX", "Vertices", ""),
                                    ("PRIM", "Primitives", ""), ("DETAIL", "Detail", "")], default="VERTEX", desc="Attribute class where computed normals N are stored (Vertices supports hard edges via Cusp Angle)")
    cusp: PR.F("Cusp Angle", 60.0, min=0.0, max=180.0, desc="Angle threshold in degrees above which adjacent faces split into crisp hard-edge vertex normals")
    weighting: PR.E("Weighting Method", [("AREA", "By Face Area", ""), ("UNIFORM", "Each Vertex Equally", "")], desc="Weight face normal contributions by face area or equally per face")
    reverse: PR.B("Reverse Normals", False, desc="Flip all computed normal vectors to point inward")

    def parm_visible(self, name):
        return name != "cusp" or self.add_to == "VERTEX"

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        s = -1.0 if p["reverse"] else 1.0
        for d in (g.point, g.vertex, g.prim):
            d.pop("N", None)
        g.detail.pop("N", None)
        if p["add_to"] == "POINT":
            if p["weighting"] == "AREA":
                N = g.point_normals()
            else:
                fn = g.prim_normals()
                acc = np.zeros((g.npoints, 3))
                np.add.at(acc, g.verts, fn[g.vert_prim()])
                N = _nrm(acc).astype(np.float32)
            g.point["N"] = (N * s).astype(np.float32)
        elif p["add_to"] == "VERTEX":
            g.vertex["N"] = vertex_normals(g, p["cusp"], p["weighting"]) * s
        elif p["add_to"] == "PRIM":
            g.prim["N"] = g.prim_normals() * s
        else:
            n = (g.prim_normals() * g.prim_areas()[:, None]).sum(0)
            g.detail["N"] = (_nrm(n) * s).astype(np.float32)
        return g


class APR_GEO_facet(APR_Node, bpy.types.Node):
    """Unique or consolidate points and make faceted (flat) or smooth normals"""
    bl_idname = "APR_GEO_facet"
    bl_label = "Facet"
    bl_icon = "MESH_ICOSPHERE"
    CATEGORY = "Polygon"
    PARAMS = ("unique", "consolidate", "distance", "normals")
    unique: PR.B("Unique Points", False, desc="Split shared vertices so every polygon owns its own unshared points")
    consolidate: PR.B("Consolidate Points", False, desc="Weld points within Distance before computing normals")
    distance: PR.F("Distance", 0.001, min=0.0, desc="Maximum distance for consolidating nearby points")
    normals: PR.E("Normals", [("FLAT", "Cusp Polygons (flat)", ""), ("SMOOTH", "Pre-Compute Smooth", ""),
                              ("REMOVE", "Remove Normals", ""), ("KEEP", "Keep", "")], desc="How to recompute or clear surface normals")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if p["consolidate"]:
            g = fuse_points(g, p["distance"])
        if p["unique"]:
            g = g.unshare()
        else:
            g = g.copy()
        if p["normals"] != "KEEP":
            g.point.pop("N", None)
            g.vertex.pop("N", None)
        if p["normals"] == "FLAT":
            g.vertex["N"] = g.prim_normals()[g.vert_prim()]
        elif p["normals"] == "SMOOTH":
            g.point["N"] = g.point_normals()
        return g


class APR_GEO_reverse(APR_Node, bpy.types.Node):
    """Reverse primitive winding (flips facing)"""
    bl_idname = "APR_GEO_reverse"
    bl_label = "Reverse"
    bl_icon = "ARROW_LEFTRIGHT"
    CATEGORY = "Polygon"
    PARAMS = ("group", "flip_normals")
    group: PR.S("Group", desc="Primitive group to reverse winding on (empty = all)")
    flip_normals: PR.B("Negate Normal Attributes", True, desc="Also invert existing N attributes so shading flips cleanly")

    def cook(self, ctx, ins, p):
        g = ins.first()
        m = prim_sel(g, p["group"])
        out = g.reverse(m)
        if p["flip_normals"]:
            if "N" in out.vertex:
                N = out.vertex["N"].copy()
                vm = np.repeat(m, g.sizes())
                N[vm] *= -1
                out.vertex["N"] = N
            if "N" in out.point and m.all():
                out.point["N"] = -out.point["N"]
            if "N" in out.prim:
                N = out.prim["N"].copy()
                N[m] *= -1
                out.prim["N"] = N
        return out


# --------------------------------------------------------------------- Noise Displace / Inflate / Smooth
class APR_GEO_noisedisplace(APR_Node, bpy.types.Node):
    """Fractal noise displacement along normals (or noise on any attribute)"""
    bl_idname = "APR_GEO_noisedisplace"
    bl_label = "Noise Displace"
    bl_icon = "RNDCURVE"
    CATEGORY = "Deform"
    PARAMS = (
        ("Displacement", ["height", "element_size", "offset", "direction"]),
        ("Noise Detail", ["octaves", "lacunarity", "roughness", "center", "seed"]),
        ("Selection & Target", ["group", "attribute"]),
    )
    group: PR.S("Group", desc="Point group to displace (empty = all points)")
    attribute: PR.S("Attribute", "P", desc="Point attribute to displace (default P for geometry position)")
    direction: PR.E("Displace", [("NORMAL", "Along Normal", ""), ("XYZ", "Per Component (3D)", ""),
                                 ("Z", "Along Z", "")], desc="Displace along surface normals, in full 3D vector noise, or vertically along Z")
    height: PR.F("Height", 0.5, desc="Maximum displacement amplitude of the fractal noise")
    element_size: PR.F("Element Size", 1.0, min=1e-4, desc="Spatial feature size of the noise pattern (smaller = higher frequency detail)")
    offset: PR.V("Offset", desc="Animate to scroll the noise")
    octaves: PR.I("Max Octaves", 4, min=1, max=12, desc="Number of layered fractal noise octaves (higher = finer detail)")
    lacunarity: PR.F("Lacunarity", 2.0, min=1.0, desc="Frequency multiplier between successive fractal octaves")
    roughness: PR.F("Roughness", 0.5, min=0.0, max=1.0, desc="Amplitude persistence of higher octaves (higher = craggier terrain)")
    center: PR.B("Center Noise", True, desc="Signed noise (both directions)")
    seed: PR.I("Seed", 0, desc="Random offset seed for a unique noise pattern")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if not g.npoints:
            return g
        mask = group_points(g, p["group"], "POINT") if p["group"].strip() else np.ones(g.npoints, bool)
        P = g.P.astype(np.float64)
        off = np.asarray(p["offset"], np.float64) + p["seed"] * 13.37
        kw = dict(octaves=p["octaves"], lacunarity=p["lacunarity"], roughness=p["roughness"],
                  freq=1.0 / p["element_size"], offset=off)
        name = p["attribute"].strip() or "P"
        if p["direction"] == "XYZ" or (name != "P" and np.ndim(g.point.get(name, np.zeros(1))) == 2):
            n = NZ.vfbm(P, **kw)
            if not p["center"]:
                n = n * 0.5 + 0.5
            d = n * p["height"]
        else:
            n = NZ.fbm(P, **kw)
            if not p["center"]:
                n = n * 0.5 + 0.5
            if name != "P":
                d = n * p["height"]
            elif p["direction"] == "NORMAL":
                d = g.normals().astype(np.float64) * (n * p["height"])[:, None]
            else:
                d = np.zeros((g.npoints, 3))
                d[:, 2] = n * p["height"]
        if name == "P":
            P[mask] += d[mask]
            g.P = P.astype(np.float32)
            g.point.pop("N", None)
        else:
            cur = np.asarray(g.point.get(name, np.zeros(g.npoints if np.ndim(d) == 1 else (g.npoints, 3))),
                             np.float64).copy()
            if cur.ndim == 2 and np.ndim(d) == 1:
                d = d[:, None]
            if cur.ndim == 1 and np.ndim(d) == 2:
                d = d[:, 0]
            cur[mask] += d[mask]
            g.point[name] = cur.astype(np.float32)
        return g


class APR_GEO_inflate(APR_Node, bpy.types.Node):
    """Move points along their normals"""
    bl_idname = "APR_GEO_inflate"
    bl_label = "Inflate"
    bl_icon = "MOD_DISPLACE"
    CATEGORY = "Deform"
    PARAMS = ("group", "distance")
    group: PR.S("Group", desc="Point group to push along normals (empty = all)")
    distance: PR.F("Distance", 0.1, desc="Distance to offset points along their surface normals (negative shrinks)")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        mask = group_points(g, p["group"], "POINT") if p["group"].strip() else np.ones(g.npoints, bool)
        N = g.normals()
        P = g.P.copy()
        P[mask] += N[mask] * p["distance"]
        g.P = P
        return g


def _neighbor_avg(P, e, n):
    acc = np.zeros_like(P)
    cnt = np.zeros(n)
    np.add.at(acc, e[:, 0], P[e[:, 1]])
    np.add.at(acc, e[:, 1], P[e[:, 0]])
    np.add.at(cnt, e[:, 0], 1)
    np.add.at(cnt, e[:, 1], 1)
    return acc, cnt


def boundary_points(g):
    if not g.nverts:
        return np.zeros(g.npoints, bool)
    nxt = g.next_vertex()
    vp = g.vert_prim()
    ok = g.closed[vp]
    a, b = g.verts[ok], g.verts[nxt][ok]
    und = np.sort(np.stack([a, b], 1), 1)
    if not len(und):
        return np.zeros(g.npoints, bool)
    u, counts = np.unique(und, axis=0, return_counts=True)
    m = np.zeros(g.npoints, bool)
    m[u[counts == 1].reshape(-1)] = True
    return m


class APR_GEO_smooth(APR_Node, bpy.types.Node):
    """Laplacian / Taubin smoothing of P (or any numeric point attribute)"""
    bl_idname = "APR_GEO_smooth"
    bl_label = "Smooth"
    bl_icon = "MOD_SMOOTH"
    CATEGORY = "Deform"
    PARAMS = (
        ("Smoothing", ["strength", "iterations", "method"]),
        ("Selection & Options", ["group", "attributes", "pin_boundary"]),
    )
    group: PR.S("Group", desc="Point group to smooth (empty = all)")
    attributes: PR.S("Attributes", "P", desc="Space-separated point attributes to smooth (e.g. P Cd mask)")
    method: PR.E("Method", [("TAUBIN", "Volume Preserving (Taubin)", ""), ("LAPLACE", "Laplacian", "")], desc="Taubin avoids mesh shrinkage; Laplacian relaxes strongly toward neighbor averages")
    strength: PR.F("Strength", 0.5, min=0.0, max=1.0, desc="Relaxation factor applied each iteration")
    iterations: PR.I("Iterations", 10, min=0, smax=200, desc="Number of smoothing passes")
    pin_boundary: PR.B("Pin Border Points", True, desc="Lock open boundary edges in place so holes do not shrink")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        e = g.edges()
        if not len(e) or p["iterations"] == 0:
            return g
        mask = group_points(g, p["group"], "POINT") if p["group"].strip() else np.ones(g.npoints, bool)
        if p["pin_boundary"]:
            mask = mask & ~boundary_points(g)
        lam = p["strength"]
        mu = -(lam + 0.02) if p["method"] == "TAUBIN" else None
        for name in p["attributes"].split():
            if name == "P":
                A = g.P.astype(np.float64)
            elif name in g.point and g.point[name].dtype.kind == "f":
                A = np.asarray(g.point[name], np.float64)
            else:
                continue
            A2 = A.reshape(len(A), -1).copy()
            for _ in range(p["iterations"]):
                for f in ((lam, mu) if mu is not None else (lam,)):
                    acc, cnt = _neighbor_avg(A2, e, g.npoints)
                    avg = acc / np.maximum(cnt, 1)[:, None]
                    A2[mask] += f * (avg[mask] - A2[mask])
            A2 = A2.reshape(A.shape)
            if name == "P":
                g.P = A2.astype(np.float32)
                g.point.pop("N", None)
            else:
                g.point[name] = A2.astype(np.float32)
        return g


# --------------------------------------------------------------------- Bend
class APR_GEO_bend(APR_Node, bpy.types.Node):
    """Bend, twist and taper along a capture axis"""
    bl_idname = "APR_GEO_bend"
    bl_label = "Bend"
    bl_icon = "MOD_SIMPLEDEFORM"
    CATEGORY = "Deform"
    PARAMS = ("group", ("Capture", ["origin", "direction", "length"]),
              ("Deform", ["bend", "up", "twist", "taper", "limit"]))
    group: PR.S("Group", desc="Point group to deform (empty = all)")
    origin: PR.V("Capture Origin", subtype="TRANSLATION", desc="Start point of the bend capture region")
    direction: PR.V("Capture Direction", (0.0, 0.0, 1.0), desc="Axis along which the bend/twist/taper progresses")
    length: PR.F("Capture Length", 1.0, min=1e-4, desc="Length of the active capture region along Capture Direction")
    bend: PR.F("Bend", 90.0, desc="Degrees over the capture length")
    up: PR.V("Up Vector (bend toward)", (1.0, 0.0, 0.0), desc="Direction toward which the geometry bends")
    twist: PR.F("Twist", 0.0, desc="Twist angle in degrees over the capture length")
    taper: PR.F("Taper", 1.0, min=0.0, desc="Scale at the end of the capture region")
    limit: PR.B("Limit Deformation to Capture Region", True, desc="Clamp deformation so geometry outside [0, Length] stays rigidly transformed")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if not g.npoints:
            return g
        mask = group_points(g, p["group"], "POINT") if p["group"].strip() else np.ones(g.npoints, bool)
        o = np.asarray(p["origin"], np.float64)
        d = np.asarray(p["direction"], np.float64)
        d = d / max(np.linalg.norm(d), 1e-12)
        b = np.asarray(p["up"], np.float64)
        b = b - d * b.dot(d)
        if np.linalg.norm(b) < 1e-9:
            b = np.cross(d, [0, 1, 0] if abs(d[1]) < 0.9 else [1, 0, 0])
        b /= np.linalg.norm(b)
        c = np.cross(d, b)
        L = p["length"]
        P = g.P.astype(np.float64) - o
        s = P @ d
        w = P @ b
        v = P @ c
        t = np.clip(s / L, 0, 1) if p["limit"] else s / L
        # taper
        k = 1.0 + (p["taper"] - 1.0) * t
        w, v = w * k, v * k
        # twist
        ang = np.radians(p["twist"]) * t
        ca, sa = np.cos(ang), np.sin(ang)
        w, v = w * ca - v * sa, w * sa + v * ca
        theta = math.radians(p["bend"])
        if abs(theta) > 1e-6:
            R = L / theta
            sc = np.clip(s, 0, L) if p["limit"] else s
            phi = theta * sc / L
            r = R - w
            ns = r * np.sin(phi)
            nw = R - r * np.cos(phi)
            extra = (s - sc)
            ns = ns + extra * np.cos(phi)
            nw = nw + extra * np.sin(phi)
            neg = s < 0
            ns = np.where(neg & p["limit"], s, ns)
            nw = np.where(neg & p["limit"], w, nw)
        else:
            ns, nw = s, w
        Q = o + ns[:, None] * d + nw[:, None] * b + v[:, None] * c
        out = g.P.astype(np.float64)
        out[mask] = Q[mask]
        g.P = out.astype(np.float32)
        g.point.pop("N", None)
        return g


# --------------------------------------------------------------------- Resample
def _interp(cum, t, A):
    A = np.asarray(A, np.float64)
    A2 = A.reshape(len(A), -1)
    out = np.stack([np.interp(t, cum, A2[:, j]) for j in range(A2.shape[1])], 1)
    return out.reshape((len(t),) + A.shape[1:])


def resample(g, sel, length=0.1, use_length=True, segments=10, curveu=True):
    if not g.nprims:
        return g
    pts_all, sizes, closed, src, cus, attrs = [], [], [], [], [], {}
    num_attrs = [k for k, v in g.point.items() if v.dtype.kind in "fiu"]
    base = 0
    keep_other = ~sel
    for i in np.where(sel)[0]:
        s, e = g.starts[i], g.starts[i + 1]
        idx = g.verts[s:e]
        if len(idx) < 2:
            continue
        cl = bool(g.closed[i])
        ring = np.concatenate([idx, idx[:1]]) if cl else idx
        Q = g.P[ring].astype(np.float64)
        seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        cum = np.concatenate(([0], np.cumsum(seg)))
        L = cum[-1]
        if L <= 0:
            continue
        n = max(1, int(math.ceil(L / max(length, 1e-9)))) if use_length else max(1, segments)
        t = np.linspace(0, L, n + 1)
        if cl:
            t = t[:-1]
        newQ = _interp(cum, t, Q)
        pts_all.append(newQ)
        for k in num_attrs:
            attrs.setdefault(k, []).append(_interp(cum, t, g.point[k][ring]))
        cus.append(t / L)
        sizes.append(len(t))
        closed.append(cl and len(t) >= 3)
        src.append(i)
        base += len(t)
    out = Geo()
    if pts_all:
        out.P = np.concatenate(pts_all).astype(np.float32)
        out.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        out.verts = np.arange(len(out.P), dtype=np.int64)
        out.closed = np.array(closed, bool)
        for k, parts in attrs.items():
            out.point[k] = np.concatenate(parts).astype(g.point[k].dtype if g.point[k].dtype.kind == "f" else np.float32)
        if curveu:
            out.point["curveu"] = np.concatenate(cus).astype(np.float32)
        src = np.array(src, np.int64)
        out.prim = {k: v[src] for k, v in g.prim.items()}
        out.rgroups = {k: v[src] for k, v in g.rgroups.items()}
        out.detail = dict(g.detail)
    if keep_other.any():
        out = Geo.merge([g.keep_prims(keep_other), out])
    return out


class APR_GEO_resample(APR_Node, bpy.types.Node):
    """Resample curves and polygon outlines into even segments"""
    bl_idname = "APR_GEO_resample"
    bl_label = "Resample"
    bl_icon = "CURVE_PATH"
    CATEGORY = "Modify"
    PARAMS = ("group", "use_length", "length", "segments", "curveu")
    group: PR.S("Group", desc="Curve/polygon primitive group to resample (empty = all)")
    use_length: PR.B("Maximum Segment Length", True, desc="Resample by target edge length instead of a fixed segment count")
    length: PR.F("Length", 0.1, min=1e-4, desc="Target spacing between resampled points along each curve")
    segments: PR.I("Maximum Segments", 10, min=1, desc="Exact number of segments per curve when Maximum Segment Length is off")
    curveu: PR.B("Curve U Attribute", True, desc="Write a 0..1 normalized arc-length 'curveu' point attribute")

    def parm_visible(self, name):
        if name == "length":
            return self.use_length
        if name == "segments":
            return not self.use_length
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        return resample(g, prim_sel(g, p["group"]), p["length"], p["use_length"], p["segments"], p["curveu"])


# --------------------------------------------------------------------- Sweep / Wire
def curve_frames(Q, closed, Nattr=None, upattr=None):
    m = len(Q)
    if m < 2:
        return np.tile(np.eye(3), (m, 1, 1))
    if closed:
        T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0)
    else:
        T = np.gradient(Q, axis=0)
    T = _nrm(T)
    X = np.zeros_like(T)
    if Nattr is not None:
        n = Nattr - T * np.einsum("ij,ij->i", Nattr, T)[:, None]
        X = _nrm(np.cross(n, T))
    elif upattr is not None:
        X = _nrm(np.cross(upattr, T))
    else:
        a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = _nrm(np.cross(a, T[0]))
        X[0] = x
        for i in range(1, m):
            v = np.cross(T[i - 1], T[i])
            sv = np.linalg.norm(v)
            if sv > 1e-9:
                ax = v / sv
                ang = math.atan2(sv, float(np.dot(T[i - 1], T[i])))
                ca, sa = math.cos(ang), math.sin(ang)
                x = x * ca + np.cross(ax, x) * sa + ax * np.dot(ax, x) * (1 - ca)
            x = x - T[i] * np.dot(x, T[i])
            x = x / max(np.linalg.norm(x), 1e-12)
            X[i] = x
    Y = np.cross(T, X)
    return np.stack([X, Y, T], 2)


def section_shape(kind, radius, columns, width):
    if kind == "ROUND":
        a = np.linspace(0, 2 * math.pi, max(3, columns), endpoint=False)
        return np.stack([np.cos(a) * radius, np.sin(a) * radius], 1), True
    if kind == "SQUARE":
        h = width * 0.5
        return np.array([[h, h], [-h, h], [-h, -h], [h, -h]], np.float64), True
    h = width * 0.5
    return np.array([[h, 0.0], [-h, 0.0]], np.float64), False


def sweep(curves, sec, sec_closed, scale=1.0, twist=0.0, caps=True, uv=True, sel=None):
    pieces = []
    nprims = curves.nprims
    sel = np.ones(nprims, bool) if sel is None else sel
    k = len(sec)
    Nattr = curves.point.get("N")
    upattr = curves.point.get("up")
    ps = curves.point.get("pscale")
    for i in np.where(sel)[0]:
        s, e = curves.starts[i], curves.starts[i + 1]
        idx = curves.verts[s:e]
        m = len(idx)
        if m < 2:
            continue
        cl = bool(curves.closed[i])
        Q = curves.P[idx].astype(np.float64)
        F = curve_frames(Q, cl, None if Nattr is None else np.asarray(Nattr[idx], np.float64),
                         None if upattr is None else np.asarray(upattr[idx], np.float64))
        sc = np.full(m, float(scale))
        if ps is not None:
            sc = sc * np.asarray(ps[idx], np.float64).reshape(m, -1)[:, 0]
        seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        cum = np.concatenate(([0], np.cumsum(seg)))
        L = max(cum[-1], 1e-12)
        if twist:
            ang = np.radians(twist) * cum / L
            ca, sa = np.cos(ang), np.sin(ang)
        else:
            ca, sa = np.ones(m), np.zeros(m)
        sx = sec[None, :, 0] * ca[:, None] - sec[None, :, 1] * sa[:, None]
        sy = sec[None, :, 0] * sa[:, None] + sec[None, :, 1] * ca[:, None]
        P = (Q[:, None, :] + (F[:, None, :, 0] * sx[..., None] + F[:, None, :, 1] * sy[..., None])
             * sc[:, None, None]).reshape(-1, 3)
        rows = m if cl else m - 1
        cols = k if sec_closed else k - 1
        r = np.arange(rows)
        c = np.arange(cols)
        R, Cc = np.meshgrid(r, c, indexing="ij")
        R2, C2 = (R + 1) % m, (Cc + 1) % k
        quads = np.stack([R * k + Cc, R * k + C2, R2 * k + C2, R2 * k + Cc], -1).reshape(-1, 4)
        g = Geo(P, quads)
        if uv:
            u = np.stack([Cc, Cc + 1, Cc + 1, Cc], -1).reshape(-1) / max(cols, 1)
            vv = np.concatenate([cum, [cum[-1] + np.linalg.norm(Q[0] - Q[-1])]]) if cl else cum
            Lv = max(vv[-1], 1e-12)
            rr = np.stack([R, R, R + 1, R + 1], -1).reshape(-1)
            g.vertex["uv"] = np.stack([u, vv[rr] / Lv, np.zeros(len(u))], 1).astype(np.float32)
        for name, a in curves.point.items():
            if name in ("N", "up", "pscale") or a.dtype.kind not in "fiu":
                continue
            g.point[name] = np.repeat(a[idx], k, axis=0)
        if caps and not cl and sec_closed and k >= 3:
            start = list(range(k - 1, -1, -1))
            end = [(m - 1) * k + j for j in range(k)]
            caps_g = Geo(P, [start, end])
            if uv:
                caps_g.vertex["uv"] = np.zeros((2 * k, 3), np.float32)
            caps_g.point = dict(g.point)
            g = Geo.merge([g, caps_g])
            g = fuse_index_dupes(g, len(P))
        for name, a in curves.prim.items():
            g.prim[name] = np.repeat(a[i:i + 1], g.nprims, axis=0)
        pieces.append(g)
    return Geo.merge(pieces) if pieces else Geo()


def fuse_index_dupes(g, n):
    """Merge points i and i + n created by merging two Geo built on the same point array."""
    if g.npoints != 2 * n:
        return g
    remap = np.concatenate([np.arange(n), np.arange(n)])
    out = g.copy()
    out.P = g.P[:n]
    out.point = {k: v[:n] for k, v in g.point.items()}
    out.pgroups = {k: v[:n] for k, v in g.pgroups.items()}
    out.verts = remap[g.verts]
    return out


SECTIONS = [("ROUND", "Round Tube", ""), ("SQUARE", "Square Tube", ""), ("RIBBON", "Ribbon", ""),
            ("INPUT", "Second Input", "Cross-section from input 2 (its XY plane)")]


class APR_GEO_sweep(APR_Node, bpy.types.Node):
    """Sweep a cross-section along curves (built-in tube/square/ribbon or input 2)"""
    bl_idname = "APR_GEO_sweep"
    bl_label = "Sweep"
    bl_icon = "MOD_SCREW"
    CATEGORY = "Modify"
    INPUTS = ("Backbone Curves", "Cross Section")
    PARAMS = (
        ("Cross Section", ["surface", "radius", "columns", "section_width", "scale", "twist"]),
        ("Output & Selection", ["end_caps", "uv", "group"]),
    )
    group: PR.S("Curve Group", desc="Backbone curve primitive group to sweep along (empty = all)")
    surface: PR.E("Surface Shape", SECTIONS, desc="Built-in profile (Round, Square, Ribbon) or custom 2D profile from Input 2")
    radius: PR.F("Radius", 0.05, min=0.0, desc="Cross-section radius for Round Tube profile")
    columns: PR.I("Columns", 8, min=3, max=128, desc="Number of radial divisions around a Round Tube profile")
    section_width: PR.F("Width", 0.1, min=0.0, desc="Cross-section width for Square Tube or Ribbon profile")
    scale: PR.F("Scale", 1.0, desc="Global scale multiplier on the swept profile (multiplies point pscale)")
    twist: PR.F("Twist", 0.0, desc="Total twist angle in degrees applied from curve start to end")
    end_caps: PR.B("End Caps", True, desc="Cap the start and end openings of open swept tubes")
    uv: PR.B("Compute UVs", True, desc="Generate clean arc-length UVs along the swept surface")

    def parm_visible(self, name):
        if name in ("radius", "columns"):
            return self.surface == "ROUND"
        if name == "section_width":
            return self.surface in ("SQUARE", "RIBBON")
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if p["surface"] == "INPUT":
            sg = ins[1]
            if sg is None or not sg.npoints:
                return Geo()
            if sg.nprims:
                s0, s1 = sg.starts[0], sg.starts[1]
                sec = sg.P[sg.verts[s0:s1], :2].astype(np.float64)
                closed = bool(sg.closed[0])
            else:
                sec, closed = sg.P[:, :2].astype(np.float64), False
        else:
            sec, closed = section_shape(p["surface"], p["radius"], p["columns"], p["section_width"])
        return sweep(g, sec, closed, p["scale"], p["twist"], p["end_caps"], p["uv"], prim_sel(g, p["group"]))


class APR_GEO_wire(APR_Node, bpy.types.Node):
    """Build round tubes around curves and polygon outlines"""
    bl_idname = "APR_GEO_wire"
    bl_label = "Wire"
    bl_icon = "MOD_WIREFRAME"
    CATEGORY = "Modify"
    PARAMS = ("radius", "divisions", "edges", "end_caps")
    radius: PR.F("Wire Radius", 0.02, min=0.0, desc="Radius of the generated wire tubes (multiplied by @pscale if present)")
    divisions: PR.I("Divisions", 8, min=3, max=64, desc="Number of radial sides around each wire tube")
    edges: PR.B("Every Edge", False, desc="A tube per edge instead of per curve / outline")
    end_caps: PR.B("End Caps", True, desc="Close the ends of open wire segments with cap faces")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if p["edges"]:
            e = g.edges()
            if not len(e):
                return Geo()
            c = Geo(g.P, e, closed=False)
            c.point = {k: v for k, v in g.point.items() if k == "pscale"}
        else:
            c = g
        sec, closed = section_shape("ROUND", p["radius"], p["divisions"], 0)
        return sweep(c, sec, closed, 1.0, 0.0, p["end_caps"], True)


CLASSES = (APR_GEO_extrude, APR_GEO_subdivide, APR_GEO_fuse, APR_GEO_clean, APR_GEO_normal, APR_GEO_facet,
           APR_GEO_reverse, APR_GEO_noisedisplace, APR_GEO_inflate, APR_GEO_smooth, APR_GEO_bend, APR_GEO_resample,
           APR_GEO_sweep, APR_GEO_wire)
