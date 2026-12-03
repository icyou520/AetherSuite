"""Everyday procedural nodes: Match Size, Trail, Attribute Transfer, Attribute Blur, Measure, Ray, Copy & Transform,
Sort, Clip, Mirror, Carve, UV Project, Point Deform, Boolean, Voronoi Fracture."""

import fnmatch
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .. import carrier as CR
from .. import cook as C
from .. import meshio
from .. import params as PR
from ..geo import Geo, parse_group, triangles, trs
from ..trees import APR_Node

_JUST = [("NONE", "None", ""), ("CENTER", "Center", ""), ("MIN", "Min", ""), ("MAX", "Max", "")]


def _kdtree(P):
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    return kd


def _bvh(geo):
    tris, _tv, psrc = triangles(geo)
    if not len(tris):
        return None, psrc
    return BVHTree.FromPolygons(geo.P.tolist(), tris.tolist()), psrc


def _bisect_cap(bm, co, no, clear_inner=False, clear_outer=False, cap=False):
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    res = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=no,
                                 clear_inner=clear_inner, clear_outer=clear_outer)
    if cap:
        edges = [e for e in res.get("geom_cut", ()) if isinstance(e, bmesh.types.BMEdge)]
        if edges:
            bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=True, edges=edges)


def _match_names(avail, pattern):
    pats = [w for w in pattern.replace(",", " ").split() if w]
    if not pats:
        return []
    return [k for k in avail if any(fnmatch.fnmatchcase(k, pt) for pt in pats)]


# ------------------------------------------------------------------ Match Size
class APR_GEO_matchsize(APR_Node, bpy.types.Node):
    """Center, sit on ground, or fit bounds to Input 2 (Match Size)"""
    bl_idname = "APR_GEO_matchsize"
    bl_label = "Match Size"
    bl_icon = "MOD_LENGTH"
    CATEGORY = "Modify"
    INPUTS = ("Geometry", "Target Bounds")
    PARAMS = ("justify_x", "justify_y", "justify_z", "scale_to_fit", "uniform_scale", "offset")
    justify_x: PR.E("Justify X", _JUST, "CENTER", desc="Align geometry along X to target Min, Center, Max, or leave unchanged")
    justify_y: PR.E("Justify Y", _JUST, "CENTER", desc="Align geometry along Y to target Min, Center, Max, or leave unchanged")
    justify_z: PR.E("Justify Z", _JUST, "MIN", desc="Align geometry along Z (Min sits geometry flush on ground Z=0)")
    scale_to_fit: PR.B("Scale to Fit", False, desc="Scale geometry to match Input 2's bounds (or unit box)")
    uniform_scale: PR.B("Uniform Scale", True, desc="Preserve aspect ratio when scaling to fit target bounds")
    offset: PR.V("Offset", subtype="TRANSLATION", desc="Extra translation offset applied after justification")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        lo, hi = g.bbox()
        sz = hi - lo
        ref = ins[1]
        if ref is not None and ref.npoints:
            tlo, thi = ref.bbox()
        else:
            tlo, thi = np.array([-0.5, -0.5, 0.0], np.float32), np.array([0.5, 0.5, 1.0], np.float32)
        tsz = thi - tlo
        sc = np.ones(3, np.float64)
        if p["scale_to_fit"]:
            ratios = np.where(sz > 1e-8, tsz / np.maximum(sz, 1e-8), 1.0)
            if p["uniform_scale"]:
                active = sz > 1e-8
                r = float(ratios[active].min()) if active.any() else 1.0
                sc[:] = r
            else:
                sc = ratios
        # Scale around current bbox center, then justify
        c0 = 0.5 * (lo + hi)
        lo_s = (lo - c0) * sc + c0
        hi_s = (hi - c0) * sc + c0
        cs = 0.5 * (lo_s + hi_s)
        tc = 0.5 * (tlo + thi)
        tr = np.zeros(3, np.float64)
        for ax, key in enumerate(("justify_x", "justify_y", "justify_z")):
            mode = p[key]
            if mode == "CENTER":
                tr[ax] = tc[ax] - cs[ax]
            elif mode == "MIN":
                tr[ax] = tlo[ax] - lo_s[ax]
            elif mode == "MAX":
                tr[ax] = thi[ax] - hi_s[ax]
        tr += np.asarray(p["offset"], np.float64)
        M = np.eye(4)
        M[:3, :3] = np.diag(sc)
        M[:3, 3] = c0 - c0 * sc + tr
        return g.transform(M)


# ------------------------------------------------------------------ Trail
class APR_GEO_trail(APR_Node, bpy.types.Node):
    """Compute velocity (v) across frames, or build motion trails / ribbons from previous frames"""
    bl_idname = "APR_GEO_trail"
    bl_label = "Trail"
    bl_icon = "FORCE_CURVE"
    CATEGORY = "Modify"
    OWN_INPUTS = True
    TIME_DEP = True
    PARAMS = ("result", "length", "increment", "v_scale")
    result: PR.E("Result", [
        ("VELOCITY", "Compute Velocity", "Write point velocity v from frame difference"),
        ("CONNECT", "Connect as Polygons", "Connect each point's trail across frames into polylines"),
        ("COPIES", "Preserve Original", "Merge copies from previous frames"),
    ], desc="Compute per-point velocity v, connect motion trails into curves, or keep ghost copies")
    length: PR.I("Trail Length", 8, min=1, max=200, desc="Number of historical frame samples to trail")
    increment: PR.F("Trail Increment", 1.0, min=0.05, smax=10.0, desc="Frame step between successive trail samples (or velocity delta)")
    v_scale: PR.F("Velocity Scale", 1.0, desc="Multiplier applied to computed velocity vectors")

    def gather(self, ctx, p):
        if p["result"] == "VELOCITY":
            dt = max(p["increment"], 1e-3)
            g0, k0 = C.gather_inputs(self, ctx)
            gp, kp = C.gather_inputs(self, ctx.at_frame(ctx.frame - dt))
            return [g0[0], gp[0]], (k0, kp)
        frames = [ctx.frame - i * p["increment"] for i in range(p["length"])]
        geos, keys = [], []
        for f in frames:
            gs, ks = C.gather_inputs(self, ctx.at_frame(f))
            geos.append(gs[0][0] if gs and gs[0] else Geo())
            keys.append(ks)
        return [geos], tuple(keys)

    def cook(self, ctx, ins, p):
        mode = p["result"]
        if mode == "VELOCITY":
            g = ins[0].copy()
            gp = ins[1]
            dt = max(p["increment"], 1e-3) / max(ctx.fps, 1.0)
            if gp is not None and gp.npoints == g.npoints and g.npoints:
                v = ((g.P - gp.P) / dt) * p["v_scale"]
            else:
                v = np.zeros((g.npoints, 3), np.float32)
            g.point["v"] = v.astype(np.float32)
            return g
        samples = [g for g in ins.all(0) if g is not None and g.npoints]
        if not samples:
            return Geo()
        if mode == "COPIES":
            return Geo.merge(samples)
        # CONNECT: polyline per point across samples (oldest -> newest)
        samples = list(reversed(samples))
        n = min(g.npoints for g in samples)
        k = len(samples)
        if k < 2 or n == 0:
            return samples[-1]
        P = np.concatenate([g.P[:n] for g in samples], axis=0).astype(np.float32)
        idx = np.arange(k, dtype=np.int64)[None, :] * n + np.arange(n, dtype=np.int64)[:, None]
        out = Geo(P, idx, closed=False)
        out.point["curveu"] = np.repeat(np.linspace(0.0, 1.0, k, dtype=np.float32), n)
        return out


# ------------------------------------------------------------------ Attribute Transfer
class APR_GEO_attribtransfer(APR_Node, bpy.types.Node):
    """Transfer point attributes from Input 2 by proximity with distance threshold & smooth blend"""
    bl_idname = "APR_GEO_attribtransfer"
    bl_label = "Attribute Transfer"
    bl_icon = "MOD_DATA_TRANSFER"
    CATEGORY = "Attribute"
    INPUTS = ("Target", "Source")
    PARAMS = ("attribs", "distance", "blend", "samples")
    attribs: PR.S("Point Attributes", "*", desc="Space-separated names or wildcards (* for all)")
    distance: PR.F("Distance Threshold", 0.5, min=0.0, smax=10.0, desc="Distance within which target points receive full 100% attribute weight")
    blend: PR.F("Blend Width", 0.5, min=0.0, smax=10.0, desc="Smooth falloff zone beyond Distance Threshold where transferred values fade out")
    samples: PR.I("Max Samples", 4, min=1, max=32, desc="Number of nearest source points blended together per target point")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        src = ins[1]
        if src is None or not src.npoints or not g.npoints:
            return g
        names = _match_names(src.point.keys(), p["attribs"])
        if not names:
            return g
        kd = _kdtree(src.P)
        k = min(p["samples"], src.npoints)
        d_thr = float(p["distance"])
        blend = float(p["blend"])
        d_max = d_thr + blend
        idx_arr = np.zeros((g.npoints, k), np.int64)
        w_arr = np.zeros((g.npoints, k), np.float32)
        hit = np.zeros(g.npoints, np.float32)
        for i, pt in enumerate(g.P):
            found = kd.find_n(pt, k)
            if not found:
                continue
            ds = np.array([f[2] for f in found], np.float32)
            ids = np.array([f[1] for f in found], np.int64)
            idx_arr[i, :len(ids)] = ids
            d0 = float(ds[0])
            if d0 <= d_thr:
                h = 1.0
            elif blend > 1e-6 and d0 < d_max:
                t = (d0 - d_thr) / blend
                h = 1.0 - (3 * t * t - 2 * t * t * t)
            else:
                h = 0.0
            hit[i] = h
            if h > 0.0:
                ws = 1.0 / np.maximum(ds, 1e-6)
                ws[ds > max(d_max, 1e-6)] = 0.0
                s = float(ws.sum())
                if s <= 1e-9:
                    ws = np.zeros_like(ws)
                    ws[0] = 1.0
                else:
                    ws /= s
                w_arr[i, :len(ws)] = ws
        for name in names:
            sv = src.point[name]
            if sv.dtype.kind in ("O", "U", "S", "b"):
                cur = g.point.get(name, np.full(g.npoints, "" if sv.dtype.kind != "b" else False, sv.dtype)).copy()
                m = hit > 0.5
                cur[m] = sv[idx_arr[m, 0]]
                g.point[name] = cur
                continue
            svf = sv.astype(np.float32)
            if svf.ndim == 1:
                val = (svf[idx_arr] * w_arr).sum(axis=1)
                cur = g.point.get(name, np.zeros(g.npoints, np.float32)).astype(np.float32)
                out = cur * (1.0 - hit) + val * hit
            else:
                val = (svf[idx_arr] * w_arr[:, :, None]).sum(axis=1)
                cur = g.point.get(name, np.zeros((g.npoints,) + svf.shape[1:], np.float32)).astype(np.float32)
                out = cur * (1.0 - hit[:, None]) + val * hit[:, None]
            g.point[name] = out.astype(sv.dtype if sv.dtype.kind == "f" else np.float32)
        return g


# ------------------------------------------------------------------ Attribute Blur
class APR_GEO_attribblur(APR_Node, bpy.types.Node):
    """Smooth any point attribute (P, Cd, masks, vectors) across mesh neighbors"""
    bl_idname = "APR_GEO_attribblur"
    bl_label = "Attribute Blur"
    bl_icon = "SMOOTHCURVE"
    CATEGORY = "Attribute"
    PARAMS = ("attribs", "group", "iterations", "strength")
    attribs: PR.S("Attributes", "Cd", desc="Point attribute names (including P)")
    group: PR.S("Group", desc="Optional point group to blur (empty = all points)")
    iterations: PR.I("Blurring Iterations", 5, min=1, max=200, desc="Number of neighbor-averaging blur passes")
    strength: PR.F("Step Size", 0.5, min=0.0, max=1.0, desc="Blend weight per blur iteration (higher = stronger smoothing)")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if not g.npoints:
            return g
        e = g.edges()
        if not len(e):
            return g
        mask = parse_group(g, p["group"], "point") if p["group"].strip() else np.ones(g.npoints, bool)
        a, b = e[:, 0], e[:, 1]
        deg = np.zeros(g.npoints, np.float32)
        np.add.at(deg, a, 1.0)
        np.add.at(deg, b, 1.0)
        deg = np.maximum(deg, 1.0)
        w = float(p["strength"])
        names = [nm for nm in p["attribs"].replace(",", " ").split() if nm]
        for name in names:
            if name == "P":
                arr = g.P.astype(np.float32).copy()
            elif name in g.point and g.point[name].dtype.kind in ("f", "i", "u"):
                arr = g.point[name].astype(np.float32).copy()
            else:
                continue
            for _ in range(p["iterations"]):
                acc = np.zeros_like(arr)
                np.add.at(acc, a, arr[b])
                np.add.at(acc, b, arr[a])
                avg = acc / (deg[:, None] if arr.ndim > 1 else deg)
                arr[mask] = arr[mask] * (1.0 - w) + avg[mask] * w
            if name == "P":
                g.P = arr
            else:
                g.point[name] = arr
        return g


# ------------------------------------------------------------------ Measure
class APR_GEO_measure(APR_Node, bpy.types.Node):
    """Measure primitive area, perimeter, or point curvature into an attribute"""
    bl_idname = "APR_GEO_measure"
    bl_label = "Measure"
    bl_icon = "DRIVER_DISTANCE"
    CATEGORY = "Attribute"
    PARAMS = ("measure", "attr_name")
    measure: PR.E("Measure", [
        ("AREA", "Area (Primitive)", ""),
        ("PERIMETER", "Perimeter (Primitive)", ""),
        ("CURVATURE", "Curvature (Point)", "Signed mean curvature approximation from neighbor offsets"),
    ], desc="Geometric quantity to compute (polygon Area, Perimeter, or point Curvature)")
    attr_name: PR.S("Attribute Name", "area", desc="Output attribute name storing the measured value")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        name = p["attr_name"].strip() or p["measure"].lower()
        if p["measure"] == "AREA":
            g.prim[name] = g.prim_areas().astype(np.float32)
        elif p["measure"] == "PERIMETER":
            if not g.nprims:
                g.prim[name] = np.zeros(0, np.float32)
                return g
            P = g.P[g.verts]
            nxt = np.arange(g.nverts) + 1
            last = g.starts[1:] - 1
            nxt[last] = g.starts[:-1]
            el = np.linalg.norm(P[nxt] - P, axis=1)
            el[last[~g.closed]] = 0.0
            per = np.zeros(g.nprims, np.float64)
            np.add.at(per, g.vert_prim(), el)
            g.prim[name] = per.astype(np.float32)
        else:
            curv = np.zeros(g.npoints, np.float32)
            e = g.edges()
            if len(e) and g.npoints:
                N = g.normals()
                a, b = e[:, 0], e[:, 1]
                avg = np.zeros_like(g.P)
                deg = np.zeros(g.npoints, np.float32)
                np.add.at(avg, a, g.P[b])
                np.add.at(avg, b, g.P[a])
                np.add.at(deg, a, 1.0)
                np.add.at(deg, b, 1.0)
                avg /= np.maximum(deg, 1.0)[:, None]
                # Positive on convex peaks (neighbors lie behind normal), negative in concavities
                curv = -np.einsum("ij,ij->i", avg - g.P, N).astype(np.float32)
            g.point[name] = curv
        return g


# ------------------------------------------------------------------ Ray
class APR_GEO_ray(APR_Node, bpy.types.Node):
    """Project points onto Input 2 along normals or closest surface point"""
    bl_idname = "APR_GEO_ray"
    bl_label = "Ray"
    bl_icon = "SNAP_FACE"
    CATEGORY = "Modify"
    INPUTS = ("Geometry", "Collision Geometry")
    PARAMS = ("method", "direction", "max_dist", "lift", "transform_points", "dist_attr", "hit_group")
    method: PR.E("Method", [("CLOSEST", "Minimum Distance", "Snap to closest point on Input 2"),
                            ("PROJECT", "Project Rays", "Cast rays along point N or Direction")], desc="Find closest point on collision surface or project rays along a direction")
    direction: PR.V("Direction", (0.0, 0.0, -1.0), desc="Ray direction when N is absent (or non-zero override)")
    max_dist: PR.F("Max Distance", 100.0, min=0.0, desc="Maximum ray cast or closest-point search distance")
    lift: PR.F("Lift", 0.0, desc="Offset along hit normal")
    transform_points: PR.B("Transform Points", True, desc="Move points onto the hit location (turn off to only record distance and hit group)")
    dist_attr: PR.S("Distance Attribute", "dist", desc="Point float attribute storing distance to the hit surface")
    hit_group: PR.S("Hit Group", "rayHit", desc="Point group populated with points that successfully hit the collision surface")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        col = ins[1]
        if col is None or not col.nprims or not g.npoints:
            return g
        bvh, _ = _bvh(col)
        if bvh is None:
            return g
        P = g.P.copy()
        dists = np.zeros(g.npoints, np.float32)
        hits = np.zeros(g.npoints, bool)
        N = g.point.get("N")
        dvec = Vector(p["direction"])
        use_n = N is not None and N.shape == (g.npoints, 3) and dvec.length < 1e-6
        if dvec.length >= 1e-6:
            dvec.normalize()
        md = float(p["max_dist"])
        lift = float(p["lift"])
        for i, pt in enumerate(P):
            v = Vector(pt)
            if p["method"] == "CLOSEST":
                loc, nrm, idx, dist = bvh.find_nearest(v, md)
            else:
                ray_d = Vector(N[i]).normalized() if use_n else dvec
                loc, nrm, idx, dist = bvh.ray_cast(v, ray_d, md)
            if loc is not None:
                hits[i] = True
                dists[i] = dist
                if p["transform_points"]:
                    P[i] = (loc + nrm * lift)[:]
        g.P = P
        if p["dist_attr"].strip():
            g.point[p["dist_attr"].strip()] = dists
        if p["hit_group"].strip():
            g.pgroups[p["hit_group"].strip()] = hits
        return g


# ------------------------------------------------------------------ Copy and Transform
class APR_GEO_copyxform(APR_Node, bpy.types.Node):
    """Duplicate geometry N times with incremental translate, rotate and scale"""
    bl_idname = "APR_GEO_copyxform"
    bl_label = "Copy and Transform"
    bl_icon = "MOD_ARRAY"
    CATEGORY = "Modify"
    PARAMS = (
        ("Copies", ["count", "translate", "rotate", "scale", "uniform_scale"]),
        ("Pivot & Attributes", ["pivot", "copy_attr"]),
    )
    count: PR.I("Total Number", 4, min=1, smax=100, desc="Total number of copies to generate (including the original)")
    translate: PR.V("Translate", (1.2, 0.0, 0.0), subtype="TRANSLATION", desc="Incremental translation applied between consecutive copies")
    rotate: PR.V("Rotate", desc="Incremental Euler rotation in degrees applied per copy")
    scale: PR.V("Scale", (1.0, 1.0, 1.0), desc="Incremental non-uniform scale multiplier applied per copy")
    uniform_scale: PR.F("Uniform Scale", 1.0, desc="Incremental uniform scale multiplier applied per copy")
    pivot: PR.V("Pivot", subtype="TRANSLATION", desc="Pivot point for each copy's incremental rotation and scaling")
    copy_attr: PR.B("Copy Number Attribute", True, desc="Write a 0..N-1 'copynum' attribute on each copy's points and primitives")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        step = trs(p["translate"], p["rotate"], np.asarray(p["scale"]) * p["uniform_scale"], p["pivot"])
        M = np.eye(4)
        copies = []
        for i in range(p["count"]):
            c = g.transform(M) if i > 0 else g.copy()
            if p["copy_attr"]:
                c.prim["copynum"] = np.full(c.nprims, i, np.int32)
                c.point["copynum"] = np.full(c.npoints, i, np.int32)
            copies.append(c)
            M = step @ M
        return Geo.merge(copies)


# ------------------------------------------------------------------ Sort
_SORT_MODES = [
    ("NONE", "No Change", ""), ("X", "By X", ""), ("Y", "By Y", ""), ("Z", "By Z", ""),
    ("VECTOR", "Along Vector", ""), ("PROXIMITY", "By Proximity to Point", ""),
    ("RANDOM", "Random", ""), ("SHIFT", "Shift", ""), ("REVERSE", "Reverse", ""),
]


class APR_GEO_sort(APR_Node, bpy.types.Node):
    """Reorder point or primitive numbers by axis, proximity, vector, random, shift, or reverse"""
    bl_idname = "APR_GEO_sort"
    bl_label = "Sort"
    bl_icon = "SORTALPHA"
    CATEGORY = "Utility"
    PARAMS = ("target", "mode", "vector", "point_ref", "seed", "offset", "reverse")
    target: PR.E("Sort", [("POINT", "Points", ""), ("PRIM", "Primitives", "")], desc="Choose whether to reorder point numbers or primitive numbers")
    mode: PR.E("Order", _SORT_MODES, "X", desc="Sorting criterion (coordinate axis, vector projection, proximity, random, shift, or reverse)")
    vector: PR.V("Vector", (1.0, 0.0, 0.0), desc="Direction vector used when Order is Along Vector")
    point_ref: PR.V("Point", subtype="TRANSLATION", desc="Reference point used when Order is By Proximity to Point")
    seed: PR.I("Seed", 0, desc="Random shuffle seed when Order is Random")
    offset: PR.I("Shift", 0, desc="Cyclic index offset when Order is Shift")
    reverse: PR.B("Reverse", False, desc="Reverse the resulting sort order")

    def parm_visible(self, name):
        return {"vector": self.mode == "VECTOR", "point_ref": self.mode == "PROXIMITY",
                "seed": self.mode == "RANDOM", "offset": self.mode == "SHIFT"}.get(name, True)

    def _order(self, pos, p):
        n = len(pos)
        m = p["mode"]
        if m == "NONE" or n <= 1:
            order = np.arange(n, dtype=np.int64)
        elif m in ("X", "Y", "Z"):
            order = np.argsort(pos[:, "XYZ".index(m)], kind="mergesort")
        elif m == "VECTOR":
            order = np.argsort(pos @ np.asarray(p["vector"], np.float64), kind="mergesort")
        elif m == "PROXIMITY":
            order = np.argsort(np.linalg.norm(pos - np.asarray(p["point_ref"], np.float64), axis=1), kind="mergesort")
        elif m == "RANDOM":
            order = np.random.default_rng(p["seed"]).permutation(n)
        elif m == "SHIFT":
            order = np.roll(np.arange(n, dtype=np.int64), int(p["offset"]))
        elif m == "REVERSE":
            order = np.arange(n - 1, -1, -1, dtype=np.int64)
        else:
            order = np.arange(n, dtype=np.int64)
        if p["reverse"] and m != "REVERSE":
            order = order[::-1]
        return order

    def cook(self, ctx, ins, p):
        g = ins.first()
        if p["target"] == "POINT":
            if not g.npoints:
                return g
            order = self._order(g.P, p)
            inv = np.empty_like(order)
            inv[order] = np.arange(g.npoints, dtype=np.int64)
            out = g.copy()
            out.P = g.P[order]
            out.verts = inv[g.verts]
            out.point = {k: v[order] for k, v in g.point.items()}
            out.pgroups = {k: v[order] for k, v in g.pgroups.items()}
            return out
        if not g.nprims:
            return g
        order = self._order(g.prim_centers(), p)
        sizes = g.sizes()
        new_sizes = sizes[order]
        vs = np.concatenate([g.verts[g.starts[i]:g.starts[i + 1]] for i in order])
        vidx = np.concatenate([np.arange(g.starts[i], g.starts[i + 1], dtype=np.int64) for i in order])
        out = g.copy()
        out.starts = np.concatenate(([0], np.cumsum(new_sizes))).astype(np.int64)
        out.verts = vs
        out.closed = g.closed[order]
        out.prim = {k: v[order] for k, v in g.prim.items()}
        out.rgroups = {k: v[order] for k, v in g.rgroups.items()}
        out.vertex = {k: v[vidx] for k, v in g.vertex.items()}
        return out


# ------------------------------------------------------------------ Clip
class APR_GEO_clip(APR_Node, bpy.types.Node):
    """Slice geometry with a plane (keep above, below, or split both sides)"""
    bl_idname = "APR_GEO_clip"
    bl_label = "Clip"
    bl_icon = "MOD_DECIM"
    CATEGORY = "Polygon"
    PARAMS = ("keep", "origin", "direction", "cap")
    keep: PR.E("Keep", [("ABOVE", "Primitives Above the Plane", ""),
                        ("BELOW", "Primitives Below the Plane", ""),
                        ("BOTH", "All Primitives (Slice Only)", "")], desc="Keep geometry above the plane, below it, or slice without deleting either side")
    origin: PR.V("Origin", subtype="TRANSLATION", desc="Point on the clipping plane")
    direction: PR.V("Direction", (0.0, 0.0, 1.0), desc="Normal vector defining the 'above' side of the clipping plane")
    cap: PR.B("Cap Cut", False, desc="Fill the open cross-section created by the clip plane with cap faces")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return g
        no = Vector(p["direction"])
        if no.length < 1e-8:
            no = Vector((0, 0, 1))
        no.normalize()
        co = Vector(p["origin"])
        me = bpy.data.meshes.new("APR_clip")
        try:
            meshio.to_mesh(g, me)
            bm = bmesh.new()
            bm.from_mesh(me)
            _bisect_cap(bm, co, no, clear_inner=(p["keep"] == "ABOVE"),
                        clear_outer=(p["keep"] == "BELOW"), cap=bool(p["cap"] and p["keep"] != "BOTH"))
            bm.normal_update()
            bm.to_mesh(me)
            bm.free()
            return meshio.from_mesh(me)
        finally:
            bpy.data.meshes.remove(me)


# ------------------------------------------------------------------ Mirror
class APR_GEO_mirror(APR_Node, bpy.types.Node):
    """Mirror geometry across a plane (optionally keeping the original and fusing the seam)"""
    bl_idname = "APR_GEO_mirror"
    bl_label = "Mirror"
    bl_icon = "MOD_MIRROR"
    CATEGORY = "Polygon"
    PARAMS = ("origin", "direction", "keep_original", "fuse", "fuse_dist")
    origin: PR.V("Origin", subtype="TRANSLATION", desc="Point lying on the mirror symmetry plane")
    direction: PR.V("Direction", (1.0, 0.0, 0.0), desc="Normal vector of the mirror symmetry plane")
    keep_original: PR.B("Keep Original", True, desc="Keep both original and mirrored halves merged together")
    fuse: PR.B("Consolidate Seam", True, desc="Weld coincident points along the mirror seam")
    fuse_dist: PR.F("Distance", 1e-4, min=0.0, desc="Weld tolerance distance along the mirror plane")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        n = np.asarray(p["direction"], np.float64)
        ln = np.linalg.norm(n)
        n = n / ln if ln > 1e-8 else np.array([1.0, 0.0, 0.0])
        o = np.asarray(p["origin"], np.float64)
        R = np.eye(3) - 2.0 * np.outer(n, n)
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = o - R @ o
        mir = g.transform(M).reverse()
        out = Geo.merge([g, mir]) if p["keep_original"] else mir
        if p["keep_original"] and p["fuse"] and p["fuse_dist"] > 0 and out.nprims:
            me = bpy.data.meshes.new("APR_mir")
            try:
                meshio.to_mesh(out, me)
                bm = bmesh.new()
                bm.from_mesh(me)
                bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(p["fuse_dist"]))
                bm.to_mesh(me)
                bm.free()
                out = meshio.from_mesh(me)
            finally:
                bpy.data.meshes.remove(me)
        return out


# ------------------------------------------------------------------ Carve
class APR_GEO_carve(APR_Node, bpy.types.Node):
    """Trim curves/polylines from First U to Second U (0..1)"""
    bl_idname = "APR_GEO_carve"
    bl_label = "Carve"
    bl_icon = "CURVE_PATH"
    CATEGORY = "Modify"
    PARAMS = ("first_u", "second_u")
    first_u: PR.F("First U", 0.0, min=0.0, max=1.0, desc="Start trim position along the curve (0 = start, 1 = end)")
    second_u: PR.F("Second U", 0.5, min=0.0, max=1.0, desc="End trim position along the curve (animate for curve growth)")

    def cook(self, ctx, ins, p):
        g = ins.first()
        u0, u1 = float(p["first_u"]), float(p["second_u"])
        if u1 < u0:
            u0, u1 = u1, u0
        if not g.nprims or u1 - u0 < 1e-7:
            return Geo()
        pts, prims, us = [], [], []
        off = 0
        for pi in range(g.nprims):
            vi = g.verts[g.starts[pi]:g.starts[pi + 1]]
            if len(vi) < 2:
                continue
            cp = g.P[vi]
            if g.closed[pi]:
                cp = np.vstack([cp, cp[:1]])
            seg = np.linalg.norm(np.diff(cp, axis=0), axis=1)
            cum = np.concatenate(([0.0], np.cumsum(seg)))
            tot = float(cum[-1])
            if tot < 1e-9:
                continue
            cu = cum / tot

            def sample(u):
                k = int(np.searchsorted(cu, u, side="right")) - 1
                k = min(max(k, 0), len(cp) - 2)
                du = max(cu[k + 1] - cu[k], 1e-9)
                t = (u - cu[k]) / du
                return cp[k] * (1.0 - t) + cp[k + 1] * t

            mid = (cu > u0 + 1e-6) & (cu < u1 - 1e-6)
            new_p = np.vstack([sample(u0)[None], cp[mid], sample(u1)[None]])
            new_u = np.concatenate(([u0], cu[mid], [u1]))
            pts.append(new_p)
            us.append(new_u)
            prims.append(np.arange(off, off + len(new_p), dtype=np.int64))
            off += len(new_p)
        if not pts:
            return Geo()
        out = Geo(np.vstack(pts), prims, closed=False)
        out.point["curveu"] = np.concatenate(us).astype(np.float32)
        return out


# ------------------------------------------------------------------ UV Project
class APR_GEO_uvproject(APR_Node, bpy.types.Node):
    """Project planar, cylindrical, spherical, or box UVs into vertex['uv']"""
    bl_idname = "APR_GEO_uvproject"
    bl_label = "UV Project"
    bl_icon = "UV"
    CATEGORY = "Attribute"
    PARAMS = ("projection", "axis", "scale", "offset")
    projection: PR.E("Projection", [
        ("BOX", "Triplanar Box", "Project each face onto its dominant axis"),
        ("PLANAR", "Planar", ""),
        ("CYLINDRICAL", "Cylindrical", ""),
        ("SPHERICAL", "Spherical", ""),
    ], desc="UV mapping projection style")
    axis: PR.E("Axis", [("Z", "Z", ""), ("Y", "Y", ""), ("X", "X", "")], desc="Primary projection axis for Planar, Cylindrical, or Spherical mapping")
    scale: PR.V("UV Scale", (1.0, 1.0), subtype="XYZ", size=2, desc="UV tiling scale in U and V")
    offset: PR.V("UV Offset", (0.0, 0.0), subtype="XYZ", size=2, desc="UV offset shift in U and V")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if not g.nverts:
            return g
        P = g.P[g.verts]
        lo, hi = g.bbox()
        c = 0.5 * (lo + hi)
        sz = np.maximum(hi - lo, 1e-6)
        ax = "XYZ".index(p["axis"])
        u_ax, v_ax = [i for i in range(3) if i != ax]
        proj = p["projection"]
        if proj == "PLANAR":
            uv = np.stack([(P[:, u_ax] - lo[u_ax]) / sz[u_ax], (P[:, v_ax] - lo[v_ax]) / sz[v_ax]], 1)
        elif proj == "CYLINDRICAL":
            q = P - c
            ang = (np.arctan2(q[:, v_ax], q[:, u_ax]) / (2.0 * math.pi)) + 0.5
            h = (P[:, ax] - lo[ax]) / sz[ax]
            uv = np.stack([ang, h], 1)
        elif proj == "SPHERICAL":
            q = P - c
            r = np.maximum(np.linalg.norm(q, axis=1), 1e-6)
            ang = (np.arctan2(q[:, v_ax], q[:, u_ax]) / (2.0 * math.pi)) + 0.5
            lat = np.arccos(np.clip(q[:, ax] / r, -1.0, 1.0)) / math.pi
            uv = np.stack([ang, 1.0 - lat], 1)
        else:
            pn = np.abs(g.prim_normals())[g.vert_prim()]
            dom = np.argmax(pn, axis=1)
            uv = np.zeros((g.nverts, 2), np.float32)
            m0 = dom == 0
            m1 = dom == 1
            m2 = dom == 2
            uv[m0] = P[m0][:, [1, 2]]
            uv[m1] = P[m1][:, [0, 2]]
            uv[m2] = P[m2][:, [0, 1]]
        sc = np.asarray(p["scale"], np.float32)
        off = np.asarray(p["offset"], np.float32)
        g.vertex["uv"] = (uv.astype(np.float32) * sc + off).astype(np.float32)
        return g


# ------------------------------------------------------------------ Point Deform
class APR_GEO_pointdeform(APR_Node, bpy.types.Node):
    """Deform hi-res Input 1 using rest Input 2 and deformed Input 3 (lattice / sim cage)"""
    bl_idname = "APR_GEO_pointdeform"
    bl_label = "Point Deform"
    bl_icon = "MOD_MESHDEFORM"
    CATEGORY = "Deform"
    INPUTS = ("Mesh to Deform", "Rest Point Lattice", "Deformed Point Lattice")
    PARAMS = ("radius", "min_pts", "max_pts")
    radius: PR.F("Radius", 0.5, min=1e-4, smax=10.0, desc="Capture search radius around each mesh point to bind to rest lattice points")
    min_pts: PR.I("Min Points", 3, min=1, max=32, desc="Minimum number of cage points bound even if farther than Radius")
    max_pts: PR.I("Max Points", 8, min=1, max=64, desc="Maximum number of nearest cage points weighted per mesh point")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        rest, defm = ins[1], ins[2]
        if rest is None or defm is None or not g.npoints or not rest.npoints:
            return g
        if rest.npoints != defm.npoints:
            raise C.NodeError(f"Rest ({rest.npoints}) and Deformed ({defm.npoints}) lattices must have the same point count")
        delta = (defm.P - rest.P).astype(np.float64)
        kd = _kdtree(rest.P)
        r = float(p["radius"])
        kmax = min(max(p["max_pts"], p["min_pts"]), rest.npoints)
        kmin = min(p["min_pts"], rest.npoints)
        P = g.P.astype(np.float64).copy()
        for i, pt in enumerate(P):
            found = kd.find_n(pt, kmax)
            in_r = [f for f in found if f[2] <= r]
            use = in_r if len(in_r) >= kmin else found[:kmin]
            if not use:
                continue
            ds = np.array([f[2] for f in use], np.float64)
            ids = np.array([f[1] for f in use], np.int64)
            rmax = max(r, float(ds[-1]) * 1.05, 1e-6)
            t = np.clip(1.0 - ds / rmax, 1e-4, 1.0)
            w = t * t * (3.0 - 2.0 * t)
            w /= w.sum()
            P[i] += (delta[ids] * w[:, None]).sum(axis=0)
        g.P = P.astype(np.float32)
        return g


# ------------------------------------------------------------------ Native Boolean
class APR_GEO_boolean(APR_Node, bpy.types.Node):
    """CSG Boolean (Union, Intersect, Subtract) with seam & inside/outside groups"""
    bl_idname = "APR_GEO_boolean"
    bl_label = "Boolean"
    bl_icon = "MOD_BOOLEAN"
    CATEGORY = "Polygon"
    INPUTS = ("Geometry A", "Geometry B")
    PARAMS = ("operation", "solver", "seam_group")
    operation: PR.E("Operation", [("DIFFERENCE", "Subtract (A - B)", ""),
                                  ("UNION", "Union (A + B)", ""),
                                  ("INTERSECT", "Intersect (A & B)", "")], desc="Boolean CSG operation combining Geometry A and Geometry B")
    solver: PR.E("Solver", [("EXACT", "Exact", ""), ("FLOAT", "Fast", "")], desc="Exact handles coplanar/complex intersections robustly; Fast is quicker on simple meshes")
    seam_group: PR.S("Seam Group", "seam", desc="Point group populated with intersection seam points between A and B")

    def cook(self, ctx, ins, p):
        a, b = ins[0], ins[1]
        if a is None or not a.nprims:
            return b if p["operation"] == "UNION" and b is not None else Geo()
        if b is None or not b.nprims:
            return a if p["operation"] != "INTERSECT" else Geo()
        ob_b = CR.temp_mesh_object(b, "APR_bool_b")
        try:
            def setup(ob):
                m = ob.modifiers.new("APR_bool", "BOOLEAN")
                m.operation = p["operation"]
                try:
                    m.solver = p["solver"]
                except TypeError:
                    pass
                m.object = ob_b
            out = CR.with_modifiers(a, setup)
        finally:
            CR.remove(ob_b)
        if p["seam_group"].strip() and out.npoints:
            bvh_a, _ = _bvh(a)
            bvh_b, _ = _bvh(b)
            if bvh_a is not None and bvh_b is not None:
                seam = np.zeros(out.npoints, bool)
                for i, pt in enumerate(out.P):
                    v = Vector(pt)
                    da = bvh_a.find_nearest(v)[3]
                    db = bvh_b.find_nearest(v)[3]
                    if da is not None and db is not None and da < 1e-3 and db < 1e-3:
                        seam[i] = True
                out.pgroups[p["seam_group"].strip()] = seam
        return out


# ------------------------------------------------------------------ Voronoi Fracture
class APR_GEO_voronoifracture(APR_Node, bpy.types.Node):
    """Shatter Input 1 into Voronoi pieces using Input 2 points (or interior scattered seeds)"""
    bl_idname = "APR_GEO_voronoifracture"
    bl_label = "Voronoi Fracture"
    bl_icon = "MOD_EXPLODE"
    CATEGORY = "Polygon"
    INPUTS = ("Geometry to Fracture", "Voronoi Points")
    PARAMS = (
        ("Fracture", ["count", "seed"]),
        ("Output Groups", ["name_prefix", "inside_group", "outside_group"]),
    )
    count: PR.I("Auto Points", 12, min=2, max=200, desc="Used when Input 2 is not connected")
    seed: PR.I("Seed", 1, desc="Random seed for auto-generated Voronoi fracture sites")
    name_prefix: PR.S("Name Prefix", "piece", desc="Prefix for each fractured piece's 'name' attribute (piece_0, piece_1, ...)")
    inside_group: PR.S("Inside Group", "inside", desc="Primitive group assigned to newly exposed interior fracture faces")
    outside_group: PR.S("Outside Group", "outside", desc="Primitive group assigned to original exterior shell faces")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return g
        pts_geo = ins[1]
        if pts_geo is not None and pts_geo.npoints >= 2:
            sites = pts_geo.P.astype(np.float64)
        else:
            lo, hi = g.bbox()
            rng = np.random.default_rng(p["seed"])
            sites = rng.uniform(lo, hi, size=(p["count"], 3))
        if len(sites) < 2:
            return g
        base_me = bpy.data.meshes.new("APR_vf_base")
        pieces = []
        ig_name = p["inside_group"].strip()
        og_name = p["outside_group"].strip()
        pref = p["name_prefix"].strip() or "piece"
        try:
            meshio.to_mesh(g, base_me)
            # Mark original faces so bisect_plane's newly filled faces can be tagged as 'inside'
            for i, si in enumerate(sites):
                bm = bmesh.new()
                bm.from_mesh(base_me)
                tag = bm.faces.layers.int.new("apr_orig")
                for f in bm.faces:
                    f[tag] = 1
                # Clip against every neighbor's bisector half-space (ordered closest first for speed)
                order = np.argsort(np.linalg.norm(sites - si, axis=1))
                for j in order:
                    if j == i or not len(bm.verts):
                        continue
                    sj = sites[j]
                    diff = sj - si
                    d = float(np.linalg.norm(diff))
                    if d < 1e-8:
                        continue
                    no = Vector((diff / d).tolist())
                    mid = Vector(((si + sj) * 0.5).tolist())
                    # Quick reject if every current vertex is strictly inside this half-space
                    if all((v.co - mid).dot(no) <= 1e-5 for v in bm.verts):
                        continue
                    _bisect_cap(bm, mid, no, clear_outer=True, cap=True)
                if not len(bm.faces):
                    bm.free()
                    continue
                bm.normal_update()
                orig = np.array([f[tag] == 1 for f in bm.faces], bool)
                pme = bpy.data.meshes.new("APR_vf_p")
                try:
                    bm.to_mesh(pme)
                    pg = meshio.from_mesh(pme)
                finally:
                    bpy.data.meshes.remove(pme)
                bm.free()
                if pg.nprims:
                    nm = f"{pref}_{len(pieces)}"
                    pg.prim["name"] = np.full(pg.nprims, nm, object)
                    pg.point["name"] = np.full(pg.npoints, nm, object)
                    if len(orig) == pg.nprims:
                        if ig_name:
                            pg.rgroups[ig_name] = ~orig
                        if og_name:
                            pg.rgroups[og_name] = orig
                    pieces.append(pg)
        finally:
            bpy.data.meshes.remove(base_me)
        return Geo.merge(pieces) if pieces else Geo()


CLASSES = (
    APR_GEO_matchsize, APR_GEO_trail, APR_GEO_attribtransfer, APR_GEO_attribblur, APR_GEO_measure,
    APR_GEO_ray, APR_GEO_copyxform, APR_GEO_sort, APR_GEO_clip, APR_GEO_mirror, APR_GEO_carve,
    APR_GEO_uvproject, APR_GEO_pointdeform, APR_GEO_boolean, APR_GEO_voronoifracture,
)
