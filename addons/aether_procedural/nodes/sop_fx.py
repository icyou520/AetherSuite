"""Additional procedural FX SOPs: Find Shortest Path, Ends, PolyExpand2D, Remesh, UV Transform,
Solidify (Extrude Volume), RBD Material Fracture, Path Deform, Attribute Adjust, Copy to Curves, Point Relax."""

import heapq
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .. import cook as C
from .. import meshio
from .. import noise as NZ
from .. import params as PR
from ..geo import Geo, PackedGroup, parse_group, prim_mask_to_points, triangles
from ..trees import APR_Node
from .sop_extra import _bisect_cap
from .sop_modeling import _from_bm, _quat_from_basis, _to_bm


def _curve_frames(pts, up_hint=(0.0, 0.0, 1.0)):
    """Compute parallel-transport (T, B, N, u, arclen) along a polyline (M, 3)."""
    M = len(pts)
    P = np.asarray(pts, np.float64)
    if M < 2:
        return (
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[0.0, 1.0, 0.0]]),
            np.array([[0.0, 0.0, 1.0]]),
            np.array([0.0]),
            np.array([0.0]),
        )
    seg = np.diff(P, axis=0)
    sl = np.linalg.norm(seg, axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(sl)])
    tot = max(float(arclen[-1]), 1e-9)
    u = arclen / tot

    # Tangents
    T = np.zeros_like(P)
    T[:-1] += seg
    T[1:] += seg
    tl = np.linalg.norm(T, axis=1, keepdims=True)
    T /= np.maximum(tl, 1e-9)

    uh = np.asarray(up_hint, np.float64)
    uh /= max(float(np.linalg.norm(uh)), 1e-9)
    if abs(float(np.dot(T[0], uh))) > 0.98:
        uh = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    N = np.zeros_like(P)
    B = np.zeros_like(P)
    b0 = np.cross(uh, T[0])
    b0 /= max(float(np.linalg.norm(b0)), 1e-9)
    n0 = np.cross(T[0], b0)
    n0 /= max(float(np.linalg.norm(n0)), 1e-9)
    B[0], N[0] = b0, n0
    # Parallel transport frame propagation (twist-free)
    for i in range(1, M):
        v = np.cross(T[i - 1], T[i])
        s = float(np.linalg.norm(v))
        c = float(np.clip(np.dot(T[i - 1], T[i]), -1.0, 1.0))
        if s < 1e-8:
            N[i] = N[i - 1]
        else:
            axis = v / s
            ang = math.atan2(s, c)
            ca, sa = math.cos(ang), math.sin(ang)
            n_prev = N[i - 1]
            N[i] = n_prev * ca + np.cross(axis, n_prev) * sa + axis * np.dot(axis, n_prev) * (1.0 - ca)
        N[i] = N[i] - np.dot(N[i], T[i]) * T[i]
        N[i] /= max(float(np.linalg.norm(N[i])), 1e-9)
        B[i] = np.cross(N[i], T[i])
        B[i] /= max(float(np.linalg.norm(B[i])), 1e-9)
    return T, B, N, u, arclen


def _extract_polylines(g):
    """Return list of (M, 3) polyline point arrays from `g`."""
    lines = []
    if g.nprims:
        for i in range(g.nprims):
            idx = g.verts[g.starts[i]:g.starts[i + 1]]
            if len(idx) >= 2:
                pts = g.P[idx]
                if g.closed[i]:
                    pts = np.vstack([pts, pts[:1]])
                lines.append(pts)
    elif g.npoints >= 2:
        lines.append(g.P)
    return lines


def _sample_polyline(pts, u_vals, up_hint=(0.0, 0.0, 1.0)):
    """Sample positions and parallel-transport (T, B, N) at normalized u_vals in [0, 1]."""
    T, B, N, u_arr, arclen = _curve_frames(pts, up_hint)
    P = np.asarray(pts, np.float64)
    u_q = np.clip(np.asarray(u_vals, np.float64), 0.0, 1.0)
    idx = np.clip(np.searchsorted(u_arr, u_q, side="right") - 1, 0, len(P) - 2)
    du = np.maximum(u_arr[idx + 1] - u_arr[idx], 1e-9)
    t = ((u_q - u_arr[idx]) / du)[:, None]
    pos = P[idx] * (1.0 - t) + P[idx + 1] * t
    t_v = T[idx] * (1.0 - t) + T[idx + 1] * t
    n_v = N[idx] * (1.0 - t) + N[idx + 1] * t
    t_v /= np.maximum(np.linalg.norm(t_v, axis=1, keepdims=True), 1e-9)
    n_v = n_v - np.sum(n_v * t_v, axis=1, keepdims=True) * t_v
    n_v /= np.maximum(np.linalg.norm(n_v, axis=1, keepdims=True), 1e-9)
    b_v = np.cross(n_v, t_v)
    b_v /= np.maximum(np.linalg.norm(b_v, axis=1, keepdims=True), 1e-9)
    return pos, t_v, b_v, n_v, float(arclen[-1])


# --------------------------------------------------------------------- 1. Find Shortest Path
class APR_SOP_shortestpath(APR_Node, bpy.types.Node):
    """Compute Dijkstra shortest paths along mesh edges from start points to end points (great for veins, circuits, and lightning)"""
    bl_idname = "APR_SOP_shortestpath"
    bl_label = "Find Shortest Path"
    bl_icon = "CURVE_PATH"
    CATEGORY = "Curve"
    PARAMS = (
        ("Endpoints", ["start_group", "end_group", "auto_count", "seed"]),
        ("Cost", ["cost_mode", "noise_weight", "noise_freq", "output_mode"]),
    )
    start_group: PR.S("Start Points", "0", desc="Start point group or indices (e.g. '0', '0-3', or group name)")
    end_group: PR.S("End Points", "", desc="Target point group or indices; empty = auto-pick farthest/random endpoints")
    auto_count: PR.I("Auto End Count", 6, min=1, max=200, desc="Number of random target points picked automatically when End Points is empty")
    seed: PR.I("Seed", 1, min=0, desc="Random seed for automatic endpoints and noise edge weights")
    cost_mode: PR.E(
        "Edge Cost",
        [("DISTANCE", "Edge Length", "Minimize geometric distance"),
         ("NOISE", "Length + Noise", "Add organic 3D noise to edge costs for crooked natural veins/cracks"),
         ("UNIFORM", "Hop Count", "Count every edge as cost 1")],
        "NOISE",
        desc="Metric used by Dijkstra to pick the shortest edge route",
    )
    noise_weight: PR.F("Noise Weight", 0.65, min=0.0, smax=5.0, desc="How strongly 3D noise bends paths away from straight lines")
    noise_freq: PR.F("Noise Frequency", 2.5, min=0.05, smax=50.0, desc="Spatial frequency of the edge-cost noise field")
    output_mode: PR.E(
        "Output",
        [("PATHS", "Individual Paths", "One polyline per start-to-end path"),
         ("TREE", "Shortest Path Tree", "Unique deduplicated branch edges from starts to ends")],
        "PATHS",
        desc="Emit full polylines per destination or a deduplicated branching edge graph",
    )

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints < 2:
            return Geo()
        edges = g.edges()
        if not len(edges):
            return Geo()
        n = g.npoints
        P = g.P.astype(np.float64)
        e0, e1 = edges[:, 0], edges[:, 1]
        if p["cost_mode"] == "UNIFORM":
            w = np.ones(len(edges), np.float64)
        else:
            w = np.linalg.norm(P[e1] - P[e0], axis=1)
            if p["cost_mode"] == "NOISE" and p["noise_weight"] > 0.0:
                mids = 0.5 * (P[e0] + P[e1])
                nv = NZ.fbm(mids, octaves=2, freq=float(p["noise_freq"]), offset=(p["seed"] * 7.3, 0.0, 0.0)) * 0.5 + 0.5
                w = w * (1.0 + float(p["noise_weight"]) * np.maximum(nv, 0.0) * 3.0)
        w = np.maximum(w, 1e-6)

        adj = [[] for _ in range(n)]
        for a, b, c in zip(e0.tolist(), e1.tolist(), w.tolist()):
            adj[a].append((b, c))
            adj[b].append((a, c))

        starts = np.where(parse_group(g, p["start_group"], "point"))[0].tolist() if p["start_group"].strip() else [0]
        if not starts:
            starts = [0]
        if p["end_group"].strip():
            ends = np.where(parse_group(g, p["end_group"], "point"))[0].tolist()
        else:
            rng = np.random.default_rng(int(p["seed"]))
            pool = [i for i in range(n) if i not in set(starts)]
            k = min(len(pool), max(1, int(p["auto_count"])))
            ends = rng.choice(pool, size=k, replace=False).tolist() if pool else []
        if not ends:
            return Geo()

        dist = np.full(n, np.inf, np.float64)
        prev = np.full(n, -1, np.int64)
        pq = []
        for s in starts:
            dist[s] = 0.0
            heapq.heappush(pq, (0.0, s))

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, c in adj[u]:
                nd = d + c
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))

        if p["output_mode"] == "TREE":
            used_edges = set()
            for e_idx in ends:
                cur = e_idx
                guard = 0
                while prev[cur] != -1 and guard < n:
                    a, b = int(prev[cur]), int(cur)
                    used_edges.add((min(a, b), max(a, b)))
                    cur = a
                    guard += 1
            if not used_edges:
                return Geo()
            used_pts = sorted({v for e in used_edges for v in e})
            remap = {old: new for new, old in enumerate(used_pts)}
            out_P = g.P[used_pts]
            prims = [[remap[a], remap[b]] for a, b in sorted(used_edges)]
            out = Geo(out_P, prims, closed=False)
            out.point["cost"] = dist[used_pts].astype(np.float32)
            return out

        pts_out, prims_out, costs_out, curveu_out = [], [], [], []
        offset = 0
        for e_idx in ends:
            if not math.isfinite(dist[e_idx]):
                continue
            chain = []
            cur = e_idx
            guard = 0
            while cur != -1 and guard < n:
                chain.append(int(cur))
                cur = int(prev[cur])
                guard += 1
            if len(chain) < 2:
                continue
            chain.reverse()
            m = len(chain)
            pts_out.append(g.P[chain])
            costs_out.append(dist[chain].astype(np.float32))
            curveu_out.append(np.linspace(0.0, 1.0, m, dtype=np.float32))
            prims_out.append(list(range(offset, offset + m)))
            offset += m
        if not prims_out:
            return Geo()
        out = Geo(np.vstack(pts_out), prims_out, closed=False)
        out.point["cost"] = np.concatenate(costs_out)
        out.point["curveu"] = np.concatenate(curveu_out)
        return out


# --------------------------------------------------------------------- 2. Ends
class APR_SOP_ends(APR_Node, bpy.types.Node):
    """Open, close, or unroll curve and polygon endpoints cleanly"""
    bl_idname = "APR_SOP_ends"
    bl_label = "Ends"
    bl_icon = "CURVE_BEZCURVE"
    CATEGORY = "Curve"
    PARAMS = ("group", "mode")
    group: PR.S("Group", desc="Primitive group to modify (empty = all primitives)")
    mode: PR.E(
        "Close U",
        [
            ("OPEN", "Open", "Convert closed loops into open polylines without duplicating the start point"),
            ("CLOSE", "Close", "Close open polylines into closed polygons/loops"),
            ("UNROLL", "Unroll", "Open closed loops and append a duplicate of the first point at the end so the seam stays closed"),
        ],
        "OPEN",
        desc="Endpoint topology operation applied to selected primitives",
    )

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return g
        mask = parse_group(g, p["group"], "prim") if p["group"].strip() else np.ones(g.nprims, bool)
        mode = p["mode"]
        if mode in ("OPEN", "CLOSE"):
            out = g.copy(deep=True)
            out.closed[mask] = (mode == "CLOSE")
            return out
        # UNROLL: duplicate start point on selected closed prims
        P_list = [g.P.copy()]
        next_pt = g.npoints
        new_prims = []
        new_closed = []
        for i in range(g.nprims):
            vs = g.verts[g.starts[i]:g.starts[i + 1]].tolist()
            if mask[i] and g.closed[i] and len(vs) >= 2:
                P_list.append(g.P[vs[0]:vs[0] + 1].copy())
                vs.append(next_pt)
                next_pt += 1
                new_prims.append(vs)
                new_closed.append(False)
            else:
                new_prims.append(vs)
                new_closed.append(bool(g.closed[i]))
        return Geo(np.vstack(P_list), new_prims, closed=np.array(new_closed, bool))


# --------------------------------------------------------------------- 3. PolyExpand2D
class APR_SOP_polyexpand2d(APR_Node, bpy.types.Node):
    """Expand 2D polylines or polygons into flat ribbons, roads, architectural borders, or inset strips"""
    bl_idname = "APR_SOP_polyexpand2d"
    bl_label = "PolyExpand2D"
    bl_icon = "MOD_SOLIDIFY"
    CATEGORY = "Curve"
    PARAMS = ("offset", "sides", "miter_limit", "plane_axis")
    offset: PR.F("Offset", 0.25, min=0.001, smax=10.0, desc="Half-width (for Both Sides) or strip width (for Outside/Inside) in meters")
    sides: PR.E(
        "Sides",
        [("BOTH", "Both Sides", "Expand symmetrically on both sides of the curve"),
         ("LEFT", "Left / Outside", "Expand only toward the left/outward perpendicular"),
         ("RIGHT", "Right / Inside", "Expand only toward the right/inward perpendicular")],
        "BOTH",
        desc="Which side(s) of the 2D curve are expanded into ribbon quads",
    )
    miter_limit: PR.F("Miter Limit", 2.5, min=1.0, max=10.0, desc="Clamp extreme corner spikes at sharp bends")
    plane_axis: PR.E("Plane Normal", [("Z", "XY Plane (+Z)", ""), ("Y", "XZ Plane (+Y)", ""), ("X", "YZ Plane (+X)", "")], "Z",
                     desc="Normal axis of the 2D expansion plane")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints < 2:
            return Geo()
        up = {"Z": np.array([0.0, 0.0, 1.0]), "Y": np.array([0.0, 1.0, 0.0]), "X": np.array([1.0, 0.0, 0.0])}[p["plane_axis"]]
        off = float(p["offset"])
        mlim = float(p["miter_limit"])
        sides = p["sides"]
        parts = []

        for pi in range(g.nprims if g.nprims else 1):
            if g.nprims:
                idx = g.verts[g.starts[pi]:g.starts[pi + 1]]
                closed = bool(g.closed[pi])
            else:
                idx = np.arange(g.npoints, dtype=np.int64)
                closed = False
            if len(idx) < 2:
                continue
            pts = g.P[idx].astype(np.float64)
            m = len(pts)
            left_n = np.zeros_like(pts)
            for k in range(m):
                if closed:
                    p_prev = pts[(k - 1) % m]
                    p_next = pts[(k + 1) % m]
                    t0 = pts[k] - p_prev
                    t1 = p_next - pts[k]
                else:
                    t0 = pts[k] - pts[k - 1] if k > 0 else pts[k + 1] - pts[k]
                    t1 = pts[k + 1] - pts[k] if k < m - 1 else pts[k] - pts[k - 1]
                t0 /= max(float(np.linalg.norm(t0)), 1e-9)
                t1 /= max(float(np.linalg.norm(t1)), 1e-9)
                n0 = np.cross(up, t0)
                n1 = np.cross(up, t1)
                n0 /= max(float(np.linalg.norm(n0)), 1e-9)
                n1 /= max(float(np.linalg.norm(n1)), 1e-9)
                miter = n0 + n1
                ml = float(np.linalg.norm(miter))
                if ml < 1e-6:
                    left_n[k] = n0
                else:
                    miter /= ml
                    denom = max(float(np.dot(miter, n0)), 1.0 / mlim)
                    left_n[k] = miter * min(1.0 / denom, mlim)

            if sides == "BOTH":
                L = pts + left_n * off
                R = pts - left_n * off
                ed = np.concatenate([np.full(m, off, np.float32), np.full(m, off, np.float32)])
            elif sides == "LEFT":
                L = pts + left_n * off
                R = pts.copy()
                ed = np.concatenate([np.full(m, off, np.float32), np.zeros(m, np.float32)])
            else:
                L = pts.copy()
                R = pts - left_n * off
                ed = np.concatenate([np.zeros(m, np.float32), np.full(m, off, np.float32)])

            P_strip = np.vstack([L, R]).astype(np.float32)
            seg_count = m if closed else m - 1
            quads = []
            for k in range(seg_count):
                kn = (k + 1) % m
                quads.append([k, kn, m + kn, m + k])
            sg = Geo(P_strip, quads)
            sg.point["edgedist"] = ed
            parts.append(sg)
        return Geo.merge(parts) if parts else Geo()


# --------------------------------------------------------------------- 4. Remesh (Isotropic Triangles)
class APR_SOP_remesh(APR_Node, bpy.types.Node):
    """Fast isotropic triangle remesher targeting uniform edge lengths (complements Tessera quad remeshing)"""
    bl_idname = "APR_SOP_remesh"
    bl_label = "Remesh"
    bl_icon = "MOD_REMESH"
    CATEGORY = "Polygon"
    PARAMS = ("target_size", "iterations", "smooth_strength", "preserve_boundary")
    target_size: PR.F("Target Edge Size", 0.2, min=0.005, smax=5.0, desc="Desired uniform triangle edge length in meters")
    iterations: PR.I("Iterations", 4, min=1, max=20, desc="Number of split / collapse / tangential-smooth passes")
    smooth_strength: PR.F("Smoothing", 0.4, min=0.0, max=1.0, desc="Tangential Laplacian relaxation pulling vertices toward uniform valence")
    preserve_boundary: PR.B("Preserve Boundary", True, desc="Lock open boundary edges so outer contours stay intact")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return g
        bm = _to_bm(g)
        try:
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
            L = max(float(p["target_size"]), 1e-4)
            hi = L * 1.35
            lo = L * 0.65
            iters = max(1, int(p["iterations"]))
            sm = float(p["smooth_strength"])
            keep_b = bool(p["preserve_boundary"])

            for it in range(iters):
                C.check_cancel()
                C.set_progress(it / iters, self.name)
                # 1. Split long edges
                long_e = [e for e in bm.edges if e.calc_length() > hi]
                if long_e:
                    bmesh.ops.subdivide_edges(bm, edges=long_e, cuts=1, use_grid_fill=False)
                    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
                # 2. Collapse short edges
                short_e = [e for e in bm.edges if e.calc_length() < lo and (not keep_b or not e.is_boundary)]
                if short_e:
                    # Limit collapses per pass for topological stability
                    seen_v = set()
                    pick = []
                    for e in short_e:
                        v0, v1 = e.verts[0], e.verts[1]
                        if keep_b and (v0.is_boundary or v1.is_boundary):
                            continue
                        if v0 not in seen_v and v1 not in seen_v:
                            pick.append(e)
                            seen_v.add(v0)
                            seen_v.add(v1)
                    if pick:
                        bmesh.ops.collapse(bm, edges=pick)
                        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
                # 3. Tangential Laplacian smoothing
                if sm > 1e-4:
                    bm.normal_update()
                    new_cos = {}
                    for v in bm.verts:
                        if keep_b and v.is_boundary:
                            continue
                        nbrs = [e.other_vert(v).co for e in v.link_edges]
                        if not nbrs:
                            continue
                        avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / len(nbrs)
                        d = avg - v.co
                        n = v.normal
                        d_tan = d - n * d.dot(n)
                        new_cos[v] = v.co + d_tan * sm
                    for v, co in new_cos.items():
                        v.co = co
            return _from_bm(bm)
        finally:
            bm.free()


# --------------------------------------------------------------------- 5. UV Transform / Auto UV
class APR_SOP_uvtransform(APR_Node, bpy.types.Node):
    """Transform, tile, flip, or auto-unwrap vertex UV coordinates (includes Box / Cylindrical / Spherical Auto-UV)"""
    bl_idname = "APR_SOP_uvtransform"
    bl_label = "UV Transform"
    bl_icon = "UV"
    CATEGORY = "Attribute"
    PARAMS = (
        ("Mode", ["uv_mode", "uv_attr"]),
        ("Transform", ["translate", "rotate", "scale", "pivot", "flip_u", "flip_v"]),
    )
    uv_mode: PR.E(
        "Mode",
        [
            ("TRANSFORM", "Transform Existing UV", "Translate, rotate, scale, or flip existing UVs"),
            ("AUTO_BOX", "Auto Box Unwrap", "Generate seamless tri-planar box UVs by dominant face normal, then transform"),
            ("AUTO_CYL", "Auto Cylindrical", "Unwrap cylindrical UVs around the Z axis, then transform"),
            ("AUTO_SPH", "Auto Spherical", "Unwrap spherical UVs around the center, then transform"),
        ],
        "TRANSFORM",
        desc="Transform existing UVs or auto-generate clean UVs before transforming",
    )
    uv_attr: PR.S("UV Attribute", "uv", desc="Vertex UV attribute name to read and write")
    translate: PR.V("Translate", (0.0, 0.0), size=2, subtype="NONE", desc="UV offset in U and V")
    rotate: PR.F("Rotate (deg)", 0.0, desc="UV rotation angle in degrees around the pivot")
    scale: PR.V("Scale", (1.0, 1.0), size=2, subtype="NONE", desc="UV tiling scale along U and V")
    pivot: PR.V("Pivot", (0.5, 0.5), size=2, subtype="NONE", desc="UV center pivot for rotation and scaling")
    flip_u: PR.B("Flip U", False, desc="Mirror U coordinates around the pivot")
    flip_v: PR.B("Flip V", False, desc="Mirror V coordinates around the pivot")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nverts:
            return g
        out = g.copy(deep=True)
        nm = p["uv_attr"].strip() or "uv"
        mode = p["uv_mode"]
        vP = out.P[out.verts].astype(np.float64)

        if mode == "TRANSFORM" and nm in out.vertex and len(out.vertex[nm]) == out.nverts:
            uv = np.asarray(out.vertex[nm], np.float64)[:, :2].copy()
        elif mode == "AUTO_CYL":
            cen = out.P.mean(axis=0)
            q = vP - cen
            u = np.arctan2(q[:, 1], q[:, 0]) / math.tau + 0.5
            zmin, zmax = float(q[:, 2].min()), float(q[:, 2].max())
            v = (q[:, 2] - zmin) / max(zmax - zmin, 1e-6)
            uv = np.stack([u, v], axis=1)
        elif mode == "AUTO_SPH":
            cen = out.P.mean(axis=0)
            q = vP - cen
            r = np.maximum(np.linalg.norm(q, axis=1), 1e-9)
            u = np.arctan2(q[:, 1], q[:, 0]) / math.tau + 0.5
            v = np.arccos(np.clip(q[:, 2] / r, -1.0, 1.0)) / math.pi
            uv = np.stack([u, 1.0 - v], axis=1)
        else:  # AUTO_BOX or fallback when no UV exists
            pn = out.prim_normals()
            vn = pn[out.vert_prim()]
            ax = np.abs(vn)
            dom = np.argmax(ax, axis=1)
            lo, hi = out.bbox()
            span = np.maximum(hi - lo, 1e-6)
            q = (vP - lo) / span
            uv = np.zeros((out.nverts, 2), np.float64)
            m0 = dom == 0
            m1 = dom == 1
            m2 = dom == 2
            uv[m0] = q[m0][:, [1, 2]]
            uv[m1] = q[m1][:, [0, 2]]
            uv[m2] = q[m2][:, [0, 1]]

        piv = np.array(p["pivot"], np.float64)
        sc = np.array(p["scale"], np.float64)
        tr = np.array(p["translate"], np.float64)
        ang = math.radians(float(p["rotate"]))
        ca, sa = math.cos(ang), math.sin(ang)

        q = uv - piv
        if p["flip_u"]:
            q[:, 0] = -q[:, 0]
        if p["flip_v"]:
            q[:, 1] = -q[:, 1]
        q *= sc
        rx = q[:, 0] * ca - q[:, 1] * sa
        ry = q[:, 0] * sa + q[:, 1] * ca
        uv_out = np.stack([rx + piv[0] + tr[0], ry + piv[1] + tr[1], np.zeros(out.nverts)], axis=1)
        out.vertex[nm] = uv_out.astype(np.float32)
        return out


# --------------------------------------------------------------------- 6. Solidify (Extrude Volume)
class APR_SOP_solidify(APR_Node, bpy.types.Node):
    """Give surface shells solid thickness along normals with outer, inner, and rim primitive groups"""
    bl_idname = "APR_SOP_solidify"
    bl_label = "Solidify"
    bl_icon = "MOD_SOLIDIFY"
    CATEGORY = "Polygon"
    PARAMS = (
        ("Shell", ["thickness", "offset", "fill_rim"]),
        ("Groups", ["outer_group", "inner_group", "rim_group"]),
    )
    thickness: PR.F("Thickness", 0.1, min=0.0, smax=5.0, desc="Wall thickness of the solidified shell in meters")
    offset: PR.F("Offset", -1.0, min=-1.0, max=1.0, desc="Shell placement relative to original surface (-1 = inward, 0 = centered, +1 = outward)")
    fill_rim: PR.B("Fill Rim", True, desc="Stitch open boundary edges between outer and inner shells with rim quads")
    outer_group: PR.S("Outer Group", "outer", desc="Primitive group assigned to outer shell faces")
    inner_group: PR.S("Inner Group", "inner", desc="Primitive group assigned to inner reversed shell faces")
    rim_group: PR.S("Rim Group", "rim", desc="Primitive group assigned to boundary rim faces")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return g
        th = float(p["thickness"])
        if th <= 1e-7:
            return g
        N = g.point_normals()
        off = float(p["offset"])
        d_out = 0.5 * (off + 1.0) * th
        d_in = 0.5 * (off - 1.0) * th
        n = g.npoints
        P_out = g.P + N * d_out
        P_in = g.P + N * d_in
        P_all = np.vstack([P_out, P_in]).astype(np.float32)

        prims = []
        tags = []  # 0=outer, 1=inner, 2=rim
        edge_count = {}
        directed_edges = []
        for i in range(g.nprims):
            if not g.closed[i]:
                continue
            vs = g.verts[g.starts[i]:g.starts[i + 1]].tolist()
            if len(vs) < 3:
                continue
            prims.append(vs)
            tags.append(0)
            prims.append([v + n for v in reversed(vs)])
            tags.append(1)
            k = len(vs)
            for j in range(k):
                a, b = vs[j], vs[(j + 1) % k]
                key = (min(a, b), max(a, b))
                edge_count[key] = edge_count.get(key, 0) + 1
                directed_edges.append((a, b))

        if p["fill_rim"]:
            for a, b in directed_edges:
                if edge_count[(min(a, b), max(a, b))] == 1:
                    prims.append([b, a, a + n, b + n])
                    tags.append(2)

        out = Geo(P_all, prims)
        tags_arr = np.asarray(tags, np.int32)
        if p["outer_group"].strip():
            out.rgroups[p["outer_group"].strip()] = (tags_arr == 0)
        if p["inner_group"].strip():
            out.rgroups[p["inner_group"].strip()] = (tags_arr == 1)
        if p["rim_group"].strip():
            out.rgroups[p["rim_group"].strip()] = (tags_arr == 2)
        return out


# --------------------------------------------------------------------- 7. RBD Material Fracture
class APR_SOP_rbdmaterialfracture(APR_Node, bpy.types.Node):
    """Material-aware shattering for Concrete (jagged noise + chipping), Wood (long grain splinters), and Glass (radial spiderweb cracks)"""
    bl_idname = "APR_SOP_rbdmaterialfracture"
    bl_label = "RBD Material Fracture"
    bl_icon = "MOD_EXPLODE"
    CATEGORY = "Polygon"
    INPUTS = ("Geometry to Fracture", "Custom Sites (Optional)")
    PARAMS = (
        ("Material", ["material_type", "pieces", "seed"]),
        ("Detail", ["interior_noise", "noise_freq", "grain_axis", "grain_stretch", "impact_point", "concentric_rings"]),
        ("Output", ["name_prefix", "inside_group"]),
    )
    material_type: PR.E(
        "Material",
        [
            ("CONCRETE", "Concrete", "Chunky Voronoi pieces with rough noisy interior fracture faces"),
            ("WOOD", "Wood", "Anisotropic elongated splinters aligned to the wood grain axis"),
            ("GLASS", "Glass", "Concentric rings and radial spiderweb shards radiating from Impact Point"),
        ],
        "CONCRETE",
        desc="Physical material fracture archetype controlling shard shapes and interior detail",
    )
    pieces: PR.I("Pieces / Rays", 14, min=3, max=80, desc="Number of Voronoi chunks (Concrete/Wood) or radial crack rays (Glass)")
    seed: PR.I("Seed", 7, min=0, desc="Random seed controlling crack placement and variation")
    interior_noise: PR.F("Interior Roughness", 0.04, min=0.0, smax=0.5, desc="Jagged noise displacement applied to newly exposed interior fracture faces (Concrete)")
    noise_freq: PR.F("Noise Frequency", 6.0, min=0.1, smax=50.0, desc="Frequency of interior crack roughness noise")
    grain_axis: PR.E("Grain Axis", [("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")], "Z", desc="Long fiber direction along which Wood splinters stretch")
    grain_stretch: PR.F("Grain Stretch", 5.0, min=1.0, max=20.0, desc="Elongation ratio for Wood splinters along the grain axis")
    impact_point: PR.V("Impact Point", (0.0, 0.0, 0.0), subtype="TRANSLATION", desc="Center of impact for Glass radial and concentric spiderweb cracks")
    concentric_rings: PR.I("Concentric Rings", 3, min=1, max=10, desc="Number of concentric circular crack rings around the Glass impact point")
    name_prefix: PR.S("Name Prefix", "shard", desc="Prefix for each fractured shard's `name` attribute")
    inside_group: PR.S("Inside Group", "inside", desc="Primitive group assigned to newly created interior fracture faces")

    def parm_visible(self, name):
        if name in ("interior_noise", "noise_freq"):
            return self.material_type == "CONCRETE"
        if name in ("grain_axis", "grain_stretch"):
            return self.material_type == "WOOD"
        if name in ("impact_point", "concentric_rings"):
            return self.material_type == "GLASS"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return g
        lo, hi = g.bbox()
        span = np.maximum(hi - lo, 1e-4)
        cen = 0.5 * (lo + hi)
        rng = np.random.default_rng(int(p["seed"]))
        mtype = p["material_type"]
        k = max(3, int(p["pieces"]))
        pts_in = ins[1]

        # Build fracture sites according to material archetype
        if pts_in is not None and pts_in.npoints >= 3:
            sites = pts_in.P.astype(np.float64)
        elif mtype == "GLASS":
            # Concentric rings + radial jitter around impact point (flattened along thinnest axis)
            thin_ax = int(np.argmin(span))
            a1, a2 = [a for a in (0, 1, 2) if a != thin_ax]
            imp = np.asarray(p["impact_point"], np.float64)
            # If default origin lies outside bbox, center on bbox
            if np.allclose(imp, 0.0) and (np.any(imp < lo - 1e-4) or np.any(imp > hi + 1e-4)):
                imp = cen.copy()
            max_r = 0.55 * float(max(span[a1], span[a2]))
            rings = max(1, int(p["concentric_rings"]))
            s_list = [imp.copy()]
            for r_i in range(1, rings + 1):
                rad = max_r * ((r_i / (rings + 0.3)) ** 1.35)
                ang0 = rng.uniform(0.0, math.tau)
                n_ray = max(4, k // rings + 3)
                for j in range(n_ray):
                    ang = ang0 + (j / n_ray) * math.tau + rng.uniform(-0.14, 0.14)
                    rr = rad * rng.uniform(0.84, 1.16)
                    pt = imp.copy()
                    pt[a1] += math.cos(ang) * rr
                    pt[a2] += math.sin(ang) * rr
                    s_list.append(pt)
            sites = np.asarray(s_list, np.float64)
        elif mtype == "WOOD":
            ax = {"X": 0, "Y": 1, "Z": 2}[p["grain_axis"]]
            stretch = max(1.0, float(p["grain_stretch"]))
            sites = rng.uniform(lo, hi, size=(k, 3))
            # Compress sites toward center along grain axis in Voronoi metric by scaling mesh instead
            # Done cleanly below via anisotropic scale S
            S_aniso = np.ones(3, np.float64)
            S_aniso[ax] = 1.0 / stretch
        else:  # CONCRETE
            sites = rng.uniform(lo, hi, size=(k, 3))
            S_aniso = np.ones(3, np.float64)

        if mtype != "WOOD":
            S_aniso = np.ones(3, np.float64)

        # Work in anisotropic space for Wood splinters so Voronoi planes naturally form long fibers
        work_g = g.copy(deep=True)
        if mtype == "WOOD":
            work_g.P = ((work_g.P - cen) * S_aniso + cen).astype(np.float32)
            sites = (sites - cen) * S_aniso + cen

        base_me = bpy.data.meshes.new("APR_rbd_base")
        pieces = []
        ig_name = p["inside_group"].strip()
        pref = p["name_prefix"].strip() or "shard"
        inoise = float(p["interior_noise"]) if mtype == "CONCRETE" else 0.0
        nfreq = float(p["noise_freq"])

        try:
            meshio.to_mesh(work_g, base_me)
            nsites = len(sites)
            for i, si in enumerate(sites):
                C.check_cancel()
                if i % 3 == 0:
                    C.set_progress(i / max(nsites, 1), self.name)
                bm = bmesh.new()
                bm.from_mesh(base_me)
                tag = bm.faces.layers.int.new("apr_orig")
                for f in bm.faces:
                    f[tag] = 1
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
                    if all((v.co - mid).dot(no) <= 1e-5 for v in bm.verts):
                        continue
                    _bisect_cap(bm, mid, no, clear_outer=True, cap=True)
                if len(bm.faces):
                    inside_f = [f[tag] == 0 for f in bm.faces]
                    pg = _from_bm(bm)
                    if mtype == "WOOD":
                        pg.P = ((pg.P - cen) / S_aniso + cen).astype(np.float32)
                    in_arr = np.asarray(inside_f, bool)
                    # Add jagged interior displacement for Concrete
                    if inoise > 1e-5 and in_arr.any():
                        in_pts = prim_mask_to_points(pg, in_arr)
                        out_pts = prim_mask_to_points(pg, ~in_arr)
                        strict_in = in_pts & (~out_pts)
                        if strict_in.any():
                            pN = pg.point_normals()
                            nv = NZ.fbm(pg.P[strict_in], octaves=2, freq=nfreq, offset=(p["seed"] * 3.1, 0.0, 0.0))
                            pg.P[strict_in] += pN[strict_in] * (nv[:, None] * inoise).astype(np.float32)
                    pname = f"{pref}_{len(pieces)}"
                    pg.prim["name"] = np.full(pg.nprims, pname, object)
                    pg.point["name"] = np.full(pg.npoints, pname, object)
                    if ig_name:
                        pg.rgroups[ig_name] = in_arr
                    pieces.append(pg)
                bm.free()
        finally:
            bpy.data.meshes.remove(base_me)

        return Geo.merge(pieces) if pieces else g


# --------------------------------------------------------------------- 8. Path Deform (Deform by Curve)
class APR_SOP_pathdeform(APR_Node, bpy.types.Node):
    """Deform any mesh smoothly along a Curve input using twist-free parallel-transport frames"""
    bl_idname = "APR_SOP_pathdeform"
    bl_label = "Path Deform"
    bl_icon = "MOD_CURVE"
    CATEGORY = "Deform"
    INPUTS = ("Geometry", "Curve")
    PARAMS = (
        ("Mapping", ["axis", "offset", "stretch", "fit_curve"]),
        ("Orientation", ["twist", "roll", "up_vector", "cross_scale"]),
    )
    axis: PR.E("Deform Axis", [("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")], "X",
               desc="Local mesh axis aligned along the curve's length")
    offset: PR.F("Offset", 0.0, smin=-1.0, smax=2.0, desc="Normalized slide offset along the curve (0 = start, 1 = end; animate with $F)")
    stretch: PR.F("Stretch", 1.0, min=0.01, smax=5.0, desc="Length scale factor along the curve tangent")
    fit_curve: PR.B("Fit to Curve Length", False, desc="Automatically stretch the mesh so it spans the entire curve length")
    twist: PR.F("Twist (deg)", 0.0, smin=-720.0, smax=720.0, desc="Progressive twist rotation in degrees from start to end of the mesh")
    roll: PR.F("Roll (deg)", 0.0, smin=-360.0, smax=360.0, desc="Constant roll rotation around the curve tangent")
    up_vector: PR.V("Up Vector", (0.0, 0.0, 1.0), desc="Reference up vector stabilizing the curve frame orientation")
    cross_scale: PR.F("Cross-Section Scale", 1.0, min=0.01, smax=5.0, desc="Scale factor perpendicular to the curve")

    def cook(self, ctx, ins, p):
        g = ins.first()
        cg = ins[1]
        if not g.npoints or cg is None or cg.npoints < 2:
            return g
        lines = _extract_polylines(cg)
        if not lines:
            return g
        curve = lines[0]
        _, _, _, _, arc = _curve_frames(curve, p["up_vector"])
        clen = max(float(arc[-1]), 1e-6)

        ax = {"X": 0, "Y": 1, "Z": 2}[p["axis"]]
        b_ax, n_ax = [a for a in (0, 1, 2) if a != ax]
        P = g.P.astype(np.float64)
        lo, hi = P[:, ax].min(), P[:, ax].max()
        mlen = max(float(hi - lo), 1e-6)
        u_local = (P[:, ax] - lo) / mlen  # 0..1 along mesh

        if p["fit_curve"]:
            u_curve = float(p["offset"]) + u_local * float(p["stretch"])
        else:
            u_curve = float(p["offset"]) + (P[:, ax] - lo) * float(p["stretch"]) / clen

        # Allow points outside [0, 1] to extrapolate smoothly along endpoint tangents
        u_clamped = np.clip(u_curve, 0.0, 1.0)
        extra_d = (u_curve - u_clamped) * clen
        cpos, T, B, N, _ = _sample_polyline(curve, u_clamped, p["up_vector"])

        ang = np.radians(float(p["roll"]) + u_local * float(p["twist"]))
        ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
        Br = B * ca + N * sa
        Nr = -B * sa + N * ca

        cs = float(p["cross_scale"])
        c_b = (P[:, b_ax] - 0.5 * (P[:, b_ax].min() + P[:, b_ax].max())) * cs
        c_n = (P[:, n_ax] - 0.5 * (P[:, n_ax].min() + P[:, n_ax].max())) * cs

        new_P = cpos + T * extra_d[:, None] + Br * c_b[:, None] + Nr * c_n[:, None]
        out = g.copy(deep=True)
        out.P = new_P.astype(np.float32)
        return out


# --------------------------------------------------------------------- 9. Attribute Adjust (All-in-One)
class APR_SOP_attribadjust(APR_Node, bpy.types.Node):
    """Modern all-in-one attribute editor: set Constant, Random, Noise, Bounding-Box Gradient, or Remap values on Float/Vector/Color attributes"""
    bl_idname = "APR_SOP_attribadjust"
    bl_label = "Attribute Adjust"
    bl_icon = "MOD_VERTEX_WEIGHT"
    CATEGORY = "Attribute"
    PARAMS = (
        ("Target", ["elem", "group", "attr_name", "attr_type", "operation", "mix"]),
        ("Pattern", ["pattern", "val_float", "val_vec", "val_color", "min_val", "max_val",
                     "noise_freq", "grad_axis", "seed", "invert"]),
    )
    elem: PR.E("Class", [("point", "Points", ""), ("prim", "Primitives", "")], "point",
               desc="Geometry class on which the attribute is adjusted")
    group: PR.S("Group", desc="Optional element group mask (empty = all elements)")
    attr_name: PR.S("Attribute Name", "pscale", desc="Name of the attribute to create or adjust (e.g. pscale, Cd, mask, weight)")
    attr_type: PR.E("Type", [("FLOAT", "Float", ""), ("VECTOR", "Vector", ""), ("COLOR", "Color", "")], "FLOAT",
                    desc="Data type of the adjusted attribute")
    operation: PR.E(
        "Operation",
        [("SET", "Set Always", "Overwrite attribute values"),
         ("ADD", "Add", "Add pattern onto existing attribute"),
         ("MULTIPLY", "Multiply", "Multiply existing attribute by pattern"),
         ("MIX", "Blend / Mix", "Blend between existing attribute and pattern using Mix"),
         ("MAX", "Maximum", "Element-wise max with existing attribute"),
         ("MIN", "Minimum", "Element-wise min with existing attribute")],
        "SET",
        desc="How generated values combine with any pre-existing attribute",
    )
    mix: PR.F("Mix", 1.0, min=0.0, max=1.0, desc="Blend factor when Operation is Blend / Mix")
    pattern: PR.E(
        "Pattern",
        [("CONSTANT", "Constant", "Set a uniform constant value"),
         ("RANDOM", "Random", "Per-element uniform random between Min and Max"),
         ("NOISE", "3D Noise", "Smooth fractal Perlin noise remapped to [Min, Max]"),
         ("GRADIENT", "BBox Gradient", "Linear ramp along X, Y, or Z bounding box mapped to [Min, Max]"),
         ("REMAP", "Remap Existing", "Normalize existing attribute range to [Min, Max]")],
        "NOISE",
        desc="Value generation pattern",
    )
    val_float: PR.F("Value", 1.0, desc="Constant scalar value when Pattern is Constant and Type is Float")
    val_vec: PR.V("Vector", (0.0, 0.0, 1.0), desc="Constant 3D vector when Pattern is Constant and Type is Vector")
    val_color: PR.C("Color", (0.3, 0.7, 1.0), desc="Constant RGB color when Pattern is Constant and Type is Color")
    min_val: PR.F("Min Value", 0.0, desc="Lower output bound for Random, Noise, Gradient, or Remap")
    max_val: PR.F("Max Value", 1.0, desc="Upper output bound for Random, Noise, Gradient, or Remap")
    noise_freq: PR.F("Noise Frequency", 1.5, min=0.01, smax=50.0, desc="Spatial frequency for 3D Noise pattern")
    grad_axis: PR.E("Gradient Axis", [("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")], "Z",
                    desc="Bounding-box axis used for the Gradient pattern")
    seed: PR.I("Seed", 1, min=0, desc="Random seed for Random or Noise patterns")
    invert: PR.B("Invert", False, desc="Flip the 0..1 pattern before mapping to [Min, Max]")

    def parm_visible(self, name):
        if name == "mix":
            return self.operation == "MIX"
        if name == "val_float":
            return self.pattern == "CONSTANT" and self.attr_type == "FLOAT"
        if name == "val_vec":
            return self.pattern == "CONSTANT" and self.attr_type == "VECTOR"
        if name == "val_color":
            return self.pattern == "CONSTANT" and self.attr_type == "COLOR"
        if name == "noise_freq":
            return self.pattern == "NOISE"
        if name == "grad_axis":
            return self.pattern == "GRADIENT"
        if name in ("min_val", "max_val", "invert"):
            return self.pattern != "CONSTANT"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        elem = p["elem"]
        n = g.count(elem)
        if n == 0:
            return g
        out = g.copy(deep=True)
        nm = p["attr_name"].strip() or "pscale"
        atype = p["attr_type"]
        comps = 1 if atype == "FLOAT" else 3
        mask = parse_group(out, p["group"], elem) if p["group"].strip() else np.ones(n, bool)

        # Element positions for spatial patterns
        if elem == "point":
            pos = out.P.astype(np.float64)
        else:
            pos = out.prim_centers().astype(np.float64)

        pat = p["pattern"]
        lo_v, hi_v = float(p["min_val"]), float(p["max_val"])
        rng = np.random.default_rng(int(p["seed"]))

        if pat == "CONSTANT":
            if comps == 1:
                gen = np.full(n, float(p["val_float"]), np.float32)
            else:
                v = p["val_vec"] if atype == "VECTOR" else p["val_color"]
                gen = np.tile(np.asarray(v, np.float32), (n, 1))
        else:
            if pat == "RANDOM":
                t = rng.uniform(0.0, 1.0, size=(n, comps) if comps > 1 else n)
            elif pat == "NOISE":
                freq = float(p["noise_freq"])
                off = (p["seed"] * 11.7, p["seed"] * 3.9, 0.0)
                if comps == 1:
                    t = np.clip(NZ.fbm(pos, octaves=3, freq=freq, offset=off) * 0.5 + 0.5, 0.0, 1.0)
                else:
                    t = np.clip(NZ.vfbm(pos, octaves=3, freq=freq, offset=off) * 0.5 + 0.5, 0.0, 1.0)
            elif pat == "GRADIENT":
                ax = {"X": 0, "Y": 1, "Z": 2}[p["grad_axis"]]
                c_ax = pos[:, ax]
                mn, mx = float(c_ax.min()), float(c_ax.max())
                t1 = (c_ax - mn) / max(mx - mn, 1e-6)
                t = np.repeat(t1[:, None], 3, axis=1) if comps == 3 else t1
            else:  # REMAP
                cur = out.attrs(elem).get(nm)
                if cur is None:
                    t = np.zeros((n, comps) if comps > 1 else n, np.float64)
                else:
                    a = np.asarray(cur, np.float64)
                    if comps == 1 and a.ndim > 1:
                        a = np.linalg.norm(a, axis=1)
                    elif comps == 3 and a.ndim == 1:
                        a = np.repeat(a[:, None], 3, axis=1)
                    mn, mx = float(a.min()), float(a.max())
                    t = (a - mn) / max(mx - mn, 1e-6)
            if p["invert"]:
                t = 1.0 - t
            gen = (lo_v + t * (hi_v - lo_v)).astype(np.float32)

        existing = out.attrs(elem).get(nm)
        if existing is None or len(existing) != n:
            base = np.zeros_like(gen)
        else:
            b = np.asarray(existing, np.float32)
            if comps == 1 and b.ndim > 1:
                b = b[:, 0]
            elif comps == 3 and b.ndim == 1:
                b = np.repeat(b[:, None], 3, axis=1)
            base = b.copy()

        op = p["operation"]
        if op == "SET":
            res = gen
        elif op == "ADD":
            res = base + gen
        elif op == "MULTIPLY":
            res = base * gen
        elif op == "MIX":
            m = float(p["mix"])
            res = base * (1.0 - m) + gen * m
        elif op == "MAX":
            res = np.maximum(base, gen)
        else:
            res = np.minimum(base, gen)

        final = base.copy()
        final[mask] = res[mask]
        out.attrs(elem)[nm] = final.astype(np.float32)
        return out


# --------------------------------------------------------------------- 10. Copy to Curves
class APR_SOP_copytocurves(APR_Node, bpy.types.Node):
    """Distribute, orient, taper, and optionally pack copies of Input 1 along curves in Input 2"""
    bl_idname = "APR_SOP_copytocurves"
    bl_label = "Copy to Curves"
    bl_icon = "MOD_ARRAY"
    CATEGORY = "Copy"
    INPUTS = ("Geometry to Copy", "Target Curves")
    PARAMS = (
        ("Placement", ["mode", "count", "spacing", "start_u", "end_u"]),
        ("Transform", ["scale_start", "scale_end", "twist_total", "up_vector", "jitter_scale", "seed", "pack"]),
    )
    mode: PR.E("Spacing Mode", [("COUNT", "Fixed Count", "Place an exact number of copies along each curve"),
                                ("SPACING", "By Spacing", "Place copies at fixed meter intervals along the curve")],
               "COUNT", desc="Determine copy count explicitly or by physical arc-length spacing")
    count: PR.I("Copies per Curve", 12, min=1, max=2000, desc="Number of copies placed along each curve in Fixed Count mode")
    spacing: PR.F("Spacing", 0.5, min=0.01, smax=20.0, desc="Arc-length distance between copies in By Spacing mode")
    start_u: PR.F("Start U", 0.0, min=0.0, max=1.0, desc="Normalized curve position of the first copy")
    end_u: PR.F("End U", 1.0, min=0.0, max=1.0, desc="Normalized curve position of the last copy")
    scale_start: PR.F("Start Scale", 1.0, min=0.01, smax=10.0, desc="Uniform copy scale at the start of the curve")
    scale_end: PR.F("End Scale", 1.0, min=0.01, smax=10.0, desc="Uniform copy scale at the end of the curve (taper)")
    twist_total: PR.F("Total Twist (deg)", 0.0, smin=-1080.0, smax=1080.0, desc="Progressive twist angle along the curve from start to end")
    up_vector: PR.V("Up Vector", (0.0, 0.0, 1.0), desc="Reference up axis stabilizing copy orientation")
    jitter_scale: PR.F("Scale Jitter", 0.0, min=0.0, max=1.0, desc="Random per-copy scale variation fraction")
    seed: PR.I("Seed", 1, min=0, desc="Random seed for scale jitter")
    pack: PR.B("Pack and Instance", False, desc="Output lightweight Packed Geometry instances instead of merged polygons")

    def parm_visible(self, name):
        if name == "count":
            return self.mode == "COUNT"
        if name == "spacing":
            return self.mode == "SPACING"
        return True

    def cook(self, ctx, ins, p):
        src = ins.first()
        cg = ins[1]
        if (not src.npoints and not src.packed) or cg is None or cg.npoints < 2:
            return Geo()
        lines = _extract_polylines(cg)
        if not lines:
            return Geo()
        rng = np.random.default_rng(int(p["seed"]))
        mats = []
        u_lo, u_hi = float(p["start_u"]), float(p["end_u"])
        s0, s1 = float(p["scale_start"]), float(p["scale_end"])
        tw = math.radians(float(p["twist_total"]))
        jit = float(p["jitter_scale"])

        for curve in lines:
            _, _, _, _, arc = _curve_frames(curve, p["up_vector"])
            clen = max(float(arc[-1]), 1e-6)
            span_u = abs(u_hi - u_lo)
            if p["mode"] == "SPACING":
                k = max(1, int(round((clen * span_u) / max(float(p["spacing"]), 1e-4))) + 1)
            else:
                k = max(1, int(p["count"]))
            us = np.linspace(u_lo, u_hi, k) if k > 1 else np.array([0.5 * (u_lo + u_hi)])
            pos, T, B, N, _ = _sample_polyline(curve, us, p["up_vector"])
            frac = np.linspace(0.0, 1.0, k) if k > 1 else np.array([0.0])
            scales = s0 + frac * (s1 - s0)
            if jit > 1e-5:
                scales = scales * (1.0 + rng.uniform(-jit, jit, size=k))
            for i in range(k):
                a = frac[i] * tw
                ca, sa = math.cos(a), math.sin(a)
                bi = B[i] * ca + N[i] * sa
                ni = -B[i] * sa + N[i] * ca
                ti = T[i]
                sc = max(1e-4, float(scales[i]))
                M = np.eye(4, dtype=np.float32)
                M[:3, 0] = bi * sc
                M[:3, 1] = ni * sc
                M[:3, 2] = ti * sc
                M[:3, 3] = pos[i]
                mats.append(M)

        if not mats:
            return Geo()
        M_arr = np.stack(mats, axis=0)
        pg = PackedGroup(src.unpack() if src.packed else src, M_arr)
        if p["pack"]:
            out = Geo()
            out.packed.append(pg)
            return out
        return pg.unpack()


# --------------------------------------------------------------------- 11. Point Relax
class APR_SOP_pointrelax(APR_Node, bpy.types.Node):
    """Push overlapping scattered points apart iteratively respecting `pscale`, optionally snapping back onto an Input 2 surface"""
    bl_idname = "APR_SOP_pointrelax"
    bl_label = "Point Relax"
    bl_icon = "FORCE_CHARGE"
    CATEGORY = "Point"
    INPUTS = ("Points to Relax", "Target Surface (Optional)")
    PARAMS = (
        ("Relaxation", ["iterations", "radius", "use_pscale", "pscale_mult", "strength"]),
        ("Constraint", ["project_surface", "lock_z"]),
    )
    iterations: PR.I("Iterations", 12, min=1, max=100, desc="Number of overlap-repulsion relaxation steps")
    radius: PR.F("Default Radius", 0.25, min=0.001, smax=10.0, desc="Minimum desired spacing radius when `pscale` is absent or ignored")
    use_pscale: PR.B("Use pscale", True, desc="Read each point's `pscale` attribute as its personal collision radius")
    pscale_mult: PR.F("Radius Scale", 1.0, min=0.05, smax=10.0, desc="Multiplier scaling `pscale` radii during relaxation")
    strength: PR.F("Step Size", 0.5, min=0.05, max=1.0, desc="Damping factor per iteration (lower = smoother, higher = faster separation)")
    project_surface: PR.B("Stick to Surface", True, desc="Re-project relaxed points onto Input 2 mesh surface after each step")
    lock_z: PR.B("Lock Z (2D)", False, desc="Keep Z coordinate unchanged so points relax purely on the XY plane")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints < 2:
            return g
        out = g.copy(deep=True)
        P = out.P.astype(np.float64)
        n = len(P)
        z0 = P[:, 2].copy()

        if p["use_pscale"] and "pscale" in out.point and len(out.point["pscale"]) == n:
            radii = np.maximum(np.asarray(out.point["pscale"], np.float64).reshape(-1), 1e-4) * float(p["pscale_mult"])
        else:
            radii = np.full(n, float(p["radius"]), np.float64)
        max_r = float(radii.max())

        surf = ins[1]
        bvh = None
        if p["project_surface"] and surf is not None and surf.nprims:
            tris = triangles(surf)[0]
            if len(tris):
                bvh = BVHTree.FromPolygons(surf.P.tolist(), tris.tolist())

        iters = max(1, int(p["iterations"]))
        step = float(p["strength"])
        search_r = max_r * 2.05

        for it in range(iters):
            C.check_cancel()
            if it % 3 == 0:
                C.set_progress(it / iters, self.name)
            kd = KDTree(n)
            for i in range(n):
                kd.insert(Vector(P[i]), i)
            kd.balance()
            disp = np.zeros_like(P)
            for i in range(n):
                ri = radii[i]
                hits = kd.find_range(Vector(P[i]), ri + max_r)
                for _co, j, dist in hits:
                    if j == i:
                        continue
                    min_d = ri + radii[j]
                    if dist < min_d:
                        if dist < 1e-7:
                            # Deterministic tiny jitter to break coincident overlap
                            ang = (i * 1.6180339 + j * 2.7182818) * math.tau
                            dv = np.array([math.cos(ang), math.sin(ang), 0.0])
                        else:
                            dv = (P[i] - P[j]) / dist
                        disp[i] += dv * ((min_d - dist) * 0.5)
            P += disp * step
            if p["lock_z"]:
                P[:, 2] = z0
            if bvh is not None:
                for i in range(n):
                    loc, no, _fi, _d = bvh.find_nearest(Vector(P[i]))
                    if loc is not None:
                        P[i] = (loc.x, loc.y, loc.z)

        out.P = P.astype(np.float32)
        if bvh is not None:
            N_out = np.zeros((n, 3), np.float32)
            for i in range(n):
                _loc, no, _fi, _d = bvh.find_nearest(Vector(P[i]))
                if no is not None:
                    N_out[i] = (no.x, no.y, no.z)
                else:
                    N_out[i] = (0.0, 0.0, 1.0)
            out.point["N"] = N_out
        return out


CLASSES = (
    APR_SOP_shortestpath,
    APR_SOP_ends,
    APR_SOP_polyexpand2d,
    APR_SOP_remesh,
    APR_SOP_uvtransform,
    APR_SOP_solidify,
    APR_SOP_rbdmaterialfracture,
    APR_SOP_pathdeform,
    APR_SOP_attribadjust,
    APR_SOP_copytocurves,
    APR_SOP_pointrelax,
)
