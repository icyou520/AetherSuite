"""Procedural modeling SOPs: PolyBevel, PolyReduce, PolyFill, PolyBridge, Divide, Convert Line, Convex Hull,
Twist, Lattice, Attribute Noise, Attribute Copy, Orient Along Curve, Curve, Platonic Solids,
Scatter and Align, Group Combine, Group Promote, Exploded View."""

import fnmatch
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from .. import cook as C
from .. import meshio
from .. import noise as NZ
from .. import params as PR
from ..geo import Geo, connectivity, parse_group, triangles
from ..trees import APR_Node


def _match_names(avail, pattern):
    pats = [w for w in (pattern or "").replace(",", " ").split() if w]
    if not pats:
        return []
    return [k for k in avail if any(fnmatch.fnmatchcase(k, pt) for pt in pats)]


def _to_bm(geo):
    bm = bmesh.new()
    verts = [bm.verts.new(p) for p in geo.P]
    bm.verts.ensure_lookup_table()
    for i in range(geo.nprims):
        vs = [verts[int(k)] for k in geo.verts[geo.starts[i]:geo.starts[i + 1]]]
        if len(vs) >= 3:
            try:
                bm.faces.new(vs)
            except ValueError:
                pass
        elif len(vs) == 2:
            try:
                bm.edges.new(vs)
            except ValueError:
                pass
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def _from_bm(bm):
    bm.verts.index_update()
    P = np.array([tuple(v.co) for v in bm.verts], np.float32) if len(bm.verts) else np.zeros((0, 3), np.float32)
    faces = [[v.index for v in f.verts] for f in bm.faces]
    if not faces and len(bm.edges):
        edges = [[e.verts[0].index, e.verts[1].index] for e in bm.edges]
        return Geo(P, edges, closed=False)
    return Geo(P, faces)


def _quat_from_basis(N, up):
    """Build (N, 4) xyzw orient quaternions whose +Z aligns with N and +Y with up."""
    n = len(N)
    z = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    u = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    x = np.cross(u, z)
    xl = np.linalg.norm(x, axis=1, keepdims=True)
    alt = np.where(np.abs(z[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    x = np.where(xl < 1e-6, np.cross(alt, z), x)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y = np.cross(z, x)
    # 3x3 rotation matrices M = [x y z] -> xyzw quaternion
    q = np.zeros((n, 4), np.float64)
    tr = x[:, 0] + y[:, 1] + z[:, 2]
    for i in range(n):
        m00, m10, m20 = x[i]
        m01, m11, m21 = y[i]
        m02, m12, m22 = z[i]
        t = tr[i]
        if t > 0.0:
            s = math.sqrt(t + 1.0) * 2.0
            q[i] = ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
        elif m00 > m11 and m00 > m22:
            s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
            q[i] = (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
        elif m11 > m22:
            s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
            q[i] = ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
        else:
            s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
            q[i] = ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    return q.astype(np.float32)


# --------------------------------------------------------------------- 1. PolyBevel
class APR_SOP_polybevel(APR_Node, bpy.types.Node):
    """Bevel sharp polygon edges or vertices with controllable offset, divisions, profile and angle threshold"""
    bl_idname = "APR_SOP_polybevel"
    bl_label = "PolyBevel"
    bl_icon = "MOD_BEVEL"
    CATEGORY = "Polygon"
    PARAMS = (
        ("Bevel", ["distance", "divisions", "profile", "affect"]),
        ("Selection & Limits", ["group", "min_angle", "clamp_overlap"]),
    )
    group: PR.S("Group", "", desc="Optional point or primitive group restricting which edges/vertices are beveled")
    affect: PR.E("Affect", [("EDGES", "Edges", "Bevel polygon edges"), ("VERTICES", "Points", "Chamfer vertices")],
                 desc="Choose whether to bevel edges or individual corner vertices")
    distance: PR.F("Distance", 0.08, min=0.0, smax=2.0, desc="Bevel offset width along adjacent faces")
    divisions: PR.I("Divisions", 2, min=1, max=16, desc="Number of rounded segments across the bevel")
    profile: PR.F("Shape", 0.5, min=0.0, max=1.0, desc="Profile roundness (0.5 = circular arc, 0 = concave, 1 = sharp)")
    min_angle: PR.F("Ignore Flat Angle", 20.0, min=0.0, max=180.0,
                    desc="Only bevel edges whose dihedral angle exceeds this angle in degrees (0 = bevel all)")
    clamp_overlap: PR.B("Clamp Overlap", True, desc="Stop bevel width automatically before adjacent bevels collide")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints == 0 or p["distance"] <= 0.0:
            return g
        bm = _to_bm(g)
        try:
            bm.normal_update()
            grp = p["group"].strip()
            if p["affect"] == "VERTICES":
                mask = parse_group(g, grp, "point") if grp else np.ones(g.npoints, bool)
                geom = [bm.verts[i] for i in range(min(len(bm.verts), len(mask))) if mask[i]]
            else:
                if grp:
                    if grp in g.rgroups or grp.startswith("@"):
                        fmask = parse_group(g, grp, "prim")
                        fset = {i for i, ok in enumerate(fmask) if ok}
                        cand = [e for e in bm.edges if any(f.index in fset for f in e.link_faces)]
                    else:
                        pmask = parse_group(g, grp, "point")
                        pset = {i for i, ok in enumerate(pmask) if ok}
                        cand = [e for e in bm.edges if e.verts[0].index in pset and e.verts[1].index in pset]
                else:
                    cand = list(bm.edges)
                thresh = math.radians(p["min_angle"])
                if thresh > 1e-6:
                    geom = [e for e in cand if len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= thresh]
                else:
                    geom = cand
            if geom:
                bmesh.ops.bevel(bm, geom=geom, offset=float(p["distance"]), offset_type="OFFSET",
                                segments=int(p["divisions"]), profile=float(p["profile"]),
                                affect=p["affect"], clamp_overlap=bool(p["clamp_overlap"]))
            return _from_bm(bm)
        finally:
            bm.free()


# --------------------------------------------------------------------- 2. PolyReduce
class APR_SOP_polyreduce(APR_Node, bpy.types.Node):
    """Reduce polygon count by target percentage or planar angle while preserving silhouette"""
    bl_idname = "APR_SOP_polyreduce"
    bl_label = "PolyReduce"
    bl_icon = "MOD_DECIM"
    CATEGORY = "Polygon"
    PARAMS = ("mode", "percent", "angle_limit", "triangulate")
    mode: PR.E("Method", [("COLLAPSE", "Percent to Keep", "Edge-collapse decimation to a target face percentage"),
                          ("DISSOLVE", "Planar Dissolve", "Merge coplanar faces flatter than the angle limit")],
               desc="Reduction algorithm: edge-collapse percentage or planar face merging")
    percent: PR.F("Percent to Keep", 50.0, min=1.0, max=100.0,
                  desc="Percentage of original polygons to keep (100 = unchanged, 10 = 90% reduction)")
    angle_limit: PR.F("Angle Limit", 5.0, min=0.0, max=180.0,
                      desc="Maximum angle in degrees between adjacent faces to merge in Planar mode")
    triangulate: PR.B("Triangulate Output", False, desc="Triangulate all faces after reduction")

    def parm_visible(self, name):
        if name == "percent":
            return self.mode == "COLLAPSE"
        if name == "angle_limit":
            return self.mode == "DISSOLVE"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.nprims == 0:
            return g
        me = bpy.data.meshes.new("_apr_reduce_me")
        ob = bpy.data.objects.new("_apr_reduce_ob", me)
        col = C.internal_collection(ctx.scene)
        col.objects.link(ob)
        try:
            meshio.to_mesh(g, me)
            mod = ob.modifiers.new("Decimate", "DECIMATE")
            mod.decimate_type = p["mode"]
            if p["mode"] == "COLLAPSE":
                mod.ratio = max(0.005, min(1.0, float(p["percent"]) / 100.0))
                mod.use_collapse_triangulate = bool(p["triangulate"])
            else:
                mod.angle_limit = math.radians(float(p["angle_limit"]))
            dg = bpy.context.evaluated_depsgraph_get()
            ev = ob.evaluated_get(dg)
            out = meshio.from_mesh(ev.to_mesh())
            ev.to_mesh_clear()
            return out
        finally:
            bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.meshes.remove(me, do_unlink=True)


# --------------------------------------------------------------------- 3. PolyFill
class APR_SOP_polyfill(APR_Node, bpy.types.Node):
    """Cap open boundary holes in a polygon mesh with clean triangles or single n-gon patches"""
    bl_idname = "APR_SOP_polyfill"
    bl_label = "PolyFill"
    bl_icon = "MOD_SOLIDIFY"
    CATEGORY = "Polygon"
    PARAMS = ("fill_mode", "max_sides", "fill_group")
    fill_mode: PR.E("Fill Mode", [("BEAUTY", "Triangulated Patch", "Fill holes with clean Delaunay-style triangles"),
                                  ("NGON", "Single Polygon", "Cap each open boundary loop with a single n-gon face")],
                    desc="How open boundary loops are filled")
    max_sides: PR.I("Max Hole Edges", 0, min=0, smax=200,
                    desc="Maximum number of edges a hole may have to be filled (0 = fill all holes)")
    fill_group: PR.S("Patch Group", "fill", desc="Optional primitive group name assigned to newly created cap faces")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints == 0:
            return g
        bm = _to_bm(g)
        try:
            orig_n = len(bm.faces)
            boundary = [e for e in bm.edges if e.is_boundary]
            if boundary:
                if p["fill_mode"] == "NGON":
                    bmesh.ops.holes_fill(bm, edges=boundary, sides=int(p["max_sides"]))
                else:
                    res = bmesh.ops.holes_fill(bm, edges=boundary, sides=int(p["max_sides"]))
                    new_faces = res.get("faces", [])
                    if new_faces:
                        bmesh.ops.triangulate(bm, faces=new_faces, quad_method="BEAUTY", ngon_method="BEAUTY")
            out = _from_bm(bm)
            fg = p["fill_group"].strip()
            if fg and out.nprims > orig_n:
                mask = np.zeros(out.nprims, bool)
                mask[orig_n:] = True
                out.rgroups[fg] = mask
            return out
        finally:
            bm.free()


# --------------------------------------------------------------------- 4. PolyBridge
class APR_SOP_polybridge(APR_Node, bpy.types.Node):
    """Connect open boundary edge loops with a smooth bridged surface (1 input or bridge Input 1 to Input 2)"""
    bl_idname = "APR_SOP_polybridge"
    bl_label = "PolyBridge"
    bl_icon = "MOD_MULTIRES"
    CATEGORY = "Polygon"
    INPUTS = ("Input 1", "Input 2")
    PARAMS = ("divisions", "twist", "smoothness", "profile_factor")
    divisions: PR.I("Divisions", 4, min=0, max=64, desc="Number of edge loop subdivisions along the bridge span")
    twist: PR.I("Twist", 0, smin=-16, smax=16, desc="Integer loop offset twist between the two bridged boundaries")
    smoothness: PR.F("Smoothness", 1.0, min=0.0, smax=4.0, desc="Curvature tension of the interpolated bridge surface")
    profile_factor: PR.F("Spine Bulge", 0.0, smin=-2.0, smax=2.0, desc="Inward/outward bulge along the bridge profile")

    def cook(self, ctx, ins, p):
        g0 = ins.first()
        g1 = ins[1]
        src = Geo.merge([g0, g1]) if (g1 is not None and g1.npoints) else g0
        if src.npoints == 0:
            return src
        bm = _to_bm(src)
        try:
            boundary = [e for e in bm.edges if e.is_boundary]
            if len(boundary) >= 3:
                res = bmesh.ops.bridge_loops(bm, edges=boundary, use_pairs=True, use_cyclic=False,
                                             twist_offset=int(p["twist"]))
                if p["divisions"] > 0:
                    bset = set(boundary)
                    b_faces = [f for f in res.get("faces", []) if f.is_valid]
                    cross = list({e for f in b_faces for e in f.edges if e not in bset and e.is_valid})
                    if cross:
                        bmesh.ops.subdivide_edges(bm, edges=cross, cuts=int(p["divisions"]),
                                                  smooth=float(p["smoothness"]),
                                                  fractal=0.0, use_grid_fill=True)
            return _from_bm(bm)
        finally:
            bm.free()


# --------------------------------------------------------------------- 5. Divide
class APR_SOP_divide(APR_Node, bpy.types.Node):
    """Triangulate polygons, compute Voronoi-like Dual Mesh, bricker-slice on a grid, or extract outer outline"""
    bl_idname = "APR_SOP_divide"
    bl_label = "Divide"
    bl_icon = "MOD_REMESH"
    CATEGORY = "Polygon"
    PARAMS = ("convex", "bricker", "brick_size", "dual", "remove_shared")
    convex: PR.B("Convex Polygons", True, desc="Triangulate polygons into convex triangles")
    bricker: PR.B("Bricker Polygons", False, desc="Slice the mesh with an axis-aligned 3D grid of planes")
    brick_size: PR.V("Brick Size", (0.5, 0.5, 0.5), min=0.01, desc="Grid cell spacing along X, Y, Z for Bricker slicing")
    dual: PR.B("Compute Dual", False, desc="Replace vertices with faces and faces with vertices (hex/honeycomb mesh)")
    remove_shared: PR.B("Remove Shared Edges", False, desc="Dissolve interior edges, leaving only open boundary outlines")

    def parm_visible(self, name):
        if name == "brick_size":
            return self.bricker
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.nprims == 0:
            return g
        bm = _to_bm(g)
        try:
            if p["bricker"]:
                lo, hi = g.bbox()
                sz = [max(0.01, float(x)) for x in p["brick_size"]]
                for ax, normal in ((0, (1, 0, 0)), (1, (0, 1, 0)), (2, (0, 0, 1))):
                    n_cuts = min(64, int((hi[ax] - lo[ax]) / sz[ax]))
                    start = math.floor(lo[ax] / sz[ax] + 1) * sz[ax]
                    for k in range(n_cuts):
                        val = start + k * sz[ax]
                        if lo[ax] + 1e-4 < val < hi[ax] - 1e-4:
                            co = [0.0, 0.0, 0.0]
                            co[ax] = val
                            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
                            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=normal)
            if p["convex"] and not p["dual"] and not p["remove_shared"]:
                bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
            if p["dual"]:
                bm.faces.ensure_lookup_table()
                bm.verts.ensure_lookup_table()
                bm.normal_update()
                fcenters = [f.calc_center_median() for f in bm.faces]
                new_P = np.array([tuple(c) for c in fcenters], np.float32)
                new_faces = []
                for v in bm.verts:
                    if v.is_boundary or len(v.link_faces) < 3:
                        continue
                    # Order faces around vertex using edge loop walk
                    f0 = v.link_faces[0]
                    ordered = [f0]
                    cur_f = f0
                    cur_e = next((e for e in f0.edges if v in e.verts), None)
                    for _ in range(len(v.link_faces) - 1):
                        if cur_e is None:
                            break
                        nxt_f = next((f for f in cur_e.link_faces if f != cur_f and f not in ordered), None)
                        if nxt_f is None:
                            other_e = next((e for e in cur_f.edges if v in e.verts and e != cur_e), None)
                            if other_e is None:
                                break
                            cur_e = other_e
                            nxt_f = next((f for f in cur_e.link_faces if f != cur_f and f not in ordered), None)
                        if nxt_f is None:
                            break
                        ordered.append(nxt_f)
                        cur_e = next((e for e in nxt_f.edges if v in e.verts and e != cur_e), None)
                        cur_f = nxt_f
                    if len(ordered) >= 3:
                        idxs = [f.index for f in ordered]
                        # Ensure winding matches vertex normal
                        c0, c1, c2 = fcenters[idxs[0]], fcenters[idxs[1]], fcenters[idxs[2]]
                        if (c1 - c0).cross(c2 - c0).dot(v.normal) < 0:
                            idxs.reverse()
                        new_faces.append(idxs)
                return Geo(new_P, new_faces)
            if p["remove_shared"]:
                inner = [e for e in bm.edges if len(e.link_faces) >= 2]
                if inner:
                    bmesh.ops.dissolve_edges(bm, edges=inner, use_verts=True)
            return _from_bm(bm)
        finally:
            bm.free()


# --------------------------------------------------------------------- 6. Convert Line
class APR_SOP_convertline(APR_Node, bpy.types.Node):
    """Convert every unique mesh edge into an independent 2-point polyline with a @restlength primitive attribute"""
    bl_idname = "APR_SOP_convertline"
    bl_label = "Convert Line"
    bl_icon = "MOD_WIREFRAME"
    CATEGORY = "Polygon"
    PARAMS = ("compute_restlength", "attr_name")
    compute_restlength: PR.B("Compute Rest Length", True,
                             desc="Store each edge's length on a primitive float attribute (useful for wire/weaver sims)")
    attr_name: PR.S("Length Attribute", "restlength", desc="Name of the primitive attribute storing edge lengths")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints == 0:
            return g
        e = g.edges()
        if not len(e):
            return Geo(g.P.copy())
        out = Geo(g.P.copy(), e.tolist(), closed=False)
        for k, v in g.point.items():
            out.point[k] = v.copy()
        for k, v in g.pgroups.items():
            out.pgroups[k] = v.copy()
        if p["compute_restlength"]:
            nm = p["attr_name"].strip() or "restlength"
            lens = np.linalg.norm(g.P[e[:, 1]] - g.P[e[:, 0]], axis=1).astype(np.float32)
            out.prim[nm] = lens
        return out


# --------------------------------------------------------------------- 7. Convex Hull
class APR_SOP_convexhull(APR_Node, bpy.types.Node):
    """Wrap the input points or geometry tightly in a 3D convex hull shell"""
    bl_idname = "APR_SOP_convexhull"
    bl_label = "Convex Hull"
    bl_icon = "MESH_ICOSPHERE"
    CATEGORY = "Polygon"
    PARAMS = ("inflate",)
    inflate: PR.F("Inflate Offset", 0.0, smin=-0.5, smax=2.0,
                  desc="Push the resulting hull outward along vertex normals by this distance")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.npoints < 4:
            return g
        bm = bmesh.new()
        try:
            for pt in g.P:
                bm.verts.new(pt)
            bm.verts.ensure_lookup_table()
            res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
            unused = [v for v in res.get("geom_unused", []) if isinstance(v, bmesh.types.BMVert) and v.is_valid]
            if unused:
                bmesh.ops.delete(bm, geom=unused, context="VERTS")
            out = _from_bm(bm)
            if abs(p["inflate"]) > 1e-6 and out.npoints:
                out.P = (out.P + out.point_normals() * float(p["inflate"])).astype(np.float32)
            return out
        finally:
            bm.free()


# --------------------------------------------------------------------- 8. Twist (Deformer)
class APR_SOP_twist(APR_Node, bpy.types.Node):
    """Deform geometry with Twist, Taper, or Squash & Stretch along an axis with smooth capture range"""
    bl_idname = "APR_SOP_twist"
    bl_label = "Twist"
    bl_icon = "MOD_SIMPLEDEFORM"
    CATEGORY = "Deform"
    PARAMS = (
        ("Deform", ["operation", "strength", "axis"]),
        ("Capture & Selection", ["capture_min", "capture_max", "origin", "smooth_falloff", "group"]),
    )
    group: PR.S("Group", "", desc="Optional point group to restrict the deformation")
    operation: PR.E("Operation", [("TWIST", "Twist", "Rotate points progressively around the primary axis"),
                                  ("TAPER", "Taper", "Scale cross-section linearly from base to tip"),
                                  ("SQUASH", "Squash & Stretch", "Volume-preserving bulge/stretch along the axis")],
                    desc="Deformation mode: Twist, Taper, or volume-preserving Squash & Stretch")
    axis: PR.E("Primary Axis", [("Z", "Z", ""), ("Y", "Y", ""), ("X", "X", "")],
               desc="Axis along which the deformation progresses")
    strength: PR.F("Strength", 90.0, smin=-360.0, smax=360.0,
                   desc="Twist angle in degrees, or taper/squash factor (1.0 = 100% scale change)")
    capture_min: PR.F("Capture Min", -1.0, smin=-10.0, smax=10.0,
                      desc="Start coordinate along the primary axis where deformation begins")
    capture_max: PR.F("Capture Max", 1.0, smin=-10.0, smax=10.0,
                      desc="End coordinate along the primary axis where deformation reaches full strength")
    origin: PR.V("Origin", (0.0, 0.0, 0.0), subtype="TRANSLATION", desc="Pivot point of the deformer")
    smooth_falloff: PR.B("Smooth Falloff", False, desc="Apply cubic smoothstep easing across the capture range")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if g.npoints == 0:
            return g
        m = parse_group(g, p["group"], "point") if p["group"].strip() else np.ones(g.npoints, bool)
        ax = {"X": 0, "Y": 1, "Z": 2}[p["axis"]]
        u_ax, v_ax = [i for i in (0, 1, 2) if i != ax]
        orig = np.asarray(p["origin"], np.float64)
        P = g.P.astype(np.float64) - orig
        c0, c1 = float(p["capture_min"]), float(p["capture_max"])
        span = c1 - c0 if abs(c1 - c0) > 1e-9 else 1.0
        t = np.clip((P[:, ax] - c0) / span, 0.0, 1.0)
        if p["smooth_falloff"]:
            t = t * t * (3.0 - 2.0 * t)
        op = p["operation"]
        s = float(p["strength"])
        Q = P.copy()
        if op == "TWIST":
            ang = np.radians(s) * t
            ca, sa = np.cos(ang), np.sin(ang)
            Q[:, u_ax] = P[:, u_ax] * ca - P[:, v_ax] * sa
            Q[:, v_ax] = P[:, u_ax] * sa + P[:, v_ax] * ca
        elif op == "TAPER":
            # Normalize degree-friendly default: allow small factors or degrees/90
            fac = np.maximum(0.0, 1.0 + s * t)
            Q[:, u_ax] = P[:, u_ax] * fac
            Q[:, v_ax] = P[:, v_ax] * fac
        elif op == "SQUASH":
            stretch = max(0.1, 1.0 + s)
            bulge = 1.0 / math.sqrt(stretch)
            bell = np.sin(t * math.pi)
            fac = 1.0 + (bulge - 1.0) * bell
            Q[:, ax] = c0 + (P[:, ax] - c0) * stretch
            Q[:, u_ax] = P[:, u_ax] * fac
            Q[:, v_ax] = P[:, v_ax] * fac
        out_P = g.P.astype(np.float64)
        out_P[m] = Q[m] + orig
        g.P = out_P.astype(np.float32)
        return g


# --------------------------------------------------------------------- 9. Lattice (FFD)
class APR_SOP_lattice(APR_Node, bpy.types.Node):
    """Deform Input 1 using a Rest Lattice (Input 2) and Deformed Lattice (Input 3) via trilinear/IDW interpolation"""
    bl_idname = "APR_SOP_lattice"
    bl_label = "Lattice"
    bl_icon = "MOD_LATTICE"
    CATEGORY = "Deform"
    INPUTS = ("Geometry", "Rest Lattice", "Deformed Lattice")
    PARAMS = ("divisions", "radius", "falloff")
    divisions: PR.IV("Divisions (X,Y,Z)", (2, 2, 2), min=2,
                     desc="Number of lattice grid points along X, Y, Z when using a structured box lattice")
    radius: PR.F("Point Falloff Radius", 1.5, min=0.01, smax=10.0,
                 desc="Influence radius used when the lattice cage has arbitrary point topology")
    falloff: PR.F("Sharpness", 2.0, min=0.2, smax=8.0,
                  desc="Distance falloff exponent for arbitrary-cage point interpolation")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        rest, defm = ins[1], ins[2]
        if g.npoints == 0 or rest is None or defm is None or rest.npoints == 0 or rest.npoints != defm.npoints:
            return g
        R = rest.P.astype(np.float64)
        D = defm.P.astype(np.float64)
        delta = D - R
        P = g.P.astype(np.float64)
        nx, ny, nz = (int(x) for x in p["divisions"])
        if rest.npoints == nx * ny * nz:
            # Sort rest lattice points lexicographically (z, y, x) into a structured grid for exact trilinear FFD
            lo, hi = R.min(0), R.max(0)
            span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
            order = np.lexsort((np.round(R[:, 0], 4), np.round(R[:, 1], 4), np.round(R[:, 2], 4)))
            grid = delta[order].reshape(nz, ny, nx, 3)
            uvw = np.clip((P - lo) / span, 0.0, 1.0)
            gx = uvw[:, 0] * (nx - 1)
            gy = uvw[:, 1] * (ny - 1)
            gz = uvw[:, 2] * (nz - 1)
            ix = np.minimum(gx.astype(np.int64), nx - 2)
            iy = np.minimum(gy.astype(np.int64), ny - 2)
            iz = np.minimum(gz.astype(np.int64), nz - 2)
            fx, fy, fz = (gx - ix)[:, None], (gy - iy)[:, None], (gz - iz)[:, None]
            c000 = grid[iz, iy, ix]
            c100 = grid[iz, iy, ix + 1]
            c010 = grid[iz, iy + 1, ix]
            c110 = grid[iz, iy + 1, ix + 1]
            c001 = grid[iz + 1, iy, ix]
            c101 = grid[iz + 1, iy, ix + 1]
            c011 = grid[iz + 1, iy + 1, ix]
            c111 = grid[iz + 1, iy + 1, ix + 1]
            c00 = c000 * (1 - fx) + c100 * fx
            c10 = c010 * (1 - fx) + c110 * fx
            c01 = c001 * (1 - fx) + c101 * fx
            c11 = c011 * (1 - fx) + c111 * fx
            c0 = c00 * (1 - fy) + c10 * fy
            c1 = c01 * (1 - fy) + c11 * fy
            disp = c0 * (1 - fz) + c1 * fz
            g.P = (P + disp).astype(np.float32)
            return g
        # Smooth inverse-distance fallback for arbitrary cages
        diff = P[:, None, :] - R[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        rad = max(float(p["radius"]), 1e-4)
        w = np.power(np.maximum(0.0, 1.0 - dist / rad), float(p["falloff"]))
        wsum = w.sum(axis=1, keepdims=True)
        # If outside radius everywhere, fall back to nearest-point inverse distance
        fb = 1.0 / np.maximum(dist ** float(p["falloff"]), 1e-6)
        fb /= fb.sum(axis=1, keepdims=True)
        W = np.where(wsum > 1e-9, w / np.maximum(wsum, 1e-9), fb)
        g.P = (P + W @ delta).astype(np.float32)
        return g


# --------------------------------------------------------------------- 10. Attribute Noise
class APR_SOP_attribnoise(APR_Node, bpy.types.Node):
    """Generate procedural 3D Perlin, fBm, Worley or Curl noise into any point or primitive attribute"""
    bl_idname = "APR_SOP_attribnoise"
    bl_label = "Attribute Noise"
    bl_icon = "FORCE_TURBULENCE"
    CATEGORY = "Attribute"
    PARAMS = (
        ("Noise", ["attr_name", "noise_type", "amplitude", "element_size", "offset"]),
        ("Detail & Animation", ["octaves", "roughness", "out_range", "animate", "pulse_speed"]),
        ("Target & Selection", ["elem", "data_type", "operation", "group"]),
    )
    elem: PR.E("Class", [("point", "Points", ""), ("prim", "Primitives", "")],
               desc="Whether to write the noise attribute on points or primitives")
    group: PR.S("Group", "", desc="Optional group restricting which elements receive noise")
    attr_name: PR.S("Attribute Name", "Cd", desc="Target attribute name (e.g. Cd, pscale, density, v, P)")
    data_type: PR.E("Type", [("FLOAT", "Float (1D)", "Single scalar noise value"),
                             ("VECTOR", "Vector (3D)", "Three-component XYZ/RGB noise vector")],
                    desc="Generate 1D float noise or 3D vector/color noise")
    operation: PR.E("Operation", [("SET", "Set", "Overwrite attribute with noise"),
                                  ("ADD", "Add", "Add noise onto existing attribute values"),
                                  ("MULTIPLY", "Multiply", "Multiply existing attribute values by noise")],
                    desc="How noise combines with an existing attribute")
    noise_type: PR.E("Noise Type", [("FBM", "Simplex / fBm", "Multi-octave fractional Brownian motion"),
                                    ("PERLIN", "Perlin", "Smooth single-octave gradient noise"),
                                    ("CURL", "Curl (Divergence-Free)", "Swirling 3D curl vector field"),
                                    ("WORLEY", "Worley (Cellular)", "Cellular distance pattern")],
                     desc="Procedural noise basis function")
    amplitude: PR.F("Amplitude", 1.0, smin=0.0, smax=5.0, desc="Overall multiplier on noise intensity")
    element_size: PR.F("Element Size", 1.0, min=0.001, smax=10.0,
                       desc="World-space size of noise features (larger = smoother, smaller = finer detail)")
    octaves: PR.I("Octaves", 3, min=1, max=8, desc="Number of layered fractal detail octaves for fBm")
    roughness: PR.F("Roughness", 0.5, min=0.0, max=1.0, desc="Amplitude ratio of each successive fractal octave")
    offset: PR.V("Offset", (0.0, 0.0, 0.0), desc="3D shift applied to the noise lookup coordinates")
    out_range: PR.E("Range", [("ZERO_ONE", "0 to 1", "Remap noise into [0, 1] (ideal for masks & colors)"),
                              ("SIGNED", "-1 to 1", "Zero-centered signed noise (ideal for displacements & velocity)")],
                    desc="Output range of the noise values before amplitude scaling")
    animate: PR.B("Animate", False, desc="Continuously evolve the noise offset over timeline frames")
    pulse_speed: PR.F("Animation Speed", 0.5, smin=-5.0, smax=5.0, desc="Rate of noise evolution per second when Animate is on")

    def is_time_dependent(self, p):
        return super().is_time_dependent(p) or bool(p["animate"])

    def parm_visible(self, name):
        if name in ("octaves", "roughness"):
            return self.noise_type == "FBM"
        if name == "pulse_speed":
            return self.animate
        return True

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        cls = p["elem"]
        n = g.count(cls)
        if n == 0:
            return g
        m = parse_group(g, p["group"], cls) if p["group"].strip() else np.ones(n, bool)
        pos = (g.P if cls == "point" else g.prim_centers()).astype(np.float64)
        t_off = np.array([0.0, 0.0, (ctx.frame / max(ctx.fps, 1.0)) * float(p["pulse_speed"])]) if p["animate"] else 0.0
        Q = pos / max(float(p["element_size"]), 1e-4) + np.asarray(p["offset"], np.float64) + t_off
        nt = p["noise_type"]
        is_vec = p["data_type"] == "VECTOR" or nt == "CURL"
        if nt == "CURL":
            e = 1e-3
            def F(X):
                return np.stack([NZ.perlin(X), NZ.perlin(X + (31.4, 7.7, 2.9)), NZ.perlin(X + (-5.3, 19.1, 11.7))], 1)
            dx, dy, dz = np.array([e, 0, 0]), np.array([0, e, 0]), np.array([0, 0, e])
            Fx = (F(Q + dx) - F(Q - dx)) / (2 * e)
            Fy = (F(Q + dy) - F(Q - dy)) / (2 * e)
            Fz = (F(Q + dz) - F(Q - dz)) / (2 * e)
            val = np.stack([Fy[:, 2] - Fz[:, 1], Fz[:, 0] - Fx[:, 2], Fx[:, 1] - Fy[:, 0]], 1)
        elif nt == "WORLEY":
            # Vectorized fast 3x3x3 cell-jitter Worley distance
            ci = np.floor(Q)
            best = np.full(len(Q), 1e9, np.float64)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        c = ci + np.array([dx, dy, dz])
                        h = c[:, 0] * 127.1 + c[:, 1] * 311.7 + c[:, 2] * 74.7
                        jit = np.stack([NZ.hash01(h, 0.0), NZ.hash01(h, 1.0), NZ.hash01(h, 2.0)], 1)
                        d = np.linalg.norm((c + jit) - Q, axis=1)
                        best = np.minimum(best, d)
            val = np.clip(best, 0.0, 1.5) / 1.5
            if p["out_range"] == "SIGNED":
                val = val * 2.0 - 1.0
            if is_vec:
                val = np.repeat(val[:, None], 3, axis=1)
        elif nt == "PERLIN":
            if is_vec:
                val = np.stack([NZ.perlin(Q), NZ.perlin(Q + (31.4, 7.7, 2.9)), NZ.perlin(Q + (-5.3, 19.1, 11.7))], 1)
            else:
                val = NZ.perlin(Q)
            if p["out_range"] == "ZERO_ONE":
                val = 0.5 + 0.5 * np.clip(val, -1.0, 1.0)
        else:
            if is_vec:
                val = NZ.vfbm(Q, octaves=int(p["octaves"]), roughness=float(p["roughness"]))
            else:
                val = NZ.fbm(Q, octaves=int(p["octaves"]), roughness=float(p["roughness"]))
            if p["out_range"] == "ZERO_ONE":
                val = 0.5 + 0.5 * np.clip(val, -1.0, 1.0)
        val = val * float(p["amplitude"])
        nm = p["attr_name"].strip() or "noise"
        op = p["operation"]
        if nm == "P" and cls == "point":
            cur = g.P.astype(np.float64).copy()
            v3 = val if val.ndim == 2 else np.repeat(val[:, None], 3, 1)
            cur[m] = v3[m] if op == "SET" else (cur[m] + v3[m] if op == "ADD" else cur[m] * v3[m])
            g.P = cur.astype(np.float32)
            return g
        d = g.attrs(cls)
        if nm in d and op != "SET":
            cur = np.asarray(d[nm], np.float64).copy()
            if cur.ndim == 2 and val.ndim == 1:
                val = np.repeat(val[:, None], cur.shape[1], 1)
            elif cur.ndim == 1 and val.ndim == 2:
                val = val[:, 0]
            cur[m] = cur[m] + val[m] if op == "ADD" else cur[m] * val[m]
            d[nm] = cur.astype(np.float32)
        else:
            cur = np.asarray(d[nm], np.float64).copy() if (nm in d and np.asarray(d[nm]).shape == val.shape) else np.zeros(val.shape, np.float64)
            cur[m] = val[m]
            d[nm] = cur.astype(np.float32)
        return g


# --------------------------------------------------------------------- 11. Attribute Copy
class APR_SOP_attribcopy(APR_Node, bpy.types.Node):
    """Copy point, primitive, or detail attributes from Input 2 onto Input 1 by index or matching ID attribute"""
    bl_idname = "APR_SOP_attribcopy"
    bl_label = "Attribute Copy"
    bl_icon = "COPYDOWN"
    CATEGORY = "Attribute"
    INPUTS = ("Target", "Source")
    PARAMS = ("elem", "attrs", "match_attr")
    elem: PR.E("Class", [("point", "Points", ""), ("prim", "Primitives", ""), ("detail", "Detail", "")],
               desc="Attribute class to copy from Input 2 to Input 1")
    attrs: PR.S("Attribute Name", "*", desc="Space-separated attribute name(s) or wildcard patterns (e.g. Cd pscale *)")
    match_attr: PR.S("Match by Attribute", "",
                     desc="Optional attribute (e.g. id or name) to match elements by value instead of element index")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        src = ins[1]
        if src is None:
            return g
        cls = p["elem"]
        if cls == "detail":
            for k in _match_names(src.detail.keys(), p["attrs"]):
                g.detail[k] = src.detail[k].copy() if isinstance(src.detail[k], np.ndarray) else src.detail[k]
            return g
        nt, ns = g.count(cls), src.count(cls)
        if nt == 0 or ns == 0:
            return g
        match_nm = p["match_attr"].strip()
        if match_nm and match_nm in g.attrs(cls) and match_nm in src.attrs(cls):
            svals = np.asarray(src.attrs(cls)[match_nm])
            tvals = np.asarray(g.attrs(cls)[match_nm])
            lut = {v: i for i, v in enumerate(svals.tolist())}
            idx = np.array([lut.get(v, -1) for v in tvals.tolist()], np.int64)
            valid = idx >= 0
        else:
            k = min(nt, ns)
            idx = np.full(nt, -1, np.int64)
            idx[:k] = np.arange(k)
            valid = idx >= 0
        sdict, tdict = src.attrs(cls), g.attrs(cls)
        names = _match_names(list(sdict.keys()) + (["P"] if cls == "point" else []), p["attrs"])
        for nm in names:
            if nm == "P" and cls == "point":
                P = g.P.copy()
                P[valid] = src.P[idx[valid]]
                g.P = P
            elif nm in sdict:
                sa = np.asarray(sdict[nm])
                if nm in tdict and np.asarray(tdict[nm]).shape[1:] == sa.shape[1:] and tdict[nm].dtype == sa.dtype:
                    ta = tdict[nm].copy()
                else:
                    ta = np.zeros((nt,) + sa.shape[1:], sa.dtype)
                    if sa.dtype == object:
                        ta[:] = ""
                ta[valid] = sa[idx[valid]]
                tdict[nm] = ta
        return g


# --------------------------------------------------------------------- 12. Orient Along Curve
class APR_SOP_orientalongcurve(APR_Node, bpy.types.Node):
    """Compute smooth parallel-transport N, up, orient quaternion, and curveu along curve points for Copy to Points"""
    bl_idname = "APR_SOP_orientalongcurve"
    bl_label = "Orient Along Curve"
    bl_icon = "CURVE_PATH"
    CATEGORY = "Attribute"
    PARAMS = ("up_vec", "twist", "pitch", "write_orient", "write_curveu")
    up_vec: PR.V("Reference Up", (0.0, 0.0, 1.0), desc="Initial up vector at the start of each curve")
    twist: PR.F("Roll / Twist", 0.0, smin=-720.0, smax=720.0,
                desc="Progressive twist angle in degrees applied along the length of each curve")
    pitch: PR.F("Pitch Offset", 0.0, smin=-180.0, smax=180.0,
                desc="Constant pitch tilt in degrees around the local side axis")
    write_orient: PR.B("Output @orient", True, desc="Write 4-component xyzw quaternion @orient for Copy to Points")
    write_curveu: PR.B("Output @curveu", True, desc="Write normalized [0..1] arc-length position @curveu on each point")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if g.npoints == 0:
            return g
        N = np.zeros((g.npoints, 3), np.float64)
        UP = np.zeros((g.npoints, 3), np.float64)
        CU = np.zeros(g.npoints, np.float32)
        ref_up = np.asarray(p["up_vec"], np.float64)
        if np.linalg.norm(ref_up) < 1e-6:
            ref_up = np.array([0.0, 0.0, 1.0])
        ref_up /= np.linalg.norm(ref_up)
        twist_rad = math.radians(float(p["twist"]))
        pitch_rad = math.radians(float(p["pitch"]))
        chains = ([g.verts[g.starts[i]:g.starts[i + 1]] for i in range(g.nprims)]
                  if g.nprims else [np.arange(g.npoints, dtype=np.int64)])
        for ch in chains:
            k = len(ch)
            if k < 2:
                if k == 1:
                    N[ch[0]] = (1.0, 0.0, 0.0)
                    UP[ch[0]] = ref_up
                continue
            pts = g.P[ch].astype(np.float64)
            seg = np.diff(pts, axis=0)
            lens = np.linalg.norm(seg, axis=1)
            cum = np.concatenate([[0.0], np.cumsum(lens)])
            total = cum[-1] if cum[-1] > 1e-12 else 1.0
            u_arr = cum / total
            # Central difference tangents
            T = np.zeros((k, 3), np.float64)
            T[0] = pts[1] - pts[0]
            T[-1] = pts[-1] - pts[-2]
            if k > 2:
                T[1:-1] = pts[2:] - pts[:-2]
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
            # Parallel transport frame (Bishop frame)
            u0 = ref_up - np.dot(ref_up, T[0]) * T[0]
            if np.linalg.norm(u0) < 1e-6:
                alt = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u0 = np.cross(T[0], alt)
            u0 /= max(np.linalg.norm(u0), 1e-12)
            U = np.zeros((k, 3), np.float64)
            U[0] = u0
            for j in range(1, k):
                axis = np.cross(T[j - 1], T[j])
                al = np.linalg.norm(axis)
                if al > 1e-8:
                    axis /= al
                    ang = math.acos(max(-1.0, min(1.0, float(np.dot(T[j - 1], T[j])))))
                    ca, sa = math.cos(ang), math.sin(ang)
                    v = U[j - 1]
                    v = v * ca + np.cross(axis, v) * sa + axis * np.dot(axis, v) * (1.0 - ca)
                else:
                    v = U[j - 1]
                v = v - np.dot(v, T[j]) * T[j]
                U[j] = v / max(np.linalg.norm(v), 1e-12)
            # Optional roll/twist and pitch
            if abs(twist_rad) > 1e-6:
                ang = twist_rad * u_arr
                side = np.cross(U, T)
                U = U * np.cos(ang)[:, None] + side * np.sin(ang)[:, None]
            if abs(pitch_rad) > 1e-6:
                cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
                Tn = T * cp + U * sp
                Un = U * cp - T * sp
                T, U = Tn, Un
            N[ch] = T
            UP[ch] = U
            CU[ch] = u_arr.astype(np.float32)
        g.point["N"] = N.astype(np.float32)
        g.point["up"] = UP.astype(np.float32)
        if p["write_orient"]:
            g.point["orient"] = _quat_from_basis(N, UP)
        if p["write_curveu"]:
            g.point["curveu"] = CU
        return g


# --------------------------------------------------------------------- 13. Curve
class APR_SOP_curve(APR_Node, bpy.types.Node):
    """Generate procedural curves (Helix/Spiral, Sine Wave, Arc, Star, Lissajous) with @curveu attribute"""
    bl_idname = "APR_SOP_curve"
    bl_label = "Curve"
    bl_icon = "CURVE_BEZCURVE"
    CATEGORY = "Generate"
    INPUTS = ()
    PARAMS = ("shape", "points", "radius", "end_radius", "height", "turns", "amplitude", "frequency", "closed")
    shape: PR.E("Shape", [("HELIX", "Helix / Spiral", "3D spiral ascending along Z with optional taper"),
                          ("WAVE", "Sine Wave", "Oscillating wave curve along X"),
                          ("ARC", "Arc", "Circular arc over a specified angle"),
                          ("STAR", "Star Polygon", "Alternating outer/inner radius star loop"),
                          ("LISSAJOUS", "Lissajous Knot", "3D harmonic knot curve")],
                desc="Parametric curve generator type")
    points: PR.I("Points", 64, min=3, max=4096, desc="Number of sampled points along the curve")
    radius: PR.F("Radius", 1.0, min=0.0, smax=20.0, desc="Primary / starting radius of the curve")
    end_radius: PR.F("End Radius", 1.0, min=0.0, smax=20.0, desc="Ending radius (Helix taper or Star inner radius)")
    height: PR.F("Height / Length", 3.0, smin=-20.0, smax=20.0, desc="Total height (Helix) or length (Wave)")
    turns: PR.F("Turns / Points", 3.0, min=0.1, smax=50.0, desc="Number of spiral turns, star tips, or arc fraction")
    amplitude: PR.F("Amplitude", 0.5, smin=-10.0, smax=10.0, desc="Wave oscillation height")
    frequency: PR.F("Frequency", 2.0, min=0.1, smax=20.0, desc="Number of wave cycles or Lissajous lobe ratio")
    closed: PR.B("Closed Loop", False, desc="Connect the last point back to the first point")

    def parm_visible(self, name):
        sh = self.shape
        if name == "end_radius":
            return sh in ("HELIX", "STAR")
        if name == "height":
            return sh in ("HELIX", "WAVE")
        if name == "turns":
            return sh in ("HELIX", "ARC", "STAR")
        if name in ("amplitude", "frequency"):
            return sh in ("WAVE", "LISSAJOUS")
        return True

    def cook(self, ctx, ins, p):
        n = max(3, int(p["points"]))
        sh = p["shape"]
        closed = bool(p["closed"]) or sh == "STAR"
        u = np.linspace(0.0, 1.0, n, endpoint=not closed)
        r0, r1 = float(p["radius"]), float(p["end_radius"])
        if sh == "HELIX":
            ang = u * math.tau * float(p["turns"])
            r = r0 + (r1 - r0) * u
            P = np.stack([np.cos(ang) * r, np.sin(ang) * r, u * float(p["height"])], 1)
        elif sh == "WAVE":
            x = (u - 0.5) * float(p["height"])
            z = np.sin(u * math.tau * float(p["frequency"])) * float(p["amplitude"])
            P = np.stack([x, np.zeros(n), z], 1)
        elif sh == "ARC":
            ang = u * math.tau * float(p["turns"]) * 0.25
            P = np.stack([np.cos(ang) * r0, np.sin(ang) * r0, np.zeros(n)], 1)
        elif sh == "STAR":
            tips = max(3, int(round(p["turns"])))
            m = tips * 2
            u = np.linspace(0.0, 1.0, m, endpoint=False)
            ang = u * math.tau
            r = np.where(np.arange(m) % 2 == 0, r0, r1 if r1 != r0 else r0 * 0.45)
            P = np.stack([np.cos(ang) * r, np.sin(ang) * r, np.zeros(m)], 1)
            n = m
        else:  # LISSAJOUS
            ang = u * math.tau
            f = float(p["frequency"])
            P = np.stack([np.sin(ang * f) * r0, np.cos(ang * (f + 1.0)) * r0,
                          np.sin(ang * (f + 2.0)) * float(p["amplitude"])], 1)
        idx = list(range(n)) + ([0] if closed else [])
        g = Geo(P.astype(np.float32), [idx], closed=False)
        g.point["curveu"] = np.linspace(0.0, 1.0, n).astype(np.float32)
        return g


# --------------------------------------------------------------------- 14. Platonic Solids
class APR_SOP_platonic(APR_Node, bpy.types.Node):
    """Create classic Platonic solids: Tetrahedron, Cube, Octahedron, Dodecahedron, Icosahedron, or Soccer Ball"""
    bl_idname = "APR_SOP_platonic"
    bl_label = "Platonic Solids"
    bl_icon = "MESH_ICOSPHERE"
    CATEGORY = "Generate"
    INPUTS = ()
    PARAMS = ("solid", "radius", "center")
    solid: PR.E("Solid Type", [
        ("TETRAHEDRON", "Tetrahedron (4)", "Regular 4-sided triangular pyramid"),
        ("CUBE", "Cube (6)", "Regular 6-sided hexahedron"),
        ("OCTAHEDRON", "Octahedron (8)", "Regular 8-sided diamond solid"),
        ("DODECAHEDRON", "Dodecahedron (12)", "Regular 12-sided pentagonal solid"),
        ("ICOSAHEDRON", "Icosahedron (20)", "Regular 20-sided triangular solid"),
        ("SOCCER", "Soccer Ball (32)", "Truncated icosahedron of pentagons and hexagons"),
    ], desc="Which regular polyhedron to generate")
    radius: PR.F("Radius", 1.0, min=0.001, smax=20.0, desc="Bounding sphere radius of the solid")
    center: PR.V("Center", (0.0, 0.0, 0.0), subtype="TRANSLATION", desc="Center position of the generated solid")

    def cook(self, ctx, ins, p):
        kind = p["solid"]
        r = float(p["radius"])
        c = np.asarray(p["center"], np.float32)
        if kind == "TETRAHEDRON":
            s = 1.0 / math.sqrt(3.0)
            P = np.array([[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], np.float32)
            F = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
        elif kind == "CUBE":
            s = 1.0 / math.sqrt(3.0)
            P = np.array([[x, y, z] for z in (-s, s) for y in (-s, s) for x in (-s, s)], np.float32)
            F = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        elif kind == "OCTAHEDRON":
            P = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
            F = [(4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0), (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3)]
        else:
            # Build exact icosahedron first
            phi = (1.0 + math.sqrt(5.0)) * 0.5
            P = np.array([
                [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
                [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
                [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
            ], np.float32)
            P /= np.linalg.norm(P, axis=1, keepdims=True)
            F = [
                (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
                (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
                (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
                (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
            ]
            if kind == "DODECAHEDRON":
                # Dual of icosahedron: face centers become vertices, each ico vertex gives a pentagon
                centers = np.array([P[list(f)].mean(0) for f in F], np.float32)
                centers /= np.linalg.norm(centers, axis=1, keepdims=True)
                d_faces = []
                for vi in range(12):
                    adj = [fi for fi, f in enumerate(F) if vi in f]
                    v = P[vi]
                    # Order adjacent face centers around v
                    ref = centers[adj[0]] - np.dot(centers[adj[0]], v) * v
                    ref /= max(np.linalg.norm(ref), 1e-8)
                    tan = np.cross(v, ref)
                    adj.sort(key=lambda fi: math.atan2(float(np.dot(centers[fi], tan)), float(np.dot(centers[fi], ref))))
                    d_faces.append(adj)
                P, F = centers, d_faces
            elif kind == "SOCCER":
                # Truncate icosahedron: bevel all 12 vertices at 1/3 edge length
                bm = _to_bm(Geo(P, F))
                try:
                    bmesh.ops.bevel(bm, geom=list(bm.verts), offset=1.0 / 3.0, offset_type="PERCENT",
                                    segments=1, profile=0.5, affect="VERTICES", clamp_overlap=True)
                    g = _from_bm(bm)
                    g.P = (g.P / np.maximum(np.linalg.norm(g.P, axis=1, keepdims=True), 1e-8) * r + c).astype(np.float32)
                    return g
                finally:
                    bm.free()
        return Geo((P * r + c).astype(np.float32), F)


# --------------------------------------------------------------------- 15. Scatter and Align
class APR_SOP_scatteralign(APR_Node, bpy.types.Node):
    """Scatter non-overlapping points on a surface with Poisson relaxation, @pscale, @N, and @orient for instancing"""
    bl_idname = "APR_SOP_scatteralign"
    bl_label = "Scatter and Align"
    bl_icon = "PARTICLES"
    CATEGORY = "Generate"
    PARAMS = (
        ("Distribution", ["count", "radius", "radius_var", "seed"]),
        ("Alignment & Relax", ["relax_iters", "random_yaw", "tilt_cone"]),
    )
    count: PR.I("Target Count", 150, min=1, smax=10000, desc="Number of points to scatter across the input surface")
    radius: PR.F("Point Radius (pscale)", 0.15, min=0.001, smax=5.0,
                 desc="Base @pscale and relaxation spacing radius for each scattered point")
    radius_var: PR.F("Scale Variance", 0.25, min=0.0, max=0.95,
                     desc="Random ± fractional variation around Point Radius")
    relax_iters: PR.I("Relax Iterations", 4, min=0, max=32,
                      desc="Lloyd/repulsion passes pushing overlapping points apart so instances don't intersect")
    random_yaw: PR.B("Random Spin (Yaw)", True, desc="Randomly rotate each point around its surface normal")
    tilt_cone: PR.F("Random Tilt (deg)", 5.0, min=0.0, max=90.0,
                    desc="Random tilt angle in degrees away from the surface normal")
    seed: PR.I("Seed", 1, desc="Random seed controlling point placement and orientation")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if g.nprims == 0:
            return Geo()
        tris, _tv, psrc = triangles(g)
        if not len(tris):
            return Geo()
        P0, P1, P2 = g.P[tris[:, 0]], g.P[tris[:, 1]], g.P[tris[:, 2]]
        cross = np.cross(P1 - P0, P2 - P0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        tot = float(areas.sum())
        if tot <= 1e-12:
            return Geo()
        cdf = np.cumsum(areas / tot)
        rng = np.random.default_rng(int(p["seed"]))
        n = int(p["count"])
        ti = np.searchsorted(cdf, rng.random(n)).clip(0, len(tris) - 1)
        r1 = np.sqrt(rng.random(n))[:, None]
        r2 = rng.random(n)[:, None]
        pts = ((1.0 - r1) * P0[ti] + (r1 * (1.0 - r2)) * P1[ti] + (r1 * r2) * P2[ti]).astype(np.float64)
        nrm = cross[ti].astype(np.float64)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        base_r = float(p["radius"])
        var = float(p["radius_var"])
        pscale = (base_r * rng.uniform(1.0 - var, 1.0 + var, size=n)).astype(np.float64)
        # Repulsion relaxation projected onto tangent plane
        iters = int(p["relax_iters"])
        if iters > 0 and n > 1 and n <= 4000:
            from mathutils.kdtree import KDTree
            max_r = float(pscale.max()) * 2.2
            for _ in range(iters):
                kd = KDTree(n)
                for i in range(n):
                    kd.insert(pts[i], i)
                kd.balance()
                push = np.zeros_like(pts)
                for i in range(n):
                    hits = kd.find_range(pts[i], max_r)
                    for co, j, dist in hits:
                        if j == i or dist < 1e-9:
                            continue
                        min_d = pscale[i] + pscale[j]
                        if dist < min_d:
                            d = (pts[i] - pts[j]) / dist
                            # Project along local tangent so points stay on surface
                            d = d - np.dot(d, nrm[i]) * nrm[i]
                            push[i] += d * ((min_d - dist) * 0.45)
                pts += push
        # Build tangent up with optional random yaw and tilt cone
        alt = np.where(np.abs(nrm[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
        u = np.cross(alt, nrm)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        v = np.cross(nrm, u)
        if p["random_yaw"]:
            yaw = rng.uniform(0.0, math.tau, size=n)[:, None]
            u_rot = u * np.cos(yaw) + v * np.sin(yaw)
            v = np.cross(nrm, u_rot)
            u = u_rot
        if p["tilt_cone"] > 1e-4:
            tilt = np.radians(rng.uniform(0.0, float(p["tilt_cone"]), size=n))[:, None]
            phi = rng.uniform(0.0, math.tau, size=n)[:, None]
            tdir = u * np.cos(phi) + v * np.sin(phi)
            nrm = nrm * np.cos(tilt) + tdir * np.sin(tilt)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        out = Geo(pts.astype(np.float32))
        out.point["N"] = nrm.astype(np.float32)
        out.point["up"] = u.astype(np.float32)
        out.point["pscale"] = pscale.astype(np.float32)
        out.point["orient"] = _quat_from_basis(nrm, u)
        return out


# --------------------------------------------------------------------- 16. Group Combine
class APR_SOP_groupcombine(APR_Node, bpy.types.Node):
    """Combine point or primitive groups with Boolean operations (Union, Intersect, Subtract, XOR, Invert)"""
    bl_idname = "APR_SOP_groupcombine"
    bl_label = "Group Combine"
    bl_icon = "MOD_BOOLEAN"
    CATEGORY = "Group"
    PARAMS = ("elem", "out_group", "group_a", "operation", "group_b")
    elem: PR.E("Group Type", [("point", "Points", ""), ("prim", "Primitives", "")],
               desc="Whether to combine point groups or primitive groups")
    out_group: PR.S("Output Group", "combined", desc="Name of the resulting group to create or overwrite")
    group_a: PR.S("First Group", "", desc="First source group name or group selection pattern")
    operation: PR.E("Operation", [
        ("UNION", "Union (A or B)", "Include elements in either Group A or Group B"),
        ("INTERSECT", "Intersect (A and B)", "Include only elements present in both Group A and Group B"),
        ("SUBTRACT", "Subtract (A - B)", "Include elements in Group A that are not in Group B"),
        ("XOR", "Exclusive Or (A xor B)", "Include elements in Group A or Group B, but not both"),
        ("INVERT", "Invert (not A)", "Include all elements NOT in Group A"),
    ], desc="Boolean set operation used to combine the groups")
    group_b: PR.S("Second Group", "", desc="Second source group name or pattern (ignored for Invert)")

    def parm_visible(self, name):
        if name == "group_b":
            return self.operation != "INVERT"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        cls = p["elem"]
        n = g.count(cls)
        if n == 0:
            return g
        a = parse_group(g, p["group_a"], cls) if p["group_a"].strip() else np.zeros(n, bool)
        b = parse_group(g, p["group_b"], cls) if p["group_b"].strip() else np.zeros(n, bool)
        op = p["operation"]
        res = (a | b) if op == "UNION" else ((a & b) if op == "INTERSECT" else (
            (a & ~b) if op == "SUBTRACT" else ((a ^ b) if op == "XOR" else (~a))))
        nm = p["out_group"].strip() or "combined"
        (g.pgroups if cls == "point" else g.rgroups)[nm] = res.astype(bool)
        return g


# --------------------------------------------------------------------- 17. Group Promote
class APR_SOP_grouppromote(APR_Node, bpy.types.Node):
    """Convert a point group to a primitive group (or primitive group to point group)"""
    bl_idname = "APR_SOP_grouppromote"
    bl_label = "Group Promote"
    bl_icon = "ARROW_LEFTRIGHT"
    CATEGORY = "Group"
    PARAMS = ("direction", "src_group", "dst_group", "strict", "delete_original")
    direction: PR.E("Convert", [("POINT_TO_PRIM", "Points -> Primitives", "Promote a point group onto faces"),
                                ("PRIM_TO_POINT", "Primitives -> Points", "Promote a face group onto points")],
                    desc="Direction of group conversion")
    src_group: PR.S("Source Group", "", desc="Name of the existing group to convert")
    dst_group: PR.S("New Name", "", desc="Optional new name (empty keeps the same group name)")
    strict: PR.B("Entirely Contained Only", False,
                 desc="Only include a target element if ALL of its connected source elements are in the group")
    delete_original: PR.B("Delete Original", True, desc="Remove the source group after converting it")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        src = p["src_group"].strip()
        if not src:
            return g
        dst = p["dst_group"].strip() or src
        if p["direction"] == "POINT_TO_PRIM":
            pm = g.pgroups.get(src)
            if pm is None:
                return g
            rm = np.zeros(g.nprims, bool)
            for i in range(g.nprims):
                vs = g.verts[g.starts[i]:g.starts[i + 1]]
                if len(vs):
                    rm[i] = bool(pm[vs].all() if p["strict"] else pm[vs].any())
            g.rgroups[dst] = rm
            if p["delete_original"]:
                g.pgroups.pop(src, None)
        else:
            rm = g.rgroups.get(src)
            if rm is None:
                return g
            if p["strict"]:
                pm = np.ones(g.npoints, bool)
                touched = np.zeros(g.npoints, bool)
                for i in range(g.nprims):
                    vs = g.verts[g.starts[i]:g.starts[i + 1]]
                    touched[vs] = True
                    if not rm[i]:
                        pm[vs] = False
                pm &= touched
            else:
                pm = np.zeros(g.npoints, bool)
                for i in np.where(rm)[0]:
                    pm[g.verts[g.starts[i]:g.starts[i + 1]]] = True
            g.pgroups[dst] = pm
            if p["delete_original"]:
                g.rgroups.pop(src, None)
        return g


# --------------------------------------------------------------------- 18. Exploded View
class APR_SOP_explodedview(APR_Node, bpy.types.Node):
    """Push connected or named geometry pieces outward from their center to inspect fractures and assemblies"""
    bl_idname = "APR_SOP_explodedview"
    bl_label = "Exploded View"
    bl_icon = "MOD_EXPLODE"
    CATEGORY = "Utility"
    PARAMS = ("piece_mode", "piece_attr", "uniform_scale")
    piece_mode: PR.E("Pieces By", [("CONNECTED", "Connected Pieces", "Separate each disconnected mesh island"),
                                   ("ATTRIBUTE", "Piece Attribute", "Separate pieces sharing the same @name or @class")],
                     desc="How pieces are grouped before pushing them outward")
    piece_attr: PR.S("Piece Attribute", "name", desc="Primitive or point attribute identifying pieces in Attribute mode")
    uniform_scale: PR.F("Uniform Scale", 0.5, smin=0.0, smax=5.0,
                        desc="Outward explosion factor (0 = original position, 1 = double distance from center)")

    def parm_visible(self, name):
        if name == "piece_attr":
            return self.piece_mode == "ATTRIBUTE"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        if g.npoints == 0 or abs(p["uniform_scale"]) < 1e-6:
            return g
        scale = float(p["uniform_scale"])
        lo, hi = g.bbox()
        center = (lo + hi) * 0.5
        if p["piece_mode"] == "ATTRIBUTE":
            nm = p["piece_attr"].strip() or "name"
            if nm in g.point:
                keys = np.asarray(g.point[nm])
                _, pid = np.unique(keys.astype(str), return_inverse=True)
            elif nm in g.prim and g.nprims:
                # Split shared vertices if needed? Move each point by average of its prim's piece center
                keys = np.asarray(g.prim[nm])
                _, rid = np.unique(keys.astype(str), return_inverse=True)
                pid = np.zeros(g.npoints, np.int64)
                vp = g.vert_prim()
                pid[g.verts] = rid[vp]
            else:
                pid, _ = connectivity(g)
        else:
            pid, _ = connectivity(g)
        P = g.P.astype(np.float64).copy()
        n_pieces = int(pid.max()) + 1 if len(pid) else 0
        for k in range(n_pieces):
            m = pid == k
            if not m.any():
                continue
            pc = P[m].mean(0)
            P[m] += (pc - center) * scale
        g.P = P.astype(np.float32)
        return g


CLASSES = (
    APR_SOP_polybevel, APR_SOP_polyreduce, APR_SOP_polyfill, APR_SOP_polybridge, APR_SOP_divide,
    APR_SOP_convertline, APR_SOP_convexhull, APR_SOP_twist, APR_SOP_lattice,
    APR_SOP_attribnoise, APR_SOP_attribcopy, APR_SOP_orientalongcurve,
    APR_SOP_curve, APR_SOP_platonic, APR_SOP_scatteralign,
    APR_SOP_groupcombine, APR_SOP_grouppromote, APR_SOP_explodedview,
)
