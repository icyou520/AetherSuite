"""Generator nodes: Box, Grid, Sphere, Tube, Torus, Circle, Line, Font."""

import bpy
import numpy as np

from .. import params as PR
from ..geo import Geo
from ..trees import APR_Node

ORIENT = [("XY", "XY Plane", "Blender ground plane (Z up)"), ("ZX", "ZX Plane", "XZ ground plane (Y up)"),
          ("YZ", "YZ Plane", "")]
AXES = [("Z", "Z Axis", "Blender up axis"), ("Y", "Y Axis", "Y-up axis"), ("X", "X Axis", "")]


def _orient_plane(P, plane):
    """Canonical (u, v, n) = (x, y, z) to the chosen plane; ZX means normal +Y."""
    u, v, n = P[:, 0], P[:, 1], P[:, 2]
    if plane == "ZX":
        return np.stack([v, n, u], 1)
    if plane == "YZ":
        return np.stack([n, u, v], 1)
    return np.stack([u, v, n], 1)


def _orient_axis(P, axis):
    """Canonical axis +Z to the chosen axis."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    if axis == "Y":
        return np.stack([y, z, x], 1)
    if axis == "X":
        return np.stack([z, x, y], 1)
    return P


def grid_quads(nu, nv, offset=0, wrap_u=False):
    cols = nu if wrap_u else nu - 1
    i, j = np.meshgrid(np.arange(cols), np.arange(nv - 1), indexing="xy")
    i, j = i.reshape(-1), j.reshape(-1)
    i1 = (i + 1) % nu if wrap_u else i + 1
    a = j * nu + i
    b = j * nu + i1
    c = (j + 1) * nu + i1
    d = (j + 1) * nu + i
    return np.stack([a, b, c, d], 1) + offset


def _fuse_exact(P, prims, tol=1e-6):
    q = np.round(P / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return P[first], inv.reshape(-1)[prims]


class _Gen(APR_Node):
    INPUTS = ()
    CATEGORY = "Generate"


class APR_GEO_box(_Gen, bpy.types.Node):
    """Box primitive"""
    bl_idname = "APR_GEO_box"
    bl_label = "Box"
    bl_icon = "MESH_CUBE"
    PARAMS = (
        ("Dimensions", ["size", "uniform_scale", "center", "rotate"]),
        ("Divisions", ["use_divisions", "divisions"]),
    )
    size: PR.V("Size", (1.0, 1.0, 1.0), desc="Box dimensions along X, Y, Z axes")
    center: PR.V("Center", subtype="TRANSLATION", desc="Center position of the box")
    rotate: PR.V("Rotate", desc="Euler rotation angles in degrees (X, Y, Z)")
    uniform_scale: PR.F("Uniform Scale", 1.0, desc="Uniform scale factor applied to the box")
    use_divisions: PR.B("Use Divisions", desc="Subdivide each face of the box along X, Y, Z")
    divisions: PR.IV("Axis Divisions", (3, 3, 3), min=1, desc="Number of quad subdivisions along X, Y, Z")

    def parm_visible(self, name):
        return name != "divisions" or self.use_divisions

    def cook(self, ctx, ins, p):
        dx, dy, dz = (p["divisions"] if p["use_divisions"] else (1, 1, 1))
        faces = []
        pts = []
        off = 0
        # (origin, u axis, v axis, nu, nv): ccw seen from outside
        specs = [((-1, -1, 1), (1, 0, 0), (0, 1, 0), dx, dy), ((1, -1, -1), (-1, 0, 0), (0, 1, 0), dx, dy),
                 ((1, -1, 1), (0, 0, -1), (0, 1, 0), dz, dy), ((-1, -1, -1), (0, 0, 1), (0, 1, 0), dz, dy),
                 ((-1, 1, 1), (1, 0, 0), (0, 0, -1), dx, dz), ((-1, -1, -1), (1, 0, 0), (0, 0, 1), dx, dz)]
        for o, u, v, nu, nv in specs:
            o, u, v = np.array(o, float), np.array(u, float) * 2, np.array(v, float) * 2
            uu, vv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="xy")
            P = o + uu.reshape(-1, 1) * u + vv.reshape(-1, 1) * v
            pts.append(P)
            faces.append(grid_quads(nu + 1, nv + 1, off))
            off += len(P)
        P = np.concatenate(pts) * 0.5
        prims = np.concatenate(faces)
        P, prims = _fuse_exact(P, prims)
        prims = prims.reshape(-1, 4)
        g = Geo(P * np.asarray(p["size"]), prims)
        from ..geo import trs
        g = g.transform(trs(p["center"], p["rotate"], (p["uniform_scale"],) * 3))
        g.prim["smooth"] = np.zeros(g.nprims, np.int32)
        return g


class APR_GEO_grid(_Gen, bpy.types.Node):
    """Grid of quads"""
    bl_idname = "APR_GEO_grid"
    bl_label = "Grid"
    bl_icon = "MESH_GRID"
    PARAMS = (
        ("Dimensions", ["size", "rows", "columns"]),
        ("Placement", ["orient", "center"]),
    )
    orient: PR.E("Orientation", ORIENT, desc="Plane on which the grid is constructed (XY, ZX, or YZ)")
    size: PR.V("Size", (10.0, 10.0), subtype="XYZ", size=2, desc="Total width and length of the grid")
    center: PR.V("Center", subtype="TRANSLATION", desc="Center position of the grid")
    rows: PR.I("Rows", 10, min=2, smax=200, desc="Number of point rows along the V axis")
    columns: PR.I("Columns", 10, min=2, smax=200, desc="Number of point columns along the U axis")

    def cook(self, ctx, ins, p):
        nu, nv = p["columns"], p["rows"]
        sx, sy = p["size"]
        uu, vv = np.meshgrid(np.linspace(-0.5, 0.5, nu), np.linspace(-0.5, 0.5, nv), indexing="xy")
        P = np.stack([uu.reshape(-1) * sx, vv.reshape(-1) * sy, np.zeros(nu * nv)], 1)
        prims = grid_quads(nu, nv)
        g = Geo(_orient_plane(P, p["orient"]) + np.asarray(p["center"]), prims)
        uv = np.stack([uu.reshape(-1) + 0.5, vv.reshape(-1) + 0.5, np.zeros(nu * nv)], 1).astype(np.float32)
        g.vertex["uv"] = uv[g.verts]
        g.prim["smooth"] = np.zeros(g.nprims, np.int32)
        return g


def uv_sphere(rows, cols):
    rows = max(3, rows)
    cols = max(3, cols)
    th = np.linspace(0, np.pi, rows)[1:-1]
    ph = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    ring = np.stack([np.sin(T) * np.cos(Ph), np.sin(T) * np.sin(Ph), np.cos(T)], -1).reshape(-1, 3)
    P = np.concatenate([[[0, 0, 1]], ring, [[0, 0, -1]]])
    nr = rows - 2
    prims = []
    top, bot = 0, len(P) - 1
    for c in range(cols):
        prims.append([top, 1 + c, 1 + (c + 1) % cols])
    q = grid_quads(cols, nr, 1, wrap_u=True)[:, [0, 3, 2, 1]]
    prims.extend(q.tolist())
    base = 1 + (nr - 1) * cols
    for c in range(cols):
        prims.append([bot, base + (c + 1) % cols, base + c])
    return P, prims


def icosphere(freq):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(max(0, freq)):
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        mids = V[ue].mean(1)
        mids /= np.linalg.norm(mids, axis=1, keepdims=True)
        base = len(V)
        V = np.concatenate([V, mids])
        nf = len(F)
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        ab, bc, ca = inv[:nf] + base, inv[nf:2 * nf] + base, inv[2 * nf:] + base
        F = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1),
                            np.stack([ab, bc, ca], 1)])
    return V, F


class APR_GEO_sphere(_Gen, bpy.types.Node):
    """Sphere primitive (polygon UV sphere or icosahedron)"""
    bl_idname = "APR_GEO_sphere"
    bl_label = "Sphere"
    bl_icon = "MESH_UVSPHERE"
    PARAMS = (
        ("Sphere", ["type", "radius", "uniform_scale", "rows", "columns", "frequency"]),
        ("Placement", ["center"]),
    )
    type: PR.E("Primitive Type", [("POLYGON", "Polygon", "UV sphere"), ("ICO", "Polygon Mesh (Ico)", "Icosphere")], desc="Sphere topology: latitude/longitude UV sphere or geodesic icosphere")
    radius: PR.V("Radius", (1.0, 1.0, 1.0), desc="Sphere radii along X, Y, Z (allows ellipsoids)")
    center: PR.V("Center", subtype="TRANSLATION", desc="Center position of the sphere")
    uniform_scale: PR.F("Uniform Scale", 1.0, desc="Uniform scale multiplier for the sphere")
    rows: PR.I("Rows", 13, min=3, smax=200, desc="Number of latitude rings on a UV sphere")
    columns: PR.I("Columns", 24, min=3, smax=400, desc="Number of longitude segments around a UV sphere")
    frequency: PR.I("Frequency", 2, min=0, max=7, desc="Recursive subdivision level of the icosphere (higher = smoother)")

    def parm_visible(self, name):
        if name in ("rows", "columns"):
            return self.type == "POLYGON"
        if name == "frequency":
            return self.type == "ICO"
        return True

    def cook(self, ctx, ins, p):
        if p["type"] == "ICO":
            P, prims = icosphere(p["frequency"])
        else:
            P, prims = uv_sphere(p["rows"], p["columns"])
        P = P * np.asarray(p["radius"]) * p["uniform_scale"] + np.asarray(p["center"])
        return Geo(P, prims)


class APR_GEO_tube(_Gen, bpy.types.Node):
    """Tube / cylinder / cone"""
    bl_idname = "APR_GEO_tube"
    bl_label = "Tube"
    bl_icon = "MESH_CYLINDER"
    PARAMS = (
        ("Dimensions", ["radius_top", "radius_bottom", "height", "end_caps"]),
        ("Divisions & Placement", ["rows", "columns", "orient", "center"]),
    )
    orient: PR.E("Orientation", AXES, desc="Primary length axis of the tube (X, Y, or Z)")
    center: PR.V("Center", subtype="TRANSLATION", desc="Center position of the tube")
    radius_top: PR.F("Radius Top", 1.0, min=0.0, desc="Radius at the positive end of the tube (0 makes a cone)")
    radius_bottom: PR.F("Radius Bottom", 1.0, min=0.0, desc="Radius at the negative end of the tube")
    height: PR.F("Height", 1.0, desc="Total height of the tube along its orientation axis")
    rows: PR.I("Rows", 2, min=2, smax=100, desc="Number of rings along the tube height")
    columns: PR.I("Columns", 24, min=3, smax=400, desc="Number of radial segments around the circumference")
    end_caps: PR.B("End Caps", True, desc="Close the top and bottom openings with flat cap polygons")

    def cook(self, ctx, ins, p):
        nr, nc = p["rows"], p["columns"]
        ph = np.linspace(0, 2 * np.pi, nc, endpoint=False)
        t = np.linspace(0, 1, nr)
        T, Ph = np.meshgrid(t, ph, indexing="ij")
        R = p["radius_bottom"] + (p["radius_top"] - p["radius_bottom"]) * T
        P = np.stack([R * np.cos(Ph), -R * np.sin(Ph), (T - 0.5) * p["height"]], -1).reshape(-1, 3)
        prims = grid_quads(nc, nr, wrap_u=True)[:, [0, 3, 2, 1]].tolist()
        if p["end_caps"]:
            prims.append(list(range(nc)))
            prims.append(list(range((nr - 1) * nc, nr * nc))[::-1])
        P = _orient_axis(P, p["orient"]) + np.asarray(p["center"])
        g = Geo(P, prims)
        sm = np.ones(g.nprims, np.int32)
        if p["end_caps"]:
            sm[-2:] = 0
        g.prim["smooth"] = sm
        return g


class APR_GEO_torus(_Gen, bpy.types.Node):
    """Torus"""
    bl_idname = "APR_GEO_torus"
    bl_label = "Torus"
    bl_icon = "MESH_TORUS"
    PARAMS = (
        ("Dimensions", ["radius", "rows", "columns"]),
        ("Placement", ["orient", "center"]),
    )
    orient: PR.E("Orientation", AXES, desc="Symmetry axis perpendicular to the torus ring")
    center: PR.V("Center", subtype="TRANSLATION", desc="Center position of the torus")
    radius: PR.V("Radius", (1.0, 0.5), size=2, desc="Major ring radius (X) and minor tube cross-section radius (Y)")
    rows: PR.I("Rows", 12, min=3, smax=200, desc="Number of segments around the minor tube cross-section")
    columns: PR.I("Columns", 24, min=3, smax=400, desc="Number of segments around the major ring")

    def cook(self, ctx, ins, p):
        R, r = p["radius"]
        u = np.linspace(0, 2 * np.pi, p["columns"], endpoint=False)
        v = np.linspace(0, 2 * np.pi, p["rows"], endpoint=False)
        V, U = np.meshgrid(v, u, indexing="ij")
        P = np.stack([(R + r * np.cos(V)) * np.cos(U), (R + r * np.cos(V)) * np.sin(U), r * np.sin(V)], -1).reshape(-1, 3)
        nc, nr = p["columns"], p["rows"]
        i, j = np.meshgrid(np.arange(nc), np.arange(nr), indexing="xy")
        i, j = i.reshape(-1), j.reshape(-1)
        a = j * nc + i
        b = j * nc + (i + 1) % nc
        c = ((j + 1) % nr) * nc + (i + 1) % nc
        d = ((j + 1) % nr) * nc + i
        prims = np.stack([a, b, c, d], 1)
        return Geo(_orient_axis(P, p["orient"]) + np.asarray(p["center"]), prims)


class APR_GEO_circle(_Gen, bpy.types.Node):
    """Circle or arc (polygon or open polyline)"""
    bl_idname = "APR_GEO_circle"
    bl_label = "Circle"
    bl_icon = "MESH_CIRCLE"
    PARAMS = (
        ("Circle", ["radius", "divisions", "arc", "arc_angles"]),
        ("Placement", ["orient", "center"]),
    )
    orient: PR.E("Orientation", ORIENT, desc="Plane on which the circle or arc lies")
    radius: PR.V("Radius", (1.0, 1.0), size=2, desc="Radii along the two plane axes (unequal values make an ellipse)")
    center: PR.V("Center", subtype="TRANSLATION", desc="Center position of the circle")
    divisions: PR.I("Divisions", 24, min=3, smax=512, desc="Number of edge segments around the circle or arc")
    arc: PR.E("Arc Type", [("CLOSED", "Closed", ""), ("OPEN", "Open Arc", ""), ("SLICED", "Sliced Arc", "")], desc="Full closed polygon, open polyline arc, or pie-slice polygon")
    arc_angles: PR.V("Arc Angles", (0.0, 360.0), size=2, desc="Start and end sweep angles in degrees for Open or Sliced arcs")

    def cook(self, ctx, ins, p):
        n = p["divisions"]
        a0, a1 = np.radians(p["arc_angles"])
        if p["arc"] == "CLOSED":
            t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        else:
            t = np.linspace(a0, a1, n + 1)
        P = np.stack([np.cos(t) * p["radius"][0], np.sin(t) * p["radius"][1], np.zeros(len(t))], 1)
        if p["arc"] == "SLICED":
            P = np.concatenate([P, [[0, 0, 0]]])
        idx = list(range(len(P)))
        closed = p["arc"] != "OPEN"
        return Geo(_orient_plane(P, p["orient"]) + np.asarray(p["center"]), [idx], closed=closed)


class APR_GEO_line(_Gen, bpy.types.Node):
    """Polyline from an origin along a direction"""
    bl_idname = "APR_GEO_line"
    bl_label = "Line"
    bl_icon = "IPO_LINEAR"
    PARAMS = ("origin", "direction", "length", "points")
    origin: PR.V("Origin", subtype="TRANSLATION", desc="Starting point of the line")
    direction: PR.V("Direction", (0.0, 0.0, 1.0), desc="Direction vector along which the line extends (automatically normalized)")
    length: PR.F("Length", 1.0, desc="Total length of the line segment")
    points: PR.I("Points", 2, min=2, smax=1000, desc="Number of evenly spaced points along the line")

    def cook(self, ctx, ins, p):
        d = np.asarray(p["direction"], float)
        d = d / max(np.linalg.norm(d), 1e-12)
        t = np.linspace(0, p["length"], p["points"])
        P = np.asarray(p["origin"]) + t[:, None] * d
        return Geo(P, [list(range(len(P)))], closed=False)


class APR_GEO_font(_Gen, bpy.types.Node):
    """Text as polygons (Blender text engine)"""
    bl_idname = "APR_GEO_font"
    bl_label = "Font"
    bl_icon = "FONT_DATA"
    PARAMS = ("text", "font_size", "extrude", "align", "resolution", "center")
    text: PR.S("Text", "Aether", desc="String to convert into 3D polygon typography")
    font_size: PR.F("Font Size", 1.0, min=0.001, desc="Character height scale")
    extrude: PR.F("Extrude", 0.0, min=0.0, desc="3D extrusion depth of the text characters (0 = flat)")
    align: PR.E("Align", [("CENTER", "Center", ""), ("LEFT", "Left", ""), ("RIGHT", "Right", "")], desc="Horizontal text alignment relative to the center")
    resolution: PR.I("Resolution", 4, min=1, max=32, desc="Curve tessellation smoothness along rounded glyph outlines")
    center: PR.V("Center", subtype="TRANSLATION", desc="World offset applied to the generated text geometry")

    def cook(self, ctx, ins, p):
        from .. import carrier
        g = carrier.text_geo(p["text"], p["font_size"], p["extrude"], None, p["align"], p["resolution"])
        if g.npoints:
            g.P = g.P + np.asarray(p["center"], np.float32)
        return g


CLASSES = (APR_GEO_box, APR_GEO_grid, APR_GEO_sphere, APR_GEO_tube, APR_GEO_torus, APR_GEO_circle, APR_GEO_line,
           APR_GEO_font)
