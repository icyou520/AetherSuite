"""Core nodes: Null, Merge, Switch, Output, Transform, Copy to Points, Scatter, Object Import."""

import bpy
import numpy as np

from .. import cook as C
from .. import params as PR
from ..geo import Geo, PackedGroup, frames_from_N_up, parse_group, prim_mask_to_points, quat_to_matrix, triangles, trs
from ..trees import APR_Node

GROUP_TYPES = [("POINT", "Points", ""), ("PRIM", "Primitives", "")]


def group_points(g, pattern, gtype):
    if gtype == "PRIM":
        return prim_mask_to_points(g, parse_group(g, pattern, "prim"))
    return parse_group(g, pattern, "point")


class APR_GEO_null(APR_Node, bpy.types.Node):
    """Pass-through marker (good place for the display flag or an object merge target)"""
    bl_idname = "APR_GEO_null"
    bl_label = "Null"
    bl_icon = "DOT"
    CATEGORY = "Utility"


class APR_GEO_dot(APR_Node, bpy.types.Node):
    """Compact wire-routing dot for clean vertical network wiring"""
    bl_idname = "APR_GEO_dot"
    bl_label = "Dot"
    bl_icon = "RADIOBUT_ON"
    CATEGORY = "Utility"
    bl_width_default = 56
    bl_width_min = 40

    def draw_label(self):
        return ""

    def draw_node(self, context, layout):
        pass


class APR_GEO_merge(APR_Node, bpy.types.Node):
    """Merge any number of inputs into one geometry"""
    bl_idname = "APR_GEO_merge"
    bl_label = "Merge"
    bl_icon = "AUTOMERGE_ON"
    CATEGORY = "Utility"
    MULTI = True
    INPUTS = ("Inputs",)

    def cook(self, ctx, ins, p):
        return Geo.merge(list(reversed(ins.all(0))))


class APR_GEO_switch(APR_Node, bpy.types.Node):
    """Pick one of many inputs by index"""
    bl_idname = "APR_GEO_switch"
    bl_label = "Switch"
    bl_icon = "ARROW_LEFTRIGHT"
    CATEGORY = "Utility"
    MULTI = True
    INPUTS = ("Inputs",)
    PARAMS = ("input",)
    input: PR.I("Select Input", 0, min=0, desc="Zero-based index of the wired input to pass through")

    def cook(self, ctx, ins, p):
        lst = list(reversed(ins.all(0)))
        if not lst:
            return Geo()
        return lst[min(p["input"], len(lst) - 1)]


class APR_GEO_output(APR_Node, bpy.types.Node):
    """Explicit network output (used by subnets and For-Each blocks)"""
    bl_idname = "APR_GEO_output"
    bl_label = "Output"
    bl_icon = "EXPORT"
    CATEGORY = "Utility"
    PARAMS = ("output_index",)
    output_index: PR.I("Output Index", 0, min=0, max=3, desc="Output slot index exported by this Subnetwork or For-Each block")


class APR_GEO_transform(APR_Node, bpy.types.Node):
    """Translate, rotate, scale geometry (optionally a group)"""
    bl_idname = "APR_GEO_transform"
    bl_label = "Transform"
    bl_icon = "ORIENTATION_GLOBAL"
    CATEGORY = "Modify"
    PARAMS = (
        ("Transform", ["translate", "rotate", "scale", "uniform_scale"]),
        ("Pivot & Order", ["pivot", "shear", "order"]),
        ("Selection", ["group", "group_type"]),
    )
    group: PR.S("Group", desc="Group, numbers (0-10) or @expression; empty = all")
    group_type: PR.E("Group Type", GROUP_TYPES, desc="Interpret Group pattern as point or primitive selection")
    order: PR.E("Rotate Order", ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"], desc="Euler axis rotation composition order")
    translate: PR.V("Translate", subtype="TRANSLATION", desc="Translation offset in X, Y, Z")
    rotate: PR.V("Rotate", desc="Rotation angles in degrees around X, Y, Z")
    scale: PR.V("Scale", (1.0, 1.0, 1.0), desc="Scale factor along each axis (X, Y, Z)")
    shear: PR.V("Shear", desc="Skew/shear factors along XY, XZ, YZ planes")
    uniform_scale: PR.F("Uniform Scale", 1.0, desc="Uniform scale multiplier across all three axes")
    pivot: PR.V("Pivot Translate", subtype="TRANSLATION", desc="Pivot point around which rotation and scaling occur")

    def cook(self, ctx, ins, p):
        g = ins.first()
        M = trs(p["translate"], p["rotate"], np.asarray(p["scale"]) * p["uniform_scale"], p["pivot"], p["order"])
        sx, sy, sz = p["shear"]
        if sx or sy or sz:
            S = np.eye(4)
            S[0, 1], S[0, 2], S[1, 2] = sx, sy, sz
            M = M @ S
        mask = None
        if p["group"].strip():
            mask = group_points(g, p["group"], p["group_type"])
        return g.transform(M, mask)


class APR_GEO_copytopoints(APR_Node, bpy.types.Node):
    """Copy input 1 onto every point of input 2 (uses N, up, orient, pscale, scale and copies point attributes)"""
    bl_idname = "APR_GEO_copytopoints"
    bl_label = "Copy to Points"
    bl_icon = "PARTICLE_POINT"
    CATEGORY = "Modify"
    INPUTS = ("Geometry to Copy", "Target Points")
    PARAMS = (
        ("Instancing", ["pack", "use_point_attrs"]),
        ("Selection", ["source_group", "target_group"]),
        ("Attributes", ["transfer_attrs", "copy_number"]),
    )
    source_group: PR.S("Source Group", desc="Optional primitive group from input 1 to copy (empty = all)")
    target_group: PR.S("Target Points", desc="Optional point group from input 2 to instance onto (empty = all)")
    pack: PR.B("Pack and Instance", False, desc="Keep copies as lightweight packed instances instead of duplicating mesh geometry")
    use_point_attrs: PR.B("Transform Using Target Point Orientations", True, desc="Orient and scale copies using target point attributes (orient, N, up, pscale, scale)")
    transfer_attrs: PR.S("Copy Attributes", "*", desc="Target point attributes copied onto the copies (* = all)")
    copy_number: PR.B("Copy Number Attribute", True, desc="Add a 'copynum' primitive attribute")

    def cook(self, ctx, ins, p):
        src, tgt = ins[0], ins[1]
        if src is None or tgt is None:
            return src if src is not None else Geo()
        if p["source_group"].strip():
            src = src.keep_prims(parse_group(src, p["source_group"], "prim"))
        if p["target_group"].strip():
            tgt = tgt.keep_points(parse_group(tgt, p["target_group"], "point"))
        m, n = tgt.npoints, src.npoints
        if m == 0:
            return Geo()
        R = np.tile(np.eye(3), (m, 1, 1))
        if p["use_point_attrs"]:
            if "orient" in tgt.point:
                R = quat_to_matrix(tgt.point["orient"])
            elif "N" in tgt.point:
                R = frames_from_N_up(tgt.point["N"], tgt.point.get("up"))
            sc = np.ones((m, 3))
            if "scale" in tgt.point:
                sc = sc * np.asarray(tgt.point["scale"]).reshape(m, -1)
            if "pscale" in tgt.point:
                sc = sc * np.asarray(tgt.point["pscale"]).reshape(m, 1)
            R = R * sc[:, None, :]
        pat = p["transfer_attrs"].strip()
        skip = {"N", "up", "orient", "pscale", "scale", "v", "P"}
        xnames = ([k for k in tgt.point if k not in skip] if pat == "*"
                  else [k for k in pat.split() if k in tgt.point]) if pat else []
        if p["pack"]:
            mats = np.broadcast_to(np.eye(4, dtype=np.float32), (m, 4, 4)).copy()
            mats[:, :3, :3] = R.astype(np.float32)
            mats[:, :3, 3] = tgt.P.astype(np.float32)
            attrs = {k: tgt.point[k].copy() for k in xnames}
            if p["copy_number"]:
                attrs["copynum"] = np.arange(m, dtype=np.int32)
            out = Geo()
            out.packed.append(PackedGroup(src, mats, attrs))
            return out
        out = Geo()
        out.P = (np.einsum("mij,nj->mni", R, src.P) + tgt.P[:, None, :]).reshape(-1, 3).astype(np.float32)
        out.verts = (src.verts[None, :] + (np.arange(m) * n)[:, None]).reshape(-1)
        sizes = np.tile(src.sizes(), m)
        out.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        out.closed = np.tile(src.closed, m)
        for k, v in src.point.items():
            if k == "N":
                Rn = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
                N = np.einsum("mij,nj->mni", Rn, v).reshape(-1, 3)
                out.point["N"] = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            else:
                out.point[k] = np.tile(v, (m,) + (1,) * (v.ndim - 1))
        for k, v in src.vertex.items():
            out.vertex[k] = np.tile(v, (m,) + (1,) * (v.ndim - 1))
        for k, v in src.prim.items():
            out.prim[k] = np.tile(v, (m,) + (1,) * (v.ndim - 1))
        out.detail = dict(src.detail)
        for k, v in src.pgroups.items():
            out.pgroups[k] = np.tile(v, m)
        for k, v in src.rgroups.items():
            out.rgroups[k] = np.tile(v, m)
        for k in xnames:
            out.point[k] = np.repeat(tgt.point[k], n, axis=0)
        if p["copy_number"]:
            out.prim["copynum"] = np.repeat(np.arange(m, dtype=np.int32), src.nprims)
        return out


class APR_GEO_pack(APR_Node, bpy.types.Node):
    """Pack geometry into lightweight packed primitive(s) (whole or split by 'name' attribute)"""
    bl_idname = "APR_GEO_pack"
    bl_label = "Pack"
    bl_icon = "PACKAGE"
    CATEGORY = "Utility"
    PARAMS = ("by_name", "name_attr", "pivot")
    by_name: PR.B("Name Attribute", False, desc="Create one packed fragment per unique name value")
    name_attr: PR.S("Attribute", "name", desc="Primitive attribute used to split geometry into separate packed pieces")
    pivot: PR.E("Pivot Location", [("CENTROID", "Centroid", ""), ("ORIGIN", "Origin", "")], desc="Where to place each packed primitive's local transform origin")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        pieces = []
        if p["by_name"] and p["name_attr"] in g.prim:
            vals = g.prim[p["name_attr"]]
            for nm in dict.fromkeys(vals.tolist()):
                sub = g.keep_prims(vals == nm)
                if sub.npoints:
                    pieces.append((str(nm), sub))
        else:
            pieces.append(("", g))
        out = Geo()
        for nm, sub in pieces:
            c = sub.P.mean(0) if p["pivot"] == "CENTROID" else np.zeros(3, np.float32)
            local = sub.copy()
            local.P = (sub.P - c).astype(np.float32)
            M = np.eye(4, dtype=np.float32)
            M[:3, 3] = c
            attrs = {"name": np.array([nm], object)} if nm else {}
            out.packed.append(PackedGroup(local, M[None], attrs))
        return out


class APR_GEO_unpack(APR_Node, bpy.types.Node):
    """Unpack packed geometry instances back into full polygon/point geometry"""
    bl_idname = "APR_GEO_unpack"
    bl_label = "Unpack"
    bl_icon = "UGLYPACKAGE"
    CATEGORY = "Utility"

    def cook(self, ctx, ins, p):
        return ins.first().unpack()


class APR_GEO_scatter(APR_Node, bpy.types.Node):
    """Scatter points on surfaces (area weighted), interpolating point attributes"""
    bl_idname = "APR_GEO_scatter"
    bl_label = "Scatter"
    bl_icon = "STICKY_UVS_DISABLE"
    CATEGORY = "Generate"
    PARAMS = (
        ("Distribution", ["mode", "count", "density", "seed"]),
        ("Relaxation", ["relax", "relax_iterations"]),
        ("Selection & Mask", ["group", "density_attrib"]),
    )
    group: PR.S("Group", desc="Primitive group to scatter on")
    mode: PR.E("Mode", [("COUNT", "Force Total Count", ""), ("DENSITY", "Density", "Points per unit area")], desc="Specify an exact total point count or points per unit surface area")
    count: PR.I("Total Count", 1000, min=0, smax=100000, desc="Exact number of points to scatter across the surface")
    density: PR.F("Density", 10.0, min=0.0, desc="Average number of scattered points per square meter")
    density_attrib: PR.S("Density Attribute", desc="Point float attribute that scales density (e.g. a field mask)")
    seed: PR.I("Global Seed", 0, desc="Random seed controlling point placement")
    relax: PR.B("Relax Iterations", False, desc="Push nearby points apart for a more even, blue-noise distribution")
    relax_iterations: PR.I("Iterations", 6, min=1, max=50, desc="Number of relaxation passes to space points apart")

    def parm_visible(self, name):
        if name == "count":
            return self.mode == "COUNT"
        if name == "density":
            return self.mode == "DENSITY"
        if name == "relax_iterations":
            return self.relax
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        pm = parse_group(g, p["group"], "prim") if p["group"].strip() else None
        tp, tv, tprim = triangles(g, pm)
        if not len(tp):
            return Geo()
        A, B, Cc = g.P[tp[:, 0]].astype(np.float64), g.P[tp[:, 1]].astype(np.float64), g.P[tp[:, 2]].astype(np.float64)
        area = 0.5 * np.linalg.norm(np.cross(B - A, Cc - A), axis=1)
        w = area.copy()
        da = p["density_attrib"].strip()
        if da and da in g.point:
            d = np.asarray(g.point[da], np.float64).reshape(g.npoints, -1)[:, 0]
            w = w * np.clip(d[tp].mean(1), 0, None)
        total = w.sum()
        if total <= 0:
            return Geo()
        n = p["count"] if p["mode"] == "COUNT" else int(round(p["density"] * total))
        if n <= 0:
            return Geo()
        rng = np.random.default_rng(p["seed"] + 7919)
        tri = rng.choice(len(w), n, p=w / total)
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        b0, b1, b2 = 1 - s, s * (1 - r2), s * r2
        P = A[tri] * b0[:, None] + B[tri] * b1[:, None] + Cc[tri] * b2[:, None]
        Np = g.prim_normals()[tprim[tri]]
        if p["relax"]:
            P = _relax(P, Np, p["relax_iterations"], total / max(n, 1))
        out = Geo(P)
        out.point["N"] = Np.astype(np.float32)
        out.point["sourceprim"] = tprim[tri].astype(np.int32)
        for k, v in g.point.items():
            if k == "N" or v.dtype == object or not np.issubdtype(v.dtype, np.number):
                continue
            vt = v[tp[tri]].astype(np.float64)
            bw = np.stack([b0, b1, b2], 1).reshape((n, 3) + (1,) * (vt.ndim - 2))
            out.point[k] = (vt * bw).sum(1).astype(v.dtype if v.dtype.kind == "f" else np.float32)
        for k, v in g.vertex.items():
            if v.dtype.kind != "f":
                continue
            vt = v[tv[tri]].astype(np.float64)
            bw = np.stack([b0, b1, b2], 1).reshape((n, 3) + (1,) * (vt.ndim - 2))
            out.point[k] = (vt * bw).sum(1).astype(np.float32)
        return out


def _relax(P, N, iters, area_per_point):
    r = np.sqrt(area_per_point) * 1.1
    P = P.copy()
    for _ in range(iters):
        cell = np.floor(P / r).astype(np.int64)
        key = cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663 ^ cell[:, 2] * 83492791
        order = np.argsort(key)
        disp = np.zeros_like(P)
        ks = key[order]
        # neighbours: points sharing a cell, plus the next few in sorted order (cheap approximation)
        for off in (1, 2, 3, 4):
            a, b = order[:-off], order[off:]
            same = ks[:-off] == ks[off:]
            d = P[a] - P[b]
            dist = np.linalg.norm(d, axis=1)
            push = np.where(same & (dist < r), (r - dist) / np.maximum(dist, 1e-9), 0.0)[:, None] * d * 0.25
            np.add.at(disp, a, push)
            np.add.at(disp, b, -push)
        disp -= N * np.einsum("ij,ij->i", disp, N)[:, None]
        P += disp
    return P


def _animated(ob):
    if ob.animation_data or (ob.data is not None and getattr(ob.data, "animation_data", None)):
        return True
    if ob.parent is not None:
        return _animated(ob.parent)
    return any(m.type in ("NODES", "CLOTH", "FLUID", "SOFT_BODY", "DYNAMIC_PAINT", "OCEAN", "MESH_CACHE",
                          "MESH_SEQUENCE_CACHE", "EXPLODE", "WAVE", "PARTICLE_SYSTEM") for m in ob.modifiers)


class APR_GEO_objectimport(APR_Node, bpy.types.Node):
    """Bring any scene object (evaluated: modifiers, curves, text, Geometry Nodes) into this network"""
    bl_idname = "APR_GEO_objectimport"
    bl_label = "Object Import"
    bl_icon = "IMPORT"
    CATEGORY = "Import"
    INPUTS = ()
    PARAMS = ("object", "collection", "transform")
    object: PR.O("Object", poll=lambda self, ob: not ob.get("apr_managed") and not ob.get("apr_carrier"), desc="Single Blender scene object to import into this geometry network")
    collection: PR.COL("Collection", desc="Merge every object in a collection")
    transform: PR.E("Transform", [("WORLD", "Into This Object", "World-space positions"),
                                  ("LOCAL", "None", "Object's local coordinates")], desc="Import object vertices in world space or local object space")

    def _objects(self, p):
        obs = []
        if p["object"] is not None:
            obs.append(p["object"])
        col = p["collection"]
        if col is not None:
            obs.extend(o for o in col.all_objects if o not in obs)
        return [o for o in obs if not o.get("apr_managed") and o.type in ("MESH", "CURVE", "SURFACE", "FONT",
                                                                          "META", "CURVES", "POINTCLOUD")]

    def is_time_dependent(self, p):
        return super().is_time_dependent(p) or any(_animated(o) for o in self._objects(p))

    def extra_key(self, ctx, p):
        obs = self._objects(p)
        for o in obs:
            C.REFS["objects"].add(o.name)
        return tuple((o.name, C.version("OB", o.name), tuple(map(tuple, o.matrix_world))) for o in obs)

    def cook(self, ctx, ins, p):
        from .. import meshio
        obs = self._objects(p)
        if not obs:
            return Geo()
        dg = ctx.dg()
        geos = [meshio.from_object(o, dg, world=p["transform"] == "WORLD") for o in obs]
        return Geo.merge(geos)


CLASSES = (APR_GEO_null, APR_GEO_dot, APR_GEO_merge, APR_GEO_switch, APR_GEO_output, APR_GEO_transform, APR_GEO_copytopoints,
           APR_GEO_pack, APR_GEO_unpack, APR_GEO_scatter, APR_GEO_objectimport)
