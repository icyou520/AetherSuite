"""Attribute and group nodes: Attribute Create / Promote / Randomize / Delete, Color, Group Create / Expression,
Remove Group, Delete, Connectivity, Material."""

import fnmatch
import math

import bpy
import numpy as np

from .. import noise as NZ
from .. import params as PR
from ..geo import connectivity, parse_group, point_mask_to_prims, prim_mask_to_points
from ..trees import APR_Node

CLASS_ITEMS = [("point", "Points", ""), ("vertex", "Vertices", ""), ("prim", "Primitives", ""),
               ("detail", "Detail", "")]
ELEM_ITEMS = [("point", "Points", ""), ("prim", "Primitives", "")]
MERGE_ITEMS = [("REPLACE", "Replace Existing", ""), ("UNION", "Union with Existing", ""),
               ("INTERSECT", "Intersect with Existing", ""), ("SUBTRACT", "Subtract from Existing", "")]


def merge_group(old, new, op):
    if old is None or op == "REPLACE":
        return new
    if op == "UNION":
        return old | new
    if op == "INTERSECT":
        return old & new
    return old & ~new


def elem_mask(g, pattern, cls):
    return parse_group(g, pattern, cls) if (pattern or "").strip() else np.ones(g.count(cls), bool)


# --------------------------------------------------------------------- promotion
def reduce_to(values, idx, n, method):
    v = np.asarray(values)
    if v.dtype == object:
        out = np.full(n, "", object)
        if method == "LAST":
            out[idx] = v
        else:
            out[idx[::-1]] = v[::-1]
        return out
    v = v.astype(np.float64)
    shape = (n,) + v.shape[1:]
    if method in ("AVERAGE", "SUM"):
        out = np.zeros(shape)
        np.add.at(out, idx, v)
        if method == "AVERAGE":
            c = np.maximum(np.bincount(idx, minlength=n), 1)
            out /= c.reshape((-1,) + (1,) * (out.ndim - 1))
        return out
    if method == "MIN":
        out = np.full(shape, np.inf)
        np.minimum.at(out, idx, v)
        return np.where(np.isfinite(out), out, 0)
    if method == "MAX":
        out = np.full(shape, -np.inf)
        np.maximum.at(out, idx, v)
        return np.where(np.isfinite(out), out, 0)
    out = np.zeros(shape)
    if method == "LAST":
        out[idx] = v
    else:
        out[idx[::-1]] = v[::-1]
    return out


def promote(g, values, src, dst, method="AVERAGE"):
    v = np.asarray(values)
    if src == dst:
        return v
    vp = g.vert_prim()
    if src == "detail":
        a = v.reshape((1,) + v.shape[1:]) if v.ndim and len(v) == 1 else v.reshape((1,) + v.shape)
        return np.repeat(a, g.count(dst), axis=0)
    if dst == "detail":
        return reduce_to(v, np.zeros(len(v), np.int64), 1, method)
    if src == "point" and dst == "vertex":
        return v[g.verts]
    if src == "prim" and dst == "vertex":
        return v[vp]
    if src == "point" and dst == "prim":
        return reduce_to(v[g.verts], vp, g.nprims, method)
    if src == "vertex" and dst == "prim":
        return reduce_to(v, vp, g.nprims, method)
    if src == "vertex" and dst == "point":
        return reduce_to(v, g.verts, g.npoints, method)
    if src == "prim" and dst == "point":
        return reduce_to(v[vp], g.verts, g.npoints, method)
    return v


def _store(arr, like):
    if arr.dtype == object:
        return arr
    if like is not None and like.dtype.kind in "iub" and np.allclose(arr, np.round(arr)):
        return arr.astype(np.int32)
    return arr.astype(np.float32)


class APR_GEO_attribpromote(APR_Node, bpy.types.Node):
    """Move an attribute between points, vertices, primitives and detail"""
    bl_idname = "APR_GEO_attribpromote"
    bl_label = "Attribute Promote"
    bl_icon = "SORT_ASC"
    CATEGORY = "Attribute"
    PARAMS = ("names", "from_class", "to_class", "method", "new_name", "delete_original")
    names: PR.S("Original Name", "Cd", desc="Attribute names (space separated, * wildcards)")
    from_class: PR.E("Original Class", CLASS_ITEMS, desc="Source attribute domain (Points, Vertices, Primitives, or Detail)")
    to_class: PR.E("New Class", CLASS_ITEMS, default="prim", desc="Destination attribute domain to promote the attribute onto")
    method: PR.E("Promotion Method", [("AVERAGE", "Average", ""), ("MIN", "Minimum", ""), ("MAX", "Maximum", ""),
                                      ("SUM", "Sum", ""), ("FIRST", "First Match", ""), ("LAST", "Last Match", "")], desc="Reduction rule used when multiple source values map to one target element")
    new_name: PR.S("New Name", desc="Optional rename (single attribute)")
    delete_original: PR.B("Delete Original", True, desc="Remove the attribute from its original class after promoting")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        src, dst = p["from_class"], p["to_class"]
        d = g.attrs(src)
        names = [k for k in list(d) if any(fnmatch.fnmatchcase(k, pat) for pat in p["names"].split())]
        if src == "point" and "P" in p["names"].split():
            names.append("P")
        for k in names:
            vals = g.P if k == "P" else d[k]
            out = promote(g, vals, src, dst, p["method"])
            nm = p["new_name"].strip() if (p["new_name"].strip() and len(names) == 1) else k
            stored = _store(np.asarray(out), np.asarray(vals))
            g.attrs(dst)[nm] = stored[0] if dst == "detail" else stored
            if p["delete_original"] and k != "P" and not (src == dst and nm == k):
                d.pop(k, None)
        return g


class APR_GEO_attribcreate(APR_Node, bpy.types.Node):
    """Create or set an attribute with a constant value"""
    bl_idname = "APR_GEO_attribcreate"
    bl_label = "Attribute Create"
    bl_icon = "ADD"
    CATEGORY = "Attribute"
    PARAMS = ("attr_name", "cls", "group", "kind", "size", "value", "string")
    attr_name: PR.S("Name", "attrib1", desc="Name of the attribute to create or overwrite")
    cls: PR.E("Class", CLASS_ITEMS, desc="Attribute domain: Point, Vertex, Primitive, or Detail")
    group: PR.S("Group", desc="Optional element group to assign values to (empty = all)")
    kind: PR.E("Type", [("FLOAT", "Float", ""), ("INT", "Integer", ""), ("VECTOR", "Vector", ""),
                        ("STRING", "String", "")], desc="Data type of the created attribute")
    size: PR.I("Size", 1, min=1, max=4, desc="Number of numeric components (1 = scalar, 2..4 = vector/tuple)")
    value: PR.V("Value", (0.0, 0.0, 0.0, 0.0), subtype="NONE", desc="Numeric constant assigned to selected elements")
    string: PR.S("String", desc="String constant assigned when Type is String")

    def parm_visible(self, name):
        if name == "size":
            return self.kind in ("FLOAT", "INT")
        if name == "value":
            return self.kind != "STRING"
        if name == "string":
            return self.kind == "STRING"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        nm = p["attr_name"].strip()
        if not nm:
            return g
        c = p["cls"]
        n = g.count(c)
        m = elem_mask(g, p["group"], c) if c in ("point", "prim") else np.ones(n, bool)
        k = p["kind"]
        if k == "STRING":
            val = np.full(n, p["string"], object)
        else:
            size = 3 if k == "VECTOR" else p["size"]
            v = np.asarray(p["value"][:size], np.float64)
            val = np.repeat(v[None], n, 0) if size > 1 else np.full(n, v[0])
            if k == "INT":
                val = np.round(val).astype(np.int32)
            else:
                val = val.astype(np.float32)
        d = g.attrs(c)
        if c == "detail":
            d[nm] = val[0]
            return g
        old = d.get(nm)
        if old is not None and old.shape == val.shape and not m.all():
            val = np.where(m.reshape((-1,) + (1,) * (val.ndim - 1)), val, old)
        elif not m.all():
            base = np.zeros_like(val) if val.dtype != object else np.full(n, "", object)
            val = np.where(m.reshape((-1,) + (1,) * (val.ndim - 1)), val, base)
        d[nm] = val
        return g


class APR_GEO_attribrandomize(APR_Node, bpy.types.Node):
    """Random values for an attribute (stable per element number and seed)"""
    bl_idname = "APR_GEO_attribrandomize"
    bl_label = "Attribute Randomize"
    bl_icon = "RNDCURVE"
    CATEGORY = "Attribute"
    PARAMS = ("attr", "cls", "group", "dims", "lo", "hi", "operation", "seed")
    attr: PR.S("Attribute Name", "Cd", desc="Name of the attribute to randomize (e.g. Cd, pscale, P)")
    cls: PR.E("Class", CLASS_ITEMS[:3], desc="Attribute domain: Point, Vertex, or Primitive")
    group: PR.S("Group", desc="Optional element group to randomize (empty = all)")
    dims: PR.I("Dimensions", 3, min=1, max=4, desc="Number of random components per element (1 for pscale, 3 for Cd/P)")
    lo: PR.V("Min Value", (0.0, 0.0, 0.0, 0.0), subtype="NONE", desc="Minimum random value per component")
    hi: PR.V("Max Value", (1.0, 1.0, 1.0, 1.0), subtype="NONE", desc="Maximum random value per component")
    operation: PR.E("Operation", [("SET", "Set Value", ""), ("ADD", "Add", ""), ("MULTIPLY", "Multiply", "")], desc="Replace, add to, or multiply the existing attribute values")
    seed: PR.F("Global Seed", 0.0, desc="Random seed (uses @id if present for stable particle IDs)")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        nm = p["attr"].strip()
        c = p["cls"]
        n = g.count(c)
        if not nm or not n:
            return g
        k = p["dims"]
        ids = np.arange(n, dtype=np.float64)
        if c == "point" and "id" in g.point:
            ids = np.asarray(g.point["id"], np.float64).reshape(n, -1)[:, 0]
        lo, hi = np.asarray(p["lo"][:k]), np.asarray(p["hi"][:k])
        r = np.stack([NZ.hash01(ids * 4 + j, p["seed"] + 0.37 * j) for j in range(k)], 1)
        val = lo + (hi - lo) * r
        m = elem_mask(g, p["group"], c) if c in ("point", "prim") else np.ones(n, bool)
        d = g.attrs(c)
        old = np.asarray(d[nm], np.float64).reshape(n, -1) if nm in d else None
        if nm == "P" and c == "point":
            old = g.P.astype(np.float64)
        if old is not None and old.shape[1] != k:
            old = None
        if p["operation"] == "ADD" and old is not None:
            val = old + val
        elif p["operation"] == "MULTIPLY" and old is not None:
            val = old * val
        if old is not None:
            val = np.where(m[:, None], val, old)
        elif not m.all():
            val = np.where(m[:, None], val, 0)
        out = val[:, 0] if k == 1 else val
        if nm == "P" and c == "point" and k == 3:
            g.P = out.astype(np.float32)
        else:
            d[nm] = out.astype(np.float32)
        return g


class APR_GEO_attribdelete(APR_Node, bpy.types.Node):
    """Delete attributes by name pattern (* wildcards, ^ to keep)"""
    bl_idname = "APR_GEO_attribdelete"
    bl_label = "Attribute Delete"
    bl_icon = "X"
    CATEGORY = "Attribute"
    PARAMS = ("point", "vertex", "prim", "detail")
    point: PR.S("Point Attributes", desc="Point attribute names or * wildcards to delete (prefix ^ to keep)")
    vertex: PR.S("Vertex Attributes", desc="Vertex attribute names or * wildcards to delete (prefix ^ to keep)")
    prim: PR.S("Primitive Attributes", desc="Primitive attribute names or * wildcards to delete (prefix ^ to keep)")
    detail: PR.S("Detail Attributes", desc="Detail attribute names or * wildcards to delete (prefix ^ to keep)")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        for c in ("point", "vertex", "prim", "detail"):
            pats = p[c].split()
            if not pats:
                continue
            d = g.attrs(c)
            for k in list(d):
                if k in ("materials", "material_index") and c in ("detail", "prim") and "*" in pats:
                    continue
                hit = any(fnmatch.fnmatchcase(k, x) for x in pats if not x.startswith("^"))
                keep = any(fnmatch.fnmatchcase(k, x[1:]) for x in pats if x.startswith("^"))
                if hit and not keep:
                    d.pop(k)
        return g


class APR_GEO_color(APR_Node, bpy.types.Node):
    """Set the Cd color attribute: constant, random, random by attribute or a two-color ramp"""
    bl_idname = "APR_GEO_color"
    bl_label = "Color"
    bl_icon = "COLOR"
    CATEGORY = "Attribute"
    PARAMS = (
        ("Color", ["mode", "cd", "cd2", "ramp_attr", "ramp_range", "rand_attr", "seed"]),
        ("Target & Selection", ["cls", "group"]),
    )
    cls: PR.E("Class", CLASS_ITEMS[:3], desc="Attribute class where Cd is stored (Points, Vertices, or Primitives)")
    group: PR.S("Group", desc="Optional element group to color (empty = all)")
    mode: PR.E("Color Type", [("CONSTANT", "Constant", ""), ("RANDOM", "Random", ""),
                              ("RANDOM_ATTR", "Random from Attribute", ""), ("RAMP", "Ramp from Attribute", "")], desc="Choose solid color, per-element random, per-piece random, or attribute gradient")
    cd: PR.C("Color", (1.0, 1.0, 1.0), desc="Primary color (or start color for Ramp mode)")
    cd2: PR.C("Ramp End Color", (1.0, 0.1, 0.05), desc="End color for two-color Ramp mode")
    ramp_attr: PR.S("Attribute", "P.z", desc="Attribute or component (e.g. P.z, area, mask) driving the color ramp")
    ramp_range: PR.V("Range", (0.0, 1.0), size=2, subtype="NONE", desc="Input attribute minimum and maximum mapped to [0, 1]")
    rand_attr: PR.S("Random Attribute", "class", desc="Attribute (e.g. class or name) hashed to give each piece a unique color")
    seed: PR.F("Seed", 0.0, desc="Random color seed")

    def parm_visible(self, name):
        m = self.mode
        if name == "cd":
            return m in ("CONSTANT", "RAMP")
        if name in ("cd2", "ramp_attr", "ramp_range"):
            return m == "RAMP"
        if name == "rand_attr":
            return m == "RANDOM_ATTR"
        if name == "seed":
            return m in ("RANDOM", "RANDOM_ATTR")
        return True

    def _values(self, g, spec, c):
        name, _, comp = spec.partition(".")
        if name == "P":
            v = g.P.astype(np.float64)
            if c != "point":
                from ..ax_script import Runtime
                R = Runtime(g, c, [g])
                v = np.asarray(R.get("P", "v"))
        else:
            src = g.find(name)
            if src is None:
                return np.zeros(g.count(c))
            v = promote(g, g.attrs(src)[name], src, c)
            v = np.asarray(v, np.float64)
        if v.ndim == 2:
            idx = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2}.get(comp, 0)
            v = v[:, min(idx, v.shape[1] - 1)]
        return v

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        c = p["cls"]
        n = g.count(c)
        if not n:
            return g
        mode = p["mode"]
        if mode == "CONSTANT":
            col = np.tile(np.asarray(p["cd"], np.float32), (n, 1))
        elif mode == "RANDOM":
            ids = np.arange(n, dtype=np.float64)
            col = np.stack([NZ.hash01(ids * 3 + j, p["seed"] + j * 0.31) for j in range(3)], 1)
        elif mode == "RANDOM_ATTR":
            src = g.find(p["rand_attr"].strip())
            if src is None:
                ids = np.zeros(n)
            else:
                a = promote(g, g.attrs(src)[p["rand_attr"].strip()], src, c, "FIRST")
                a = np.asarray(a)
                if a.dtype == object:
                    _, a = np.unique(a.astype(str), return_inverse=True)
                ids = np.asarray(a, np.float64).reshape(n, -1)[:, 0]
            col = np.stack([NZ.hash01(ids * 3 + j, p["seed"] + j * 0.31) for j in range(3)], 1)
        else:
            v = self._values(g, p["ramp_attr"].strip() or "P.z", c)
            lo, hi = p["ramp_range"]
            t = np.clip((v - lo) / (hi - lo if hi != lo else 1.0), 0, 1)[:, None]
            col = np.asarray(p["cd"]) * (1 - t) + np.asarray(p["cd2"]) * t
        col = col.astype(np.float32)
        d = g.attrs(c)
        if c in ("point", "prim") and p["group"].strip():
            m = elem_mask(g, p["group"], c)
            old = d.get("Cd")
            old = np.ones((n, 3), np.float32) if old is None or old.shape != (n, 3) else old
            col = np.where(m[:, None], col, old)
        for other in ("point", "vertex", "prim"):
            if other != c:
                g.attrs(other).pop("Cd", None)
        d["Cd"] = col
        return g


# --------------------------------------------------------------------- groups
class APR_GEO_groupcreate(APR_Node, bpy.types.Node):
    """Create a point or primitive group from a pattern, a bounding box and/or normal direction"""
    bl_idname = "APR_GEO_groupcreate"
    bl_label = "Group Create"
    bl_icon = "GROUP_VERTEX"
    CATEGORY = "Group"
    PARAMS = ("group_name", "elem", "merge",
              ("Base Group", ["use_base", "base"]),
              ("Bounding", ["use_bbox", "bbox_center", "bbox_size"]),
              ("Normal", ["use_normal", "direction", "spread"]),
              ("Random", ["use_random", "percent", "seed"]))
    group_name: PR.S("Group Name", "group1", desc="Name of the group to create or update")
    elem: PR.E("Group Type", ELEM_ITEMS, default="prim", desc="Create a Point group or a Primitive group")
    merge: PR.E("Initial Merge", MERGE_ITEMS, desc="How to combine with an existing group of the same name")
    use_base: PR.B("Enable", True, desc="Filter using the Base Group pattern or index range")
    base: PR.S("Base Group", "*", desc="Pattern, group name, or index range (e.g. *, 0-10, @Cd.r>0.5)")
    use_bbox: PR.B("Keep in Bounding Box", False, desc="Restrict membership to elements inside the specified bounding box")
    bbox_center: PR.V("Center", subtype="TRANSLATION", desc="Center of the selection bounding box")
    bbox_size: PR.V("Size", (1.0, 1.0, 1.0), desc="Width, depth, and height of the selection bounding box")
    use_normal: PR.B("Keep by Normals", False, desc="Restrict membership to elements whose normals face within Spread Angle of Direction")
    direction: PR.V("Direction", (0.0, 0.0, 1.0), desc="Target normal direction vector")
    spread: PR.F("Spread Angle", 20.0, min=0.0, max=180.0, desc="Maximum angle in degrees from Direction to include")
    use_random: PR.B("Keep Random Percentage", False, desc="Randomly select a percentage of elements")
    percent: PR.F("Percent", 50.0, min=0.0, max=100.0, subtype="PERCENTAGE", desc="Percentage of elements included by random selection")
    seed: PR.F("Seed", 0.0, desc="Random seed for percentage selection")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        c = p["elem"]
        n = g.count(c)
        m = np.ones(n, bool)
        if p["use_base"]:
            m &= elem_mask(g, p["base"], c)
        if p["use_bbox"]:
            P = g.P if c == "point" else g.prim_centers()
            lo = np.asarray(p["bbox_center"]) - np.abs(np.asarray(p["bbox_size"])) * 0.5
            hi = np.asarray(p["bbox_center"]) + np.abs(np.asarray(p["bbox_size"])) * 0.5
            m &= np.all((P >= lo) & (P <= hi), axis=1)
        if p["use_normal"]:
            N = g.normals() if c == "point" else g.prim_normals()
            d = np.asarray(p["direction"], np.float64)
            d = d / max(np.linalg.norm(d), 1e-12)
            m &= N @ d >= math.cos(math.radians(p["spread"])) - 1e-9
        if p["use_random"]:
            m &= NZ.hash01(np.arange(n), p["seed"] + 0.123) < p["percent"] / 100.0
        name = p["group_name"].strip()
        if name:
            groups = g.pgroups if c == "point" else g.rgroups
            groups[name] = merge_group(groups.get(name), m, p["merge"])
        return g


class APR_GEO_groupexpression(APR_Node, bpy.types.Node):
    """Group elements with an Aether Script expression, e.g. @P.z > 0.5 && @Cd.r < 0.2"""
    bl_idname = "APR_GEO_groupexpression"
    bl_label = "Group Expression"
    bl_icon = "SCRIPTPLUGINS"
    CATEGORY = "Group"
    INPUTS = ("Input 1", "Input 2")
    PARAMS = ("group_name", "elem", "expression", "merge")
    group_name: PR.S("Group Name", "group1", desc="Name of the output group")
    elem: PR.E("Group Type", ELEM_ITEMS, desc="Evaluate expression over Points or Primitives")
    expression: PR.S("Expression", "@P.z > 0", desc="Boolean Aether Script condition (e.g. @P.z > 0.5 && @Cd.r < 0.2)")
    merge: PR.E("Merge Op", MERGE_ITEMS, desc="How to merge result with an existing group of the same name")

    def cook(self, ctx, ins, p):
        from .. import ax_script
        g = ins.first().copy()
        c = p["elem"]
        try:
            fn = ax_script.compile_expr(p["expression"])
            R = ax_script.Runtime(g, c, [ins[0], ins[1]], self, ctx)
            with np.errstate(all="ignore"):
                m = np.asarray(fn(R, {}, None), bool)
        except ax_script.ScriptError as e:
            from ..cook import NodeError
            raise NodeError(f"Aether Script: {e}")
        name = p["group_name"].strip()
        if name:
            groups = g.pgroups if c == "point" else g.rgroups
            groups[name] = merge_group(groups.get(name), m, p["merge"])
        return g


def delete_elements(g, mask, cls, keep_points=False):
    if cls == "point":
        return g.keep_points(~mask)
    was_used = ~g.unused_points()
    out = g.keep_prims(~mask, drop_points=False)
    if not keep_points:
        drop = out.unused_points() & was_used
        if drop.any():
            out = out.keep_points(~drop)
    return out


class APR_GEO_removegroup(APR_Node, bpy.types.Node):
    """Delete a group (or everything else)"""
    bl_idname = "APR_GEO_removegroup"
    bl_label = "Remove Group"
    bl_icon = "TRASH"
    CATEGORY = "Group"
    PARAMS = ("group", "elem", "negate", "keep_points")
    group: PR.S("Group", desc="Group name, numbers (0-10 5) or @expression")
    elem: PR.E("Group Type", ELEM_ITEMS, default="prim", desc="Delete Points or Primitives")
    negate: PR.B("Delete Non Selected", False, desc="Invert selection so only the named group is kept")
    keep_points: PR.B("Keep Points", False, desc="Keep points that were only used by deleted prims")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not p["group"].strip():
            return g
        m = parse_group(g, p["group"], p["elem"])
        if p["negate"]:
            m = ~m
        return delete_elements(g, m, p["elem"], p["keep_points"])


class APR_GEO_delete(APR_Node, bpy.types.Node):
    """Delete by pattern, number range, bounding box or normal direction"""
    bl_idname = "APR_GEO_delete"
    bl_label = "Delete"
    bl_icon = "X"
    CATEGORY = "Group"
    PARAMS = ("group", "elem", "operation", "pattern", "range_start", "range_end", "select_n", "of_m",
              "bbox_center", "bbox_size", "direction", "spread", "negate", "keep_points")
    group: PR.S("Group", desc="Optional base group restricting which elements can be deleted")
    elem: PR.E("Entity", ELEM_ITEMS, default="prim", desc="Delete Points or Primitives")
    operation: PR.E("Operation", [("PATTERN", "Delete by Pattern", ""), ("RANGE", "Delete by Range", ""),
                                  ("BBOX", "Delete by Bounding Volume", ""), ("NORMAL", "Delete by Normal", "")], desc="Selection method used to decide which elements to delete")
    pattern: PR.S("Pattern", "*", desc="Group or index pattern to delete (e.g. 0-10 15)")
    range_start: PR.I("Start", 0, desc="First element index in the deletion range")
    range_end: PR.I("End", -1, desc="-1 = last")
    select_n: PR.I("Select", 1, min=1, desc="Number of consecutive elements to delete per stride (Select N of M)")
    of_m: PR.I("of", 2, min=1, desc="Repeating stride length (Select N of M)")
    bbox_center: PR.V("Center", subtype="TRANSLATION", desc="Center of the deletion bounding box")
    bbox_size: PR.V("Size", (1.0, 1.0, 1.0), desc="Dimensions of the deletion bounding box")
    direction: PR.V("Direction", (0.0, 0.0, 1.0), desc="Target normal direction for Delete by Normal")
    spread: PR.F("Spread Angle", 20.0, min=0.0, max=180.0, desc="Maximum angle in degrees from Direction to delete")
    negate: PR.B("Delete Non-Selected", False, desc="Invert selection to keep only the matched elements")
    keep_points: PR.B("Keep Points", False, desc="Preserve orphaned points left behind after deleting primitives")

    def parm_visible(self, name):
        op = self.operation
        if name == "pattern":
            return op == "PATTERN"
        if name in ("range_start", "range_end", "select_n", "of_m"):
            return op == "RANGE"
        if name in ("bbox_center", "bbox_size"):
            return op == "BBOX"
        if name in ("direction", "spread"):
            return op == "NORMAL"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        c = p["elem"]
        n = g.count(c)
        base = elem_mask(g, p["group"], c)
        op = p["operation"]
        if op == "PATTERN":
            m = parse_group(g, p["pattern"], c)
        elif op == "RANGE":
            end = n - 1 if p["range_end"] < 0 else p["range_end"]
            i = np.arange(n)
            m = (i >= p["range_start"]) & (i <= end) & (((i - p["range_start"]) % p["of_m"]) < p["select_n"])
        elif op == "BBOX":
            P = g.P if c == "point" else g.prim_centers()
            lo = np.asarray(p["bbox_center"]) - np.abs(np.asarray(p["bbox_size"])) * 0.5
            hi = np.asarray(p["bbox_center"]) + np.abs(np.asarray(p["bbox_size"])) * 0.5
            m = np.all((P >= lo) & (P <= hi), axis=1)
        else:
            N = g.normals() if c == "point" else g.prim_normals()
            d = np.asarray(p["direction"], np.float64)
            d = d / max(np.linalg.norm(d), 1e-12)
            m = N @ d >= math.cos(math.radians(p["spread"])) - 1e-9
        if p["negate"]:
            m = ~m
        return delete_elements(g, m & base, c, p["keep_points"])


class APR_GEO_connectivity(APR_Node, bpy.types.Node):
    """Number connected pieces with an integer attribute (class)"""
    bl_idname = "APR_GEO_connectivity"
    bl_label = "Connectivity"
    bl_icon = "LINKED"
    CATEGORY = "Attribute"
    PARAMS = ("elem", "attr")
    elem: PR.E("Connectivity Type", ELEM_ITEMS, default="prim", desc="Write connected island IDs onto Primitives or Points")
    attr: PR.S("Attribute", "class", desc="Integer attribute name storing each connected piece's ID (default: class)")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        pid, rid = connectivity(g)
        nm = p["attr"].strip() or "class"
        if p["elem"] == "point":
            g.point[nm] = pid
        else:
            g.prim[nm] = rid
        return g


class APR_GEO_material(APR_Node, bpy.types.Node):
    """Assign Blender materials to primitive groups"""
    bl_idname = "APR_GEO_material"
    bl_label = "Material"
    bl_icon = "MATERIAL"
    CATEGORY = "Attribute"
    PARAMS = ("count", ("Slot 1", ["group1", "material1"]), ("Slot 2", ["group2", "material2"]),
              ("Slot 3", ["group3", "material3"]))
    count: PR.I("Number of Materials", 1, min=1, max=3, desc="Number of material assignment slots to apply")
    group1: PR.S("Group", desc="Primitive group for Slot 1 material (empty = all faces)")
    material1: PR.M("Material", desc="Blender material assigned to Slot 1 primitives")
    group2: PR.S("Group", desc="Primitive group for Slot 2 material")
    material2: PR.M("Material", desc="Blender material assigned to Slot 2 primitives")
    group3: PR.S("Group", desc="Primitive group for Slot 3 material")
    material3: PR.M("Material", desc="Blender material assigned to Slot 3 primitives")

    def parm_visible(self, name):
        if name[-1] in "23" and name[:-1] in ("group", "material"):
            return int(name[-1]) <= self.count
        return True

    def draw_extra(self, layout, context):
        layout.operator("aether_procedural.wire_shader_attrs", text="Auto-Wire Shader Attributes", icon="NODE_MATERIAL")

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        mats = list(g.detail.get("materials", np.array([], object)).tolist())
        mi = np.asarray(g.prim.get("material_index", np.full(g.nprims, -1, np.int32))).copy()
        for k in range(1, p["count"] + 1):
            mat = p[f"material{k}"]
            if mat is None:
                continue
            if mat.name not in mats:
                mats.append(mat.name)
            m = elem_mask(g, p[f"group{k}"], "prim")
            mi[m] = mats.index(mat.name)
        g.detail["materials"] = np.array(mats, object)
        g.prim["material_index"] = mi.astype(np.int32)
        if p["material1"] is not None and (g.volumes or "vdb_file" in g.detail):
            g.detail["volume_material"] = np.array([p["material1"].name], object)
        return g


def _ramp_kind_update(self, context):
    if self.ramps:
        self.ramps[0].kind = self.ramp_type
    PR.touch(self, context)


class APR_GEO_attribramp(APR_Node, bpy.types.Node):
    """Remap a point/primitive attribute (or bounding box / index) through a float or color ramp"""
    bl_idname = "APR_GEO_attribramp"
    bl_label = "Attribute Ramp"
    bl_icon = "IPO_BEZIER"
    CATEGORY = "Attribute"
    PARAMS = ("elem", "group", "source", "src_attr", "in_range", "out_attr", "ramp_type", "out_range")
    elem: PR.E("Class", ELEM_ITEMS, desc="Evaluate and store the remapped attribute on Points or Primitives")
    group: PR.S("Group", desc="Optional element group to remap (empty = all)")
    source: PR.E("Input Source", [("ATTR", "Attribute", ""), ("BBOX_Z", "BBox Z (Height)", ""),
                                  ("BBOX_Y", "BBox Y", ""), ("BBOX_X", "BBox X", ""), ("INDEX", "Element Index", "")], desc="Input value fed into the ramp: an attribute, normalized bbox axis, or element index")
    src_attr: PR.S("Source Attribute", "Cd", desc="Attribute name sampled when Input Source is Attribute")
    in_range: PR.V("Input Range", (0.0, 1.0), size=2, subtype="NONE", desc="Input [min, max] mapped onto the ramp's 0..1 domain")
    out_attr: PR.S("Output Attribute", "Cd", desc="Name of the attribute written from the ramp output")
    ramp_type: bpy.props.EnumProperty(name="Ramp Type", description="Output a scalar Float curve or RGB Color gradient",
                                      items=[("FLOAT", "Float (Spline)", ""),
                                             ("COLOR", "Color (RGB)", "")],
                                      default="COLOR", update=_ramp_kind_update)
    out_range: PR.V("Output Range", (0.0, 1.0), size=2, subtype="NONE", desc="Output [min, max] scaling applied to Float ramp values")

    def on_init(self):
        r = PR.ensure_ramp(self, "ramp", self.ramp_type)
        if self.ramp_type == "COLOR" and len(r.stops) == 2:
            r.stops[0].col = (0.08, 0.16, 0.45)
            r.stops[1].col = (0.98, 0.72, 0.18)

    def parm_visible(self, name):
        if name == "src_attr":
            return self.source == "ATTR"
        if name == "out_range":
            return self.ramp_type == "FLOAT"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        cls = p["elem"]
        n = g.count(cls)
        if n == 0:
            return g
        m = elem_mask(g, p["group"], cls)
        src = p["source"]
        if src == "INDEX":
            u = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(n)
        elif src.startswith("BBOX_"):
            ax = {"BBOX_X": 0, "BBOX_Y": 1, "BBOX_Z": 2}[src]
            pos = g.P if cls == "point" else g.prim_centers()
            lo, hi = g.bbox()
            span = float(hi[ax] - lo[ax])
            u = (pos[:, ax] - lo[ax]) / span if span > 1e-12 else np.zeros(n)
        else:
            nm = p["src_attr"].strip()
            a = g.attrs(cls).get(nm)
            if a is None:
                u = np.zeros(n)
            else:
                a = np.asarray(a, np.float64)
                u = np.linalg.norm(a, axis=1) if a.ndim == 2 else a
        lo_in, hi_in = p["in_range"]
        if hi_in != lo_in:
            u = (u - lo_in) / (hi_in - lo_in)
        r = self.ramps[0] if len(self.ramps) else PR.ensure_ramp(self, "ramp", p["ramp_type"])
        val = PR.eval_ramp(r, u)
        if r.kind == "FLOAT":
            lo_o, hi_o = p["out_range"]
            val = lo_o + val * (hi_o - lo_o)
        out_nm = p["out_attr"].strip() or "ramp"
        d = g.attrs(cls)
        if out_nm in d and np.asarray(d[out_nm]).shape == val.shape:
            cur = np.asarray(d[out_nm], np.float32).copy()
            cur[m] = val[m].astype(np.float32)
            d[out_nm] = cur
        else:
            cur = np.zeros(val.shape, np.float32)
            cur[m] = val[m].astype(np.float32)
            d[out_nm] = cur
        return g


CLASSES = (APR_GEO_attribcreate, APR_GEO_attribpromote, APR_GEO_attribrandomize, APR_GEO_attribdelete,
           APR_GEO_attribramp, APR_GEO_color, APR_GEO_groupcreate, APR_GEO_groupexpression, APR_GEO_removegroup,
           APR_GEO_delete, APR_GEO_connectivity, APR_GEO_material)
