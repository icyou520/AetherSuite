"""Geo <-> bpy.types.Mesh with foreach_get/foreach_set."""

import bpy
import numpy as np

from .geo import Geo

SKIP = {"position", "sharp_face", ".select_vert", ".select_edge", ".select_poly", ".edge_verts", ".corner_vert",
        ".corner_edge", "material_index", ".hide_vert", ".hide_edge", ".hide_poly"}
GROUP_PREFIX = "group_"


def _get(coll, attr, n, dtype, comps=1):
    a = np.empty(n * comps, dtype)
    if n:
        coll.foreach_get(attr, a)
    return a.reshape(n, comps) if comps > 1 else a


def from_mesh(me, groups_from_bool=True):
    g = Geo()
    nv, nl, np_ = len(me.vertices), len(me.loops), len(me.polygons)
    g.P = _get(me.vertices, "co", nv, np.float32, 3)
    loop_v = _get(me.loops, "vertex_index", nl, np.int64)
    starts = _get(me.polygons, "loop_start", np_, np.int64)
    totals = _get(me.polygons, "loop_total", np_, np.int64)
    order = np.argsort(starts, kind="stable") if np_ and np.any(np.diff(starts) < 0) else None
    if order is not None:
        starts, totals = starts[order], totals[order]
    idx = np.concatenate([np.arange(s, s + t) for s, t in zip(starts, totals)]) if np_ and order is not None else None
    verts = loop_v[idx] if idx is not None else loop_v
    ne = len(me.edges)
    ev = _get(me.edges, "vertices", ne, np.int64, 2)
    loose = np.zeros(ne, bool)
    if ne:
        face_edges = np.zeros(ne, bool)
        if nl:
            le = _get(me.loops, "edge_index", nl, np.int64)
            face_edges[le] = True
        loose = ~face_edges
    lines = ev[loose]
    sizes = np.concatenate([totals, np.full(len(lines), 2, np.int64)])
    g.verts = np.concatenate([verts, lines.reshape(-1)]).astype(np.int64)
    g.starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    g.closed = np.concatenate([np.ones(np_, bool), np.zeros(len(lines), bool)])
    nlines = len(lines)

    for a in me.attributes:
        name = a.name
        if name in SKIP or name.startswith("."):
            continue
        dom = a.domain
        dt = a.data_type
        comps = {"FLOAT": 1, "INT": 1, "BOOLEAN": 1, "FLOAT_VECTOR": 3, "FLOAT_COLOR": 4, "BYTE_COLOR": 4,
                 "FLOAT2": 2, "INT8": 1, "INT32_2D": 2, "QUATERNION": 4}.get(dt)
        if comps is None:
            continue
        field = {"FLOAT": "value", "INT": "value", "BOOLEAN": "value", "INT8": "value", "FLOAT_VECTOR": "vector",
                 "FLOAT_COLOR": "color", "BYTE_COLOR": "color", "FLOAT2": "vector", "INT32_2D": "value",
                 "QUATERNION": "value"}[dt]
        dtype = {"INT": np.int32, "INT8": np.int32, "BOOLEAN": bool, "INT32_2D": np.int32}.get(dt, np.float32)
        n = len(a.data)
        try:
            arr = _get(a.data, field, n, dtype, comps)
        except Exception:
            continue
        is_uv = dt == "FLOAT2" and dom == "CORNER" and name in me.uv_layers
        cname = name
        if me.color_attributes.active_color_name == name and dom in ("POINT", "CORNER"):
            cname = "Cd"
            arr = arr[:, :3]
        if is_uv:
            cname = "uv" if me.uv_layers.active and me.uv_layers.active.name == name else name
            arr = np.concatenate([arr, np.zeros((n, 1), np.float32)], 1)
        if dom == "POINT":
            if dt == "BOOLEAN" and groups_from_bool and name.startswith(GROUP_PREFIX):
                g.pgroups[name[len(GROUP_PREFIX):]] = arr
            else:
                g.point[cname] = arr
        elif dom == "CORNER":
            if idx is not None:
                arr = arr[idx]
            pad = np.zeros((nlines * 2,) + arr.shape[1:], arr.dtype)
            g.vertex[cname] = np.concatenate([arr, pad])
        elif dom == "FACE":
            if order is not None:
                arr = arr[order]
            pad = np.zeros((nlines,) + arr.shape[1:], arr.dtype)
            if dt == "BOOLEAN" and groups_from_bool and name.startswith(GROUP_PREFIX):
                g.rgroups[name[len(GROUP_PREFIX):]] = np.concatenate([arr, pad])
            else:
                g.prim[cname] = np.concatenate([arr, pad])
    if np_:
        mi = _get(me.polygons, "material_index", np_, np.int32)
        if order is not None:
            mi = mi[order]
        mats = [m.name if m else "" for m in me.materials]
        if mats:
            g.detail["materials"] = np.array(mats, object)
            g.prim["material_index"] = np.concatenate([mi, np.full(nlines, -1, np.int32)])
        sm = _get(me.polygons, "use_smooth", np_, bool)
        if order is not None:
            sm = sm[order]
        if not sm.all():
            g.prim["smooth"] = np.concatenate([sm, np.zeros(nlines, bool)]).astype(np.int32)
    return g


def from_object(ob, depsgraph=None, world=True):
    """Evaluated mesh of any object convertible to mesh (mesh, curve, text, surface, metaball, GN instances)."""
    dg = depsgraph or bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg)
    try:
        me = bpy.data.meshes.new_from_object(e, preserve_all_data_layers=True, depsgraph=dg)
    except Exception:
        return Geo()
    try:
        g = from_mesh(me)
        if me.materials:
            g.detail["materials"] = np.array([m.name if m else "" for m in me.materials], object)
    finally:
        bpy.data.meshes.remove(me)
    if world:
        g = g.transform(np.array(ob.matrix_world))
    return g


def _attr_array(attrs, name, n, comps):
    a = attrs.get(name)
    if a is None or n == 0:
        return None
    out = np.zeros(n * comps, np.float32)
    key = "vector" if comps == 3 else "value"
    try:
        a.data.foreach_get(key, out)
    except Exception:
        return None
    return out.reshape(n, comps) if comps > 1 else out


def _pointcloud_geo(pc):
    n = len(pc.points)
    P = _attr_array(pc.attributes, "position", n, 3)
    g = Geo(P if P is not None else np.zeros((0, 3), np.float32))
    r = _attr_array(pc.attributes, "radius", n, 1)
    if r is not None:
        g.point["pscale"] = r
    return g


def _curves_geo(cv):
    n = len(cv.points)
    P = _attr_array(cv.attributes, "position", n, 3)
    if P is None:
        return Geo()
    offs = np.zeros(len(cv.curve_offset_data), np.int64)
    if len(offs):
        cv.curve_offset_data.foreach_get("value", offs)
    else:
        offs = np.array([0, n], np.int64)
    sizes = np.diff(offs)
    cyc = np.zeros(len(sizes), bool)
    ca = cv.attributes.get("cyclic")
    if ca is not None and len(sizes):
        ca.data.foreach_get("value", cyc)
    g = Geo(P)
    g.starts = offs.astype(np.int64)
    g.verts = np.arange(n, dtype=np.int64)
    g.closed = cyc
    return g


def from_geometry_set(ob_eval, world_matrix=None):
    """Realize the evaluated GeometrySet (mesh + point cloud + curves) of an evaluated object."""
    gs = ob_eval.evaluated_geometry()
    parts = []
    me = getattr(gs, "mesh", None)
    if me is not None and len(me.vertices):
        parts.append(from_mesh(me))
        if me.materials:
            parts[-1].detail["materials"] = np.array([m.name if m else "" for m in me.materials], object)
    pc = getattr(gs, "pointcloud", None)
    if pc is not None and len(pc.points):
        parts.append(_pointcloud_geo(pc))
    cv = getattr(gs, "curves", None)
    if cv is not None and len(cv.points):
        parts.append(_curves_geo(cv))
    g = parts[0] if len(parts) == 1 else (Geo.merge(parts) if parts else Geo())
    if world_matrix is not None:
        g = g.transform(np.asarray(world_matrix))
    return g


def _new_attr(me, name, dtype, domain):
    a = me.attributes.get(name)
    if a is not None and (a.data_type != dtype or a.domain != domain):
        me.attributes.remove(a)
        a = None
    return a or me.attributes.new(name, dtype, domain)


def _write(me, name, arr, domain):
    arr = np.asarray(arr)
    if arr.dtype == object:
        return
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
        arr = arr.reshape(-1)
        if arr.dtype == bool:
            a = _new_attr(me, name, "BOOLEAN", domain)
            a.data.foreach_set("value", arr)
        elif np.issubdtype(arr.dtype, np.integer):
            a = _new_attr(me, name, "INT", domain)
            a.data.foreach_set("value", arr.astype(np.int32))
        else:
            a = _new_attr(me, name, "FLOAT", domain)
            a.data.foreach_set("value", arr.astype(np.float32))
        return
    c = arr.shape[1]
    if name == "Cd" or (c == 4 and name in ("Cd", "color")):
        rgba = np.ones((len(arr), 4), np.float32)
        rgba[:, :min(c, 4)] = arr[:, :4]
        a = _new_attr(me, "Cd", "FLOAT_COLOR", domain)
        a.data.foreach_set("color", rgba.reshape(-1))
        me.color_attributes.active_color = a
        try:
            me.color_attributes.render_color_index = me.color_attributes.active_color_index
        except Exception:
            pass
        return
    if c == 2:
        a = _new_attr(me, name, "FLOAT2", domain)
        a.data.foreach_set("vector", arr.astype(np.float32).reshape(-1))
    elif c == 3:
        a = _new_attr(me, name, "FLOAT_VECTOR", domain)
        a.data.foreach_set("vector", arr.astype(np.float32).reshape(-1))
    elif c == 4:
        a = _new_attr(me, name, "QUATERNION" if name == "orient" else "FLOAT_COLOR", domain)
        a.data.foreach_set("value" if name == "orient" else "color", arr.astype(np.float32).reshape(-1))


def to_mesh(g, me, materials=None):
    if g.packed:
        g = g.unpack()
    if not g.npoints and g.volumes:
        g = next(iter(g.volumes.values())).preview_geo()
    me.clear_geometry()
    for a in list(me.attributes):
        if not a.is_internal and not a.is_required and a.name not in SKIP:
            try:
                me.attributes.remove(a)
            except Exception:
                pass
    n = g.npoints
    me.vertices.add(n)
    if n:
        me.vertices.foreach_set("co", np.ascontiguousarray(g.P, np.float32).reshape(-1))
    closed = g.closed
    sizes = g.sizes()
    vmask = np.repeat(closed, sizes)
    fsizes = sizes[closed]
    fverts = g.verts[vmask]
    nf = len(fsizes)
    ok = fsizes >= 3
    if nf and not ok.all():
        bad = np.repeat(~ok, fsizes)
        fverts = fverts[~bad]
        fsizes = fsizes[ok]
        nf = len(fsizes)
    else:
        bad = None
    me.loops.add(len(fverts))
    me.polygons.add(nf)
    if nf:
        me.loops.foreach_set("vertex_index", fverts.astype(np.int32))
        me.polygons.foreach_set("loop_start", np.concatenate(([0], np.cumsum(fsizes)[:-1])).astype(np.int32))
    # polylines -> edges
    lines = np.where(~closed)[0]
    if len(lines):
        st, en = g.starts[lines], g.starts[lines + 1]
        a = np.concatenate([np.arange(s, e - 1) for s, e in zip(st, en)]) if len(lines) else np.zeros(0, np.int64)
        if len(a):
            pairs = np.stack([g.verts[a], g.verts[a + 1]], 1)
            pairs = pairs[pairs[:, 0] != pairs[:, 1]]
            me.edges.add(len(pairs))
            me.edges.foreach_set("vertices", pairs.astype(np.int32).reshape(-1))
    me.update(calc_edges=True, calc_edges_loose=True)

    for k, v in g.point.items():
        if k in ("P",) or len(v) != n:
            continue
        if k == "N":
            _write(me, "N", v, "POINT")
            continue
        _write(me, k, v, "POINT")
    for k, v in g.pgroups.items():
        _write(me, GROUP_PREFIX + k, v.astype(bool), "POINT")
    fv = vmask
    for k, v in g.vertex.items():
        if len(v) != g.nverts:
            continue
        vv = v[fv]
        if bad is not None:
            vv = vv[~bad]
        if k == "uv" or (k.startswith("uv") and vv.ndim == 2 and vv.shape[1] in (2, 3)):
            uv = me.uv_layers.new(name=k)
            if uv is not None:
                uv.data.foreach_set("uv", np.ascontiguousarray(vv[:, :2], np.float32).reshape(-1))
            continue
        _write(me, k, vv, "CORNER")
    pm = closed.copy()
    for k, v in g.prim.items():
        if len(v) != g.nprims or k in ("material_index", "smooth"):
            continue
        vv = v[pm][ok] if nf != int(pm.sum()) else v[pm]
        _write(me, k, vv, "FACE")
    for k, v in g.rgroups.items():
        vv = v[pm][ok] if nf != int(pm.sum()) else v[pm]
        _write(me, GROUP_PREFIX + k, vv.astype(bool), "FACE")
    if nf:
        sm = g.prim.get("smooth")
        smooth = (sm[pm] != 0) if sm is not None else np.ones(int(pm.sum()), bool)
        if nf != int(pm.sum()):
            smooth = smooth[ok]
        me.polygons.foreach_set("use_smooth", smooth)
    names = list(g.detail.get("materials", np.array([], object)).tolist())
    me.materials.clear()
    for nm in names:
        me.materials.append(bpy.data.materials.get(nm) if nm else None)
    if materials:
        for m in materials:
            if m not in me.materials[:]:
                me.materials.append(m)
    mi = g.prim.get("material_index")
    if mi is not None and nf and names:
        vv = mi[pm]
        if nf != int(pm.sum()):
            vv = vv[ok]
        me.polygons.foreach_set("material_index", np.clip(vv, 0, len(names) - 1).astype(np.int32))
    me.update()
    return me


def write_vertex_groups(ob, g):
    """Sync procedural point groups and weighted Sim Mask Export vertex groups (`apr_vgroups`) onto `ob`."""
    if ob is None or ob.type != "MESH":
        return
    vg_spec = g.detail.get("apr_vgroups")
    if vg_spec is None and not g.pgroups:
        return
    n = g.npoints
    if n == 0:
        return
    # Weighted masks declared by Sim Mask Export (stored as detail strings "vg_name:attr_name")
    desired = {}
    if vg_spec is not None:
        items = np.asarray(vg_spec, object).reshape(-1).tolist()
        for item in items:
            s = str(item)
            if ":" in s:
                vg_name, attr_name = s.split(":", 1)
            else:
                vg_name = attr_name = s
            arr = g.point.get(attr_name)
            if arr is not None and len(arr) == n:
                a = np.asarray(arr, np.float32)
                if a.ndim > 1:
                    a = np.linalg.norm(a, axis=1)
                desired[vg_name] = np.clip(a, 0.0, 1.0)
    # Also expose boolean point groups as 1.0 vertex groups when requested via apr_vgroups or existing groups
    for vg_name, w in desired.items():
        vg = ob.vertex_groups.get(vg_name) or ob.vertex_groups.new(name=vg_name)
        nz = np.where(w > 1e-5)[0]
        if len(nz):
            # Batch identical weights or write smoothly
            for idx in nz.tolist():
                vg.add([idx], float(w[idx]), "REPLACE")
        z = np.where(w <= 1e-5)[0]
        if len(z):
            vg.remove(z.tolist())
