"""Tessera Deep Blender Mesh Analyzer, Persistent Edge Labeler (Crease / Smooth),
Interactive 3D Viewport Quick-Paint Brush, and Movable Holo HUD Drag Operator.
"""

from __future__ import annotations

import math

import bmesh
import bpy
import gpu
import numpy as np
from bpy.props import EnumProperty, IntProperty
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import holo_hud

EDGE_LABEL_ATTR = "tessera_edge_label"   # INT on EDGE domain: +1=CREASE, -1=SMOOTH, 0=AUTO

_BRUSH_DRAW = {
    "handler": None,
    "hover_segs": [],     # list of 3D world-space (p0, p1) pairs
    "mode": "CREASE",
    "active_obj_name": "",
}


# --------------------------------------------------------- attribute helpers
def read_edge_labels(mesh) -> np.ndarray:
    """Return int32 array of length len(mesh.edges): +1=CREASE, -1=SMOOTH, 0=AUTO."""
    n = len(mesh.edges)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    attr = mesh.attributes.get(EDGE_LABEL_ATTR)
    if attr is None or attr.domain != "EDGE" or attr.data_type != "INT" or len(attr.data) != n:
        return np.zeros(n, dtype=np.int32)
    out = np.empty(n, dtype=np.int32)
    attr.data.foreach_get("value", out)
    return out


def write_edge_labels(mesh, labels: np.ndarray) -> None:
    """Persist int32 edge labels (+1/-1/0) onto mesh.attributes[EDGE_LABEL_ATTR]."""
    n = len(mesh.edges)
    if n == 0:
        return
    attr = mesh.attributes.get(EDGE_LABEL_ATTR)
    if attr is not None and (attr.domain != "EDGE" or attr.data_type != "INT" or len(attr.data) != n):
        mesh.attributes.remove(attr)
        attr = None
    if attr is None:
        attr = mesh.attributes.new(name=EDGE_LABEL_ATTR, type="INT", domain="EDGE")
    arr = np.asarray(labels, dtype=np.int32)
    attr.data.foreach_set("value", arr)
    mesh.update()


def count_edge_labels(mesh) -> tuple[int, int]:
    """Return (n_force_crease, n_force_smooth) for a Blender Mesh."""
    if mesh is None or len(mesh.edges) == 0:
        return 0, 0
    lbl = read_edge_labels(mesh)
    return int(np.sum(lbl > 0)), int(np.sum(lbl < 0))


# --------------------------------------------------- deep Blender analyzer
def deep_analyze_blender_object(obj, settings) -> dict | None:
    """Fast, comprehensive deep analysis of a Blender mesh object (< 25ms typical).

    Computes topology, Euler/genus, quad/tri/ngon split, holes, non-manifold edges,
    connected components, bevel-ladder ribs vs true sharp creases, Blender shading splits,
    artist +Crease/-Smooth overrides, surface noise, exact symmetry plane, and concrete
    preset/repair/crease recommendations.
    """
    if obj is None or obj.type != "MESH" or obj.data is None:
        return None
    me = obj.data
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    if n_verts == 0 or n_polys == 0:
        return None

    # Polygon type breakdown (quads / tris / ngons)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    me.polygons.foreach_get("loop_total", loop_totals)
    n_tris = int(np.sum(loop_totals == 3))
    n_quads = int(np.sum(loop_totals == 4))
    n_ngons = int(np.sum(loop_totals > 4))

    # Shading splits (corner normals jump >= 15 deg + sharp_edge + crease_edge)
    shading_splits = 0
    try:
        sharp_attr = me.attributes.get("sharp_edge")
        crease_attr = me.attributes.get("crease_edge")
        sh_flags = np.zeros(len(me.edges), dtype=bool)
        if sharp_attr and sharp_attr.domain == "EDGE" and len(sharp_attr.data) == len(me.edges):
            tmp = np.zeros(len(me.edges), dtype=bool)
            sharp_attr.data.foreach_get("value", tmp)
            sh_flags |= tmp
        if crease_attr and crease_attr.domain == "EDGE" and len(crease_attr.data) == len(me.edges):
            cv = np.zeros(len(me.edges), dtype=np.float32)
            crease_attr.data.foreach_get("value", cv)
            sh_flags |= (cv > 0.2)
        if hasattr(me, "corner_normals") and len(me.corner_normals) == len(me.loops) and len(me.loops) > 0:
            n_l = len(me.loops)
            cn = np.empty(n_l * 3, dtype=np.float32)
            me.corner_normals.foreach_get("vector", cn)
            cn = cn.reshape(n_l, 3)
            l_v = np.empty(n_l, dtype=np.int64)
            l_e = np.empty(n_l, dtype=np.int64)
            me.loops.foreach_get("vertex_index", l_v)
            me.loops.foreach_get("edge_index", l_e)
            keys = l_e * (n_verts + 1) + l_v
            order = np.argsort(keys, kind="mergesort")
            ks = keys[order]
            same = ks[1:] == ks[:-1]
            if np.any(same):
                i0 = order[:-1][same]
                i1 = order[1:][same]
                dots = np.einsum("ij,ij->i", cn[i0], cn[i1])
                split_e = l_e[i0][dots < 0.9659]
                if len(split_e):
                    sh_flags[split_e] = True
        shading_splits = int(sh_flags.sum())
    except Exception:
        shading_splits = 0

    user_creases, user_smooth = count_edge_labels(me)

    # Fast vectorized path for dense meshes (>150k polys) so UI/HUD never stalls building BMesh.
    if n_polys > 150_000:
        V_n = n_verts
        E_n = len(me.edges)
        F_n = n_polys
        co = np.empty(V_n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(V_n, 3)
        bmin = co.min(axis=0)
        bmax = co.max(axis=0)
        ext = bmax - bmin
        diag = float(np.linalg.norm(ext))
        min_ext = float(ext.min()) if diag > 0 else 0.0
        max_ext = float(ext.max()) if diag > 0 else 0.0
        aspect_ratio = float(max_ext / max(min_ext, 1e-12)) if diag > 0 else 1.0
        is_thin_part = bool(diag > 0 and (min_ext / diag) < 0.14)

        n_l = len(me.loops)
        l_e_arr = np.empty(n_l, dtype=np.int64)
        me.loops.foreach_get("edge_index", l_e_arr)
        e_deg = np.bincount(l_e_arr, minlength=E_n)
        holes = int(np.sum(e_deg == 1))
        nonmanifold = int(np.sum(e_deg > 2))
        flat_pct = 0.0
        bevel_ribs = 0
        true_creases = shading_splits
        bevel_edge_indices: set[int] = set()
        true_crease_indices: set[int] = set()
        parts = 1
        surface_noise = 0.0
        sym_axis = "None"
        if V_n >= 12 and diag > 1e-12:
            try:
                from mathutils.kdtree import KDTree
                sample_co = co[np.linspace(0, V_n - 1, 3000, dtype=int)]
                kd = KDTree(len(sample_co))
                for i, p in enumerate(sample_co):
                    kd.insert(p, i)
                kd.balance()
                center = 0.5 * (bmin + bmax)
                best_err = 1e9
                for ax_i, ax_n in enumerate(("X", "Y", "Z")):
                    if ext[ax_i] < 1e-9:
                        continue
                    dists = []
                    for p in sample_co:
                        mp = p.copy()
                        mp[ax_i] = 2.0 * center[ax_i] - p[ax_i]
                        _, _, d = kd.find(mp)
                        dists.append(d)
                    d_arr = np.asarray(dists, dtype=np.float64)
                    p99 = float(np.percentile(d_arr, 99.0))
                    if (p99 / diag) <= 5.5e-3 and (p99 / max(ext[ax_i], 1e-12)) <= 1.2e-2:
                        m_err = float(d_arr.mean() / diag)
                        if m_err < best_err:
                            best_err = m_err
                            sym_axis = ax_n
            except Exception:
                sym_axis = "None"
    else:
        # BMesh topological & geometric deep inspection
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        V_n = len(bm.verts)
        E_n = len(bm.edges)
        F_n = len(bm.faces)

        # Bounding box & aspect ratio
        co = np.array([v.co for v in bm.verts], dtype=np.float64)
        bmin = co.min(axis=0)
        bmax = co.max(axis=0)
        ext = bmax - bmin
        diag = float(np.linalg.norm(ext))
        min_ext = float(ext.min()) if diag > 0 else 0.0
        max_ext = float(ext.max()) if diag > 0 else 0.0
        aspect_ratio = float(max_ext / max(min_ext, 1e-12)) if diag > 0 else 1.0
        is_thin_part = bool(diag > 0 and (min_ext / diag) < 0.14)

        # Topology health + dihedral angle spectrum
        holes = 0
        nonmanifold = 0
        flat_cnt = 0
        gentle_cnt = 0
        mid_edges = []      # 20..52 deg candidates (may be smooth bevel ladder or real chamfer)
        hard52_cnt = 0
        crease_rad = math.radians(float(getattr(settings, "crease_angle", 35.0)))
        raw_sharp_edges = []

        # Precompute face normals & areas
        f_normals = np.array([f.normal for f in bm.faces], dtype=np.float64)
        noise_accum = []

        for e in bm.edges:
            nl = len(e.link_faces)
            if nl == 1:
                holes += 1
            elif nl > 2:
                nonmanifold += 1
            elif nl == 2:
                ang = e.calc_face_angle(0.0)
                deg = math.degrees(ang)
                if deg < 1.5:
                    flat_cnt += 1
                elif deg < 20.0:
                    gentle_cnt += 1
                    noise_accum.append(ang)
                else:
                    if ang >= crease_rad:
                        raw_sharp_edges.append((e, deg))
                    if deg >= 52.0:
                        hard52_cnt += 1
                    else:
                        mid_edges.append((e, deg))

        n_int = max(1, E_n - holes - nonmanifold)
        flat_pct = 100.0 * flat_cnt / n_int

        # Detect smooth multi-segment bevel ladders directly on BMesh!
        bevel_ribs = 0
        true_creases = 0
        bevel_edge_indices: set[int] = set()
        true_crease_indices: set[int] = set()
        for e, deg in raw_sharp_edges:
            if deg >= 52.0:
                true_creases += 1
                true_crease_indices.add(e.index)
                continue
            is_rib = False
            e_dir = e.verts[1].co - e.verts[0].co
            elen = e_dir.length
            if elen > 1e-12:
                e_dir = e_dir / elen
                adj_parallel_bevel = 0
                for f in e.link_faces:
                    for oe in f.edges:
                        if oe == e or len(oe.link_faces) != 2:
                            continue
                        od = oe.verts[1].co - oe.verts[0].co
                        olen = od.length
                        if olen > 1e-12 and abs(e_dir.dot(od / olen)) >= 0.85:
                            oang = math.degrees(oe.calc_face_angle(0.0))
                            if 15.0 <= oang < 52.0:
                                adj_parallel_bevel += 1
                                break
                if adj_parallel_bevel >= 1:
                    is_rib = True
            if is_rib:
                bevel_ribs += 1
                bevel_edge_indices.add(e.index)
            else:
                true_creases += 1
                true_crease_indices.add(e.index)

        # Connected components (BFS over faces)
        visited = [False] * F_n
        parts = 0
        for f in bm.faces:
            if visited[f.index]:
                continue
            parts += 1
            stack = [f]
            visited[f.index] = True
            while stack:
                cur = stack.pop()
                for e in cur.edges:
                    for nf in e.link_faces:
                        if not visited[nf.index]:
                            visited[nf.index] = True
                            stack.append(nf)

        # Surface noise proxy
        surface_noise = float(np.std(noise_accum)) if len(noise_accum) >= 16 else 0.0

        # Exact symmetry probe
        sym_axis = "None"
        if V_n >= 12 and diag > 1e-12:
            try:
                from mathutils.kdtree import KDTree
                sample_co = co if V_n <= 6000 else co[np.linspace(0, V_n - 1, 6000, dtype=int)]
                kd = KDTree(len(sample_co))
                for i, p in enumerate(sample_co):
                    kd.insert(p, i)
                kd.balance()
                center = 0.5 * (bmin + bmax)
                best_err = 1e9
                for ax_i, ax_n in enumerate(("X", "Y", "Z")):
                    if ext[ax_i] < 1e-9:
                        continue
                    dists = []
                    for p in sample_co:
                        mp = p.copy()
                        mp[ax_i] = 2.0 * center[ax_i] - p[ax_i]
                        _, _, d = kd.find(mp)
                        dists.append(d)
                    d_arr = np.asarray(dists, dtype=np.float64)
                    p99 = float(np.percentile(d_arr, 99.0))
                    if (p99 / diag) <= 5.5e-3 and (p99 / max(ext[ax_i], 1e-12)) <= 1.2e-2:
                        m_err = float(d_arr.mean() / diag)
                        if m_err < best_err:
                            best_err = m_err
                            sym_axis = ax_n
            except Exception:
                sym_axis = "None"

        bm.free()

    watertight = (holes == 0 and nonmanifold == 0)
    euler_chi = int(V_n - E_n + F_n)
    genus = int((2 - euler_chi) // 2) if (watertight and parts == 1 and (2 - euler_chi) % 2 == 0) else None

    hard_surface = bool(flat_pct >= 42.0 or (true_creases >= 8 and flat_pct >= 20.0))
    has_bevels = bool(bevel_ribs >= 4)
    is_noisy = bool(surface_noise >= 0.095 and flat_pct < 25.0)
    is_thin_shell = bool(not watertight and holes >= 4 and (holes / max(F_n, 1)) > 0.008 and nonmanifold == 0 and parts <= 20)

    if nonmanifold / max(F_n, 1) > 0.01 or (holes / max(F_n, 1) > 0.05 and parts > 30):
        severity = "broken"
    elif nonmanifold > 0 or holes > 0:
        severity = "messy"
    else:
        severity = "clean"

    # Synthesize classification & actionable strategy
    reasons: list[str] = []
    if severity == "broken" and not is_thin_shell:
        mesh_class = "BROKEN_SOUP"
    elif is_thin_shell and not hard_surface:
        mesh_class = "THIN_SHELL"
    elif is_noisy:
        mesh_class = "NOISY_SCAN"
    elif hard_surface and has_bevels:
        mesh_class = "BEVELED_HARD_SURFACE"
    elif hard_surface:
        mesh_class = "HARD_SURFACE_CAD"
    elif true_creases >= 12:
        mesh_class = "CURVED_HARD_SURFACE"
    else:
        mesh_class = "ORGANIC_SCULPT"

    if is_thin_shell:
        rec_repair = "light"
        reasons.append("Open thin shell -> preserve open sheet")
    elif severity == "broken":
        rec_repair = "sdf" if hard_surface else "alpha_wrap"
        reasons.append(f"Broken topology (NM={nonmanifold}, H={holes}) -> solid rebuild")
    elif is_noisy:
        rec_repair = "denoise"
        reasons.append(f"High scan noise ({surface_noise:.3f}) -> bilateral denoise")
    elif severity == "messy":
        rec_repair = "auto"
        reasons.append(f"Minor defects (H={holes}, NM={nonmanifold}) -> auto-heal")
    else:
        rec_repair = "light"
        reasons.append("Watertight manifold -> light cleanup only")

    if user_creases or user_smooth:
        reasons.append(f"Artist edge labels: +{user_creases} Crease / -{user_smooth} Smooth")

    if shading_splits == 0 and user_creases == 0:
        rec_crease = 42.0 if has_bevels else 35.0
        reasons.append("Smooth-shaded (0 split normals) -> zero false creases")
    elif has_bevels:
        rec_crease = 42.0
        reasons.append(f"{bevel_ribs} bevel ribs smooth-filtered; {true_creases} sharp creases")
    elif hard_surface:
        rec_crease = 30.0
        reasons.append(f"{true_creases} true sharp creases -> exact feature lock")
    else:
        rec_crease = 45.0
        reasons.append("Organic curvature -> smooth quad field flow")

    if sym_axis != "None":
        reasons.append(f"Verified {sym_axis}-axis symmetry -> exact mirrored topology")
    elif is_thin_part:
        reasons.append(f"Asymmetric thin profile ({aspect_ratio:.1f}:1) -> 6D normal guard")

    if mesh_class == "NOISY_SCAN":
        rec_preset = "SCAN_CLEANUP"
    elif mesh_class == "BROKEN_SOUP":
        rec_preset = "HS_SUBD_CLEAN" if hard_surface else "AI_MESH_FIXER"
    elif mesh_class in ("BEVELED_HARD_SURFACE", "HARD_SURFACE_CAD", "CURVED_HARD_SURFACE"):
        rec_preset = "HS_SUBD_CLEAN"
    else:
        rec_preset = "SUBD_BALANCED" if F_n >= 8000 else "GAME_PROP"

    result = {
        "verts": V_n,
        "edges": E_n,
        "faces": F_n,
        "quad_pct": 100.0 * n_quads / max(n_polys, 1),
        "tri_pct": 100.0 * n_tris / max(n_polys, 1),
        "ngon_pct": 100.0 * n_ngons / max(n_polys, 1),
        "euler_chi": euler_chi,
        "genus": genus,
        "parts": parts,
        "holes": holes,
        "nonmanifold": nonmanifold,
        "watertight": watertight,
        "flat_pct": flat_pct,
        "true_creases": true_creases,
        "bevel_ribs": bevel_ribs,
        "shading_splits": shading_splits,
        "user_creases": user_creases,
        "user_smooth": user_smooth,
        "surface_noise": surface_noise,
        "aspect_ratio": aspect_ratio,
        "is_thin_part": is_thin_part,
        "sym_axis": sym_axis,
        "severity": severity,
        "mesh_class": mesh_class,
        "rec_preset": rec_preset,
        "rec_repair": rec_repair,
        "rec_preserve_sharp": bool(hard_surface or shading_splits > 0 or user_creases > 0),
        "rec_crease_angle": rec_crease,
        "reasons": reasons[:5],
        "bevel_edge_indices": bevel_edge_indices,
        "true_crease_indices": true_crease_indices,
    }
    holo_hud.set_analysis_snapshot(obj.name, result)
    return result


# ------------------------------------------- interactive 3D edge picking
def _trace_edge_chain(me, start_edge_idx: int, max_steps: int = 256) -> list[int]:
    """Trace an angle-continuous edge loop / crease chain starting at start_edge_idx."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.edges.ensure_lookup_table()
    if start_edge_idx < 0 or start_edge_idx >= len(bm.edges):
        bm.free()
        return []

    e0 = bm.edges[start_edge_idx]
    visited = {e0.index}
    chain = [e0.index]

    def walk(edge, from_vert):
        cur_e = edge
        cur_v = from_vert
        for _ in range(max_steps):
            # Unit direction entering cur_v
            other_v = cur_e.other_vert(cur_v)
            d_in = cur_v.co - other_v.co
            if d_in.length < 1e-12:
                break
            d_in.normalize()
            best_next = None
            best_dot = 0.68  # ~47 deg max turn along chain
            for cand in cur_v.link_edges:
                if cand.index in visited:
                    continue
                nv = cand.other_vert(cur_v)
                d_out = nv.co - cur_v.co
                if d_out.length < 1e-12:
                    continue
                d_out.normalize()
                dp = d_in.dot(d_out)
                if dp > best_dot:
                    best_dot = dp
                    best_next = (cand, nv)
            if best_next is None:
                break
            ne, nv = best_next
            visited.add(ne.index)
            chain.append(ne.index)
            cur_e, cur_v = ne, nv

    walk(e0, e0.verts[0])
    walk(e0, e0.verts[1])
    bm.free()
    return chain


def _find_view3d_window_under(context, mouse_x: int, mouse_y: int):
    """Locate the VIEW_3D area & WINDOW region containing window-space (mouse_x, mouse_y).

    Crucial when an operator is launched from the N-panel (UI region): context.region stays
    locked to the UI sidebar for the entire modal lifetime, so we MUST resolve the actual
    WINDOW region and region_3d from window-absolute event.mouse_x / event.mouse_y!
    """
    screen = getattr(context, "screen", None)
    if screen is None:
        return None, None, None, 0.0, 0.0
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        space = area.spaces.active
        rv3d = getattr(space, "region_3d", None) if space else None
        if rv3d is None:
            continue
        # Ensure mouse isn't over an overlapping UI/TOOLS/HEADER/TOOL_HEADER region of this area
        blocked = False
        win_reg = None
        for reg in area.regions:
            in_reg = (
                reg.x <= mouse_x < reg.x + reg.width
                and reg.y <= mouse_y < reg.y + reg.height
            )
            if reg.type == "WINDOW":
                if in_reg:
                    win_reg = reg
            elif in_reg and reg.width > 1 and reg.height > 1:
                # Over N-panel (UI), T-panel (TOOLS), Header, or Tool Header
                blocked = True
        if win_reg is not None and not blocked:
            return area, win_reg, rv3d, float(mouse_x - win_reg.x), float(mouse_y - win_reg.y)
    return None, None, None, 0.0, 0.0


def _pick_edge_under_cursor(region, rv3d, obj, mx: float, my: float) -> int | None:
    """Raycast active mesh under WINDOW-local (mx, my) and return closest edge index."""
    if region is None or rv3d is None or obj is None or obj.type != "MESH":
        return None
    coord = (mx, my)
    try:
        ray_orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    except Exception:
        return None

    mw = obj.matrix_world
    mwi = mw.inverted()
    orig_l = mwi @ ray_orig
    dir_l = (mwi.to_3x3() @ ray_dir).normalized()

    me = obj.data
    hit_2d = Vector((mx, my))
    hit, _loc_l, _norm, poly_idx = obj.ray_cast(orig_l, dir_l)

    def _closest_in_edges(edge_indices):
        best_e = None
        best_d2 = 1e30
        for ei in edge_indices:
            e = me.edges[ei]
            p0 = mw @ me.vertices[e.vertices[0]].co
            p1 = mw @ me.vertices[e.vertices[1]].co
            s0 = view3d_utils.location_3d_to_region_2d(region, rv3d, p0)
            s1 = view3d_utils.location_3d_to_region_2d(region, rv3d, p1)
            if s0 is None or s1 is None:
                continue
            ab = s1 - s0
            denom = ab.length_squared
            t = max(0.0, min(1.0, (hit_2d - s0).dot(ab) / denom)) if denom > 1e-9 else 0.0
            proj = s0 + ab * t
            d2 = (hit_2d - proj).length_squared
            if d2 < best_d2:
                best_d2 = d2
                best_e = ei
        return best_e, best_d2

    if hit and 0 <= poly_idx < len(me.polygons):
        poly = me.polygons[poly_idx]
        eids = [me.loops[li].edge_index for li in poly.loop_indices]
        best_e, _ = _closest_in_edges(eids)
        if best_e is not None:
            return best_e

    # Near-miss screen-space fallback (for silhouette edges on meshes <= 20k edges)
    if len(me.edges) <= 20_000:
        best_e, best_d2 = _closest_in_edges(range(len(me.edges)))
        if best_e is not None and best_d2 <= 18.0 * 18.0:
            return best_e

    return None


def _draw_brush_hover():
    segs = _BRUSH_DRAW.get("hover_segs")
    if not segs:
        return
    mode = _BRUSH_DRAW.get("mode", "CREASE")
    col = (
        (1.0, 0.16, 0.55, 1.0) if mode == "CREASE" else
        (0.0, 0.96, 1.0, 1.0) if mode == "SMOOTH" else
        (1.0, 0.78, 0.16, 1.0)
    )
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    try:
        gpu.state.line_width_set(5.0)
        batch = batch_for_shader(shader, "LINES", {"pos": segs})
        shader.bind()
        shader.uniform_float("color", col)
        batch.draw(shader)
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.line_width_set(1.0)


def _start_brush_hover_handler():
    if _BRUSH_DRAW["handler"] is None:
        _BRUSH_DRAW["handler"] = bpy.types.SpaceView3D.draw_handler_add(
            _draw_brush_hover, (), "WINDOW", "POST_VIEW"
        )


def _stop_brush_hover_handler():
    h = _BRUSH_DRAW.get("handler")
    if h is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        except Exception:
            pass
    _BRUSH_DRAW["handler"] = None
    _BRUSH_DRAW["hover_segs"] = []


# ---------------------------------------------------------------- operators
class REMESHER_OT_deep_analyze(bpy.types.Operator):
    bl_idname = "remesher.deep_analyze"
    bl_label = "Deep Analyze Mesh"
    bl_description = (
        "Run deep geometric, topological & bevel-vs-crease analysis on the active mesh, "
        "update the Holographic HUD, and compute optimal remesh recommendations"
    )

    apply_recommended: IntProperty(name="Apply Recommended", default=0, options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and o.data is not None

    def execute(self, context):
        s = context.scene.remesher
        obj = context.active_object
        res = deep_analyze_blender_object(obj, s)
        if not res:
            self.report({"WARNING"}, "Could not analyze active mesh")
            return {"CANCELLED"}

        s.show_holo_hud = True
        if self.apply_recommended:
            try:
                s.preset_id = res["rec_preset"]
            except Exception:
                pass
            s.repair = res["rec_repair"]
            s.preserve_sharp = res["rec_preserve_sharp"]
            s.crease_angle = float(res["rec_crease_angle"])
            self.report(
                {"INFO"},
                f"Applied Auto Strategy: {res['mesh_class']} -> {res['rec_preset']} "
                f"(repair={res['rec_repair']}, crease={res['rec_crease_angle']:.0f}°)",
            )
        else:
            self.report(
                {"INFO"},
                f"Deep Scan [{res['mesh_class']}]: {res['faces']:,}f | "
                f"creases={res['true_creases']} bevels={res['bevel_ribs']} | "
                f"rec={res['rec_preset']}",
            )
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}


class REMESHER_OT_label_edges(bpy.types.Operator):
    bl_idname = "remesher.label_edges"
    bl_label = "Label Selected Edges"
    bl_description = "Mark selected Edit-Mode edges as Force Crease, Force Smooth, or Auto (or clear all in Object Mode)"
    bl_options = {"REGISTER", "UNDO"}

    label: EnumProperty(
        name="Label",
        items=[
            ("CREASE", "Force Crease", "Always keep these edges razor-sharp"),
            ("SMOOTH", "Force Smooth", "Always keep these edges rounded/smooth (never crease)"),
            ("CLEAR", "Clear Label", "Reset to automatic analyzer detection"),
        ],
        default="CREASE",
    )

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and o.data is not None

    def execute(self, context):
        obj = context.active_object
        me = obj.data
        val = 1 if self.label == "CREASE" else (-1 if self.label == "SMOOTH" else 0)

        if obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(me)
            layer = bm.edges.layers.int.get(EDGE_LABEL_ATTR)
            if layer is None:
                layer = bm.edges.layers.int.new(EDGE_LABEL_ATTR)
            cnt = 0
            for e in bm.edges:
                if e.select:
                    e[layer] = val
                    cnt += 1
            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
            if cnt == 0:
                self.report({"WARNING"}, "Select one or more edges in Edit Mode first")
                return {"CANCELLED"}
            self.report({"INFO"}, f"Labeled {cnt} edge(s) as {self.label}")
        else:
            if self.label == "CLEAR":
                write_edge_labels(me, np.zeros(len(me.edges), dtype=np.int32))
                self.report({"INFO"}, f"Cleared all artist edge labels on '{obj.name}'")
            else:
                self.report({"INFO"}, "Enter Edit Mode to label selected edges, or use Interactive Paint Brush")
                return {"CANCELLED"}

        s = context.scene.remesher
        if s.show_overlay and s.overlay_target == obj.name:
            from . import _OVERLAY_STATE
            _OVERLAY_STATE["cache_key"] = None
        if s.show_holo_hud:
            deep_analyze_blender_object(obj, s)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}


class REMESHER_OT_stop_paint(bpy.types.Operator):
    bl_idname = "remesher.stop_paint"
    bl_label = "Done Labeling"
    bl_description = "Exit the interactive Crease / Smooth edge labeler"

    def execute(self, context):
        holo_hud.HUD_STATE["paint_active"] = False
        _stop_brush_hover_handler()
        if context.window:
            context.window.cursor_modal_restore()
        if context.workspace:
            context.workspace.status_text_set(None)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}


class REMESHER_OT_paint_edge_labels(bpy.types.Operator):
    bl_idname = "remesher.paint_edge_labels"
    bl_label = "Interactive Edge Labeler (Crease / Smooth)"
    bl_description = (
        "Hover & click edges right in the 3D Viewport to mark them FORCE CREASE (magenta) "
        "or FORCE SMOOTH (cyan). Hold Shift to flood whole edge loops. [C]=Crease [S]=Smooth [X]=Erase"
    )
    bl_options = {"REGISTER", "UNDO"}

    initial_mode: EnumProperty(
        name="Brush Mode",
        items=[
            ("CREASE", "Force Crease", "Paint sharp creases"),
            ("SMOOTH", "Force Smooth", "Paint smooth rounded edges"),
            ("ERASE", "Eraser", "Clear labels back to Auto"),
        ],
        default="CREASE",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and o.data is not None and context.mode == "OBJECT"

    def invoke(self, context, event):
        # If already painting, simply switch the live brush mode instead of stacking a 2nd modal!
        if holo_hud.HUD_STATE["paint_active"]:
            holo_hud.HUD_STATE["paint_mode"] = self.initial_mode
            _BRUSH_DRAW["mode"] = self.initial_mode
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
            return {"FINISHED"}

        self._obj = context.active_object
        self._mode = self.initial_mode
        self._painting = False
        self._hover_edges: list[int] = []
        self._labels = read_edge_labels(self._obj.data)
        self._dirty = False

        s = context.scene.remesher
        # Remember user's previous overlay/HUD toggles so exiting Label Mode leaves the viewport spotless!
        self._prev_overlay = bool(s.show_overlay)
        self._prev_target = str(s.overlay_target)
        self._prev_hud = bool(s.show_holo_hud)
        s.overlay_target = self._obj.name
        s.show_overlay = True
        holo_hud.ensure_hud_handler()
        deep_analyze_blender_object(self._obj, s)
        c_cnt = int(np.sum(self._labels > 0))
        s_cnt = int(np.sum(self._labels < 0))
        holo_hud.set_paint_state(True, self._mode, False, c_cnt, s_cnt)
        _BRUSH_DRAW["mode"] = self._mode
        _BRUSH_DRAW["active_obj_name"] = self._obj.name
        _start_brush_hover_handler()

        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set(
            "Tessera Edge Labeler | LMB: Paint  Shift+LMB: Loop  [C] Crease  [S] Smooth  [X] Erase  RMB/Enter/Esc: Done"
        )
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _clear_hover(self):
        self._hover_edges = []
        _BRUSH_DRAW["hover_segs"] = []

    def _update_hover(self, context, event) -> bool:
        """Returns True if cursor is inside a 3D Viewport WINDOW region (and not over Holo HUD)."""
        if holo_hud.is_over_panel_event(event):
            self._clear_hover()
            return False
        _area, win_reg, rv3d, mx, my = _find_view3d_window_under(context, event.mouse_x, event.mouse_y)
        if win_reg is None or rv3d is None:
            self._clear_hover()
            return False
        ei = _pick_edge_under_cursor(win_reg, rv3d, self._obj, mx, my)
        if ei is None:
            self._clear_hover()
            return True
        edges = _trace_edge_chain(self._obj.data, ei) if event.shift else [ei]
        self._hover_edges = edges
        me = self._obj.data
        mw = self._obj.matrix_world
        segs = []
        for idx in edges:
            e = me.edges[idx]
            segs.append(tuple(mw @ me.vertices[e.vertices[0]].co))
            segs.append(tuple(mw @ me.vertices[e.vertices[1]].co))
        _BRUSH_DRAW["hover_segs"] = segs
        _BRUSH_DRAW["mode"] = self._mode
        return True

    def _apply_paint(self, context):
        if not self._hover_edges or self._obj is None or self._obj.data is None:
            return
        val = 1 if self._mode == "CREASE" else (-1 if self._mode == "SMOOTH" else 0)
        changed = False
        for idx in self._hover_edges:
            if 0 <= idx < len(self._labels) and self._labels[idx] != val:
                self._labels[idx] = val
                changed = True
        if changed:
            write_edge_labels(self._obj.data, self._labels)
            self._dirty = True
            c_cnt = int(np.sum(self._labels > 0))
            s_cnt = int(np.sum(self._labels < 0))
            holo_hud.set_paint_state(True, self._mode, holo_hud.HUD_STATE["paint_loop"], c_cnt, s_cnt)
            from . import _OVERLAY_STATE
            _OVERLAY_STATE["cache_key"] = None
            deep_analyze_blender_object(self._obj, context.scene.remesher)

    def _finish(self, context):
        _stop_brush_hover_handler()
        holo_hud.set_paint_state(False)
        if context.window:
            context.window.cursor_modal_restore()
        if context.workspace:
            context.workspace.status_text_set(None)
        s = getattr(context.scene, "remesher", None) if context and context.scene else None
        if s is not None:
            # Restore exact pre-paint overlay & HUD state so nothing lingers on the viewport!
            s.overlay_target = getattr(self, "_prev_target", "")
            s.show_overlay = getattr(self, "_prev_overlay", False)
            if not getattr(self, "_prev_hud", False) and not s.show_holo_hud:
                holo_hud.remove_hud_handler()
            elif self._obj and self._obj.data:
                deep_analyze_blender_object(self._obj, s)
        if context.screen:
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
        c_cnt = int(np.sum(self._labels > 0)) if self._labels is not None else 0
        s_cnt = int(np.sum(self._labels < 0)) if self._labels is not None else 0
        self.report({"INFO"}, f"Edge Labels saved: +{c_cnt} Force Crease / -{s_cnt} Force Smooth")
        return {"FINISHED"}

    def modal(self, context, event):
        # Exit cleanly if stopped externally (e.g. "Done Labeling" button or object deleted/mode changed)
        if (not holo_hud.HUD_STATE["paint_active"]
                or self._obj is None
                or self._obj.name not in bpy.data.objects
                or context.mode != "OBJECT"):
            return self._finish(context)

        # Sync mode if switched from N-panel buttons
        self._mode = holo_hud.HUD_STATE["paint_mode"]

        # 1. Allow dragging / collapsing / closing the Holo HUD right inside Paint Mode
        if holo_hud.handle_hud_event(context, event):
            return {"RUNNING_MODAL"}

        # 2. Exit keys work ANYWHERE on screen (never trapped!)
        if event.type in {"ESC", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            return self._finish(context)

        # 3. Brush mode hotkeys
        if event.value == "PRESS" and event.type in {"C", "S", "X"}:
            self._mode = "CREASE" if event.type == "C" else ("SMOOTH" if event.type == "S" else "ERASE")
            _BRUSH_DRAW["mode"] = self._mode
            holo_hud.set_paint_state(
                True, self._mode, bool(event.shift),
                int(np.sum(self._labels > 0)), int(np.sum(self._labels < 0)),
            )
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
            return {"RUNNING_MODAL"}

        # 4. Always pass through Blender viewport navigation
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if (event.alt or event.ctrl or event.oskey) and event.type == "LEFTMOUSE":
            return {"PASS_THROUGH"}

        # 5. Check whether mouse is inside a 3D Viewport WINDOW region
        _area, win_reg, _rv3d, _mx, _my = _find_view3d_window_under(context, event.mouse_x, event.mouse_y)
        in_viewport = (win_reg is not None) and (not holo_hud.is_over_panel_event(event))

        if context.window:
            context.window.cursor_modal_set("PAINT_CROSS" if in_viewport else "DEFAULT")

        # If mouse is outside the 3D Viewport (e.g. N-panel, header, Outliner, Properties),
        # ALWAYS pass events straight through so Blender's UI NEVER freezes!
        if not in_viewport:
            self._clear_hover()
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                self._painting = False
            return {"PASS_THROUGH"}

        # Right-click inside viewport finishes labeling cleanly
        if event.type == "RIGHTMOUSE" and event.value == "PRESS":
            return self._finish(context)

        holo_hud.set_paint_state(
            True, self._mode, bool(event.shift),
            int(np.sum(self._labels > 0)), int(np.sum(self._labels < 0)),
        )

        if event.type in {"MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            self._update_hover(context, event)
            if self._painting:
                self._apply_paint(context)
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
            return {"RUNNING_MODAL"} if self._painting else {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                self._painting = True
                self._update_hover(context, event)
                self._apply_paint(context)
                for area in context.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
                return {"RUNNING_MODAL"}
            elif event.value == "RELEASE":
                self._painting = False
                return {"RUNNING_MODAL"}

        # Never swallow any other keys (numpad views, gizmos, shortcuts, etc.)
        return {"PASS_THROUGH"}


class REMESHER_OT_hud_interact(bpy.types.Operator):
    """Lightweight click-to-drag & header-button handler for the movable Holographic HUD."""
    bl_idname = "remesher.hud_interact"
    bl_label = "Move Holographic HUD"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            return {"PASS_THROUGH"}
        if context.region is None or context.region.type != "WINDOW":
            return {"PASS_THROUGH"}
        if holo_hud.HUD_STATE["area_ptr"] and context.area.as_pointer() != holo_hud.HUD_STATE["area_ptr"]:
            return {"PASS_THROUGH"}
        s = getattr(context.scene, "remesher", None)
        if s is None:
            return {"PASS_THROUGH"}
        show = bool(getattr(s, "show_holo_hud", False)) or holo_hud.HUD_STATE["running"]
        if not show:
            return {"PASS_THROUGH"}
        if not holo_hud.is_over_header_event(event):
            return {"PASS_THROUGH"}
        consumed = holo_hud.handle_hud_event(context, event)
        if not consumed:
            return {"PASS_THROUGH"}
        if holo_hud.HUD_STATE["dragging"]:
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        return {"FINISHED"}

    def modal(self, context, event):
        holo_hud.handle_hud_event(context, event)
        if not holo_hud.HUD_STATE["dragging"]:
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class REMESHER_OT_reset_hud(bpy.types.Operator):
    bl_idname = "remesher.reset_hud"
    bl_label = "Reset HUD Position"
    bl_description = "Reset the Holographic HUD back to the top-left corner of the 3D Viewport"

    def execute(self, context):
        s = context.scene.remesher
        s.hud_x = 24.0
        s.hud_y = -1.0
        s.show_holo_hud = True
        holo_hud.HUD_STATE["collapsed"] = False
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        return {"FINISHED"}
