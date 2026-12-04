"""Draw handlers: vertical top-to-bottom wires & ports, flag bars, cook badges, template wireframes."""

import math
import re

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from .. import cook
from ..trees import ensure_vertical
from . import util

COLORS = {"flag_display": (0.15, 0.55, 1.0), "flag_render": (0.7, 0.3, 0.95), "flag_template": (1.0, 0.35, 0.65),
          "flag_bypass": (1.0, 0.82, 0.1)}
PORT_COLORS = {
    "APR_GeoSocket": (0.70, 0.78, 0.88),
    "APR_DataSocket": (0.95, 0.72, 0.25),
    "APR_ObjSocket": (0.48, 0.85, 0.56),
}

# Live interactive state shared between network.py operators and the draw handlers
DRAG_STATE = {
    "mode": None,        # None | "WIRE" | "CUT"
    "tree_ptr": 0,
    "from_node": "",
    "is_output": True,
    "sock_index": 0,
    "sock_type": "",
    "cursor": (0.0, 0.0),
    "snap": None,        # (node_name, is_output, index) | None
    "cut_start": (0.0, 0.0),
    "cut_end": (0.0, 0.0),
    "cut_links": set(),  # set of link.as_pointer()
    "drop_link": None,   # link.as_pointer() highlighted while dragging a node over a wire
    "hover": None,       # (tree_ptr, node_name, is_output, index) | None
    "hover_node": None,  # (tree_ptr, node_name) | None
    "hover_since": 0.0,
    "pending_wire": None,# (tree_ptr, node_name, is_output, index, sock_type, loc) | None
}

_handles = []
_batches = {}
_LAST_ACTIVE = {}
_RING = [(math.cos(i * math.tau / 14), math.sin(i * math.tau / 14)) for i in range(14)]


def _draw_tris(shader, by_color):
    for col, verts in by_color.items():
        if verts:
            b = batch_for_shader(shader, "TRIS", {"pos": verts})
            shader.uniform_float("color", col)
            b.draw(shader)


def _add_rect(by_color, x0, y0, x1, y1, col):
    by_color.setdefault(col, []).extend([(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)])


def _add_disk(by_color, cx, cy, r, col):
    v = by_color.setdefault(col, [])
    n = len(_RING)
    for i in range(n):
        ax, ay = _RING[i]
        bx, by = _RING[(i + 1) % n]
        v.extend([(cx, cy), (cx + ax * r, cy + ay * r), (cx + bx * r, cy + by * r)])


def _add_pill(by_color, cx, cy, hw, hh, col):
    _add_rect(by_color, cx - hw, cy - hh, cx + hw, cy + hh, col)
    _add_disk(by_color, cx - hw, cy, hh, col)
    _add_disk(by_color, cx + hw, cy, hh, col)


def _draw_lines(shader, by_style):
    for (col, width), verts in by_style.items():
        if verts:
            gpu.state.line_width_set(width)
            b = batch_for_shader(shader, "LINES", {"pos": verts})
            shader.uniform_float("color", col)
            b.draw(shader)
    gpu.state.line_width_set(1.0)


def _add_polyline(by_style, pts, col, width):
    v = by_style.setdefault((col, width), [])
    for i in range(len(pts) - 1):
        v.append(pts[i])
        v.append(pts[i + 1])


_CH_RE = re.compile(r"""\bch(?:f|i|s|v|ramp)?\s*\(\s*["']([^"']+)["']""")


def expression_dependencies(tree):
    """Return list of (src_node, dst_node) pairs in `tree` linked by ch()/chramp() references."""
    if tree is None:
        return []
    pairs = []
    seen = set()
    for dst in tree.nodes:
        if not hasattr(dst, "exprs"):
            continue
        texts = [e.text for e in dst.exprs if e.enabled and e.text]
        if getattr(dst, "snippet", ""):
            texts.append(dst.snippet)
        for txt in texts:
            for m in _CH_RE.finditer(txt):
                path = m.group(1)
                if "/" not in path:
                    continue
                src, _ = cook.resolve_parm(dst, path)
                if src is not None and src != dst and src.id_data == tree:
                    key = (src.name, dst.name)
                    if key not in seen:
                        seen.add(key)
                        pairs.append((src, dst))
    return pairs


def _add_dashed(by_style, pts, col, width):
    v = by_style.setdefault((col, width), [])
    for i in range(0, len(pts) - 1, 2):
        v.append(pts[i])
        v.append(pts[i + 1])


# --------------------------------------------------------------------- PRE_VIEW: vertical wires & expression deps behind nodes
def draw_wires_pre():
    ctx = bpy.context
    sp = util.apr_editor(ctx)
    if sp is None:
        return
    tree = sp.edit_tree
    ensure_vertical(tree)
    deps = expression_dependencies(tree) if getattr(ctx.scene, "apr_show_dep_lines", True) else ()
    if not len(tree.links) and not deps:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    s = util.scale()
    cut_set = DRAG_STATE["cut_links"] if DRAG_STATE["mode"] == "CUT" else ()
    drop_ptr = DRAG_STATE.get("drop_link")
    lines = {}
    for l in tree.links:
        if not cook.link_ok(l):
            continue
        ax, ay, bx, by = util.link_endpoints_view(l)
        pts = util.wire_bezier_points(ax, ay, bx, by, unit=s, steps=20)
        sock_id = l.from_socket.bl_idname
        is_data = sock_id == "APR_DataSocket"
        is_obj = sock_id == "APR_ObjSocket"
        if l.as_pointer() in cut_set:
            col = (1.0, 0.22, 0.18, 1.0)
            w = 3.2
        elif drop_ptr is not None and l.as_pointer() == drop_ptr:
            col = (0.20, 0.96, 0.72, 1.0)
            w = 4.0
        elif l.from_node.select or l.to_node.select:
            col = ((1.0, 0.85, 0.42, 0.96) if is_data else
                   ((0.62, 0.96, 0.68, 0.96) if is_obj else (0.86, 0.93, 1.0, 0.96)))
            w = 2.6
        else:
            col = ((0.86, 0.64, 0.28, 0.78) if is_data else
                   ((0.46, 0.82, 0.54, 0.80) if is_obj else (0.64, 0.70, 0.78, 0.78)))
            w = 2.0
        _add_polyline(lines, pts, col, w)
    # Dashed purple dependency lines for ch("../node/parm") references
    for src, dst in deps:
        sx0, sy0, sx1, sy1 = util.node_rect_view(src)
        dx0, dy0, dx1, dy1 = util.node_rect_view(dst)
        ax, ay = (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5
        bx, by = (dx0 + dx1) * 0.5, (dy0 + dy1) * 0.5
        mx = (ax + bx) * 0.5 + (38.0 * s if bx >= ax else -38.0 * s)
        my = (ay + by) * 0.5
        pts = []
        steps = 26
        for i in range(steps + 1):
            t = i / steps
            u = 1.0 - t
            pts.append((u * u * ax + 2 * u * t * mx + t * t * bx,
                        u * u * ay + 2 * u * t * my + t * t * by))
        hi = src.select or dst.select
        col = (0.88, 0.48, 1.0, 0.88 if hi else 0.36)
        _add_dashed(lines, pts, col, 2.0 if hi else 1.4)
    _draw_lines(shader, lines)
    gpu.state.blend_set("NONE")


# --------------------------------------------------------------------- POST_PIXEL: ports, flags, badges, live drag
def draw_network():
    ctx = bpy.context
    sp = util.apr_editor(ctx)
    region = ctx.region
    if sp is None or region is None:
        return
    tree = sp.edit_tree
    tptr = tree.as_pointer()
    act = tree.nodes.active
    key = (tptr, act.as_pointer() if act else 0)
    if _LAST_ACTIVE.get("key") != key:
        _LAST_ACTIVE["key"] = key
        _LAST_ACTIVE["tree"] = tree.name
        for w in ctx.window_manager.windows:
            for a in w.screen.areas:
                if a.type == "PROPERTIES":
                    a.tag_redraw()

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    tris = {}
    lines = {}
    texts = []
    tooltips = []
    s = util.scale()
    z = util.view_zoom(region)
    pr = util.PORT_R * s * z
    mhw = util.MULTI_HW * s * z
    hover = DRAG_STATE["hover"]
    snap = DRAG_STATE["snap"] if DRAG_STATE["mode"] == "WIRE" and DRAG_STATE["tree_ptr"] == tptr else None

    rects = {n.name: util.node_rect_region(region, n) for n in tree.nodes if hasattr(n, "CONTEXTS")}

    for n in tree.nodes:
        if not hasattr(n, "CONTEXTS") or n.bl_idname == "APR_UI_note":
            continue
        zones = util.flag_zones(region, n)
        for f, (x0, y0, x1, y1) in zones.items():
            c = COLORS[f]
            on = getattr(n, f, False)
            _add_rect(tris, x0 + 1, y0 + 1, x1 - 1, y1 - 1, (c[0], c[1], c[2], 0.95 if on else 0.16))

        x0, y0, x1, y1 = rects[n.name]
        right_edge = max((zbox[2] for zbox in zones.values()), default=x1)
        e = cook.entry(n)

        # Display flag accent bar along the left inside edge of the right flags / bottom
        if getattr(n, "flag_display", False) and "SCENE" not in n.CONTEXTS:
            c = COLORS["flag_display"]
            _add_rect(tris, x0 - 1, y0 - 2.5 * s * z, x1 + 1, y0, (c[0], c[1], c[2], 0.9))

        # Top input ports & bottom output ports
        for is_out, coll in ((False, n.inputs), (True, n.outputs)):
            for idx, sock in enumerate(coll):
                px, py = util.port_pos_region(region, n, is_out, idx)
                base = PORT_COLORS.get(sock.bl_idname, (0.72, 0.78, 0.86))
                is_hov = hover == (tptr, n.name, is_out, idx)
                is_snap = snap == (n.name, is_out, idx)
                linked = sock.is_linked
                if is_snap:
                    fill = (0.35, 0.92, 1.0, 1.0)
                    rim = (1.0, 1.0, 1.0, 1.0)
                    rr = pr * 1.35
                elif is_hov:
                    fill = (1.0, 0.92, 0.55, 1.0)
                    rim = (0.12, 0.12, 0.14, 1.0)
                    rr = pr * 1.25
                elif linked:
                    fill = (min(1.0, base[0] + 0.18), min(1.0, base[1] + 0.18), min(1.0, base[2] + 0.14), 1.0)
                    rim = (0.10, 0.11, 0.13, 0.95)
                    rr = pr
                else:
                    fill = (base[0] * 0.75, base[1] * 0.75, base[2] * 0.75, 0.92)
                    rim = (0.10, 0.11, 0.13, 0.95)
                    rr = pr * 0.92

                if not is_out and getattr(sock, "is_multi_input", False):
                    hh = rr * 0.78
                    _add_pill(tris, px, py, mhw + 1.5 * s * z, hh + 1.5 * s * z, rim)
                    _add_pill(tris, px, py, mhw, hh, fill)
                else:
                    _add_disk(tris, px, py, rr + 1.6 * s * z, rim)
                    _add_disk(tris, px, py, rr, fill)

                if is_hov or is_snap:
                    prefix = f"{idx + 1}: " if (not is_out and len(coll) > 1) else ""
                    suffix = " (multi)" if (not is_out and getattr(sock, "is_multi_input", False)) else ""
                    label = f"{prefix}{sock.name}{suffix}"
                    ty = py + (12 * s if not is_out else -22 * s)
                    tooltips.append((px, ty, label))

        # Compact visual dot for APR_GEO_dot / APR_DYN_dot
        if n.bl_idname in ("APR_GEO_dot", "APR_DYN_dot"):
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            dr = max(7.0 * s * z, 5.0 * s)
            _add_disk(tris, cx, cy, dr + 2.0, (0.95, 0.97, 1.0, 0.95) if n.select else (0.12, 0.14, 0.18, 0.95))
            _add_disk(tris, cx, cy, dr, (0.35, 0.78, 1.0, 0.98) if n.select else (0.64, 0.72, 0.82, 0.95))

        # Cook badge / error / Performance Monitor heat pill placed cleanly to the right of flags
        tx = right_edge + 7 * s
        mid_y = (y0 + y1) * 0.5 - 4 * s
        show_perf = getattr(ctx.scene, "apr_show_perf", False)
        if e is not None:
            if e.error:
                _add_rect(tris, x0, y0 - 3 * s, x1, y0, (1.0, 0.15, 0.1, 0.95))
                texts.append((tx, mid_y, e.error.splitlines()[0][:55], (1.0, 0.45, 0.4, 1.0)))
            elif show_perf and e.geo is not None:
                ms = float(e.ms)
                if ms >= 150.0:
                    pcol = (0.92, 0.18, 0.16, 0.94)
                elif ms >= 30.0:
                    pcol = (0.94, 0.50, 0.14, 0.94)
                elif ms >= 5.0:
                    pcol = (0.86, 0.74, 0.16, 0.92)
                else:
                    pcol = (0.20, 0.68, 0.36, 0.90)
                lbl = f"{ms:.1f} ms"
                blf.size(0, 10 * s)
                pw, ph = blf.dimensions(0, lbl)
                _add_rect(tris, tx - 4 * s, mid_y - 3 * s, tx + pw + 5 * s, mid_y + ph + 3 * s, pcol)
                texts.append((tx, mid_y, lbl, (0.05, 0.06, 0.08, 1.0)))
            elif e.geo is not None and z >= 0.55 and n.bl_idname not in ("APR_GEO_dot", "APR_DYN_dot"):
                blocked = any(nm != n.name and rx0 < tx + 75 * s and rx1 > tx - 12 * s and ry0 < y1 and ry1 > y0
                              for nm, (rx0, ry0, rx1, ry1) in rects.items())
                if not blocked or n.select:
                    g = e.geo
                    if g.nvolumes and not g.npoints:
                        v0 = next(iter(g.volumes.values()))
                        t = f"{v0.active_voxels:,} vox · {e.ms:.1f}ms"
                    elif g.npacked and not g.npoints:
                        t = f"{g.npacked:,} packed · {e.ms:.1f}ms"
                    else:
                        t = f"{g.npoints:,}p · {e.ms:.1f}ms" if not n.select else f"{g.npoints:,} pts  {g.nprims:,} prims  ({e.ms:.1f} ms)"
                    texts.append((tx, mid_y, t, (0.72, 0.76, 0.82, 0.85 if n.select else 0.65)))
        if n.comment:
            texts.append((tx, y1 - 10 * s, n.comment[:50], (0.95, 0.9, 0.55, 1.0)))

    # Live dragging wire preview
    if DRAG_STATE["mode"] == "WIRE" and DRAG_STATE["tree_ptr"] == tptr:
        fn = tree.nodes.get(DRAG_STATE["from_node"])
        if fn is not None:
            fx, fy = util.port_pos_region(region, fn, DRAG_STATE["is_output"], DRAG_STATE["sock_index"])
            if snap is not None and tree.nodes.get(snap[0]) is not None:
                tx, ty = util.port_pos_region(region, tree.nodes[snap[0]], snap[1], snap[2])
                col = (0.35, 0.92, 1.0, 1.0)
            else:
                tx, ty = DRAG_STATE["cursor"]
                col = (1.0, 0.86, 0.35, 0.95)
            if DRAG_STATE["is_output"]:
                pts = util.wire_bezier_points(fx, fy, tx, ty, unit=s * z, steps=20)
            else:
                pts = util.wire_bezier_points(tx, ty, fx, fy, unit=s * z, steps=20)
            _add_polyline(lines, pts, col, 2.8)
            _add_disk(tris, tx, ty, pr * 0.9, col)

    # Live Y-knife cut line
    if DRAG_STATE["mode"] == "CUT" and DRAG_STATE["tree_ptr"] == tptr:
        a = DRAG_STATE["cut_start"]
        b = DRAG_STATE["cut_end"]
        _add_polyline(lines, [a, b], (1.0, 0.22, 0.18, 0.95), 2.4)
        _add_disk(tris, a[0], a[1], 3.5 * s, (1.0, 0.35, 0.3, 0.95))
        _add_disk(tris, b[0], b[1], 3.5 * s, (1.0, 0.35, 0.3, 0.95))

    # Port tooltip pill backgrounds
    font = 0
    blf.size(font, 10.5 * s)
    tip_draws = []
    for px, ty, label in tooltips:
        tw, th = blf.dimensions(font, label)
        bx0 = px - tw * 0.5 - 6 * s
        by0 = ty - 3 * s
        _add_rect(tris, bx0, by0, bx0 + tw + 12 * s, by0 + th + 7 * s, (0.08, 0.09, 0.11, 0.92))
        tip_draws.append((bx0 + 6 * s, by0 + 3.5 * s, label))

    # Floating Node Helper Popup Card on canvas hover
    card_draws = []
    hnode = DRAG_STATE.get("hover_node")
    if (hnode is not None and hnode[0] == tptr and DRAG_STATE["mode"] is None and hover is None
            and getattr(ctx.scene, "apr_node_tooltips", True)):
        import textwrap, time
        if time.perf_counter() - DRAG_STATE.get("hover_since", 0.0) >= 0.28:
            hn = tree.nodes.get(hnode[1])
            if hn is not None and hn.name in rects:
                nx0, ny0, nx1, ny1 = rects[hn.name]
                doc = " ".join((type(hn).__doc__ or "").split())
                cat = getattr(hn, "CATEGORY", "Node")
                title = f"{hn.bl_label}  ·  {cat}"
                body_lines = textwrap.wrap(doc, width=44)[:3] if doc else []
                ins = [x[0] if isinstance(x, tuple) else x for x in getattr(hn, "INPUTS", ())]
                hint = ("In: " + ", ".join(ins)) if ins else "Generator (no inputs)"
                if getattr(hn, "CHILD", None):
                    hint += "  ·  I: Dive Inside"
                else:
                    hint += "  ·  F1: Full Help"
                blf.size(font, 10.5 * s)
                all_lines = [(title, (0.55, 0.84, 1.0, 1.0))] + [(ln, (0.90, 0.92, 0.95, 0.96)) for ln in body_lines] + [
                    (hint, (0.64, 0.70, 0.78, 0.90))
                ]
                pad_x, pad_y, lh = 10 * s, 8 * s, 15 * s
                cw = max(blf.dimensions(font, t)[0] for t, _ in all_lines) + pad_x * 2
                ch = len(all_lines) * lh + pad_y * 2
                # Position cleanly below the node (or above if near bottom edge), clamped inside region
                cx0 = max(10 * s, min((nx0 + nx1) * 0.5 - cw * 0.5, region.width - cw - 10 * s))
                cy1 = ny0 - 12 * s
                if cy1 - ch < 12 * s:
                    cy1 = ny1 + ch + 14 * s
                cy0 = cy1 - ch
                _add_rect(tris, cx0 - 1.5, cy0 - 1.5, cx0 + cw + 1.5, cy1 + 1.5, (0.28, 0.48, 0.72, 0.85))
                _add_rect(tris, cx0, cy0, cx0 + cw, cy1, (0.09, 0.10, 0.13, 0.95))
                _add_rect(tris, cx0, cy1 - 2.5 * s, cx0 + cw, cy1, (0.22, 0.60, 0.98, 0.95))
                for idx_l, (t, col) in enumerate(all_lines):
                    card_draws.append((cx0 + pad_x, cy1 - pad_y - (idx_l + 1) * lh + 3 * s, t, col))

    _draw_tris(shader, tris)
    _draw_lines(shader, lines)

    # Draw node badges & tooltips
    blf.size(font, 10 * s)
    for x, y, t, col in texts:
        blf.color(font, *col)
        blf.position(font, x, y, 0)
        blf.draw(font, t)

    blf.size(font, 10.5 * s)
    blf.color(font, 0.96, 0.96, 0.98, 1.0)
    for x, y, label in tip_draws:
        blf.position(font, x, y, 0)
        blf.draw(font, label)

    if card_draws:
        blf.size(font, 10.5 * s)
        for x, y, t, col in card_draws:
            blf.color(font, *col)
            blf.position(font, x, y, 0)
            blf.draw(font, t)

    # Top-left HUD
    blf.size(font, 13 * s)
    blf.color(font, 0.85, 0.85, 0.85, 0.9)
    hud = f"{tree.apr_path}    [{tree.apr_context}]"
    blf.position(font, 12 * s, region.height - 24 * s, 0)
    blf.draw(font, hud)
    tw, _ = blf.dimensions(font, hud)
    hud_x = 12 * s + tw + 16 * s
    if cook.STATE.get("cooking"):
        pct = int(cook.STATE.get("progress", 0.0) * 100)
        aname = cook.STATE.get("active_node", "")
        blf.color(font, 0.35, 0.85, 1.0, 0.98)
        blf.position(font, hud_x, region.height - 24 * s, 0)
        blf.draw(font, f"[COOKING {pct}%: {aname}]")
    elif not cook.STATE["auto_cook"]:
        blf.color(font, 1.0, 0.62, 0.2, 0.95)
        blf.position(font, hud_x, region.height - 24 * s, 0)
        blf.draw(font, "[MANUAL COOK — stale]" if cook.STATE["dirty"] else "[MANUAL COOK]")
    elif getattr(ctx.scene, "apr_show_perf", False):
        blf.color(font, 0.45, 0.92, 0.60, 0.92)
        blf.position(font, hud_x, region.height - 24 * s, 0)
        blf.draw(font, f"[PERF: {cook.STATE.get('total_ms', 0.0):.1f} ms]")

    gpu.state.blend_set("NONE")


def _template_batch(shader, key, g, M):
    b = _batches.get(key)
    if b is None:
        e = g.edges()
        if not len(e):
            return None
        P = g.P @ np.asarray(M)[:3, :3].T + np.asarray(M)[:3, 3]
        b = batch_for_shader(shader, "LINES", {"pos": P.astype(np.float32)}, indices=e.astype(np.int32))
        if len(_batches) > 64:
            _batches.clear()
        _batches[key] = b
    return b


# --------------------------------------------------------------------- Viewport Visualizers (Attribute / Vector / Group)
_PALETTES = {
    "VIRIDIS": np.array([[0.267, 0.005, 0.329], [0.230, 0.322, 0.546], [0.128, 0.566, 0.551],
                         [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]], np.float32),
    "INFERNO": np.array([[0.001, 0.000, 0.014], [0.342, 0.062, 0.429], [0.735, 0.216, 0.330],
                         [0.978, 0.557, 0.035], [0.988, 0.998, 0.645]], np.float32),
    "TURBO": np.array([[0.190, 0.072, 0.232], [0.180, 0.520, 0.960], [0.160, 0.860, 0.480],
                       [0.940, 0.780, 0.140], [0.850, 0.140, 0.080]], np.float32),
    "GRAY": np.array([[0.08, 0.08, 0.08], [0.96, 0.96, 0.96]], np.float32),
}


def _map_palette(t, palette="VIRIDIS"):
    stops = _PALETTES.get(palette, _PALETTES["VIRIDIS"])
    k = len(stops) - 1
    u = np.clip(np.asarray(t, np.float32), 0.0, 1.0) * k
    i0 = np.minimum(u.astype(np.int32), k - 1)
    f = (u - i0)[:, None]
    rgb = stops[i0] * (1.0 - f) + stops[i0 + 1] * f
    return np.concatenate([rgb, np.ones((len(rgb), 1), np.float32)], axis=1)


def _iter_visible_geos():
    for t in cook.obj_trees():
        for n in t.nodes:
            if n.bl_idname != "APR_SCN_geo" or not getattr(n, "flag_display", False) or n.child is None:
                continue
            ob = getattr(n, "out_object", None)
            if ob is None:
                continue
            try:
                if not ob.visible_get():
                    continue
                M = np.asarray(ob.matrix_world, np.float64)
            except ReferenceError:
                continue
            dn = cook.display_node(n.child)
            e = cook.entry(dn) if dn is not None else None
            if e is not None and e.geo is not None:
                yield e.geo, M


def visualizer_data(scene):
    """Build GPU-ready arrays for the active viewport visualizer mode (also used by headless tests)."""
    mode = getattr(scene, "apr_vis_mode", "OFF")
    if mode == "OFF":
        return None
    cls = getattr(scene, "apr_vis_class", "point")
    attr = (getattr(scene, "apr_vis_attr", "") or "").strip()
    scale = float(getattr(scene, "apr_vis_scale", 0.35))
    palette = getattr(scene, "apr_vis_palette", "VIRIDIS")
    gname = (getattr(scene, "apr_vis_group", "") or "").strip()

    if mode == "ATTR" and attr:
        pts_all, vals_all = [], []
        for g, M in _iter_visible_geos():
            c = cls
            a = g.attrs(c).get(attr)
            if a is None:
                c = "prim" if cls == "point" else "point"
                a = g.attrs(c).get(attr)
            if a is None:
                continue
            pos = g.P if c == "point" else g.prim_centers()
            if not len(pos):
                continue
            if c == "point" and g.nprims:
                pos = pos + g.point_normals() * 0.004
            P = (pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
            arr = np.asarray(a)
            if arr.dtype == object:
                _, v = np.unique(arr.astype(str), return_inverse=True)
                v = v.astype(np.float64)
            else:
                arr = arr.astype(np.float64)
                v = np.linalg.norm(arr, axis=1) if arr.ndim == 2 else arr
            pts_all.append(P)
            vals_all.append(v)
        if not pts_all:
            return None
        P = np.concatenate(pts_all, axis=0)
        V = np.concatenate(vals_all, axis=0)
        vmin, vmax = float(V.min()), float(V.max())
        t = (V - vmin) / (vmax - vmin) if vmax > vmin + 1e-12 else np.full(len(V), 0.5)
        return {"mode": "ATTR", "pos": P, "col": _map_palette(t, palette), "min": vmin, "max": vmax, "attr": attr}

    if mode == "VEC" and attr:
        segs = []
        for g, M in _iter_visible_geos():
            c = cls
            a = g.attrs(c).get(attr)
            if a is None and attr == "N" and g.npoints:
                a = g.point_normals()
                c = "point"
            if a is None:
                c = "prim" if cls == "point" else "point"
                a = g.attrs(c).get(attr)
            if a is None:
                continue
            arr = np.asarray(a, np.float64)
            if arr.ndim != 2 or arr.shape[1] < 3:
                continue
            pos = g.P if c == "point" else g.prim_centers()
            if not len(pos):
                continue
            step = max(1, len(pos) // 4000)
            p0 = pos[::step].astype(np.float64) @ M[:3, :3].T + M[:3, 3]
            vec = arr[::step, :3] @ M[:3, :3].T
            p1 = p0 + vec * scale
            out = np.empty((len(p0) * 2, 3), np.float32)
            out[0::2] = p0
            out[1::2] = p1
            segs.append(out)
        if not segs:
            return None
        return {"mode": "VEC", "lines": np.concatenate(segs, axis=0), "attr": attr}

    if mode == "GROUP" and gname:
        from ..geo import parse_group
        pts_all = []
        for g, M in _iter_visible_geos():
            if not g.count(cls):
                continue
            try:
                mask = parse_group(g, gname, cls)
            except Exception:
                continue
            if not mask.any():
                continue
            pos = (g.P if cls == "point" else g.prim_centers())[mask]
            if cls == "point" and g.nprims:
                pos = pos + g.point_normals()[mask] * 0.005
            pts_all.append((pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
        if not pts_all:
            return None
        return {"mode": "GROUP", "pos": np.concatenate(pts_all, axis=0), "group": gname}
    return None


def draw_viewport():
    sc = bpy.context.scene
    if cook.TEMPLATES:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")
        shader.uniform_float("color", (1.0, 0.35, 0.65, 0.55))
        for M, g, key in cook.TEMPLATES:
            b = _template_batch(shader, (key, tuple(np.round(np.asarray(M).reshape(-1), 6))), g, M)
            if b is not None:
                b.draw(shader)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")

    vis = visualizer_data(sc)
    if vis is None:
        return
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    if vis["mode"] == "ATTR":
        sh = gpu.shader.from_builtin("SMOOTH_COLOR")
        gpu.state.point_size_set(6.0 * util.scale())
        b = batch_for_shader(sh, "POINTS", {"pos": vis["pos"], "color": vis["col"]})
        b.draw(sh)
        gpu.state.point_size_set(1.0)
    elif vis["mode"] == "VEC":
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.line_width_set(1.6)
        sh.uniform_float("color", (0.18, 0.88, 1.0, 0.92))
        b = batch_for_shader(sh, "LINES", {"pos": vis["lines"]})
        b.draw(sh)
        gpu.state.line_width_set(1.0)
    elif vis["mode"] == "GROUP":
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.point_size_set(7.5 * util.scale())
        sh.uniform_float("color", (1.0, 0.52, 0.08, 0.95))
        b = batch_for_shader(sh, "POINTS", {"pos": vis["pos"]})
        b.draw(sh)
        gpu.state.point_size_set(1.0)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def draw_point_numbers():
    sc = bpy.context.scene
    region, rv3d = bpy.context.region, bpy.context.region_data
    s = util.scale()
    # Visualizer HUD legend in top-left of 3D viewport
    vis = visualizer_data(sc)
    if vis is not None and region is not None:
        font = 0
        blf.size(font, 11 * s)
        blf.color(font, 0.92, 0.95, 1.0, 0.92)
        if vis["mode"] == "ATTR":
            txt = f"Visualizer: @{vis['attr']}  [{vis['min']:.3g} .. {vis['max']:.3g}]"
        elif vis["mode"] == "VEC":
            txt = f"Vectors: @{vis['attr']}  ({len(vis['lines']) // 2:,})"
        else:
            txt = f"Group: {vis['group']}  ({len(vis['pos']):,} elems)"
        blf.position(font, 18 * s, 26 * s, 0)
        blf.draw(font, txt)
    if not getattr(sc, "apr_point_numbers", False):
        return
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    if rv3d is None:
        return
    font = 0
    blf.size(font, 11 * s)
    blf.color(font, 0.9, 0.9, 0.3, 1.0)
    for t in cook.obj_trees():
        for n in t.nodes:
            ob = getattr(n, "out_object", None)
            if ob is None or not ob.visible_get():
                continue
            vs = ob.data.vertices
            M = ob.matrix_world
            for i, v in enumerate(vs[:2000]):
                p = location_3d_to_region_2d(region, rv3d, M @ v.co)
                if p is not None:
                    blf.position(font, p.x + 3, p.y + 3, 0)
                    blf.draw(font, str(i))


_VIS_PROPS = (
    "apr_point_numbers", "apr_vis_mode", "apr_vis_attr", "apr_vis_class",
    "apr_vis_palette", "apr_vis_scale", "apr_vis_group", "apr_show_dep_lines", "apr_node_tooltips",
)


def register():
    bpy.types.Scene.apr_node_tooltips = bpy.props.BoolProperty(
        name="Node Help Popups", default=True,
        description="Show floating helper popups explaining what a node does when hovering over it in the network")
    bpy.types.Scene.apr_show_dep_lines = bpy.props.BoolProperty(
        name="Dependency Lines", default=True,
        description="Draw dashed purple dependency arcs for ch() parameter references")
    bpy.types.Scene.apr_point_numbers = bpy.props.BoolProperty(
        name="Point Numbers", description="Show point numbers of procedural output")
    bpy.types.Scene.apr_vis_mode = bpy.props.EnumProperty(
        name="Visualizer",
        description="3D Viewport attribute/group visualizer overlay mode",
        items=[("OFF", "Off", ""), ("ATTR", "Attribute Heatmap", "Color points/prims by attribute"),
               ("VEC", "Vector Arrows", "Draw 3D vector attribute arrows (N, v, up...)"),
               ("GROUP", "Group Highlight", "Highlight points/prims matching a group pattern")],
        default="OFF",
    )
    bpy.types.Scene.apr_vis_attr = bpy.props.StringProperty(
        name="Attribute", default="N", description="Attribute name to visualize (e.g. N, v, Cd, density, curvature)")
    bpy.types.Scene.apr_vis_class = bpy.props.EnumProperty(
        name="Class", description="Inspect Point or Primitive attributes",
        items=[("point", "Point", ""), ("prim", "Primitive", "")], default="point")
    bpy.types.Scene.apr_vis_palette = bpy.props.EnumProperty(
        name="Palette",
        description="Color ramp palette used to shade scalar attribute heatmaps",
        items=[("VIRIDIS", "Viridis", ""), ("INFERNO", "Inferno", ""), ("TURBO", "Turbo", ""), ("GRAY", "Grayscale", "")],
        default="VIRIDIS",
    )
    bpy.types.Scene.apr_vis_scale = bpy.props.FloatProperty(
        name="Arrow Scale", default=0.35, min=0.01, soft_max=5.0,
        description="Length multiplier for 3D vector arrows (N, v, up, etc.)")
    bpy.types.Scene.apr_vis_group = bpy.props.StringProperty(
        name="Group", default="", description="Group name or pattern to highlight")
    if bpy.app.background:
        return
    _handles.append((bpy.types.SpaceNodeEditor,
                     bpy.types.SpaceNodeEditor.draw_handler_add(draw_wires_pre, (), "WINDOW", "PRE_VIEW")))
    _handles.append((bpy.types.SpaceNodeEditor,
                     bpy.types.SpaceNodeEditor.draw_handler_add(draw_network, (), "WINDOW", "POST_PIXEL")))
    _handles.append((bpy.types.SpaceView3D,
                     bpy.types.SpaceView3D.draw_handler_add(draw_viewport, (), "WINDOW", "POST_VIEW")))
    _handles.append((bpy.types.SpaceView3D,
                     bpy.types.SpaceView3D.draw_handler_add(draw_point_numbers, (), "WINDOW", "POST_PIXEL")))


def unregister():
    for space, h in _handles:
        try:
            space.draw_handler_remove(h, "WINDOW")
        except Exception:
            pass
    _handles.clear()
    _batches.clear()
    for p in _VIS_PROPS:
        try:
            delattr(bpy.types.Scene, p)
        except AttributeError:
            pass
