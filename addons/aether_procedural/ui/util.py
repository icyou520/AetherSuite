"""Network-editor geometry helpers: node rectangles, top/bottom ports, vertical wire curves, hit testing."""

import math

import bpy

from ..trees import TREE

FLAG_W = 11     # px, width of one flag button drawn beside a node
PORT_R = 5.5    # px, radius of a top/bottom port dot at 100% zoom
PORT_HIT = 14.0 # px, hit/snap radius around a port
MULTI_HW = 24.0 # px, half-width of a wide multi-input bar at 100% zoom


def scale():
    """Effective UI scale (already includes the Retina pixel size); node dimensions are pre-multiplied by it."""
    return bpy.context.preferences.system.ui_scale or 1.0


def view_zoom(region):
    """Current View2D zoom factor (region pixels per view unit), clamped for comfortable port sizing."""
    v2d = region.view2d
    a = v2d.view_to_region(0.0, 0.0, clip=False)[0]
    b = v2d.view_to_region(100.0, 0.0, clip=False)[0]
    return max(0.35, min(1.5, abs(b - a) / 100.0))


def apr_editor(context):
    s = context.space_data
    return s if s is not None and s.type == "NODE_EDITOR" and s.tree_type == TREE and s.edit_tree else None


def node_loc(n):
    loc = getattr(n, "location_absolute", None)
    return loc if loc is not None else n.location


def node_rect_view(n):
    s = scale()
    loc = node_loc(n)
    x0, y1 = loc.x * s, loc.y * s
    w, h = n.dimensions.x, n.dimensions.y
    if w <= 0:
        w, h = n.width * s, 36 * s
    return x0, y1 - h, x0 + w, y1


def node_rect_region(region, n):
    x0, y0, x1, y1 = node_rect_view(n)
    v2d = region.view2d
    a = v2d.view_to_region(x0, y0, clip=False)
    b = v2d.view_to_region(x1, y1, clip=False)
    return a[0], a[1], b[0], b[1]


# --------------------------------------------------------------------- Top/bottom vertical ports
def port_pos_view(n, is_output, index=0):
    """(vx, vy) of an input port along the top edge or an output port along the bottom edge."""
    if n.bl_idname == "NodeReroute":
        x0, y0, x1, y1 = node_rect_view(n)
        return (x0 + x1) * 0.5, (y0 + y1) * 0.5
    x0, y0, x1, y1 = node_rect_view(n)
    socks = n.outputs if is_output else n.inputs
    count = len(socks)
    y = y0 if is_output else y1
    if count <= 1:
        return (x0 + x1) * 0.5, y
    s = scale()
    pad = min(22.0 * s, (x1 - x0) * 0.18)
    t = index / (count - 1)
    return (x0 + pad) + t * ((x1 - x0) - 2.0 * pad), y


def port_pos_region(region, n, is_output, index=0):
    vx, vy = port_pos_view(n, is_output, index)
    p = region.view2d.view_to_region(vx, vy, clip=False)
    return float(p[0]), float(p[1])


def socket_index(sock):
    n = sock.node
    coll = n.outputs if sock.is_output else n.inputs
    for i, s in enumerate(coll):
        if s == sock:
            return i
    return 0


def link_endpoints_view(link):
    """(ax, ay, bx, by) in View2D space for a top-to-bottom wire, fanning multi-input wires across the bar."""
    fi = socket_index(link.from_socket)
    ti = socket_index(link.to_socket)
    ax, ay = port_pos_view(link.from_node, True, fi)
    bx, by = port_pos_view(link.to_node, False, ti)
    ts = link.to_socket
    if getattr(ts, "is_multi_input", False):
        links = [l for l in ts.links if not l.is_muted]
        if len(links) > 1:
            links.sort(key=lambda l: (node_loc(l.from_node).x, -getattr(l, "multi_input_sort_id", 0)))
            try:
                k = links.index(link)
            except ValueError:
                k = 0
            span = min(MULTI_HW * 1.5 * scale(), (node_rect_view(link.to_node)[2] - node_rect_view(link.to_node)[0]) * 0.35)
            bx += ((k / (len(links) - 1)) - 0.5) * 2.0 * span
    return ax, ay, bx, by


def wire_bezier_points(ax, ay, bx, by, unit=1.0, steps=18):
    """Vertical cubic Bezier S-curve from bottom output (ax, ay) down to top input (bx, by)."""
    dy = ay - by
    if dy >= 0.0:
        ctrl = max(dy * 0.48, 26.0 * unit)
    else:
        ctrl = max((-dy) * 0.35 + 48.0 * unit, 56.0 * unit)
    p1x, p1y = ax, ay - ctrl
    p2x, p2y = bx, by + ctrl
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        u2, t2 = u * u, t * t
        a = u2 * u
        b = 3.0 * u2 * t
        c = 3.0 * u * t2
        d = t2 * t
        pts.append((a * ax + b * p1x + c * p2x + d * bx, a * ay + b * p1y + c * p2y + d * by))
    return pts


def link_curve_region(region, link, steps=16):
    ax, ay, bx, by = link_endpoints_view(link)
    v2d = region.view2d
    a = v2d.view_to_region(ax, ay, clip=False)
    b = v2d.view_to_region(bx, by, clip=False)
    return wire_bezier_points(a[0], a[1], b[0], b[1], unit=scale() * view_zoom(region), steps=steps)


# --------------------------------------------------------------------- hit testing
def flag_zones(region, n):
    """Flag bar layout: bypass on the left edge; template, render and display on the right edge."""
    x0, y0, x1, y1 = node_rect_region(region, n)
    w = FLAG_W * scale() * min(1.0, max(0.6, view_zoom(region)))
    zones = {"flag_bypass": (x0 - w, y0, x0, y1)}
    if "SCENE" in n.CONTEXTS:
        return {"flag_display": (x1, y0, x1 + w, y1)}
    zones["flag_template"] = (x1, y0, x1 + w, y1)
    zones["flag_render"] = (x1 + w, y0, x1 + 2 * w, y1)
    zones["flag_display"] = (x1 + 2 * w, y0, x1 + 3 * w, y1)
    return zones


def port_at(context, x, y, radius=None, filter_fn=None):
    """Closest (node, is_output, index, socket) to region coords (x, y), or (None, False, -1, None)."""
    sp = apr_editor(context)
    if sp is None or context.region is None or context.region.type != "WINDOW":
        return None, False, -1, None
    region = context.region
    s = scale()
    z = view_zoom(region)
    hit = (PORT_HIT if radius is None else radius) * s
    best = (hit + 1.0, None, False, -1, None)
    for n in reversed(list(sp.edit_tree.nodes)):
        if n.bl_idname in ("NodeFrame",) or not hasattr(n, "CONTEXTS"):
            continue
        for is_out, coll in ((False, n.inputs), (True, n.outputs)):
            for i, sock in enumerate(coll):
                if filter_fn is not None and not filter_fn(n, is_out, i, sock):
                    continue
                px, py = port_pos_region(region, n, is_out, i)
                if not is_out and getattr(sock, "is_multi_input", False):
                    hw = MULTI_HW * s * z
                    dx = max(0.0, abs(x - px) - hw)
                    dy = abs(y - py)
                    d = math.hypot(dx, dy)
                else:
                    d = math.hypot(x - px, y - py)
                if d <= hit and d < best[0]:
                    best = (d, n, is_out, i, sock)
    return best[1], best[2], best[3], best[4]


def node_at(context, event, flags=False):
    """(node, flag_name or None) under the mouse."""
    sp = apr_editor(context)
    if sp is None or context.region is None or context.region.type != "WINDOW":
        return None, None
    region = context.region
    mx, my = event.mouse_region_x, event.mouse_region_y
    return node_at_xy(context, mx, my, flags=flags)


def node_at_xy(context, mx, my, flags=False):
    sp = apr_editor(context)
    if sp is None or context.region is None or context.region.type != "WINDOW":
        return None, None
    region = context.region
    for n in reversed(list(sp.edit_tree.nodes)):
        if n.bl_idname in ("NodeFrame",) or not hasattr(n, "CONTEXTS"):
            continue
        if flags:
            for f, (a, b, c, d) in flag_zones(region, n).items():
                if a <= mx <= c and b <= my <= d:
                    return n, f
        x0, y0, x1, y1 = node_rect_region(region, n)
        if x0 <= mx <= x1 and y0 <= my <= y1:
            return n, None
    return None, None


def _point_seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    d2 = vx * vx + vy * vy
    if d2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / d2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _seg_intersect(a, b, c, d):
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2 = ccw(a, b, c), ccw(a, b, d)
    d3, d4 = ccw(c, d, a), ccw(c, d, b)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def segment_hits_wire(region, link, p1, p2):
    pts = link_curve_region(region, link, steps=16)
    for i in range(len(pts) - 1):
        if _seg_intersect(p1, p2, pts[i], pts[i + 1]):
            return True
    return False


def wire_at(context, x, y, max_dist=14.0):
    """Closest vertical link to region coords (x, y) within max_dist px, or (None, inf)."""
    from .. import cook
    sp = apr_editor(context)
    if sp is None or context.region is None:
        return None, 1e9
    region = context.region
    lim = max_dist * scale()
    best = (lim + 1.0, None)
    for l in sp.edit_tree.links:
        if not cook.link_ok(l):
            continue
        pts = link_curve_region(region, l, steps=16)
        d = min(_point_seg_dist(x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1))
        if d <= lim and d < best[0]:
            best = (d, l)
    return best[1], best[0]


def wire_at_node(context, node, max_dist=26.0):
    """Find the closest compatible wire crossing or near `node`'s bounding box for drop-on-wire auto-splice."""
    from .. import cook
    sp = apr_editor(context)
    if sp is None or context.region is None or node is None:
        return None
    entry = node.entry_node() if hasattr(node, "entry_node") else node
    if not len(entry.inputs) or not len(node.outputs):
        return None
    in_type = entry.inputs[0].bl_idname
    out_type = node.outputs[0].bl_idname
    region = context.region
    x0, y0, x1, y1 = node_rect_region(region, node)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    lim = max_dist * scale()
    best = (lim + 1.0, None)
    for l in sp.edit_tree.links:
        if not cook.link_ok(l):
            continue
        if l.from_node == node or l.to_node == node or l.from_node == entry or l.to_node == entry:
            continue
        if l.from_socket.bl_idname != in_type or l.to_socket.bl_idname != out_type:
            continue
        pts = link_curve_region(region, l, steps=16)
        # Distance from any wire segment to the node's rectangle (0 if passing right through it!)
        d_min = 1e9
        for px, py in pts:
            dx = max(x0 - px, 0.0, px - x1)
            dy = max(y0 - py, 0.0, py - y1)
            d = math.hypot(dx, dy)
            if d < d_min:
                d_min = d
        # Also test segment distance to node center for thin vertical wires
        dc = min(_point_seg_dist(cx, cy, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1))
        score = min(d_min, dc)
        if score <= lim and score < best[0]:
            best = (score, l)
    return best[1]
