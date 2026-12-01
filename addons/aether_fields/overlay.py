"""Viewport overlay: field layers drawn over their objects in every shading mode, updated as frames change.
Vines / Branch layers also draw their paths, growing with the frame."""

import bpy
import numpy as np

_handle = None
_cache = {}


def _redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def invalidate(ob=None):
    if ob is None:
        _cache.clear()
    else:
        _cache.pop(ob.name, None)
    _redraw()


def tag_frame():
    _redraw()


def _shader(kind):
    import gpu
    names = {"tri": ("SMOOTH_COLOR", "3D_SMOOTH_COLOR"), "line": ("POLYLINE_SMOOTH_COLOR", "SMOOTH_COLOR",
                                                                   "3D_SMOOTH_COLOR")}[kind]
    for n in names:
        try:
            return n, gpu.shader.from_builtin(n)
        except (ValueError, KeyError):
            continue
    return None, None


def _geometry(ob, c):
    me = ob.data
    M = np.array(ob.matrix_world, np.float32)
    key = (len(me.vertices), len(me.polygons), M.tobytes())
    if c.get("gkey") == key:
        return
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    nr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nr)
    co, nr = co.reshape(-1, 3), nr.reshape(-1, 3)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    co = co @ M[:3, :3].T + M[:3, 3]
    nr = nr @ np.linalg.inv(M[:3, :3])
    nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
    size = float(np.ptp(co, axis=0).max()) if n else 1.0
    c["pos"] = np.ascontiguousarray(co + nr * size * 0.0015, np.float32)
    c["tri"] = np.ascontiguousarray(tri.reshape(-1, 3))
    c["M"] = M
    c["gkey"] = key
    c.pop("ckey", None)


def _layers(ob):
    """Layers to tint. A layer with visible grown geometry is left out: the geometry shows it."""
    f = ob.aether_field
    from . import bake
    grown = set()
    for ch in ob.children:
        g = ch.get("afd_growth")
        if g and ch.visible_get():
            grown.add(g.get("layer"))
    act = bake.active(ob)
    cand = [l for l in f.layers] if f.overlay_all else ([act] if act is not None else [])
    return [l for l in cand if l.show and l.cache and l.name not in grown]


def _colors(ob, c, layers, frame, opacity):
    from . import bake
    key = (round(frame, 3), tuple((l.name, tuple(l.color)) for l in layers), opacity)
    if c.get("ckey") == key:
        return c.get("col") is not None
    n = len(c["pos"])
    rgb = np.zeros((n, 3), np.float32)
    alpha = np.zeros(n, np.float32)
    for l in layers:
        w = bake.layer_weights(ob, l, frame)
        if w is None or len(w) != n:
            continue
        col = np.array(l.color, np.float32)
        lit = col + np.clip(w[:, None] - 0.8, 0, 1) * 2.5 * (1.0 - col)
        a = np.clip(w * 1.6, 0, 1) * opacity
        rgb = rgb * (1 - a[:, None]) + lit * a[:, None]
        alpha = alpha + a * (1 - alpha)
    rgb = np.where(alpha[:, None] > 1e-4, rgb / np.maximum(alpha[:, None], 1e-4), 0)
    c["col"] = np.ascontiguousarray(np.concatenate([np.clip(rgb, 0, 1), alpha[:, None]], 1), np.float32) \
        if alpha.max() > 1e-3 else None
    c["ckey"] = key
    c.pop("batch", None)
    return c["col"] is not None


def _paths(ob, c, layers, frame):
    from . import bake
    out = []
    for l in layers:
        pk = ("paths", l.name, l.cache)
        if c.get(pk) is None:
            c[pk] = bake.load_paths(l) or False
        P = c[pk]
        if not P:
            continue
        par = P["parent"]
        live = np.flatnonzero((par >= 0) & (P["birth"] <= frame))
        if not len(live):
            continue
        M = c["M"]
        X = P["P"] @ M[:3, :3].T + M[:3, 3]
        seg = np.empty((len(live) * 2, 3), np.float32)
        seg[0::2] = X[par[live]]
        seg[1::2] = X[live]
        col = np.array(tuple(l.color) + (1.0,), np.float32)
        lit = np.clip(col * 0.6 + 0.4, 0, 1)
        lit[3] = 1.0
        out.append((seg, np.tile(lit, (len(seg), 1))))
    return out


def _draw():
    import gpu
    from gpu_extras.batch import batch_for_shader
    ctx = bpy.context
    scene = ctx.scene
    if scene is None:
        return
    frame = scene.frame_current + scene.frame_subframe
    tri_name, tri_sh = _shader("tri")
    line_name, line_sh = _shader("line")
    if tri_sh is None:
        return
    vl = ctx.view_layer
    drew = False
    for ob in scene.objects:
        if ob.type != "MESH" or ob.mode == "EDIT":
            continue
        f = ob.aether_field
        if not (f.enabled and f.overlay and f.layers) or not ob.visible_get(view_layer=vl):
            continue
        layers = _layers(ob)
        if not layers:
            continue
        c = _cache.setdefault(ob.name, {})
        try:
            _geometry(ob, c)
            if not drew:
                gpu.state.blend_set("ALPHA")
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.depth_mask_set(False)
                drew = True
            if _colors(ob, c, layers, frame, f.overlay_opacity):
                if c.get("batch") is None:
                    c["batch"] = batch_for_shader(tri_sh, "TRIS", {"pos": c["pos"], "color": c["col"]},
                                                  indices=c["tri"])
                c["batch"].draw(tri_sh)
            if line_sh is not None:
                for seg, col in _paths(ob, c, layers, frame):
                    b = batch_for_shader(line_sh, "LINES", {"pos": seg, "color": col})
                    if line_name.startswith("POLYLINE"):
                        line_sh.bind()
                        line_sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                        line_sh.uniform_float("lineWidth", 2.0)
                    b.draw(line_sh)
        except Exception as e:  # never break the viewport
            print("Aether Fields overlay:", ob.name, e)
            _cache.pop(ob.name, None)
    if drew:
        gpu.state.blend_set("NONE")
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")


def register():
    global _handle
    if bpy.app.background or _handle is not None:
        return
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    _cache.clear()
