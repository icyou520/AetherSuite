"""Tessera Holographic Sci-Fi Viewport HUD (GPU + BLF POST_PIXEL overlay).

Renders a movable, translucent holographic telemetry visor in Blender's 3D Viewport:
  - Live mission timer (T+ MM:SS.d), segmented neon progress bar, stage pipeline strip
  - Live candidate solver race table parsed in real time during remeshing
  - Deep Mesh Analyzer diagnostics (classification, Euler/genus, quad/tri/ngon split,
    bevel-rib vs true-crease spectrum, surface noise, artist +Crease/-Smooth counts,
    and plain-English auto-decision insights)
  - Drag header bar with LMB to move freely anywhere on screen; click [_] to collapse, [x] to hide.
"""

from __future__ import annotations

import math
import re
import time

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader


# ----------------------------------------------------------------- palette
COL_BG         = (0.020, 0.048, 0.078, 0.82)
COL_BG_HDR     = (0.032, 0.095, 0.145, 0.90)
COL_BG_SUB     = (0.015, 0.035, 0.058, 0.72)
COL_SCANLINE   = (0.000, 0.880, 1.000, 0.045)
COL_CYAN       = (0.000, 0.900, 1.000, 0.96)
COL_CYAN_DIM   = (0.000, 0.720, 0.860, 0.36)
COL_CYAN_GLOW  = (0.000, 0.880, 1.000, 0.14)
COL_GREEN      = (0.120, 0.960, 0.560, 0.98)
COL_GREEN_DIM  = (0.120, 0.960, 0.560, 0.22)
COL_AMBER      = (1.000, 0.720, 0.140, 0.98)
COL_MAGENTA    = (1.000, 0.220, 0.560, 0.98)
COL_RED        = (1.000, 0.280, 0.280, 0.98)
COL_TEXT       = (0.860, 0.965, 1.000, 0.98)
COL_TEXT_DIM   = (0.500, 0.720, 0.820, 0.88)
COL_DIVIDER    = (0.000, 0.820, 0.960, 0.24)

STAGES = [
    ("analyze", "ANLZ"),
    ("repair", "RPR"),
    ("symmetry", "SYM"),
    ("budget", "BDGT"),
    ("race", "RACE"),
    ("heal", "HEAL"),
    ("subdiv", "SUBD"),
    ("uv", "OUT"),
]

_STAGE_ALIASES = {
    "analyze": "analyze",
    "parts": "analyze",
    "repair": "repair",
    "symmetry": "symmetry",
    "budget": "budget",
    "remesh": "race",
    "candidates": "race",
    "select": "race",
    "race": "race",
    "heal": "heal",
    "subdiv": "subdiv",
    "uv": "uv",
    "bake": "uv",
    "export": "uv",
    "import": "uv",
    "done": "uv",
}

_RE_CAND = re.compile(
    r"(?:candidate\s+|^\s*)([a-zA-Z0-9_]+)\s*[:=]\s*"
    r".*?faces[=:]\s*(\d+).*?(?:quad(?:_ratio)?[=:]\s*([0-9.]+)%?)?"
    r".*?(?:err(?:or)?[=:]\s*([0-9.]+)%?)?.*?(?:score[=:]\s*([0-9.]+))?",
    re.IGNORECASE,
)
_RE_CAND_ALT = re.compile(
    r"\b(hs_exact|quad_field_intrinsic|quad_field_raw|quad_field|quad_patch|quad_adaptive|quad_iso|tri_qem|tri_iso)\b"
    r".*?(?:score[=:]\s*([0-9.]+))?",
    re.IGNORECASE,
)
_RE_SCORE = re.compile(r"score[=:]\s*([0-9.]+)", re.I)
_RE_FACES = re.compile(r"faces[=:]\s*(\d+)", re.I)
_RE_QUAD = re.compile(r"quad[s_a-z]*[=:]\s*([0-9.]+)(%?)", re.I)
_RE_ERR = re.compile(r"(?:mean_)?err(?:or)?[=:]\s*([0-9.]+(?:e[+-]?\d+)?)(%?)", re.I)
_RE_TARGET = re.compile(r"target[=:]\s*(\d+)", re.I)
_RE_SYM = re.compile(r"symmetry[=:]\s*([XYZxyz]|none|off)", re.I)


# --------------------------------------------------------------- live state
HUD_STATE: dict = {
    "handler": None,
    "dragging": False,
    "drag_dx": 0.0,
    "drag_dy": 0.0,
    "collapsed": False,
    "panel_rect": (24.0, 80.0, 356.0, 420.0),   # (x, y, w, h) in region pixels
    "header_rect": (24.0, 468.0, 356.0, 32.0),
    "btn_collapse": (324.0, 474.0, 22.0, 20.0),
    "btn_close": (350.0, 474.0, 22.0, 20.0),
    "region_origin": (0.0, 0.0),                # (region.x, region.y) in window pixels
    "region_size": (0.0, 0.0),                  # (region.width, region.height)
    "area_ptr": 0,                              # pointer of the VIEW_3D area hosting the HUD
    # Live run telemetry
    "running": False,
    "object_name": "",
    "start_time": 0.0,
    "elapsed": 0.0,
    "progress": 0.0,
    "stage": "analyze",
    "stage_idx": 0,
    "status_line": "",
    "target_faces": 0,
    "sym_axis": "None",
    "candidates": [],     # list of dicts: {name, faces, quad_pct, err_pct, score}
    "winner": "",
    "feed": [],           # last 5 live log lines
    # Deep analysis snapshot for active object
    "analysis": None,     # dict populated by Deep Analyzer
    "analysis_obj": "",
    # Interactive edge paint overlay mode
    "paint_active": False,
    "paint_mode": "CREASE",   # "CREASE" | "SMOOTH" | "ERASE"
    "paint_loop": False,
    "paint_crease_cnt": 0,
    "paint_smooth_cnt": 0,
}


def reset_run_telemetry(obj_name: str = ""):
    HUD_STATE["running"] = True
    HUD_STATE["object_name"] = obj_name
    HUD_STATE["start_time"] = time.perf_counter()
    HUD_STATE["elapsed"] = 0.0
    HUD_STATE["progress"] = 0.02
    HUD_STATE["stage"] = "analyze"
    HUD_STATE["stage_idx"] = 0
    HUD_STATE["status_line"] = "Initializing neural-geometric pipeline..."
    HUD_STATE["target_faces"] = 0
    HUD_STATE["sym_axis"] = "None"
    HUD_STATE["candidates"] = []
    HUD_STATE["winner"] = ""
    HUD_STATE["feed"] = []


def finish_run_telemetry(winner: str = "", elapsed: float | None = None, summary: str = ""):
    HUD_STATE["running"] = False
    if elapsed is not None:
        HUD_STATE["elapsed"] = float(elapsed)
    elif HUD_STATE["start_time"] > 0:
        HUD_STATE["elapsed"] = time.perf_counter() - HUD_STATE["start_time"]
    HUD_STATE["progress"] = 1.0
    HUD_STATE["stage"] = "uv"
    HUD_STATE["stage_idx"] = len(STAGES) - 1
    if winner:
        HUD_STATE["winner"] = winner
    if summary:
        HUD_STATE["status_line"] = summary


def ingest_progress_event(stage: str, progress: float, message: str):
    """Feed a parsed --json-progress event from the remesher subprocess into the Holo HUD."""
    now = time.perf_counter()
    if HUD_STATE["start_time"] > 0:
        HUD_STATE["elapsed"] = now - HUD_STATE["start_time"]
    HUD_STATE["progress"] = max(0.0, min(1.0, float(progress)))
    st_key = _STAGE_ALIASES.get(str(stage).lower(), "race")
    HUD_STATE["stage"] = st_key
    for i, (k, _) in enumerate(STAGES):
        if k == st_key:
            HUD_STATE["stage_idx"] = max(HUD_STATE["stage_idx"], i)
            break

    msg = str(message or "").strip()
    if msg:
        HUD_STATE["status_line"] = msg
        feed = HUD_STATE["feed"]
        entry = f"[{st_key.upper()[:4]}] {msg}"
        if not feed or feed[-1] != entry:
            feed.append(entry)
            if len(feed) > 5:
                del feed[:-5]

        # Extract target faces & symmetry
        mt = _RE_TARGET.search(msg)
        if mt:
            try:
                HUD_STATE["target_faces"] = int(mt.group(1))
            except ValueError:
                pass
        ms = _RE_SYM.search(msg)
        if ms:
            val = ms.group(1).upper()
            HUD_STATE["sym_axis"] = "None" if val in ("NONE", "OFF") else val

        # Extract candidate race line
        ma = _RE_CAND_ALT.search(msg)
        if ma:
            cname = ma.group(1)
            sc_m = _RE_SCORE.search(msg)
            fa_m = _RE_FACES.search(msg)
            qu_m = _RE_QUAD.search(msg)
            er_m = _RE_ERR.search(msg)
            if sc_m or fa_m:
                sc = float(sc_m.group(1)) if sc_m else 0.0
                fa = int(fa_m.group(1)) if fa_m else 0
                qu = 0.0
                if qu_m:
                    qv = float(qu_m.group(1))
                    qu = qv if (qu_m.group(2) == "%" or qv > 1.05) else qv * 100.0
                er = 0.0
                if er_m:
                    ev = float(er_m.group(1))
                    er = ev if er_m.group(2) == "%" else ev * 100.0
                rec = {"name": cname, "faces": fa, "quad_pct": qu, "err_pct": er, "score": sc}
                cands = HUD_STATE["candidates"]
                replaced = False
                for idx, old in enumerate(cands):
                    if old["name"] == cname:
                        cands[idx] = rec
                        replaced = True
                        break
                if not replaced:
                    cands.append(rec)
                cands.sort(key=lambda c: c["score"])
                if cands:
                    HUD_STATE["winner"] = cands[0]["name"]


def set_analysis_snapshot(obj_name: str, data: dict | None):
    HUD_STATE["analysis_obj"] = obj_name
    HUD_STATE["analysis"] = data


def set_paint_state(active: bool, mode: str = "CREASE", loop: bool = False,
                    crease_cnt: int = 0, smooth_cnt: int = 0):
    HUD_STATE["paint_active"] = active
    HUD_STATE["paint_mode"] = mode
    HUD_STATE["paint_loop"] = loop
    HUD_STATE["paint_crease_cnt"] = crease_cnt
    HUD_STATE["paint_smooth_cnt"] = smooth_cnt


# ----------------------------------------------------------- GPU primitives
def _rect_tris(x: float, y: float, w: float, h: float):
    x2, y2 = x + w, y + h
    return (
        (x, y), (x2, y), (x2, y2),
        (x, y), (x2, y2), (x, y2),
    )


def _draw_rect(shader, x: float, y: float, w: float, h: float, color):
    if w <= 0 or h <= 0:
        return
    gpu.state.blend_set("ALPHA")
    batch = batch_for_shader(shader, "TRIS", {"pos": _rect_tris(x, y, w, h)})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_lines(shader, coords, color, width: float = 1.0):
    if not coords:
        return
    gpu.state.blend_set("ALPHA")
    gpu.state.line_width_set(width)
    batch = batch_for_shader(shader, "LINES", {"pos": coords})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_border(shader, x: float, y: float, w: float, h: float, color, width: float = 1.0):
    x2, y2 = x + w, y + h
    coords = [
        (x, y), (x2, y),
        (x2, y), (x2, y2),
        (x2, y2), (x, y2),
        (x, y2), (x, y),
    ]
    _draw_lines(shader, coords, color, width)


def _draw_corner_brackets(shader, x: float, y: float, w: float, h: float, arm: float, color, width: float = 2.2):
    x2, y2 = x + w, y + h
    coords = [
        # Bottom-left
        (x, y), (x + arm, y), (x, y), (x, y + arm),
        # Bottom-right
        (x2, y), (x2 - arm, y), (x2, y), (x2, y + arm),
        # Top-left
        (x, y2), (x + arm, y2), (x, y2), (x, y2 - arm),
        # Top-right
        (x2, y2), (x2 - arm, y2), (x2, y2), (x2, y2 - arm),
    ]
    _draw_lines(shader, coords, color, width)


def _draw_text(x: float, y: float, text: str, size: float = 11.5, color=COL_TEXT, align: str = "LEFT"):
    if not text:
        return
    font_id = 0
    blf.size(font_id, int(round(size)))
    blf.color(font_id, *color)
    if align == "RIGHT":
        tw, _ = blf.dimensions(font_id, text)
        x -= tw
    elif align == "CENTER":
        tw, _ = blf.dimensions(font_id, text)
        x -= tw * 0.5
    blf.position(font_id, x, y, 0.0)
    blf.draw(font_id, text)


def _fmt_timer(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def _point_in_rect(px: float, py: float, rect) -> bool:
    x, y, w, h = rect
    return (x <= px <= x + w) and (y <= py <= y + h)


# ----------------------------------------------------------- main draw pass
def _draw_holo_hud():
    ctx = bpy.context
    if ctx is None or ctx.scene is None or not hasattr(ctx.scene, "remesher"):
        return
    s = ctx.scene.remesher
    show = bool(getattr(s, "show_holo_hud", False)) or HUD_STATE["running"] or HUD_STATE["paint_active"]
    if not show:
        return

    region = ctx.region
    if region is None or region.width < 220 or region.height < 140:
        return

    # Only draw inside the largest 3D Viewport when multiple VIEW_3D areas are open
    if ctx.screen and ctx.area:
        v3d_areas = [a for a in ctx.screen.areas if a.type == "VIEW_3D"]
        if len(v3d_areas) > 1:
            biggest = max(v3d_areas, key=lambda a: a.width * a.height)
            if ctx.area != biggest:
                return

    # Respect macOS Retina / Windows HiDPI pixel_size so text & scanlines stay razor-sharp
    sys_pref = ctx.preferences.system if ctx.preferences else None
    ui_scale = float(sys_pref.ui_scale) if sys_pref else 1.0
    px_scale = float(getattr(sys_pref, "pixel_size", 1.0)) if sys_pref else 1.0
    sc = max(1.0, min(2.6, ui_scale * max(1.0, px_scale * 0.78)))

    w = 380.0 * sc
    hdr_h = 30.0 * sc
    pad = 12.0 * sc
    collapsed = bool(HUD_STATE["collapsed"])

    # Determine dynamic content height
    is_running = bool(HUD_STATE["running"])
    an = HUD_STATE["analysis"]
    cands = HUD_STATE["candidates"]
    feed = HUD_STATE["feed"]
    paint_on = bool(HUD_STATE["paint_active"])

    if collapsed:
        body_h = 0.0
    elif is_running:
        cand_rows = min(len(cands), 4)
        feed_rows = min(len(feed), 4)
        body_h = (
            126.0
            + (24.0 + cand_rows * 16.0 if cand_rows else 0.0)
            + (20.0 + feed_rows * 14.5 if feed_rows else 0.0)
        ) * sc
    else:
        reasons = (an.get("reasons") or []) if an else []
        body_h = (164.0 + min(len(reasons), 4) * 15.5) * sc if an else 72.0 * sc
        if paint_on:
            body_h += 60.0 * sc

    total_h = hdr_h + body_h

    # Read & clamp persistent screen coordinates (default cleanly below "User Perspective" text)
    hud_x = float(getattr(s, "hud_x", 24.0))
    hud_y = float(getattr(s, "hud_y", -1.0))
    if hud_y < 0.0:
        hud_y = region.height - total_h - 78.0 * sc

    hud_x = max(8.0, min(region.width - w - 8.0, hud_x))
    hud_y = max(8.0, min(region.height - total_h - 8.0, hud_y))

    x = hud_x
    y = hud_y
    y_top = y + total_h

    # Cache hit-test rectangles & hosting WINDOW region origin for window-absolute event coords
    btn_w = 20.0 * sc
    btn_h = 18.0 * sc
    btn_y = y_top - hdr_h + (hdr_h - btn_h) * 0.5
    HUD_STATE["region_origin"] = (float(region.x), float(region.y))
    HUD_STATE["region_size"] = (float(region.width), float(region.height))
    HUD_STATE["area_ptr"] = ctx.area.as_pointer() if ctx.area else 0
    HUD_STATE["panel_rect"] = (x, y, w, total_h)
    HUD_STATE["header_rect"] = (x, y_top - hdr_h, w, hdr_h)
    HUD_STATE["btn_close"] = (x + w - pad * 0.6 - btn_w, btn_y, btn_w, btn_h)
    HUD_STATE["btn_collapse"] = (x + w - pad * 0.6 - btn_w * 2.0 - 4.0 * sc, btn_y, btn_w, btn_h)

    t = time.perf_counter()
    pulse = 0.55 + 0.45 * math.sin(t * 4.5)
    if is_running and HUD_STATE["start_time"] > 0:
        HUD_STATE["elapsed"] = t - HUD_STATE["start_time"]

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")

    try:
        # 1. Outer subtle cyan holographic glow halo
        _draw_rect(shader, x - 3.0, y - 3.0, w + 6.0, total_h + 6.0, COL_CYAN_GLOW)
        # 2. Translucent obsidian-cyan glass body
        _draw_rect(shader, x, y, w, total_h, COL_BG)
        # 3. Header bar fill
        _draw_rect(shader, x, y_top - hdr_h, w, hdr_h, COL_BG_HDR)

        # 4. Subtle holographic scanlines across panel
        scan_coords = []
        sy = y + 4.0
        while sy < y_top - 2.0:
            scan_coords.append((x + 2.0, sy))
            scan_coords.append((x + w - 2.0, sy))
            sy += 4.5 * sc
        _draw_lines(shader, scan_coords, COL_SCANLINE, 1.0)

        # 5. Thin border + bright sci-fi L-corner brackets
        _draw_border(shader, x, y, w, total_h, COL_CYAN_DIM, 1.2)
        _draw_corner_brackets(shader, x, y, w, total_h, 11.0 * sc, COL_CYAN, 2.2)

        # Header divider line
        if not collapsed:
            _draw_lines(shader, [(x + 6.0, y_top - hdr_h), (x + w - 6.0, y_top - hdr_h)], COL_CYAN_DIM, 1.2)

        # 6. Pulsing status LED in header
        if is_running:
            led_col = (COL_GREEN[0], COL_GREEN[1], COL_GREEN[2], 0.55 + 0.45 * pulse)
        elif paint_on:
            c = COL_MAGENTA if HUD_STATE["paint_mode"] == "CREASE" else COL_CYAN
            led_col = (c[0], c[1], c[2], 0.55 + 0.45 * pulse)
        elif an and an.get("nonmanifold", 0) > 0:
            led_col = (COL_RED[0], COL_RED[1], COL_RED[2], 0.65 + 0.35 * pulse)
        elif an and an.get("holes", 0) > 0:
            led_col = (COL_AMBER[0], COL_AMBER[1], COL_AMBER[2], 0.65 + 0.35 * pulse)
        else:
            led_col = (COL_CYAN[0], COL_CYAN[1], COL_CYAN[2], 0.55 + 0.45 * pulse)

        led_sz = 8.0 * sc
        _draw_rect(shader, x + pad, y_top - hdr_h * 0.5 - led_sz * 0.5, led_sz, led_sz, led_col)

        title = "TESSERA // TELEMETRY" if is_running else (
            "TESSERA // EDGE BRUSH" if paint_on else "TESSERA // HOLO ANALYZER"
        )
        _draw_text(x + pad + led_sz + 8.0 * sc, y_top - hdr_h * 0.5 - 4.5 * sc, title, 11.0 * sc, COL_CYAN)

        # Header control buttons: [_] / [+] and [x]
        bc = HUD_STATE["btn_collapse"]
        bx = HUD_STATE["btn_close"]
        _draw_rect(shader, *bc, COL_BG_SUB)
        _draw_border(shader, *bc, COL_CYAN_DIM, 1.0)
        _draw_text(bc[0] + bc[2] * 0.5, bc[1] + 4.5 * sc, "+" if collapsed else "_", 11.0 * sc, COL_CYAN, "CENTER")

        _draw_rect(shader, *bx, COL_BG_SUB)
        _draw_border(shader, *bx, COL_CYAN_DIM, 1.0)
        _draw_text(bx[0] + bx[2] * 0.5, bx[1] + 4.5 * sc, "x", 10.5 * sc, COL_TEXT_DIM, "CENTER")

        if collapsed:
            return

        cy = y_top - hdr_h - 10.0 * sc
        inner_w = w - 2.0 * pad

        # ================================================= LIVE REMESH MODE
        if is_running:
            obj_lbl = (HUD_STATE["object_name"] or "ACTIVE MESH")[:20].upper()
            _draw_text(x + pad, cy - 10.0 * sc, f"TARGET // {obj_lbl}", 10.0 * sc, COL_TEXT_DIM)

            # Big Sci-Fi Mission Timer (top-right)
            t_str = f"T+ {_fmt_timer(HUD_STATE['elapsed'])}"
            _draw_text(x + w - pad, cy - 12.0 * sc, t_str, 14.0 * sc, COL_GREEN, "RIGHT")
            cy -= 24.0 * sc

            # Segmented Holographic Progress Bar (24 glowing ticks)
            bar_h = 14.0 * sc
            n_segs = 24
            gap = 2.5 * sc
            seg_w = (inner_w - gap * (n_segs - 1)) / n_segs
            prog = HUD_STATE["progress"]
            filled = int(round(prog * n_segs))
            for i in range(n_segs):
                sx = x + pad + i * (seg_w + gap)
                if i < filled:
                    col = COL_GREEN if i == filled - 1 else COL_CYAN
                else:
                    col = (0.0, 0.55, 0.70, 0.16)
                _draw_rect(shader, sx, cy - bar_h, seg_w, bar_h, col)

            pct_str = f"{int(round(prog * 100)):3d}%"
            _draw_text(x + pad, cy - bar_h - 15.0 * sc, f"STAGE: {HUD_STATE['stage'].upper()}", 10.0 * sc, COL_CYAN)
            _draw_text(x + w - pad, cy - bar_h - 15.0 * sc, pct_str, 11.0 * sc, COL_TEXT, "RIGHT")
            cy -= (bar_h + 24.0 * sc)

            # Stage Pipeline Strip (ANLZ > RPR > SYM > BDGT > RACE > HEAL > SUBD > OUT)
            st_w = inner_w / len(STAGES)
            cur_idx = HUD_STATE["stage_idx"]
            for i, (_, abbr) in enumerate(STAGES):
                px = x + pad + i * st_w
                if i < cur_idx:
                    bg, fg = COL_GREEN_DIM, COL_GREEN
                elif i == cur_idx:
                    bg, fg = (0.0, 0.85, 1.0, 0.30 + 0.15 * pulse), COL_CYAN
                else:
                    bg, fg = COL_BG_SUB, COL_TEXT_DIM
                _draw_rect(shader, px + 1.0, cy - 16.0 * sc, st_w - 2.0, 16.0 * sc, bg)
                _draw_text(px + st_w * 0.5, cy - 12.0 * sc, abbr, 8.8 * sc, fg, "CENTER")
            cy -= 26.0 * sc

            # Quick KPI strip: Target budget + Symmetry + Leader
            tf = HUD_STATE["target_faces"]
            tf_str = f"{tf:,}" if tf > 0 else "AUTO"
            sym_s = HUD_STATE["sym_axis"]
            win_s = HUD_STATE["winner"] or "EVALUATING"
            _draw_text(x + pad, cy - 10.0 * sc, f"BUDGET: {tf_str}  |  SYM: {sym_s}", 9.8 * sc, COL_TEXT)
            _draw_text(x + w - pad, cy - 10.0 * sc, f"LEAD: {win_s[:14]}", 9.8 * sc, COL_GREEN, "RIGHT")
            cy -= 20.0 * sc

            # Live Candidate Race Table
            if cands:
                _draw_lines(shader, [(x + pad, cy), (x + w - pad, cy)], COL_DIVIDER, 1.0)
                cy -= 14.0 * sc
                _draw_text(x + pad, cy, "SOLVER CANDIDATE", 9.0 * sc, COL_CYAN)
                _draw_text(x + pad + inner_w * 0.54, cy, "FACES", 9.0 * sc, COL_CYAN, "RIGHT")
                _draw_text(x + pad + inner_w * 0.72, cy, "QUAD", 9.0 * sc, COL_CYAN, "RIGHT")
                _draw_text(x + pad + inner_w * 0.86, cy, "ERR", 9.0 * sc, COL_CYAN, "RIGHT")
                _draw_text(x + w - pad, cy, "SCR", 9.0 * sc, COL_CYAN, "RIGHT")
                cy -= 6.0 * sc
                for idx, c in enumerate(cands[:4]):
                    cy -= 15.0 * sc
                    if idx == 0:
                        _draw_rect(shader, x + pad - 2.0, cy - 3.0 * sc, inner_w + 4.0, 14.0 * sc, COL_GREEN_DIM)
                    col = COL_GREEN if idx == 0 else COL_TEXT
                    _draw_text(x + pad, cy, c["name"][:18], 9.5 * sc, col)
                    _draw_text(x + pad + inner_w * 0.54, cy, f"{c['faces']:,}", 9.5 * sc, col, "RIGHT")
                    _draw_text(x + pad + inner_w * 0.72, cy, f"{c['quad_pct']:.0f}%", 9.5 * sc, col, "RIGHT")
                    _draw_text(x + pad + inner_w * 0.86, cy, f"{c['err_pct']:.2f}%", 9.5 * sc, col, "RIGHT")
                    _draw_text(x + w - pad, cy, f"{c['score']:.2f}", 9.5 * sc, col, "RIGHT")
                cy -= 8.0 * sc

            # Live Rolling Telemetry Feed
            if feed:
                _draw_lines(shader, [(x + pad, cy), (x + w - pad, cy)], COL_DIVIDER, 1.0)
                cy -= 14.0 * sc
                _draw_text(x + pad, cy, "LIVE TELEMETRY STREAM", 8.8 * sc, COL_CYAN)
                for line in feed[-4:]:
                    cy -= 13.5 * sc
                    _draw_text(x + pad, cy, line[:58], 8.8 * sc, COL_TEXT_DIM)

        # ============================================ DEEP ANALYZER + BRUSH MODE
        else:
            if paint_on:
                pm = HUD_STATE["paint_mode"]
                pcol = COL_MAGENTA if pm == "CREASE" else (COL_CYAN if pm == "SMOOTH" else COL_AMBER)
                _draw_rect(shader, x + pad, cy - 48.0 * sc, inner_w, 48.0 * sc, COL_BG_SUB)
                _draw_border(shader, x + pad, cy - 48.0 * sc, inner_w, 48.0 * sc, pcol, 1.5)
                loop_tag = "  [SHIFT: LOOP]" if HUD_STATE["paint_loop"] else ""
                _draw_text(x + pad + 8.0 * sc, cy - 16.0 * sc, f"BRUSH: FORCE {pm}{loop_tag}", 11.0 * sc, pcol)
                _draw_text(
                    x + w - pad - 8.0 * sc, cy - 16.0 * sc,
                    f"+{HUD_STATE['paint_crease_cnt']}C / -{HUD_STATE['paint_smooth_cnt']}S",
                    10.0 * sc, COL_TEXT, "RIGHT",
                )
                _draw_text(
                    x + pad + 8.0 * sc, cy - 31.0 * sc,
                    "LMB: Paint  |  Shift+LMB: Loop  |  [C]rease [S]mooth [X]Clear",
                    8.8 * sc, COL_TEXT_DIM,
                )
                _draw_text(
                    x + pad + 8.0 * sc, cy - 43.0 * sc,
                    "Drag Header to Move HUD  |  RMB / Enter / Esc: Finish",
                    8.6 * sc, COL_TEXT_DIM,
                )
                cy -= 58.0 * sc

            if not an:
                _draw_text(x + pad, cy - 14.0 * sc, "SELECT A MESH TO ENGAGE DEEP SCAN", 10.5 * sc, COL_TEXT_DIM)
                _draw_text(x + pad, cy - 32.0 * sc, "Click 'Deep Analyze' in Tessera N-Panel", 9.5 * sc, COL_CYAN)
                if HUD_STATE["elapsed"] > 0.0:
                    _draw_text(
                        x + pad, cy - 50.0 * sc,
                        f"LAST RUN: {_fmt_timer(HUD_STATE['elapsed'])}  //  {HUD_STATE['winner']}",
                        9.5 * sc, COL_GREEN,
                    )
            else:
                # Classification + Object Header
                mcls = str(an.get("mesh_class", "UNKNOWN")).replace("_", " ")
                obj_n = (HUD_STATE["analysis_obj"] or "MESH")[:16].upper()
                cls_col = (
                    COL_RED if an.get("severity") == "broken" else
                    COL_AMBER if an.get("severity") == "messy" else
                    COL_GREEN
                )
                _draw_text(x + pad, cy - 11.0 * sc, f"SCAN // {obj_n}", 9.5 * sc, COL_TEXT_DIM)
                _draw_text(x + w - pad, cy - 11.0 * sc, mcls, 10.5 * sc, cls_col, "RIGHT")
                cy -= 22.0 * sc

                # Topology & Health Data Box
                box_h = 84.0 * sc
                _draw_rect(shader, x + pad, cy - box_h, inner_w, box_h, COL_BG_SUB)
                _draw_border(shader, x + pad, cy - box_h, inner_w, box_h, COL_DIVIDER, 1.0)

                bx0 = x + pad + 8.0 * sc
                bx1 = x + w - pad - 8.0 * sc
                ry = cy - 15.0 * sc
                _draw_text(bx0, ry, f"FACES: {an.get('faces', 0):,}  (V:{an.get('verts', 0):,})", 9.6 * sc, COL_TEXT)
                _draw_text(
                    bx1, ry,
                    f"Q:{an.get('quad_pct', 0):.0f}% T:{an.get('tri_pct', 0):.0f}% N:{an.get('ngon_pct', 0):.0f}%",
                    9.6 * sc, COL_CYAN, "RIGHT",
                )

                ry -= 16.0 * sc
                gen = an.get("genus")
                g_str = f"G={gen}" if gen is not None else "OPEN"
                hlth_col = COL_RED if an.get("nonmanifold", 0) > 0 else (COL_AMBER if an.get("holes", 0) > 0 else COL_GREEN)
                _draw_text(bx0, ry, f"TOPOLOGY: X={an.get('euler_chi', 0)} {g_str} · {an.get('parts', 1)} PART(S)", 9.3 * sc, COL_TEXT)
                _draw_text(bx1, ry, f"H:{an.get('holes', 0)} NM:{an.get('nonmanifold', 0)}", 9.3 * sc, hlth_col, "RIGHT")

                ry -= 16.0 * sc
                _draw_text(
                    bx0, ry,
                    f"CREASES: {an.get('true_creases', 0)}  |  BEVEL RIBS: {an.get('bevel_ribs', 0)}",
                    9.3 * sc, COL_TEXT,
                )
                _draw_text(bx1, ry, f"SYM: {an.get('sym_axis', 'None')}", 9.3 * sc, COL_GREEN if an.get("sym_axis", "None") != "None" else COL_TEXT_DIM, "RIGHT")

                ry -= 16.0 * sc
                uc = an.get("user_creases", 0)
                us = an.get("user_smooth", 0)
                noise = an.get("surface_noise", 0.0)
                _draw_text(bx0, ry, f"NOISE: {noise:.3f}  |  FLAT: {an.get('flat_pct', 0):.0f}%", 9.3 * sc, COL_TEXT_DIM)
                lbl_col = COL_MAGENTA if uc > 0 else (COL_CYAN if us > 0 else COL_TEXT_DIM)
                _draw_text(bx1, ry, f"LABELS: +{uc}C / -{us}S", 9.3 * sc, lbl_col, "RIGHT")

                ry -= 15.0 * sc
                _draw_text(
                    bx0, ry,
                    f"SHADING SPLITS: {an.get('shading_splits', 0)}  |  ASPECT: {an.get('aspect_ratio', 1.0):.1f}:1",
                    9.0 * sc, COL_TEXT_DIM,
                )
                if HUD_STATE["elapsed"] > 0.0:
                    _draw_text(bx1, ry, f"LAST: {_fmt_timer(HUD_STATE['elapsed'])}", 9.0 * sc, COL_GREEN, "RIGHT")

                cy -= (box_h + 12.0 * sc)

                # Decision Engine Strategy Strip
                rec_p = an.get("rec_preset", "SMART_AUTO")
                rec_r = str(an.get("rec_repair", "auto")).upper()
                rec_a = float(an.get("rec_crease_angle", 35.0))
                _draw_text(x + pad, cy - 10.0 * sc, "AUTO STRATEGY DECISION", 9.0 * sc, COL_CYAN)
                _draw_text(x + w - pad, cy - 10.0 * sc, f"{rec_p}  ·  {rec_a:.0f}deg", 9.5 * sc, COL_GREEN, "RIGHT")
                cy -= 16.0 * sc
                _draw_text(x + pad, cy - 8.0 * sc, f"REPAIR: {rec_r}  |  SHARP: {'ON' if an.get('rec_preserve_sharp', True) else 'OFF'}", 9.0 * sc, COL_TEXT_DIM)
                cy -= 14.0 * sc

                for reason in (an.get("reasons") or [])[:4]:
                    cy -= 14.5 * sc
                    _draw_text(x + pad, cy, f"> {reason[:58]}", 8.8 * sc, COL_TEXT)
    finally:
        gpu.state.blend_set("NONE")
        gpu.state.line_width_set(1.0)


# ---------------------------------------------------- interactive drag & hit
def event_to_hud_xy(event) -> tuple[float, float]:
    """Convert window-absolute event.mouse_x/y into the HUD-hosting WINDOW region coordinates."""
    rx, ry = HUD_STATE["region_origin"]
    return float(event.mouse_x) - rx, float(event.mouse_y) - ry


def is_over_header_event(event) -> bool:
    mx, my = event_to_hud_xy(event)
    return _point_in_rect(mx, my, HUD_STATE["header_rect"])


def is_over_panel_event(event) -> bool:
    mx, my = event_to_hud_xy(event)
    return _point_in_rect(mx, my, HUD_STATE["panel_rect"])


def is_over_header(mx: float, my: float) -> bool:
    return _point_in_rect(mx, my, HUD_STATE["header_rect"])


def is_over_panel(mx: float, my: float) -> bool:
    return _point_in_rect(mx, my, HUD_STATE["panel_rect"])


def _redraw_view3d(context):
    if context and context.screen:
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    elif context and context.area:
        context.area.tag_redraw()


def handle_hud_event(context, event) -> bool:
    """Handle LMB drag / collapse / close on the Holo HUD using window-absolute coords.

    Safe to call from modal operators launched from the N-panel (UI region) as well as 3D View!
    Returns True only when the event was actually consumed by the HUD.
    """
    s = getattr(context.scene, "remesher", None) if context and context.scene else None
    if s is None:
        HUD_STATE["dragging"] = False
        return False
    show = bool(getattr(s, "show_holo_hud", False)) or HUD_STATE["running"] or HUD_STATE["paint_active"]
    if not show:
        HUD_STATE["dragging"] = False
        return False

    mx, my = event_to_hud_xy(event)

    if HUD_STATE["dragging"]:
        if event.type == "MOUSEMOVE":
            s.hud_x = mx - HUD_STATE["drag_dx"]
            s.hud_y = my - HUD_STATE["drag_dy"]
            _redraw_view3d(context)
            return True
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            HUD_STATE["dragging"] = False
            _redraw_view3d(context)
            return True
        if event.type in {"RIGHTMOUSE", "ESC", "WINDOW_DEACTIVATE"}:
            HUD_STATE["dragging"] = False
            _redraw_view3d(context)
            return True
        return True

    if event.type == "LEFTMOUSE" and event.value == "PRESS":
        if _point_in_rect(mx, my, HUD_STATE["btn_close"]):
            s.show_holo_hud = False
            _redraw_view3d(context)
            return True
        if _point_in_rect(mx, my, HUD_STATE["btn_collapse"]):
            HUD_STATE["collapsed"] = not HUD_STATE["collapsed"]
            _redraw_view3d(context)
            return True
        if _point_in_rect(mx, my, HUD_STATE["header_rect"]):
            px, py, _, _ = HUD_STATE["panel_rect"]
            HUD_STATE["dragging"] = True
            HUD_STATE["drag_dx"] = mx - px
            HUD_STATE["drag_dy"] = my - py
            return True

    return False


# ----------------------------------------------------------- draw lifecycle
def ensure_hud_handler():
    if HUD_STATE["handler"] is None:
        try:
            HUD_STATE["handler"] = bpy.types.SpaceView3D.draw_handler_add(
                _draw_holo_hud, (), "WINDOW", "POST_PIXEL"
            )
        except Exception:
            HUD_STATE["handler"] = None


def remove_hud_handler():
    h = HUD_STATE.get("handler")
    if h is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        except Exception:
            pass
    HUD_STATE["handler"] = None
    HUD_STATE["dragging"] = False
