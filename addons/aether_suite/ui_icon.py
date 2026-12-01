"""Colour-coded panel icons for the Aether sidebar tab, rendered at load time (no image files shipped).

Each tool gets a white pictogram on its own coloured badge. This file is shared verbatim by every Aether add-on."""

import os
import shutil
import struct
import tempfile
import zlib

import bpy
import bpy.utils.previews
import numpy as np

# panel order in the Aether tab: hub, shot setup, surface fields that feed the sims, simulations, generators, utilities
ORDER = ("suite", "track", "fields", "smoke", "fluids", "particles", "cloth", "weaver", "softbody", "mpm",
         "fracture", "motion", "splash", "clouds", "tessera", "bridge", "bakes")

COLORS = {
    "suite": (234, 179, 8),       # gold
    "track": (203, 213, 225),     # silver
    "fields": (194, 65, 12),      # copper
    "smoke": (120, 132, 150),     # slate
    "fluids": (37, 99, 235),      # blue
    "particles": (249, 115, 22),  # orange
    "cloth": (217, 70, 239),      # magenta
    "weaver": (139, 92, 246),     # violet
    "softbody": (132, 204, 22),   # lime
    "mpm": (161, 98, 7),          # amber
    "fracture": (220, 38, 38),    # red
    "motion": (236, 72, 153),     # pink
    "splash": (20, 184, 166),     # teal
    "clouds": (56, 189, 248),     # sky
    "bridge": (22, 163, 74),      # green
    "bakes": (129, 120, 255),     # periwinkle
}

S = 128  # supersampled, box-filtered down to 32 px
_PX = 2.0 / S


def order(name):
    """Panel bl_order; 0 is reserved for the suite's search bar."""
    return ORDER.index(name) + 1


def shown(name, context):
    """False while the suite's search has focused a different tool."""
    s = getattr(context.window_manager, "aether_search", None)
    return not s or not s.focus or s.focus == name


# --------------------------------------------------------------------------- 2D signed distance helpers (y up)

def _grid():
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    return (xx + 0.5) / S * 2 - 1, 1 - (yy + 0.5) / S * 2


def circle(x, y, cx, cy, r):
    return np.hypot(x - cx, y - cy) - r


def rbox(x, y, cx, cy, hx, hy, r=0.0):
    qx, qy = np.abs(x - cx) - hx + r, np.abs(y - cy) - hy + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def seg(x, y, ax, ay, bx, by, r):
    px, py, dx, dy = x - ax, y - ay, bx - ax, by - ay
    h = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(px - dx * h, py - dy * h) - r


def polyline(x, y, pts, r):
    return np.minimum.reduce([seg(x, y, *pts[i], *pts[i + 1], r) for i in range(len(pts) - 1)])


def uneven_capsule(x, y, r1, r2, h):
    x = np.abs(x)
    b = (r1 - r2) / h
    a = np.sqrt(1 - b * b)
    k = -b * x + a * y
    return np.where(k < 0, np.hypot(x, y) - r1,
                    np.where(k > a * h, np.hypot(x, y - h) - r2, a * x + b * y - r1))


def union(*ds):
    return np.minimum.reduce(ds)


# --------------------------------------------------------------------------- pictograms

def g_suite(x, y):
    a = np.arctan2(y, x)
    teeth = np.clip(np.cos(8 * a) * 3 - 0.5, 0, 1)
    d = np.hypot(x, y) - (0.44 + 0.17 * teeth)
    return np.maximum(d, -circle(x, y, 0, 0, 0.18))


def g_track(x, y):
    corners = [polyline(x, y, ((sx * 0.72, sy * 0.3), (sx * 0.72, sy * 0.72), (sx * 0.3, sy * 0.72)), 0.085)
               for sx in (-1, 1) for sy in (-1, 1)]
    cross = union(seg(x, y, -0.26, 0, 0.26, 0, 0.06), seg(x, y, 0, -0.26, 0, 0.26, 0.06))
    return union(*corners, cross)


def g_fields(x, y):
    d = circle(x, y, -0.55, -0.55, 0.17)
    for r in (0.5, 0.88, 1.26):
        arc = np.abs(np.hypot(x + 0.55, y + 0.55) - r) - 0.075
        d = np.minimum(d, np.maximum(arc, rbox(x, y, 0, 0, 0.78, 0.78)))
    return d


def g_smoke(x, y):
    return union(circle(x, y, -0.42, -0.62, 0.13), circle(x, y, -0.2, -0.32, 0.19), circle(x, y, 0.1, 0.02, 0.25),
                 circle(x, y, -0.22, 0.4, 0.24), circle(x, y, 0.32, 0.42, 0.26))


def g_fluids(x, y):
    return uneven_capsule(x, y + 0.24, 0.4, 0.03, 0.88)


def g_particles(x, y):
    return union(circle(x, y, -0.45, 0.38, 0.15), circle(x, y, 0.12, 0.55, 0.11), circle(x, y, 0.48, 0.16, 0.17),
                 circle(x, y, -0.12, -0.04, 0.19), circle(x, y, 0.36, -0.46, 0.13), circle(x, y, -0.46, -0.48, 0.11))


def g_cloth(x, y):
    wave = 0.13 * np.sin(4.0 * x + 0.6)
    flag = np.maximum(np.abs(y - (0.2 + wave)) - 0.3, np.abs(x - 0.06) - 0.56)
    return union(flag, seg(x, y, -0.6, -0.75, -0.6, 0.62, 0.07))


def g_weaver(x, y):
    ds = [np.maximum(np.abs(x - (x0 + 0.17 * np.sin(2.6 * y + ph))) - 0.075, np.abs(y) - 0.68) for x0, ph in
          ((-0.4, 0.0), (0.0, 1.3), (0.4, 2.4))]
    return union(*ds)


def g_softbody(x, y):
    rx, ry = 0.62, 0.36
    ball = (np.hypot(x / rx, (y + 0.08) / ry) - 1) * ry
    return union(ball, rbox(x, y, 0, -0.62, 0.78, 0.06, 0.05))


def g_mpm(x, y):
    """A heap of particles: rows of 5, 4, 3, 2, 1 dots on a hex lattice."""
    s, rh = 0.36, 0.36 * 0.866
    yy = y + 0.62
    row = np.clip(np.round(yy / rh), 0, 4)
    off = (row % 2) * s / 2
    cx = np.round((x - off) / s) * s + off
    cy = row * rh - 0.62
    keep = np.abs(cx) <= (4 - row) * s / 2 + 1e-3
    dots = np.hypot(x - cx, y - cy) - 0.135
    return np.where(keep, dots, np.maximum(dots, 0.2))


def g_fracture(x, y):
    block = rbox(x, y, 0, 0, 0.6, 0.6, 0.1)
    crack = polyline(x, y, ((-0.18, 0.8), (0.12, 0.22), (-0.12, -0.04), (0.2, -0.8)), 0.1)
    chip = polyline(x, y, ((0.12, 0.22), (0.7, 0.34)), 0.08)
    return np.maximum(block, -union(crack, chip))


def g_motion(x, y):
    return union(*[rbox(x, y, i * 0.44, j * 0.44, 0.15, 0.15, 0.04) for i in (-1, 0, 1) for j in (-1, 0, 1)])


def g_splash(x, y):
    puddle = (np.hypot(x / 0.74, (y + 0.56) / 0.15) - 1) * 0.15
    spikes = [seg(x, y, bx, -0.48, tx, ty, 0.085) for bx, tx, ty in
              ((-0.36, -0.62, 0.16), (-0.12, -0.2, 0.36), (0.12, 0.2, 0.36), (0.36, 0.62, 0.16))]
    drops = [circle(x, y, cx, cy, 0.09) for cx, cy in ((-0.72, 0.46), (-0.26, 0.68), (0.26, 0.68), (0.72, 0.46))]
    return union(puddle, *spikes, *drops)


def g_clouds(x, y):
    d = union(circle(x, y, -0.38, -0.12, 0.27), circle(x, y, 0.04, 0.1, 0.38), circle(x, y, 0.42, -0.12, 0.25),
              rbox(x, y, 0.02, -0.26, 0.62, 0.14, 0.12))
    return np.maximum(d, -0.4 - y)


def g_bridge(x, y):
    ring = np.abs(circle(x, y, 0.56, 0, 0.18)) - 0.065
    return union(circle(x, y, -0.56, 0, 0.21), ring, seg(x, y, -0.32, 0, 0.26, 0, 0.07),
                 seg(x, y, 0.27, 0, 0.08, 0.2, 0.07), seg(x, y, 0.27, 0, 0.08, -0.2, 0.07))


def g_bakes(x, y):
    return union(*[rbox(x, y, 0, cy, 0.58, 0.14, 0.13) for cy in (0.44, 0.0, -0.44)])


GLYPHS = {k[2:]: v for k, v in globals().items() if k.startswith("g_")}


# --------------------------------------------------------------------------- rendering

def render(name):
    x, y = _grid()
    col = np.array(COLORS[name], np.float32)
    badge = rbox(x, y, 0, 0, 0.94, 0.94, 0.3)
    a_badge = np.clip(0.5 - badge / _PX, 0, 1)
    shade = (1.12 - 0.22 * (1 - y) / 2)[..., None]
    rgb = np.clip(col * shade, 0, 255)
    k = 0.84
    a_glyph = np.clip(0.5 - GLYPHS[name](x / k, y / k) * k / _PX, 0, 1)[..., None]
    rgb = rgb * (1 - a_glyph * 0.96) + 255.0 * a_glyph * 0.96
    img = np.dstack([rgb, a_badge * 255.0]).reshape(32, 4, 32, 4, 4).mean(axis=(1, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def write_png(path, rgba):
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


_pcoll = None
_dir = None


def icon(name):
    """icon_value for a panel header; renders the icon on first use."""
    global _pcoll, _dir
    if _pcoll is None:
        _pcoll = bpy.utils.previews.new()
        _dir = tempfile.mkdtemp(prefix="aether_icons_")
    if name not in _pcoll:
        path = os.path.join(_dir, name + ".png")
        write_png(path, render(name))
        _pcoll.load(name, path, "IMAGE")
    return _pcoll[name].icon_id


def unload():
    global _pcoll, _dir
    if _pcoll is not None:
        bpy.utils.previews.remove(_pcoll)
        _pcoll = None
    if _dir:
        shutil.rmtree(_dir, ignore_errors=True)
        _dir = None
