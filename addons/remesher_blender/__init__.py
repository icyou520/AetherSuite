"""Tessera for Blender: mathematical quad & feature-exact retopology engine.

Named after the Greek 'tessares' (four-sided geometric tile), Tessera preserves Marked Sharp
edges, Edge Creases, UV Seams, Material Boundaries & Slots, Vertex Group Density Painting,
Grease Pencil/Curve flow guides, PBR GLB textures, and Rig/Weight transfer.
Runs asynchronously in a background process so Blender stays fluid.
"""

bl_info = {
    "name": "Tessera",
    "author": "Tessera",
    "version": (0, 6, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Tessera",
    "description": "Tessera: mathematical quad, feature-exact hard-surface, creature & SubD retopology",
    "category": "Mesh",
}

import importlib.util
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import zlib

import bpy
import bpy.utils.previews
import numpy as np
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)
from mathutils import Matrix

from . import holo_hud, edge_tools

ADDON_DIR = os.path.dirname(os.path.abspath(__file__))
_DEPS = os.path.join(ADDON_DIR, "_deps")
if os.path.isdir(_DEPS) and _DEPS not in sys.path:
    sys.path.append(_DEPS)
CONFIG_FILE = os.path.join(ADDON_DIR, "remesher_config.json")

# --------------------------------------------------------- Color-Coded UI Icons
_TESSERA_ICONS = None
_TESSERA_ICON_DIR = None

_TIER_ICON_KEY = {
    "Auto": "tier_auto",
    "Low": "tier_low",
    "Low-Med": "tier_low_med",
    "Medium": "tier_medium",
    "High": "tier_high",
    "AAA": "tier_aaa",
    "AAA+": "tier_aaa_plus",
}

_CAT_SHORT = {
    "ALL": ("All", "cat_all"),
    "GAME": ("Game", "cat_game"),
    "HARD_SURFACE": ("Hard-Surf", "cat_hs"),
    "CHARACTER": ("Creature", "cat_char"),
    "FILM": ("Film/SubD", "cat_film"),
    "SPECIAL": ("Special", "cat_spec"),
}


def _write_rgba_png(path: str, rgba: np.ndarray) -> None:
    """Write an (H, W, 4) uint8 RGBA array as a valid PNG using stdlib zlib+struct only."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, 6))
        + _chunk(b"IEND", b"")
    )
    with open(path, "wb") as fh:
        fh.write(png)


def _render_badge(color_a, color_b=None, shape: str = "gem") -> np.ndarray:
    """Render a crisp anti-aliased 32x32 glowing RGBA icon badge."""
    size = 32
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size * 2.0 - 1.0
    v = (yy + 0.5) / size * 2.0 - 1.0
    c1 = np.array(color_a, dtype=np.float32)
    c2 = np.array(color_b if color_b is not None else color_a, dtype=np.float32)

    img = np.zeros((size, size, 4), dtype=np.float32)
    if shape == "logo":
        # Four glowing geometric quad tiles inside an obsidian rounded frame (Tessera emblem!)
        ax, ay = np.abs(u), np.abs(v)
        r_box = np.maximum(ax - 0.72, 0.0) ** 2 + np.maximum(ay - 0.72, 0.0) ** 2
        bg_a = np.clip((0.20 - np.sqrt(r_box)) / 0.06, 0.0, 1.0)
        img[..., :3] = np.array([22, 26, 36], dtype=np.float32)
        img[..., 3] = bg_a * 245.0
        tiles = [
            ((-0.62, -0.07), (-0.62, -0.07), (56, 189, 248)),   # Cyan
            ((0.07, 0.62), (-0.62, -0.07), (192, 132, 252)),    # Violet
            ((-0.62, -0.07), (0.07, 0.62), (45, 212, 191)),     # Emerald
            ((0.07, 0.62), (0.07, 0.62), (250, 204, 21)),       # Gold
        ]
        for (x0, x1), (y0, y1), col in tiles:
            dx = np.maximum(np.maximum(x0 - u, u - x1), 0.0)
            dy = np.maximum(np.maximum(y0 - v, v - y1), 0.0)
            dist = np.sqrt(dx * dx + dy * dy)
            a = np.clip((0.05 - dist) / 0.045, 0.0, 1.0)
            tcol = np.array(col, dtype=np.float32)
            # Subtle top-left specular sheen on each quad tile
            sheen = np.clip(1.12 - 0.25 * (u + v), 0.85, 1.18)[..., None]
            tc = np.clip(tcol * sheen, 0.0, 255.0)
            img[..., :3] = img[..., :3] * (1.0 - a[..., None]) + tc * a[..., None]
            img[..., 3] = np.maximum(img[..., 3], a * 255.0)
        return np.clip(img, 0, 255).astype(np.uint8)

    if shape == "gem":
        d = np.abs(u) + np.abs(v)
        radius = 0.82
    elif shape == "dot":
        d = np.sqrt(u * u + v * v)
        radius = 0.62
    else:  # "pill" / rounded square
        d = np.sqrt(np.maximum(np.abs(u) - 0.45, 0.0) ** 2 + np.maximum(np.abs(v) - 0.45, 0.0) ** 2)
        radius = 0.34

    t = np.clip((u + v + 1.4) / 2.8, 0.0, 1.0)[..., None]
    col = c1 * (1.0 - t) + c2 * t
    # Soft outer glow + crisp inner rim highlight
    glow = np.clip(1.0 - (d - radius) / 0.30, 0.0, 1.0) ** 2 * 0.38
    core = np.clip((radius - d) / 0.08, 0.0, 1.0)
    spec = np.clip(1.0 - np.sqrt((u + 0.24) ** 2 + (v + 0.28) ** 2) / 0.65, 0.0, 1.0) ** 2 * 0.38
    lit = np.clip(col * (0.90 + 0.25 * (1.0 - t)) + 255.0 * spec[..., None], 0.0, 255.0)
    alpha = np.clip(np.maximum(core, glow), 0.0, 1.0)
    img[..., :3] = lit
    img[..., 3] = alpha * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def _load_tessera_icons():
    global _TESSERA_ICONS, _TESSERA_ICON_DIR
    if _TESSERA_ICONS is not None:
        return _TESSERA_ICONS
    pcoll = bpy.utils.previews.new()
    icon_dir = tempfile.mkdtemp(prefix="tessera_icons_")
    _TESSERA_ICON_DIR = icon_dir
    specs = {
        "logo_tessera": ((0, 0, 0), None, "logo"),
        "tier_auto": ((45, 212, 191), (20, 184, 166), "gem"),
        "tier_low": ((148, 163, 184), (100, 116, 139), "gem"),
        "tier_low_med": ((56, 189, 248), (14, 165, 233), "gem"),
        "tier_medium": ((96, 165, 250), (59, 130, 246), "gem"),
        "tier_high": ((192, 132, 252), (147, 51, 234), "gem"),
        "tier_aaa": ((250, 204, 21), (234, 150, 12), "gem"),
        "tier_aaa_plus": ((244, 114, 182), (250, 204, 21), "gem"),
        "cat_all": ((45, 212, 191), (56, 189, 248), "dot"),
        "cat_game": ((52, 211, 153), (16, 185, 129), "dot"),
        "cat_hs": ((56, 189, 248), (37, 99, 235), "dot"),
        "cat_char": ((192, 132, 252), (236, 72, 153), "dot"),
        "cat_film": ((250, 204, 21), (245, 158, 11), "dot"),
        "cat_spec": ((251, 146, 60), (239, 68, 68), "dot"),
        "led_green": ((52, 211, 153), (16, 185, 129), "dot"),
        "led_amber": ((251, 191, 36), (245, 158, 11), "dot"),
        "led_red": ((248, 113, 113), (220, 38, 38), "dot"),
        "sec_parts": ((251, 146, 60), (234, 88, 12), "pill"),
        "sec_guides": ((250, 204, 21), (217, 119, 6), "pill"),
        "sec_shape": ((56, 189, 248), (2, 132, 199), "pill"),
        "sec_tex": ((192, 132, 252), (126, 34, 206), "pill"),
        "sec_out": ((52, 211, 153), (5, 150, 105), "pill"),
    }
    for name, (ca, cb, shape) in specs.items():
        path = os.path.join(icon_dir, f"{name}.png")
        _write_rgba_png(path, _render_badge(ca, cb, shape))
        pcoll.load(name, path, "IMAGE")
    _TESSERA_ICONS = pcoll
    return _TESSERA_ICONS


def _icon_id(name: str) -> int:
    pcoll = _TESSERA_ICONS or _load_tessera_icons()
    item = pcoll.get(name)
    return item.icon_id if item is not None else 0


def _unload_tessera_icons():
    global _TESSERA_ICONS, _TESSERA_ICON_DIR
    if _TESSERA_ICONS is not None:
        try:
            bpy.utils.previews.remove(_TESSERA_ICONS)
        except Exception:
            pass
        _TESSERA_ICONS = None
    if _TESSERA_ICON_DIR and os.path.isdir(_TESSERA_ICON_DIR):
        shutil.rmtree(_TESSERA_ICON_DIR, ignore_errors=True)
        _TESSERA_ICON_DIR = None


def _config_defaults():
    try:
        with open(CONFIG_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {}


# ---------------------------------------------------------------- preferences
class RemesherPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__ or __name__

    project_dir: StringProperty(
        name="Remesher Folder", subtype="DIR_PATH",
        default=_config_defaults().get("project_dir", ""),
        description="Folder containing the remesher core (with its .venv)")
    python_path: StringProperty(
        name="Python Override", subtype="FILE_PATH", default="",
        description="Optional: Python interpreter with the remesher dependencies installed")

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "project_dir")
        col.prop(self, "python_path")
        py, _, _ = core_command()
        if py:
            col.label(text=f"Core found: {py}", icon="CHECKMARK")
        else:
            col.label(text="Core not found: Blender-native fallback will be used", icon="ERROR")


def prefs():
    return bpy.context.preferences.addons[__package__ or __name__].preferences


def core_command():
    """Returns (python_executable, project_dir, extra_sys_path) or (None, None, None)."""
    # 1) Self-contained Blender Extension mode: remesher + wheels bundled right inside Blender!
    bundled_pkg = os.path.isdir(os.path.join(ADDON_DIR, "remesher"))
    if bundled_pkg and importlib.util.find_spec("pymeshlab") is not None:
        return sys.executable, ADDON_DIR, [ADDON_DIR] + [p for p in sys.path if p]

    # 2) External project checkout / Portable ZIP mode.
    try:
        p = prefs()
        proj = bpy.path.abspath(p.project_dir) if p.project_dir else ""
        py = bpy.path.abspath(p.python_path) if p.python_path else ""
    except KeyError:
        proj, py = "", ""
    proj = proj or os.environ.get("REMESHER_PROJECT_DIR", "") or _config_defaults().get("project_dir", "")
    if not py and proj:
        for cand in (os.path.join(proj, ".venv", "bin", "python"),
                     os.path.join(proj, ".venv", "Scripts", "python.exe")):
            if os.path.isfile(cand):
                py = cand
                break
    if py and os.path.isfile(py) and proj and os.path.isdir(os.path.join(proj, "remesher")):
        return py, proj, [proj]
    return None, None, None


# ----------------------------------------------------------------- settings
TRI_STATE = [("AUTO", "Auto", ""), ("ON", "On", ""), ("OFF", "Off", "")]


def _vgroup_items(self, context):
    items = [("NONE", "None", "Uniform / curvature-adaptive density")]
    obj = context.active_object if context else None
    if obj and obj.type == "MESH":
        for vg in obj.vertex_groups:
            items.append((vg.name, vg.name, f"Paint denser topology with '{vg.name}'"))
    return items


def _guide_obj_poll(self, obj):
    return obj.type in ("CURVE", "GPENCIL", "GREASEPENCIL")


def _tag_view3d_redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _on_overlay_toggle(self, context):
    if self.show_overlay:
        obj = getattr(context, "active_object", None) if context else None
        if obj and obj.type == "MESH":
            self.overlay_target = obj.name
        _ensure_overlay_handler()
    else:
        self.overlay_target = ""
        _remove_overlay_handler()
    _OVERLAY_STATE["cache_key"] = None
    _tag_view3d_redraw()


def _on_overlay_param_change(self, context):
    _OVERLAY_STATE["cache_key"] = None
    if getattr(self, "show_overlay", False):
        _tag_view3d_redraw()


def _on_hud_toggle(self, context):
    if self.show_holo_hud:
        holo_hud.ensure_hud_handler()
        obj = getattr(context, "active_object", None) if context else None
        if obj and obj.type == "MESH" and obj.data:
            edge_tools.deep_analyze_blender_object(obj, self)
    else:
        if not holo_hud.HUD_STATE["running"] and not holo_hud.HUD_STATE["paint_active"]:
            holo_hud.remove_hud_handler()
    _tag_view3d_redraw()


# ------------------------------------------------------------ shared preset catalog
_PRESETS_CACHE = None
_PRESET_ENUM_REF = []  # keep strong Python ref so Blender EnumProperty strings stay alive
_PRESET_LEGACY_MAP = {
    "HARD_SURFACE": "HS_SUBD_CLEAN",
    "CREATURE": "CHAR_CREATURE",
    "GAME": "GAME_PROP",
    "SUBD": "SUBD_AAA",
    "AUTO": "SMART_AUTO",
}


def _load_presets_catalog():
    """Load the shared 20-preset catalog from remesher/presets.py (zero duplication)."""
    global _PRESETS_CACHE
    if _PRESETS_CACHE is not None:
        return _PRESETS_CACHE
    candidates = [
        os.path.join(ADDON_DIR, "remesher", "presets.py"),
        os.path.join(ADDON_DIR, "core", "remesher", "presets.py"),
        os.path.join(os.path.dirname(os.path.dirname(ADDON_DIR)), "remesher", "presets.py"),
    ]
    env_dir = os.environ.get("REMESHER_PROJECT_DIR")
    if env_dir:
        candidates.insert(0, os.path.join(env_dir, "remesher", "presets.py"))
    cfg = os.path.join(ADDON_DIR, "remesher_config.json")
    if os.path.isfile(cfg):
        try:
            with open(cfg) as fh:
                pdir = json.load(fh).get("project_dir")
            if pdir:
                candidates.insert(0, os.path.join(pdir, "remesher", "presets.py"))
        except Exception:
            pass
    for path in candidates:
        if os.path.isfile(path):
            try:
                spec = importlib.util.spec_from_file_location("_remesher_presets", path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                _PRESETS_CACHE = (list(mod.CATEGORIES), [p.to_dict() for p in mod.PRESETS])
                return _PRESETS_CACHE
            except Exception:
                pass
    # Minimal fallback if addon file was copied standalone without remesher core.
    _PRESETS_CACHE = (
        [("ALL", "All Presets")],
        [{
            "id": "SMART_AUTO", "category": "GAME", "tier": "Auto",
            "name": "Smart Auto (Recommended)", "tagline": "Auto-diagnoses mesh and picks optimal settings",
            "description": "Analyzes your mesh automatically and picks optimal topology, repair & symmetry.",
            "best_for": "Any asset", "budget_label": "Auto", "speed": "Balanced",
            "tags": ["Auto Topology", "Auto Symmetry"], "settings": {"mode": "game"},
        }],
    )
    return _PRESETS_CACHE


def _get_preset_dict(preset_id: str):
    _, presets = _load_presets_catalog()
    key = _PRESET_LEGACY_MAP.get(preset_id, preset_id)
    for p in presets:
        if p["id"] == key:
            return p
    return presets[0] if presets else None


_PRESET_CAT_REF: list[tuple] = []


def _preset_category_items(self, context):
    global _PRESET_CAT_REF
    cats, _ = _load_presets_catalog()
    _PRESET_CAT_REF = [
        (cid, _CAT_SHORT.get(cid, (lbl, "cat_all"))[0], f"Show {lbl} presets",
         _icon_id(_CAT_SHORT.get(cid, (lbl, "cat_all"))[1]), idx)
        for idx, (cid, lbl) in enumerate(cats)
    ]
    return _PRESET_CAT_REF


def _preset_items(self, context):
    global _PRESET_ENUM_REF
    _, presets = _load_presets_catalog()
    cat = getattr(self, "preset_category", "ALL")
    filtered = presets if cat == "ALL" else [p for p in presets if p["category"] == cat]
    if not filtered:
        filtered = presets
    _PRESET_ENUM_REF = [
        (
            p["id"],
            f"[{p['tier']}] {p['name']}",
            f"{p['tagline']} ({p['budget_label']} · {p['speed']})",
            _icon_id(_TIER_ICON_KEY.get(p.get("tier", "Auto"), "tier_auto")),
            idx,
        )
        for idx, p in enumerate(filtered)
    ]
    return _PRESET_ENUM_REF


def _apply_preset_to_settings(s, preset_id: str) -> dict | None:
    p = _get_preset_dict(preset_id)
    if p is None:
        return None
    st = p.get("settings", {})

    def _tri(v, default="AUTO"):
        if v is None:
            return default
        sval = str(v).upper()
        return sval if sval in ("AUTO", "ON", "OFF") else default

    s.mode = st.get("mode", "game")
    s.topology = st.get("topology", "auto")
    s.target_faces = int(st.get("faces", 0))
    s.quality = st.get("quality", "balanced")
    s.repair = st.get("repair", "auto")
    s.part_mode = st.get("part_mode", "auto")
    s.per_part = bool(st.get("per_part", True))
    s.symmetry = st.get("symmetry", "auto")
    s.preserve_sharp = bool(st.get("preserve_sharp", True))
    s.crease_angle = float(st.get("crease_angle", 35.0))
    s.adaptive = bool(st.get("adaptive", True))
    s.subdiv_ready = _tri(st.get("subdiv_ready", "auto"))
    s.support_loops = _tri(st.get("support_loops", "auto"))
    s.self_heal = bool(st.get("self_heal", True))
    s.uv = _tri(st.get("uv", "auto"))
    s.bake_normal = _tri(st.get("bake_normal", "auto"))
    s.bake_albedo = _tri(st.get("bake_albedo", "auto"))
    ts = str(int(st.get("texture_size", 0)))
    s.texture_size = ts if ts in ("0", "1024", "2048", "4096", "8192") else "0"
    s.normal_convention = st.get("normal_convention", "opengl")
    s.lods = int(st.get("lods", -1))
    s.status = f"Preset: [{p['tier']}] {p['name']} ({p['budget_label']})"
    _OVERLAY_STATE["cache_key"] = None
    if getattr(s, "show_overlay", False):
        _tag_view3d_redraw()
    return p


def _on_category_change(self, context):
    _, presets = _load_presets_catalog()
    cat = self.preset_category
    filtered = presets if cat == "ALL" else [p for p in presets if p["category"] == cat]
    if filtered and all(p["id"] != self.preset_id for p in filtered):
        self.preset_id = filtered[0]["id"]


def _on_preset_change(self, context):
    _apply_preset_to_settings(self, self.preset_id)


class RemesherSettings(bpy.types.PropertyGroup):
    preset_category: EnumProperty(
        name="Category",
        items=_preset_category_items,
        description="Filter presets by workflow (Game, Hard-Surface, Characters, Film/Scans, Special)",
        update=_on_category_change,
    )
    preset_id: EnumProperty(
        name="Preset",
        items=_preset_items,
        description="Pick a ready-made quality preset (Low to AAA) — no advanced tweaking needed",
        update=_on_preset_change,
    )
    show_advanced: BoolProperty(
        name="Advanced Settings",
        default=False,
        description="Expand or collapse all advanced topology, guide, baking & output panels",
    )

    mode: EnumProperty(name="Target", items=[
        ("game", "Game", "Low poly, UVs, baked normal map, LODs"),
        ("photoreal", "Photoreal", "Clean quads, subdivision-ready cage")], default="game")
    topology: EnumProperty(name="Topology", items=[
        ("auto", "Auto", "Feature-exact triangles for game CAD, clean quads for organic & photoreal"),
        ("quad", "Quads", "100% pure quads"), ("tri", "Triangles", "Triangles")], default="auto")
    target_faces: IntProperty(name="Target Faces", default=0, min=0,
                              description="0 = automatic (smallest count meeting a fidelity tolerance)")
    quality: EnumProperty(name="Quality", items=[
        ("fast", "Fast", "Fastest run"), ("balanced", "Balanced", "Race strategies (recommended)"),
        ("best", "Best", "Race every strategy + maximum relaxation")], default="balanced")
    repair: EnumProperty(name="Repair", items=[
        ("auto", "Auto", "Diagnose and escalate only as needed"), ("light", "Light", ""),
        ("rebuild", "Rebuild", "Force watertight volumetric rebuild"),
        ("sdf", "SDF Dual Contour", "Volumetric SDF + Hermite QEF Dual Contouring (watertight + razor-sharp 90° creases)"),
        ("off", "Off", "")], default="auto")

    # Parts & Symmetry
    part_mode: EnumProperty(name="Parts", items=[
        ("auto", "Auto Hybrid", "Fuse overlapping/embedded parts (teeth, kitbash); keep cloth & separate parts smart"),
        ("fuse", "Fuse All (Single Shell)", "Merge all parts into one unified watertight mesh (zero floaters)"),
        ("separate", "Keep Separate", "Remesh every part independently without boolean fusion"),
        ("main_only", "Main Shell Only", "Keep only the largest shell and drop floating fragments")],
        default="auto")
    min_part_pct: FloatProperty(name="Min Part Size (%)", default=0.0, min=0.0, max=25.0,
                                description="Drop disconnected islands smaller than this % of total area (0 = auto)")
    symmetry: EnumProperty(name="Symmetry", items=[
        ("auto", "Auto", "Detect bilateral symmetry plane automatically"),
        ("x", "X", ""), ("y", "Y", ""), ("z", "Z", ""), ("off", "Off", "")],
        default="auto", update=_on_overlay_param_change)
    per_part: BoolProperty(name="Hybrid Per-Part", default=True,
                           description="Classify and remesh armor, organic parts, and thin cloth separately")
    merge_parts: EnumProperty(name="Merge Overlaps", items=TRI_STATE, default="AUTO")

    # Hard-surface & SubD
    preserve_sharp: BoolProperty(name="Preserve Hard Edges", default=True, update=_on_overlay_param_change)
    crease_angle: FloatProperty(name="Crease Angle", default=35.0, min=1.0, max=90.0,
                                update=_on_overlay_param_change)
    subdiv_ready: EnumProperty(name="Subdivision Ready", items=TRI_STATE, default="AUTO")
    support_loops: EnumProperty(name="Support Loops", items=TRI_STATE, default="AUTO",
                                description="Insert pure-quad holding loops along hard edges for SubD")
    self_heal: BoolProperty(name="Self-Heal Pockets", default=True,
                            description="Automatically repair poor elements and refine high-error pockets")

    # Native Blender Constraints & Guides
    respect_sharp: BoolProperty(name="Marked Sharp Edges", default=True, update=_on_overlay_param_change,
                                description="Lock edges marked Sharp in Blender as exact loops")
    respect_creases: BoolProperty(name="Edge Creases", default=True, update=_on_overlay_param_change,
                                  description="Lock creased edges as exact loops")
    respect_seams: BoolProperty(name="UV Seams", default=True, update=_on_overlay_param_change,
                                description="Align quad loops to Blender UV seams")
    respect_materials: BoolProperty(name="Material Borders", default=True, update=_on_overlay_param_change,
                                    description="Lock loops along material boundaries and transfer all material slots")
    adaptive: BoolProperty(name="Auto Detail Density", default=True,
                           description="Automatically concentrate quads on high-detail anatomy (faces, eyes, hands, teeth)")
    density_vgroup: EnumProperty(name="Density VGroup", items=_vgroup_items,
                                 description="Vertex group painted to boost local polygon density")
    density_strength: FloatProperty(name="Density Boost", default=2.5, min=1.0, max=5.0,
                                    description="How much denser painted areas become")
    guide_object: PointerProperty(name="Flow Guide", type=bpy.types.Object, poll=_guide_obj_poll,
                                  update=_on_overlay_param_change,
                                  description="Optional Curve or Grease Pencil strokes drawn on the mesh to steer loops")
    show_overlay: BoolProperty(name="Diagnostic Overlay", default=False, update=_on_overlay_toggle,
                               description="Preview sharp edges, symmetry plane, holes, non-manifold edges & floating parts on the chosen mesh only")
    overlay_target: StringProperty(name="Overlay Target", default="", options={"HIDDEN"})
    show_holo_hud: BoolProperty(name="Holographic HUD", default=False, update=_on_hud_toggle,
                                description="Show movable sci-fi holographic telemetry & deep analyzer overlay in the 3D Viewport")
    hud_x: FloatProperty(name="HUD X", default=24.0, options={"HIDDEN"})
    hud_y: FloatProperty(name="HUD Y", default=-1.0, options={"HIDDEN"})

    # UVs, Baking, Rig & Output
    uv: EnumProperty(name="UVs", items=TRI_STATE, default="AUTO")
    bake_normal: EnumProperty(name="Bake Normal", items=TRI_STATE, default="AUTO")
    bake_engine: EnumProperty(name="Bake Engine", items=[
        ("FAST", "Fast Built-In", "Instant tangent-space bake inside the engine"),
        ("CYCLES", "Cycles Cage", "Blender Cycles selected-to-active cage bake (best for deep cavities)")],
        default="FAST")
    bake_albedo: EnumProperty(name="Bake Albedo", items=TRI_STATE, default="AUTO")
    texture_size: EnumProperty(name="Texture Size", items=[
        ("0", "Auto", ""), ("1024", "1K", ""), ("2048", "2K", ""), ("4096", "4K", ""), ("8192", "8K", "")],
        default="0")
    normal_convention: EnumProperty(name="Normal Map", items=[
        ("opengl", "OpenGL (Blender/Unity/Godot)", ""), ("directx", "DirectX (Unreal)", "")], default="opengl")
    lods: IntProperty(name="LODs", default=-1, min=-1, max=6, description="-1 = automatic")
    import_lods: BoolProperty(name="Import LODs", default=True)
    transfer_weights: BoolProperty(name="Transfer Rig / VGroups", default=True,
                                   description="Transfer Vertex Groups & Armature modifier so rigged models stay rigged")
    hide_original: BoolProperty(name="Hide Original", default=True)
    show_wire: BoolProperty(name="Show Wireframe on Result", default=False)
    add_subsurf: BoolProperty(name="Add Subdivision Modifier", default=True,
                              description="For subdivision-ready results")
    force_native: BoolProperty(name="Use Blender-Native Engine", default=False,
                               description="Skip the core engine and use QuadriFlow/Decimate")

    status: StringProperty(default="")
    progress: FloatProperty(default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    running: BoolProperty(default=False)


def cli_args(s: RemesherSettings, bake_normal_override: str | None = None):
    bn = bake_normal_override or s.bake_normal
    a = ["--mode", s.mode, "--topology", s.topology, "--faces", str(s.target_faces),
         "--quality", s.quality, "--repair", s.repair, "--crease-angle", f"{s.crease_angle:.3f}",
         "--part-mode", s.part_mode, "--min-part-pct", f"{s.min_part_pct:.3f}",
         "--density-strength", f"{s.density_strength:.3f}",
         "--symmetry", s.symmetry, "--texture-size", s.texture_size,
         "--normal-convention", s.normal_convention, "--lods", str(s.lods)]
    if not s.preserve_sharp:
        a.append("--no-sharp")
    if not s.per_part:
        a.append("--no-per-part")
    if not s.self_heal:
        a.append("--no-heal")
    if not s.adaptive:
        a.append("--no-adaptive")
    for flag, val in (("--merge-parts", s.merge_parts), ("--subdiv-ready", s.subdiv_ready),
                      ("--support-loops", s.support_loops), ("--uv", s.uv),
                      ("--bake-normal", bn), ("--bake-albedo", s.bake_albedo)):
        a += [flag, val.lower()]
    return a


# ------------------------------------------------------------------ native bridge
def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "mesh"


def _tree_has_image(nt) -> bool:
    if not nt:
        return False
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            return True
        if n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
            if _tree_has_image(n.node_tree):
                return True
    return False


def _has_image_textures(obj) -> bool:
    for mat in obj.data.materials:
        if mat and mat.use_nodes and _tree_has_image(mat.node_tree):
            return True
    if getattr(obj.data, "color_attributes", None) and len(obj.data.color_attributes) > 0:
        return True
    return False


def _extract_guide_segments(guide_obj) -> np.ndarray:
    """Sample 3D polylines from a Blender Curve or Grease Pencil object into (K, 2, 3) segments."""
    if guide_obj is None:
        return np.zeros((0, 2, 3), dtype=np.float64)
    mw = guide_obj.matrix_world
    segs = []
    if guide_obj.type == "CURVE":
        deps = bpy.context.evaluated_depsgraph_get()
        ev = guide_obj.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            vs = np.array([list(mw @ v.co) for v in me.vertices], dtype=np.float64)
            if len(vs) and len(me.edges):
                es = np.array([[e.vertices[0], e.vertices[1]] for e in me.edges], dtype=np.int64)
                segs.append(np.stack([vs[es[:, 0]], vs[es[:, 1]]], axis=1))
        finally:
            ev.to_mesh_clear()
    elif guide_obj.type in ("GPENCIL", "GREASEPENCIL"):
        gp = guide_obj.data
        for layer in getattr(gp, "layers", ()):
            frame = getattr(layer, "current_frame", None)
            if callable(frame):
                frame = frame()
            if frame is None:
                frame = getattr(layer, "active_frame", None)
            if frame is None:
                continue
            # Blender 5.x GPv3 (drawing.strokes) or 4.2 GPv2 (frame.strokes).
            drawing = getattr(frame, "drawing", None)
            strokes = getattr(drawing, "strokes", None) if drawing is not None else getattr(frame, "strokes", ())
            for st in strokes:
                pts = [mw @ p.co if hasattr(p, "co") else mw @ p.position for p in st.points]
                if len(pts) >= 2:
                    arr = np.array([list(p) for p in pts], dtype=np.float64)
                    segs.append(np.stack([arr[:-1], arr[1:]], axis=1))
    return np.vstack(segs) if segs else np.zeros((0, 2, 3), dtype=np.float64)


def export_blender_bridge(obj, npz_path: str, s: RemesherSettings):
    """Export evaluated mesh + Blender Sharp/Crease/Seam/Material/Density/Guide hints directly."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh(preserve_all_data_layers=True, depsgraph=deps)
    try:
        me.calc_loop_triangles()
        nV = len(me.vertices)
        nT = len(me.loop_triangles)
        if nV == 0 or nT == 0:
            raise RuntimeError(f"Object '{obj.name}' has no faces")

        coords = np.empty(nV * 3, dtype=np.float64)
        me.vertices.foreach_get("co", coords)
        verts = coords.reshape(nV, 3)
        mw = np.array(obj.matrix_world, dtype=np.float64)
        verts = (verts @ mw[:3, :3].T) + mw[:3, 3]

        tris = np.empty(nT * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(nT, 3)

        face_mats = np.empty(nT, dtype=np.int32)
        me.loop_triangles.foreach_get("material_index", face_mats)
        mat_names = [m.name if m else "" for m in obj.data.materials]

        # Collect constrained edge segments in world space, PLUS separate visual sharp/crease
        # edges detected from Blender's actual rendered corner_normals (Shade Smooth vs Flat,
        # Smooth by Angle / Auto Smooth, Mark Sharp, Weighted Normals, custom split normals).
        nE = len(me.edges)
        ev_idx = np.empty(nE * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", ev_idx)
        ev_idx = ev_idx.reshape(nE, 2)
        feat_mask = np.zeros(nE, dtype=bool)
        shading_mask = np.zeros(nE, dtype=bool)

        if s.respect_sharp:
            attr = me.attributes.get("sharp_edge")
            if attr is not None and attr.domain == "EDGE":
                buf = np.zeros(nE, dtype=bool)
                attr.data.foreach_get("value", buf)
                feat_mask |= buf
                shading_mask |= buf
            elif nE and hasattr(me.edges[0], "use_edge_sharp"):
                buf = np.zeros(nE, dtype=bool)
                me.edges.foreach_get("use_edge_sharp", buf)
                feat_mask |= buf
                shading_mask |= buf

        if s.respect_creases:
            attr = me.attributes.get("crease_edge")
            if attr is not None and attr.domain == "EDGE":
                buf = np.zeros(nE, dtype=np.float32)
                attr.data.foreach_get("value", buf)
                cm = buf > 0.2
                feat_mask |= cm
                shading_mask |= cm

        # Detect true visual shading-normal splits directly from Blender's evaluated corner_normals
        # using 100% vectorized NumPy (handles 2M+ triangle dense meshes in ~0.15s with minimal RAM).
        has_shading_info = False
        nL = len(me.loops)
        l_e = None
        try:
            if nL and len(me.polygons) and hasattr(me, "corner_normals"):
                cn = np.empty(nL * 3, dtype=np.float32)
                me.corner_normals.foreach_get("vector", cn)
                cn = cn.reshape(nL, 3)
                l_v = np.empty(nL, dtype=np.int64)
                l_e = np.empty(nL, dtype=np.int64)
                me.loops.foreach_get("vertex_index", l_v)
                me.loops.foreach_get("edge_index", l_e)
                cos_split = float(math.cos(math.radians(15.0)))
                keys = l_e * (nV + 1) + l_v
                order = np.argsort(keys, kind="mergesort")
                ks = keys[order]
                same = ks[1:] == ks[:-1]
                if np.any(same):
                    i0 = order[:-1][same]
                    i1 = order[1:][same]
                    dots = np.einsum("ij,ij->i", cn[i0], cn[i1])
                    split_edges = l_e[i0][dots < cos_split]
                    if len(split_edges):
                        shading_mask[split_edges] = True
                has_shading_info = True
        except Exception:
            has_shading_info = False

        if s.respect_seams:
            attr = me.attributes.get("uv_seam")
            if attr is not None and attr.domain == "EDGE":
                buf = np.zeros(nE, dtype=bool)
                attr.data.foreach_get("value", buf)
                feat_mask |= buf
            elif nE and hasattr(me.edges[0], "use_seam"):
                buf = np.zeros(nE, dtype=bool)
                me.edges.foreach_get("use_seam", buf)
                feat_mask |= buf

        if s.respect_materials and len(obj.data.materials) > 1 and len(me.polygons) and nL:
            if l_e is None:
                l_e = np.empty(nL, dtype=np.int64)
                me.loops.foreach_get("edge_index", l_e)
            nP = len(me.polygons)
            p_tot = np.empty(nP, dtype=np.int32)
            p_mat = np.empty(nP, dtype=np.int32)
            me.polygons.foreach_get("loop_total", p_tot)
            me.polygons.foreach_get("material_index", p_mat)
            l_mat = np.repeat(p_mat, p_tot)
            e_ord = np.argsort(l_e, kind="mergesort")
            es = l_e[e_ord]
            ms_arr = l_mat[e_ord]
            mat_diff = (es[1:] == es[:-1]) & (ms_arr[1:] != ms_arr[:-1])
            if np.any(mat_diff):
                feat_mask[es[1:][mat_diff]] = True

        # Artist explicit edge overrides from Tessera Quick Edge Labeler (+1=FORCE CREASE, -1=FORCE SMOOTH).
        user_crease_count = 0
        smooth_override_segments = np.zeros((0, 2, 3), dtype=np.float64)
        lbl_attr = me.attributes.get(edge_tools.EDGE_LABEL_ATTR)
        if lbl_attr is not None and lbl_attr.domain == "EDGE" and lbl_attr.data_type == "INT" and len(lbl_attr.data) == nE:
            elbl = np.zeros(nE, dtype=np.int32)
            lbl_attr.data.foreach_get("value", elbl)
            force_c = elbl > 0
            force_s = elbl < 0
            if force_c.any():
                feat_mask |= force_c
                shading_mask |= force_c
                user_crease_count = int(force_c.sum())
            if force_s.any():
                feat_mask &= ~force_s
                shading_mask &= ~force_s
                sm_e = ev_idx[force_s]
                smooth_override_segments = np.stack([verts[sm_e[:, 0]], verts[sm_e[:, 1]]], axis=1)

        seg_chunks = []
        if feat_mask.any():
            fe = ev_idx[feat_mask]
            seg_chunks.append(np.stack([verts[fe[:, 0]], verts[fe[:, 1]]], axis=1))
        if s.guide_object is not None:
            gsegs = _extract_guide_segments(s.guide_object)
            if len(gsegs):
                seg_chunks.append(gsegs)
        feature_segments = np.vstack(seg_chunks) if seg_chunks else np.zeros((0, 2, 3), dtype=np.float64)
        if shading_mask.any():
            se_idx = ev_idx[shading_mask]
            shading_sharp_segments = np.stack([verts[se_idx[:, 0]], verts[se_idx[:, 1]]], axis=1)
        else:
            shading_sharp_segments = np.zeros((0, 2, 3), dtype=np.float64)

        # Optional Vertex Group density map.
        density_values = None
        if s.density_vgroup and s.density_vgroup != "NONE" and s.density_vgroup in obj.vertex_groups:
            vg_idx = obj.vertex_groups[s.density_vgroup].index
            dw = np.zeros(nV, dtype=np.float32)
            for vi, v in enumerate(me.vertices):
                for g in v.groups:
                    if g.group == vg_idx:
                        dw[vi] = g.weight
                        break
            if float(dw.max()) > 1e-4:
                density_values = dw

        payload = {
            "vertices": verts,
            "faces": tris,
            "face_materials": face_mats,
            "meta": np.array(json.dumps({
                "material_names": mat_names,
                "has_shading_info": bool(has_shading_info),
                "user_crease_count": int(user_crease_count),
            })),
        }
        if len(feature_segments):
            payload["feature_segments"] = feature_segments
        if len(shading_sharp_segments):
            payload["shading_sharp_segments"] = shading_sharp_segments
        if len(smooth_override_segments):
            payload["smooth_override_segments"] = smooth_override_segments
        if density_values is not None:
            payload["density_values"] = density_values
        np.savez(npz_path, **payload)
    finally:
        ev.to_mesh_clear()


def export_object_glb(obj, path):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=False, export_materials="EXPORT", export_animations=False,
                              export_skins=False, export_morph=False)


def import_obj(path):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    return [o for o in bpy.data.objects if o not in before]


def import_glb_raw(path):
    """Import a GLB that holds raw (Z-up) coordinates, undoing the importer's axis swap."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    fix = Matrix.Rotation(-math.pi / 2, 4, "X")
    for o in new:
        if o.parent is None:
            o.matrix_world = fix @ o.matrix_world
    return [o for o in new if o.type == "MESH"]


def build_material(name, files):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if files.get("albedo"):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(files["albedo"], check_existing=True)
        tex.location = (-500, 250)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if files.get("metallic_roughness"):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(files["metallic_roughness"], check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        tex.location = (-700, 30)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-360, 30)
        nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    if files.get("normal"):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(files["normal"], check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        tex.location = (-700, -200)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-300, -200)
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def apply_creases(obj, path, is_subdiv: bool = True):
    """Apply crisp native Blender `sharp_edge` (split normals / viewport Mark Sharp) on every
    hard edge, plus `crease_edge = 1.0` when SubD modifier is enabled."""
    with open(path) as fh:
        pairs = json.load(fh)["edges"]
    me = obj.data
    nE = len(me.edges)
    lut = {tuple(sorted(e.vertices)): e.index for e in me.edges}
    sharp_vals = [False] * nE
    crease_vals = [0.0] * nE
    hit = 0
    for a, b in pairs:
        i = lut.get((min(a, b), max(a, b)))
        if i is not None:
            sharp_vals[i] = True
            crease_vals[i] = 1.0
            hit += 1
    if hit:
        s_attr = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
        s_attr.data.foreach_set("value", sharp_vals)
        if is_subdiv:
            c_attr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", "FLOAT", "EDGE")
            c_attr.data.foreach_set("value", crease_vals)
    return hit


def transfer_vertex_groups_and_rig(src_obj, res_obj):
    """Transfer all Vertex Groups (including Armature weights) and copy Armature modifiers."""
    if not src_obj.vertex_groups:
        return
    for vg in src_obj.vertex_groups:
        if vg.name not in res_obj.vertex_groups:
            res_obj.vertex_groups.new(name=vg.name)
    mod = res_obj.modifiers.new("_Remesher_Transfer", "DATA_TRANSFER")
    mod.object = src_obj
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.select_all(action="DESELECT")
    res_obj.select_set(True)
    bpy.context.view_layer.objects.active = res_obj
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception:
        res_obj.modifiers.remove(mod)
    for m in src_obj.modifiers:
        if m.type == "ARMATURE" and m.object is not None:
            am = res_obj.modifiers.new(m.name, "ARMATURE")
            am.object = m.object
            am.use_vertex_groups = m.use_vertex_groups
            am.use_bone_envelopes = m.use_bone_envelopes


def run_cycles_cage_normal_bake(src_obj, res_obj, out_png: str, tex_size: int):
    """Bake a high-precision tangent-space normal map via Cycles Selected-to-Active cage."""
    scene = bpy.context.scene
    prev_engine = scene.render.engine
    prev_samples = scene.cycles.samples if hasattr(scene, "cycles") else 16
    was_hidden = src_obj.hide_get()
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 16
        scene.render.bake.use_selected_to_active = True
        dims = max(res_obj.dimensions)
        scene.render.bake.cage_extrusion = max(dims * 0.02, 1e-4)
        scene.render.bake.margin = 16

        img = bpy.data.images.new(f"{res_obj.name}_normal", width=tex_size, height=tex_size)
        img.colorspace_settings.name = "Non-Color"
        img.filepath_raw = out_png
        img.file_format = "PNG"

        mat = res_obj.active_material or bpy.data.materials.new(f"{res_obj.name}_mat")
        if not res_obj.data.materials:
            res_obj.data.materials.append(mat)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-700, -200)
        for n in nt.nodes:
            n.select = False
        tex.select = True
        nt.nodes.active = tex

        src_obj.hide_set(False)
        bpy.ops.object.select_all(action="DESELECT")
        src_obj.select_set(True)
        res_obj.select_set(True)
        bpy.context.view_layer.objects.active = res_obj
        bpy.ops.object.bake(type="NORMAL")
        img.save()

        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-300, -200)
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    finally:
        src_obj.hide_set(was_hidden)
        scene.render.engine = prev_engine
        if hasattr(scene, "cycles"):
            scene.cycles.samples = prev_samples


def finish_import(src_obj, files, report, s: RemesherSettings, tmp_dir: str):
    new = [o for o in import_obj(files["obj"]) if o.type == "MESH"]
    if not new:
        raise RuntimeError("Import produced no mesh")
    res = new[0]
    res.name = f"{src_obj.name}_remesh"
    res.data.name = res.name
    for p in res.data.polygons:
        p.use_smooth = True

    # Link to source object's collections BEFORE modifiers/bakes.
    for coll in src_obj.users_collection:
        if res.name not in coll.objects:
            coll.objects.link(res)
    for coll in list(res.users_collection):
        if coll not in src_obj.users_collection:
            coll.objects.unlink(res)

    # Transfer original Material Slots + exact per-face material assignments when preserved,
    # OR build the baked PBR material when game textures were baked.
    has_baked = bool(files.get("albedo") or files.get("normal"))
    has_mat_map = bool(files.get("materials")) and len(src_obj.data.materials) > 0
    if has_baked:
        res.data.materials.clear()
        res.data.materials.append(build_material(f"{res.name}_mat", files))
    elif has_mat_map:
        res.data.materials.clear()
        for m in src_obj.data.materials:
            res.data.materials.append(m)
        mats = np.load(files["materials"])
        if len(mats) == len(res.data.polygons):
            mats = np.clip(mats, 0, max(len(res.data.materials) - 1, 0))
            res.data.polygons.foreach_set("material_index", mats.tolist())
    elif src_obj.data.materials:
        res.data.materials.clear()
        res.data.materials.append(src_obj.active_material)

    subdiv = bool(report.get("settings", {}).get("subdiv_ready"))
    if files.get("creases"):
        apply_creases(res, files["creases"], is_subdiv=subdiv)

    # Optional Cycles Cage Normal Bake inside Blender.
    want_cycles = (s.bake_engine == "CYCLES" and res.data.uv_layers
                   and (s.bake_normal == "ON" or (s.bake_normal == "AUTO" and s.mode == "game")))
    if want_cycles:
        tsize = int(s.texture_size) if int(s.texture_size) > 0 else (2048 if s.mode == "game" else 4096)
        bake_png = os.path.join(tmp_dir, f"{safe_name(res.name)}_cycles_normal.png")
        try:
            run_cycles_cage_normal_bake(src_obj, res, bake_png, tsize)
        except Exception as e:
            print(f"[remesher] Cycles bake failed: {e!r}")

    # Transfer Vertex Groups & Armature skinning so rigged models stay rigged!
    if s.transfer_weights and src_obj.vertex_groups:
        transfer_vertex_groups_and_rig(src_obj, res)

    if subdiv and s.add_subsurf:
        mod = res.modifiers.new("Subdivision", "SUBSURF")
        mod.levels = 1
        mod.render_levels = 2
        mod.use_creases = True

    if s.import_lods:
        lod_files = sorted(k for k in files if k.startswith("lod"))
        if lod_files:
            lc = bpy.data.collections.new(f"{res.name}_LODs")
            src_obj.users_collection[0].children.link(lc)
            for k in lod_files:
                for o in import_glb_raw(files[k]):
                    o.name = f"{src_obj.name}_{k.upper()}"
                    for c in list(o.users_collection):
                        c.objects.unlink(o)
                    lc.objects.link(o)
                    o.hide_set(True)

    # Store rich HUD metadata & Before/After source link on the result object.
    inp = report.get("input", {})
    o = report.get("output", {})
    sym = report.get("symmetry")
    res["remesher_source"] = src_obj.name
    res["remesher_winner"] = str(report.get("winner", ""))
    res["remesher_in_faces"] = int(inp.get("faces", 0))
    res["remesher_out_faces"] = int(o.get("faces", len(res.data.polygons)))
    res["remesher_mean_error"] = float(o.get("mean_dist", 0.0))
    res["remesher_quad_ratio"] = float(o.get("quad_ratio", 0.0))
    res["remesher_quality"] = float(o.get("mean_quality", 0.0))
    res["remesher_time"] = float(report.get("timings", {}).get("total", 0.0))
    res["remesher_symmetry"] = str(sym["axis"]).upper() if isinstance(sym, dict) and sym.get("axis") else "None"
    res["remesher_parts"] = int(len(report.get("parts", []))) or 1
    src_obj["remesher_result"] = res.name

    if s.show_wire:
        res.show_wire = True
        res.show_all_edges = True
    if s.hide_original:
        src_obj.hide_set(True)
    bpy.ops.object.select_all(action="DESELECT")
    res.select_set(True)
    bpy.context.view_layer.objects.active = res
    return res


# ------------------------------------------------------------- native engine
def native_remesh(src, s: RemesherSettings):
    """Fallback without the core: voxel rebuild -> QuadriFlow / Decimate -> shrinkwrap."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(src.evaluated_get(depsgraph))
    obj = bpy.data.objects.new(f"{src.name}_remesh", me)
    obj.matrix_world = src.matrix_world.copy()
    src.users_collection[0].objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    dims = max(obj.dimensions)
    game = s.mode == "game"
    target = s.target_faces or (6000 if game else 40000)
    me.remesh_voxel_size = max(dims / (200.0 if not game else 140.0), 1e-5)
    bpy.ops.object.voxel_remesh()
    quads = s.topology != "tri"
    if quads:
        try:
            bpy.ops.object.quadriflow_remesh(target_faces=int(target), use_preserve_sharp=s.preserve_sharp,
                                             use_preserve_boundary=True, use_mesh_symmetry=False)
        except Exception:
            pass
        quads = len(obj.data.polygons) < 2 * target
    if not quads:
        mod = obj.modifiers.new("Decimate", "DECIMATE")
        mod.ratio = min(1.0, target / max(len(obj.data.polygons), 1))
        bpy.ops.object.modifier_apply(modifier=mod.name)
    sw = obj.modifiers.new("Shrinkwrap", "SHRINKWRAP")
    sw.target = src
    sw.wrap_method = "PROJECT"
    sw.use_negative_direction = True
    sw.use_positive_direction = True
    bpy.ops.object.modifier_apply(modifier=sw.name)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(s.crease_angle))
    except Exception:
        bpy.ops.object.shade_smooth()
    obj["remesher_source"] = src.name
    src["remesher_result"] = obj.name
    if s.hide_original:
        src.hide_set(True)
    return obj


# ----------------------------------------------------------------- operators
class REMESHER_OT_preset(bpy.types.Operator):
    bl_idname = "remesher.apply_preset"
    bl_label = "Apply Preset"
    bl_description = "Configure optimal settings for this asset type"

    preset: StringProperty()

    def execute(self, context):
        s = context.scene.remesher
        key = _PRESET_LEGACY_MAP.get(self.preset, self.preset)
        p = _apply_preset_to_settings(s, key)
        if p is not None:
            # Keep dropdown synced cleanly when called from code or shortcut.
            if s.preset_category != "ALL" and p["category"] != s.preset_category:
                s.preset_category = "ALL"
            try:
                s.preset_id = p["id"]
            except Exception:
                pass
        return {"FINISHED"}


class REMESHER_OT_toggle_compare(bpy.types.Operator):
    bl_idname = "remesher.toggle_compare"
    bl_label = "Before / After"
    bl_description = "Flip visibility between original and remeshed object for instant comparison"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and ("remesher_source" in obj or "remesher_result" in obj)

    def execute(self, context):
        obj = context.active_object
        other_name = obj.get("remesher_source") or obj.get("remesher_result")
        other = bpy.data.objects.get(other_name) if other_name else None
        if other is None:
            self.report({"WARNING"}, f"Linked object '{other_name}' not found")
            return {"CANCELLED"}
        obj.hide_set(True)
        other.hide_set(False)
        bpy.ops.object.select_all(action="DESELECT")
        other.select_set(True)
        context.view_layer.objects.active = other
        return {"FINISHED"}


class REMESHER_OT_toggle_wireframe(bpy.types.Operator):
    bl_idname = "remesher.toggle_wireframe"
    bl_label = "Wireframe"
    bl_description = "Toggle wireframe overlay on the active mesh"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def execute(self, context):
        obj = context.active_object
        state = not obj.show_wire
        obj.show_wire = state
        obj.show_all_edges = state
        return {"FINISHED"}


class REMESHER_OT_remesh(bpy.types.Operator):
    bl_idname = "remesher.remesh"
    bl_label = "Remesh"
    bl_description = "Remesh the selected mesh objects with one click"
    bl_options = {"REGISTER"}

    blocking: BoolProperty(name="Blocking", default=False, options={"SKIP_SAVE", "HIDDEN"},
                           description="Run synchronously (scripts, background mode)")

    _timer = None
    _proc = None
    _queue = None
    _jobs = None
    _current = None
    _tmp = None

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and any(o.type == "MESH" for o in context.selected_objects)
                and not context.scene.remesher.running)

    def execute(self, context):
        s = context.scene.remesher
        objs = [o for o in context.selected_objects if o.type == "MESH"]
        py, proj, extra_path = core_command()
        if s.force_native or not py:
            if not py and not s.force_native:
                self.report({"WARNING"}, "Remesher core not found: using Blender-native fallback")
            for o in objs:
                native_remesh(o, s)
            return {"FINISHED"}
        self._py, self._proj, self._extra_path = py, proj, extra_path
        self._jobs = list(objs)
        self._done = []
        self._tmp = tempfile.mkdtemp(prefix="remesher_")
        s.running = True
        s.progress = 0.0
        if self.blocking or context.window is None:
            return self._run_blocking(context)
        if not self._start_next(context):
            s.running = False
            return {"CANCELLED"}
        holo_hud.ensure_hud_handler()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.10, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _start_next(self, context):
        s = context.scene.remesher
        if not self._jobs:
            return False
        obj = self._jobs.pop(0)
        self._current = obj
        holo_hud.reset_run_telemetry(obj.name)
        name = safe_name(obj.name)
        bridge_path = os.path.join(self._tmp, f"{name}.rmsh.npz")
        out = os.path.join(self._tmp, f"{name}_out")
        export_blender_bridge(obj, bridge_path, s)

        # If object has image textures and user wants albedo bake, also export GLB and pass --hints;
        # otherwise feed the fast native .rmsh.npz bridge directly (10x faster, zero loss!).
        need_glb = (s.bake_albedo != "OFF") and _has_image_textures(obj)
        if need_glb:
            src = os.path.join(self._tmp, f"{name}.glb")
            export_object_glb(obj, src)
            extra = ["--hints", bridge_path]
        else:
            src = bridge_path
            extra = []

        bn_override = "OFF" if s.bake_engine == "CYCLES" else None
        cmd = ([self._py, "-m", "remesher", src, "-o", out, "--name", name, "--json-progress"]
               + extra + cli_args(s, bake_normal_override=bn_override))
        env = dict(os.environ)
        pp = list(self._extra_path or [self._proj])
        if env.get("PYTHONPATH"):
            pp.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pp)
        env.pop("PYTHONHOME", None)
        self._proc = subprocess.Popen(cmd, cwd=self._proj, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._queue = queue.Queue()
        self._result = None
        self._error = None
        self._tail = []

        def reader(proc, q):
            for line in proc.stdout:
                q.put(line)
            q.put(None)

        threading.Thread(target=reader, args=(self._proc, self._queue), daemon=True).start()
        s.status = f"{obj.name}: starting"
        return True

    def _run_blocking(self, context):
        while self._start_next(context):
            while True:
                result = self._poll(context, block=True)
                if result is not None:
                    break
            if result != "ok":
                return self._cancel(context, result)
        self._finish(context)
        context.scene.remesher.status = "Done: " + "; ".join(self._done)
        self.report({"INFO"}, context.scene.remesher.status)
        return {"FINISHED"}

    def modal(self, context, event):
        if holo_hud.handle_hud_event(context, event):
            return {"RUNNING_MODAL"}
        if event.type == "ESC":
            return self._cancel(context, "Cancelled")
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        result = self._poll(context)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        if result is None:
            return {"PASS_THROUGH"}
        if result != "ok":
            return self._cancel(context, result)
        if self._start_next(context):
            return {"PASS_THROUGH"}
        self._finish(context)
        s = context.scene.remesher
        s.status = "Done: " + "; ".join(self._done)
        self.report({"INFO"}, s.status)
        return {"FINISHED"}

    def _poll(self, context, block=False):
        """Drain progress lines. Returns None while running, 'ok' when imported, else an error."""
        s = context.scene.remesher
        finished = False
        while True:
            try:
                line = self._queue.get(timeout=0.5) if block else self._queue.get_nowait()
            except queue.Empty:
                break
            if line is None:
                finished = True
                break
            line = line.strip()
            try:
                msg = json.loads(line)
            except ValueError:
                self._tail = (self._tail + [line])[-20:]
                continue
            if msg.get("stage") == "result":
                self._result = msg
            elif msg.get("stage") == "error":
                self._error = msg.get("message")
            else:
                s.progress = float(msg.get("progress", s.progress))
                s.status = f"{self._current.name}: {msg.get('stage')} - {msg.get('message', '')}"[:160]
                holo_hud.ingest_progress_event(
                    msg.get("stage", "race"), s.progress, msg.get("message", "")
                )
                if block:
                    print(f"[remesher] {s.progress * 100:5.1f}% {s.status}", flush=True)
        if not finished:
            return None
        self._proc.wait()
        if self._result is None:
            detail = self._error or ("\n".join(self._tail[-5:]) or f"exit code {self._proc.returncode}")
            return f"Remesh failed: {detail}"
        try:
            with open(self._result["files"]["report"]) as fh:
                report = json.load(fh)
            res = finish_import(self._current, dict(self._result["files"]), report, s, self._tmp)
            out = report.get("output", {})
            win = str(report.get("winner", ""))
            tot_t = float(report.get("timings", {}).get("total", 0.0)) or None
            summary = f"{res.name}: {out.get('faces')} faces, {out.get('quad_ratio', 0):.0%} quads"
            self._done.append(summary)
            holo_hud.finish_run_telemetry(winner=win, elapsed=tot_t, summary=summary)
            edge_tools.deep_analyze_blender_object(res, s)
        except Exception as e:
            return f"Import failed: {e!r}"
        return "ok"

    def _finish(self, context):
        s = context.scene.remesher
        s.running = False
        s.progress = 1.0
        holo_hud.HUD_STATE["running"] = False
        if not s.show_holo_hud:
            holo_hud.remove_hud_handler()
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

    def _cancel(self, context, msg):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._finish(context)
        context.scene.remesher.status = msg[:200]
        self.report({"ERROR"} if "fail" in msg.lower() else {"WARNING"}, msg[:400])
        return {"CANCELLED"}


# ---------------------------------------------------- live 3D viewport diagnostic overlay
_OVERLAY_STATE = {
    "handler": None,
    "cache_key": None,
    "data": None,
    "batches": None,
}
_MAX_OVERLAY_SEGS = 25_000


def _quick_detect_symmetry_axis(verts_world: np.ndarray, mode: str) -> tuple[str | None, float]:
    """Fast bilateral symmetry preview for the live 3D viewport overlay."""
    if mode == "off" or len(verts_world) < 8:
        return None, 0.0
    bmin = verts_world.min(axis=0)
    bmax = verts_world.max(axis=0)
    mid = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag < 1e-9:
        return None, 0.0
    if mode in ("x", "y", "z"):
        ax = {"x": 0, "y": 1, "z": 2}[mode]
        return mode.upper(), float(mid[ax])
    # Subsample up to 1500 vertices for instant (< 2 ms) live symmetry check with p99 thickness guard.
    step = max(1, len(verts_world) // 1500)
    pts = verts_world[::step]
    ext = bmax - bmin
    best_ax = None
    best_pos = 0.0
    best_err = 0.015 * diag
    for ax_i, ax_name in ((0, "X"), (1, "Y"), (2, "Z")):
        if ext[ax_i] < 1e-9:
            continue
        c = float(mid[ax_i])
        mir = pts.copy()
        mir[:, ax_i] = 2.0 * c - mir[:, ax_i]
        d2 = np.sum((mir[:, None, :] - pts[None, :, :]) ** 2, axis=2)
        dmin = np.sqrt(d2.min(axis=1))
        p99 = float(np.percentile(dmin, 99.0))
        if (p99 / diag) > 5.5e-3 or (p99 / max(float(ext[ax_i]), 1e-12)) > 1.2e-2:
            continue
        err = float(dmin.mean())
        if err < best_err:
            best_err = err
            best_ax = ax_name
            best_pos = c
    return best_ax, best_pos


def _compute_overlay_data(obj, s) -> dict | None:
    """Compute world-space diagnostic edge segments and live mesh health stats for obj."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return None
    import bmesh
    me = obj.data
    n_v = len(me.vertices)
    n_p = len(me.polygons)
    if n_v == 0 or n_p == 0:
        return None

    mw = obj.matrix_world
    mw_np = np.asarray(mw, dtype=np.float64)
    key = (
        obj.name, n_v, n_p,
        tuple(round(float(x), 4) for x in mw_np.ravel()),
        bool(s.preserve_sharp), round(float(s.crease_angle), 2),
        bool(s.respect_sharp), bool(s.respect_creases),
        bool(s.respect_seams), bool(s.respect_materials),
        str(s.symmetry),
        s.guide_object.name if s.guide_object else "",
    )
    if _OVERLAY_STATE["cache_key"] == key and _OVERLAY_STATE["data"] is not None:
        return _OVERLAY_STATE["data"]

    sharp_idx = []
    defect_idx = []
    user_crease_idx = []
    user_smooth_idx = []
    island_idx = []
    n_holes = 0
    n_nm = 0
    n_parts = 1

    # Dense-mesh vectorized fast-path (>150k polys): avoid copying 1M+ faces into BMesh on main thread!
    if n_p > 150_000:
        v_loc = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get("co", v_loc)
        v_loc = v_loc.reshape(n_v, 3)
        v_w = (v_loc @ mw_np[:3, :3].T) + mw_np[:3, 3]
        v_w32 = v_w.astype(np.float32)

        n_e = len(me.edges)
        ev_arr = np.empty(n_e * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", ev_arr)
        ev_arr = ev_arr.reshape(n_e, 2)

        n_l = len(me.loops)
        l_e = np.empty(n_l, dtype=np.int64)
        me.loops.foreach_get("edge_index", l_e)
        e_deg = np.bincount(l_e, minlength=n_e)
        hole_m = (e_deg == 1)
        nm_m = (e_deg > 2)
        n_holes = int(hole_m.sum())
        n_nm = int(nm_m.sum())

        elbl = edge_tools.read_edge_labels(me)
        if len(elbl) == n_e:
            uc_m = elbl > 0
            us_m = elbl < 0
        else:
            uc_m = np.zeros(n_e, dtype=bool)
            us_m = np.zeros(n_e, dtype=bool)
        def_m = (hole_m | nm_m) & ~(uc_m | us_m)

        sh_m = np.zeros(n_e, dtype=bool)
        if s.respect_sharp:
            sa = me.attributes.get("sharp_edge")
            if sa is not None and sa.domain == "EDGE" and len(sa.data) == n_e:
                tmp = np.zeros(n_e, dtype=bool)
                sa.data.foreach_get("value", tmp)
                sh_m |= tmp
        if s.respect_creases:
            ca = me.attributes.get("crease_edge")
            if ca is not None and ca.domain == "EDGE" and len(ca.data) == n_e:
                tmp = np.zeros(n_e, dtype=np.float32)
                ca.data.foreach_get("value", tmp)
                sh_m |= (tmp > 0.05)
        if s.respect_seams:
            ua = me.attributes.get("uv_seam")
            if ua is not None and ua.domain == "EDGE" and len(ua.data) == n_e:
                tmp = np.zeros(n_e, dtype=bool)
                ua.data.foreach_get("value", tmp)
                sh_m |= tmp
        sh_m &= ~(uc_m | us_m | def_m)

        sharp_idx = ev_arr[sh_m]
        defect_idx = ev_arr[def_m]
        user_crease_idx = ev_arr[uc_m]
        user_smooth_idx = ev_arr[us_m]
    else:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        # World-space vertex coordinates (fast vectorized transform).
        v_loc = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
        v_w = (v_loc @ mw_np[:3, :3].T) + mw_np[:3, 3]
        v_w32 = v_w.astype(np.float32)

        # Crease layer (Blender 4.0+ float attribute or legacy bmesh layer).
        crease_layer = None
        if s.respect_creases:
            try:
                crease_layer = bm.edges.layers.float.get("crease_edge")
            except Exception:
                crease_layer = None

        crease_rad = math.radians(float(s.crease_angle))
        elbl = edge_tools.read_edge_labels(me)
        has_lbl = len(elbl) == len(bm.edges)

        for e in bm.edges:
            nf = len(e.link_faces)
            i0, i1 = e.verts[0].index, e.verts[1].index
            if has_lbl:
                lv = int(elbl[e.index])
                if lv > 0:
                    user_crease_idx.append((i0, i1))
                    continue
                elif lv < 0:
                    user_smooth_idx.append((i0, i1))
                    continue
            if nf == 1:
                n_holes += 1
                defect_idx.append((i0, i1))
                continue
            if nf > 2:
                n_nm += 1
                defect_idx.append((i0, i1))
                continue
            if nf == 2:
                is_feat = False
                if s.preserve_sharp:
                    try:
                        if e.calc_face_angle(0.0) >= crease_rad:
                            is_feat = True
                    except Exception:
                        pass
                if not is_feat and s.respect_sharp and not e.smooth:
                    is_feat = True
                if not is_feat and s.respect_seams and e.seam:
                    is_feat = True
                if not is_feat and s.respect_materials and e.link_faces[0].material_index != e.link_faces[1].material_index:
                    is_feat = True
                if not is_feat and crease_layer is not None and e[crease_layer] > 0.05:
                    is_feat = True
                if is_feat:
                    sharp_idx.append((i0, i1))

        comp_id = [-1] * len(bm.faces)
        comp_sizes = []
        cid = 0
        for f in bm.faces:
            if comp_id[f.index] != -1:
                continue
            stack = [f]
            comp_id[f.index] = cid
            cnt = 0
            while stack:
                cur = stack.pop()
                cnt += 1
                for ed in cur.edges:
                    for nf_obj in ed.link_faces:
                        if comp_id[nf_obj.index] == -1:
                            comp_id[nf_obj.index] = cid
                            stack.append(nf_obj)
            comp_sizes.append(cnt)
            cid += 1
        n_parts = len(comp_sizes)
        if n_parts > 1:
            main_cid = int(np.argmax(comp_sizes))
            for e in bm.edges:
                if e.link_faces and comp_id[e.link_faces[0].index] != main_cid:
                    island_idx.append((e.verts[0].index, e.verts[1].index))
            if len(island_idx) > _MAX_OVERLAY_SEGS:
                island_idx = island_idx[:: max(1, len(island_idx) // _MAX_OVERLAY_SEGS)]

        bm.free()

    # Detected symmetry plane wireframe rectangle slicing through the world bbox.
    sym_axis, sym_pos = _quick_detect_symmetry_axis(v_w, str(s.symmetry))
    sym_coords = np.zeros((0, 3), dtype=np.float32)
    if sym_axis is not None:
        bmin = v_w.min(axis=0)
        bmax = v_w.max(axis=0)
        pad = 0.08 * max(float(np.linalg.norm(bmax - bmin)), 1e-4)
        lo = bmin - pad
        hi = bmax + pad
        if sym_axis == "X":
            c = np.array([
                [sym_pos, lo[1], lo[2]], [sym_pos, hi[1], lo[2]],
                [sym_pos, hi[1], lo[2]], [sym_pos, hi[1], hi[2]],
                [sym_pos, hi[1], hi[2]], [sym_pos, lo[1], hi[2]],
                [sym_pos, lo[1], hi[2]], [sym_pos, lo[1], lo[2]],
            ], dtype=np.float32)
        elif sym_axis == "Y":
            c = np.array([
                [lo[0], sym_pos, lo[2]], [hi[0], sym_pos, lo[2]],
                [hi[0], sym_pos, lo[2]], [hi[0], sym_pos, hi[2]],
                [hi[0], sym_pos, hi[2]], [lo[0], sym_pos, hi[2]],
                [lo[0], sym_pos, hi[2]], [lo[0], sym_pos, lo[2]],
            ], dtype=np.float32)
        else:
            c = np.array([
                [lo[0], lo[1], sym_pos], [hi[0], lo[1], sym_pos],
                [hi[0], lo[1], sym_pos], [hi[0], hi[1], sym_pos],
                [hi[0], hi[1], sym_pos], [lo[0], hi[1], sym_pos],
                [lo[0], hi[1], sym_pos], [lo[0], lo[1], sym_pos],
            ], dtype=np.float32)
        sym_coords = c

    # Flow guide curve/GP segments.
    guide_coords = np.zeros((0, 3), dtype=np.float32)
    if s.guide_object is not None:
        try:
            gsegs = _extract_guide_segments(s.guide_object)
            if len(gsegs):
                guide_coords = gsegs.reshape(-1, 3).astype(np.float32)
        except Exception:
            pass

    def _pairs_to_coords(idx_list):
        if idx_list is None or len(idx_list) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        arr = np.asarray(idx_list, dtype=np.int64)
        if len(arr) > _MAX_OVERLAY_SEGS:
            arr = arr[:: max(1, len(arr) // _MAX_OVERLAY_SEGS)]
        return v_w32[arr].reshape(-1, 3)

    data = {
        "sharp": _pairs_to_coords(sharp_idx),
        "user_crease": _pairs_to_coords(user_crease_idx),
        "user_smooth": _pairs_to_coords(user_smooth_idx),
        "defects": _pairs_to_coords(defect_idx),
        "islands": _pairs_to_coords(island_idx),
        "symmetry": sym_coords,
        "guides": guide_coords,
        "stats": {
            "parts": n_parts,
            "holes": n_holes,
            "nonmanifold": n_nm,
            "sharp_edges": len(sharp_idx),
            "user_creases": len(user_crease_idx),
            "user_smooth": len(user_smooth_idx),
            "sym_axis": sym_axis or "None",
        },
    }
    _OVERLAY_STATE["cache_key"] = key
    _OVERLAY_STATE["data"] = data
    _OVERLAY_STATE["batches"] = None
    return data


def _draw_viewport_overlay():
    try:
        scene = bpy.context.scene
        s = getattr(scene, "remesher", None)
        if s is None or not s.show_overlay or not s.overlay_target:
            return
        obj = bpy.context.active_object
        # STRICTLY scoped: only draw on the exact object the user clicked Diagnose/Label on!
        if obj is None or obj.name != s.overlay_target:
            return
        data = _compute_overlay_data(obj, s)
        if data is None:
            return
        import gpu
        from gpu_extras.batch import batch_for_shader

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batches = _OVERLAY_STATE.get("batches")
        if batches is None:
            batches = {}
            for k in ("islands", "sharp", "symmetry", "user_smooth", "user_crease", "defects", "guides"):
                coords = data.get(k)
                if coords is not None and len(coords):
                    batches[k] = batch_for_shader(shader, "LINES", {"pos": coords})
            _OVERLAY_STATE["batches"] = batches

        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")

        def draw_layer(key_name, color, width):
            batch = batches.get(key_name)
            if batch is None:
                return
            gpu.state.line_width_set(width)
            shader.bind()
            shader.uniform_float("color", color)
            batch.draw(shader)

        # Draw subtle auto overlays first, then artist Force Crease (magenta) & Force Smooth (cyan) on top.
        draw_layer("islands", (1.0, 0.56, 0.08, 0.78), 1.8)
        draw_layer("sharp", (1.0, 0.68, 0.14, 0.80), 2.0)
        draw_layer("symmetry", (0.18, 0.96, 0.45, 0.85), 2.4)
        gpu.state.depth_test_set("NONE")
        draw_layer("user_smooth", (0.0, 0.94, 1.0, 0.98), 3.6)
        draw_layer("user_crease", (1.0, 0.16, 0.54, 0.98), 3.6)
        draw_layer("defects", (1.0, 0.16, 0.16, 0.98), 3.0)
        draw_layer("guides", (1.0, 0.92, 0.18, 1.0), 3.2)

        gpu.state.line_width_set(1.0)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
    except Exception:
        pass


def _ensure_overlay_handler():
    if _OVERLAY_STATE["handler"] is None:
        try:
            _OVERLAY_STATE["handler"] = bpy.types.SpaceView3D.draw_handler_add(
                _draw_viewport_overlay, (), "WINDOW", "POST_VIEW"
            )
        except Exception:
            _OVERLAY_STATE["handler"] = None


def _remove_overlay_handler():
    h = _OVERLAY_STATE.get("handler")
    if h is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        except Exception:
            pass
    _OVERLAY_STATE["handler"] = None
    _OVERLAY_STATE["cache_key"] = None
    _OVERLAY_STATE["data"] = None
    _OVERLAY_STATE["batches"] = None


class REMESHER_OT_toggle_overlay(bpy.types.Operator):
    bl_idname = "remesher.toggle_overlay"
    bl_label = "Diagnose Overlay"
    bl_description = "Toggle 3D diagnostic overlay for ONLY the active mesh (stays off for all other objects)"

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and o.data is not None

    def execute(self, context):
        s = context.scene.remesher
        obj = context.active_object
        # If already showing for THIS exact object -> toggle OFF; otherwise pin to THIS object!
        if s.show_overlay and s.overlay_target == obj.name:
            s.show_overlay = False
            s.overlay_target = ""
            self.report({"INFO"}, f"Diagnostic Overlay OFF for '{obj.name}'")
        else:
            s.overlay_target = obj.name
            if not s.show_overlay:
                s.show_overlay = True
            else:
                _OVERLAY_STATE["cache_key"] = None
                _ensure_overlay_handler()
                _tag_view3d_redraw()
            data = _compute_overlay_data(obj, s)
            if data:
                st = data["stats"]
                self.report({"INFO"}, f"Overlay ON for '{obj.name}': {st['parts']} part(s), {st['holes']} holes, "
                            f"{st['nonmanifold']} NM, {st['sharp_edges']} sharp, sym={st['sym_axis']}")
        return {"FINISHED"}


# ---------------------------------------------------------------------- UI
class REMESHER_PT_main(bpy.types.Panel):
    bl_label = ""
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = 14

    @classmethod
    def poll(cls, context):
        s = getattr(context.window_manager, "aether_search", None)
        return not s or not s.focus or s.focus == "tessera"

    def draw_header(self, context):
        row = self.layout.row(align=True)
        row.label(text="Tessera", icon_value=_icon_id("logo_tessera"))

    def draw(self, context):
        s = context.scene.remesher
        layout = self.layout
        obj = context.active_object
        is_mesh = bool(obj and obj.type == "MESH" and obj.data)

        # ---- Top Brand & Active Mesh Health Strip ----
        hdr = layout.box()
        hrow = hdr.row(align=True)
        if is_mesh:
            n_faces = len(obj.data.polygons)
            has_tex = _has_image_textures(obj)
            led = "led_green"
            if s.show_overlay and obj.name == s.overlay_target:
                ov_quick = _compute_overlay_data(obj, s)
                if ov_quick:
                    st_q = ov_quick["stats"]
                    if st_q["nonmanifold"] > 0:
                        led = "led_red"
                    elif st_q["holes"] > 0 or st_q["parts"] > 1:
                        led = "led_amber"
            left = hrow.row(align=True)
            left.label(text=obj.name[:18], icon_value=_icon_id(led))
            right = hrow.row(align=True)
            right.alignment = "RIGHT"
            tex_tag = " · PBR" if has_tex else ""
            right.label(text=f"{n_faces:,} f{tex_tag}")
        else:
            hrow.label(text="Select a Mesh", icon_value=_icon_id("led_amber"))
            right = hrow.row(align=True)
            right.alignment = "RIGHT"
            right.label(text="v0.6.0")

        # ---- 1-Click Color-Coded Category Grid + Preset Picker ----
        pbox = layout.box()
        cgrid = pbox.grid_flow(row_major=True, columns=3, even_columns=True, even_rows=True, align=True)
        cgrid.scale_y = 1.05
        for cid, _ in _load_presets_catalog()[0]:
            cgrid.prop_enum(s, "preset_category", cid)

        pbox.separator(factor=0.35)
        prow = pbox.row(align=True)
        prow.scale_y = 1.15
        prow.prop(s, "preset_id", text="")

        # ---- Rich Color-Coded Preset Info Card ----
        p = _get_preset_dict(s.preset_id)
        if p is not None:
            tier = p.get("tier", "Auto")
            t_icon = _icon_id(_TIER_ICON_KEY.get(tier, "tier_auto"))
            info = pbox.box()
            top = info.row(align=True)
            top.label(text=f"{tier}  ·  {p.get('budget_label', 'Auto')}", icon_value=t_icon)
            spd = top.row(align=True)
            spd.alignment = "RIGHT"
            spd.label(text=p.get("speed", "Balanced"))

            desc_col = info.column(align=True)
            desc_col.scale_y = 0.88
            for chunk in _wrap(p.get("description", ""), 38):
                desc_col.label(text=chunk)
            if p.get("best_for"):
                info.separator(factor=0.25)
                bcol = info.column(align=True)
                bcol.scale_y = 0.88
                for i, chunk in enumerate(_wrap(f"Best for: {p['best_for']}", 38)):
                    bcol.label(text=chunk, icon="INFO" if i == 0 else "NONE")
            tags = p.get("tags") or []
            if tags:
                info.separator(factor=0.2)
                trow = info.row(align=True)
                trow.scale_y = 0.85
                trow.label(text="  •  ".join(tags[:4]), icon_value=t_icon)

        # ---- Hero Primary Action Button / Live Progress ----
        act = layout.column(align=True)
        if s.running:
            pbar = act.box()
            pbar.prop(s, "progress", text="Tessera Running", slider=True)
            warn = pbar.row()
            warn.alert = True
            warn.label(text="Press Esc to Cancel", icon_value=_icon_id("led_red"))
            for chunk in _wrap(s.status, 38):
                pbar.label(text=chunk)
        else:
            btn = act.row(align=True)
            btn.scale_y = 1.85
            btn.enabled = is_mesh
            btn.operator("remesher.remesh", text="Remesh Selected", icon_value=_icon_id("logo_tessera"))

        # ---- Sleek Viewport Quick-Tools Toolbar ----
        ov_active_here = bool(s.show_overlay and is_mesh and obj.name == s.overlay_target)
        trow = layout.row(align=True)
        trow.scale_y = 1.15
        trow.operator("remesher.toggle_compare", text="Compare", icon="ARROW_LEFTRIGHT")
        trow.operator("remesher.toggle_wireframe", text="Wire", icon="SHADING_WIRE")
        trow.operator(
            "remesher.toggle_overlay",
            text="Diagnose",
            icon="HIDE_OFF" if ov_active_here else "VIEWZOOM",
            depress=ov_active_here,
        )
        trow.prop(
            s, "show_holo_hud", toggle=True,
            text="HUD",
            icon="WINDOW",
        )

        # ---- Deep Mesh Analyzer & Interactive Crease / Smooth Labeler ----
        if is_mesh:
            abox = layout.box()
            arow = abox.row(align=True)
            arow.scale_y = 1.15
            op_scan = arow.operator("remesher.deep_analyze", text="Deep Analyze", icon="VIEWZOOM")
            op_scan.apply_recommended = 0
            op_auto = arow.operator("remesher.deep_analyze", text="Auto-Config", icon="AUTO")
            op_auto.apply_recommended = 1

            lrow = abox.row(align=True)
            lrow.scale_y = 1.15
            if obj.mode == "EDIT":
                op_c = lrow.operator("remesher.label_edges", text="Crease", icon="SHARPCURVE")
                op_c.label = "CREASE"
                op_s = lrow.operator("remesher.label_edges", text="Smooth", icon="SMOOTHCURVE")
                op_s.label = "SMOOTH"
                op_x = lrow.operator("remesher.label_edges", text="Clear", icon="X")
                op_x.label = "CLEAR"
            else:
                if holo_hud.HUD_STATE["paint_active"]:
                    pm = holo_hud.HUD_STATE["paint_mode"]
                    op_pc = lrow.operator("remesher.paint_edge_labels", text="Crease", icon="SHARPCURVE", depress=(pm == "CREASE"))
                    op_pc.initial_mode = "CREASE"
                    op_ps = lrow.operator("remesher.paint_edge_labels", text="Smooth", icon="SMOOTHCURVE", depress=(pm == "SMOOTH"))
                    op_ps.initial_mode = "SMOOTH"
                    op_pe = lrow.operator("remesher.paint_edge_labels", text="Erase", icon="X", depress=(pm == "ERASE"))
                    op_pe.initial_mode = "ERASE"
                    drow = abox.row(align=True)
                    drow.alert = True
                    drow.scale_y = 1.2
                    drow.operator("remesher.stop_paint", text="Done Labeling (RMB / Esc)", icon="CHECKMARK")
                else:
                    op_pc = lrow.operator("remesher.paint_edge_labels", text="Label Crease", icon="BRUSH_DATA")
                    op_pc.initial_mode = "CREASE"
                    op_ps = lrow.operator("remesher.paint_edge_labels", text="Label Smooth", icon="SMOOTHCURVE")
                    op_ps.initial_mode = "SMOOTH"

            uc, us = edge_tools.count_edge_labels(obj.data)
            if uc > 0 or us > 0:
                srow = abox.row(align=True)
                srow.scale_y = 0.85
                srow.label(text=f"Labels: +{uc} Crease  ·  -{us} Smooth", icon="EDGESEL")
                op_clr = srow.operator("remesher.label_edges", text="", icon="TRASH")
                op_clr.label = "CLEAR"
            if s.show_holo_hud:
                hinfo = abox.row(align=True)
                hinfo.scale_y = 0.82
                hinfo.label(text="Drag Holo HUD header to move", icon="HAND")
                hinfo.operator("remesher.reset_hud", text="", icon="LOOP_BACK")

        # ---- Live Color-Coded 3D Diagnostic Legend & Mesh Health ----
        if ov_active_here:
            ov_data = _compute_overlay_data(obj, s)
            if ov_data:
                st = ov_data["stats"]
                hbox = layout.box()
                has_nm = st["nonmanifold"] > 0
                has_warn = (st["holes"] > 0 or st["parts"] > 1)
                led_k = "led_red" if has_nm else ("led_amber" if has_warn else "led_green")
                summary = (
                    f"{st['parts']} parts · {st['holes']} holes · {st['nonmanifold']} NM"
                    if (has_nm or has_warn) else "Clean watertight mesh"
                )
                hcol = hbox.column(align=True)
                hcol.scale_y = 0.90
                hcol.label(text=summary, icon_value=_icon_id(led_k))
                hcol.label(text=f"Sharp: {st['sharp_edges']} edges  ·  Sym: {st['sym_axis']}",
                           icon_value=_icon_id("sec_shape"))
                leg = hbox.row(align=True)
                leg.scale_y = 0.82
                leg.label(text="Sharp", icon_value=_icon_id("cat_hs"))
                leg.label(text="Holes", icon_value=_icon_id("led_red"))
                leg.label(text="Parts", icon_value=_icon_id("sec_parts"))
                leg.label(text="Sym", icon_value=_icon_id("led_green"))

        # ---- Result Metrics HUD ----
        if obj and "remesher_winner" in obj:
            hud = layout.box()
            inf = int(obj.get("remesher_in_faces", 0))
            outf = int(obj.get("remesher_out_faces", 0))
            qr = float(obj.get("remesher_quad_ratio", 0.0)) * 100.0
            err = float(obj.get("remesher_mean_error", 0.0)) * 100.0
            qual = float(obj.get("remesher_quality", 0.0))
            dt = float(obj.get("remesher_time", 0.0))
            htop = hud.row(align=True)
            htop.label(text=f"Result · {dt:.1f}s", icon_value=_icon_id("led_green"))
            hright = htop.row(align=True)
            hright.alignment = "RIGHT"
            hright.label(text=f"{qr:.0f}% Quads")
            hcol = hud.column(align=True)
            hcol.scale_y = 0.88
            hcol.label(text=f"Faces: {inf:,} -> {outf:,}")
            hcol.label(text=f"Error: {err:.3f}%  ·  Quality: {qual:.2f}")
            hcol.label(text=f"Solver: {obj.get('remesher_winner')}  ·  Sym: {obj.get('remesher_symmetry', 'None')}")
        elif not s.running and s.status and not s.status.startswith("Preset:"):
            sbox = layout.box()
            scol = sbox.column(align=True)
            scol.scale_y = 0.88
            for chunk in _wrap(s.status, 38):
                scol.label(text=chunk)

        # ---- Collapsible Advanced Settings Drawer (Hidden by Default!) ----
        layout.separator(factor=0.5)
        adv_row = layout.row(align=True)
        adv_row.scale_y = 1.1
        adv_row.prop(
            s, "show_advanced",
            text="Hide Advanced Settings" if s.show_advanced else "Advanced Settings (Optional)",
            icon="TRIA_DOWN" if s.show_advanced else "TRIA_RIGHT",
            toggle=True,
        )

        py, _, _ = core_command()
        if not py:
            wrow = layout.row()
            wrow.alert = True
            wrow.label(text="Engine not linked: native fallback", icon_value=_icon_id("led_red"))


def _wrap(text, n):
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out[:6]


class _AdvancedSubPanel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_parent_id = "REMESHER_PT_main"
    _sec_icon = "sec_shape"
    _sec_title = "Advanced"

    @classmethod
    def poll(cls, context):
        s = getattr(context.scene, "remesher", None)
        return bool(s and s.show_advanced)

    def draw_header(self, context):
        self.layout.label(text=self._sec_title, icon_value=_icon_id(self._sec_icon))


class REMESHER_PT_parts(_AdvancedSubPanel):
    bl_label = ""
    _sec_title = "Parts & Symmetry"
    _sec_icon = "sec_parts"

    def draw(self, context):
        s = context.scene.remesher
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "part_mode")
        col.prop(s, "min_part_pct")
        col.prop(s, "symmetry")


class REMESHER_PT_guides(_AdvancedSubPanel):
    bl_label = ""
    _sec_title = "Blender Guides & Constraints"
    _sec_icon = "sec_guides"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.remesher
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "respect_sharp")
        col.prop(s, "respect_creases")
        col.prop(s, "respect_seams")
        col.prop(s, "respect_materials")
        col.separator()
        col.prop(s, "adaptive")
        col.prop(s, "density_vgroup")
        if s.density_vgroup and s.density_vgroup != "NONE":
            col.prop(s, "density_strength")
        col.prop(s, "guide_object")


class REMESHER_PT_shape(_AdvancedSubPanel):
    bl_label = ""
    _sec_title = "Shape & Quality"
    _sec_icon = "sec_shape"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.remesher
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "mode")
        col.prop(s, "topology")
        col.prop(s, "target_faces")
        col.prop(s, "quality")
        col.prop(s, "repair")
        col.prop(s, "preserve_sharp")
        sub = col.column()
        sub.active = s.preserve_sharp
        sub.prop(s, "crease_angle")
        col.prop(s, "subdiv_ready")
        col.prop(s, "support_loops")
        col.prop(s, "self_heal")


class REMESHER_PT_textures(_AdvancedSubPanel):
    bl_label = ""
    _sec_title = "UVs, PBR Baking & Rig"
    _sec_icon = "sec_tex"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.remesher
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "uv")
        col.prop(s, "bake_normal")
        col.prop(s, "bake_engine")
        col.prop(s, "bake_albedo")
        col.prop(s, "texture_size")
        col.prop(s, "normal_convention")
        col.prop(s, "lods")
        col.prop(s, "import_lods")
        col.separator()
        col.prop(s, "transfer_weights")


class REMESHER_PT_output(_AdvancedSubPanel):
    bl_label = ""
    _sec_title = "Output & Engine"
    _sec_icon = "sec_out"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.remesher
        col = self.layout.column()
        col.prop(s, "hide_original")
        col.prop(s, "show_wire")
        col.prop(s, "add_subsurf")
        col.prop(s, "force_native")


classes = (
    RemesherPreferences, RemesherSettings,
    REMESHER_OT_preset, REMESHER_OT_toggle_compare, REMESHER_OT_toggle_wireframe,
    REMESHER_OT_toggle_overlay, REMESHER_OT_remesh,
    edge_tools.REMESHER_OT_deep_analyze,
    edge_tools.REMESHER_OT_label_edges,
    edge_tools.REMESHER_OT_paint_edge_labels,
    edge_tools.REMESHER_OT_stop_paint,
    edge_tools.REMESHER_OT_hud_interact,
    edge_tools.REMESHER_OT_reset_hud,
    REMESHER_PT_main, REMESHER_PT_parts, REMESHER_PT_guides, REMESHER_PT_shape,
    REMESHER_PT_textures, REMESHER_PT_output,
)

_ADDON_KEYMAPS = []


def register():
    _load_tessera_icons()
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.remesher = PointerProperty(type=RemesherSettings)
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon if wm else None
    if kc is not None:
        km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
        kmi = km.keymap_items.new("remesher.hud_interact", type="LEFTMOUSE", value="PRESS", head=True)
        _ADDON_KEYMAPS.append((km, kmi))


def unregister():
    for km, kmi in _ADDON_KEYMAPS:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _ADDON_KEYMAPS.clear()
    edge_tools._stop_brush_hover_handler()
    holo_hud.remove_hud_handler()
    _remove_overlay_handler()
    if hasattr(bpy.types.Scene, "remesher"):
        del bpy.types.Scene.remesher
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    _unload_tessera_icons()
