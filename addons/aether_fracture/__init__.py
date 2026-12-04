bl_info = {
    "name": "Aether Fracture",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Procedural rigid-body material fracture, MPa glue, triggers and debris with real-world presets",
    "category": "Physics",
}

import json
import os
import time

import bpy

from . import ui_icon
import numpy as np
from mathutils import Vector
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

from . import anim, colliders, debris, fieldmask, materials, preset_ui, presets, qol, sim


def _clear(context):
    sim.clear(context.scene, restore_source=True)
    context.scene.aether_fracture.stats = ""


def _pieces(scene):
    c = bpy.data.collections.get(sim.C_PIECES)
    return list(c.all_objects) if c is not None else []


# the ground sits at Z = 0, or at the object's own bottom when it pokes through: it never starts underground
QOL = qol.Config(
    "fracture", "Fracture", "aether_fracture", "aether_fracture", "aether_fracture.object_preset",
    targets=lambda c: [o for o in [_source(c, c.scene.aether_fracture)] if o is not None], clear=_clear,
    outputs=_pieces, frames=lambda sc: (sc.aether_fracture.frame_start, sc.aether_fracture.frame_end),
    ground=lambda sc: (sc.aether_fracture.use_ground, float("-inf")),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0], volume=presets.OBJECT_PRESETS)

PATTERNS = [
    ("VORONOI", "Voronoi (Impact)", "Concrete, stone, marble: impact-clustered convex shards"),
    ("GLASS", "Glass (Radial)", "Concentric rings + radial spokes around the impact"),
    ("WOOD", "Wood (Splinter)", "Grain-stretched splinters along the longest axis"),
    ("BRICK", "Brick (Masonry)", "Running-bond bricks, sub-fractured near the impact"),
]
ANCHORS = [
    ("BASE", "Base", "Pieces touching the bottom are fixed (walls, pillars)"),
    ("BORDER", "Border Frame", "Perimeter pieces fixed (windows, panels)"),
    ("ENDS", "Ends", "Both ends of the longest axis fixed (beams, planks)"),
    ("NONE", "None", "Fully free (drops, blasts)"),
]
TRIGGERS = [
    ("WRECKING_BALL", "Wrecking Ball", "Heavy sphere that decelerates through the object"),
    ("PROJECTILE", "Projectile", "Small fast sphere that passes straight through"),
    ("EXPLOSION", "Explosion", "Radial blast impulse at the impact point (m/s)"),
    ("DROP", "Drop", "Lift and tilt the object, then let it fall"),
    ("CUSTOM", "Custom Impactor", "Use your own animated object as kinematic impactor"),
    ("GRAVITY", "Gravity Only", "No impactor: the object falls and breaks only from gravity and what it hits"),
    ("ANIMATION", "Own Animation", "The object follows its own animation, then turns into physics and shatters "
                                   "where it hits the ground or another object"),
]
MATERIALS = [(k, k.title(), "") for k in materials.SPECS]
FIELD_MODES = [
    ("NONE", "Off", "Ignore the object's Aether Field"),
    ("BREAK", "Break Region", "Glue is weak where the field is high, so pieces break there and stay glued elsewhere"),
    ("PIECES", "Piece Density", "More, smaller pieces where the field is high"),
    ("BOTH", "Both", "Smaller pieces and weak glue where the field is high"),
]

# Settings that mirror preset keys one-to-one.
KEYS = [
    "pattern", "num_pieces", "seed", "impact_cluster", "cluster_radius_m", "noise_amp_m",
    "noise_freq", "detail_m", "grain_stretch", "glass_rings", "glass_spokes", "density",
    "glue_mpa", "friction", "restitution", "lin_damp", "ang_damp", "anchor", "anchor_band_m",
    "trigger", "impact_frame", "speed_ms", "shatter_radius_m", "impactor_radius_m", "impactor_mass_kg",
    "punch_depth_m", "drop_height_m", "tilt_deg", "frame_start", "frame_end", "substeps",
    "iterations", "max_debris", "debris_min_m", "debris_max_m", "debris_elong",
    "debris_spread_ms", "debris_per_m2", "material",
]
VEC_KEYS = ["impact_uvw", "impact_dir", "brick_size_m"]


def _apply_preset(self, _context):
    p = presets.get(self.preset)
    for k in KEYS + VEC_KEYS:
        if k in p:
            setattr(self, k, p[k])


class AF_Settings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(), default=presets.DEFAULT_PRESET,
                         update=_apply_preset,
                         description="Quick-start destruction preset configuring material, shatter pattern, glue, and trigger")
    use_selected: BoolProperty(name="Fracture Selected Object", default=True,
                               description="Fracture the currently selected mesh instead of generating the preset's demo mesh")
    use_ground: BoolProperty(name="Ground Plane", default=True,
                             description="Add a ground plane at Z = 0 for the pieces to land on. Turn off if your "
                                         "scene has its own floor (pieces then fall freely)")
    use_scene_colliders: BoolProperty(name="Collide with Scene", default=True,
                                      description="The pieces hit the other meshes in your scene (they become "
                                                  "static colliders for the bake; nothing is changed after Clear)")
    impact_at_cursor: BoolProperty(name="Impact at 3D Cursor", default=False,
                                   description="Place the fracture impact and cluster focus at Blender's 3D Cursor location")
    impactor_object: PointerProperty(name="Impactor", type=bpy.types.Object,
                                     description="Custom animated object used to smash into the fractured target")
    stats: StringProperty(default="", description="Summary statistics from the latest fracture simulation")

    material: EnumProperty(name="Material", items=MATERIALS, default="CONCRETE",
                           description="Physical material preset (Concrete, Brick, Glass, Wood, Marble) setting density and look")
    pattern: EnumProperty(name="Pattern", items=PATTERNS, default="VORONOI",
                          description="Fracture cell algorithm (Voronoi chunks, radial Glass spiderweb, Wood splinters, or Brick courses)")
    num_pieces: IntProperty(name="Pieces", default=150, min=2, max=1500,
                            description="Target number of rigid body shards created from the source mesh")
    seed: IntProperty(name="Seed", default=7, description="Random seed changing the fracture cell layout")
    impact_cluster: FloatProperty(name="Impact Cluster", default=0.6, min=0.0, max=1.0,
                                  description="Fraction of shards concentrated tightly around the impact point (0 = uniform, 1 = dense impact crater)")
    cluster_radius_m: FloatProperty(name="Cluster Radius", default=0.8, min=0.001, unit="LENGTH",
                                    description="Radius in meters around the impact point where fine clustered shards are packed")
    noise_amp_m: FloatProperty(name="Interior Noise", default=0.025, min=0.0, unit="LENGTH",
                               description="Jagged displacement of cut faces")
    noise_freq: FloatProperty(name="Noise Frequency", default=5.0, min=0.0, description="Cycles per metre")
    detail_m: FloatProperty(name="Cut Detail", default=0.09, min=0.005, unit="LENGTH",
                            description="Edge length of refined cut faces")
    grain_stretch: FloatProperty(name="Grain Stretch", default=7.0, min=1.0, max=30.0,
                                 description="Elongation ratio along wood grain fibers for long splintery shards")
    glass_rings: IntProperty(name="Rings", default=9, min=2, max=30,
                             description="Number of concentric spiderweb rings for Glass shatter pattern")
    glass_spokes: IntProperty(name="Spokes", default=17, min=4, max=60,
                              description="Number of radial crack spokes radiating from the impact for Glass pattern")
    brick_size_m: FloatVectorProperty(name="Brick L/D/H", size=3, default=(0.225, 0.1025, 0.075),
                                      unit="LENGTH", description="Length, depth, and height of each brick course in meters")
    impact_uvw: FloatVectorProperty(name="Impact (bbox 0-1)", size=3, default=(0.5, 0.0, 0.55),
                                    min=0.0, max=1.0,
                                    description="Normalized 0..1 bounding-box coordinates of the impact point on the object")
    impact_dir: FloatVectorProperty(name="Impact Direction", size=3, default=(0.0, 1.0, 0.0),
                                    subtype="DIRECTION",
                                    description="Travel direction of the incoming wrecking ball, projectile, or blast force")

    density: FloatProperty(name="Density (kg/m³)", default=2400.0, min=1.0,
                           description="Material density in kg/m³ used to compute realistic shard mass from piece volume")
    glue_mpa: FloatProperty(name="Glue Strength (MPa)", default=0.9, min=0.0, precision=3,
                            description="Effective tensile strength of the crack network; 0 = unglued")
    friction: FloatProperty(name="Friction", default=0.8, min=0.0, max=2.0,
                            description="Sliding friction coefficient between fractured shards and surfaces")
    restitution: FloatProperty(name="Bounce", default=0.0, min=0.0, max=1.0,
                               description="Bounciness of shards on impact (0 = heavy dead rubble, 1 = bouncy)")
    lin_damp: FloatProperty(name="Air Drag", default=0.1, min=0.0, max=1.0,
                            description="Linear velocity damping slowing flying shards")
    ang_damp: FloatProperty(name="Spin Drag", default=0.5, min=0.0, max=1.0,
                            description="Angular damping calming excessive shard tumbling")
    anchor: EnumProperty(name="Anchor", items=ANCHORS, default="BASE",
                         description="Which edge or base region is pinned static so the structure stands until hit")
    anchor_band_m: FloatProperty(name="Anchor Band", default=0.2, min=0.0, unit="LENGTH",
                                 description="Thickness in meters of the anchored static region along the Base, Border, or Ends")

    trigger: EnumProperty(name="Trigger", items=TRIGGERS, default="WRECKING_BALL",
                          description="Event that breaks the structure (Wrecking Ball, Projectile, Explosion, Drop, Gravity, or Own Animation)")
    impact_frame: IntProperty(name="Impact Frame", default=14, min=1,
                              description="Frame when the wrecking ball, projectile, or explosion hits the target")
    release_frame: IntProperty(name="Release Frame", default=0, min=0,
                               description="Own Animation: frame the pieces stop following the animation and fly "
                                           "free with its velocity (0 = just before it first touches something)")
    speed_ms: FloatProperty(name="Speed (m/s)", default=9.0, min=0.0,
                            description="Impact speed of the projectile/wrecking ball or outward blast impulse speed")
    shatter_radius_m: FloatProperty(name="Shatter Radius", default=0.0, min=0.0, unit="LENGTH",
                                    description="Glue within this distance of the impact breaks instantly "
                                                "at the impact frame (shock front)")
    impactor_radius_m: FloatProperty(name="Impactor / Blast Radius", default=0.45, min=0.001, unit="LENGTH",
                                     description="Radius of the wrecking ball, projectile, or explosion shockwave in meters")
    impactor_mass_kg: FloatProperty(name="Impactor Mass (kg)", default=1800.0, min=0.0,
                                    description="Mass of the wrecking ball or projectile in kilograms")
    punch_depth_m: FloatProperty(name="Punch Depth", default=1.4, min=0.0, unit="LENGTH",
                                 description="How far through the target the impactor drives after contact")
    drop_height_m: FloatProperty(name="Drop Height", default=1.2, min=0.0, unit="LENGTH",
                                 description="Height above the floor from which the object is dropped in Drop mode")
    tilt_deg: FloatProperty(name="Tilt (°)", default=14.0, min=-90.0, max=90.0,
                            description="Initial tilt angle in degrees for Drop mode so the object hits on a corner")
    frame_start: IntProperty(name="Start", default=1, description="First frame of the rigid body fracture bake")
    frame_end: IntProperty(name="End", default=110, description="Last frame of the rigid body fracture bake")
    substeps: IntProperty(name="Substeps", default=30, min=1, max=100,
                          description="Higher = stiffer glue (less rubbery flex before breaking)")
    iterations: IntProperty(name="Solver Iterations", default=150, min=1, max=400,
                            description="Low values let glued pieces stretch like rubber and spring back")

    max_debris: IntProperty(name="Max Debris", default=1800, min=0, max=20000,
                            description="Maximum total secondary micro-debris chips spawned from breaking cracks")
    debris_min_m: FloatProperty(name="Chip Min", default=0.006, min=0.0005, unit="LENGTH",
                                description="Minimum diameter of spawned debris chips in meters")
    debris_max_m: FloatProperty(name="Chip Max", default=0.045, min=0.001, unit="LENGTH",
                                description="Maximum diameter of spawned debris chips in meters")
    debris_elong: FloatProperty(name="Chip Elongation", default=1.3, min=1.0, max=12.0,
                                description="Aspect ratio stretching chips into splinters or slivers")
    debris_spread_ms: FloatProperty(name="Ejection (m/s)", default=2.8, min=0.0,
                                    description="Random outward ejection speed of debris chips when a crack snaps")
    debris_per_m2: FloatProperty(name="Chips per m² of crack", default=220.0, min=0.0,
                                 description="Number of micro-debris chips emitted per square meter of newly broken crack area")

    field_mode: EnumProperty(name="Aether Field", items=FIELD_MODES, default="NONE",
                             description="Use an Aether Fields bake to weaken glue, progressively break bonds, or cluster pieces")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")
    field_frame: IntProperty(name="Field Frame", default=0, min=0,
                             description="Frame of the field to read; 0 = the field animates (glue lets go as it "
                                         "passes, pieces follow everywhere it reaches)")
    field_strength: FloatProperty(name="Field Weakness", default=1.0, min=0.0, max=1.0,
                                  description="How strongly the field weakens glue / concentrates pieces")

    def cfg(self):
        return {k: (tuple(getattr(self, k)) if k in VEC_KEYS else getattr(self, k)) for k in KEYS + VEC_KEYS}


# --------------------------------------------------------------------------- pipeline

def _source(context, s):
    src = context.active_object
    if src is not None and (src.type != "MESH" or src.name.startswith("AF_Piece")):
        src = None
    prev_root = bpy.data.objects.get(sim.ROOT)
    if src is None and prev_root is not None:
        src = bpy.data.objects.get(prev_root.get("af_source", ""))
    return src


def run_pipeline(context, s, demo=False):
    scene = context.scene
    cfg = s.cfg()
    p = presets.get(s.preset)
    t0 = time.perf_counter()

    src = None if demo else _source(context, s)
    if src is None and not demo:
        raise RuntimeError("Select a mesh to fracture, or use Demo Scene to build the preset's example")
    sim.clear(scene, restore_source=True)
    if demo:
        for o in [o for o in scene.objects if o.get("af_demo")]:
            bpy.data.objects.remove(o, do_unlink=True)
        src = sim.make_demo(scene, p["demo"], p["demo_size"])
        src["af_demo"] = p["demo"]
    if s.impact_at_cursor:
        lo = np.array([min((src.matrix_world @ v.co)[a] for v in src.data.vertices) for a in range(3)])
        hi = np.array([max((src.matrix_world @ v.co)[a] for v in src.data.vertices) for a in range(3)])
        cfg["impact_uvw"] = tuple(np.clip((np.array(scene.cursor.location) - lo) / np.maximum(hi - lo, 1e-6), 0, 1))

    pieces_coll = sim._collection(scene, sim.C_PIECES)
    fx = sim._collection(scene, sim.C_FX)
    scene.frame_set(cfg["frame_start"])
    fs = None
    if s.field_mode != "NONE" and fieldmask.has_field(src, s.field_layer):
        fs = sim.FieldSampler(src, context.evaluated_depsgraph_get(), s.field_layer)
    if fs is not None and s.field_mode in {"PIECES", "BOTH"}:
        vw = (fs.frame_weights(s.field_frame) if s.field_frame
              else fs.peak_weights(cfg["frame_start"], cfg["frame_end"]))
        cfg["seed_field"] = lambda pt: s.field_strength * float(fs.blend(fs.near([pt]), vw)[0])
        cfg["field_strength"] = s.field_strength
    objs, bonds, impact, (lo, hi), (ext_mat, int_mat), t_cut = sim.build_pieces(scene, src, cfg, pieces_coll)
    src.hide_set(True)
    src.hide_render = True

    weak = release = None
    if fs is not None and s.field_mode in {"BREAK", "BOTH"}:
        if bonds:
            weak = sim.field_glue(fs, bonds, s.field_strength, s.field_frame, cfg["frame_start"], cfg["frame_end"])
        if not s.field_frame:
            release = sim.field_release(fs, [o.location for o in objs], s.field_strength,
                                        cfg["frame_start"], cfg["frame_end"])
            cfg["field_release"] = bool((release > cfg["frame_start"]).any())
    rbw = sim.setup_world(scene, cfg)
    n_anchor = sim.add_rigid_bodies(scene, objs, lo, hi, cfg)
    demo = bool(src.get("af_demo"))
    use_ground = s.use_ground or demo
    rides = cfg["trigger"] == "ANIMATION" and anim.is_animated(src)
    # an object poking through Z = 0 rests on a ground at its own bottom instead of starting inside it
    cfg["ground_z"] = 0.0 if rides else min(0.0, float(lo[2]))
    if rides:
        src.hide_set(False)
        rel = s.release_frame or sim.animation_release(scene, src, cfg["frame_start"], cfg["frame_end"],
                                                       cfg["ground_z"] if use_ground else None, ignore=objs)
        sim.follow_animation(scene, src, objs, cfg["frame_start"], rel, hold=release)
        src.hide_set(True)
    elif release is not None:
        sim.hold_pieces(objs, release, cfg["frame_start"])
    n_glue = sim.add_glue(scene, objs, bonds, cfg, impact, weak)
    ground = [sim.add_ground(scene, cfg, fx)] if use_ground else []
    props = sim.make_props(scene, src.get("af_demo", ""), lo, hi, cfg, fx) if demo else []
    if ground or props:
        sim.make_passive(scene, ground + props, friction=cfg["friction"])
    if s.use_scene_colliders and not demo:
        skip = set(objs) | {src, s.impactor_object}
        sim.add_scene_colliders(scene, colliders.scene_colliders(context, skip), friction=cfg["friction"])
    sim.add_trigger(scene, cfg, impact, objs, lo, hi, fx, s.impactor_object)

    t1 = time.perf_counter()
    sim.bake(scene)
    t_bake = time.perf_counter() - t1

    fps = scene.render.fps / scene.render.fps_base
    xf = sim.sample_transforms(scene, objs, cfg["frame_start"], cfg["frame_end"])
    events, n_broken = debris.detect_events(xf, objs, bonds, fps, cfg["frame_start"])
    n_debris = 0
    data = debris.simulate(events, cfg, fps, xf.shape[0], ground_z=cfg["ground_z"] if use_ground else -1e6,
                           seed=cfg["seed"])
    if data is not None:
        path = os.path.join(debris.cache_dir(), f"debris_{int(time.time())}.npz")
        debris.save_cache(data, path)
        chips = debris.make_chips(int_mat, cfg["debris_elong"], cfg["seed"])
        debris.build_points_object(scene, data, path, cfg["frame_start"], fx, chips)
        n_debris = data["pos"].shape[1]

    root = bpy.data.objects.new(sim.ROOT, None)
    fx.objects.link(root)
    root.hide_viewport = True
    root["af_source"] = src.name
    root["af_bonds"] = json.dumps([(i, j, a, list(c)) for i, j, a, c in bonds])
    root["af_pieces"] = json.dumps([o.name for o in objs])
    scene.frame_set(cfg["frame_start"])
    total = time.perf_counter() - t0
    s.stats = (f"{len(objs)} pieces · {n_anchor} anchored · {n_glue} glue bonds · "
               f"{n_broken}/{len(bonds)} seams cracked · {n_debris} debris · "
               f"cut {t_cut:.2f}s · bake {t_bake:.2f}s · total {total:.2f}s"
               + (f" · {cfg['note']}" if cfg.get("note") else ""))
    return s.stats


# --------------------------------------------------------------------------- operators & UI

class AF_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_fracture.simulate"
    bl_label = "Fracture & Simulate"
    bl_description = ("Fracture the active mesh with the current settings, glue it, add the trigger and bake. "
                      "Nothing from the preset's demo scene is added")
    bl_options = {"REGISTER", "UNDO"}
    demo: BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        if props.demo:
            p = presets.get(props.pid or context.scene.aether_fracture.preset)
            return f"{p['desc']}. Builds this demo's own object and props, then simulates"
        return cls.bl_description

    def execute(self, context):
        s = context.scene.aether_fracture
        if self.demo:
            if self.pid:
                s.preset = self.pid
            _apply_preset(s, context)
        try:
            msg = run_pipeline(context, s, self.demo)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        except Exception as e:
            self.report({"ERROR"}, f"Aether Fracture failed: {e}")
            raise
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class AF_OT_clear(bpy.types.Operator):
    bl_idname = "aether_fracture.clear"
    bl_label = "Clear Fracture"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sim.clear(context.scene, restore_source=True)
        context.scene.aether_fracture.stats = ""
        return {"FINISHED"}


class AF_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_fracture.object_preset"
    bl_label = "Apply Material"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Sets how the active mesh breaks (pieces, " \
            "glue, debris, look). An animated object follows its animation and shatters where it hits"

    @classmethod
    def poll(cls, context):
        return _source(context, context.scene.aether_fracture) is not None

    @qol.tracked(QOL)
    def execute(self, context):
        s = context.scene.aether_fracture
        label, _d, src = presets.OBJECT_PRESETS[self.pid]
        p = presets.get(src)
        for k in presets.MATERIAL_KEYS:
            if k in p:
                setattr(s, k, p[k])
        ob = _source(context, s)
        # only the material: no impactor; it falls under gravity and breaks on whatever it hits
        s.anchor, s.use_scene_colliders, s.impact_uvw = "NONE", True, (0.5, 0.5, 0.0)
        if anim.is_animated(ob):
            s.trigger, s.release_frame = "ANIMATION", 0
            s.frame_start, s.frame_end = anim.scene_range(context.scene)
        else:
            s.trigger = "GRAVITY"
        n = len(colliders.scene_colliders(context, {ob}))
        how = "follows its animation, then breaks on contact" if s.trigger == "ANIMATION" else \
            "falls under gravity"
        hits = f", hits {n} scene object(s)" if n else ""
        self.report({"INFO"}, f"{ob.name} is now {label} ({how}{hits}): press Fracture & Simulate")
        return {"FINISHED"}


class AF_OT_load_preset(bpy.types.Operator):
    bl_idname = "aether_fracture.load_preset"
    bl_label = "Reset to Preset"

    def execute(self, context):
        s = context.scene.aether_fracture
        _apply_preset(s, context)
        return {"FINISHED"}


class AF_PT_panel(bpy.types.Panel):
    bl_label = "Aether Fracture"
    bl_order = ui_icon.order("fracture")
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("fracture", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("fracture"))

    def draw(self, context):
        s = context.scene.aether_fracture
        L = self.layout
        src = _source(context, s)
        preset_ui.sim_bar(L, "aether_fracture.simulate", "aether_fracture.clear", s, quality=None,
                          frames=("frame_start", "frame_end"), text="Fracture & Simulate", icon="MOD_EXPLODE",
                          stats=s.stats)
        preset_ui.object_presets(L, "aether_fracture.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()], [src] if src else [],
                                 need="Select a mesh to fracture")

        col = preset_ui.section_split(L, "aether_fracture_break", "Fracture" + (f" · {src.name}" if src else ""),
                                      "MOD_TRIANGULATE")
        if col is not None:
            if src is None:
                col.label(text="Select a mesh to fracture", icon="ERROR")
            col.prop(s, "material")
            col.prop(s, "pattern")
            if s.pattern == "GLASS":
                sub = col.column(align=True)
                sub.prop(s, "glass_rings")
                sub.prop(s, "glass_spokes")
            elif s.pattern == "BRICK":
                col.prop(s, "brick_size_m")
            else:
                col.prop(s, "num_pieces")
            if s.pattern == "WOOD":
                col.prop(s, "grain_stretch")
            col.prop(s, "impact_cluster")
            col.prop(s, "cluster_radius_m")
            col.prop(s, "seed")
            if fieldmask.has_field(src):
                fieldmask.draw_picker(col, s, src)
                col.prop(s, "field_mode")
                if s.field_mode != "NONE":
                    col.prop(s, "field_strength")
                    col.prop(s, "field_frame")

        col = preset_ui.section_split(L, "aether_fracture_trigger", "Trigger", "FORCE_FORCE")
        if col is not None:
            col.prop(s, "trigger")
            col.prop(s, "impact_at_cursor")
            if not s.impact_at_cursor:
                col.prop(s, "impact_uvw")
            if s.trigger == "CUSTOM":
                col.prop(s, "impactor_object")
            elif s.trigger == "DROP":
                col.prop(s, "drop_height_m")
                col.prop(s, "tilt_deg")
            elif s.trigger == "GRAVITY":
                preset_ui.hint(col, "Falls and breaks on what it hits")
            elif s.trigger == "ANIMATION":
                col.prop(s, "release_frame")
                col.prop(s, "shatter_radius_m")
                if src is not None and not anim.is_animated(src):
                    col.label(text="Animate the object first (it would just fall)", icon="ERROR")
            else:
                col.prop(s, "impact_dir")
                col.prop(s, "impact_frame")
                col.prop(s, "speed_ms")
                col.prop(s, "impactor_radius_m")
                col.prop(s, "shatter_radius_m")
                if s.trigger == "WRECKING_BALL":
                    col.prop(s, "punch_depth_m")
            col.prop(s, "use_ground")
            col.prop(s, "use_scene_colliders")

        col = preset_ui.section_split(L, "aether_fracture_physics", "Material Physics", "PHYSICS", closed=True)
        if col is not None:
            col.prop(s, "density")
            col.prop(s, "glue_mpa")
            col.prop(s, "friction")
            col.prop(s, "restitution")
            sub = col.column(align=True)
            sub.prop(s, "lin_damp")
            sub.prop(s, "ang_damp")
            col.prop(s, "anchor")
            if s.anchor != "NONE":
                col.prop(s, "anchor_band_m")

        col = preset_ui.section_split(L, "aether_fracture_edges", "Crack Edges", "MOD_NOISE", closed=True)
        if col is not None:
            col.prop(s, "noise_amp_m")
            col.prop(s, "noise_freq")
            col.prop(s, "detail_m")

        col = preset_ui.section_split(L, "aether_fracture_debris", "Debris", "PARTICLES", closed=True)
        if col is not None:
            col.prop(s, "max_debris")
            sub = col.column(align=True)
            sub.prop(s, "debris_min_m")
            sub.prop(s, "debris_max_m")
            col.prop(s, "debris_elong")
            col.prop(s, "debris_spread_ms")
            col.prop(s, "debris_per_m2")

        col = preset_ui.section_split(L, "aether_fracture_solver", "Solver", "TIME", closed=True)
        if col is not None:
            col.prop(s, "substeps")
            col.prop(s, "iterations")

        qol.draw(L, context, QOL)
        header, body = L.panel("aether_scene_presets", default_closed=True)
        header.label(text="Demo Scenes", icon=preset_ui.SCENE_ICON)
        if body is not None:
            box = body.box()
            box.label(text="Builds a full example: its own object and props", icon="INFO")
            grid = box.grid_flow(row_major=True, columns=1, even_columns=True, align=True)
            for pid, p in presets.PRESETS.items():
                op = grid.operator("aether_fracture.simulate", text=p["label"], icon=preset_ui.SCENE_ICON)
                op.demo, op.pid = True, pid


CLASSES = (AF_Settings, AF_OT_simulate, AF_OT_clear, AF_OT_object_preset, AF_OT_load_preset, AF_PT_panel) \
    + qol.classes(QOL)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_fracture = PointerProperty(type=AF_Settings)
    debris.register()
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    debris.unregister()
    del bpy.types.Scene.aether_fracture
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
