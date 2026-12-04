bl_info = {
    "name": "Aether Motion",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Procedural cloners, effectors, falloffs and particle instancing on Geometry Nodes",
    "category": "Animation",
}

import math

import bpy

from . import ui_icon
from bpy.props import EnumProperty, IntProperty, PointerProperty, StringProperty

from . import audio
from . import fracture
from . import preset_ui, presets
from . import scene as S

CLONERS = [
    ("GRID", "Grid", "3D grid of clones"),
    ("LINEAR", "Linear", "Clones in a line with stepped offset/rotation/scale"),
    ("RADIAL", "Radial", "Clones around a circle or spiral"),
    ("OBJECT", "Object Surface", "Scatter on the active mesh (surface or vertices)"),
    ("SPLINE", "Spline", "Clones along the active curve"),
    ("PARTICLES", "Particle Emitter", "Simulated particles emitted from the active mesh"),
    ("TEXT", "Text", "One clone per character of the Text below (animate with Stagger)"),
    ("FRACTURE", "Fracture", "Voronoi-fracture the active mesh; every piece is a clone"),
]
EFFECTORS = [
    ("PLAIN", "Plain", "Uniform offset inside the falloff"),
    ("RANDOM", "Random", "Per-clone random offset/rotation/scale/colour"),
    ("NOISE", "Noise", "Drifting 3D noise field (size in m, speed in m/s)"),
    ("WAVE", "Wave", "Travelling linear or radial sine wave (m, Hz)"),
    ("STEP", "Step", "Ramp by clone order"),
    ("STAGGER", "Stagger", "Per-clone timed animation with easing (typewriter, cascades, text animators)"),
    ("PUSH", "Push", "Push clones away from a centre object (explosions, shatter)"),
    ("COLOR", "Color Map", "Map colours onto clones: gradient, radial, order, palette, noise or a mesh's colours"),
    ("IMAGE", "Image", "Image colour onto clones; its brightness drives position/rotation/scale"),
    ("AIM", "Aim", "Point clones' Z axis at a target"),
    ("DELAY", "Delay", "Inertia: clones lag behind their target transform"),
    ("AGE", "Age", "Ramp by normalised particle age (fade, cool, shrink over life)"),
    ("AUDIO", "Audio", "Drive clones by the audio file's spectrum, level, bass/mid/high or beats"),
]
EFFECTOR_DEFAULTS = {
    "STAGGER": {"Uniform Scale": -1.0},
    "PUSH": {"Position": (0.5, 0.5, 0.5)},
    "COLOR": {"Color Mix": 1.0},
    "IMAGE": {"Color Mix": 1.0, "Scale": (0.0, 0.0, 2.0)},
}


class MG_Settings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="One-click motion graphics scene preset with cloners, effectors, and shaders")
    cloner: EnumProperty(name="Cloner", items=CLONERS,
                         description="Distribution layout for a new Motion Cloner (Grid, Radial, Linear, Honeycomb, Surface, Text, Fracture, etc.)")
    effector: EnumProperty(name="Effector", items=EFFECTORS,
                           description="Procedural animator added to the active Cloner (Plain, Random, Step, Sound, Shader, Delay, etc.)")
    shapes: EnumProperty(name="Shapes", items=[(k, k, "") for k in S.SHAPE_SETS], default="Cubes",
                         description="Built-in geometric primitive set instanced by the Cloner when no custom object is selected")
    audio_path: StringProperty(name="Audio File", subtype="FILE_PATH",
                               description="Music for Audio presets and Audio effectors (wav, mp3, flac, ogg…)")
    text: StringProperty(name="Text", default="AETHER", description="Text for Text presets and the Text cloner")
    font: PointerProperty(name="Font", type=bpy.types.VectorFont, description="Font (Blender's default if empty)")
    image: PointerProperty(name="Image", type=bpy.types.Image,
                           description="Image for Image presets and Image effectors (a built-in sunset if empty)")
    pieces: IntProperty(name="Pieces", default=40, min=2, max=400, description="Voronoi pieces for the Fracture cloner")


def _host(context):
    ob = context.active_object
    if ob is None:
        return None
    if ob.get("mg_host"):
        return ob
    if ob.parent is not None and ob.parent.get("mg_host"):
        return ob.parent
    return None


class MG_OT_preset(bpy.types.Operator):
    bl_idname = "aether_motion.preset"
    bl_label = "Create Preset"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        pid = props.pid or context.scene.aether_motion.preset
        return presets.PRESETS.get(pid, ("", ""))[1] + ". Builds this setup's own objects"

    def execute(self, context):
        s = context.scene.aether_motion
        if self.pid:
            s.preset = self.pid
        try:
            presets.build(context, s.preset)
        except FileNotFoundError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class MG_OT_add_cloner(bpy.types.Operator):
    bl_idname = "aether_motion.add_cloner"
    bl_label = "Add Cloner"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.aether_motion
        src = context.active_object
        shapes = S.library(context.scene)[s.shapes]
        host = S.new_host(context.scene, f"MG_{s.cloner.title()}Cloner")
        extra = {}
        if s.cloner in {"OBJECT", "PARTICLES"}:
            if src is None or src.type != "MESH" or src.get("mg_host"):
                self.report({"WARNING"}, "Select a mesh first to scatter on / emit from")
            else:
                extra = {"Target" if s.cloner == "OBJECT" else "Emitter": src}
        if s.cloner == "SPLINE":
            if src is None or src.type != "CURVE":
                self.report({"WARNING"}, "Select a curve first")
            else:
                extra = {"Curve": src}
        if s.cloner == "TEXT":
            shapes = None
            host.rotation_euler = (math.pi / 2, 0.0, 0.0)
            host.location = context.scene.cursor.location.copy()
            extra = {"Text": s.text or "AETHER", "Font": s.font or S.default_font()}
        if s.cloner == "FRACTURE":
            shapes = None
            if src is None or src.type != "MESH" or src.get("mg_host"):
                self.report({"WARNING"}, "Select a mesh to fracture first")
            else:
                extra = {"Pieces": fracture.fracture(context.scene, src, s.pieces, 0, src.name)}
                src.hide_viewport = src.hide_render = True
                src["mg_fractured"] = True
        S.add_cloner(host, s.cloner, shapes, **extra)
        for o in context.view_layer.objects:
            o.select_set(False)
        host.select_set(True)
        context.view_layer.objects.active = host
        return {"FINISHED"}


class MG_OT_add_effector(bpy.types.Operator):
    bl_idname = "aether_motion.add_effector"
    bl_label = "Add Effector"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _host(context) is not None

    def execute(self, context):
        s = context.scene.aether_motion
        values = dict(EFFECTOR_DEFAULTS.get(s.effector, {}))
        if s.effector == "IMAGE":
            values["Image"] = s.image or presets.default_image()
        if s.effector == "AUDIO":
            try:
                values = audio.prepare(context.scene, s.audio_path).inputs("SPECTRUM", **{"Scale": (0, 0, 3.0)})
            except FileNotFoundError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
        S.add_effector(_host(context), s.effector, **values)
        return {"FINISHED"}


class MG_OT_add_falloff(bpy.types.Operator):
    bl_idname = "aether_motion.add_falloff"
    bl_label = "Add Falloff Gizmo"
    bl_description = "Create an Empty gizmo that limits this effector (scale it to resize)"
    bl_options = {"REGISTER", "UNDO"}
    modifier: StringProperty()

    def execute(self, context):
        host = _host(context)
        mod = host.modifiers.get(self.modifier)
        S.add_falloff(host, mod, 0, 1.0, context.scene.cursor.location.copy())
        return {"FINISHED"}


class MG_OT_stop_audio(bpy.types.Operator):
    bl_idname = "aether_motion.stop_audio"
    bl_label = "Stop Audio"
    bl_description = ("Stop playback and silence every sound, re-opening the audio device "
                      "(use when a song keeps playing)")

    def execute(self, context):
        audio.stop_playback()
        restarted = audio.restart_device()
        self.report({"INFO"}, "Audio stopped" + (" and device restarted" if restarted else ""))
        return {"FINISHED"}


class MG_OT_clear(bpy.types.Operator):
    bl_idname = "aether_motion.clear"
    bl_label = "Clear Motion"
    bl_description = ("Stop audio and delete every Aether Motion host, gizmo, preset, sound strip and baked audio/image "
                      "(your own objects are kept; fractured sources are unhidden)")
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        audio.stop_playback()
        strips = audio.remove_strips()
        n = S.clear_all()
        audio.restart_device()
        self.report({"INFO"}, f"Removed {n} Motion objects and {strips} sound strips")
        return {"FINISHED"}


class MG_OT_reset_settings(bpy.types.Operator):
    bl_idname = "aether_motion.reset_settings"
    bl_label = "Reset Motion Settings"
    bl_description = "Return the panel's preset, cloner, effector, text, image and audio choices to defaults"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.aether_motion
        for p in s.bl_rna.properties:
            if p.identifier != "rna_type" and not p.is_readonly:
                s.property_unset(p.identifier)
        return {"FINISHED"}


class MG_PT_panel(bpy.types.Panel):
    bl_label = "Aether Motion"
    bl_order = ui_icon.order("motion")
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("motion", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("motion"))

    def draw(self, context):
        s = context.scene.aether_motion
        L = self.layout

        box = L.box()
        col = box.column(align=True)
        row = col.row(align=True)
        row.prop(s, "cloner", text="")
        if s.cloner == "FRACTURE":
            row.prop(s, "pieces")
        elif s.cloner != "TEXT":
            row.prop(s, "shapes", text="")
        if s.preset in presets.TEXT_PRESETS or s.cloner == "TEXT":
            col.prop(s, "text", text="", icon="FONT_DATA")
            col.template_ID(s, "font", open="font.open")
        if s.preset in presets.IMAGE_PRESETS or s.effector == "IMAGE":
            col.template_ID(s, "image", open="image.open")
        box.separator(factor=0.3)
        row = preset_ui.go_row(box)
        preset_ui.go(row, "aether_motion.add_cloner", "Add Cloner", "MOD_ARRAY")

        host = _host(context)
        header, body = L.panel("aether_motion_effectors", default_closed=False)
        header.label(text=f"Effectors · {host.name}" if host else "Effectors", icon="FORCE_HARMONIC")
        if body is not None:
            if host is None:
                preset_ui.hint(body, "Select a Motion host to add effectors")
            else:
                row = body.row(align=True)
                row.prop(s, "effector", text="")
                row.operator("aether_motion.add_effector", text="Add", icon="ADD")
                for mod in host.modifiers:
                    if not S.is_mg(mod):
                        continue
                    box = body.box()
                    head = box.row(align=True)
                    head.prop(mod, "show_expanded", text="", emboss=False,
                              icon="DOWNARROW_HLT" if mod.show_expanded else "RIGHTARROW")
                    head.label(text=mod.name)
                    head.prop(mod, "show_viewport", text="")
                    if mod.node_group.get("mg_effector"):
                        head.operator("aether_motion.add_falloff", text="", icon="SPHERE").modifier = mod.name
                    if not mod.show_expanded:
                        continue
                    col = box.column()
                    col.use_property_split = True
                    col.use_property_decorate = False
                    for item in mod.node_group.interface.items_tree:
                        if item.item_type != "SOCKET" or item.in_out != "INPUT" \
                                or item.socket_type == "NodeSocketGeometry":
                            continue
                        col.prop(S.input_slot(mod, item), "value", text=item.name)

        body = preset_ui.section(L, "aether_motion_audio", "Audio", "SOUND", closed=not s.audio_path)
        if body is not None:
            body.prop(s, "audio_path", text="")
            body.operator("aether_motion.stop_audio", icon="MUTE_IPO_ON")

        body = preset_ui.section(L, "aether_motion_tools", "Tools", "TOOL_SETTINGS", closed=True)
        if body is not None:
            row = body.row(align=True)
            row.operator("aether_motion.clear", icon="TRASH")
            row.operator("aether_motion.reset_settings", icon="LOOP_BACK")

        preset_ui.scene_presets(L, "aether_motion.preset", [(k, v[0]) for k, v in presets.PRESETS.items()],
                                title="Preset Setups", note="Builds a complete Motion setup with its own objects")


CLASSES = (MG_Settings, MG_OT_preset, MG_OT_add_cloner, MG_OT_add_effector, MG_OT_add_falloff,
           MG_OT_stop_audio, MG_OT_clear, MG_OT_reset_settings, MG_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_motion = PointerProperty(type=MG_Settings)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    del bpy.types.Scene.aether_motion
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
