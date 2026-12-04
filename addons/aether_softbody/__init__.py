bl_info = {
    "name": "Aether Softbody",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Fast XPBD soft bodies with real material units, collisions, pins and plasticity",
    "category": "Physics",
}

import bpy

from . import ui_icon
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       PointerProperty, StringProperty)

from . import air, anim, bake, colliders, fieldmask, materials, preset_ui, presets, qol

# Follow Animation strength an object preset gives an animated object (lighter = more jiggle and lag)
FOLLOW = dict(BALLOON=0.2, JELLO=0.25, GUMMY=0.35, SILICONE=0.35, RUBBER=0.4, FOAM=0.3, FLESH=0.3, CLAY=0.5)

QOL = qol.Config(
    "softbody", "Softbody", "aether_softbody", "aether_softbody", "aether_softbody.object_preset",
    targets=lambda c: _meshes(c), obj_attrs=("aether_soft",), clear=lambda c: bake.clear(c.scene),
    outputs=lambda sc: [o for o in sc.objects if o.modifiers.get(bake.MOD_NAME)],
    frames=lambda sc: (sc.aether_softbody.frame_start, sc.aether_softbody.frame_end),
    ground=lambda sc: (sc.aether_softbody.use_floor, sc.aether_softbody.floor_height),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0], volume=presets.OBJECT_PRESETS, floaters={"BALLOON"})

ROLES = [("NONE", "None", ""), ("SOFT", "Soft Body", ""), ("COLLIDER", "Collider", "")]
PHYS = [(k, k.title(), "") for k in materials.PHYSICAL]


def _apply_phys(self, context):
    ob = self.id_data
    if isinstance(ob, bpy.types.Object) and ob.type == "MESH":
        materials.apply_physical(ob, self.physical)


def _apply_preset_quality(self, context):
    q = presets.QUALITY[self.quality]
    self.substeps, self.iterations = q


class AS_ObjectSettings(bpy.types.PropertyGroup):
    role: EnumProperty(name="Role", items=ROLES,
                       description="Role in the softbody simulation (Softbody elastic mesh or rigid Collider)")
    physical: EnumProperty(name="Material", items=PHYS, update=_apply_phys,
                           description="Elastic material preset filling stiffness, Poisson ratio, density, and viscosity")
    stiffness_kpa: FloatProperty(name="Young's Modulus (kPa)", default=3.0, min=0.01, soft_max=5000,
                                 description="Stiffness. Jello 1–5, gummy 40, silicone 60, foam 20, rubber 600+")
    poisson: FloatProperty(name="Poisson Ratio", default=0.45, min=0.0, max=0.495,
                           description="Volume preservation: 0.5 incompressible, 0.15 foam squashes")
    density: FloatProperty(name="Density (kg/m³)", default=1030, min=1.0, soft_max=8000,
                           description="Material density in kg/m³ controlling weight and inertia (water/jello ~1000, foam ~60)")
    damping: FloatProperty(name="Air Drag (1/s)", default=0.05, min=0.0, soft_max=5.0,
                           description="Global air drag damping overall body velocity")
    internal_damping: FloatProperty(name="Viscosity (ms)", default=1.5, min=0.0, soft_max=30.0,
                                    description="Kelvin-Voigt retardation time: how fast wobble dies and how much "
                                                "impact energy is absorbed. Rubber 0.15, jello 1.5, flesh 4, foam 10")
    friction: FloatProperty(name="Friction", default=0.6, min=0.0, soft_max=1.5,
                            description="Sliding friction against the floor, colliders, and other soft bodies")
    fill: EnumProperty(name="Filled With", items=air.FILL, default="NONE",
                       description="Hollow gas-filled skin (balloon): the body weighs a thin latex skin plus the "
                                   "gas, feels buoyancy and air drag. Nothing = solid material")
    bounce: FloatProperty(name="Restitution", default=0.05, min=0.0, max=1.0,
                          description="Impact bounce elasticity on collision (0 = thud, 1 = high bounce)")
    plastic_yield: FloatProperty(name="Plastic Yield (strain)", default=0.0, min=0.0, soft_max=0.5,
                                 description="Strain threshold beyond which the softbody starts permanently denting")
    plastic_creep: FloatProperty(name="Plastic Flow", default=0.0, min=0.0, max=1.0,
                                 description="0 elastic; >0 keeps dents (clay, dough)")
    resolution: IntProperty(name="Resolution", default=10, min=2, soft_max=40,
                            description="Lattice cells along the longest side")
    pin_group: StringProperty(name="Pin Group", description="Vertex group (weight > 0.5) that follows animation")
    field_mode: EnumProperty(name="Field", default="NONE", description="Use this object's Aether Fields bake",
                             items=[("NONE", "Off", "Ignore the field"),
                                    ("ACTIVATE", "Activate", "Becomes soft only where the field has reached: the "
                                                             "rest holds its shape until the field gets there"),
                                    ("PIN", "Pin", "Held wherever the field is above the threshold, frame by frame")])
    field_threshold: FloatProperty(name="Field Threshold", default=0.5, min=0.0, max=1.0,
                                   description="Field value that counts as reached")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")
    velocity: FloatVectorProperty(name="Velocity (m/s)", size=3, subtype="VELOCITY",
                                  description="Initial linear launch velocity in meters per second")
    spin: FloatVectorProperty(name="Spin (rad/s)", size=3,
                              description="Initial angular spin velocity around X, Y, Z in radians per second")
    follow_anim: FloatProperty(name="Follow Animation", default=0.0, min=0.0, max=1.0,
                               description="Pull the body toward the object's animated position every frame. "
                                           "0 free, 0.2-0.5 follows with jiggle, 1 locked to the animation")
    follow_release: IntProperty(name="Release Frame", default=0, min=0,
                                description="Stop following at this frame and fly free with the animation's "
                                            "velocity (0 = follow the whole shot)")
    inherit_motion: BoolProperty(name="Inherit Motion", default=True,
                                 description="Start with the velocity the object's animation has at the start frame")


class AS_SceneSettings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="Quick-start softbody demo scene preset")
    quality: EnumProperty(name="Quality", items=[(k, k.title(), "") for k in presets.QUALITY],
                          default="STANDARD", update=_apply_preset_quality,
                          description="Substep and solver iteration accuracy preset")
    substeps: IntProperty(name="Substeps", default=12, min=1, soft_max=60,
                          description="Physics substeps per frame (higher = stabler stiff rubber and fast impacts)")
    iterations: IntProperty(name="Iterations", default=4, min=1, soft_max=30,
                            description="FEM constraint relaxation iterations per substep")
    frame_start: IntProperty(name="Start", default=1, description="First frame of the softbody simulation bake")
    frame_end: IntProperty(name="End", default=120, description="Last frame of the softbody simulation bake")
    gravity: FloatProperty(name="Gravity (g)", default=1.0, soft_min=-2, soft_max=2,
                           description="Gravity multiplier relative to Earth gravity (1.0 = -9.81 m/s²)")
    use_floor: BoolProperty(name="Ground Plane", default=True,
                            description="Enable an infinite flat collision floor beneath the soft bodies")
    floor_height: FloatProperty(name="Ground Height (m)", default=0.0, subtype="DISTANCE",
                                description="World Z elevation of the ground plane")
    self_collision: BoolProperty(name="Self Collision", default=False,
                                 description="Let a body fold onto itself (drapes, long shapes). Bodies always collide "
                                             "with each other")
    thickness: FloatProperty(name="Contact Thickness (m)", default=0.004, min=0.0005, soft_max=0.05,
                             subtype="DISTANCE",
                             description="Minimum collision separation gap between surfaces in meters")
    last_stats: StringProperty(name="Last Bake", description="Summary statistics from the latest softbody bake")


def _meshes(context):
    return [o for o in context.selected_objects if o.type == "MESH"]


class AS_OT_make(bpy.types.Operator):
    bl_idname = "aether_softbody.make"
    bl_label = "Make Soft"
    bl_description = "Turn selected meshes into soft bodies using the chosen material"
    bl_options = {"REGISTER", "UNDO"}
    role: StringProperty(default="SOFT")

    def execute(self, context):
        obs = _meshes(context)
        if not obs:
            self.report({"WARNING"}, "Select mesh objects")
            return {"CANCELLED"}
        for o in obs:
            o.aether_soft.role = self.role
            if self.role == "SOFT":
                materials.apply_physical(o, o.aether_soft.physical)
        return {"FINISHED"}


class AS_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_softbody.simulate"
    bl_label = "Simulate"
    bl_description = "Solve the scene and bake to Mesh Cache (plays back instantly, renders natively)"

    def execute(self, context):
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            st = bake.simulate(context, lambda k, n: wm.progress_update(100 * k / n))
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        self.report({"INFO"}, context.scene.aether_softbody.last_stats)
        return {"FINISHED"}


class AS_OT_clear(bpy.types.Operator):
    bl_idname = "aether_softbody.clear"
    bl_label = "Clear Bake"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        bake.clear(context.scene)
        return {"FINISHED"}


class AS_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_softbody.object_preset"
    bl_label = "Apply Material"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Makes the selected meshes soft with this " \
            "material and look; adds nothing to the scene"

    @classmethod
    def poll(cls, context):
        return bool(_meshes(context))

    @qol.tracked(QOL)
    def execute(self, context):
        obs = _meshes(context)
        moving = 0
        for o in obs:
            p = o.aether_soft
            p.role = "SOFT"
            p.physical = self.pid
            materials.apply_physical(o, self.pid)
            if anim.is_animated(o):
                moving += 1
                p.follow_anim, p.follow_release, p.inherit_motion = FOLLOW.get(self.pid, 0.3), 0, True
            else:
                p.follow_anim = 0.0
        s = context.scene.aether_softbody
        if moving:
            s.frame_start, s.frame_end = anim.scene_range(context.scene)
        cols = [c for c in colliders.scene_colliders(context, obs) if c.aether_soft.role == "NONE"]
        for c in cols:
            c.aether_soft.role = "COLLIDER"
        still = [o for o in obs if not anim.is_animated(o)]
        if still and s.use_floor:
            s.floor_height = min(0.0, colliders.lowest_z(still))
        msg = f"{len(obs)} object(s) are now {presets.OBJECT_PRESETS[self.pid][0]}"
        extra = [f"{moving} follow their animation"] if moving else []
        extra += [f"{len(cols)} scene object(s) collide"] if cols else []
        self.report({"INFO"}, msg + ("; " + "; ".join(extra) if extra else ""))
        return {"FINISHED"}


class AS_OT_preset(bpy.types.Operator):
    bl_idname = "aether_softbody.preset"
    bl_label = "Demo Scene"
    bl_description = "Build this preset's complete demo scene (objects, camera, lights) and simulate it"
    bl_options = {"REGISTER", "UNDO"}
    simulate: BoolProperty(default=True)
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.describe(props.pid or context.scene.aether_softbody.preset) + \
            ". Builds this demo's own objects, camera and lights, then simulates"

    def execute(self, context):
        s = context.scene.aether_softbody
        if self.pid:
            s.preset = self.pid
        presets.build(context, s.preset)
        if self.simulate:
            bpy.ops.aether_softbody.simulate()
        return {"FINISHED"}


class AS_PT_softbody(bpy.types.Panel):
    bl_label = "Aether Softbody"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("softbody")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("softbody", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("softbody"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_softbody
        preset_ui.sim_bar(L, "aether_softbody.simulate", "aether_softbody.clear", s,
                          frames=("frame_start", "frame_end"), stats=s.last_stats)
        preset_ui.object_presets(L, "aether_softbody.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()], _meshes(context))

        body = preset_ui.section(L, "aether_softbody_objects", "Objects", "OBJECT_DATA")
        ob = context.active_object
        p = ob.aether_soft if ob is not None and ob.type == "MESH" and ob.aether_soft.role != "NONE" else None
        if body is not None:
            row = body.row(align=True)
            row.operator("aether_softbody.make", text="Make Soft", icon="MOD_SOFT").role = "SOFT"
            row.operator("aether_softbody.make", text="Collider", icon="MOD_PHYSICS").role = "COLLIDER"
            row.operator("aether_softbody.make", text="", icon="X").role = "NONE"
            if p is None:
                preset_ui.hint(body, "Select a mesh and make it soft")
            else:
                col = body.box().column()
                col.use_property_split = True
                col.use_property_decorate = False
                col.label(text=ob.name, icon="OBJECT_DATA")
                col.prop(p, "role")
                if p.role == "SOFT":
                    col.prop(p, "physical")
                    col.prop(p, "resolution")
                    col.prop_search(p, "pin_group", ob, "vertex_groups")
                    col.prop(p, "velocity")
                    col.prop(p, "spin")
                    if fieldmask.has_field(ob):
                        fieldmask.draw_picker(col, p, ob)
                        col.prop(p, "field_mode")
                        if p.field_mode != "NONE":
                            col.prop(p, "field_threshold")
                else:
                    col.prop(p, "friction")
                    col.prop(p, "bounce")

        if p is not None and p.role == "SOFT":
            col = preset_ui.section_split(L, "aether_softbody_material", "Material", "MATERIAL")
            if col is not None:
                col.prop(p, "stiffness_kpa")
                col.prop(p, "poisson")
                col.prop(p, "density")
                col.prop(p, "fill")
                col.separator()
                col.prop(p, "internal_damping")
                col.prop(p, "damping")
                col.prop(p, "friction")
                col.prop(p, "bounce")
                col.separator()
                col.prop(p, "plastic_yield")
                col.prop(p, "plastic_creep")
            title = "Animation" + ("" if anim.is_animated(ob) else " · object not animated")
            col = preset_ui.section_split(L, "aether_softbody_anim", title, "ANIM", closed=True)
            if col is not None:
                col.prop(p, "follow_anim", slider=True)
                sub = col.column()
                sub.active = p.follow_anim > 0
                sub.prop(p, "follow_release")
                col.prop(p, "inherit_motion")

        col = preset_ui.section_split(L, "aether_softbody_solver", "Solver", "PHYSICS", closed=True)
        if col is not None:
            sub = col.column(align=True)
            sub.prop(s, "substeps")
            sub.prop(s, "iterations")
            col.prop(s, "gravity")
            row = col.row(heading="Ground", align=True)
            row.prop(s, "use_floor", text="")
            sub = row.row(align=True)
            sub.active = s.use_floor
            sub.prop(s, "floor_height", text="")
            col.prop(s, "self_collision")
            col.prop(s, "thickness")

        qol.draw(L, context, QOL)
        preset_ui.scene_presets(L, "aether_softbody.preset", [(k, v[0]) for k, v in presets.PRESETS.items()])


CLASSES = (AS_ObjectSettings, AS_SceneSettings, AS_OT_make, AS_OT_simulate, AS_OT_clear, AS_OT_object_preset, AS_OT_preset,
           AS_PT_softbody) + qol.classes(QOL)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.aether_soft = PointerProperty(type=AS_ObjectSettings)
    bpy.types.Scene.aether_softbody = PointerProperty(type=AS_SceneSettings)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    del bpy.types.Scene.aether_softbody
    del bpy.types.Object.aether_soft
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
