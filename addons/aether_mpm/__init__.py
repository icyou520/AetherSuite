bl_info = {
    "name": "Aether MPM",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "GPU Material Point Method: snow, sand, mud, jelly, metal, lava and melting solids in one solver",
    "category": "Physics",
}

import bmesh
import bpy
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       PointerProperty, StringProperty)
from mathutils import Vector

from . import anim, bake, colliders, fieldmask, materials, preset_apply, preset_ui, presets, qol, ui_icon


def _domain_issues(context, obs):
    dom = bake.domain_object(context.scene)
    if dom is None:
        return [("ERROR", "There is no Domain box: Simulate needs one (any blue preset adds it)")]
    lo, hi = qol.world_box(dom)
    out = []
    for o in obs:
        a, b = qol.world_box(o)
        if any(a[i] < lo[i] - 1e-4 or b[i] > hi[i] + 1e-4 for i in range(3)):
            out.append(("WARNING", f"{o.name} pokes out of {dom.name}: the part outside is pushed inside"))
    return out


QOL = qol.Config(
    "mpm", "MPM", "aether_mpm", "aether_mpm", "aether_mpm.object_preset",
    targets=lambda c: preset_apply.selected_meshes(c), obj_attrs=("aether_mpm",),
    clear=lambda c: bake.clear(c.scene),
    outputs=lambda sc: [o for o in sc.objects if o.get("am_dir")],
    frames=lambda sc: (sc.aether_mpm.frame_start, sc.aether_mpm.frame_end),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0], volume=presets.OBJECT_PRESETS, extra=_domain_issues)

ROLES = [("NONE", "None", ""), ("DOMAIN", "Domain", "The simulation box (its faces are solid walls)"),
         ("MATERIAL", "Material", "Filled with particles of its material"),
         ("EMITTER", "Emitter", "Keeps pouring out its material"),
         ("COLLIDER", "Collider", "Solid obstacle (can move, can be a heater)")]


def _material(self, context):
    if self.material != "CUSTOM":
        materials.apply(self, self.material)


def _quality(self, context):
    presets.apply_quality(context.scene)


def _display(self, context):
    bake.apply_display(context.scene)


class AM_ObjectSettings(bpy.types.PropertyGroup):
    role: EnumProperty(name="Role", items=ROLES,
                       description="Role of this object in the MPM simulation (Domain, Material body, Emitter, or Collider)")
    material: EnumProperty(name="Material", items=materials.enum_items(), update=_material,
                           description="Sets every physical setting below to a real material")
    model: EnumProperty(name="Behaviour", items=materials.MODELS,
                        description="Constitutive physics law (Elastic, Snow, Sand, Liquid, Viscoplastic paste/metal)")
    density: FloatProperty(name="Density (kg/m³)", default=1000.0, min=1.0, soft_max=10000.0,
                           description="Physical mass density in kg/m³ (snow ~400, water 1000, sand 1600, metal 7800)")
    youngs: FloatProperty(name="Stiffness (Pa)", default=1.0e5, min=10.0, soft_max=1.0e7,
                          description="Young's modulus. Jelly 30 kPa, rubber 300 kPa; stiffer needs more substeps")
    poisson: FloatProperty(name="Poisson Ratio", default=0.3, min=0.0, max=0.49,
                           description="0 squashes freely, 0.49 keeps its volume like rubber")
    theta_c: FloatProperty(name="Critical Compression", default=0.025, min=0.001, max=0.5, precision=4,
                           description="How far snow squeezes before it packs permanently")
    theta_s: FloatProperty(name="Critical Stretch", default=0.0075, min=0.0005, max=0.5, precision=4,
                           description="How far snow stretches before it breaks apart (smaller = more brittle)")
    hardening: FloatProperty(name="Hardening", default=10.0, min=0.0, max=30.0,
                             description="How much harder snow gets as it is packed")
    friction_angle: FloatProperty(name="Friction Angle", default=33.0, min=0.0, max=60.0,
                                  description="Angle of repose of a sand pile (degrees)")
    cohesion: FloatProperty(name="Cohesion", default=0.0, min=0.0, max=0.05, precision=4,
                            description="Stickiness between grains: wet sand holds steep walls and chunks")
    bulk: FloatProperty(name="Bulk Modulus (Pa)", default=2.0e5, min=1.0e3, soft_max=1.0e7,
                        description="How strongly a liquid resists compression (higher = less bouncy, slower)")
    tension: FloatProperty(name="Stickiness", default=0.0, min=0.0, max=1.0,
                           description="How much a liquid holds together under tension (honey strings)")
    viscosity: FloatProperty(name="Viscosity (Pa·s)", default=0.0, min=0.0, soft_max=50.0, precision=3,
                             description="Water 0.001, oil 0.1, honey 8. Also damps wobble in solids")
    yield_stress: FloatProperty(name="Yield Stress (Pa)", default=1.0e3, min=0.0, soft_max=1.0e6,
                                description="Stress where it starts to flow or dent for good. Toothpaste 120, "
                                            "mud 250, clay 4000, soft metal 30000")
    plastic_visc: FloatProperty(name="Flow Resistance", default=10.0, min=0.0, soft_max=500.0,
                                description="How slowly it flows once past yield (0 = instantly, like metal)")
    yield_hardening: FloatProperty(name="Work Hardening (Pa)", default=0.0, min=0.0, soft_max=1.0e6,
                                   description="Yield stress gained per unit of permanent deformation")
    use_melt: BoolProperty(name="Melts", description="Solid when cold, liquid above its melting point")
    melt_point: FloatProperty(name="Melting Point", default=0.5, min=0.0, max=1.0,
                              description="Normalized temperature threshold where the solid transitions into a liquid")
    melt_width: FloatProperty(name="Melt Range", default=0.1, min=0.01, max=0.5,
                              description="Temperature band over which it goes from solid to runny")
    liquid_viscosity: FloatProperty(name="Melted Viscosity", default=1.0, min=0.0, soft_max=50.0,
                                    description="Fluid viscosity once melted above Melting Point (0.1 runny, 10 thick)")
    conductivity: FloatProperty(name="Heat Pickup", default=1.0, min=0.0, soft_max=10.0,
                                description="How fast the material takes on the temperature around it")
    heat_attribute: StringProperty(name="Heat Attribute",
                                   description="Float point attribute (0..1) on this object's mesh, read every frame: "
                                               "material that started near a vertex is warmed toward its value. "
                                               "Animate it (with Use Deforming Geometry) to sweep a melt front")
    use_damage: BoolProperty(name="Breaks", description="Cracks under strain and crumbles into loose rubble")
    damage_strain: FloatProperty(name="Crack Strain", default=0.01, min=0.001, max=0.5, precision=3,
                                 description="Stretch where cracks start (smaller = more brittle)")
    damage_rate: FloatProperty(name="Crack Speed", default=0.2, min=0.01, max=5.0,
                               description="How quickly cracks grow once started")
    temperature: FloatProperty(name="Temperature", default=0.3, min=0.0, max=1.0,
                               description="Starting temperature: 0 cold, 0.5 melting point, 1 hot")
    velocity: FloatVectorProperty(name="Velocity (m/s)", subtype="VELOCITY", size=3,
                                  description="Initial or emitted material velocity vector in m/s")
    inherit_motion: BoolProperty(name="Inherit Motion", default=True,
                                 description="An animated object starts with (or emits at) its own speed")
    output: EnumProperty(name="Output", items=materials.OUTPUTS,
                         description="How the simulated MPM particles are turned back into Blender geometry (Auto, Mesh, Surface, or Points)")
    keep_look: BoolProperty(name="Keep My Material", default=True,
                            description="Render the result with the object's own material instead of the preset's")
    rigid_pieces: BoolProperty(name="Rigid Pieces", default=False,
                               description="Mesh output: each separate piece keeps its shape and only moves and "
                                           "turns with the material around it (buttons, eyes, a carrot nose)")
    emit_start: IntProperty(name="Emit Start", default=1, description="First frame this MPM Emitter spawns material")
    emit_end: IntProperty(name="Emit End", default=100, description="Last frame this MPM Emitter spawns material")
    friction: FloatProperty(name="Friction", default=0.5, min=0.0, soft_max=2.0,
                            description="Sliding friction coefficient on this Collider surface")
    collide_mode: EnumProperty(name="Contact", items=[("SLIDE", "Slide", "Rubs with friction"),
                                                      ("SLIP", "Slip", "Frictionless, things can lift off"),
                                                      ("STICKY", "Sticky", "Material sticks where it touches")],
                               default="SLIDE",
                               description="Contact boundary behavior between MPM material and this Collider")
    heater: BoolProperty(name="Heater", description="Heats (or cools) the material it touches")
    heat_temperature: FloatProperty(name="Heat", default=1.0, min=0.0, max=1.0,
                                    description="Temperature of the heater surface (0.5 = melting point)")
    heat_rate: FloatProperty(name="Heat Rate", default=1.0, min=0.0, soft_max=5.0,
                             description="Speed of heat transfer: from this Heater to touching material, or from a "
                                         "material's Heat Attribute to its particles")
    field_mode: EnumProperty(name="Field", default="NONE", description="Use this object's Aether Fields bake",
                             items=[("NONE", "Off", "Ignore the field"),
                                    ("ACTIVATE", "Activate", "Simulates only where the field has reached: the rest "
                                                             "holds its shape until the field gets there")])
    field_threshold: FloatProperty(name="Field Threshold", default=0.5, min=0.0, max=1.0,
                                   description="Field value that counts as reached")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")


class AM_SceneSettings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="Quick-start MPM demo scene preset (Snow, Sand, Honey, Lava, Mud, Jelly, etc.)")
    quality: EnumProperty(name="Quality", items=[
        ("PREVIEW", "Preview", "64 cells on the long side (demos: half their grid). Fast look"),
        ("MEDIUM", "Medium", "128 cells (demos: as tuned)"),
        ("HIGH", "High", "192 cells (demos: 1.4× grid, ~3× particles, crisper surface)"),
        ("ULTRA", "Ultra", "256 cells (demos: 1.6× grid, finer particles: ~10× particles, sharpest surface)")],
        default="MEDIUM", update=_quality,
        description="Grid resolution and particle sampling density preset")
    resolution: IntProperty(name="Resolution", default=128, min=16, soft_max=384,
                            description="Grid cells along the longest Domain side")
    particle_density: IntProperty(name="Particles per Cell Side", default=2, min=1, max=3,
                                  description="2 = 8 particles per cell (standard); 1 is a fast draft, 3 is finer")
    frame_start: IntProperty(name="Start", default=1, description="First frame of the MPM simulation bake")
    frame_end: IntProperty(name="End", default=96, description="Last frame of the MPM simulation bake")
    gravity: FloatProperty(name="Gravity (g)", default=1.0, soft_min=-2.0, soft_max=3.0,
                           description="Gravity multiplier relative to scene gravity (1.0 = Earth gravity)")
    damping: FloatProperty(name="Air Damping", default=0.0, min=0.0, soft_max=5.0,
                           description="Slows everything down a little each second")
    floor_friction: FloatProperty(name="Floor Friction", default=0.5, min=0.0, soft_max=2.0,
                                  description="Friction of the Domain floor")
    speed_limit: FloatProperty(name="Speed Limit", default=0.0, min=0.0, soft_max=50.0, unit="VELOCITY",
                               description="Cap on material speed (0 = none). A little above the fastest real motion "
                                           "(free fall from the top of the shape) keeps splashes from running away")
    cfl: FloatProperty(name="CFL", default=0.5, min=0.05, max=1.0,
                       description="Cells a particle may move per substep; lower is more accurate and slower")
    air_temperature: FloatProperty(name="Air Temperature", default=0.3, min=0.0, max=1.0,
                                   description="0.5 is the melting point: warm air melts, cold air hardens lava")
    air_cooling: FloatProperty(name="Air Heat Transfer", default=1.0, min=0.0, soft_max=10.0,
                               description="How fast the surface takes on the air temperature")
    wind_drag: FloatProperty(name="Wind Drag", default=2.0, min=0.0, soft_max=20.0,
                             description="How strongly scene Wind fields push the surface")
    use_gpu: BoolProperty(name="Use GPU", default=True,
                          description="Simulate on the GPU (Metal); off runs on all CPU cores")
    surface_radius: FloatProperty(name="Surface Thickness", default=1.6, min=0.5, max=4.0, update=_display,
                                  description="Surface radius around each particle (× particle spacing / 2)")
    surface_smoothing: IntProperty(name="Smoothing", default=3, min=0, max=12, update=_display,
                                   description="Surface smoothing passes applied to reconstructed MPM liquid/paste meshes")

    cache_dir: StringProperty(name="Cache", subtype="DIR_PATH", description="Folder storing baked MPM cache files")
    last_stats: StringProperty(name="Last Bake", description="Summary statistics from the latest MPM bake")
    baking: BoolProperty(default=False, description="True while an MPM bake is running")
    progress: FloatProperty(default=0.0, description="Current MPM bake completion fraction (0..1)")


def _meshes(context):
    return [o for o in context.selected_objects if o.type == "MESH"]


class AM_OT_make(bpy.types.Operator):
    bl_idname = "aether_mpm.make"
    bl_label = "Set MPM Role"
    bl_description = "Assign an MPM role to the selected meshes"
    bl_options = {"REGISTER", "UNDO"}
    role: StringProperty(default="MATERIAL")

    def execute(self, context):
        obs = _meshes(context)
        if not obs:
            self.report({"WARNING"}, "Select mesh objects")
            return {"CANCELLED"}
        if self.role == "DOMAIN":
            for o in bake.role_objects(context.scene, "DOMAIN"):
                o.aether_mpm.role = "NONE"
            obs = obs[:1]
        for o in obs:
            p = o.aether_mpm
            fresh = p.role == "NONE"
            p.role = self.role
            if self.role in ("DOMAIN", "EMITTER"):
                o.display_type = "WIRE"
                o.hide_render = True
            elif self.role in ("COLLIDER", "NONE", "MATERIAL"):
                o.display_type = "TEXTURED"
                o.hide_render = False
            if fresh and self.role in ("MATERIAL", "EMITTER") and p.material != "CUSTOM":
                materials.apply(p, p.material)
        return {"FINISHED"}


class AM_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_mpm.simulate"
    bl_label = "Simulate"
    bl_description = "Bake the MPM simulation on the GPU (Esc to stop early and keep what is done)"

    _timer = None
    _bake = None
    _gen = None

    def execute(self, context):
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        if bpy.app.background or not context.window:
            try:
                st = bake.simulate(context)
            except RuntimeError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, st)
            return {"FINISHED"}
        return self.invoke(context, None)

    def invoke(self, context, event):
        s = context.scene.aether_mpm
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        bake.clear(context.scene)
        try:
            self._bake = bake.Bake(context)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self._gen = self._bake.run()
        s.baking = True
        s.progress = 0.0
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.001, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _end(self, context, cancelled):
        s = context.scene.aether_mpm
        context.window_manager.event_timer_remove(self._timer)
        try:
            st = self._bake.finish(cancelled)
        except Exception as e:
            st = f"Bake could not be finished: {e}"
        finally:
            s.baking = False
        context.workspace.status_text_set(None)
        self.report({"INFO"}, st)
        for a in context.screen.areas:
            a.tag_redraw()
        return {"FINISHED"}

    def cancel(self, context):
        bake.release(self._bake)

    def modal(self, context, event):
        s = context.scene.aether_mpm
        if event.type == "ESC" or not s.baking:
            return self._end(context, True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            f, total = next(self._gen)
        except StopIteration:
            return self._end(context, False)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, f"MPM bake failed: {e}")
            return self._end(context, True)
        b = self._bake
        s.progress = b.frames_done / total
        context.workspace.status_text_set(
            f"Aether MPM: frame {f} ({b.frames_done}/{total}) · {b.n:,} particles · "
            f"{b.steps / max(1, b.frames_done - 1):.0f} substeps/frame · Esc to stop")
        for a in context.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()
        return {"RUNNING_MODAL"}


class AM_OT_stop(bpy.types.Operator):
    bl_idname = "aether_mpm.stop"
    bl_label = "Stop Bake"
    bl_description = "Stop the running bake and keep the frames done so far"

    def execute(self, context):
        context.scene.aether_mpm.baking = False
        return {"FINISHED"}


class AM_OT_clear(bpy.types.Operator):
    bl_idname = "aether_mpm.clear"
    bl_label = "Clear Bake"
    bl_description = "Delete the MPM outputs and their cache files"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        bake.clear(context.scene)
        return {"FINISHED"}


def _path_points(context, obs):
    """World bounding-box corners of the objects over the scene range (animated objects sweep a path)."""
    scene = context.scene
    moving = [o for o in obs if anim.is_animated(o)]
    pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    if moving:
        keep = scene.frame_current
        f0, f1 = anim.scene_range(scene)
        for f in range(f0, f1 + 1, max(1, (f1 - f0) // 48)):
            scene.frame_set(f)
            pts += [o.matrix_world @ Vector(c) for o in moving for c in o.bound_box]
        scene.frame_set(keep)
    return pts


def _add_domain(context, obs, spreads):
    """A Domain box around the objects (and their animation path), floor at Z = 0 when they sit above it.
    Materials that flow get more room to spread."""
    pts = _path_points(context, obs)
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    ext = hi - lo
    size = max(ext)
    pad = max(ext.x, ext.y, 0.1 * size) * (1.2 if spreads else 0.6) + 0.1 * size
    lo.x, lo.y, hi.x, hi.y = lo.x - pad, lo.y - pad, hi.x + pad, hi.y + pad
    lo.z = min(lo.z, 0.0) if lo.z > -0.05 * size else lo.z - 0.05 * size
    hi.z += max(0.3 * ext.z, 0.1 * size)
    me = bpy.data.meshes.new("AM_Domain")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=hi - lo, verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    dom = bpy.data.objects.new("AM_Domain", me)
    dom.location = (lo + hi) / 2
    context.collection.objects.link(dom)
    dom.aether_mpm.role = "DOMAIN"
    dom.display_type = "WIRE"
    dom.hide_render = True
    return dom


MIN_CELLS = 36  # cells across the smallest material object a blue preset aims for


class AM_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_mpm.object_preset"
    bl_label = "Apply MPM Material"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Fills the selected meshes with this " \
            "material; adds only a Domain box if the scene has none"

    @classmethod
    def poll(cls, context):
        return bool(preset_apply.selected_meshes(context))

    @qol.tracked(QOL)
    def execute(self, context):
        scene = context.scene
        s = scene.aether_mpm
        label = presets.OBJECT_PRESETS[self.pid][0]
        obs = preset_apply.selected_meshes(context)
        for o in obs:
            p = o.aether_mpm
            if p.role != "EMITTER":
                p.role = "MATERIAL"
            p.material = self.pid
            materials.apply(p, self.pid)
            p.output = "AUTO"
            # Keep the object's own Blender material when it already has one.
            if any(m for m in o.data.materials):
                p.keep_look = True
        extra = ""
        if self.pid in presets.MELTS and not any(o.aether_mpm.heater for o in scene.objects if o.type == "MESH"):
            s.air_temperature, s.air_cooling = max(s.air_temperature, 0.85), max(s.air_cooling, 1.5)
            extra += "; melts in warm air (mark a collider as Heater for a hot plate)"
        elif self.pid == "LAVA":
            s.air_temperature = min(s.air_temperature, 0.1)
        moving = [o for o in obs if anim.is_animated(o)]
        if moving:
            s.frame_start, s.frame_end = anim.scene_range(scene)
            for o in moving:
                o.aether_mpm.inherit_motion = True
            extra += f"; {len(moving)} carry their animation"
        cols = [c for c in colliders.scene_colliders(context, obs) if c.aether_mpm.role == "NONE"]
        for c in cols:
            c.aether_mpm.role = "COLLIDER"
        if cols:
            extra += f"; {len(cols)} scene object(s) collide"
        dom = bake.domain_object(scene)
        if dom is None:
            dom = _add_domain(context, obs, self.pid in presets.SPREADS)
            extra += " (added a Domain box around it)"
        # enough cells across the objects to keep their shape
        lo, hi = bake.world_box(dom)
        need = max(int(MIN_CELLS * float((hi - lo).max()) / max(min(qol.size_of(o) for o in obs), 1e-6)), 16)
        if s.resolution < need:
            s.resolution = min(need, 320)
            extra += f"; resolution raised to {s.resolution}"
        self.report({"INFO"}, f"{len(obs)} object(s) are now {label}{extra}")
        return {"FINISHED"}


class AM_OT_preset(bpy.types.Operator):
    bl_idname = "aether_mpm.preset"
    bl_label = "Demo Scene"
    bl_description = "Build this preset's complete demo scene (objects, camera, lights) and simulate it"
    bl_options = {"REGISTER", "UNDO"}
    simulate: BoolProperty(default=True)
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.describe(props.pid or context.scene.aether_mpm.preset) + \
            ". Builds this demo's own objects, camera and lights, then simulates"

    def execute(self, context):
        s = context.scene.aether_mpm
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        if self.pid:
            s.preset = self.pid
        presets.build(context, s.preset)
        if self.simulate:
            bpy.ops.aether_mpm.simulate("INVOKE_DEFAULT")
        return {"FINISHED"}


def _draw_material(col, p, s):
    col.prop(p, "material")
    col.prop(p, "model")
    col.prop(p, "density")
    if p.model != "FLUID":
        col.prop(p, "youngs")
        col.prop(p, "poisson")
    if p.model == "SNOW":
        col.prop(p, "theta_c")
        col.prop(p, "theta_s")
        col.prop(p, "hardening")
    elif p.model == "SAND":
        col.prop(p, "friction_angle")
        col.prop(p, "cohesion")
    elif p.model == "FLUID":
        col.prop(p, "bulk")
        col.prop(p, "tension")
    elif p.model == "PLASTIC":
        col.prop(p, "yield_stress")
        col.prop(p, "plastic_visc")
        col.prop(p, "yield_hardening")
    col.prop(p, "viscosity")
    col.separator()
    col.prop(p, "use_melt")
    col.prop(p, "use_damage")
    if p.use_melt:
        sub = col.column(align=True)
        sub.prop(p, "melt_point")
        sub.prop(p, "melt_width")
        sub.prop(p, "liquid_viscosity")
        sub.prop(p, "conductivity")
        sub.prop(p, "heat_attribute", icon="LIGHT_SUN")
        if p.heat_attribute:
            sub.prop(p, "heat_rate")
    if p.use_damage:
        sub = col.column(align=True)
        sub.prop(p, "damage_strain")
        sub.prop(p, "damage_rate")
        sub.prop(p, "friction_angle", text="Rubble Friction")
    if p.use_melt or s.air_cooling > 0:
        col.prop(p, "temperature")


class AM_PT_main(bpy.types.Panel):
    bl_label = "Aether MPM"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("mpm")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("mpm", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("mpm"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_mpm
        if s.baking:
            preset_ui.baking(L, s.progress, "aether_mpm.stop")
            return
        preset_ui.sim_bar(L, "aether_mpm.simulate", "aether_mpm.clear", s,
                          frames=("frame_start", "frame_end"), stats=s.last_stats)
        preset_ui.object_presets(L, "aether_mpm.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()],
                                 preset_apply.selected_meshes(context))

        body = preset_ui.section(L, "aether_mpm_objects", "Objects", "OBJECT_DATA")
        ob = context.active_object
        p = ob.aether_mpm if ob is not None and ob.type == "MESH" and ob.aether_mpm.role != "NONE" else None
        if body is not None:
            grid = body.grid_flow(row_major=True, columns=2, align=True, even_columns=True)
            for role, label, icon in (("DOMAIN", "Domain", "CUBE"), ("MATERIAL", "Material", "PARTICLES"),
                                      ("EMITTER", "Emitter", "OUTLINER_OB_FORCE_FIELD"),
                                      ("COLLIDER", "Collider", "MOD_PHYSICS")):
                grid.operator("aether_mpm.make", text=label, icon=icon).role = role
            grid.operator("aether_mpm.make", text="Remove", icon="X").role = "NONE"
            if p is None:
                preset_ui.hint(body, "Select a mesh and give it a role")
            else:
                col = body.box().column()
                col.use_property_split = True
                col.use_property_decorate = False
                col.label(text=ob.name, icon="OBJECT_DATA")
                col.prop(p, "role")
                if p.role in ("MATERIAL", "EMITTER"):
                    col.prop(p, "velocity")
                    col.prop(p, "inherit_motion")
                    if p.role == "EMITTER":
                        sub = col.column(align=True)
                        sub.prop(p, "emit_start", text="Emit Start")
                        sub.prop(p, "emit_end", text="End")
                    col.prop(p, "output")
                    col.prop(p, "keep_look")
                    if (p.output if p.output != "AUTO" else materials.default_output(p)) == "MESH":
                        col.prop(p, "rigid_pieces")
                    if p.role == "MATERIAL" and fieldmask.has_field(ob):
                        fieldmask.draw_picker(col, p, ob)
                        col.prop(p, "field_mode")
                        if p.field_mode != "NONE":
                            col.prop(p, "field_threshold")
                elif p.role == "COLLIDER":
                    col.prop(p, "collide_mode")
                    col.prop(p, "friction")
                    col.prop(p, "heater")
                    sub = col.column(align=True)
                    sub.active = p.heater
                    sub.prop(p, "heat_temperature")
                    sub.prop(p, "heat_rate", text="Rate")

        if p is not None and p.role in ("MATERIAL", "EMITTER"):
            col = preset_ui.section_split(L, "aether_mpm_material", f"Material · {p.material.replace('_', ' ').title()}", "MATERIAL")
            if col is not None:
                _draw_material(col, p, s)

        col = preset_ui.section_split(L, "aether_mpm_solver", "Solver", "PHYSICS")
        if col is not None:
            info = bake.grid_info(context.scene)
            col.prop(s, "resolution")
            col.prop(s, "particle_density", text="Particles / Cell")
            col.prop(s, "use_gpu", text="Metal GPU")
            if info:
                _lo, _hi, dx, dims, _o = info
                preset_ui.hint(col, f"Grid {dims[0]}×{dims[1]}×{dims[2]} · cell {dx * 100:.2f} cm", "MESH_GRID")
            else:
                col.label(text="No Domain: select a box, press Domain", icon="ERROR")
        col = preset_ui.section_split(L, "aether_mpm_forces", "Forces & Limits", "FORCE_FORCE", closed=True)
        if col is not None:
            col.prop(s, "gravity")
            col.prop(s, "floor_friction")
            col.prop(s, "damping")
            col.prop(s, "speed_limit")
            col.prop(s, "wind_drag")
            col.prop(s, "cfl")
        col = preset_ui.section_split(L, "aether_mpm_air", "Air Temperature", "LIGHT_SUN", closed=True)
        if col is not None:
            col.prop(s, "air_temperature", text="Temperature")
            col.prop(s, "air_cooling", text="Cooling")
        col = preset_ui.section_split(L, "aether_mpm_surface", "Surface", "MOD_FLUIDSIM", closed=True)
        if col is not None:
            col.prop(s, "surface_radius", text="Radius")
            col.prop(s, "surface_smoothing", text="Smoothing")

        qol.draw(L, context, QOL)
        preset_ui.scene_presets(L, "aether_mpm.preset", [(k, v[0]) for k, v in presets.PRESETS.items()])


CLASSES = (AM_ObjectSettings, AM_SceneSettings, AM_OT_make, AM_OT_simulate, AM_OT_stop, AM_OT_clear,
           AM_OT_object_preset, AM_OT_preset, AM_PT_main) + qol.classes(QOL)


@persistent
def _on_load(*_):
    bake.release()
    for sc in bpy.data.scenes:
        sc.aether_mpm.baking = False


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.aether_mpm = PointerProperty(type=AM_ObjectSettings)
    bpy.types.Scene.aether_mpm = PointerProperty(type=AM_SceneSettings)
    for h, fn in ((bpy.app.handlers.frame_change_pre, bake.frame_handler), (bpy.app.handlers.load_post, _on_load)):
        if fn not in h:
            h.append(fn)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    for h, fn in ((bpy.app.handlers.frame_change_pre, bake.frame_handler), (bpy.app.handlers.load_post, _on_load)):
        if fn in h:
            h.remove(fn)
    del bpy.types.Scene.aether_mpm
    del bpy.types.Object.aether_mpm
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
