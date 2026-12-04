bl_info = {
    "name": "Aether Fluids",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Fast FLIP liquids (C kernel) with multi-layer whitewater: spray, foam and bubbles",
    "category": "Physics",
}

import bmesh
import bpy
from mathutils import Vector

from . import ui_icon
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       PointerProperty, StringProperty)

from . import anim, bake, colliders, fieldmask, materials, preset_apply, preset_ui, presets, qol


def _domain_issues(context, obs):
    doms = [o for o in context.scene.objects if o.type == "MESH" and o.aether_fluid.role == "DOMAIN"]
    if not doms:
        return [("ERROR", "There is no Domain box: Simulate needs one (any blue preset adds it)")]
    lo, hi = qol.world_box(doms[0])
    out = []
    for o in obs:
        a, b = qol.world_box(o)
        if any(a[i] < lo[i] - 1e-4 or b[i] > hi[i] + 1e-4 for i in range(3)):
            out.append(("WARNING", f"{o.name} pokes out of {doms[0].name}: the part outside is cut off"))
    return out


QOL = qol.Config(
    "fluids", "Fluids", "aether_fluids", "aether_fluids", "aether_fluids.object_preset",
    targets=lambda c: preset_apply.selected_meshes(c), obj_attrs=("aether_fluid",),
    clear=lambda c: bake.clear(c.scene),
    outputs=lambda sc: [bpy.data.objects.get(n) for n in (bake.LIQUID, bake.VOLUME, bake.WHITE)],
    frames=lambda sc: (sc.aether_fluids.frame_start, sc.aether_fluids.frame_end),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0], volume=presets.OBJECT_PRESETS, extra=_domain_issues)

ROLES = [("NONE", "None", ""), ("DOMAIN", "Domain", "Simulation box"), ("FLUID", "Liquid", "Initial liquid volume"),
         ("EMITTER", "Emitter", "Continuously adds liquid"),
         ("MELT", "Meltable", "Frozen solid that melts into the liquid when heated (needs Melting on)"),
         ("COLLIDER", "Collider", "Solid obstacle (can move, can be a heater)")]


def _quality(self, context):
    presets.apply_quality(context.scene)


def _surface(self, context):
    bake.apply_surface_settings(context.scene)


def _liquid(self, context):
    spec = materials.LIQUIDS.get(self.liquid)
    if spec is None:
        return
    self.viscosity = spec["visc"]
    self.solid_viscosity = spec["solid"]
    self.flip_ratio = spec["flip"]
    self.use_whitewater = spec["ww"]


class AFL_ObjectSettings(bpy.types.PropertyGroup):
    role: EnumProperty(name="Role", items=ROLES,
                       description="Role of this object in the FLIP fluid simulation (Domain, Fluid, Emitter, Collider, Outflow, or Meltable)")
    velocity: FloatVectorProperty(name="Velocity (m/s)", subtype="VELOCITY", size=3,
                                  description="Initial or emitted liquid velocity vector in meters per second")
    inherit_motion: BoolProperty(name="Inherit Motion", default=True,
                                 description="Liquid leaves an animated object with the object's own speed (a moving "
                                             "emitter flings it, an animated liquid keeps flying at the start frame)")
    emit_start: IntProperty(name="Emit Start", default=1, description="First frame this Emitter pours liquid")
    emit_end: IntProperty(name="Emit End", default=250, description="Last frame this Emitter pours liquid")
    use_field: BoolProperty(name="Emit from Field", default=False,
                            description="Use this object's Aether Field: an emitter only adds liquid where the field "
                                        "is above 0 (more where it is higher), a liquid or meltable starts only where "
                                        "it is above 0.5")
    field_layer: StringProperty(name="Field Layer",
                                description="Which of the object's Aether Field layers to follow (empty = the "
                                            "active layer)")
    temperature: FloatProperty(name="Temperature", default=1.0, min=0.0, max=1.0,
                               description="0 frozen, 0.5 melting point, 1 hot liquid")
    heater: BoolProperty(name="Heater", description="This collider heats (or cools) the liquid it touches")
    heat_temperature: FloatProperty(name="Heat", default=1.0, min=0.0, max=1.0,
                                    description="Temperature of the heater surface (0.5 = melting point)")
    use_waves: BoolProperty(name="Ocean Waves", default=False,
                            description="Start this liquid as a moving wave field: the surface is cut to the wave "
                                        "shape and the water gets the orbital motion of real swell")
    wave_height: FloatProperty(name="Wave Height", default=0.6, min=0.0, soft_max=5.0, unit="LENGTH",
                               description="Crest to trough height of the main wave")
    wave_length: FloatProperty(name="Wavelength", default=6.0, min=0.2, soft_max=60.0, unit="LENGTH",
                               description="Crest to crest distance of the main wave")
    wave_angle: FloatProperty(name="Direction", default=0.0, subtype="ANGLE",
                              description="Direction the waves travel (0 = +X)")
    wave_spread: FloatProperty(name="Spread", default=0.35, min=0.0, max=1.57, subtype="ANGLE",
                               description="Angular spread of the secondary waves; 0 gives perfectly long crests")
    wave_count: IntProperty(name="Components", default=4, min=1, max=16,
                            description="Number of summed waves; more gives a choppier, more natural sea")
    wave_chop: FloatProperty(name="Chop", default=0.35, min=0.0, max=1.0,
                             description="Height of the short secondary waves relative to the main wave")
    wave_seed: IntProperty(name="Seed", default=1, min=0, description="Random seed for ocean wave component phases")
    wave_maker: BoolProperty(name="Wave Maker", default=True,
                             description="Keep generating swell from the upwind edge of the domain "
                                         "(a relaxation zone one wavelength wide)")
    wave_absorb: BoolProperty(name="Absorb Far Edge", default=False,
                              description="Calm the water over one wavelength at the downwind edge so waves leave "
                                          "the domain like open sea instead of bouncing off the wall")


class AFL_SceneSettings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=presets.enum_items(),
                         description="Quick-start FLIP liquid demo scene preset")
    liquid: EnumProperty(name="Liquid", items=materials.enum_items(), update=_liquid,
                         description="Sets viscosity, splashiness and the shader")
    viscosity: FloatProperty(name="Viscosity (m²/s)", default=0.0, min=0.0, soft_max=1.0, precision=5, step=0.01,
                             description="Kinematic viscosity. Water 0.000001, oil 0.0004, honey 0.006, "
                                         "chocolate 0.01, slime 0.03, lava 0.3")
    use_melting: BoolProperty(name="Melting & Heat", default=False,
                              description="Track temperature: Meltable objects melt from warm air and heaters; "
                                          "hot liquid in cold air solidifies")
    solid_viscosity: FloatProperty(name="Mushy Viscosity", default=1.0, min=0.0, soft_max=20.0, precision=3,
                                   description="Viscosity while half melted; fully frozen parts do not move")
    air_temperature: FloatProperty(name="Air Temperature", default=0.8, min=0.0, max=1.0,
                                   description="0.5 is the melting point: above melts, below freezes")
    air_coupling: FloatProperty(name="Air Heat Transfer", default=1.0, min=0.0, max=1.0,
                                description="How quickly exposed liquid surfaces warm up or cool down toward Air Temperature")
    heat_spread: FloatProperty(name="Heat Spread (cm²/s)", default=2.0, min=0.0, soft_max=50.0,
                               description="Thermal diffusivity: how fast heat soaks in (higher melts faster)")
    melt_softness: FloatProperty(name="Melt Range", default=0.1, min=0.01, max=0.4,
                                 description="Temperature band over which it goes from solid to runny")
    quality: EnumProperty(name="Quality", items=[
        ("PREVIEW", "Preview", "64 cells on the long side (demos: about half their grid). Fast look"),
        ("MEDIUM", "Medium", "110 cells (demos: as tuned)"),
        ("HIGH", "High", "160 cells (demos: 1.4× grid, tighter surface)"),
        ("ULTRA", "Ultra", "240 cells (demos: 1.75× grid, 3 mesh voxels per cell, sharpest splashes)")],
        default="MEDIUM", update=_quality,
        description="Grid resolution and meshing quality preset")
    resolution: IntProperty(name="Resolution", default=110, min=16, soft_max=400,
                            description="Grid cells along the longest domain side")
    flip_ratio: FloatProperty(name="FLIP Ratio", default=0.95, min=0.0, max=1.0,
                              description="1 = lively splashy FLIP, 0 = smooth damped PIC")
    cfl: FloatProperty(name="CFL", default=2.5, min=0.5, soft_max=8,
                       description="Max cells a particle travels per substep")
    min_substeps: IntProperty(name="Min Substeps", default=1, min=1, soft_max=10,
                              description="Minimum physics substeps taken per frame")
    max_substeps: IntProperty(name="Max Substeps", default=8, min=1, soft_max=40,
                              description="Maximum adaptive CFL substeps per frame for fast splashes")
    pressure_iterations: IntProperty(name="Pressure Iterations", default=200, min=10, soft_max=1000,
                                     description="PCG pressure solver iterations enforcing incompressible liquid volume")
    gravity: FloatProperty(name="Gravity (g)", default=1.0, soft_min=-2, soft_max=3,
                           description="Gravity multiplier relative to scene gravity (1.0 = Earth gravity)")
    open_nx: BoolProperty(name="-X", description="Open side: liquid flows out")
    open_px: BoolProperty(name="+X", description="Open side: liquid flows out")
    open_ny: BoolProperty(name="-Y", description="Open side: liquid flows out")
    open_py: BoolProperty(name="+Y", description="Open side: liquid flows out")
    open_nz: BoolProperty(name="-Z", description="Open side: liquid flows out")
    open_pz: BoolProperty(name="+Z", default=True, description="Open side: liquid flows out")
    frame_start: IntProperty(name="Start", default=1, description="First frame of the fluid simulation bake")
    frame_end: IntProperty(name="End", default=120, description="Last frame of the fluid simulation bake")

    surface_detail: IntProperty(name="Surface Detail", default=2, min=1, max=4,
                                description="Mesh voxels per sim cell")
    particle_radius: FloatProperty(name="Particle Radius", default=0.8, min=0.4, max=2.0,
                                   description="Surface thickness around particles (× particle spacing)")
    surface_smoothing: IntProperty(name="Smoothing", default=2, min=0, max=12, update=_surface,
                                   description="Post-meshing surface smoothing passes reducing blobby bumpiness")

    use_whitewater: BoolProperty(name="Whitewater", default=True,
                                 description="Simulate secondary foam, spray, and underwater bubble particles")
    ww_emission: FloatProperty(name="Emission", default=60.0, min=0.0, soft_max=500,
                               description="Max particles per surface cell per second")
    ww_energy_min: FloatProperty(name="Min Energy", default=1.0, min=0.0, soft_max=20,
                                 description="Kinetic energy (J/kg) where emission starts")
    ww_energy_max: FloatProperty(name="Max Energy", default=8.0, min=0.01, soft_max=50,
                                 description="Kinetic energy (J/kg) at which whitewater reaches maximum emission rate")
    ww_trapped_air: FloatProperty(name="Trapped Air", default=1.0, min=0.0, soft_max=4,
                                  description="Emission from turbulent, swirling liquid")
    ww_crest: FloatProperty(name="Wave Crest", default=1.0, min=0.0, soft_max=4,
                            description="Emission from sharp, outward-moving crests")
    ww_lifetime: FloatProperty(name="Lifetime (s)", default=2.5, min=0.05, soft_max=10,
                               description="Average lifespan of whitewater particles in seconds")
    ww_foam_decay: FloatProperty(name="Foam Decay", default=1.0, min=0.0, soft_max=5,
                                 description="How quickly foam on the surface dissolves")
    ww_buoyancy: FloatProperty(name="Bubble Buoyancy", default=3.0, min=0.0, soft_max=10,
                               description="Upward rise force pulling underwater bubbles toward the liquid surface")
    ww_bubble_drag: FloatProperty(name="Bubble Drag", default=4.0, min=0.0, soft_max=20,
                                  description="Drag coupling bubbles closely to the surrounding liquid velocity")
    ww_spray_drag: FloatProperty(name="Spray Drag", default=0.2, min=0.0, soft_max=5,
                                 description="Air drag slowing airborne spray droplets")
    ww_max: IntProperty(name="Max Particles", default=2_000_000, min=1000, soft_max=20_000_000,
                        description="Safety cap on total simultaneous whitewater particles")
    ww_size_spray: FloatProperty(name="Spray", default=0.004, min=0.0001, soft_max=0.05, subtype="DISTANCE",
                                 update=_surface, description="Rendered droplet radius for airborne Spray particles")
    ww_size_foam: FloatProperty(name="Foam", default=0.006, min=0.0001, soft_max=0.05, subtype="DISTANCE",
                                update=_surface, description="Rendered bubble radius for surface Foam particles")
    ww_size_bubble: FloatProperty(name="Bubble", default=0.003, min=0.0001, soft_max=0.05, subtype="DISTANCE",
                                  update=_surface, description="Rendered radius for submerged underwater Bubble particles")
    ww_show_spray: BoolProperty(name="Spray", default=True, update=_surface, description="Show or hide Spray particles")
    ww_show_foam: BoolProperty(name="Foam", default=True, update=_surface, description="Show or hide surface Foam particles")
    ww_show_bubble: BoolProperty(name="Bubbles", default=True, update=_surface, description="Show or hide submerged Bubble particles")

    cache_dir: StringProperty(name="Cache", subtype="DIR_PATH", description="Folder storing baked FLIP fluid mesh and whitewater caches")
    last_stats: StringProperty(name="Last Bake", description="Summary statistics from the latest fluid bake")
    baking: BoolProperty(default=False, description="True while a fluid bake is in progress")
    progress: FloatProperty(default=0.0, description="Current fluid bake completion fraction (0..1)")


def _meshes(context):
    return [o for o in context.selected_objects if o.type == "MESH"]


class AFL_OT_make(bpy.types.Operator):
    bl_idname = "aether_fluids.make"
    bl_label = "Set Fluid Role"
    bl_description = "Assign a fluid role to the selected meshes"
    bl_options = {"REGISTER", "UNDO"}
    role: StringProperty(default="FLUID")

    def execute(self, context):
        obs = _meshes(context)
        if not obs:
            self.report({"WARNING"}, "Select mesh objects")
            return {"CANCELLED"}
        if self.role == "DOMAIN":
            for o in bake.role_objects(context.scene, "DOMAIN"):
                o.aether_fluid.role = "NONE"
            obs = obs[:1]
        if self.role == "MELT":
            context.scene.aether_fluids.use_melting = True
        for o in obs:
            o.aether_fluid.role = self.role
            if self.role == "MELT":
                o.aether_fluid.temperature = 0.0
            if self.role in ("DOMAIN", "FLUID", "EMITTER", "MELT"):
                o.display_type = "WIRE"
                o.hide_render = True
            elif self.role in ("COLLIDER", "NONE"):
                o.display_type = "TEXTURED"
                o.hide_render = False
        return {"FINISHED"}


class AFL_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_fluids.simulate"
    bl_label = "Simulate"
    bl_description = "Bake the liquid (Esc to stop early and keep what is done)"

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
        s = context.scene.aether_fluids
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
        s = context.scene.aether_fluids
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
        s = context.scene.aether_fluids
        if event.type == "ESC" or not s.baking:
            return self._end(context, True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            f, total = next(self._gen)
        except StopIteration:
            return self._end(context, False)
        except Exception as e:
            self.report({"ERROR"}, f"Fluid bake failed: {e}")
            return self._end(context, True)
        b = self._bake
        s.progress = b.frames_done / total
        context.workspace.status_text_set(
            f"Aether Fluids: frame {f} ({b.frames_done}/{total}) · {b.sim.n:,} particles · "
            f"{b.sim.wn:,} whitewater · Esc to stop")
        for a in context.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()
        return {"RUNNING_MODAL"}


class AFL_OT_stop(bpy.types.Operator):
    bl_idname = "aether_fluids.stop"
    bl_label = "Stop Bake"
    bl_description = "Stop the running bake and keep the frames done so far"

    def execute(self, context):
        context.scene.aether_fluids.baking = False
        return {"FINISHED"}


class AFL_OT_clear(bpy.types.Operator):
    bl_idname = "aether_fluids.clear"
    bl_label = "Clear Bake"
    bl_description = "Delete the liquid outputs and their cache files"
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


def _add_domain(context, obs):
    """A Domain box around the objects (and their animation path), floor at Z = 0 when they sit above it."""
    pts = _path_points(context, obs)
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    ext = hi - lo
    pad = max(ext.x, ext.y, 0.25) + 0.2
    lo.x, lo.y, hi.x, hi.y = lo.x - pad, lo.y - pad, hi.x + pad, hi.y + pad
    lo.z = min(lo.z - 0.05, 0.0) if lo.z > -0.05 else lo.z - 0.1
    hi.z += max(0.3 * ext.z, 0.15)
    me = bpy.data.meshes.new("AFL_Domain")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=hi - lo, verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    dom = bpy.data.objects.new("AFL_Domain", me)
    dom.location = (lo + hi) / 2
    context.collection.objects.link(dom)
    dom.aether_fluid.role = "DOMAIN"
    dom.display_type = "WIRE"
    dom.hide_render = True
    return dom


WARM_AIR = (0.8, 0.3)  # air temperature (melting point 0.5) and coupling a meltable object gets with no heater
MELT_SPREAD = 43.0     # heat spread (cm²/s) per m² of object size: melts through in about 5 s in warm air


class AFL_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_fluids.object_preset"
    bl_label = "Apply Liquid"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Sets up the selected meshes and the scene's " \
            "liquid; adds only a Domain box if the scene has none"

    @classmethod
    def poll(cls, context):
        return bool(preset_apply.selected_meshes(context))

    @qol.tracked(QOL)
    def execute(self, context):
        s = context.scene.aether_fluids
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        label, _d, demo, role = presets.OBJECT_PRESETS[self.pid]
        obs = preset_apply.selected_meshes(context)
        skip = {"role", "velocity", "emit_start", "emit_end"}

        def read(tmp):
            liquids = [o for o in tmp.objects if o.type == "MESH" and o.aether_fluid.role in ("FLUID", "EMITTER", "MELT")]
            hero = next((o for o in liquids if o.aether_fluid.role == role), liquids[0] if liquids else None)
            return (preset_apply.snapshot(hero.aether_fluid, skip) if hero else None,
                    preset_apply.snapshot(tmp.aether_fluids, preset_apply.SCENE_SKIP))

        obj, scn = preset_apply.preview(context, lambda c: presets.build(c, demo), "AFL_", read)
        for o in obs:
            p = o.aether_fluid
            keep_emitter = p.role == "EMITTER" and role == "FLUID"
            if obj:
                preset_apply.restore(p, obj)
            p.role = "EMITTER" if keep_emitter else role
            o.display_type = "WIRE"
            o.hide_render = True
        preset_apply.restore(s, scn)
        warm = ""
        if role == "MELT" and not any(o.aether_fluid.heater for o in context.scene.objects if o.type == "MESH"):
            # the demo melts on a hot plate / floor; with no heater in the scene the air has to do it
            s.air_temperature = max(s.air_temperature, WARM_AIR[0])
            s.air_coupling = max(s.air_coupling, WARM_AIR[1])
            warm = "; melts in warm air (mark a collider as Heater for a hot plate)"
        if role == "MELT":
            # heat soaks in over size² / spread: big objects need more spread to melt within a shot (~5 s)
            size = max(max(o.dimensions) for o in obs)
            s.heat_spread = max(s.heat_spread, MELT_SPREAD * size * size)
        moving = [o for o in obs if anim.is_animated(o)]
        if moving:
            s.frame_start, s.frame_end = anim.scene_range(context.scene)
            for o in moving:
                p = o.aether_fluid
                p.inherit_motion = True
                if p.role == "EMITTER":
                    p.emit_start, p.emit_end = s.frame_start, s.frame_end
        cols = [c for c in colliders.scene_colliders(context, obs) if c.aether_fluid.role == "NONE"]
        for c in cols:
            c.aether_fluid.role = "COLLIDER"
        bake.apply_surface_settings(context.scene)
        extra = f"; {len(moving)} carry their animation" if moving else ""
        extra += f"; {len(cols)} scene object(s) collide" if cols else ""
        extra += warm
        if not any(o.aether_fluid.role == "DOMAIN" for o in context.scene.objects if o.type == "MESH"):
            _add_domain(context, obs)
            extra += " (added a Domain box around it)"
        self.report({"INFO"}, f"{len(obs)} object(s) are now {label}{extra}")
        return {"FINISHED"}


class AFL_OT_preset(bpy.types.Operator):
    bl_idname = "aether_fluids.preset"
    bl_label = "Demo Scene"
    bl_description = "Build this preset's complete demo scene (objects, camera, lights) and simulate it"
    bl_options = {"REGISTER", "UNDO"}
    simulate: BoolProperty(default=True)
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.describe(props.pid or context.scene.aether_fluids.preset) + \
            ". Builds this demo's own objects, camera and lights, then simulates"

    def execute(self, context):
        s = context.scene.aether_fluids
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        if self.pid:
            s.preset = self.pid
        presets.build(context, s.preset)
        if self.simulate:
            bpy.ops.aether_fluids.simulate("INVOKE_DEFAULT")
        return {"FINISHED"}


class AFL_PT_fluids(bpy.types.Panel):
    bl_label = "Aether Fluids"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("fluids")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("fluids", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("fluids"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_fluids
        if s.baking:
            preset_ui.baking(L, s.progress, "aether_fluids.stop")
            return
        preset_ui.sim_bar(L, "aether_fluids.simulate", "aether_fluids.clear", s,
                          frames=("frame_start", "frame_end"), stats=s.last_stats)
        preset_ui.object_presets(L, "aether_fluids.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()],
                                 preset_apply.selected_meshes(context))

        body = preset_ui.section(L, "aether_fluids_objects", "Objects", "OBJECT_DATA")
        if body is not None:
            grid = body.grid_flow(row_major=True, columns=2, align=True, even_columns=True)
            for role, label, icon in (("DOMAIN", "Domain", "CUBE"), ("FLUID", "Liquid", "MOD_FLUIDSIM"),
                                      ("EMITTER", "Emitter", "OUTLINER_OB_FORCE_FIELD"),
                                      ("MELT", "Meltable", "FREEZE"),
                                      ("COLLIDER", "Collider", "MOD_PHYSICS")):
                grid.operator("aether_fluids.make", text=label, icon=icon).role = role
            grid.operator("aether_fluids.make", text="Remove", icon="X").role = "NONE"
            ob = context.active_object
            if ob is None or ob.type != "MESH" or ob.aether_fluid.role == "NONE":
                preset_ui.hint(body, "Select a mesh and give it a role")
            else:
                p = ob.aether_fluid
                col = body.box().column()
                col.use_property_split = True
                col.use_property_decorate = False
                col.label(text=ob.name, icon="OBJECT_DATA")
                col.prop(p, "role")
                if p.role in ("FLUID", "EMITTER", "MELT"):
                    col.prop(p, "velocity")
                    if p.role != "MELT":
                        col.prop(p, "inherit_motion")
                    if s.use_melting:
                        col.prop(p, "temperature")
                if p.role == "EMITTER":
                    sub = col.column(align=True)
                    sub.prop(p, "emit_start", text="Emit Start")
                    sub.prop(p, "emit_end", text="End")
                if p.role in ("FLUID", "EMITTER", "MELT") and fieldmask.has_field(ob):
                    fieldmask.draw_picker(col, p, ob)
                    col.prop(p, "use_field")
                if p.role == "COLLIDER" and s.use_melting:
                    col.prop(p, "heater")
                    sub = col.column()
                    sub.active = p.heater
                    sub.prop(p, "heat_temperature")
                if p.role == "FLUID":
                    col.prop(p, "use_waves")
                    if p.use_waves:
                        sub = col.column(align=True)
                        sub.prop(p, "wave_height")
                        sub.prop(p, "wave_length")
                        sub.prop(p, "wave_angle")
                        sub.prop(p, "wave_spread")
                        sub.prop(p, "wave_count")
                        sub.prop(p, "wave_chop")
                        sub.prop(p, "wave_seed")
                        col.prop(p, "wave_maker")
                        col.prop(p, "wave_absorb")

        col = preset_ui.section_split(L, "aether_fluids_liquid", "Liquid", "MATFLUID")
        if col is not None:
            col.prop(s, "liquid")
            col.prop(s, "viscosity")
            col.prop(s, "use_melting")
            if s.use_melting:
                sub = col.column(align=True)
                sub.prop(s, "air_temperature")
                sub.prop(s, "air_coupling")
                sub.prop(s, "heat_spread")
                sub.prop(s, "melt_softness")
                sub.prop(s, "solid_viscosity")

        col = preset_ui.section_split(L, "aether_fluids_solver", "Solver", "PHYSICS")
        if col is not None:
            info = bake.grid_info(context.scene)
            col.prop(s, "resolution")
            col.prop(s, "flip_ratio")
            if info:
                lo, hi, dx, dims = info
                preset_ui.hint(col, f"Grid {dims[0]}×{dims[1]}×{dims[2]} · cell {dx * 100:.1f} cm", "MESH_GRID")
            else:
                col.label(text="No domain: select a box, press Domain", icon="ERROR")
        col = preset_ui.section_split(L, "aether_fluids_advanced", "Steps & Boundaries", "PREFERENCES", closed=True)
        if col is not None:
            col.prop(s, "gravity")
            col.prop(s, "cfl")
            sub = col.column(align=True)
            sub.prop(s, "min_substeps", text="Substeps Min")
            sub.prop(s, "max_substeps", text="Max")
            row = col.row(heading="Open Sides", align=True)
            for k in ("open_nx", "open_px", "open_ny", "open_py", "open_nz", "open_pz"):
                row.prop(s, k, toggle=True)
        col = preset_ui.section_split(L, "aether_fluids_surface", "Surface", "MOD_FLUIDSIM", closed=True)
        if col is not None:
            col.prop(s, "surface_detail")
            col.prop(s, "particle_radius")
            col.prop(s, "surface_smoothing")

        header, body = L.panel("aether_fluids_whitewater", default_closed=True)
        header.prop(s, "use_whitewater", text="")
        header.label(text="Whitewater", icon="FORCE_TURBULENCE")
        if body is not None:
            col = body.column()
            col.use_property_split = True
            col.use_property_decorate = False
            col.active = s.use_whitewater
            col.prop(s, "ww_emission")
            sub = col.column(align=True)
            sub.prop(s, "ww_energy_min", text="Energy Min")
            sub.prop(s, "ww_energy_max", text="Max")
            sub = col.column(align=True)
            sub.prop(s, "ww_trapped_air")
            sub.prop(s, "ww_crest")
            col.prop(s, "ww_lifetime")
            col.prop(s, "ww_foam_decay")
            col.prop(s, "ww_buoyancy")
            sub = col.column(align=True)
            sub.prop(s, "ww_bubble_drag")
            sub.prop(s, "ww_spray_drag")
            col.prop(s, "ww_max")
            sub = col.column(align=True)
            sub.prop(s, "ww_size_spray", text="Size Spray")
            sub.prop(s, "ww_size_foam", text="Foam")
            sub.prop(s, "ww_size_bubble", text="Bubble")
            row = col.row(heading="Show", align=True)
            row.prop(s, "ww_show_spray", toggle=True)
            row.prop(s, "ww_show_foam", toggle=True)
            row.prop(s, "ww_show_bubble", toggle=True)

        qol.draw(L, context, QOL)
        preset_ui.scene_presets(L, "aether_fluids.preset", [(k, v[0]) for k, v in presets.PRESETS.items()])


CLASSES = (AFL_ObjectSettings, AFL_SceneSettings, AFL_OT_make, AFL_OT_simulate, AFL_OT_stop, AFL_OT_clear,
           AFL_OT_object_preset, AFL_OT_preset, AFL_PT_fluids) + qol.classes(QOL)


@persistent
def _on_load(*_):
    bake.release()
    for sc in bpy.data.scenes:
        sc.aether_fluids.baking = False


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.aether_fluid = PointerProperty(type=AFL_ObjectSettings)
    bpy.types.Scene.aether_fluids = PointerProperty(type=AFL_SceneSettings)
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
    del bpy.types.Scene.aether_fluids
    del bpy.types.Object.aether_fluid
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
