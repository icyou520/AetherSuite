bl_info = {
    "name": "Aether Particles",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Particle system: sources, force stack, curl noise, vortex, flocking, collisions, "
                   "replicate on death/impact, streaks, cards and instances (C kernel)",
    "category": "Physics",
}

import bpy

from . import ui_icon
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, PointerProperty, StringProperty

from . import anim, bake, colliders, fieldmask, preset_apply, preset_ui, presets, props, qol

QOL = qol.Config(
    "particles", "Particles", "aether_particles", "aether_particles", "aether_particles.object_preset",
    targets=lambda c: _targets(c), clear=lambda c: bake.clear(c.scene),
    outputs=lambda sc: [bpy.data.objects.get(bake.OUT)],
    frames=lambda sc: (sc.aether_particles.frame_start, sc.aether_particles.frame_end),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0])

LISTS = {"SOURCES": ("sources", "source_index"), "FORCES": ("forces", "force_index"),
         "COLLIDERS": ("colliders", "collider_index")}


class AP_UL_items(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        ic = "DOT"
        if hasattr(item, "type"):
            ic = next(i[3] for i in props.FORCE_ITEMS if i[0] == item.type)
        elif hasattr(item, "emit_from"):
            ic = "PARTICLES"
        else:
            ic = "MOD_PHYSICS"
        row.prop(item, "name", text="", emboss=False, icon=ic)
        if getattr(item, "object", None) is not None:
            row.label(text=item.object.name, icon="OBJECT_DATA")


class AP_OT_list(bpy.types.Operator):
    bl_idname = "aether_particles.list"
    bl_label = "Edit List"
    bl_options = {"REGISTER", "UNDO"}
    target: StringProperty()
    action: StringProperty()
    ftype: StringProperty(default="GRAVITY")

    @classmethod
    def description(cls, context, p):
        return {"ADD": "Add (uses the active object for sources and colliders)", "REMOVE": "Remove",
                "UP": "Move up (forces run top to bottom)", "DOWN": "Move down"}.get(p.action, "")

    def execute(self, context):
        s = context.scene.aether_particles
        coll_name, idx_name = LISTS[self.target]
        coll = getattr(s, coll_name)
        idx = getattr(s, idx_name)
        if self.action == "ADD":
            it = coll.add()
            ob = context.active_object
            if self.target == "SOURCES":
                it.object = ob
                it.name = ob.name if ob else "Source"
                if ob is not None and ob.type != "MESH":
                    it.emit_from = "POINT"
            elif self.target == "COLLIDERS":
                if ob is not None and ob.type == "MESH":
                    it.object = ob
                    it.name = ob.name
            else:
                it.type = self.ftype
                it.name = next(i[1] for i in props.FORCE_ITEMS if i[0] == self.ftype)
                if self.ftype == "DRAG":
                    it.strength = 0.5
                elif self.ftype in ("CURL", "WIND", "VORTEX", "ATTRACT", "TURBULENCE"):
                    it.strength = {"CURL": 1.0, "WIND": 2.0, "VORTEX": 3.0, "ATTRACT": 2.0, "TURBULENCE": 2.0}[self.ftype]
                if self.ftype == "WIND":
                    it.vector = (1.0, 0.0, 0.0)
                if self.ftype in ("VORTEX", "ATTRACT", "WIND") and ob is not None and ob.type == "EMPTY":
                    it.object = ob
            setattr(s, idx_name, len(coll) - 1)
        elif self.action == "REMOVE" and 0 <= idx < len(coll):
            coll.remove(idx)
            setattr(s, idx_name, max(0, idx - 1))
        elif self.action == "UP" and idx > 0:
            coll.move(idx, idx - 1)
            setattr(s, idx_name, idx - 1)
        elif self.action == "DOWN" and idx < len(coll) - 1:
            coll.move(idx, idx + 1)
            setattr(s, idx_name, idx + 1)
        return {"FINISHED"}


class AP_MT_add_force(bpy.types.Menu):
    bl_label = "Add Force"
    bl_idname = "AP_MT_add_force"

    def draw(self, context):
        for key, label, desc, icon, _n in props.FORCE_ITEMS:
            op = self.layout.operator("aether_particles.list", text=label, icon=icon)
            op.target, op.action, op.ftype = "FORCES", "ADD", key


class AP_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_particles.simulate"
    bl_label = "Simulate"
    bl_description = "Bake the particles (Esc to stop early and keep what is done)"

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
        s = context.scene.aether_particles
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
        s.baking, s.progress = True, 0.0
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.001, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _end(self, context, cancelled):
        s = context.scene.aether_particles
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
        s = context.scene.aether_particles
        if event.type == "ESC" or not s.baking:
            return self._end(context, True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            f, total = next(self._gen)
        except StopIteration:
            return self._end(context, False)
        except Exception as e:
            self.report({"ERROR"}, f"Particle bake failed: {e}")
            return self._end(context, True)
        b = self._bake
        s.progress = getattr(b, "steps_done", 0) / max(1, total)
        context.workspace.status_text_set(f"Aether Particles: frame {f} · {b.ps.n:,} particles · Esc to stop")
        for a in context.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()
        return {"RUNNING_MODAL"}


class AP_OT_stop(bpy.types.Operator):
    bl_idname = "aether_particles.stop"
    bl_label = "Stop Bake"

    def execute(self, context):
        context.scene.aether_particles.baking = False
        return {"FINISHED"}


class AP_OT_clear(bpy.types.Operator):
    bl_idname = "aether_particles.clear"
    bl_label = "Clear Bake"
    bl_description = "Delete the particle output and its cache files"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        bake.clear(context.scene)
        return {"FINISHED"}


def _targets(context):
    return preset_apply.selected_meshes(context, ("MESH", "CURVE", "EMPTY"))


class AP_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_particles.object_preset"
    bl_label = "Apply Effect"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Makes the selected objects emit this " \
            "effect (emission, forces and look); adds nothing to the scene"

    @classmethod
    def poll(cls, context):
        return bool(_targets(context))

    @qol.tracked(QOL)
    def execute(self, context):
        s = context.scene.aether_particles
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        label, _d, demo = presets.OBJECT_PRESETS[self.pid]
        obs = _targets(context)

        def read(tmp):
            ps = tmp.aether_particles
            hero = ps.sources[0].object if len(ps.sources) else None
            srcs = [preset_apply.snapshot(e, {"enabled"}) for e in ps.sources if e.object == hero]
            forces = [(f.type, preset_apply.snapshot(f, {"enabled"})) for f in ps.forces if f.object is None]
            return srcs, forces, preset_apply.snapshot(ps, preset_apply.SCENE_SKIP | {"seed"})

        srcs, forces, scn = preset_apply.preview(context, lambda c: presets.build(c, demo), "AP_", read)
        if not srcs:
            self.report({"WARNING"}, f"{label} has no emitter to copy")
            return {"CANCELLED"}
        for i in reversed(range(len(s.sources))):
            if s.sources[i].object in obs:
                s.sources.remove(i)
        for o in obs:
            for sn in srcs:
                e = s.sources.add()
                e.object, e.name = o, o.name
                preset_apply.restore(e, sn)
            if demo == "DISINTEGRATE" and o.type == "MESH" and len(o.data.vertices):
                old = o.modifiers.get("Dissolve")
                if old is not None:
                    o.modifiers.remove(old)
                xs = [v.co.x for v in o.data.vertices]
                presets._dissolve(o, 0, min(xs), max(xs), s.sources[-1].frame_start, s.sources[-1].frame_end)
        for i in reversed(range(len(s.forces))):
            if s.forces[i].object is None:
                s.forces.remove(i)
        for ftype, sn in forces:
            f = s.forces.add()
            f.type, f.name = ftype, ftype.title().replace("_", " ")
            preset_apply.restore(f, sn)
        preset_apply.restore(s, scn)
        demo_end = s.frame_end
        if s.shape == "INSTANCE" and s.instance_object is None:
            s.shape = "POINTS"
        moving = [o for o in obs if anim.is_animated(o)]
        if moving:
            # cover the whole animation; continuous emitters keep emitting along it, bursts stay bursts
            f0, f1 = anim.scene_range(context.scene)
            s.frame_start, s.frame_end = f0, max(f1, s.frame_end)
            for e in s.sources:
                if e.object in moving:
                    if e.frame_end >= demo_end - 2:
                        e.frame_end = s.frame_end
                    e.inherit = max(e.inherit, 0.25)
        s.source_index = len(s.sources) - 1
        n = colliders.add_to_list(s.colliders, colliders.scene_colliders(context, obs))
        msg = f"{len(obs)} object(s) now emit {label}"
        extra = [f"{len(moving)} emit along their animation"] if moving else []
        extra += [f"{n} scene object(s) added as colliders"] if n else []
        self.report({"INFO"}, msg + ("; " + "; ".join(extra) if extra else ""))
        return {"FINISHED"}


class AP_OT_preset(bpy.types.Operator):
    bl_idname = "aether_particles.preset"
    bl_label = "Demo Scene"
    bl_description = "Build this preset's complete demo scene (objects, camera, lights) and simulate it"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.describe(props.pid or context.scene.aether_particles.preset) + \
            ". Builds this demo's own objects, camera and lights, then simulates"

    def execute(self, context):
        s = context.scene.aether_particles
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        if self.pid:
            s.preset = self.pid
        presets.build(context, s.preset)
        bpy.ops.aether_particles.simulate("INVOKE_DEFAULT")
        return {"FINISHED"}


# --------------------------------------------------------------------------- panels

def _list(layout, s, target, rows=3, add_menu=None):
    coll, idx = LISTS[target]
    row = layout.row()
    row.template_list("AP_UL_items", target, s, coll, s, idx, rows=rows)
    col = row.column(align=True)
    if add_menu:
        col.menu(add_menu, text="", icon="ADD")
    else:
        op = col.operator("aether_particles.list", text="", icon="ADD")
        op.target, op.action = target, "ADD"
    for act, icon in (("REMOVE", "REMOVE"), ("UP", "TRIA_UP"), ("DOWN", "TRIA_DOWN")):
        op = col.operator("aether_particles.list", text="", icon=icon)
        op.target, op.action = target, act
    items = getattr(s, coll)
    i = getattr(s, idx)
    return items[i] if 0 <= i < len(items) else None


def _replicate(layout, r, title):
    box = layout.box()
    box.prop(r, "enabled", text=title, icon="DUPLICATE")
    if not r.enabled:
        return
    col = box.column(align=True)
    row = col.row(align=True)
    row.prop(r, "count")
    row.prop(r, "probability", text="Chance")
    row = col.row(align=True)
    row.prop(r, "speed")
    row.prop(r, "spread")
    col.prop(r, "inherit")
    row = col.row(align=True)
    row.prop(r, "life")
    row.prop(r, "life_var", text="Var")
    row = col.row(align=True)
    row.prop(r, "size_scale")
    row.prop(r, "drag")
    col.prop(r, "color_mode")
    if r.color_mode != "INHERIT":
        row = col.row(align=True)
        row.prop(r, "hue_min")
        row.prop(r, "hue_max")
    col.prop(r, "max_gen")


class AP_PT_main(bpy.types.Panel):
    bl_label = "Aether Particles"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("particles")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("particles", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("particles"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_particles
        if s.baking:
            preset_ui.baking(L, s.progress, "aether_particles.stop")
            return
        preset_ui.sim_bar(L, "aether_particles.simulate", "aether_particles.clear", s, quality=None,
                          frames=("frame_start", "frame_end"), stats=s.last_stats)
        preset_ui.object_presets(L, "aether_particles.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()], _targets(context),
                                 need="Select an object to emit from")
        qol.draw_alerts(L, context, QOL)


class _Sub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_parent_id = "AP_PT_main"

    @classmethod
    def poll(cls, context):
        return not context.scene.aether_particles.baking


class AP_PT_sources(_Sub, bpy.types.Panel):
    bl_label = "Sources"

    def draw(self, context):
        s = context.scene.aether_particles
        it = _list(self.layout, s, "SOURCES")
        if it is None:
            self.layout.label(text="Select an emitter object and press +", icon="INFO")
            return
        col = self.layout.column(align=True)
        col.prop(it, "object")
        col.prop(it, "emit_from")
        row = col.row(align=True)
        row.prop(it, "rate")
        row.prop(it, "burst_count")
        if it.burst_count:
            col.prop(it, "burst_frame")
        row = col.row(align=True)
        row.prop(it, "frame_start")
        row.prop(it, "frame_end")
        col.separator()
        col.prop(it, "speed_normal")
        col.prop(it, "velocity")
        row = col.row(align=True)
        row.prop(it, "spread")
        row.prop(it, "speed_var", text="Var")
        col.prop(it, "inherit")
        col.separator()
        row = col.row(align=True)
        row.prop(it, "life")
        row.prop(it, "life_var", text="Var")
        row = col.row(align=True)
        row.prop(it, "size")
        row.prop(it, "size_var", text="Var")
        col.prop(it, "drag")
        col.separator()
        col.prop(it, "color_mode")
        if it.color_mode == "CONSTANT":
            col.prop(it, "color", text="")
        else:
            row = col.row(align=True)
            row.prop(it, "hue_min")
            row.prop(it, "hue_max")
            row = col.row(align=True)
            row.prop(it, "saturation")
            row.prop(it, "value")
        col.separator()
        col.prop(it, "mask")
        if it.mask == "VGROUP" and it.object is not None:
            col.prop_search(it, "vgroup", it.object, "vertex_groups")
        elif it.mask == "SWEEP":
            row = col.row(align=True)
            row.prop(it, "sweep_axis", expand=True)
            row.prop(it, "sweep_reverse", toggle=True)
            col.prop(it, "sweep_band")
        elif it.mask == "FIELD":
            box = col.box()
            if fieldmask.has_field(it.object):
                fieldmask.draw_picker(box, it, it.object)
                box.prop(it, "field_amount")
            else:
                box.label(text="Object has no Aether Field", icon="ERROR")


class AP_PT_forces(_Sub, bpy.types.Panel):
    bl_label = "Forces"

    def draw(self, context):
        s = context.scene.aether_particles
        f = _list(self.layout, s, "FORCES", rows=4, add_menu="AP_MT_add_force")
        if f is None:
            return
        col = self.layout.column(align=True)
        col.prop(f, "type")
        col.prop(f, "generations")
        t = f.type
        if t in ("WIND", "VORTEX", "ATTRACT"):
            col.prop(f, "object")
        if t == "GRAVITY":
            col.prop(f, "vector")
            col.prop(f, "strength", text="Multiplier")
        elif t in ("DRAG", "TURBULENCE"):
            col.prop(f, "strength")
        elif t == "WIND":
            if f.object is None:
                col.prop(f, "vector", text="Direction")
            col.prop(f, "strength", text="Speed (m/s)")
            col.prop(f, "coupling")
            col.prop(f, "gust")
            row = col.row(align=True)
            row.prop(f, "frequency")
            row.prop(f, "evolution")
        elif t == "CURL":
            col.prop(f, "strength", text="Amplitude (m/s)")
            row = col.row(align=True)
            row.prop(f, "frequency")
            row.prop(f, "evolution")
            col.prop(f, "coupling")
        elif t == "VORTEX":
            col.prop(f, "strength", text="Swirl (m/s)")
            row = col.row(align=True)
            row.prop(f, "pull")
            row.prop(f, "lift")
            row = col.row(align=True)
            row.prop(f, "radius")
            row.prop(f, "falloff")
            col.prop(f, "coupling")
        elif t == "ATTRACT":
            if f.object is None:
                col.prop(f, "vector", text="Point")
            col.prop(f, "strength", text="Strength (m/s²)")
            col.prop(f, "radius")
            col.prop(f, "inverse_square")
        elif t == "SPEED_LIMIT":
            row = col.row(align=True)
            row.prop(f, "min_speed")
            row.prop(f, "max_speed")
        elif t == "INTERACT":
            col.prop(f, "radius")
            col.prop(f, "separation")
            col.prop(f, "alignment")
            col.prop(f, "cohesion")


class AP_PT_collisions(_Sub, bpy.types.Panel):
    bl_label = "Collisions"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_particles
        box = L.box()
        row = box.row(align=True)
        row.prop(s, "use_ground", icon="MESH_PLANE")
        sub = row.row()
        sub.active = s.use_ground
        sub.prop(s, "ground_height", text="")
        if s.use_ground:
            col = box.column(align=True)
            col.prop(s, "ground_mode")
            row = col.row(align=True)
            row.prop(s, "ground_bounce")
            row.prop(s, "ground_friction")
            _replicate(box, s.ground_replicate, "Replicate on Impact")
        c = _list(L, s, "COLLIDERS")
        if c is None:
            return
        col = L.column(align=True)
        col.prop(c, "object")
        col.prop(c, "mode")
        row = col.row(align=True)
        row.prop(c, "bounce")
        row.prop(c, "friction")
        _replicate(L, c.replicate, "Replicate on Impact")


class AP_PT_events(_Sub, bpy.types.Panel):
    bl_label = "Death Events"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        _replicate(self.layout, context.scene.aether_particles.death, "Replicate on Death")


class AP_PT_render(_Sub, bpy.types.Panel):
    bl_label = "Render"

    def draw(self, context):
        s = context.scene.aether_particles
        col = self.layout.column(align=True)
        col.prop(s, "shape")
        col.prop(s, "look")
        if s.shape == "INSTANCE":
            col.prop(s, "instance_object")
            col.prop(s, "align_velocity")
        if s.shape == "STREAK":
            col.prop(s, "streak_length")
        if s.shape == "CARD" or (s.shape == "INSTANCE" and not s.align_velocity):
            col.prop(s, "spin")
        col.prop(s, "size_mult")
        if s.look in ("GLOW", "SPARK"):
            col.prop(s, "glow")


class AP_PT_solver(_Sub, bpy.types.Panel):
    bl_label = "Solver"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.aether_particles
        col = self.layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(s, "preroll")
        col.prop(s, "substeps")
        col.prop(s, "seed")
        col.prop(s, "max_particles")


CLASSES = props.CLASSES + (AP_UL_items, AP_OT_list, AP_MT_add_force, AP_OT_simulate, AP_OT_stop, AP_OT_clear,
                           AP_OT_object_preset, AP_OT_preset, AP_PT_main, AP_PT_sources, AP_PT_forces, AP_PT_collisions, AP_PT_events,
                           AP_PT_render, AP_PT_solver) \
    + preset_ui.tail_panels("AP", "AP_PT_main", lambda c: not c.scene.aether_particles.baking,
                            lambda L, c: qol.draw_body(L, c, QOL), "aether_particles.preset",
                            lambda: [(k, v[0]) for k, v in presets.PRESETS.items()]) \
    + qol.classes(QOL)


@persistent
def _on_load(*_):
    bake.release()
    for sc in bpy.data.scenes:
        sc.aether_particles.baking = False


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_particles = PointerProperty(type=props.AP_Settings)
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
    del bpy.types.Scene.aether_particles
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
