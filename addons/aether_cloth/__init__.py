bl_info = {
    "name": "Aether Cloth",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Fast XPBD cloth with tearing, blade cuts, grab handles, aerodynamic wind, moving colliders and "
                   "self collision (C kernel)",
    "category": "Physics",
}

import bpy

from . import ui_icon
from bpy.app.handlers import persistent
from bpy.props import PointerProperty, StringProperty

from . import anim, bake, colliders, fieldmask, materials, preset_ui, presets, props, qol

QOL = qol.Config(
    "cloth", "Cloth", "aether_cloth", "aether_cloth", "aether_cloth.object_preset",
    targets=lambda c: _meshes(c), clear=lambda c: bake.clear(c.scene),
    outputs=lambda sc: [o for o in sc.objects if o.get("ac_dir")],
    frames=lambda sc: (sc.aether_cloth.frame_start, sc.aether_cloth.frame_end),
    ground=lambda sc: (sc.aether_cloth.use_ground, sc.aether_cloth.ground_height),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0])

LISTS = {"CLOTHS": ("cloths", "cloth_index"), "HANDLES": ("handles", "handle_index"),
         "COLLIDERS": ("colliders", "collider_index")}


class AC_UL_items(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        if hasattr(item, "fabric"):
            ic = "MOD_CLOTH"
        elif hasattr(item, "group"):
            ic = "HAND"
        else:
            ic = "MOD_PHYSICS" if item.mode == "COLLIDE" else "SNAP_EDGE"
        row.prop(item, "name", text="", emboss=False, icon=ic)
        if hasattr(item, "use_tear") and item.use_tear:
            row.label(text="", icon="MOD_EXPLODE")


class AC_OT_list(bpy.types.Operator):
    bl_idname = "aether_cloth.list"
    bl_label = "Edit List"
    bl_options = {"REGISTER", "UNDO"}
    target: StringProperty()
    action: StringProperty()

    @classmethod
    def description(cls, context, p):
        return {"ADD": "Add (uses the active object)", "REMOVE": "Remove", "UP": "Move up",
                "DOWN": "Move down"}.get(p.action, "")

    def execute(self, context):
        s = context.scene.aether_cloth
        coll_name, idx_name = LISTS[self.target]
        coll = getattr(s, coll_name)
        idx = getattr(s, idx_name)
        if self.action == "ADD":
            ob = context.active_object
            it = coll.add()
            if self.target == "CLOTHS":
                if ob is not None and ob.type == "MESH":
                    it.object, it.name = ob, ob.name
                it.fabric = "COTTON"
            elif self.target == "COLLIDERS":
                if ob is not None and ob.type == "MESH":
                    it.object, it.name = ob, ob.name
            else:
                cl = s.cloths[s.cloth_index].object if 0 <= s.cloth_index < len(s.cloths) else None
                it.cloth = cl
                if ob is not None and ob != cl:
                    it.object = ob
                    it.name = ob.name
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


class AC_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_cloth.simulate"
    bl_label = "Simulate"
    bl_description = "Bake the cloth (Esc to stop early and keep what is done)"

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
        s = context.scene.aether_cloth
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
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
        s = context.scene.aether_cloth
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
        s = context.scene.aether_cloth
        if event.type == "ESC" or not s.baking:
            return self._end(context, True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            f, total = next(self._gen)
        except StopIteration:
            return self._end(context, False)
        except Exception as e:
            self.report({"ERROR"}, f"Cloth bake failed: {e}")
            return self._end(context, True)
        b = self._bake
        s.progress = b.steps_done / max(1, total)
        torn = f" · {b.cloth.torn_edges:,} torn" if b.cloth.torn_edges else ""
        context.workspace.status_text_set(f"Aether Cloth: frame {f}{torn} · Esc to stop")
        for a in context.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()
        return {"RUNNING_MODAL"}


class AC_OT_stop(bpy.types.Operator):
    bl_idname = "aether_cloth.stop"
    bl_label = "Stop Bake"

    def execute(self, context):
        context.scene.aether_cloth.baking = False
        return {"FINISHED"}


class AC_OT_clear(bpy.types.Operator):
    bl_idname = "aether_cloth.clear"
    bl_label = "Clear Bake"
    bl_description = "Delete the cloth result and show the source meshes again"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        bake.clear(context.scene)
        return {"FINISHED"}


def _meshes(context):
    return [o for o in context.selected_objects if o.type == "MESH"]


class AC_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_cloth.object_preset"
    bl_label = "Apply Fabric"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Makes the selected meshes cloth with this " \
            "fabric and look; adds nothing to the scene"

    @classmethod
    def poll(cls, context):
        return bool(_meshes(context))

    @qol.tracked(QOL)
    def execute(self, context):
        s = context.scene.aether_cloth
        obs = _meshes(context)
        mine = {e.object: e for e in s.cloths if e.object is not None}
        moving = [o for o in obs if anim.is_animated(o)]
        if moving:
            s.frame_start, s.frame_end = anim.scene_range(context.scene)
        for o in obs:
            e = mine.get(o)
            if e is None:
                e = s.cloths.add()
                e.object, e.name = o, o.name
            e.enabled = True
            e.fabric = self.pid
            e.follow_anim, e.follow_release, e.inherit_motion = (0.15 if o in moving else 0.0), 0, True
            # Only assign a fabric look when the mesh has no material yet.
            if not any(m for m in o.data.materials):
                o.data.materials.append(materials.fabric_material(self.pid))
        idx = {e.object: i for i, e in enumerate(s.cloths)}
        if context.active_object in idx:
            s.cloth_index = idx[context.active_object]
        n = colliders.add_to_list(s.colliders, colliders.scene_colliders(context, obs))
        still = [o for o in obs if o not in moving]
        if still and s.use_ground:
            s.ground_height = min(0.0, colliders.lowest_z(still))
        msg = f"{len(obs)} object(s) are now {presets.OBJECT_PRESETS[self.pid][0]}"
        extra = [f"{len(moving)} follow their animation"] if moving else []
        extra += [f"{n} scene object(s) added as colliders"] if n else []
        self.report({"INFO"}, msg + ("; " + "; ".join(extra) if extra else ""))
        return {"FINISHED"}


class AC_OT_preset(bpy.types.Operator):
    bl_idname = "aether_cloth.preset"
    bl_label = "Demo Scene"
    bl_description = "Build this preset's complete demo scene (objects, camera, lights) and simulate it"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.describe(props.pid or context.scene.aether_cloth.preset) + \
            ". Builds this demo's own objects, camera and lights, then simulates"

    def execute(self, context):
        s = context.scene.aether_cloth
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        if self.pid:
            s.preset = self.pid
        presets.build(context, s.preset)
        bpy.ops.aether_cloth.simulate("INVOKE_DEFAULT")
        return {"FINISHED"}


# --------------------------------------------------------------------------- panels

def _list(layout, s, target, rows=3):
    coll, idx = LISTS[target]
    row = layout.row()
    row.template_list("AC_UL_items", target, s, coll, s, idx, rows=rows)
    col = row.column(align=True)
    for act, icon in (("ADD", "ADD"), ("REMOVE", "REMOVE"), ("UP", "TRIA_UP"), ("DOWN", "TRIA_DOWN")):
        op = col.operator("aether_cloth.list", text="", icon=icon)
        op.target, op.action = target, act
    items = getattr(s, coll)
    i = getattr(s, idx)
    return items[i] if 0 <= i < len(items) else None


class AC_PT_main(bpy.types.Panel):
    bl_label = "Aether Cloth"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("cloth")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("cloth", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("cloth"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_cloth
        if s.baking:
            box = L.box()
            box.progress(factor=s.progress, text=f"Baking {int(s.progress * 100)}%")
            box.operator("aether_cloth.stop", icon="CANCEL")
            return
        preset_ui.object_presets(L, "aether_cloth.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()], _meshes(context))
        qol.draw(L, context, QOL)
        preset_ui.scene_presets(L, "aether_cloth.preset", [(k, v[0]) for k, v in presets.PRESETS.items()])
        col = L.column(align=True)
        row = col.row(align=True)
        row.prop(s, "frame_start")
        row.prop(s, "frame_end")
        row = col.row(align=True)
        row.prop(s, "substeps")
        row.prop(s, "iterations")
        row = L.row(align=True)
        row.scale_y = 1.4
        row.operator("aether_cloth.simulate", icon="PLAY")
        row.operator("aether_cloth.clear", text="", icon="TRASH")
        if s.last_stats:
            L.label(text=s.last_stats, icon="TIME")


class _Sub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_parent_id = "AC_PT_main"

    @classmethod
    def poll(cls, context):
        return not context.scene.aether_cloth.baking


class AC_PT_cloths(_Sub, bpy.types.Panel):
    bl_label = "Cloth"

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_cloth
        c = _list(L, s, "CLOTHS")
        if c is None:
            L.label(text="Select a mesh and press +", icon="INFO")
            return
        col = L.column(align=True)
        col.prop(c, "object")
        col.prop(c, "fabric")
        col.separator()
        col.prop(c, "density")
        col.prop(c, "stretch")
        col.prop(c, "bend")
        col.prop(c, "compress")
        col.prop(c, "friction")
        if c.object is not None:
            col.prop_search(c, "pin_group", c.object, "vertex_groups", icon="PINNED")
        col.prop(c, "self_collision")
        ab = L.box()
        ab.label(text="Animation" + ("" if anim.is_animated(c.object) else " (object is not animated)"), icon="ANIM")
        ab.prop(c, "follow_anim", slider=True)
        sub = ab.row()
        sub.active = c.follow_anim > 0
        sub.prop(c, "follow_release")
        ab.prop(c, "inherit_motion")
        box = L.box()
        box.prop(c, "use_tear", icon="MOD_EXPLODE")
        if c.use_tear:
            sub = box.column(align=True)
            sub.prop(c, "tear_strain")
            sub.prop(c, "tear_var")
            if c.object is not None:
                sub.prop_search(c, "weak_group", c.object, "vertex_groups")
        if fieldmask.has_field(c.object):
            box = L.box()
            fieldmask.draw_picker(box, c, c.object)
            box.prop(c, "field_mode")
            if c.field_mode != "NONE":
                box.prop(c, "field_threshold")
        row = L.row(align=True)
        row.prop(c, "thickness")
        row.prop(c, "smooth", toggle=True)


class AC_PT_handles(_Sub, bpy.types.Panel):
    bl_label = "Grab Handles"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_cloth
        h = _list(L, s, "HANDLES")
        if h is None:
            L.label(text="Pin a vertex group to an animated object", icon="INFO")
            return
        col = L.column(align=True)
        col.prop(h, "cloth")
        if h.cloth is not None:
            col.prop_search(h, "group", h.cloth, "vertex_groups")
        col.prop(h, "object")
        col.prop(h, "release")


class AC_PT_colliders(_Sub, bpy.types.Panel):
    bl_label = "Colliders & Blades"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_cloth
        box = L.box()
        row = box.row(align=True)
        row.prop(s, "use_ground", icon="MESH_PLANE")
        sub = row.row()
        sub.active = s.use_ground
        sub.prop(s, "ground_height", text="")
        if s.use_ground:
            box.prop(s, "ground_friction")
        c = _list(L, s, "COLLIDERS")
        if c is None:
            return
        col = L.column(align=True)
        col.prop(c, "object")
        col.prop(c, "mode", expand=True)
        if c.mode == "COLLIDE":
            col.prop(c, "friction")
        col.prop(c, "thickness")


class AC_PT_forces(_Sub, bpy.types.Panel):
    bl_label = "Wind & Air"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_cloth
        col = L.column(align=True)
        col.prop(s, "gravity")
        col.prop(s, "damping")
        box = L.box()
        box.prop(s, "use_wind", icon="FORCE_WIND")
        if s.use_wind:
            sub = box.column(align=True)
            sub.prop(s, "wind_object")
            if s.wind_object is None:
                sub.prop(s, "wind_vector")
            sub.prop(s, "wind_speed")
            row = sub.row(align=True)
            row.prop(s, "gust")
            row.prop(s, "gust_freq")
        sw = qol.wind.describe(context.scene)
        if sw:
            box.label(text=f"{sw} from Wind objects", icon="FORCE_WIND")
        row = L.row(align=True)
        row.prop(s, "air_drag")
        row.prop(s, "air_lift")


class AC_PT_solver(_Sub, bpy.types.Panel):
    bl_label = "Solver"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.aether_cloth
        col = self.layout.column(align=True)
        col.prop(s, "thickness")
        col.prop(s, "self_distance")
        col.prop(s, "max_tears")


CLASSES = props.CLASSES + (AC_UL_items, AC_OT_list, AC_OT_simulate, AC_OT_stop, AC_OT_clear, AC_OT_object_preset, AC_OT_preset,
                           AC_PT_main, AC_PT_cloths, AC_PT_handles, AC_PT_colliders, AC_PT_forces, AC_PT_solver) \
    + qol.classes(QOL)


@persistent
def _on_load(*_):
    bake.release()
    for sc in bpy.data.scenes:
        sc.aether_cloth.baking = False


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_cloth = PointerProperty(type=props.AC_Settings)
    for h, fn in ((bpy.app.handlers.frame_change_pre, bake.frame_handler), (bpy.app.handlers.load_post, _on_load)):
        if fn not in h:
            h.append(fn)


def unregister():
    ui_icon.unload()
    for h, fn in ((bpy.app.handlers.frame_change_pre, bake.frame_handler), (bpy.app.handlers.load_post, _on_load)):
        if fn in h:
            h.remove(fn)
    del bpy.types.Scene.aether_cloth
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
