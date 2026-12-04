bl_info = {
    "name": "Aether Weaver",
    "author": "Aether",
    "version": (1, 1, 1),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Unified XPBD multi-physics: sand/grains, fluids, cloth, balloons & inflation, softbodies, hair, "
                   "glued rigid pieces, stitches, soft pins, tearing, plasticity, and a Spread solver that drives "
                   "melting, cracking and burning",
    "category": "Physics",
}

import bpy

from . import ui_icon
from bpy.app.handlers import persistent
from bpy.props import PointerProperty, StringProperty

from . import anim, bake, colliders, fieldmask, preset_ui, presets, props, qol

QOL = qol.Config(
    "weaver", "Weaver", "aether_weaver", "aether_weaver", "aether_weaver.object_preset",
    targets=lambda c: _targets(c), clear=lambda c: bake.clear(c.scene),
    outputs=lambda sc: [o for o in sc.objects if o.get("av_dir")],
    frames=lambda sc: (sc.aether_weaver.frame_start, sc.aether_weaver.frame_end),
    ground=lambda sc: (sc.aether_weaver.use_ground, sc.aether_weaver.ground_height),
    label_of=lambda pid: presets.OBJECT_PRESETS[pid][0],
    volume={"SAND", "WET_SAND", "WATER", "GOO", "JELLY", "WAX", "CRUMBLE"}, floaters={"BALLOON"})

LISTS = {"OBJECTS": ("objects", "object_index"), "HANDLES": ("handles", "handle_index"),
         "COLLIDERS": ("colliders", "collider_index")}


class AV_UL_items(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        if hasattr(item, "kind"):
            ic = next(k[3] for k in props.KINDS if k[0] == item.kind)
        elif hasattr(item, "group"):
            ic = "HAND"
        else:
            ic = "MOD_PHYSICS" if item.mode == "COLLIDE" else "SNAP_EDGE"
        row.prop(item, "name", text="", emboss=False, icon=ic)
        if hasattr(item, "use_spread") and item.use_spread:
            row.label(text="", icon={"MELT": "MOD_FLUIDSIM", "CRACK": "MOD_EXPLODE", "BURN": "LIGHT_SUN"}[item.effect])


class AV_OT_list(bpy.types.Operator):
    bl_idname = "aether_weaver.list"
    bl_label = "Edit List"
    bl_options = {"REGISTER", "UNDO"}
    target: StringProperty()
    action: StringProperty()

    @classmethod
    def description(cls, context, p):
        return {"ADD": "Add (uses the active object)", "REMOVE": "Remove", "UP": "Move up",
                "DOWN": "Move down"}.get(p.action, "")

    def execute(self, context):
        s = context.scene.aether_weaver
        coll_name, idx_name = LISTS[self.target]
        coll = getattr(s, coll_name)
        idx = getattr(s, idx_name)
        if self.action == "ADD":
            ob = context.active_object
            it = coll.add()
            if self.target == "OBJECTS":
                if ob is not None and ob.type in {"MESH", "CURVE"}:
                    it.object, it.name = ob, ob.name
                    if ob.type == "CURVE" or (ob.type == "MESH" and not ob.data.polygons):
                        it.kind = "HAIR"
            elif self.target == "COLLIDERS":
                if ob is not None and ob.type == "MESH":
                    it.object, it.name = ob, ob.name
            else:
                cl = s.objects[s.object_index].object if 0 <= s.object_index < len(s.objects) else None
                it.target = cl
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


class AV_OT_simulate(bpy.types.Operator):
    bl_idname = "aether_weaver.simulate"
    bl_label = "Simulate"
    bl_description = "Bake the Weaver simulation (Esc to stop early and keep what is done)"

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
        s = context.scene.aether_weaver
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
        s = context.scene.aether_weaver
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
        s = context.scene.aether_weaver
        if event.type == "ESC" or not s.baking:
            return self._end(context, True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            f, total = next(self._gen)
        except StopIteration:
            return self._end(context, False)
        except Exception as e:
            self.report({"ERROR"}, f"Weaver bake failed: {e}")
            return self._end(context, True)
        b = self._bake
        s.progress = b.steps_done / max(1, total)
        torn = f" · {b.V.torn:,} torn" if b.V.torn else ""
        glue = f" · {b.V.broken_glue:,} glue broken" if b.V.broken_glue else ""
        context.workspace.status_text_set(f"Aether Weaver: frame {f} · {b.V.n:,} points{torn}{glue} · Esc to stop")
        for a in context.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()
        return {"RUNNING_MODAL"}


class AV_OT_stop(bpy.types.Operator):
    bl_idname = "aether_weaver.stop"
    bl_label = "Stop Bake"

    def execute(self, context):
        context.scene.aether_weaver.baking = False
        return {"FINISHED"}


class AV_OT_clear(bpy.types.Operator):
    bl_idname = "aether_weaver.clear"
    bl_label = "Clear Bake"
    bl_description = "Delete the Weaver result and show the source objects again"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        bake.clear(context.scene)
        return {"FINISHED"}


# keep the user's own vertex groups and links when a preset resets an entry
_KEEP = {"name", "enabled", "object", "pin_group", "pin_soft", "pin_stiffness", "pin_match", "stiff_group",
         "stiff_min", "weak_group", "seed_group", "seed_object", "stitch_object", "stitch_group", "field_mode",
         "field_threshold"}


def _targets(context):
    return [o for o in context.selected_objects if o.type in {"MESH", "CURVE"}]


def _look(spec):
    from . import materials as M
    if spec[0] == "DEFAULT":
        return M.default(spec[1])
    if spec[0] == "SPREAD":
        return M.spread_material(spec[1], spec[2], spec[3], spec[4])
    return M.solid(spec[1], spec[2], spec[3], **spec[4])


def _fcurve_lists(idblock):
    ad = idblock.animation_data
    if ad is None or ad.action is None:
        return []
    out = []
    for layer in getattr(ad.action, "layers", ()):
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot) if ad.action_slot else None
            if bag is not None:
                out.append(bag.fcurves)
    return out


# Follow Animation strength an object preset gives an animated object, by kind (0 = only inherit its motion)
FOLLOW = dict(CLOTH=0.15, BALLOON=0.2, SOFTBODY=0.3, HAIR=0.1)
REMESH = "Aether Balloon Remesh"


def _needs_shell(me):
    """Pressure needs one closed, evenly tessellated surface: open/non-manifold, coarse or very uneven
    meshes (Suzanne's open eyes, an 8-vertex cube) get a voxel remesh."""
    if len(me.vertices) < 1500:
        return True
    import numpy as np
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    me.calc_loop_triangles()
    tv = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    tv = tv.reshape(-1, 3)
    e = np.sort(np.concatenate([tv[:, [0, 1]], tv[:, [1, 2]], tv[:, [2, 0]]]), 1)
    _u, cnt = np.unique(e, axis=0, return_counts=True)
    if len(cnt) == 0 or (cnt != 2).any():
        return True
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    L = np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1)
    return float(L.max()) > 6.0 * float(np.median(L))


def _shell_remesh(o, want):
    """Add (or drop) the non-destructive voxel Remesh that turns any mesh into a closed balloon skin."""
    mod = o.modifiers.get(REMESH)
    if not want:
        if mod is not None:
            o.modifiers.remove(mod)
        return False
    if mod is None and not _needs_shell(o.data):
        return False
    if mod is None:
        mod = o.modifiers.new(REMESH, "REMESH")
    mod.mode = "VOXEL"
    dims = [d / max(abs(sc), 1e-6) for d, sc in zip(o.dimensions, o.scale)]
    mod.voxel_size = max(max(dims) / 56.0, 1e-4)
    mod.adaptivity = 0.0
    mod.use_smooth_shade = True
    return True


class AV_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_weaver.object_preset"
    bl_label = "Apply Material"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.OBJECT_PRESETS.get(props.pid, ("", ""))[1] + ". Sets up the selected objects completely " \
            "(type, settings, look); adds nothing to the scene"

    @classmethod
    def poll(cls, context):
        return bool(_targets(context))

    @qol.tracked(QOL)
    def execute(self, context):
        scene = context.scene
        s = scene.aether_weaver
        label, _d, kind, values, look, keys, mins = presets.OBJECT_PRESETS[self.pid]
        obs = _targets(context)
        index = {e.object: i for i, e in enumerate(s.objects) if e.object is not None}
        mat = _look(look)
        hints = set()
        moving = [o for o in obs if anim.is_animated(o)]
        if moving:
            s.frame_start, s.frame_end = anim.scene_range(scene)
        for o in obs:
            i = index.get(o)
            if i is None:
                e = s.objects.add()
                e.object, e.name = o, o.name
                i = len(s.objects) - 1
            e = s.objects[i]
            prefix = f"aether_weaver.objects[{i}]."
            for fcs in _fcurve_lists(scene):
                for fc in [f for f in fcs if f.data_path.startswith(prefix)]:
                    fcs.remove(fc)
            for p in e.bl_rna.properties:
                if not p.is_readonly and p.identifier not in _KEEP:
                    e.property_unset(p.identifier)
            e.enabled, e.kind = True, kind
            for k, v in values.items():
                setattr(e, k, v)
            if values.get("use_spread") and (e.seed_group or e.seed_object):
                e.seed_count = 0
            for prop, fv in keys.items():
                for off, v in fv:
                    setattr(e, prop, v)
                    scene.keyframe_insert(prefix + prop, frame=s.frame_start + off)
            if o in moving:
                e.follow_anim = FOLLOW.get(kind, 0.0)
                e.inherit_motion = True
                if e.pin_group:
                    e.pin_match = True
            if o.type == "MESH":
                # Only assign a look when the mesh has no material yet.
                if not any(m for m in o.data.materials):
                    o.data.materials.append(mat)
                if _shell_remesh(o, values.get("use_pressure", False) and kind in ("BALLOON", "SOFTBODY")):
                    hints.add("closed with a voxel Remesh so it holds air")
            if kind == "HAIR" and not e.pin_group:
                hints.add("pin the roots: set a Pin Group")
        if moving:
            hints.add(f"{len(moving)} follow their animation")
        n = colliders.add_to_list(s.colliders, colliders.scene_colliders(context, obs))
        if n:
            hints.add(f"{n} scene object(s) added as colliders")
        still = [o for o in obs if o not in moving]
        if still and s.use_ground:
            s.ground_height = min(0.0, colliders.lowest_z(still))
        for k, v in mins.items():
            setattr(s, k, max(getattr(s, k), v))
        s.object_index = next((i for i, e in enumerate(s.objects) if e.object == context.active_object),
                              s.object_index)
        msg = f"{len(obs)} object(s) are now {label}"
        self.report({"INFO"}, msg + (f" ({'; '.join(sorted(hints))})" if hints else ""))
        return {"FINISHED"}


class AV_OT_preset(bpy.types.Operator):
    bl_idname = "aether_weaver.preset"
    bl_label = "Demo Scene"
    bl_description = "Build this preset's complete demo scene (objects, camera, lights) and simulate it"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.describe(props.pid or context.scene.aether_weaver.preset) + \
            ". Builds this demo's own objects, camera and lights, then simulates"

    def execute(self, context):
        s = context.scene.aether_weaver
        if bake.busy():
            self.report({"WARNING"}, bake.BUSY)
            return {"CANCELLED"}
        if self.pid:
            s.preset = self.pid
        presets.build(context, s.preset)
        bpy.ops.aether_weaver.simulate("INVOKE_DEFAULT")
        return {"FINISHED"}


# --------------------------------------------------------------------------- panels

def _list(layout, s, target, rows=3):
    coll, idx = LISTS[target]
    row = layout.row()
    row.template_list("AV_UL_items", target, s, coll, s, idx, rows=rows)
    col = row.column(align=True)
    for act, icon in (("ADD", "ADD"), ("REMOVE", "REMOVE"), ("UP", "TRIA_UP"), ("DOWN", "TRIA_DOWN")):
        op = col.operator("aether_weaver.list", text="", icon=icon)
        op.target, op.action = target, act
    items = getattr(s, coll)
    i = getattr(s, idx)
    return items[i] if 0 <= i < len(items) else None


class AV_PT_main(bpy.types.Panel):
    bl_label = "Aether Weaver"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("weaver")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("weaver", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("weaver"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_weaver
        if s.baking:
            preset_ui.baking(L, s.progress, "aether_weaver.stop")
            return
        preset_ui.sim_bar(L, "aether_weaver.simulate", "aether_weaver.clear", s, quality=None,
                          frames=("frame_start", "frame_end"), stats=s.last_stats)
        preset_ui.object_presets(L, "aether_weaver.object_preset",
                                 [(k, v[0]) for k, v in presets.OBJECT_PRESETS.items()], _targets(context),
                                 need="Select a mesh or curve")
        qol.draw_alerts(L, context, QOL)


class _Sub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_parent_id = "AV_PT_main"

    @classmethod
    def poll(cls, context):
        return not context.scene.aether_weaver.baking


class AV_PT_objects(_Sub, bpy.types.Panel):
    bl_label = "Objects"

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_weaver
        c = _list(L, s, "OBJECTS")
        if c is None:
            L.label(text="Select a mesh (or curve for hair) and press +", icon="INFO")
            return
        act = context.active_object
        if act is not None and c.object is not None and act != c.object:
            box = L.box()
            if any(e.object == act for e in s.objects):
                box.label(text=f"Editing {c.object.name}, not the selected {act.name}", icon="ERROR")
            else:
                box.label(text=f"{act.name} isn't in Weaver: pick a look above to add it", icon="INFO")
                box.label(text=f"Settings below are {c.object.name}'s")
        col = L.column(align=True)
        col.prop(c, "object")
        col.prop(c, "kind")
        k = c.kind
        unit = {"HAIR": "kg/m", "GRAINS": "kg/m³", "RIGID": "kg/m³", "FLUID": "kg/m³"}.get(k, "kg/m²")
        col.prop(c, "density", text=f"Density ({unit})")
        col.prop(c, "thickness", text={"GRAINS": "Grain Radius", "FLUID": "Particle Radius"}.get(k, "Point Radius"))
        col.prop(c, "friction")
        if k in ("GRAINS", "FLUID"):
            col.prop(c, "radius_var")
        if k not in ("GRAINS", "FLUID"):
            col.prop(c, "self_collision")
        if k == "FLUID":
            box = L.box()
            sub = box.column(align=True)
            sub.prop(c, "viscosity")
            sub.prop(c, "surface_tension")
        if k in ("CLOTH", "BALLOON", "SOFTBODY", "HAIR"):
            box = L.box()
            sub = box.column(align=True)
            sub.prop(c, "stretch")
            sub.prop(c, "bend")
            sub.prop(c, "compress")
            if k == "SOFTBODY":
                sub.prop(c, "strut_stiffness")
            row = sub.row(align=True)
            row.prop(c, "plastic_rate")
            row.prop(c, "plastic_thr", text="Threshold")
            sub.prop(c, "rest_scale")
            if k in ("SOFTBODY", "BALLOON"):
                sub.prop(c, "shape_stiffness")
            if c.object is not None and c.object.type == "MESH":
                sub.prop_search(c, "stiff_group", c.object, "vertex_groups")
                if c.stiff_group:
                    sub.prop(c, "stiff_min")
        if c.object is not None and c.object.type == "MESH" and k not in ("GRAINS", "FLUID"):
            col = L.column(align=True)
            col.prop_search(c, "pin_group", c.object, "vertex_groups", icon="PINNED")
            if c.pin_group:
                row = col.row(align=True)
                row.prop(c, "pin_soft", toggle=True)
                sub = row.row(align=True)
                sub.active = c.pin_soft
                sub.prop(c, "pin_stiffness", text="")
                col.prop(c, "pin_match")
            ab = col.box()
            ab.label(text="Animation" + ("" if anim.is_animated(c.object) else " (object is not animated)"),
                     icon="ANIM")
            ab.prop(c, "follow_anim", slider=True)
            sub = ab.row()
            sub.active = c.follow_anim > 0
            sub.prop(c, "follow_release")
            ab.prop(c, "inherit_motion")
            if fieldmask.has_field(c.object):
                box = L.box()
                fieldmask.draw_picker(box, c, c.object)
                box.prop(c, "field_mode")
                if c.field_mode in ("ACTIVATE", "PIN", "BOTH"):
                    box.prop(c, "field_threshold")
        if k in ("BALLOON", "SOFTBODY"):
            box = L.box()
            box.prop(c, "use_pressure", icon="MESH_UVSPHERE")
            if c.use_pressure:
                row = box.row(align=True)
                row.prop(c, "inflation")
                row.prop(c, "pressure_stiffness", text="Stiffness")
                box.prop(c, "fill")
        if k in ("CLOTH", "BALLOON"):
            box = L.box()
            box.prop(c, "use_tear", icon="MOD_EXPLODE")
            if c.use_tear:
                sub = box.column(align=True)
                sub.prop(c, "tear_strain")
                sub.prop(c, "tear_var")
                if c.object is not None:
                    sub.prop_search(c, "weak_group", c.object, "vertex_groups")
        if k == "GRAINS":
            L.prop(c, "cohesion")
        if k in ("GRAINS", "RIGID"):
            box = L.box()
            box.prop(c, "use_glue", icon="LINKED")
            if c.use_glue:
                sub = box.column(align=True)
                sub.prop(c, "glue_stiffness")
                sub.prop(c, "glue_strength")
                sub.prop(c, "glue_distance")
        box = L.box()
        box.label(text="Stitch / Attach", icon="LINKED")
        sub = box.column(align=True)
        sub.prop(c, "stitch_object", text="")
        if c.stitch_object is not None:
            if c.object is not None and c.object.type == "MESH" and k not in ("GRAINS", "FLUID"):
                sub.prop_search(c, "stitch_group", c.object, "vertex_groups")
            sub.prop(c, "stitch_distance")
            sub.prop(c, "stitch_stiffness")
            row = sub.row(align=True)
            row.prop(c, "stitch_strength")
            row.prop(c, "stitch_pull", toggle=True)
        row = L.row(align=True)
        row.prop(c, "mass_scale", text="Contact Mass")
        row.prop(c, "obj_damping")
        if k not in ("GRAINS", "HAIR", "FLUID"):
            row = L.row(align=True)
            row.prop(c, "render_thickness")
            row.prop(c, "smooth", toggle=True)


class AV_PT_spread(_Sub, bpy.types.Panel):
    bl_label = "Spread (Melt / Crack / Burn)"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        s = context.scene.aether_weaver
        c = s.objects[s.object_index] if 0 <= s.object_index < len(s.objects) else None
        if c is not None:
            self.layout.prop(c, "use_spread", text="")

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_weaver
        c = s.objects[s.object_index] if 0 <= s.object_index < len(s.objects) else None
        if c is None:
            return
        driven = c.field_mode in ("SPREAD", "BOTH") and fieldmask.has_field(c.object)
        L.active = c.use_spread or driven
        L.prop(c, "effect", expand=True)
        col = L.column(align=True)
        if driven:
            box = L.box()
            box.label(text=f"Driven by Aether Field: {fieldmask.label(c.object, c.field_layer)}",
                      icon="FORCE_FORCE")
            box.label(text="Edit speed / shape in the Fields panel")
            col = L.column(align=True)
        else:
            box = L.box()
            box.label(text="Seeds", icon="LIGHT_POINT")
            sc = box.column(align=True)
            if c.object is not None and c.object.type == "MESH" and c.kind != "GRAINS":
                sc.prop_search(c, "seed_group", c.object, "vertex_groups")
            sc.prop(c, "seed_object")
            if c.seed_object is not None:
                sc.prop(c, "seed_radius")
            sc.prop(c, "seed_count")
            col = L.column(align=True)
            col.prop(c, "spread_start")
            col.prop(c, "spread_speed")
            row = col.row(align=True)
            row.prop(c, "spread_noise", text="Noise")
            row.prop(c, "noise_scale", text="Scale")
            col.prop(c, "spread_ramp")
        if c.effect == "MELT":
            col.prop(c, "melt_softness")
            col.prop(c, "melt_flow")
        elif c.effect == "CRACK":
            col.prop(c, "crack_at")
            col.prop(c, "hold")
        L.label(text="Shaders: Attribute node 'spread' (0 → 1)", icon="NODE_MATERIAL")


class AV_PT_handles(_Sub, bpy.types.Panel):
    bl_label = "Grab Handles"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_weaver
        h = _list(L, s, "HANDLES")
        if h is None:
            L.label(text="Pin a vertex group to an animated object", icon="INFO")
            return
        col = L.column(align=True)
        col.prop(h, "target")
        if h.target is not None and h.target.type == "MESH":
            col.prop_search(h, "group", h.target, "vertex_groups")
        col.prop(h, "object")
        col.prop(h, "release")
        col.prop(h, "stiffness")


class AV_PT_colliders(_Sub, bpy.types.Panel):
    bl_label = "Colliders & Blades"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_weaver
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


class AV_PT_forces(_Sub, bpy.types.Panel):
    bl_label = "Forces"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_weaver
        col = L.column(align=True)
        col.prop(s, "gravity")
        col.prop(s, "damping")
        box = L.box()
        box.prop(s, "use_wind", icon="FORCE_WIND")
        if s.use_wind:
            sub = box.column(align=True)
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
        box = L.box()
        box.label(text="Turbulence", icon="FORCE_TURBULENCE")
        row = box.row(align=True)
        row.prop(s, "turbulence", text="Strength")
        row.prop(s, "turb_scale")
        row.prop(s, "turb_speed")
        box = L.box()
        box.prop(s, "attractor", icon="FORCE_FORCE")
        if s.attractor is not None:
            row = box.row(align=True)
            row.prop(s, "attract_strength")
            row.prop(s, "attract_radius")
            box.prop(s, "attract_swirl")


class AV_PT_solver(_Sub, bpy.types.Panel):
    bl_label = "Solver"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.aether_weaver
        L = self.layout
        col = L.column(align=True)
        col.prop(s, "substeps")
        col.prop(s, "iterations")
        col.separator()
        col.prop(s, "thickness")
        col.prop(s, "max_breaks")
        col.prop(s, "time_scale")
        col.prop(s, "sleep")
        box = L.box()
        box.prop(s, "preroll", icon="MOD_CLOTH")
        if s.preroll:
            box.prop(s, "drape_rest")


CLASSES = props.CLASSES + (AV_UL_items, AV_OT_list, AV_OT_simulate, AV_OT_stop, AV_OT_clear, AV_OT_object_preset, AV_OT_preset,
                           AV_PT_main, AV_PT_objects, AV_PT_spread, AV_PT_handles, AV_PT_colliders, AV_PT_forces, AV_PT_solver) \
    + preset_ui.tail_panels("AV", "AV_PT_main", lambda c: not c.scene.aether_weaver.baking,
                            lambda L, c: qol.draw_body(L, c, QOL), "aether_weaver.preset",
                            lambda: [(k, v[0]) for k, v in presets.PRESETS.items()]) \
    + qol.classes(QOL)


_MSGBUS = object()


def sync_active(context=None):
    """Point the Objects list at the active object, so the settings shown are the selected object's."""
    context = context or bpy.context
    vl, sc = getattr(context, "view_layer", None), getattr(context, "scene", None)
    if vl is None or sc is None:
        return
    s = sc.aether_weaver
    ob = vl.objects.active
    i = next((i for i, e in enumerate(s.objects) if e.object == ob), None) if ob is not None else None
    if i is not None and i != s.object_index and not s.baking:
        s.object_index = i


def _subscribe():
    bpy.msgbus.clear_by_owner(_MSGBUS)
    bpy.msgbus.subscribe_rna(key=(bpy.types.LayerObjects, "active"), owner=_MSGBUS, args=(),
                             notify=sync_active)


@persistent
def _on_load(*_):
    bake.release()
    for sc in bpy.data.scenes:
        sc.aether_weaver.baking = False
    _subscribe()


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_weaver = PointerProperty(type=props.AV_Settings)
    for h, fn in ((bpy.app.handlers.frame_change_pre, bake.frame_handler), (bpy.app.handlers.load_post, _on_load)):
        if fn not in h:
            h.append(fn)
    _subscribe()
    preset_ui.register()


def unregister():
    bpy.msgbus.clear_by_owner(_MSGBUS)
    preset_ui.unregister()
    ui_icon.unload()
    for h, fn in ((bpy.app.handlers.frame_change_pre, bake.frame_handler), (bpy.app.handlers.load_post, _on_load)):
        if fn in h:
            h.remove(fn)
    del bpy.types.Scene.aether_weaver
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
