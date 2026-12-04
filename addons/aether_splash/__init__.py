bl_info = {
    "name": "Aether Splash",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Paint liquid instead of simulating it: draw strokes that instantly become pours, streaks, "
                   "brush strokes, drips, crown splashes and splats",
    "category": "Add Mesh",
}

import random

import bpy

from . import ui_icon
from bpy.props import BoolProperty, EnumProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Vector

from . import materials, preset_ui, presets, splash

COLL = "Aether Splash"
_PRESET_ITEMS = presets.enum_items()


def _preset_items(self, context):
    return _PRESET_ITEMS


def _style_of(pid):
    return splash.STYLES[presets.PRESETS[pid][3]["Style"]][0]


# --------------------------------------------------------------------------- settings

def _apply_object_preset(self, context):
    ob = self.id_data
    mod = splash.modifier(ob)
    if mod is None:
        return
    lab, _d, look, _v = presets.PRESETS[self.preset]
    seed = splash.get(mod, "Seed")
    vals = presets.values(self.preset)
    vals["Seed"] = seed
    splash.set_values(mod, vals)
    self["look"] = list(materials.LOOKS).index(look)
    self["color"] = materials.LOOKS[look][1]
    _apply_look(self, context)


def _apply_look(self, context):
    ob = self.id_data
    mod = splash.modifier(ob)
    if mod is None:
        return
    mat = materials.make(ob, self.look, self.color)
    splash.set_values(mod, {"Material": mat})
    # Geometry Nodes still get the liquid material; only fill empty object slots.
    if not any(m for m in ob.data.materials):
        ob.data.materials.append(mat)


class AS_ObjectSettings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=_preset_items, update=_apply_object_preset,
                         description="Restyle this splash (keeps the strokes)")
    look: EnumProperty(name="Liquid", items=materials.LOOK_ITEMS, update=_apply_look,
                       description="Pre-built liquid material look (Water, Milk, Honey, Paint, Blood, Lava, etc.)")
    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0.0, max=1.0,
                               default=(0.8, 0.92, 1.0), update=_apply_look,
                               description="Base color tint applied to the splash liquid material")
    show_shape: BoolProperty(name="Shape", default=True, description="Expand or collapse splash Shape controls")
    show_style: BoolProperty(name="Style Settings", default=True, description="Expand or collapse splash Style controls")
    show_quality: BoolProperty(name="Quality", default=False, description="Expand or collapse splash Quality/Resolution controls")


class AS_SceneSettings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=_preset_items, description="What your next strokes become")
    draw_on: EnumProperty(name="Draw On", default="AUTO",
                          description="Where new liquid brush strokes are projected in 3D space",
                          items=[
        ("AUTO", "Auto", "Streams draw in the air at the 3D cursor; smears and splashes land on surfaces"),
        ("SURFACE", "Surfaces", "Strokes stick to whatever object is under the pen"),
        ("CURSOR", "In the Air", "Strokes lie at the 3D cursor's depth, facing the view")])
    use_pressure: BoolProperty(name="Pen Pressure", default=True,
                               description="Tablet pressure makes the liquid thicker or thinner")


# --------------------------------------------------------------------------- helpers

def _collection(scene):
    c = bpy.data.collections.get(COLL) or bpy.data.collections.new(COLL)
    if c.name not in scene.collection.children:
        scene.collection.children.link(c)
    return c


def is_splash(ob):
    return ob is not None and ob.type == "CURVE" and splash.modifier(ob) is not None


def make_splash(context, ob, pid, surface=None):
    """Turn a curve object into a live splash with the given preset."""
    ob.data.dimensions = "3D"
    ob.data.bevel_depth = 0.0
    ob.data.extrude = 0.0
    mod = splash.modifier(ob) or ob.modifiers.new(splash.MOD, "NODES")
    mod.node_group = splash.ensure_group()
    mod.show_in_editmode = True
    mod.show_on_cage = False
    ob.aether_splash.preset = pid
    _apply_object_preset(ob.aether_splash, context)
    vals = {"Seed": random.randint(0, 9999)}
    if surface is not None:
        vals["Surface"] = surface
    splash.set_values(mod, vals)
    return mod


def _configure_draw_tool(context, pid):
    s = context.scene.aether_splash
    cps = context.scene.tool_settings.curve_paint_settings
    mode = s.draw_on
    if mode == "AUTO":
        mode = "CURSOR" if _style_of(pid) == "STREAM" else "SURFACE"
    attrs = {"curve_type": "POLY", "depth_mode": mode, "surface_plane": "NORMAL_SURFACE",
             "use_offset_absolute": True, "surface_offset": 0.0, "use_pressure_radius": s.use_pressure,
             "radius_min": 0.15, "radius_max": 1.0, "radius_taper_start": 0.0, "radius_taper_end": 0.0,
             "use_stroke_endpoints": False}
    for k, v in attrs.items():
        if hasattr(cps, k):
            try:
                setattr(cps, k, v)
            except (TypeError, ValueError):
                pass


def _enter_draw(context, ob, pid):
    for o in context.selected_objects:
        o.select_set(False)
    ob.hide_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    if context.mode != "EDIT_CURVE":
        bpy.ops.object.mode_set(mode="EDIT")
    _configure_draw_tool(context, pid)
    try:
        bpy.ops.wm.tool_set_by_id(name="builtin.draw", space_type="VIEW_3D")
    except (RuntimeError, TypeError):
        pass


def _stroke_points(ob):
    mw = ob.matrix_world
    for sp in ob.data.splines:
        pts = sp.points if sp.type == "POLY" or sp.type == "NURBS" else sp.bezier_points
        for p in pts:
            yield mw @ Vector(p.co[:3])


def auto_surface(context, ob):
    """Pick the mesh the strokes were drawn on: the one closest to most stroke points."""
    mod = splash.modifier(ob)
    if mod is None or splash.get(mod, "Surface") is not None:
        return None
    pts = list(_stroke_points(ob))[::7][:200]
    if not pts:
        return None
    dg = context.evaluated_depsgraph_get()
    tol = max(0.02, splash.get(mod, "Thickness") * 4)
    best, best_hits = None, 0
    for cand in context.visible_objects:
        if cand.type != "MESH" or cand == ob or is_splash(cand):
            continue
        ev = cand.evaluated_get(dg)
        inv = ev.matrix_world.inverted()
        hits = 0
        for p in pts:
            ok, loc, _n, _i = ev.closest_point_on_mesh(inv @ p, distance=tol / max(min(ev.matrix_world.to_scale()), 1e-6))
            hits += ok
        if hits > best_hits:
            best, best_hits = cand, hits
    if best is not None and best_hits >= max(1, len(pts) // 3):
        splash.set_values(mod, {"Surface": best})
        return best
    return None


def _key_input(ob, mod, name, frames_values):
    s = splash.slot(mod, name)
    path = s.path_from_id("value")
    for fr, val in frames_values:
        s.value = val
        ob.keyframe_insert(path, frame=fr)


# --------------------------------------------------------------------------- operators

class AS_OT_paint(bpy.types.Operator):
    bl_idname = "aether_splash.paint"
    bl_label = "Paint Splash"
    bl_description = "Start a new splash with the chosen preset and draw it in the viewport (Tab when done)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def execute(self, context):
        pid = context.scene.aether_splash.preset
        prev = context.active_object
        surface = prev if prev is not None and prev.type == "MESH" and not is_splash(prev) else None
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        cu = bpy.data.curves.new(presets.PRESETS[pid][0], "CURVE")
        ob = bpy.data.objects.new(presets.PRESETS[pid][0], cu)
        _collection(context.scene).objects.link(ob)
        make_splash(context, ob, pid, surface)
        _enter_draw(context, ob, pid)
        hint = {"STREAM": "draw the pour", "SMEAR": "paint on a surface",
                "CROWN": "draw a circle where the splash lands"}[_style_of(pid)]
        self.report({"INFO"}, f"{presets.PRESETS[pid][0]}: {hint}. Tab when done")
        return {"FINISHED"}


class AS_OT_draw_more(bpy.types.Operator):
    bl_idname = "aether_splash.draw_more"
    bl_label = "Draw More"
    bl_description = "Add more strokes to the active splash"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_splash(context.active_object)

    def execute(self, context):
        ob = context.active_object
        _enter_draw(context, ob, ob.aether_splash.preset)
        return {"FINISHED"}


class AS_OT_finish(bpy.types.Operator):
    bl_idname = "aether_splash.finish"
    bl_label = "Done Drawing"
    bl_description = "Leave drawing and detect which surface the strokes were painted on"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ob = context.active_object
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if is_splash(ob):
            surf = auto_surface(context, ob)
            if surf is not None:
                self.report({"INFO"}, f"Painted on {surf.name}")
        try:
            bpy.ops.wm.tool_set_by_id(name="builtin.select_box", space_type="VIEW_3D")
        except (RuntimeError, TypeError):
            pass
        return {"FINISHED"}


class AS_OT_from_curves(bpy.types.Operator):
    bl_idname = "aether_splash.from_curves"
    bl_label = "Selected Curves → Splash"
    bl_description = "Turn the selected curve objects into splashes with the chosen preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obs = [o for o in context.selected_objects if o.type == "CURVE"]
        if not obs:
            self.report({"WARNING"}, "Select curve objects (Grease Pencil: convert to curves first)")
            return {"CANCELLED"}
        pid = context.scene.aether_splash.preset
        for o in obs:
            make_splash(context, o, pid)
            auto_surface(context, o)
        self.report({"INFO"}, f"{len(obs)} curve(s) now {presets.PRESETS[pid][0]}")
        return {"FINISHED"}


def _curves(context):
    return [o for o in context.selected_objects if o.type == "CURVE"]


class AS_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_splash.object_preset"
    bl_label = "Apply Splash"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.PRESETS.get(props.pid, ("", ""))[1] + ". Turns the selected curves into this splash, or " \
            "restyles selected splashes (keeps the strokes)"

    @classmethod
    def poll(cls, context):
        return bool(_curves(context)) and context.mode == "OBJECT"

    def execute(self, context):
        obs = _curves(context)
        for o in obs:
            if is_splash(o):
                o.aether_splash.preset = self.pid
            else:
                make_splash(context, o, self.pid)
                auto_surface(context, o)
        self.report({"INFO"}, f"{len(obs)} curve(s) now {presets.PRESETS[self.pid][0]}")
        return {"FINISHED"}


class AS_OT_paint_preset(bpy.types.Operator):
    bl_idname = "aether_splash.paint_preset"
    bl_label = "Paint New"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.PRESETS.get(props.pid, ("", ""))[1] + ". Starts a new splash of this kind: draw it in the " \
            "viewport, Tab when done"

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def execute(self, context):
        context.scene.aether_splash.preset = self.pid
        return bpy.ops.aether_splash.paint()


class AS_OT_animate(bpy.types.Operator):
    bl_idname = "aether_splash.animate"
    bl_label = "Animate Pour"
    bl_description = "Keyframe Grow so the liquid flows in along the strokes, starting at the current frame"
    bl_options = {"REGISTER", "UNDO"}
    frames: IntProperty(name="Frames", default=24, min=1, soft_max=500)

    @classmethod
    def poll(cls, context):
        return is_splash(context.active_object)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        ob = context.active_object
        mod = splash.modifier(ob)
        f0 = context.scene.frame_current
        _key_input(ob, mod, "Grow", [(f0, 0.0), (f0 + self.frames, 1.0)])
        ad = ob.animation_data
        for layer in ad.action.layers:
            for strip in layer.strips:
                for fc in strip.channelbag(ad.action_slot).fcurves:
                    if fc.data_path.startswith(f'modifiers["{mod.name}"]'):
                        for k in fc.keyframe_points:
                            k.interpolation = "SINE"
                            k.easing = "EASE_OUT"
        self.report({"INFO"}, f"Pours in over frames {f0}–{f0 + self.frames}")
        return {"FINISHED"}


class AS_OT_reseed(bpy.types.Operator):
    bl_idname = "aether_splash.reseed"
    bl_label = "New Variation"
    bl_description = "Shuffle the random details"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_splash(context.active_object)

    def execute(self, context):
        splash.set_values(splash.modifier(context.active_object), {"Seed": random.randint(0, 99999)})
        return {"FINISHED"}


class AS_OT_to_mesh(bpy.types.Operator):
    bl_idname = "aether_splash.to_mesh"
    bl_label = "Bake to Mesh"
    bl_description = "Make a plain mesh copy of the splash (for sculpting, export or other sims); the strokes stay editable"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_splash(context.active_object)

    def execute(self, context):
        ob = context.active_object
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        dg = context.evaluated_depsgraph_get()
        dg.update()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
        if not me.vertices:
            bpy.data.meshes.remove(me)
            self.report({"WARNING"}, "Nothing to bake: draw some strokes first")
            return {"CANCELLED"}
        me.name = ob.name + " Mesh"
        mat = splash.get(splash.modifier(ob), "Material")
        if not me.materials:
            me.materials.append(mat)
        for i, m in enumerate(me.materials):
            if m is None:
                me.materials[i] = mat
        out = bpy.data.objects.new(me.name, me)
        out.matrix_world = ob.matrix_world
        _collection(context.scene).objects.link(out)
        ob.hide_set(True)
        ob.hide_render = True
        ob.select_set(False)
        out.select_set(True)
        context.view_layer.objects.active = out
        self.report({"INFO"}, f"{out.name}: {len(me.vertices):,} verts (strokes hidden, still editable)")
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

def _section(layout, owner, prop, label):
    box = layout.box()
    open_ = getattr(owner, prop)
    box.prop(owner, prop, text=label, icon="TRIA_DOWN" if open_ else "TRIA_RIGHT", emboss=False)
    return box.column(align=True) if open_ else None


def _props(col, mod, names):
    for n in names:
        s = splash.slot(mod, n)
        if s is not None:
            col.prop(s, "value", text=n)


class AS_PT_splash(bpy.types.Panel):
    bl_label = "Aether Splash"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("splash")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("splash", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("splash"))

    def draw(self, context):
        L = self.layout
        s = context.scene.aether_splash
        ob = context.active_object
        editing = context.mode == "EDIT_CURVE" and is_splash(ob)

        box = L.box()
        if editing:
            row = preset_ui.go_row(box)
            preset_ui.go(row, "aether_splash.finish", None, "CHECKMARK")
            preset_ui.hint(box, "Draw with the pen · Tab when done", "GREASEPENCIL")
        else:
            col = box.column(align=True)
            col.prop(s, "preset", text="")
            row = col.row(align=True)
            row.prop(s, "draw_on", text="")
            row.prop(s, "use_pressure", text="", icon="STYLUS_PRESSURE")
            box.separator(factor=0.3)
            row = preset_ui.go_row(box)
            preset_ui.go(row, "aether_splash.paint", None, "GREASEPENCIL")
            items = [(k, v[0]) for k, v in presets.PRESETS.items()]
            preset_ui.object_presets(L, "aether_splash.object_preset", items, _curves(context),
                                     need="Select curves or a splash")
            preset_ui.scene_presets(L, "aether_splash.paint_preset", items, title="Paint from Preset",
                                    note="Starts a new splash: draw it, Tab when done")

        if not is_splash(ob):
            if not editing:
                preset_ui.hint(L, "Select a splash to edit it")
            return
        mod = splash.modifier(ob)
        o = ob.aether_splash
        header, body = L.panel("aether_splash_selected", default_closed=False)
        header.label(text=ob.name, icon="MOD_FLUIDSIM")
        if body is not None:
            col = body.column()
            col.use_property_split = True
            col.use_property_decorate = False
            col.prop(o, "look")
            col.prop(o, "color")
            row = col.row(align=True)
            _props(row, mod, ["Grow"])
            row.operator("aether_splash.animate", text="", icon="PLAY")
            _props(col, mod, ["Surface"])
            row = body.row(align=True)
            row.operator("aether_splash.reseed", icon="FILE_REFRESH")
            if not editing:
                row.operator("aether_splash.draw_more", icon="GREASEPENCIL")
            body.operator("aether_splash.to_mesh", icon="MESH_DATA")

        style = splash.STYLES[max(0, min(2, splash.get(mod, "Style")))][0]
        col = preset_ui.section_split(L, "aether_splash_shape", "Shape", "CURVE_BEZCURVE")
        if col is not None:
            _props(col, mod, ["Thickness"] + [p[0] for p in splash.PARAMS
                                              if p[0] not in ("Thickness", "Grow", "Seed") and p[6] in ("", )]
                   + ([] if style == "CROWN" else ["Taper Start", "Taper End", "Pressure"]))
        title = {"STREAM": "Stream", "SMEAR": "Smear / Brush", "CROWN": "Crown / Splat"}[style]
        col = preset_ui.section_split(L, "aether_splash_style", title, "MOD_FLUIDSIM", closed=True)
        if col is not None:
            _props(col, mod, [p[0] for p in splash.PARAMS if p[6] == style])
        col = preset_ui.section_split(L, "aether_splash_quality", "Quality", "PREFERENCES", closed=True)
        if col is not None:
            _props(col, mod, [p[0] for p in splash.PARAMS if p[6] == "Q"] + ["Seed"])


CLASSES = (AS_ObjectSettings, AS_SceneSettings, AS_OT_paint, AS_OT_draw_more, AS_OT_finish, AS_OT_from_curves,
           AS_OT_object_preset, AS_OT_paint_preset, AS_OT_animate, AS_OT_reseed, AS_OT_to_mesh, AS_PT_splash)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.aether_splash = PointerProperty(type=AS_ObjectSettings)
    bpy.types.Scene.aether_splash = PointerProperty(type=AS_SceneSettings)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    del bpy.types.Scene.aether_splash
    del bpy.types.Object.aether_splash
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
