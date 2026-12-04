bl_info = {
    "name": "Aether Fields",
    "author": "Aether",
    "version": (2, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Surface growth solvers (vines, branching, fractal, colonies, weathering, spread, "
                   "reaction-diffusion, heat, flow, crack) shown live in the viewport, used as masks by the "
                   "Aether simulations and grown into real geometry",
    "category": "Physics",
}

import bpy
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

from . import ui_icon
from . import preset_ui
from . import bake, fieldmask, geo, overlay, params, solvers, uses

_SOLVER_ITEMS = [(s[0], s[1], s[2], s[3], i) for i, s in enumerate(solvers.SOLVERS)]
_SOLVER_ICON = {s[0]: s[3] for s in solvers.SOLVERS}
_PRESET_ITEMS = [("NONE", "Custom", "Your own settings")] + [
    (p[0], p[1], f"{p[4]}  ({p[3]})") for p in params.PRESETS]
_applying = False
_pending = set()

# a distinct overlay colour for each new layer
PALETTE = ((1.0, 0.45, 0.1), (0.25, 0.85, 0.3), (0.2, 0.6, 1.0), (0.95, 0.85, 0.2), (0.85, 0.3, 0.9),
           (0.2, 0.9, 0.85), (1.0, 0.3, 0.35), (0.9, 0.9, 0.95))


def _channel_items(self, context):
    return [(c[0], c[1], c[2]) for c in solvers.CHANNELS[self.solver]]


def is_field(ob):
    return ob is not None and ob.type == "MESH" and ob.aether_field.enabled


def _layer_owner(layer):
    return layer.id_data


# --------------------------------------------------------------------------- change handling

def _flush():
    keys = list(_pending)
    _pending.clear()
    ctx = bpy.context
    for kind, name, lname in keys:
        ob = bpy.data.objects.get(name)
        if not is_field(ob):
            continue
        layer = ob.aether_field.layers.get(lname)
        if layer is None:
            continue
        try:
            if kind == "bake":
                bake.bake(ctx, ob, layer)
            else:
                bake.remap(ob, layer)
            bake.apply(ob, ctx.scene.frame_current)
            overlay.invalidate(ob)
        except Exception as e:
            print("Aether Fields:", e)
    return None


def _request(layer, kind):
    ob = _layer_owner(layer)
    key = (kind, ob.name, layer.name)
    if kind == "remap" and ("bake", ob.name, layer.name) in _pending:
        return
    _pending.add(key)
    if bpy.app.background:
        _flush()
    elif not bpy.app.timers.is_registered(_flush):
        bpy.app.timers.register(_flush, first_interval=0.35)


def _solver_changed(self, context):
    if _applying:
        return
    if is_field(_layer_owner(self)) and self.auto_bake and self.cache:
        _request(self, "bake")


def _output_changed(self, context):
    if _applying:
        return
    if is_field(_layer_owner(self)) and self.cache:
        _request(self, "remap")


def _look_changed(self, context):
    ob = _layer_owner(self)
    if is_field(ob):
        if not self.preview:
            a = ob.data.color_attributes.get(bake.PREVIEW)
            if a is not None:
                ob.data.color_attributes.remove(a)
        bake.apply(ob, context.scene.frame_current)
    overlay.invalidate(ob)


def _index_changed(self, context):
    overlay.invalidate(self.id_data)


def apply_preset(s, pid):
    global _applying
    if pid == "NONE":
        return
    _id, _label, solver, _for, _desc, sp, out, seeds = params.preset(pid)
    _applying = True
    try:
        s.solver = solver
        for key, *_ in params.PARAMS[solver]:
            setattr(s, params.prop_name(solver, key), sp.get(key, params.default(solver, key)))
        s.channel = out.get("channel", solvers.CHANNELS[solver][0][0])
        s.low, s.high, s.invert, s.contrast = 0.0, 1.0, False, 1.0
        s.smooth = out.get("smooth", 0)
        s.strength = 1.0
        if seeds.get("seed_mode"):
            s.seed_mode = seeds["seed_mode"]
        for k in ("seed_count", "seed_band"):
            if k in seeds:
                setattr(s, k, seeds[k])
    finally:
        _applying = False


def _preset_changed(self, context):
    if _applying or self.preset == "NONE":
        return
    apply_preset(self, self.preset)
    if is_field(_layer_owner(self)) and self.auto_bake and self.cache:
        _request(self, "bake")


# --------------------------------------------------------------------------- settings (solver params are generated)

def _solver_props():
    ann = {}
    for solver, rows in params.PARAMS.items():
        for key, label, lo, hi, unit, desc in rows:
            d = params.default(solver, key)
            name = params.prop_name(solver, key)
            if key in params.ENUMS:
                ann[name] = EnumProperty(name=label, items=params.ENUMS[key], default=d, description=desc,
                                         update=_solver_changed)
            elif isinstance(d, bool):
                ann[name] = BoolProperty(name=label, default=d, description=desc, update=_solver_changed)
            elif isinstance(d, int):
                ann[name] = IntProperty(name=label, default=d, min=int(lo), soft_max=int(hi), description=desc,
                                        update=_solver_changed)
            else:
                kw = dict(name=label, default=float(d), min=float(lo), soft_max=float(hi), description=desc,
                          update=_solver_changed, precision=4 if hi <= 0.1 else 3)
                if unit in ("LENGTH", "VELOCITY"):
                    kw["unit"] = unit
                if unit == "TIME":
                    kw["unit"] = "TIME_ABSOLUTE"
                ann[name] = FloatProperty(**kw)
    return ann


class AFD_Layer(bpy.types.PropertyGroup):
    __annotations__ = dict(
        preset=EnumProperty(name="Preset", items=_PRESET_ITEMS, update=_preset_changed,
                            description="Starting point tuned for a look"),
        solver=EnumProperty(name="Solver", items=_SOLVER_ITEMS, update=_solver_changed,
                            description="Surface growth or spread solver algorithm (Vines, Branching, Fractal, Colonies, Weathering, Spread, Reaction-Diffusion, Heat, Flow, Crack)"),
        seed_mode=EnumProperty(name="Seeds", default="RANDOM", update=_solver_changed,
                               description="Where this field layer starts growing on the mesh surface",
                               items=[
            ("RANDOM", "Random Points", "A few random vertices"),
            ("VGROUP", "Vertex Group", "Weights of a vertex group (paint where it starts)"),
            ("OBJECT", "Object", "Near an object; animate it to drag the effect across the surface"),
            ("HIGHEST", "Top", "The highest part of the surface"),
            ("LOWEST", "Bottom", "The lowest part of the surface"),
            ("NONE", "None", "No seeds (solvers that start on their own: rain, colonies, weathering)")]),
        seed_group=StringProperty(name="Group", update=_solver_changed,
                                  description="Vertex group whose painted weights seed the growth"),
        seed_object=PointerProperty(name="Object", type=bpy.types.Object, update=_solver_changed,
                                    description="Scene object that seeds growth wherever it touches or passes near the mesh"),
        seed_radius=FloatProperty(name="Radius", default=0.1, min=0.0, unit="LENGTH", update=_solver_changed,
                                  description="Size of each seed: random points, or the reach of the seed object "
                                              "(scaled by the object)"),
        seed_count=IntProperty(name="Count", default=3, min=1, max=100000, update=_solver_changed,
                               description="Number of random starting seed points scattered across the mesh"),
        seed_band=FloatProperty(name="Band", default=0.05, min=0.0, max=1.0, subtype="FACTOR",
                                update=_solver_changed, description="Fraction of the height used as seed"),
        seed_random=IntProperty(name="Random Seed", default=1, min=0, update=_solver_changed,
                                description="Random seed changing where starting points are placed"),
        use_scene_range=BoolProperty(name="Scene Range", default=True, update=_solver_changed,
                                     description="Bake across the scene's timeline frame range instead of custom Start/End frames"),
        frame_start=IntProperty(name="Start", default=1, update=_solver_changed,
                                description="Custom first frame of the field growth bake"),
        frame_end=IntProperty(name="End", default=250, update=_solver_changed,
                              description="Custom last frame of the field growth bake"),
        channel=EnumProperty(name="Output", items=_channel_items, update=_output_changed,
                             description="Which raw solver channel (e.g. mask, age, front, heat, cracks) is mapped to the output attribute"),
        low=FloatProperty(name="Low", default=0.0, min=0.0, max=1.0, update=_output_changed,
                          description="Values below this become 0"),
        high=FloatProperty(name="High", default=1.0, min=0.0, max=1.0, update=_output_changed,
                           description="Values above this become 1"),
        contrast=FloatProperty(name="Gamma", default=1.0, min=0.1, max=5.0, update=_output_changed,
                               description="Gamma curve shaping the falloff gradient (< 1 expands bright areas, > 1 sharpens core)"),
        invert=BoolProperty(name="Invert", default=False, update=_output_changed,
                            description="Flip the output mask values (1 - value)"),
        smooth=IntProperty(name="Smooth", default=0, min=0, max=50, update=_output_changed,
                           description="Mesh smoothing passes blurring sharp transitions in the output field"),
        strength=FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=2.0, update=_output_changed,
                               description="Overall output weight multiplier"),
        output_name=StringProperty(name="Attribute", default="",
                                   description="Attribute (and vertex group) written every frame; empty = the "
                                               "layer's name"),
        write_group=BoolProperty(name="Vertex Group", default=False,
                                 description="Also write a vertex group (for tools that only read groups)"),
        preview=BoolProperty(name="Vertex Colors", default=False, update=_look_changed,
                             description="Also write the field as vertex colors (Solid view, Color: Attribute)"),
        show=BoolProperty(name="Show", default=True, update=_look_changed,
                          description="Draw this layer in the viewport overlay"),
        color=FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0, max=1, default=(1.0, 0.45, 0.1),
                                  update=_look_changed,
                                  description="Display tint color for this layer in the viewport overlay"),
        auto_bake=BoolProperty(name="Auto Bake", default=True,
                               description="Re-bake when settings change (turn off for heavy meshes)"),
        cache=StringProperty(name="Bake Folder", subtype="DIR_PATH",
                             description="Folder storing baked per-frame field channel files"),
        **_solver_props(),
    )


class AFD_Object(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Fields", default=False, description="Enable Aether Fields growth layers on this mesh")
    layers: CollectionProperty(type=AFD_Layer)
    index: IntProperty(name="Active Layer", default=0, update=_index_changed,
                       description="Currently selected field layer on this object")
    overlay: BoolProperty(name="Viewport Overlay", default=True, update=lambda s, c: overlay.invalidate(s.id_data),
                          description="Draw the field layers over the object in every shading mode")
    overlay_opacity: FloatProperty(name="Opacity", default=0.85, min=0.0, max=1.0, subtype="FACTOR",
                                   update=lambda s, c: overlay.invalidate(s.id_data),
                                   description="Transparency of the live 3D viewport field heatmap overlay")
    overlay_all: BoolProperty(name="All Layers", default=False, update=lambda s, c: overlay.invalidate(s.id_data),
                              description="Draw every shown layer, not just the active one")
    show_seeds: BoolProperty(default=True, description="Expand or collapse Seed settings")
    show_solver: BoolProperty(default=True, description="Expand or collapse Solver settings")
    show_output: BoolProperty(default=False, description="Expand or collapse Output remap settings")
    show_geo: BoolProperty(default=True, description="Expand or collapse Growth Geometry settings")


# --------------------------------------------------------------------------- operators

def _progress(context):
    wm = context.window_manager
    wm.progress_begin(0, 100)
    return lambda x: wm.progress_update(int(x * 100))


def new_layer(ob, preset="NONE", name=None):
    """Add a layer (preset applied), make it active and return it."""
    f = ob.aether_field
    f.enabled = True
    l = f.layers.add()
    base = name or (params.preset(preset)[1] if preset != "NONE" else "Field")
    taken = {x.name for x in f.layers if x != l}
    nm, k = base, 1
    while nm in taken:
        k += 1
        nm = f"{base} {k}"
    l.name = nm
    l.color = PALETTE[(len(f.layers) - 1) % len(PALETTE)]
    global _applying
    _applying = True
    l.preset = preset
    _applying = False
    if preset != "NONE":
        apply_preset(l, preset)
    f.index = len(f.layers) - 1
    return l


def _bake_report(op, context, ob, layer):
    if ob.mode == "EDIT":
        bpy.ops.object.mode_set(mode="OBJECT")
    prog = _progress(context)
    try:
        meta = bake.bake(context, ob, layer, prog)
    except Exception as e:
        op.report({"ERROR"}, str(e))
        return None
    finally:
        context.window_manager.progress_end()
    bake.apply(ob, context.scene.frame_current)
    overlay.invalidate(ob)
    geo.refresh(ob, layer)
    return meta


class AFD_OT_add(bpy.types.Operator):
    bl_idname = "aether_fields.add"
    bl_label = "Add Field Layer"
    bl_description = "Add a growth / surface field layer to the active mesh and bake it"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(items=_PRESET_ITEMS, default="FIRE_FRONT")

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def execute(self, context):
        ob = context.active_object
        l = new_layer(ob, self.preset)
        meta = _bake_report(self, context, ob, l)
        if meta is None:
            return {"CANCELLED"}
        self.report({"INFO"}, f"{l.name}: {meta['frames']} frames × {meta['verts']} verts in {meta['seconds']} s")
        return {"FINISHED"}


class AFD_OT_layer_remove(bpy.types.Operator):
    bl_idname = "aether_fields.layer_remove"
    bl_label = "Remove Layer"
    bl_description = "Delete the active layer, its bake and its attribute (grown geometry objects stay)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_field(context.active_object) and bake.active(context.active_object) is not None

    def execute(self, context):
        ob = context.active_object
        f = ob.aether_field
        bake.clear_layer(ob, bake.active(ob))
        f.layers.remove(f.index)
        f.index = max(0, min(f.index, len(f.layers) - 1))
        if not f.layers:
            bake.clear(ob)
            f.enabled = False
        bake.sync(ob)
        overlay.invalidate(ob)
        return {"FINISHED"}


class AFD_OT_layer_duplicate(bpy.types.Operator):
    bl_idname = "aether_fields.layer_duplicate"
    bl_label = "Duplicate Layer"
    bl_description = "Copy the active layer's settings into a new layer and bake it"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_field(context.active_object) and bake.active(context.active_object) is not None

    def execute(self, context):
        ob = context.active_object
        src = bake.active(ob)
        global _applying
        l = new_layer(ob, "NONE", src.name)
        _applying = True
        try:
            for p in src.bl_rna.properties:
                k = p.identifier
                if k in ("rna_type", "name", "cache", "output_name", "color") or p.is_readonly:
                    continue
                setattr(l, k, getattr(src, k))
        finally:
            _applying = False
        return {"FINISHED"} if _bake_report(self, context, ob, l) else {"CANCELLED"}


class AFD_OT_bake(bpy.types.Operator):
    bl_idname = "aether_fields.bake"
    bl_label = "Bake Layer"
    bl_description = "Solve the active layer over its frame range"
    bl_options = {"REGISTER", "UNDO"}

    all: BoolProperty(name="All Layers", default=False)

    @classmethod
    def poll(cls, context):
        return is_field(context.active_object) and bake.active(context.active_object) is not None

    def execute(self, context):
        ob = context.active_object
        todo = list(ob.aether_field.layers) if self.all else [bake.active(ob)]
        meta = None
        for l in todo:
            meta = _bake_report(self, context, ob, l)
            if meta is None:
                return {"CANCELLED"}
        if meta:
            self.report({"INFO"}, f"Baked {len(todo)} layer(s): {meta['frames']} frames × {meta['verts']} verts")
        return {"FINISHED"}


class AFD_OT_remove(bpy.types.Operator):
    bl_idname = "aether_fields.remove"
    bl_label = "Remove All Fields"
    bl_description = "Delete every layer, bake, attribute and preview on this object (grown geometry objects stay)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_field(context.active_object)

    def execute(self, context):
        ob = context.active_object
        bake.clear(ob)
        ob.aether_field.layers.clear()
        ob.aether_field.enabled = False
        overlay.invalidate(ob)
        return {"FINISHED"}


class AFD_OT_preview_view(bpy.types.Operator):
    bl_idname = "aether_fields.preview_view"
    bl_label = "Show Vertex Colors"
    bl_description = "Switch this 3D view to Solid shading with attribute colors"

    def execute(self, context):
        sh = context.space_data.shading if context.space_data and context.space_data.type == "VIEW_3D" else None
        if sh is None:
            return {"CANCELLED"}
        sh.type = "SOLID"
        items = [i.identifier for i in sh.bl_rna.properties["color_type"].enum_items]
        sh.color_type = "VERTEX" if "VERTEX" in items else items[0]
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

class AFD_UL_layers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon=_SOLVER_ICON.get(item.solver, "FORCE_FORCE"))
        sub = row.row(align=True)
        sub.scale_x = 0.35
        sub.prop(item, "color", text="")
        row.prop(item, "show", text="", emboss=False, icon="HIDE_OFF" if item.show else "HIDE_ON")
        if not item.cache:
            row.label(text="", icon="ERROR")


def _section(layout, f, prop, label, icon="NONE"):
    box = layout.box()
    open_ = getattr(f, prop)
    box.prop(f, prop, text=label, icon="DOWNARROW_HLT" if open_ else "RIGHTARROW", emboss=False)
    return box if open_ else None


class AFD_MT_add(bpy.types.Menu):
    bl_label = "Add Field Layer"
    bl_idname = "AFD_MT_add"

    def draw(self, context):
        lay = self.layout
        groups = {}
        for p in params.PRESETS:
            groups.setdefault(p[2], []).append(p)
        cols = lay.column_flow(columns=3)
        for sid, label, _d, icon in solvers.SOLVERS:
            if sid not in groups:
                continue
            c = cols.column()
            c.label(text=label, icon=icon)
            for p in groups[sid]:
                c.operator("aether_fields.add", text=p[1]).preset = p[0]
            c.separator()
        cols.column().operator("aether_fields.add", text="Empty (Custom)", icon="ADD").preset = "NONE"


class AFD_PT_fields(bpy.types.Panel):
    bl_label = "Aether Fields"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("fields")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("fields", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("fields"))

    def draw(self, context):
        lay = self.layout
        ob = context.active_object
        if ob is None or ob.type != "MESH":
            g = geo.growth_of(ob)
            if g is not None:
                geo.draw_growth(lay, ob)
                return
            preset_ui.hint(lay, "Select a mesh to grow a field on")
            return
        f = ob.aether_field
        if geo.growth_of(ob) is not None:
            geo.draw_growth(lay, ob)
            return
        if not f.enabled or not f.layers:
            row = preset_ui.go_row(lay)
            row.menu("AFD_MT_add", text="Add Field Layer", icon="ADD")
            preset_ui.hint(lay, f"Grows on {ob.name}")
            return

        row = lay.row()
        row.template_list("AFD_UL_layers", "", f, "layers", f, "index", rows=3)
        col = row.column(align=True)
        col.menu("AFD_MT_add", text="", icon="ADD")
        col.operator("aether_fields.layer_remove", text="", icon="REMOVE")
        col.operator("aether_fields.layer_duplicate", text="", icon="DUPLICATE")
        r = lay.row(align=True)
        r.prop(f, "overlay", text="Overlay", toggle=True, icon="OVERLAY")
        sub = r.row(align=True)
        sub.active = f.overlay
        sub.prop(f, "overlay_opacity", text="Opacity", slider=True)
        sub.prop(f, "overlay_all", text="", icon="RENDERLAYERS")

        s = bake.active(ob)
        if s is None:
            return
        box = lay.box()
        col = box.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(s, "preset")
        col.prop(s, "solver")
        col.prop(s, "use_scene_range", text="Scene Frames")
        if not s.use_scene_range:
            sub = col.column(align=True)
            sub.prop(s, "frame_start")
            sub.prop(s, "frame_end")
        row = preset_ui.go_row(box, 1.6)
        preset_ui.go(row, "aether_fields.bake", "Bake", "FILE_REFRESH")
        row.operator("aether_fields.bake", text="", icon="RENDERLAYERS").all = True
        row.prop(s, "auto_bake", text="", icon="AUTO")
        info = fieldmask.label(ob, s.name) if s.cache else ""
        if info:
            preset_ui.hint(box, f"{info} · writes '{bake.attr_name(s)}'", "CHECKMARK")

        col = preset_ui.section_split(lay, "aether_fields_seeds", "Seeds", "PARTICLES")
        if col is not None:
            col.prop(s, "seed_mode")
            if s.seed_mode == "VGROUP":
                col.prop_search(s, "seed_group", ob, "vertex_groups")
            elif s.seed_mode == "OBJECT":
                col.prop(s, "seed_object")
                col.prop(s, "seed_radius")
            elif s.seed_mode == "RANDOM":
                col.prop(s, "seed_count")
                col.prop(s, "seed_random", text="Random Seed")
                col.prop(s, "seed_radius")
            elif s.seed_mode in ("HIGHEST", "LOWEST"):
                col.prop(s, "seed_band", slider=True)

        title = next(x[1] for x in solvers.SOLVERS if x[0] == s.solver)
        col = preset_ui.section_split(lay, "aether_fields_solver", f"Growth · {title}",
                                      _SOLVER_ICON.get(s.solver, "FORCE_FORCE"))
        if col is not None:
            for key, *_ in params.PARAMS[s.solver]:
                col.prop(s, params.prop_name(s.solver, key))

        col = preset_ui.section_split(lay, "aether_fields_output", "Output", "MOD_VERTEX_WEIGHT", closed=True)
        if col is not None:
            col.prop(s, "channel")
            sub = col.column(align=True)
            sub.prop(s, "low", text="Remap Low")
            sub.prop(s, "high", text="High")
            col.prop(s, "contrast")
            col.prop(s, "smooth")
            col.prop(s, "strength")
            col.prop(s, "invert")
            col.separator()
            col.prop(s, "output_name")
            col.prop(s, "write_group")
            col.prop(s, "preview")
            if s.preview:
                col.operator("aether_fields.preview_view", icon="SHADING_SOLID")

        body = preset_ui.section(lay, "aether_fields_geo", "Grow Geometry", "OUTLINER_OB_CURVES", closed=True)
        if body is not None:
            geo.draw(body, context, ob, s)
        uses.draw(lay, context, ob)
        body = preset_ui.section(lay, "aether_fields_tools", "Tools", "TOOL_SETTINGS", closed=True)
        if body is not None:
            body.operator("aether_fields.remove", icon="TRASH")


# --------------------------------------------------------------------------- registration

@persistent
def _on_frame(scene, *_):
    bake.apply_all(scene)
    overlay.tag_frame()


@persistent
def _on_depsgraph(scene, depsgraph):
    # layer renames / reordering: keep the published folder map current
    for u in depsgraph.updates:
        ob = u.id if isinstance(u.id, bpy.types.Object) else None
        if ob is not None and ob.type == "MESH" and ob.aether_field.enabled:
            try:
                bake.sync(ob.original)
            except Exception:
                pass


CLASSES = (AFD_Layer, AFD_Object, AFD_OT_add, AFD_OT_layer_remove, AFD_OT_layer_duplicate, AFD_OT_bake,
           AFD_OT_remove, AFD_OT_preview_view, AFD_UL_layers, AFD_MT_add, AFD_PT_fields)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.aether_field = PointerProperty(type=AFD_Object)
    uses.register()
    geo.register()
    overlay.register()
    bpy.app.handlers.frame_change_pre.append(_on_frame)
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    for h, fn in ((bpy.app.handlers.frame_change_pre, _on_frame), (bpy.app.handlers.depsgraph_update_post, _on_depsgraph)):
        if fn in h:
            h.remove(fn)
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    overlay.unregister()
    geo.unregister()
    uses.unregister()
    del bpy.types.Object.aether_field
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
