bl_info = {
    "name": "Aether Clouds",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Aether",
    "description": "Procedural clouds of many types - cumulus to cirrus, storms, fog and stylised puffs - "
                   "every one unique, exportable as OpenVDB volumes or meshes",
    "category": "Add Mesh",
}

import os
import random

import bpy

from . import ui_icon
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       PointerProperty, StringProperty)

from . import cloudio, preset_ui, presets, shapes

COLL = "Aether Clouds"
MAX_RES = 384
_PRESET_ITEMS = [(p[0], p[1], p[2]) for p in presets.PRESETS]
_TYPE_ITEMS = [(t[0], t[1], t[2], t[3], i) for i, t in enumerate(shapes.TYPES)]
_applying = False
_pending = set()


def is_cloud(ob):
    return ob is not None and ob.type == "VOLUME" and bool(ob.get("acl_cloud"))


def settings_dict(s):
    d = {k + "_mult": getattr(s, k + "_mult") for k in shapes.MULTS}
    d.update(variation=s.variation, coverage=s.coverage, octaves_add=s.octaves_add, height=s.height, width=s.width)
    return d


# --------------------------------------------------------------------------- regeneration

def generate(context, ob, res=None):
    """Build the cloud's density from its settings, write the cache VDB and point the volume at it."""
    s = ob.aether_cloud
    res = min(int(res or s.resolution), MAX_RES)
    dens, h, dims, _p = shapes.generate(s.kind, s.seed, res, settings_dict(s))
    ob["acl_thick"] = float(dims[2])
    size = s.size
    origin = ((0.5 * h - dims[0] * 0.5) * size, (0.5 * h - dims[1] * 0.5) * size, 0.5 * h * size)
    return dens, h * size, origin


def _density_grid(context, ob):
    """The cloud's density grid: read from its cache VDB, or rebuilt in memory when that file is gone."""
    import openvdb
    path = ob.get("acl_vdb", "")
    if path and os.path.isfile(path):
        return openvdb.read(path, "density")
    dens, voxel, origin = generate(context, ob)
    return cloudio.make_grid(dens, voxel, origin)


def rebuild(context, ob):
    dens, voxel, origin = generate(context, ob)
    path = cloudio.new_cache_path(ob)
    cloudio.write_vdb(path, dens, voxel, origin)
    ob["acl_vdb"] = path
    ob["acl_voxels"] = int((dens > 0.01).sum())
    vol = ob.data
    vol.filepath = path
    try:
        vol.grids.load()
    except Exception:
        pass
    update_material(ob)


def _flush():
    global _pending
    names, _pending = _pending, set()
    ctx = bpy.context
    for n in names:
        ob = bpy.data.objects.get(n)
        if is_cloud(ob):
            try:
                rebuild(ctx, ob)
            except Exception as e:
                print("Aether Clouds:", e)
    return None


def request(ob):
    _pending.add(ob.name)
    if bpy.app.background:
        _flush()
    elif not bpy.app.timers.is_registered(_flush):
        bpy.app.timers.register(_flush, first_interval=0.25)


def update_material(ob):
    s = ob.aether_cloud
    name = "Aether Cloud " + ob.name
    mats = list(ob.data.materials) if ob.data.materials else []
    mat = next((m for m in mats if m is not None and m.get("acl_mat")), None)
    if mat is None:
        # Leave any existing non-cloud material alone; only create one when empty.
        if any(m for m in mats):
            return
        mat = bpy.data.materials.new(name)
        mat["acl_mat"] = True
        ob.data.materials.append(mat)
    mat.name = name
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    vol = next((n for n in nt.nodes if n.type == "PRINCIPLED_VOLUME"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if vol is None or out is None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (300, 0)
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        nt.links.new(vol.outputs[0], out.inputs["Volume"])
    td = shapes.TYPE_DEFAULTS[s.kind]
    tone = 1.0 - 0.45 * td["dark"]
    col = tuple(c * t * tone for c, t in zip(s.color, td["color"]))
    vol.inputs["Color"].default_value = (*col, 1.0)
    # thin layers need more shader density to read at all, so scale by thickness as well as size
    thick = max(float(ob.get("acl_thick", 0.7)), 0.03)
    vol.inputs["Density"].default_value = s.opacity * 8.0 / (max(s.size, 1e-3) * thick ** 0.75)
    vol.inputs["Anisotropy"].default_value = 0.35


# --------------------------------------------------------------------------- settings

def _changed(self, context):
    if _applying:
        return
    ob = self.id_data
    if isinstance(ob, bpy.types.Object) and is_cloud(ob) and self.auto_update:
        request(ob)


def _look_changed(self, context):
    ob = self.id_data
    if isinstance(ob, bpy.types.Object) and is_cloud(ob):
        update_material(ob)


def apply_preset(s, pid, keep_size=False):
    global _applying
    _id, _label, _desc, vals = presets.get(pid)
    _applying = True
    try:
        s.kind = vals["kind"]
        for k, v in presets.NEUTRAL.items():
            setattr(s, k, vals.get(k, v))
        if not keep_size:
            s.size = vals["size"]
    finally:
        _applying = False


def _preset_changed(self, context):
    if _applying:
        return
    ob = self.id_data
    real = context.scene.aether_clouds.real_scale if context and context.scene else False
    apply_preset(self, self.preset, keep_size=not real)
    if isinstance(ob, bpy.types.Object) and is_cloud(ob):
        request(ob)


class ACL_Settings(bpy.types.PropertyGroup):
    preset: EnumProperty(name="Preset", items=_PRESET_ITEMS, update=_preset_changed,
                         description="Starting point: sets the cloud type and its shape and detail settings")
    kind: EnumProperty(name="Type", items=_TYPE_ITEMS, update=_changed,
                       description="Meteorological cloud archetype shaping the macro silhouette and density profile")
    seed: IntProperty(name="Seed", default=1, min=0, update=_changed,
                      description="Every seed is a different cloud of the same type")
    variation: FloatProperty(name="Variation", default=0.5, min=0.0, max=1.0, update=_changed,
                             description="How far each seed strays from the type's typical shape, density and detail")
    size: FloatProperty(name="Size", default=10.0, min=0.01, soft_max=10000.0, unit="LENGTH", update=_changed,
                        description="Longest horizontal side of the cloud")
    resolution: IntProperty(name="Resolution", default=96, min=24, max=MAX_RES, soft_max=192, update=_changed,
                            description="Voxels along the longest side (memory and time grow with the cube)")
    coverage: FloatProperty(name="Coverage", default=0.5, min=0.0, max=1.0, update=_changed,
                            description="How much of the shape is filled: low is broken and torn, high is solid")
    height: FloatProperty(name="Height", default=1.0, min=0.2, max=4.0, update=_changed,
                          description="Vertical stretch of the type's proportions")
    width: FloatProperty(name="Length", default=1.0, min=0.25, max=4.0, update=_changed,
                         description="Stretch along X")
    warp_mult: FloatProperty(name="Turbulence", default=1.0, min=0.0, max=5.0, update=_changed,
                             description="Swirls and distorts the whole shape")
    density_mult: FloatProperty(name="Density", default=1.0, min=0.05, max=5.0, update=_changed,
                                description="Thickness of the cloud body")
    erosion_mult: FloatProperty(name="Edge Erosion", default=1.0, min=0.0, max=4.0, update=_changed,
                                description="How deeply noise eats into the edges")
    freq_mult: FloatProperty(name="Detail Scale", default=1.0, min=0.2, max=5.0, update=_changed,
                             description="Size of the billows: higher gives smaller, busier detail")
    octaves_add: IntProperty(name="Extra Detail", default=0, min=-3, max=3, update=_changed,
                             description="Add or remove layers of fine noise")
    soft_mult: FloatProperty(name="Softness", default=1.0, min=0.1, max=5.0, update=_changed,
                             description="Sharp, defined edges or soft fading wisps")
    color: FloatVectorProperty(name="Tint", subtype="COLOR", size=3, min=0.0, max=1.0, default=(1.0, 1.0, 1.0),
                               update=_look_changed, description="Volume scattering albedo tint for the cloud shader")
    opacity: FloatProperty(name="Opacity", default=1.0, min=0.0, soft_max=5.0, update=_look_changed,
                           description="Shader density (scaled to the cloud size so any size looks right)")
    auto_update: BoolProperty(name="Auto Update", default=True,
                              description="Rebuild the cloud as settings change")
    show_shape: BoolProperty(name="Shape", default=True, description="Expand or collapse cloud Shape controls")
    show_detail: BoolProperty(name="Detail", default=False, description="Expand or collapse cloud Detail controls")
    show_look: BoolProperty(name="Look", default=False, description="Expand or collapse cloud Look/Shader controls")


class ACL_SceneSettings(ACL_Settings):
    real_scale: BoolProperty(name="Real-World Size", default=False,
                             description="Presets set a real-world size (e.g. 800 m cumulus, 6 km storm). "
                                         "Off keeps the current Size")
    random_seed: BoolProperty(name="Random Seed", default=True,
                              description="Every new cloud gets a fresh seed so no two are the same")
    var_count: IntProperty(name="Count", default=5, min=2, max=50,
                           description="Number of random cloud variations generated in a batch")
    export_dir: StringProperty(name="Folder", subtype="DIR_PATH", default="",
                               description="Empty: //cloud_exports/ next to the saved .blend, "
                                           "or ~/Documents/Aether Clouds for unsaved files")
    export_res: EnumProperty(name="VDB Detail", default="2",
                             description="Voxel resolution multiplier used when exporting OpenVDB cloud files",
                             items=[
        ("1", "1x", "Same voxels as the viewport cloud"),
        ("2", "2x", "Double resolution (8x voxels)"),
        ("3", "3x", "Triple resolution (capped at %d voxels)" % MAX_RES)])
    mesh_format: EnumProperty(name="Mesh", items=[(*f, i) for i, f in enumerate(cloudio.MESH_FORMATS)], default="OBJECT",
                              description="Output format when converting the volumetric cloud into a polygon mesh")
    mesh_threshold: FloatProperty(name="Threshold", default=0.15, min=0.001, max=2.0,
                                  description="Density at which the surface is placed: lower is puffier")
    mesh_adaptivity: FloatProperty(name="Simplify", default=0.0, min=0.0, max=1.0,
                                   description="Merge flat areas to fewer polygons")
    overwrite: BoolProperty(name="Overwrite", default=False,
                            description="Replace files with the same name instead of numbering new ones")


def copy_settings(src, dst):
    global _applying
    _applying = True
    try:
        for p in ACL_Settings.bl_rna.properties:
            k = p.identifier
            if k in {"rna_type", "name"} or p.is_readonly:
                continue
            setattr(dst, k, getattr(src, k))
    finally:
        _applying = False


# --------------------------------------------------------------------------- operators

def _collection(context):
    c = bpy.data.collections.get(COLL)
    if c is None:
        c = bpy.data.collections.new(COLL)
    if c.name not in context.scene.collection.children:
        context.scene.collection.children.link(c)
    return c


def new_cloud(context, src, seed, location):
    label = shapes.TYPES[shapes.TYPE_IDS.index(src.kind)][1]
    vol = bpy.data.volumes.new(label)
    ob = bpy.data.objects.new(label, vol)
    ob["acl_cloud"] = True
    _collection(context).objects.link(ob)
    ob.location = location
    copy_settings(src, ob.aether_cloud)
    ob.aether_cloud.seed = seed
    rebuild(context, ob)
    return ob


def _selected_clouds(context):
    obs = [o for o in context.selected_objects if is_cloud(o)]
    if not obs and is_cloud(context.active_object):
        obs = [context.active_object]
    return obs


class ACL_OT_add(bpy.types.Operator):
    bl_idname = "aether_clouds.add"
    bl_label = "Add Cloud"
    bl_description = "Add a new cloud at the 3D cursor"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.aether_clouds
        seed = random.randint(0, 99999) if s.random_seed else s.seed
        ob = new_cloud(context, s, seed, context.scene.cursor.location.copy())
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        return {"FINISHED"}


def _clouds(context):
    return [o for o in context.selected_objects if is_cloud(o)]


class ACL_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether_clouds.object_preset"
    bl_label = "Restyle Cloud"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.get(props.pid)[2] + ". Restyles the selected clouds (type, shape, detail)"

    @classmethod
    def poll(cls, context):
        return bool(_clouds(context))

    def execute(self, context):
        obs = _clouds(context)
        for o in obs:
            o.aether_cloud.preset = self.pid
        self.report({"INFO"}, f"{len(obs)} cloud(s) are now {presets.get(self.pid)[1]}")
        return {"FINISHED"}


class ACL_OT_new_preset(bpy.types.Operator):
    bl_idname = "aether_clouds.new_preset"
    bl_label = "New Cloud"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.get(props.pid)[2] + ". Adds a new cloud of this kind at the 3D cursor"

    def execute(self, context):
        context.scene.aether_clouds.preset = self.pid
        return bpy.ops.aether_clouds.add()


class ACL_OT_variations(bpy.types.Operator):
    bl_idname = "aether_clouds.variations"
    bl_label = "Create Variations"
    bl_description = "Make a row of clouds with the active cloud's settings (or the settings above), each with a new seed"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sc = context.scene.aether_clouds
        act = context.active_object
        src = act.aether_cloud if is_cloud(act) else sc
        base = act.location.copy() if is_cloud(act) else context.scene.cursor.location.copy()
        step = src.size * src.width * 1.25
        made = []
        for i in range(sc.var_count):
            loc = base.copy()
            loc.x += step * (i + (1 if is_cloud(act) else 0))
            made.append(new_cloud(context, src, random.randint(0, 99999), loc))
        for o in context.selected_objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        context.view_layer.objects.active = made[-1]
        self.report({"INFO"}, f"Created {len(made)} clouds")
        return {"FINISHED"}


class ACL_OT_reseed(bpy.types.Operator):
    bl_idname = "aether_clouds.reseed"
    bl_label = "New Seed"
    bl_description = "Roll a new random version of the selected clouds"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        global _applying
        for ob in _selected_clouds(context):
            _applying = True
            ob.aether_cloud.seed = random.randint(0, 99999)
            _applying = False
            rebuild(context, ob)
        return {"FINISHED"}


class ACL_OT_rebuild(bpy.types.Operator):
    bl_idname = "aether_clouds.rebuild"
    bl_label = "Rebuild"
    bl_description = "Regenerate the selected clouds from their settings (relinks missing cache files)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obs = _selected_clouds(context)
        for ob in obs:
            rebuild(context, ob)
        return {"FINISHED"} if obs else {"CANCELLED"}


class ACL_OT_export_vdb(bpy.types.Operator):
    bl_idname = "aether_clouds.export_vdb"
    bl_label = "Export VDB"
    bl_description = "Write each selected cloud as an OpenVDB fog volume (grid 'density', world-size voxels)"

    def execute(self, context):
        sc = context.scene.aether_clouds
        obs = _selected_clouds(context)
        if not obs:
            self.report({"WARNING"}, "Select a cloud")
            return {"CANCELLED"}
        folder = cloudio.export_dir(sc.export_dir)
        last = None
        rotated = []
        for ob in obs:
            s = ob.aether_cloud
            dens, voxel, origin = generate(context, ob, s.resolution * int(sc.export_res))
            # VDB transforms here are uniform-scale and axis-aligned: bake location and scale, not rotation
            loc, rot, scl = ob.matrix_world.decompose()
            k = scl.x
            origin = tuple(loc[i] + origin[i] * k for i in range(3))
            voxel *= k
            if abs(abs(rot.w) - 1.0) > 1e-5:
                rotated.append(ob.name)
            last = cloudio.unique_path(folder, cloudio.safe_name(ob.name), ".vdb", sc.overwrite)
            cloudio.write_vdb(last, dens, voxel, origin,
                              {"cloud_type": s.kind, "seed": str(s.seed), "size_m": str(s.size)})
        context.scene["acl_last_export"] = last
        if rotated:
            self.report({"WARNING"}, f"Rotation not baked into VDB for: {', '.join(rotated)}")
        else:
            self.report({"INFO"}, f"Exported {len(obs)} VDB to {folder}")
        return {"FINISHED"}


class ACL_OT_export_mesh(bpy.types.Operator):
    bl_idname = "aether_clouds.export_mesh"
    bl_label = "Export Mesh"
    bl_description = "Turn the selected clouds into meshes: a new object in the scene or an OBJ / PLY / STL / GLB file"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sc = context.scene.aether_clouds
        obs = _selected_clouds(context)
        if not obs:
            self.report({"WARNING"}, "Select a cloud")
            return {"CANCELLED"}
        fmt = sc.mesh_format
        folder = cloudio.export_dir(sc.export_dir) if fmt != "OBJECT" else None
        made, last = [], None
        for ob in obs:
            try:
                grid = _density_grid(context, ob)
                me = cloudio.volume_mesh(grid, sc.mesh_threshold, sc.mesh_adaptivity, ob.name + " Mesh")
            except Exception as e:
                self.report({"WARNING"}, f"{ob.name}: could not mesh the cloud ({e})")
                continue
            if not me.polygons:
                bpy.data.meshes.remove(me)
                self.report({"WARNING"}, f"{ob.name}: nothing above the threshold, lower it")
                continue
            mo = bpy.data.objects.new(ob.name + " Mesh", me)
            mo.matrix_world = ob.matrix_world.copy()
            _collection(context).objects.link(mo)
            if fmt == "OBJECT":
                made.append(mo)
                continue
            last = cloudio.unique_path(folder, cloudio.safe_name(ob.name), cloudio.EXT[fmt], sc.overwrite)
            try:
                cloudio.write_mesh_file(context, mo, fmt, last)
            finally:
                bpy.data.objects.remove(mo, do_unlink=True)
                bpy.data.meshes.remove(me)
        if fmt == "OBJECT":
            if made:
                for o in context.selected_objects:
                    o.select_set(False)
                for o in made:
                    o.select_set(True)
                context.view_layer.objects.active = made[-1]
                self.report({"INFO"}, f"Created {len(made)} mesh object(s)")
        else:
            context.scene["acl_last_export"] = last or ""
            self.report({"INFO"}, f"Exported {fmt} to {folder}")
        return {"FINISHED"}


class ACL_OT_show_exports(bpy.types.Operator):
    bl_idname = "aether_clouds.show_exports"
    bl_label = "Show Exports in Finder"
    bl_description = "Open the export folder"

    def execute(self, context):
        last = context.scene.get("acl_last_export", "")
        cloudio.reveal(last if last and os.path.isfile(last) else cloudio.export_dir(context.scene.aether_clouds.export_dir))
        return {"FINISHED"}


# --------------------------------------------------------------------------- UI

def _section(layout, s, prop, label):
    box = layout.box()
    row = box.row()
    open_ = getattr(s, prop)
    row.prop(s, prop, text=label, icon="DOWNARROW_HLT" if open_ else "RIGHTARROW", emboss=False)
    return box if open_ else None


class ACL_PT_clouds(bpy.types.Panel):
    bl_label = "Aether Clouds"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("clouds")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("clouds", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("clouds"))

    def draw(self, context):
        lay = self.layout
        sc = context.scene.aether_clouds
        ob = context.active_object

        box = lay.box()
        col = box.column(align=True)
        col.prop(sc, "kind", text="")
        row = col.row(align=True)
        row.prop(sc, "real_scale", toggle=True)
        row.prop(sc, "random_seed", toggle=True)
        if not sc.real_scale:
            col.prop(sc, "size")
        box.separator(factor=0.3)
        row = preset_ui.go_row(box)
        preset_ui.go(row, "aether_clouds.add", "Add Cloud", "ADD")
        row = box.row(align=True)
        row.operator("aether_clouds.variations", icon="DUPLICATE")
        row.prop(sc, "var_count", text="")

        items = [(p[0], p[1]) for p in presets.PRESETS]
        preset_ui.object_presets(lay, "aether_clouds.object_preset", items, _clouds(context),
                                 need="Select a cloud to restyle", title="Restyle Selected")
        preset_ui.scene_presets(lay, "aether_clouds.new_preset", items, title="New Cloud from Preset",
                                note="Adds a new cloud at the 3D cursor")

        if not is_cloud(ob):
            preset_ui.hint(lay, "Select a cloud to edit it")
        else:
            s = ob.aether_cloud
            col = preset_ui.section_split(lay, "aether_clouds_selected", ob.name, "OUTLINER_OB_VOLUME")
            if col is not None:
                col.prop(s, "kind")
                row = col.row(align=True)
                row.prop(s, "seed")
                row.operator("aether_clouds.reseed", text="", icon="FILE_REFRESH")
                col.prop(s, "variation", slider=True)
                col.prop(s, "size")
                col.prop(s, "resolution")
                row = col.row(align=True)
                row.prop(s, "auto_update", toggle=True)
                row.operator("aether_clouds.rebuild", icon="FILE_REFRESH")
            col = preset_ui.section_split(lay, "aether_clouds_shape", "Shape", "MESH_ICOSPHERE")
            if col is not None:
                for k in ("coverage", "height", "width", "warp_mult"):
                    col.prop(s, k, slider=k == "coverage")
            col = preset_ui.section_split(lay, "aether_clouds_detail", "Detail", "MOD_NOISE", closed=True)
            if col is not None:
                for k in ("density_mult", "erosion_mult", "freq_mult", "octaves_add", "soft_mult"):
                    col.prop(s, k)
            col = preset_ui.section_split(lay, "aether_clouds_look", "Look", "SHADING_RENDERED", closed=True)
            if col is not None:
                col.prop(s, "color")
                col.prop(s, "opacity")

        body = preset_ui.section(lay, "aether_clouds_export", "Export", "EXPORT", closed=True)
        if body is not None:
            box = body.box()
            row = box.row(align=True)
            row.prop(sc, "export_dir", text="")
            row.operator("aether_clouds.show_exports", text="", icon="FILE_FOLDER", emboss=False)
            if not sc.export_dir:
                box.label(text="//cloud_exports/" if bpy.data.filepath else "~/Documents/Aether Clouds")
            row = box.row(align=True)
            row.prop(sc, "export_res", expand=True)
            box.operator("aether_clouds.export_vdb", icon="VOLUME_DATA")
            box.separator()
            box.prop(sc, "mesh_format")
            row = box.row(align=True)
            row.prop(sc, "mesh_threshold")
            row.prop(sc, "mesh_adaptivity")
            box.operator("aether_clouds.export_mesh", icon="MESH_DATA")
            box.prop(sc, "overwrite")


CLASSES = (ACL_Settings, ACL_SceneSettings, ACL_OT_add, ACL_OT_object_preset, ACL_OT_new_preset, ACL_OT_variations, ACL_OT_reseed, ACL_OT_rebuild,
           ACL_OT_export_vdb, ACL_OT_export_mesh, ACL_OT_show_exports, ACL_PT_clouds)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.aether_cloud = PointerProperty(type=ACL_Settings)
    bpy.types.Scene.aether_clouds = PointerProperty(type=ACL_SceneSettings)
    preset_ui.register()


def unregister():
    preset_ui.unregister()
    ui_icon.unload()
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    del bpy.types.Scene.aether_clouds
    del bpy.types.Object.aether_cloud
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
