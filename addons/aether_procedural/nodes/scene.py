"""Scene level nodes: Geometry containers that own a geometry network and one output Blender object, plus Null,
Camera and Light objects."""

import bpy
import numpy as np
from bpy.props import PointerProperty
from mathutils import Matrix

from .. import params as PR
from ..geo import trs
from ..trees import APR_Node

_TRANSFORM = ("Transform", ["translate", "rotate", "scale", "uniform_scale"])


class _ObjNode:
    """Shared transform + scene parenting hierarchy for scene nodes."""
    CONTEXTS = ("SCENE",)
    CATEGORY = "Object"
    SOCKET = "APR_ObjSocket"
    INPUTS = ("Parent",)
    OUTPUTS = ("Child",)
    translate: PR.V("Translate", subtype="TRANSLATION", desc="Object translation offset in X, Y, Z (meters)")
    rotate: PR.V("Rotate", subtype="XYZ", desc="Object Euler rotation angles in degrees (X, Y, Z)")
    scale: PR.V("Scale", (1.0, 1.0, 1.0), desc="Non-uniform scale multiplier along X, Y, Z")
    uniform_scale: PR.F("Uniform Scale", 1.0, smin=0.0, smax=10.0, desc="Uniform scale multiplier applied across all axes")

    def matrix(self, p):
        s = np.asarray(p["scale"]) * p["uniform_scale"]
        return trs(p["translate"], p["rotate"], s)

    def world_matrix(self, ctx, p=None, _seen=None):
        from .. import cook as C
        seen = set() if _seen is None else _seen
        if self.name in seen:
            return np.eye(4, dtype=np.float64)
        seen.add(self.name)
        local = self.matrix(p if p is not None else self.eval_params(ctx))
        if len(self.inputs):
            parents = C.input_nodes(self, 0)
            if parents:
                par = parents[0][0]
                if hasattr(par, "world_matrix"):
                    return par.world_matrix(ctx, None, seen) @ local
        return local


def _remove_managed(ob):
    try:
        if ob is None or not ob.get("apr_managed"):
            return
        data = ob.data
        bpy.data.objects.remove(ob)
        if data is None or data.users:
            return
        for kind, coll in ((bpy.types.Mesh, bpy.data.meshes), (bpy.types.Camera, bpy.data.cameras),
                           (bpy.types.Light, bpy.data.lights), (bpy.types.Volume, bpy.data.volumes)):
            if isinstance(data, kind):
                coll.remove(data)
                return
    except ReferenceError:
        pass


class APR_SCN_geo(_ObjNode, APR_Node, bpy.types.Node):
    """Geometry object: dive inside (I, Enter or double-click) to build its geometry network"""
    bl_idname = "APR_SCN_geo"
    bl_label = "Geometry"
    bl_icon = "OUTLINER_OB_MESH"
    CHILD = "GEO"
    PARAMS = (_TRANSFORM, ("Render", ["material"]))

    material: PR.M("Material", desc="Material applied to the whole object (Material node assigns per primitive)")
    out_object: PointerProperty(type=bpy.types.Object, description="Managed Blender output object driven by this Geometry container")
    out_render: PointerProperty(type=bpy.types.Object, description="Managed Blender render-flag object when Render flag differs from Display flag")
    out_volume: PointerProperty(type=bpy.types.Object, description="Managed Blender Volume object rendering the output's VDB volumes")

    def on_init(self):
        self.flag_display = True

    def on_copy(self, node):
        self.out_object = None
        self.out_render = None
        self.out_volume = None
        self.flag_display = True

    def on_free(self):
        for attr in ("out_object", "out_render", "out_volume"):
            _remove_managed(getattr(self, attr, None))

    def is_empty(self):
        return self.child is not None and not any(hasattr(n, "cook") for n in self.child.nodes)

    def draw_node(self, context, layout):
        if self.is_empty():
            layout.label(text="Empty: press I", icon="INFO")

    def draw_extra(self, layout, context):
        if self.is_empty():
            box = layout.box()
            box.label(text="This geometry network is empty", icon="INFO")
            box.label(text="Dive inside (I / Enter / double-click), then Tab to add nodes")
        ob = self.out_object
        if ob is not None:
            layout.label(text=f"Output object: {ob.name}", icon="OBJECT_DATA")


class _ManagedObj(_ObjNode):
    """scene node that drives one Blender object of a fixed type."""
    OB_TYPE = "EMPTY"
    out_object: PointerProperty(type=bpy.types.Object, description="Managed Blender object driven by this scene node")

    def make_data(self):
        return None

    def apply(self, ob, p):
        pass

    def cook_obj(self, ctx):
        from .. import cook as C
        p = self.eval_params(ctx)
        ob = self.out_object
        try:
            if ob is not None and ob.type != self.OB_TYPE:
                ob = None
        except ReferenceError:
            ob = None
        if ob is None:
            ob = bpy.data.objects.new(self.name, self.make_data())
            ob["apr_managed"] = True
            self.out_object = ob
        col = C._collection(ctx.scene, C.COLLECTION)
        if ob.name not in col.objects:
            col.objects.link(ob)
        vis = self.flag_display
        if ob.hide_get() == vis:
            try:
                ob.hide_set(not vis)
            except RuntimeError:
                pass
        ob.hide_render = not vis
        M = np.array(self.world_matrix(ctx, p))
        if not np.allclose(np.array(ob.matrix_world), M, atol=1e-7):
            ob.matrix_world = Matrix(M.tolist())
        self.apply(ob, p)

    def on_init(self):
        self.flag_display = True

    def on_copy(self, node):
        self.out_object = None
        self.flag_display = True

    def on_free(self):
        _remove_managed(self.out_object)

    def draw_extra(self, layout, context):
        if self.out_object is not None:
            layout.label(text=f"Output object: {self.out_object.name}", icon="OBJECT_DATA")


class APR_SCN_null(_ManagedObj, APR_Node, bpy.types.Node):
    """Null: an empty transform (handy as a reference for Object Import or ch() expressions)"""
    bl_idname = "APR_SCN_null"
    bl_label = "Null"
    bl_icon = "EMPTY_AXIS"
    PARAMS = (_TRANSFORM, "display_size")
    display_size: PR.F("Display Size", 1.0, min=0.0, smax=10.0, desc="Visual axis display size of the Empty object in the 3D Viewport")

    def apply(self, ob, p):
        if ob.empty_display_size != p["display_size"]:
            ob.empty_display_size = p["display_size"]


class APR_SCN_camera(_ManagedObj, APR_Node, bpy.types.Node):
    """Camera object"""
    bl_idname = "APR_SCN_camera"
    bl_label = "Camera"
    bl_icon = "OUTLINER_OB_CAMERA"
    OB_TYPE = "CAMERA"
    PARAMS = (_TRANSFORM, ("View", ["focal", "clip_start", "clip_end", "make_active"]))
    focal: PR.F("Focal Length", 50.0, min=1.0, smax=300.0, desc="Camera lens focal length in millimeters")
    clip_start: PR.F("Near Clip", 0.1, min=1e-4, desc="Near clipping plane distance from camera")
    clip_end: PR.F("Far Clip", 1000.0, min=1e-3, desc="Far clipping plane distance from camera")
    make_active: PR.B("Scene Camera", True, desc="Make this the scene's active camera")

    def on_init(self):
        super().on_init()
        self.translate = (0.0, -10.0, 2.0)
        self.rotate = (80.0, 0.0, 0.0)

    def make_data(self):
        return bpy.data.cameras.new(self.name)

    def apply(self, ob, p):
        cam = ob.data
        for k, v in (("lens", p["focal"]), ("clip_start", p["clip_start"]), ("clip_end", p["clip_end"])):
            if getattr(cam, k) != v:
                setattr(cam, k, v)
        sc = bpy.context.scene
        if p["make_active"] and sc.camera != ob:
            sc.camera = ob


_LIGHTS = [("POINT", "Point", ""), ("SUN", "Distant (Sun)", ""), ("SPOT", "Spot", ""), ("AREA", "Area", "")]


class APR_SCN_light(_ManagedObj, APR_Node, bpy.types.Node):
    """Light object"""
    bl_idname = "APR_SCN_light"
    bl_label = "Light"
    bl_icon = "OUTLINER_OB_LIGHT"
    OB_TYPE = "LIGHT"
    PARAMS = (_TRANSFORM, ("Light", ["light_type", "color", "power", "radius"]))
    light_type: PR.E("Type", _LIGHTS, desc="Light emitter type (Point, Distant Sun, Spot, or Area)")
    color: PR.C("Color", desc="RGB color tint emitted by the light")
    power: PR.F("Power (W)", 1000.0, min=0.0, smax=10000.0, desc="Radiant power in watts (divided by 1000 for Sun strength)")
    radius: PR.F("Size", 0.25, min=0.0, smax=10.0, desc="Light emitter radius or area size controlling shadow softness")

    def on_init(self):
        super().on_init()
        self.translate = (4.0, -4.0, 6.0)

    def make_data(self):
        return bpy.data.lights.new(self.name, self.light_type)

    def apply(self, ob, p):
        if ob.data.type != p["light_type"]:
            ob.data.type = p["light_type"]
        L = ob.data
        if tuple(L.color) != tuple(p["color"]):
            L.color = p["color"]
        energy = p["power"] if p["light_type"] != "SUN" else p["power"] / 1000.0
        if L.energy != energy:
            L.energy = energy
        attr = "size" if p["light_type"] == "AREA" else "shadow_soft_size"
        if hasattr(L, attr) and getattr(L, attr) != p["radius"]:
            setattr(L, attr, p["radius"])


_NOTE_COLORS = {
    "YELLOW": (0.82, 0.74, 0.30),
    "MINT": (0.34, 0.72, 0.56),
    "SKY": (0.32, 0.58, 0.84),
    "ROSE": (0.82, 0.42, 0.48),
    "LAVENDER": (0.60, 0.44, 0.80),
}


def _note_color_update(self, context):
    self.use_custom_color = True
    self.color = _NOTE_COLORS.get(self.note_color, (0.82, 0.74, 0.30))


class APR_UI_note(APR_Node, bpy.types.Node):
    """Sticky Note: canvas annotation available in scene, geometry and dynamics networks (Shift+S)"""
    bl_idname = "APR_UI_note"
    bl_label = "Sticky Note"
    bl_icon = "TEXT"
    CONTEXTS = ("SCENE", "GEO", "DYN")
    CATEGORY = "Utility"
    INPUTS = ()
    OUTPUTS = ()
    PARAMS = ("title", "body", "note_color")
    bl_width_default = 220

    title: PR.S("Title", "Note", desc="Header title shown on the sticky note")
    body: PR.S("Text", "Double-click or edit in Parameters", desc="Note text body wrapped inside the sticky note")
    note_color: bpy.props.EnumProperty(
        name="Color",
        description="Background color theme for this sticky note",
        items=[("YELLOW", "Yellow", ""), ("MINT", "Mint", ""), ("SKY", "Sky", ""),
               ("ROSE", "Rose", ""), ("LAVENDER", "Lavender", "")],
        default="YELLOW", update=_note_color_update,
    )

    def on_init(self):
        self.flag_display = self.flag_render = False
        self.use_custom_color = True
        self.color = _NOTE_COLORS["YELLOW"]

    def draw_label(self):
        return self.title or "Note"

    def draw_node(self, context, layout):
        import textwrap
        col = layout.column(align=True)
        txt = (self.body or "").strip()
        if not txt:
            col.label(text="(empty note)")
            return
        width = max(18, int(self.width / 7.5))
        lines = []
        for para in txt.splitlines():
            lines.extend(textwrap.wrap(para, width=width) or [""])
        for ln in lines[:12]:
            col.label(text=ln)
        if len(lines) > 12:
            col.label(text="...")


CLASSES = (APR_SCN_geo, APR_SCN_null, APR_SCN_camera, APR_SCN_light, APR_UI_note)
