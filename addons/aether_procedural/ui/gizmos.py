"""Interactive 3D Viewport Gizmos for the active geometry/scene node: Translate arrows, Rotate rings, and Scale handles."""

import math

import bpy
from mathutils import Matrix, Vector

from .. import cook
from . import panels

# Map geometry/scene bl_idname -> vector3 translation property
GIZMO_PROPS = {
    "APR_GEO_transform": "translate",
    "APR_GEO_copytransform": "translate",
    "APR_GEO_clip": "origin",
    "APR_GEO_mirror": "origin",
    "APR_GEO_bend": "origin",
    "APR_GEO_twist": "origin",
    "APR_GEO_materialfracture": "impact_point",
    "APR_GEO_box": "center",
    "APR_GEO_platonic": "center",
    "APR_GEO_sphere": "center",
    "APR_GEO_grid": "center",
    "APR_GEO_tube": "center",
    "APR_GEO_torus": "center",
    "APR_GEO_metaball": "center",
    "APR_SCN_geo": "translate",
    "APR_SCN_null": "translate",
    "APR_SCN_camera": "translate",
    "APR_SCN_light": "translate",
}

# Map geometry/scene bl_idname -> vector3 Euler rotation (degrees) property
GIZMO_ROT_PROPS = {
    "APR_GEO_transform": "rotate",
    "APR_GEO_copytransform": "rotate",
    "APR_SCN_geo": "rotate",
    "APR_SCN_null": "rotate",
    "APR_SCN_camera": "rotate",
    "APR_SCN_light": "rotate",
}

# Map geometry/scene bl_idname -> vector3 scale/size property
GIZMO_SCALE_PROPS = {
    "APR_GEO_transform": "scale",
    "APR_GEO_copytransform": "scale",
    "APR_GEO_box": "size",
    "APR_GEO_sphere": "radius",
    "APR_SCN_geo": "scale",
    "APR_SCN_null": "scale",
}


def _active_target(context):
    """Return (node, trans_prop, rot_prop, scale_prop, world_matrix) for the active spatial node."""
    sc = getattr(context, "scene", None)
    if sc is not None and not getattr(sc, "apr_show_gizmos", True):
        return None, None, None, None, None
    _, tree = panels.active_network(context)
    if tree is None:
        return None, None, None, None, None
    n = tree.nodes.active
    if n is None:
        return None, None, None, None, None
    tprop = GIZMO_PROPS.get(n.bl_idname)
    rprop = GIZMO_ROT_PROPS.get(n.bl_idname)
    sprop = GIZMO_SCALE_PROPS.get(n.bl_idname)
    if tprop and not hasattr(n, tprop):
        tprop = None
    if rprop and not hasattr(n, rprop):
        rprop = None
    if sprop and not hasattr(n, sprop):
        sprop = None
    if not (tprop or rprop or sprop):
        return None, None, None, None, None
    # Enclosing scene world matrix so node-local handles align with the viewport object
    M = Matrix.Identity(4)
    if tree.apr_context != "SCENE":
        p = cook.parent_node(tree)
        for _ in range(8):
            if p is None:
                break
            if p.bl_idname == "APR_SCN_geo":
                ob = getattr(p, "out_object", None)
                if ob is not None:
                    try:
                        M = ob.matrix_world.copy()
                    except ReferenceError:
                        pass
                break
            p = cook.parent_node(p.id_data)
    return n, tprop, rprop, sprop, M


class APR_GGT_node_gizmo(bpy.types.GizmoGroup):
    """Interactive 3D Translate, Rotate, and Scale viewport handles bound to the active geometry/scene node"""
    bl_idname = "APR_GGT_node_gizmo"
    bl_label = "Aether Procedural Gizmo"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return _active_target(context)[0] is not None

    def setup(self, context):
        axes = (
            (0, (1.0, 0.22, 0.22), (1.0, 0.55, 0.55), Matrix.Rotation(math.pi * 0.5, 4, "Y")),
            (1, (0.22, 0.88, 0.28), (0.55, 1.0, 0.60), Matrix.Rotation(-math.pi * 0.5, 4, "X")),
            (2, (0.24, 0.55, 1.0), (0.55, 0.78, 1.0), Matrix.Identity(4)),
        )
        self._arrows = []
        self._dials = []
        self._scales = []

        for ax, col, hi, rot in axes:
            # 1. Translate arrows
            gz = self.gizmos.new("GIZMO_GT_arrow_3d")
            gz.color, gz.alpha = col, 0.85
            gz.color_highlight, gz.alpha_highlight = hi, 1.0
            gz.length = 1.15
            gz.scale_basis = 0.85
            gz.use_draw_modal = True

            def _make_t(axis_idx):
                def _get():
                    n, tp, _, _, _ = _active_target(bpy.context)
                    return float(getattr(n, tp)[axis_idx]) if (n and tp) else 0.0

                def _set(val):
                    n, tp, _, _, _ = _active_target(bpy.context)
                    if n and tp:
                        v = list(getattr(n, tp))
                        v[axis_idx] = float(val)
                        setattr(n, tp, tuple(v))

                return _get, _set

            gfn, sfn = _make_t(ax)
            gz.target_set_handler("offset", get=gfn, set=sfn)
            self._arrows.append((ax, rot, gz))

            # 2. Rotate rings
            dl = self.gizmos.new("GIZMO_GT_dial_3d")
            dl.color, dl.alpha = col, 0.75
            dl.color_highlight, dl.alpha_highlight = hi, 1.0
            dl.line_width = 2.0
            dl.scale_basis = 0.95
            dl.use_draw_modal = True

            def _make_r(axis_idx):
                def _get():
                    n, _, rp, _, _ = _active_target(bpy.context)
                    return math.radians(float(getattr(n, rp)[axis_idx])) if (n and rp) else 0.0

                def _set(val):
                    n, _, rp, _, _ = _active_target(bpy.context)
                    if n and rp:
                        v = list(getattr(n, rp))
                        v[axis_idx] = math.degrees(float(val))
                        setattr(n, rp, tuple(v))

                return _get, _set

            rg, rs = _make_r(ax)
            dl.target_set_handler("offset", get=rg, set=rs)
            self._dials.append((ax, rot, dl))

            # 3. Scale box-tip arrows
            scz = self.gizmos.new("GIZMO_GT_arrow_3d")
            scz.draw_style = "BOX"
            scz.color, scz.alpha = col, 0.80
            scz.color_highlight, scz.alpha_highlight = hi, 1.0
            scz.length = 0.85
            scz.scale_basis = 0.75
            scz.use_draw_modal = True

            def _make_s(axis_idx):
                def _get():
                    n, _, _, sp, _ = _active_target(bpy.context)
                    if not (n and sp):
                        return 1.0
                    val = getattr(n, sp)
                    return float(val[axis_idx]) if hasattr(val, "__len__") else float(val)

                def _set(val):
                    n, _, _, sp, _ = _active_target(bpy.context)
                    if not (n and sp):
                        return
                    cur = getattr(n, sp)
                    if hasattr(cur, "__len__"):
                        v = list(cur)
                        v[axis_idx] = max(0.01, float(val))
                        setattr(n, sp, tuple(v))
                    else:
                        setattr(n, sp, max(0.01, float(val)))

                return _get, _set

            sg, ss = _make_s(ax)
            scz.target_set_handler("offset", get=sg, set=ss)
            self._scales.append((ax, rot, scz))

    def refresh(self, context):
        n, tp, rp, sp, M = _active_target(context)
        if n is None:
            return
        mode = getattr(context.scene, "apr_gizmo_mode", "TRANSLATE")
        show_t = tp is not None and mode in ("TRANSLATE", "ALL")
        show_r = rp is not None and mode in ("ROTATE", "ALL")
        show_s = sp is not None and mode in ("SCALE", "ALL")

        v = Vector(getattr(n, tp)) if tp is not None else Vector((0.0, 0.0, 0.0))
        rot_only = M.to_3x3().normalized().to_4x4()
        base_pos = M.translation
        center_pos = base_pos + (rot_only @ v)

        for ax, axis_rot, gz in self._arrows:
            gz.hide = not show_t
            if show_t:
                other = v.copy()
                other[ax] = 0.0
                pos = base_pos + (rot_only @ other)
                gz.matrix_basis = Matrix.Translation(pos) @ rot_only @ axis_rot

        for ax, axis_rot, dl in self._dials:
            dl.hide = not show_r
            if show_r:
                dl.matrix_basis = Matrix.Translation(center_pos) @ rot_only @ axis_rot

        for ax, axis_rot, scz in self._scales:
            scz.hide = not show_s
            if show_s:
                scz.matrix_basis = Matrix.Translation(center_pos) @ rot_only @ axis_rot


CLASSES = (APR_GGT_node_gizmo,)


def register():
    bpy.types.Scene.apr_show_gizmos = bpy.props.BoolProperty(
        name="3D Handles", default=True, description="Show interactive 3D gizmos for the active geometry/scene node"
    )
    bpy.types.Scene.apr_gizmo_mode = bpy.props.EnumProperty(
        name="Gizmo Mode",
        description="Active 3D viewport gizmo handle mode (Translate, Rotate, Scale, or All)",
        items=[
            ("TRANSLATE", "Move", "Show 3-axis translation arrows"),
            ("ROTATE", "Rotate", "Show 3-axis rotation rings"),
            ("SCALE", "Scale", "Show 3-axis scale/size handles"),
            ("ALL", "All", "Show Translate, Rotate, and Scale handles simultaneously"),
        ],
        default="TRANSLATE",
    )


def unregister():
    for attr in ("apr_show_gizmos", "apr_gizmo_mode"):
        try:
            delattr(bpy.types.Scene, attr)
        except AttributeError:
            pass
