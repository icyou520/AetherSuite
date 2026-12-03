"""Unified Aether Starter Rigs & Presets Browser: one-click playable procedural + Aether Sim networks."""

import bpy

from .. import cook
from ..trees import ensure_vertical
from . import panels, util
from .ops import obj_network


def _set_display(node):
    for x in node.id_data.nodes:
        if hasattr(x, "flag_display"):
            x.flag_display = (x == node)

RIGS = (
    ("TERRAIN_VALLEY", "Eroded Terrain & Forest Scatter",
     "Terrain -> Ridged Noise -> Thermal & Hydraulic Erode -> Slope Mask -> Scatter + Biome Shader"),
    ("RBD_SHATTER", "Concrete Material Shatter",
     "Box -> Material Fracture (Concrete) -> Exploded View + Shader Attribute"),
    ("GLASS_IMPACT", "Radial Glass Shatter",
     "Grid -> Solidify -> Material Fracture (Glass Spiderweb) -> Exploded View"),
    ("CIRCUIT_PATHS", "Shortest-Path Circuit Veins",
     "Platonic Solids -> Subdivide -> Shortest Path -> Wire -> Glowing Shader"),
    ("PATH_RIBBON", "Animated Curve Path Deform",
     "Subdivided Bar + Helix Curve -> Path Deform with animated $F slide & twist"),
    ("SCATTER_RELAX", "Relaxed Non-Overlapping Scatter",
     "Sphere -> Scatter -> Attribute Adjust (pscale) -> Point Relax -> Copy to Points"),
    ("CLOTH_PIN_SIM", "Procedural Pinned Cloth Sim",
     "Grid -> Attribute Adjust (Gradient) -> Sim Mask Export (pin) -> Dynamics Network (Aether Cloth)"),
)


def _new_geo(title):
    obj_tree = obj_network()
    geo_n = obj_tree.nodes.new("APR_SCN_geo")
    geo_n.label = title
    geo_n.location = (len(obj_tree.nodes) * 240.0, 0.0)
    geo_n.flag_display = True
    geo_net = geo_n.child
    ensure_vertical(geo_net)
    return obj_tree, geo_n, geo_net


def _link(tree, src, dst, in_idx=0):
    tree.links.new(src.outputs[0], dst.inputs[in_idx])


def build_rig(rig_id):
    """Instantiate one of the built-in starter rigs; returns (obj_geo_node, geo_tree, display_node)."""
    if rig_id == "TERRAIN_VALLEY":
        _, geo_n, t = _new_geo("Terrain Valley")
        hf = t.nodes.new("APR_GEO_terrain")
        hf.size_x, hf.size_y, hf.res_x, hf.res_y = 24.0, 24.0, 56, 56
        hf.location = (0, 600)

        nz = t.nodes.new("APR_GEO_terrain_noise")
        nz.noise_type, nz.amplitude, nz.frequency, nz.octaves = "RIDGED", 6.5, 0.11, 5
        nz.location = (0, 440)
        _link(t, hf, nz)

        er = t.nodes.new("APR_GEO_terrain_erode")
        er.iterations, er.hydro_rate, er.thermal_rate = 18, 0.45, 0.25
        er.location = (0, 280)
        _link(t, nz, er)

        conv = t.nodes.new("APR_GEO_terrain_convert")
        conv.add_skirt, conv.base_height, conv.color_mode = True, -1.5, "TERRAIN"
        conv.location = (-160, 100)
        _link(t, er, conv)

        sh = t.nodes.new("APR_GEO_shaderattrib")
        sh.mat_name, sh.color_attr, sh.roughness_attr = "APR_Terrain_Mat", "Cd", "flow"
        sh.location = (-160, -60)
        _link(t, conv, sh)

        msk = t.nodes.new("APR_GEO_terrain_mask")
        msk.feature, msk.min_val, msk.max_val = "SLOPE", 0.0, 28.0
        msk.location = (180, 100)
        _link(t, er, msk)

        sc = t.nodes.new("APR_GEO_terrain_scatter")
        sc.count, sc.min_spacing, sc.pscale_min, sc.pscale_max = 120, 0.85, 0.22, 0.48
        sc.location = (180, -60)
        _link(t, msk, sc)

        tree_shape = t.nodes.new("APR_GEO_platonic")
        tree_shape.solid, tree_shape.radius = "OCTAHEDRON", 0.45
        tree_shape.location = (380, -60)

        ctp = t.nodes.new("APR_GEO_copytopoints")
        ctp.location = (220, -220)
        _link(t, tree_shape, ctp, 0)
        _link(t, sc, ctp, 1)

        mrg = t.nodes.new("APR_GEO_merge")
        mrg.location = (0, -380)
        _link(t, sh, mrg, 0)
        _link(t, ctp, mrg, 0)
        _set_display(mrg)
        return geo_n, t, mrg

    if rig_id == "RBD_SHATTER":
        _, geo_n, t = _new_geo("Concrete Shatter")
        bx = t.nodes.new("APR_GEO_box")
        bx.size = (2.0, 2.0, 2.0)
        bx.location = (0, 420)

        fr = t.nodes.new("APR_GEO_materialfracture")
        fr.material_type, fr.pieces, fr.interior_noise = "CONCRETE", 14, 0.04
        fr.location = (0, 240)
        _link(t, bx, fr)

        ex = t.nodes.new("APR_GEO_explodedview")
        ex.uniform_scale = 0.45
        ex.location = (0, 60)
        _link(t, fr, ex)

        col = t.nodes.new("APR_GEO_color")
        col.mode = "RANDOM"
        col.elem = "prim"
        col.location = (0, -100)
        _link(t, ex, col)

        sh = t.nodes.new("APR_GEO_shaderattrib")
        sh.mat_name, sh.color_attr = "APR_Concrete_Shatter", "Cd"
        sh.location = (0, -260)
        _link(t, col, sh)
        _set_display(sh)
        return geo_n, t, sh

    if rig_id == "GLASS_IMPACT":
        _, geo_n, t = _new_geo("Glass Impact")
        gr = t.nodes.new("APR_GEO_grid")
        gr.size = (3.0, 3.0)
        gr.rows, gr.columns = 2, 2
        gr.location = (0, 440)

        sol = t.nodes.new("APR_GEO_solidify")
        sol.thickness = 0.08
        sol.location = (0, 280)
        _link(t, gr, sol)

        fr = t.nodes.new("APR_GEO_materialfracture")
        fr.material_type, fr.pieces, fr.concentric_rings = "GLASS", 12, 3
        fr.location = (0, 100)
        _link(t, sol, fr)

        ex = t.nodes.new("APR_GEO_explodedview")
        ex.uniform_scale = 0.35
        ex.location = (0, -80)
        _link(t, fr, ex)
        _set_display(ex)
        return geo_n, t, ex

    if rig_id == "CIRCUIT_PATHS":
        _, geo_n, t = _new_geo("Circuit Veins")
        pl = t.nodes.new("APR_GEO_platonic")
        pl.solid, pl.radius = "ICOSAHEDRON", 1.5
        pl.location = (0, 460)

        sub = t.nodes.new("APR_GEO_subdivide")
        sub.depth = 2
        sub.location = (0, 300)
        _link(t, pl, sub)

        sp = t.nodes.new("APR_GEO_shortestpath")
        sp.auto_count, sp.cost_mode, sp.noise_weight = 12, "NOISE", 0.8
        sp.location = (0, 140)
        _link(t, sub, sp)

        pw = t.nodes.new("APR_GEO_wire")
        pw.radius = 0.035
        pw.location = (0, -20)
        _link(t, sp, pw)

        sh = t.nodes.new("APR_GEO_shaderattrib")
        sh.mat_name, sh.color_attr, sh.emission_attr, sh.emission_strength = "APR_Circuit_Glow", "cost", "cost", 3.0
        sh.location = (0, -180)
        _link(t, pw, sh)
        _set_display(sh)
        return geo_n, t, sh

    if rig_id == "PATH_RIBBON":
        _, geo_n, t = _new_geo("Path Deform Ribbon")
        bx = t.nodes.new("APR_GEO_box")
        bx.size = (3.5, 0.35, 0.12)
        bx.use_divisions = True
        bx.divisions = (24, 2, 1)
        bx.location = (-160, 260)

        cv = t.nodes.new("APR_GEO_curve")
        cv.shape, cv.points, cv.radius, cv.height, cv.turns = "HELIX", 64, 1.5, 3.0, 2.0
        cv.location = (160, 260)

        pd = t.nodes.new("APR_GEO_pathdeform")
        pd.axis, pd.twist, pd.fit_curve = "X", 180.0, True
        pd.location = (0, 60)
        _link(t, bx, pd, 0)
        _link(t, cv, pd, 1)
        _set_display(pd)
        return geo_n, t, pd

    if rig_id == "SCATTER_RELAX":
        _, geo_n, t = _new_geo("Relaxed Scatter")
        sph = t.nodes.new("APR_GEO_sphere")
        sph.radius = (1.6, 1.6, 1.6)
        sph.location = (0, 480)

        sc = t.nodes.new("APR_GEO_scatter")
        sc.count = 80
        sc.location = (0, 320)
        _link(t, sph, sc)

        adj = t.nodes.new("APR_GEO_attribadjust")
        adj.attr_name, adj.pattern, adj.min_val, adj.max_val = "pscale", "RANDOM", 0.12, 0.28
        adj.location = (0, 160)
        _link(t, sc, adj)

        rel = t.nodes.new("APR_GEO_pointrelax")
        rel.iterations, rel.use_pscale, rel.project_surface = 15, True, True
        rel.location = (0, 0)
        _link(t, adj, rel, 0)
        _link(t, sph, rel, 1)

        inst = t.nodes.new("APR_GEO_platonic")
        inst.solid, inst.radius = "DODECAHEDRON", 0.9
        inst.location = (-240, 0)

        ctp = t.nodes.new("APR_GEO_copytopoints")
        ctp.location = (0, -180)
        _link(t, inst, ctp, 0)
        _link(t, rel, ctp, 1)
        _set_display(ctp)
        return geo_n, t, ctp

    # CLOTH_PIN_SIM
    _, geo_n, t = _new_geo("Pinned Cloth Sim")
    gr = t.nodes.new("APR_GEO_grid")
    gr.size = (3.0, 3.0)
    gr.rows, gr.columns = 20, 20
    gr.center = (0.0, 0.0, 2.2)
    gr.location = (0, 440)

    adj = t.nodes.new("APR_GEO_attribadjust")
    adj.attr_name, adj.pattern, adj.grad_axis, adj.min_val, adj.max_val = "mask", "GRADIENT", "X", 0.0, 1.0
    adj.location = (0, 280)
    _link(t, gr, adj)

    sm = t.nodes.new("APR_GEO_simmask")
    sm.src_attr, sm.low, sm.high, sm.mask_role, sm.preview_cd = "mask", 0.88, 1.0, "pin", True
    sm.location = (0, 120)
    _link(t, adj, sm)

    dyn_net = t.nodes.new("APR_GEO_dynnet")
    dyn_net.location = (0, -80)
    _link(t, sm, dyn_net, 0)
    if dyn_net.child is not None:
        dt = dyn_net.child
        sim_ob = dt.nodes.new("APR_DYN_object")
        sim_ob.source = "INPUT1"
        sim_ob.pin_group = "pin"
        sim_ob.location = (0, 220)
        try:
            solv = dt.nodes.new("APR_DYN_aether_cloth")
        except RuntimeError:
            solv = dt.nodes.new("APR_DYN_cloth")
        solv.location = (0, 40)
        _link(dt, sim_ob, solv, 0)
        _set_display(solv)

    _set_display(sm)
    return geo_n, t, sm


class APR_OT_build_rig(bpy.types.Operator):
    """Build a playable starter procedural or Aether Sim rig in a new Geometry object"""
    bl_idname = "aether_procedural.build_rig"
    bl_label = "Build Starter Rig"
    bl_options = {"UNDO"}
    rig_id: bpy.props.StringProperty(default="TERRAIN_VALLEY", description="Identifier of the starter rig template to create")

    @classmethod
    def description(cls, context, properties):
        rid = getattr(properties, "rig_id", "")
        for k, title, desc in RIGS:
            if k == rid:
                return f"{title}\n{desc}"
        return cls.__doc__ or ""

    def execute(self, context):
        geo_n, geo_tree, _dn = build_rig(self.rig_id)
        sp, _ = panels.active_network(context)
        if sp is not None:
            try:
                sp.path.start(geo_n.id_data)
                sp.path.append(geo_tree, node=geo_n)
            except Exception:
                try:
                    sp.node_tree = geo_tree
                except Exception:
                    pass
        cook.schedule(geo_tree)
        self.report({"INFO"}, f"Built starter rig: {geo_n.label}")
        return {"FINISHED"}


class APR_MT_starter_rigs(bpy.types.Menu):
    """One-click playable procedural and Aether Sim starter rigs"""
    bl_idname = "APR_MT_starter_rigs"
    bl_label = "Aether Starter Rigs"

    def draw(self, context):
        lay = self.layout
        for rid, title, _desc in RIGS:
            lay.operator("aether_procedural.build_rig", text=title, icon="PRESET").rig_id = rid


class APR_PT_starter_rigs(bpy.types.Panel):
    """Browse and spawn one-click procedural and Aether Sim starter rigs"""
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Tool"
    bl_label = "Aether Starter Rigs"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 4

    @classmethod
    def poll(cls, context):
        return panels.active_network(context)[1] is not None

    def draw(self, context):
        col = self.layout.column(align=True)
        for rid, title, _desc in RIGS:
            col.operator("aether_procedural.build_rig", text=title, icon="PRESET").rig_id = rid


CLASSES = (
    APR_OT_build_rig,
    APR_MT_starter_rigs,
    APR_PT_starter_rigs,
)
