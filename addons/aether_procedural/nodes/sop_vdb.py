"""VDB Volume SOPs: VDB from Polygons, VDB Smooth, VDB Reshape, VDB Combine, Convert VDB,
Points from Volume, Volume Wrangle."""

import bpy
import numpy as np

from .. import cook as C
from .. import params as PR
from .. import vdb as VDB
from .. import ax_script as AX
from ..geo import Geo
from ..trees import APR_Node


def _first_vol(g, name=""):
    if g is None or not g.volumes:
        return None
    if name and name in g.volumes:
        return g.volumes[name]
    return next(iter(g.volumes.values()))


class APR_SOP_vdbfrompolygons(APR_Node, bpy.types.Node):
    """Convert polygons into a sparse OpenVDB SDF or Fog volume"""
    bl_idname = "APR_SOP_vdbfrompolygons"
    bl_label = "VDB from Polygons"
    bl_icon = "OUTLINER_OB_VOLUME"
    CATEGORY = "Volume"
    PARAMS = ("voxel_size", "kind", "vdb_name", "half_width")
    voxel_size: PR.F("Voxel Size", 0.08, min=0.005, smax=1.0, desc="World-space size of each VDB voxel (smaller = higher resolution, heavier memory)")
    kind: PR.E("Volume Type", [("SDF", "Distance VDB (SDF)", ""), ("FOG", "Fog VDB (Density)", "")], desc="Signed Distance Field (for modeling/booleans) or 0..1 Fog Density volume")
    vdb_name: PR.S("VDB Name", "surface", desc="Name assigned to the output VDB grid (e.g. 'surface' or 'density')")
    half_width: PR.F("Exterior Band (Voxels)", 3.0, min=1.5, smax=10.0, desc="Narrow-band thickness in voxels stored around the SDF surface")

    @classmethod
    def available(cls):
        return VDB.available()

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.nprims:
            return Geo()
        nm = p["vdb_name"].strip() or ("surface" if p["kind"] == "SDF" else "density")
        vol = VDB.from_polygons(g, p["voxel_size"], p["half_width"], p["kind"], nm)
        out = Geo()
        out.volumes[nm] = vol
        return out


class APR_SOP_vdbsmooth(APR_Node, bpy.types.Node):
    """Smooth a VDB volume (SDF or Fog)"""
    bl_idname = "APR_SOP_vdbsmooth"
    bl_label = "VDB Smooth"
    bl_icon = "SMOOTHCURVE"
    CATEGORY = "Volume"
    PARAMS = ("vdb_name", "iterations", "strength")
    vdb_name: PR.S("VDB Name", "", desc="Empty = smooth all VDBs")
    iterations: PR.I("Iterations", 3, min=1, max=50, desc="Number of smoothing filter passes")
    strength: PR.F("Strength", 0.5, min=0.0, max=1.0, desc="Blend weight per smoothing pass")

    @classmethod
    def available(cls):
        return VDB.available()

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        nm = p["vdb_name"].strip()
        for k, v in list(g.volumes.items()):
            if not nm or k == nm:
                g.volumes[k] = VDB.smooth(v, p["iterations"], p["strength"])
        return g


class APR_SOP_vdbreshape(APR_Node, bpy.types.Node):
    """Dilate, erode, close, or open an SDF VDB volume"""
    bl_idname = "APR_SOP_vdbreshape"
    bl_label = "VDB Reshape"
    bl_icon = "MOD_DISPLACE"
    CATEGORY = "Volume"
    PARAMS = ("vdb_name", "operation", "offset")
    vdb_name: PR.S("VDB Name", "", desc="Specific VDB grid name to reshape (empty = all grids)")
    operation: PR.E("Operation", [("DILATE", "Dilate (Expand)", ""), ("ERODE", "Erode (Shrink)", ""),
                                  ("CLOSE", "Close (Fill Gaps)", ""), ("OPEN", "Open (Remove Spikes)", "")], desc="Morphological SDF operation to expand, shrink, bridge gaps, or remove thin spikes")
    offset: PR.F("Offset", 0.08, min=0.0, smax=2.0, desc="World-space distance to expand or erode the surface")

    @classmethod
    def available(cls):
        return VDB.available()

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        nm = p["vdb_name"].strip()
        for k, v in list(g.volumes.items()):
            if not nm or k == nm:
                g.volumes[k] = VDB.reshape(v, p["operation"], p["offset"])
        return g


class APR_SOP_vdbcombine(APR_Node, bpy.types.Node):
    """Combine two VDBs: SDF Union, Intersect, Difference, Smooth Union, Add, Multiply"""
    bl_idname = "APR_SOP_vdbcombine"
    bl_label = "VDB Combine"
    bl_icon = "MOD_BOOLEAN"
    CATEGORY = "Volume"
    INPUTS = ("VDB A", "VDB B")
    PARAMS = ("operation", "blend")
    operation: PR.E("Operation", [
        ("UNION", "SDF Union", ""),
        ("SMOOTH_UNION", "SDF Smooth Union", "Organic metaball-style smooth blend"),
        ("INTERSECT", "SDF Intersect", ""),
        ("DIFFERENCE", "SDF Difference (A - B)", ""),
        ("ADD", "Add", ""),
        ("MULTIPLY", "Multiply", ""),
    ], desc="Boolean or arithmetic operation combining VDB A and VDB B")
    blend: PR.F("Smooth Radius", 0.15, min=0.001, smax=2.0, desc="Fillet/blending radius in meters for SDF Smooth Union")

    @classmethod
    def available(cls):
        return VDB.available()

    def parm_visible(self, name):
        return self.operation == "SMOOTH_UNION" if name == "blend" else True

    def cook(self, ctx, ins, p):
        va = _first_vol(ins[0])
        vb = _first_vol(ins[1])
        if va is None:
            return ins[1] if ins[1] is not None else Geo()
        if vb is None:
            return ins[0]
        res = VDB.combine(va, vb, p["operation"], p["blend"])
        out = Geo()
        out.volumes[res.name] = res
        return out


class APR_SOP_convertvdb(APR_Node, bpy.types.Node):
    """Convert VDB volume(s) back to clean polygons"""
    bl_idname = "APR_SOP_convertvdb"
    bl_label = "Convert VDB"
    bl_icon = "MESH_DATA"
    CATEGORY = "Volume"
    PARAMS = ("isovalue", "adaptivity", "keep_vdb")
    isovalue: PR.F("Isovalue", 0.0, smin=-0.5, smax=0.5, desc="Voxel value threshold where the polygon surface is extracted (0 = exact SDF surface)")
    adaptivity: PR.F("Adaptivity", 0.0, min=0.0, max=1.0, desc="Simplify flat regions with fewer polygons (0 = uniform voxels, 1 = maximum reduction)")
    keep_vdb: PR.B("Keep VDB", False, desc="Keep the original VDB volume attached alongside the converted polygons")

    @classmethod
    def available(cls):
        return VDB.available()

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.volumes:
            return g
        parts = [v.to_polygons(p["isovalue"], p["adaptivity"]) for v in g.volumes.values()]
        out = Geo.merge(parts)
        if p["keep_vdb"]:
            out.volumes = dict(g.volumes)
        return out


class APR_SOP_pointsfromvolume(APR_Node, bpy.types.Node):
    """Fill a mesh or VDB volume's interior with evenly spaced or jittered points"""
    bl_idname = "APR_SOP_pointsfromvolume"
    bl_label = "Points from Volume"
    bl_icon = "OUTLINER_OB_POINTCLOUD"
    CATEGORY = "Volume"
    PARAMS = ("spacing", "jitter", "seed", "iso")
    spacing: PR.F("Point Separation", 0.12, min=0.005, smax=1.0, desc="Grid spacing between generated interior points")
    jitter: PR.F("Jitter Scale", 0.2, min=0.0, max=1.0, desc="Random offset fraction per point to break up regular grid alignment")
    seed: PR.I("Seed", 0, desc="Random seed for point jitter")
    iso: PR.F("Iso Threshold", 0.0, desc="Volume threshold defining inside vs outside (points spawn where SDF <= iso or Fog > iso)")

    @classmethod
    def available(cls):
        return VDB.available()

    def cook(self, ctx, ins, p):
        g = ins.first()
        vol = _first_vol(g)
        if vol is None:
            if not g.nprims:
                return Geo()
            vol = VDB.from_polygons(g, voxel_size=max(p["spacing"] * 0.6, 0.01))
        return VDB.points_from_volume(vol, p["spacing"], p["jitter"], p["seed"], p["iso"])


class APR_SOP_volumewrangle(APR_Node, bpy.types.Node):
    """Run Aether Script over every voxel of a VDB volume (@P, @surface / @density, ch(), noise)"""
    bl_idname = "APR_SOP_volumewrangle"
    bl_label = "Volume Wrangle"
    bl_icon = "SCRIPT"
    CATEGORY = "Volume"
    INPUTS = ("Volume", "Input 2")
    PARAMS = ("vdb_name", "snippet")
    vdb_name: PR.S("VDB Name", "", desc="Empty = first VDB volume")
    snippet: PR.S("Aether Script", "@surface += (noise(@P * 3.0) - 0.5) * 0.15;", desc="Aether Script evaluated per voxel; read/write @surface or @density using @P, noise(), ch(), etc.")

    @classmethod
    def available(cls):
        return VDB.available()

    def is_time_dependent(self, p):
        return super().is_time_dependent(p) or any(t in p["snippet"] for t in ("@Frame", "@Time", "$F", "$T"))

    def cook(self, ctx, ins, p):
        g = ins.first().copy()
        vol = _first_vol(g, p["vdb_name"].strip())
        if vol is None:
            return g
        arr, lo = vol.to_dense(pad=1)
        if not arr.size:
            return g
        nx, ny, nz = arr.shape
        vs = vol.voxel_size
        xs = (np.arange(lo[0], lo[0] + nx, dtype=np.float32)) * vs
        ys = (np.arange(lo[1], lo[1] + ny, dtype=np.float32)) * vs
        zs = (np.arange(lo[2], lo[2] + nz, dtype=np.float32)) * vs
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        vg = Geo(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
        vg.point[vol.name] = arr.ravel().copy()
        vg.point["voxelsize"] = np.full(vg.npoints, vs, np.float32)
        res, _R = AX.run_snippet(p["snippet"], vg, "point", [vg, ins[1], None, None], self, ctx, None)
        out_arr = res.point[vol.name].reshape(arr.shape).astype(np.float32)
        bg = float(vol.grid.background)
        if vol.kind == "SDF":
            out_arr = np.clip(out_arr, -bg, bg)
        g.volumes[vol.name] = VDB.Volume.from_dense(out_arr, lo, vs, bg, name=vol.name, kind=vol.kind)
        return g


CLASSES = (
    APR_SOP_vdbfrompolygons, APR_SOP_vdbsmooth, APR_SOP_vdbreshape, APR_SOP_vdbcombine,
    APR_SOP_convertvdb, APR_SOP_pointsfromvolume, APR_SOP_volumewrangle,
)
