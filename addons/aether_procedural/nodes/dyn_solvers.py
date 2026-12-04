"""Dynamics solver nodes: every Aether simulator plus Blender's built-in Rigid Body, Cloth, Particles and Fluid.
Each solve() sets the solver up on the job's temporary scene and returns the objects to sample per frame."""

import importlib
import importlib.util
import json
import os
import shutil
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .. import cook as C
from .. import meshio
from .. import params as PR
from ..geo import Geo
from ..trees import APR_Node
from .dyn import DATA, _enable_addon, material_map

BUSY_MSG = "That add-on is already baking: let it finish first"


def _set(obj, attr, value):
    try:
        setattr(obj, attr, value)
        return True
    except (TypeError, AttributeError, ValueError):
        return False


def _role(objs, *roles):
    return [o for o in objs if o.role in roles]


def _field(item, o, mode_attr="field_mode", layer_attr="field_layer"):
    if o.field_mode == "NONE" or not o.field_layer:
        return
    _set(item, layer_attr, o.field_layer)
    if mode_attr:
        _set(item, mode_attr, o.field_mode)


def _name_outputs(outs, objs, prefix=""):
    for ob in outs:
        for o in objs:
            if ob.name == prefix + o.ob.name or ob.name.endswith(o.ob.name):
                ob["apr_simname"] = o.name
                break
    return outs


def _drop_bake_folder(path, t0):
    """Remove an add-on bake folder this job just produced (bake_<timestamp> created after t0)."""
    if not path:
        return
    path = bpy.path.abspath(path)
    if os.path.isdir(path) and os.path.basename(path.rstrip("/")).startswith("bake_") \
            and os.path.getmtime(path) >= t0 - 1:
        shutil.rmtree(path, ignore_errors=True)


def _mesh_points(e, dg):
    """Points of the original mesh (add-ons rewrite it per frame; the evaluated one may only hold instances)."""
    me = e.original.data
    if me is None or not hasattr(me, "vertices"):
        return None
    return meshio.from_mesh(me).transform(np.array(e.matrix_world))


class _Solver(APR_Node):
    CONTEXTS = ("DYN",)
    SOCKET = DATA
    INPUTS = ("Objects",)
    MULTI = True
    OUTPUTS = ("Output",)
    CATEGORY = "Aether Solvers"
    ADDON = None

    @classmethod
    def available(cls):
        return cls.ADDON is None or importlib.util.find_spec(cls.ADDON) is not None

    def solve(self, job, objs, p):
        raise NotImplementedError

    def after(self, job):
        pass

    def draw_extra(self, layout, context):
        if not self.available():
            layout.label(text=f"Add-on '{self.ADDON}' is not installed", icon="ERROR")

    def addon(self, sub="bake"):
        _enable_addon(self.ADDON)
        mod = importlib.import_module(f"{self.ADDON}.{sub}") if sub else importlib.import_module(self.ADDON)
        if sub == "bake" and hasattr(mod, "busy") and mod.busy():
            raise C.NodeError(BUSY_MSG)
        return mod



# --------------------------------------------------------------------- Aether Cloth
class APR_DYN_aether_cloth(_Solver, bpy.types.Node):
    """Aether Cloth: fabric solver with tearing, wind and collisions"""
    bl_idname = "APR_DYN_aether_cloth"
    bl_label = "Aether Cloth Solver"
    bl_icon = "MOD_CLOTH"
    ADDON = "aether_cloth"
    PARAMS = ("fabric", "substeps", "iterations", "gravity", "damping", "self_collision", "use_tear",
              ("Ground", ("use_ground", "ground_height")))
    fabric: PR.E("Fabric", ["SILK", "COTTON", "DENIM", "LEATHER", "RUBBER", "PAPER", "PLASTIC", "CUSTOM"], "COTTON", desc="Cloth material preset controlling stretch, bend, and mass")
    substeps: PR.I("Substeps", 8, min=1, max=64, desc="Physics substeps per frame (more = stabler fast motion and stiffer fabric)")
    iterations: PR.I("Iterations", 10, min=1, max=100, desc="XPBD constraint solver iterations per substep (higher = less stretchy)")
    gravity: PR.V("Gravity", (0.0, 0.0, -9.81), subtype="ACCELERATION", desc="Gravity acceleration vector in m/s²")
    damping: PR.F("Damping", 0.2, min=0.0, desc="Velocity damping slowing cloth flutter and oscillation")
    self_collision: PR.B("Self Collision", False, desc="Prevent cloth folds from passing through themselves")
    use_tear: PR.B("Tearing", False, desc="Allow cloth triangles to rip apart when stretched past tear threshold")
    use_ground: PR.B("Ground Plane", True, desc="Enable an infinite flat floor collision plane")
    ground_height: PR.F("Ground Height", 0.0, desc="World Z elevation of the ground collision plane")

    def solve(self, job, objs, p):
        B = self.addon()
        job.extra["t0"] = time.time()
        s = job.tmp.aether_cloth
        s.frame_start, s.frame_end = job.start, job.end
        s.substeps, s.iterations, s.gravity, s.damping = p["substeps"], p["iterations"], p["gravity"], p["damping"]
        s.use_ground, s.ground_height = p["use_ground"], p["ground_height"]
        for o in _role(objs, "BODY"):
            it = s.cloths.add()
            it.object, it.name = o.ob, o.name
            it.fabric = p["fabric"]
            it.pin_group = o.pin_group
            it.self_collision, it.use_tear = p["self_collision"], p["use_tear"]
            it.thickness, it.smooth = 0.0, False
            _field(it, o)
        for o in _role(objs, "COLLIDER"):
            c = s.colliders.add()
            c.object, c.name = o.ob, o.name
        B.simulate(bpy.context)
        job.extra["dir"] = s.cache_dir
        outs = [ob for ob in job.tmp.objects if ob.get("ac_dir")]
        return [(ob, None) for ob in _name_outputs(outs, objs, "AC_")]

    def after(self, job):
        _drop_bake_folder(job.extra.get("dir", ""), job.extra.get("t0", time.time()))


# --------------------------------------------------------------------- Aether Weaver
WEAVER_KINDS = ["CLOTH", "BALLOON", "SOFTBODY", "HAIR", "GRAINS", "RIGID", "FLUID"]
WEAVER_PRESETS = ["NONE", "CLOTH", "BALLOON", "BALLOON_POP", "PILLOW", "JELLY", "WAX", "HAIR", "SAND", "WET_SAND",
                  "CRUMBLE", "BURN", "SHRINK_WRAP", "GOO", "WATER"]


WEAVER_OVERRIDES = ("density", "thickness", "friction", "stretch", "bend", "strut_stiffness", "shape_stiffness",
                    "obj_damping", "viscosity", "surface_tension", "cohesion", "inflation", "radius_var", "mass_scale")
_TRISTATE = [("PRESET", "From Preset", "Keep the preset / Type default"), ("ON", "On", ""), ("OFF", "Off", "")]


class APR_DYN_weaver_material(APR_Node, bpy.types.Node):
    """Per-object Weaver material: Sim Objects wired through this node get its preset and overrides instead of the
    solver's, so cloth, jelly, sand and goo can interact in one Aether Weaver solve"""
    bl_idname = "APR_DYN_weaver_material"
    bl_label = "Weaver Material"
    bl_icon = "MATERIAL"
    CONTEXTS = ("DYN",)
    CATEGORY = "Aether Solvers"
    SOCKET = DATA
    INPUTS = ("Objects",)
    OUTPUTS = ("Output",)
    MULTI = True
    IS_MERGE = True
    IS_WEAVER_MATERIAL = True
    PARAMS = ("preset", "kind",
              ("Overrides (0 = keep preset)", WEAVER_OVERRIDES),
              ("Behaviour", ("self_collision", "tear", "tear_strain")))
    preset: PR.E("Preset", WEAVER_PRESETS, default="CLOTH", desc="Pre-tuned material for these objects (None = use Type)")
    kind: PR.E("Type", WEAVER_KINDS, desc="Weaver constraint type when Preset is None")
    density: PR.F("Density", 0.0, min=0.0, desc="Mass density (cloth: kg/m², volumes: kg/m³); 0 keeps the preset")
    thickness: PR.F("Point Radius", 0.0, min=0.0, desc="Collision radius per particle / grain; 0 keeps the preset")
    friction: PR.F("Friction", 0.0, min=0.0, max=2.0, desc="Contact friction; 0 keeps the preset")
    stretch: PR.F("Stretch Stiffness", 0.0, min=0.0, desc="Edge stretch stiffness (N/m); 0 keeps the preset")
    bend: PR.F("Bend Stiffness", 0.0, min=0.0, desc="Bending stiffness; 0 keeps the preset")
    strut_stiffness: PR.F("Strut Stiffness", 0.0, min=0.0, desc="Soft body internal struts (N/m): lower = wobblier; 0 keeps the preset")
    shape_stiffness: PR.F("Shape Match", 0.0, min=0.0, max=1.0, desc="Pull back toward the rest shape (jelly / rubber); 0 keeps the preset")
    obj_damping: PR.F("Damping", 0.0, min=0.0, desc="Per-object velocity damping; 0 keeps the preset")
    viscosity: PR.F("Viscosity", 0.0, min=0.0, max=1.0, desc="Fluid viscosity; 0 keeps the preset")
    surface_tension: PR.F("Surface Tension", 0.0, min=0.0, desc="Fluid surface tension; 0 keeps the preset")
    cohesion: PR.F("Cohesion", 0.0, min=0.0, max=1.0, desc="Grain clumping (wet sand); 0 keeps the preset")
    inflation: PR.F("Inflation", 0.0, min=0.0, desc="Balloon / pillow pressure; 0 keeps the preset")
    radius_var: PR.F("Size Variation", 0.0, min=0.0, max=0.8, desc="Random grain / droplet size variation; 0 keeps the preset")
    mass_scale: PR.F("Collision Mass Scale", 0.0, min=0.0, desc="How hard these objects push others in contacts; 0 keeps the preset")
    self_collision: PR.E("Self Collision", _TRISTATE, desc="Self collision for these objects")
    tear: PR.E("Tearable", _TRISTATE, desc="Allow edges to tear when overstretched")
    tear_strain: PR.F("Tear at Stretch", 0.0, min=0.0, desc="Stretch at which edges rip; 0 keeps the preset")

    def parm_visible(self, name):
        if name == "kind":
            return self.preset == "NONE"
        if name == "tear_strain":
            return self.tear != "OFF"
        return True


class APR_DYN_aether_weaver(_Solver, bpy.types.Node):
    """Aether Weaver: unified XPBD for cloth, balloons, soft bodies, hair, grains and fluids"""
    bl_idname = "APR_DYN_aether_weaver"
    bl_label = "Aether Weaver Solver"
    bl_icon = "MOD_SOFT"
    ADDON = "aether_weaver"
    PARAMS = ("kind", "preset", "substeps", "iterations", "gravity", "time_scale",
              ("Ground", ("use_ground", "ground_height")))
    kind: PR.E("Type", WEAVER_KINDS, desc="Weaver constraint type (Cloth, Balloon, Softbody, Hair, Grains, Rigid, or Fluid)")
    time_scale: PR.F("Time Scale", 1.0, min=0.05, max=4.0, desc="Simulated time per frame (0.4 = slow motion at 40% speed)")
    preset: PR.E("Preset", WEAVER_PRESETS, desc="Pre-tuned material preset overriding Type and constraint stiffness")
    substeps: PR.I("Substeps", 6, min=1, max=64, desc="Solver substeps per frame (higher = stabler collisions and stiff constraints)")
    iterations: PR.I("Iterations", 12, min=1, max=100, desc="XPBD constraint iterations per substep")
    gravity: PR.V("Gravity", (0.0, 0.0, -9.81), subtype="ACCELERATION", desc="Gravity acceleration vector in m/s²")
    use_ground: PR.B("Ground Plane", True, desc="Enable an infinite flat collision floor")
    ground_height: PR.F("Ground Height", 0.0, desc="World Z elevation of the ground collision plane")

    def solve(self, job, objs, p):
        B = self.addon()
        presets = importlib.import_module(f"{self.ADDON}.presets")
        job.extra["t0"] = time.time()
        s = job.tmp.aether_weaver
        s.frame_start, s.frame_end = job.start, job.end
        s.substeps, s.iterations, s.gravity = p["substeps"], p["iterations"], p["gravity"]
        s.use_ground, s.ground_height = p["use_ground"], p["ground_height"]
        _set(s, "time_scale", p["time_scale"])
        mats = material_map(self, "IS_WEAVER_MATERIAL")
        ctx0 = C.Ctx(job.user_scene, job.start)
        mat_params = {}
        for o in _role(objs, "BODY"):
            m = mats.get(o.node.name)
            mp = None
            if m is not None:
                if m.name not in mat_params:
                    mat_params[m.name] = m.eval_params(ctx0)
                mp = mat_params[m.name]
            src = mp if mp is not None else p
            pre = presets.OBJECT_PRESETS.get(src["preset"]) if src["preset"] != "NONE" else None
            it = s.objects.add()
            it.object, it.name = o.ob, o.name
            it.kind = pre[2] if pre else src["kind"]
            if pre:
                for k, v in pre[3].items():
                    _set(it, k, v)
                mins = pre[6] if len(pre) > 6 else None
                if isinstance(mins, dict):
                    for k, v in mins.items():
                        cur = getattr(s, k, None)
                        if isinstance(cur, (int, float)) and cur < v:
                            _set(s, k, v)
            if mp is not None:
                for k in WEAVER_OVERRIDES:
                    if mp[k] > 0.0:
                        _set(it, k, mp[k])
                if mp["self_collision"] != "PRESET":
                    _set(it, "self_collision", mp["self_collision"] == "ON")
                if mp["tear"] != "PRESET":
                    _set(it, "use_tear", mp["tear"] == "ON")
                if mp["tear_strain"] > 0.0:
                    _set(it, "tear_strain", mp["tear_strain"])
            it.pin_group = o.pin_group
            _set(it, "render_thickness", 0.0)
            _set(it, "smooth", False)
            _field(it, o)
            if any(o.velocity) and not o.animated:
                # Weaver takes start velocity from the object's motion over the first frame (Inherit Motion)
                fps = job.tmp.render.fps / job.tmp.render.fps_base
                o.ob.location = (0.0, 0.0, 0.0)
                o.ob.keyframe_insert("location", frame=job.start)
                o.ob.location = tuple(v * s.time_scale / fps for v in o.velocity)
                o.ob.keyframe_insert("location", frame=job.start + 1)
                o.ob.location = (0.0, 0.0, 0.0)
                _set(it, "inherit_motion", True)
        for o in _role(objs, "COLLIDER"):
            c = s.colliders.add()
            c.object, c.name = o.ob, o.name
        B.simulate(bpy.context)
        job.extra["dir"] = s.cache_dir
        outs = [ob for ob in job.tmp.objects if ob.get("av_dir")]
        return [(ob, None) for ob in _name_outputs(outs, objs, "AV_")]

    def after(self, job):
        _drop_bake_folder(job.extra.get("dir", ""), job.extra.get("t0", time.time()))


# --------------------------------------------------------------------- Aether Softbody
class APR_DYN_aether_softbody(_Solver, bpy.types.Node):
    """Aether Softbody: FEM-style lattice soft bodies (jello, rubber, flesh, foam ...)"""
    bl_idname = "APR_DYN_aether_softbody"
    bl_label = "Aether Softbody Solver"
    bl_icon = "MOD_SOFT"
    ADDON = "aether_softbody"
    PARAMS = ("physical", "quality", "resolution", "gravity", "self_collision", ("Ground", ("use_floor",
                                                                                         "floor_height")))
    physical: PR.E("Material", ["JELLO", "GUMMY", "SILICONE", "RUBBER", "FOAM", "FLESH", "CLAY", "BALLOON"], desc="Softbody elastic material preset")
    quality: PR.E("Quality", ["DRAFT", "STANDARD", "HIGH", "ULTRA"], "STANDARD", desc="Time-stepping accuracy preset")
    resolution: PR.I("Resolution", 10, min=3, max=64, desc="Internal tetrahedral/lattice cage subdivision count")
    gravity: PR.F("Gravity (g)", 1.0, desc="Gravity multiplier relative to Earth gravity (1.0 = -9.81 m/s²)")
    self_collision: PR.B("Self Collision", False, desc="Prevent the softbody mesh from intersecting itself")
    use_floor: PR.B("Ground Plane", True, desc="Enable an infinite collision floor plane")
    floor_height: PR.F("Ground Height", 0.0, desc="World Z elevation of the floor plane")

    def solve(self, job, objs, p):
        B = self.addon()
        s = job.tmp.aether_softbody
        s.quality = p["quality"]
        s.frame_start, s.frame_end = job.start, job.end
        s.gravity, s.self_collision = p["gravity"], p["self_collision"]
        s.use_floor, s.floor_height = p["use_floor"], p["floor_height"]
        bodies = _role(objs, "BODY")
        for o in bodies:
            a = o.ob.aether_soft
            a.role = "SOFT"
            a.physical = p["physical"]
            a.resolution = p["resolution"]
            a.pin_group = o.pin_group
            a.velocity = o.velocity
            _field(a, o)
        for o in _role(objs, "COLLIDER"):
            o.ob.aether_soft.role = "COLLIDER"
        B.simulate(bpy.context)
        job.extra["files"] = [o.ob.get("as_cache", "") for o in bodies]
        return [(o.ob, None) for o in bodies]

    def after(self, job):
        for f in job.extra.get("files", []):
            f = bpy.path.abspath(f) if f else ""
            if f and os.path.basename(f).startswith("APR_dyn_") and f.endswith(".pc2") and os.path.isfile(f):
                os.remove(f)


# --------------------------------------------------------------------- Aether MPM
MPM_MATERIALS = ["JELLY", "RUBBER", "SNOW", "WET_SNOW", "SAND", "WET_SAND", "WATER", "HONEY", "MUD", "TOOTHPASTE",
                 "CLAY", "DOUGH", "SLIME", "METAL", "FOAM", "LAVA", "CHOCOLATE", "WAX", "BRITTLE"]


def _domain(job, objs, pad=0.35):
    d = _role(objs, "DOMAIN")
    if d:
        return d[0].ob, False
    lo, hi = job.bounds(objs, pad)
    lo[2] = min(lo[2], min(float(o.geo.P[:, 2].min()) for o in objs if o.geo.npoints) - 0.05)
    hi[2] = hi[2] + (hi[2] - lo[2]) * 0.25
    return job.box_object(lo, hi, "domain"), True


class APR_DYN_mpm_material(APR_Node, bpy.types.Node):
    """Per-object MPM material: Sim Objects wired through this node get its material, output and melting settings
    instead of the solver's, so snow, jelly, mud and melting solids can share one Aether MPM solve"""
    bl_idname = "APR_DYN_mpm_material"
    bl_label = "MPM Material"
    bl_icon = "MATERIAL"
    CONTEXTS = ("DYN",)
    CATEGORY = "Aether Solvers"
    SOCKET = DATA
    INPUTS = ("Objects",)
    OUTPUTS = ("Output",)
    MULTI = True
    IS_MERGE = True
    IS_MPM_MATERIAL = True
    PARAMS = ("material", "output", "rigid_pieces", "viscosity", "stiffness", "density",
              ("Heat", ("temperature", "melt", "melt_point", "melt_width", "liquid_viscosity", "conductivity",
                        "heat_attribute", "heat_rate")),
              ("Breaking", ("breaks", "damage_strain", "damage_rate")))
    material: PR.E("Material", MPM_MATERIALS, default="SNOW", desc="MPM continuum material model for these objects")
    output: PR.E("Output", ["AUTO", "MESH", "SURFACE", "POINTS"], desc="Output representation for these objects")
    rigid_pieces: PR.B("Rigid Pieces", False, desc="Mesh output: each separate piece keeps its shape and only moves "
                                                   "and turns with the material around it (buttons, eyes, a carrot)")
    viscosity: PR.F("Viscosity Override (Pa·s)", 0.0, min=0.0, smax=50.0, desc="Replace the material's viscosity (0 = material default)")
    stiffness: PR.F("Stiffness (Pa)", 0.0, min=0.0, smax=5.0e6,
                    desc="Young's modulus override (packed snow ~1 MPa holds a tall snowman); 0 keeps the material's. "
                         "Stiffer needs more substeps")
    density: PR.F("Density (kg/m³)", 0.0, min=0.0, smax=10000.0, desc="Mass density override; 0 keeps the material's")
    temperature: PR.F("Start Temperature", -1.0, min=-1.0, max=1.0,
                      desc="0 cold, 0.5 melting point, 1 hot; -1 keeps the material's default")
    melt: PR.E("Melts", _TRISTATE, desc="Solid when cold, liquid above the melting point")
    melt_point: PR.F("Melting Point", 0.5, min=0.0, max=1.0, desc="Temperature where the solid turns liquid")
    melt_width: PR.F("Melt Range", 0.1, min=0.01, max=0.5, desc="Temperature band over which it goes from solid to runny")
    liquid_viscosity: PR.F("Melted Viscosity", 0.0, min=0.0, smax=50.0, desc="Viscosity once melted (0 keeps the material's)")
    conductivity: PR.F("Heat Pickup", 0.0, min=0.0, smax=10.0, desc="How fast it takes on the surrounding temperature (0 keeps the material's)")
    heat_attribute: PR.S("Heat Attribute", desc="Float point attribute (0..1) on the object's geometry, read every "
                                                "frame: material that started near a point is warmed toward its value. "
                                                "Animate it (Use Deforming Geometry on the Sim Object) to sweep a melt "
                                                "front; loose points can carry heat inside the shape")
    heat_rate: PR.F("Heat Rate", 1.0, min=0.0, smax=5.0, desc="How fast the particles take on the Heat Attribute")
    breaks: PR.E("Breaks", _TRISTATE, desc="Cracks under strain and crumbles into loose chunks and rubble")
    damage_strain: PR.F("Crack Strain", 0.01, min=0.001, max=0.5, desc="Stretch where cracks start (smaller = more brittle)")
    damage_rate: PR.F("Crack Speed", 0.2, min=0.01, max=5.0, desc="How quickly cracks grow once started")

    def parm_visible(self, name):
        if name == "rigid_pieces":
            return self.output == "MESH"
        if name in ("melt_point", "melt_width", "liquid_viscosity"):
            return self.melt != "OFF"
        if name == "heat_rate":
            return bool(self.heat_attribute.strip())
        if name in ("damage_strain", "damage_rate"):
            return self.breaks == "ON"
        return True


class APR_DYN_aether_mpm(_Solver, bpy.types.Node):
    """Aether MPM: snow, sand, mud, honey, jelly, metal ... (material point method on the GPU)"""
    bl_idname = "APR_DYN_aether_mpm"
    bl_label = "Aether MPM Solver"
    bl_icon = "MOD_PARTICLES"
    ADDON = "aether_mpm"
    PARAMS = ("material", "output", "resolution", "particle_density", "viscosity", "gravity", "use_gpu",
              ("Air", ("air_temperature", "air_cooling")), ("Colliders", ("collider_contact", "collider_friction")),
              ("Stability", ("speed_limit",)))
    speed_limit: PR.F("Speed Limit (m/s)", 0.0, min=0.0, smax=50.0,
                      desc="Cap on material speed (0 = none); a little above free fall from the top of the shape "
                           "keeps splashes from running away")
    collider_contact: PR.E("Contact", [("SLIDE", "Slide", "Rubs with friction"),
                                       ("SLIP", "Slip", "Frictionless, things can lift off"),
                                       ("STICKY", "Sticky", "Material sticks where it touches (snow on branches)")],
                           desc="How material behaves where it touches the Collider objects")
    collider_friction: PR.F("Friction", 0.5, min=0.0, smax=2.0, desc="Sliding friction on the Collider objects")
    air_temperature: PR.F("Air Temperature", 0.3, min=0.0, max=1.0,
                          desc="0.5 is the melting point: warm air melts materials that melt, cold air hardens them")
    air_cooling: PR.F("Air Heat Transfer", 1.0, min=0.0, smax=10.0, desc="How fast surfaces take on the air temperature")
    material: PR.E("Material", MPM_MATERIALS, desc="MPM continuum material model (Snow, Sand, Jelly, Mud, Honey, Lava, Metal, etc.)")
    viscosity: PR.F("Viscosity Override (Pa·s)", 0.0, min=0.0, smax=50.0, desc="Replace the material's viscosity (0 = material default). Higher values slump slower but take more substeps")
    output: PR.E("Output", ["AUTO", "MESH", "SURFACE", "POINTS"], desc="Output representation: deformed input mesh, reconstructed fluid surface, or raw particles")
    resolution: PR.I("Resolution", 64, min=16, max=512, desc="Grid cells along the longest domain side")
    particle_density: PR.I("Particle Density", 2, min=1, max=3, desc="Number of MPM particles spawned per grid cell axis (2 = 8 particles/cell)")
    gravity: PR.F("Gravity (x scene)", 1.0, desc="Multiplier on the scene's gravity vector")
    use_gpu: PR.B("GPU (Metal)", True, desc="Accelerate MPM stepping on Apple Silicon Metal GPU when available")

    def solve(self, job, objs, p):
        B = self.addon()
        job.extra["t0"] = time.time()
        s = job.tmp.aether_mpm
        s.frame_start, s.frame_end = job.start, job.end
        s.quality = "PREVIEW"
        s.resolution, s.particle_density = p["resolution"], p["particle_density"]
        s.gravity, s.use_gpu = p["gravity"], p["use_gpu"]
        _set(s, "air_temperature", p["air_temperature"])
        _set(s, "air_cooling", p["air_cooling"])
        _set(s, "speed_limit", p["speed_limit"])
        dom, _auto = _domain(job, objs)
        dom.aether_mpm.role = "DOMAIN"
        mats = material_map(self, "IS_MPM_MATERIAL")
        ctx0 = C.Ctx(job.user_scene, job.start)
        for o in _role(objs, "BODY", "EMITTER"):
            a = o.ob.aether_mpm
            a.role = "MATERIAL" if o.role == "BODY" else "EMITTER"
            m = mats.get(o.node.name)
            mp = m.eval_params(ctx0) if m is not None else None
            src = mp if mp is not None else p
            a.material = src["material"]
            if src["viscosity"] > 0.0:
                a.viscosity = src["viscosity"]
            a.output = src["output"]
            if mp is not None:
                if mp["stiffness"] > 0.0:
                    a.youngs = mp["stiffness"]
                if mp["density"] > 0.0:
                    a.density = mp["density"]
                if mp["temperature"] >= 0.0:
                    a.temperature = mp["temperature"]
                if mp["melt"] != "PRESET":
                    a.use_melt = mp["melt"] == "ON"
                if mp["melt"] == "ON":
                    a.melt_point, a.melt_width = mp["melt_point"], mp["melt_width"]
                if mp["liquid_viscosity"] > 0.0:
                    a.liquid_viscosity = mp["liquid_viscosity"]
                if mp["conductivity"] > 0.0:
                    a.conductivity = mp["conductivity"]
                _set(a, "heat_attribute", mp["heat_attribute"].strip())
                _set(a, "rigid_pieces", mp["output"] == "MESH" and mp["rigid_pieces"])
                if mp["heat_attribute"].strip():
                    a.heat_rate = mp["heat_rate"]
                if mp["breaks"] != "PRESET":
                    a.use_damage = mp["breaks"] == "ON"
                if mp["breaks"] == "ON":
                    a.damage_strain, a.damage_rate = mp["damage_strain"], mp["damage_rate"]
            a.velocity = o.velocity
            if o.role == "EMITTER":
                a.emit_start, a.emit_end = job.start, job.end
            _field(a, o)
        for o in _role(objs, "COLLIDER"):
            a = o.ob.aether_mpm
            a.role = "COLLIDER"
            a.collide_mode, a.friction = p["collider_contact"], p["collider_friction"]
        B.simulate(bpy.context)
        job.extra["dir"] = s.cache_dir
        outs = [ob for ob in job.tmp.objects if ob.get("am_dir")]
        return [(ob, None) for ob in _name_outputs(outs, objs, "AM_")]

    def after(self, job):
        _drop_bake_folder(job.extra.get("dir", ""), job.extra.get("t0", time.time()))


# --------------------------------------------------------------------- Aether Fluids
class APR_DYN_aether_fluids(_Solver, bpy.types.Node):
    """Aether Fluids: FLIP liquids (water, honey, lava ...) meshed from a level set, optional whitewater"""
    bl_idname = "APR_DYN_aether_fluids"
    bl_label = "Aether Fluids Solver"
    bl_icon = "MOD_FLUIDSIM"
    ADDON = "aether_fluids"
    PARAMS = ("liquid", "resolution", "gravity", "whitewater", "max_substeps")
    liquid: PR.E("Liquid", ["WATER", "OCEAN", "OIL", "HONEY", "CHOCOLATE", "ICE_CREAM", "WAX", "LAVA", "SLIME"], desc="Liquid preset setting viscosity, surface tension, and density")
    resolution: PR.I("Resolution", 48, min=16, max=400, desc="Simulation grid divisions along the longest domain edge")
    gravity: PR.F("Gravity (x scene)", 1.0, desc="Gravity multiplier relative to scene gravity")
    whitewater: PR.B("Whitewater", False, desc="Generate secondary foam, spray, and bubble particles")
    max_substeps: PR.I("Max Substeps", 8, min=1, max=64, desc="Maximum adaptive CFL substeps per frame for fast splashes")

    def solve(self, job, objs, p):
        B = self.addon()
        job.extra["t0"] = time.time()
        s = job.tmp.aether_fluids
        s.frame_start, s.frame_end = job.start, job.end
        s.liquid = p["liquid"]
        s.resolution, s.gravity, s.max_substeps = p["resolution"], p["gravity"], p["max_substeps"]
        s.use_whitewater = p["whitewater"]
        dom, _auto = _domain(job, objs)
        dom.aether_fluid.role = "DOMAIN"
        for o in _role(objs, "BODY", "EMITTER"):
            a = o.ob.aether_fluid
            a.role = "FLUID" if o.role == "BODY" else "EMITTER"
            a.velocity = o.velocity
            if o.role == "EMITTER":
                a.emit_start, a.emit_end = job.start, job.end
            if o.field_layer and o.field_mode != "NONE":
                a.use_field, a.field_layer = True, o.field_layer
        for o in _role(objs, "COLLIDER"):
            o.ob.aether_fluid.role = "COLLIDER"
        B.simulate(bpy.context)
        job.extra["dir"] = s.cache_dir
        outs = []
        for name, label in ((B.LIQUID, "liquid"), (B.WHITE, "whitewater")):
            ob = job.tmp.objects.get(name)
            if ob is not None:
                ob["apr_simname"] = label
                outs.append((ob, None if name == B.LIQUID else _mesh_points))
        return outs

    def after(self, job):
        _drop_bake_folder(job.extra.get("dir", ""), job.extra.get("t0", time.time()))


# --------------------------------------------------------------------- Aether Particles
class APR_DYN_aether_particles(_Solver, bpy.types.Node):
    """Aether Particles: emission, forces and collisions (sparks, snow, debris ...)"""
    bl_idname = "APR_DYN_aether_particles"
    bl_label = "Aether Particles Solver"
    bl_icon = "PARTICLES"
    ADDON = "aether_particles"
    PARAMS = (("Source", ("emit_from", "rate", "burst", "speed", "spread", "life", "size")),
              ("Forces", ("gravity", "drag")), ("Ground", ("use_ground", "ground_height")), "seed")
    emit_from: PR.E("Emit From", ["FACES", "VERTS", "VOLUME"], desc="Spawn particles across source faces, vertices, or interior volume")
    rate: PR.F("Birth Rate (/s)", 500.0, min=0.0, desc="Continuous particle emission rate per second")
    burst: PR.I("Burst Count", 0, min=0, desc="One-time particle burst emitted on the start frame")
    speed: PR.F("Normal Speed", 1.0, desc="Initial outward speed along source surface normals (m/s)")
    spread: PR.F("Spread", 10.0, min=0.0, max=180.0, desc="Random cone spread angle in degrees around the emission direction")
    life: PR.F("Life (s)", 2.0, min=0.01, desc="Particle lifetime in seconds before dying")
    size: PR.F("Size", 0.01, min=0.0, desc="Base particle radius / pscale")
    gravity: PR.V("Gravity", (0.0, 0.0, -9.81), subtype="ACCELERATION", desc="Gravity acceleration vector in m/s²")
    drag: PR.F("Drag", 0.0, min=0.0, desc="Air resistance slowing particles down over time")
    use_ground: PR.B("Ground Plane", True, desc="Enable an infinite flat ground collision plane")
    ground_height: PR.F("Ground Height", 0.0, desc="World Z elevation of the ground plane")
    seed: PR.I("Seed", 1, desc="Random seed for emission positions and velocities")

    def solve(self, job, objs, p):
        B = self.addon()
        job.extra["t0"] = time.time()
        s = job.tmp.aether_particles
        s.frame_start, s.frame_end, s.seed = job.start, job.end, p["seed"]
        s.use_ground, s.ground_height = p["use_ground"], p["ground_height"]
        for o in _role(objs, "BODY", "EMITTER"):
            src = s.sources.add()
            src.name, src.object = o.name, o.ob
            src.emit_from = p["emit_from"]
            src.rate, src.burst_count, src.burst_frame = p["rate"], p["burst"], job.start
            src.frame_start, src.frame_end = job.start, job.end
            src.speed_normal, src.velocity, src.spread = p["speed"], o.velocity, p["spread"]
            src.life, src.size = p["life"], p["size"]
            if o.field_layer and o.field_mode != "NONE":
                src.mask, src.field_layer = "FIELD", o.field_layer
        f = s.forces.add()
        f.type, f.vector, f.strength = "GRAVITY", p["gravity"], 1.0
        if p["drag"] > 0:
            d = s.forces.add()
            d.type, d.strength = "DRAG", p["drag"]
        for o in _role(objs, "COLLIDER"):
            c = s.colliders.add()
            c.object = o.ob
        B.simulate(bpy.context)
        job.extra["dir"] = s.cache_dir
        ob = job.tmp.objects.get(B.OUT)
        if ob is None:
            return []
        ob["apr_simname"] = "particles"
        return [(ob, _mesh_points)]

    def after(self, job):
        _drop_bake_folder(job.extra.get("dir", ""), job.extra.get("t0", time.time()))


# --------------------------------------------------------------------- Aether Smoke
SMOKE_PRESETS = ["CAMPFIRE", "CIGARETTE", "EXPLOSION", "OIL_FIRE", "DRY_ICE", "STEAM_JET", "ROCKET_PLUME",
                 "CANDLE_SNUFF", "DUST_IMPACT", "SCIFI_PLASMA"]


class APR_DYN_aether_smoke(_Solver, bpy.types.Node):
    """Aether Smoke: GPU (Metal) smoke and fire; imported as density points (VDBs stay on disk)"""
    bl_idname = "APR_DYN_aether_smoke"
    bl_label = "Aether Smoke Solver"
    bl_icon = "OUTLINER_OB_VOLUME"
    ADDON = "aether_smoke"
    PARAMS = ("preset", "quality", "substeps",
              ("Overrides (0 = keep preset)", ("emit_density", "emit_fuel", "emit_temp_c", "lifetime", "use_wind", "wind")),
              ("Import", ("output", "threshold", "max_points")))
    preset: PR.E("Preset", SMOKE_PRESETS, desc="Smoke/fire physical preset controlling buoyancy, heat, combustion, and turbulence")
    emit_density: PR.F("Smoke Amount", 0.0, min=0.0, smax=25.0, desc="Smoke density emitted per second; 0 keeps the preset")
    emit_fuel: PR.F("Fuel Amount", 0.0, min=0.0, smax=20.0, desc="Fuel emitted (more fuel = taller flames); 0 keeps the preset")
    emit_temp_c: PR.F("Source Temperature (°C)", 0.0, min=0.0, smax=2000.0, desc="Emitter temperature; 0 keeps the preset")
    lifetime: PR.F("Smoke Lifetime (s)", 0.0, min=0.0, smax=30.0, desc="How long smoke lingers before dissipating; 0 keeps the preset")
    use_wind: PR.B("Override Wind", False, desc="Replace the preset's wind")
    wind: PR.V("Wind (m/s)", (0.0, 0.0, 0.0), subtype="VELOCITY", desc="Steady wind pushing the plume")
    output: PR.E("Output", [("VOLUME", "Volume + Points", "Keep the VDB frames in the cache: the Geometry container "
                                                         "renders them as a Volume (density, flame); points for preview"),
                            ("POINTS", "Points Only", "Density points only (VDBs are discarded after the bake)")],
                 desc="How the smoke comes back from the bake")
    quality: PR.E("Resolution", [("64", "64", ""), ("96", "96", ""), ("128", "128", ""), ("160", "160", ""),
                                 ("200", "200", ""), ("256", "256", "")], desc="Voxel resolution along the longest smoke domain axis")
    substeps: PR.I("Substeps", 1, min=1, max=6, desc="Simulation substeps per frame for fast-moving plumes or explosions")
    threshold: PR.F("Density Threshold", 0.05, min=0.0, desc="Minimum voxel smoke density imported as points")
    max_points: PR.I("Max Points", 150000, min=100, desc="Maximum number of voxel points imported per frame")

    def solve(self, job, objs, p):
        mod = self.addon(sub=None)
        s = job.tmp.aether_smoke
        _set(s, "auto_resim_on_move", False)
        s.preset_id = p["preset"]
        s.quality = p["quality"]
        s.substeps = p["substeps"]
        for k, attr in (("emit_density", "emit_density"), ("emit_fuel", "emit_fuel"), ("emit_temp_c", "emit_temp_c"),
                        ("lifetime", "lifetime_sec")):
            if p[k] > 0.0:
                _set(s, attr, p[k])
        if p["use_wind"]:
            _set(s, "wind", tuple(p["wind"]))
        s.frame_start, s.frame_end = max(1, job.start), job.end
        ems = _role(objs, "EMITTER", "BODY")
        if not ems:
            raise C.NodeError("Smoke needs an Emitter object")
        d = _role(objs, "DOMAIN")
        if d:
            lo, hi = d[0].geo.P.min(0), d[0].geo.P.max(0)
        else:
            lo, hi = job.bounds(ems, 0.8)
            lo[2] = float(ems[0].geo.P[:, 2].min()) - 0.05
            hi[2] = lo[2] + max(float(np.max(hi[:2] - lo[:2])) * 1.6, 1.0)
        job.tmp.cursor.location = (float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2, float(lo[2]))
        s.domain_size = tuple(float(x) for x in (hi - lo))
        s.emitter_obj = ems[0].ob
        for o in _role(objs, "COLLIDER"):
            c = s.colliders.add()
            c.obj = o.ob
        keep = p["output"] == "VOLUME"
        if keep:
            cache = os.path.join(job.dynnet.folder(C.Ctx(job.user_scene, job.start)), "smoke_vdb",
                                 "".join(c if c.isalnum() else "_" for c in self.name))
            if os.path.isdir(cache):
                for fn in os.listdir(cache):
                    if fn.endswith(".vdb"):
                        os.remove(os.path.join(cache, fn))
        else:
            cache = os.path.join(job.workdir, "smoke")
        os.makedirs(cache, exist_ok=True)
        s.cache_dir = cache
        mod._run_simulation(bpy.context, s, jump_hero_frame=False)
        vol = s.volume_obj
        vol["apr_simname"] = "smoke"
        with open(os.path.join(cache, "_aether_job.json")) as fh:
            meta = json.load(fh)
        vox, origin = float(meta["voxel_size"]), np.asarray(meta["origin"], np.float32)
        thr, cap = p["threshold"], p["max_points"]

        def sampler(e, dg):
            f = job.tmp.frame_current
            path = os.path.join(cache, f"smoke_{f:04d}.vdb")
            if not os.path.isfile(path):
                return None
            M = np.array(e.matrix_world)
            g = _vdb_points(path, vox, origin, M, thr, cap)
            if keep and g is not None and g.npoints:
                g.detail["vdb_file"] = np.array([path], object)
                g.detail["vdb_matrix"] = M.astype(np.float64).reshape(-1)
            return g
        return [(vol, sampler)]


def _vdb_points(path, vox, origin, M, thr, cap):
    try:
        import openvdb as vdb
    except ImportError:
        try:
            import pyopenvdb as vdb
        except ImportError:
            return None
    grids = {}
    for name in ("density", "flame"):
        try:
            grids[name] = vdb.read(path, name)
        except Exception:
            pass
    g = grids.get("density")
    if g is None:
        return None
    (i0, j0, k0), (i1, j1, k1) = g.evalActiveVoxelBoundingBox()
    if i1 < i0:
        return Geo()
    shape = (i1 - i0 + 1, j1 - j0 + 1, k1 - k0 + 1)
    arr = np.zeros(shape, np.float32)
    g.copyToArray(arr, ijk=(i0, j0, k0))
    idx = np.argwhere(arr > thr)
    if len(idx) > cap:
        idx = idx[np.linspace(0, len(idx) - 1, cap).astype(np.int64)]
    vals = arr[idx[:, 0], idx[:, 1], idx[:, 2]]
    ijk = idx + np.array([i0, j0, k0])
    P = origin + (ijk + 0.5) * vox
    out = Geo(P.astype(np.float32)).transform(M)
    out.point["density"] = vals.astype(np.float32)
    fl = grids.get("flame")
    if fl is not None:
        farr = np.zeros(shape, np.float32)
        fl.copyToArray(farr, ijk=(i0, j0, k0))
        out.point["flame"] = farr[idx[:, 0], idx[:, 1], idx[:, 2]]
    out.point["pscale"] = np.full(len(P), vox * 0.5, np.float32)
    return out


# --------------------------------------------------------------------- Aether Fracture
class APR_DYN_aether_fracture(_Solver, bpy.types.Node):
    """Aether Fracture: Voronoi / glass / wood / brick fracture with glue, rigid bodies and debris"""
    bl_idname = "APR_DYN_aether_fracture"
    bl_label = "Aether Fracture Solver"
    bl_icon = "MOD_EXPLODE"
    ADDON = "aether_fracture"
    PARAMS = ("preset", "num_pieces", "seed", "trigger", "anchor", "use_ground", "max_debris")
    preset: PR.E("Preset", ["CONCRETE_WALL", "BRICK_WALL", "GLASS_PANE", "WOOD_PLANK", "MARBLE_COLUMN",
                            "CONCRETE_BLAST"], desc="Fracture pattern and material strength preset")
    num_pieces: PR.I("Pieces", 30, min=2, max=2000, desc="Target number of fractured rigid body shards")
    seed: PR.I("Seed", 7, desc="Random seed for shatter cell placement")
    trigger: PR.E("Trigger", ["GRAVITY", "WRECKING_BALL", "PROJECTILE", "EXPLOSION", "DROP", "ANIMATION"], desc="Impact or activation mechanism that breaks the object")
    anchor: PR.E("Anchor", ["NONE", "BASE", "BORDER", "ENDS"], desc="Region of pieces pinned static so the rest breaks away")
    use_ground: PR.B("Ground Plane", True, desc="Create a static collision floor beneath the fractured object")
    max_debris: PR.I("Max Debris", 300, min=0, desc="Maximum number of secondary micro-debris particles spawned on breakage")

    def solve(self, job, objs, p):
        mod = self.addon(sub=None)
        bodies = _role(objs, "BODY")
        if not bodies:
            raise C.NodeError("Fracture needs a Simulated Body object")
        s = job.tmp.aether_fracture
        s.preset = p["preset"]
        s.num_pieces, s.seed = p["num_pieces"], p["seed"]
        s.trigger, s.anchor = p["trigger"], p["anchor"]
        s.use_ground, s.max_debris = p["use_ground"], p["max_debris"]
        s.frame_start, s.frame_end = job.start, job.end
        _set(s, "use_scene_colliders", True)
        ob = bodies[0].ob
        _field(s, bodies[0])
        with bpy.context.temp_override(scene=job.tmp, view_layer=job.tmp.view_layers[0], active_object=ob,
                                       object=ob, selected_objects=[ob]):
            mod.run_pipeline(bpy.context, s)
        outs = []
        for o in job.tmp.objects:
            if o.name.startswith("AF_Piece"):
                o["apr_simname"] = o.name.replace("AF_Piece_", f"{bodies[0].name}_piece")
                outs.append((o, None))
        deb = job.tmp.objects.get("AF_Debris")
        if deb is not None:
            deb["apr_simname"] = "debris"
            job.extra["debris"] = deb.get("af_cache", "")
            outs.append((deb, _mesh_points))
        return outs

    def after(self, job):
        f = bpy.path.abspath(job.extra.get("debris", "") or "")
        if f and os.path.basename(f).startswith("debris_") and os.path.isfile(f):
            os.remove(f)


# --------------------------------------------------------------------- Blender built-in solvers
def _recentre(ob):
    me = ob.data
    if not len(me.vertices):
        return
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    c = co.reshape(-1, 3)
    mid = (c.min(0) + c.max(0)) / 2
    me.transform(Matrix.Translation(Vector(-mid)))
    ob.location = Vector(mid)


class APR_DYN_rigidbody(_Solver, bpy.types.Node):
    """Blender Rigid Body (Bullet): active bodies fall and collide with static objects"""
    bl_idname = "APR_DYN_rigidbody"
    bl_label = "Rigid Body Solver"
    bl_icon = "RIGID_BODY"
    CATEGORY = "Blender Solvers"
    PARAMS = ("shape", "mass", "friction", "bounce", "substeps", "iterations", "ground")
    shape: PR.E("Shape", ["CONVEX_HULL", "MESH", "BOX", "SPHERE", "CAPSULE", "CYLINDER", "CONE"], desc="Bullet collision proxy shape used for active rigid bodies")
    mass: PR.F("Mass", 1.0, min=0.001, desc="Mass of each active rigid body in kilograms")
    friction: PR.F("Friction", 0.5, min=0.0, max=1.0, desc="Surface sliding friction coefficient (0 = ice, 1 = rubber)")
    bounce: PR.F("Bounciness", 0.0, min=0.0, max=1.0, desc="Coefficient of restitution controlling impact bounce")
    substeps: PR.I("Substeps", 10, min=1, max=100, desc="Bullet physics substeps per frame (higher = fewer penetrations)")
    iterations: PR.I("Solver Iterations", 10, min=1, max=100, desc="Constraint solver iterations per substep (higher = stabler stacks)")
    ground: PR.B("Ground Plane", True, desc="Add a static ground box at Z=0")

    def _add(self, job, ob, kind):
        with bpy.context.temp_override(scene=job.tmp, view_layer=job.tmp.view_layers[0], object=ob,
                                       active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
            bpy.ops.rigidbody.object_add(type=kind)
        return ob.rigid_body

    def solve(self, job, objs, p):
        with bpy.context.temp_override(scene=job.tmp, view_layer=job.tmp.view_layers[0]):
            if job.tmp.rigidbody_world is None:
                bpy.ops.rigidbody.world_add()
        w = job.tmp.rigidbody_world
        w.point_cache.frame_start, w.point_cache.frame_end = job.start, job.end
        w.substeps_per_frame, w.solver_iterations = p["substeps"], p["iterations"]
        bodies = _role(objs, "BODY")
        for o in bodies:
            _recentre(o.ob)
            rb = self._add(job, o.ob, "ACTIVE")
            rb.collision_shape, rb.mass = p["shape"], p["mass"]
            rb.friction, rb.restitution = p["friction"], p["bounce"]
        for o in _role(objs, "COLLIDER"):
            rb = self._add(job, o.ob, "PASSIVE")
            rb.collision_shape = "MESH"
            rb.friction, rb.restitution = p["friction"], p["bounce"]
            if o.animated:
                rb.kinematic = True
        if p["ground"]:
            g = job.box_object((-50, -50, -1), (50, 50, 0), "ground")
            _recentre(g)
            rb = self._add(job, g, "PASSIVE")
            rb.collision_shape, rb.friction = "BOX", p["friction"]
        # Apply upstream composable Gravity / Wind / Glue Constraints
        for fn, fp in job.extra.get("forces", ()):
            if fn.bl_idname == "APR_DYN_gravity":
                job.tmp.gravity = fp["force"]
                job.tmp.use_gravity = True
            elif fn.bl_idname == "APR_DYN_wind":
                ff_ob = bpy.data.objects.new(f"APR_dyn_{fn.name}", None)
                job.tmp.collection.objects.link(ff_ob)
                with bpy.context.temp_override(scene=job.tmp, view_layer=job.tmp.view_layers[0],
                                               active_object=ff_ob, object=ff_ob, selected_objects=[ff_ob]):
                    bpy.ops.object.effector_add(type="WIND")
                eff = job.tmp.objects[-1]
                v = Vector(fp["velocity"])
                eff.field.strength = float(v.length) * float(fp["air_resistance"])
                if v.length > 1e-6:
                    eff.rotation_euler = v.to_track_quat("-Z", "Y").to_euler()
            elif fn.bl_idname == "APR_DYN_constraint" and len(bodies) >= 2:
                rad = float(fp["radius"])
                strength = float(fp["strength"])
                locs = [o.ob.location for o in bodies]
                for i in range(len(bodies)):
                    for j in range(i + 1, len(bodies)):
                        if (locs[i] - locs[j]).length <= rad:
                            con_ob = bpy.data.objects.new(f"APR_con_{i}_{j}", None)
                            con_ob.location = (locs[i] + locs[j]) * 0.5
                            job.tmp.collection.objects.link(con_ob)
                            with bpy.context.temp_override(scene=job.tmp, view_layer=job.tmp.view_layers[0],
                                                           active_object=con_ob, object=con_ob,
                                                           selected_objects=[con_ob],
                                                           selected_editable_objects=[con_ob]):
                                bpy.ops.rigidbody.constraint_add(type="FIXED")
                            rbc = con_ob.rigid_body_constraint
                            rbc.object1, rbc.object2 = bodies[i].ob, bodies[j].ob
                            rbc.use_breaking = True
                            rbc.breaking_threshold = strength
        return [(o.ob, None) for o in bodies]


class APR_DYN_cloth(_Solver, bpy.types.Node):
    """Blender Cloth modifier solver"""
    bl_idname = "APR_DYN_cloth"
    bl_label = "Cloth Solver"
    bl_icon = "MOD_CLOTH"
    CATEGORY = "Blender Solvers"
    PARAMS = ("quality", "mass", "tension", "bending", "air_damping", "self_collision", "distance")
    quality: PR.I("Quality Steps", 5, min=1, max=80, desc="Substeps per frame for Blender's Cloth solver")
    mass: PR.F("Vertex Mass (kg)", 0.3, min=0.0, desc="Mass of each cloth vertex in kilograms")
    tension: PR.F("Stiffness", 15.0, min=0.0, desc="Stretch, compression, and shear spring stiffness")
    bending: PR.F("Bending", 0.5, min=0.0, desc="Resistance to folding and creasing")
    air_damping: PR.F("Air Viscosity", 1.0, min=0.0, desc="Air drag slowing cloth motion")
    self_collision: PR.B("Self Collision", False, desc="Prevent cloth from passing through itself")
    distance: PR.F("Collision Distance", 0.015, min=0.001, desc="Minimum collision separation thickness in meters")

    def solve(self, job, objs, p):
        bodies = _role(objs, "BODY")
        for o in bodies:
            m = o.ob.modifiers.new("Cloth", "CLOTH")
            st = m.settings
            st.quality, st.mass, st.air_damping = p["quality"], p["mass"], p["air_damping"]
            st.tension_stiffness = st.compression_stiffness = st.shear_stiffness = p["tension"]
            st.bending_stiffness = p["bending"]
            if o.pin_group:
                st.vertex_group_mass = o.pin_group
            m.collision_settings.use_self_collision = p["self_collision"]
            m.collision_settings.distance_min = p["distance"]
            m.point_cache.frame_start, m.point_cache.frame_end = job.start, job.end
        for o in _role(objs, "COLLIDER"):
            o.ob.modifiers.new("Collision", "COLLISION")
            o.ob.collision.thickness_outer = p["distance"]
        return [(o.ob, None) for o in bodies]


class APR_DYN_particles(_Solver, bpy.types.Node):
    """Blender particle system (Newtonian) emitted from the source objects"""
    bl_idname = "APR_DYN_particles"
    bl_label = "Particle Solver"
    bl_icon = "PARTICLES"
    CATEGORY = "Blender Solvers"
    PARAMS = ("count", "lifetime", "emit_from", "normal", "random", "size", "seed")
    count: PR.I("Count", 1000, min=1, desc="Total number of particles emitted over the simulation range")
    lifetime: PR.F("Lifetime (frames)", 50.0, min=1.0, desc="Number of frames each particle stays alive")
    emit_from: PR.E("Emit From", ["FACE", "VERT", "VOLUME"], desc="Emit particles from source faces, vertices, or interior volume")
    normal: PR.F("Normal Velocity", 1.0, desc="Initial velocity along emitter surface normals")
    random: PR.F("Randomize", 0.1, min=0.0, desc="Random velocity jitter added at emission")
    size: PR.F("Size", 0.05, min=0.0, desc="Particle size written to @pscale")
    seed: PR.I("Seed", 0, desc="Random seed for particle birth")

    def solve(self, job, objs, p):
        ems = _role(objs, "EMITTER", "BODY")
        for o in ems:
            o.ob.modifiers.new("Particles", "PARTICLE_SYSTEM")
            ps = o.ob.particle_systems[-1]
            st = ps.settings
            st.count = p["count"]
            st.frame_start, st.frame_end = job.start, job.end
            st.lifetime, st.emit_from = p["lifetime"], p["emit_from"]
            st.normal_factor, st.factor_random, st.particle_size = p["normal"], p["random"], p["size"]
            if any(o.velocity):
                st.object_align_factor = o.velocity
            st.render_type = "NONE"
            ps.seed = p["seed"]
            ps.point_cache.frame_start, ps.point_cache.frame_end = job.start, job.end
        for o in _role(objs, "COLLIDER"):
            o.ob.modifiers.new("Collision", "COLLISION")

        alive_id = bpy.types.Particle.bl_rna.properties["alive_state"].enum_items["ALIVE"].value

        def sampler(e, dg):
            parts = []
            for ps in e.particle_systems:
                pa = ps.particles
                n = len(pa)
                if not n:
                    continue
                loc, vel = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
                birth, life = np.empty(n, np.float32), np.empty(n, np.float32)
                alive = np.empty(n, np.int32)
                pa.foreach_get("location", loc)
                pa.foreach_get("velocity", vel)
                pa.foreach_get("birth_time", birth)
                pa.foreach_get("lifetime", life)
                pa.foreach_get("alive_state", alive)
                keep = alive == alive_id
                g = Geo(loc.reshape(-1, 3)[keep])
                g.point["v"] = vel.reshape(-1, 3)[keep] * job.tmp.render.fps
                g.point["age"] = (job.tmp.frame_current - birth[keep]) / max(job.tmp.render.fps, 1)
                g.point["life"] = life[keep] / max(job.tmp.render.fps, 1)
                g.point["pscale"] = np.full(int(keep.sum()), p["size"], np.float32)
                parts.append(g)
            return Geo.merge(parts) if parts else None
        return [(o.ob, sampler) for o in ems]


class APR_DYN_fluid(_Solver, bpy.types.Node):
    """Blender Fluid (native FLIP liquid), simulated while stepping frames (replay cache)"""
    bl_idname = "APR_DYN_fluid"
    bl_label = "Fluid Solver"
    bl_icon = "MOD_FLUIDSIM"
    CATEGORY = "Blender Solvers"
    PARAMS = ("resolution", "use_mesh", "viscosity")
    resolution: PR.I("Resolution", 32, min=8, max=512, desc="Blender fluid liquid domain grid resolution")
    use_mesh: PR.B("Mesh Surface", True, desc="Liquid surface mesh (off: FLIP particles as points)")
    viscosity: PR.B("Viscosity", False, desc="Enable viscous fluid resistance for thicker liquids")

    def solve(self, job, objs, p):
        dom, _auto = _domain(job, objs, 0.3)
        m = dom.modifiers.new("Fluid", "FLUID")
        m.fluid_type = "DOMAIN"
        ds = m.domain_settings
        ds.domain_type = "LIQUID"
        ds.resolution_max = p["resolution"]
        ds.cache_type = "REPLAY"
        ds.cache_directory = os.path.join(job.workdir, "fluid")
        ds.cache_frame_start, ds.cache_frame_end = job.start, job.end
        ds.use_mesh = p["use_mesh"]
        _set(ds, "use_viscosity", p["viscosity"])
        for o in _role(objs, "BODY", "EMITTER"):
            fm = o.ob.modifiers.new("Fluid", "FLUID")
            fm.fluid_type = "FLOW"
            fs = fm.flow_settings
            fs.flow_type = "LIQUID"
            fs.flow_behavior = "GEOMETRY" if o.role == "BODY" else "INFLOW"
            fs.flow_source = "MESH"
            if any(o.velocity):
                fs.use_initial_velocity = True
                fs.velocity_coord = o.velocity
            o.ob.hide_render = True
        for o in _role(objs, "COLLIDER"):
            em = o.ob.modifiers.new("Fluid", "FLUID")
            em.fluid_type = "EFFECTOR"
        dom["apr_simname"] = "liquid"
        return [(dom, None)]


# --------------------------------------------------------------------- Composable Forces, Constraints & Live Particle Solver
class _ForceDyn(APR_Node):
    CONTEXTS = ("DYN",)
    SOCKET = DATA
    INPUTS = ("Objects",)
    MULTI = True
    OUTPUTS = ("Output",)
    CATEGORY = "Forces"
    IS_FORCE = True


class APR_DYN_gravity(_ForceDyn, bpy.types.Node):
    """Uniform gravity acceleration force (works with Particle Solver (Live) & Rigid Body Solver)"""
    bl_idname = "APR_DYN_gravity"
    bl_label = "Gravity Force"
    bl_icon = "FORCE_CHARGE"
    PARAMS = ("force",)
    force: PR.V("Force", (0.0, 0.0, -9.81), subtype="ACCELERATION", desc="Uniform gravity acceleration vector in m/s²")


class APR_DYN_wind(_ForceDyn, bpy.types.Node):
    """Particle Wind: directional wind velocity with 3D Perlin turbulence"""
    bl_idname = "APR_DYN_wind"
    bl_label = "Particle Wind"
    bl_icon = "FORCE_WIND"
    PARAMS = ("velocity", "air_resistance", "amp", "freq", "offset")
    velocity: PR.V("Wind Velocity", (2.0, 0.0, 0.0), subtype="VELOCITY", desc="Target wind velocity vector pushing particles (m/s)")
    air_resistance: PR.F("Air Resistance", 1.0, min=0.0, desc="Coupling strength pulling particle velocity toward Wind Velocity")
    amp: PR.F("Turbulence Amp", 1.5, min=0.0, desc="Strength of chaotic 3D Perlin curl/swirl turbulence")
    freq: PR.F("Swirl Size", 1.0, min=0.01, desc="Spatial scale of wind turbulence eddies in meters")
    offset: PR.V("Noise Offset", (0.0, 0.0, 0.0), desc="3D offset scrolling the wind noise field")


class APR_DYN_drag(_ForceDyn, bpy.types.Node):
    """Particle Drag: velocity damping toward target velocity"""
    bl_idname = "APR_DYN_drag"
    bl_label = "Particle Drag"
    bl_icon = "FORCE_DRAG"
    PARAMS = ("air_resistance", "target_vel")
    air_resistance: PR.F("Air Resistance", 0.5, min=0.0, desc="Drag damping factor resisting particle motion")
    target_vel: PR.V("Target Velocity", (0.0, 0.0, 0.0), subtype="VELOCITY", desc="Ambient medium velocity that drag slows particles toward")


class APR_DYN_particlescript(_ForceDyn, bpy.types.Node):
    """Particle Script: run an Aether Script snippet on simulated particles every substep (@P, @v, @force, @age, @life)"""
    bl_idname = "APR_DYN_particlescript"
    bl_label = "Particle Script"
    bl_icon = "SCRIPT"
    PARAMS = ("snippet",)
    snippet: PR.S("Aether Script", "@force += set(0, 0, sin(@P.x * 2 + @Time * 4) * 3.0);", desc="Aether Script snippet executed per substep on every particle (@P, @v, @force, @age, @life, @id)")


class APR_DYN_constraint(_ForceDyn, bpy.types.Node):
    """Glue Constraint: binds nearby Rigid Body pieces until impact exceeds Strength"""
    bl_idname = "APR_DYN_constraint"
    bl_label = "Glue Constraint"
    bl_icon = "CONSTRAINT"
    IS_FORCE = False
    IS_CONSTRAINT = True
    PARAMS = ("strength", "radius")
    strength: PR.F("Strength", 15.0, min=0.0, desc="Impact impulse threshold required to snap the glue bond")
    radius: PR.F("Search Radius", 1.5, min=0.01, desc="Maximum distance between piece centers to create a glue constraint")


class APR_DYN_liveparticles(_Solver, bpy.types.Node):
    """Live Particle Solver: fast pure-NumPy particle solver composing Gravity, Particle Wind, Particle Drag & Particle Script in RAM"""
    bl_idname = "APR_DYN_liveparticles"
    bl_label = "Particle Solver (Live)"
    bl_icon = "PARTICLES"
    CATEGORY = "Solvers"
    PARAMS = ("substeps", "emit_rate", "life", "life_var", "init_vel", "use_ground", "ground_height",
              "bounce", "friction", "seed")
    substeps: PR.I("Substeps", 2, min=1, max=16, desc="Integration substeps per frame (higher = smoother curved trajectories)")
    emit_rate: PR.I("Emit / Frame", 0, min=0, desc="0 = simulate input points directly; >0 = emit N points per frame")
    life: PR.F("Life (s)", 5.0, min=0.01, desc="Average particle lifespan in seconds")
    life_var: PR.F("Life Variance", 0.5, min=0.0, desc="Random plus/minus lifetime variation in seconds")
    init_vel: PR.V("Initial Velocity", (0.0, 0.0, 0.0), subtype="VELOCITY", desc="Initial velocity vector added to all emitted particles (m/s)")
    use_ground: PR.B("Ground Plane", True, desc="Bounce particles off a flat floor plane")
    ground_height: PR.F("Ground Height", 0.0, desc="World Z elevation of the ground bounce plane")
    bounce: PR.F("Bounce", 0.4, min=0.0, max=1.0, desc="Vertical energy retained on ground impact (0 = stick, 1 = elastic)")
    friction: PR.F("Friction", 0.2, min=0.0, max=1.0, desc="Horizontal velocity lost on ground contact")
    seed: PR.I("Seed", 1, desc="Random seed for particle emission and life variance")

    def _emit_from(self, objs, rate, life, life_var, init_vel, rng, next_id):
        Ps, Vs, Ls, Ids, Names = [], [], [], [], []
        for o in _role(objs, "BODY", "EMITTER"):
            g = o.geo
            if g is None or g.npoints == 0:
                continue
            if rate > 0:
                idx = rng.integers(0, g.npoints, size=rate)
                P = g.P[idx].astype(np.float64)
                V = np.asarray(g.point["v"][idx], np.float64) if "v" in g.point else np.zeros_like(P)
            else:
                P = g.P.astype(np.float64).copy()
                V = np.asarray(g.point["v"], np.float64).copy() if "v" in g.point else np.zeros_like(P)
            V = V + np.asarray(o.velocity, np.float64) + np.asarray(init_vel, np.float64)
            k = len(P)
            L = np.maximum(0.05, life + rng.uniform(-life_var, life_var, size=k))
            Ps.append(P)
            Vs.append(V)
            Ls.append(L)
            Ids.append(np.arange(next_id, next_id + k, dtype=np.int32))
            Names.append(np.full(k, o.name, object))
            next_id += k
        if not Ps:
            return None, next_id
        return {
            "P": np.concatenate(Ps, 0),
            "v": np.concatenate(Vs, 0),
            "age": np.zeros(sum(len(x) for x in Ps), np.float64),
            "life": np.concatenate(Ls, 0),
            "id": np.concatenate(Ids, 0),
            "name": np.concatenate(Names, 0),
        }, next_id

    def step_live(self, state, objs, forces, p, frame, start_frame, ctx):
        from .. import noise as NZ
        from .. import ax_script
        dt_frame = 1.0 / max(ctx.fps, 1.0)
        substeps = max(1, int(p["substeps"]))
        dt = dt_frame / substeps
        rate = int(p["emit_rate"])
        rng = np.random.default_rng(int(p["seed"]) * 10007 + int(frame))

        if state is None or frame <= start_frame:
            em, nid = self._emit_from(objs, rate, float(p["life"]), float(p["life_var"]), p["init_vel"], rng, 0)
            if em is None:
                st = {"P": np.zeros((0, 3), np.float64), "v": np.zeros((0, 3), np.float64),
                      "age": np.zeros(0, np.float64), "life": np.zeros(0, np.float64),
                      "id": np.zeros(0, np.int32), "name": np.zeros(0, object), "next_id": 0}
            else:
                st = dict(em, next_id=nid)
            return st, self._to_geo(st)

        st = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}
        if rate > 0:
            em, nid = self._emit_from(objs, rate, float(p["life"]), float(p["life_var"]), p["init_vel"], rng, st["next_id"])
            if em is not None:
                for k in ("P", "v", "age", "life", "id", "name"):
                    st[k] = np.concatenate([st[k], em[k]], axis=0)
                st["next_id"] = nid

        for sub in range(substeps):
            n = len(st["P"])
            if n == 0:
                break
            P, V = st["P"], st["v"]
            F = np.zeros_like(P)
            for fn, fp in forces:
                idn = fn.bl_idname
                if idn == "APR_DYN_gravity":
                    F += np.asarray(fp["force"], np.float64)
                elif idn == "APR_DYN_wind":
                    wvel = np.asarray(fp["velocity"], np.float64)
                    ar = float(fp["air_resistance"])
                    F += (wvel - V) * ar
                    amp = float(fp["amp"])
                    if amp > 0.0:
                        freq = max(float(fp["freq"]), 1e-4)
                        off = np.asarray(fp["offset"], np.float64) + np.array([0.0, 0.0, (frame + sub / substeps) * 0.1])
                        turb = NZ.vfbm(P / freq + off, octaves=2)
                        F += turb * amp
                elif idn == "APR_DYN_drag":
                    ar = float(fp["air_resistance"])
                    tv = np.asarray(fp["target_vel"], np.float64)
                    F += (tv - V) * ar
                elif idn == "APR_DYN_particlescript":
                    src = (fp.get("snippet") or "").strip()
                    if src:
                        tg = Geo(P.astype(np.float32))
                        tg.point["v"] = V.astype(np.float32)
                        tg.point["force"] = F.astype(np.float32)
                        tg.point["age"] = st["age"].astype(np.float32)
                        tg.point["life"] = st["life"].astype(np.float32)
                        tg.point["id"] = st["id"].astype(np.int32)
                        tg, _ = ax_script.run_snippet(src, tg, "point", [tg], fn, ctx)
                        P = tg.P.astype(np.float64)
                        V = np.asarray(tg.point["v"], np.float64)
                        F = np.asarray(tg.point["force"], np.float64)
            V = V + F * dt
            P = P + V * dt
            if p["use_ground"]:
                gh = float(p["ground_height"])
                hit = P[:, 2] < gh
                if hit.any():
                    P[hit, 2] = gh
                    V[hit, 2] = np.abs(V[hit, 2]) * float(p["bounce"])
                    V[hit, :2] *= max(0.0, 1.0 - float(p["friction"]))
            st["P"], st["v"] = P, V
            st["age"] = st["age"] + dt
            if rate > 0:
                alive = st["age"] < st["life"]
                if not alive.all():
                    for k in ("P", "v", "age", "life", "id", "name"):
                        st[k] = st[k][alive]
        return st, self._to_geo(st)

    @staticmethod
    def _to_geo(st):
        g = Geo(st["P"].astype(np.float32))
        if g.npoints:
            g.point["v"] = st["v"].astype(np.float32)
            g.point["age"] = st["age"].astype(np.float32)
            g.point["life"] = st["life"].astype(np.float32)
            g.point["id"] = st["id"].astype(np.int32)
            g.point["name"] = st["name"]
        return g

    def bake_direct(self, job, objs, p):
        res = {}
        st = None
        forces = job.extra.get("forces", ())
        for f in range(job.start, job.end + 1):
            cf = C.Ctx(job.user_scene, f)
            st, g = self.step_live(st, objs, forces, p, f, job.start, cf)
            res[f] = g
        return res


CLASSES = (APR_DYN_aether_cloth, APR_DYN_aether_weaver, APR_DYN_weaver_material, APR_DYN_aether_softbody, APR_DYN_mpm_material, APR_DYN_aether_mpm,
           APR_DYN_aether_fluids, APR_DYN_aether_particles, APR_DYN_aether_smoke, APR_DYN_aether_fracture,
           APR_DYN_rigidbody, APR_DYN_cloth, APR_DYN_particles, APR_DYN_fluid,
           APR_DYN_gravity, APR_DYN_wind, APR_DYN_drag, APR_DYN_particlescript, APR_DYN_constraint, APR_DYN_liveparticles)
