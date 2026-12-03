"""Aether Smoke — Instant Apple Metal GPU 3D Smoke & Fire Simulator for Blender 5.3+.

Features:
  - Native Apple Metal GPU compute fluid solver (MacCormack 2nd-order advection, Fedkiw
    vorticity confinement, Bridson 3D curl-noise micro-turbulence, combustion & thermal
    expansion, Red-Black SOR pressure projection, mesh obstacle colliders).
  - Parallel sparse OpenVDB (.vdb) sequence export natively supported by Cycles & EEVEE.
  - 10 artist-tuned presets with auto-generated Principled Volume shaders.
  - Clean, self-contained N-Panel UI with zero unsolicited viewport overlays.
"""

bl_info = {
    "name": "Aether Smoke (Metal GPU)",
    "author": "Aether",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Aether Smoke",
    "description": "Near-instant Apple Metal GPU 3D smoke & fire simulator with 10 realistic presets and OpenVDB export",
    "category": "Physics",
}

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import bpy

from . import ui_icon
import numpy as np
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from mathutils import Vector

from . import anim, colliders, fieldmask, preset_ui, presets, qol, solver, wind


def _domain_issues(context, obs):
    s = context.scene.aether_smoke
    out = []
    for o in obs:
        lo, hi = qol.world_box(o)
        if any(hi[i] - lo[i] > s.domain_size[i] for i in range(3)):
            out.append(("WARNING", f"{o.name} is bigger than the smoke domain: smoke outside it is lost. Click its "
                                   "preset again to fit the domain"))
    return out


QOL = qol.Config(
    "smoke", "Smoke", "aether", "aether_smoke", "aether.object_preset",
    targets=lambda c: _emitter_targets(c),
    outputs=lambda sc: [sc.aether_smoke.volume_obj],
    frames=lambda sc: (sc.aether_smoke.frame_start, sc.aether_smoke.frame_end),
    label_of=lambda pid: presets.get_preset(pid)["name"].split(" / ")[0], extra=_domain_issues)

_GPU_LABEL_CACHE: str | None = None
_BULK_UPDATING: bool = False


def _get_gpu_label() -> str:
    """Return Apple Silicon GPU label WITHOUT touching Metal inside Blender's GUI process."""
    global _GPU_LABEL_CACHE
    if _GPU_LABEL_CACHE is not None:
        return _GPU_LABEL_CACHE
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True, timeout=1.5, stderr=subprocess.DEVNULL,
        ).strip()
        _GPU_LABEL_CACHE = f"{out} (Metal GPU)" if out else "Apple Silicon Metal GPU"
    except Exception:
        _GPU_LABEL_CACHE = f"{platform.machine()} Metal GPU"
    return _GPU_LABEL_CACHE


# ----------------------------------------------------------- shader builder
def _build_or_update_volume_material(mat_name: str, s) -> bpy.types.Material:
    """Create or update a physically-based Cycles/EEVEE Principled Volume shader."""
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree

    if s.shader_fire_intensity > 0.001:
        mode = "FIRE"
    elif s.shader_emission_strength > 0.001:
        mode = "PLASMA"
    else:
        mode = "SMOKE"

    # Fast in-place update when graph topology already matches (avoids EEVEE/Cycles shader recompiles!)
    if mat.get("_aether_mode") == mode and nt.nodes.get("Aether_PV") is not None:
        pv = nt.nodes["Aether_PV"]
        pv.inputs["Color"].default_value = (*s.smoke_color, 1.0)
        pv.inputs["Anisotropy"].default_value = float(s.shader_anisotropy)
        if nt.nodes.get("Aether_DensPow") is not None:
            nt.nodes["Aether_DensPow"].inputs[1].default_value = float(s.shader_density_contrast)
        if nt.nodes.get("Aether_DensMul") is not None:
            nt.nodes["Aether_DensMul"].inputs[1].default_value = float(s.shader_density)
        else:
            pv.inputs["Density"].default_value = float(s.shader_density)
        if mode == "FIRE" and nt.nodes.get("Aether_MulFire") is not None:
            nt.nodes["Aether_MulFire"].inputs[1].default_value = float(s.shader_fire_intensity) * 9.0
        elif mode == "PLASMA" and nt.nodes.get("Aether_MulPlasma") is not None:
            nt.nodes["Aether_MulPlasma"].inputs[1].default_value = float(s.shader_emission_strength)
            if "Emission Color" in pv.inputs:
                pv.inputs["Emission Color"].default_value = (*s.shader_emission_color, 1.0)
        return mat

    nt.nodes.clear()
    mat["_aether_mode"] = mode

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "Aether_Out"
    out.location = (520, 0)

    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.name = "Aether_PV"
    pv.location = (220, 0)
    pv.inputs["Color"].default_value = (*s.smoke_color, 1.0)
    pv.inputs["Anisotropy"].default_value = float(s.shader_anisotropy)
    if "Density Attribute" in pv.inputs:
        # Density is explicitly shaped via Attribute('density') -> Power(contrast) -> Multiply
        pv.inputs["Density Attribute"].default_value = ""
    if "Temperature Attribute" in pv.inputs:
        # Leave blank so neither Cycles nor EEVEE binds an unused/negative temperature grid
        pv.inputs["Temperature Attribute"].default_value = ""

    # Film-Grade Density Variation: translucent backlit wisps + dense sculptural cores!
    attr_d = nt.nodes.new("ShaderNodeAttribute")
    attr_d.name = "Aether_AttrDens"
    attr_d.attribute_name = "density"
    attr_d.location = (-560, 180)

    pow_d = nt.nodes.new("ShaderNodeMath")
    pow_d.name = "Aether_DensPow"
    pow_d.operation = "POWER"
    pow_d.use_clamp = False
    pow_d.inputs[1].default_value = float(s.shader_density_contrast)
    pow_d.location = (-320, 180)
    nt.links.new(attr_d.outputs["Fac"], pow_d.inputs[0])

    mul_d = nt.nodes.new("ShaderNodeMath")
    mul_d.name = "Aether_DensMul"
    mul_d.operation = "MULTIPLY"
    mul_d.inputs[1].default_value = float(s.shader_density)
    mul_d.location = (-100, 180)
    nt.links.new(pow_d.outputs["Value"], mul_d.inputs[0])
    nt.links.new(mul_d.outputs["Value"], pv.inputs["Density"])

    # Physically-inspired Fireball / Campfire Emission driven by 'flame' grid (dark outer soot + molten inner core!)
    if mode == "FIRE":
        attr_fl = nt.nodes.new("ShaderNodeAttribute")
        attr_fl.attribute_name = "flame"
        attr_fl.location = (-640, -180)

        # Normalize flame [0.06..1.10] -> [0..1] cleanly
        map_fl = nt.nodes.new("ShaderNodeMapRange")
        map_fl.clamp = True
        map_fl.inputs["From Min"].default_value = 0.06
        map_fl.inputs["From Max"].default_value = 1.05
        map_fl.inputs["To Min"].default_value = 0.0
        map_fl.inputs["To Max"].default_value = 1.0
        map_fl.location = (-430, -140)
        nt.links.new(attr_fl.outputs["Fac"], map_fl.inputs["Value"])

        # Cinema blackbody ColorRamp: Dark Ember -> Crimson -> Molten Orange -> Bright Gold -> Hot Core
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.location = (-180, -80)
        elems = cr.color_ramp.elements
        elems[0].position = 0.00
        elems[0].color = (0.0, 0.0, 0.0, 1.0)
        elems[1].position = 1.00
        elems[1].color = (1.0, 0.96, 0.82, 1.0)
        e1 = elems.new(0.22)
        e1.color = (0.38, 0.03, 0.002, 1.0)
        e2 = elems.new(0.52)
        e2.color = (1.0, 0.22, 0.015, 1.0)
        e3 = elems.new(0.80)
        e3.color = (1.0, 0.68, 0.14, 1.0)
        nt.links.new(map_fl.outputs["Result"], cr.inputs["Fac"])

        # Non-linear power falloff so fire glows fiercely ONLY in the hot inner core (never washes out outer smoke!)
        pow_fl = nt.nodes.new("ShaderNodeMath")
        pow_fl.operation = "POWER"
        pow_fl.inputs[1].default_value = 1.85
        pow_fl.location = (-220, -310)
        nt.links.new(map_fl.outputs["Result"], pow_fl.inputs[0])

        mul_fl = nt.nodes.new("ShaderNodeMath")
        mul_fl.name = "Aether_MulFire"
        mul_fl.operation = "MULTIPLY"
        mul_fl.inputs[1].default_value = float(s.shader_fire_intensity) * 9.0
        mul_fl.location = (-20, -310)
        nt.links.new(pow_fl.outputs["Value"], mul_fl.inputs[0])

        if "Blackbody Intensity" in pv.inputs:
            pv.inputs["Blackbody Intensity"].default_value = 0.0
        if "Emission Color" in pv.inputs:
            nt.links.new(cr.outputs["Color"], pv.inputs["Emission Color"])
        if "Emission Strength" in pv.inputs:
            nt.links.new(mul_fl.outputs["Value"], pv.inputs["Emission Strength"])
    elif mode == "PLASMA":
        attr_fl = nt.nodes.new("ShaderNodeAttribute")
        attr_fl.attribute_name = "flame"
        attr_fl.location = (-360, -360)

        mul_em = nt.nodes.new("ShaderNodeMath")
        mul_em.name = "Aether_MulPlasma"
        mul_em.operation = "MULTIPLY"
        mul_em.inputs[1].default_value = float(s.shader_emission_strength)
        mul_em.location = (-100, -360)
        nt.links.new(attr_fl.outputs["Fac"], mul_em.inputs[0])

        if "Blackbody Intensity" in pv.inputs:
            pv.inputs["Blackbody Intensity"].default_value = 0.0
        if "Emission Strength" in pv.inputs:
            nt.links.new(mul_em.outputs["Value"], pv.inputs["Emission Strength"])
        if "Emission Color" in pv.inputs:
            pv.inputs["Emission Color"].default_value = (*s.shader_emission_color, 1.0)
    else:
        if "Blackbody Intensity" in pv.inputs:
            pv.inputs["Blackbody Intensity"].default_value = 0.0
        if "Emission Strength" in pv.inputs:
            pv.inputs["Emission Strength"].default_value = 0.0

    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
    return mat


def _on_shader_prop_update(self, context):
    if _BULK_UPDATING:
        return
    if self.volume_obj and self.volume_obj.type == "VOLUME":
        mat_name = f"{self.volume_obj.name}_Mat"
        mat = _build_or_update_volume_material(mat_name, self)
        if len(self.volume_obj.data.materials) == 0:
            self.volume_obj.data.materials.append(mat)
        else:
            self.volume_obj.data.materials[0] = mat


# ----------------------------------------------------------- preset binding
def _preset_items(self, context):
    return [(p["id"], f"{p['name']}  ({p['category']})", p["description"]) for p in presets.PRESETS]


def _apply_preset_props(s, pid: str):
    p = presets.get_preset(pid)
    sim = p["sim"]
    em = p["emitter"]
    sh = p["shader"]

    s.domain_size = p["domain_size"]
    s.frame_start = 1
    s.frame_end = int(p["frames"])
    s.substeps = int(p["substeps"])
    s.pressure_iters = int(p["pressure_iters"])

    s.buoyancy = float(sim["buoyancy"])
    s.smoke_weight = float(sim["smoke_weight"])
    s.vorticity = float(sim["vorticity"])
    s.curl_strength = float(sim["turbulence"])
    s.curl_scale = float(sim["turb_size_m"])
    s.curl_speed = float(sim["turb_speed"])
    s.turb_cool_boost = float(sim["turb_cool_boost"])
    s.disturbance = float(sim["disturbance"])
    s.disturb_scale = float(sim["disturb_size_m"])
    s.shredding = float(sim["shredding"])
    s.wisp_sharpen = float(sim["wisp_sharpen"])
    s.lifetime_sec = float(sim["lifetime_sec"])
    s.temp_cooling = float(sim["temp_cooling"])
    s.fuel_burn_rate = float(sim["fuel_burn_rate"])
    s.flame_decay = float(sim["flame_decay"])
    s.heat_release = float(sim["heat_release"])
    s.soot_yield = float(sim["soot_yield"])
    s.expansion = float(sim["expansion"])
    s.vel_damping = float(sim["vel_damping"])
    s.wind = sim["wind_ms"]
    s.wind_gust = float(sim["wind_gust"])
    s.closed_floor = bool(sim["closed_floor"])
    s.closed_walls = bool(sim["closed_walls"])

    s.emit_vel = em["jet_vel_ms"]
    s.emit_radial = float(em["blast_vel_ms"])
    s.emit_density = float(em["density"])
    s.emit_temp_c = float(em["source_temp_c"])
    s.emit_fuel = float(em["fuel"])
    s.emit_noise = float(em["noise_amp"])
    s.emit_end_frame = int(em["emit_end_frame"])

    s.smoke_color = sh["smoke_color"]
    s.shader_density = float(sh["density_mult"])
    s.shader_density_contrast = float(sh.get("density_contrast", 1.25))
    s.shader_anisotropy = float(sh["anisotropy"])
    s.shader_fire_intensity = float(sh["blackbody_intensity"])
    s.shader_fire_tint = sh["blackbody_tint"]
    s.shader_temperature = float(sh["temperature_scale"])
    s.shader_emission_strength = float(sh["emission_strength"])
    s.shader_emission_color = sh["emission_color"]


def _is_helper(ob):
    return ob is not None and ob.name in bpy.data.objects and ob.name.startswith("Aether_Emitter")


def _on_preset_change(self, context):
    global _BULK_UPDATING
    _BULK_UPDATING = True
    try:
        _apply_preset_props(self, self.preset_id)
    finally:
        _BULK_UPDATING = False
    # Reposition emitter & domain bounds to match preset if they exist
    p = presets.get_preset(self.preset_id)
    dx, dy, dz = self.domain_size
    if self.bounds_obj and self.bounds_obj.name in bpy.data.objects:
        self.bounds_obj.scale = (dx * 0.5, dy * 0.5, dz * 0.5)
        if self.volume_obj and self.volume_obj.name in bpy.data.objects:
            base = self.volume_obj.location
            self.bounds_obj.location = (base.x, base.y, base.z + dz * 0.5)
    if _is_helper(self.emitter_obj):
        em = p["emitter"]
        base = self.volume_obj.location if (self.volume_obj and self.volume_obj.name in bpy.data.objects) else Vector((0, 0, 0))
        self.emitter_obj.location = (
            base.x + (em["pos"][0] - 0.5) * dx,
            base.y + (em["pos"][1] - 0.5) * dy,
            base.z + em["pos"][2] * dz,
        )
        self.emitter_obj.scale = (
            max(0.005, em["radius"][0] * dx),
            max(0.005, em["radius"][1] * dy),
            max(0.005, em["radius"][2] * dz),
        )
    _on_shader_prop_update(self, context)


def _vol_poll(self, obj):
    return obj.type == "VOLUME"


def _mesh_poll(self, obj):
    return obj.type in {"MESH", "EMPTY"}


# --------------------------------------------------------------- properties
class AetherColliderItem(bpy.types.PropertyGroup):
    obj: PointerProperty(name="Collider", type=bpy.types.Object,
                         description="Static or animated mesh obstacle that blocks and deflects smoke and fire")


class AetherSmokeSettings(bpy.types.PropertyGroup):
    preset_id: EnumProperty(
        name="Smoke Preset",
        items=_preset_items,
        description="Choose from 10 physically tuned smoke & fire presets",
        update=_on_preset_change,
    )
    quality: EnumProperty(
        name="Resolution",
        description="Voxel grid resolution along the longest smoke domain axis (higher = finer wisps & curls)",
        items=[
            ("64", "Instant (64)", "~0.3s — ultra-fast real-time look-dev"),
            ("96", "Standard (96)", "~0.8s — crisp wisps & detail (Recommended)"),
            ("128", "High (128)", "~1.5s — sparse production detail"),
            ("160", "VFX (160)", "~2.8s — fine cauliflower folds & tendrils"),
            ("200", "Aether Hero (200)", "~5.5s — sparse film-grade micro-detail"),
            ("256", "Cinema (256)", "~10s — the finest curls and tendrils"),
            ("320", "Ultra (320)", "~16s — highly detailed turbulence for close-ups"),
            ("384", "Ultra Max (384)", "~30s — maximum detail (larger cache files)"),
        ],
        default="128",
    )
    frame_start: IntProperty(name="Start Frame", default=1, min=1, max=10000,
                             description="First frame simulated and written to OpenVDB")
    frame_end: IntProperty(name="End Frame", default=100, min=2, max=10000,
                           description="Last frame simulated and written to OpenVDB")
    substeps: IntProperty(name="Substeps", default=1, min=1, max=6,
                          description="Solver substeps per frame (increase to 2-4 for fast explosions or jets)")
    pressure_iters: IntProperty(name="Pressure Quality", default=18, min=6, max=40,
                                description="Jacobi/Multigrid pressure projection iterations (higher = cleaner incompressible swirls)")

    domain_size: FloatVectorProperty(
        name="Domain Size (m)", size=3, default=(2.6, 2.6, 4.2), min=0.2, max=100.0, subtype="XYZ",
        description="World-space width, depth, and height of the smoke simulation domain in meters",
    )
    cache_dir: StringProperty(
        name="Cache Folder",
        default="",
        subtype="DIR_PATH",
        description="Optional custom folder for OpenVDB (.vdb) cache files (blank = automatic temp/project cache)",
    )

    # Scene links
    volume_obj: PointerProperty(name="Smoke Volume", type=bpy.types.Object, poll=_vol_poll,
                                description="Blender Volume object displaying the simulated OpenVDB smoke cache")
    emitter_obj: PointerProperty(name="Emitter", type=bpy.types.Object, poll=_mesh_poll,
                                 description="Mesh object emitting smoke, heat, and fuel into the domain")
    bounds_obj: PointerProperty(name="Domain Cage", type=bpy.types.Object,
                                description="Wireframe bounding box object visualizing the smoke domain extents")
    colliders: bpy.props.CollectionProperty(type=AetherColliderItem)

    # Real-World Physics & Multi-Scale Micro-Solver Controls
    buoyancy: FloatProperty(name="Buoyancy (m/s²)", default=2.6, min=-20.0, max=25.0,
                            description="Upward lift acceleration driven by hot gas temperature (negative sinks cold fog)")
    smoke_weight: FloatProperty(name="Smoke Weight (m/s²)", default=0.12, min=0.0, max=10.0,
                                description="Downward gravity pull on dense heavy smoke or dust")
    vorticity: FloatProperty(name="Vortex Swirl", default=7.5, min=0.0, max=25.0,
                             description="Speed-adaptive Fedkiw vorticity confinement")
    curl_strength: FloatProperty(name="Turbulence (m/s²)", default=2.4, min=0.0, max=20.0,
                                 description="Large rolling billowing fluid movements")
    curl_scale: FloatProperty(name="Swirl Size (m)", default=0.62, min=0.05, max=10.0,
                              description="Real-world diameter of large turbulent swirls in meters")
    curl_speed: FloatProperty(name="Turbulence Pulse", default=1.15, min=0.0, max=8.0,
                              description="How quickly the 3D curl turbulence field evolves over time")
    turb_cool_boost: FloatProperty(name="Cooling Control", default=0.80, min=0.0, max=1.0,
                                   description="Temperature cooling ramp: boosts rolling turbulence as hot smoke cools")
    disturbance: FloatProperty(name="Disturbance", default=4.2, min=0.0, max=20.0,
                               description="Surface Disturbance: fine cauliflower folds along smoke density edges")
    disturb_scale: FloatProperty(name="Detail Size (m)", default=0.14, min=0.02, max=3.0,
                                 description="Real-world block size of fine surface folds in meters")
    shredding: FloatProperty(name="Shredding", default=4.8, min=0.0, max=20.0,
                             description="Thermal Shredding: tears flames & hot columns along temperature gradients")
    wisp_sharpen: FloatProperty(name="Wisp Sharpness", default=0.45, min=0.0, max=1.0,
                                description="Preserves crisp translucent wisps while evaporating hazy fog cleanly")
    lifetime_sec: FloatProperty(name="Smoke Lifetime (s)", default=3.2, min=0.25, max=30.0,
                                description="Real-world smoke dissipation lifetime in seconds")
    temp_cooling: FloatProperty(name="Cooling Rate", default=1.25, min=0.05, max=6.0,
                                description="How rapidly hot gas cools toward ambient air temperature (higher = shorter flames)")
    fuel_burn_rate: FloatProperty(name="Combustion", default=3.5, min=0.0, max=15.0,
                                  description="Rate at which emitted fuel ignites into flame, heat, and soot")
    flame_decay: FloatProperty(name="Flame Decay", default=4.0, min=0.1, max=15.0,
                               description="How quickly glowing flame fades back into dark smoke")
    heat_release: FloatProperty(name="Heat Release", default=3.4, min=0.0, max=15.0,
                                description="Extra temperature generated by burning fuel (boosts fiery buoyancy)")
    soot_yield: FloatProperty(name="Soot Yield", default=1.6, min=0.0, max=8.0,
                              description="Amount of dark smoke density produced by burning fuel")
    expansion: FloatProperty(name="Blast Expansion", default=0.30, min=0.0, max=5.0,
                             description="Outward volumetric velocity divergence caused by rapid combustion (explosions)")
    vel_damping: FloatProperty(name="Air Drag", default=0.10, min=0.0, max=3.0,
                               description="Global velocity damping slowing smoke momentum in still air")
    wind: FloatVectorProperty(name="Wind (m/s)", size=3, default=(0.45, 0.08, 0.0), subtype="VELOCITY",
                              description="Steady ambient wind velocity blowing across the domain in m/s")
    wind_gust: FloatProperty(name="Wind Gust", default=0.45, min=0.0, max=2.0,
                             description="Time-varying gust fluctuation added on top of steady Wind")
    closed_floor: BoolProperty(name="Solid Floor", default=True,
                               description="Treat the bottom of the domain as a solid floor that smoke spreads across")
    closed_walls: BoolProperty(name="Closed Box Walls", default=False,
                               description="Enclose all 6 domain walls instead of letting smoke vent out the sides/top")

    # Real-World Emitter controls
    emit_vel: FloatVectorProperty(name="Jet Speed (m/s)", size=3, default=(0.0, 0.0, 1.35), subtype="VELOCITY",
                                  description="Directional velocity injected by the emitter in m/s")
    emit_radial: FloatProperty(name="Blast Speed (m/s)", default=0.0, min=-20.0, max=40.0,
                               description="Outward radial velocity impulse from the emitter center (ideal for explosions)")
    emit_density: FloatProperty(name="Smoke Amount", default=3.8, min=0.0, max=25.0,
                                description="Base smoke density injected per second at the emitter")
    emit_temp_c: FloatProperty(
        name="Source Temp (°C)", default=850.0, min=-200.0, max=4000.0,
        description="Real-world temperature in °C (20°C ambient, -78°C dry ice, 180°C cigarette, 850°C wood fire, 2400°C blast)",
    )
    emit_fuel: FloatProperty(name="Fuel Amount", default=3.4, min=0.0, max=20.0,
                             description="Combustible fuel injected by the emitter (0 = pure smoke, >0 = fire/explosion)")
    emit_noise: FloatProperty(name="Organic Breakup", default=0.78, min=0.0, max=1.0,
                              description="3D noise modulation breaking up uniform emission into natural plumes")
    emit_end_frame: IntProperty(
        name="Stop Emit Frame", default=0, min=0, max=10000,
        description="0 = continuous emission; >0 = pulse/burst stopping at this frame",
    )
    emitter_field: BoolProperty(
        name="Emit from Field", default=False,
        description="Emit only from the emitter surface where its Aether Field is above 0, scaled by the field value (re-sampled every frame)",
    )
    field_layer: StringProperty(
        name="Field Layer",
        description="Which of the emitter's Aether Field layers to follow (empty = the active layer)",
    )
    field_points: IntProperty(
        name="Field Samples", default=4000, min=100, soft_max=50000,
        description="Surface points sampled on the emitter per frame, weighted by the field",
    )

    # Instant shader look-dev (updates live without re-sim!)
    smoke_color: FloatVectorProperty(
        name="Smoke Color", size=3, default=(0.46, 0.45, 0.43), min=0.0, max=1.0,
        subtype="COLOR", update=_on_shader_prop_update,
        description="Albedo scattering color of the smoke volume (live shader update)",
    )
    shader_density: FloatProperty(
        name="Density Multiplier", default=5.5, min=0.1, max=40.0, update=_on_shader_prop_update,
        description="Optical opacity multiplier for the smoke shader (updates instantly without re-simming)",
    )
    shader_density_contrast: FloatProperty(
        name="Wisp Contrast", default=1.25, min=0.5, max=2.5, update=_on_shader_prop_update,
        description=">1.0 keeps outer wisps transparent & luminous while making inner billowing cores dense and sculptural",
    )
    shader_anisotropy: FloatProperty(
        name="Backlight Scatter", default=0.35, min=-0.9, max=0.9, update=_on_shader_prop_update,
        description="Forward light scattering (+0.3..0.6 creates luminous backlit silver edges)",
    )
    shader_fire_intensity: FloatProperty(
        name="Fire Glow", default=2.4, min=0.0, max=30.0, update=_on_shader_prop_update,
        description="Blackbody fire emission brightness (live shader update)",
    )
    shader_fire_tint: FloatVectorProperty(
        name="Fire Tint", size=3, default=(1.0, 0.85, 0.65), min=0.0, max=1.0,
        subtype="COLOR", update=_on_shader_prop_update,
        description="Color multiplier tinting the blackbody fire emission",
    )
    shader_temperature: FloatProperty(
        name="Fire Heat (K)", default=2100.0, min=800.0, max=6000.0, update=_on_shader_prop_update,
        description="Blackbody temperature in Kelvin controlling flame color (1500K deep orange, 3500K bright yellow-white)",
    )
    shader_emission_strength: FloatProperty(
        name="Plasma Glow", default=0.0, min=0.0, max=25.0, update=_on_shader_prop_update,
        description="Stylized sci-fi/magic volume glow strength driven by the flame/temperature grid",
    )
    shader_emission_color: FloatVectorProperty(
        name="Plasma Color", size=3, default=(0.05, 0.85, 1.0), min=0.0, max=1.0,
        subtype="COLOR", update=_on_shader_prop_update,
        description="RGB color for stylized Plasma Glow emission",
    )

    # Collider settings
    collider_vel_scale: FloatProperty(
        name="Collider Push",
        default=1.6,
        min=0.0,
        max=5.0,
        description="How strongly moving/rotating colliders push smoke and generate swirling wakes",
    )
    auto_resim_on_move: BoolProperty(
        name="Auto-Sim on Move",
        default=True,
        description="Automatically re-simulate when you move/rotate/scale a collider in the viewport",
    )

    # Live run status
    last_stats: StringProperty(default="", description="Timing and voxel count summary from the most recent smoke simulation")
    show_physics: BoolProperty(name="Physics & Wind", default=False, description="Expand or collapse Physics & Wind settings")
    show_emitter: BoolProperty(name="Emitter Settings", default=False, description="Expand or collapse Emitter settings")
    show_shader: BoolProperty(name="Volume Shader (Instant)", default=True, description="Expand or collapse live Volume Shader controls")


# ----------------------------------------------------------- scene helpers
def _get_or_create_collection(name: str = "Aether Smoke"):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _link_exclusively(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def _ensure_smoke_rig(context, s):
    """Create (or reuse) Aether_Volume, Aether_Emitter, and wireframe Aether_Domain_Bounds."""
    p = presets.get_preset(s.preset_id)
    col = _get_or_create_collection("Aether Smoke")
    dx, dy, dz = s.domain_size

    # 1. Volume Object
    vol_obj = s.volume_obj
    if vol_obj is None or vol_obj.name not in bpy.data.objects:
        vol_data = bpy.data.volumes.new("Aether_Smoke_Vol")
        vol_obj = bpy.data.objects.new("Aether_Smoke", vol_data)
        col.objects.link(vol_obj)
        vol_obj.location = context.scene.cursor.location.copy()
        s.volume_obj = vol_obj

    base = vol_obj.location.copy()

    # 2. Wireframe Domain Cage (non-renderable helper)
    bnd = s.bounds_obj
    if bnd is None or bnd.name not in bpy.data.objects:
        bnd = bpy.data.objects.new("Aether_Domain_Bounds", None)
        bnd.empty_display_type = "CUBE"
        bnd.empty_display_size = 1.0
        bnd.hide_render = True
        col.objects.link(bnd)
        s.bounds_obj = bnd
    bnd.location = (base.x, base.y, base.z + dz * 0.5)
    bnd.scale = (dx * 0.5, dy * 0.5, dz * 0.5)

    # 3. Emitter helper (move or animate anywhere inside domain!)
    em_obj = s.emitter_obj
    if em_obj is None or em_obj.name not in bpy.data.objects:
        em = p["emitter"]
        em_obj = bpy.data.objects.new("Aether_Emitter", None)
        em_obj.empty_display_type = "SPHERE"
        em_obj.empty_display_size = 1.0
        em_obj.hide_render = True
        col.objects.link(em_obj)
        em_obj.location = (
            base.x + (em["pos"][0] - 0.5) * dx,
            base.y + (em["pos"][1] - 0.5) * dy,
            base.z + em["pos"][2] * dz,
        )
        em_obj.scale = (
            max(0.005, em["radius"][0] * dx),
            max(0.005, em["radius"][1] * dy),
            max(0.005, em["radius"][2] * dz),
        )
        s.emitter_obj = em_obj

    # 4. Auto-configured Cycles / EEVEE Principled Volume shader
    mat = _build_or_update_volume_material(f"{vol_obj.name}_Mat", s)
    if len(vol_obj.data.materials) == 0:
        vol_obj.data.materials.append(mat)
    else:
        vol_obj.data.materials[0] = mat

    return vol_obj, em_obj, bnd


def _compute_grid_dims(base_res: int, domain_size: tuple[float, float, float]) -> tuple[int, int, int]:
    dx, dy, dz = domain_size
    m = max(dx, dy, dz, 1e-4)
    # Round to multiples of 8 for optimal Metal 8x8x4 threadgroup occupancy
    def r8(v):
        return max(24, int(round(v / 8.0)) * 8)
    nx = r8(base_res * (dx / m))
    ny = r8(base_res * (dy / m))
    nz = r8(base_res * (dz / m))
    return nx, ny, nz


def _resolve_cache_dir(s, vol_name: str) -> str:
    if s.cache_dir and s.cache_dir.strip():
        d = bpy.path.abspath(s.cache_dir.strip())
    elif bpy.data.filepath:
        d = os.path.join(os.path.dirname(bpy.data.filepath), f"aether_cache_{vol_name}")
    else:
        d = os.path.join(tempfile.gettempdir(), f"aether_cache_{vol_name}")
    os.makedirs(d, exist_ok=True)
    return d


def _collect_colliders(s) -> list:
    out = []
    seen = set()
    for item in s.colliders:
        o = item.obj
        if o is not None and o.name in bpy.data.objects and o.type == "MESH" and o.name not in seen:
            seen.add(o.name)
            out.append(o)
    return out


def _export_collider_meshes(context, coll_objs: list, cache_dir: str) -> tuple[str | None, list[dict]]:
    """Extract triangulated local meshes for all colliders into a compact .npz bank."""
    if not coll_objs:
        return None, []
    deps = context.evaluated_depsgraph_get()
    arrays = {}
    meta = []
    for obj in coll_objs:
        ltris, is_closed = solver.extract_collider_mesh_data(obj, deps)
        if len(ltris) == 0:
            continue
        key = obj.name
        arrays[key] = ltris
        meta.append({"key": key, "is_closed": bool(is_closed), "tris": int(len(ltris))})
    if not arrays:
        return None, []
    npz_path = os.path.join(cache_dir, "_collider_meshes.npz")
    np.savez(npz_path, **arrays)
    return npz_path, meta


def _mat4_to_list(m) -> list[float]:
    return [float(m[r][c]) for r in range(4) for c in range(4)]


def _sample_colliders_frame(coll_objs: list, dom_inv) -> list[dict]:
    out = []
    for obj in coll_objs:
        m_dom = dom_inv @ obj.matrix_world
        out.append({"key": obj.name, "mat": _mat4_to_list(m_dom)})
    return out


def _sample_emitter_frame(
    s, em_obj, p_def, dom_inv, nx: int, ny: int, nz: int,
    eff_dx: float, eff_dy: float, eff_dz: float,
    dt: float, prev_em_pos, frame: int | None = None,
) -> tuple[list[dict], Vector | None]:
    shape_id = int(p_def["emitter"].get("shape", 0))
    noise_scale = float(p_def["emitter"].get("noise_scale", 10.0))
    active_emit = (frame is None) or (s.emit_end_frame <= 0) or (frame <= s.emit_end_frame)
    if not active_emit or em_obj is None:
        return [], prev_em_pos

    em_loc_local = dom_inv @ em_obj.matrix_world.translation
    cx = (em_loc_local.x + 0.5 * eff_dx) / eff_dx
    cy = (em_loc_local.y + 0.5 * eff_dy) / eff_dy
    cz = em_loc_local.z / eff_dz

    if em_obj.type == "MESH" and len(em_obj.bound_box) == 8:
        pts = [dom_inv @ (em_obj.matrix_world @ Vector(c)) for c in em_obj.bound_box]
        rx = max(0.02, 0.5 * (max(pt.x for pt in pts) - min(pt.x for pt in pts)) / eff_dx)
        ry = max(0.02, 0.5 * (max(pt.y for pt in pts) - min(pt.y for pt in pts)) / eff_dy)
        rz = max(0.02, 0.5 * (max(pt.z for pt in pts) - min(pt.z for pt in pts)) / eff_dz)
    else:
        es = em_obj.scale
        rx = max(0.02, abs(es.x) / eff_dx)
        ry = max(0.02, abs(es.y) / eff_dy)
        rz = max(0.02, abs(es.z) / eff_dz)

    mvx = mvy = mvz = 0.0
    if prev_em_pos is not None:
        # Emitter motion velocity in real meters/second!
        mvx = (em_loc_local.x - prev_em_pos.x) / max(dt, 1e-4) * 0.65
        mvy = (em_loc_local.y - prev_em_pos.y) / max(dt, 1e-4) * 0.65
        mvz = (em_loc_local.z - prev_em_pos.z) / max(dt, 1e-4) * 0.65
    new_prev = em_loc_local.copy()

    burst_mult = 1.0
    if frame is not None and s.emit_end_frame > 0 and frame > s.emit_end_frame - 3:
        burst_mult = max(0.2, (s.emit_end_frame - frame + 1) / 4.0)

    sim_temp = presets.temp_c_to_sim(s.emit_temp_c)

    em_dict = {
        "cx": float(cx), "cy": float(cy), "cz": float(cz),
        "rx": float(rx), "ry": float(ry), "rz": float(rz),
        "vx": float(s.emit_vel[0] + mvx),
        "vy": float(s.emit_vel[1] + mvy),
        "vz": float(s.emit_vel[2] + mvz),
        "radial_vel": float(s.emit_radial * burst_mult),
        "density": float(s.emit_density * burst_mult),
        "temperature": float(sim_temp * burst_mult),
        "fuel": float(s.emit_fuel * burst_mult),
        "noise_amp": float(s.emit_noise),
        "noise_scale": noise_scale,
        "shape": shape_id,
    }
    return [em_dict], new_prev


def _sample_field_points(s, em_obj, dom_inv, eff_dx: float, eff_dy: float, eff_dz: float,
                         frame: float, vox: float = 0.0) -> np.ndarray | None:
    """(N, 4) [u, v, w, weight] points on the emitter surface in grid-normalized domain space, or None
    for the helper empty without a field (its ellipsoid shape is used instead). A user mesh always
    emits from its evaluated surface, so animated, deforming and rotating meshes keep their shape."""
    if em_obj is None or em_obj.type != "MESH":
        return None
    use_field = s.emitter_field and fieldmask.has_field(em_obj, s.field_layer)
    if not use_field and _is_helper(em_obj):
        return None
    ev = em_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    try:
        mesh.calc_loop_triangles()
        nv, nt = len(mesh.vertices), len(mesh.loop_triangles)
        wv = fieldmask.weights(em_obj, frame, nverts=nv, layer=s.field_layer) if use_field \
            else np.ones(nv, np.float32)
        if wv is None or nt == 0:
            return None
        co = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        tri = np.empty(nt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
    finally:
        ev.to_mesh_clear()
    tri = tri.reshape(nt, 3)
    m = np.array(dom_inv @ em_obj.matrix_world, dtype=np.float32)
    p = co.reshape(nv, 3) @ m[:3, :3].T + m[:3, 3]
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    prob = area * wv[tri].mean(axis=1)
    total = float(prob.sum())
    if total <= 1e-12:
        return np.zeros((0, 4), dtype=np.float32)
    count = int(s.field_points)
    if vox > 0.0:
        count = max(count, min(120000, int(3.0 * float(area.sum()) / (vox * vox))))
    rng = np.random.default_rng(int(frame * 16.0) & 0x7FFFFFFF)
    pick = rng.choice(nt, size=count, p=prob / total)
    r1 = np.sqrt(rng.random(len(pick), dtype=np.float32))
    r2 = rng.random(len(pick), dtype=np.float32)
    bw = np.stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2], axis=1)
    tp = tri[pick]
    pts = np.einsum("nk,nkj->nj", bw, p[tp])
    val = np.einsum("nk,nk->n", bw, wv[tp])
    out = np.empty((len(pick), 4), dtype=np.float32)
    out[:, 0] = (pts[:, 0] + 0.5 * eff_dx) / eff_dx
    out[:, 1] = (pts[:, 1] + 0.5 * eff_dy) / eff_dy
    out[:, 2] = pts[:, 2] / eff_dz
    out[:, 3] = val
    return out


def _build_sim_cfg(s) -> dict:
    # the smoke's own wind plus the Wind objects' (steady over the bake: read at the current frame)
    w, gust = np.array(s.wind[:], np.float64), float(s.wind_gust)
    sw = wind.sample(s.id_data)
    if sw is not None:
        w, gust = w + sw[0], max(gust, sw[1])
    return {
        "buoyancy": float(s.buoyancy),
        "smoke_weight": float(s.smoke_weight),
        "vorticity": float(s.vorticity),
        "curl_strength": float(s.curl_strength),
        "curl_scale": float(s.curl_scale),
        "curl_speed": float(s.curl_speed),
        "disturbance": float(s.disturbance),
        "disturb_scale": float(s.disturb_scale),
        "shredding": float(s.shredding),
        "wisp_sharpen": float(s.wisp_sharpen),
        "turb_cool_boost": float(s.turb_cool_boost),
        "density_dissolve": 1.0 / max(float(s.lifetime_sec), 0.25),
        "temp_cooling": float(s.temp_cooling),
        "fuel_burn_rate": float(s.fuel_burn_rate),
        "flame_decay": float(s.flame_decay),
        "heat_release": float(s.heat_release),
        "soot_yield": float(s.soot_yield),
        "expansion": float(s.expansion),
        "vel_damping": float(s.vel_damping),
        "wind": [float(w[0]), float(w[1]), float(w[2])],
        "wind_gust": gust,
        "closed_floor": 1 if s.closed_floor else 0,
        "closed_walls": 1 if s.closed_walls else 0,
    }


def _optimize_render_for_volumes(scene):
    """Apply film-grade multiple scattering & volume step settings for both Cycles and EEVEE."""
    # Cycles: real multiple scattering (volume_bounces=4 vs Blender's flat default 0!) + fine step rate
    if hasattr(scene, "cycles"):
        scene.cycles.volume_bounces = max(int(scene.cycles.volume_bounces), 4)
        scene.cycles.volume_step_rate = min(float(scene.cycles.volume_step_rate), 0.5)
        scene.cycles.volume_preview_step_rate = min(float(scene.cycles.volume_preview_step_rate), 1.0)
        scene.cycles.volume_max_steps = max(int(scene.cycles.volume_max_steps), 512)
    # EEVEE: crisp 4px volumetric tiles + real volumetric self-shadowing!
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "volumetric_tile_size"):
            scene.eevee.volumetric_tile_size = "4"
        if hasattr(scene.eevee, "volumetric_samples"):
            scene.eevee.volumetric_samples = max(int(scene.eevee.volumetric_samples), 64)
        if hasattr(scene.eevee, "use_volumetric_shadows"):
            scene.eevee.use_volumetric_shadows = True
        if hasattr(scene.eevee, "volumetric_shadow_samples"):
            scene.eevee.volumetric_shadow_samples = max(int(scene.eevee.volumetric_shadow_samples), 16)


# ----------------------------------------- Live Interactive Metal GPU Daemon
class _LiveInteractiveController:
    """Drives a persistent isolated worker.py --interactive process via bpy.app.timers.

    Allows the user to grab (G), rotate (R), and scale (S) colliders or emitters right in
    the 3D viewport and watch the smoke physically part, billow, and swirl IN REAL TIME —
    with ZERO Metal library loaded inside Blender's process (works in Solid, EEVEE, & Cycles!).
    """

    def __init__(self):
        self.running = False
        self.proc = None
        self.cache_dir = ""
        self.nx = self.ny = self.nz = 0
        self.voxel_size = 0.05
        self.origin = (0.0, 0.0, 0.0)
        self.eff_dims = (2.6, 2.6, 4.2)
        self.step_idx = 0
        self.prev_vdb_paths: list[str] = []
        self.prev_em_pos = None
        self.last_tick_time = 0.0
        self.mesh_sig = ()
        self.last_ms = 0.0
        self.in_tick = False

    def _send(self, payload: dict) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("Live Metal worker stopped")
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(err.strip() or "Live Metal worker closed unexpectedly")
        return json.loads(line)

    def start(self, context):
        self.stop()
        s = context.scene.aether_smoke
        vol_obj, em_obj, _bnd = _ensure_smoke_rig(context, s)
        dx, dy, dz = tuple(float(v) for v in s.domain_size)
        # Keep live interactive mode ultra-snappy (<= 96 base res for ~20-35 FPS live interaction!)
        live_res = min(int(s.quality), 96)
        nx, ny, nz = _compute_grid_dims(live_res, (dx, dy, dz))
        voxel_size = max(dx / nx, dy / ny, dz / nz)
        origin = (-0.5 * nx * voxel_size, -0.5 * ny * voxel_size, 0.0)
        cache_dir = _resolve_cache_dir(s, vol_obj.name)

        coll_objs = _collect_colliders(s)
        npz_path, meta = _export_collider_meshes(context, coll_objs, cache_dir)
        self.mesh_sig = tuple((o.name, len(o.data.polygons) if o.data else 0) for o in coll_objs)

        worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
        self.proc = subprocess.Popen(
            [sys.executable, worker_py, "--interactive"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        res = self._send({
            "cmd": "init",
            "nx": nx, "ny": ny, "nz": nz,
            "voxel_size": voxel_size,
            "origin": list(origin),
            "collider_meshes_path": npz_path,
            "collider_meshes_meta": meta,
        })
        if not res.get("ok"):
            self.stop()
            raise RuntimeError(res.get("error", "Live init failed"))

        self.nx, self.ny, self.nz = nx, ny, nz
        self.voxel_size = voxel_size
        self.origin = origin
        self.eff_dims = (nx * voxel_size, ny * voxel_size, nz * voxel_size)
        self.cache_dir = cache_dir
        self.step_idx = 0
        self.prev_vdb_paths = []
        self.prev_em_pos = None
        self.last_tick_time = time.perf_counter()
        self.running = True

        # Clean up any leftover _live_*.vdb files from previous sessions
        for fn in os.listdir(cache_dir):
            if fn.startswith("_live_") and fn.endswith(".vdb"):
                try:
                    os.remove(os.path.join(cache_dir, fn))
                except OSError:
                    pass

        # Configure Volume for single-frame ping-pong updates
        vdata = vol_obj.data
        vdata.is_sequence = False
        vdata.render.space = "OBJECT"
        vdata.render.clipping = 0.01
        vdata.render.step_size = 0.0
        vdata.display.density = max(0.8, min(3.5, float(s.shader_density) * 0.35))

        if not bpy.app.timers.is_registered(_live_timer_callback):
            bpy.app.timers.register(_live_timer_callback, first_interval=0.02)

    def reset_fluid(self):
        if self.running and self.proc is not None:
            try:
                self._send({"cmd": "reset"})
                self.prev_em_pos = None
            except Exception:
                self.stop()

    def sync_meshes_now(self, context):
        if not self.running or self.proc is None:
            return
        s = context.scene.aether_smoke
        coll_objs = _collect_colliders(s)
        npz_path, meta = _export_collider_meshes(context, coll_objs, self.cache_dir)
        self.mesh_sig = tuple((o.name, len(o.data.polygons) if o.data else 0) for o in coll_objs)
        try:
            self._send({
                "cmd": "update_meshes",
                "collider_meshes_path": npz_path,
                "collider_meshes_meta": meta,
            })
        except Exception:
            self.stop()

    def tick(self) -> float | None:
        if not self.running:
            return None
        if self.in_tick:
            return 0.04
        self.in_tick = True
        try:
            scene = bpy.context.scene
            if scene is None or not hasattr(scene, "aether_smoke"):
                self.stop()
                return None
            s = scene.aether_smoke
            vol_obj = s.volume_obj
            if vol_obj is None or vol_obj.name not in bpy.data.objects:
                self.stop()
                return None

            # Auto-sync collider list if user added/removed/edited a collider mesh
            coll_objs = _collect_colliders(s)
            sig = tuple((o.name, len(o.data.polygons) if o.data else 0) for o in coll_objs)
            if sig != self.mesh_sig:
                self.sync_meshes_now(bpy.context)

            now = time.perf_counter()
            real_dt = max(0.016, min(0.12, now - self.last_tick_time))
            self.last_tick_time = now
            sim_dt = 1.0 / 24.0

            dom_inv = vol_obj.matrix_world.inverted()
            p_def = presets.get_preset(s.preset_id)
            ems, self.prev_em_pos = _sample_emitter_frame(
                s, s.emitter_obj, p_def, dom_inv,
                self.nx, self.ny, self.nz,
                self.eff_dims[0], self.eff_dims[1], self.eff_dims[2],
                real_dt, self.prev_em_pos, frame=None,
            )
            fpts = _sample_field_points(
                s, s.emitter_obj, dom_inv, *self.eff_dims, scene.frame_current_final,
                self.eff_dims[0] / max(self.nx, 1),
            )
            fcols = _sample_colliders_frame(coll_objs, dom_inv)
            export_fire = (s.fuel_burn_rate > 0.001 or s.shader_fire_intensity > 0.001 or s.shader_emission_strength > 0.001)

            self.step_idx += 1
            out_vdb = os.path.join(self.cache_dir, f"_live_{self.step_idx:06d}.vdb")

            res = self._send({
                "cmd": "step",
                "dt": sim_dt,
                "vel_dt": real_dt,
                "collider_vel_scale": float(s.collider_vel_scale),
                "pressure_iters": min(int(s.pressure_iters), 16),
                "substeps": 1,
                "export_fire": bool(export_fire),
                "out_vdb": out_vdb,
                "sim": _build_sim_cfg(s),
                "emitters": ems,
                "field_points": None if fpts is None else fpts.tolist(),
                "colliders": fcols,
            })
            if not res.get("ok"):
                self.stop()
                return None

            self.last_ms = float(res.get("ms", 0.0))
            vdata = vol_obj.data
            if hasattr(vdata, "grids") and hasattr(vdata.grids, "unload"):
                vdata.grids.unload()
            vdata.is_sequence = False
            vdata.filepath = out_vdb
            vdata.update_tag()
            vol_obj.update_tag()

            # Keep only the latest 2 live VDB files on disk so cache stays tiny!
            self.prev_vdb_paths.append(out_vdb)
            while len(self.prev_vdb_paths) > 2:
                old_p = self.prev_vdb_paths.pop(0)
                try:
                    if os.path.isfile(old_p):
                        os.remove(old_p)
                except OSError:
                    pass

            fps_live = 1000.0 / max(self.last_ms, 1.0)
            s.last_stats = f"LIVE {self.nx}x{self.ny}x{self.nz} · {self.last_ms:.0f}ms ({min(fps_live, 60.0):.0f} FPS) · {len(coll_objs)} col"

            # Refresh 3D viewports cleanly
            wm = bpy.context.window_manager
            if wm:
                for win in wm.windows:
                    if win.screen:
                        for area in win.screen.areas:
                            if area.type == "VIEW_3D":
                                area.tag_redraw()
            return 0.035
        except Exception:
            self.stop()
            return None
        finally:
            self.in_tick = False

    def stop(self):
        self.running = False
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


_LIVE = _LiveInteractiveController()


def _live_timer_callback():
    return _LIVE.tick()


# ---------------------- Debounced Auto-ReSim when Moving a Static Collider
_COLLIDER_MAT_SNAPSHOT: dict[str, tuple] = {}
_AUTO_RESIM_DUE: float = 0.0
_AUTO_RESIM_IN_PROGRESS: bool = False


def _snapshot_collider_mats(coll_objs: list):
    _COLLIDER_MAT_SNAPSHOT.clear()
    for o in coll_objs:
        _COLLIDER_MAT_SNAPSHOT[o.name] = tuple(round(v, 4) for v in _mat4_to_list(o.matrix_world))


def _auto_resim_timer():
    global _AUTO_RESIM_DUE, _AUTO_RESIM_IN_PROGRESS
    if _LIVE.running or _AUTO_RESIM_DUE <= 0.0:
        return None
    rem = _AUTO_RESIM_DUE - time.perf_counter()
    if rem > 0.02:
        return rem
    _AUTO_RESIM_DUE = 0.0
    if _AUTO_RESIM_IN_PROGRESS:
        return None
    scene = bpy.context.scene
    if scene is None or not hasattr(scene, "aether_smoke"):
        return None
    s = scene.aether_smoke
    if not s.auto_resim_on_move or s.volume_obj is None or s.volume_obj.name not in bpy.data.objects:
        return None
    _AUTO_RESIM_IN_PROGRESS = True
    try:
        _run_simulation(bpy.context, s, jump_hero_frame=False)
    except Exception:
        pass
    finally:
        _AUTO_RESIM_IN_PROGRESS = False
    return None


@bpy.app.handlers.persistent
def _on_depsgraph_update(scene, depsgraph):
    global _AUTO_RESIM_DUE
    if _LIVE.running or _AUTO_RESIM_IN_PROGRESS or _BULK_UPDATING:
        return
    if scene is None or not hasattr(scene, "aether_smoke"):
        return
    s = scene.aether_smoke
    if not s.auto_resim_on_move or s.volume_obj is None or s.volume_obj.name not in bpy.data.objects:
        return
    coll_objs = _collect_colliders(s)
    if not coll_objs:
        return

    changed = False
    for o in coll_objs:
        # Don't fight playback of keyframed colliders — only auto-resim manual viewport moves
        if o.animation_data and o.animation_data.action:
            continue
        cur = tuple(round(v, 4) for v in _mat4_to_list(o.matrix_world))
        prev = _COLLIDER_MAT_SNAPSHOT.get(o.name)
        if prev is not None and cur != prev:
            changed = True
        _COLLIDER_MAT_SNAPSHOT[o.name] = cur

    if changed:
        _AUTO_RESIM_DUE = time.perf_counter() + 0.40
        if not bpy.app.timers.is_registered(_auto_resim_timer):
            bpy.app.timers.register(_auto_resim_timer, first_interval=0.42)


@bpy.app.handlers.persistent
def _on_load_pre(_dummy):
    _LIVE.stop()
    _COLLIDER_MAT_SNAPSHOT.clear()


def _run_simulation(context, s, jump_hero_frame: bool = True):
    # Stop live daemon if active so timeline sequence bake takes over cleanly
    if _LIVE.running:
        _LIVE.stop()

    vol_obj, em_obj, _bnd = _ensure_smoke_rig(context, s)
    p_def = presets.get_preset(s.preset_id)
    dx, dy, dz = tuple(float(v) for v in s.domain_size)
    base_res = int(s.quality)
    nx, ny, nz = _compute_grid_dims(base_res, (dx, dy, dz))

    # Uniform isotropic cubic voxel size (required for fast, rock-solid Cycles NanoVDB + EEVEE Volumes!)
    voxel_size = max(dx / nx, dy / ny, dz / nz)
    origin = (-0.5 * nx * voxel_size, -0.5 * ny * voxel_size, 0.0)

    cache_dir = _resolve_cache_dir(s, vol_obj.name)
    f_start = int(s.frame_start)
    f_end = max(f_start + 1, int(s.frame_end))
    n_frames = f_end - f_start + 1
    fps = float(context.scene.render.fps) / max(float(context.scene.render.fps_base), 1e-4)
    dt = 1.0 / max(fps, 1.0)
    export_fire = (s.fuel_burn_rate > 0.001 or s.shader_fire_intensity > 0.001 or s.shader_emission_strength > 0.001)

    coll_objs = _collect_colliders(s)
    npz_path, coll_meta = _export_collider_meshes(context, coll_objs, cache_dir)

    # Check if emitter OR any collider is animated/parented/constrained
    def _is_animated(o):
        return o is not None and (anim.is_animated(o) or o.parent is not None)

    any_animated = _is_animated(em_obj) or any(_is_animated(c) for c in coll_objs) \
        or (em_obj is not None and em_obj.type == "MESH" and not _is_helper(em_obj))
    orig_frame = context.scene.frame_current

    prev_em_pos = None
    dom_inv = vol_obj.matrix_world.inverted()
    eff_dx, eff_dy, eff_dz = nx * voxel_size, ny * voxel_size, nz * voxel_size

    frames_emitters = []
    frames_colliders = []
    field_pts = {}
    for idx in range(n_frames):
        frame = f_start + idx
        if any_animated:
            context.scene.frame_set(frame)
            dom_inv = vol_obj.matrix_world.inverted()
        ems_f, prev_em_pos = _sample_emitter_frame(
            s, em_obj, p_def, dom_inv, nx, ny, nz,
            eff_dx, eff_dy, eff_dz, dt, prev_em_pos, frame=frame,
        )
        frames_emitters.append(ems_f)
        if ems_f:
            fpts = _sample_field_points(s, em_obj, dom_inv, eff_dx, eff_dy, eff_dz, frame, voxel_size)
            if fpts is not None:
                field_pts[f"f{idx}"] = fpts
        if coll_objs:
            frames_colliders.append(_sample_colliders_frame(coll_objs, dom_inv))

    if any_animated and not jump_hero_frame:
        context.scene.frame_set(orig_frame)

    _snapshot_collider_mats(coll_objs)

    field_path = None
    if field_pts:
        field_path = os.path.join(cache_dir, "_aether_field_points.npz")
        np.savez(field_path, **field_pts)

    job = {
        "nx": nx, "ny": ny, "nz": nz,
        "voxel_size": voxel_size,
        "origin": list(origin),
        "cache_dir": cache_dir,
        "frame_start": f_start,
        "frame_end": f_end,
        "dt": float(dt),
        "pressure_iters": int(s.pressure_iters),
        "substeps": int(s.substeps),
        "export_fire": bool(export_fire),
        "collider_meshes_path": npz_path,
        "collider_meshes_meta": coll_meta,
        "frames_colliders": frames_colliders,
        "collider_vel_scale": float(s.collider_vel_scale),
        "sim": _build_sim_cfg(s),
        "frames_emitters": frames_emitters,
        "field_points_path": field_path,
    }

    # Unload any currently-bound VDB grids from Blender BEFORE overwriting files on disk
    # (prevents EEVEE/Cycles file contention AND forces fresh reload when re-simulating!)
    vdata = vol_obj.data
    if hasattr(vdata, "grids") and hasattr(vdata.grids, "unload"):
        vdata.grids.unload()
    vdata.filepath = ""

    job_path = os.path.join(cache_dir, "_aether_job.json")
    with open(job_path, "w", encoding="utf-8") as fh:
        json.dump(job, fh)

    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, worker_py, job_path],
        capture_output=True, text=True, timeout=max(600, n_frames * 30),
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"Worker exit {proc.returncode}")

    res = {}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            res = json.loads(line)
            break
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or proc.stderr.strip() or "Worker failed")

    elapsed = time.perf_counter() - t0
    total_bytes = int(res.get("total_bytes", 0))
    fps_sim = n_frames / max(elapsed, 1e-4)

    # Point Blender native Volume object straight at the freshly baked OpenVDB sequence
    # with Cycles & EEVEE optimal volume render settings!
    first_vdb = os.path.join(cache_dir, f"smoke_{f_start:04d}.vdb")
    vdata.filepath = first_vdb
    vdata.is_sequence = True
    vdata.frame_start = f_start
    vdata.frame_duration = n_frames
    vdata.frame_offset = 0
    if hasattr(vdata, "sequence_mode"):
        vdata.sequence_mode = "CLIP"
    vdata.render.space = "OBJECT"
    vdata.render.clipping = 0.01
    vdata.render.step_size = 0.0
    vdata.display.density = max(0.8, min(3.5, float(s.shader_density) * 0.35))
    vdata.update_tag()
    vol_obj.update_tag()

    context.scene.frame_start = min(context.scene.frame_start, f_start)
    context.scene.frame_end = max(context.scene.frame_end, f_end)
    if jump_hero_frame:
        hero = min(f_end, f_start + max(18, int(n_frames * 0.42)))
        context.scene.frame_set(hero)

    mb = total_bytes / (1024.0 * 1024.0)
    col_str = f" · {len(coll_objs)} col" if coll_objs else ""
    s.last_stats = f"{nx}x{ny}x{nz} · {n_frames}f in {elapsed:.2f}s ({fps_sim:.0f} FPS) · {mb:.1f} MB{col_str}"
    return s.last_stats


# --------------------------------------------------------------- operators
class AETHER_OT_create_and_sim(bpy.types.Operator):
    bl_idname = "aether.create_and_sim"
    bl_label = "Create & Simulate Smoke"
    bl_description = "One-click setup (Volume + Emitter + Cycles/EEVEE Multiple-Scattering Shader) and sparse Apple Metal GPU simulation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.aether_smoke
        _optimize_render_for_volumes(context.scene)
        try:
            stats = _run_simulation(context, s, jump_hero_frame=True)
        except Exception as e:
            self.report({"ERROR"}, f"Aether Smoke failed: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Aether Metal GPU: {stats}")
        return {"FINISHED"}


class AETHER_OT_optimize_render(bpy.types.Operator):
    bl_idname = "aether.optimize_render"
    bl_label = "Optimize Cycles & EEVEE Volumes"
    bl_description = "Enable multiple scattering (Cycles 4 volume bounces, fine step rate) & EEVEE volumetric shadows"

    def execute(self, context):
        _optimize_render_for_volumes(context.scene)
        self.report({"INFO"}, "Optimized Cycles (4 volume bounces, 0.5 step) & EEVEE (4px tiles + vol shadows)")
        return {"FINISHED"}


class AETHER_OT_add_rim_light(bpy.types.Operator):
    bl_idname = "aether.add_rim_light"
    bl_label = "Add Cinema Backlight"
    bl_description = "Add a rim/backlight + key light aimed at the smoke domain to illuminate thin wisps and billowing folds"

    def execute(self, context):
        s = context.scene.aether_smoke
        col = _get_or_create_collection("Aether Smoke")
        base = s.volume_obj.location.copy() if (s.volume_obj and s.volume_obj.name in bpy.data.objects) else Vector((0, 0, 0))
        dx, dy, dz = s.domain_size
        target = Vector((base.x, base.y, base.z + dz * 0.45))

        def _make_area(name, loc, energy, size, color):
            obj = bpy.data.objects.get(name)
            if obj is None:
                ldata = bpy.data.lights.new(name=name, type="AREA")
                obj = bpy.data.objects.new(name=name, object_data=ldata)
                col.objects.link(obj)
            obj.data.type = "AREA"
            obj.data.energy = energy
            obj.data.size = size
            obj.data.color = color
            obj.location = loc
            direction = target - obj.location
            obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            return obj

        span = max(dx, dy, dz)
        _make_area(
            "Aether_Rim_Backlight",
            Vector((base.x - span * 0.85, base.y + span * 1.15, base.z + dz * 0.95)),
            energy=420.0 * (span * 0.35) ** 2,
            size=span * 0.55,
            color=(0.86, 0.93, 1.0),
        )
        _make_area(
            "Aether_Key_Light",
            Vector((base.x + span * 1.10, base.y - span * 0.95, base.z + dz * 0.80)),
            energy=240.0 * (span * 0.35) ** 2,
            size=span * 0.70,
            color=(1.0, 0.96, 0.90),
        )
        _optimize_render_for_volumes(context.scene)
        self.report({"INFO"}, "Added Cinema Rim Backlight & Key Light + multiple scattering")
        return {"FINISHED"}


class AETHER_OT_resimulate(bpy.types.Operator):
    bl_idname = "aether.resimulate"
    bl_label = "Simulate (Metal GPU)"
    bl_description = "Bake the OpenVDB smoke sequence on Apple Metal GPU (supports keyframed moving colliders & emitters!)"
    bl_options = {"REGISTER"}

    def execute(self, context):
        s = context.scene.aether_smoke
        try:
            stats = _run_simulation(context, s, jump_hero_frame=False)
        except Exception as e:
            self.report({"ERROR"}, f"Aether Smoke failed: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Aether Metal GPU: {stats}")
        return {"FINISHED"}


class AETHER_OT_toggle_live(bpy.types.Operator):
    bl_idname = "aether.toggle_live"
    bl_label = "Live Interactive Smoke"
    bl_description = "Run real-time Apple Metal smoke in the viewport — grab (G), rotate (R), or scale (S) colliders to push smoke LIVE!"

    def execute(self, context):
        if _LIVE.running:
            _LIVE.stop()
            self.report({"INFO"}, "Stopped Live Interactive Smoke")
            return {"FINISHED"}
        try:
            _LIVE.start(context)
        except Exception as e:
            self.report({"ERROR"}, f"Live Interactive failed: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, "Live Interactive Smoke active — grab (G) any collider to push the smoke live!")
        return {"FINISHED"}


class AETHER_OT_live_reset(bpy.types.Operator):
    bl_idname = "aether.live_reset"
    bl_label = "Reset Live Smoke"
    bl_description = "Clear the live smoke domain and restart from empty"

    def execute(self, context):
        _LIVE.reset_fluid()
        return {"FINISHED"}


class AETHER_OT_add_collider(bpy.types.Operator):
    bl_idname = "aether.add_collider"
    bl_label = "Add Selected Collider(s)"
    bl_description = "Add selected Blender mesh object(s) as static or moving smoke colliders"

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" for o in context.selected_objects)

    def execute(self, context):
        s = context.scene.aether_smoke
        existing = {item.obj for item in s.colliders if item.obj is not None}
        added = 0
        for obj in context.selected_objects:
            if obj.type == "MESH" and obj not in existing:
                item = s.colliders.add()
                item.obj = obj
                added += 1
        _snapshot_collider_mats(_collect_colliders(s))
        if _LIVE.running:
            _LIVE.sync_meshes_now(context)
        elif added > 0 and s.volume_obj and s.volume_obj.name in bpy.data.objects:
            try:
                _run_simulation(context, s, jump_hero_frame=False)
            except Exception as e:
                self.report({"WARNING"}, f"Added collider, sim warning: {e}")
        self.report({"INFO"}, f"Added {added} mesh collider(s) — move or keyframe them to push the smoke!")
        return {"FINISHED"}


class AETHER_OT_remove_collider(bpy.types.Operator):
    bl_idname = "aether.remove_collider"
    bl_label = "Remove Collider"
    bl_description = "Remove this collider from the smoke simulation"

    index: IntProperty(default=0)

    def execute(self, context):
        s = context.scene.aether_smoke
        if 0 <= self.index < len(s.colliders):
            s.colliders.remove(self.index)
            _snapshot_collider_mats(_collect_colliders(s))
            if _LIVE.running:
                _LIVE.sync_meshes_now(context)
            elif s.volume_obj and s.volume_obj.name in bpy.data.objects:
                try:
                    _run_simulation(context, s, jump_hero_frame=False)
                except Exception:
                    pass
        return {"FINISHED"}


class AETHER_OT_clear_colliders(bpy.types.Operator):
    bl_idname = "aether.clear_colliders"
    bl_label = "Clear Colliders"
    bl_description = "Remove all smoke obstacle colliders"

    def execute(self, context):
        s = context.scene.aether_smoke
        s.colliders.clear()
        _COLLIDER_MAT_SNAPSHOT.clear()
        if _LIVE.running:
            _LIVE.sync_meshes_now(context)
        elif s.volume_obj and s.volume_obj.name in bpy.data.objects:
            try:
                _run_simulation(context, s, jump_hero_frame=False)
            except Exception:
                pass
        return {"FINISHED"}


class AETHER_OT_use_selected_emitter(bpy.types.Operator):
    bl_idname = "aether.use_selected_emitter"
    bl_label = "Use Selected as Emitter"
    bl_description = "Set the active object as the smoke emitter (supports animated objects!)"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type in {"MESH", "EMPTY"}

    def execute(self, context):
        context.scene.aether_smoke.emitter_obj = context.active_object
        self.report({"INFO"}, f"Emitter set to '{context.active_object.name}'")
        return {"FINISHED"}


def _emitter_targets(context):
    ob = context.active_object
    return [ob] if ob is not None and ob.type in {"MESH", "EMPTY"} and not _is_helper(ob) \
        and ob != context.scene.aether_smoke.volume_obj else []


def _world_box(ob):
    if ob.type == "MESH" and len(ob.bound_box) == 8:
        pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    else:
        t = ob.matrix_world.translation
        r = max(abs(v) for v in ob.matrix_world.to_scale()) * (ob.empty_display_size if ob.type == "EMPTY" else 1.0)
        pts = [t - Vector((r, r, r)), t + Vector((r, r, r))]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _path_bounds(context, ob, f0: int, f1: int):
    """World bounds of the object over frames f0..f1, its centre at f0, and whether it moves at all."""
    scene = context.scene
    cur = scene.frame_current
    step = max(1, (f1 - f0) // 60)
    scene.frame_set(f0)
    lo, hi = _world_box(ob)
    c0, size0 = (lo + hi) * 0.5, hi - lo
    moving = False
    for f in list(range(f0 + step, f1 + 1, step)) + [f1]:
        scene.frame_set(f)
        a, b = _world_box(ob)
        moving = moving or ((a + b) * 0.5 - c0).length > 1e-3 or ((b - a) - size0).length > 1e-3
        lo = Vector((min(lo.x, a.x), min(lo.y, a.y), min(lo.z, a.z)))
        hi = Vector((max(hi.x, b.x), max(hi.y, b.y), max(hi.z, b.z)))
    scene.frame_set(cur)
    return lo, hi, c0, moving


class AETHER_OT_object_preset(bpy.types.Operator):
    bl_idname = "aether.object_preset"
    bl_label = "Make Emitter"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.get_preset(props.pid)["description"] + " Makes the active object the emitter with these " \
            "settings and fits the smoke domain around it (no lights or extra objects)"

    @classmethod
    def poll(cls, context):
        return bool(_emitter_targets(context))

    @qol.tracked(QOL)
    def execute(self, context):
        s = context.scene.aether_smoke
        ob = _emitter_targets(context)[0]
        s.emitter_obj = ob
        s.preset_id = self.pid
        vol, _em, bnd = _ensure_smoke_rig(context, s)
        em = presets.get_preset(self.pid)["emitter"]
        dx, dy, dz = s.domain_size
        sc = context.scene
        lo, hi, c, moving = _path_bounds(context, ob, sc.frame_start, max(sc.frame_start + 1, sc.frame_end))
        if moving:
            s.frame_start, s.frame_end = sc.frame_start, max(sc.frame_start + 1, sc.frame_end)
        scene_box = _world_box(ob)
        size = scene_box[1] - scene_box[0]
        # the preset's domain is sized for its own small source: grow it evenly so the object fits with room
        k = max(1.0, size.x / (0.5 * dx), size.y / (0.5 * dy), size.z / (0.5 * dz))
        if k > 1.0:
            dx, dy, dz = dx * k, dy * k, dz * k
            s.domain_size = (dx, dy, dz)
        base = c - Vector(((em["pos"][0] - 0.5) * dx, (em["pos"][1] - 0.5) * dy, em["pos"][2] * dz))
        floor = scene_box[0].z - 0.05 * dz
        base.z = min(base.z, max(floor, 0.0) if scene_box[0].z >= 0.0 else floor)
        if moving:
            # Grow the domain (keeping the preset's room around the source) to cover the whole path.
            pad_xy = 0.5 * max(dx, dy) * 0.6
            base.x, base.y = 0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y)
            dx = max(dx, hi.x - lo.x + 2.0 * pad_xy)
            dy = max(dy, hi.y - lo.y + 2.0 * pad_xy)
            base.z = min(base.z, lo.z - 0.05 * dz)
            dz = max(dz, hi.z - base.z + 0.6 * dz)
            s.domain_size = (dx, dy, dz)
        vol.location = base
        bnd.location = (base.x, base.y, base.z + dz * 0.5)
        bnd.scale = (dx * 0.5, dy * 0.5, dz * 0.5)
        have = {c.obj for c in s.colliders}
        new = [c for c in colliders.scene_colliders(context, {ob, vol}) if c not in have]
        for c in new:
            s.colliders.add().obj = c
        what = "follows its animation" if moving else "emits"
        hits = f" ({len(new)} scene object(s) added as colliders)" if new else ""
        self.report({"INFO"}, f"{ob.name} {what}: {presets.get_preset(self.pid)['name']}{hits}. Press Simulate")
        return {"FINISHED"}


class AETHER_OT_demo_preset(bpy.types.Operator):
    bl_idname = "aether.demo_preset"
    bl_label = "Demo"
    bl_options = {"REGISTER", "UNDO"}
    pid: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return presets.get_preset(props.pid)["description"] + " Builds its own emitter and smoke domain at the " \
            "3D cursor and simulates"

    def execute(self, context):
        s = context.scene.aether_smoke
        if s.emitter_obj is not None and not _is_helper(s.emitter_obj):
            s.emitter_obj = bpy.data.objects.get("Aether_Emitter")
        s.preset_id = self.pid
        _optimize_render_for_volumes(context.scene)
        try:
            stats = _run_simulation(context, s, jump_hero_frame=True)
        except Exception as e:
            self.report({"ERROR"}, f"Aether Smoke failed: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Aether Metal GPU: {stats}")
        return {"FINISHED"}


class AETHER_OT_apply_preset(bpy.types.Operator):
    bl_idname = "aether.apply_preset"
    bl_label = "Reset Preset Defaults"
    bl_description = "Restore the selected smoke preset's default physics & shader values"

    def execute(self, context):
        s = context.scene.aether_smoke
        _on_preset_change(s, context)
        return {"FINISHED"}


# ------------------------------------------------------------------ UI panel
class AETHER_PT_main(bpy.types.Panel):
    bl_label = "Aether Smoke"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Aether"
    bl_order = ui_icon.order("smoke")

    @classmethod
    def poll(cls, context):
        return ui_icon.shown("smoke", context)

    def draw_header(self, context):
        self.layout.label(icon_value=ui_icon.icon("smoke"))

    def draw(self, context):
        layout = self.layout
        s = context.scene.aether_smoke

        # Hardware badge (zero Metal calls inside Blender's GUI process!)
        hdr = layout.box()
        row = hdr.row(align=True)
        row.label(text=f"GPU: {_get_gpu_label()}", icon="MEMORY")

        # Preset selector + info card
        items = [(p["id"], p["name"].split(" / ")[0]) for p in presets.PRESETS]
        preset_ui.object_presets(layout, "aether.object_preset", items, _emitter_targets(context),
                                 need="Select an object to emit from", title="Make Selected an Emitter")
        qol.draw(layout, context, QOL)
        preset_ui.scene_presets(layout, "aether.demo_preset", items,
                                note="Builds its own emitter and domain at the 3D cursor")
        prow = layout.row(align=True)
        prow.label(text=f"Current: {presets.get_preset(s.preset_id)['name']}", icon="MOD_FLUIDSIM")
        prow.operator("aether.apply_preset", text="", icon="LOOP_BACK")

        # Quality & Frame Range
        qbox = layout.box()
        qbox.prop(s, "quality", text="Detail")
        frow = qbox.row(align=True)
        frow.prop(s, "frame_start", text="Start")
        frow.prop(s, "frame_end", text="End")

        # Hero Action Buttons: Bake Sequence + Live Interactive Mode!
        act = layout.column(align=True)
        act.scale_y = 1.55
        has_rig = bool(s.volume_obj and s.volume_obj.name in bpy.data.objects)
        if has_rig:
            act.operator("aether.resimulate", text="Simulate Timeline (Metal GPU)", icon="RENDER_ANIMATION")
        else:
            act.operator("aether.create_and_sim", text="Create & Simulate Smoke", icon="MOD_FLUIDSIM")

        lrow = layout.row(align=True)
        lrow.scale_y = 1.35
        if _LIVE.running:
            lrow.operator("aether.toggle_live", text="Stop Live Interactive", icon="PAUSE", depress=True)
            lrow.operator("aether.live_reset", text="", icon="LOOP_BACK")
        else:
            lrow.operator("aether.toggle_live", text="Live Interactive Smoke", icon="PLAY")

        if s.last_stats:
            sbox = layout.box()
            sbox.scale_y = 0.85
            sbox.label(text=s.last_stats, icon="TIME")

        # Always-visible Colliders Box (Static + Moving + Live Drag!)
        cbox = layout.box()
        cbox.label(text=f"Colliders ({len(s.colliders)}) — Move to Push Smoke", icon="MOD_PHYSICS")
        crow = cbox.row(align=True)
        crow.scale_y = 1.15
        crow.operator("aether.add_collider", text="Add Selected Mesh", icon="ADD")
        if len(s.colliders):
            crow.operator("aether.clear_colliders", text="", icon="TRASH")
        for idx, item in enumerate(s.colliders):
            if item.obj:
                irow = cbox.row(align=True)
                irow.label(text=item.obj.name, icon="MESH_CUBE")
                op = irow.operator("aether.remove_collider", text="", icon="X")
                op.index = idx
        ccol = cbox.column(align=True)
        ccol.use_property_split = True
        ccol.prop(s, "collider_vel_scale")
        ccol.prop(s, "auto_resim_on_move")

        # Instant Live Shader & Cinema Render Look-Dev (no re-sim!)
        sh_box = layout.box()
        sh_hdr = sh_box.row()
        sh_hdr.prop(
            s, "show_shader",
            icon="TRIA_DOWN" if s.show_shader else "TRIA_RIGHT",
            emboss=False,
        )
        if s.show_shader:
            col = sh_box.column(align=True)
            col.use_property_split = True
            col.prop(s, "smoke_color")
            col.prop(s, "shader_density")
            col.prop(s, "shader_density_contrast")
            col.prop(s, "shader_anisotropy")
            col.prop(s, "shader_fire_intensity")
            if s.shader_fire_intensity > 0.001:
                col.prop(s, "shader_fire_tint")
                col.prop(s, "shader_temperature")
            col.prop(s, "shader_emission_strength")
            if s.shader_emission_strength > 0.001:
                col.prop(s, "shader_emission_color")
            col.separator(factor=0.35)
            rrow = sh_box.row(align=True)
            rrow.operator("aether.optimize_render", text="Multi-Scatter", icon="RENDER_STILL")
            rrow.operator("aether.add_rim_light", text="Rim Backlight", icon="LIGHT_AREA")

        # Multi-Scale Micro-Solvers & Real-World Physics Drawer
        ph_box = layout.box()
        ph_hdr = ph_box.row()
        ph_hdr.prop(
            s, "show_physics",
            icon="TRIA_DOWN" if s.show_physics else "TRIA_RIGHT",
            emboss=False,
            text="Aether Micro-Solvers & Real-World",
        )
        if s.show_physics:
            col = ph_box.column(align=True)
            col.use_property_split = True
            col.prop(s, "domain_size")
            col.prop(s, "emit_temp_c")
            col.prop(s, "lifetime_sec")
            col.prop(s, "wind")
            col.prop(s, "wind_gust")
            col.separator(factor=0.35)
            col.label(text="Multi-Scale Fluid Micro-Solvers:", icon="FORCE_TURBULENCE")
            col.prop(s, "curl_strength")
            col.prop(s, "curl_scale")
            col.prop(s, "turb_cool_boost")
            col.prop(s, "disturbance")
            col.prop(s, "disturb_scale")
            col.prop(s, "shredding")
            col.prop(s, "vorticity")
            col.prop(s, "wisp_sharpen")
            col.separator(factor=0.35)
            col.prop(s, "buoyancy")
            col.prop(s, "smoke_weight")
            col.prop(s, "fuel_burn_rate")
            col.prop(s, "expansion")
            col.prop(s, "closed_floor")
            col.prop(s, "closed_walls")
            col.prop(s, "substeps")
            col.prop(s, "pressure_iters")

        # Emitter Settings Drawer
        em_box = layout.box()
        em_hdr = em_box.row()
        em_hdr.prop(
            s, "show_emitter",
            icon="TRIA_DOWN" if s.show_emitter else "TRIA_RIGHT",
            emboss=False,
        )
        if s.show_emitter:
            col = em_box.column(align=True)
            col.use_property_split = True
            col.prop(s, "volume_obj")
            col.prop(s, "emitter_obj")
            col.operator("aether.use_selected_emitter", icon="EYEDROPPER")
            if fieldmask.has_field(s.emitter_obj):
                box = em_box.box()
                fieldmask.draw_picker(box, s, s.emitter_obj)
                box.prop(s, "emitter_field")
                if s.emitter_field:
                    box.prop(s, "field_points")
                col = em_box.column(align=True)
                col.use_property_split = True
            col.separator(factor=0.3)
            col.prop(s, "emit_density")
            col.prop(s, "emit_temp_c")
            col.prop(s, "emit_fuel")
            col.prop(s, "emit_vel")
            col.prop(s, "emit_radial")
            col.prop(s, "emit_noise")
            col.prop(s, "emit_end_frame")
            col.separator(factor=0.3)
            col.prop(s, "cache_dir")


CLASSES = (
    AetherColliderItem,
    AetherSmokeSettings,
    AETHER_OT_create_and_sim,
    AETHER_OT_resimulate,
    AETHER_OT_optimize_render,
    AETHER_OT_add_rim_light,
    AETHER_OT_toggle_live,
    AETHER_OT_live_reset,
    AETHER_OT_add_collider,
    AETHER_OT_remove_collider,
    AETHER_OT_clear_colliders,
    AETHER_OT_use_selected_emitter,
    AETHER_OT_object_preset,
    AETHER_OT_demo_preset,
    AETHER_OT_apply_preset,
    AETHER_PT_main,
) + qol.classes(QOL)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.aether_smoke = PointerProperty(type=AetherSmokeSettings)
    if _on_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister():
    ui_icon.unload()
    _LIVE.stop()
    if bpy.app.timers.is_registered(_live_timer_callback):
        bpy.app.timers.unregister(_live_timer_callback)
    if bpy.app.timers.is_registered(_auto_resim_timer):
        bpy.app.timers.unregister(_auto_resim_timer)
    if _on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update)
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    if hasattr(bpy.types.Scene, "aether_smoke"):
        del bpy.types.Scene.aether_smoke
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
