"""HeightField / Terrain SOP suite: HeightField, HeightField Noise, HeightField Erode (Thermal + Hydraulic),
HeightField Mask by Feature, HeightField Scatter, and Convert HeightField."""

import math

import bpy
import numpy as np

from .. import cook as C
from .. import noise as NZ
from .. import params as PR
from ..geo import Geo
from ..trees import APR_Node
from .sop_modeling import _quat_from_basis


# --------------------------------------------------------------------- HeightField helpers
def _hf_info(g):
    """Extract (nx, ny, sx, sy, cx, cy, H2d, M2d) from a HeightField Geo, or infer from grid points."""
    res = g.detail.get("hf_res")
    if res is not None:
        nx, ny = int(res[0]), int(res[1])
    else:
        n = g.npoints
        side = int(round(math.sqrt(max(n, 1))))
        if side * side == n and side >= 2:
            nx = ny = side
        else:
            raise C.NodeError("Input is not a HeightField grid (start with a HeightField SOP)")
    if nx * ny != g.npoints or nx < 2 or ny < 2:
        raise C.NodeError(f"HeightField resolution ({nx}x{ny}) does not match point count ({g.npoints})")
    sz = g.detail.get("hf_size")
    if sz is not None:
        sx, sy = float(sz[0]), float(sz[1])
    else:
        lo, hi = g.P.min(0), g.P.max(0)
        sx, sy = max(float(hi[0] - lo[0]), 1e-4), max(float(hi[1] - lo[1]), 1e-4)
    cen = g.detail.get("hf_center")
    if cen is not None:
        cx, cy = float(cen[0]), float(cen[1])
    else:
        lo, hi = g.P.min(0), g.P.max(0)
        cx, cy = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
    if "height" in g.point and len(g.point["height"]) == nx * ny:
        H = np.asarray(g.point["height"], np.float32).reshape(ny, nx).copy()
    else:
        H = g.P[:, 2].astype(np.float32).reshape(ny, nx).copy()
    if "mask" in g.point and len(g.point["mask"]) == nx * ny:
        M = np.asarray(g.point["mask"], np.float32).reshape(ny, nx).copy()
    else:
        M = np.ones((ny, nx), np.float32)
    return nx, ny, sx, sy, cx, cy, H, M


def _build_hf_geo(nx, ny, sx, sy, cx, cy, H, M=None, extra_point=None, base_geo=None):
    """Build or update a HeightField Geo from (ny, nx) height and mask arrays."""
    xs = np.linspace(cx - sx * 0.5, cx + sx * 0.5, nx, dtype=np.float32)
    ys = np.linspace(cy - sy * 0.5, cy + sy * 0.5, ny, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    P = np.stack([XX.reshape(-1), YY.reshape(-1), H.astype(np.float32).reshape(-1)], axis=1)

    if base_geo is not None and base_geo.npoints == nx * ny and base_geo.nprims == (nx - 1) * (ny - 1):
        g = base_geo.copy()
        g.P = P
    else:
        idx = np.arange(nx * ny, dtype=np.int64).reshape(ny, nx)
        a = idx[:-1, :-1].reshape(-1)
        b = idx[:-1, 1:].reshape(-1)
        c = idx[1:, 1:].reshape(-1)
        d = idx[1:, :-1].reshape(-1)
        quads = np.stack([a, b, c, d], axis=1)
        g = Geo(P, quads)

    g.point["height"] = H.astype(np.float32).reshape(-1)
    if M is not None:
        g.point["mask"] = np.clip(M.astype(np.float32), 0.0, 1.0).reshape(-1)
    elif "mask" not in g.point:
        g.point["mask"] = np.ones(nx * ny, np.float32)
    if extra_point:
        for k, v in extra_point.items():
            g.point[k] = np.asarray(v, np.float32).reshape(-1)
    g.detail["hf_res"] = np.array([nx, ny], np.int32)
    g.detail["hf_size"] = np.array([sx, sy], np.float32)
    g.detail["hf_center"] = np.array([cx, cy], np.float32)
    return g


def _hf_normals_slope(H, dx, dy):
    """Return (N_3d (ny, nx, 3), slope_deg (ny, nx), curvature (ny, nx))."""
    gy, gx = np.gradient(H.astype(np.float64), dy, dx)
    nz = np.ones_like(gx)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    N = np.stack([-gx * inv, -gy * inv, nz * inv], axis=-1).astype(np.float32)
    slope_deg = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)
    # Laplacian curvature (positive on ridges/peaks, negative in valleys)
    lap = (
        np.roll(H, 1, 0) + np.roll(H, -1, 0) + np.roll(H, 1, 1) + np.roll(H, -1, 1) - 4.0 * H
    )
    lap[0, :] = lap[-1, :] = lap[:, 0] = lap[:, -1] = 0.0
    curv = (-lap / max(dx * dy, 1e-6)).astype(np.float32)
    return N, slope_deg, curv


def _blur2d(A, iters=1):
    out = A.astype(np.float32).copy()
    for _ in range(max(0, int(iters))):
        p = np.pad(out, 1, mode="edge")
        out = (
            4.0 * p[1:-1, 1:-1]
            + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            + 0.5 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        ) / 10.0
    return out


# --------------------------------------------------------------------- 1. HeightField
class APR_SOP_heightfield(APR_Node, bpy.types.Node):
    """Create a 2D HeightField terrain grid ready for noise, erosion, masking, and scattering"""
    bl_idname = "APR_SOP_heightfield"
    bl_label = "HeightField"
    bl_icon = "RNDCURVE"
    CATEGORY = "Terrain"
    INPUTS = ()
    PARAMS = (
        ("Size", ["size_x", "size_y", "center"]),
        ("Grid", ["res_x", "res_y", "initial_height"]),
    )
    size_x: PR.F("Size X", 20.0, min=0.1, smax=1000.0, desc="Terrain width along the X axis (meters)")
    size_y: PR.F("Size Y", 20.0, min=0.1, smax=1000.0, desc="Terrain depth along the Y axis (meters)")
    center: PR.V("Center", (0.0, 0.0), size=2, subtype="NONE", desc="Horizontal XY center position of the terrain grid")
    res_x: PR.I("Resolution X", 64, min=4, max=512, smax=256, desc="Number of height samples along X (higher = finer terrain detail)")
    res_y: PR.I("Resolution Y", 64, min=4, max=512, smax=256, desc="Number of height samples along Y")
    initial_height: PR.F("Initial Height", 0.0, desc="Starting flat elevation (Z) across the terrain")

    def cook(self, ctx, ins, p):
        nx, ny = max(2, int(p["res_x"])), max(2, int(p["res_y"]))
        H = np.full((ny, nx), float(p["initial_height"]), np.float32)
        M = np.ones((ny, nx), np.float32)
        return _build_hf_geo(nx, ny, p["size_x"], p["size_y"], p["center"][0], p["center"][1], H, M)


# --------------------------------------------------------------------- 2. HeightField Noise
_HF_NOISE_TYPES = [
    ("PERLIN", "Perlin fBm", "Classic smooth multi-octave Perlin fractal terrain"),
    ("RIDGED", "Ridged Multifractal", "Sharp alpine mountain ridges and jagged crests"),
    ("BILLOWY", "Billowy", "Rounded rolling hills and soft dunes"),
    ("WORLEY", "Worley Cellular", "Cratered / rocky cellular height basins"),
    ("TERRACE", "Terraced", "Stepped plateau mesas and stratified cliff shelves"),
]
_HF_BLEND = [
    ("ADD", "Add", "Add noise displacement onto existing height"),
    ("MAX", "Max", "Take the higher elevation between existing height and noise"),
    ("MIN", "Min", "Take the lower elevation between existing height and noise"),
    ("MULTIPLY", "Multiply", "Multiply existing height by positive noise field"),
    ("REPLACE", "Replace", "Replace existing height directly with noise"),
]


class APR_SOP_hf_noise(APR_Node, bpy.types.Node):
    """Layer procedural Perlin, Ridged, Billowy, Worley, or Terraced terrain noise onto a HeightField"""
    bl_idname = "APR_SOP_hf_noise"
    bl_label = "HeightField Noise"
    bl_icon = "MOD_DISPLACE"
    CATEGORY = "Terrain"
    PARAMS = (
        ("Noise", ["noise_type", "blend", "amplitude", "frequency", "octaves", "roughness", "lacunarity"]),
        ("Shaping", ["terrace_steps", "offset", "seed", "use_mask"]),
    )
    noise_type: PR.E("Noise Type", _HF_NOISE_TYPES, "RIDGED", desc="Procedural terrain heightfield noise pattern")
    blend: PR.E("Blend Mode", _HF_BLEND, "ADD", desc="How the noise combines with the incoming heightfield")
    amplitude: PR.F("Amplitude", 4.0, smax=50.0, desc="Maximum vertical elevation displacement of the noise (meters)")
    frequency: PR.F("Element Size", 0.12, min=0.001, smax=2.0, desc="Spatial frequency of the largest terrain features (higher = tighter peaks)")
    octaves: PR.I("Octaves", 5, min=1, max=10, desc="Number of fractal detail layers accumulated")
    roughness: PR.F("Roughness", 0.5, min=0.05, max=0.95, desc="Amplitude persistence of each successive octave")
    lacunarity: PR.F("Lacunarity", 2.05, min=1.1, max=4.0, desc="Frequency multiplier per octave")
    terrace_steps: PR.I("Terrace Steps", 6, min=2, max=40, desc="Number of horizontal elevation plateaus when Noise Type is Terraced")
    offset: PR.V("Offset", (0.0, 0.0, 0.0), desc="3D noise coordinate offset for sliding the terrain pattern")
    seed: PR.F("Seed", 0.0, desc="Seed offset producing a different terrain layout")
    use_mask: PR.B("Respect Mask", True, desc="Modulate noise strength by the HeightField's `mask` attribute")

    def parm_visible(self, name):
        if name == "terrace_steps":
            return self.noise_type == "TERRACE"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        nx, ny, sx, sy, cx, cy, H, M = _hf_info(g)
        pts = np.stack([g.P[:, 0], g.P[:, 1], np.full(g.npoints, p["seed"] * 7.13, np.float32)], axis=1)
        freq = float(p["frequency"])
        off = np.asarray(p["offset"], np.float64) + np.array([p["seed"] * 13.7, p["seed"] * 5.3, 0.0])
        octs = max(1, int(p["octaves"]))
        rough = float(p["roughness"])
        lac = float(p["lacunarity"])
        nt = p["noise_type"]

        if nt == "PERLIN":
            val = NZ.fbm(pts, octaves=octs, lacunarity=lac, roughness=rough, freq=freq, offset=off)
        elif nt == "RIDGED":
            Q = pts.astype(np.float64) * freq + off
            total = np.zeros(len(Q), np.float64)
            amp, norm, weight = 1.0, 0.0, np.ones(len(Q), np.float64)
            for o in range(octs):
                n = 1.0 - np.abs(NZ.perlin(Q + o * 19.7))
                n = n * n * weight
                weight = np.clip(n * 1.6, 0.0, 1.0)
                total += n * amp
                norm += amp
                amp *= rough
                Q = Q * lac
            val = total / max(norm, 1e-9)
        elif nt == "BILLOWY":
            Q = pts.astype(np.float64) * freq + off
            total = np.zeros(len(Q), np.float64)
            amp, norm = 1.0, 0.0
            for o in range(octs):
                total += np.abs(NZ.perlin(Q + o * 17.3)) * amp
                norm += amp
                amp *= rough
                Q = Q * lac
            val = total / max(norm, 1e-9)
        elif nt == "WORLEY":
            Q = pts.astype(np.float64) * freq + off
            cell = np.floor(Q)
            best = np.full(len(Q), 1e9, np.float64)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    c = cell + np.array([dx, dy, 0.0])
                    h1 = NZ.hash01(c[:, 0] * 127.1 + c[:, 1] * 311.7, p["seed"] + 1.0)
                    h2 = NZ.hash01(c[:, 0] * 269.5 + c[:, 1] * 183.3, p["seed"] + 2.0)
                    fp = np.stack([c[:, 0] + h1, c[:, 1] + h2, Q[:, 2]], axis=1)
                    d = np.linalg.norm(Q - fp, axis=1)
                    best = np.minimum(best, d)
            val = np.clip(best, 0.0, 1.5)
        else:  # TERRACE
            raw = NZ.fbm(pts, octaves=octs, lacunarity=lac, roughness=rough, freq=freq, offset=off) * 0.5 + 0.5
            steps = max(2, int(p["terrace_steps"]))
            s = raw * steps
            f = s - np.floor(s)
            smooth_f = np.clip((f - 0.15) / 0.25, 0.0, 1.0)
            smooth_f = smooth_f * smooth_f * (3.0 - 2.0 * smooth_f)
            val = (np.floor(s) + smooth_f) / steps

        disp = (val * float(p["amplitude"])).reshape(ny, nx).astype(np.float32)
        w = M if p["use_mask"] else 1.0
        b = p["blend"]
        if b == "ADD":
            H2 = H + disp * w
        elif b == "MAX":
            H2 = H * (1.0 - w) + np.maximum(H, disp) * w
        elif b == "MIN":
            H2 = H * (1.0 - w) + np.minimum(H, disp) * w
        elif b == "MULTIPLY":
            H2 = H * (1.0 - w + w * np.maximum(disp, 0.0))
        else:
            H2 = H * (1.0 - w) + disp * w
        return _build_hf_geo(nx, ny, sx, sy, cx, cy, H2, M, base_geo=g)


# --------------------------------------------------------------------- 3. HeightField Erode
class APR_SOP_hf_erode(APR_Node, bpy.types.Node):
    """Simulate Thermal (talus slippage) and Hydraulic (water flow & sediment) terrain erosion"""
    bl_idname = "APR_SOP_hf_erode"
    bl_label = "HeightField Erode"
    bl_icon = "MOD_OCEAN"
    CATEGORY = "Terrain"
    PARAMS = (
        ("Simulation", ["iterations", "use_mask"]),
        ("Hydraulic", ["hydro_rate", "rainfall", "sediment_capacity", "deposition_rate", "evaporation"]),
        ("Thermal", ["thermal_rate", "talus_angle"]),
    )
    iterations: PR.I("Iterations", 24, min=1, max=300, smax=80, desc="Number of erosion solver iterations (more = deeper valleys and smoother talus slopes)")
    use_mask: PR.B("Respect Mask", True, desc="Restrict erosion intensity by the HeightField's `mask` attribute")
    hydro_rate: PR.F("Hydraulic Strength", 0.35, min=0.0, smax=2.0, desc="Strength of rainfall water carving gullies and river channels")
    rainfall: PR.F("Rainfall", 0.04, min=0.0, smax=0.5, desc="Water volume added per cell each iteration")
    sediment_capacity: PR.F("Sediment Capacity", 2.0, min=0.1, smax=10.0, desc="Maximum soil carried per unit of water flow speed")
    deposition_rate: PR.F("Deposition Rate", 0.35, min=0.0, max=1.0, desc="Rate at which excess sediment settles onto flat valley floors")
    evaporation: PR.F("Evaporation", 0.15, min=0.01, max=0.95, desc="Fraction of surface water lost each iteration")
    thermal_rate: PR.F("Thermal Strength", 0.25, min=0.0, max=1.0, desc="Strength of cliff crumbling and talus scree accumulation")
    talus_angle: PR.F("Talus Angle", 34.0, min=5.0, max=80.0, desc="Maximum stable slope angle in degrees before rock slides downhill")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        nx, ny, sx, sy, cx, cy, H0, M = _hf_info(g)
        H = H0.astype(np.float64).copy()
        dx = sx / max(nx - 1, 1)
        dy = sy / max(ny - 1, 1)
        cell = 0.5 * (dx + dy)
        wmask = M.astype(np.float64) if p["use_mask"] else np.ones_like(H)

        water = np.zeros_like(H)
        sed = np.zeros_like(H)
        flow_acc = np.zeros_like(H)
        debris_acc = np.zeros_like(H)
        sed_dep_acc = np.zeros_like(H)

        iters = max(1, int(p["iterations"]))
        rain = float(p["rainfall"])
        h_rate = float(p["hydro_rate"])
        cap_k = float(p["sediment_capacity"])
        dep_r = float(p["deposition_rate"])
        evap = float(p["evaporation"])
        t_rate = float(p["thermal_rate"])
        max_dh = math.tan(math.radians(float(p["talus_angle"]))) * cell

        # 4 cardinal neighbor offsets
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1))

        for it in range(iters):
            C.check_cancel()
            if it % 4 == 0:
                C.set_progress(it / iters, self.name)

            # --- 1. Hydraulic erosion step (vectorized multi-direction flow)
            if h_rate > 1e-6:
                water += rain * wmask
                surf = H + water
                diffs = []
                total_pos = np.zeros_like(H)
                for oy, ox in nbrs:
                    sh = np.roll(np.roll(surf, oy, axis=0), ox, axis=1)
                    d = np.maximum(surf - sh, 0.0)
                    # zero border wrap
                    if oy == -1:
                        d[-1, :] = 0.0
                    elif oy == 1:
                        d[0, :] = 0.0
                    if ox == -1:
                        d[:, -1] = 0.0
                    elif ox == 1:
                        d[:, 0] = 0.0
                    diffs.append((oy, ox, d))
                    total_pos += d

                denom = np.maximum(total_pos, 1e-9)
                outflow = np.minimum(water, total_pos * 0.25)
                flow_acc += outflow

                new_water = water - outflow
                new_sed = sed * np.where(water > 1e-9, np.clip(1.0 - outflow / np.maximum(water, 1e-9), 0.0, 1.0), 1.0)
                sed_out = sed - new_sed

                for oy, ox, d in diffs:
                    frac = np.where(total_pos > 1e-9, d / denom, 0.0)
                    fw = outflow * frac
                    fs = sed_out * frac
                    new_water += np.roll(np.roll(fw, -oy, axis=0), -ox, axis=1)
                    new_sed += np.roll(np.roll(fs, -oy, axis=0), -ox, axis=1)

                # Local slope magnitude
                gy, gx = np.gradient(H, dy, dx)
                slope = np.sqrt(gx * gx + gy * gy)
                cap = np.maximum(slope, 0.02) * outflow * cap_k
                erode = np.maximum(cap - new_sed, 0.0) * h_rate * 0.25 * wmask
                erode = np.minimum(erode, 0.25 * cell)
                deposit = np.maximum(new_sed - cap, 0.0) * dep_r
                H = H - erode + deposit
                sed = np.maximum(new_sed + erode - deposit, 0.0)
                sed_dep_acc += deposit
                water = new_water * (1.0 - evap)

            # --- 2. Thermal talus erosion step
            if t_rate > 1e-6:
                d_total = np.zeros_like(H)
                max_ex = np.zeros_like(H)
                ex_list = []
                for oy, ox in nbrs:
                    nh = np.roll(np.roll(H, oy, axis=0), ox, axis=1)
                    dh = H - nh
                    ex = np.maximum(dh - max_dh, 0.0)
                    if oy == -1:
                        ex[-1, :] = 0.0
                    elif oy == 1:
                        ex[0, :] = 0.0
                    if ox == -1:
                        ex[:, -1] = 0.0
                    elif ox == 1:
                        ex[:, 0] = 0.0
                    ex_list.append((oy, ox, ex))
                    d_total += ex
                    max_ex = np.maximum(max_ex, ex)

                move = 0.5 * t_rate * max_ex * wmask
                H -= move
                debris_acc += move
                denom = np.maximum(d_total, 1e-9)
                for oy, ox, ex in ex_list:
                    add = move * np.where(d_total > 1e-9, ex / denom, 0.0)
                    H += np.roll(np.roll(add, -oy, axis=0), -ox, axis=1)

        # Normalize diagnostic layers for shader / mask use
        flow_n = flow_acc / max(float(flow_acc.max()), 1e-6)
        sed_n = sed_dep_acc / max(float(sed_dep_acc.max()), 1e-6)
        deb_n = debris_acc / max(float(debris_acc.max()), 1e-6)
        bedrock = np.minimum(H, H0)
        extra = {
            "flow": flow_n.astype(np.float32),
            "sediment": sed_n.astype(np.float32),
            "debris": deb_n.astype(np.float32),
            "bedrock": bedrock.astype(np.float32),
        }
        return _build_hf_geo(nx, ny, sx, sy, cx, cy, H.astype(np.float32), M, extra_point=extra, base_geo=g)


# --------------------------------------------------------------------- 4. HeightField Mask by Feature
_HF_MASK_FEAT = [
    ("SLOPE", "Slope", "Mask terrain by surface steepness in degrees"),
    ("HEIGHT", "Height", "Mask terrain by elevation band"),
    ("CURVATURE", "Peaks & Valleys", "Mask ridges (positive) or valleys (negative) via curvature"),
    ("DIRECTION", "Direction", "Mask slopes facing a given compass/sun direction"),
    ("FLOW", "Erosion Flow", "Mask river channels and gullies from HeightField Erode's `flow` attribute"),
]
_HF_COMBINE = [
    ("REPLACE", "Replace", "Replace existing mask"),
    ("MULTIPLY", "Multiply", "Intersect with existing mask"),
    ("ADD", "Add", "Add onto existing mask (clamped to 1)"),
    ("SUBTRACT", "Subtract", "Subtract from existing mask (clamped to 0)"),
    ("MAX", "Maximum", "Union with existing mask"),
]


class APR_SOP_hf_mask_feature(APR_Node, bpy.types.Node):
    """Generate a HeightField mask from Slope, Height, Peaks/Valleys curvature, Direction, or Flow"""
    bl_idname = "APR_SOP_hf_mask_feature"
    bl_label = "HeightField Mask by Feature"
    bl_icon = "MOD_MASK"
    CATEGORY = "Terrain"
    PARAMS = (
        ("Feature", ["feature", "combine", "min_val", "max_val", "falloff"]),
        ("Options", ["direction", "invert", "blur_iters"]),
    )
    feature: PR.E("Feature", _HF_MASK_FEAT, "SLOPE", desc="Terrain geometric property used to compute the 0..1 mask")
    combine: PR.E("Combine", _HF_COMBINE, "REPLACE", desc="How the new feature mask blends with the incoming `mask`")
    min_val: PR.F("Min Value", 0.0, desc="Lower threshold (degrees for Slope, meters for Height, 0..1 for Flow/Direction)")
    max_val: PR.F("Max Value", 35.0, desc="Upper threshold (degrees for Slope, meters for Height, 0..1 for Flow/Direction)")
    falloff: PR.F("Falloff", 5.0, min=0.0, desc="Soft transition width outside [Min Value, Max Value]")
    direction: PR.V("Direction", (0.7, 0.7, 0.2), desc="Target normal vector when Feature is Direction (e.g. sun or wind side)")
    invert: PR.B("Invert", False, desc="Flip the resulting mask (1 - mask)")
    blur_iters: PR.I("Blur Passes", 1, min=0, max=20, desc="Smoothing passes softening jagged mask edges")

    def parm_visible(self, name):
        if name == "direction":
            return self.feature == "DIRECTION"
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        nx, ny, sx, sy, cx, cy, H, M0 = _hf_info(g)
        dx = sx / max(nx - 1, 1)
        dy = sy / max(ny - 1, 1)
        N, slope, curv = _hf_normals_slope(H, dx, dy)
        feat = p["feature"]
        if feat == "SLOPE":
            val = slope
        elif feat == "HEIGHT":
            val = H
        elif feat == "CURVATURE":
            val = curv
        elif feat == "DIRECTION":
            d = np.asarray(p["direction"], np.float32)
            d /= max(float(np.linalg.norm(d)), 1e-9)
            val = np.clip(np.sum(N * d[None, None, :], axis=-1), 0.0, 1.0)
        else:  # FLOW
            if "flow" in g.point and len(g.point["flow"]) == nx * ny:
                val = np.asarray(g.point["flow"], np.float32).reshape(ny, nx)
            else:
                val = np.zeros_like(H)

        lo, hi = float(p["min_val"]), float(p["max_val"])
        if hi < lo:
            lo, hi = hi, lo
        fo = max(float(p["falloff"]), 1e-6)
        m_lo = np.clip((val - (lo - fo)) / fo, 0.0, 1.0)
        m_hi = np.clip(((hi + fo) - val) / fo, 0.0, 1.0)
        M = m_lo * m_hi
        if p["invert"]:
            M = 1.0 - M
        if p["blur_iters"] > 0:
            M = _blur2d(M, p["blur_iters"])
        M = np.clip(M, 0.0, 1.0)

        comb = p["combine"]
        if comb == "MULTIPLY":
            M = M0 * M
        elif comb == "ADD":
            M = np.clip(M0 + M, 0.0, 1.0)
        elif comb == "SUBTRACT":
            M = np.clip(M0 - M, 0.0, 1.0)
        elif comb == "MAX":
            M = np.maximum(M0, M)
        return _build_hf_geo(nx, ny, sx, sy, cx, cy, H, M, base_geo=g)


# --------------------------------------------------------------------- 5. HeightField Scatter
class APR_SOP_hf_scatter(APR_Node, bpy.types.Node):
    """Scatter oriented points across a HeightField weighted by mask, slope, and height with minimum spacing"""
    bl_idname = "APR_SOP_hf_scatter"
    bl_label = "HeightField Scatter"
    bl_icon = "OUTLINER_OB_POINTCLOUD"
    CATEGORY = "Terrain"
    PARAMS = (
        ("Distribution", ["count", "min_spacing", "use_mask", "seed"]),
        ("Filters", ["max_slope", "align_normal", "pscale_min", "pscale_max"]),
    )
    count: PR.I("Target Count", 300, min=1, max=100000, smax=5000, desc="Maximum number of points scattered across the terrain")
    min_spacing: PR.F("Min Spacing", 0.35, min=0.0, smax=20.0, desc="Minimum horizontal distance between scattered points (Poisson-disk rejection)")
    use_mask: PR.B("Weight by Mask", True, desc="Use the HeightField `mask` attribute as placement probability")
    seed: PR.I("Seed", 42, min=0, desc="Random seed controlling point placement and scales")
    max_slope: PR.F("Max Slope (deg)", 45.0, min=0.0, max=90.0, desc="Skip terrain cells steeper than this slope angle")
    align_normal: PR.F("Align to Normal", 0.35, min=0.0, max=1.0, desc="Blend point up-axis between world +Z (0) and terrain surface normal (1)")
    pscale_min: PR.F("Min Scale", 0.6, min=0.01, smax=10.0, desc="Minimum random `pscale` assigned to scattered points")
    pscale_max: PR.F("Max Scale", 1.4, min=0.01, smax=10.0, desc="Maximum random `pscale` assigned to scattered points")

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return Geo()
        nx, ny, sx, sy, cx, cy, H, M = _hf_info(g)
        dx = sx / max(nx - 1, 1)
        dy = sy / max(ny - 1, 1)
        N_grid, slope_grid, _ = _hf_normals_slope(H, dx, dy)

        w = (M.copy() if p["use_mask"] else np.ones_like(M)).astype(np.float64)
        w[slope_grid > float(p["max_slope"])] = 0.0
        w = np.maximum(w, 0.0).reshape(-1)
        tot = float(w.sum())
        if tot <= 1e-12:
            return Geo()
        prob = w / tot

        rng = np.random.default_rng(int(p["seed"]))
        target = max(1, int(p["count"]))
        min_d = max(0.0, float(p["min_spacing"]))
        n_cand = target if min_d <= 1e-6 else min(target * 6, 200000)

        cell_idx = rng.choice(nx * ny, size=n_cand, p=prob)
        iy = cell_idx // nx
        ix = cell_idx % nx
        # Jitter inside cell + bilinear height interpolation
        jx = rng.uniform(-0.5, 0.5, size=n_cand)
        jy = rng.uniform(-0.5, 0.5, size=n_cand)
        fx = np.clip(ix + jx, 0.0, nx - 1.0001)
        fy = np.clip(iy + jy, 0.0, ny - 1.0001)
        x0 = fx.astype(np.int64)
        y0 = fy.astype(np.int64)
        tx = fx - x0
        ty = fy - y0
        h_val = (
            H[y0, x0] * (1 - tx) * (1 - ty)
            + H[y0, x0 + 1] * tx * (1 - ty)
            + H[y0 + 1, x0] * (1 - tx) * ty
            + H[y0 + 1, x0 + 1] * tx * ty
        )
        px = (cx - sx * 0.5) + fx * dx
        py = (cy - sy * 0.5) + fy * dy
        P = np.stack([px, py, h_val], axis=1).astype(np.float32)
        N_pts = N_grid[y0, x0]
        sl_pts = slope_grid[y0, x0]

        # Spatial-hash minimum-spacing rejection
        if min_d > 1e-6:
            inv_d = 1.0 / min_d
            r2 = min_d * min_d
            grid = {}
            keep = []
            for i in range(len(P)):
                gx_i = int(math.floor(P[i, 0] * inv_d))
                gy_i = int(math.floor(P[i, 1] * inv_d))
                ok = True
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        for j in grid.get((gx_i + ox, gy_i + oy), ()):
                            ddx = P[i, 0] - P[j, 0]
                            ddy = P[i, 1] - P[j, 1]
                            if ddx * ddx + ddy * ddy < r2:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if ok:
                    grid.setdefault((gx_i, gy_i), []).append(i)
                    keep.append(i)
                    if len(keep) >= target:
                        break
            keep = np.asarray(keep, np.int64)
            P, N_pts, sl_pts = P[keep], N_pts[keep], sl_pts[keep]

        k = len(P)
        if k == 0:
            return Geo()
        out = Geo(P)
        align = float(p["align_normal"])
        world_up = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (k, 1))
        up_vec = world_up * (1.0 - align) + N_pts * align
        up_vec /= np.maximum(np.linalg.norm(up_vec, axis=1, keepdims=True), 1e-9)
        ang = rng.uniform(0.0, math.tau, size=k).astype(np.float32)
        fwd = np.stack([np.cos(ang), np.sin(ang), np.zeros(k, np.float32)], axis=1)
        # Orthogonalize forward against up_vec
        fwd = fwd - np.sum(fwd * up_vec, axis=1, keepdims=True) * up_vec
        fwd /= np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)

        out.point["N"] = up_vec.astype(np.float32)
        out.point["up"] = up_vec.astype(np.float32)
        out.point["orient"] = _quat_from_basis(fwd, up_vec)
        lo_s, hi_s = float(p["pscale_min"]), float(p["pscale_max"])
        if hi_s < lo_s:
            lo_s, hi_s = hi_s, lo_s
        out.point["pscale"] = rng.uniform(lo_s, hi_s, size=k).astype(np.float32)
        out.point["slope"] = sl_pts.astype(np.float32)
        out.point["height"] = P[:, 2].astype(np.float32)
        return out


# --------------------------------------------------------------------- 6. Convert HeightField
class APR_SOP_hf_convert(APR_Node, bpy.types.Node):
    """Convert a HeightField into a clean polygon terrain mesh with UVs, normals, optional solid base skirt, and color preview"""
    bl_idname = "APR_SOP_hf_convert"
    bl_label = "Convert HeightField"
    bl_icon = "MESH_GRID"
    CATEGORY = "Terrain"
    PARAMS = (
        ("Mesh", ["add_skirt", "base_height", "compute_uv", "compute_normals"]),
        ("Preview", ["color_mode"]),
    )
    add_skirt: PR.B("Solid Base Skirt", False, desc="Extrude the outer perimeter down to Base Height and cap the bottom for a watertight terrain block")
    base_height: PR.F("Base Height", -2.0, desc="World Z elevation of the bottom cap when Solid Base Skirt is enabled")
    compute_uv: PR.B("Generate UVs", True, desc="Create planar 0..1 vertex `uv` coordinates across the terrain")
    compute_normals: PR.B("Compute Normals", True, desc="Write smooth terrain surface normals to point attribute `N`")
    color_mode: PR.E(
        "Color Preview",
        [
            ("NONE", "Keep Existing", "Leave existing Cd untouched"),
            ("TERRAIN", "Terrain Biome", "Auto-color valleys green, slopes rock-gray, and high peaks snow-white"),
            ("MASK", "Mask Heatmap", "Visualize the `mask` attribute in vertex colors"),
            ("FLOW", "Erosion Flow", "Highlight water flow channels in blue and sediment in tan"),
        ],
        "TERRAIN",
        desc="Optional automatic vertex color (`Cd`) preview baked onto the converted terrain mesh",
    )

    def parm_visible(self, name):
        if name == "base_height":
            return self.add_skirt
        return True

    def cook(self, ctx, ins, p):
        g = ins.first()
        if not g.npoints:
            return g
        nx, ny, sx, sy, cx, cy, H, M = _hf_info(g)
        dx = sx / max(nx - 1, 1)
        dy = sy / max(ny - 1, 1)
        N_grid, slope_grid, _ = _hf_normals_slope(H, dx, dy)
        out = g.copy(deep=True)
        n_top = nx * ny

        if p["compute_normals"]:
            out.point["N"] = N_grid.reshape(-1, 3).astype(np.float32)

        cm = p["color_mode"]
        if cm != "NONE":
            if cm == "MASK":
                mv = M.reshape(-1)
                Cd = np.stack([mv, mv * 0.55 + 0.1, (1.0 - mv) * 0.35], axis=1)
            elif cm == "FLOW":
                fl = np.asarray(g.point.get("flow", np.zeros(n_top, np.float32)), np.float32)
                sd = np.asarray(g.point.get("sediment", np.zeros(n_top, np.float32)), np.float32)
                base = np.tile(np.array([0.42, 0.39, 0.34], np.float32), (n_top, 1))
                sand = np.array([0.76, 0.65, 0.45], np.float32)
                water_c = np.array([0.12, 0.48, 0.88], np.float32)
                t_s = np.clip(sd * 2.5, 0.0, 1.0)[:, None]
                t_f = np.clip(fl * 2.5, 0.0, 1.0)[:, None]
                Cd = base * (1.0 - t_s) + sand * t_s
                Cd = Cd * (1.0 - t_f) + water_c * t_f
            else:  # TERRAIN biome
                hf = H.reshape(-1)
                hmin, hmax = float(hf.min()), float(hf.max())
                hn = (hf - hmin) / max(hmax - hmin, 1e-4)
                sl = np.clip(slope_grid.reshape(-1) / 50.0, 0.0, 1.0)
                grass = np.array([0.24, 0.46, 0.18], np.float32)
                rock = np.array([0.42, 0.40, 0.37], np.float32)
                snow = np.array([0.92, 0.94, 0.96], np.float32)
                t_rock = np.clip(sl * 1.4, 0.0, 1.0)[:, None]
                Cd = grass * (1.0 - t_rock) + rock * t_rock
                t_snow = np.clip((hn - 0.72) / 0.22 * (1.0 - sl * 0.7), 0.0, 1.0)[:, None]
                Cd = Cd * (1.0 - t_snow) + snow * t_snow
            out.point["Cd"] = np.clip(Cd, 0.0, 1.0).astype(np.float32)

        if p["add_skirt"]:
            bz = float(p["base_height"])
            # Perimeter indices ordered CCW around outer boundary
            top_ring = (
                list(range(0, nx))
                + [r * nx + (nx - 1) for r in range(1, ny)]
                + [(ny - 1) * nx + c for c in range(nx - 2, -1, -1)]
                + [r * nx for r in range(ny - 2, 0, -1)]
            )
            m = len(top_ring)
            bot_pts = out.P[top_ring].copy()
            bot_pts[:, 2] = bz
            P_all = np.vstack([out.P, bot_pts]).astype(np.float32)
            # Rebuild prim list with top quads + side skirt quads + bottom ngon
            prims = [out.verts[out.starts[i]:out.starts[i + 1]].tolist() for i in range(out.nprims)]
            for k in range(m):
                t0 = top_ring[k]
                t1 = top_ring[(k + 1) % m]
                b0 = n_top + k
                b1 = n_top + ((k + 1) % m)
                prims.append([t0, b0, b1, t1])
            prims.append([n_top + k for k in range(m - 1, -1, -1)])
            solid = Geo(P_all, prims)
            for attr_name, arr in out.point.items():
                if len(arr) == n_top:
                    pad = arr[top_ring]
                    solid.point[attr_name] = np.concatenate([arr, pad], axis=0)
            out = solid

        if p["compute_uv"] and out.nverts:
            vP = out.P[out.verts]
            u = (vP[:, 0] - (cx - sx * 0.5)) / max(sx, 1e-6)
            v = (vP[:, 1] - (cy - sy * 0.5)) / max(sy, 1e-6)
            out.vertex["uv"] = np.stack([u, v, np.zeros_like(u)], axis=1).astype(np.float32)

        return out


CLASSES = (
    APR_SOP_heightfield,
    APR_SOP_hf_noise,
    APR_SOP_hf_erode,
    APR_SOP_hf_mask_feature,
    APR_SOP_hf_scatter,
    APR_SOP_hf_convert,
)
