"""Cloud types and the density generator.

Every type builds a coarse shape field from blobs (ellipsoids) and/or layers in normalised space
(longest horizontal side = 1, z up from 0), seeded so no two clouds match. A shared pipeline then
domain-warps, erodes the edges with fractal noise and maps the result to fog density."""

import math

import numpy as np

from .noise import Noise

# id, label, description, icon
TYPES = (
    ("CUMULUS", "Cumulus", "Fair-weather puffy cloud: flat base, cauliflower top", "OUTLINER_OB_VOLUME"),
    ("CONGESTUS", "Towering Cumulus", "Cumulus congestus: tall, stacked billowing tower", "SORT_DESC"),
    ("CUMULONIMBUS", "Cumulonimbus", "Thunderstorm tower with a spreading anvil top", "LIGHT_SUN"),
    ("STRATUS", "Stratus", "Flat, even overcast sheet", "ALIGN_JUSTIFY"),
    ("STRATOCUMULUS", "Stratocumulus", "Lumpy deck of rolls and patches with gaps", "MESH_GRID"),
    ("ALTOCUMULUS", "Altocumulus", "Mackerel sky: rows of small puffs", "PARTICLES"),
    ("CIRROCUMULUS", "Cirrocumulus", "High, tiny rippled cloudlets", "STICKY_UVS_DISABLE"),
    ("CIRRUS", "Cirrus", "High wispy streaks and hooked mares' tails", "FORCE_WIND"),
    ("NIMBOSTRATUS", "Nimbostratus", "Thick, dark rain layer with a ragged base", "MOD_FLUIDSIM"),
    ("LENTICULAR", "Lenticular", "Smooth stacked lens clouds over mountains", "MESH_UVSPHERE"),
    ("MAMMATUS", "Mammatus", "Pouches hanging under a storm layer", "MESH_ICOSPHERE"),
    ("FOG", "Fog Bank", "Ground-hugging patchy fog", "MOD_SMOOTH"),
    ("CARTOON", "Stylised Puff", "Clean, chunky cartoon cloud", "MATSHADERBALL"),
)
TYPE_IDS = [t[0] for t in TYPES]

# look and pipeline defaults per type
#   dims: normalised domain, erosion: how deep noise eats the edges, freq: noise frequency,
#   octaves, billow: puffy noise, soft: edge softness, warp: domain warp, base: flat base height (or None)
TYPE_DEFAULTS = {
    "CUMULUS": dict(dims=(1.0, 0.8, 0.7), erosion=0.45, freq=8.0, octaves=5, billow=True, soft=0.08, warp=0.05, base=0.08,
                    density=1.0, color=(1.0, 1.0, 1.0), dark=0.0),
    "CONGESTUS": dict(dims=(0.85, 0.75, 1.3), erosion=0.42, freq=7.0, octaves=5, billow=True, soft=0.08, warp=0.05, base=0.07,
                      density=1.1, color=(1.0, 1.0, 1.0), dark=0.1),
    "CUMULONIMBUS": dict(dims=(1.0, 0.8, 1.0), erosion=0.4, freq=7.0, octaves=5, billow=True, soft=0.08, warp=0.06, base=0.06,
                         density=1.3, color=(0.92, 0.93, 0.96), dark=0.35),
    "STRATUS": dict(dims=(1.0, 1.0, 0.12), erosion=0.35, freq=3.0, octaves=4, billow=False, soft=0.35, warp=0.03, base=None,
                    density=0.6, color=(0.92, 0.93, 0.95), dark=0.15),
    "STRATOCUMULUS": dict(dims=(1.0, 1.0, 0.2), erosion=0.35, freq=8.0, octaves=4, billow=True, soft=0.2, warp=0.04, base=0.03,
                          density=0.9, color=(0.95, 0.95, 0.97), dark=0.15),
    "ALTOCUMULUS": dict(dims=(1.0, 1.0, 0.1), erosion=0.4, freq=16.0, octaves=4, billow=True, soft=0.2, warp=0.02, base=None,
                        density=0.9, color=(1.0, 1.0, 1.0), dark=0.0),
    "CIRROCUMULUS": dict(dims=(1.0, 1.0, 0.05), erosion=0.45, freq=30.0, octaves=3, billow=True, soft=0.3, warp=0.015, base=None,
                         density=0.5, color=(1.0, 1.0, 1.0), dark=0.0),
    "CIRRUS": dict(dims=(1.0, 0.6, 0.15), erosion=0.5, freq=10.0, octaves=4, billow=False, soft=0.4, warp=0.05, base=None,
                   density=0.35, color=(1.0, 1.0, 1.0), dark=0.0, stretch=(0.25, 2.0, 2.0)),
    "NIMBOSTRATUS": dict(dims=(1.0, 1.0, 0.32), erosion=0.6, freq=5.0, octaves=5, billow=False, soft=0.4, warp=0.08, base=None,
                         density=1.2, color=(0.8, 0.82, 0.85), dark=0.4),
    "LENTICULAR": dict(dims=(1.0, 0.75, 0.4), erosion=0.12, freq=4.0, octaves=3, billow=False, soft=0.2, warp=0.01, base=None,
                       density=1.0, color=(1.0, 0.98, 0.97), dark=0.0, stretch=(0.5, 1.0, 3.0)),
    "MAMMATUS": dict(dims=(1.0, 1.0, 0.38), erosion=0.25, freq=6.0, octaves=4, billow=True, soft=0.18, warp=0.02, base=None,
                     density=1.1, color=(0.95, 0.88, 0.85), dark=0.3),
    "FOG": dict(dims=(1.0, 1.0, 0.16), erosion=0.5, freq=3.5, octaves=4, billow=False, soft=0.6, warp=0.06, base=None,
                density=0.35, color=(0.95, 0.96, 0.98), dark=0.0),
    "CARTOON": dict(dims=(0.9, 0.6, 0.55), erosion=0.06, freq=3.0, octaves=2, billow=True, soft=0.05, warp=0.0, base=0.07,
                    density=3.0, color=(1.0, 1.0, 1.0), dark=0.0),
}


# --------------------------------------------------------------------------- shape building blocks

class Field:
    """Normalised voxel coordinates (optionally warped) and the shape field being built."""

    def __init__(self, dims, res):
        self.dims = dims
        m = max(dims)
        self.h = min(m / res, dims[2] / 16.0)
        self.n = tuple(max(8, int(math.ceil(d / self.h))) for d in dims)
        xs = (np.arange(self.n[0], dtype=np.float32) + 0.5) * self.h - dims[0] * 0.5
        ys = (np.arange(self.n[1], dtype=np.float32) + 0.5) * self.h - dims[1] * 0.5
        zs = (np.arange(self.n[2], dtype=np.float32) + 0.5) * self.h
        self.axes = (xs, ys, zs)
        self.X, self.Y, self.Z = np.meshgrid(xs, ys, zs, indexing="ij")
        self.S = np.full(self.n, -1.0, np.float32)
        self.margin = 0.0

    def _box(self, c, r):
        sl = []
        for a in range(3):
            lo = c[a] - r[a] - self.margin
            hi = c[a] + r[a] + self.margin
            o = self.axes[a][0]
            i0 = max(0, int((lo - o) / self.h) - 1)
            i1 = min(self.n[a], int((hi - o) / self.h) + 2)
            if i1 <= i0:
                return None
            sl.append(slice(i0, i1))
        return tuple(sl)

    def blob(self, c, r):
        """Union an ellipsoid: field is 1 at the centre, 0 at the surface."""
        r = (r, r, r) if np.isscalar(r) else r
        box = self._box(c, r)
        if box is None:
            return
        dx = (self.X[box] - c[0]) / r[0]
        dy = (self.Y[box] - c[1]) / r[1]
        dz = (self.Z[box] - c[2]) / r[2]
        f = 1.0 - np.sqrt(dx * dx + dy * dy + dz * dz)
        np.maximum(self.S[box], f, out=self.S[box])

    def union(self, f):
        np.maximum(self.S, f.astype(np.float32), out=self.S)


def _edge(F, radius, soft=0.12, rng=None):
    """Horizontal falloff so layers end in an irregular rounded patch instead of a box edge."""
    u, v = F.X / (F.dims[0] * 0.5), F.Y / (F.dims[1] * 0.5)
    r = np.sqrt(u * u + v * v)
    if rng is not None:
        th = np.arctan2(v, u)
        wob = np.zeros_like(r)
        for k in (2, 3, 5, 7, 11):
            wob += np.sin(k * th + rng.uniform(0, 2 * math.pi)) * rng.uniform(0.3, 1.0) / k ** 0.6
        radius = radius * (1.0 + 0.12 * wob)
    return np.clip((radius - r) / soft, -1.0, 1.0)


def _slab(F, z0, z1):
    mid, half = (z0 + z1) * 0.5, max((z1 - z0) * 0.5, 1e-4)
    return 1.0 - np.abs(F.Z - mid) / half


# --------------------------------------------------------------------------- types

def _cumulus(F, rng, sx, sy, sz, base, scale=1.0):
    n = int(rng.integers(5, 10))
    main = []
    for _ in range(n):
        a, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0, 1))
        r = rng.uniform(0.13, 0.21) * scale
        c = (math.cos(a) * d * (sx * 0.5 - r * 1.1), math.sin(a) * d * (sy * 0.5 - r * 1.1),
             base + r * rng.uniform(0.55, 1.1))
        main.append((c, r))
    for count, lo, hi, reach in ((int(rng.integers(10, 20)), 0.45, 0.72, 0.75), (int(rng.integers(25, 45)), 0.28, 0.45, 0.9)):
        parents = list(main)
        for _ in range(count):
            c, r = parents[int(rng.integers(len(parents)))]
            th, ph = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 1.3)
            d = np.array((math.cos(th) * math.sin(ph), math.sin(th) * math.sin(ph), math.cos(ph) * 1.1))
            r2 = r * rng.uniform(lo, hi)
            c2 = tuple(np.array(c) + d * r * reach)
            if c2[2] + r2 < sz and c2[2] - r2 > base * 0.5:
                main.append((c2, r2))
    for c, r in main:
        F.blob(c, r)


def build(F, kind, rng, p):
    sx, sy, sz = F.dims
    base = p["base"] or 0.0
    if kind == "CUMULUS":
        _cumulus(F, rng, sx, sy, sz, base)
    elif kind == "CARTOON":
        for _ in range(int(rng.integers(4, 8))):
            r = rng.uniform(0.14, 0.24)
            F.blob((rng.uniform(-sx * 0.5 + r, sx * 0.5 - r), rng.uniform(-0.08, 0.08), base + r * rng.uniform(0.5, 1.2)), r)
    elif kind == "CONGESTUS":
        z, r = base + 0.16, rng.uniform(0.25, 0.3)
        x, y = 0.0, 0.0
        while z + r < sz * 0.97:
            for _ in range(int(rng.integers(3, 6))):
                F.blob((x + rng.uniform(-r, r) * 0.8, y + rng.uniform(-r, r) * 0.6, z + rng.uniform(-0.04, 0.04)),
                       r * rng.uniform(0.6, 0.95))
            x += rng.uniform(-0.04, 0.04)
            y += rng.uniform(-0.03, 0.03)
            z += r * rng.uniform(0.55, 0.85)
            r *= rng.uniform(0.88, 1.0)
        _cumulus(F, rng, sx * 0.9, sy * 0.85, sz * 0.35, base, 0.9)
    elif kind == "CUMULONIMBUS":
        z, r = base + 0.1, rng.uniform(0.15, 0.19)
        top = sz * rng.uniform(0.72, 0.8)
        while z < top:
            for _ in range(3):
                F.blob((rng.uniform(-r, r) * 0.6, rng.uniform(-r, r) * 0.5, z), r * rng.uniform(0.8, 1.1))
            z += r * 0.6
        shift = rng.uniform(0.08, 0.2)
        az = top + rng.uniform(0.03, 0.06)
        F.blob((shift, 0.0, az), (sx * rng.uniform(0.4, 0.48), sy * rng.uniform(0.33, 0.42), rng.uniform(0.05, 0.08)))
        for _ in range(8):
            F.blob((shift + rng.uniform(-0.3, 0.35), rng.uniform(-0.25, 0.25), az + rng.uniform(-0.01, 0.03)),
                   (rng.uniform(0.1, 0.18), rng.uniform(0.08, 0.15), rng.uniform(0.04, 0.06)))
        F.blob((rng.uniform(-0.03, 0.03), 0.0, az + 0.04), rng.uniform(0.09, 0.13))
        _cumulus(F, rng, sx * 0.8, sy * 0.8, sz * 0.3, base, 1.0)
    elif kind == "STRATUS":
        F.union(np.minimum(_slab(F, 0.02, sz - 0.02), _edge(F, 0.85, 0.2, rng)))
    elif kind == "NIMBOSTRATUS":
        F.union(np.minimum(_slab(F, 0.03, sz - 0.02) * 1.5, _edge(F, 0.85, 0.2, rng)))
    elif kind == "FOG":
        F.union(np.minimum(1.0 - F.Z / (sz * 0.55), _edge(F, 0.8, 0.3, rng)))
    elif kind in ("STRATOCUMULUS", "ALTOCUMULUS", "CIRROCUMULUS"):
        step, rr, rz, cover = {"STRATOCUMULUS": (0.13, (0.075, 0.1), 0.6, 0.82),
                               "ALTOCUMULUS": (0.07, (0.028, 0.04), 0.75, 0.72),
                               "CIRROCUMULUS": (0.035, (0.012, 0.018), 0.8, 0.62)}[kind]
        rot = rng.uniform(0, math.pi)
        wave = rng.uniform(0.0, 0.5)
        nx, ny = int(sx / step) + 2, int(sy / step) + 2
        for i in range(nx):
            for j in range(ny):
                if rng.random() > cover:
                    continue
                u = (i - nx / 2) * step + rng.uniform(-0.3, 0.3) * step
                v = (j - ny / 2) * step * (0.85 if kind == "ALTOCUMULUS" else 1.0) + rng.uniform(-0.3, 0.3) * step
                v += math.sin(u * 9.0) * step * wave
                x, y = u * math.cos(rot) - v * math.sin(rot), u * math.sin(rot) + v * math.cos(rot)
                if (x / (sx * 0.5)) ** 2 + (y / (sy * 0.5)) ** 2 > 0.85:
                    continue
                r = rng.uniform(*rr)
                F.blob((x, y, sz * 0.5 + rng.uniform(-0.15, 0.15) * sz), (r * 1.2, r, min(r * rz, sz * 0.45)))
    elif kind == "CIRRUS":
        for _ in range(int(rng.integers(3, 8))):
            y0 = rng.uniform(-sy * 0.35, sy * 0.35)
            z0 = rng.uniform(sz * 0.4, sz * 0.75)
            bend, hook = rng.uniform(-0.25, 0.25), rng.uniform(0.0, 1.0)
            length = rng.uniform(0.5, 0.9)
            x0 = rng.uniform(-0.5, 0.5 - length)
            thick = rng.uniform(0.012, 0.025)
            for k in range(60):
                t = k / 59
                x = x0 + length * t
                y = y0 + bend * t * t * 0.3
                z = z0 - hook * (t ** 3) * sz * 0.45
                if abs(x) > 0.5 or abs(y) > sy * 0.5:
                    continue
                F.blob((x, y, z), (0.035, thick * (1.0 - 0.5 * t) + 0.008, thick * 0.6 + 0.005))
    elif kind == "LENTICULAR":
        n = int(rng.integers(1, 4))
        for k in range(n):
            s = 1.0 - 0.18 * k
            F.blob((rng.uniform(-0.03, 0.03), rng.uniform(-0.02, 0.02), 0.08 + k * rng.uniform(0.085, 0.11)),
                   (0.45 * s, 0.33 * s * rng.uniform(0.85, 1.0), 0.045 * rng.uniform(0.8, 1.2)))
    elif kind == "MAMMATUS":
        F.union(np.minimum(_slab(F, sz * 0.62, sz - 0.01) * 1.3, _edge(F, 0.85, 0.2, rng)))
        step = rng.uniform(0.08, 0.11)
        nx, ny = int(sx / step) + 1, int(sy / step) + 1
        for i in range(nx):
            for j in range(ny):
                x = (i - nx / 2 + 0.5) * step + rng.uniform(-0.25, 0.25) * step
                y = (j - ny / 2 + 0.5) * step + rng.uniform(-0.25, 0.25) * step
                if (x / (sx * 0.5)) ** 2 + (y / (sy * 0.5)) ** 2 > 0.8:
                    continue
                r = step * rng.uniform(0.5, 0.68)
                F.blob((x, y, sz * 0.64), (r, r, r * rng.uniform(1.0, 1.4)))


# --------------------------------------------------------------------------- pipeline

def jitter(p, rng, variation):
    """Per-cloud random spread of shape, density and detail within the type."""
    q = dict(p)
    v = float(variation)
    for k, amt in (("erosion", 0.3), ("density", 0.3), ("freq", 0.25), ("soft", 0.25), ("warp", 0.4)):
        q[k] = p[k] * (1.0 + rng.uniform(-amt, amt) * v)
    q["dims"] = tuple(d * (1.0 + rng.uniform(-0.12, 0.12) * v) if i < 2 else d * (1.0 + rng.uniform(-0.2, 0.2) * v)
                      for i, d in enumerate(p["dims"]))
    m = max(q["dims"][:2])
    q["dims"] = tuple(d / m for d in q["dims"])
    return q


MULTS = ("density", "erosion", "freq", "soft", "warp")


def generate(kind, seed, res, settings):
    """Return (density[x, y, z] float32, voxel size in normalised units, dims, params) for one cloud.

    settings: variation, coverage, octaves_add, height and <name>_mult for each of MULTS."""
    p = dict(TYPE_DEFAULTS[kind])
    for k in MULTS:
        p[k] *= settings.get(k + "_mult", 1.0)
    p["octaves"] = max(1, p["octaves"] + int(settings.get("octaves_add", 0)))
    d = p["dims"]
    p["dims"] = (d[0] * settings.get("width", 1.0), d[1], d[2] * settings.get("height", 1.0))
    p["coverage"] = settings.get("coverage", 0.5)
    rng = np.random.default_rng(int(seed) * 7919 + TYPE_IDS.index(kind))
    p = jitter(p, rng, settings.get("variation", 0.5))
    F = Field(p["dims"], int(res))
    N = Noise(int(seed))
    F.margin = p["warp"] * 1.5

    if p["warp"] > 0:
        wf = p["freq"] * 0.35
        w = p["warp"]
        X, Y, Z = F.X, F.Y, F.Z
        F.X = X + (N.fbm(X * wf, Y * wf, Z * wf, 2, salt=3) - 0.5) * 2 * w
        F.Y = Y + (N.fbm(X * wf, Y * wf, Z * wf, 2, salt=5) - 0.5) * 2 * w
        F.Z = Z + (N.fbm(X * wf, Y * wf, Z * wf, 2, salt=7) - 0.5) * 2 * w * 0.6

    build(F, kind, rng, p)
    S = F.S
    ero = p["erosion"]
    live = S > -ero
    D = np.full(F.n, -1.0, np.float32)
    if live.any():
        st = p.get("stretch", (1.0, 1.0, 1.0))
        f = p["freq"]
        x, y, z = F.X[live] * f * st[0], F.Y[live] * f * st[1], F.Z[live] * f * st[2]
        n = N.fbm(x, y, z, p["octaves"], billow=p["billow"], salt=int(seed) % 7)
        cov = p.get("coverage", 0.5)
        D[live] = S[live] - ero * (1.0 - n) + (cov - 0.5) * 0.5
        if kind == "NIMBOSTRATUS":
            rag = N.fbm(x * 0.6, y * 0.6, z * 0.6, 3, salt=11)
            D[live] -= np.clip(1.0 - F.Z[live] / (F.dims[2] * 0.6), 0, 1) * rag * 1.4
        if kind == "FOG":
            D[live] *= 0.6 + 0.8 * N.fbm(x * 0.25, y * 0.25, z * 0.1, 3, salt=13)

    if p["base"] is not None:
        b = p["base"] * (1.0 + rng.uniform(-0.3, 0.3))
        D -= np.clip((b + 0.03 - F.Z) / 0.03, 0.0, 1.0) * 2.0

    soft = max(p["soft"], 1e-3)
    t = np.clip(D / soft, 0.0, 1.0)
    dens = t * t * (3.0 - 2.0 * t)
    dens *= p["density"] * (1.0 + 0.5 * np.clip(D, 0.0, 1.0))
    dens[:, :, :1] = 0.0
    dens[:, :, -1:] = 0.0
    dens[:1] = dens[-1:] = 0.0
    dens[:, :1] = dens[:, -1:] = 0.0
    return dens.astype(np.float32), F.h, F.dims, p
