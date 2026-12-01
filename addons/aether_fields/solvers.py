"""Surface solvers that run over a mesh's vertex graph and produce 0..1 values per vertex per frame.

Pure numpy (no bpy) so they can be tested outside Blender. Every solver is a generator:
    run(graph, params, frames, fps, sources) -> yields {channel: float32[n]} once per frame
where sources(frame) returns a float32[n] 0..1 seed / source weight for that frame."""

import heapq
import math

import numpy as np

from .noise import Noise

SOLVERS = (
    ("SPREAD", "Spread", "A front that travels across the surface from seeds: fire, burn, infection, growth", "FORCE_FORCE"),
    ("REACTION", "Reaction-Diffusion", "Gray-Scott patterns that grow over the surface: spots, coral, maze, cells", "TEXTURE"),
    ("HEAT", "Heat", "Heat injected at sources diffuses, rises and cools; tracks what has melted", "LIGHT_SUN"),
    ("FLOW", "Flow", "Rain and sources run downhill over the surface: water, wetness map, drips", "MOD_FLUIDSIM"),
    ("CRACK", "Crack", "Branching cracks propagate across the surface from impact points", "MOD_EXPLODE"),
)

# channels each solver outputs: id, label, description
CHANNELS = {
    "SPREAD": (("FRONT", "Front", "The burning / growing edge right now"),
               ("COVERED", "Covered", "Everything the front has passed over"),
               ("UNTOUCHED", "Untouched", "What the front has not reached yet")),
    "REACTION": (("PATTERN", "Pattern", "The grown pattern"),
                 ("GAPS", "Gaps", "The space between the pattern")),
    "HEAT": (("TEMPERATURE", "Temperature", "Current temperature"),
             ("MELTED", "Melted", "Everything that has ever passed the melt threshold")),
    "FLOW": (("WATER", "Water", "Moving water right now"),
             ("WETNESS", "Wetness", "Wet map: where water has been, drying over time"),
             ("DRIPS", "Drips", "Points where water gathers and drops off")),
    "CRACK": (("CRACKS", "Cracks", "All crack lines so far"),
              ("FRESH", "Fresh Cracks", "Cracks that just opened (for dust and debris)")),
}


# --------------------------------------------------------------------------- mesh graph

class Graph:
    """Directed edge lists (both directions) of a mesh, in world space."""

    def __init__(self, co, edges, normals, seed=0):
        self.n = n = len(co)
        self.co = co.astype(np.float32)
        self.normals = normals.astype(np.float32)
        e = np.asarray(edges, np.int64).reshape(-1, 2)
        self.i = np.concatenate([e[:, 0], e[:, 1]])
        self.j = np.concatenate([e[:, 1], e[:, 0]])
        d = self.co[self.j] - self.co[self.i]
        self.L = np.maximum(np.linalg.norm(d, axis=1), 1e-9).astype(np.float32)
        self.dir = d / self.L[:, None]
        self.h = float(np.mean(self.L)) if len(self.L) else 1.0
        self.w = (1.0 / np.maximum(self.L, self.h * 0.05)).astype(np.float32)
        self.deg = np.maximum(np.bincount(self.i, self.w, n), 1e-9).astype(np.float32)
        order = np.argsort(self.i, kind="stable")
        self.nbr = self.j[order]
        self.nbr_L = self.L[order]
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(self.i, minlength=n))])
        self.noise = Noise(seed)

    def lap(self, u, w=None):
        w = self.w if w is None else w
        return (np.bincount(self.i, w * (u[self.j] - u[self.i]), self.n) / self.deg).astype(np.float32)

    def push(self, amount_per_edge):
        """Sum per-directed-edge amounts into their destination vertices."""
        return np.bincount(self.j, amount_per_edge, self.n).astype(np.float32)

    def field_noise(self, scale, octaves=3, salt=0):
        p = self.co / max(scale, 1e-6)
        return self.noise.fbm(p[:, 0], p[:, 1], p[:, 2], octaves, salt=salt).astype(np.float32)

    def smooth(self, u, iters):
        for _ in range(int(iters)):
            u = u + 0.5 * self.lap(u)
        return u

    def dilate(self, u, rings, decay):
        for _ in range(int(rings)):
            m = u.copy()
            np.maximum.at(m, self.i, u[self.j] * decay)
            u = m
        return u


def _first_times(sources, frames, fps, thresh=0.5):
    """Time (s) each vertex first becomes a source, inf if never."""
    t = None
    for k, f in enumerate(frames):
        s = sources(f)
        if t is None:
            t = np.full(len(s), np.inf, np.float64)
        hit = (s > thresh) & ~np.isfinite(t)
        t[hit] = k / fps
    return t


# --------------------------------------------------------------------------- spread

def run_spread(G, p, frames, fps, sources):
    """Arrival time of the front by Dijkstra over edge travel times, then sampled per frame."""
    t0 = _first_times(sources, frames, fps)
    speed_v = np.full(G.n, p["speed"], np.float32)
    if p["noise"] > 0:
        speed_v *= np.clip(1.0 + p["noise"] * (G.field_noise(p["noise_scale"], 3, 1) * 2 - 1) * 2, 0.05, None)
    if p["fingering"] > 0:
        speed_v *= np.clip(1.0 + p["fingering"] * (G.field_noise(p["noise_scale"] * 0.2, 2, 5) * 2 - 1) * 3, 0.02, None)
    ve = 0.5 * (speed_v[G.i] + speed_v[G.j])
    ve *= np.clip(1.0 + p["climb"] * G.dir[:, 2] * 1.5, 0.05, None)
    cost = (G.L / np.maximum(ve, 1e-6)).astype(np.float64)
    order = np.argsort(G.i, kind="stable")
    cost_s = cost[order]
    T = t0.copy()
    dist = np.where(np.isfinite(t0), 0.0, np.inf)
    maxd = p["max_dist"] if p["max_dist"] > 0 else np.inf
    heap = [(T[v], v) for v in np.flatnonzero(np.isfinite(T))]
    heapq.heapify(heap)
    ptr, nbr, nL = G.ptr, G.nbr, G.nbr_L
    while heap:
        tv, v = heapq.heappop(heap)
        if tv > T[v]:
            continue
        dv = dist[v]
        for k in range(ptr[v], ptr[v + 1]):
            u = nbr[k]
            nt = tv + cost_s[k]
            if nt < T[u]:
                nd = dv + nL[k]
                if nd > maxd:
                    continue
                T[u] = nt
                dist[u] = nd
                heapq.heappush(heap, (nt, u))
    burn = max(p["burn_time"], 1e-3)
    ramp = max(0.25 * burn, 1.0 / fps)
    for k, _f in enumerate(frames):
        a = (k / fps - T).astype(np.float32)
        covered = np.clip(a / ramp, 0.0, 1.0)
        front = np.where(a >= 0, np.exp(-np.maximum(a, 0) / burn), 0.0).astype(np.float32) * covered ** 0.5
        yield {"FRONT": front, "COVERED": covered, "UNTOUCHED": 1.0 - covered}


# --------------------------------------------------------------------------- reaction-diffusion

def run_reaction(G, p, frames, fps, sources):
    rng = np.random.default_rng(p["seed"])
    u = np.ones(G.n, np.float32)
    v = np.zeros(G.n, np.float32)
    s = sources(frames[0])
    if s.max() <= 0.5:
        # no seeds: sprinkle random spots
        pick = rng.random(G.n) < max(0.002, 20.0 / max(G.n, 1))
        s = pick.astype(np.float32)
    s = G.dilate((s > 0.5).astype(np.float32), 3, 1.0)
    v[s > 0.5] = 0.5
    u[s > 0.5] = 0.25
    v += rng.random(G.n).astype(np.float32) * 0.02
    scale = max(p["pattern_scale"], 0.05)
    Du, Dv = 1.0 * scale, 0.5 * scale
    sub = max(1, int(math.ceil(Du / 0.9)))
    dt = 1.0 / sub
    Fv, kv = np.float32(p["feed"]), np.float32(p["kill"])
    if p["variation"] > 0:
        nz = G.field_noise(p["noise_scale"], 2, 9) * 2 - 1
        Fv = (p["feed"] * (1 + 0.15 * p["variation"] * nz)).astype(np.float32)
    iters = int(p["iterations"])

    def step(n):
        nonlocal u, v
        for _ in range(n):
            uvv = u * v * v
            u += dt * (Du * G.lap(u) - uvv + Fv * (1 - u))
            v += dt * (Dv * G.lap(v) + uvv - (Fv + kv) * v)
            np.clip(u, 0, 1, out=u)
            np.clip(v, 0, 1, out=v)

    step(int(p["preroll"]) * sub)
    for f in frames:
        if p["keep_feeding"]:
            s = sources(f)
            m = s > 0.5
            v[m] = np.maximum(v[m], 0.5)
        step(iters * sub)
        pat = np.clip(v * 3.0, 0, 1)
        yield {"PATTERN": pat, "GAPS": 1.0 - pat}


# --------------------------------------------------------------------------- heat

def run_heat(G, p, frames, fps, sources):
    T = np.zeros(G.n, np.float32)
    tmax = np.zeros(G.n, np.float32)
    k = p["conductivity"]
    coef = 4.0 / (G.h * G.h)
    sub = max(1, int(math.ceil((1.0 / fps) * k * coef * 1.2)))
    dt = 1.0 / fps / sub
    w = G.w * np.clip(1.0 + p["convection"] * 4.0 * np.maximum(-G.dir[:, 2], 0), 0, None)
    w = w.astype(np.float32)
    deg_c = np.maximum(np.bincount(G.i, w, G.n), 1e-9).astype(np.float32)
    thr = p["melt_at"]
    for f in frames:
        s = sources(f)
        for _ in range(sub):
            if p["source_mode"] == "HOLD":
                T = np.maximum(T, s * p["source_temp"])
            else:
                T += s * p["source_temp"] * p["heat_rate"] * dt
            lapT = np.bincount(G.i, w * (T[G.j] - T[G.i]), G.n).astype(np.float32) / deg_c
            T += dt * (k * coef * lapT - p["cooling"] * T)
            np.clip(T, 0, None, out=T)
        np.maximum(tmax, T, out=tmax)
        melted = np.clip((tmax - thr) / max(0.15 * thr, 1e-3), 0, 1)
        yield {"TEMPERATURE": np.clip(T, 0, 1), "MELTED": melted}


# --------------------------------------------------------------------------- flow

def run_flow(G, p, frames, fps, sources):
    rng = np.random.default_rng(p["seed"])
    water = np.zeros(G.n, np.float32)
    wet = np.zeros(G.n, np.float32)
    drop = np.maximum(G.co[G.i, 2] - G.co[G.j, 2], 0) / G.L
    drop = drop.astype(np.float32)
    out_w = np.bincount(G.i, drop, G.n)
    frac = np.where(out_w[G.i] > 0, drop / np.maximum(out_w[G.i], 1e-9), 0).astype(np.float32)
    has_down = out_w > 1e-6
    hangs = (G.normals[:, 2] < -0.35) | ~has_down
    rate = p["speed"] / G.h
    sub = max(1, int(math.ceil(rate / fps / 0.5)))
    dt = 1.0 / fps / sub
    move = min(1.0, rate * dt)
    film = max(p["film"], 1e-4)
    for f in frames:
        s = sources(f)
        drips = np.zeros(G.n, np.float32)
        for _ in range(sub):
            if p["rain"] > 0:
                water += (rng.random(G.n) < p["rain"] * dt * 0.08).astype(np.float32) * film * 1.5
            water += s * p["source_rate"] * film * dt
            mobile = np.maximum(water - film, 0) * has_down
            out = mobile * move
            water -= out
            water += G.push(out[G.i] * frac)
            over = np.maximum(water - film * p["drip_size"], 0) * hangs
            d = over * min(1.0, 8.0 * dt)
            water -= d
            drips += d
            water *= (1.0 - min(1.0, p["evaporation"] * dt))
            wet = np.maximum(wet * (1.0 - min(1.0, p["drying"] * dt)), np.clip(water / film - 0.3, 0, 1))
        yield {"WATER": np.clip(water / (film * 2), 0, 1), "WETNESS": wet,
               "DRIPS": np.clip(drips / (film * 0.5), 0, 1)}


# --------------------------------------------------------------------------- crack

def _tangent(d, nrm):
    d = d - nrm * float(np.dot(d, nrm))
    ln = float(np.linalg.norm(d))
    return d / ln if ln > 1e-9 else None


def _rotate(d, axis, ang):
    c, s = math.cos(ang), math.sin(ang)
    return d * c + np.cross(axis, d) * s + axis * float(np.dot(axis, d)) * (1 - c)


def run_crack(G, p, frames, fps, sources):
    rng = np.random.default_rng(p["seed"])
    t0 = _first_times(sources, frames, fps)
    Tc = np.full(G.n, np.inf)
    seeds = np.flatnonzero(np.isfinite(t0))
    if len(seeds) > p["max_starts"]:
        seeds = rng.choice(seeds, int(p["max_starts"]), replace=False)
    heap, tips, count = [], 0, 0
    max_tips = int(p["max_cracks"])
    for v in seeds:
        Tc[v] = min(Tc[v], t0[v])
        nrm = G.normals[v]
        base = _tangent(rng.normal(size=3), nrm)
        if base is None:
            continue
        for b in range(int(p["arms"])):
            d = _rotate(base, nrm, 2 * math.pi * b / p["arms"] + rng.uniform(-0.4, 0.4))
            heapq.heappush(heap, (t0[v], count, int(v), d, 0.0, 0))
            count += 1
            tips += 1
    straight = p["straightness"]
    rough = p["roughness"]
    branch_p = p["branching"]
    ang = math.radians(p["branch_angle"])
    maxlen = p["max_length"] if p["max_length"] > 0 else np.inf
    speed = max(p["speed"], 1e-6)
    t_end = (len(frames) - 1) / fps
    valence = np.diff(G.ptr)
    border = valence < np.median(valence)
    while heap:
        t, _c, v, d, length, gen = heapq.heappop(heap)
        if t > t_end or length > maxlen or (border[v] and length > 0):
            continue
        a, b = G.ptr[v], G.ptr[v + 1]
        if a == b:
            continue
        nb = G.nbr[a:b]
        dirs = G.co[nb] - G.co[v]
        lens = np.maximum(np.linalg.norm(dirs, axis=1), 1e-9)
        score = straight * (dirs @ d) / lens + (1 - straight + rough) * rng.random(len(nb)) * 0.8
        score[Tc[nb] <= t] -= 0.5
        k = int(np.argmax(score))
        u = int(nb[k])
        nt = t + lens[k] / speed
        if Tc[u] < nt and Tc[u] < t:
            continue  # ran into an older crack: stop here
        Tc[u] = min(Tc[u], nt)
        nd = _tangent(dirs[k] / lens[k] * (1 - straight * 0.7) + d * straight * 0.7, G.normals[u])
        if nd is None:
            continue
        heapq.heappush(heap, (nt, count, u, nd, length + lens[k], gen))
        count += 1
        if tips < max_tips and rng.random() < branch_p * lens[k]:
            bd = _rotate(nd, G.normals[u], ang * (1 if rng.random() < 0.5 else -1) * rng.uniform(0.7, 1.3))
            heapq.heappush(heap, (nt, count, u, bd, length + lens[k], gen + 1))
            count += 1
            tips += 1
    rings = max(1, int(round(p["width"] / G.h)))
    decay = float(math.exp(-G.h / max(p["width"], 1e-6)))
    fresh_t = max(p["fresh_time"], 1e-3)
    for k, _f in enumerate(frames):
        t = k / fps
        open_ = (Tc <= t).astype(np.float32)
        band = G.dilate(open_, rings, decay)
        age = np.where(Tc <= t, np.exp(-(t - Tc) / fresh_t), 0).astype(np.float32)
        yield {"CRACKS": band, "FRESH": G.dilate(age, rings, decay)}


RUN = {"SPREAD": run_spread, "REACTION": run_reaction, "HEAT": run_heat, "FLOW": run_flow, "CRACK": run_crack}

# defaults per solver: these are also the editable parameters
DEFAULTS = {
    "SPREAD": dict(speed=0.3, noise=0.5, noise_scale=0.3, fingering=0.2, climb=0.5, burn_time=0.3, max_dist=0.0),
    "REACTION": dict(feed=0.055, kill=0.062, pattern_scale=1.0, iterations=25, preroll=0, variation=0.3,
                     noise_scale=0.5, keep_feeding=False, seed=1),
    "HEAT": dict(conductivity=0.02, cooling=0.4, convection=0.5, source_temp=1.0, heat_rate=4.0, melt_at=0.5,
                 source_mode="HOLD"),
    "FLOW": dict(speed=0.6, rain=0.4, source_rate=6.0, film=0.2, evaporation=0.05, drying=0.15, drip_size=2.0, seed=1),
    "CRACK": dict(speed=2.0, branching=1.5, branch_angle=35.0, straightness=0.7, roughness=0.3, width=0.02,
                  max_length=0.0, max_cracks=60, max_starts=4, arms=3, fresh_time=0.4, seed=1),
}


from . import growth  # noqa: E402

SOLVERS = SOLVERS + growth.SOLVERS
CHANNELS.update(growth.CHANNELS)
RUN.update(growth.RUN)
DEFAULTS.update(growth.DEFAULTS)
PATHS = growth.PATHS


def simulate(kind, G, params, frames, fps, sources):
    p = dict(DEFAULTS[kind])
    p.update(params)
    return RUN[kind](G, p, list(frames), float(fps), sources)
