"""Particle state (numpy SoA) and the per-substep operator stack. No bpy here."""

import colorsys
import math

import numpy as np

from . import kernel
from .kernel import dp, fp, u8, u32

FIELDS = {"P": (3, np.float32), "V": (3, np.float32), "age": (0, np.float32), "life": (0, np.float32),
          "size": (0, np.float32), "col": (3, np.float32), "id": (0, np.int32), "gen": (0, np.uint8),
          "state": (0, np.uint8), "seed": (0, np.uint32), "drag": (0, np.float32), "hits": (0, np.uint8)}

STUCK = 1


class Particles:
    def __init__(self):
        self.d = {k: np.zeros((0, w) if w else 0, t) for k, (w, t) in FIELDS.items()}
        self.next_id = 0

    @property
    def n(self):
        return len(self.d["P"])

    def __getitem__(self, k):
        return self.d[k]

    def add(self, P, V, life, size, col, gen=0, drag=None, rng=None):
        m = len(P)
        if m == 0:
            return
        rng = rng or np.random.default_rng()
        new = {"P": np.asarray(P, np.float32), "V": np.asarray(V, np.float32),
               "age": np.zeros(m, np.float32), "life": np.asarray(life, np.float32).reshape(m),
               "size": np.asarray(size, np.float32).reshape(m), "col": np.asarray(col, np.float32).reshape(m, 3),
               "id": np.arange(self.next_id, self.next_id + m, dtype=np.int32),
               "gen": np.full(m, gen, np.uint8) if np.isscalar(gen) else np.asarray(gen, np.uint8),
               "state": np.zeros(m, np.uint8), "seed": rng.integers(0, 2 ** 32 - 1, m, dtype=np.uint32),
               "drag": np.ones(m, np.float32) if drag is None else np.asarray(drag, np.float32).reshape(m),
               "hits": np.zeros(m, np.uint8)}
        self.next_id += m
        for k in self.d:
            self.d[k] = np.concatenate([self.d[k], new[k]])

    def keep(self, mask):
        for k in self.d:
            self.d[k] = np.ascontiguousarray(self.d[k][mask])


# --------------------------------------------------------------------------- helpers

def random_dirs(rng, m):
    v = rng.normal(size=(m, 3))
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def cone(rng, dirs, angle_deg):
    """Randomise unit directions inside a cone of half-angle."""
    if angle_deg <= 0 or len(dirs) == 0:
        return dirs
    a = math.radians(min(angle_deg, 180.0))
    m = len(dirs)
    cos_t = 1.0 - rng.random(m) * (1.0 - math.cos(a))
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
    phi = rng.random(m) * 2 * math.pi
    ref = np.where(np.abs(dirs[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    t1 = np.cross(dirs, ref)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True) + 1e-12
    t2 = np.cross(dirs, t1)
    out = dirs * cos_t[:, None] + (t1 * np.cos(phi)[:, None] + t2 * np.sin(phi)[:, None]) * sin_t[:, None]
    return out


def colors(rng, m, mode, base, hue_min, hue_max, sat, val):
    if mode == "CONSTANT":
        return np.tile(np.asarray(base, np.float32), (m, 1))
    h = hue_min + rng.random(m) * hue_span(hue_min, hue_max)
    return np.array([colorsys.hsv_to_rgb(x % 1.0, sat, val) for x in h], np.float32).reshape(m, 3)


def hue_span(lo, hi):
    return hi - lo if hi >= lo else hi + 1.0 - lo


def vary(rng, m, value, variance):
    return np.maximum(1e-4, value * (1.0 + variance * (rng.random(m) * 2 - 1))).astype(np.float32)


# --------------------------------------------------------------------------- operators

class Collider:
    def __init__(self, sdf, mode="BOUNCE", bounce=0.4, friction=0.2, replicate=None, name=""):
        self.sdf, self.mode, self.bounce, self.friction = sdf, mode, bounce, friction
        self.replicate = replicate
        self.name = name


class Replicate:
    """Particle Replicate: spawn children from parents at an event."""

    def __init__(self, count=10, speed=3.0, spread=1.0, inherit=0.3, life=1.0, life_var=0.3, size_scale=0.5,
                 color_mode="INHERIT", hue_min=0.0, hue_max=1.0, max_gen=1, drag=1.0, prob=1.0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def spawn(self, ps, idx, rng, normals=None):
        if len(idx) == 0 or self.count <= 0:
            return
        ok = ps["gen"][idx] < self.max_gen
        if self.prob < 1.0:
            ok &= rng.random(len(idx)) < self.prob
        idx = idx[ok]
        if normals is not None:
            normals = normals[ok]
        if len(idx) == 0:
            return
        k = int(self.count)
        par = np.repeat(idx, k)
        m = len(par)
        if normals is not None:
            nrm = np.repeat(normals, k, axis=0)
            dirs = cone(rng, nrm, 90.0 * self.spread)
        else:
            dirs = random_dirs(rng, m)
        speed = self.speed * (0.4 + 0.6 * rng.random(m))
        V = ps["V"][par] * self.inherit + dirs * speed[:, None]
        if self.color_mode == "INHERIT":
            col = ps["col"][par]
        elif self.color_mode == "PER_PARENT":
            hues = (self.hue_min + h01(ps["id"][idx]) * hue_span(self.hue_min, self.hue_max)) % 1.0
            pc = np.array([colorsys.hsv_to_rgb(h, 0.85, 1.0) for h in hues], np.float32).reshape(-1, 3)
            col = np.repeat(pc, k, axis=0)
        else:
            col = colors(rng, m, "RANDOM", (1, 1, 1), self.hue_min, self.hue_max, 0.85, 1.0)
        ps.add(ps["P"][par], V, vary(rng, m, self.life, self.life_var), ps["size"][par] * self.size_scale, col,
               gen=ps["gen"][par] + 1, drag=np.full(m, self.drag, np.float32), rng=rng)


def h01(ids):
    x = (ids.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
    return (x & np.uint64(0xFFFFFF)).astype(np.float64) / 16777216.0


class Force:
    def __init__(self, ftype, k, gen_mask=None):
        self.type = kernel.FORCE_TYPES[ftype] if isinstance(ftype, str) else ftype
        self.k = np.zeros(16, np.float64)
        self.k[:len(k)] = k
        self.gen_mask = gen_mask  # None = all generations, else set of gens


class Interact:
    def __init__(self, radius, sep, align, coh, maxnb=24):
        self.radius, self.sep, self.align, self.coh, self.maxnb = radius, sep, align, coh, maxnb


def step(ps, dt, time, frame, forces, colliders, ground, death_rep, rng, interact=None):
    """One substep: forces -> integrate -> collide -> events -> age/kill."""
    lib = kernel.load()
    n = ps.n
    if n:
        free = (ps["state"] != STUCK)
        act = free.astype(np.uint8)
        for f in forces:
            a = act
            if f.gen_mask is not None:
                a = (act & np.isin(ps["gen"], list(f.gen_mask))).astype(np.uint8)
            lib.force(n, fp(ps["P"]), fp(ps["V"]), fp(ps["drag"]), u32(ps["seed"]), u8(np.ascontiguousarray(a)),
                      f.type, dp(f.k), dt, time, frame)
        if interact is not None and interact.radius > 0:
            tmp = np.empty_like(ps["V"])
            lib.interact(n, fp(ps["P"]), fp(ps["V"]), interact.radius, interact.sep, interact.align,
                         interact.coh, dt, interact.maxnb, fp(tmp))
        ps["V"][~free] = 0.0
        ps.d["P"] += ps["V"] * dt
        kill = np.zeros(n, bool)
        # ground plane
        if ground is not None:
            g = ground
            below = (ps["P"][:, 2] - ps["size"] * 0.5 < g.height) & free
            if below.any():
                idx = np.nonzero(below)[0]
                ps["P"][idx, 2] = g.height + ps["size"][idx] * 0.5
                v = ps["V"][idx]
                down = v[:, 2] < 0
                v[:, 0:2] *= (1.0 - g.friction)
                v[down, 2] = -v[down, 2] * g.bounce
                ps["V"][idx] = v
                ps["hits"][idx] = np.minimum(ps["hits"][idx].astype(np.int32) + 1, 255).astype(np.uint8)
                _respond(ps, idx, g, rng, np.tile([[0, 0, 1.0]], (len(idx), 1)), kill)
        for c in colliders:
            sd, cur, prev = c.sdf, c.M, c.Mprev
            hit = np.zeros(n, np.uint8)
            sx, sy, sz = sd.dims
            cnt = lib.collide_sdf(n, fp(ps["P"]), fp(ps["V"]), fp(ps["size"]), u8(hit), u8(act), fp(sd.data),
                                  sx, sy, sz, sd.spacing, *sd.origin, dp(c.Minv), dp(cur), dp(prev), sd.scale,
                                  max(dt, 1e-6), c.bounce, c.friction, 0.5)
            if cnt:
                idx = np.nonzero(hit)[0]
                ps["hits"][idx] = np.minimum(ps["hits"][idx].astype(np.int32) + 1, 255).astype(np.uint8)
                vn = ps["V"][idx]
                nrm = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)
                _respond(ps, idx, c, rng, nrm, kill)
        ps.d["age"] += dt
        aged = ps["age"][:n] >= ps["life"][:n]
        if death_rep is not None:
            death_rep.spawn(ps, np.nonzero(aged & ~kill)[0], rng)
        dead = np.zeros(ps.n, bool)
        dead[:n] = aged | kill
        ps.keep(~dead)


def _respond(ps, idx, c, rng, normals, kill):
    """Collision response beyond bounce: stick / kill, and replicate on impact."""
    first = ps["hits"][idx] == 1
    if c.replicate is not None:
        sel = idx[first] if c.mode != "KILL" else idx
        nrm = normals[first] if c.mode != "KILL" else normals
        c.replicate.spawn(ps, sel, rng, normals=nrm)
    if c.mode == "STICK":
        ps["state"][idx] = STUCK
        ps["V"][idx] = 0.0
    elif c.mode == "KILL":
        kill[idx] = True
