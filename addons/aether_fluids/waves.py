"""Ocean waves: linear (Airy) wave trains summed over a few directional components.

A Liquid object with Ocean Waves on is cut to the wave surface at the first frame and its
water gets the orbital velocity of the waves, so they travel, steepen over shallows and break
by themselves. With Wave Maker on, a relaxation zone one wavelength wide along the upwind edge
of the domain keeps pulling the water toward the analytic waves, so swell keeps arriving."""

import ctypes
import math

import numpy as np


class WaveField:
    def __init__(self, ob, gravity, domain_lo, domain_hi):
        p = ob.aether_fluid
        corners = np.array([ob.matrix_world @ v.co for v in ob.data.vertices]) if len(ob.data.vertices) else None
        if corners is None:
            raise RuntimeError(f"{ob.name}: empty mesh")
        self.top = float(corners[:, 2].max())
        self.bed = float(corners[:, 2].min())
        a0 = 0.5 * p.wave_height
        self.level = self.top - a0
        self.depth = max(self.level - self.bed, 1e-3)
        self.g = max(float(np.linalg.norm(gravity)), 1e-3)
        rng = np.random.default_rng(p.wave_seed)
        comps = [(a0, p.wave_length, p.wave_angle, 0.0)]
        nsec = max(0, p.wave_count - 1)
        for i in range(nsec):
            f = rng.uniform(0.3, 0.8)
            amp = a0 * p.wave_chop * f / math.sqrt(nsec)
            comps.append((amp, p.wave_length * f, p.wave_angle + p.wave_spread * rng.uniform(-1, 1),
                          rng.uniform(0, 2 * math.pi)))
        self.a = np.array([c[0] for c in comps])
        self.k = np.array([2 * math.pi / c[1] for c in comps])
        th = np.array([c[2] for c in comps])
        self.dir = np.stack([np.cos(th), np.sin(th)], 1)
        self.phi = np.array([c[3] for c in comps])
        self.w = np.sqrt(self.g * self.k * np.tanh(self.k * self.depth))
        self.kd = np.minimum(self.k * self.depth, 30.0)
        self.maker = p.wave_maker
        self.absorb = p.wave_absorb
        main = self.dir[0]
        lo, hi = np.asarray(domain_lo, float), np.asarray(domain_hi, float)
        cx = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        self.main = main
        self.start = float((cx @ main).min())
        self.end = float((cx @ main).max())
        self.zone = max(p.wave_length, 1e-3)
        self.tau = 0.15 * 2 * math.pi / self.w[0]
        self.lo, self.hi = lo, hi
        self._cmp = self._W = None

    def eta(self, xy, t=0.0):
        ph = xy @ (self.dir * self.k[:, None]).T - self.w * t + self.phi
        return np.cos(ph) @ self.a

    def velocity(self, x, t=0.0):
        xy = x[:, :2].astype(np.float64)
        eta = self.eta(xy, t)
        # Wheeler stretching: map the column bed..surface onto bed..level so crests stay finite
        s = self.depth * (x[:, 2] - self.bed) / np.maximum(self.depth + eta, 1e-3)
        s = np.clip(s, 0.0, self.depth)
        ks = np.minimum(self.k[None, :] * s[:, None], 30.0)
        sh = np.sinh(self.kd)
        ph = xy @ (self.dir * self.k[:, None]).T - self.w * t + self.phi
        amp = self.a * self.w / sh
        horiz = np.cosh(ks) * np.cos(ph) * amp
        vert = np.sinh(ks) * np.sin(ph) * amp
        v = np.zeros((len(x), 3))
        v[:, 0] = horiz @ self.dir[:, 0]
        v[:, 1] = horiz @ self.dir[:, 1]
        v[:, 2] = vert.sum(1)
        return v, eta

    def seed(self, sim, n0, n1):
        """Cut freshly emitted particles [n0, n1) to the wave surface and give them orbital velocity."""
        if n1 <= n0:
            return
        x = sim.x[n0:n1]
        v, eta = self.velocity(x)
        keep = x[:, 2] <= self.level + eta
        m = int(keep.sum())
        sim.x[n0:n0 + m] = x[keep]
        sim.v[n0:n0 + m] = sim.v[n0:n1][keep] + v[keep].astype(np.float32)
        sim.T[n0:n0 + m] = sim.T[n0:n1][keep]
        sim.lock[n0:n0 + m] = sim.lock[n0:n1][keep]
        sim.n = n0 + m

    def relax(self, sim, t, dt):
        """Pull the water in the wave-maker zone toward the analytic waves at time t, and calm it
        in the absorbing zone at the downwind edge so waves leave without reflecting.
        Water well above the target crest is pushed down; missing water is filled by the flow."""
        if not sim.n or not (self.maker or self.absorb):
            return
        if self._cmp is None:
            self._cmp = np.ascontiguousarray(np.stack([self.a, self.k, self.dir[:, 0], self.dir[:, 1],
                                                       self.phi, self.w], 1), np.float64)
            self._W = np.array([self.bed, self.depth, self.level, self.main[0], self.main[1], self.start,
                                self.end, self.zone, self.tau, float(self.maker), float(self.absorb), sim.dx],
                               np.float64)
        F = ctypes.POINTER(ctypes.c_float)
        D = ctypes.POINTER(ctypes.c_double)
        sim.lib.wave_relax(sim.n, sim.x.ctypes.data_as(F), sim.v.ctypes.data_as(F), len(self.a),
                           self._cmp.ctypes.data_as(D), self._W.ctypes.data_as(D), float(t), float(dt))
