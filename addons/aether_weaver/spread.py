"""Spread solver: a front that travels over a point graph from seeds, with noisy speed.

Arrival times are found incrementally (Dijkstra), so seeds can ignite at any time (e.g. when a moving object
touches the surface). value(t) ramps 0 -> 1 over `ramp` seconds after the front arrives."""

import heapq

import numpy as np


def _hash3(i, j, k, seed):
    h = (i.astype(np.int64) * 73856093) ^ (j.astype(np.int64) * 19349663) ^ (k.astype(np.int64) * 83492791) ^ seed
    h = (h * 0x5BD1E995) & 0xFFFFFFFF
    h ^= h >> 15
    return (h & 0xFFFF).astype(np.float64) / 65535.0


def noise3(P, scale, seed=0):
    """Smooth value noise in [0, 1] at points P (N, 3)."""
    q = np.asarray(P, np.float64) * scale
    b = np.floor(q).astype(np.int64)
    f = q - b
    f = f * f * (3 - 2 * f)
    out = np.zeros(len(q))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += w * _hash3(b[:, 0] + dx, b[:, 1] + dy, b[:, 2] + dz, seed)
    return out


class Spread:
    def __init__(self, P, edges, speed, noise=0.5, noise_scale=2.0, ramp=0.5, seed=0):
        """P (N, 3) rest positions, edges (M, 2) graph, speed m/s."""
        n = len(P)
        self.n = n
        self.T = np.full(n, np.inf)
        self.ramp = max(ramp, 1e-4)
        e = np.asarray(edges, np.int64).reshape(-1, 2)
        e = e[e[:, 0] != e[:, 1]]
        nz = noise3(P, noise_scale, seed) if noise > 0 else np.full(n, 0.5)
        L = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
        sp = speed * np.maximum(0.05, 1.0 + noise * (nz[e[:, 0]] + nz[e[:, 1]] - 1.0))
        cost = L / np.maximum(sp, 1e-6)
        a = np.concatenate([e[:, 0], e[:, 1]])
        b = np.concatenate([e[:, 1], e[:, 0]])
        c = np.concatenate([cost, cost])
        order = np.argsort(a, kind="stable")
        self.nb, self.cost = b[order], c[order]
        self.start = np.searchsorted(a[order], np.arange(n + 1))
        self.heap = []

    def ignite(self, idx, t):
        T = self.T
        for i in np.asarray(idx, np.int64).ravel().tolist():
            if t < T[i]:
                T[i] = t
                heapq.heappush(self.heap, (t, i))

    def advance(self, t):
        T, heap, st, nb, cost = self.T, self.heap, self.start, self.nb, self.cost
        while heap and heap[0][0] <= t:
            ti, i = heapq.heappop(heap)
            if ti > T[i]:
                continue
            for k in range(st[i], st[i + 1]):
                j = nb[k]
                tj = ti + cost[k]
                if tj < T[j]:
                    T[j] = tj
                    heapq.heappush(heap, (tj, int(j)))

    def value(self, t):
        return np.clip((t - self.T) / self.ramp, 0.0, 1.0).astype(np.float32)


class FieldSpread:
    """Spread driven by an Aether Fields bake instead of seeds (same interface as Spread).
    With `keep`, a point that was reached stays reached (burnt holes and cracks don't heal)."""

    def __init__(self, ob, n, f0, fps, keep, layer="", idx=None, nsrc=None):
        """idx: the object vertex (where the field is baked) behind each of the n points."""
        from . import fieldmask
        self.fm, self.ob, self.n, self.f0, self.fps = fieldmask, ob, n, f0, fps
        self.keep, self.layer = keep, layer
        self.idx, self.nsrc = idx, (nsrc if idx is not None else n)
        self.T = np.full(n, np.inf)
        self.peak = np.zeros(n, np.float32)
        self._t, self._v = None, self.peak

    def ignite(self, idx, t):
        pass

    def advance(self, t):
        pass

    def value(self, t):
        if t == self._t:
            return self._v
        w = self.fm.weights(self.ob, self.f0 + t * self.fps, self.nsrc, layer=self.layer)
        if w is not None and self.idx is not None:
            w = w[self.idx]
        w = np.zeros(self.n, np.float32) if w is None else np.where(w > 0.98, 1.0, w).astype(np.float32)
        if self.keep:
            np.maximum(self.peak, w, out=self.peak)
            w = self.peak.copy()
        self.T[(w > 0) & ~np.isfinite(self.T)] = t
        self._t, self._v = t, w
        return w
