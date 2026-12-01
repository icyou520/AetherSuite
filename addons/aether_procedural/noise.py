"""Vectorized gradient (Perlin) noise, fBm and hashing on numpy arrays."""

import numpy as np

_rng = np.random.default_rng(1337)
_PERM = np.concatenate([_rng.permutation(256)] * 2).astype(np.int64)
_G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
               [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [0, -1, 1], [-1, 1, 0], [0, -1, -1]],
              np.float64)


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin(P):
    """Signed noise in about [-1, 1] for (N, 3) points."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    Pi = np.floor(P).astype(np.int64)
    f = P - Pi
    Pi &= 255
    u, v, w = _fade(f[:, 0]), _fade(f[:, 1]), _fade(f[:, 2])
    X, Y, Z = Pi[:, 0], Pi[:, 1], Pi[:, 2]
    p = _PERM

    def grad(h, x, y, z):
        g = _G[h & 15]
        return g[:, 0] * x + g[:, 1] * y + g[:, 2] * z

    A = p[X] + Y
    AA, AB = p[A] + Z, p[A + 1] + Z
    Bq = p[X + 1] + Y
    BA, BB = p[Bq] + Z, p[Bq + 1] + Z
    x, y, z = f[:, 0], f[:, 1], f[:, 2]
    n000 = grad(p[AA], x, y, z)
    n100 = grad(p[BA], x - 1, y, z)
    n010 = grad(p[AB], x, y - 1, z)
    n110 = grad(p[BB], x - 1, y - 1, z)
    n001 = grad(p[AA + 1], x, y, z - 1)
    n101 = grad(p[BA + 1], x - 1, y, z - 1)
    n011 = grad(p[AB + 1], x, y - 1, z - 1)
    n111 = grad(p[BB + 1], x - 1, y - 1, z - 1)
    x1 = n000 + u * (n100 - n000)
    x2 = n010 + u * (n110 - n010)
    x3 = n001 + u * (n101 - n001)
    x4 = n011 + u * (n111 - n011)
    y1 = x1 + v * (x2 - x1)
    y2 = x3 + v * (x4 - x3)
    return y1 + w * (y2 - y1)


def fbm(P, octaves=3, lacunarity=2.0, roughness=0.5, freq=1.0, offset=(0, 0, 0)):
    P = np.asarray(P, np.float64).reshape(-1, 3) * freq + np.asarray(offset, np.float64)
    total = np.zeros(len(P))
    amp, norm = 1.0, 0.0
    for o in range(max(1, int(octaves))):
        total += amp * perlin(P + o * 17.31)
        norm += amp
        amp *= roughness
        P = P * lacunarity
    return total / max(norm, 1e-9)


def vfbm(P, **kw):
    P = np.asarray(P, np.float64).reshape(-1, 3)
    return np.stack([fbm(P + (0, 0, 0), **kw), fbm(P + (31.4, 7.7, 2.9), **kw), fbm(P + (-5.3, 19.1, 11.7), **kw)], 1)


def hash01(i, seed=0.0):
    """Deterministic per-element random in [0, 1) from integer ids."""
    x = np.asarray(i, np.float64) * 12.9898 + float(seed) * 78.233 + 0.1
    s = np.sin(x) * 43758.5453
    return s - np.floor(s)
