"""Vectorised seeded 3D value noise / fBm in numpy (no compiled dependencies)."""

import numpy as np


class Noise:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        p = rng.permutation(256).astype(np.int32)
        self.perm = np.concatenate([p, p])
        self.vals = rng.random(256).astype(np.float32)
        self.off = rng.uniform(0, 256, size=(16, 3)).astype(np.float32)

    def value(self, x, y, z):
        xf, yf, zf = np.floor(x), np.floor(y), np.floor(z)
        xi = xf.astype(np.int32) & 255
        yi = yf.astype(np.int32) & 255
        zi = zf.astype(np.int32) & 255
        u, v, w = x - xf, y - yf, z - zf
        u = u * u * (3 - 2 * u)
        v = v * v * (3 - 2 * v)
        w = w * w * (3 - 2 * w)
        P, V = self.perm, self.vals
        x1, y1, z1 = (xi + 1) & 255, (yi + 1) & 255, (zi + 1) & 255
        a0, a1 = P[xi], P[x1]
        b00, b01, b10, b11 = P[a0 + yi], P[a0 + y1], P[a1 + yi], P[a1 + y1]

        def c(b, zz):
            return V[P[b + zz] & 255]

        lx0 = c(b00, zi) + (c(b10, zi) - c(b00, zi)) * u
        lx1 = c(b01, zi) + (c(b11, zi) - c(b01, zi)) * u
        lx2 = c(b00, z1) + (c(b10, z1) - c(b00, z1)) * u
        lx3 = c(b01, z1) + (c(b11, z1) - c(b01, z1)) * u
        ly0 = lx0 + (lx1 - lx0) * v
        ly1 = lx2 + (lx3 - lx2) * v
        return ly0 + (ly1 - ly0) * w

    def fbm(self, x, y, z, octaves=4, lacunarity=2.03, gain=0.5, billow=False, salt=0):
        """Fractal noise in [0, 1]; billow folds each octave into puffy, cauliflower-like lobes."""
        total = np.zeros_like(x, dtype=np.float32)
        amp, norm, f = 1.0, 0.0, 1.0
        for o in range(int(octaves)):
            ox, oy, oz = self.off[(o + salt) % 16]
            n = self.value(x * f + ox, y * f + oy, z * f + oz)
            if billow:
                n = 1.0 - np.abs(2.0 * n - 1.0)
            total += amp * n
            norm += amp
            amp *= gain
            f *= lacunarity
        return total / norm
