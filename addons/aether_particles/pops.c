/* Aether Particles: POP-style particle operators.
 * Particles are SoA float arrays: P (3n), V (3n), plus per-particle mass factor and seed.
 * Forces accumulate into V; integration, kill and emission happen in Python (numpy). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ noise (improved Perlin) */

static const uint8_t PERM0[256] = {
    151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23,190,6,148,
    247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,
    74,165,71,134,139,48,27,166,77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,102,143,54,
    65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,
    52,217,226,250,124,123,5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,223,183,170,213,
    119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,
    218,246,97,228,251,34,242,193,238,210,144,12,191,179,162,241,81,51,145,235,249,14,239,107,49,192,214,31,181,199,106,157,
    184,84,204,176,115,121,50,45,127,4,150,254,138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180};
static uint8_t PERM[512];
static int perm_ready = 0;

static void perm_init(void) {
    if (perm_ready) return;
    for (int i = 0; i < 512; i++) PERM[i] = PERM0[i & 255];
    perm_ready = 1;
}

static inline double fade(double t) { return t * t * t * (t * (t * 6 - 15) + 10); }
static inline double lerp(double a, double b, double t) { return a + t * (b - a); }
static inline double grad(int h, double x, double y, double z) {
    h &= 15;
    double u = h < 8 ? x : y, v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

static double perlin(double x, double y, double z) {
    int X = (int)floor(x) & 255, Y = (int)floor(y) & 255, Z = (int)floor(z) & 255;
    x -= floor(x); y -= floor(y); z -= floor(z);
    double u = fade(x), v = fade(y), w = fade(z);
    int A = PERM[X] + Y, AA = PERM[A] + Z, AB = PERM[A + 1] + Z, B = PERM[X + 1] + Y, BA = PERM[B] + Z, BB = PERM[B + 1] + Z;
    return lerp(lerp(lerp(grad(PERM[AA], x, y, z), grad(PERM[BA], x - 1, y, z), u),
                     lerp(grad(PERM[AB], x, y - 1, z), grad(PERM[BB], x - 1, y - 1, z), u), v),
                lerp(lerp(grad(PERM[AA + 1], x, y, z - 1), grad(PERM[BA + 1], x - 1, y, z - 1), u),
                     lerp(grad(PERM[AB + 1], x, y - 1, z - 1), grad(PERM[BB + 1], x - 1, y - 1, z - 1), u), v), w);
}

/* fractal potential, 2 octaves */
static inline double pot(double x, double y, double z) {
    return perlin(x, y, z) + 0.5 * perlin(2.03 * x + 17.1, 2.03 * y - 3.7, 2.03 * z + 9.2);
}

/* divergence-free curl noise of three offset potentials; result roughly in [-2, 2] */
static void curl(double x, double y, double z, double *out) {
    const double e = 1e-3;
    double ax = 0, ay = 31.416, az = -47.853;
    double bx = 12.9898, by = -78.233, bz = 5.1;
    double cx = -91.7, cy = 3.33, cz = 61.2;
#define PA(X, Y, Z) pot((X) + ax, (Y) + ay, (Z) + az)
#define PB(X, Y, Z) pot((X) + bx, (Y) + by, (Z) + bz)
#define PC(X, Y, Z) pot((X) + cx, (Y) + cy, (Z) + cz)
    double dCdy = (PC(x, y + e, z) - PC(x, y - e, z)) / (2 * e);
    double dBdz = (PB(x, y, z + e) - PB(x, y, z - e)) / (2 * e);
    double dAdz = (PA(x, y, z + e) - PA(x, y, z - e)) / (2 * e);
    double dCdx = (PC(x + e, y, z) - PC(x - e, y, z)) / (2 * e);
    double dBdx = (PB(x + e, y, z) - PB(x - e, y, z)) / (2 * e);
    double dAdy = (PA(x, y + e, z) - PA(x, y - e, z)) / (2 * e);
#undef PA
#undef PB
#undef PC
    out[0] = dCdy - dBdz;
    out[1] = dAdz - dCdx;
    out[2] = dBdx - dAdy;
}

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
    return x;
}
static inline double h01(uint32_t x) { return (hash32(x) & 0xffffff) / 16777216.0; }

/* ------------------------------------------------------------------ forces */

enum { F_GRAVITY = 0, F_DRAG, F_WIND, F_CURL, F_VORTEX, F_ATTRACT, F_TURB, F_LIMIT };

/* drag: per-particle factor (e.g. 1/size) scales air-resistance style forces; may be NULL.
 * seeds: per-particle uint32 for random jitter; frame: integer used to vary jitter. */
void force(int n, float *P, float *V, const float *drag, const uint32_t *seeds, const uint8_t *active, int type,
           const double *k, double dt, double time, int frame) {
    perm_init();
    for (int p = 0; p < n; p++) {
        if (active && !active[p]) continue;
        float *v = V + 3 * p;
        const float *x = P + 3 * p;
        double dm = drag ? drag[p] : 1.0;
        switch (type) {
        case F_GRAVITY:
            v[0] += (float)(k[0] * dt); v[1] += (float)(k[1] * dt); v[2] += (float)(k[2] * dt);
            break;
        case F_DRAG: {
            double f = exp(-k[0] * dm * dt);
            v[0] *= (float)f; v[1] *= (float)f; v[2] *= (float)f;
        } break;
        case F_WIND: { /* k0..2 wind velocity, k3 coupling (1/s), k4 gust amplitude, k5 frequency, k6 speed */
            double w[3] = {k[0], k[1], k[2]};
            if (k[4] > 0) {
                double c[3], t = time * k[6];
                curl(x[0] * k[5] + t, x[1] * k[5], x[2] * k[5] - 0.7 * t, c);
                for (int a = 0; a < 3; a++) w[a] += k[4] * c[a];
            }
            double f = 1.0 - exp(-k[3] * dm * dt);
            for (int a = 0; a < 3; a++) v[a] += (float)((w[a] - v[a]) * f);
        } break;
        case F_CURL: { /* k0 amplitude (m/s), k1 frequency (1/m), k2 evolution speed, k3 coupling (1/s, 0 = pure accel)
                          k4..6 offset */
            double c[3], t = time * k[2];
            curl((x[0] + k[4]) * k[1] + 0.31 * t, (x[1] + k[5]) * k[1] - 0.17 * t, (x[2] + k[6]) * k[1] + t, c);
            if (k[3] > 0) {
                double f = 1.0 - exp(-k[3] * dm * dt);
                for (int a = 0; a < 3; a++) v[a] += (float)((k[0] * c[a] - v[a]) * f);
            } else {
                for (int a = 0; a < 3; a++) v[a] += (float)(k[0] * c[a] * dt);
            }
        } break;
        case F_VORTEX: { /* k0..2 origin, k3..5 unit axis, k6 swirl (m/s target speed), k7 pull (m/s² inward),
                            k8 lift (m/s² along axis), k9 radius, k10 falloff power, k11 coupling (1/s) */
            double d[3] = {x[0] - k[0], x[1] - k[1], x[2] - k[2]};
            double h = d[0] * k[3] + d[1] * k[4] + d[2] * k[5];
            double r[3] = {d[0] - h * k[3], d[1] - h * k[4], d[2] - h * k[5]};
            double rl = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            if (rl < 1e-6) break;
            double fall = k[9] > 0 ? pow(fmax(0.0, 1.0 - rl / k[9]), k[10]) : 1.0;
            if (fall <= 0) break;
            double rn[3] = {r[0] / rl, r[1] / rl, r[2] / rl};
            double tg[3] = {k[4] * rn[2] - k[5] * rn[1], k[5] * rn[0] - k[3] * rn[2], k[3] * rn[1] - k[4] * rn[0]};
            double vt = v[0] * tg[0] + v[1] * tg[1] + v[2] * tg[2];
            double f = 1.0 - exp(-k[11] * dt);
            double dv = (k[6] * fall - vt) * f;
            double vn = vt + dv;
            double cen = vn * vn / fmax(rl, 0.05);  /* keeps the swirl on its orbit; pull then spirals inward */
            for (int a = 0; a < 3; a++)
                v[a] += (float)(dv * tg[a] - (k[7] * fall + cen) * rn[a] * dt + k[8] * fall * k[3 + a] * dt);
        } break;
        case F_ATTRACT: { /* k0..2 point, k3 strength (m/s², negative repels), k4 radius, k5 mode (0 smooth, 1 1/r²),
                             k6 softening */
            double d[3] = {k[0] - x[0], k[1] - x[1], k[2] - x[2]};
            double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], r = sqrt(r2) + 1e-9;
            double s;
            if (k[5] > 0.5) s = k[3] / (r2 + k[6] * k[6]);
            else s = k[4] > 0 ? k[3] * fmax(0.0, 1.0 - r / k[4]) : k[3];
            if (k[5] > 0.5 && k[4] > 0 && r > k[4]) s = 0;
            for (int a = 0; a < 3; a++) v[a] += (float)(s * d[a] / r * dt);
        } break;
        case F_TURB: { /* k0 amplitude (m/s²) random jitter, new each frame */
            uint32_t sd = seeds ? seeds[p] : (uint32_t)p;
            uint32_t b = sd * 2654435761u + (uint32_t)frame * 97531u;
            double gx = h01(b) - 0.5, gy = h01(b ^ 0x9e3779b9u) - 0.5, gz = h01(b ^ 0x7f4a7c15u) - 0.5;
            v[0] += (float)(k[0] * gx * 2 * dt); v[1] += (float)(k[0] * gy * 2 * dt); v[2] += (float)(k[0] * gz * 2 * dt);
        } break;
        case F_LIMIT: { /* k0 min speed, k1 max speed */
            double s = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            double t = s;
            if (k[1] > 0 && s > k[1]) t = k[1];
            if (k[0] > 0 && s < k[0]) t = k[0];
            if (s > 1e-9 && t != s) { double f = t / s; v[0] *= (float)f; v[1] *= (float)f; v[2] *= (float)f; }
        } break;
        }
    }
}

/* ------------------------------------------------------------------ flocking / interaction */

/* Boids: separation, alignment, cohesion within radius. Spatial hash, counting sort. */
void interact(int n, const float *P, float *V, double radius, double sep, double align, double coh, double dt,
              int maxnb, float *tmp /* 3n */) {
    if (n == 0 || radius <= 0) return;
    int tsize = 1;
    while (tsize < 2 * n) tsize <<= 1;
    int *cnt = (int *)calloc(tsize + 1, sizeof(int));
    int *order = (int *)malloc(n * sizeof(int));
    uint32_t *key = (uint32_t *)malloc(n * sizeof(uint32_t));
    double inv = 1.0 / radius;
#define HKEY(I, J, K) ((((uint32_t)(I) * 73856093u) ^ ((uint32_t)(J) * 19349663u) ^ ((uint32_t)(K) * 83492791u)) & (uint32_t)(tsize - 1))
    for (int p = 0; p < n; p++) {
        int i = (int)floor(P[3 * p] * inv), j = (int)floor(P[3 * p + 1] * inv), k = (int)floor(P[3 * p + 2] * inv);
        key[p] = HKEY(i, j, k);
        cnt[key[p] + 1]++;
    }
    for (int t = 0; t < tsize; t++) cnt[t + 1] += cnt[t];
    int *fill = (int *)malloc(tsize * sizeof(int));
    memcpy(fill, cnt, tsize * sizeof(int));
    for (int p = 0; p < n; p++) order[fill[key[p]]++] = p;
    free(fill);
    double r2 = radius * radius;
    for (int p = 0; p < n; p++) {
        const float *x = P + 3 * p;
        int ci = (int)floor(x[0] * inv), cj = (int)floor(x[1] * inv), ck = (int)floor(x[2] * inv);
        double s[3] = {0, 0, 0}, al[3] = {0, 0, 0}, ce[3] = {0, 0, 0};
        int m = 0;
        for (int dk = -1; dk <= 1 && m < maxnb; dk++)
            for (int dj = -1; dj <= 1 && m < maxnb; dj++)
                for (int di = -1; di <= 1 && m < maxnb; di++) {
                    uint32_t h = HKEY(ci + di, cj + dj, ck + dk);
                    for (int t = cnt[h]; t < cnt[h + 1] && m < maxnb; t++) {
                        int q = order[t];
                        if (q == p) continue;
                        double d[3] = {x[0] - P[3 * q], x[1] - P[3 * q + 1], x[2] - P[3 * q + 2]};
                        double dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if (dd >= r2 || dd < 1e-14) continue;
                        double dl = sqrt(dd), w = 1.0 - dl / radius;
                        for (int a = 0; a < 3; a++) {
                            s[a] += d[a] / dl * w;
                            al[a] += V[3 * q + a];
                            ce[a] += P[3 * q + a];
                        }
                        m++;
                    }
                }
        for (int a = 0; a < 3; a++) {
            double dv = 0;
            if (m) {
                dv += sep * s[a];
                dv += align * (al[a] / m - V[3 * p + a]);
                dv += coh * (ce[a] / m - x[a]);
            }
            tmp[3 * p + a] = (float)(V[3 * p + a] + dv * dt);
        }
    }
#undef HKEY
    memcpy(V, tmp, 3 * (size_t)n * sizeof(float));
    free(cnt); free(order); free(key);
}

/* ------------------------------------------------------------------ collisions */

static inline float samp(const float *a, int sx, int sy, int sz, double fx, double fy, double fz) {
    if (fx < 0) fx = 0; if (fy < 0) fy = 0; if (fz < 0) fz = 0;
    if (fx > sx - 1) fx = sx - 1; if (fy > sy - 1) fy = sy - 1; if (fz > sz - 1) fz = sz - 1;
    int i = (int)fx, j = (int)fy, k = (int)fz;
    if (i > sx - 2) i = sx - 2; if (j > sy - 2) j = sy - 2; if (k > sz - 2) k = sz - 2;
    double tx = fx - i, ty = fy - j, tz = fz - k;
#define A(I, J, K) a[(I) + sx * ((J) + sy * (K))]
    double c00 = A(i, j, k) * (1 - tx) + A(i + 1, j, k) * tx;
    double c10 = A(i, j + 1, k) * (1 - tx) + A(i + 1, j + 1, k) * tx;
    double c01 = A(i, j, k + 1) * (1 - tx) + A(i + 1, j, k + 1) * tx;
    double c11 = A(i, j + 1, k + 1) * (1 - tx) + A(i + 1, j + 1, k + 1) * tx;
#undef A
    return (float)((c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz);
}

/* SDF collider (local-space grid). Minv: world->local now, M: local->world now, Mprev: local->world before.
 * Response is applied to particles closer than their radius (size*rscale). hit[p] set to 1 on contact.
 * Returns the number of contacts. */
int collide_sdf(int n, float *P, float *V, const float *size, uint8_t *hit, const uint8_t *active, const float *sdf,
                int sx, int sy, int sz, double h, double ox, double oy, double oz, const double *Minv,
                const double *M, const double *Mprev, double scale, double dt, double bounce, double friction,
                double rscale) {
    int hits = 0;
    for (int p = 0; p < n; p++) {
        if (active && !active[p]) continue;
        double x = P[3 * p], y = P[3 * p + 1], z = P[3 * p + 2];
        double lx = Minv[0] * x + Minv[1] * y + Minv[2] * z + Minv[3];
        double ly = Minv[4] * x + Minv[5] * y + Minv[6] * z + Minv[7];
        double lz = Minv[8] * x + Minv[9] * y + Minv[10] * z + Minv[11];
        double fx = (lx - ox) / h, fy = (ly - oy) / h, fz = (lz - oz) / h;
        if (fx < 0 || fy < 0 || fz < 0 || fx > sx - 1 || fy > sy - 1 || fz > sz - 1) continue;
        double rad = size ? size[p] * rscale : 0.0;
        double phi = samp(sdf, sx, sy, sz, fx, fy, fz) * scale - rad;
        if (phi >= 0) continue;
        double gx = samp(sdf, sx, sy, sz, fx + 0.5, fy, fz) - samp(sdf, sx, sy, sz, fx - 0.5, fy, fz);
        double gy = samp(sdf, sx, sy, sz, fx, fy + 0.5, fz) - samp(sdf, sx, sy, sz, fx, fy - 0.5, fz);
        double gz = samp(sdf, sx, sy, sz, fx, fy, fz + 0.5) - samp(sdf, sx, sy, sz, fx, fy, fz - 0.5);
        /* local gradient -> world normal (inverse-transpose of M = Minv^T) */
        double nx = Minv[0] * gx + Minv[4] * gy + Minv[8] * gz;
        double ny = Minv[1] * gx + Minv[5] * gy + Minv[9] * gz;
        double nz = Minv[2] * gx + Minv[6] * gy + Minv[10] * gz;
        double nl = sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-12) continue;
        nx /= nl; ny /= nl; nz /= nl;
        /* surface velocity of the collider at this local point */
        double px = Mprev[0] * lx + Mprev[1] * ly + Mprev[2] * lz + Mprev[3];
        double py = Mprev[4] * lx + Mprev[5] * ly + Mprev[6] * lz + Mprev[7];
        double pz = Mprev[8] * lx + Mprev[9] * ly + Mprev[10] * lz + Mprev[11];
        double cx = M[0] * lx + M[1] * ly + M[2] * lz + M[3];
        double cy = M[4] * lx + M[5] * ly + M[6] * lz + M[7];
        double cz = M[8] * lx + M[9] * ly + M[10] * lz + M[11];
        double sv[3] = {(cx - px) / dt, (cy - py) / dt, (cz - pz) / dt};
        P[3 * p] = (float)(x - nx * phi);
        P[3 * p + 1] = (float)(y - ny * phi);
        P[3 * p + 2] = (float)(z - nz * phi);
        double vr[3] = {V[3 * p] - sv[0], V[3 * p + 1] - sv[1], V[3 * p + 2] - sv[2]};
        double vn = vr[0] * nx + vr[1] * ny + vr[2] * nz;
        if (vn < 0) {
            double vt[3] = {vr[0] - vn * nx, vr[1] - vn * ny, vr[2] - vn * nz};
            double f = 1.0 - friction;
            for (int a = 0; a < 3; a++) vr[a] = vt[a] * f;
            vr[0] -= bounce * vn * nx; vr[1] -= bounce * vn * ny; vr[2] -= bounce * vn * nz;
            for (int a = 0; a < 3; a++) V[3 * p + a] = (float)(vr[a] + sv[a]);
        }
        if (hit) hit[p] = 1;
        hits++;
    }
    return hits;
}
