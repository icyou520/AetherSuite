/* MLS-MPM physics shared verbatim by the Metal (GPU) and C (CPU) backends.
 *
 * Moving Least Squares MPM with APIC transfers (Hu et al. 2018), quadratic B-splines.
 * Constitutive models: fixed-corotated elasticity (Stomakhin 2012), snow plasticity with hardening
 * (Stomakhin 2013), Drucker-Prager sand with volume correction (Klar 2016, Tampubolon 2017),
 * weakly compressible viscous fluid, von Mises / Perzyna viscoplasticity on Hencky strain (Yue 2015 style,
 * mud, clay, toothpaste, metal), heat transfer with melting / solidifying phase blend (Stomakhin 2014 style),
 * and brittle damage that turns broken material into granular rubble (Wolper 2019 style).
 *
 * Written in the C subset that is also valid Metal Shading Language: no float3 in structs, flat arrays. */

#ifndef MPM_COMMON_H
#define MPM_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define FN static inline
#define TP thread
#define DC device const
#define DV device
#define CST constant
#define GRID_T device atomic_float
#define STAT_T device atomic_uint
#define ATOMIC_ADD(p, i, v) atomic_fetch_add_explicit(&(p)[(i)], (v), memory_order_relaxed)
#define ATOMIC_MAXU(p, i, v) atomic_fetch_max_explicit(&(p)[(i)], (v), memory_order_relaxed)
#define ATOMIC_MINU(p, i, v) atomic_fetch_min_explicit(&(p)[(i)], (v), memory_order_relaxed)
#define F2U(x) as_type<uint>(x)
#define SQRT sqrt
#define LOG log
#define EXP exp
#define FABS fabs
#define FMIN fmin
#define FMAX fmax
#define FLOOR floor
#define POW pow
typedef uint u32;
#else
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#define FN static inline
#define TP
#define DC const
#define DV
#define CST const
#define GRID_T float
#define STAT_T uint32_t
typedef uint32_t u32;
FN void atomic_addf(float *p, float v) {
    u32 *q = (u32 *)p, old = __atomic_load_n(q, __ATOMIC_RELAXED), nw;
    float f;
    do {
        memcpy(&f, &old, 4);
        f += v;
        memcpy(&nw, &f, 4);
    } while (!__atomic_compare_exchange_n(q, &old, nw, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
}
FN void atomic_maxu(u32 *p, u32 v) {
    u32 old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (old < v && !__atomic_compare_exchange_n(p, &old, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
FN void atomic_minu(u32 *p, u32 v) {
    u32 old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (old > v && !__atomic_compare_exchange_n(p, &old, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
FN u32 f2u(float x) { u32 u; memcpy(&u, &x, 4); return u; }
#define ATOMIC_ADD(p, i, v) atomic_addf(&(p)[(i)], (v))
#define ATOMIC_MAXU(p, i, v) atomic_maxu(&(p)[(i)], (v))
#define ATOMIC_MINU(p, i, v) atomic_minu(&(p)[(i)], (v))
#define F2U(x) f2u(x)
#define SQRT sqrtf
#define LOG logf
#define EXP expf
#define FABS fabsf
#define FMIN fminf
#define FMAX fmaxf
#define FLOOR floorf
#define POW powf
#endif

/* ------------------------------------------------------------------ shared parameter blocks */

enum { M_ELASTIC = 0, M_SNOW = 1, M_SAND = 2, M_FLUID = 3, M_VISCO = 4 };
enum { F_MELT = 1, F_DAMAGE = 2 };
enum { C_SLIP = 0, C_STICKY = 1, C_SLIDE = 2 };
enum { HELD = 0x10000 };  /* material id + HELD: kinematic particle (engine.HELD) */

typedef struct {
    int model, flags;
    float density, mu, lam;
    float theta_c, theta_s, hardening;               /* snow / crushable foam */
    float alpha, cohesion;                           /* Drucker-Prager sand */
    float bulk, tension, viscosity;                  /* fluid; viscosity also damps solids */
    float yield_stress, plastic_visc, yield_hardening; /* von Mises viscoplastic */
    float melt_point, melt_width, liquid_bulk, liquid_visc; /* phase change */
    float damage_strain, damage_rate;                /* brittle */
    float conductivity, pad0;
} MatParams;

typedef struct {
    float M0[12], M1[12]; /* local -> world, 3x4 rows, at the start / end of the frame */
    float I0[12], I1[12]; /* world -> local */
    float origin[3], h;   /* signed distance grid (local space) */
    int dims[3], offset;
    float friction, thickness, temperature, heat_rate;
    int mode, heats, pad1, pad2;
} ColliderDesc;

typedef struct {
    int n_particles, n_markers, nx, ny, nz, n_colliders, use_ground, fixed; /* fixed: grid holds fixed-point sums */
    float dx, inv_dx, dt, frame_dt;
    float origin[3], frac;
    float gravity[3], damping;
    float ground_z, ground_friction, ambient_temp, cooling;
    float m_ref, drag, wind[3], vmax;
    float qm, qp, qh, pad1; /* fixed-point scales for mass, momentum, heat */
    int blo[3], bn[3];      /* active node box: only these nodes are cleared and updated */
} StepParams;

/* ------------------------------------------------------------------ small linear algebra */

typedef struct { float x, y, z; } V3;
typedef struct { float m[9]; } M3; /* row major */

FN V3 v3(float x, float y, float z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
FN V3 vadd(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
FN V3 vsub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
FN V3 vmul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
FN float vdot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN float vlen(V3 a) { return SQRT(vdot(a, a)); }
FN V3 vcross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

FN M3 mzero(void) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = 0.0f; return r; }
FN M3 mid(void) { M3 r = mzero(); r.m[0] = r.m[4] = r.m[8] = 1.0f; return r; }
FN M3 mmul(M3 a, M3 b) {
    M3 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r.m[i * 3 + j] = a.m[i * 3] * b.m[j] + a.m[i * 3 + 1] * b.m[3 + j] + a.m[i * 3 + 2] * b.m[6 + j];
    return r;
}
FN M3 mmulT(M3 a, M3 b) { /* a b^T */
    M3 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r.m[i * 3 + j] = a.m[i * 3] * b.m[j * 3] + a.m[i * 3 + 1] * b.m[j * 3 + 1] + a.m[i * 3 + 2] * b.m[j * 3 + 2];
    return r;
}
FN M3 mTmul(M3 a, M3 b) { /* a^T b */
    M3 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r.m[i * 3 + j] = a.m[i] * b.m[j] + a.m[3 + i] * b.m[3 + j] + a.m[6 + i] * b.m[6 + j];
    return r;
}
FN M3 madd(M3 a, M3 b) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = a.m[i] + b.m[i]; return r; }
FN M3 msub(M3 a, M3 b) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = a.m[i] - b.m[i]; return r; }
FN M3 mscale(M3 a, float s) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = a.m[i] * s; return r; }
FN float mdet(M3 a) {
    return a.m[0] * (a.m[4] * a.m[8] - a.m[5] * a.m[7]) - a.m[1] * (a.m[3] * a.m[8] - a.m[5] * a.m[6]) +
           a.m[2] * (a.m[3] * a.m[7] - a.m[4] * a.m[6]);
}
FN V3 mvec(M3 a, V3 v) {
    return v3(a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z, a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
              a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z);
}
FN V3 mcol(M3 a, int c) { return v3(a.m[c], a.m[3 + c], a.m[6 + c]); }
FN M3 mcols(V3 a, V3 b, V3 c) {
    M3 r;
    r.m[0] = a.x; r.m[1] = b.x; r.m[2] = c.x;
    r.m[3] = a.y; r.m[4] = b.y; r.m[5] = c.y;
    r.m[6] = a.z; r.m[7] = b.z; r.m[8] = c.z;
    return r;
}
FN M3 udvt(M3 U, V3 s, M3 V) { /* U diag(s) V^T */
    M3 r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r.m[i * 3 + j] = U.m[i * 3] * s.x * V.m[j * 3] + U.m[i * 3 + 1] * s.y * V.m[j * 3 + 1] +
                             U.m[i * 3 + 2] * s.z * V.m[j * 3 + 2];
    return r;
}
FN M3 load9(DC float *a, int p) { M3 r; for (int i = 0; i < 9; i++) r.m[i] = a[p * 9 + i]; return r; }
FN void store9(DV float *a, int p, M3 v) { for (int i = 0; i < 9; i++) a[p * 9 + i] = v.m[i]; }
FN float clampf(float x, float a, float b) { return FMIN(FMAX(x, a), b); }

/* Cyclic Jacobi eigen-decomposition of a symmetric matrix: A becomes diagonal, A_in = V A_out V^T. */
FN void jacobi3(TP M3 *A, TP M3 *V) {
    *V = mid();
    for (int sweep = 0; sweep < 6; sweep++) {
        for (int pq = 0; pq < 3; pq++) {
            int p = pq == 2 ? 1 : 0, q = pq == 0 ? 1 : 2;
            float apq = A->m[p * 3 + q];
            float app = A->m[p * 3 + p], aqq = A->m[q * 3 + q];
            if (FABS(apq) <= 1e-9f * (FABS(app) + FABS(aqq)) + 1e-30f) continue;
            float th = (aqq - app) / (2.0f * apq);
            float t = (th >= 0.0f ? 1.0f : -1.0f) / (FABS(th) + SQRT(th * th + 1.0f));
            float c = 1.0f / SQRT(t * t + 1.0f), s = t * c;
            for (int k = 0; k < 3; k++) {
                float akp = A->m[k * 3 + p], akq = A->m[k * 3 + q];
                A->m[k * 3 + p] = c * akp - s * akq;
                A->m[k * 3 + q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; k++) {
                float apk = A->m[p * 3 + k], aqk = A->m[q * 3 + k];
                A->m[p * 3 + k] = c * apk - s * aqk;
                A->m[q * 3 + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; k++) {
                float vkp = V->m[k * 3 + p], vkq = V->m[k * 3 + q];
                V->m[k * 3 + p] = c * vkp - s * vkq;
                V->m[k * 3 + q] = s * vkp + c * vkq;
            }
        }
    }
}

FN void swapcol(TP M3 *V, TP float *e, int a, int b) {
    float t = e[a]; e[a] = e[b]; e[b] = t;
    for (int k = 0; k < 3; k++) {
        float u = V->m[k * 3 + a];
        V->m[k * 3 + a] = V->m[k * 3 + b];
        V->m[k * 3 + b] = u;
    }
}

FN V3 any_orth(V3 u) {
    V3 a = FABS(u.x) < 0.6f ? v3(1, 0, 0) : (FABS(u.y) < 0.6f ? v3(0, 1, 0) : v3(0, 0, 1));
    V3 r = vcross(u, a);
    return vmul(r, 1.0f / vlen(r));
}

/* Signed SVD F = U diag(S) V^T with det U = det V = +1; S sorted by magnitude, S.z < 0 when F is inverted. */
FN void svd3(M3 F, TP M3 *U, TP V3 *S, TP M3 *V) {
    M3 A = mTmul(F, F);
    jacobi3(&A, V);
    float e[3];
    e[0] = A.m[0]; e[1] = A.m[4]; e[2] = A.m[8];
    if (e[0] < e[1]) swapcol(V, e, 0, 1);
    if (e[0] < e[2]) swapcol(V, e, 0, 2);
    if (e[1] < e[2]) swapcol(V, e, 1, 2);
    if (mdet(*V) < 0.0f)
        for (int k = 0; k < 3; k++) V->m[k * 3 + 2] = -V->m[k * 3 + 2];
    M3 B = mmul(F, *V);
    V3 b0 = mcol(B, 0), b1 = mcol(B, 1), b2 = mcol(B, 2);
    float n0 = vlen(b0);
    V3 u0 = n0 > 1e-12f ? vmul(b0, 1.0f / n0) : v3(1, 0, 0);
    V3 u1 = vsub(b1, vmul(u0, vdot(u0, b1)));
    float n1 = vlen(u1);
    u1 = n1 > 1e-12f ? vmul(u1, 1.0f / n1) : any_orth(u0);
    V3 u2 = vcross(u0, u1);
    *S = v3(vdot(u0, b0), vdot(u1, b1), vdot(u2, b2));
    *U = mcols(u0, u1, u2);
}

/* ------------------------------------------------------------------ constitutive models (Kirchhoff stress) */

FN M3 tau_corotated(M3 F, M3 U, V3 S, M3 V, float mu, float lam) {
    M3 R = mmulT(U, V);
    float J = S.x * S.y * S.z;
    M3 t = mscale(mmulT(msub(F, R), F), 2.0f * mu);
    float d = lam * (J - 1.0f) * J;
    t.m[0] += d; t.m[4] += d; t.m[8] += d;
    return t;
}

FN M3 tau_hencky(M3 U, V3 S, float mu, float lam) {
    V3 e = v3(LOG(FMAX(FABS(S.x), 1e-6f)), LOG(FMAX(FABS(S.y), 1e-6f)), LOG(FMAX(FABS(S.z), 1e-6f)));
    float tr = e.x + e.y + e.z;
    V3 d = v3(2.0f * mu * e.x + lam * tr, 2.0f * mu * e.y + lam * tr, 2.0f * mu * e.z + lam * tr);
    return udvt(U, d, U);
}

FN M3 tau_fluid(float J, float bulk, float tension) {
    float p = bulk * (J - 1.0f) * J;
    if (J > 1.0f) p *= tension;
    M3 t = mzero();
    t.m[0] = t.m[4] = t.m[8] = p;
    return t;
}

FN M3 tau_viscous(M3 C, float J, float visc) {
    M3 t;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) t.m[i * 3 + j] = visc * J * (C.m[i * 3 + j] + C.m[j * 3 + i]);
    return t;
}

FN float solid_fraction(TP const MatParams *mp, float T) {
    if (!(mp->flags & F_MELT)) return 1.0f;
    float w = FMAX(mp->melt_width, 1e-4f);
    return clampf((mp->melt_point + w - T) / (2.0f * w), 0.0f, 1.0f);
}

/* s = per-particle state: s0 snow Jp / sand volume correction, s1 damage, s2 fluid J, s3 plastic strain */
FN M3 kirchhoff(TP const MatParams *mp, M3 F, M3 C, TP const float *s, float T) {
    float phi = solid_fraction(mp, T);
    M3 tau = mzero();
    float J;
    if (mp->model == M_FLUID) {
        J = s[2];
        tau = madd(tau_fluid(J, mp->bulk, mp->tension), tau_viscous(C, J, mp->viscosity));
        return tau;
    }
    M3 U, V;
    V3 S;
    svd3(F, &U, &S, &V);
    J = S.x * S.y * S.z;
    float mu = mp->mu, lam = mp->lam;
    bool rubble = (mp->flags & F_DAMAGE) && s[1] >= 1.0f;
    if (phi > 0.0f) {
        if (mp->model == M_SAND || mp->model == M_VISCO || rubble) {
            tau = tau_hencky(U, S, mu, lam);
        } else {
            if (mp->model == M_SNOW) {
                float h = clampf(EXP(mp->hardening * (1.0f - s[0])), 0.1f, 5.0f);
                mu *= h;
                lam *= h;
            }
            if ((mp->flags & F_DAMAGE) && s[1] > 0.0f) {
                float k = 1.0f - s[1];
                mu *= k;
                if (J > 1.0f) lam *= k;
            }
            tau = tau_corotated(F, U, S, V, mu, lam);
        }
        tau = mscale(tau, phi);
    }
    if (mp->viscosity > 0.0f) tau = madd(tau, tau_viscous(C, J, mp->viscosity * phi));
    if (phi < 1.0f)
        tau = madd(tau, mscale(madd(tau_fluid(J, mp->liquid_bulk, mp->tension), tau_viscous(C, J, mp->liquid_visc)),
                               1.0f - phi));
    return tau;
}

FN V3 sand_project(V3 S, TP float *vc, float mu, float lam, float alpha, float coh) {
    V3 e = v3(LOG(FMAX(FABS(S.x), 1e-4f)), LOG(FMAX(FABS(S.y), 1e-4f)), LOG(FMAX(FABS(S.z), 1e-4f)));
    float tr = e.x + e.y + e.z + *vc - coh;
    if (tr >= 0.0f) {
        /* bounded: spray that flew apart must still push back once it lands in a pile */
        *vc = FMIN(tr, 0.5f);
        float k = EXP(coh / 3.0f);
        return v3(k, k, k);
    }
    *vc = 0.0f;
    float m = (e.x + e.y + e.z) / 3.0f;
    V3 eh = v3(e.x - m, e.y - m, e.z - m);
    float n = vlen(eh) + 1e-20f;
    float dg = n + (3.0f * lam + 2.0f * mu) / (2.0f * mu) * tr * alpha;
    if (dg <= 0.0f) return v3(EXP(e.x), EXP(e.y), EXP(e.z));
    float k = dg / n;
    return v3(EXP(e.x - k * eh.x), EXP(e.y - k * eh.y), EXP(e.z - k * eh.z));
}

/* Plastic return mapping and state update after F was advanced; returns the new F. */
FN M3 plasticity(TP const MatParams *mp, M3 F, TP float *s, float T, float dt) {
    if (mp->model == M_FLUID) return mid();
    float phi = solid_fraction(mp, T);
    M3 U, V;
    V3 S;
    svd3(F, &U, &S, &V);
    bool damage = (mp->flags & F_DAMAGE) != 0;
    if (damage && s[1] < 1.0f) {
        float over = S.x - 1.0f - mp->damage_strain;
        if (over > 0.0f) s[1] = FMIN(1.0f, s[1] + mp->damage_rate * over / FMAX(mp->damage_strain, 1e-4f));
    }
    if (mp->model == M_SAND || (damage && s[1] >= 1.0f)) {
        S = sand_project(S, &s[0], mp->mu, mp->lam, mp->alpha, mp->cohesion);
        F = udvt(U, S, V);
    } else if (mp->model == M_SNOW) {
        V3 c = v3(clampf(S.x, 1.0f - mp->theta_c, 1.0f + mp->theta_s), clampf(S.y, 1.0f - mp->theta_c, 1.0f + mp->theta_s),
                  clampf(S.z, 1.0f - mp->theta_c, 1.0f + mp->theta_s));
        s[0] = clampf(s[0] * (S.x * S.y * S.z) / (c.x * c.y * c.z), 0.05f, 20.0f);
        F = udvt(U, c, V);
    } else if (mp->model == M_VISCO) {
        V3 e = v3(LOG(FMAX(FABS(S.x), 1e-6f)), LOG(FMAX(FABS(S.y), 1e-6f)), LOG(FMAX(FABS(S.z), 1e-6f)));
        float m = (e.x + e.y + e.z) / 3.0f;
        V3 eh = v3(e.x - m, e.y - m, e.z - m);
        float n = vlen(eh);
        float ey = 0.81649658f * (mp->yield_stress + mp->yield_hardening * s[3]) / (2.0f * mp->mu);
        if (n > ey) {
            float dg = (n - ey) * dt / (dt + mp->plastic_visc / (2.0f * mp->mu));
            eh = vmul(eh, (n - dg) / n);
            s[3] += dg;
        }
        F = udvt(U, v3(EXP(eh.x + m), EXP(eh.y + m), EXP(eh.z + m)), V);
    } else if (damage && s[1] > 0.0f) {
        F = udvt(U, v3(FMIN(S.x, 1.0f + 4.0f * mp->damage_strain), FMIN(S.y, 1.0f + 4.0f * mp->damage_strain),
                       FMIN(S.z, 1.0f + 4.0f * mp->damage_strain)), V);
    }
    if (phi < 1.0f) {
        float J = clampf(mdet(F), 0.2f, 5.0f);
        float c = POW(J, 1.0f / 3.0f);
        F = madd(mscale(F, phi), mscale(mid(), c * (1.0f - phi)));
        /* melting erases compaction: slush that refreezes must not come back at the hardening cap (the time
           step is sized for the uncompacted material) */
        if (mp->model == M_SAND || (damage && s[1] >= 1.0f)) s[0] *= phi;
        else if (mp->model == M_SNOW) s[0] = 1.0f + (s[0] - 1.0f) * phi;
    }
    return F;
}

/* ------------------------------------------------------------------ helpers shared by the kernels */

FN int gidx(TP const StepParams *P, int i, int j, int k) { return (k * P->ny + j) * P->nx + i; }

FN V3 xform(CST float *M, V3 p, CST float *M1, float t) {
    V3 r;
    r.x = (M[0] + (M1[0] - M[0]) * t) * p.x + (M[1] + (M1[1] - M[1]) * t) * p.y + (M[2] + (M1[2] - M[2]) * t) * p.z + (M[3] + (M1[3] - M[3]) * t);
    r.y = (M[4] + (M1[4] - M[4]) * t) * p.x + (M[5] + (M1[5] - M[5]) * t) * p.y + (M[6] + (M1[6] - M[6]) * t) * p.z + (M[7] + (M1[7] - M[7]) * t);
    r.z = (M[8] + (M1[8] - M[8]) * t) * p.x + (M[9] + (M1[9] - M[9]) * t) * p.y + (M[10] + (M1[10] - M[10]) * t) * p.z + (M[11] + (M1[11] - M[11]) * t);
    return r;
}

FN V3 xform_n(CST float *I, V3 g, CST float *I1, float t) { /* normal: (world->local)^T g */
    V3 r;
    r.x = (I[0] + (I1[0] - I[0]) * t) * g.x + (I[4] + (I1[4] - I[4]) * t) * g.y + (I[8] + (I1[8] - I[8]) * t) * g.z;
    r.y = (I[1] + (I1[1] - I[1]) * t) * g.x + (I[5] + (I1[5] - I[5]) * t) * g.y + (I[9] + (I1[9] - I[9]) * t) * g.z;
    r.z = (I[2] + (I1[2] - I[2]) * t) * g.x + (I[6] + (I1[6] - I[6]) * t) * g.y + (I[10] + (I1[10] - I[10]) * t) * g.z;
    return r;
}

/* World-space distance, outward normal and velocity of collider c at world point x (frame fraction t). */
FN float collider_query(CST ColliderDesc *c, DC float *sdf, V3 x, float t, float frame_dt, TP V3 *n, TP V3 *vel) {
    V3 pl = xform(c->I0, x, c->I1, t);
    float gx = (pl.x - c->origin[0]) / c->h, gy = (pl.y - c->origin[1]) / c->h, gz = (pl.z - c->origin[2]) / c->h;
    int nx = c->dims[0], ny = c->dims[1], nz = c->dims[2];
    if (gx < 0.0f || gy < 0.0f || gz < 0.0f || gx >= (float)(nx - 1) || gy >= (float)(ny - 1) || gz >= (float)(nz - 1))
        return 1e3f;
    int i = (int)gx, j = (int)gy, k = (int)gz;
    float fx = gx - i, fy = gy - j, fz = gz - k;
    DC float *d = sdf + c->offset;
    float c000 = d[(k * ny + j) * nx + i], c100 = d[(k * ny + j) * nx + i + 1];
    float c010 = d[(k * ny + j + 1) * nx + i], c110 = d[(k * ny + j + 1) * nx + i + 1];
    float c001 = d[((k + 1) * ny + j) * nx + i], c101 = d[((k + 1) * ny + j) * nx + i + 1];
    float c011 = d[((k + 1) * ny + j + 1) * nx + i], c111 = d[((k + 1) * ny + j + 1) * nx + i + 1];
    float x00 = c000 + (c100 - c000) * fx, x10 = c010 + (c110 - c010) * fx;
    float x01 = c001 + (c101 - c001) * fx, x11 = c011 + (c111 - c011) * fx;
    float y0 = x00 + (x10 - x00) * fy, y1 = x01 + (x11 - x01) * fy;
    float phi = y0 + (y1 - y0) * fz;
    V3 g;
    g.x = ((c100 - c000) * (1 - fy) + (c110 - c010) * fy) * (1 - fz) + ((c101 - c001) * (1 - fy) + (c111 - c011) * fy) * fz;
    g.y = ((c010 - c000) * (1 - fx) + (c110 - c100) * fx) * (1 - fz) + ((c011 - c001) * (1 - fx) + (c111 - c101) * fx) * fz;
    g.z = (y1 - y0);
    V3 nw = xform_n(c->I0, g, c->I1, t);
    float L = vlen(nw), lg = vlen(g);
    if (L < 1e-12f || lg < 1e-12f) return 1e3f;
    *n = vmul(nw, 1.0f / L);
    float scale = lg / L; /* world length of one local unit along n */
    V3 a = xform(c->M0, pl, c->M0, 0.0f), b = xform(c->M1, pl, c->M1, 0.0f);
    *vel = vmul(vsub(b, a), 1.0f / frame_dt);
    return phi * scale;
}

FN V3 friction_project(V3 v, V3 vc, V3 n, float mu, int mode) {
    V3 rel = vsub(v, vc);
    float vn = vdot(rel, n);
    if (mode == C_STICKY) return vc;
    if (vn >= 0.0f) return v; /* moving away: free to lift off */
    V3 vt = vsub(rel, vmul(n, vn));
    float lt = vlen(vt);
    if (mode != C_SLIP && lt > 1e-12f) vt = vmul(vt, FMAX(0.0f, 1.0f + mu * vn / lt));
    return vadd(vc, vt);
}

/* ------------------------------------------------------------------ kernels (one item each) */

FN u32 box_node(TP const StepParams *P, u32 t) {
    u32 bx = (u32)P->bn[0], by = (u32)P->bn[1];
    return (u32)gidx(P, P->blo[0] + (int)(t % bx), P->blo[1] + (int)((t / bx) % by), P->blo[2] + (int)(t / (bx * by)));
}

FN void k_clear(u32 i, DV float *G, DV float *H) {
    G[i * 4] = 0.0f; G[i * 4 + 1] = 0.0f; G[i * 4 + 2] = 0.0f; G[i * 4 + 3] = 0.0f;
    H[i] = 0.0f;
}

#define BLOCK 4
#define TILE (BLOCK + 2)

FN void base_cell(TP const StepParams *P, V3 x, TP int *b, TP float *f) {
    float gx = (x.x - P->origin[0]) * P->inv_dx, gy = (x.y - P->origin[1]) * P->inv_dx, gz = (x.z - P->origin[2]) * P->inv_dx;
    int bx = (int)FLOOR(gx - 0.5f), by = (int)FLOOR(gy - 0.5f), bz = (int)FLOOR(gz - 0.5f);
    b[0] = bx < 0 ? 0 : (bx > P->nx - 3 ? P->nx - 3 : bx);
    b[1] = by < 0 ? 0 : (by > P->ny - 3 ? P->ny - 3 : by);
    b[2] = bz < 0 ? 0 : (bz > P->nz - 3 ? P->nz - 3 : bz);
    f[0] = gx - b[0]; f[1] = gy - b[1]; f[2] = gz - b[2];
}

FN void bspline(float fx, TP float *w) {
    w[0] = 0.5f * (1.5f - fx) * (1.5f - fx);
    w[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f);
    w[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);
}

FN int nblocks_axis(int n) { return (n + BLOCK - 1) / BLOCK; }

FN int block_of(TP const StepParams *P, DC float *X, u32 p) {
    int b[3];
    float f[3];
    base_cell(P, v3(X[p * 4], X[p * 4 + 1], X[p * 4 + 2]), b, f);
    return ((b[2] / BLOCK) * nblocks_axis(P->ny) + b[1] / BLOCK) * nblocks_axis(P->nx) + b[0] / BLOCK;
}

/* One particle's contribution to the grid: momentum mv + Q dpos, mass and heat, on 3x3x3 nodes from b. */
typedef struct {
    int b[3];
    float f[3], wx[3], wy[3], wz[3];
    V3 mv;
    M3 Q;
    float mass, mT;
} Splat;

FN bool p2g_prep(u32 p, TP const StepParams *P, DC float *X, DC float *Vb, DC float *Cb, DC float *Fb, DC float *Sb,
                 DC int *Mid, CST MatParams *mats, TP Splat *o) {
    int id = Mid[p];
    if (id < 0) return false;
    bool held = id >= HELD;
    if (held) id -= HELD;
    MatParams mp = mats[id];
    V3 x = v3(X[p * 4], X[p * 4 + 1], X[p * 4 + 2]);
    float vol = X[p * 4 + 3];
    o->mass = vol * mp.density;
    float T = Vb[p * 4 + 3];
    float s[4];
    s[0] = Sb[p * 4]; s[1] = Sb[p * 4 + 1]; s[2] = Sb[p * 4 + 2]; s[3] = Sb[p * 4 + 3];
    M3 C = load9(Cb, p), F = load9(Fb, p);
    if (held) {
        o->Q = mzero();
    } else {
        M3 tau = kirchhoff(&mp, F, C, s, T);
        o->Q = madd(mscale(tau, -P->dt * vol * 4.0f * P->inv_dx * P->inv_dx), mscale(C, o->mass));
    }
    o->mv = vmul(v3(Vb[p * 4], Vb[p * 4 + 1], Vb[p * 4 + 2]), o->mass);
    o->mT = o->mass * T;
    base_cell(P, x, o->b, o->f);
    bspline(o->f[0], o->wx);
    bspline(o->f[1], o->wy);
    bspline(o->f[2], o->wz);
    return true;
}

FN void k_p2g(u32 p, TP const StepParams *P, DC float *X, DC float *Vb, DC float *Cb, DC float *Fb, DC float *Sb,
              DC int *Mid, CST MatParams *mats, GRID_T *G, GRID_T *H) {
    Splat o;
    if (!p2g_prep(p, P, X, Vb, Cb, Fb, Sb, Mid, mats, &o)) return;
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < 3; i++) {
                float w = o.wx[i] * o.wy[j] * o.wz[k];
                V3 dp = v3((i - o.f[0]) * P->dx, (j - o.f[1]) * P->dx, (k - o.f[2]) * P->dx);
                V3 m = vadd(o.mv, mvec(o.Q, dp));
                int g = gidx(P, o.b[0] + i, o.b[1] + j, o.b[2] + k);
                ATOMIC_ADD(G, g * 4, w * m.x);
                ATOMIC_ADD(G, g * 4 + 1, w * m.y);
                ATOMIC_ADD(G, g * 4 + 2, w * m.z);
                ATOMIC_ADD(G, g * 4 + 3, w * o.mass);
                ATOMIC_ADD(H, g, w * o.mT);
            }
}

#ifdef __METAL_VERSION__
FN float fixed_to_float(float raw, float q) { return (float)as_type<int>(raw) / q; }
#else
FN float fixed_to_float(float raw, float q) { int i; memcpy(&i, &raw, 4); return (float)i / q; }
#endif

FN void k_grid(u32 g, TP const StepParams *P, DV float *G, DV float *H, CST ColliderDesc *cols, DC float *sdf) {
    float m = G[g * 4 + 3], px = G[g * 4], py = G[g * 4 + 1], pz = G[g * 4 + 2], h = H[g];
    if (P->fixed) {
        m = fixed_to_float(m, P->qm);
        px = fixed_to_float(px, P->qp);
        py = fixed_to_float(py, P->qp);
        pz = fixed_to_float(pz, P->qp);
        h = fixed_to_float(h, P->qh);
    }
    if (m <= 0.0f) {
        G[g * 4] = G[g * 4 + 1] = G[g * 4 + 2] = G[g * 4 + 3] = 0.0f;
        H[g] = 0.0f;
        return;
    }
    G[g * 4 + 3] = m;
    V3 v = vmul(v3(px, py, pz), 1.0f / m);
    float T = h / m;
    int i = (int)(g % (u32)P->nx), j = (int)((g / (u32)P->nx) % (u32)P->ny), k = (int)(g / (u32)(P->nx * P->ny));
    V3 x = v3(P->origin[0] + i * P->dx, P->origin[1] + j * P->dx, P->origin[2] + k * P->dx);
    v = vadd(v, vmul(v3(P->gravity[0], P->gravity[1], P->gravity[2]), P->dt));
    if (P->drag > 0.0f) {
        float surf = clampf(1.0f - m / P->m_ref, 0.0f, 1.0f);
        V3 rel = vsub(v3(P->wind[0], P->wind[1], P->wind[2]), v);
        v = vadd(v, vmul(rel, FMIN(1.0f, P->drag * surf * P->dt)));
    }
    v = vmul(v, FMAX(0.0f, 1.0f - P->damping * P->dt));
    /* air and heaters pull the node temperature part-way to theirs, independent of dt: particles then relax
       toward the node at their conductivity (per second), so exchange rates are per second too */
    if (P->cooling > 0.0f) {
        float surf = clampf(1.0f - m / P->m_ref, 0.0f, 1.0f);
        T += (P->ambient_temp - T) * surf * FMIN(1.0f, 0.25f * P->cooling);
    }
    for (int c = 0; c < P->n_colliders; c++) {
        V3 n, vc;
        float phi = collider_query(&cols[c], sdf, x, P->frac, P->frame_dt, &n, &vc);
        if (cols[c].heats && phi < cols[c].thickness + 1.5f * P->dx)
            T += (cols[c].temperature - T) * FMIN(1.0f, 0.25f * cols[c].heat_rate);
        if (phi < cols[c].thickness) v = friction_project(v, vc, n, cols[c].friction, cols[c].mode);
    }
    if (P->use_ground && x.z <= P->ground_z) v = friction_project(v, v3(0, 0, 0), v3(0, 0, 1), P->ground_friction, C_SLIDE);
    if (i < 3 && v.x < 0.0f) v.x = 0.0f;
    if (i > P->nx - 4 && v.x > 0.0f) v.x = 0.0f;
    if (j < 3 && v.y < 0.0f) v.y = 0.0f;
    if (j > P->ny - 4 && v.y > 0.0f) v.y = 0.0f;
    if (k < 3 && v.z < 0.0f) v.z = 0.0f;
    if (k > P->nz - 4 && v.z > 0.0f) v.z = 0.0f;
    float sp = vlen(v);
    if (sp > P->vmax) v = vmul(v, P->vmax / sp);
    G[g * 4] = v.x; G[g * 4 + 1] = v.y; G[g * 4 + 2] = v.z;
    H[g] = T;
}

FN void gather(TP const StepParams *P, DC float *G, DC float *H, V3 x, TP V3 *v, TP M3 *C, TP float *T, bool affine) {
    float gx = (x.x - P->origin[0]) * P->inv_dx, gy = (x.y - P->origin[1]) * P->inv_dx, gz = (x.z - P->origin[2]) * P->inv_dx;
    int bx = (int)FLOOR(gx - 0.5f), by = (int)FLOOR(gy - 0.5f), bz = (int)FLOOR(gz - 0.5f);
    bx = bx < 0 ? 0 : (bx > P->nx - 3 ? P->nx - 3 : bx);
    by = by < 0 ? 0 : (by > P->ny - 3 ? P->ny - 3 : by);
    bz = bz < 0 ? 0 : (bz > P->nz - 3 ? P->nz - 3 : bz);
    float fx = gx - bx, fy = gy - by, fz = gz - bz;
    float wx[3], wy[3], wz[3];
    wx[0] = 0.5f * (1.5f - fx) * (1.5f - fx); wx[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f); wx[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);
    wy[0] = 0.5f * (1.5f - fy) * (1.5f - fy); wy[1] = 0.75f - (fy - 1.0f) * (fy - 1.0f); wy[2] = 0.5f * (fy - 0.5f) * (fy - 0.5f);
    wz[0] = 0.5f * (1.5f - fz) * (1.5f - fz); wz[1] = 0.75f - (fz - 1.0f) * (fz - 1.0f); wz[2] = 0.5f * (fz - 0.5f) * (fz - 0.5f);
    V3 vv = v3(0, 0, 0);
    M3 B = mzero();
    float t = 0.0f;
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < 3; i++) {
                float w = wx[i] * wy[j] * wz[k];
                int g = gidx(P, bx + i, by + j, bz + k);
                V3 gv = v3(G[g * 4], G[g * 4 + 1], G[g * 4 + 2]);
                vv = vadd(vv, vmul(gv, w));
                if (affine) {
                    V3 dp = v3((i - fx) * P->dx, (j - fy) * P->dx, (k - fz) * P->dx);
                    B.m[0] += w * gv.x * dp.x; B.m[1] += w * gv.x * dp.y; B.m[2] += w * gv.x * dp.z;
                    B.m[3] += w * gv.y * dp.x; B.m[4] += w * gv.y * dp.y; B.m[5] += w * gv.y * dp.z;
                    B.m[6] += w * gv.z * dp.x; B.m[7] += w * gv.z * dp.y; B.m[8] += w * gv.z * dp.z;
                    t += w * H[g];
                }
            }
    *v = vv;
    *C = mscale(B, 4.0f * P->inv_dx * P->inv_dx);
    *T = t;
}

FN V3 clamp_domain(TP const StepParams *P, V3 x) {
    float lo = 2.0f * P->dx;
    x.x = clampf(x.x, P->origin[0] + lo, P->origin[0] + (P->nx - 2) * P->dx - 1e-4f * P->dx);
    x.y = clampf(x.y, P->origin[1] + lo, P->origin[1] + (P->ny - 2) * P->dx - 1e-4f * P->dx);
    x.z = clampf(x.z, P->origin[2] + lo, P->origin[2] + (P->nz - 2) * P->dx - 1e-4f * P->dx);
    if (P->use_ground) x.z = FMAX(x.z, P->ground_z);
    return x;
}

FN bool k_g2p(u32 p, TP const StepParams *P, DV float *X, DV float *Vb, DV float *Cb, DV float *Fb, DV float *Sb,
              DC int *Mid, CST MatParams *mats, DC float *G, DC float *H, CST ColliderDesc *cols, DC float *sdf,
              TP float *speed, TP V3 *xo) {
    int id = Mid[p];
    if (id < 0) return false;
    if (id >= HELD) {
        /* held by an Aether Field: moves at its prescribed velocity, untouched by the grid */
        V3 xh = v3(X[p * 4], X[p * 4 + 1], X[p * 4 + 2]);
        V3 vh = v3(Vb[p * 4], Vb[p * 4 + 1], Vb[p * 4 + 2]);
        xh = clamp_domain(P, vadd(xh, vmul(vh, P->dt)));
        X[p * 4] = xh.x; X[p * 4 + 1] = xh.y; X[p * 4 + 2] = xh.z;
        store9(Cb, p, mzero());
        *speed = vlen(vh);
        *xo = xh;
        return true;
    }
    MatParams mp = mats[id];
    V3 x = v3(X[p * 4], X[p * 4 + 1], X[p * 4 + 2]);
    V3 v;
    M3 C;
    float Tg;
    gather(P, G, H, x, &v, &C, &Tg, true);
    float T = Vb[p * 4 + 3];
    T += (Tg - T) * FMIN(1.0f, mp.conductivity * P->dt);
    x = vadd(x, vmul(v, P->dt));
    for (int c = 0; c < P->n_colliders; c++) {
        V3 n, vc;
        float phi = collider_query(&cols[c], sdf, x, P->frac, P->frame_dt, &n, &vc);
        if (phi < 0.0f) {
            x = vsub(x, vmul(n, phi));
            float vn = vdot(vsub(v, vc), n);
            if (vn < 0.0f) v = vsub(v, vmul(n, vn));
        }
    }
    x = clamp_domain(P, x);
    float s[4];
    s[0] = Sb[p * 4]; s[1] = Sb[p * 4 + 1]; s[2] = Sb[p * 4 + 2]; s[3] = Sb[p * 4 + 3];
    M3 F = load9(Fb, p);
    M3 dF = madd(mid(), mscale(C, P->dt));
    if (mp.model == M_FLUID) {
        s[2] = clampf(s[2] * mdet(dF), 0.1f, 4.0f);
    } else {
        F = plasticity(&mp, mmul(dF, F), s, T, P->dt);
    }
    X[p * 4] = x.x; X[p * 4 + 1] = x.y; X[p * 4 + 2] = x.z;
    Vb[p * 4] = v.x; Vb[p * 4 + 1] = v.y; Vb[p * 4 + 2] = v.z; Vb[p * 4 + 3] = T;
    Sb[p * 4] = s[0]; Sb[p * 4 + 1] = s[1]; Sb[p * 4 + 2] = s[2]; Sb[p * 4 + 3] = s[3];
    store9(Cb, p, C);
    store9(Fb, p, F);
    *speed = vlen(v);
    *xo = x;
    return true;
}

FN bool k_markers(u32 q, TP const StepParams *P, DV float *MX, DC float *G, CST ColliderDesc *cols, DC float *sdf,
                  TP V3 *xo) {
    if (MX[q * 4 + 3] < 0.0f) return false;
    V3 x = v3(MX[q * 4], MX[q * 4 + 1], MX[q * 4 + 2]);
    /* average over occupied nodes only: empty nodes would drag surface markers behind the material */
    float gx = (x.x - P->origin[0]) * P->inv_dx, gy = (x.y - P->origin[1]) * P->inv_dx, gz = (x.z - P->origin[2]) * P->inv_dx;
    int bx = (int)FLOOR(gx - 0.5f), by = (int)FLOOR(gy - 0.5f), bz = (int)FLOOR(gz - 0.5f);
    bx = bx < 0 ? 0 : (bx > P->nx - 3 ? P->nx - 3 : bx);
    by = by < 0 ? 0 : (by > P->ny - 3 ? P->ny - 3 : by);
    bz = bz < 0 ? 0 : (bz > P->nz - 3 ? P->nz - 3 : bz);
    float fx = gx - bx, fy = gy - by, fz = gz - bz;
    float wx[3], wy[3], wz[3];
    wx[0] = 0.5f * (1.5f - fx) * (1.5f - fx); wx[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f); wx[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);
    wy[0] = 0.5f * (1.5f - fy) * (1.5f - fy); wy[1] = 0.75f - (fy - 1.0f) * (fy - 1.0f); wy[2] = 0.5f * (fy - 0.5f) * (fy - 0.5f);
    wz[0] = 0.5f * (1.5f - fz) * (1.5f - fz); wz[1] = 0.75f - (fz - 1.0f) * (fz - 1.0f); wz[2] = 0.5f * (fz - 0.5f) * (fz - 0.5f);
    V3 v = v3(0, 0, 0);
    float ws = 0.0f;
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < 3; i++) {
                int g = gidx(P, bx + i, by + j, bz + k);
                if (G[g * 4 + 3] <= 0.0f) continue;
                float w = wx[i] * wy[j] * wz[k];
                v = vadd(v, vmul(v3(G[g * 4], G[g * 4 + 1], G[g * 4 + 2]), w));
                ws += w;
            }
    if (ws <= 1e-6f) {
        /* stranded marker: follow whatever material is within two cells so it can rejoin the surface */
        int cx = (int)FLOOR(gx), cy = (int)FLOOR(gy), cz = (int)FLOOR(gz);
        for (int k = -2; k <= 2; k++)
            for (int j = -2; j <= 2; j++)
                for (int i = -2; i <= 2; i++) {
                    int a = cx + i, b = cy + j, c = cz + k;
                    if (a < 0 || b < 0 || c < 0 || a >= P->nx || b >= P->ny || c >= P->nz) continue;
                    int g = gidx(P, a, b, c);
                    if (G[g * 4 + 3] <= 0.0f) continue;
                    V3 d = v3(P->origin[0] + a * P->dx - x.x, P->origin[1] + b * P->dx - x.y,
                              P->origin[2] + c * P->dx - x.z);
                    v = vadd(v, vmul(d, 1.0f / FMAX(P->frame_dt, P->dt)));
                    ws += 1.0f;
                }
    }
    if (ws > 1e-6f) v = vmul(v, 1.0f / ws);
    /* 2 = still stranded: the host pulls it back onto its mesh neighbours */
    MX[q * 4 + 3] = ws > 1e-6f ? 1.0f : 2.0f;
    x = vadd(x, vmul(v, P->dt));
    for (int c = 0; c < P->n_colliders; c++) {
        V3 n, vc;
        float phi = collider_query(&cols[c], sdf, x, P->frac, P->frame_dt, &n, &vc);
        if (phi < 0.0f) x = vsub(x, vmul(n, phi));
    }
    x = clamp_domain(P, x);
    MX[q * 4] = x.x; MX[q * 4 + 1] = x.y; MX[q * 4 + 2] = x.z;
    *xo = x;
    return true;
}

/* stats: [0] max particle speed (float bits), [1..3] min and [4..6] max occupied cell of particles and markers */
FN u32 cell_of(TP const StepParams *P, float x, int a) {
    float c = (x - P->origin[a]) * P->inv_dx;
    return c <= 0.0f ? 0u : (u32)c;
}

#endif
