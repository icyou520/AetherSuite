/* Aether Fluids: FLIP/PIC liquid on a MAC grid (Bridson), MIC(0)-PCG pressure,
 * moving SDF colliders, particle level-set surfacing (Zhu-Bridson) and
 * Multi-layer whitewater (trapped air, wave crests, kinetic energy).
 *
 * Layouts (flat, C order, i fastest):
 *   cells  c = i + nx*(j + ny*k)            nx*ny*nz
 *   u      i + (nx+1)*(j + ny*k)            (nx+1)*ny*nz   at (i, j+.5, k+.5)
 *   v      i + nx*(j + (ny+1)*k)            nx*(ny+1)*nz   at (i+.5, j, k+.5)
 *   w      i + nx*(j + ny*k)                nx*ny*(nz+1)   at (i+.5, j+.5, k)
 * Level-set output is VDB order (k fastest): k + sz*(j + sy*i).
 * Pressure is solved for p~ = p*dt/(rho*dx) so the update is u -= dp~.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ parallel for
 * par_for(n, grain, fn, ctx) calls fn(ctx, lo, hi, chunk) over disjoint ranges covering [0, n).
 * Chunks are fixed for a given n, so per-chunk partial sums give deterministic reductions. */
#define PAR_MAXCHUNK 64
typedef void (*par_fn)(void *ctx, long lo, long hi, int chunk);
typedef struct { par_fn fn; void *ctx; long n, step; } ParJob;
static void par_run(ParJob *j, long t) {
    long lo = t * j->step, hi = lo + j->step;
    if (hi > j->n) hi = j->n;
    if (lo < hi) j->fn(j->ctx, lo, hi, (int)t);
}
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <unistd.h>
static void par_tramp(void *c, size_t t) { par_run((ParJob *)c, (long)t); }
#elif !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
typedef struct { ParJob *j; long t0, t1; } ParSlice;
static void *par_thread(void *a) {
    ParSlice *s = (ParSlice *)a;
    for (long t = s->t0; t < s->t1; t++) par_run(s->j, t);
    return NULL;
}
#endif
static int par_threads(void) {
    static int nt = 0;
    if (!nt) {
#if defined(_WIN32)
        nt = 1;
#else
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        nt = c < 1 ? 1 : (c > 32 ? 32 : (int)c);
#endif
    }
    return nt;
}
/* Returns the number of chunks used (partial-sum arrays need PAR_MAXCHUNK entries). */
static int par_for(long n, long grain, par_fn fn, void *ctx) {
    int T = par_threads();
    long chunks = grain > 0 ? (n + grain - 1) / grain : 1;
    if (chunks > 4 * T) chunks = 4 * T;
    if (chunks > PAR_MAXCHUNK) chunks = PAR_MAXCHUNK;
    if (chunks < 1) chunks = 1;
    ParJob j = {fn, ctx, n, (n + chunks - 1) / chunks};
    chunks = j.step > 0 ? (n + j.step - 1) / j.step : 1;
    if (chunks <= 1 || T == 1) {
        for (long t = 0; t < chunks; t++) par_run(&j, t);
        return (int)chunks;
    }
#if defined(__APPLE__)
    dispatch_apply_f((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, par_tramp);
#elif !defined(_WIN32)
    int nth = T < chunks ? T : (int)chunks;
    pthread_t th[32];
    ParSlice sl[32];
    for (int t = 0; t < nth; t++) {
        sl[t].j = &j; sl[t].t0 = chunks * t / nth; sl[t].t1 = chunks * (t + 1) / nth;
        if (t) pthread_create(&th[t], NULL, par_thread, &sl[t]);
    }
    par_thread(&sl[0]);
    for (int t = 1; t < nth; t++) pthread_join(th[t], NULL);
#else
    for (long t = 0; t < chunks; t++) par_run(&j, t);
#endif
    return (int)chunks;
}
static double par_sum(const double *part, int chunks) {
    double s = 0;
    for (int t = 0; t < chunks; t++) s += part[t];
    return s;
}

#define AIR 0
#define FLUID 1
#define SOLID 2

typedef struct {
    int nx, ny, nz, open;
    double dx, ox, oy, oz;
    float *u, *v, *w;
    float *uo, *vo, *wo;
    float *mu, *mv, *mw;
    uint8_t *fu, *fv, *fw;
    float *solid;
    float *sv;
    uint8_t *flag;
    float *occ;
    double *p, *r, *z, *s, *q, *pre, *diag;
} Grid;

/* ------------------------------------------------------------------ helpers */

static inline double clampd(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }

static inline uint32_t rnd(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}
static inline double rnd01(uint32_t *s) { return (rnd(s) & 0xffffff) / 16777216.0; }

static inline float samp(const float *a, int sx, int sy, int sz, double fx, double fy, double fz) {
    fx = clampd(fx, 0.0, sx - 1.0); fy = clampd(fy, 0.0, sy - 1.0); fz = clampd(fz, 0.0, sz - 1.0);
    int i = (int)fx, j = (int)fy, k = (int)fz;
    if (i > sx - 2) i = sx - 2; if (i < 0) i = 0;
    if (j > sy - 2) j = sy - 2; if (j < 0) j = 0;
    if (k > sz - 2) k = sz - 2; if (k < 0) k = 0;
    double tx = fx - i, ty = fy - j, tz = fz - k;
    if (sx == 1) tx = 0; if (sy == 1) ty = 0; if (sz == 1) tz = 0;
    int i1 = sx > 1 ? i + 1 : i, j1 = sy > 1 ? j + 1 : j, k1 = sz > 1 ? k + 1 : k;
#define A(I, J, K) a[(I) + sx * ((J) + sy * (K))]
    double c00 = A(i, j, k) * (1 - tx) + A(i1, j, k) * tx;
    double c10 = A(i, j1, k) * (1 - tx) + A(i1, j1, k) * tx;
    double c01 = A(i, j, k1) * (1 - tx) + A(i1, j, k1) * tx;
    double c11 = A(i, j1, k1) * (1 - tx) + A(i1, j1, k1) * tx;
#undef A
    return (float)((c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz);
}

static inline void velocity(const Grid *g, const float *u, const float *v, const float *w,
                            double x, double y, double z, double *out) {
    double fx = (x - g->ox) / g->dx, fy = (y - g->oy) / g->dx, fz = (z - g->oz) / g->dx;
    out[0] = samp(u, g->nx + 1, g->ny, g->nz, fx, fy - 0.5, fz - 0.5);
    out[1] = samp(v, g->nx, g->ny + 1, g->nz, fx - 0.5, fy, fz - 0.5);
    out[2] = samp(w, g->nx, g->ny, g->nz + 1, fx - 0.5, fy - 0.5, fz);
}

static inline float cell_samp(const Grid *g, const float *a, double x, double y, double z) {
    return samp(a, g->nx, g->ny, g->nz, (x - g->ox) / g->dx - 0.5, (y - g->oy) / g->dx - 0.5,
                (z - g->oz) / g->dx - 0.5);
}

static inline int ctype(const Grid *g, int i, int j, int k) {
    if (i < 0) return (g->open & 1) ? AIR : SOLID;
    if (i >= g->nx) return (g->open & 2) ? AIR : SOLID;
    if (j < 0) return (g->open & 4) ? AIR : SOLID;
    if (j >= g->ny) return (g->open & 8) ? AIR : SOLID;
    if (k < 0) return (g->open & 16) ? AIR : SOLID;
    if (k >= g->nz) return (g->open & 32) ? AIR : SOLID;
    return g->flag[i + g->nx * (j + g->ny * k)];
}

static inline float solid_vel(const Grid *g, int i, int j, int k, int axis) {
    if (i < 0 || j < 0 || k < 0 || i >= g->nx || j >= g->ny || k >= g->nz) return 0.0f;
    return g->sv[3 * (i + g->nx * (j + g->ny * k)) + axis];
}

/* The three face grids are processed as one list of z-slices: nz slices of u, nz of v, nz+1 of w. */
static inline void axis_slice(const Grid *g, long t, int *axis, int *k) {
    if (t < g->nz) { *axis = 0; *k = (int)t; }
    else if (t < 2L * g->nz) { *axis = 1; *k = (int)(t - g->nz); }
    else { *axis = 2; *k = (int)(t - 2L * g->nz); }
}
static inline long n_slices(const Grid *g) { return 3L * g->nz + 1; }

/* Faces touching a solid cell (or a closed wall) carry the solid's normal velocity. */
static void set_bc_slice(Grid *g, int axis, int k) {
    int nx = g->nx, ny = g->ny;
    int ex = axis == 0, ey = axis == 1, ez = axis == 2;
    int ax = nx + ex, ay = ny + ey;
    float *u = axis == 0 ? g->u : (axis == 1 ? g->v : g->w);
    for (int j = 0; j < ay; j++)
        for (int i = 0; i < ax; i++) {
            int a = ctype(g, i - ex, j - ey, k - ez), b = ctype(g, i, j, k);
            if (a == SOLID || b == SOLID) {
                float s = (a == SOLID ? solid_vel(g, i - ex, j - ey, k - ez, axis) : 0) +
                          (b == SOLID ? solid_vel(g, i, j, k, axis) : 0);
                u[i + ax * (j + ay * k)] = s / ((a == SOLID) + (b == SOLID));
            }
        }
}
static void bc_job(void *c, long lo, long hi, int t) {
    for (long s = lo; s < hi; s++) { int a, k; axis_slice((Grid *)c, s, &a, &k); set_bc_slice((Grid *)c, a, k); }
}
static void set_bc(Grid *g) { par_for(n_slices(g), 4, bc_job, g); }

/* ------------------------------------------------------------------ colliders & emitters */

/* Rasterise one SDF collider (local-space grid) into the cell solid field.
 * Minv: world->local now; Mprev: local->world one step ago (gives the solid velocity). */
typedef struct {
    Grid *g; const float *sdf; int sx, sy, sz; double sdx, sox, soy, soz; const double *Minv, *Mprev; double scale, dt;
} RasterJob;
static void raster_job(void *c, long k0, long k1, int t);
void raster_collider(Grid *g, const float *sdf, int sx, int sy, int sz, double sdx, double sox, double soy,
                     double soz, const double *Minv, const double *Mprev, double scale, double dt) {
    RasterJob J = {g, sdf, sx, sy, sz, sdx, sox, soy, soz, Minv, Mprev, scale, dt};
    par_for(g->nz, 4, raster_job, &J);
}
static void raster_job(void *c, long k0, long k1, int t) {
    RasterJob *J = (RasterJob *)c;
    Grid *g = J->g;
    const float *sdf = J->sdf;
    int sx = J->sx, sy = J->sy, sz = J->sz;
    double sdx = J->sdx, sox = J->sox, soy = J->soy, soz = J->soz, scale = J->scale, dt = J->dt;
    const double *Minv = J->Minv, *Mprev = J->Mprev;
    int nx = g->nx, ny = g->ny;
    for (int k = (int)k0; k < k1; k++)
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                double x = g->ox + (i + 0.5) * g->dx, y = g->oy + (j + 0.5) * g->dx, z = g->oz + (k + 0.5) * g->dx;
                double lx = Minv[0] * x + Minv[1] * y + Minv[2] * z + Minv[3];
                double ly = Minv[4] * x + Minv[5] * y + Minv[6] * z + Minv[7];
                double lz = Minv[8] * x + Minv[9] * y + Minv[10] * z + Minv[11];
                double fx = (lx - sox) / sdx, fy = (ly - soy) / sdx, fz = (lz - soz) / sdx;
                if (fx < -1 || fy < -1 || fz < -1 || fx > sx || fy > sy || fz > sz) continue;
                double phi = samp(sdf, sx, sy, sz, fx, fy, fz) * scale;
                int c = i + nx * (j + ny * k);
                if (phi < g->solid[c]) {
                    g->solid[c] = (float)phi;
                    if (phi < g->dx) {
                        double px = Mprev[0] * lx + Mprev[1] * ly + Mprev[2] * lz + Mprev[3];
                        double py = Mprev[4] * lx + Mprev[5] * ly + Mprev[6] * lz + Mprev[7];
                        double pz = Mprev[8] * lx + Mprev[9] * ly + Mprev[10] * lz + Mprev[11];
                        g->sv[3 * c] = (float)((x - px) / dt);
                        g->sv[3 * c + 1] = (float)((y - py) / dt);
                        g->sv[3 * c + 2] = (float)((z - pz) / dt);
                    }
                }
            }
}

/* Fill cells inside an SDF (local grid, Minv world->local) that hold < half their particles,
 * 8 jittered particles per cell. Cell range [i0,i1) etc. Returns the new particle count. */
int emit(Grid *g, int n, int cap, float *x, float *vel, const float *sdf, int sx, int sy, int sz, double sdx,
         double sox, double soy, double soz, const double *Minv, double vx, double vy, double vz,
         int i0, int i1, int j0, int j1, int k0, int k1, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 12345u;
    int nx = g->nx, ny = g->ny;
    double h = g->dx * 0.5;
    double bx0 = g->ox + i0 * g->dx, bx1 = g->ox + i1 * g->dx, by0 = g->oy + j0 * g->dx, by1 = g->oy + j1 * g->dx,
           bz0 = g->oz + k0 * g->dx, bz1 = g->oz + k1 * g->dx;
    for (int p = 0; p < n; p++) { /* inflow: liquid inside the source moves at the source velocity */
        double px = x[3 * p], py = x[3 * p + 1], pz = x[3 * p + 2];
        if (px < bx0 || px > bx1 || py < by0 || py > by1 || pz < bz0 || pz > bz1) continue;
        double lx = Minv[0] * px + Minv[1] * py + Minv[2] * pz + Minv[3];
        double ly = Minv[4] * px + Minv[5] * py + Minv[6] * pz + Minv[7];
        double lz = Minv[8] * px + Minv[9] * py + Minv[10] * pz + Minv[11];
        if (samp(sdf, sx, sy, sz, (lx - sox) / sdx, (ly - soy) / sdx, (lz - soz) / sdx) >= 0.0f) continue;
        vel[3 * p] = (float)vx; vel[3 * p + 1] = (float)vy; vel[3 * p + 2] = (float)vz;
    }
    for (int k = k0; k < k1; k++)
        for (int j = j0; j < j1; j++)
            for (int i = i0; i < i1; i++) {
                int c = i + nx * (j + ny * k);
                if (g->flag[c] == SOLID || g->occ[c] >= 0.5f) continue;
                int need = 8 - (int)(g->occ[c] * 8.0f + 0.5f), made = 0;
                for (int q = 0; q < 8 && made < need; q++) {
                    if (n >= cap) return n;
                    double px = g->ox + i * g->dx + ((q & 1) + rnd01(&s)) * h;
                    double py = g->oy + j * g->dx + (((q >> 1) & 1) + rnd01(&s)) * h;
                    double pz = g->oz + k * g->dx + (((q >> 2) & 1) + rnd01(&s)) * h;
                    double lx = Minv[0] * px + Minv[1] * py + Minv[2] * pz + Minv[3];
                    double ly = Minv[4] * px + Minv[5] * py + Minv[6] * pz + Minv[7];
                    double lz = Minv[8] * px + Minv[9] * py + Minv[10] * pz + Minv[11];
                    if (samp(sdf, sx, sy, sz, (lx - sox) / sdx, (ly - soy) / sdx, (lz - soz) / sdx) >= 0.0f) continue;
                    x[3 * n] = (float)px; x[3 * n + 1] = (float)py; x[3 * n + 2] = (float)pz;
                    vel[3 * n] = (float)vx; vel[3 * n + 1] = (float)vy; vel[3 * n + 2] = (float)vz;
                    n++; made++;
                }
                if (made) g->occ[c] = 1.0f;
            }
    return n;
}

/* ------------------------------------------------------------------ transfer */

static void mark_job(void *ctx, long lo, long hi, int t) {
    Grid *g = (Grid *)ctx;
    for (long c = lo; c < hi; c++) {
        g->flag[c] = g->solid[c] < 0.0f ? SOLID : AIR;
        g->occ[c] = 0.0f;
    }
}

void mark(Grid *g, int n, const float *x) {
    int nx = g->nx, ny = g->ny, nz = g->nz, nc = nx * ny * nz;
    par_for(nc, 65536, mark_job, g);
    for (int p = 0; p < n; p++) {
        int i = (int)floor((x[3 * p] - g->ox) / g->dx), j = (int)floor((x[3 * p + 1] - g->oy) / g->dx),
            k = (int)floor((x[3 * p + 2] - g->oz) / g->dx);
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
        int c = i + nx * (j + ny * k);
        if (g->flag[c] != SOLID) g->flag[c] = FLUID;
        g->occ[c] += 0.125f;
    }
}

static inline void splat(float *a, float *wt, int sx, int sy, int sz, double fx, double fy, double fz, float val) {
    fx = clampd(fx, 0.0, sx - 1.001); fy = clampd(fy, 0.0, sy - 1.001); fz = clampd(fz, 0.0, sz - 1.001);
    int i = (int)fx, j = (int)fy, k = (int)fz;
    double tx = fx - i, ty = fy - j, tz = fz - k;
    for (int dk = 0; dk < 2; dk++)
        for (int dj = 0; dj < 2; dj++)
            for (int di = 0; di < 2; di++) {
                int ii = i + di, jj = j + dj, kk = k + dk;
                if (ii >= sx || jj >= sy || kk >= sz) continue;
                double wgt = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
                int idx = ii + sx * (jj + sy * kk);
                a[idx] += (float)(wgt * val);
                wt[idx] += (float)wgt;
            }
}

typedef struct { Grid *g; uint8_t *nv[3]; int changed[PAR_MAXCHUNK]; } ExJob;

static void extrap_job(void *c, long lo, long hi, int t) {
    ExJob *J = (ExJob *)c;
    Grid *g = J->g;
    int ch = 0;
    for (long s = lo; s < hi; s++) {
        int axis, k;
        axis_slice(g, s, &axis, &k);
        float *a = axis == 0 ? g->u : (axis == 1 ? g->v : g->w);
        uint8_t *valid = axis == 0 ? g->fu : (axis == 1 ? g->fv : g->fw), *nv = J->nv[axis];
        int sx = g->nx + (axis == 0), sy = g->ny + (axis == 1), sz = g->nz + (axis == 2);
        for (int j = 0; j < sy; j++)
            for (int i = 0; i < sx; i++) {
                long idx = i + (long)sx * (j + (long)sy * k);
                if (valid[idx]) continue;
                double sum = 0; int cnt = 0;
                if (i > 0 && valid[idx - 1]) { sum += a[idx - 1]; cnt++; }
                if (i < sx - 1 && valid[idx + 1]) { sum += a[idx + 1]; cnt++; }
                if (j > 0 && valid[idx - sx]) { sum += a[idx - sx]; cnt++; }
                if (j < sy - 1 && valid[idx + sx]) { sum += a[idx + sx]; cnt++; }
                if (k > 0 && valid[idx - (long)sx * sy]) { sum += a[idx - (long)sx * sy]; cnt++; }
                if (k < sz - 1 && valid[idx + (long)sx * sy]) { sum += a[idx + (long)sx * sy]; cnt++; }
                if (cnt) { a[idx] = (float)(sum / cnt); nv[idx] = 1; ch = 1; }
            }
    }
    J->changed[t] = ch;
}

/* Extend valid face velocities `layers` faces into the invalid region, then reapply solid boundaries. */
void extrapolate(Grid *g, int layers) {
    ExJob J;
    memset(&J, 0, sizeof(J));
    J.g = g;
    long N[3];
    uint8_t *valid[3] = {g->fu, g->fv, g->fw};
    for (int a = 0; a < 3; a++) {
        N[a] = (long)(g->nx + (a == 0)) * (g->ny + (a == 1)) * (g->nz + (a == 2));
        J.nv[a] = (uint8_t *)malloc(N[a]);
    }
    for (int L = 0; L < layers; L++) {
        for (int a = 0; a < 3; a++) memcpy(J.nv[a], valid[a], N[a]);
        int ch = par_for(n_slices(g), 4, extrap_job, &J), any = 0;
        for (int t = 0; t < ch; t++) any |= J.changed[t];
        for (int a = 0; a < 3; a++) memcpy(valid[a], J.nv[a], N[a]);
        if (!any) break;
    }
    for (int a = 0; a < 3; a++) free(J.nv[a]);
    set_bc(g);
}

typedef struct { Grid *g; int n, layers; const float *x, *vel; double f[3]; } AxisJob;

static void axis_arrays(Grid *g, int a, float **u, float **m, uint8_t **f, float **uo, int *sx, int *sy, int *sz) {
    *u = a == 0 ? g->u : (a == 1 ? g->v : g->w);
    *m = a == 0 ? g->mu : (a == 1 ? g->mv : g->mw);
    *f = a == 0 ? g->fu : (a == 1 ? g->fv : g->fw);
    *uo = a == 0 ? g->uo : (a == 1 ? g->vo : g->wo);
    *sx = g->nx + (a == 0); *sy = g->ny + (a == 1); *sz = g->nz + (a == 2);
}

/* Particles -> faces: one task per velocity component (each owns its arrays). */
static void p2g_job(void *c, long lo, long hi, int t) {
    AxisJob *J = (AxisJob *)c;
    Grid *g = J->g;
    for (long a = lo; a < hi; a++) {
        float *u, *m, *uo; uint8_t *f; int sx, sy, sz;
        axis_arrays(g, (int)a, &u, &m, &f, &uo, &sx, &sy, &sz);
        long N = (long)sx * sy * sz;
        memset(u, 0, N * 4); memset(m, 0, N * 4);
        double hx = a == 0 ? 0 : 0.5, hy = a == 1 ? 0 : 0.5, hz = a == 2 ? 0 : 0.5;
        for (int p = 0; p < J->n; p++) {
            const float *X = J->x + 3 * p;
            splat(u, m, sx, sy, sz, (X[0] - g->ox) / g->dx - hx, (X[1] - g->oy) / g->dx - hy,
                  (X[2] - g->oz) / g->dx - hz, J->vel[3 * p + a]);
        }
    }
}

static void p2g_norm_job(void *c, long lo, long hi, int t) {
    Grid *g = ((AxisJob *)c)->g;
    for (long s = lo; s < hi; s++) {
        int a, k;
        axis_slice(g, s, &a, &k);
        float *u, *m, *uo; uint8_t *f; int sx, sy, sz;
        axis_arrays(g, a, &u, &m, &f, &uo, &sx, &sy, &sz);
        long i0 = (long)sx * sy * k, i1 = i0 + (long)sx * sy;
        for (long i = i0; i < i1; i++) { f[i] = m[i] > 1e-6f; if (f[i]) u[i] /= m[i]; }
    }
}

/* Saves the extrapolated result as the FLIP reference. */
void p2g(Grid *g, int n, const float *x, const float *vel, int layers) {
    AxisJob J = {g, n, layers, x, vel, {0, 0, 0}};
    par_for(3, 1, p2g_job, &J);
    par_for(n_slices(g), 4, p2g_norm_job, &J);
    extrapolate(g, layers);
    for (int a = 0; a < 3; a++) {
        float *u, *m, *uo; uint8_t *f; int sx, sy, sz;
        axis_arrays(g, a, &u, &m, &f, &uo, &sx, &sy, &sz);
        memcpy(uo, u, (long)sx * sy * sz * 4);
    }
}

static void forces_job(void *c, long lo, long hi, int t) {
    AxisJob *J = (AxisJob *)c;
    for (long a = lo; a < hi; a++) {
        if (J->f[a] == 0) continue;
        float *u, *m, *uo; uint8_t *f; int sx, sy, sz;
        axis_arrays(J->g, (int)a, &u, &m, &f, &uo, &sx, &sy, &sz);
        long N = (long)sx * sy * sz;
        float d = (float)J->f[a];
        for (long i = 0; i < N; i++) u[i] += d;
    }
}

void forces(Grid *g, double dt, double gx, double gy, double gz) {
    AxisJob J = {g, 0, 0, NULL, NULL, {gx * dt, gy * dt, gz * dt}};
    par_for(3, 1, forces_job, &J);
}

/* ------------------------------------------------------------------ pressure (MIC(0)-PCG) */

/* Fluid cells are gathered into a list (ascending cell order) with a 6-bit mask of fluid
 * neighbours (-x +x -y +y -z +z), so every PCG pass touches only liquid cells. The MIC(0)
 * triangular solves stay sequential in list order; everything else runs in parallel. */
typedef struct {
    Grid *g; const int *cells; long nf; const uint8_t *m8, *mb;
    int nblk; long bstart[PAR_MAXCHUNK + 1];
    double alpha, beta; double part[PAR_MAXCHUNK];
    const double *rin; double *zout, *tmp;
} PJob;

static void p_setup_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    int nx = g->nx, ny = g->ny, sxy = nx * ny;
    for (long q = lo; q < hi; q++) {
        int cc = J->cells[q], i = cc % nx, j = (cc / nx) % ny, k = cc / sxy;
        double d = 0;
        d += ctype(g, i - 1, j, k) != SOLID; d += ctype(g, i + 1, j, k) != SOLID;
        d += ctype(g, i, j - 1, k) != SOLID; d += ctype(g, i, j + 1, k) != SOLID;
        d += ctype(g, i, j, k - 1) != SOLID; d += ctype(g, i, j, k + 1) != SOLID;
        g->diag[cc] = d;
        double div = g->u[i + 1 + (nx + 1) * (j + ny * k)] - g->u[i + (nx + 1) * (j + ny * k)]
                   + g->v[i + nx * (j + 1 + (ny + 1) * k)] - g->v[i + nx * (j + (ny + 1) * k)]
                   + g->w[i + nx * (j + ny * (k + 1))] - g->w[i + nx * (j + ny * k)];
        g->r[cc] = d > 0 ? -div : 0.0;
        if (d <= 0 || !isfinite(g->p[cc])) g->p[cc] = 0;
    }
}

/* r -= A p for the warm start (p holds the previous step's pressure) */
static void p_resid_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    const double *p = g->p;
    long nx = g->nx, sxy = (long)g->nx * g->ny;
    double mx = 0;
    for (long q = lo; q < hi; q++) {
        int cc = J->cells[q];
        uint8_t m = J->m8[cc];
        double v = g->diag[cc] * p[cc];
        if (m & 1) v -= p[cc - 1];
        if (m & 2) v -= p[cc + 1];
        if (m & 4) v -= p[cc - nx];
        if (m & 8) v -= p[cc + nx];
        if (m & 16) v -= p[cc - sxy];
        if (m & 32) v -= p[cc + sxy];
        g->r[cc] -= v;
        double a = fabs(g->r[cc]);
        if (a > mx) mx = a;
    }
    J->part[t] = mx;
}

static void p_mask_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    int nx = g->nx, ny = g->ny, sxy = nx * ny;
    uint8_t *m8 = (uint8_t *)J->m8;
    for (long q = lo; q < hi; q++) {
        int cc = J->cells[q], i = cc % nx, j = (cc / nx) % ny, k = cc / sxy;
        m8[cc] = (ctype(g, i - 1, j, k) == FLUID) | (ctype(g, i + 1, j, k) == FLUID) << 1 |
                 (ctype(g, i, j - 1, k) == FLUID) << 2 | (ctype(g, i, j + 1, k) == FLUID) << 3 |
                 (ctype(g, i, j, k - 1) == FLUID) << 4 | (ctype(g, i, j, k + 1) == FLUID) << 5;
    }
}

/* Block MIC(0): the liquid is split into z-slabs whose couplings across slab boundaries are
 * dropped from the factorisation (mask mb), so each slab's triangular solves run independently. */
static void mic_factor_job(void *c, long b0, long b1, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    const uint8_t *mb = J->mb;
    long nx = g->nx, sxy = (long)g->nx * g->ny;
    const double tau = 0.97, sigma = 0.25;
    for (long blk = b0; blk < b1; blk++)
        for (long q = J->bstart[blk]; q < J->bstart[blk + 1]; q++) {
            int c = J->cells[q];
            uint8_t m = mb[c];
            double e = g->diag[c];
            g->pre[c] = 0;
            if (e <= 0) continue;
            if (m & 1) {
                double pr = g->pre[c - 1];
                e -= pr * pr * (1.0 + tau * (((mb[c - 1] >> 3) & 1) + ((mb[c - 1] >> 5) & 1)));
            }
            if (m & 4) {
                double pr = g->pre[c - nx];
                e -= pr * pr * (1.0 + tau * (((mb[c - nx] >> 1) & 1) + ((mb[c - nx] >> 5) & 1)));
            }
            if (m & 16) {
                double pr = g->pre[c - sxy];
                e -= pr * pr * (1.0 + tau * (((mb[c - sxy] >> 1) & 1) + ((mb[c - sxy] >> 3) & 1)));
            }
            if (e < sigma * g->diag[c]) e = g->diag[c];
            g->pre[c] = 1.0 / sqrt(e);
        }
}

static void precond_job(void *c, long b0, long b1, int t) {
    PJob *J = (PJob *)c;
    const Grid *g = J->g;
    const double *pre = g->pre, *r = J->rin;
    double *z = J->zout, *tmp = J->tmp;
    const uint8_t *mb = J->mb;
    long nx = g->nx, sxy = (long)g->nx * g->ny;
    for (long blk = b0; blk < b1; blk++) {
        long q0 = J->bstart[blk], q1 = J->bstart[blk + 1];
        for (long q = q0; q < q1; q++) {
            int c = J->cells[q];
            uint8_t m = mb[c];
            double v = r[c];
            if (m & 1) v += pre[c - 1] * tmp[c - 1];
            if (m & 4) v += pre[c - nx] * tmp[c - nx];
            if (m & 16) v += pre[c - sxy] * tmp[c - sxy];
            tmp[c] = v * pre[c];
        }
        for (long q = q1 - 1; q >= q0; q--) {
            int c = J->cells[q];
            uint8_t m = mb[c];
            double v = tmp[c];
            if (m & 2) v += pre[c] * z[c + 1];
            if (m & 8) v += pre[c] * z[c + nx];
            if (m & 32) v += pre[c] * z[c + sxy];
            z[c] = v * pre[c];
        }
    }
}

static void precond(PJob *J, const double *r, double *z, double *tmp) {
    J->rin = r; J->zout = z; J->tmp = tmp;
    par_for(J->nblk, 1, precond_job, J);
}

/* q = A s over the list, with partial sums of s.q */
static void p_matvec_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    const double *s = g->s;
    double *qv = g->q;
    long nx = g->nx, sxy = (long)g->nx * g->ny;
    double acc = 0;
    for (long q = lo; q < hi; q++) {
        int cc = J->cells[q];
        uint8_t m = J->m8[cc];
        double v = g->diag[cc] * s[cc];
        if (m & 1) v -= s[cc - 1];
        if (m & 2) v -= s[cc + 1];
        if (m & 4) v -= s[cc - nx];
        if (m & 8) v -= s[cc + nx];
        if (m & 16) v -= s[cc - sxy];
        if (m & 32) v -= s[cc + sxy];
        qv[cc] = v;
        acc += s[cc] * v;
    }
    J->part[t] = acc;
}

/* p += alpha s, r -= alpha q, partial max |r| */
static void p_update_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    double al = J->alpha, mx = 0;
    for (long q = lo; q < hi; q++) {
        int cc = J->cells[q];
        g->p[cc] += al * g->s[cc];
        g->r[cc] -= al * g->q[cc];
        double a = fabs(g->r[cc]);
        if (a > mx) mx = a;
    }
    J->part[t] = mx;
}

static void p_dot_zr_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    double acc = 0;
    for (long q = lo; q < hi; q++) { int cc = J->cells[q]; acc += g->z[cc] * g->r[cc]; }
    J->part[t] = acc;
}

static void p_dir_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    Grid *g = J->g;
    double be = J->beta;
    for (long q = lo; q < hi; q++) { int cc = J->cells[q]; g->s[cc] = g->z[cc] + be * g->s[cc]; }
}

static void p_amax_job(void *c, long lo, long hi, int t) {
    PJob *J = (PJob *)c;
    double mx = 0;
    for (long q = lo; q < hi; q++) { double a = fabs(J->g->r[J->cells[q]]); if (a > mx) mx = a; }
    J->part[t] = mx;
}

static double par_max(const double *part, int chunks) {
    double m = 0;
    for (int t = 0; t < chunks; t++) if (part[t] > m) m = part[t];
    return m;
}

/* pressure gradient; faces next to fluid become valid, the rest are extrapolated */
static void p_grad_job(void *c, long lo, long hi, int t) {
    Grid *g = ((PJob *)c)->g;
    int nx = g->nx, ny = g->ny;
    for (long sl = lo; sl < hi; sl++) {
        int axis, k;
        axis_slice(g, sl, &axis, &k);
        int ex = axis == 0, ey = axis == 1, ez = axis == 2;
        int ax = nx + ex, ay = ny + ey;
        float *u = axis == 0 ? g->u : (axis == 1 ? g->v : g->w);
        uint8_t *fu = axis == 0 ? g->fu : (axis == 1 ? g->fv : g->fw);
        for (int j = 0; j < ay; j++)
            for (int i = 0; i < ax; i++) {
                long idx = i + (long)ax * (j + (long)ay * k);
                int a = ctype(g, i - ex, j - ey, k - ez), b = ctype(g, i, j, k);
                fu[idx] = 0;
                if (a == SOLID || b == SOLID || (a != FLUID && b != FLUID)) continue;
                double pa = a == FLUID ? g->p[(i - ex) + nx * ((j - ey) + ny * (k - ez))] : 0;
                double pb = b == FLUID ? g->p[i + nx * (j + ny * k)] : 0;
                u[idx] -= (float)(pb - pa);
                fu[idx] = 1;
            }
    }
}

int project(Grid *g, int maxit, double tol, int layers) {
    int nx = g->nx, ny = g->ny, nz = g->nz, nc = nx * ny * nz, sxy = nx * ny;
    set_bc(g);
    long nf = 0;
    for (int c = 0; c < nc; c++) nf += g->flag[c] == FLUID;
    int *cells = (int *)malloc((nf + 1) * sizeof(int));
    uint8_t *m8 = (uint8_t *)malloc(nc), *mb = (uint8_t *)malloc(nc);
    long *kst = (long *)malloc((nz + 1) * sizeof(long));
    nf = 0;
    for (int k = 0; k < nz; k++) {
        kst[k] = nf;
        for (int c = k * sxy, ce = c + sxy; c < ce; c++) if (g->flag[c] == FLUID) cells[nf++] = c;
    }
    kst[nz] = nf;
    PJob J;
    memset(&J, 0, sizeof(J));
    J.g = g; J.cells = cells; J.nf = nf; J.m8 = m8; J.mb = mb;
    const long grain = 4096;
    par_for(nf, grain, p_setup_job, &J);
    par_for(nf, grain, p_mask_job, &J);
    /* slabs of at least 4 layers and ~nf/blocks cells each */
    int want = par_threads() > 1 ? 2 * par_threads() : 1;
    if (want > PAR_MAXCHUNK) want = PAR_MAXCHUNK;
    int kb[PAR_MAXCHUNK + 1], nb = 0;
    kb[nb++] = 0;
    for (int k = 1; k < nz && nb < want; k++)
        if (k - kb[nb - 1] >= 4 && kst[k] - kst[kb[nb - 1]] >= nf / want && nz - k >= 4) kb[nb++] = k;
    kb[nb] = nz;
    J.nblk = nb;
    memcpy(mb, m8, nc);
    for (int b = 0; b < nb; b++) {
        J.bstart[b] = kst[kb[b]];
        for (long q = kst[kb[b]]; q < kst[kb[b] + 1]; q++) mb[cells[q]] &= (uint8_t)~16;
        for (long q = kst[kb[b + 1] - 1]; q < kst[kb[b + 1]]; q++) mb[cells[q]] &= (uint8_t)~32;
    }
    J.bstart[nb] = nf;
    par_for(nb, 1, mic_factor_job, &J);
    int it = 0, ch = par_for(nf, grain, p_amax_job, &J);
    double b0 = par_max(J.part, ch);
    ch = par_for(nf, grain, p_resid_job, &J);
    double r0 = par_max(J.part, ch), thresh = tol * b0;
    if (b0 <= 1e-12) {
        for (long q = 0; q < nf; q++) g->p[cells[q]] = 0;
    } else if (r0 > thresh) {
        precond(&J, g->r, g->z, g->q);
        for (long q = 0; q < nf; q++) g->s[cells[q]] = g->z[cells[q]];
        ch = par_for(nf, grain, p_dot_zr_job, &J);
        double sig = par_sum(J.part, ch);
        for (it = 1; it <= maxit; it++) {
            ch = par_for(nf, grain, p_matvec_job, &J);
            double den = par_sum(J.part, ch);
            if (fabs(den) < 1e-30) break;
            J.alpha = sig / den;
            ch = par_for(nf, grain, p_update_job, &J);
            if (par_max(J.part, ch) <= thresh) break;
            precond(&J, g->r, g->z, g->q);
            ch = par_for(nf, grain, p_dot_zr_job, &J);
            double sn = par_sum(J.part, ch);
            J.beta = sn / sig;
            sig = sn;
            par_for(nf, grain, p_dir_job, &J);
        }
    }
    par_for(n_slices(g), 4, p_grad_job, &J);
    free(cells);
    free(m8);
    free(mb);
    free(kst);
    extrapolate(g, layers);
    return it;
}

/* ------------------------------------------------------------------ viscosity */

/* Implicit viscosity for one velocity component: (I - dt div(nu grad)) u = u*, Jacobi-PCG.
 * Faces next to fluid are unknowns; faces touching solids/closed walls are no-slip Dirichlet
 * (solid velocity); air neighbours are free (Neumann). cvisc: per-cell kinematic viscosity (m²/s). */
static int visc_axis(Grid *g, float *u, int axis, const float *cvisc, double dt, int maxit, double tol) {
    int nx = g->nx, ny = g->ny, nz = g->nz;
    int ax = nx + (axis == 0), ay = ny + (axis == 1), az = nz + (axis == 2);
    int ex = axis == 0, ey = axis == 1, ez = axis == 2;
    long nf = (long)ax * ay * az;
    int *uid = (int *)malloc(nf * sizeof(int)); /* compact index of each unknown face, -1 air, -2 fixed */
    float *nu = (float *)malloc(nf * sizeof(float)), *fix = (float *)malloc(nf * sizeof(float));
    double sc = dt / (g->dx * g->dx);
    long nunk = 0;
    for (int k = 0; k < az; k++)
        for (int j = 0; j < ay; j++)
            for (int i = 0; i < ax; i++) {
                long f = i + (long)ax * (j + (long)ay * k);
                int ia = i - ex, ja = j - ey, ka = k - ez;
                int ta = ctype(g, ia, ja, ka), tb = ctype(g, i, j, k);
                uid[f] = -1;
                if (ta == SOLID || tb == SOLID) {
                    uid[f] = -2;
                    fix[f] = ta == SOLID ? solid_vel(g, ia, ja, ka, axis) : solid_vel(g, i, j, k, axis);
                    continue;
                }
                if (ta != FLUID && tb != FLUID) continue;
                double s = 0; int c = 0;
                if (ta == FLUID) { s += cvisc[ia + nx * (ja + ny * ka)]; c++; }
                if (tb == FLUID) { s += cvisc[i + nx * (j + ny * k)]; c++; }
                nu[f] = (float)(s / c);
                uid[f] = (int)nunk++;
            }
    if (nunk == 0) { free(uid); free(nu); free(fix); return 0; }
    long *face = (long *)malloc(nunk * sizeof(long));
    int *nb = (int *)malloc(nunk * 6 * sizeof(int));
    double *cf = (double *)malloc(nunk * 6 * sizeof(double));
    double *B = (double *)malloc(nunk * sizeof(double) * 7);
    double *Dg = B + nunk, *X = B + 2 * nunk, *R = B + 3 * nunk, *Z = B + 4 * nunk, *P = B + 5 * nunk, *Q = B + 6 * nunk;
    const int off[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    const int wall[6] = {1, 2, 4, 8, 16, 32};
    for (int k = 0; k < az; k++)
        for (int j = 0; j < ay; j++)
            for (int i = 0; i < ax; i++) {
                long f = i + (long)ax * (j + (long)ay * k);
                int q = uid[f];
                if (q < 0) continue;
                face[q] = f;
                double rhs = u[f], d = 1.0;
                for (int e = 0; e < 6; e++) {
                    nb[6 * q + e] = -1; cf[6 * q + e] = 0;
                    int ii = i + off[e][0], jj = j + off[e][1], kk = k + off[e][2];
                    if (ii < 0 || jj < 0 || kk < 0 || ii >= ax || jj >= ay || kk >= az) {
                        if (!(g->open & wall[e])) d += sc * nu[f]; /* no-slip closed wall, value 0 */
                        continue;
                    }
                    long h = ii + (long)ax * (jj + (long)ay * kk);
                    if (uid[h] == -1) continue;
                    double c = sc * (uid[h] >= 0 ? 0.5 * (nu[f] + nu[h]) : nu[f]);
                    d += c;
                    if (uid[h] == -2) rhs += c * fix[h];
                    else { nb[6 * q + e] = uid[h]; cf[6 * q + e] = c; }
                }
                B[q] = rhs; Dg[q] = d; X[q] = u[f];
            }
#define MATVEC(S, OUT)                                                     \
    for (long q = 0; q < nunk; q++) {                                      \
        double t = Dg[q] * S[q];                                           \
        const int *n6 = nb + 6 * q; const double *c6 = cf + 6 * q;         \
        for (int e = 0; e < 6; e++) if (n6[e] >= 0) t -= c6[e] * S[n6[e]]; \
        OUT[q] = t;                                                        \
    }
    MATVEC(X, Q);
    double rr = 0, bn = 0;
    for (long q = 0; q < nunk; q++) {
        R[q] = B[q] - Q[q];
        Z[q] = R[q] / Dg[q];
        P[q] = Z[q];
        rr += R[q] * Z[q];
        bn += B[q] * B[q];
    }
    double thresh = tol * tol * (bn > 1e-30 ? bn : 1e-30);
    int it = 0;
    for (it = 0; it < maxit; it++) {
        double r2 = 0;
        for (long q = 0; q < nunk; q++) r2 += R[q] * R[q];
        if (r2 <= thresh) break;
        MATVEC(P, Q);
        double pq = 0;
        for (long q = 0; q < nunk; q++) pq += P[q] * Q[q];
        if (fabs(pq) < 1e-30) break;
        double al = rr / pq, rn = 0;
        for (long q = 0; q < nunk; q++) {
            X[q] += al * P[q];
            R[q] -= al * Q[q];
            Z[q] = R[q] / Dg[q];
            rn += R[q] * Z[q];
        }
        double be = rn / rr;
        rr = rn;
        for (long q = 0; q < nunk; q++) P[q] = Z[q] + be * P[q];
    }
#undef MATVEC
    for (long q = 0; q < nunk; q++) u[face[q]] = (float)X[q];
    free(uid); free(nu); free(fix); free(face); free(nb); free(cf); free(B);
    return it;
}

typedef struct { Grid *g; const float *cvisc; double dt, tol; int maxit; int its[3]; } ViscJob;
static void visc_job(void *c, long lo, long hi, int t) {
    ViscJob *J = (ViscJob *)c;
    for (long a = lo; a < hi; a++) {
        float *u = a == 0 ? J->g->u : (a == 1 ? J->g->v : J->g->w);
        J->its[a] = visc_axis(J->g, u, (int)a, J->cvisc, J->dt, J->maxit, J->tol);
    }
}

int viscosity(Grid *g, const float *cvisc, double dt, int maxit, double tol) {
    ViscJob J = {g, cvisc, dt, tol, maxit, {0, 0, 0}};
    par_for(3, 1, visc_job, &J);
    return J.its[0] + J.its[1] + J.its[2];
}

/* ------------------------------------------------------------------ particles */

/* pflip (optional): per-particle FLIP ratio, overriding flip. */
typedef struct { Grid *g; const float *x; float *vel; double flip; const float *pflip; } G2PJob;
static void g2p_job(void *c, long lo, long hi, int t) {
    G2PJob *J = (G2PJob *)c;
    Grid *g = J->g;
    for (long p = lo; p < hi; p++) {
        const float *x = J->x;
        float *vel = J->vel;
        double pic[3], old[3], fr = J->pflip ? J->pflip[p] : J->flip;
        velocity(g, g->u, g->v, g->w, x[3 * p], x[3 * p + 1], x[3 * p + 2], pic);
        velocity(g, g->uo, g->vo, g->wo, x[3 * p], x[3 * p + 1], x[3 * p + 2], old);
        for (int a = 0; a < 3; a++) {
            double vf = vel[3 * p + a] + (pic[a] - old[a]);
            vel[3 * p + a] = (float)(fr * vf + (1.0 - fr) * pic[a]);
        }
    }
}

void g2p(Grid *g, int n, const float *x, float *vel, double flip, const float *pflip) {
    G2PJob J = {g, x, vel, flip, pflip};
    par_for(n, 8192, g2p_job, &J);
}

static int push_out(const Grid *g, double *X, double *V, double margin) {
    double phi = cell_samp(g, g->solid, X[0], X[1], X[2]);
    if (phi >= margin) return 0;
    double h = 0.5 * g->dx;
    double n0 = cell_samp(g, g->solid, X[0] + h, X[1], X[2]) - cell_samp(g, g->solid, X[0] - h, X[1], X[2]);
    double n1 = cell_samp(g, g->solid, X[0], X[1] + h, X[2]) - cell_samp(g, g->solid, X[0], X[1] - h, X[2]);
    double n2 = cell_samp(g, g->solid, X[0], X[1], X[2] + h) - cell_samp(g, g->solid, X[0], X[1], X[2] - h);
    double len = sqrt(n0 * n0 + n1 * n1 + n2 * n2);
    if (len < 1e-9) return 1;
    n0 /= len; n1 /= len; n2 /= len;
    double d = margin - phi;
    X[0] += n0 * d; X[1] += n1 * d; X[2] += n2 * d;
    double vn = V[0] * n0 + V[1] * n1 + V[2] * n2;
    if (vn < 0) { V[0] -= vn * n0; V[1] -= vn * n1; V[2] -= vn * n2; }
    return 1;
}

/* Keeps a point inside closed walls; returns 0 when it left through an open side. */
static int walls(const Grid *g, double *X, double *V) {
    double lo[3] = {g->ox, g->oy, g->oz};
    double hi[3] = {g->ox + g->nx * g->dx, g->oy + g->ny * g->dx, g->oz + g->nz * g->dx};
    double m = 0.1 * g->dx;
    for (int a = 0; a < 3; a++) {
        if (X[a] < lo[a] + m) {
            if (g->open & (1 << (2 * a))) { if (X[a] < lo[a]) return 0; }
            else { X[a] = lo[a] + m; if (V[a] < 0) V[a] = 0; }
        }
        if (X[a] > hi[a] - m) {
            if (g->open & (1 << (2 * a + 1))) { if (X[a] > hi[a]) return 0; }
            else { X[a] = hi[a] - m; if (V[a] > 0) V[a] = 0; }
        }
    }
    return 1;
}

/* aux (optional): one float per particle (temperature); lock (optional): 1 where a cold particle
 * may freeze in place. Both are compacted with the particles. */
typedef struct { Grid *g; float *x, *vel, *aux, *lock; uint8_t *alive; double dt, freeze; } AdvJob;
static void adv_job(void *c, long lo, long hi, int t) {
    AdvJob *J = (AdvJob *)c;
    Grid *g = J->g;
    float *x = J->x, *vel = J->vel;
    double dt = J->dt;
    for (long p = lo; p < hi; p++) {
        J->alive[p] = 1;
        if (J->aux && J->aux[p] < J->freeze && (!J->lock || J->lock[p] > 0.5f)) { /* frozen: stays put */
            vel[3 * p] = vel[3 * p + 1] = vel[3 * p + 2] = 0.0f;
            continue;
        }
        double X[3] = {x[3 * p], x[3 * p + 1], x[3 * p + 2]}, k1[3], k2[3];
        velocity(g, g->u, g->v, g->w, X[0], X[1], X[2], k1);
        velocity(g, g->u, g->v, g->w, X[0] + 0.5 * dt * k1[0], X[1] + 0.5 * dt * k1[1], X[2] + 0.5 * dt * k1[2], k2);
        for (int a = 0; a < 3; a++) X[a] += dt * k2[a];
        double V[3] = {vel[3 * p], vel[3 * p + 1], vel[3 * p + 2]};
        push_out(g, X, V, 0.25 * g->dx);
        if (!walls(g, X, V)) { J->alive[p] = 0; continue; }
        for (int a = 0; a < 3; a++) { x[3 * p + a] = (float)X[a]; vel[3 * p + a] = (float)V[a]; }
    }
}

int advect(Grid *g, int n, float *x, float *vel, float *aux, float *lock, double dt, double freeze) {
    uint8_t *alive = (uint8_t *)malloc(n > 0 ? n : 1);
    AdvJob J = {g, x, vel, aux, lock, alive, dt, freeze};
    par_for(n, 8192, adv_job, &J);
    int m = 0;
    for (int p = 0; p < n; p++) {
        if (!alive[p]) continue;
        if (m != p) {
            for (int a = 0; a < 3; a++) { x[3 * m + a] = x[3 * p + a]; vel[3 * m + a] = vel[3 * p + a]; }
            if (aux) aux[m] = aux[p];
            if (lock) lock[m] = lock[p];
        }
        m++;
    }
    free(alive);
    return m;
}

/* ------------------------------------------------------------------ ocean waves */

/* Linear (Airy) wave field, nw components: amp, k, dir x, dir y, phase, omega (6 doubles each).
 * W: bed, depth, level, main x, main y, start, end, zone, tau, maker, absorb. */
typedef struct { int nw; const double *cmp, *W; float *x, *v; double t, dt; } WaveJob;

static void wave_eval(const WaveJob *J, double px, double py, double pz, double *out, double *eta_out) {
    const double *W = J->W;
    double bed = W[0], depth = W[1], eta = 0;
    for (int c = 0; c < J->nw; c++) {
        const double *q = J->cmp + 6 * c;
        eta += q[0] * cos(q[1] * (q[2] * px + q[3] * py) - q[5] * J->t + q[4]);
    }
    double s = depth * (pz - bed) / fmax(depth + eta, 1e-3);
    s = clampd(s, 0.0, depth);
    out[0] = out[1] = out[2] = 0;
    for (int c = 0; c < J->nw; c++) {
        const double *q = J->cmp + 6 * c;
        double kd = fmin(q[1] * depth, 30.0), ks = fmin(q[1] * s, 30.0);
        double ph = q[1] * (q[2] * px + q[3] * py) - q[5] * J->t + q[4];
        double amp = q[0] * q[5] / sinh(kd);
        double h = cosh(ks) * cos(ph) * amp;
        out[0] += h * q[2]; out[1] += h * q[3];
        out[2] += sinh(ks) * sin(ph) * amp;
    }
    *eta_out = eta;
}

static void wave_relax_job(void *c, long lo, long hi, int t) {
    WaveJob *J = (WaveJob *)c;
    const double *W = J->W;
    double rate = 1.0 - exp(-J->dt / W[8]), a0w = J->cmp[0] * J->cmp[5];
    for (long p = lo; p < hi; p++) {
        float *X = J->x + 3 * p, *V = J->v + 3 * p;
        double proj = X[0] * W[3] + X[1] * W[4];
        if (W[10] > 0) {
            double xa = (W[6] - proj) / W[7];
            if (xa < 1.0) {
                double w = (1.0 - clampd(xa, 0, 1)); w = w * w * rate;
                for (int a = 0; a < 3; a++) V[a] *= (float)(1.0 - w);
            }
        }
        if (W[9] <= 0) continue;
        double xi = (proj - W[5]) / W[7];
        if (xi >= 1.0) continue;
        double va[3], eta;
        wave_eval(J, X[0], X[1], X[2], va, &eta);
        if (X[2] > W[2] + eta + 0.5 * W[11]) va[2] = fmin(va[2], -0.5 * a0w);
        double w = 1.0 - clampd(xi, 0, 1); w = w * w * rate;
        for (int a = 0; a < 3; a++) V[a] = (float)(V[a] + w * (va[a] - V[a]));
    }
}

/* W[11] is the grid cell size. */
void wave_relax(int n, float *x, float *v, int nw, const double *cmp, const double *W, double t, double dt) {
    WaveJob J = {nw, cmp, W, x, v, t, dt};
    par_for(n, 16384, wave_relax_job, &J);
}

typedef struct { const float *vel; double part[PAR_MAXCHUNK]; } SpeedJob;
static void speed_job(void *c, long lo, long hi, int t) {
    SpeedJob *J = (SpeedJob *)c;
    const float *vel = J->vel;
    float m = 0;
    for (long p = lo; p < hi; p++) {
        float s = vel[3 * p] * vel[3 * p] + vel[3 * p + 1] * vel[3 * p + 1] + vel[3 * p + 2] * vel[3 * p + 2];
        m = s > m ? s : m;
    }
    J->part[t] = m;
}

double max_speed(int n, const float *vel) {
    SpeedJob J;
    J.vel = vel;
    int ch = par_for(n, 65536, speed_job, &J);
    double m = 0;
    for (int t = 0; t < ch; t++) if (J.part[t] > m) m = J.part[t];
    return sqrt(m);
}

/* ------------------------------------------------------------------ surface */

/* Zhu-Bridson averaged-sphere level set: phi = |x - xbar| - r, kernel (1 - d²/R²)³.
 * acc is scratch of 8*sx*sy*sz floats; scal/sout optional per-particle scalar. Voxel (i,j,k) centre = o + (i,j,k)*dxs. */
typedef struct {
    int n; const float *x, *vel; int sx, sy, sz; double dxs, ox, oy, oz, r, R; float *phi, *vout, *acc;
    const float *scal; float *sout;
} LSJob;

static void ls_splat_job(void *c, long i0, long i1, int t) {
    LSJob *J = (LSJob *)c;
    int sx = J->sx, sy = J->sy, sz = J->sz;
    double dxs = J->dxs, ox = J->ox, oy = J->oy, oz = J->oz, R2 = J->R * J->R;
    int rad = (int)ceil(J->R / dxs);
    const float *x = J->x, *vel = J->vel, *scal = J->scal;
    for (int p = 0; p < J->n; p++) {
        double px = x[3 * p], py = x[3 * p + 1], pz = x[3 * p + 2];
        int ci = (int)floor((px - ox) / dxs + 0.5);
        if (ci + rad < i0 || ci - rad >= i1) continue;
        int cj = (int)floor((py - oy) / dxs + 0.5), ck = (int)floor((pz - oz) / dxs + 0.5);
        int ia = ci - rad < i0 ? (int)i0 : ci - rad, ib = ci + rad >= i1 ? (int)i1 - 1 : ci + rad;
        for (int i = ia; i <= ib; i++) {
            if (i < 0 || i >= sx) continue;
            double ddx = ox + i * dxs - px;
            for (int j = cj - rad; j <= cj + rad; j++) {
                if (j < 0 || j >= sy) continue;
                double ddy = oy + j * dxs - py;
                for (int k = ck - rad; k <= ck + rad; k++) {
                    if (k < 0 || k >= sz) continue;
                    double ddz = oz + k * dxs - pz;
                    double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (d2 >= R2) continue;
                    double tt = 1.0 - d2 / R2, wgt = tt * tt * tt;
                    float *a = J->acc + 8 * ((long)k + sz * ((long)j + (long)sy * i));
                    a[0] += (float)wgt;
                    a[1] += (float)(wgt * px); a[2] += (float)(wgt * py); a[3] += (float)(wgt * pz);
                    a[4] += (float)(wgt * vel[3 * p]); a[5] += (float)(wgt * vel[3 * p + 1]); a[6] += (float)(wgt * vel[3 * p + 2]);
                    if (scal) a[7] += (float)(wgt * scal[p]);
                }
            }
        }
    }
}

static void ls_resolve_job(void *c, long i0, long i1, int t) {
    LSJob *J = (LSJob *)c;
    int sy = J->sy, sz = J->sz;
    double dxs = J->dxs, ox = J->ox, oy = J->oy, oz = J->oz, band = 3.0 * dxs;
    for (long i = i0; i < i1; i++)
        for (int j = 0; j < sy; j++)
            for (int k = 0; k < sz; k++) {
                long idx = (long)k + sz * ((long)j + (long)sy * i);
                float *a = J->acc + 8 * idx;
                double val = band;
                J->vout[3 * idx] = J->vout[3 * idx + 1] = J->vout[3 * idx + 2] = 0;
                if (J->sout) J->sout[idx] = 0;
                if (a[0] > 1e-9f) {
                    double bx = a[1] / a[0] - (ox + i * dxs), by = a[2] / a[0] - (oy + j * dxs), bz = a[3] / a[0] - (oz + k * dxs);
                    val = sqrt(bx * bx + by * by + bz * bz) - J->r;
                    J->vout[3 * idx] = a[4] / a[0]; J->vout[3 * idx + 1] = a[5] / a[0]; J->vout[3 * idx + 2] = a[6] / a[0];
                    if (J->sout) J->sout[idx] = a[7] / a[0];
                }
                J->phi[idx] = (float)clampd(val, -band, band);
            }
}

/* Zhu-Bridson averaged-sphere level set: phi = |x - xbar| - r, kernel (1 - d²/R²)³.
 * acc is scratch of 8*sx*sy*sz floats; scal/sout optional per-particle scalar. Voxel (i,j,k) centre = o + (i,j,k)*dxs. */
void levelset(int n, const float *x, const float *vel, int sx, int sy, int sz, double dxs, double ox, double oy,
              double oz, double r, double R, float *phi, float *vout, float *acc, const float *scal, float *sout) {
    long N = (long)sx * sy * sz;
    memset(acc, 0, N * 8 * sizeof(float));
    LSJob J = {n, x, vel, sx, sy, sz, dxs, ox, oy, oz, r, R, phi, vout, acc, scal, sout};
    int rad = (int)ceil(R / dxs);
    par_for(sx, 2 * rad + 4, ls_splat_job, &J);
    par_for(sx, 4, ls_resolve_job, &J);
}

/* ------------------------------------------------------------------ whitewater */

/* P: 0 dt, 1 emission (max particles per surface cell per s), 2..3 trapped-air (vorticity 1/s) min/max,
 * 4..5 wave-crest curvature (1/m) min/max, 6..7 kinetic energy (J/kg) min/max, 8 lifetime (s),
 * 9 bubble buoyancy (× g), 10 bubble drag (1/s), 11 spray air drag (1/s), 12..14 gravity,
 * 15 trapped-air weight, 16 crest weight, 17 spray threshold, 18 bubble threshold, 19 foam life rate.
 * Types: 0 spray, 1 foam, 2 bubble. Returns the new whitewater count. */
typedef struct {
    Grid *g; const double *P; float *th, *cv, *wx, *wv, *wl; uint8_t *wt, *alive;
} WWJob;

static void ww_field_job(void *c, long k0, long k1, int t) {
    WWJob *J = (WWJob *)c;
    Grid *g = J->g;
    int nx = g->nx, ny = g->ny, nz = g->nz;
    float *th = J->th, *cv = J->cv;
    for (int k = (int)k0; k < k1; k++)
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                int c = i + nx * (j + ny * k);
                double sum = 0, wsum = 0;
                for (int dk = -1; dk <= 1; dk++)
                    for (int dj = -1; dj <= 1; dj++)
                        for (int di = -1; di <= 1; di++) {
                            int ii = i + di, jj = j + dj, kk = k + dk;
                            if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
                            double wgt = (di ? 0.5 : 1.0) * (dj ? 0.5 : 1.0) * (dk ? 0.5 : 1.0);
                            int cc = ii + nx * (jj + ny * kk);
                            double o = g->flag[cc] == SOLID ? 1.0 : g->occ[cc];
                            sum += wgt * (o > 1 ? 1 : o); wsum += wgt;
                        }
                th[c] = (float)(sum / wsum);
                cv[3 * c] = 0.5f * (g->u[i + (nx + 1) * (j + ny * k)] + g->u[i + 1 + (nx + 1) * (j + ny * k)]);
                cv[3 * c + 1] = 0.5f * (g->v[i + nx * (j + (ny + 1) * k)] + g->v[i + nx * (j + 1 + (ny + 1) * k)]);
                cv[3 * c + 2] = 0.5f * (g->w[i + nx * (j + ny * k)] + g->w[i + nx * (j + ny * (k + 1))]);
            }
}

static void ww_adv_job(void *c, long lo, long hi, int t) {
    WWJob *J = (WWJob *)c;
    Grid *g = J->g;
    const double *P = J->P;
    int nx = g->nx, ny = g->ny, nz = g->nz;
    double dt = P[0], dx = g->dx;
    float *wx = J->wx, *wv = J->wv, *wl = J->wl;
    for (long p = lo; p < hi; p++) {
        double X[3] = {wx[3 * p], wx[3 * p + 1], wx[3 * p + 2]}, V[3] = {wv[3 * p], wv[3 * p + 1], wv[3 * p + 2]}, U[3];
        double tt = samp(J->th, nx, ny, nz, (X[0] - g->ox) / dx - 0.5, (X[1] - g->oy) / dx - 0.5, (X[2] - g->oz) / dx - 0.5);
        velocity(g, g->u, g->v, g->w, X[0], X[1], X[2], U);
        int type = tt < P[17] ? 0 : (tt < P[18] ? 1 : 2);
        double life = wl[p];
        if (type == 0) {
            double d = 1.0 - P[11] * dt; if (d < 0) d = 0;
            for (int a = 0; a < 3; a++) V[a] = (V[a] + P[12 + a] * dt) * d;
            life -= dt * 0.25;
        } else if (type == 1) {
            for (int a = 0; a < 3; a++) V[a] = U[a];
            life -= dt * P[19];
        } else {
            double kd = P[10] * dt; if (kd > 1) kd = 1;
            for (int a = 0; a < 3; a++) V[a] += -P[9] * P[12 + a] * dt + kd * (U[a] - V[a]);
            life -= dt * 0.5;
        }
        for (int a = 0; a < 3; a++) X[a] += V[a] * dt;
        J->alive[p] = 0;
        if (life <= 0) continue;
        push_out(g, X, V, 0.1 * dx);
        if (!walls(g, X, V)) continue;
        for (int a = 0; a < 3; a++) { wx[3 * p + a] = (float)X[a]; wv[3 * p + a] = (float)V[a]; }
        wl[p] = (float)life;
        J->wt[p] = (uint8_t)type;
        J->alive[p] = 1;
    }
}

int whitewater(Grid *g, const double *P, int n, int cap, float *wx, float *wv, float *wl, uint8_t *wt, uint32_t seed) {
    int nx = g->nx, ny = g->ny, nz = g->nz, nc = nx * ny * nz, sxy = nx * ny;
    double dt = P[0], dx = g->dx;
    uint32_t s = seed * 747796405u + 2891336453u;
    float *th = (float *)malloc(nc * sizeof(float));
    float *cv = (float *)malloc(3 * nc * sizeof(float));
    WWJob J = {g, P, th, cv, wx, wv, wl, wt, NULL};
    par_for(nz, 2, ww_field_job, &J);
    /* emission from surface cells */
    for (int k = 1; k < nz - 1; k++)
        for (int j = 1; j < ny - 1; j++)
            for (int i = 1; i < nx - 1; i++) {
                int c = i + nx * (j + ny * k);
                if (g->flag[c] != FLUID) continue;
                if (g->flag[c - 1] && g->flag[c + 1] && g->flag[c - nx] && g->flag[c + nx] && g->flag[c - sxy] && g->flag[c + sxy])
                    continue; /* interior (no air neighbour) */
                const float *V = cv + 3 * c;
                double ke = 0.5 * (V[0] * V[0] + V[1] * V[1] + V[2] * V[2]);
                double Ik = clampd((ke - P[6]) / (P[7] - P[6] + 1e-9), 0, 1);
                if (Ik <= 0) continue;
#define CV(cc, a) cv[3 * (cc) + (a)]
                double wxv = (CV(c + nx, 2) - CV(c - nx, 2) - CV(c + sxy, 1) + CV(c - sxy, 1)) / (2 * dx);
                double wyv = (CV(c + sxy, 0) - CV(c - sxy, 0) - CV(c + 1, 2) + CV(c - 1, 2)) / (2 * dx);
                double wzv = (CV(c + 1, 1) - CV(c - 1, 1) - CV(c + nx, 0) + CV(c - nx, 0)) / (2 * dx);
#undef CV
                double vort = sqrt(wxv * wxv + wyv * wyv + wzv * wzv);
                double Ita = clampd((vort - P[2]) / (P[3] - P[2] + 1e-9), 0, 1);
                double gxv = (th[c + 1] - th[c - 1]) / (2 * dx), gyv = (th[c + nx] - th[c - nx]) / (2 * dx),
                       gzv = (th[c + sxy] - th[c - sxy]) / (2 * dx);
                double gl = sqrt(gxv * gxv + gyv * gyv + gzv * gzv), Iwc = 0;
                if (gl > 1e-6) {
                    double lap = (th[c + 1] + th[c - 1] + th[c + nx] + th[c - nx] + th[c + sxy] + th[c - sxy] - 6 * th[c]) / (dx * dx);
                    double kappa = -lap / gl; /* outward normal divergence: convex crests > 0 */
                    double sp = sqrt(2 * ke) + 1e-9;
                    double vn = -(V[0] * gxv + V[1] * gyv + V[2] * gzv) / (gl * sp);
                    if (vn > 0.6) Iwc = clampd((kappa - P[4]) / (P[5] - P[4] + 1e-9), 0, 1);
                }
                double lam = P[1] * dt * Ik * (P[15] * Ita + P[16] * Iwc);
                int cnt = (int)lam;
                if (rnd01(&s) < lam - cnt) cnt++;
                for (int q = 0; q < cnt && n < cap; q++) {
                    wx[3 * n] = (float)(g->ox + (i + rnd01(&s)) * dx);
                    wx[3 * n + 1] = (float)(g->oy + (j + rnd01(&s)) * dx);
                    wx[3 * n + 2] = (float)(g->oz + (k + rnd01(&s)) * dx);
                    double jit = 0.15 * sqrt(2 * ke);
                    wv[3 * n] = (float)(V[0] + jit * (rnd01(&s) - 0.5));
                    wv[3 * n + 1] = (float)(V[1] + jit * (rnd01(&s) - 0.5));
                    wv[3 * n + 2] = (float)(V[2] + jit * (rnd01(&s) - 0.5));
                    wl[n] = (float)(P[8] * (0.5 + rnd01(&s)));
                    wt[n] = 0;
                    n++;
                }
            }
    /* advance: spray is ballistic, foam rides the surface, bubbles rise */
    J.alive = (uint8_t *)malloc(n > 0 ? n : 1);
    par_for(n, 8192, ww_adv_job, &J);
    int m = 0;
    for (int p = 0; p < n; p++) {
        if (!J.alive[p]) continue;
        if (m != p) {
            for (int a = 0; a < 3; a++) { wx[3 * m + a] = wx[3 * p + a]; wv[3 * m + a] = wv[3 * p + a]; }
            wl[m] = wl[p]; wt[m] = wt[p];
        }
        m++;
    }
    free(J.alive);
    free(th);
    free(cv);
    return m;
}
