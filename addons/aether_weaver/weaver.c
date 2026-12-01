/* Aether Weaver XPBD kernel: distance constraints (stretch, bend, struts, glue), pressure, aerodynamics,
 * SDF colliders and ground with per-point radius, unified point collisions (grains, self, inter-object)
 * with friction and cohesion, neighbour pairs, strain and blade cuts. */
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

/* aero + gravity + damping, then predict: xp = x, x += v dt (w == 0 particles are kinematic) */
void predict(int n, float *x, float *xp, float *v, const float *w, double gx, double gy, double gz, double dt,
             double damp) {
    double f = exp(-damp * dt);
    for (int i = 0; i < n; i++) {
        float *p = x + 3 * i, *q = xp + 3 * i, *u = v + 3 * i;
        q[0] = p[0]; q[1] = p[1]; q[2] = p[2];
        if (w[i] <= 0) continue;
        u[0] = (float)((u[0] + gx * dt) * f);
        u[1] = (float)((u[1] + gy * dt) * f);
        u[2] = (float)((u[2] + gz * dt) * f);
        p[0] += (float)(u[0] * dt); p[1] += (float)(u[1] * dt); p[2] += (float)(u[2] * dt);
    }
}

static double hnoise(double t, double s) {
    return 0.5 * sin(t * 1.7 + s) + 0.3 * sin(t * 3.1 + 2.0 * s) + 0.2 * sin(t * 5.3 + 3.7 * s);
}

/* per-triangle air drag/lift against the (gusting) wind; k = [wx,wy,wz, drag, lift, gust, freq, time] */
void aero(int nt, const int *tri, const float *x, float *v, const float *w, const double *k, double dt) {
    double drag = k[3], lift = k[4], gust = k[5], freq = k[6], t = k[7];
    for (int f = 0; f < nt; f++) {
        int a = tri[3 * f], b = tri[3 * f + 1], c = tri[3 * f + 2];
        const float *pa = x + 3 * a, *pb = x + 3 * b, *pc = x + 3 * c;
        double e1[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        double e2[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
        double nrm[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        double nl = sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        if (nl < 1e-12) continue;
        double area = 0.5 * nl;
        nrm[0] /= nl; nrm[1] /= nl; nrm[2] /= nl;
        double cx = (pa[0] + pb[0] + pc[0]) / 3.0, cy = (pa[1] + pb[1] + pc[1]) / 3.0, cz = (pa[2] + pb[2] + pc[2]) / 3.0;
        double g = 1.0 + gust * hnoise(t * freq + 0.37 * cx + 0.21 * cy, 0.13 * cz);
        double wind[3] = {k[0] * g, k[1] * g, k[2] * g};
        double vr[3];
        for (int d = 0; d < 3; d++) vr[d] = (v[3 * a + d] + v[3 * b + d] + v[3 * c + d]) / 3.0 - wind[d];
        double vn = vr[0] * nrm[0] + vr[1] * nrm[1] + vr[2] * nrm[2];
        double vl = sqrt(vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2]);
        /* quadratic drag along the normal (drag = 0.5 rho Cd), lift across the flow */
        double fn = drag * area * vn * fabs(vn);
        double tl[3] = {0, 0, 0};
        double fl = 0.0;
        if (lift > 0 && vl > 1e-6) {
            for (int d = 0; d < 3; d++) tl[d] = nrm[d] - vn / (vl * vl) * vr[d];
            double tn = sqrt(tl[0] * tl[0] + tl[1] * tl[1] + tl[2] * tl[2]);
            if (tn > 1e-9) {
                for (int d = 0; d < 3; d++) tl[d] /= tn;
                fl = -lift * area * vn * fabs(vn);
            }
        }
        int id[3] = {a, b, c};
        for (int j = 0; j < 3; j++) {
            double wi = w[id[j]];
            if (wi <= 0) continue;
            double dvn = fn * wi / 3.0 * dt, dvl = fl * wi / 3.0 * dt;
            double cap = 0.9 * fabs(vn);
            if (dvn > cap) dvn = cap; else if (dvn < -cap) dvn = -cap;
            if (dvl > cap) dvl = cap; else if (dvl < -cap) dvl = -cap;
            for (int d = 0; d < 3; d++) v[3 * id[j] + d] += (float)(-dvn * nrm[d] + dvl * tl[d]);
        }
    }
}

/* Gauss-Seidel XPBD distance constraints; alpha = compliance / dt^2; per-constraint compliance and compression
 * factor (compliance multiplier while shorter than rest: < 1 stiffer, > 1 buckles). */
void distance(int nc, const int *idx, const float *L0, const float *comp, const float *cmul, float *x, const float *w,
              double dt, float *lam) {
    double idt2 = 1.0 / (dt * dt);
    for (int c = 0; c < nc; c++) {
        int i = idx[2 * c], j = idx[2 * c + 1];
        double wi = w[i], wj = w[j], ws = wi + wj;
        if (ws <= 0) continue;
        float *p = x + 3 * i, *q = x + 3 * j;
        double d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
        double L = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        if (L < 1e-12) continue;
        double C = L - L0[c];
        double a = comp[c] * idt2;
        if (C < 0) a *= cmul[c];
        double dl = (-C - a * lam[c]) / (ws + a);
        lam[c] += (float)dl;
        double s = dl / L;
        d0 *= s; d1 *= s; d2 *= s;
        p[0] -= (float)(wi * d0); p[1] -= (float)(wi * d1); p[2] -= (float)(wi * d2);
        q[0] += (float)(wj * d0); q[1] += (float)(wj * d1); q[2] += (float)(wj * d2);
    }
}

/* Greedy graph colouring of distance constraints (no two constraints of one colour share a point).
 * order: constraints grouped by colour, cstart: ncol + 1 offsets. Constraints that find no free colour among
 * the first 63 go to a final colour that is solved serially. Returns the colour count. */
int color_constraints(int nc, const int *idx, int n, int *order, int *cstart) {
    uint64_t *used = (uint64_t *)calloc(n > 0 ? n : 1, sizeof(uint64_t));
    uint8_t *col = (uint8_t *)malloc(nc > 0 ? nc : 1);
    int cnt[65] = {0}, ncol = 0;
    for (int c = 0; c < nc; c++) {
        int i = idx[2 * c], j = idx[2 * c + 1];
        uint64_t u = used[i] | used[j];
        int k = 63;
        if (~u & 0x7fffffffffffffffULL) k = __builtin_ctzll(~u);
        if (k > 63) k = 63;
        col[c] = (uint8_t)k;
        if (k < 63) { used[i] |= 1ULL << k; used[j] |= 1ULL << k; }
        cnt[k]++;
        if (k + 1 > ncol) ncol = k + 1;
    }
    cstart[0] = 0;
    for (int k = 0; k < ncol; k++) cstart[k + 1] = cstart[k] + cnt[k];
    int fill[64];
    for (int k = 0; k < ncol; k++) fill[k] = cstart[k];
    for (int c = 0; c < nc; c++) order[fill[col[c]]++] = c;
    free(used);
    free(col);
    return ncol;
}

typedef struct {
    const int *idx, *order; const float *L0, *comp, *cmul, *w; float *x, *lam; double idt2; int base;
} DJob;

static inline void dist_one(const DJob *J, int c) {
    int i = J->idx[2 * c], j = J->idx[2 * c + 1];
    const float *w = J->w;
    double wi = w[i], wj = w[j], ws = wi + wj;
    if (ws <= 0) return;
    float *p = J->x + 3 * i, *q = J->x + 3 * j;
    double d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
    double L = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    if (L < 1e-12) return;
    double C = L - J->L0[c];
    double a = J->comp[c] * J->idt2;
    if (C < 0) a *= J->cmul[c];
    double dl = (-C - a * J->lam[c]) / (ws + a);
    J->lam[c] += (float)dl;
    double s = dl / L;
    d0 *= s; d1 *= s; d2 *= s;
    p[0] -= (float)(wi * d0); p[1] -= (float)(wi * d1); p[2] -= (float)(wi * d2);
    q[0] += (float)(wj * d0); q[1] += (float)(wj * d1); q[2] += (float)(wj * d2);
}

static void dist_job(void *c, long lo, long hi, int t) {
    const DJob *J = (const DJob *)c;
    for (long k = lo; k < hi; k++) dist_one(J, J->order[J->base + k]);
}

/* distance() over a colouring from color_constraints: colours in sequence, each colour in parallel */
void distance_colored(int nc, const int *idx, const float *L0, const float *comp, const float *cmul, float *x,
                      const float *w, double dt, float *lam, const int *order, const int *cstart, int ncol) {
    DJob J = {idx, order, L0, comp, cmul, w, x, lam, 1.0 / (dt * dt), 0};
    for (int k = 0; k < ncol; k++) {
        J.base = cstart[k];
        long m = cstart[k + 1] - cstart[k];
        if (k == 63) dist_job(&J, 0, m, 0);
        else par_for(m, 1024, dist_job, &J);
    }
}

void velocities(int n, const float *x, const float *xp, float *v, const float *w, double dt, double maxv) {
    double id = 1.0 / dt;
    for (int i = 0; i < n; i++) {
        double a = (x[3 * i] - xp[3 * i]) * id, b = (x[3 * i + 1] - xp[3 * i + 1]) * id,
               c = (x[3 * i + 2] - xp[3 * i + 2]) * id;
        double s = sqrt(a * a + b * b + c * c);
        if (s > maxv) { a *= maxv / s; b *= maxv / s; c *= maxv / s; }
        v[3 * i] = (float)a; v[3 * i + 1] = (float)b; v[3 * i + 2] = (float)c;
    }
}

static double samp(const float *g, int sx, int sy, int sz, double fx, double fy, double fz) {
    if (fx < 0) fx = 0; if (fy < 0) fy = 0; if (fz < 0) fz = 0;
    if (fx > sx - 1.001) fx = sx - 1.001; if (fy > sy - 1.001) fy = sy - 1.001; if (fz > sz - 1.001) fz = sz - 1.001;
    int i = (int)fx, j = (int)fy, k = (int)fz;
    double u = fx - i, v = fy - j, t = fz - k;
    const float *c = g + ((size_t)k * sy + j) * sx + i;
    size_t X = 1, Y = sx, Z = (size_t)sx * sy;
    double a = c[0] * (1 - u) + c[X] * u, b = c[Y] * (1 - u) + c[Y + X] * u;
    double d = c[Z] * (1 - u) + c[Z + X] * u, e = c[Z + Y] * (1 - u) + c[Z + Y + X] * u;
    return (a * (1 - v) + b * v) * (1 - t) + (d * (1 - v) + e * v) * t;
}

static inline void xform(const double *M, double x, double y, double z, double *o) {
    o[0] = M[0] * x + M[1] * y + M[2] * z + M[3];
    o[1] = M[4] * x + M[5] * y + M[6] * z + M[7];
    o[2] = M[8] * x + M[9] * y + M[10] * z + M[11];
}

/* mark edges whose midpoint is inside a blade collider (sdf < thick) */
int cut_edges(int ne, const int *idx, const float *x, uint8_t *cut, const float *sdf, int sx, int sy, int sz, double h,
              double ox, double oy, double oz, const double *Minv, double scale, double thick) {
    int c = 0;
    for (int e = 0; e < ne; e++) {
        int i = idx[2 * e], j = idx[2 * e + 1];
        double m[3] = {0.5 * (x[3 * i] + x[3 * j]), 0.5 * (x[3 * i + 1] + x[3 * j + 1]), 0.5 * (x[3 * i + 2] + x[3 * j + 2])};
        double l[3];
        xform(Minv, m[0], m[1], m[2], l);
        double fx = (l[0] - ox) / h, fy = (l[1] - oy) / h, fz = (l[2] - oz) / h;
        if (fx < 0 || fy < 0 || fz < 0 || fx > sx - 1 || fy > sy - 1 || fz > sz - 1) continue;
        if (samp(sdf, sx, sy, sz, fx, fy, fz) * scale < thick) { cut[e] = 1; c++; }
    }
    return c;
}

/* strain per constraint: L / L0 - 1 */
void strain(int nc, const int *idx, const float *L0, const float *x, float *out) {
    for (int c = 0; c < nc; c++) {
        int i = idx[2 * c], j = idx[2 * c + 1];
        double d0 = x[3 * j] - x[3 * i], d1 = x[3 * j + 1] - x[3 * i + 1], d2 = x[3 * j + 2] - x[3 * i + 2];
        out[c] = (float)(sqrt(d0 * d0 + d1 * d1 + d2 * d2) / fmax(L0[c], 1e-9) - 1.0);
    }
}


/* ------------------------------------------------------------------ colliders with per-point radius */

void ground(int n, float *x, const float *xp, const float *w, const float *rad, double h, double thick,
            double friction) {
    for (int i = 0; i < n; i++) {
        if (w[i] <= 0) continue;
        float *p = x + 3 * i;
        double lim = h + thick + rad[i];
        double pen = lim - p[2];
        if (pen <= 0) continue;
        p[2] = (float)lim;
        double dx = p[0] - xp[3 * i], dy = p[1] - xp[3 * i + 1];
        double dt = sqrt(dx * dx + dy * dy);
        if (dt < 1e-12) continue;
        double s = fmin(1.0, friction * pen * 4.0 / dt + friction * 0.5);
        p[0] -= (float)(dx * s); p[1] -= (float)(dy * s);
    }
}

int collide_sdf(int n, float *x, const float *xp, const float *w, const float *rad, uint8_t *hit, const float *sdf,
                int sx, int sy, int sz, double h, double ox, double oy, double oz, const double *Minv,
                const double *M, const double *Mprev, double scale, double thick, double friction) {
    int hits = 0;
    for (int p = 0; p < n; p++) {
        if (w[p] <= 0) continue;
        double l[3];
        xform(Minv, x[3 * p], x[3 * p + 1], x[3 * p + 2], l);
        double fx = (l[0] - ox) / h, fy = (l[1] - oy) / h, fz = (l[2] - oz) / h;
        if (fx < 0 || fy < 0 || fz < 0 || fx > sx - 1 || fy > sy - 1 || fz > sz - 1) continue;
        double phi = samp(sdf, sx, sy, sz, fx, fy, fz) * scale - thick - rad[p];
        if (phi >= 0) continue;
        double gx = samp(sdf, sx, sy, sz, fx + 0.5, fy, fz) - samp(sdf, sx, sy, sz, fx - 0.5, fy, fz);
        double gy = samp(sdf, sx, sy, sz, fx, fy + 0.5, fz) - samp(sdf, sx, sy, sz, fx, fy - 0.5, fz);
        double gz = samp(sdf, sx, sy, sz, fx, fy, fz + 0.5) - samp(sdf, sx, sy, sz, fx, fy, fz - 0.5);
        double nx = Minv[0] * gx + Minv[4] * gy + Minv[8] * gz;
        double ny = Minv[1] * gx + Minv[5] * gy + Minv[9] * gz;
        double nz = Minv[2] * gx + Minv[6] * gy + Minv[10] * gz;
        double nl = sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-12) continue;
        nx /= nl; ny /= nl; nz /= nl;
        x[3 * p] -= (float)(nx * phi); x[3 * p + 1] -= (float)(ny * phi); x[3 * p + 2] -= (float)(nz * phi);
        double a[3], b[3];
        xform(Mprev, l[0], l[1], l[2], a);
        xform(M, l[0], l[1], l[2], b);
        double rel[3];
        for (int d = 0; d < 3; d++) rel[d] = (x[3 * p + d] - xp[3 * p + d]) - (b[d] - a[d]);
        double rn = rel[0] * nx + rel[1] * ny + rel[2] * nz;
        double tg[3] = {rel[0] - rn * nx, rel[1] - rn * ny, rel[2] - rn * nz};
        double tl = sqrt(tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]);
        if (tl > 1e-12) {
            double s = fmin(1.0, friction * (-phi) * 4.0 / tl + friction * 0.5);
            for (int d = 0; d < 3; d++) x[3 * p + d] -= (float)(tg[d] * s);
        }
        if (hit) hit[p] = 1;
        hits++;
    }
    return hits;
}

/* ------------------------------------------------------------------ pressure (balloons / inflation) */

/* one XPBD volume constraint over triangles tri[0..nt): C = V - target. grad: workspace 3n (zeroed here for
 * touched points). returns the current volume. */
double pressure(int nt, const int *tri, float *x, const float *w, double target, double comp, double dt,
                double *lam, double *grad) {
    double V = 0.0;
    for (int f = 0; f < nt; f++)
        for (int k = 0; k < 3; k++) {
            int v = tri[3 * f + k];
            grad[3 * v] = grad[3 * v + 1] = grad[3 * v + 2] = 0.0;
        }
    for (int f = 0; f < nt; f++) {
        int a = tri[3 * f], b = tri[3 * f + 1], c = tri[3 * f + 2];
        const float *pa = x + 3 * a, *pb = x + 3 * b, *pc = x + 3 * c;
        V += (pa[0] * (pb[1] * pc[2] - pb[2] * pc[1]) - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0]) +
              pa[2] * (pb[0] * pc[1] - pb[1] * pc[0])) / 6.0;
        /* dV/dpa = (pb x pc)/6 etc. */
        grad[3 * a] += (pb[1] * pc[2] - pb[2] * pc[1]) / 6.0;
        grad[3 * a + 1] += (pb[2] * pc[0] - pb[0] * pc[2]) / 6.0;
        grad[3 * a + 2] += (pb[0] * pc[1] - pb[1] * pc[0]) / 6.0;
        grad[3 * b] += (pc[1] * pa[2] - pc[2] * pa[1]) / 6.0;
        grad[3 * b + 1] += (pc[2] * pa[0] - pc[0] * pa[2]) / 6.0;
        grad[3 * b + 2] += (pc[0] * pa[1] - pc[1] * pa[0]) / 6.0;
        grad[3 * c] += (pa[1] * pb[2] - pa[2] * pb[1]) / 6.0;
        grad[3 * c + 1] += (pa[2] * pb[0] - pa[0] * pb[2]) / 6.0;
        grad[3 * c + 2] += (pa[0] * pb[1] - pa[1] * pb[0]) / 6.0;
    }
    /* denominator over unique vertices (small open-addressing set) */
    double den = 0.0;
    int cap = 1;
    while (cap < 6 * nt + 16) cap <<= 1;
    int *seen = (int *)malloc(sizeof(int) * cap);
    for (int i = 0; i < cap; i++) seen[i] = -1;
    int nu = 0;
    int *uniq = (int *)malloc(sizeof(int) * 3 * nt);
    for (int f = 0; f < nt; f++)
        for (int k = 0; k < 3; k++) {
            int v = tri[3 * f + k];
            unsigned h = ((unsigned)v * 2654435761u) & (unsigned)(cap - 1);
            while (seen[h] != -1 && seen[h] != v) h = (h + 1) & (unsigned)(cap - 1);
            if (seen[h] == v) continue;
            seen[h] = v;
            uniq[nu++] = v;
            den += w[v] * (grad[3 * v] * grad[3 * v] + grad[3 * v + 1] * grad[3 * v + 1] + grad[3 * v + 2] * grad[3 * v + 2]);
        }
    double a = comp / (dt * dt);
    double C = V - target;
    if (den > 1e-30) {
        double dl = (-C - a * *lam) / (den + a);
        *lam += dl;
        for (int u = 0; u < nu; u++) {
            int v = uniq[u];
            double wv = w[v];
            if (wv <= 0) continue;
            x[3 * v] += (float)(wv * dl * grad[3 * v]);
            x[3 * v + 1] += (float)(wv * dl * grad[3 * v + 1]);
            x[3 * v + 2] += (float)(wv * dl * grad[3 * v + 2]);
        }
    }
    free(seen);
    free(uniq);
    return V;
}

/* ------------------------------------------------------------------ unified point collisions */

static inline uint32_t hcell(int a, int b, int c, uint32_t mask) {
    return ((uint32_t)a * 73856093u ^ (uint32_t)b * 19349663u ^ (uint32_t)c * 83492791u) & mask;
}

static void build_hash(int n, const float *x, double inv, int nb, int *cs, int *order, int *pc) {
    uint32_t mask = (uint32_t)nb - 1;
    memset(cs, 0, sizeof(int) * (nb + 1));
    for (int i = 0; i < n; i++) {
        int a = (int)floor(x[3 * i] * inv), b = (int)floor(x[3 * i + 1] * inv), c = (int)floor(x[3 * i + 2] * inv);
        pc[i] = (int)hcell(a, b, c, mask);
        cs[pc[i] + 1]++;
    }
    for (int k = 0; k < nb; k++) cs[k + 1] += cs[k];
    int *fill = (int *)malloc(sizeof(int) * nb);
    memcpy(fill, cs, sizeof(int) * nb);
    for (int i = 0; i < n; i++) order[fill[pc[i]]++] = i;
    free(fill);
}

/* point-point contacts: radius per point, group per point (object), selfc[group] enables same-object contacts,
 * pairs of the same connected part closer than rest_mul*(ri+rj) at rest (rest positions R) are skipped (connected
 * neighbours). Positional friction from per-point friction; cohesion per group pulls touching points together
 * within (1 + crange) * (ri + rj). */
typedef struct {
    float *x; const float *xp, *w, *rad, *R, *fric, *coh; const int *group, *part; const uint8_t *selfc;
    double rest_mul, crange, inv; uint32_t mask; const int *cs, *order;
    const int *bord, *bstart; long nbk;
} CPJob;

static inline void cp_point(const CPJob *J, int i) {
    float *x = J->x;
    const float *xp = J->xp, *w = J->w, *rad = J->rad, *R = J->R, *fric = J->fric, *coh = J->coh;
    const int *group = J->group, *part = J->part, *cs = J->cs, *order = J->order;
    double inv = J->inv, rest_mul = J->rest_mul, crange = J->crange;
    if (w[i] <= 0) return;
    int a = (int)floor(x[3 * i] * inv), b = (int)floor(x[3 * i + 1] * inv), c = (int)floor(x[3 * i + 2] * inv);
    for (int da = -1; da <= 1; da++)
        for (int db = -1; db <= 1; db++)
            for (int dc = -1; dc <= 1; dc++) {
                uint32_t h = hcell(a + da, b + db, c + dc, J->mask);
                for (int s = cs[h]; s < cs[h + 1]; s++) {
                    int j = order[s];
                    if (j == i || (j < i && w[j] > 0)) continue;
                    int gi = group[i], gj = group[j];
                    if (gi == gj && !J->selfc[gi]) continue;
                    double rr = rad[i] + rad[j];
                    double ch = gi == gj ? coh[gi] : 0.5 * (coh[gi] + coh[gj]);
                    double reach = ch > 0 ? rr * (1.0 + crange) : rr;
                    double d0 = x[3 * j] - x[3 * i], d1 = x[3 * j + 1] - x[3 * i + 1], d2 = x[3 * j + 2] - x[3 * i + 2];
                    double dd = d0 * d0 + d1 * d1 + d2 * d2;
                    if (dd >= reach * reach || dd < 1e-18) continue;
                    if (part[i] == part[j]) {
                        double e0 = R[3 * j] - R[3 * i], e1 = R[3 * j + 1] - R[3 * i + 1], e2 = R[3 * j + 2] - R[3 * i + 2];
                        if (e0 * e0 + e1 * e1 + e2 * e2 < rest_mul * rest_mul * rr * rr) continue;
                    }
                    double wi = w[i], wj = w[j], ws = wi + wj;
                    if (ws <= 0) continue;
                    double L = sqrt(dd);
                    double C = L - rr;
                    double k = 1.0;
                    if (C > 0) k = ch; /* cohesion: partial pull back into contact */
                    double s = -k * C / (L * ws);
                    double n0 = d0 / L, n1 = d1 / L, n2 = d2 / L;
                    x[3 * i] -= (float)(wi * s * d0); x[3 * i + 1] -= (float)(wi * s * d1); x[3 * i + 2] -= (float)(wi * s * d2);
                    x[3 * j] += (float)(wj * s * d0); x[3 * j + 1] += (float)(wj * s * d1); x[3 * j + 2] += (float)(wj * s * d2);
                    if (C < 0) {
                        /* positional friction on relative tangential motion this substep */
                        double mu = 0.5 * (fric[i] + fric[j]);
                        double r0 = (x[3 * j] - xp[3 * j]) - (x[3 * i] - xp[3 * i]);
                        double r1 = (x[3 * j + 1] - xp[3 * j + 1]) - (x[3 * i + 1] - xp[3 * i + 1]);
                        double r2 = (x[3 * j + 2] - xp[3 * j + 2]) - (x[3 * i + 2] - xp[3 * i + 2]);
                        double rn = r0 * n0 + r1 * n1 + r2 * n2;
                        double t0 = r0 - rn * n0, t1 = r1 - rn * n1, t2 = r2 - rn * n2;
                        double tl = sqrt(t0 * t0 + t1 * t1 + t2 * t2);
                        if (tl > 1e-12 && mu > 0) {
                            double f = fmin(1.0, mu * (-C) / tl) / ws;
                            x[3 * i] += (float)(wi * f * t0); x[3 * i + 1] += (float)(wi * f * t1); x[3 * i + 2] += (float)(wi * f * t2);
                            x[3 * j] -= (float)(wj * f * t0); x[3 * j + 1] -= (float)(wj * f * t1); x[3 * j + 2] -= (float)(wj * f * t2);
                        }
                    }
                }
            }
}

static void cp_block_job(void *c, long lo, long hi, int t) {
    const CPJob *J = (const CPJob *)c;
    for (long k = lo; k < hi; k++)
        for (int s = J->bstart[k]; s < J->bstart[k + 1]; s++) cp_point(J, J->bord[s]);
}

#define CP_PAR_MIN 6000

/* point-point contacts: radius per point, group per point (object), selfc[group] enables same-object contacts,
 * pairs of the same connected part closer than rest_mul*(ri+rj) at rest (rest positions R) are skipped (connected
 * neighbours). Positional friction from per-point friction; cohesion per group pulls touching points together
 * within (1 + crange) * (ri + rj). Large sets run as block Gauss-Seidel: space is cut into blocks two hash cells
 * wide and coloured 2x2x2, so blocks of one colour never reach the same points and run in parallel. */
void collide_points(int n, float *x, const float *xp, const float *w, const float *rad, const int *group,
                    const int *part, const uint8_t *selfc, const float *R, double rest_mul, const float *fric, const float *coh,
                    double crange, double cell, int nb, int *cs, int *order, int *pc) {
    double inv = 1.0 / cell;
    build_hash(n, x, inv, nb, cs, order, pc);
    CPJob J = {x, xp, w, rad, R, fric, coh, group, part, selfc, rest_mul, crange, inv, (uint32_t)nb - 1, cs, order,
               NULL, NULL, 0};
    if (n < CP_PAR_MIN || par_threads() == 1) {
        for (int i = 0; i < n; i++) cp_point(&J, i);
        return;
    }
    /* buckets: colour-major, hashed block id within a colour (hash collisions only merge same-colour blocks) */
    uint32_t nbb = 1;
    while (nbb < (uint32_t)(n / 8 + 1)) nbb <<= 1;
    long nk = 8L * nbb;
    int *key = (int *)malloc(sizeof(int) * n), *bstart = (int *)calloc(nk + 1, sizeof(int)),
        *bord = (int *)malloc(sizeof(int) * n);
    double binv = 0.5 * inv;
    for (int i = 0; i < n; i++) {
        int a = (int)floor(x[3 * i] * binv), b = (int)floor(x[3 * i + 1] * binv), c = (int)floor(x[3 * i + 2] * binv);
        int col = (a & 1) | (b & 1) << 1 | (c & 1) << 2;
        key[i] = col * (int)nbb + (int)hcell(a >> 1, b >> 1, c >> 1, nbb - 1);
        bstart[key[i] + 1]++;
    }
    for (long k = 0; k < nk; k++) bstart[k + 1] += bstart[k];
    int *fill = (int *)malloc(sizeof(int) * nk);
    memcpy(fill, bstart, sizeof(int) * nk);
    for (int i = 0; i < n; i++) bord[fill[key[i]]++] = i;
    free(fill);
    J.bord = bord;
    for (int col = 0; col < 8; col++) {
        J.bstart = bstart + (long)col * nbb;
        par_for(nbb, 64, cp_block_job, &J);
    }
    free(key);
    free(bstart);
    free(bord);
}

/* ------------------------------------------------------------------ position based fluids (unit mass) */

#define AV_PI 3.14159265358979323846

#define FOR_NEIGHBOURS(i)                                                                                         \
    int a_ = (int)floor(x[3 * (i)] * inv), b_ = (int)floor(x[3 * (i) + 1] * inv), c_ = (int)floor(x[3 * (i) + 2] * inv); \
    for (int da = -1; da <= 1; da++)                                                                              \
        for (int db = -1; db <= 1; db++)                                                                          \
            for (int dc = -1; dc <= 1; dc++)                                                                      \
                for (uint32_t h_ = hcell(a_ + da, b_ + db, c_ + dc, mask), s_ = cs[h_]; s_ < (uint32_t)cs[h_ + 1]; s_++)

/* Particles are visited in hash-cell order (order[]) for cache locality; every pass writes only its own
 * particle, so the loops run in parallel and give the same result as a serial sweep. */
typedef struct {
    int n; const float *x; const float *w; float *v; double h, rho0, eps, tens;
    const int *cs, *order; float *rho, *lam, *dx, *tmp; double c;
} PBFJob;

static void dens_job(void *c, long lo, long hi, int t) {
    PBFJob *J = (PBFJob *)c;
    const float *x = J->x;
    const int *cs = J->cs, *order = J->order;
    double h = J->h, inv = 1.0 / h, h2 = h * h, k6 = 315.0 / (64.0 * AV_PI * pow(h, 9));
    uint32_t mask = (uint32_t)J->cs[-1];
    for (long q = lo; q < hi; q++) {
        int i = order[q];
        double s = 0.0;
        FOR_NEIGHBOURS(i) {
            int j = order[s_];
            double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
            double r2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (r2 < h2) { double d = h2 - r2; s += d * d * d; }
        }
        J->rho[i] = (float)(k6 * s);
    }
}

static void lam_job(void *c, long lo, long hi, int t) {
    PBFJob *J = (PBFJob *)c;
    const float *x = J->x;
    const int *cs = J->cs, *order = J->order;
    double h = J->h, inv = 1.0 / h, h2 = h * h, rho0 = J->rho0;
    double k6 = 315.0 / (64.0 * AV_PI * pow(h, 9)), ks = -45.0 / (AV_PI * pow(h, 6));
    uint32_t mask = (uint32_t)J->cs[-1];
    for (long q = lo; q < hi; q++) {
        int i = order[q];
        double rho = 0.0, gi0 = 0, gi1 = 0, gi2 = 0, sg = 0.0;
        int nn = 0;
        FOR_NEIGHBOURS(i) {
            int j = order[s_];
            double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
            double r2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (r2 >= h2) continue;
            double d = h2 - r2;
            rho += k6 * d * d * d;
            if (j == i || r2 < 1e-18) continue;
            nn++;
            double r = sqrt(r2);
            double g = ks * (h - r) * (h - r) / r / rho0;
            gi0 += g * d0; gi1 += g * d1; gi2 += g * d2;
            sg += g * g * r2;
        }
        sg += gi0 * gi0 + gi1 * gi1 + gi2 * gi2;
        double C = rho / rho0 - 1.0;
        double cmin = nn >= 3 ? -J->tens : 0.0; /* isolated droplets don't pull */
        if (C < cmin) C = cmin;
        J->lam[i] = (float)(-C / (sg + J->eps));
    }
}

static void dx_job(void *c, long lo, long hi, int t) {
    PBFJob *J = (PBFJob *)c;
    const float *x = J->x, *lam = J->lam;
    const int *cs = J->cs, *order = J->order;
    double h = J->h, inv = 1.0 / h, h2 = h * h, rho0 = J->rho0, ks = -45.0 / (AV_PI * pow(h, 6));
    uint32_t mask = (uint32_t)J->cs[-1];
    for (long q = lo; q < hi; q++) {
        int i = order[q];
        double a0 = 0, a1 = 0, a2 = 0;
        if (J->w[i] > 0) {
            FOR_NEIGHBOURS(i) {
                int j = order[s_];
                if (j == i) continue;
                double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
                double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2 >= h2 || r2 < 1e-18) continue;
                double r = sqrt(r2);
                double s = (lam[i] + lam[j]) * ks * (h - r) * (h - r) / r / rho0;
                a0 += s * d0; a1 += s * d1; a2 += s * d2;
            }
        }
        J->dx[3 * i] = (float)a0; J->dx[3 * i + 1] = (float)a1; J->dx[3 * i + 2] = (float)a2;
    }
}

static void xsph_job(void *c, long lo, long hi, int t) {
    PBFJob *J = (PBFJob *)c;
    const float *x = J->x, *v = J->v;
    const int *cs = J->cs, *order = J->order;
    double h = J->h, inv = 1.0 / h, h2 = h * h, w0 = h2 * h2 * h2, cc = J->c;
    uint32_t mask = (uint32_t)J->cs[-1];
    for (long q = lo; q < hi; q++) {
        int i = order[q];
        double sw = w0, a0 = 0, a1 = 0, a2 = 0;
        FOR_NEIGHBOURS(i) {
            int j = order[s_];
            if (j == i) continue;
            double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
            double r2 = d0 * d0 + d1 * d1 + d2 * d2;
            if (r2 >= h2) continue;
            double d = h2 - r2, W = d * d * d;
            sw += W;
            a0 += W * (v[3 * j] - v[3 * i]); a1 += W * (v[3 * j + 1] - v[3 * i + 1]); a2 += W * (v[3 * j + 2] - v[3 * i + 2]);
        }
        J->tmp[3 * i] = (float)(v[3 * i] + cc * a0 / sw);
        J->tmp[3 * i + 1] = (float)(v[3 * i + 1] + cc * a1 / sw);
        J->tmp[3 * i + 2] = (float)(v[3 * i + 2] + cc * a2 / sw);
    }
}

/* cs has nb + 1 entries; the hash mask is stashed in front of it for the jobs */
static int *pbf_hash(int n, const float *x, double h, int nb, int *cs, int *order, int *pc) {
    build_hash(n, x, 1.0 / h, nb, cs, order, pc);
    int *c2 = (int *)malloc(sizeof(int) * (nb + 2));
    c2[0] = nb - 1;
    memcpy(c2 + 1, cs, sizeof(int) * (nb + 1));
    return c2;
}

/* poly6 kernel density per particle */
void pbf_density(int n, const float *x, double h, float *rho, int nb, int *cs, int *order, int *pc) {
    int *c2 = pbf_hash(n, x, h, nb, cs, order, pc);
    PBFJob J = {n, x, NULL, NULL, h, 0, 0, 0, c2 + 1, order, rho, NULL, NULL, NULL, 0};
    par_for(n, 512, dens_job, &J);
    free(c2);
}

/* one Jacobi density-constraint pass (Macklin & Mueller 2013) over fluid points [0, n). tens >= 0 lets
 * under-dense (surface) particles pull back toward rest density down to C = -tens: cohesion / surface tension.
 * lam (n) and dx (3n) are workspaces. */
void pbf(int n, float *x, const float *w, double h, double rho0, double eps, double tens, int nb, int *cs, int *order,
         int *pc, float *lam, float *dx) {
    int *c2 = pbf_hash(n, x, h, nb, cs, order, pc);
    PBFJob J = {n, x, w, NULL, h, rho0, eps, tens, c2 + 1, order, NULL, lam, dx, NULL, 0};
    par_for(n, 512, lam_job, &J);
    par_for(n, 512, dx_job, &J);
    for (int i = 0; i < 3 * n; i++) x[i] += dx[i];
    free(c2);
}

/* XSPH viscosity: blend each velocity toward its kernel-weighted neighbourhood average by c in [0, 1] */
void xsph(int n, const float *x, float *v, double h, double c, int nb, int *cs, int *order, int *pc, float *tmp) {
    int *c2 = pbf_hash(n, x, h, nb, cs, order, pc);
    PBFJob J = {n, x, NULL, v, h, 0, 0, 0, c2 + 1, order, NULL, NULL, NULL, tmp, c};
    par_for(n, 512, xsph_job, &J);
    memcpy(v, tmp, sizeof(float) * 3 * n);
    free(c2);
}

/* all pairs i<j closer than dist (optionally only across different `part` ids when cross != 0) */
int pairs_within(int n, const float *x, const int *part, int cross, double dist, int maxp, int *out, int nb, int *cs,
                 int *order, int *pc) {
    double inv = 1.0 / dist;
    uint32_t mask = (uint32_t)nb - 1;
    build_hash(n, x, inv, nb, cs, order, pc);
    int np = 0;
    double d2max = dist * dist;
    for (int i = 0; i < n; i++) {
        int a = (int)floor(x[3 * i] * inv), b = (int)floor(x[3 * i + 1] * inv), c = (int)floor(x[3 * i + 2] * inv);
        for (int da = -1; da <= 1; da++)
            for (int db = -1; db <= 1; db++)
                for (int dc = -1; dc <= 1; dc++) {
                    uint32_t h = hcell(a + da, b + db, c + dc, mask);
                    for (int s = cs[h]; s < cs[h + 1]; s++) {
                        int j = order[s];
                        if (j <= i) continue;
                        if (cross && part[i] == part[j]) continue;
                        double d0 = x[3 * j] - x[3 * i], d1 = x[3 * j + 1] - x[3 * i + 1], d2 = x[3 * j + 2] - x[3 * i + 2];
                        if (d0 * d0 + d1 * d1 + d2 * d2 >= d2max) continue;
                        if (np >= maxp) return np;
                        out[2 * np] = i; out[2 * np + 1] = j;
                        np++;
                    }
                }
    }
    return np;
}
