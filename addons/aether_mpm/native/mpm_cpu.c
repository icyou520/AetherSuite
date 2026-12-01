/* CPU backend: the shared MPM kernels run on every core (Grand Central Dispatch on macOS, serial elsewhere).
 * Built alone on platforms without Metal; on macOS mpm_metal.m includes this file and picks a backend. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mpm_common.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum { B_X, B_V, B_C, B_F, B_S, B_M, B_MX, B_G, B_H, B_SDF, B_MATS, B_COLS, B_STATS, B_CNT, B_OFF, B_PBLK, B_PRANK,
       B_SORT, B_COUNT };

typedef struct {
    void *buf[B_COUNT];
    size_t len[B_COUNT];
    int np, nm, nx, ny, nz;
    double last_ms;
} CpuEngine;

static size_t buf_bytes(int which, int np, int nm, long N, long NB, int nsdf, int nmat, int ncol) {
    switch (which) {
    case B_CNT: return (size_t)NB * 4;
    case B_OFF: return (size_t)(NB + 1) * 4;
    case B_PBLK: case B_PRANK: case B_SORT: return (size_t)np * 4;
    case B_X: case B_V: case B_S: return (size_t)np * 16;
    case B_C: case B_F: return (size_t)np * 36;
    case B_M: return (size_t)np * 4;
    case B_MX: return (size_t)nm * 16;
    case B_G: return (size_t)N * 16;
    case B_H: return (size_t)N * 4;
    case B_SDF: return (size_t)nsdf * 4;
    case B_MATS: return (size_t)nmat * sizeof(MatParams);
    case B_COLS: return (size_t)ncol * sizeof(ColliderDesc);
    default: return 64;
    }
}

/* Nodes the coming nsub substeps can touch: last run's occupied cells grown by the farthest a particle can travel
   (speed is clamped to vmax; colliders may push about a cell per substep more). The full grid when stats were
   invalidated (first run, particles added or moved from outside). Resets the stats for this run. */
static void active_box(StepParams *P, uint32_t *stats, int nsub) {
    int dims[3] = {P->nx, P->ny, P->nz};
    int valid = stats[1] <= stats[4] && stats[2] <= stats[5] && stats[3] <= stats[6];
    float reach = (float)nsub * (P->vmax * P->dt * P->inv_dx + (P->n_colliders > 0 ? 1.0f : 0.0f));
    int m = 4 + (int)ceilf(reach);
    for (int a = 0; a < 3; a++) {
        int lo = 0, hi = dims[a] - 1;
        if (valid) {
            long l = (long)stats[1 + a] - m, h = (long)stats[4 + a] + 2 + m;
            lo = l < 0 ? 0 : (int)l;
            hi = h > dims[a] - 1 ? dims[a] - 1 : (int)h;
        }
        P->blo[a] = lo;
        P->bn[a] = hi - lo + 1;
    }
    stats[0] = 0;
    stats[1] = stats[2] = stats[3] = 0xFFFFFFFFu;
    stats[4] = stats[5] = stats[6] = 0;
}

static CpuEngine *cpu_create(void) { return (CpuEngine *)calloc(1, sizeof(CpuEngine)); }

static int cpu_alloc(CpuEngine *e, int np, int nm, int nx, int ny, int nz, int nsdf, int nmat, int ncol) {
    long N = (long)nx * ny * nz, NB = (long)nblocks_axis(nx) * nblocks_axis(ny) * nblocks_axis(nz);
    for (int b = 0; b < B_COUNT; b++) {
        size_t n = buf_bytes(b, np, nm, N, NB, nsdf, nmat, ncol);
        if (n < 64) n = 64;
        if (e->buf[b] && e->len[b] >= n && b != B_G && b != B_H) continue;
        free(e->buf[b]);
        e->buf[b] = calloc(1, n);
        if (!e->buf[b]) return -1;
        e->len[b] = n;
    }
    e->np = np; e->nm = nm; e->nx = nx; e->ny = ny; e->nz = nz;
    return 0;
}

static void cpu_destroy(CpuEngine *e) {
    for (int b = 0; b < B_COUNT; b++) free(e->buf[b]);
    free(e);
}

typedef struct {
    CpuEngine *e;
    const StepParams *P;
    int stage;
    long n;
} Job;

#define CHUNK 2048

static void run_chunk(void *ctx, size_t c) {
    Job *j = (Job *)ctx;
    CpuEngine *e = j->e;
    const StepParams *P = j->P;
    long a = (long)c * CHUNK, b = a + CHUNK;
    if (b > j->n) b = j->n;
    float *X = e->buf[B_X], *V = e->buf[B_V], *C = e->buf[B_C], *F = e->buf[B_F], *S = e->buf[B_S];
    int *M = e->buf[B_M];
    float *G = e->buf[B_G], *H = e->buf[B_H], *MX = e->buf[B_MX], *SDF = e->buf[B_SDF];
    const MatParams *mats = e->buf[B_MATS];
    const ColliderDesc *cols = e->buf[B_COLS];
    uint32_t *stats = e->buf[B_STATS];
    u32 lo[3] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}, hi[3] = {0, 0, 0};
    float top = 0.0f;
    int any = 0;
    for (long i = a; i < b; i++) {
        float sp = 0.0f;
        V3 x;
        int ok = 0;
        switch (j->stage) {
        case 0: k_p2g((u32)i, P, X, V, C, F, S, M, mats, G, H); break;
        case 1: k_grid(box_node(P, (u32)i), P, G, H, cols, SDF); break;
        case 2: ok = k_g2p((u32)i, P, X, V, C, F, S, M, mats, G, H, cols, SDF, &sp, &x); break;
        case 3: ok = k_markers((u32)i, P, MX, G, cols, SDF, &x); break;
        }
        if (ok) {
            float xs[3] = {x.x, x.y, x.z};
            for (int k = 0; k < 3; k++) {
                u32 c = cell_of(P, xs[k], k);
                if (c < lo[k]) lo[k] = c;
                if (c > hi[k]) hi[k] = c;
            }
            if (sp > top) top = sp;
            any = 1;
        }
    }
    if (any) {
        for (int k = 0; k < 3; k++) {
            atomic_minu(&stats[1 + k], lo[k]);
            atomic_maxu(&stats[4 + k], hi[k]);
        }
        atomic_maxu(&stats[0], f2u(top));
    }
}

static void parallel(Job *j) {
    size_t chunks = (size_t)((j->n + CHUNK - 1) / CHUNK);
    if (!chunks) return;
#ifdef __APPLE__
    dispatch_apply_f(chunks, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), j, run_chunk);
#else
    for (size_t c = 0; c < chunks; c++) run_chunk(j, c);
#endif
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static int cpu_run(CpuEngine *e, const StepParams *p, int nsub, float frac0, float dfrac) {
    double t0 = now_ms();
    StepParams P0 = *p;
    active_box(&P0, e->buf[B_STATS], nsub);
    long nb = (long)P0.bn[0] * P0.bn[1] * P0.bn[2];
    float *G = e->buf[B_G], *H = e->buf[B_H];
    for (int k = 0; k < nsub; k++) {
        StepParams P = P0;
        P.fixed = 0;
        P.frac = frac0 + (k + 1) * dfrac;
        for (int z = 0; z < P.bn[2]; z++)
            for (int y = 0; y < P.bn[1]; y++) {
                long g = gidx(&P, P.blo[0], P.blo[1] + y, P.blo[2] + z);
                memset(G + g * 4, 0, (size_t)P.bn[0] * 16);
                memset(H + g, 0, (size_t)P.bn[0] * 4);
            }
        Job j = {e, &P, 0, P.n_particles};
        parallel(&j);
        j.stage = 1; j.n = nb;
        parallel(&j);
        j.stage = 2; j.n = P.n_particles;
        parallel(&j);
        if (P.n_markers > 0) {
            j.stage = 3; j.n = P.n_markers;
            parallel(&j);
        }
    }
    e->last_ms = now_ms() - t0;
    return 0;
}

#ifndef MPM_WITH_METAL
EXPORT void *mpm_create(int want_gpu, const char *msl, char *err, int errlen) {
    (void)want_gpu; (void)msl; (void)err; (void)errlen;
    return cpu_create();
}
EXPORT int mpm_backend(void *h) { (void)h; return 0; }
EXPORT const char *mpm_device(void *h) { (void)h; return "CPU"; }
EXPORT int mpm_alloc(void *h, int np, int nm, int nx, int ny, int nz, int nsdf, int nmat, int ncol) {
    return cpu_alloc((CpuEngine *)h, np, nm, nx, ny, nz, nsdf, nmat, ncol);
}
EXPORT void *mpm_ptr(void *h, int which) { return ((CpuEngine *)h)->buf[which]; }
EXPORT int mpm_run(void *h, const StepParams *p, int nsub, float frac0, float dfrac) {
    return cpu_run((CpuEngine *)h, p, nsub, frac0, dfrac);
}
EXPORT double mpm_last_ms(void *h) { return ((CpuEngine *)h)->last_ms; }
EXPORT void mpm_destroy(void *h) { cpu_destroy((CpuEngine *)h); }
EXPORT int mpm_sizes(int *out) { out[0] = sizeof(MatParams); out[1] = sizeof(ColliderDesc); out[2] = sizeof(StepParams); return 3; }
#endif
