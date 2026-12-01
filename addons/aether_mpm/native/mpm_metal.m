/* macOS host: Metal GPU backend (unified memory, shaders compiled at runtime) with the CPU backend as fallback. */

#define MPM_WITH_METAL 1
#include "mpm_cpu.c"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

@interface MPMGpu : NSObject {
  @public
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> clear, p2g, grid, g2p, markers, bclear, bcount, bscan, bscatter;
    id<MTLBuffer> buf[B_COUNT];
    double last_ms;
}
@end
@implementation MPMGpu
@end

#define TG_P2G 128

typedef struct {
    int gpu;
    CpuEngine *cpu;
    void *mtl; /* retained MPMGpu */
    char name[128];
} Engine;

static id<MTLComputePipelineState> pso(MPMGpu *g, id<MTLLibrary> lib, NSString *name, char *err, int errlen) {
    NSError *e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) {
        snprintf(err, errlen, "missing kernel %s", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> p = [g->dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) snprintf(err, errlen, "pipeline %s: %s", name.UTF8String, e.localizedDescription.UTF8String);
    return p;
}

static MPMGpu *gpu_create(const char *msl, char *err, int errlen) {
    @autoreleasepool {
        MPMGpu *g = [MPMGpu new];
        g->dev = MTLCreateSystemDefaultDevice();
        if (!g->dev) {
            snprintf(err, errlen, "no Metal device");
            return nil;
        }
        g->queue = [g->dev newCommandQueue];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opt.mathMode = MTLMathModeFast;
        }
        opt.languageVersion = MTLLanguageVersion3_0;
        NSError *e = nil;
        id<MTLLibrary> lib = [g->dev newLibraryWithSource:[NSString stringWithUTF8String:msl] options:opt error:&e];
        if (!lib) {
            snprintf(err, errlen, "Metal compile failed: %s", e.localizedDescription.UTF8String);
            return nil;
        }
        if (!(g->clear = pso(g, lib, @"clear_grid", err, errlen))) return nil;
        if (!(g->p2g = pso(g, lib, @"p2g", err, errlen))) return nil;
        if (!(g->grid = pso(g, lib, @"grid_update", err, errlen))) return nil;
        if (!(g->g2p = pso(g, lib, @"g2p", err, errlen))) return nil;
        if (!(g->markers = pso(g, lib, @"markers", err, errlen))) return nil;
        if (!(g->bclear = pso(g, lib, @"bin_clear", err, errlen))) return nil;
        if (!(g->bcount = pso(g, lib, @"bin_count", err, errlen))) return nil;
        if (!(g->bscan = pso(g, lib, @"bin_scan", err, errlen))) return nil;
        if (!(g->bscatter = pso(g, lib, @"bin_scatter", err, errlen))) return nil;
        return g;
    }
}

static int gpu_alloc(MPMGpu *g, int np, int nm, int nx, int ny, int nz, int nsdf, int nmat, int ncol) {
    long N = (long)nx * ny * nz, NB = (long)nblocks_axis(nx) * nblocks_axis(ny) * nblocks_axis(nz);
    for (int b = 0; b < B_COUNT; b++) {
        size_t n = buf_bytes(b, np, nm, N, NB, nsdf, nmat, ncol);
        if (n < 64) n = 64;
        if (g->buf[b] && g->buf[b].length >= n) continue;
        g->buf[b] = [g->dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        if (!g->buf[b]) return -1;
        memset(g->buf[b].contents, 0, n);
    }
    return 0;
}

static void dispatch1(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, long n) {
    NSUInteger w = MIN(p.maxTotalThreadsPerThreadgroup, (NSUInteger)256);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
}

static int gpu_run(MPMGpu *g, const StepParams *p, int nsub, float frac0, float dfrac) {
    @autoreleasepool {
        long NB = (long)nblocks_axis(p->nx) * nblocks_axis(p->ny) * nblocks_axis(p->nz);
        uint32_t NBu = (uint32_t)NB;
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        __strong id<MTLBuffer> *b = g->buf;
        StepParams P0 = *p;
        active_box(&P0, b[B_STATS].contents, nsub);
        long NBOX = (long)P0.bn[0] * P0.bn[1] * P0.bn[2];
        P0.fixed = 1;
        float mref = P0.m_ref > 0.0f ? P0.m_ref : 1.0f;
        P0.qm = 16777216.0f / mref;
        P0.qp = 16777216.0f / (mref * fmaxf(P0.dx / fmaxf(P0.dt, 1e-9f), 1e-3f));
        P0.qh = 16777216.0f / (mref * 4.0f);
        for (int k = 0; k < nsub; k++) {
            StepParams P = P0;
            P.frac = frac0 + (k + 1) * dfrac;
            [enc setComputePipelineState:g->clear];
            [enc setBytes:&P length:sizeof(P) atIndex:0];
            [enc setBuffer:b[B_G] offset:0 atIndex:1];
            [enc setBuffer:b[B_H] offset:0 atIndex:2];
            dispatch1(enc, g->clear, NBOX);

            if (P.n_particles > 0) {
                [enc setComputePipelineState:g->bclear];
                [enc setBuffer:b[B_CNT] offset:0 atIndex:0];
                [enc setBytes:&NBu length:4 atIndex:1];
                dispatch1(enc, g->bclear, NB);

                [enc setComputePipelineState:g->bcount];
                [enc setBytes:&P length:sizeof(P) atIndex:0];
                [enc setBuffer:b[B_X] offset:0 atIndex:1];
                [enc setBuffer:b[B_M] offset:0 atIndex:2];
                [enc setBuffer:b[B_CNT] offset:0 atIndex:3];
                [enc setBuffer:b[B_PBLK] offset:0 atIndex:4];
                [enc setBuffer:b[B_PRANK] offset:0 atIndex:5];
                dispatch1(enc, g->bcount, P.n_particles);

                [enc setComputePipelineState:g->bscan];
                [enc setBuffer:b[B_CNT] offset:0 atIndex:0];
                [enc setBuffer:b[B_OFF] offset:0 atIndex:1];
                [enc setBytes:&NBu length:4 atIndex:2];
                NSUInteger sw = MIN(g->bscan.maxTotalThreadsPerThreadgroup, (NSUInteger)1024);
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw, 1, 1)];

                [enc setComputePipelineState:g->bscatter];
                [enc setBytes:&P length:sizeof(P) atIndex:0];
                [enc setBuffer:b[B_PBLK] offset:0 atIndex:1];
                [enc setBuffer:b[B_PRANK] offset:0 atIndex:2];
                [enc setBuffer:b[B_OFF] offset:0 atIndex:3];
                [enc setBuffer:b[B_SORT] offset:0 atIndex:4];
                dispatch1(enc, g->bscatter, P.n_particles);

                [enc setComputePipelineState:g->p2g];
                [enc setBytes:&P length:sizeof(P) atIndex:0];
                [enc setBuffer:b[B_X] offset:0 atIndex:1];
                [enc setBuffer:b[B_V] offset:0 atIndex:2];
                [enc setBuffer:b[B_C] offset:0 atIndex:3];
                [enc setBuffer:b[B_F] offset:0 atIndex:4];
                [enc setBuffer:b[B_S] offset:0 atIndex:5];
                [enc setBuffer:b[B_M] offset:0 atIndex:6];
                [enc setBuffer:b[B_MATS] offset:0 atIndex:7];
                [enc setBuffer:b[B_G] offset:0 atIndex:8];
                [enc setBuffer:b[B_H] offset:0 atIndex:9];
                [enc setBuffer:b[B_OFF] offset:0 atIndex:10];
                [enc setBuffer:b[B_SORT] offset:0 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)NB, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_P2G, 1, 1)];
            }

            [enc setComputePipelineState:g->grid];
            [enc setBytes:&P length:sizeof(P) atIndex:0];
            [enc setBuffer:b[B_G] offset:0 atIndex:1];
            [enc setBuffer:b[B_H] offset:0 atIndex:2];
            [enc setBuffer:b[B_COLS] offset:0 atIndex:3];
            [enc setBuffer:b[B_SDF] offset:0 atIndex:4];
            dispatch1(enc, g->grid, NBOX);

            [enc setComputePipelineState:g->g2p];
            [enc setBytes:&P length:sizeof(P) atIndex:0];
            [enc setBuffer:b[B_X] offset:0 atIndex:1];
            [enc setBuffer:b[B_V] offset:0 atIndex:2];
            [enc setBuffer:b[B_C] offset:0 atIndex:3];
            [enc setBuffer:b[B_F] offset:0 atIndex:4];
            [enc setBuffer:b[B_S] offset:0 atIndex:5];
            [enc setBuffer:b[B_M] offset:0 atIndex:6];
            [enc setBuffer:b[B_MATS] offset:0 atIndex:7];
            [enc setBuffer:b[B_G] offset:0 atIndex:8];
            [enc setBuffer:b[B_H] offset:0 atIndex:9];
            [enc setBuffer:b[B_COLS] offset:0 atIndex:10];
            [enc setBuffer:b[B_SDF] offset:0 atIndex:11];
            [enc setBuffer:b[B_STATS] offset:0 atIndex:12];
            if (P.n_particles > 0) dispatch1(enc, g->g2p, P.n_particles);

            if (P.n_markers > 0) {
                [enc setComputePipelineState:g->markers];
                [enc setBytes:&P length:sizeof(P) atIndex:0];
                [enc setBuffer:b[B_MX] offset:0 atIndex:1];
                [enc setBuffer:b[B_G] offset:0 atIndex:2];
                [enc setBuffer:b[B_COLS] offset:0 atIndex:3];
                [enc setBuffer:b[B_STATS] offset:0 atIndex:4];
                [enc setBuffer:b[B_SDF] offset:0 atIndex:5];
                dispatch1(enc, g->markers, P.n_markers);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return -2;
        g->last_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        return 0;
    }
}

EXPORT void *mpm_create(int want_gpu, const char *msl, char *err, int errlen) {
    Engine *e = (Engine *)calloc(1, sizeof(Engine));
    if (want_gpu && msl) {
        MPMGpu *g = gpu_create(msl, err, errlen);
        if (g) {
            e->gpu = 1;
            e->mtl = (__bridge_retained void *)g;
            snprintf(e->name, sizeof(e->name), "%s", g->dev.name.UTF8String);
            return e;
        }
    }
    e->cpu = cpu_create();
    snprintf(e->name, sizeof(e->name), "CPU");
    return e;
}

EXPORT int mpm_backend(void *h) { return ((Engine *)h)->gpu; }
EXPORT const char *mpm_device(void *h) { return ((Engine *)h)->name; }

EXPORT int mpm_alloc(void *h, int np, int nm, int nx, int ny, int nz, int nsdf, int nmat, int ncol) {
    Engine *e = (Engine *)h;
    if (e->gpu) return gpu_alloc((__bridge MPMGpu *)e->mtl, np, nm, nx, ny, nz, nsdf, nmat, ncol);
    return cpu_alloc(e->cpu, np, nm, nx, ny, nz, nsdf, nmat, ncol);
}

EXPORT void *mpm_ptr(void *h, int which) {
    Engine *e = (Engine *)h;
    if (e->gpu) return ((__bridge MPMGpu *)e->mtl)->buf[which].contents;
    return e->cpu->buf[which];
}

EXPORT int mpm_run(void *h, const StepParams *p, int nsub, float frac0, float dfrac) {
    Engine *e = (Engine *)h;
    if (e->gpu) return gpu_run((__bridge MPMGpu *)e->mtl, p, nsub, frac0, dfrac);
    return cpu_run(e->cpu, p, nsub, frac0, dfrac);
}

EXPORT double mpm_last_ms(void *h) {
    Engine *e = (Engine *)h;
    return e->gpu ? ((__bridge MPMGpu *)e->mtl)->last_ms : e->cpu->last_ms;
}

EXPORT void mpm_destroy(void *h) {
    Engine *e = (Engine *)h;
    if (e->gpu) {
        CFRelease(e->mtl);
    } else if (e->cpu) {
        cpu_destroy(e->cpu);
    }
    free(e);
}

EXPORT int mpm_sizes(int *out) {
    out[0] = sizeof(MatParams);
    out[1] = sizeof(ColliderDesc);
    out[2] = sizeof(StepParams);
    return 3;
}
