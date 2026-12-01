// Aether Smoke — Native Apple Metal GPU 3D Fluid & Sparse-Tile Solver Host Library
// Exposes a zero-copy Unified Memory C ABI callable directly from Blender Python (ctypes).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>

struct SimParams {
    int32_t nx, ny, nz;
    float dt;
    float voxel_size;
    float time;

    float buoyancy;
    float smoke_weight;
    float vorticity;
    float curl_strength;
    float curl_scale;
    float curl_speed;

    // Multi-Scale Fluid Micro-Solvers
    float disturbance;
    float disturb_scale;
    float shredding;
    float wisp_sharpen;
    float turb_cool_boost;

    float density_dissolve;
    float temp_cooling;
    float fuel_burn_rate;
    float flame_decay;
    float heat_release;
    float soot_yield;
    float expansion;
    float vel_damping;

    float wind_x, wind_y, wind_z;
    float wind_gust;

    int32_t closed_floor;
    int32_t closed_walls;

    float sor_omega;
    int32_t rb_parity;
    int32_t tx_cnt, ty_cnt, tz_cnt;
};

struct EmitterData {
    float cx, cy, cz;
    float rx, ry, rz;
    float vx, vy, vz;
    float radial_vel;
    float density;
    float temperature;
    float fuel;
    float noise_amp;
    float noise_scale;
    int32_t shape;
};

struct alignas(16) ColliderInfo {
    int32_t tri_start;
    int32_t tri_count;
    int32_t is_closed;
    float thickness;

    float vel_scale;
    float pad0, pad1, pad2;

    float aabb_min[4];
    float aabb_max[4];
    float cur_to_prev[16];
};

struct alignas(16) TriData {
    float v0[4];
    float v1[4];
    float v2[4];
};

struct alignas(16) VoxParams {
    int32_t nx, ny, nz;
    int32_t num_colliders;
    float ox, oy, oz;
    float voxel_size;
    float dt_frame;
    float max_speed;
    float pad0, pad1;
};

struct AetherSim {
    int32_t nx, ny, nz;
    int32_t tx_cnt, ty_cnt, tz_cnt;
    size_t count;
    size_t tile_count;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;

    id<MTLComputePipelineState> p_mark_tiles;
    id<MTLComputePipelineState> p_dilate_tiles;
    id<MTLComputePipelineState> p_voxelize;
    id<MTLComputePipelineState> p_inject;
    id<MTLComputePipelineState> p_forces;
    id<MTLComputePipelineState> p_disturb_shred;
    id<MTLComputePipelineState> p_vort_calc;
    id<MTLComputePipelineState> p_vort_apply;
    id<MTLComputePipelineState> p_div;
    id<MTLComputePipelineState> p_sor;
    id<MTLComputePipelineState> p_project;
    id<MTLComputePipelineState> p_adv_sl;
    id<MTLComputePipelineState> p_adv_mc;

    // Unified-memory GPU/CPU shared buffers (zero-copy on Apple Silicon!)
    id<MTLBuffer> vx, vy, vz;
    id<MTLBuffer> vx_tmp, vy_tmp, vz_tmp;
    id<MTLBuffer> density, temp, fuel, flame;
    id<MTLBuffer> tmp_a, tmp_b;
    id<MTLBuffer> vort_x, vort_y, vort_z, vort_mag;
    id<MTLBuffer> div_buf, exp_div, pressure;
    id<MTLBuffer> solid;
    id<MTLBuffer> solid_vx, solid_vy, solid_vz;
    id<MTLBuffer> tile_raw, tile_active;
    id<MTLBuffer> emitters;
    id<MTLBuffer> src_mask;
    int32_t use_mask;
    id<MTLBuffer> colliders_buf;
    id<MTLBuffer> tris_buf;
    size_t colliders_cap;
    size_t tris_cap;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSString* fnName = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
        fprintf(stderr, "[AetherMetal] Missing kernel function: %s\n", name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[AetherMetal] Failed PSO %s: %s\n", name, [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static inline void dispatch3d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                              int32_t nx, int32_t ny, int32_t nz) {
    [enc setComputePipelineState:pso];
    MTLSize tg = MTLSizeMake(8, 8, 4);
    MTLSize grid = MTLSizeMake((NSUInteger)nx, (NSUInteger)ny, (NSUInteger)nz);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

static inline void dispatch_groups3d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                     int32_t tx, int32_t ty, int32_t tz) {
    [enc setComputePipelineState:pso];
    MTLSize tg = MTLSizeMake(8, 8, 4);
    MTLSize groups = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

static void encode_advect_maccormack(
    id<MTLComputeCommandEncoder> enc,
    AetherSim* sim,
    id<MTLBuffer> src,
    id<MTLBuffer> dst,
    id<MTLBuffer> vx, id<MTLBuffer> vy, id<MTLBuffer> vz,
    const SimParams& P,
    int32_t clamp_nonneg)
{
    float sign_fwd = +1.0f;
    float sign_bwd = -1.0f;

    // 1) Forward SL -> tmp_a
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:sim->tmp_a offset:0 atIndex:1];
    [enc setBuffer:vx offset:0 atIndex:2];
    [enc setBuffer:vy offset:0 atIndex:3];
    [enc setBuffer:vz offset:0 atIndex:4];
    [enc setBuffer:sim->solid offset:0 atIndex:5];
    [enc setBuffer:sim->tile_active offset:0 atIndex:6];
    [enc setBytes:&P length:sizeof(SimParams) atIndex:7];
    [enc setBytes:&sign_fwd length:sizeof(float) atIndex:8];
    dispatch3d(enc, sim->p_adv_sl, sim->nx, sim->ny, sim->nz);

    // 2) Backward SL (tmp_a -> tmp_b)
    [enc setBuffer:sim->tmp_a offset:0 atIndex:0];
    [enc setBuffer:sim->tmp_b offset:0 atIndex:1];
    [enc setBuffer:vx offset:0 atIndex:2];
    [enc setBuffer:vy offset:0 atIndex:3];
    [enc setBuffer:vz offset:0 atIndex:4];
    [enc setBuffer:sim->solid offset:0 atIndex:5];
    [enc setBuffer:sim->tile_active offset:0 atIndex:6];
    [enc setBytes:&P length:sizeof(SimParams) atIndex:7];
    [enc setBytes:&sign_bwd length:sizeof(float) atIndex:8];
    dispatch3d(enc, sim->p_adv_sl, sim->nx, sim->ny, sim->nz);

    // 3) MacCormack error correction + min/max limiter -> dst
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:sim->tmp_a offset:0 atIndex:1];
    [enc setBuffer:sim->tmp_b offset:0 atIndex:2];
    [enc setBuffer:dst offset:0 atIndex:3];
    [enc setBuffer:vx offset:0 atIndex:4];
    [enc setBuffer:vy offset:0 atIndex:5];
    [enc setBuffer:vz offset:0 atIndex:6];
    [enc setBuffer:sim->solid offset:0 atIndex:7];
    [enc setBuffer:sim->tile_active offset:0 atIndex:8];
    [enc setBytes:&P length:sizeof(SimParams) atIndex:9];
    [enc setBytes:&clamp_nonneg length:sizeof(int32_t) atIndex:10];
    dispatch3d(enc, sim->p_adv_mc, sim->nx, sim->ny, sim->nz);
}

extern "C" {

static std::string g_dev_name;

const char* aether_device_name() {
    @autoreleasepool {
        if (g_dev_name.empty()) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            g_dev_name = dev ? std::string([[dev name] UTF8String]) : "Unavailable";
        }
        return g_dev_name.c_str();
    }
}

void* aether_create(int32_t nx, int32_t ny, int32_t nz, const char* shader_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[AetherMetal] No Metal GPU device found.\n");
            return nullptr;
        }
        NSError* err = nil;
        NSString* path = [NSString stringWithUTF8String:shader_path];
        id<MTLLibrary> lib = nil;
        if ([path hasSuffix:@".metallib"]) {
            NSURL* url = [NSURL fileURLWithPath:path];
            lib = [dev newLibraryWithURL:url error:&err];
        } else {
            NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
            if (!src) {
                fprintf(stderr, "[AetherMetal] Could not read shader %s: %s\n",
                        shader_path, [[err localizedDescription] UTF8String]);
                return nullptr;
            }
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) {
            fprintf(stderr, "[AetherMetal] Shader compile error: %s\n",
                    [[err localizedDescription] UTF8String]);
            return nullptr;
        }

        AetherSim* s = new AetherSim();
        s->nx = nx; s->ny = ny; s->nz = nz;
        s->tx_cnt = (nx + 7) / 8;
        s->ty_cnt = (ny + 7) / 8;
        s->tz_cnt = (nz + 3) / 4;
        s->count = (size_t)nx * (size_t)ny * (size_t)nz;
        s->tile_count = (size_t)s->tx_cnt * (size_t)s->ty_cnt * (size_t)s->tz_cnt;
        s->device = dev;
        s->queue = [dev newCommandQueue];
        s->library = lib;

        s->p_mark_tiles   = make_pso(dev, lib, "k_mark_active_tiles");
        s->p_dilate_tiles = make_pso(dev, lib, "k_dilate_active_tiles");
        s->p_voxelize     = make_pso(dev, lib, "k_voxelize_colliders");
        s->p_inject       = make_pso(dev, lib, "k_inject_sources");
        s->p_forces       = make_pso(dev, lib, "k_forces_and_combustion");
        s->p_disturb_shred= make_pso(dev, lib, "k_disturbance_and_shred");
        s->p_vort_calc    = make_pso(dev, lib, "k_compute_vorticity");
        s->p_vort_apply   = make_pso(dev, lib, "k_apply_vorticity");
        s->p_div          = make_pso(dev, lib, "k_compute_divergence");
        s->p_sor          = make_pso(dev, lib, "k_pressure_rb_sor");
        s->p_project      = make_pso(dev, lib, "k_project_velocity");
        s->p_adv_sl       = make_pso(dev, lib, "k_advect_sl");
        s->p_adv_mc       = make_pso(dev, lib, "k_advect_maccormack");

        if (!s->p_mark_tiles || !s->p_dilate_tiles || !s->p_voxelize || !s->p_inject ||
            !s->p_forces || !s->p_disturb_shred || !s->p_vort_calc || !s->p_vort_apply ||
            !s->p_div || !s->p_sor || !s->p_project || !s->p_adv_sl || !s->p_adv_mc) {
            delete s;
            return nullptr;
        }

        const size_t fbytes = s->count * sizeof(float);
        MTLResourceOptions shared = MTLResourceStorageModeShared;

        auto alloc_zero = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:shared];
            memset([b contents], 0, std::max<size_t>(bytes, 16));
            return b;
        };

        s->vx       = alloc_zero(fbytes);
        s->vy       = alloc_zero(fbytes);
        s->vz       = alloc_zero(fbytes);
        s->vx_tmp   = alloc_zero(fbytes);
        s->vy_tmp   = alloc_zero(fbytes);
        s->vz_tmp   = alloc_zero(fbytes);
        s->density  = alloc_zero(fbytes);
        s->temp     = alloc_zero(fbytes);
        s->fuel     = alloc_zero(fbytes);
        s->flame    = alloc_zero(fbytes);
        s->tmp_a    = alloc_zero(fbytes);
        s->tmp_b    = alloc_zero(fbytes);
        s->vort_x   = alloc_zero(fbytes);
        s->vort_y   = alloc_zero(fbytes);
        s->vort_z   = alloc_zero(fbytes);
        s->vort_mag = alloc_zero(fbytes);
        s->div_buf  = alloc_zero(fbytes);
        s->exp_div  = alloc_zero(fbytes);
        s->pressure = alloc_zero(fbytes);
        s->solid    = alloc_zero(s->count * sizeof(uint8_t));
        s->solid_vx = alloc_zero(fbytes);
        s->solid_vy = alloc_zero(fbytes);
        s->solid_vz = alloc_zero(fbytes);
        s->tile_raw    = alloc_zero(s->tile_count * sizeof(uint8_t));
        s->tile_active = alloc_zero(s->tile_count * sizeof(uint8_t));
        s->emitters = alloc_zero(64 * sizeof(EmitterData));
        s->src_mask = alloc_zero(fbytes);
        s->use_mask = 0;
        s->colliders_cap = 32;
        s->tris_cap = 4096;
        s->colliders_buf = alloc_zero(s->colliders_cap * sizeof(ColliderInfo));
        s->tris_buf      = alloc_zero(s->tris_cap * sizeof(TriData));

        return (void*)s;
    }
}

void aether_reset(void* handle) {
    if (!handle) return;
    AetherSim* s = (AetherSim*)handle;
    const size_t fbytes = s->count * sizeof(float);
    memset([s->vx contents], 0, fbytes);
    memset([s->vy contents], 0, fbytes);
    memset([s->vz contents], 0, fbytes);
    memset([s->density contents], 0, fbytes);
    memset([s->temp contents], 0, fbytes);
    memset([s->fuel contents], 0, fbytes);
    memset([s->flame contents], 0, fbytes);
    memset([s->pressure contents], 0, fbytes);
}

void aether_set_solid(void* handle, const uint8_t* solid_mask) {
    if (!handle || !solid_mask) return;
    AetherSim* s = (AetherSim*)handle;
    memcpy([s->solid contents], solid_mask, s->count * sizeof(uint8_t));
    const size_t fbytes = s->count * sizeof(float);
    memset([s->solid_vx contents], 0, fbytes);
    memset([s->solid_vy contents], 0, fbytes);
    memset([s->solid_vz contents], 0, fbytes);
}

// Per-voxel 0..1 emission weight that replaces the emitter shape falloff; NULL restores shape emitters.
void aether_set_source_mask(void* handle, const float* mask) {
    if (!handle) return;
    AetherSim* s = (AetherSim*)handle;
    if (!mask) {
        s->use_mask = 0;
        return;
    }
    memcpy([s->src_mask contents], mask, s->count * sizeof(float));
    s->use_mask = 1;
}

void aether_voxelize_colliders(
    void* handle,
    const ColliderInfo* colliders_in, int32_t num_colliders,
    const TriData* tris_in, int32_t num_tris,
    float ox, float oy, float oz, float voxel_size, float dt_frame)
{
    if (!handle) return;
    @autoreleasepool {
        AetherSim* s = (AetherSim*)handle;
        if (num_colliders <= 0 || !colliders_in || num_tris <= 0 || !tris_in) {
            memset([s->solid contents], 0, s->count * sizeof(uint8_t));
            const size_t fbytes = s->count * sizeof(float);
            memset([s->solid_vx contents], 0, fbytes);
            memset([s->solid_vy contents], 0, fbytes);
            memset([s->solid_vz contents], 0, fbytes);
            return;
        }

        if ((size_t)num_colliders > s->colliders_cap) {
            s->colliders_cap = std::max<size_t>((size_t)num_colliders, s->colliders_cap * 2);
            s->colliders_buf = [s->device newBufferWithLength:s->colliders_cap * sizeof(ColliderInfo)
                                                      options:MTLResourceStorageModeShared];
        }
        if ((size_t)num_tris > s->tris_cap) {
            s->tris_cap = std::max<size_t>((size_t)num_tris, s->tris_cap * 2);
            s->tris_buf = [s->device newBufferWithLength:s->tris_cap * sizeof(TriData)
                                                 options:MTLResourceStorageModeShared];
        }

        memcpy([s->colliders_buf contents], colliders_in, (size_t)num_colliders * sizeof(ColliderInfo));
        memcpy([s->tris_buf contents], tris_in, (size_t)num_tris * sizeof(TriData));

        VoxParams V = {};
        V.nx = s->nx; V.ny = s->ny; V.nz = s->nz;
        V.num_colliders = num_colliders;
        V.ox = ox; V.oy = oy; V.oz = oz;
        V.voxel_size = voxel_size;
        V.dt_frame = (dt_frame > 1e-4f) ? dt_frame : (1.0f / 24.0f);
        V.max_speed = float(std::max(s->nx, std::max(s->ny, s->nz))) * 1.6f;

        id<MTLCommandBuffer> cmd = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:s->solid offset:0 atIndex:0];
        [enc setBuffer:s->solid_vx offset:0 atIndex:1];
        [enc setBuffer:s->solid_vy offset:0 atIndex:2];
        [enc setBuffer:s->solid_vz offset:0 atIndex:3];
        [enc setBuffer:s->colliders_buf offset:0 atIndex:4];
        [enc setBuffer:s->tris_buf offset:0 atIndex:5];
        [enc setBytes:&V length:sizeof(VoxParams) atIndex:6];
        dispatch3d(enc, s->p_voxelize, s->nx, s->ny, s->nz);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}

void aether_step(void* handle, const SimParams* params_in,
                 const EmitterData* emitters_in, int32_t num_emitters,
                 int32_t pressure_iters, int32_t substeps) {
    if (!handle || !params_in) return;
    @autoreleasepool {
        AetherSim* s = (AetherSim*)handle;
        int32_t n_sub = (substeps < 1) ? 1 : substeps;
        int32_t n_em = (num_emitters < 0) ? 0 : (num_emitters > 64 ? 64 : num_emitters);
        if (n_em > 0 && emitters_in) {
            memcpy([s->emitters contents], emitters_in, (size_t)n_em * sizeof(EmitterData));
        }

        SimParams P = *params_in;
        P.nx = s->nx; P.ny = s->ny; P.nz = s->nz;
        P.tx_cnt = s->tx_cnt; P.ty_cnt = s->ty_cnt; P.tz_cnt = s->tz_cnt;
        float sub_dt = P.dt / float(n_sub);
        P.dt = sub_dt;

        id<MTLCommandBuffer> cmd = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        for (int32_t sub = 0; sub < n_sub; ++sub) {
            // 1. Inject emitter sources first (populates new active tiles!)
            if (n_em > 0) {
                [enc setBuffer:s->vx offset:0 atIndex:0];
                [enc setBuffer:s->vy offset:0 atIndex:1];
                [enc setBuffer:s->vz offset:0 atIndex:2];
                [enc setBuffer:s->density offset:0 atIndex:3];
                [enc setBuffer:s->temp offset:0 atIndex:4];
                [enc setBuffer:s->fuel offset:0 atIndex:5];
                [enc setBuffer:s->solid offset:0 atIndex:6];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:7];
                [enc setBuffer:s->emitters offset:0 atIndex:8];
                [enc setBytes:&n_em length:sizeof(int32_t) atIndex:9];
                [enc setBuffer:s->src_mask offset:0 atIndex:10];
                [enc setBytes:&s->use_mask length:sizeof(int32_t) atIndex:11];
                dispatch3d(enc, s->p_inject, s->nx, s->ny, s->nz);
            }

            // 1B. Sparse Active-Tile Detection + 1-Tile Halo Dilation (skips empty domain regions!)
            [enc setBuffer:s->density offset:0 atIndex:0];
            [enc setBuffer:s->temp offset:0 atIndex:1];
            [enc setBuffer:s->fuel offset:0 atIndex:2];
            [enc setBuffer:s->flame offset:0 atIndex:3];
            [enc setBuffer:s->vx offset:0 atIndex:4];
            [enc setBuffer:s->vy offset:0 atIndex:5];
            [enc setBuffer:s->vz offset:0 atIndex:6];
            [enc setBuffer:s->solid offset:0 atIndex:7];
            [enc setBuffer:s->tile_raw offset:0 atIndex:8];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:9];
            dispatch_groups3d(enc, s->p_mark_tiles, s->tx_cnt, s->ty_cnt, s->tz_cnt);

            [enc setBuffer:s->tile_raw offset:0 atIndex:0];
            [enc setBuffer:s->tile_active offset:0 atIndex:1];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:2];
            dispatch3d(enc, s->p_dilate_tiles, s->tx_cnt, s->ty_cnt, s->tz_cnt);

            // 2. Combustion, Buoyancy, Wind, Macro Turbulence (Cooling Modulation) & Wisp Dissipation
            [enc setBuffer:s->vx offset:0 atIndex:0];
            [enc setBuffer:s->vy offset:0 atIndex:1];
            [enc setBuffer:s->vz offset:0 atIndex:2];
            [enc setBuffer:s->density offset:0 atIndex:3];
            [enc setBuffer:s->temp offset:0 atIndex:4];
            [enc setBuffer:s->fuel offset:0 atIndex:5];
            [enc setBuffer:s->flame offset:0 atIndex:6];
            [enc setBuffer:s->exp_div offset:0 atIndex:7];
            [enc setBuffer:s->solid offset:0 atIndex:8];
            [enc setBuffer:s->solid_vx offset:0 atIndex:9];
            [enc setBuffer:s->solid_vy offset:0 atIndex:10];
            [enc setBuffer:s->solid_vz offset:0 atIndex:11];
            [enc setBuffer:s->tile_active offset:0 atIndex:12];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:13];
            dispatch3d(enc, s->p_forces, s->nx, s->ny, s->nz);

            // 2B. Multi-Scale Fluid Micro-Solvers: Surface Disturbance (|grad d|) + Thermal Shredding (grad T)
            if (P.disturbance > 1e-4f || P.shredding > 1e-4f) {
                [enc setBuffer:s->vx offset:0 atIndex:0];
                [enc setBuffer:s->vy offset:0 atIndex:1];
                [enc setBuffer:s->vz offset:0 atIndex:2];
                [enc setBuffer:s->density offset:0 atIndex:3];
                [enc setBuffer:s->temp offset:0 atIndex:4];
                [enc setBuffer:s->flame offset:0 atIndex:5];
                [enc setBuffer:s->solid offset:0 atIndex:6];
                [enc setBuffer:s->tile_active offset:0 atIndex:7];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:8];
                dispatch3d(enc, s->p_disturb_shred, s->nx, s->ny, s->nz);
            }

            // 3. Speed-Adaptive Fedkiw Vorticity Confinement
            if (P.vorticity > 1e-4f) {
                [enc setBuffer:s->vx offset:0 atIndex:0];
                [enc setBuffer:s->vy offset:0 atIndex:1];
                [enc setBuffer:s->vz offset:0 atIndex:2];
                [enc setBuffer:s->vort_x offset:0 atIndex:3];
                [enc setBuffer:s->vort_y offset:0 atIndex:4];
                [enc setBuffer:s->vort_z offset:0 atIndex:5];
                [enc setBuffer:s->vort_mag offset:0 atIndex:6];
                [enc setBuffer:s->tile_active offset:0 atIndex:7];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:8];
                dispatch3d(enc, s->p_vort_calc, s->nx, s->ny, s->nz);

                [enc setBuffer:s->vx offset:0 atIndex:0];
                [enc setBuffer:s->vy offset:0 atIndex:1];
                [enc setBuffer:s->vz offset:0 atIndex:2];
                [enc setBuffer:s->vort_x offset:0 atIndex:3];
                [enc setBuffer:s->vort_y offset:0 atIndex:4];
                [enc setBuffer:s->vort_z offset:0 atIndex:5];
                [enc setBuffer:s->vort_mag offset:0 atIndex:6];
                [enc setBuffer:s->density offset:0 atIndex:7];
                [enc setBuffer:s->flame offset:0 atIndex:8];
                [enc setBuffer:s->solid offset:0 atIndex:9];
                [enc setBuffer:s->tile_active offset:0 atIndex:10];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:11];
                dispatch3d(enc, s->p_vort_apply, s->nx, s->ny, s->nz);
            }

            // 4. Sparse Pressure Projection (Red-Black SOR)
            [enc setBuffer:s->vx offset:0 atIndex:0];
            [enc setBuffer:s->vy offset:0 atIndex:1];
            [enc setBuffer:s->vz offset:0 atIndex:2];
            [enc setBuffer:s->exp_div offset:0 atIndex:3];
            [enc setBuffer:s->solid offset:0 atIndex:4];
            [enc setBuffer:s->solid_vx offset:0 atIndex:5];
            [enc setBuffer:s->solid_vy offset:0 atIndex:6];
            [enc setBuffer:s->solid_vz offset:0 atIndex:7];
            [enc setBuffer:s->div_buf offset:0 atIndex:8];
            [enc setBuffer:s->pressure offset:0 atIndex:9];
            [enc setBuffer:s->tile_active offset:0 atIndex:10];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:11];
            dispatch3d(enc, s->p_div, s->nx, s->ny, s->nz);

            int32_t iters = (pressure_iters < 4) ? 4 : pressure_iters;
            for (int32_t it = 0; it < iters; ++it) {
                P.rb_parity = 0;
                [enc setBuffer:s->pressure offset:0 atIndex:0];
                [enc setBuffer:s->div_buf offset:0 atIndex:1];
                [enc setBuffer:s->solid offset:0 atIndex:2];
                [enc setBuffer:s->tile_active offset:0 atIndex:3];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:4];
                dispatch3d(enc, s->p_sor, s->nx, s->ny, s->nz);

                P.rb_parity = 1;
                [enc setBuffer:s->pressure offset:0 atIndex:0];
                [enc setBuffer:s->div_buf offset:0 atIndex:1];
                [enc setBuffer:s->solid offset:0 atIndex:2];
                [enc setBuffer:s->tile_active offset:0 atIndex:3];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:4];
                dispatch3d(enc, s->p_sor, s->nx, s->ny, s->nz);
            }

            [enc setBuffer:s->vx offset:0 atIndex:0];
            [enc setBuffer:s->vy offset:0 atIndex:1];
            [enc setBuffer:s->vz offset:0 atIndex:2];
            [enc setBuffer:s->pressure offset:0 atIndex:3];
            [enc setBuffer:s->solid offset:0 atIndex:4];
            [enc setBuffer:s->solid_vx offset:0 atIndex:5];
            [enc setBuffer:s->solid_vy offset:0 atIndex:6];
            [enc setBuffer:s->solid_vz offset:0 atIndex:7];
            [enc setBuffer:s->tile_active offset:0 atIndex:8];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:9];
            dispatch3d(enc, s->p_project, s->nx, s->ny, s->nz);

            // 5. Sparse MacCormack 2nd-Order Velocity Self-Advection
            encode_advect_maccormack(enc, s, s->vx, s->vx_tmp, s->vx, s->vy, s->vz, P, 0);
            encode_advect_maccormack(enc, s, s->vy, s->vy_tmp, s->vx, s->vy, s->vz, P, 0);
            encode_advect_maccormack(enc, s, s->vz, s->vz_tmp, s->vx, s->vy, s->vz, P, 0);
            std::swap(s->vx, s->vx_tmp);
            std::swap(s->vy, s->vy_tmp);
            std::swap(s->vz, s->vz_tmp);

            // 6. Second Pressure Projection (strictly divergence-free swirls!)
            [enc setBuffer:s->vx offset:0 atIndex:0];
            [enc setBuffer:s->vy offset:0 atIndex:1];
            [enc setBuffer:s->vz offset:0 atIndex:2];
            [enc setBuffer:s->exp_div offset:0 atIndex:3];
            [enc setBuffer:s->solid offset:0 atIndex:4];
            [enc setBuffer:s->solid_vx offset:0 atIndex:5];
            [enc setBuffer:s->solid_vy offset:0 atIndex:6];
            [enc setBuffer:s->solid_vz offset:0 atIndex:7];
            [enc setBuffer:s->div_buf offset:0 atIndex:8];
            [enc setBuffer:s->pressure offset:0 atIndex:9];
            [enc setBuffer:s->tile_active offset:0 atIndex:10];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:11];
            dispatch3d(enc, s->p_div, s->nx, s->ny, s->nz);

            int32_t iters2 = std::max<int32_t>(6, iters / 2);
            for (int32_t it = 0; it < iters2; ++it) {
                P.rb_parity = 0;
                [enc setBuffer:s->pressure offset:0 atIndex:0];
                [enc setBuffer:s->div_buf offset:0 atIndex:1];
                [enc setBuffer:s->solid offset:0 atIndex:2];
                [enc setBuffer:s->tile_active offset:0 atIndex:3];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:4];
                dispatch3d(enc, s->p_sor, s->nx, s->ny, s->nz);

                P.rb_parity = 1;
                [enc setBuffer:s->pressure offset:0 atIndex:0];
                [enc setBuffer:s->div_buf offset:0 atIndex:1];
                [enc setBuffer:s->solid offset:0 atIndex:2];
                [enc setBuffer:s->tile_active offset:0 atIndex:3];
                [enc setBytes:&P length:sizeof(SimParams) atIndex:4];
                dispatch3d(enc, s->p_sor, s->nx, s->ny, s->nz);
            }

            [enc setBuffer:s->vx offset:0 atIndex:0];
            [enc setBuffer:s->vy offset:0 atIndex:1];
            [enc setBuffer:s->vz offset:0 atIndex:2];
            [enc setBuffer:s->pressure offset:0 atIndex:3];
            [enc setBuffer:s->solid offset:0 atIndex:4];
            [enc setBuffer:s->solid_vx offset:0 atIndex:5];
            [enc setBuffer:s->solid_vy offset:0 atIndex:6];
            [enc setBuffer:s->solid_vz offset:0 atIndex:7];
            [enc setBuffer:s->tile_active offset:0 atIndex:8];
            [enc setBytes:&P length:sizeof(SimParams) atIndex:9];
            dispatch3d(enc, s->p_project, s->nx, s->ny, s->nz);

            // 7. Sparse MacCormack 2nd-Order Advection of Scalars
            encode_advect_maccormack(enc, s, s->density, s->vx_tmp, s->vx, s->vy, s->vz, P, 1);
            std::swap(s->density, s->vx_tmp);

            encode_advect_maccormack(enc, s, s->temp, s->vy_tmp, s->vx, s->vy, s->vz, P, 0);
            std::swap(s->temp, s->vy_tmp);

            if (P.fuel_burn_rate > 0.0f) {
                encode_advect_maccormack(enc, s, s->fuel, s->vz_tmp, s->vx, s->vy, s->vz, P, 1);
                std::swap(s->fuel, s->vz_tmp);

                encode_advect_maccormack(enc, s, s->flame, s->vx_tmp, s->vx, s->vy, s->vz, P, 1);
                std::swap(s->flame, s->vx_tmp);
            }

            P.time += sub_dt;
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}

float* aether_get_density_ptr(void* handle) {
    return handle ? (float*)[((AetherSim*)handle)->density contents] : nullptr;
}
float* aether_get_flame_ptr(void* handle) {
    return handle ? (float*)[((AetherSim*)handle)->flame contents] : nullptr;
}
float* aether_get_temp_ptr(void* handle) {
    return handle ? (float*)[((AetherSim*)handle)->temp contents] : nullptr;
}
float* aether_get_vx_ptr(void* handle) {
    return handle ? (float*)[((AetherSim*)handle)->vx contents] : nullptr;
}
float* aether_get_vy_ptr(void* handle) {
    return handle ? (float*)[((AetherSim*)handle)->vy contents] : nullptr;
}
float* aether_get_vz_ptr(void* handle) {
    return handle ? (float*)[((AetherSim*)handle)->vz contents] : nullptr;
}

void aether_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        AetherSim* s = (AetherSim*)handle;
        delete s;
    }
}

} // extern "C"
