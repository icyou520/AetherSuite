#include <metal_stdlib>
using namespace metal;

struct SimParams {
    int nx, ny, nz;
    float dt;
    float voxel_size;       // real-world voxel edge length in meters
    float time;

    // Physics (real-world scaled!)
    float buoyancy;         // thermal upward lift
    float smoke_weight;     // gravity pull proportional to smoke density
    float vorticity;        // Fedkiw speed-adaptive vorticity confinement strength
    float curl_strength;    // Macro Turbulence (large rolling billows)
    float curl_scale;       // Macro swirl size in meters (e.g. 0.55m)
    float curl_speed;       // Temporal evolution speed of macro turbulence

    // Multi-Scale Fluid Micro-Solvers
    float disturbance;      // Surface Disturbance: high-freq surface ripples on |grad(density)|
    float disturb_scale;    // Disturbance block size in meters (e.g. 0.14m)
    float shredding;        // Thermal Shredding: tears flames & hot plumes along grad(T)
    float wisp_sharpen;     // 0..1 thin-strand preservation & haze cleanup
    float turb_cool_boost;  // 0..1 cooling modulation: ramp turbulence as hot smoke cools

    // Dissipation & Cooling
    float density_dissolve; // base exponential fade rate (1 / lifetime_sec)
    float temp_cooling;     // radiative cooling rate of temperature
    float fuel_burn_rate;   // combustion rate of fuel -> flame + heat + soot
    float flame_decay;      // fade rate of visible flame
    float heat_release;     // heat added per unit burned fuel
    float soot_yield;       // smoke density added per unit burned fuel
    float expansion;        // thermal volume expansion (explosions / fireballs)
    float vel_damping;      // aerodynamic drag

    // Wind (grid-scaled from real m/s)
    float wind_x, wind_y, wind_z;
    float wind_gust;

    // Boundaries (0 = open outflow, 1 = solid wall)
    int closed_floor;       // solid ground at z = 0
    int closed_walls;       // solid side/top walls

    // SOR relaxation factor & sparse tile dims
    float sor_omega;
    int rb_parity;
    int tx_cnt, ty_cnt, tz_cnt; // ceil(nx/8), ceil(ny/8), ceil(nz/4)
};

struct EmitterData {
    float cx, cy, cz;       // center in normalized domain [0, 1]
    float rx, ry, rz;       // radii in normalized domain
    float vx, vy, vz;       // directional jet velocity (grid units / s)
    float radial_vel;       // explosive outward radial speed
    float density;          // injected density rate
    float temperature;      // injected temperature (normalized real-world delta-T)
    float fuel;             // injected fuel
    float noise_amp;        // procedural breakup amplitude [0, 1]
    float noise_scale;      // procedural breakup frequency
    int shape;              // 0 = ellipsoid, 1 = box, 2 = ring/disk
};

struct ColliderInfo {
    int tri_start;
    int tri_count;
    int is_closed;          // 1 = closed mesh (inside + surface shell), 0 = open/thin surface shell
    float thickness;        // shell half-thickness in meters

    float vel_scale;        // collider push strength multiplier
    float pad0, pad1, pad2;

    float4 aabb_min;        // padded domain-local AABB min (xyz)
    float4 aabb_max;        // padded domain-local AABB max (xyz)
    float4x4 cur_to_prev;   // column-major M_prev_dom * inv(M_curr_dom) for exact rigid-body velocity!
};

struct TriData {
    float4 v0;              // domain-local triangle vertex 0 (xyz)
    float4 v1;              // domain-local triangle vertex 1 (xyz)
    float4 v2;              // domain-local triangle vertex 2 (xyz)
};

struct VoxParams {
    int nx, ny, nz;
    int num_colliders;
    float ox, oy, oz;       // domain origin in domain-local meters
    float voxel_size;       // cubic voxel edge length in meters
    float dt_frame;         // frame delta time in seconds
    float max_speed;        // max solid grid speed (cells/s) for CFL stability
    float pad0, pad1;
};

inline int idx3(int x, int y, int z, int nx, int ny) {
    return x + nx * (y + ny * z);
}

inline int tile_idx(int x, int y, int z, int tx_cnt, int ty_cnt) {
    return (x >> 3) + tx_cnt * ((y >> 3) + ty_cnt * (z >> 2));
}

inline int clampi(int v, int lo, int hi) {
    return max(lo, min(hi, v));
}

// --------------------------------------------------- Sparse Active-Tile Detection (8x8x4)
kernel void k_mark_active_tiles(
    device const float* density [[buffer(0)]],
    device const float* temp    [[buffer(1)]],
    device const float* fuel    [[buffer(2)]],
    device const float* flame   [[buffer(3)]],
    device const float* vx      [[buffer(4)]],
    device const float* vy      [[buffer(5)]],
    device const float* vz      [[buffer(6)]],
    device const uchar* solid   [[buffer(7)]],
    device uchar* tile_raw      [[buffer(8)]],
    constant SimParams& P       [[buffer(9)]],
    uint3 gid                   [[thread_position_in_grid]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid_in_tg              [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_any;
    if (tid_in_tg == 0) {
        atomic_store_explicit(&tg_any, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x < P.nx && y < P.ny && z < P.nz) {
        int id = idx3(x, y, z, P.nx, P.ny);
        float v2 = vx[id] * vx[id] + vy[id] * vy[id] + vz[id] * vz[id];
        if (density[id] > 0.0005f || abs(temp[id]) > 0.005f ||
            fuel[id] > 0.001f || flame[id] > 0.001f ||
            solid[id] != 0 || v2 > 0.01f) {
            atomic_store_explicit(&tg_any, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid_in_tg == 0) {
        int tx = int(tgid.x), ty = int(tgid.y), tz = int(tgid.z);
        if (tx < P.tx_cnt && ty < P.ty_cnt && tz < P.tz_cnt) {
            int tid = tx + P.tx_cnt * (ty + P.ty_cnt * tz);
            tile_raw[tid] = (atomic_load_explicit(&tg_any, memory_order_relaxed) != 0u) ? 1 : 0;
        }
    }
}

kernel void k_dilate_active_tiles(
    device const uchar* tile_raw [[buffer(0)]],
    device uchar* tile_active    [[buffer(1)]],
    constant SimParams& P        [[buffer(2)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int tx = int(gid.x), ty = int(gid.y), tz = int(gid.z);
    if (tx >= P.tx_cnt || ty >= P.ty_cnt || tz >= P.tz_cnt) return;

    uchar act = 0;
    for (int dz = -1; dz <= 1 && !act; ++dz) {
        int nz_t = tz + dz;
        if (nz_t < 0 || nz_t >= P.tz_cnt) continue;
        for (int dy = -1; dy <= 1 && !act; ++dy) {
            int ny_t = ty + dy;
            if (ny_t < 0 || ny_t >= P.ty_cnt) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx_t = tx + dx;
                if (nx_t < 0 || nx_t >= P.tx_cnt) continue;
                if (tile_raw[nx_t + P.tx_cnt * (ny_t + P.ty_cnt * nz_t)]) {
                    act = 1;
                    break;
                }
            }
        }
    }
    tile_active[tx + P.tx_cnt * (ty + P.ty_cnt * tz)] = act;
}

// Exact squared distance from 3D point p to triangle (a, b, c) — Ericson RTCD
inline float dist_sq_point_tri(float3 p, float3 a, float3 b, float3 c) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);

    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / max(d1 - d3, 1e-8f);
        float3 q = a + v * ab;
        float3 pq = p - q;
        return dot(pq, pq);
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / max(d2 - d6, 1e-8f);
        float3 q = a + w * ac;
        float3 pq = p - q;
        return dot(pq, pq);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-8f);
        float3 q = b + w * (c - b);
        float3 pq = p - q;
        return dot(pq, pq);
    }

    float denom = 1.0f / max(va + vb + vc, 1e-8f);
    float v = vb * denom;
    float w = vc * denom;
    float3 q = a + ab * v + ac * w;
    float3 pq = p - q;
    return dot(pq, pq);
}

// Moller-Trumbore ray-triangle hit along jittered +X direction for watertight inside-mesh test
inline bool ray_hit_tri(float3 orig, float3 dir, float3 a, float3 b, float3 c) {
    float3 e1 = b - a;
    float3 e2 = c - a;
    float3 h = cross(dir, e2);
    float det = dot(e1, h);
    if (abs(det) < 1e-7f) return false;
    float inv_det = 1.0f / det;
    float3 s = orig - a;
    float u = inv_det * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;
    float3 q = cross(s, e1);
    float v = inv_det * dot(dir, q);
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = inv_det * dot(e2, q);
    return (t > 1e-6f);
}

// ------------------------------------------------ 0. Metal GPU Moving-Mesh Voxelizer
kernel void k_voxelize_colliders(
    device uchar* solid                 [[buffer(0)]],
    device float* solid_vx              [[buffer(1)]],
    device float* solid_vy              [[buffer(2)]],
    device float* solid_vz              [[buffer(3)]],
    device const ColliderInfo* cols     [[buffer(4)]],
    device const TriData* tris          [[buffer(5)]],
    constant VoxParams& V               [[buffer(6)]],
    uint3 gid                           [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= V.nx || y >= V.ny || z >= V.nz) return;
    int id = idx3(x, y, z, V.nx, V.ny);

    solid[id] = 0;
    solid_vx[id] = 0.0f;
    solid_vy[id] = 0.0f;
    solid_vz[id] = 0.0f;
    if (V.num_colliders <= 0) return;

    float3 p = float3(V.ox + (float(x) + 0.5f) * V.voxel_size,
                      V.oy + (float(y) + 0.5f) * V.voxel_size,
                      V.oz + (float(z) + 0.5f) * V.voxel_size);
    float3 ray_dir = normalize(float3(1.0f, 0.000137f, 0.000291f));

    for (int c = 0; c < V.num_colliders; ++c) {
        ColliderInfo C = cols[c];
        if (p.x < C.aabb_min.x || p.x > C.aabb_max.x ||
            p.y < C.aabb_min.y || p.y > C.aabb_max.y ||
            p.z < C.aabb_min.z || p.z > C.aabb_max.z) {
            continue;
        }

        float min_d2 = 1e20f;
        int hits = 0;
        int t_end = C.tri_start + C.tri_count;
        for (int ti = C.tri_start; ti < t_end; ++ti) {
            float3 a = tris[ti].v0.xyz;
            float3 b = tris[ti].v1.xyz;
            float3 d = tris[ti].v2.xyz;
            float d2 = dist_sq_point_tri(p, a, b, d);
            min_d2 = min(min_d2, d2);
            if (C.is_closed != 0) {
                if (ray_hit_tri(p, ray_dir, a, b, d)) {
                    hits += 1;
                }
            }
        }

        bool is_in = ((C.is_closed != 0) && ((hits & 1) == 1)) || (min_d2 <= C.thickness * C.thickness);
        if (is_in) {
            float3 p_prev = (C.cur_to_prev * float4(p, 1.0f)).xyz;
            float inv_denom = 1.0f / max(V.dt_frame * V.voxel_size, 1e-5f);
            float3 vg = (p - p_prev) * inv_denom * C.vel_scale;
            float spd = length(vg);
            if (spd > V.max_speed) {
                vg *= (V.max_speed / spd);
            }
            solid[id] = 1;
            solid_vx[id] = vg.x;
            solid_vy[id] = vg.y;
            solid_vz[id] = vg.z;
            return;
        }
    }
}

// Fast 3D hash & smooth value noise for curl turbulence, disturbance, shredding & breakup
inline float hash31(float3 p) {
    p = fract(p * float3(0.1031f, 0.1030f, 0.0973f));
    p += dot(p, p.yxz + 33.33f);
    return fract((p.x + p.y) * p.z);
}

inline float vnoise3(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0f - 2.0f * f);

    float n000 = hash31(i + float3(0, 0, 0));
    float n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0));
    float n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1));
    float n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1));
    float n111 = hash31(i + float3(1, 1, 1));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z) * 2.0f - 1.0f;
}

inline float fbm3(float3 p) {
    float v = 0.0f;
    float a = 0.55f;
    for (int k = 0; k < 3; ++k) {
        v += a * vnoise3(p);
        p = p * 2.03f + float3(17.1f, 31.7f, 13.3f);
        a *= 0.5f;
    }
    return v;
}

inline float3 curl_noise3(float3 p) {
    const float e = 0.08f;
    float3 ox = float3(e, 0.0f, 0.0f);
    float3 oy = float3(0.0f, e, 0.0f);
    float3 oz = float3(0.0f, 0.0f, e);

    float3 s1 = float3(0.0f, 0.0f, 0.0f);
    float3 s2 = float3(41.7f, 19.3f, 73.1f);
    float3 s3 = float3(89.2f, 57.4f, 11.9f);

    float dPz_dy = (fbm3(p + s3 + oy) - fbm3(p + s3 - oy)) / (2.0f * e);
    float dPy_dz = (fbm3(p + s2 + oz) - fbm3(p + s2 - oz)) / (2.0f * e);

    float dPx_dz = (fbm3(p + s1 + oz) - fbm3(p + s1 - oz)) / (2.0f * e);
    float dPz_dx = (fbm3(p + s3 + ox) - fbm3(p + s3 - ox)) / (2.0f * e);

    float dPy_dx = (fbm3(p + s2 + ox) - fbm3(p + s2 - ox)) / (2.0f * e);
    float dPx_dy = (fbm3(p + s1 + oy) - fbm3(p + s1 - oy)) / (2.0f * e);

    return float3(dPz_dy - dPy_dz, dPx_dz - dPz_dx, dPy_dx - dPx_dy);
}

// Trilinear sample + optional min/max bounds of the 8 stencil corners (for MacCormack limiter)
inline float sample_trilinear(device const float* field, float3 pos, int nx, int ny, int nz,
                              thread float* out_min, thread float* out_max) {
    float x = clamp(pos.x, 0.5f, float(nx) - 1.5f);
    float y = clamp(pos.y, 0.5f, float(ny) - 1.5f);
    float z = clamp(pos.z, 0.5f, float(nz) - 1.5f);

    int x0 = int(floor(x));
    int y0 = int(floor(y));
    int z0 = int(floor(z));
    int x1 = min(x0 + 1, nx - 1);
    int y1 = min(y0 + 1, ny - 1);
    int z1 = min(z0 + 1, nz - 1);

    float fx = x - float(x0);
    float fy = y - float(y0);
    float fz = z - float(z0);

    float c000 = field[idx3(x0, y0, z0, nx, ny)];
    float c100 = field[idx3(x1, y0, z0, nx, ny)];
    float c010 = field[idx3(x0, y1, z0, nx, ny)];
    float c110 = field[idx3(x1, y1, z0, nx, ny)];
    float c001 = field[idx3(x0, y0, z1, nx, ny)];
    float c101 = field[idx3(x1, y0, z1, nx, ny)];
    float c011 = field[idx3(x0, y1, z1, nx, ny)];
    float c111 = field[idx3(x1, y1, z1, nx, ny)];

    if (out_min != nullptr) {
        float mn = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111)));
        float mx = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111)));
        *out_min = mn;
        *out_max = mx;
    }

    float c00 = mix(c000, c100, fx);
    float c10 = mix(c010, c110, fx);
    float c01 = mix(c001, c101, fx);
    float c11 = mix(c011, c111, fx);
    float c0  = mix(c00, c10, fy);
    float c1  = mix(c01, c11, fy);
    return mix(c0, c1, fz);
}

// ------------------------------------------------------------------ 1. Inject Sources
kernel void k_inject_sources(
    device float* vx           [[buffer(0)]],
    device float* vy           [[buffer(1)]],
    device float* vz           [[buffer(2)]],
    device float* density      [[buffer(3)]],
    device float* temp         [[buffer(4)]],
    device float* fuel         [[buffer(5)]],
    device const uchar* solid  [[buffer(6)]],
    constant SimParams& P      [[buffer(7)]],
    constant EmitterData* ems  [[buffer(8)]],
    constant int& num_emitters [[buffer(9)]],
    device const float* src_mask [[buffer(10)]],
    constant int& use_mask     [[buffer(11)]],
    uint3 gid                  [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (solid[id]) return;

    float3 uvw = float3((float(x) + 0.5f) / float(P.nx),
                        (float(y) + 0.5f) / float(P.ny),
                        (float(z) + 0.5f) / float(P.nz));
    float inv_v = 1.0f / max(P.voxel_size, 1e-4f);

    for (int i = 0; i < num_emitters; ++i) {
        EmitterData E = ems[i];
        float3 d = (uvw - float3(E.cx, E.cy, E.cz)) / max(float3(E.rx, E.ry, E.rz), float3(1e-4f));
        float falloff = 0.0f;
        if (use_mask) {
            falloff = src_mask[id];
        } else if (E.shape == 1) {
            float m = max(abs(d.x), max(abs(d.y), abs(d.z)));
            falloff = smoothstep(1.0f, 0.25f, m);
        } else if (E.shape == 2) {
            float r2 = length(d.xy);
            float rz = abs(d.z);
            falloff = smoothstep(1.0f, 0.2f, r2) * smoothstep(1.0f, 0.2f, rz);
        } else {
            float r = length(d);
            falloff = smoothstep(1.0f, 0.15f, r);
        }
        if (falloff <= 0.001f) continue;

        float nmod = 1.0f;
        if (E.noise_amp > 0.001f) {
            float n = 0.5f + 0.5f * fbm3(uvw * E.noise_scale + float3(0.0f, 0.0f, -P.time * 2.4f));
            nmod = mix(1.0f, clamp(n * 1.75f, 0.02f, 1.65f), E.noise_amp);
        }
        float w = falloff * nmod;

        if (E.density > 0.0f) {
            density[id] = min(density[id] + E.density * w * P.dt, 4.5f);
        }
        if (abs(E.temperature) > 1e-4f) {
            float target_t = E.temperature * w;
            if (E.temperature > 0.0f)
                temp[id] = max(temp[id], target_t);
            else
                temp[id] = min(temp[id], target_t);
        }
        if (E.fuel > 0.0f) {
            fuel[id] = min(fuel[id] + E.fuel * w * P.dt, 3.5f);
        }

        // Real-world m/s emitter velocity -> grid cells/s via 1 / voxel_size
        float3 dir_rad = float3(0.0f);
        if (abs(E.radial_vel) > 1e-4f) {
            float3 off = uvw - float3(E.cx, E.cy, E.cz);
            float ol = length(off);
            if (ol > 1e-5f) dir_rad = (off / ol) * (E.radial_vel * inv_v) * falloff;
        }
        float vblend = clamp(falloff * 18.0f * P.dt, 0.0f, 0.90f);
        vx[id] = mix(vx[id], E.vx * inv_v + dir_rad.x, vblend);
        vy[id] = mix(vy[id], E.vy * inv_v + dir_rad.y, vblend);
        vz[id] = mix(vz[id], E.vz * inv_v + dir_rad.z, vblend);
    }
}

// --------------------------- 2. Combustion, Buoyancy, Wind, Macro Turbulence & Wisp Dissipation
kernel void k_forces_and_combustion(
    device float* vx             [[buffer(0)]],
    device float* vy             [[buffer(1)]],
    device float* vz             [[buffer(2)]],
    device float* density        [[buffer(3)]],
    device float* temp           [[buffer(4)]],
    device float* fuel           [[buffer(5)]],
    device float* flame          [[buffer(6)]],
    device float* exp_div        [[buffer(7)]],
    device const uchar* solid    [[buffer(8)]],
    device const float* svx      [[buffer(9)]],
    device const float* svy      [[buffer(10)]],
    device const float* svz      [[buffer(11)]],
    device const uchar* tile_act [[buffer(12)]],
    constant SimParams& P        [[buffer(13)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) return;
    int id = idx3(x, y, z, P.nx, P.ny);

    if (solid[id]) {
        vx[id] = svx[id];
        vy[id] = svy[id];
        vz[id] = svz[id];
        density[id] = temp[id] = fuel[id] = flame[id] = exp_div[id] = 0.0f;
        return;
    }

    float d = density[id];
    float T = temp[id];
    float F = fuel[id];
    float fl = flame[id];

    // Combustion (fuel burns when hot -> flame, heat, soot, and blast expansion)
    float burned = 0.0f;
    if (F > 0.005f && T > 0.15f && P.fuel_burn_rate > 0.0f) {
        burned = min(F, F * P.fuel_burn_rate * P.dt);
        F -= burned;
        T += burned * P.heat_release;
        fl = min(fl + burned * 6.5f, 3.8f);
        d = min(d + burned * P.soot_yield, 4.5f);
    }
    exp_div[id] = burned * P.expansion;

    // Exact world-to-grid scaling: real accelerations (m/s^2) / voxel_size -> cells/s^2!
    float inv_v = 1.0f / max(P.voxel_size, 1e-4f);
    float3 wp = float3(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f) * P.voxel_size;

    // Real-world Buoyancy & Smoke Weight (m/s^2 -> cells/s^2)
    float fz = (P.buoyancy * T - P.smoke_weight * d) * inv_v;

    // Real-world Wind (m/s) with organic gusting
    float gust = 1.0f + P.wind_gust * vnoise3(wp * 1.1f + float3(P.time * 0.55f, 0.0f, 0.0f));
    float activity = clamp(d * 1.6f + fl * 1.5f + abs(T) * 0.6f, 0.0f, 1.0f);

    float fx = P.wind_x * inv_v * gust * activity;
    float fy = P.wind_y * inv_v * gust * activity;
    fz += P.wind_z * inv_v * gust * activity;

    // Macro Turbulence (World-space isotropic Curl Noise with Cooling Modulation!)
    if (P.curl_strength > 0.001f && activity > 0.01f) {
        float inv_swirl = 1.0f / max(P.curl_scale, 0.05f);
        float3 np = wp * inv_swirl + float3(0.0f, 0.0f, -P.time * P.curl_speed);
        float3 curl = curl_noise3(np);
        // Cooling modulation: as hot smoke cools, turbulence ramps UP smoothly into rolling billows!
        float cool_factor = mix(1.0f, clamp(1.35f - abs(T) * 0.22f, 0.35f, 1.35f), P.turb_cool_boost);
        float t_amp = P.curl_strength * inv_v * activity * cool_factor;
        fx += curl.x * t_amp;
        fy += curl.y * t_amp;
        fz += curl.z * t_amp;
    }

    float drag = exp(-P.vel_damping * P.dt);
    float nvx = (vx[id] + fx * P.dt) * drag;
    float nvy = (vy[id] + fy * P.dt) * drag;
    float nvz = (vz[id] + fz * P.dt) * drag;

    // Moving-collider boundary-layer entrainment
    int xm = max(x - 1, 0), xp = min(x + 1, P.nx - 1);
    int ym = max(y - 1, 0), yp = min(y + 1, P.ny - 1);
    int zm = max(z - 1, 0), zp = min(z + 1, P.nz - 1);
    float3 adj_sv = float3(0.0f);
    float adj_cnt = 0.0f;
    int nids[6] = {
        idx3(xp, y, z, P.nx, P.ny), idx3(xm, y, z, P.nx, P.ny),
        idx3(x, yp, z, P.nx, P.ny), idx3(x, ym, z, P.nx, P.ny),
        idx3(x, y, zp, P.nx, P.ny), idx3(x, y, zm, P.nx, P.ny),
    };
    for (int k = 0; k < 6; ++k) {
        int nid = nids[k];
        if (solid[nid]) {
            adj_sv += float3(svx[nid], svy[nid], svz[nid]);
            adj_cnt += 1.0f;
        }
    }
    if (adj_cnt > 0.0f) {
        adj_sv /= adj_cnt;
        if (dot(adj_sv, adj_sv) > 1e-4f) {
            nvx = mix(nvx, adj_sv.x, 0.45f);
            nvy = mix(nvy, adj_sv.y, 0.45f);
            nvz = mix(nvz, adj_sv.z, 0.45f);
        }
    }

    vx[id] = nvx;
    vy[id] = nvy;
    vz[id] = nvz;

    // Wisp-Preserving Dissipation: evaporate faint hazy dust faster while preserving crisp strands!
    float dissolve_rate = P.density_dissolve;
    if (P.wisp_sharpen > 0.001f && d > 0.0f) {
        // Low-density fog (< 0.08) clears cleanly; coherent wisps (> 0.15) linger sharply!
        float haze_boost = mix(1.0f + 1.8f * P.wisp_sharpen, 1.0f - 0.35f * P.wisp_sharpen, smoothstep(0.015f, 0.28f, d));
        dissolve_rate *= max(0.25f, haze_boost);
    }
    float sub_evap = (0.00015f + 0.0025f * P.wisp_sharpen) * P.dt;
    d = max(0.0f, d * exp(-dissolve_rate * P.dt) - sub_evap);
    T = T * exp(-P.temp_cooling * P.dt);
    fl = max(0.0f, fl * exp(-P.flame_decay * P.dt) - 0.002f * P.dt);

    density[id] = d;
    temp[id] = T;
    fuel[id] = F;
    flame[id] = fl;
}

// ------------------- 2B. Multi-Scale Fluid Micro-Solvers: Surface Disturbance + Thermal Shredding
kernel void k_disturbance_and_shred(
    device float* vx             [[buffer(0)]],
    device float* vy             [[buffer(1)]],
    device float* vz             [[buffer(2)]],
    device const float* density  [[buffer(3)]],
    device const float* temp     [[buffer(4)]],
    device const float* flame    [[buffer(5)]],
    device const uchar* solid    [[buffer(6)]],
    device const uchar* tile_act [[buffer(7)]],
    constant SimParams& P        [[buffer(8)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x <= 0 || y <= 0 || z <= 0 || x >= P.nx - 1 || y >= P.ny - 1 || z >= P.nz - 1) return;
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (solid[id]) return;

    float d = density[id];
    float T = temp[id];
    float fl = flame[id];
    if (d < 0.002f && abs(T) < 0.02f && fl < 0.005f) return;

    float inv_v = 1.0f / max(P.voxel_size, 1e-4f);
    float3 wp = float3(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f) * P.voxel_size;
    float3 dv = float3(0.0f);

    // 1. Surface Disturbance: carves intricate cauliflower folds right along smoke surface boundaries!
    if (P.disturbance > 0.001f && d > 0.004f) {
        float gx = 0.5f * (density[idx3(x + 1, y, z, P.nx, P.ny)] - density[idx3(x - 1, y, z, P.nx, P.ny)]);
        float gy = 0.5f * (density[idx3(x, y + 1, z, P.nx, P.ny)] - density[idx3(x, y - 1, z, P.nx, P.ny)]);
        float gz = 0.5f * (density[idx3(x, y, z + 1, P.nx, P.ny)] - density[idx3(x, y, z - 1, P.nx, P.ny)]);
        float grad_mag = length(float3(gx, gy, gz));
        float edge_mask = clamp(grad_mag * 5.0f, 0.0f, 1.0f);

        // Speed modulation: faster currents & colliding fronts generate finer micro-folds!
        float spd_ms = length(float3(vx[id], vy[id], vz[id])) * P.voxel_size;
        float speed_ctrl = clamp(0.45f + spd_ms * 0.25f, 0.45f, 1.75f);

        if (edge_mask > 0.02f) {
            float inv_blk = 1.0f / max(P.disturb_scale, 0.02f);
            float3 np = wp * inv_blk + float3(0.0f, 0.0f, -P.time * 1.45f);
            float3 nvec = float3(
                vnoise3(np + float3(11.3f, 7.1f, 3.7f)),
                vnoise3(np + float3(53.9f, 29.4f, 17.2f)),
                vnoise3(np + float3(91.7f, 61.8f, 43.5f))
            );
            // Second high-frequency detail octave
            float3 np2 = np * 2.1f + float3(19.0f, 37.0f, 59.0f);
            nvec += 0.45f * float3(
                vnoise3(np2 + float3(3.1f, 13.7f, 23.3f)),
                vnoise3(np2 + float3(41.2f, 19.8f, 7.4f)),
                vnoise3(np2 + float3(73.6f, 51.1f, 31.9f))
            );
            dv += nvec * (P.disturbance * edge_mask * speed_ctrl * inv_v * P.dt);
        }
    }

    // 2. Thermal Shredding: tears smooth flames & hot plumes along temperature gradient into razor-sharp tongues!
    if (P.shredding > 0.001f && (T > 0.08f || fl > 0.02f)) {
        float tx = 0.5f * (temp[idx3(x + 1, y, z, P.nx, P.ny)] - temp[idx3(x - 1, y, z, P.nx, P.ny)]);
        float ty = 0.5f * (temp[idx3(x, y + 1, z, P.nx, P.ny)] - temp[idx3(x, y - 1, z, P.nx, P.ny)]);
        float tz = 0.5f * (temp[idx3(x, y, z + 1, P.nx, P.ny)] - temp[idx3(x, y, z - 1, P.nx, P.ny)]);
        float3 tgrad = float3(tx, ty, tz);
        float tlen = length(tgrad);
        if (tlen > 1e-4f) {
            float3 tdir = tgrad / tlen;
            float inv_shred = 1.0f / max(P.disturb_scale * 1.15f, 0.03f);
            float n = vnoise3(wp * inv_shred + float3(0.0f, 0.0f, -P.time * 2.8f));
            float hot_mask = clamp(fl * 1.6f + T * 0.45f, 0.0f, 1.5f);
            float grad_w = clamp(tlen * 3.5f, 0.0f, 1.0f);
            dv += tdir * (n * P.shredding * hot_mask * grad_w * inv_v * P.dt);
        }
    }

    vx[id] += dv.x;
    vy[id] += dv.y;
    vz[id] += dv.z;
}

// -------------------------------------------------- 3. Speed-Adaptive Vorticity Confinement
kernel void k_compute_vorticity(
    device const float* vx       [[buffer(0)]],
    device const float* vy       [[buffer(1)]],
    device const float* vz       [[buffer(2)]],
    device float* vort_x         [[buffer(3)]],
    device float* vort_y         [[buffer(4)]],
    device float* vort_z         [[buffer(5)]],
    device float* vort_mag       [[buffer(6)]],
    device const uchar* tile_act [[buffer(7)]],
    constant SimParams& P        [[buffer(8)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) return;
    int id = idx3(x, y, z, P.nx, P.ny);

    int xm = max(x - 1, 0), xp = min(x + 1, P.nx - 1);
    int ym = max(y - 1, 0), yp = min(y + 1, P.ny - 1);
    int zm = max(z - 1, 0), zp = min(z + 1, P.nz - 1);

    float inv2h = 0.5f;
    float dw_dy = (vz[idx3(x, yp, z, P.nx, P.ny)] - vz[idx3(x, ym, z, P.nx, P.ny)]) * inv2h;
    float dv_dz = (vy[idx3(x, y, zp, P.nx, P.ny)] - vy[idx3(x, y, zm, P.nx, P.ny)]) * inv2h;
    float du_dz = (vx[idx3(x, y, zp, P.nx, P.ny)] - vx[idx3(x, y, zm, P.nx, P.ny)]) * inv2h;
    float dw_dx = (vz[idx3(xp, y, z, P.nx, P.ny)] - vz[idx3(xm, y, z, P.nx, P.ny)]) * inv2h;
    float dv_dx = (vy[idx3(xp, y, z, P.nx, P.ny)] - vy[idx3(xm, y, z, P.nx, P.ny)]) * inv2h;
    float du_dy = (vx[idx3(x, yp, z, P.nx, P.ny)] - vx[idx3(x, ym, z, P.nx, P.ny)]) * inv2h;

    float3 w = float3(dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy);
    vort_x[id] = w.x;
    vort_y[id] = w.y;
    vort_z[id] = w.z;
    vort_mag[id] = length(w);
}

kernel void k_apply_vorticity(
    device float* vx             [[buffer(0)]],
    device float* vy             [[buffer(1)]],
    device float* vz             [[buffer(2)]],
    device const float* vort_x   [[buffer(3)]],
    device const float* vort_y   [[buffer(4)]],
    device const float* vort_z   [[buffer(5)]],
    device const float* vort_mag [[buffer(6)]],
    device const float* density  [[buffer(7)]],
    device const float* flame    [[buffer(8)]],
    device const uchar* solid    [[buffer(9)]],
    device const uchar* tile_act [[buffer(10)]],
    constant SimParams& P        [[buffer(11)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x <= 0 || y <= 0 || z <= 0 || x >= P.nx - 1 || y >= P.ny - 1 || z >= P.nz - 1) return;
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (solid[id]) return;

    float act = clamp((density[id] + flame[id]) * 3.0f, 0.0f, 1.0f);
    if (act < 0.01f) return;

    float gx = 0.5f * (vort_mag[idx3(x + 1, y, z, P.nx, P.ny)] - vort_mag[idx3(x - 1, y, z, P.nx, P.ny)]);
    float gy = 0.5f * (vort_mag[idx3(x, y + 1, z, P.nx, P.ny)] - vort_mag[idx3(x, y - 1, z, P.nx, P.ny)]);
    float gz = 0.5f * (vort_mag[idx3(x, y, z + 1, P.nx, P.ny)] - vort_mag[idx3(x, y, z - 1, P.nx, P.ny)]);
    float3 N = float3(gx, gy, gz);
    float len = length(N);
    if (len < 1e-5f) return;
    N /= len;

    // Speed-adaptive confinement: tighter eddies where plumes shear & accelerate
    float spd_ms = length(float3(vx[id], vy[id], vz[id])) * P.voxel_size;
    float shear_boost = clamp(0.75f + spd_ms * 0.14f, 0.75f, 1.6f);

    float3 w = float3(vort_x[id], vort_y[id], vort_z[id]);
    float3 f = cross(N, w) * (P.vorticity * act * shear_boost * P.dt);
    vx[id] += f.x;
    vy[id] += f.y;
    vz[id] += f.z;
}

// --------------------------------------- 4. Divergence + Red-Black SOR Pressure + Projection
kernel void k_compute_divergence(
    device const float* vx       [[buffer(0)]],
    device const float* vy       [[buffer(1)]],
    device const float* vz       [[buffer(2)]],
    device const float* exp_div  [[buffer(3)]],
    device const uchar* solid    [[buffer(4)]],
    device const float* svx      [[buffer(5)]],
    device const float* svy      [[buffer(6)]],
    device const float* svz      [[buffer(7)]],
    device float* div_out        [[buffer(8)]],
    device float* pressure       [[buffer(9)]],
    device const uchar* tile_act [[buffer(10)]],
    constant SimParams& P        [[buffer(11)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) {
        pressure[id] = 0.0f;
        div_out[id] = 0.0f;
        return;
    }
    pressure[id] = 0.0f;

    if (solid[id]) {
        div_out[id] = 0.0f;
        return;
    }

    int xm = max(x - 1, 0), xp = min(x + 1, P.nx - 1);
    int ym = max(y - 1, 0), yp = min(y + 1, P.ny - 1);
    int zm = max(z - 1, 0), zp = min(z + 1, P.nz - 1);

    int id_xp = idx3(xp, y, z, P.nx, P.ny);
    int id_xm = idx3(xm, y, z, P.nx, P.ny);
    int id_yp = idx3(x, yp, z, P.nx, P.ny);
    int id_ym = idx3(x, ym, z, P.nx, P.ny);
    int id_zp = idx3(x, y, zp, P.nx, P.ny);
    int id_zm = idx3(x, y, zm, P.nx, P.ny);

    float u_xp = solid[id_xp] ? svx[id_xp] : 0.5f * (vx[id] + vx[id_xp]);
    float u_xm = solid[id_xm] ? svx[id_xm] : 0.5f * (vx[id] + vx[id_xm]);
    float u_yp = solid[id_yp] ? svy[id_yp] : 0.5f * (vy[id] + vy[id_yp]);
    float u_ym = solid[id_ym] ? svy[id_ym] : 0.5f * (vy[id] + vy[id_ym]);
    float u_zp = solid[id_zp] ? svz[id_zp] : 0.5f * (vz[id] + vz[id_zp]);
    float u_zm = (z == 0 && P.closed_floor)
                 ? 0.0f
                 : (solid[id_zm] ? svz[id_zm] : 0.5f * (vz[id] + vz[id_zm]));

    div_out[id] = (u_xp - u_xm) + (u_yp - u_ym) + (u_zp - u_zm) - exp_div[id];
}

kernel void k_pressure_rb_sor(
    device float* p              [[buffer(0)]],
    device const float* div      [[buffer(1)]],
    device const uchar* solid    [[buffer(2)]],
    device const uchar* tile_act [[buffer(3)]],
    constant SimParams& P        [[buffer(4)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) return;
    if (((x + y + z) & 1) != P.rb_parity) return;

    int id = idx3(x, y, z, P.nx, P.ny);
    if (solid[id]) {
        p[id] = 0.0f;
        return;
    }

    if (!P.closed_walls) {
        if (x == 0 || x == P.nx - 1 || y == 0 || y == P.ny - 1 || z == P.nz - 1) {
            p[id] = 0.0f;
            return;
        }
        if (z == 0 && !P.closed_floor) {
            p[id] = 0.0f;
            return;
        }
    }

    float p_self = p[id];
    float sum = 0.0f;
    float cnt = 0.0f;

    if (x > 0) {
        int nid = idx3(x - 1, y, z, P.nx, P.ny);
        if (!solid[nid]) { sum += p[nid]; cnt += 1.0f; }
    } else if (!P.closed_walls) { cnt += 1.0f; }

    if (x < P.nx - 1) {
        int nid = idx3(x + 1, y, z, P.nx, P.ny);
        if (!solid[nid]) { sum += p[nid]; cnt += 1.0f; }
    } else if (!P.closed_walls) { cnt += 1.0f; }

    if (y > 0) {
        int nid = idx3(x, y - 1, z, P.nx, P.ny);
        if (!solid[nid]) { sum += p[nid]; cnt += 1.0f; }
    } else if (!P.closed_walls) { cnt += 1.0f; }

    if (y < P.ny - 1) {
        int nid = idx3(x, y + 1, z, P.nx, P.ny);
        if (!solid[nid]) { sum += p[nid]; cnt += 1.0f; }
    } else if (!P.closed_walls) { cnt += 1.0f; }

    if (z > 0) {
        int nid = idx3(x, y, z - 1, P.nx, P.ny);
        if (!solid[nid]) { sum += p[nid]; cnt += 1.0f; }
    } else if (!P.closed_floor && !P.closed_walls) { cnt += 1.0f; }

    if (z < P.nz - 1) {
        int nid = idx3(x, y, z + 1, P.nx, P.ny);
        if (!solid[nid]) { sum += p[nid]; cnt += 1.0f; }
    } else if (!P.closed_walls) { cnt += 1.0f; }

    if (cnt > 0.0f) {
        float gs = (sum - div[id]) / cnt;
        p[id] = p_self + P.sor_omega * (gs - p_self);
    }
}

kernel void k_project_velocity(
    device float* vx             [[buffer(0)]],
    device float* vy             [[buffer(1)]],
    device float* vz             [[buffer(2)]],
    device const float* p        [[buffer(3)]],
    device const uchar* solid    [[buffer(4)]],
    device const float* svx      [[buffer(5)]],
    device const float* svy      [[buffer(6)]],
    device const float* svz      [[buffer(7)]],
    device const uchar* tile_act [[buffer(8)]],
    constant SimParams& P        [[buffer(9)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)]) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (solid[id]) {
        vx[id] = svx[id];
        vy[id] = svy[id];
        vz[id] = svz[id];
        return;
    }

    int xm = max(x - 1, 0), xp = min(x + 1, P.nx - 1);
    int ym = max(y - 1, 0), yp = min(y + 1, P.ny - 1);
    int zm = max(z - 1, 0), zp = min(z + 1, P.nz - 1);

    int id_xp = idx3(xp, y, z, P.nx, P.ny);
    int id_xm = idx3(xm, y, z, P.nx, P.ny);
    int id_yp = idx3(x, yp, z, P.nx, P.ny);
    int id_ym = idx3(x, ym, z, P.nx, P.ny);
    int id_zp = idx3(x, y, zp, P.nx, P.ny);
    int id_zm = idx3(x, y, zm, P.nx, P.ny);

    float pc = p[id];
    float pxp = solid[id_xp] ? pc : p[id_xp];
    float pxm = solid[id_xm] ? pc : p[id_xm];
    float pyp = solid[id_yp] ? pc : p[id_yp];
    float pym = solid[id_ym] ? pc : p[id_ym];
    float pzp = solid[id_zp] ? pc : p[id_zp];
    float pzm = ((z == 0 && P.closed_floor) || solid[id_zm]) ? pc : p[id_zm];

    float nvx = vx[id] - 0.5f * (pxp - pxm);
    float nvy = vy[id] - 0.5f * (pyp - pym);
    float nvz = vz[id] - 0.5f * (pzp - pzm);

    if (solid[id_xp] && nvx > svx[id_xp]) nvx = svx[id_xp];
    if (solid[id_xm] && nvx < svx[id_xm]) nvx = svx[id_xm];
    if (solid[id_yp] && nvy > svy[id_yp]) nvy = svy[id_yp];
    if (solid[id_ym] && nvy < svy[id_ym]) nvy = svy[id_ym];
    if (solid[id_zp] && nvz > svz[id_zp]) nvz = svz[id_zp];
    if (solid[id_zm] && nvz < svz[id_zm]) nvz = svz[id_zm];

    if (P.closed_floor && z == 0 && nvz < 0.0f) {
        nvz = 0.0f;
    }
    if (P.closed_walls) {
        if ((x == 0 && nvx < 0.0f) || (x == P.nx - 1 && nvx > 0.0f)) nvx = 0.0f;
        if ((y == 0 && nvy < 0.0f) || (y == P.ny - 1 && nvy > 0.0f)) nvy = 0.0f;
        if (z == P.nz - 1 && nvz > 0.0f) nvz = 0.0f;
    }

    vx[id] = nvx;
    vy[id] = nvy;
    vz[id] = nvz;
}

// ----------------------------------------- 5. Sparse MacCormack 2nd-Order Advection
kernel void k_advect_sl(
    device const float* src      [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    device const float* vx       [[buffer(2)]],
    device const float* vy       [[buffer(3)]],
    device const float* vz       [[buffer(4)]],
    device const uchar* solid    [[buffer(5)]],
    device const uchar* tile_act [[buffer(6)]],
    constant SimParams& P        [[buffer(7)]],
    constant float& sign_dir     [[buffer(8)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)] || solid[id]) {
        dst[id] = 0.0f;
        return;
    }

    float3 pos = float3(float(x), float(y), float(z));
    float3 vel = float3(vx[id], vy[id], vz[id]);
    float step = sign_dir * P.dt;
    float3 mid = pos - 0.5f * step * vel;
    float3 vmid = float3(
        sample_trilinear(vx, mid, P.nx, P.ny, P.nz, nullptr, nullptr),
        sample_trilinear(vy, mid, P.nx, P.ny, P.nz, nullptr, nullptr),
        sample_trilinear(vz, mid, P.nx, P.ny, P.nz, nullptr, nullptr)
    );
    float3 back = pos - step * vmid;
    dst[id] = sample_trilinear(src, back, P.nx, P.ny, P.nz, nullptr, nullptr);
}

kernel void k_advect_maccormack(
    device const float* phi_n       [[buffer(0)]],
    device const float* phi_hat     [[buffer(1)]],
    device const float* phi_hat_hat [[buffer(2)]],
    device float* dst               [[buffer(3)]],
    device const float* vx          [[buffer(4)]],
    device const float* vy          [[buffer(5)]],
    device const float* vz          [[buffer(6)]],
    device const uchar* solid       [[buffer(7)]],
    device const uchar* tile_act    [[buffer(8)]],
    constant SimParams& P           [[buffer(9)]],
    constant int& clamp_nonneg      [[buffer(10)]],
    uint3 gid                       [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y), z = int(gid.z);
    if (x >= P.nx || y >= P.ny || z >= P.nz) return;
    int id = idx3(x, y, z, P.nx, P.ny);
    if (!tile_act[tile_idx(x, y, z, P.tx_cnt, P.ty_cnt)] || solid[id]) {
        dst[id] = 0.0f;
        return;
    }

    float3 pos = float3(float(x), float(y), float(z));
    float3 vel = float3(vx[id], vy[id], vz[id]);
    float3 mid = pos - 0.5f * P.dt * vel;
    float3 vmid = float3(
        sample_trilinear(vx, mid, P.nx, P.ny, P.nz, nullptr, nullptr),
        sample_trilinear(vy, mid, P.nx, P.ny, P.nz, nullptr, nullptr),
        sample_trilinear(vz, mid, P.nx, P.ny, P.nz, nullptr, nullptr)
    );
    float3 back = pos - P.dt * vmid;

    float mn = 0.0f, mx = 0.0f;
    float sl = sample_trilinear(phi_n, back, P.nx, P.ny, P.nz, &mn, &mx);

    float mc = phi_hat[id] + 0.5f * (phi_n[id] - phi_hat_hat[id]);
    float out_v = (mc >= mn && mc <= mx) ? mc : clamp(mc, mn, mx);
    if (!P.closed_walls && (x == 0 || x == P.nx - 1 || y == 0 || y == P.ny - 1 || z == P.nz - 1)) {
        out_v = sl * 0.85f;
    }
    if (clamp_nonneg) out_v = max(0.0f, out_v);
    dst[id] = out_v;
}
