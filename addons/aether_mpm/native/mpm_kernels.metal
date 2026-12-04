/* GPU entry points; compiled at runtime after mpm_common.h. */

kernel void clear_grid(constant StepParams &sp [[buffer(0)]], device float *G [[buffer(1)]],
                       device float *H [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    StepParams P = sp;
    if (t < (uint)(P.bn[0] * P.bn[1] * P.bn[2])) k_clear(box_node(&P, t), G, H);
}

/* one atomic per simdgroup instead of one per thread: the bounds and max speed have a single address each */
FN void reduce_stats(device atomic_uint *stats, TP const StepParams *P, bool ok, float speed, V3 x, bool with_speed) {
    uint lo[3], hi[3];
    float xs[3] = {x.x, x.y, x.z};
    for (int a = 0; a < 3; a++) {
        uint c = ok ? cell_of(P, xs[a], a) : 0u;
        lo[a] = simd_min(ok ? c : 0xFFFFFFFFu);
        hi[a] = simd_max(c);
    }
    float s = with_speed ? simd_max(ok ? speed : 0.0f) : 0.0f;
    if (simd_is_first() && simd_any(ok)) {
        for (int a = 0; a < 3; a++) {
            atomic_fetch_min_explicit(&stats[1 + a], lo[a], memory_order_relaxed);
            atomic_fetch_max_explicit(&stats[4 + a], hi[a], memory_order_relaxed);
        }
        if (with_speed) atomic_fetch_max_explicit(&stats[0], as_type<uint>(s), memory_order_relaxed);
    }
}

/* Counting sort of particles into BLOCK^3-cell blocks, so each threadgroup can splat one block on chip. */
kernel void bin_clear(device uint *cnt [[buffer(0)]], constant uint &nb [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < nb) cnt[i] = 0;
}

kernel void bin_count(constant StepParams &sp [[buffer(0)]], device const float *X [[buffer(1)]],
                      device const int *M [[buffer(2)]], device atomic_uint *cnt [[buffer(3)]],
                      device int *pblk [[buffer(4)]], device uint *prank [[buffer(5)]],
                      uint p [[thread_position_in_grid]]) {
    StepParams P = sp;
    if ((int)p >= P.n_particles) return;
    if (M[p] < 0) {
        pblk[p] = -1;
        return;
    }
    int b = block_of(&P, X, p);
    pblk[p] = b;
    prank[p] = atomic_fetch_add_explicit(&cnt[b], 1u, memory_order_relaxed);
}

kernel void bin_scan(device const uint *cnt [[buffer(0)]], device uint *off [[buffer(1)]], constant uint &nb [[buffer(2)]],
                     uint t [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {
    threadgroup uint part[1024];
    uint chunk = (nb + tg - 1) / tg, a = min(t * chunk, nb), b = min(a + chunk, nb);
    uint s = 0;
    for (uint i = a; i < b; i++) s += cnt[i];
    part[t] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1; d < tg; d <<= 1) {
        uint v = t >= d ? part[t - d] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[t] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint run = part[t] - s;
    for (uint i = a; i < b; i++) {
        off[i] = run;
        run += cnt[i];
    }
    if (t == tg - 1) off[nb] = part[t];
}

kernel void bin_scatter(constant StepParams &sp [[buffer(0)]], device const int *pblk [[buffer(1)]],
                        device const uint *prank [[buffer(2)]], device const uint *off [[buffer(3)]],
                        device uint *sorted [[buffer(4)]], uint p [[thread_position_in_grid]]) {
    if ((int)p >= sp.n_particles) return;
    int b = pblk[p];
    if (b >= 0) sorted[off[b] + prank[p]] = p;
}

/* One threadgroup per block: splat its particles into a (BLOCK+2)^3 tile in threadgroup memory, then add the
   tile to the grid once (neighbouring tiles overlap by 2 nodes, hence the device atomics on flush). Sums are
   fixed point: Apple GPUs before M2 have no native float atomics, and integer sums are order independent. */
FN int fx32(float v, float q) { return (int)rint(clamp(v * q, -2.0e9f, 2.0e9f)); }

kernel void p2g(constant StepParams &sp [[buffer(0)]], device const float *X [[buffer(1)]],
                device const float *V [[buffer(2)]], device const float *C [[buffer(3)]],
                device const float *F [[buffer(4)]], device const float *S [[buffer(5)]],
                device const int *M [[buffer(6)]], constant MatParams *mats [[buffer(7)]],
                device atomic_int *G [[buffer(8)]], device atomic_int *H [[buffer(9)]],
                device const uint *off [[buffer(10)]], device const uint *sorted [[buffer(11)]],
                uint b [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                uint tg [[threads_per_threadgroup]]) {
    const int NT = TILE * TILE * TILE;
    threadgroup atomic_int tile[NT * 5];
    uint a0 = off[b], a1 = off[b + 1];
    if (a0 == a1) return;
    for (int e = (int)t; e < NT * 5; e += (int)tg) atomic_store_explicit(&tile[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    StepParams P = sp;
    int nbx = nblocks_axis(P.nx), nby = nblocks_axis(P.ny);
    int ox = (int)(b % (uint)nbx) * BLOCK, oy = (int)((b / (uint)nbx) % (uint)nby) * BLOCK;
    int oz = (int)(b / (uint)(nbx * nby)) * BLOCK;
    for (uint i = a0 + t; i < a1; i += tg) {
        Splat o;
        if (!p2g_prep(sorted[i], &P, X, V, C, F, S, M, mats, &o)) continue;
        int lx = o.b[0] - ox, ly = o.b[1] - oy, lz = o.b[2] - oz;
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 3; j++)
                for (int ii = 0; ii < 3; ii++) {
                    float w = o.wx[ii] * o.wy[j] * o.wz[k];
                    V3 dp = v3((ii - o.f[0]) * P.dx, (j - o.f[1]) * P.dx, (k - o.f[2]) * P.dx);
                    V3 m = vadd(o.mv, mvec(o.Q, dp));
                    int e = ((lz + k) * TILE + (ly + j)) * TILE + (lx + ii);
                    atomic_fetch_add_explicit(&tile[e], fx32(w * m.x, P.qp), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[NT + e], fx32(w * m.y, P.qp), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[2 * NT + e], fx32(w * m.z, P.qp), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[3 * NT + e], fx32(w * o.mass, P.qm), memory_order_relaxed);
                    atomic_fetch_add_explicit(&tile[4 * NT + e], fx32(w * o.mT, P.qh), memory_order_relaxed);
                }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = (int)t; e < NT; e += (int)tg) {
        int m = atomic_load_explicit(&tile[3 * NT + e], memory_order_relaxed);
        if (m == 0) continue;
        int gx = ox + e % TILE, gy = oy + (e / TILE) % TILE, gz = oz + e / (TILE * TILE);
        if (gx >= P.nx || gy >= P.ny || gz >= P.nz) continue;
        int g = gidx(&P, gx, gy, gz);
        atomic_fetch_add_explicit(&G[g * 4], atomic_load_explicit(&tile[e], memory_order_relaxed), memory_order_relaxed);
        atomic_fetch_add_explicit(&G[g * 4 + 1], atomic_load_explicit(&tile[NT + e], memory_order_relaxed), memory_order_relaxed);
        atomic_fetch_add_explicit(&G[g * 4 + 2], atomic_load_explicit(&tile[2 * NT + e], memory_order_relaxed), memory_order_relaxed);
        atomic_fetch_add_explicit(&G[g * 4 + 3], m, memory_order_relaxed);
        atomic_fetch_add_explicit(&H[g], atomic_load_explicit(&tile[4 * NT + e], memory_order_relaxed), memory_order_relaxed);
    }
}

kernel void grid_update(constant StepParams &sp [[buffer(0)]], device float *G [[buffer(1)]],
                        device float *H [[buffer(2)]], constant ColliderDesc *cols [[buffer(3)]],
                        device const float *sdf [[buffer(4)]], uint g [[thread_position_in_grid]]) {
    StepParams P = sp;
    if (g >= (uint)(P.bn[0] * P.bn[1] * P.bn[2])) return;
    k_grid(box_node(&P, g), &P, G, H, cols, sdf);
}

kernel void g2p(constant StepParams &sp [[buffer(0)]], device float *X [[buffer(1)]], device float *V [[buffer(2)]],
                device float *C [[buffer(3)]], device float *F [[buffer(4)]], device float *S [[buffer(5)]],
                device const int *M [[buffer(6)]], constant MatParams *mats [[buffer(7)]],
                device const float *G [[buffer(8)]], device const float *H [[buffer(9)]],
                constant ColliderDesc *cols [[buffer(10)]], device const float *sdf [[buffer(11)]],
                device atomic_uint *stats [[buffer(12)]], uint p [[thread_position_in_grid]]) {
    StepParams P = sp;
    float speed = 0.0f;
    V3 x = v3(0, 0, 0);
    bool ok = (int)p < P.n_particles && k_g2p(p, &P, X, V, C, F, S, M, mats, G, H, cols, sdf, &speed, &x);
    reduce_stats(stats, &P, ok, speed, x, true);
}

kernel void markers(constant StepParams &sp [[buffer(0)]], device float *MX [[buffer(1)]],
                    device const float *G [[buffer(2)]], constant ColliderDesc *cols [[buffer(3)]],
                    device const float *sdf [[buffer(5)]],
                    device atomic_uint *stats [[buffer(4)]], uint q [[thread_position_in_grid]]) {
    StepParams P = sp;
    V3 x = v3(0, 0, 0);
    bool ok = (int)q < P.n_markers && k_markers(q, &P, MX, G, cols, sdf, &x);
    reduce_stats(stats, &P, ok, 0.0f, x, false);
}
