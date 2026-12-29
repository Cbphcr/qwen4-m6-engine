// ============================================================================
// qwen4-m6-engine: Hardware Matrix-Unit (simdgroup_float8x8) Prefill GEMM
//   + Zero-Spill 8-Token Grouped MoE Prefill Kernels (M = 9..128)
//
//   Dense Tile: BM=64 tokens x BN=32 output rows x BK=32 inner dim (FP32 MMA!)
//   4 simdgroups/TG (2x2 -> each sg computes 32x16 = 4x2 float8x8 tiles)
//   TG SRAM: sa[64][32] (8 KB) + sb[32][32] (4 KB) = 12 KB -> zero FP16 loss!
//
//   MoE Chunk-8: groups up to 8 tokens per expert chunk (128*8 = 1024 pairs
//   across 256 experts -> avg 4.0 tok/expert -> ~98% single-chunk -> 2x less DRAM!)
// ============================================================================

struct PrefillGemmParams {
    uint32_t K;
    uint32_t N;
    uint32_t M;
    uint32_t pad;
};

#define PREFILL_MMA_SETUP \
    const uint32_t m0 = tgpig.y * 64u; \
    const uint32_t n0 = tgpig.x * 32u; \
    const uint32_t M  = p.M, N = p.N, K = p.K; \
    if (m0 >= M || n0 >= N) return; \
    const uint32_t tid = sgitg * 32u + tiisg; \
    const uint32_t sg_m = (sgitg >> 1) * 32u; \
    const uint32_t sg_n = (sgitg & 1u) * 16u; \
    threadgroup float sa[64 * 32]; \
    threadgroup float sb[32 * 32]; \
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8>(0.0f)

#define PREFILL_LOAD_A(k0) \
    { \
        const uint32_t a_row0 = tid >> 2; \
        const uint32_t a_col  = (tid & 3u) * 8u; \
        const uint32_t a_row1 = a_row0 + 32u; \
        threadgroup float4 * dst0 = (threadgroup float4 *)(sa + a_row0 * 32u + a_col); \
        if (m0 + a_row0 < M) { \
            device const float4 * xp = (device const float4 *)(x + (uint64_t)(m0 + a_row0) * K + (k0) + a_col); \
            dst0[0] = xp[0]; dst0[1] = xp[1]; \
        } else { \
            dst0[0] = float4(0.0f); dst0[1] = float4(0.0f); \
        } \
        threadgroup float4 * dst1 = (threadgroup float4 *)(sa + a_row1 * 32u + a_col); \
        if (m0 + a_row1 < M) { \
            device const float4 * xp = (device const float4 *)(x + (uint64_t)(m0 + a_row1) * K + (k0) + a_col); \
            dst1[0] = xp[0]; dst1[1] = xp[1]; \
        } else { \
            dst1[0] = float4(0.0f); dst1[1] = float4(0.0f); \
        } \
    }

#define PREFILL_MMA_STEP \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint32_t kk = 0; kk < 32u; kk += 8u) { \
        simdgroup_float8x8 mb0, mb1, ma; \
        simdgroup_load(mb0, sb + (sg_n + 0u) * 32u + kk, 32, 0, true); \
        simdgroup_load(mb1, sb + (sg_n + 8u) * 32u + kk, 32, 0, true); \
        simdgroup_load(ma, sa + (sg_m +  0u) * 32u + kk, 32, 0, false); \
        simdgroup_multiply_accumulate(c00, ma, mb0, c00); \
        simdgroup_multiply_accumulate(c01, ma, mb1, c01); \
        simdgroup_load(ma, sa + (sg_m +  8u) * 32u + kk, 32, 0, false); \
        simdgroup_multiply_accumulate(c10, ma, mb0, c10); \
        simdgroup_multiply_accumulate(c11, ma, mb1, c11); \
        simdgroup_load(ma, sa + (sg_m + 16u) * 32u + kk, 32, 0, false); \
        simdgroup_multiply_accumulate(c20, ma, mb0, c20); \
        simdgroup_multiply_accumulate(c21, ma, mb1, c21); \
        simdgroup_load(ma, sa + (sg_m + 24u) * 32u + kk, 32, 0, false); \
        simdgroup_multiply_accumulate(c30, ma, mb0, c30); \
        simdgroup_multiply_accumulate(c31, ma, mb1, c31); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

// Reuse sb[32*32] as staging buffer for output store -> ZERO extra threadgroup SRAM!
#define PREFILL_STORE_C \
    { \
        const uint32_t sc_r = (sgitg >> 1) * 16u; \
        const uint32_t sc_c = (sgitg & 1u) * 16u; \
        simdgroup_store(c00, sb + (sc_r + 0u) * 32u + sc_c + 0u, 32, 0, false); \
        simdgroup_store(c01, sb + (sc_r + 0u) * 32u + sc_c + 8u, 32, 0, false); \
        simdgroup_store(c10, sb + (sc_r + 8u) * 32u + sc_c + 0u, 32, 0, false); \
        simdgroup_store(c11, sb + (sc_r + 8u) * 32u + sc_c + 8u, 32, 0, false); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint32_t lr = tid >> 2; \
        const uint32_t lc = (tid & 3u) * 8u; \
        const uint32_t gm = m0 + ((lr < 16u) ? lr : (lr + 16u)); \
        if (gm < M) { \
            for (uint32_t j = 0; j < 8u; ++j) { \
                const uint32_t gn = n0 + lc + j; \
                if (gn < N) y[(uint64_t)gm * N + gn] = sb[lr * 32u + lc + j]; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        simdgroup_store(c20, sb + (sc_r + 0u) * 32u + sc_c + 0u, 32, 0, false); \
        simdgroup_store(c21, sb + (sc_r + 0u) * 32u + sc_c + 8u, 32, 0, false); \
        simdgroup_store(c30, sb + (sc_r + 8u) * 32u + sc_c + 0u, 32, 0, false); \
        simdgroup_store(c31, sb + (sc_r + 8u) * 32u + sc_c + 8u, 32, 0, false); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint32_t gm2 = m0 + ((lr < 16u) ? (lr + 16u) : (lr + 32u)); \
        if (gm2 < M) { \
            for (uint32_t j = 0; j < 8u; ++j) { \
                const uint32_t gn = n0 + lc + j; \
                if (gn < N) y[(uint64_t)gm2 * N + gn] = sb[lr * 32u + lc + j]; \
            } \
        } \
    }

// ----------------------------------------------------------------------------
// 1. SoA Q8_0 Prefill GEMM (BM=64, BN=32, BK=32, FP32 MMA)
// ----------------------------------------------------------------------------
kernel void prefill_gemm_q8_0(
        constant PrefillGemmParams & p [[buffer(0)]],
        device const uint4 * qs        [[buffer(1)]],
        device const half  * d_arr     [[buffer(2)]],
        device const float * x         [[buffer(3)]],
        device       float * y         [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    PREFILL_MMA_SETUP;
    const uint32_t nb = K >> 5;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;

    for (uint32_t kb = 0; kb < nb; ++kb) {
        PREFILL_LOAD_A(kb * 32u);
        threadgroup float * dst = sb + b_row * 32u + b_sub * 8u;
        if (grow < N) {
            const uint64_t idx = (uint64_t)grow * nb + kb;
            const uint4 qv = qs[(idx << 1) + (b_sub >> 1)];
            const uint2 q2 = (b_sub & 1u) ? qv.zw : qv.xy;
            const float d  = (float)d_arr[idx];
            const char4 c0 = as_type<char4>(q2.x), c1 = as_type<char4>(q2.y);
            dst[0]=(float)c0.x*d; dst[1]=(float)c0.y*d; dst[2]=(float)c0.z*d; dst[3]=(float)c0.w*d;
            dst[4]=(float)c1.x*d; dst[5]=(float)c1.y*d; dst[6]=(float)c1.z*d; dst[7]=(float)c1.w*d;
        } else {
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
        PREFILL_MMA_STEP;
    }
    PREFILL_STORE_C;
}

// ----------------------------------------------------------------------------
// 2. SoA Q4_K Prefill GEMM (BM=64, BN=32, BK=32, FP32 MMA)
// ----------------------------------------------------------------------------
kernel void prefill_gemm_q4_k(
        constant PrefillGemmParams & p [[buffer(0)]],
        device const uint8_t * qs      [[buffer(1)]],
        device const Q4KMeta * meta    [[buffer(2)]],
        device const float   * x       [[buffer(3)]],
        device       float   * y       [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    PREFILL_MMA_SETUP;
    const uint32_t nb = K >> 8;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;

    for (uint32_t k32 = 0; k32 < (K >> 5); ++k32) {
        PREFILL_LOAD_A(k32 * 32u);
        threadgroup float * dst = sb + b_row * 32u + b_sub * 8u;
        if (grow < N) {
            const uint32_t ib    = k32 >> 3;
            const uint32_t sub32 = k32 & 7u;
            const uint32_t grp   = sub32 >> 1;
            const uint32_t is_hi = sub32 & 1u;
            const uint64_t idx   = (uint64_t)grow * nb + ib;
            const Q4KMeta mt     = meta[idx];
            const float dl = (float)mt.d * (float)mt.sc[sub32];
            const float ml = (float)mt.dmin * (float)mt.mn[sub32];
            device const uint8_t * qp = qs + idx * 128u + grp * 32u + b_sub * 8u;
            for (int i = 0; i < 8; ++i) {
                const uint8_t q = is_hi ? (qp[i] >> 4) : (qp[i] & 0x0Fu);
                dst[i] = dl * (float)q - ml;
            }
        } else {
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
        PREFILL_MMA_STEP;
    }
    PREFILL_STORE_C;
}

// ----------------------------------------------------------------------------
// 3. SoA Q5_K Prefill GEMM (BM=64, BN=32, BK=32, FP32 MMA)
// ----------------------------------------------------------------------------
kernel void prefill_gemm_q5_k(
        constant PrefillGemmParams & p [[buffer(0)]],
        device const uint8_t * qs      [[buffer(1)]],
        device const uint8_t * qh      [[buffer(2)]],
        device const Q4KMeta * meta    [[buffer(3)]],
        device const float   * x       [[buffer(4)]],
        device       float   * y       [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    PREFILL_MMA_SETUP;
    const uint32_t nb = K >> 8;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;

    for (uint32_t k32 = 0; k32 < (K >> 5); ++k32) {
        PREFILL_LOAD_A(k32 * 32u);
        threadgroup float * dst = sb + b_row * 32u + b_sub * 8u;
        if (grow < N) {
            const uint32_t ib    = k32 >> 3;
            const uint32_t sub32 = k32 & 7u;
            const uint32_t grp   = sub32 >> 1;
            const uint32_t is_hi = sub32 & 1u;
            const uint8_t  hmask = (uint8_t)(1u << sub32);
            const uint64_t idx   = (uint64_t)grow * nb + ib;
            const Q4KMeta mt     = meta[idx];
            const float dl = (float)mt.d * (float)mt.sc[sub32];
            const float ml = (float)mt.dmin * (float)mt.mn[sub32];
            device const uint8_t * qp = qs + idx * 128u + grp * 32u + b_sub * 8u;
            device const uint8_t * hp = qh + idx * 32u + b_sub * 8u;
            for (int i = 0; i < 8; ++i) {
                const uint8_t q = (is_hi ? (qp[i] >> 4) : (qp[i] & 0x0Fu)) + ((hp[i] & hmask) ? 16u : 0u);
                dst[i] = dl * (float)q - ml;
            }
        } else {
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
        PREFILL_MMA_STEP;
    }
    PREFILL_STORE_C;
}

// ----------------------------------------------------------------------------
// 4. SoA Q6_K Prefill GEMM (BM=64, BN=32, BK=32, FP32 MMA)
// ----------------------------------------------------------------------------
kernel void prefill_gemm_q6_k(
        constant PrefillGemmParams & p [[buffer(0)]],
        device const uint8_t * ql      [[buffer(1)]],
        device const uint8_t * qh      [[buffer(2)]],
        device const int8_t  * sc      [[buffer(3)]],
        device const half    * d_ar    [[buffer(4)]],
        device const float   * x       [[buffer(5)]],
        device       float   * y       [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    PREFILL_MMA_SETUP;
    const uint32_t nb = K >> 8;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;

    for (uint32_t k32 = 0; k32 < (K >> 5); ++k32) {
        PREFILL_LOAD_A(k32 * 32u);
        threadgroup float * dst = sb + b_row * 32u + b_sub * 8u;
        if (grow < N) {
            const uint32_t ib    = k32 >> 3;
            const uint32_t sub32 = k32 & 7u;
            const uint32_t ip    = sub32 >> 2;
            const uint32_t quad  = sub32 & 3u;
            const uint64_t idx   = (uint64_t)grow * nb + ib;
            const float d        = (float)d_ar[idx];
            device const uint8_t * qlp = ql + idx * 128u + ip * 64u + ((quad & 1u) ? 32u : 0u);
            device const uint8_t * qhp = qh + idx * 64u  + ip * 32u;
            device const int8_t  * scp = sc + idx * 16u  + ip * 8u + quad * 2u;
            const uint32_t l0 = b_sub * 8u;
            const float dl = d * (float)scp[l0 >> 4];
            const uint32_t hshift = quad * 2u;
            const bool hi_nib = (quad >= 2u);
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t l = l0 + i;
                const uint8_t lo4 = hi_nib ? (qlp[l] >> 4) : (qlp[l] & 0x0Fu);
                const uint8_t hi2 = (qhp[l] >> hshift) & 3u;
                const int qv = (int)(lo4 | (hi2 << 4)) - 32;
                dst[i] = dl * (float)qv;
            }
        } else {
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
        PREFILL_MMA_STEP;
    }
    PREFILL_STORE_C;
}

// ----------------------------------------------------------------------------
// 5. SoA BF16 Prefill GEMM (BM=64, BN=32, BK=32, FP32 MMA)
// ----------------------------------------------------------------------------
kernel void prefill_gemm_bf16(
        constant PrefillGemmParams & p [[buffer(0)]],
        device const uint16_t * W      [[buffer(1)]],
        device const float    * x      [[buffer(2)]],
        device       float    * y      [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    PREFILL_MMA_SETUP;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;

    for (uint32_t k0 = 0; k0 < K; k0 += 32u) {
        PREFILL_LOAD_A(k0);
        threadgroup float * dst = sb + b_row * 32u + b_sub * 8u;
        if (grow < N) {
            device const uint16_t * wp = W + (uint64_t)grow * K + k0 + b_sub * 8u;
            for (int i = 0; i < 8; ++i) {
                dst[i] = as_type<float>((uint32_t)wp[i] << 16);
            }
        } else {
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
        PREFILL_MMA_STEP;
    }
    PREFILL_STORE_C;
}

#undef PREFILL_MMA_SETUP
#undef PREFILL_LOAD_A
#undef PREFILL_MMA_STEP
#undef PREFILL_STORE_C

// ----------------------------------------------------------------------------
// 6. Generalized Parallel MoE Chunk Builders (Chunk-4 for M<=8, Chunk-8 for M>8!)
// ----------------------------------------------------------------------------
kernel void moe_route_chunks_dual_v3(
        constant MoeParams & p        [[buffer(0)]],
        device const int32_t * ids    [[buffer(1)]],
        device ExpertChunk   * chunks [[buffer(2)]],
        device uint32_t      * gpairs [[buffer(3)]],
        device IndirectArgs  * indir  [[buffer(4)]],
        uint   tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint32_t sg_cnt_sums[8];
    threadgroup uint32_t sg_chk_sums[8];
    threadgroup atomic_uint cursors[256];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_pairs = p.n_tokens * p.k_active;
    for (uint32_t pi = tid; pi < n_pairs; pi += 256u) {
        atomic_fetch_add_explicit(&counts[(uint32_t)ids[pi]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint32_t n_chk = (c + 3u) >> 2;

    uint32_t p_cnt = simd_prefix_exclusive_sum(c);
    uint32_t p_chk = simd_prefix_exclusive_sum(n_chk);
    if (tiisg == 31u) {
        sg_cnt_sums[sgitg] = p_cnt + c;
        sg_chk_sums[sgitg] = p_chk + n_chk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < 8u) {
        uint32_t sc = sg_cnt_sums[tiisg];
        uint32_t sk = sg_chk_sums[tiisg];
        sg_cnt_sums[tiisg] = simd_prefix_exclusive_sum(sc);
        sg_chk_sums[tiisg] = simd_prefix_exclusive_sum(sk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t off = p_cnt + sg_cnt_sums[sgitg];
    const uint32_t chk_base = p_chk + sg_chk_sums[sgitg];
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);

    for (uint32_t k = 0; k < n_chk; ++k) {
        const uint32_t rem = c - (k << 2);
        chunks[chk_base + k] = { tid, off + (k << 2), min(4u, rem), 0u };
    }
    if (tid == 255u) {
        const uint32_t tot_chk = chk_base + n_chk;
        indir[0].tg_x = (p.N + 3u) / 4u;
        indir[0].tg_y = tot_chk;
        indir[0].tg_z = 1u;
        indir[1].tg_x = (p.K + 15u) / 16u;
        indir[1].tg_y = tot_chk;
        indir[1].tg_z = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t pi = tid; pi < n_pairs; pi += 256u) {
        const uint32_t e = (uint32_t)ids[pi];
        const uint32_t dst_i = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        gpairs[dst_i] = pi;
    }
}

// Chunk-16 builder for Hardware-MMA MoE prefill (M = 9..256):
//   100% atomic-free & deterministic (zero race conditions, non-divergent prefix sum!)
//   Indirect Grid: [0]=gate+up (512/32=16, n_chunks, 1), [1]=down (2048/32=64, n_chunks, 1)
kernel void moe_route_chunks_c16(
        constant MoeParams & p        [[buffer(0)]],
        device const int32_t * ids    [[buffer(1)]],
        device ExpertChunk   * chunks [[buffer(2)]],
        device uint32_t      * gpairs [[buffer(3)]],
        device IndirectArgs  * indir  [[buffer(4)]],
        uint   tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup int32_t  sh_ids[2048]; // supports up to M=256 (2048 pairs), 8 KB
    threadgroup uint32_t sg_cnt_sums[8];
    threadgroup uint32_t sg_chk_sums[8];

    const uint32_t n_pairs = p.n_tokens * p.k_active;
    for (uint32_t pi = tid; pi < n_pairs; pi += 256u) {
        sh_ids[pi] = ids[pi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread tid (= expert e in 0..255) counts its assigned pairs deterministically!
    uint32_t c = 0u;
    const int32_t my_e = (int32_t)tid;
    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
        c += (uint32_t)(sh_ids[pi] == my_e);
    }
    const uint32_t n_chk = (c + 15u) >> 4;

    uint32_t p_cnt = simd_prefix_exclusive_sum(c);
    uint32_t p_chk = simd_prefix_exclusive_sum(n_chk);
    if (tiisg == 31u) {
        sg_cnt_sums[sgitg] = p_cnt + c;
        sg_chk_sums[sgitg] = p_chk + n_chk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Non-divergent simd_prefix_exclusive_sum across ALL 32 lanes of simdgroup 0!
    if (sgitg == 0u) {
        uint32_t sc = (tiisg < 8u) ? sg_cnt_sums[tiisg] : 0u;
        uint32_t sk = (tiisg < 8u) ? sg_chk_sums[tiisg] : 0u;
        uint32_t psc = simd_prefix_exclusive_sum(sc);
        uint32_t psk = simd_prefix_exclusive_sum(sk);
        if (tiisg < 8u) {
            sg_cnt_sums[tiisg] = psc;
            sg_chk_sums[tiisg] = psk;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t off = p_cnt + sg_cnt_sums[sgitg];
    const uint32_t chk_base = p_chk + sg_chk_sums[sgitg];

    for (uint32_t k = 0; k < n_chk; ++k) {
        const uint32_t rem = c - (k << 4);
        chunks[chk_base + k] = { tid, off + (k << 4), min(16u, rem), 0u };
    }
    if (tid == 255u) {
        const uint32_t tot_chk = chk_base + n_chk;
        indir[0].tg_x = (p.N + 31u) / 32u;  // 512/32 = 16
        indir[0].tg_y = tot_chk;
        indir[0].tg_z = 1u;
        indir[1].tg_x = (p.K + 31u) / 32u;  // 2048/32 = 64
        indir[1].tg_y = tot_chk;
        indir[1].tg_z = 1u;
    }

    // Write gpairs in deterministic ascending pi order (zero atomics!)
    if (c > 0u) {
        uint32_t dst_i = off;
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            if (sh_ids[pi] == my_e) {
                gpairs[dst_i++] = pi;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Hardware Matrix-Unit (simdgroup_float8x8) Chunk-16 Grouped MoE Kernels!
//    Tile: BM=16 tokens x BN=32 output rows x BK=32 inner dim
//    4 simdgroups/TG -> each sg owns 16x8 = 2 float8x8 tiles (ZERO spills!)
//    TG SRAM: sa[16][32] (2 KB) + sb[32][32] (4 KB) = 6 KB (100% occupancy!)
// ----------------------------------------------------------------------------
#define MOE_MMA_DEQ_IQ3XXS(dst_sb, qs_a, gas_a, d_a) \
    if (grow < p.N) { \
        const uint64_t bidx = ((uint64_t)exp_id * p.N + grow) * nb + ib; \
        const uint32_t aux  = gas_a[(bidx << 3) + sub32]; \
        const float    dl   = (float)d_a[bidx] * (0.5f + (float)(aux >> 28)) * 0.5f; \
        const uint32_t h16  = b_sub >> 1; \
        const uint32_t h8   = b_sub & 1u; \
        const uint32_t qw   = qs_a[(bidx << 4) + (sub32 << 1) + h16] >> (16u * h8); \
        const uint32_t sg   = ksigns_iq2xs[(aux >> (14u * h16 + 7u * h8)) & 127u]; \
        const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu])) * dl; \
        const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8) & 0xFFu])) * dl; \
        const float4 w0 = select(f0, -f0, bool4(sg & 1u, sg & 2u, sg & 4u, sg & 8u)); \
        const float4 w1 = select(f1, -f1, bool4(sg & 16u, sg & 32u, sg & 64u, sg & 128u)); \
        threadgroup float4 * d4 = (threadgroup float4 *)(dst_sb); \
        d4[0] = w0; d4[1] = w1; \
    } else { \
        threadgroup float4 * d4 = (threadgroup float4 *)(dst_sb); \
        d4[0] = float4(0.0f); d4[1] = float4(0.0f); \
    }

#define MOE_MMA_DEQ_IQ2S(dst_sb, qs_a, sg_a, qh_a, sc_a, d_a) \
    if (grow < p.N) { \
        const uint64_t bidx = ((uint64_t)exp_id * p.N + grow) * nb + ib; \
        const uint32_t h16  = b_sub >> 1; \
        const uint32_t q8   = (qs_a[(bidx << 3) + sub32] >> (8u * b_sub)) & 0xFFu; \
        const uint32_t sg   = (sg_a[(bidx << 3) + sub32] >> (8u * b_sub)) & 0xFFu; \
        const uint32_t qh2  = (((uint32_t)qh_a[(bidx << 3) + sub32] >> (2u * b_sub)) & 3u) << 8; \
        const uint32_t scb  = (uint32_t)sc_a[(bidx << 3) + sub32]; \
        const float    dl   = (float)d_a[bidx] * (0.5f + (float)(h16 ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f; \
        const uint64_t gr   = iq2s_grid[q8 | qh2]; \
        const float4 f0 = float4(as_type<uchar4>((uint32_t)gr)) * dl; \
        const float4 f1 = float4(as_type<uchar4>((uint32_t)(gr >> 32))) * dl; \
        const float4 w0 = select(f0, -f0, bool4(sg & 1u, sg & 2u, sg & 4u, sg & 8u)); \
        const float4 w1 = select(f1, -f1, bool4(sg & 16u, sg & 32u, sg & 64u, sg & 128u)); \
        threadgroup float4 * d4 = (threadgroup float4 *)(dst_sb); \
        d4[0] = w0; d4[1] = w1; \
    } else { \
        threadgroup float4 * d4 = (threadgroup float4 *)(dst_sb); \
        d4[0] = float4(0.0f); d4[1] = float4(0.0f); \
    }

#define MOE_MMA_DEQ_IQ3S(dst_sb, qs_a, sg_a, qh_a, sc_a, d_a) \
    if (grow < p.N) { \
        const uint64_t bidx = ((uint64_t)exp_id * p.N + grow) * nb + ib; \
        const uint32_t q16  = (uint32_t)(qs_a[(bidx << 3) + sub32] >> (16u * b_sub)); \
        const uint32_t sg   = (sg_a[(bidx << 3) + sub32] >> (8u * b_sub)) & 0xFFu; \
        const uint32_t qhb  = (uint32_t)qh_a[(bidx << 3) + sub32]; \
        const uint32_t g0   = (q16 & 0xFFu) | (((qhb >> (2u * b_sub)) & 1u) << 8); \
        const uint32_t g1   = ((q16 >> 8) & 0xFFu) | (((qhb >> (2u * b_sub + 1u)) & 1u) << 8); \
        const uint32_t scb  = (uint32_t)sc_a[(bidx << 2) + (sub32 >> 1)]; \
        const float    dl   = (float)d_a[bidx] * (float)(1u + 2u * ((sub32 & 1u) ? (scb >> 4) : (scb & 0x0Fu))); \
        const float4 f0 = float4(as_type<uchar4>(iq3s_grid[g0])) * dl; \
        const float4 f1 = float4(as_type<uchar4>(iq3s_grid[g1])) * dl; \
        const float4 w0 = select(f0, -f0, bool4(sg & 1u, sg & 2u, sg & 4u, sg & 8u)); \
        const float4 w1 = select(f1, -f1, bool4(sg & 16u, sg & 32u, sg & 64u, sg & 128u)); \
        threadgroup float4 * d4 = (threadgroup float4 *)(dst_sb); \
        d4[0] = w0; d4[1] = w1; \
    } else { \
        threadgroup float4 * d4 = (threadgroup float4 *)(dst_sb); \
        d4[0] = float4(0.0f); d4[1] = float4(0.0f); \
    }

#define MOE_MMA_GU_EPILOGUE \
    simdgroup_store(cg0, sb + 0u * 32u + sgitg * 8u, 32, 0, false); \
    if (cnt > 8u) simdgroup_store(cg1, sb + 8u * 32u + sgitg * 8u, 32, 0, false); \
    simdgroup_store(cu0, sb + 16u * 32u + sgitg * 8u, 32, 0, false); \
    if (cnt > 8u) simdgroup_store(cu1, sb + 24u * 32u + sgitg * 8u, 32, 0, false); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    { \
        const uint32_t r0 = tid >> 3; \
        const uint32_t c0 = (tid & 7u) * 4u; \
        if (r0 < cnt) { \
            const uint32_t pv = sh_p[r0]; \
            for (uint32_t j = 0; j < 4u; ++j) { \
                const uint32_t gn = n0 + c0 + j; \
                if (gn < p.N) { \
                    const float gv = sb[r0 * 32u + c0 + j]; \
                    const float uv = sb[(16u + r0) * 32u + c0 + j]; \
                    hidden[(uint64_t)pv * p.N + gn] = (gv / (1.0f + exp(-gv))) * uv; \
                } \
            } \
        } \
    }

kernel void moe_mma_iq3_xxs_gu_c16(
        constant MoeParams & p            [[buffer(0)]],
        device const uint32_t    * g_qs   [[buffer(1)]],
        device const uint32_t    * g_gas  [[buffer(2)]],
        device const half        * g_d    [[buffer(3)]],
        device const uint32_t    * u_qs   [[buffer(4)]],
        device const uint32_t    * u_gas  [[buffer(5)]],
        device const half        * u_d    [[buffer(6)]],
        device const ExpertChunk * chunks [[buffer(7)]],
        device const uint32_t    * gpairs [[buffer(8)]],
        device const float4      * x      [[buffer(9)]],
        device       float       * hidden [[buffer(10)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t n0  = tgpig.x * 32u;
    const uint32_t tid = sgitg * 32u + tiisg;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt    = chk.cnt;
    const uint32_t exp_id = chk.exp_id;
    const uint32_t nb     = p.K >> 8;
    const uint32_t k4     = p.K >> 2;

    threadgroup uint32_t sh_p[16], sh_t[16];
    if (tid < cnt) {
        const uint32_t pv = gpairs[chk.p_beg + tid];
        sh_p[tid] = pv;
        sh_t[tid] = pv / p.k_active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sa[16 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 cg0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 cg1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 cu0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 cu1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const uint32_t a_row = tid >> 3;      // 0..15 (16 tokens)
    const uint32_t a_f4  = tid & 7u;      // 0..7 (32 floats = 8 float4s)
    const uint32_t b_row = tid >> 2;      // 0..31 (32 output rows)
    const uint32_t b_sub = tid & 3u;      // 0..3 (8 weights)
    const uint32_t grow  = n0 + b_row;
    const uint32_t sg_n  = sgitg * 8u;

    for (uint32_t k32 = 0; k32 < (p.K >> 5); ++k32) {
        const uint32_t ib    = k32 >> 3;
        const uint32_t sub32 = k32 & 7u;
        ((threadgroup float4 *)(sa + a_row * 32u))[a_f4] =
            (a_row < cnt) ? x[(uint64_t)sh_t[a_row] * k4 + (k32 << 3) + a_f4] : float4(0.0f);

        // Gate weights -> sb -> MMA
        MOE_MMA_DEQ_IQ3XXS(sb + b_row * 32u + b_sub * 8u, g_qs, g_gas, g_d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(mb, sb + sg_n * 32u + kk, 32, 0, true);
            simdgroup_load(ma, sa + 0u * 32u + kk, 32, 0, false);
            simdgroup_multiply_accumulate(cg0, ma, mb, cg0);
            if (cnt > 8u) {
                simdgroup_load(ma, sa + 8u * 32u + kk, 32, 0, false);
                simdgroup_multiply_accumulate(cg1, ma, mb, cg1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Up weights -> sb -> MMA (reuses sa already in SRAM!)
        MOE_MMA_DEQ_IQ3XXS(sb + b_row * 32u + b_sub * 8u, u_qs, u_gas, u_d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(mb, sb + sg_n * 32u + kk, 32, 0, true);
            simdgroup_load(ma, sa + 0u * 32u + kk, 32, 0, false);
            simdgroup_multiply_accumulate(cu0, ma, mb, cu0);
            if (cnt > 8u) {
                simdgroup_load(ma, sa + 8u * 32u + kk, 32, 0, false);
                simdgroup_multiply_accumulate(cu1, ma, mb, cu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MOE_MMA_GU_EPILOGUE;
}

kernel void moe_mma_iq2_s_gu_c16(
        constant MoeParams & p             [[buffer(0)]],
        device const uint32_t    * g_qs    [[buffer(1)]],
        device const uint32_t    * g_signs [[buffer(2)]],
        device const uint8_t     * g_qh    [[buffer(3)]],
        device const uint8_t     * g_sc    [[buffer(4)]],
        device const half        * g_d     [[buffer(5)]],
        device const uint32_t    * u_qs    [[buffer(6)]],
        device const uint32_t    * u_signs [[buffer(7)]],
        device const uint8_t     * u_qh    [[buffer(8)]],
        device const uint8_t     * u_sc    [[buffer(9)]],
        device const half        * u_d     [[buffer(10)]],
        device const ExpertChunk * chunks  [[buffer(11)]],
        device const uint32_t    * gpairs  [[buffer(12)]],
        device const float4      * x       [[buffer(13)]],
        device       float       * hidden  [[buffer(14)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t n0  = tgpig.x * 32u;
    const uint32_t tid = sgitg * 32u + tiisg;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt    = chk.cnt;
    const uint32_t exp_id = chk.exp_id;
    const uint32_t nb     = p.K >> 8;
    const uint32_t k4     = p.K >> 2;

    threadgroup uint32_t sh_p[16], sh_t[16];
    if (tid < cnt) {
        const uint32_t pv = gpairs[chk.p_beg + tid];
        sh_p[tid] = pv;
        sh_t[tid] = pv / p.k_active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sa[16 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 cg0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 cg1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 cu0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 cu1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const uint32_t a_row = tid >> 3;
    const uint32_t a_f4  = tid & 7u;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;
    const uint32_t sg_n  = sgitg * 8u;

    for (uint32_t k32 = 0; k32 < (p.K >> 5); ++k32) {
        const uint32_t ib    = k32 >> 3;
        const uint32_t sub32 = k32 & 7u;
        ((threadgroup float4 *)(sa + a_row * 32u))[a_f4] =
            (a_row < cnt) ? x[(uint64_t)sh_t[a_row] * k4 + (k32 << 3) + a_f4] : float4(0.0f);

        MOE_MMA_DEQ_IQ2S(sb + b_row * 32u + b_sub * 8u, g_qs, g_signs, g_qh, g_sc, g_d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(mb, sb + sg_n * 32u + kk, 32, 0, true);
            simdgroup_load(ma, sa + 0u * 32u + kk, 32, 0, false);
            simdgroup_multiply_accumulate(cg0, ma, mb, cg0);
            if (cnt > 8u) {
                simdgroup_load(ma, sa + 8u * 32u + kk, 32, 0, false);
                simdgroup_multiply_accumulate(cg1, ma, mb, cg1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MOE_MMA_DEQ_IQ2S(sb + b_row * 32u + b_sub * 8u, u_qs, u_signs, u_qh, u_sc, u_d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(mb, sb + sg_n * 32u + kk, 32, 0, true);
            simdgroup_load(ma, sa + 0u * 32u + kk, 32, 0, false);
            simdgroup_multiply_accumulate(cu0, ma, mb, cu0);
            if (cnt > 8u) {
                simdgroup_load(ma, sa + 8u * 32u + kk, 32, 0, false);
                simdgroup_multiply_accumulate(cu1, ma, mb, cu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MOE_MMA_GU_EPILOGUE;
}

#define MOE_MMA_DOWN_EPILOGUE \
    simdgroup_store(c0, sb + 0u * 32u + sgitg * 8u, 32, 0, false); \
    if (cnt > 8u) simdgroup_store(c1, sb + 8u * 32u + sgitg * 8u, 32, 0, false); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    { \
        const uint32_t r0 = tid >> 3; \
        const uint32_t c0i = (tid & 7u) * 4u; \
        if (r0 < cnt) { \
            const uint32_t pv = sh_p[r0]; \
            const float    rw = sh_w[r0]; \
            for (uint32_t j = 0; j < 4u; ++j) { \
                const uint32_t gn = n0 + c0i + j; \
                if (gn < p.N) y[(uint64_t)pv * p.N + gn] = sb[r0 * 32u + c0i + j] * rw; \
            } \
        } \
    }

kernel void moe_mma_iq3_xxs_down_c16(
        constant MoeParams & p            [[buffer(0)]],
        device const uint32_t    * qs     [[buffer(1)]],
        device const uint32_t    * gas    [[buffer(2)]],
        device const half        * d_ar   [[buffer(3)]],
        device const ExpertChunk * chunks [[buffer(4)]],
        device const uint32_t    * gpairs [[buffer(5)]],
        device const float4      * hidden [[buffer(6)]],
        device const float       * topk_w [[buffer(7)]],
        device       float       * y      [[buffer(8)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t n0  = tgpig.x * 32u;
    const uint32_t tid = sgitg * 32u + tiisg;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt    = chk.cnt;
    const uint32_t exp_id = chk.exp_id;
    const uint32_t nb     = p.K >> 8; // 2
    const uint32_t k4     = p.K >> 2; // 128

    threadgroup uint32_t sh_p[16];
    threadgroup float    sh_w[16];
    if (tid < cnt) {
        const uint32_t pv = gpairs[chk.p_beg + tid];
        sh_p[tid] = pv;
        sh_w[tid] = topk_w[pv];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sa[16 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const uint32_t a_row = tid >> 3;
    const uint32_t a_f4  = tid & 7u;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;
    const uint32_t sg_n  = sgitg * 8u;

    for (uint32_t k32 = 0; k32 < (p.K >> 5); ++k32) {
        const uint32_t ib    = k32 >> 3;
        const uint32_t sub32 = k32 & 7u;
        ((threadgroup float4 *)(sa + a_row * 32u))[a_f4] =
            (a_row < cnt) ? hidden[(uint64_t)sh_p[a_row] * k4 + (k32 << 3) + a_f4] : float4(0.0f);

        MOE_MMA_DEQ_IQ3XXS(sb + b_row * 32u + b_sub * 8u, qs, gas, d_ar);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(mb, sb + sg_n * 32u + kk, 32, 0, true);
            simdgroup_load(ma, sa + 0u * 32u + kk, 32, 0, false);
            simdgroup_multiply_accumulate(c0, ma, mb, c0);
            if (cnt > 8u) {
                simdgroup_load(ma, sa + 8u * 32u + kk, 32, 0, false);
                simdgroup_multiply_accumulate(c1, ma, mb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MOE_MMA_DOWN_EPILOGUE;
}

kernel void moe_mma_iq3_s_down_c16(
        constant MoeParams & p            [[buffer(0)]],
        device const uint64_t    * qs     [[buffer(1)]],
        device const uint32_t    * signs  [[buffer(2)]],
        device const uint8_t     * qh     [[buffer(3)]],
        device const uint8_t     * scales [[buffer(4)]],
        device const half        * d_ar   [[buffer(5)]],
        device const ExpertChunk * chunks [[buffer(6)]],
        device const uint32_t    * gpairs [[buffer(7)]],
        device const float4      * hidden [[buffer(8)]],
        device const float       * topk_w [[buffer(9)]],
        device       float       * y      [[buffer(10)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t n0  = tgpig.x * 32u;
    const uint32_t tid = sgitg * 32u + tiisg;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt    = chk.cnt;
    const uint32_t exp_id = chk.exp_id;
    const uint32_t nb     = p.K >> 8;
    const uint32_t k4     = p.K >> 2;

    threadgroup uint32_t sh_p[16];
    threadgroup float    sh_w[16];
    if (tid < cnt) {
        const uint32_t pv = gpairs[chk.p_beg + tid];
        sh_p[tid] = pv;
        sh_w[tid] = topk_w[pv];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sa[16 * 32];
    threadgroup float sb[32 * 32];
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const uint32_t a_row = tid >> 3;
    const uint32_t a_f4  = tid & 7u;
    const uint32_t b_row = tid >> 2;
    const uint32_t b_sub = tid & 3u;
    const uint32_t grow  = n0 + b_row;
    const uint32_t sg_n  = sgitg * 8u;

    for (uint32_t k32 = 0; k32 < (p.K >> 5); ++k32) {
        const uint32_t ib    = k32 >> 3;
        const uint32_t sub32 = k32 & 7u;
        ((threadgroup float4 *)(sa + a_row * 32u))[a_f4] =
            (a_row < cnt) ? hidden[(uint64_t)sh_p[a_row] * k4 + (k32 << 3) + a_f4] : float4(0.0f);

        MOE_MMA_DEQ_IQ3S(sb + b_row * 32u + b_sub * 8u, qs, signs, qh, scales, d_ar);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(mb, sb + sg_n * 32u + kk, 32, 0, true);
            simdgroup_load(ma, sa + 0u * 32u + kk, 32, 0, false);
            simdgroup_multiply_accumulate(c0, ma, mb, c0);
            if (cnt > 8u) {
                simdgroup_load(ma, sa + 8u * 32u + kk, 32, 0, false);
                simdgroup_multiply_accumulate(c1, ma, mb, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MOE_MMA_DOWN_EPILOGUE;
}

#undef MOE_MMA_DEQ_IQ3XXS
#undef MOE_MMA_DEQ_IQ2S
#undef MOE_MMA_DEQ_IQ3S
#undef MOE_MMA_GU_EPILOGUE
#undef MOE_MMA_DOWN_EPILOGUE

// ----------------------------------------------------------------------------
// 8. Prefill Shared Expert Aux Kernels (SwiGLU + Gate + MoE Reduce)
// ----------------------------------------------------------------------------
kernel void shexp_swiglu_and_gate_f32(
        constant GemvParams & p   [[buffer(0)]],
        device const float * g    [[buffer(1)]],
        device const float * u    [[buffer(2)]],
        device const float4 * sgw [[buffer(3)]],
        device const float4 * x   [[buffer(4)]],
        device       float * hid  [[buffer(5)]],
        device       float * shg  [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t idx = tgpig.x * 256u + tiitg;
    if (idx < p.N) {
        const uint64_t o = (uint64_t)tok * p.N + idx;
        const float gv = g[o];
        hid[o] = (gv / (1.0f + exp(-gv))) * u[o];
    }
    if (tgpig.x == 0u) {
        device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);
        float acc = 0.0f;
        for (uint32_t i = tiitg; i < (p.K >> 2); i += 256u) acc += dot(sgw[i], xp[i]);
        acc = simd_sum(acc);
        threadgroup float sg[8];
        if (tiisg == 0) sg[sgitg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            float tot = 0.0f;
            for (int s = 0; s < 8; ++s) tot += sg[s];
            shg[tok] = 1.0f / (1.0f + exp(-tot));
        }
    }
}

kernel void moe_reduce_add_prefill_f32(
        constant GemvParams & p   [[buffer(0)]],
        device const float * shd  [[buffer(1)]],
        device const float * shg  [[buffer(2)]],
        device const float * mdw  [[buffer(3)]],
        device       float * out  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t i   = tgpig.x * 256u + tiitg;
    const uint32_t tok = tgpig.y;
    if (i >= p.N) return;
    float res = shd[(uint64_t)tok * p.N + i] * shg[tok];
    const uint64_t mb = (uint64_t)tok * 8u * p.N + i;
    for (uint32_t k = 0; k < 8u; ++k) res += mdw[mb + (uint64_t)k * p.N];
    out[(uint64_t)tok * p.N + i] = res;
}
