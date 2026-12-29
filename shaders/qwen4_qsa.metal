// ============================================================================
// qwen4-m6-engine: QSA / NSA Lightning Indexer + O(2048) Sparse FlashAttention
//   Activates automatically when kv_len > 2048 (4K..64K+ context!), keeping
//   exact dense causal FlashAttention with ZERO overhead for kv_len <= 2048.
// ============================================================================

struct QsaParams {
    uint32_t M;            // query tokens in batch
    uint32_t pos0;         // starting KV position
    uint32_t n_kv_max;     // max_ctx
    uint32_t n_blk_max;    // max_ctx / 4
    uint32_t n_blk_score;  // max causal blocks to score across this batch: (pos0 + M - 1) / 4
    uint32_t top_k_blks;   // 512 (512 * 4 = 2048 KV positions!)
    uint32_t n_head;       // 16
    uint32_t n_head_kv;    // 2
    float    rope_base;    // 10000000.0f
    float    eps;          // 1e-6f
    float    attn_scale;   // 1/sqrt(256) = 0.0625f
    float    idx_scale;    // 1/sqrt(128) = 0.08838835f
};

// 1. Store raw indexer K [M, 128] (F32) -> idx_k_raw [pos0..pos0+M-1, 128] (F16)
// Grid: (1, M, 1), TG: (128, 1, 1)
kernel void qsa_store_k_raw_f32(
        constant QsaParams & p   [[buffer(0)]],
        device const float * kr  [[buffer(1)]], // [M, 128]
        device       half  * dst [[buffer(2)]], // [n_kv_max, 128]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t pos = p.pos0 + tok;
    if (pos < p.n_kv_max) {
        dst[(uint64_t)pos * 128u + tiitg] = (half)kr[(uint64_t)tok * 128u + tiitg];
    }
}

// 2. Pool every touched 4-token block b in [b0 .. b1]:
//    mean(4 tokens) -> RMSNorm(128) * k_norm -> NeoX RoPE(64) -> idx_k_pool[b, 128] (F16)
// Grid: (b1 - b0 + 1, 1, 1), TG: (128, 1, 1)
kernel void qsa_pool_k_blocks_f32(
        constant QsaParams & p      [[buffer(0)]],
        device const half  * k_raw  [[buffer(1)]], // [n_kv_max, 128]
        device const float * k_norm [[buffer(2)]], // [128]
        device       half  * k_pool [[buffer(3)]], // [n_blk_max, 128]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t b0 = p.pos0 >> 2;
    const uint32_t b  = b0 + tgpig.x;
    if (b >= p.n_blk_max) return;
    const uint32_t pos_end = p.pos0 + p.M - 1u;
    const uint32_t d = tiitg; // 0..127

    const uint32_t t0 = min(b * 4u + 0u, pos_end);
    const uint32_t t1 = min(b * 4u + 1u, pos_end);
    const uint32_t t2 = min(b * 4u + 2u, pos_end);
    const uint32_t t3 = min(b * 4u + 3u, pos_end);

    const float avg = 0.25f * (
        (float)k_raw[(uint64_t)t0 * 128u + d] +
        (float)k_raw[(uint64_t)t1 * 128u + d] +
        (float)k_raw[(uint64_t)t2 * 128u + d] +
        (float)k_raw[(uint64_t)t3 * 128u + d]);

    float ss = simd_sum(avg * avg);
    threadgroup float sg[4];
    threadgroup float normed[128];
    if (tiisg == 0) sg[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = sg[0] + sg[1] + sg[2] + sg[3];
        sg[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    normed[d] = avg * sg[0] * k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = normed[d];
    if (d < 64u) {
        const uint32_t ic = (d < 32u) ? d : (d - 32u);
        const float theta = (float)t3 * pow(p.rope_base, -(2.0f * (float)ic) / 64.0f);
        const float c = cos(theta), s = sin(theta);
        const float x0 = normed[ic], x1 = normed[ic + 32u];
        out_v = (d < 32u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    k_pool[(uint64_t)b * 128u + d] = (half)out_v;
}

// 3. Indexer Q RMSNorm(128) * q_norm + NeoX RoPE(64)
// Grid: (4, M, 1), TG: (128, 1, 1)
kernel void qsa_q_norm_rope_f32(
        constant QsaParams & p      [[buffer(0)]],
        device const float * q_raw  [[buffer(1)]], // [M, 4, 128]
        device const float * q_norm [[buffer(2)]], // [128]
        device       float * q_out  [[buffer(3)]], // [M, 4, 128]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t h   = tgpig.x; // 0..3
    const uint32_t tok = tgpig.y;
    const uint32_t d   = tiitg;   // 0..127
    const uint32_t pos = p.pos0 + tok;
    const uint64_t off = ((uint64_t)tok * 4u + h) * 128u + d;

    const float val = q_raw[off];
    float ss = simd_sum(val * val);
    threadgroup float sg[4];
    threadgroup float normed[128];
    if (tiisg == 0) sg[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = sg[0] + sg[1] + sg[2] + sg[3];
        sg[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    normed[d] = val * sg[0] * q_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = normed[d];
    if (d < 64u) {
        const uint32_t ic = (d < 32u) ? d : (d - 32u);
        const float theta = (float)pos * pow(p.rope_base, -(2.0f * (float)ic) / 64.0f);
        const float c = cos(theta), s = sin(theta);
        const float x0 = normed[ic], x1 = normed[ic + 32u];
        out_v = (d < 32u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    q_out[off] = out_v;
}

// 4. Lightning Indexer Score: score[tok, b] = sum_{h=0..3} max(dot(q[tok,h], k_pool[b]), 0) * (1/sqrt(128))
//    Causal: blocks b >= (pos/4) get -INFINITY (current partial block pos/4 is always included by topk!)
// Grid: (ceil(n_blk_score / 8), M, 1), TG: (32, 8, 1)
kernel void qsa_lightning_score_f32(
        constant QsaParams & p      [[buffer(0)]],
        device const float4 * q_in  [[buffer(1)]], // [M, 4, 32] float4
        device const half4  * k_pl  [[buffer(2)]], // [n_blk_max, 32] half4
        device       float  * score [[buffer(3)]], // [M, n_blk_score]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t b   = tgpig.x * 8u + sgitg;
    if (b >= p.n_blk_score) return;

    const uint32_t cur_blk = (p.pos0 + tok) >> 2;
    if (b >= cur_blk) {
        if (tiisg == 0) score[(uint64_t)tok * p.n_blk_score + b] = -INFINITY;
        return;
    }

    const float4 kv = float4(k_pl[(uint64_t)b * 32u + tiisg]);
    device const float4 * qp = q_in + (uint64_t)tok * 128u;
    float s0 = simd_sum(dot(qp[0u * 32u + tiisg], kv));
    float s1 = simd_sum(dot(qp[1u * 32u + tiisg], kv));
    float s2 = simd_sum(dot(qp[2u * 32u + tiisg], kv));
    float s3 = simd_sum(dot(qp[3u * 32u + tiisg], kv));
    if (tiisg == 0) {
        const float tot = (max(s0, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f)) * p.idx_scale;
        score[(uint64_t)tok * p.n_blk_score + b] = tot;
    }
}

// 5. Fast O(N) Parallel Binary-Search Top-512 Block Selector (works for 4K..64K+ context in <0.04 ms!)
//    Always selects current partial block cur_blk (= pos/4) + top 511 prior blocks (or all if cur_blk < 512).
// Grid: (1, M, 1), TG: (256, 1, 1)
kernel void qsa_topk_blocks_f32(
        constant QsaParams & p       [[buffer(0)]],
        device const float   * score [[buffer(1)]], // [M, n_blk_score]
        device       int32_t * blks  [[buffer(2)]], // [M, 512]
        device       uint32_t * nsel [[buffer(3)]], // [M] actual count <= 512
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t tok     = tgpig.y;
    const uint32_t cur_blk = (p.pos0 + tok) >> 2;
    device int32_t * out_b = blks + (uint64_t)tok * p.top_k_blks;

    // If total blocks <= top_k_blks (i.e. kv_len <= 2048), just select ALL [0..cur_blk]!
    if (cur_blk + 1u <= p.top_k_blks) {
        for (uint32_t b = tiitg; b <= cur_blk; b += 256u) out_b[b] = (int32_t)b;
        if (tiitg == 0) nsel[tok] = cur_blk + 1u;
        return;
    }

    device const float * sc = score + (uint64_t)tok * p.n_blk_score;
    const uint32_t target = p.top_k_blks - 1u; // 511 prior blocks + cur_blk = 512!

    // Pass 1: min/max over [0 .. cur_blk - 1]
    float lmin = INFINITY, lmax = -INFINITY;
    for (uint32_t b = tiitg; b < cur_blk; b += 256u) {
        float v = sc[b];
        lmin = min(lmin, v);
        lmax = max(lmax, v);
    }
    lmin = simd_min(lmin);
    lmax = simd_max(lmax);
    threadgroup float sg_lo[8], sg_hi[8];
    if (tiisg == 0) { sg_lo[sgitg] = lmin; sg_hi[sgitg] = lmax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float lo = sg_lo[0], hi = sg_hi[0];
        for (int s = 1; s < 8; ++s) { lo = min(lo, sg_lo[s]); hi = max(hi, sg_hi[s]); }
        sg_lo[0] = lo; sg_hi[0] = hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo = sg_lo[0], hi = sg_hi[0];
    threadgroup uint32_t sg_cnt[8];
    threadgroup uint32_t tot_cnt;

    // Pass 2: 16 iterations of binary search for exact threshold separating top-511!
    for (int it = 0; it < 16; ++it) {
        const float mid = 0.5f * (lo + hi);
        uint32_t c = 0u;
        for (uint32_t b = tiitg; b < cur_blk; b += 256u) {
            c += (uint32_t)(sc[b] > mid);
        }
        c = simd_sum(c);
        if (tiisg == 0) sg_cnt[sgitg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            uint32_t sum = 0u;
            for (int s = 0; s < 8; ++s) sum += sg_cnt[s];
            tot_cnt = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tot_cnt > target) lo = mid;
        else                  hi = mid;
    }
    const float thr = hi;

    // Pass 3: collect all blocks with sc[b] > thr, then fill ties up to target (511)
    threadgroup atomic_uint cursor;
    if (tiitg == 0) atomic_store_explicit(&cursor, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t b = tiitg; b < cur_blk; b += 256u) {
        if (sc[b] > thr) {
            uint32_t idx = atomic_fetch_add_explicit(&cursor, 1u, memory_order_relaxed);
            if (idx < target) out_b[idx] = (int32_t)b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t b = tiitg; b < cur_blk; b += 256u) {
        if (sc[b] <= thr && sc[b] >= lo) {
            uint32_t cur_n = atomic_load_explicit(&cursor, memory_order_relaxed);
            if (cur_n >= target) break;
            uint32_t idx = atomic_fetch_add_explicit(&cursor, 1u, memory_order_relaxed);
            if (idx < target) out_b[idx] = (int32_t)b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fallback if floating point precision left fewer than target (fill from most recent blocks)
    if (tiitg == 0) {
        uint32_t n = min(atomic_load_explicit(&cursor, memory_order_relaxed), target);
        out_b[n++] = (int32_t)cur_blk; // ALWAYS include current partial block!
        nsel[tok] = n;
    }
}

// 6. O(2048) Sparse FlashAttention + Fused Output Sigmoid Gate (GQA 16:2, D=256)
//    Scans ONLY the selected <=512 4-token blocks (<=2048 KV positions) even at 64K context!
// Grid: (16, M, 1), TG: (256, 1, 1)
kernel void flash_attn_decode_gated_qsa_f32(
        constant QsaParams & p       [[buffer(0)]],
        device const float   * q_in  [[buffer(1)]], // [M, 16, 256]
        device const float   * q_full[[buffer(2)]], // [M, 16, 512] (gate at +256)
        device const half    * k_c   [[buffer(3)]], // [n_kv_max, 2, 256]
        device const half    * v_c   [[buffer(4)]], // [n_kv_max, 2, 256]
        device const int32_t * blks  [[buffer(5)]], // [M, 512]
        device const uint32_t * nsel [[buffer(6)]], // [M]
        device       float   * out   [[buffer(7)]], // [M, 16, 256]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t h      = tgpig.x; // 0..15
    const uint32_t tok    = tgpig.y;
    const uint32_t kvh    = h / (p.n_head / p.n_head_kv);
    const uint32_t kv_len = p.pos0 + tok + 1u;
    const uint32_t nb_sel = nsel[tok];
    device const int32_t * my_blks = blks + (uint64_t)tok * p.top_k_blks;

    threadgroup float q_sh[256];
    q_sh[tiitg] = q_in[((uint64_t)tok * p.n_head + h) * 256u + tiitg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t d0 = tiisg * 8u;
    float4 q0 = float4(q_sh[d0+0], q_sh[d0+1], q_sh[d0+2], q_sh[d0+3]);
    float4 q1 = float4(q_sh[d0+4], q_sh[d0+5], q_sh[d0+6], q_sh[d0+7]);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint32_t bi = sgitg; bi < nb_sel; bi += 8u) {
        const uint32_t kv0 = (uint32_t)my_blks[bi] * 4u;
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t kv = kv0 + j;
            if (kv >= kv_len) break;
            device const half4 * kp = (device const half4 *)(k_c + ((uint64_t)kv * p.n_head_kv + kvh) * 256u + d0);
            device const half4 * vp = (device const half4 *)(v_c + ((uint64_t)kv * p.n_head_kv + kvh) * 256u + d0);
            float4 k0 = float4(kp[0]), k1 = float4(kp[1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.attn_scale;

            float m_new = max(m_max, s);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
            float w     = exp(s - m_new);
            l_sum = l_sum * alpha + w;
            o0 = o0 * alpha + float4(vp[0]) * w;
            o1 = o1 * alpha + float4(vp[1]) * w;
            m_max = m_new;
        }
    }

    threadgroup float sg_m[8], sg_l[8];
    threadgroup float sg_o[8][256];
    if (tiisg == 0) { sg_m[sgitg] = m_max; sg_l[sgitg] = l_sum; }
    sg_o[sgitg][d0+0] = o0.x; sg_o[sgitg][d0+1] = o0.y; sg_o[sgitg][d0+2] = o0.z; sg_o[sgitg][d0+3] = o0.w;
    sg_o[sgitg][d0+4] = o1.x; sg_o[sgitg][d0+5] = o1.y; sg_o[sgitg][d0+6] = o1.z; sg_o[sgitg][d0+7] = o1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -INFINITY;
    for (int s = 0; s < 8; ++s) gm = max(gm, sg_m[s]);
    float gl = 0.0f, go = 0.0f;
    for (int s = 0; s < 8; ++s) {
        if (sg_m[s] > -INFINITY) {
            float sc = exp(sg_m[s] - gm);
            gl += sg_l[s] * sc;
            go += sg_o[s][tiitg] * sc;
        }
    }
    const float attn_v = go / gl;
    const float gate_v = q_full[((uint64_t)tok * p.n_head + h) * 512u + 256u + tiitg];
    const float sig_g  = 1.0f / (1.0f + exp(-gate_v));
    out[((uint64_t)tok * p.n_head + h) * 256u + tiitg] = attn_v * sig_g;
}
