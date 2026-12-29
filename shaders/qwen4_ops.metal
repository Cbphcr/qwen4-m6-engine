// ============================================================================
// qwen4-m6-engine: Complete Fused Qwen4-35B-A3B Metal 4.0 Operators
// (Concatenated after quant_tables.metal + soa_kernels.metal)
// ============================================================================

// Note: uses GemvParams, Q4KMeta, MoeParams, ExpertChunk, iq3xxs_grid,
//       iq3s_grid, iq2s_grid, ksigns_iq2xs, kmask_iq2xs from prior shader parts.

// ----------------------------------------------------------------------------
// A. Dense SoA GEMV Kernels: Q5_K (incl. Shortlist), BF16, F32
// ----------------------------------------------------------------------------

// SoA Q5_K GEMV (128B qs + 32B qh + pre-unpacked Q4KMeta)
// Grid: (ceil(N / 4), M, 1), TG: (32, 2, 1)
kernel void soa_q5_k_gemv(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * qs     [[buffer(1)]], // [N * (K/256) * 8] uint4 (128B/blk)
        device const uint4  * qh     [[buffer(2)]], // [N * (K/256) * 2] uint4 (32B/blk)
        device const Q4KMeta * meta  [[buffer(3)]], // [N * (K/256)]
        device const float4 * x      [[buffer(4)]], // [M * (K/4)]
        device       float  * y      [[buffer(5)]], // [M * N]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb = p.K >> 8;
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    const uint32_t ix = tiisg >> 3;  // 0..3 (4 blocks in parallel)
    const uint32_t il = tiisg & 7u;  // 0..7 (8 uint4s = 128B = full block)
    const uint32_t grp = il >> 1;    // 0..3
    const uint32_t half_c = il & 1u; // 0 or 1
    const uchar m_lo = (uchar)(1u << (2u * grp));
    const uchar m_hi = (uchar)(2u << (2u * grp));

    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);
    const uint64_t bbase0 = (uint64_t)row0 * nb;
    const uint64_t bbase1 = (uint64_t)(row0 + (has_r1 ? 1u : 0u)) * nb;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint32_t xb = (ib << 6) + (grp << 4) + (half_c << 2);
        const float4 xl0 = xp[xb + 0u], xl1 = xp[xb + 1u], xl2 = xp[xb + 2u], xl3 = xp[xb + 3u];
        const float4 xh0 = xp[xb + 8u], xh1 = xp[xb + 9u], xh2 = xp[xb + 10u], xh3 = xp[xb + 11u];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w) + (xl1.x+xl1.y+xl1.z+xl1.w)
                       + (xl2.x+xl2.y+xl2.z+xl2.w) + (xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w) + (xh1.x+xh1.y+xh1.z+xh1.w)
                       + (xh2.x+xh2.y+xh2.z+xh2.w) + (xh3.x+xh3.y+xh3.z+xh3.w);

        {
            const uint64_t idx0 = bbase0 + ib;
            const uint4 q0 = qs[(idx0 << 3) + il];
            const uint4 h0 = qh[(idx0 << 1) + half_c];
            const Q4KMeta m0 = meta[idx0];
            const float d0 = (float)m0.d, dm0 = (float)m0.dmin;
            const float dl0 = d0 * (float)m0.sc[2u*grp],     ml0 = dm0 * (float)m0.mn[2u*grp];
            const float dh0 = d0 * (float)m0.sc[2u*grp + 1u], mh0 = dm0 * (float)m0.mn[2u*grp + 1u];

            const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y);
            const uchar4 b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
            const uchar4 c0 = as_type<uchar4>(h0.x), c1 = as_type<uchar4>(h0.y);
            const uchar4 c2 = as_type<uchar4>(h0.z), c3 = as_type<uchar4>(h0.w);

            const float acc_l =
                dot(xl0, float4((b0 & 0x0Fu) + select(uchar4(0), uchar4(16), (c0 & m_lo) != 0))) +
                dot(xl1, float4((b1 & 0x0Fu) + select(uchar4(0), uchar4(16), (c1 & m_lo) != 0))) +
                dot(xl2, float4((b2 & 0x0Fu) + select(uchar4(0), uchar4(16), (c2 & m_lo) != 0))) +
                dot(xl3, float4((b3 & 0x0Fu) + select(uchar4(0), uchar4(16), (c3 & m_lo) != 0)));
            const float acc_h =
                dot(xh0, float4((b0 >> 4) + select(uchar4(0), uchar4(16), (c0 & m_hi) != 0))) +
                dot(xh1, float4((b1 >> 4) + select(uchar4(0), uchar4(16), (c1 & m_hi) != 0))) +
                dot(xh2, float4((b2 >> 4) + select(uchar4(0), uchar4(16), (c2 & m_hi) != 0))) +
                dot(xh3, float4((b3 >> 4) + select(uchar4(0), uchar4(16), (c3 & m_hi) != 0)));
            sum0 += (dl0 * acc_l - ml0 * sl) + (dh0 * acc_h - mh0 * sh);
        }

        if (has_r1) {
            const uint64_t idx1 = bbase1 + ib;
            const uint4 q1 = qs[(idx1 << 3) + il];
            const uint4 h1 = qh[(idx1 << 1) + half_c];
            const Q4KMeta m1 = meta[idx1];
            const float d1 = (float)m1.d, dm1 = (float)m1.dmin;
            const float dl1 = d1 * (float)m1.sc[2u*grp],     ml1 = dm1 * (float)m1.mn[2u*grp];
            const float dh1 = d1 * (float)m1.sc[2u*grp + 1u], mh1 = dm1 * (float)m1.mn[2u*grp + 1u];

            const uchar4 b0 = as_type<uchar4>(q1.x), b1 = as_type<uchar4>(q1.y);
            const uchar4 b2 = as_type<uchar4>(q1.z), b3 = as_type<uchar4>(q1.w);
            const uchar4 c0 = as_type<uchar4>(h1.x), c1 = as_type<uchar4>(h1.y);
            const uchar4 c2 = as_type<uchar4>(h1.z), c3 = as_type<uchar4>(h1.w);

            const float acc_l =
                dot(xl0, float4((b0 & 0x0Fu) + select(uchar4(0), uchar4(16), (c0 & m_lo) != 0))) +
                dot(xl1, float4((b1 & 0x0Fu) + select(uchar4(0), uchar4(16), (c1 & m_lo) != 0))) +
                dot(xl2, float4((b2 & 0x0Fu) + select(uchar4(0), uchar4(16), (c2 & m_lo) != 0))) +
                dot(xl3, float4((b3 & 0x0Fu) + select(uchar4(0), uchar4(16), (c3 & m_lo) != 0)));
            const float acc_h =
                dot(xh0, float4((b0 >> 4) + select(uchar4(0), uchar4(16), (c0 & m_hi) != 0))) +
                dot(xh1, float4((b1 >> 4) + select(uchar4(0), uchar4(16), (c1 & m_hi) != 0))) +
                dot(xh2, float4((b2 >> 4) + select(uchar4(0), uchar4(16), (c2 & m_hi) != 0))) +
                dot(xh3, float4((b3 >> 4) + select(uchar4(0), uchar4(16), (c3 & m_hi) != 0)));
            sum1 += (dl1 * acc_l - ml1 * sl) + (dh1 * acc_h - mh1 * sh);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        y[(uint64_t)tok * p.N + row0] = sum0;
        if (has_r1) y[(uint64_t)tok * p.N + row0 + 1u] = sum1;
    }
}

// SoA BF16 GEMV (for ple_value, ple_key, indexer.q_proj, indexer.k_proj)
// Grid: (ceil(N / 4), M, 1), TG: (32, 2, 1)
inline float4 bf16x4_to_f4(uint2 u) {
    return float4(
        as_type<float>((u.x & 0xFFFFu) << 16),
        as_type<float>((u.x & 0xFFFF0000u)),
        as_type<float>((u.y & 0xFFFFu) << 16),
        as_type<float>((u.y & 0xFFFF0000u))
    );
}

kernel void soa_bf16_gemv(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * W      [[buffer(1)]], // [N * (K/8)] uint4 (8 bf16 per uint4)
        device const float4 * x      [[buffer(2)]], // [M * (K/4)]
        device       float  * y      [[buffer(3)]], // [M * N]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    const uint32_t k8 = p.K >> 3; // K / 8
    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);
    device const uint4 * w0p = W + (uint64_t)row0 * k8;
    device const uint4 * w1p = W + (uint64_t)(row0 + (has_r1 ? 1u : 0u)) * k8;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t i = tiisg; i < k8; i += 32u) {
        const float4 xv0 = xp[2u * i + 0u];
        const float4 xv1 = xp[2u * i + 1u];
        const uint4 u0 = w0p[i];
        sum0 += dot(bf16x4_to_f4(u0.xy), xv0) + dot(bf16x4_to_f4(u0.zw), xv1);
        if (has_r1) {
            const uint4 u1 = w1p[i];
            sum1 += dot(bf16x4_to_f4(u1.xy), xv0) + dot(bf16x4_to_f4(u1.zw), xv1);
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        y[(uint64_t)tok * p.N + row0] = sum0;
        if (has_r1) y[(uint64_t)tok * p.N + row0 + 1u] = sum1;
    }
}

// ----------------------------------------------------------------------------
// B. Fused 4-Stream DeepSeek V4 Hyper-Connections
// ----------------------------------------------------------------------------

struct HcNormParams {
    uint32_t D;    // 2048
    uint32_t H;    // 4
    uint32_t M;    // tokens
    float    eps;  // 1e-6f
};

// Grid: (H=4, M, 1), TG: (256, 1, 1)
kernel void hc_rmsnorm_f32(
        constant HcNormParams & p [[buffer(0)]],
        device const float * x    [[buffer(1)]], // [M, H, D]
        device const float * w    [[buffer(2)]], // [H, D]
        device       float * out  [[buffer(3)]], // [M, H, D]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t h   = tgpig.x;
    const uint32_t tok = tgpig.y;
    device const float * xp = x   + ((uint64_t)tok * p.H + h) * p.D;
    device const float * wp = w   + (uint64_t)h * p.D;
    device       float * op = out + ((uint64_t)tok * p.H + h) * p.D;

    float ss = 0.0f;
    for (uint32_t i = tiitg; i < p.D; i += 256u) {
        float v = xp[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float sg_sum[8];
    if (tiisg == 0) sg_sum[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = 0.0f;
        for (int s = 0; s < 8; ++s) tot += sg_sum[s];
        sg_sum[0] = rsqrt(tot / (float)p.D + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];
    for (uint32_t i = tiitg; i < p.D; i += 256u) {
        op[i] = xp[i] * inv_rms * wp[i];
    }
}

struct HcScaleParams {
    uint32_t rank;       // 256
    uint32_t stride_in;  // 260 (layer) or 256 (output_hc)
    uint32_t has_inject; // 1 (layer) or 0 (output_hc)
    float    scale;      // 0.25f = 1/hc_count
};

// Fuses: raw*0.25 -> gate_in = SiLU(raw[0..255]) AND inject_post = 2*sigmoid(raw[256..259])
// Grid: (1, M, 1), TG: (256, 1, 1)
kernel void hc_scale_silu_inject_f32(
        constant HcScaleParams & p   [[buffer(0)]],
        device const float * raw     [[buffer(1)]], // [M, stride_in]
        device       float * gate_in [[buffer(2)]], // [M, 256]
        device       float * inj_out [[buffer(3)]], // [M, 4] (unused if has_inject==0)
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    device const float * rp = raw + (uint64_t)tok * p.stride_in;
    if (tiitg < p.rank) {
        float v = rp[tiitg] * p.scale;
        gate_in[(uint64_t)tok * p.rank + tiitg] = v / (1.0f + exp(-v));
    }
    if (p.has_inject && tiitg < 4u) {
        float iv = rp[p.rank + tiitg] * p.scale;
        inj_out[(uint64_t)tok * 4u + tiitg] = 2.0f / (1.0f + exp(-iv));
    }
}

// DSV4_HC_PRE (also used for output_hc -> result_norm!):
// mixed[tok, i] = 0.25 * sum_{h=0..3} norm[tok, h, i] * sigmoid(gate[tok, h, i])
// Grid: (ceil(D/256)=8, M, 1), TG: (256, 1, 1)
kernel void hc_pre_mix_f32(
        constant HcNormParams & p [[buffer(0)]],
        device const float * norm [[buffer(1)]], // [M, 4, D]
        device const float * gate [[buffer(2)]], // [M, 4, D]
        device       float * out  [[buffer(3)]], // [M, D]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t i   = tgpig.x * 256u + tiitg;
    const uint32_t tok = tgpig.y;
    if (i >= p.D) return;
    const uint64_t base = (uint64_t)tok * 4u * p.D + i;
    float acc = 0.0f;
    for (uint32_t h = 0; h < 4u; ++h) {
        const uint64_t off = base + (uint64_t)h * p.D;
        const float g = 1.0f / (1.0f + exp(-gate[off]));
        acc = fma(norm[off], g, acc);
    }
    out[(uint64_t)tok * p.D + i] = 0.25f * acc;
}

// DSV4_HC_POST (nocomb):
// dst[tok, h, i] = branch_out[tok, i] * inj_post[tok, h] + x_prev[tok, h, i]
// Grid: (ceil(D/256)=8, M, 1), TG: (256, 1, 1)
kernel void hc_post_add_f32(
        constant HcNormParams & p     [[buffer(0)]],
        device const float * branch   [[buffer(1)]], // [M, D]
        device const float * x_prev   [[buffer(2)]], // [M, 4, D]
        device const float * inj_post [[buffer(3)]], // [M, 4]
        device       float * x_next   [[buffer(4)]], // [M, 4, D]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t i   = tgpig.x * 256u + tiitg;
    const uint32_t tok = tgpig.y;
    if (i >= p.D) return;
    const float b = branch[(uint64_t)tok * p.D + i];
    device const float * ip = inj_post + (uint64_t)tok * 4u;
    const uint64_t base = (uint64_t)tok * 4u * p.D + i;
    for (uint32_t h = 0; h < 4u; ++h) {
        const uint64_t off = base + (uint64_t)h * p.D;
        x_next[off] = fma(b, ip[h], x_prev[off]);
    }
}

// ----------------------------------------------------------------------------
// C. Fused Gated DeltaNet SSM (30/40 layers)
// ----------------------------------------------------------------------------

struct SsmParams {
    uint32_t M;       // tokens in batch
    uint32_t conv_ch; // 8192
    uint32_t n_heads; // 32 (V heads; Q/K have 16 heads via h % 16)
    uint32_t d_head;  // 128
    float    eps;     // 1e-6f
    uint32_t pad0, pad1, pad2;
};

// Depthwise 4-tap conv1d + in-place conv_state update + SiLU over M tokens
// conv_state layout: [3, 8192] (slot 0=t-3, slot 1=t-2, slot 2=t-1)
// conv_w layout (GGUF [4, 8192]): conv_w[ch * 4 + tap]
// Grid: (8192/256 = 32, 1, 1), TG: (256, 1, 1)
kernel void ssm_conv_silu_f32(
        constant SsmParams & p      [[buffer(0)]],
        device const float * qkvz   [[buffer(1)]], // [M, 12288] (first 8192 is qkv)
        device       float * cstate [[buffer(2)]], // [3, 8192]
        device const float * cw     [[buffer(3)]], // [8192, 4]
        device       float * out    [[buffer(4)]], // [M, 8192]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t ch = tgpig.x * 256u + tiitg;
    if (ch >= p.conv_ch) return;

    float s0 = cstate[0u * p.conv_ch + ch];
    float s1 = cstate[1u * p.conv_ch + ch];
    float s2 = cstate[2u * p.conv_ch + ch];
    const float w0 = cw[ch * 4u + 0u];
    const float w1 = cw[ch * 4u + 1u];
    const float w2 = cw[ch * 4u + 2u];
    const float w3 = cw[ch * 4u + 3u];

    for (uint32_t t = 0; t < p.M; ++t) {
        const float cur = qkvz[(uint64_t)t * 12288u + ch];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        out[(uint64_t)t * p.conv_ch + ch] = y / (1.0f + exp(-y));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    cstate[0u * p.conv_ch + ch] = s0;
    cstate[1u * p.conv_ch + ch] = s1;
    cstate[2u * p.conv_ch + ch] = s2;
}

// In-place L2 norm (= RMSNorm * 1/sqrt(128)) on Q[16, 128] and K[16, 128] inside qkv_silu [M, 8192]
// Grid: (32, M, 1), TG: (128, 1, 1)
kernel void ssm_qk_l2norm_f32(
        constant SsmParams & p [[buffer(0)]],
        device       float * qkv [[buffer(1)]], // [M, 8192], Q=[0..2047], K=[2048..4095], V=[4096..8191]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t head = tgpig.x; // 0..15 = Q, 16..31 = K
    const uint32_t tok  = tgpig.y;
    device float * vec = qkv + (uint64_t)tok * 8192u + head * 128u;
    const float v = vec[tiitg];
    float ss = simd_sum(v * v);
    threadgroup float sg[4];
    if (tiisg == 0) sg[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = sg[0] + sg[1] + sg[2] + sg[3];
        // RMSNorm(eps) * (1/sqrt(128)) = v / sqrt(tot/128 + eps) / sqrt(128) = v / sqrt(tot + 128*eps)
        sg[0] = rsqrt(tot + 128.0f * p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vec[tiitg] = v * sg[0];
}

// Beta & Gate prep: beta = sigmoid(ba[0..31]), gate = softplus(ba[32..63] + dt_bias) * ssm_a
// Grid: (1, M, 1), TG: (32, 1, 1)
kernel void ssm_beta_gate_f32(
        constant SsmParams & p     [[buffer(0)]],
        device const float * ba    [[buffer(1)]], // [M, 64]
        device const float * dtb   [[buffer(2)]], // [32]
        device const float * ssm_a [[buffer(3)]], // [32]
        device       float * beta  [[buffer(4)]], // [M, 32]
        device       float * gate  [[buffer(5)]], // [M, 32]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t h   = tiitg;
    if (h >= 32u) return;
    const float b_raw = ba[(uint64_t)tok * 64u + h];
    const float a_raw = ba[(uint64_t)tok * 64u + 32u + h] + dtb[h];
    const float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + exp(a_raw));
    beta[(uint64_t)tok * 32u + h] = 1.0f / (1.0f + exp(-b_raw));
    gate[(uint64_t)tok * 32u + h] = sp * ssm_a[h];
}

// Gated DeltaNet exact state recurrence (transposed state [32, 128, 128], 100% coalesced float4)
// Matches llama.cpp kernel_gated_delta_net_impl<4> bit-for-bit!
// Grid: (32, 32, 1) [32 v-row blocks of 4, 32 heads], TG: (32, 4, 1)
kernel void gated_delta_net_f32(
        constant SsmParams & p    [[buffer(0)]],
        device const float * qkv  [[buffer(1)]], // [M, 8192]: Q[16,128], K[16,128], V[32,128]
        device const float * gate [[buffer(2)]], // [M, 32]
        device const float * beta [[buffer(3)]], // [M, 32]
        device       float * st   [[buffer(4)]], // [32, 128, 128] (in-place updated!)
        device       float * out  [[buffer(5)]], // [M, 32, 128]
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]]) {
    const uint32_t tx   = tpitg.x;              // 0..31 (4 cols each -> 128 cols)
    const uint32_t ty   = tpitg.y;              // 0..3
    const uint32_t head = tgpig.y;              // 0..31
    const uint32_t vrow = tgpig.x * 4u + ty;    // 0..127
    const uint32_t qkh  = head & 15u;           // head % 16!

    const float scale = 1.0f / sqrt(128.0f);
    device float4 * s_row = (device float4 *)(st + ((uint64_t)head * 128u + vrow) * 128u);
    float4 ls = s_row[tx];

    for (uint32_t t = 0; t < p.M; ++t) {
        device const float * base = qkv + (uint64_t)t * 8192u;
        device const float4 * qp = (device const float4 *)(base + qkh * 128u);
        device const float4 * kp = (device const float4 *)(base + 2048u + qkh * 128u);
        const float vt = base[4096u + head * 128u + vrow];
        const float gt = exp(gate[(uint64_t)t * 32u + head]);
        const float bt = beta[(uint64_t)t * 32u + head];

        const float4 kv = kp[tx];
        const float4 qv = qp[tx];

        ls *= gt;
        const float s_k = simd_sum(dot(ls, kv));
        const float d   = (vt - s_k) * bt;
        ls = fma(kv, float4(d), ls);
        const float y   = simd_sum(dot(ls, qv));

        if (tx == 0) {
            out[((uint64_t)t * 32u + head) * 128u + vrow] = y * scale;
        }
    }
    s_row[tx] = ls;
}

// Fuses: RMSNorm(attn_out [M, 32, 128]) * ssm_norm[128] * sigmoid(z)
// Grid: (32, M, 1), TG: (128, 1, 1)
kernel void ssm_norm_sigmoid_gate_f32(
        constant SsmParams & p      [[buffer(0)]],
        device const float * attn   [[buffer(1)]], // [M, 32, 128]
        device const float * snorm  [[buffer(2)]], // [128]
        device const float * qkvz   [[buffer(3)]], // [M, 12288] (z starts at +8192)
        device       float * out    [[buffer(4)]], // [M, 4096]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t head = tgpig.x;
    const uint32_t tok  = tgpig.y;
    const uint64_t aoff = ((uint64_t)tok * 32u + head) * 128u + tiitg;
    const float v = attn[aoff];
    float ss = simd_sum(v * v);
    threadgroup float sg[4];
    if (tiisg == 0) sg[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = sg[0] + sg[1] + sg[2] + sg[3];
        sg[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float z = qkvz[(uint64_t)tok * 12288u + 8192u + head * 128u + tiitg];
    const float sig_z = 1.0f / (1.0f + exp(-z));
    out[(uint64_t)tok * 4096u + head * 128u + tiitg] = v * sg[0] * snorm[tiitg] * sig_z;
}

// ----------------------------------------------------------------------------
// D. Layer 1 PLE (Per-Layer Embeddings) Fused Kernels
// ----------------------------------------------------------------------------

// Fuses: RMSNorm(k_ple)*norm_k, RMSNorm(x_prev)*norm_q, dot/sqrt(2048), signed_sqrt,
//        sigmoid -> ple_gated = v_ple * gate -> ple_conv_in = RMSNorm(ple_gated)*norm_conv
// Grid: (4, M, 1), TG: (256, 1, 1)
kernel void ple_gate_norm_f32(
        constant HcNormParams & p   [[buffer(0)]],
        device const float * x_prev [[buffer(1)]], // [M, 4, 2048]
        device const float * v_ple  [[buffer(2)]], // [M, 2048]
        device const float * k_ple  [[buffer(3)]], // [M, 4, 2048]
        device const float * nk     [[buffer(4)]], // [4, 2048]
        device const float * nq     [[buffer(5)]], // [4, 2048]
        device const float * nconv  [[buffer(6)]], // [4, 2048]
        device       float * gated  [[buffer(7)]], // [M, 4, 2048]
        device       float * convin [[buffer(8)]], // [M, 4, 2048]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t h   = tgpig.x;
    const uint32_t tok = tgpig.y;
    const uint64_t base = ((uint64_t)tok * 4u + h) * 2048u;
    const uint64_t woff = (uint64_t)h * 2048u;
    device const float * xp = x_prev + base;
    device const float * kp = k_ple  + base;
    device const float * vp = v_ple  + (uint64_t)tok * 2048u;

    // Pass 1: RMS norms of k_ple, x_prev, and v_ple (note: RMSNorm(v_ple * gate) = RMSNorm(v_ple) when gate > 0!)
    float sk = 0.0f, sq = 0.0f;
    for (uint32_t i = tiitg; i < 2048u; i += 256u) {
        float kv = kp[i], qv = xp[i];
        sk = fma(kv, kv, sk);
        sq = fma(qv, qv, sq);
    }
    sk = simd_sum(sk);
    sq = simd_sum(sq);
    threadgroup float tg_k[8], tg_q[8], tg_d[8];
    if (tiisg == 0) { tg_k[sgitg] = sk; tg_q[sgitg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int s = 0; s < 8; ++s) { tk += tg_k[s]; tq += tg_q[s]; }
        tg_k[0] = rsqrt(tk / 2048.0f + p.eps);
        tg_q[0] = rsqrt(tq / 2048.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_k = tg_k[0], inv_q = tg_q[0];

    // Pass 2: dot(k_normed, q_normed)
    float dp = 0.0f;
    for (uint32_t i = tiitg; i < 2048u; i += 256u) {
        const float kn = kp[i] * inv_k * nk[woff + i];
        const float qn = xp[i] * inv_q * nq[woff + i];
        dp = fma(kn, qn, dp);
    }
    dp = simd_sum(dp);
    if (tiisg == 0) tg_d[sgitg] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = 0.0f;
        for (int s = 0; s < 8; ++s) tot += tg_d[s];
        const float sc = tot / sqrt(2048.0f);
        const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
        const float ssqrt = sgn * sqrt(fabs(sc));
        tg_d[0] = 1.0f / (1.0f + exp(-ssqrt)); // ple_gate
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = tg_d[0];

    // Pass 3: write gated = v_ple * g and compute its exact RMSNorm for conv_in
    float sv = 0.0f;
    for (uint32_t i = tiitg; i < 2048u; i += 256u) {
        const float gv = vp[i] * g;
        gated[base + i] = gv;
        sv = fma(gv, gv, sv);
    }
    sv = simd_sum(sv);
    if (tiisg == 0) tg_k[sgitg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tv = 0.0f;
        for (int s = 0; s < 8; ++s) tv += tg_k[s];
        tg_k[0] = rsqrt(tv / 2048.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_g = tg_k[0];
    for (uint32_t i = tiitg; i < 2048u; i += 256u) {
        convin[base + i] = gated[base + i] * inv_g * nconv[woff + i];
    }
}

// PLE dilated (dilation=3) 4-tap depthwise conv1d + history update + SiLU + residual add
// ple_hist layout: [9, 8192], conv_w layout (GGUF [4, 8192] F16): conv_w[ch * 4 + tap]
// Grid: (8192/256 = 32, 1, 1), TG: (256, 1, 1)
kernel void ple_conv_add_f32(
        constant SsmParams & p       [[buffer(0)]],
        device const float * x_prev  [[buffer(1)]], // [M, 8192]
        device const float * gated   [[buffer(2)]], // [M, 8192]
        device const float * convin  [[buffer(3)]], // [M, 8192]
        device       float * phist   [[buffer(4)]], // [9, 8192]
        device const half  * cw      [[buffer(5)]], // [8192, 4]
        device       float * x_out   [[buffer(6)]], // [M, 8192]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t ch = tgpig.x * 256u + tiitg;
    if (ch >= 8192u) return;

    float h[9];
    for (uint32_t s = 0; s < 9u; ++s) h[s] = phist[s * 8192u + ch];
    const float w0 = (float)cw[ch * 4u + 0u];
    const float w1 = (float)cw[ch * 4u + 1u];
    const float w2 = (float)cw[ch * 4u + 2u];
    const float w3 = (float)cw[ch * 4u + 3u];

    for (uint32_t t = 0; t < p.M; ++t) {
        const uint64_t idx = (uint64_t)t * 8192u + ch;
        const float cur = convin[idx];
        const float y = h[0] * w0 + h[3] * w1 + h[6] * w2 + cur * w3;
        const float silu_y = y / (1.0f + exp(-y));
        x_out[idx] = x_prev[idx] + gated[idx] + silu_y;
        for (int s = 0; s < 8; ++s) h[s] = h[s + 1];
        h[8] = cur;
    }
    for (uint32_t s = 0; s < 9u; ++s) phist[s * 8192u + ch] = h[s];
}

// ----------------------------------------------------------------------------
// E. Full Attention (10/40 layers, GQA 16:2, head_dim=256, NeoX RoPE dim=64)
// ----------------------------------------------------------------------------

struct AttnParams {
    uint32_t M;         // query tokens in this batch
    uint32_t pos0;      // position of first query token in KV cache
    uint32_t n_kv_max;  // allocated KV capacity
    uint32_t head_dim;  // 256
    uint32_t n_head;    // 16
    uint32_t n_head_kv; // 2
    uint32_t rope_dim;  // 64
    float    rope_base; // 10000000.0f
    float    eps;       // 1e-6f
    float    scale;     // 1/sqrt(256) = 0.0625f
    uint32_t pad0, pad1;
};

// Fuses: Q RMSNorm + NeoX RoPE(64) from interleaved Qcur_full[M, 16, 512] -> Q_ready[M, 16, 256]
// AND K RMSNorm + NeoX RoPE(64) -> K_cache[pos, 2, 256] (FP16) AND V -> V_cache[pos, 2, 256] (FP16)!
// Grid: (18, M, 1) [0..15 = Q heads, 16..17 = KV heads], TG: (256, 1, 1)
kernel void attn_qkv_norm_rope_cache_f32(
        constant AttnParams & p     [[buffer(0)]],
        device const float * q_full [[buffer(1)]], // [M, 16, 512] (0..255=Q, 256..511=Gate)
        device const float * k_raw  [[buffer(2)]], // [M, 2, 256]
        device const float * v_raw  [[buffer(3)]], // [M, 2, 256]
        device const float * q_norm [[buffer(4)]], // [256]
        device const float * k_norm [[buffer(5)]], // [256]
        device       float * q_out  [[buffer(6)]], // [M, 16, 256]
        device       half  * k_cache[[buffer(7)]], // [n_kv_max, 2, 256]
        device       half  * v_cache[[buffer(8)]], // [n_kv_max, 2, 256]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t h   = tgpig.x;
    const uint32_t tok = tgpig.y;
    const uint32_t d   = tiitg; // 0..255
    const uint32_t pos = p.pos0 + tok;
    const bool is_q    = (h < p.n_head);

    float val;
    if (is_q) {
        val = q_full[((uint64_t)tok * p.n_head + h) * 512u + d];
    } else {
        const uint32_t kvh = h - p.n_head;
        val = k_raw[((uint64_t)tok * p.n_head_kv + kvh) * 256u + d];
        // Also store V directly into FP16 V_cache!
        v_cache[((uint64_t)pos * p.n_head_kv + kvh) * 256u + d] =
            (half)v_raw[((uint64_t)tok * p.n_head_kv + kvh) * 256u + d];
    }

    // RMSNorm over 256 dims
    float ss = simd_sum(val * val);
    threadgroup float sg[8];
    threadgroup float normed[256];
    if (tiisg == 0) sg[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float tot = 0.0f;
        for (int s = 0; s < 8; ++s) tot += sg[s];
        sg[0] = rsqrt(tot / 256.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float nw = is_q ? q_norm[d] : k_norm[d];
    normed[d] = val * sg[0] * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX RoPE on dims 0..63 (pairs (ic, ic+32)), pass-through on dims 64..255
    float out_v = normed[d];
    if (d < 64u) {
        const uint32_t half_r = 32u;
        const uint32_t ic = (d < half_r) ? d : (d - half_r);
        const float theta = (float)pos * pow(p.rope_base, -(2.0f * (float)ic) / 64.0f);
        const float c = cos(theta), s = sin(theta);
        const float x0 = normed[ic], x1 = normed[ic + half_r];
        out_v = (d < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[((uint64_t)tok * p.n_head + h) * 256u + d] = out_v;
    } else {
        const uint32_t kvh = h - p.n_head;
        k_cache[((uint64_t)pos * p.n_head_kv + kvh) * 256u + d] = (half)out_v;
    }
}

// FlashAttention Causal Decode + Fused Output Sigmoid Gate (GQA 16:2, D=256)
// Reads Gate straight from interleaved Qcur_full[tok, h, 256..511] -> 0 extra copy!
// Grid: (16, M, 1), TG: (256, 1, 1) [8 simdgroups cooperatively scan KV positions]
kernel void flash_attn_decode_gated_f32(
        constant AttnParams & p     [[buffer(0)]],
        device const float * q_in   [[buffer(1)]], // [M, 16, 256]
        device const float * q_full [[buffer(2)]], // [M, 16, 512] (gate at +256)
        device const half  * k_cache[[buffer(3)]], // [n_kv_max, 2, 256]
        device const half  * v_cache[[buffer(4)]], // [n_kv_max, 2, 256]
        device       float * out    [[buffer(5)]], // [M, 16, 256] = [M, 4096]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t h    = tgpig.x;       // 0..15
    const uint32_t tok  = tgpig.y;       // 0..M-1
    const uint32_t kvh  = h / (p.n_head / p.n_head_kv); // GQA 16:2 -> h / 8
    const uint32_t kv_len = p.pos0 + tok + 1u;

    // Cache Q[256] in threadgroup SRAM (1 KB) and per-lane 8 floats (32 lanes x 8 = 256)
    threadgroup float q_sh[256];
    q_sh[tiitg] = q_in[((uint64_t)tok * p.n_head + h) * 256u + tiitg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t d0 = tiisg * 8u;
    float4 q0 = float4(q_sh[d0+0], q_sh[d0+1], q_sh[d0+2], q_sh[d0+3]);
    float4 q1 = float4(q_sh[d0+4], q_sh[d0+5], q_sh[d0+6], q_sh[d0+7]);

    // Each of 8 simdgroups scans strided KV positions with online softmax!
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint32_t kv = sgitg; kv < kv_len; kv += 8u) {
        device const half4 * kp = (device const half4 *)(k_cache + ((uint64_t)kv * p.n_head_kv + kvh) * 256u + d0);
        device const half4 * vp = (device const half4 *)(v_cache + ((uint64_t)kv * p.n_head_kv + kvh) * 256u + d0);
        float4 k0 = float4(kp[0]), k1 = float4(kp[1]);
        float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;

        float m_new = max(m_max, s);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float w     = exp(s - m_new);
        l_sum = l_sum * alpha + w;
        o0 = o0 * alpha + float4(vp[0]) * w;
        o1 = o1 * alpha + float4(vp[1]) * w;
        m_max = m_new;
    }

    // Merge 8 simdgroups via threadgroup memory (8 * 256 floats = 8 KB)
    threadgroup float sg_m[8], sg_l[8];
    threadgroup float sg_o[8][256];
    if (tiisg == 0) { sg_m[sgitg] = m_max; sg_l[sgitg] = l_sum; }
    sg_o[sgitg][d0+0] = o0.x; sg_o[sgitg][d0+1] = o0.y; sg_o[sgitg][d0+2] = o0.z; sg_o[sgitg][d0+3] = o0.w;
    sg_o[sgitg][d0+4] = o1.x; sg_o[sgitg][d0+5] = o1.y; sg_o[sgitg][d0+6] = o1.z; sg_o[sgitg][d0+7] = o1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread tiitg (0..255) combines across the 8 simdgroups for dim tiitg & multiplies sigmoid(gate)!
    float gm = -INFINITY;
    for (int s = 0; s < 8; ++s) gm = max(gm, sg_m[s]);
    float gl = 0.0f;
    float go = 0.0f;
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

// ----------------------------------------------------------------------------
// F. Fused MoE Router + Top-8 + All Expert Quant Types (IQ3_XXS, IQ3_S, IQ2_S, Q4_K)
//    + Fused Shared Expert (Q5_K)
// ----------------------------------------------------------------------------

struct RouterParams {
    uint32_t K;        // 2048
    uint32_t n_expert; // 256
    uint32_t n_used;   // 8
    uint32_t M;        // tokens
};

// Fuses: ffn_gate_inp[256, 2048] @ hc_mixed + softmax(256) + top-8 + normalize(top-8)
// Grid: (1, M, 1), TG: (256, 1, 1) -> 1 thread per expert, 8 KB threadgroup x_sh!
kernel void moe_router_topk_f32(
        constant RouterParams & p     [[buffer(0)]],
        device const float4 * W       [[buffer(1)]], // [256, 512] float4
        device const float4 * x       [[buffer(2)]], // [M, 512] float4
        device       int32_t * topk_i [[buffer(3)]], // [M, 8]
        device       float   * topk_w [[buffer(4)]], // [M, 8]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);

    threadgroup float4 x_sh[512]; // 8 KB (K=2048)
    for (uint32_t i = tiitg; i < (p.K >> 2); i += 256u) x_sh[i] = xp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float4 * wp = W + (uint64_t)tiitg * (p.K >> 2);
    float acc = 0.0f;
    for (uint32_t i = 0; i < (p.K >> 2); ++i) acc += dot(wp[i], x_sh[i]);

    // Softmax across 256 experts (separate sg_max & sg_sum -> ZERO WAR race!)
    threadgroup float logits[256];
    threadgroup float sg_max[8];
    threadgroup float sg_sum[8];
    logits[tiitg] = acc;

    float lmax = simd_max(acc);
    if (tiisg == 0) sg_max[sgitg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float m = sg_max[0];
        for (int s = 1; s < 8; ++s) m = max(m, sg_max[s]);
        sg_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float max_v = sg_max[0];
    float ex = exp(acc - max_v);
    float lsum = simd_sum(ex);
    if (tiisg == 0) sg_sum[sgitg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sg_sum[i];
        sg_sum[0] = 1.0f / s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    logits[tiitg] = ex * sg_sum[0]; // probabilities
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel top-8 selection by thread 0 (256 elements x 8 passes = 2048 comparisons, <1 us!)
    if (tiitg == 0) {
        int32_t best_id[8];
        float   best_pr[8];
        float   wsum = 0.0f;
        for (uint32_t k = 0; k < p.n_used; ++k) {
            float bv = -1.0f;
            int32_t bi = 0;
            for (int e = 0; e < 256; ++e) {
                float v = logits[e];
                if (v > bv) { bv = v; bi = e; }
            }
            best_id[k] = bi;
            best_pr[k] = bv;
            logits[bi] = -2.0f;
            wsum += bv;
        }
        const float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t k = 0; k < p.n_used; ++k) {
            topk_i[(uint64_t)tok * p.n_used + k] = best_id[k];
            topk_w[(uint64_t)tok * p.n_used + k] = best_pr[k] * inv;
        }
    }
}

// Helper: dequant 16 weights of IQ3_XXS and accumulate into 1..4 tokens in x_sh[t][xoff..xoff+3]
inline void iq3xxs_dot4_chunk(
        uint64_t bidx, uint32_t il16, uint32_t xoff, uint32_t cnt,
        device const uint32_t * qs,
        device const uint32_t * gas,
        device const half     * d_ar,
        threadgroup const float4 (&x_sh)[4][256],
        thread float (&acc)[4]) {
    const uint32_t ib32  = il16 >> 1;
    const uint32_t sub   = il16 & 1u;
    const uint32_t aux32 = gas[(bidx << 3) + ib32];
    const float dl       = (float)d_ar[bidx] * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const uint32_t qw    = qs[(bidx << 4) + il16];
    const uint32_t sg0   = ksigns_iq2xs[(aux32 >> (14u * sub)) & 127u];
    const uint32_t sg1   = ksigns_iq2xs[(aux32 >> (14u * sub + 7u)) & 127u];

    const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu]))         * dl;
    const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8)  & 0xFFu])) * dl;
    const float4 f2 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 16) & 0xFFu])) * dl;
    const float4 f3 = float4(as_type<uchar4>(iq3xxs_grid[qw >> 24]))           * dl;

    const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
    const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
    const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
    const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

    acc[0] += dot(w0, x_sh[0][xoff]) + dot(w1, x_sh[0][xoff+1u]) + dot(w2, x_sh[0][xoff+2u]) + dot(w3, x_sh[0][xoff+3u]);
    if (cnt > 1u) acc[1] += dot(w0, x_sh[1][xoff]) + dot(w1, x_sh[1][xoff+1u]) + dot(w2, x_sh[1][xoff+2u]) + dot(w3, x_sh[1][xoff+3u]);
    if (cnt > 2u) acc[2] += dot(w0, x_sh[2][xoff]) + dot(w1, x_sh[2][xoff+1u]) + dot(w2, x_sh[2][xoff+2u]) + dot(w3, x_sh[2][xoff+3u]);
    if (cnt > 3u) acc[3] += dot(w0, x_sh[3][xoff]) + dot(w1, x_sh[3][xoff+1u]) + dot(w2, x_sh[3][xoff+2u]) + dot(w3, x_sh[3][xoff+3u]);
}

// Helper: dequant 16 weights of IQ2_S (ONCE!) and accumulate into 1..4 tokens in x_sh[t][xoff..xoff+3]
inline void iq2s_dot4_chunk(
        uint64_t bidx, uint32_t il16, uint32_t xoff, uint32_t cnt,
        device const uint32_t * qs,
        device const uint32_t * signs,
        device const uint8_t  * qh,
        device const uint8_t  * scales,
        device const half     * d_ar,
        threadgroup const float4 (&x_sh)[4][256],
        thread float (&acc)[4]) {
    const uint32_t ib32 = il16 >> 1;
    const uint32_t hsub = il16 & 1u;
    const uint32_t qw   = qs[(bidx << 3) + ib32] >> (16u * hsub);
    const uint32_t sw   = signs[(bidx << 3) + ib32] >> (16u * hsub);
    const uint32_t qhb  = (uint32_t)qh[(bidx << 3) + ib32] >> (4u * hsub);
    const uint32_t scb  = (uint32_t)scales[(bidx << 3) + ib32];
    const uint32_t sc4  = hsub ? (scb >> 4) : (scb & 0x0Fu);
    const float dl = (float)d_ar[bidx] * (0.5f + (float)sc4) * 0.25f;

    const uint64_t g0 = iq2s_grid[(qw & 0xFFu) | ((qhb << 8) & 0x300u)];
    const uint64_t g1 = iq2s_grid[((qw >> 8) & 0xFFu) | ((qhb << 6) & 0x300u)];
    const uint8_t sg0 = (uint8_t)(sw & 0xFFu);
    const uint8_t sg1 = (uint8_t)((sw >> 8) & 0xFFu);

    const float4 f0 = float4(as_type<uchar4>((uint32_t)g0))         * dl;
    const float4 f1 = float4(as_type<uchar4>((uint32_t)(g0 >> 32))) * dl;
    const float4 f2 = float4(as_type<uchar4>((uint32_t)g1))         * dl;
    const float4 f3 = float4(as_type<uchar4>((uint32_t)(g1 >> 32))) * dl;

    const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
    const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
    const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
    const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

    acc[0] += dot(w0, x_sh[0][xoff]) + dot(w1, x_sh[0][xoff+1u]) + dot(w2, x_sh[0][xoff+2u]) + dot(w3, x_sh[0][xoff+3u]);
    if (cnt > 1u) acc[1] += dot(w0, x_sh[1][xoff]) + dot(w1, x_sh[1][xoff+1u]) + dot(w2, x_sh[1][xoff+2u]) + dot(w3, x_sh[1][xoff+3u]);
    if (cnt > 2u) acc[2] += dot(w0, x_sh[2][xoff]) + dot(w1, x_sh[2][xoff+1u]) + dot(w2, x_sh[2][xoff+2u]) + dot(w3, x_sh[2][xoff+3u]);
    if (cnt > 3u) acc[3] += dot(w0, x_sh[3][xoff]) + dot(w1, x_sh[3][xoff+1u]) + dot(w2, x_sh[3][xoff+2u]) + dot(w3, x_sh[3][xoff+3u]);
}

// ----------------------------------------------------------------------------
// F0. Dual-Indirect Parallel MoE Chunk Builder (writes BOTH gate+up and down
//     MTLDispatchThreadgroupsIndirectArguments in ONE 256-thread dispatch!)
// ----------------------------------------------------------------------------
kernel void moe_route_chunks_dual(
        constant MoeParams & p        [[buffer(0)]], // p.N = N_up (512), p.K = N_down (2048), p.rows_per_tg = 16
        device const int32_t * ids    [[buffer(1)]], // [M * 8]
        device ExpertChunk   * chunks [[buffer(2)]], // max [M * 8]
        device uint32_t      * gpairs [[buffer(3)]], // [M * 8]
        device IndirectArgs  * indir  [[buffer(4)]], // [0]=gate+up, [1]=down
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
    if (tid < n_pairs) {
        atomic_fetch_add_explicit(&counts[(uint32_t)ids[tid]], 1u, memory_order_relaxed);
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
        indir[0].tg_x = (p.N + p.rows_per_tg - 1u) / p.rows_per_tg; // 512/16 = 32
        indir[0].tg_y = tot_chk;
        indir[0].tg_z = 1u;
        indir[1].tg_x = (p.K + p.rows_per_tg - 1u) / p.rows_per_tg; // 2048/16 = 128
        indir[1].tg_y = tot_chk;
        indir[1].tg_z = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_pairs) {
        const uint32_t e = (uint32_t)ids[tid];
        const uint32_t dst_i = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        gpairs[dst_i] = tid;
    }
}

// ----------------------------------------------------------------------------
// F1. Fused Grouped MoE Gate + Up + SwiGLU (IQ3_XXS): K=2048 -> N=512
//     Dequantizes each active expert's weight ONCE across 1..4 tokens in chunk!
//     Indirect Grid: (512/16=32, n_chunks, 1), TG: (32, 4, 1)
// ----------------------------------------------------------------------------
kernel void moe_iq3_xxs_gate_up_swiglu_grouped(
        constant MoeParams & p            [[buffer(0)]],
        device const uint32_t    * g_qs   [[buffer(1)]],
        device const uint32_t    * g_gas  [[buffer(2)]],
        device const half        * g_d    [[buffer(3)]],
        device const uint32_t    * u_qs   [[buffer(4)]],
        device const uint32_t    * u_gas  [[buffer(5)]],
        device const half        * u_d    [[buffer(6)]],
        device const ExpertChunk * chunks [[buffer(7)]],
        device const uint32_t    * gpairs [[buffer(8)]],
        device const float4      * x      [[buffer(9)]],  // [M, 512] float4
        device       float       * hidden [[buffer(10)]], // [M * 8, 512]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 x_sh[4][256]; // 16 KB: 4 tokens x 1024 floats (4 blocks)

    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t p0  = gpairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? gpairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? gpairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? gpairs[chk.p_beg + 3u] : p0;
    const uint32_t t0  = p0 / p.k_active;
    const uint32_t t1  = p1 / p.k_active;
    const uint32_t t2  = p2 / p.k_active;
    const uint32_t t3  = p3 / p.k_active;

    const uint32_t row0  = (tgpig.x * 4u + sgitg) * 4u;
    const uint32_t nb    = p.K >> 8; // 8
    const uint32_t k4    = p.K >> 2; // 512
    const uint32_t ib0   = tiisg >> 4;  // 0 or 1 (2 blocks in parallel, 16 lanes/block!)
    const uint32_t il16  = tiisg & 15u; // 0..15 (16 weights = 4 float4s per lane!)
    const ushort   lin   = sgitg * 32u + tiisg; // 0..127
    const uint64_t ebase = (uint64_t)chk.exp_id * p.N * nb;

    // 4 rows x 4 tokens = 16 floats per matrix, but process 1 row at a time per half?
    // Even better: only 4 float4 accumulators if we keep g_acc[4][4] + u_acc[4][4] = 32 floats!
    float g_acc[4][4];
    float u_acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 4; ++t) { g_acc[r][t] = 0.0f; u_acc[r][t] = 0.0f; }

    for (uint32_t ib_base = 0; ib_base < nb; ib_base += 4u) {
        const uint32_t xbase = ib_base << 6;
        x_sh[0][lin]        = x[(uint64_t)t0 * k4 + xbase + lin];
        x_sh[0][lin + 128u] = x[(uint64_t)t0 * k4 + xbase + lin + 128u];
        if (cnt > 1u) {
            x_sh[1][lin]        = x[(uint64_t)t1 * k4 + xbase + lin];
            x_sh[1][lin + 128u] = x[(uint64_t)t1 * k4 + xbase + lin + 128u];
        }
        if (cnt > 2u) {
            x_sh[2][lin]        = x[(uint64_t)t2 * k4 + xbase + lin];
            x_sh[2][lin + 128u] = x[(uint64_t)t2 * k4 + xbase + lin + 128u];
        }
        if (cnt > 3u) {
            x_sh[3][lin]        = x[(uint64_t)t3 * k4 + xbase + lin];
            x_sh[3][lin + 128u] = x[(uint64_t)t3 * k4 + xbase + lin + 128u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t r = 0; r < 4u; ++r) {
            const uint32_t row = row0 + r;
            if (row >= p.N) break;
            for (uint32_t ib_rel = ib0; ib_rel < 4u; ib_rel += 2u) {
                const uint32_t xoff = (ib_rel << 6) + (il16 << 2);
                const uint64_t bidx = ebase + (uint64_t)row * nb + ib_base + ib_rel;
                iq3xxs_dot4_chunk(bidx, il16, xoff, cnt, g_qs, g_gas, g_d, x_sh, g_acc[r]);
                iq3xxs_dot4_chunk(bidx, il16, xoff, cnt, u_qs, u_gas, u_d, x_sh, u_acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t ps[4] = { p0, p1, p2, p3 };
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t row = row0 + r;
        if (row >= p.N) break;
        for (uint32_t t = 0; t < cnt; ++t) {
            const float gv = simd_sum(g_acc[r][t]);
            const float uv = simd_sum(u_acc[r][t]);
            if (tiisg == 0) {
                hidden[(uint64_t)ps[t] * p.N + row] = (gv / (1.0f + exp(-gv))) * uv;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// F2. Fused Grouped MoE Gate + Up + SwiGLU (IQ2_S): K=2048 -> N=512
//     Dequantizes each active expert's weight ONCE across 1..4 tokens in chunk!
//     Indirect Grid: (512/16=32, n_chunks, 1), TG: (32, 4, 1)
// ----------------------------------------------------------------------------
kernel void moe_iq2_s_gate_up_swiglu_grouped(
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
    threadgroup float4 x_sh[4][256]; // 16 KB

    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t p0  = gpairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? gpairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? gpairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? gpairs[chk.p_beg + 3u] : p0;
    const uint32_t t0  = p0 / p.k_active;
    const uint32_t t1  = p1 / p.k_active;
    const uint32_t t2  = p2 / p.k_active;
    const uint32_t t3  = p3 / p.k_active;

    const uint32_t row0  = (tgpig.x * 4u + sgitg) * 4u;
    const uint32_t nb    = p.K >> 8;
    const uint32_t k4    = p.K >> 2;
    const uint32_t ib0   = tiisg >> 4;
    const uint32_t il16  = tiisg & 15u;
    const ushort   lin   = sgitg * 32u + tiisg;
    const uint64_t ebase = (uint64_t)chk.exp_id * p.N * nb;

    float g_acc[4][4];
    float u_acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 4; ++t) { g_acc[r][t] = 0.0f; u_acc[r][t] = 0.0f; }

    for (uint32_t ib_base = 0; ib_base < nb; ib_base += 4u) {
        const uint32_t xbase = ib_base << 6;
        x_sh[0][lin]        = x[(uint64_t)t0 * k4 + xbase + lin];
        x_sh[0][lin + 128u] = x[(uint64_t)t0 * k4 + xbase + lin + 128u];
        if (cnt > 1u) {
            x_sh[1][lin]        = x[(uint64_t)t1 * k4 + xbase + lin];
            x_sh[1][lin + 128u] = x[(uint64_t)t1 * k4 + xbase + lin + 128u];
        }
        if (cnt > 2u) {
            x_sh[2][lin]        = x[(uint64_t)t2 * k4 + xbase + lin];
            x_sh[2][lin + 128u] = x[(uint64_t)t2 * k4 + xbase + lin + 128u];
        }
        if (cnt > 3u) {
            x_sh[3][lin]        = x[(uint64_t)t3 * k4 + xbase + lin];
            x_sh[3][lin + 128u] = x[(uint64_t)t3 * k4 + xbase + lin + 128u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t r = 0; r < 4u; ++r) {
            const uint32_t row = row0 + r;
            if (row >= p.N) break;
            for (uint32_t ib_rel = ib0; ib_rel < 4u; ib_rel += 2u) {
                const uint32_t xoff = (ib_rel << 6) + (il16 << 2);
                const uint64_t bidx = ebase + (uint64_t)row * nb + ib_base + ib_rel;
                iq2s_dot4_chunk(bidx, il16, xoff, cnt, g_qs, g_signs, g_qh, g_sc, g_d, x_sh, g_acc[r]);
                iq2s_dot4_chunk(bidx, il16, xoff, cnt, u_qs, u_signs, u_qh, u_sc, u_d, x_sh, u_acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t ps[4] = { p0, p1, p2, p3 };
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t row = row0 + r;
        if (row >= p.N) break;
        for (uint32_t t = 0; t < cnt; ++t) {
            const float gv = simd_sum(g_acc[r][t]);
            const float uv = simd_sum(u_acc[r][t]);
            if (tiisg == 0) {
                hidden[(uint64_t)ps[t] * p.N + row] = (gv / (1.0f + exp(-gv))) * uv;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// F3. Grouped MoE Down Projection + Router Weight Multiply (IQ3_XXS): K=512 -> N=2048
//     Indirect Grid: (2048/16=128, n_chunks, 1), TG: (32, 4, 1)
//     Uses our proven 8 KB x_sh[4][128] (ALL 512 floats staged in ONE load!)
// ----------------------------------------------------------------------------
kernel void moe_iq3_xxs_down_weighted_grouped(
        constant MoeParams & p            [[buffer(0)]],
        device const uint32_t    * qs     [[buffer(1)]],
        device const uint32_t    * gas    [[buffer(2)]],
        device const half        * d_ar   [[buffer(3)]],
        device const ExpertChunk * chunks [[buffer(4)]],
        device const uint32_t    * gpairs [[buffer(5)]],
        device const float4      * hidden [[buffer(6)]], // [M * 8, 128] float4
        device const float       * topk_w [[buffer(7)]], // [M * 8]
        device       float       * y      [[buffer(8)]], // [M * 8, 2048]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t lut[256];
    threadgroup float4   x_sh[4][128]; // 8 KB

    const ushort lin = sgitg * 32u + tiisg;
    lut[lin]        = iq3xxs_grid[lin];
    lut[lin + 128u] = iq3xxs_grid[lin + 128u];

    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t k4  = p.K >> 2; // 128
    const uint32_t p0  = gpairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? gpairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? gpairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? gpairs[chk.p_beg + 3u] : p0;

    x_sh[0][lin] = hidden[(uint64_t)p0 * k4 + lin];
    if (cnt > 1u) x_sh[1][lin] = hidden[(uint64_t)p1 * k4 + lin];
    if (cnt > 2u) x_sh[2][lin] = hidden[(uint64_t)p2 * k4 + lin];
    if (cnt > 3u) x_sh[3][lin] = hidden[(uint64_t)p3 * k4 + lin];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.N) return;

    const uint32_t nb   = p.K >> 8; // 2
    const uint32_t ib0  = tiisg >> 4;
    const uint32_t il   = tiisg & 15u;
    const uint32_t ib32 = il >> 1;
    const uint32_t sub  = il & 1u;
    const uint64_t ebase = (uint64_t)chk.exp_id * p.N * nb;

    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t row = row0 + r;
        if (row >= p.N) break;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        for (uint32_t ib = ib0; ib < nb; ib += 2u) {
            const uint32_t xoff  = (ib << 6) + (il << 2);
            const uint64_t bidx  = ebase + (uint64_t)row * nb + ib;
            const uint32_t aux32 = gas[(bidx << 3) + ib32];
            const float dl       = (float)d_ar[bidx] * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const uint32_t qw    = qs[(bidx << 4) + il];
            const uint32_t sg0   = ksigns_iq2xs[(aux32 >> (14u * sub)) & 127u];
            const uint32_t sg1   = ksigns_iq2xs[(aux32 >> (14u * sub + 7u)) & 127u];

            const float4 f0 = float4(as_type<uchar4>(lut[qw & 0xFFu]))         * dl;
            const float4 f1 = float4(as_type<uchar4>(lut[(qw >> 8)  & 0xFFu])) * dl;
            const float4 f2 = float4(as_type<uchar4>(lut[(qw >> 16) & 0xFFu])) * dl;
            const float4 f3 = float4(as_type<uchar4>(lut[qw >> 24]))           * dl;

            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

            s0 += dot(w0, x_sh[0][xoff]) + dot(w1, x_sh[0][xoff+1u]) + dot(w2, x_sh[0][xoff+2u]) + dot(w3, x_sh[0][xoff+3u]);
            if (cnt > 1u) s1 += dot(w0, x_sh[1][xoff]) + dot(w1, x_sh[1][xoff+1u]) + dot(w2, x_sh[1][xoff+2u]) + dot(w3, x_sh[1][xoff+3u]);
            if (cnt > 2u) s2 += dot(w0, x_sh[2][xoff]) + dot(w1, x_sh[2][xoff+1u]) + dot(w2, x_sh[2][xoff+2u]) + dot(w3, x_sh[2][xoff+3u]);
            if (cnt > 3u) s3 += dot(w0, x_sh[3][xoff]) + dot(w1, x_sh[3][xoff+1u]) + dot(w2, x_sh[3][xoff+2u]) + dot(w3, x_sh[3][xoff+3u]);
        }

        const float v0 = simd_sum(s0);
        if (tiisg == 0) y[(uint64_t)p0 * p.N + row] = v0 * topk_w[p0];
        if (cnt > 1u) { const float v1 = simd_sum(s1); if (tiisg == 0) y[(uint64_t)p1 * p.N + row] = v1 * topk_w[p1]; }
        if (cnt > 2u) { const float v2 = simd_sum(s2); if (tiisg == 0) y[(uint64_t)p2 * p.N + row] = v2 * topk_w[p2]; }
        if (cnt > 3u) { const float v3 = simd_sum(s3); if (tiisg == 0) y[(uint64_t)p3 * p.N + row] = v3 * topk_w[p3]; }
    }
}

// ----------------------------------------------------------------------------
// F4. Grouped MoE Down Projection + Router Weight Multiply (IQ3_S): K=512 -> N=2048
//     Indirect Grid: (2048/16=128, n_chunks, 1), TG: (32, 4, 1)
// ----------------------------------------------------------------------------
kernel void moe_iq3_s_down_weighted_grouped(
        constant MoeParams & p            [[buffer(0)]],
        device const uint64_t    * qs     [[buffer(1)]],
        device const uint32_t    * signs  [[buffer(2)]],
        device const uint8_t     * qh     [[buffer(3)]],
        device const uint8_t     * scales [[buffer(4)]],
        device const half        * d_ar   [[buffer(5)]],
        device const ExpertChunk * chunks [[buffer(6)]],
        device const uint32_t    * gpairs [[buffer(7)]],
        device const float4      * hidden [[buffer(8)]], // [M * 8, 128] float4
        device const float       * topk_w [[buffer(9)]], // [M * 8]
        device       float       * y      [[buffer(10)]], // [M * 8, 2048]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 x_sh[4][128]; // 8 KB

    const ushort lin = sgitg * 32u + tiisg;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t k4  = p.K >> 2; // 128
    const uint32_t p0  = gpairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? gpairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? gpairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? gpairs[chk.p_beg + 3u] : p0;

    x_sh[0][lin] = hidden[(uint64_t)p0 * k4 + lin];
    if (cnt > 1u) x_sh[1][lin] = hidden[(uint64_t)p1 * k4 + lin];
    if (cnt > 2u) x_sh[2][lin] = hidden[(uint64_t)p2 * k4 + lin];
    if (cnt > 3u) x_sh[3][lin] = hidden[(uint64_t)p3 * k4 + lin];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.N) return;

    // K=512 (nb=2): 32 lanes = 2 blocks (ib=0..1) x 8 sub-blocks (il=0..7) x 2 halves?
    // Even cleaner: 16 lanes active per block -> ix = tiisg >> 3 (0..3), skip ix >= nb (only 2 blocks -> ix=0..1 active? No, use 16 lanes/block!).
    // Wait: let's use ALL 32 lanes for nb=2: ib = tiisg >> 4 (0..1), il = (tiisg >> 1) & 7 (0..7), half_sub = tiisg & 1 (0..1: 16 weights = 4 float4s)!
    const uint32_t nb    = p.K >> 8; // 2
    const uint32_t ib    = tiisg >> 4;        // 0 or 1
    const uint32_t il    = (tiisg >> 1) & 7u; // 0..7 (which 32-weight group)
    const uint32_t hsub  = tiisg & 1u;        // 0 (first 16w) or 1 (second 16w)
    const uint64_t ebase = (uint64_t)chk.exp_id * p.N * nb;
    const uint32_t xoff  = (ib << 6) + (il << 3) + (hsub << 2);

    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t row = row0 + r;
        if (row >= p.N) break;
        const uint64_t bidx = ebase + (uint64_t)row * nb + ib;
        const uint64_t qw   = qs[(bidx << 3) + il];
        const uint32_t sw   = signs[(bidx << 3) + il];
        const uint32_t qhb  = (uint32_t)qh[(bidx << 3) + il] >> (4u * hsub);
        const uint32_t scb  = (uint32_t)scales[(bidx << 2) + (il >> 1)];
        const uint32_t sc4  = (il & 1u) ? (scb >> 4) : (scb & 0x0Fu);
        const float dl = (float)d_ar[bidx] * (float)(1u + 2u * sc4);

        const uint32_t q32 = hsub ? (uint32_t)(qw >> 32) : (uint32_t)qw;
        const uint32_t s16 = hsub ? (sw >> 16) : (sw & 0xFFFFu);
        const uint8_t  sg0 = (uint8_t)(s16 & 0xFFu);
        const uint8_t  sg1 = (uint8_t)(s16 >> 8);

        const float4 f0 = float4(as_type<uchar4>(iq3s_grid[((q32 >>  0) & 0xFFu) | ((qhb << 8) & 256u)])) * dl;
        const float4 f1 = float4(as_type<uchar4>(iq3s_grid[((q32 >>  8) & 0xFFu) | ((qhb << 7) & 256u)])) * dl;
        const float4 f2 = float4(as_type<uchar4>(iq3s_grid[((q32 >> 16) & 0xFFu) | ((qhb << 6) & 256u)])) * dl;
        const float4 f3 = float4(as_type<uchar4>(iq3s_grid[((q32 >> 24) & 0xFFu) | ((qhb << 5) & 256u)])) * dl;

        const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
        const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
        const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
        const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

        float s0 = dot(w0, x_sh[0][xoff]) + dot(w1, x_sh[0][xoff+1u]) + dot(w2, x_sh[0][xoff+2u]) + dot(w3, x_sh[0][xoff+3u]);
        const float v0 = simd_sum(s0);
        if (tiisg == 0) y[(uint64_t)p0 * p.N + row] = v0 * topk_w[p0];

        if (cnt > 1u) {
            float s1 = dot(w0, x_sh[1][xoff]) + dot(w1, x_sh[1][xoff+1u]) + dot(w2, x_sh[1][xoff+2u]) + dot(w3, x_sh[1][xoff+3u]);
            const float v1 = simd_sum(s1);
            if (tiisg == 0) y[(uint64_t)p1 * p.N + row] = v1 * topk_w[p1];
        }
        if (cnt > 2u) {
            float s2 = dot(w0, x_sh[2][xoff]) + dot(w1, x_sh[2][xoff+1u]) + dot(w2, x_sh[2][xoff+2u]) + dot(w3, x_sh[2][xoff+3u]);
            const float v2 = simd_sum(s2);
            if (tiisg == 0) y[(uint64_t)p2 * p.N + row] = v2 * topk_w[p2];
        }
        if (cnt > 3u) {
            float s3 = dot(w0, x_sh[3][xoff]) + dot(w1, x_sh[3][xoff+1u]) + dot(w2, x_sh[3][xoff+2u]) + dot(w3, x_sh[3][xoff+3u]);
            const float v3 = simd_sum(s3);
            if (tiisg == 0) y[(uint64_t)p3 * p.N + row] = v3 * topk_w[p3];
        }
    }
}

// ----------------------------------------------------------------------------
// F5. Fused Shared Expert Gate+Up+SwiGLU (Q5_K) + Sigmoid(shexp_gate)
//     Grid: (512/4 = 128, M, 1), TG: (32, 2, 1)
//     AND TG x=0 also computes sigmoid(dot(gate_inp_shexp, x)) into shexp_g[tok]!
// ----------------------------------------------------------------------------
kernel void shexp_q5_k_gate_up_swiglu(
        constant GemvParams & p      [[buffer(0)]], // K=2048, N=512, M
        device const uint4  * g_qs   [[buffer(1)]],
        device const uint4  * g_qh   [[buffer(2)]],
        device const Q4KMeta * g_m   [[buffer(3)]],
        device const uint4  * u_qs   [[buffer(4)]],
        device const uint4  * u_qh   [[buffer(5)]],
        device const Q4KMeta * u_m   [[buffer(6)]],
        device const float4 * sg_w   [[buffer(7)]], // ffn_gate_inp_shexp [2048]
        device const float4 * x      [[buffer(8)]], // [M, 512] float4
        device       float  * sh_hid [[buffer(9)]], // [M, 512]
        device       float  * sh_g   [[buffer(10)]],// [M]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb   = p.K >> 8;
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);

    // Piggyback the tiny 2048-dim shared-expert gate dot product on TG x==0, sg==0!
    if (tgpig.x == 0u && sgitg == 0u) {
        float gs = 0.0f;
        for (uint32_t i = tiisg; i < (p.K >> 2); i += 32u) gs += dot(sg_w[i], xp[i]);
        gs = simd_sum(gs);
        if (tiisg == 0) sh_g[tok] = 1.0f / (1.0f + exp(-gs));
    }

    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    const uint32_t ix = tiisg >> 3;
    const uint32_t il = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t half_c = il & 1u;
    const uchar m_lo = (uchar)(1u << (2u * grp));
    const uchar m_hi = (uchar)(2u << (2u * grp));

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint32_t xb = (ib << 6) + (grp << 4) + (half_c << 2);
        const float4 xl0 = xp[xb+0u], xl1 = xp[xb+1u], xl2 = xp[xb+2u], xl3 = xp[xb+3u];
        const float4 xh0 = xp[xb+8u], xh1 = xp[xb+9u], xh2 = xp[xb+10u], xh3 = xp[xb+11u];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w) + (xl1.x+xl1.y+xl1.z+xl1.w)
                       + (xl2.x+xl2.y+xl2.z+xl2.w) + (xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w) + (xh1.x+xh1.y+xh1.z+xh1.w)
                       + (xh2.x+xh2.y+xh2.z+xh2.w) + (xh3.x+xh3.y+xh3.z+xh3.w);

        for (uint32_t r = 0; r < (has_r1 ? 2u : 1u); ++r) {
            const uint64_t idx = (uint64_t)(row0 + r) * nb + ib;
            // Gate
            {
                const uint4 qv = g_qs[(idx << 3) + il];
                const uint4 hv = g_qh[(idx << 1) + half_c];
                const Q4KMeta mt = g_m[idx];
                const float dl = (float)mt.d * (float)mt.sc[2u*grp],     ml = (float)mt.dmin * (float)mt.mn[2u*grp];
                const float dh = (float)mt.d * (float)mt.sc[2u*grp + 1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp + 1u];
                const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y), b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
                const uchar4 c0 = as_type<uchar4>(hv.x), c1 = as_type<uchar4>(hv.y), c2 = as_type<uchar4>(hv.z), c3 = as_type<uchar4>(hv.w);
                const float al = dot(xl0, float4((b0 & 0x0Fu) + select(uchar4(0), uchar4(16), (c0 & m_lo) != 0)))
                               + dot(xl1, float4((b1 & 0x0Fu) + select(uchar4(0), uchar4(16), (c1 & m_lo) != 0)))
                               + dot(xl2, float4((b2 & 0x0Fu) + select(uchar4(0), uchar4(16), (c2 & m_lo) != 0)))
                               + dot(xl3, float4((b3 & 0x0Fu) + select(uchar4(0), uchar4(16), (c3 & m_lo) != 0)));
                const float ah = dot(xh0, float4((b0 >> 4) + select(uchar4(0), uchar4(16), (c0 & m_hi) != 0)))
                               + dot(xh1, float4((b1 >> 4) + select(uchar4(0), uchar4(16), (c1 & m_hi) != 0)))
                               + dot(xh2, float4((b2 >> 4) + select(uchar4(0), uchar4(16), (c2 & m_hi) != 0)))
                               + dot(xh3, float4((b3 >> 4) + select(uchar4(0), uchar4(16), (c3 & m_hi) != 0)));
                const float v = (dl * al - ml * sl) + (dh * ah - mh * sh);
                if (r == 0u) g0 += v; else g1 += v;
            }
            // Up
            {
                const uint4 qv = u_qs[(idx << 3) + il];
                const uint4 hv = u_qh[(idx << 1) + half_c];
                const Q4KMeta mt = u_m[idx];
                const float dl = (float)mt.d * (float)mt.sc[2u*grp],     ml = (float)mt.dmin * (float)mt.mn[2u*grp];
                const float dh = (float)mt.d * (float)mt.sc[2u*grp + 1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp + 1u];
                const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y), b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
                const uchar4 c0 = as_type<uchar4>(hv.x), c1 = as_type<uchar4>(hv.y), c2 = as_type<uchar4>(hv.z), c3 = as_type<uchar4>(hv.w);
                const float al = dot(xl0, float4((b0 & 0x0Fu) + select(uchar4(0), uchar4(16), (c0 & m_lo) != 0)))
                               + dot(xl1, float4((b1 & 0x0Fu) + select(uchar4(0), uchar4(16), (c1 & m_lo) != 0)))
                               + dot(xl2, float4((b2 & 0x0Fu) + select(uchar4(0), uchar4(16), (c2 & m_lo) != 0)))
                               + dot(xl3, float4((b3 & 0x0Fu) + select(uchar4(0), uchar4(16), (c3 & m_lo) != 0)));
                const float ah = dot(xh0, float4((b0 >> 4) + select(uchar4(0), uchar4(16), (c0 & m_hi) != 0)))
                               + dot(xh1, float4((b1 >> 4) + select(uchar4(0), uchar4(16), (c1 & m_hi) != 0)))
                               + dot(xh2, float4((b2 >> 4) + select(uchar4(0), uchar4(16), (c2 & m_hi) != 0)))
                               + dot(xh3, float4((b3 >> 4) + select(uchar4(0), uchar4(16), (c3 & m_hi) != 0)));
                const float v = (dl * al - ml * sl) + (dh * ah - mh * sh);
                if (r == 0u) u0 += v; else u1 += v;
            }
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (tiisg == 0) {
        sh_hid[(uint64_t)tok * p.N + row0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has_r1) sh_hid[(uint64_t)tok * p.N + row0 + 1u] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

// ----------------------------------------------------------------------------
// F6. Fused Shared Expert Down (Q5_K) * sh_g + Sum of 8 Routed Experts -> ffn_out
//     Grid: (2048/4 = 512, M, 1), TG: (32, 2, 1)
//     Note: K=512 (nb=2), so use ix = tiisg >> 4 (0..1: 2 blocks), il = (tiisg >> 1) & 7?
//     Even cleaner: standard ix = tiisg >> 3 (0..3), skip ix >= nb (2 blocks -> 16 lanes active,
//     or better: 2 blocks x 16 lanes/block? At 2048 rows x 2 blocks = 0.7 MB, 16 lanes is 100% DRAM bound!).
// ----------------------------------------------------------------------------
kernel void moe_reduce_and_shexp_down_q5k(
        constant GemvParams & p      [[buffer(0)]], // K=512, N=2048, M
        device const uint4  * d_qs   [[buffer(1)]],
        device const uint4  * d_qh   [[buffer(2)]],
        device const Q4KMeta * d_m   [[buffer(3)]],
        device const float4 * sh_hid [[buffer(4)]], // [M, 128] float4
        device const float  * sh_g   [[buffer(5)]], // [M]
        device const float  * moe_dw [[buffer(6)]], // [M, 8, 2048]
        device       float  * ffn_out[[buffer(7)]], // [M, 2048]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb   = p.K >> 8; // 2
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    const uint32_t ix = tiisg >> 3;  // 0..3
    const uint32_t il = tiisg & 7u;  // 0..7
    const uint32_t grp = il >> 1;
    const uint32_t half_c = il & 1u;
    const uchar m_lo = (uchar)(1u << (2u * grp));
    const uchar m_hi = (uchar)(2u << (2u * grp));

    device const float4 * xp = sh_hid + (uint64_t)tok * (p.K >> 2);
    float sum0 = 0.0f, sum1 = 0.0f;

    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint32_t xb = (ib << 6) + (grp << 4) + (half_c << 2);
        const float4 xl0 = xp[xb+0u], xl1 = xp[xb+1u], xl2 = xp[xb+2u], xl3 = xp[xb+3u];
        const float4 xh0 = xp[xb+8u], xh1 = xp[xb+9u], xh2 = xp[xb+10u], xh3 = xp[xb+11u];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w) + (xl1.x+xl1.y+xl1.z+xl1.w)
                       + (xl2.x+xl2.y+xl2.z+xl2.w) + (xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w) + (xh1.x+xh1.y+xh1.z+xh1.w)
                       + (xh2.x+xh2.y+xh2.z+xh2.w) + (xh3.x+xh3.y+xh3.z+xh3.w);

        for (uint32_t r = 0; r < (has_r1 ? 2u : 1u); ++r) {
            const uint64_t idx = (uint64_t)(row0 + r) * nb + ib;
            const uint4 qv = d_qs[(idx << 3) + il];
            const uint4 hv = d_qh[(idx << 1) + half_c];
            const Q4KMeta mt = d_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp],     ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp + 1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp + 1u];
            const uchar4 b0 = as_type<uchar4>(qv.x), b1 = as_type<uchar4>(qv.y), b2 = as_type<uchar4>(qv.z), b3 = as_type<uchar4>(qv.w);
            const uchar4 c0 = as_type<uchar4>(hv.x), c1 = as_type<uchar4>(hv.y), c2 = as_type<uchar4>(hv.z), c3 = as_type<uchar4>(hv.w);
            const float al = dot(xl0, float4((b0 & 0x0Fu) + select(uchar4(0), uchar4(16), (c0 & m_lo) != 0)))
                           + dot(xl1, float4((b1 & 0x0Fu) + select(uchar4(0), uchar4(16), (c1 & m_lo) != 0)))
                           + dot(xl2, float4((b2 & 0x0Fu) + select(uchar4(0), uchar4(16), (c2 & m_lo) != 0)))
                           + dot(xl3, float4((b3 & 0x0Fu) + select(uchar4(0), uchar4(16), (c3 & m_lo) != 0)));
            const float ah = dot(xh0, float4((b0 >> 4) + select(uchar4(0), uchar4(16), (c0 & m_hi) != 0)))
                           + dot(xh1, float4((b1 >> 4) + select(uchar4(0), uchar4(16), (c1 & m_hi) != 0)))
                           + dot(xh2, float4((b2 >> 4) + select(uchar4(0), uchar4(16), (c2 & m_hi) != 0)))
                           + dot(xh3, float4((b3 >> 4) + select(uchar4(0), uchar4(16), (c3 & m_hi) != 0)));
            const float v = (dl * al - ml * sl) + (dh * ah - mh * sh);
            if (r == 0u) sum0 += v; else sum1 += v;
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        const float sg = sh_g[tok];
        const uint64_t mbase = (uint64_t)tok * 8u * p.N;
        float r0 = sum0 * sg;
        for (uint32_t k = 0; k < 8u; ++k) r0 += moe_dw[mbase + (uint64_t)k * p.N + row0];
        ffn_out[(uint64_t)tok * p.N + row0] = r0;
        if (has_r1) {
            float r1 = sum1 * sg;
            for (uint32_t k = 0; k < 8u; ++k) r1 += moe_dw[mbase + (uint64_t)k * p.N + row0 + 1u];
            ffn_out[(uint64_t)tok * p.N + row0 + 1u] = r1;
        }
    }
}

// ----------------------------------------------------------------------------
// G. Input Embedding -> 4-Stream HC Init (repeats [M, 2048] -> [M, 4, 2048])
//    Grid: (8, M, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void hc_init_repeat_f32(
        constant HcNormParams & p [[buffer(0)]],
        device const float * emb  [[buffer(1)]], // [M, 2048]
        device       float * hc   [[buffer(2)]], // [M, 4, 2048]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t i   = tgpig.x * 256u + tiitg;
    const uint32_t tok = tgpig.y;
    if (i >= p.D) return;
    const float v = emb[(uint64_t)tok * p.D + i];
    const uint64_t base = (uint64_t)tok * 4u * p.D + i;
    hc[base + 0u * p.D] = v;
    hc[base + 1u * p.D] = v;
    hc[base + 2u * p.D] = v;
    hc[base + 3u * p.D] = v;
}

