// ============================================================================
// qwen4-m6-engine: Zero-Spill Speed-of-Light Metal 4.0 Shaders
//   Key Apple M6 Hardware Rule: NEVER dynamically index a thread-local array
//   (`sum[t]` with runtime `t`), or the compiler spills the entire array to
//   device thread-stack DRAM! Every kernel below uses compile-time unrolled
//   `template<int TM>` + explicit scalar accumulators -> ~26 regs, 0 spills!
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Zero-Spill Templated SoA Q8_0 GEMV (TM = 1, 2, 4, 8)
//    Grid: (ceil(N / 4), 1, 1), TG: (32, 4, 1) [1 row/sg, 4 rows/TG]
// ----------------------------------------------------------------------------
template<int TM>
kernel void soa_q8_0_gemv_t(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * qs     [[buffer(1)]],
        device const half   * d_arr  [[buffer(2)]],
        device const float4 * x      [[buffer(3)]],
        device       float  * y      [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const uint32_t nb  = p.K >> 5;
    const uint32_t k4  = p.K >> 2;
    const uint32_t M   = p.M;
    const uint32_t ib0 = tiisg >> 2;
    const uint32_t il  = tiisg & 3u;
    const uint64_t bbase = (uint64_t)row * nb;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (uint32_t ib = ib0; ib < nb; ib += 8u) {
        const uint64_t idx = bbase + ib;
        const uint4 qv = qs[(idx << 1) + (il >> 1)];
        const uint2 q2 = (il & 1u) ? qv.zw : qv.xy;
        const float d  = (float)d_arr[idx];
        const float4 wa = float4(as_type<char4>(q2.x)) * d;
        const float4 wb = float4(as_type<char4>(q2.y)) * d;
        const uint32_t xo = (ib << 3) + (il << 1);

        s0 += dot(wa, x[xo]) + dot(wb, x[xo + 1u]);
        if (TM >= 2 && 1u < M) s1 += dot(wa, x[1u*k4 + xo]) + dot(wb, x[1u*k4 + xo + 1u]);
        if (TM >= 4 && 2u < M) s2 += dot(wa, x[2u*k4 + xo]) + dot(wb, x[2u*k4 + xo + 1u]);
        if (TM >= 4 && 3u < M) s3 += dot(wa, x[3u*k4 + xo]) + dot(wb, x[3u*k4 + xo + 1u]);
        if (TM >= 8 && 4u < M) s4 += dot(wa, x[4u*k4 + xo]) + dot(wb, x[4u*k4 + xo + 1u]);
        if (TM >= 8 && 5u < M) s5 += dot(wa, x[5u*k4 + xo]) + dot(wb, x[5u*k4 + xo + 1u]);
        if (TM >= 8 && 6u < M) s6 += dot(wa, x[6u*k4 + xo]) + dot(wb, x[6u*k4 + xo + 1u]);
        if (TM >= 8 && 7u < M) s7 += dot(wa, x[7u*k4 + xo]) + dot(wb, x[7u*k4 + xo + 1u]);
    }
    s0 = simd_sum(s0); if (tiisg == 0) y[row] = s0;
    if (TM >= 2 && 1u < M) { s1 = simd_sum(s1); if (tiisg == 0) y[1u*p.N + row] = s1; }
    if (TM >= 4 && 2u < M) { s2 = simd_sum(s2); if (tiisg == 0) y[2u*p.N + row] = s2; }
    if (TM >= 4 && 3u < M) { s3 = simd_sum(s3); if (tiisg == 0) y[3u*p.N + row] = s3; }
    if (TM >= 8 && 4u < M) { s4 = simd_sum(s4); if (tiisg == 0) y[4u*p.N + row] = s4; }
    if (TM >= 8 && 5u < M) { s5 = simd_sum(s5); if (tiisg == 0) y[5u*p.N + row] = s5; }
    if (TM >= 8 && 6u < M) { s6 = simd_sum(s6); if (tiisg == 0) y[6u*p.N + row] = s6; }
    if (TM >= 8 && 7u < M) { s7 = simd_sum(s7); if (tiisg == 0) y[7u*p.N + row] = s7; }
}
template [[host_name("soa_q8_0_gemv_m1")]] kernel void soa_q8_0_gemv_t<1>(constant GemvParams&, device const uint4*, device const half*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q8_0_gemv_m4")]] kernel void soa_q8_0_gemv_t<4>(constant GemvParams&, device const uint4*, device const half*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q8_0_gemv_m8")]] kernel void soa_q8_0_gemv_t<8>(constant GemvParams&, device const uint4*, device const half*, device const float4*, device float*, uint3, ushort, ushort);

// ----------------------------------------------------------------------------
// 2. Zero-Spill Templated SoA Q4_K GEMV (TM = 1, 4, 8)
//    Streams 1 float4 weight at a time -> ONLY 4 weight regs live!
// ----------------------------------------------------------------------------
#define DOT_TM_F4(w, off) \
    s0 += dot(w, x[off]); \
    if (TM >= 4 && 1u < M) s1 += dot(w, x[1u*k4 + (off)]); \
    if (TM >= 4 && 2u < M) s2 += dot(w, x[2u*k4 + (off)]); \
    if (TM >= 4 && 3u < M) s3 += dot(w, x[3u*k4 + (off)]); \
    if (TM >= 8 && 4u < M) s4 += dot(w, x[4u*k4 + (off)]); \
    if (TM >= 8 && 5u < M) s5 += dot(w, x[5u*k4 + (off)]); \
    if (TM >= 8 && 6u < M) s6 += dot(w, x[6u*k4 + (off)]); \
    if (TM >= 8 && 7u < M) s7 += dot(w, x[7u*k4 + (off)])

template<int TM>
kernel void soa_q4_k_gemv_t(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * qs     [[buffer(1)]],
        device const Q4KMeta * meta  [[buffer(2)]],
        device const float4 * x      [[buffer(3)]],
        device       float  * y      [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const uint32_t nb  = p.K >> 8;
    const uint32_t k4  = p.K >> 2;
    const uint32_t M   = p.M;
    const uint32_t ix  = tiisg >> 3;
    const uint32_t il  = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t hc  = il & 1u;
    const uint64_t bbase = (uint64_t)row * nb;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint64_t idx = bbase + ib;
        const uint4 q0 = qs[(idx << 3) + il];
        const Q4KMeta mt = meta[idx];
        const float dl = (float)mt.d * (float)mt.sc[2u*grp],     ml = (float)mt.dmin * (float)mt.mn[2u*grp];
        const float dh = (float)mt.d * (float)mt.sc[2u*grp + 1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp + 1u];
        const uint32_t xb = (ib << 6) + (grp << 4) + (hc << 2);

        const uchar4 b0 = as_type<uchar4>(q0.x);
        DOT_TM_F4(float4(b0 & 0x0Fu) * dl - ml, xb + 0u);
        DOT_TM_F4(float4(b0 >> 4)    * dh - mh, xb + 8u);
        const uchar4 b1 = as_type<uchar4>(q0.y);
        DOT_TM_F4(float4(b1 & 0x0Fu) * dl - ml, xb + 1u);
        DOT_TM_F4(float4(b1 >> 4)    * dh - mh, xb + 9u);
        const uchar4 b2 = as_type<uchar4>(q0.z);
        DOT_TM_F4(float4(b2 & 0x0Fu) * dl - ml, xb + 2u);
        DOT_TM_F4(float4(b2 >> 4)    * dh - mh, xb + 10u);
        const uchar4 b3 = as_type<uchar4>(q0.w);
        DOT_TM_F4(float4(b3 & 0x0Fu) * dl - ml, xb + 3u);
        DOT_TM_F4(float4(b3 >> 4)    * dh - mh, xb + 11u);
    }
    s0 = simd_sum(s0); if (tiisg == 0) y[row] = s0;
    if (TM >= 4 && 1u < M) { s1 = simd_sum(s1); if (tiisg == 0) y[1u*p.N + row] = s1; }
    if (TM >= 4 && 2u < M) { s2 = simd_sum(s2); if (tiisg == 0) y[2u*p.N + row] = s2; }
    if (TM >= 4 && 3u < M) { s3 = simd_sum(s3); if (tiisg == 0) y[3u*p.N + row] = s3; }
    if (TM >= 8 && 4u < M) { s4 = simd_sum(s4); if (tiisg == 0) y[4u*p.N + row] = s4; }
    if (TM >= 8 && 5u < M) { s5 = simd_sum(s5); if (tiisg == 0) y[5u*p.N + row] = s5; }
    if (TM >= 8 && 6u < M) { s6 = simd_sum(s6); if (tiisg == 0) y[6u*p.N + row] = s6; }
    if (TM >= 8 && 7u < M) { s7 = simd_sum(s7); if (tiisg == 0) y[7u*p.N + row] = s7; }
}
template [[host_name("soa_q4_k_gemv_m1")]] kernel void soa_q4_k_gemv_t<1>(constant GemvParams&, device const uint4*, device const Q4KMeta*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q4_k_gemv_m4")]] kernel void soa_q4_k_gemv_t<4>(constant GemvParams&, device const uint4*, device const Q4KMeta*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q4_k_gemv_m8")]] kernel void soa_q4_k_gemv_t<8>(constant GemvParams&, device const uint4*, device const Q4KMeta*, device const float4*, device float*, uint3, ushort, ushort);

// ----------------------------------------------------------------------------
// 3. Zero-Spill Templated SoA Q5_K GEMV (TM = 1, 4, 8) -- powers output.weight!
// ----------------------------------------------------------------------------
template<int TM>
kernel void soa_q5_k_gemv_t(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * qs     [[buffer(1)]],
        device const uint4  * qh     [[buffer(2)]],
        device const Q4KMeta * meta  [[buffer(3)]],
        device const float4 * x      [[buffer(4)]],
        device       float  * y      [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const uint32_t nb  = p.K >> 8;
    const uint32_t k4  = p.K >> 2;
    const uint32_t M   = p.M;
    const uint32_t ix  = tiisg >> 3;
    const uint32_t il  = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t hc  = il & 1u;
    const uchar m_lo   = (uchar)(1u << (2u * grp));
    const uchar m_hi   = (uchar)(2u << (2u * grp));
    const uint64_t bbase = (uint64_t)row * nb;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint64_t idx = bbase + ib;
        const uint4 q0 = qs[(idx << 3) + il];
        const uint4 h0 = qh[(idx << 1) + hc];
        const Q4KMeta mt = meta[idx];
        const float dl = (float)mt.d * (float)mt.sc[2u*grp],     ml = (float)mt.dmin * (float)mt.mn[2u*grp];
        const float dh = (float)mt.d * (float)mt.sc[2u*grp + 1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp + 1u];
        const uint32_t xb = (ib << 6) + (grp << 4) + (hc << 2);

        {
            const uchar4 b = as_type<uchar4>(q0.x), c = as_type<uchar4>(h0.x);
            DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb + 0u);
            DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb + 8u);
        }
        {
            const uchar4 b = as_type<uchar4>(q0.y), c = as_type<uchar4>(h0.y);
            DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb + 1u);
            DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb + 9u);
        }
        {
            const uchar4 b = as_type<uchar4>(q0.z), c = as_type<uchar4>(h0.z);
            DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb + 2u);
            DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb + 10u);
        }
        {
            const uchar4 b = as_type<uchar4>(q0.w), c = as_type<uchar4>(h0.w);
            DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb + 3u);
            DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb + 11u);
        }
    }
    s0 = simd_sum(s0); if (tiisg == 0) y[row] = s0;
    if (TM >= 4 && 1u < M) { s1 = simd_sum(s1); if (tiisg == 0) y[1u*p.N + row] = s1; }
    if (TM >= 4 && 2u < M) { s2 = simd_sum(s2); if (tiisg == 0) y[2u*p.N + row] = s2; }
    if (TM >= 4 && 3u < M) { s3 = simd_sum(s3); if (tiisg == 0) y[3u*p.N + row] = s3; }
    if (TM >= 8 && 4u < M) { s4 = simd_sum(s4); if (tiisg == 0) y[4u*p.N + row] = s4; }
    if (TM >= 8 && 5u < M) { s5 = simd_sum(s5); if (tiisg == 0) y[5u*p.N + row] = s5; }
    if (TM >= 8 && 6u < M) { s6 = simd_sum(s6); if (tiisg == 0) y[6u*p.N + row] = s6; }
    if (TM >= 8 && 7u < M) { s7 = simd_sum(s7); if (tiisg == 0) y[7u*p.N + row] = s7; }
}
template [[host_name("soa_q5_k_gemv_m1")]] kernel void soa_q5_k_gemv_t<1>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q5_k_gemv_m4")]] kernel void soa_q5_k_gemv_t<4>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q5_k_gemv_m8")]] kernel void soa_q5_k_gemv_t<8>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device float*, uint3, ushort, ushort);

// ----------------------------------------------------------------------------
// 4. Zero-Spill Templated SoA Q6_K GEMV (TM = 1, 4, 8, incl. nb==1 0-idle-lane!)
// ----------------------------------------------------------------------------
template<int TM>
kernel void soa_q6_k_gemv_t(
        constant GemvParams & p      [[buffer(0)]],
        device const uint32_t * ql   [[buffer(1)]],
        device const uint32_t * qh   [[buffer(2)]],
        device const int8_t   * sc   [[buffer(3)]],
        device const half     * d_ar [[buffer(4)]],
        device const float4   * x    [[buffer(5)]],
        device       float    * y    [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb  = p.K >> 8;
    const uint32_t k4  = p.K >> 2;
    const uint32_t M   = p.M;
    const uint32_t tid = tiisg >> 1;
    const uint32_t ix  = tiisg & 1u;
    const uint32_t ip  = tid >> 3;
    const uint32_t il  = tid & 7u;
    const uint32_t is  = (ip << 3) + (il >> 2);
    const uint32_t ql_w = (ip << 4) + il;
    const uint32_t qh_w = (ip << 3) + il;
    const uint32_t x_f4 = (ip << 5) + il;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    if (nb == 1u) {
        const uint32_t row0 = (tgpig.x * 4u + sgitg) * 2u;
        const uint32_t row  = row0 + ix;
        if (row0 >= p.N) return;
        if (row < p.N) {
            const uchar4 b1 = as_type<uchar4>(ql[(uint64_t)row * 32u + ql_w]);
            const uchar4 b2 = as_type<uchar4>(ql[(uint64_t)row * 32u + ql_w + 8u]);
            const uchar4 bh = as_type<uchar4>(qh[(uint64_t)row * 16u + qh_w]);
            const float d   = (float)d_ar[row];
            device const int8_t * scp = sc + (uint64_t)row * 16u + is;
            DOT_TM_F4(float4(char4((b1 & 0x0Fu) | ((bh & 0x03u) << 4)) - char4(32)) * (d * (float)scp[0]), x_f4 + 0u);
            DOT_TM_F4(float4(char4((b2 & 0x0Fu) | ((bh & 0x0Cu) << 2)) - char4(32)) * (d * (float)scp[2]), x_f4 + 8u);
            DOT_TM_F4(float4(char4((b1 >> 4)    | ((bh & 0x30u)     )) - char4(32)) * (d * (float)scp[4]), x_f4 + 16u);
            DOT_TM_F4(float4(char4((b2 >> 4)    | ((bh & 0xC0u) >> 2)) - char4(32)) * (d * (float)scp[6]), x_f4 + 24u);
        }
        #define REDUCE_NB1(sv, ti) \
            sv += simd_shuffle_xor(sv, 2); sv += simd_shuffle_xor(sv, 4); \
            sv += simd_shuffle_xor(sv, 8); sv += simd_shuffle_xor(sv, 16); \
            if (tiisg < 2 && row0 + tiisg < p.N) y[(uint64_t)(ti)*p.N + row0 + tiisg] = sv
        REDUCE_NB1(s0, 0);
        if (TM >= 4 && 1u < M) { REDUCE_NB1(s1, 1); }
        if (TM >= 4 && 2u < M) { REDUCE_NB1(s2, 2); }
        if (TM >= 4 && 3u < M) { REDUCE_NB1(s3, 3); }
        if (TM >= 8 && 4u < M) { REDUCE_NB1(s4, 4); }
        if (TM >= 8 && 5u < M) { REDUCE_NB1(s5, 5); }
        if (TM >= 8 && 6u < M) { REDUCE_NB1(s6, 6); }
        if (TM >= 8 && 7u < M) { REDUCE_NB1(s7, 7); }
        #undef REDUCE_NB1
        return;
    }

    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const uint64_t bbase = (uint64_t)row * nb;
    for (uint32_t ib = ix; ib < nb; ib += 2u) {
        const uint64_t i0 = bbase + ib;
        const uchar4 b1 = as_type<uchar4>(ql[(i0 << 5) + ql_w]);
        const uchar4 b2 = as_type<uchar4>(ql[(i0 << 5) + ql_w + 8u]);
        const uchar4 bh = as_type<uchar4>(qh[(i0 << 4) + qh_w]);
        const float d   = (float)d_ar[i0];
        device const int8_t * scp = sc + (i0 << 4) + is;
        const uint32_t xb = (ib << 6) + x_f4;
        DOT_TM_F4(float4(char4((b1 & 0x0Fu) | ((bh & 0x03u) << 4)) - char4(32)) * (d * (float)scp[0]), xb + 0u);
        DOT_TM_F4(float4(char4((b2 & 0x0Fu) | ((bh & 0x0Cu) << 2)) - char4(32)) * (d * (float)scp[2]), xb + 8u);
        DOT_TM_F4(float4(char4((b1 >> 4)    | ((bh & 0x30u)     )) - char4(32)) * (d * (float)scp[4]), xb + 16u);
        DOT_TM_F4(float4(char4((b2 >> 4)    | ((bh & 0xC0u) >> 2)) - char4(32)) * (d * (float)scp[6]), xb + 24u);
    }
    s0 = simd_sum(s0); if (tiisg == 0) y[row] = s0;
    if (TM >= 4 && 1u < M) { s1 = simd_sum(s1); if (tiisg == 0) y[1u*p.N + row] = s1; }
    if (TM >= 4 && 2u < M) { s2 = simd_sum(s2); if (tiisg == 0) y[2u*p.N + row] = s2; }
    if (TM >= 4 && 3u < M) { s3 = simd_sum(s3); if (tiisg == 0) y[3u*p.N + row] = s3; }
    if (TM >= 8 && 4u < M) { s4 = simd_sum(s4); if (tiisg == 0) y[4u*p.N + row] = s4; }
    if (TM >= 8 && 5u < M) { s5 = simd_sum(s5); if (tiisg == 0) y[5u*p.N + row] = s5; }
    if (TM >= 8 && 6u < M) { s6 = simd_sum(s6); if (tiisg == 0) y[6u*p.N + row] = s6; }
    if (TM >= 8 && 7u < M) { s7 = simd_sum(s7); if (tiisg == 0) y[7u*p.N + row] = s7; }
}
template [[host_name("soa_q6_k_gemv_m1")]] kernel void soa_q6_k_gemv_t<1>(constant GemvParams&, device const uint32_t*, device const uint32_t*, device const int8_t*, device const half*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q6_k_gemv_m4")]] kernel void soa_q6_k_gemv_t<4>(constant GemvParams&, device const uint32_t*, device const uint32_t*, device const int8_t*, device const half*, device const float4*, device float*, uint3, ushort, ushort);
template [[host_name("soa_q6_k_gemv_m8")]] kernel void soa_q6_k_gemv_t<8>(constant GemvParams&, device const uint32_t*, device const uint32_t*, device const int8_t*, device const half*, device const float4*, device float*, uint3, ushort, ushort);

// ----------------------------------------------------------------------------
// 5. Zero-Spill Templated Shared Expert Gate+Up+SwiGLU & Down+MoE Reduce (Q5_K)
// ----------------------------------------------------------------------------
template<int TM>
kernel void shexp_q5_k_gate_up_swiglu_t(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * g_qs   [[buffer(1)]],
        device const uint4  * g_qh   [[buffer(2)]],
        device const Q4KMeta * g_m   [[buffer(3)]],
        device const uint4  * u_qs   [[buffer(4)]],
        device const uint4  * u_qh   [[buffer(5)]],
        device const Q4KMeta * u_m   [[buffer(6)]],
        device const float4 * sg_w   [[buffer(7)]],
        device const float4 * x      [[buffer(8)]],
        device       float  * sh_hid [[buffer(9)]],
        device       float  * sh_g   [[buffer(10)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t M  = p.M;
    const uint32_t k4 = p.K >> 2;
    if (tgpig.x == 0u && sgitg == 0u) {
        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
        for (uint32_t i = tiisg; i < k4; i += 32u) {
            float4 w = sg_w[i];
            DOT_TM_F4(w, i);
        }
        s0 = simd_sum(s0); if (tiisg == 0) sh_g[0] = 1.0f / (1.0f + exp(-s0));
        if (TM >= 4 && 1u < M) { s1 = simd_sum(s1); if (tiisg == 0) sh_g[1] = 1.0f / (1.0f + exp(-s1)); }
        if (TM >= 4 && 2u < M) { s2 = simd_sum(s2); if (tiisg == 0) sh_g[2] = 1.0f / (1.0f + exp(-s2)); }
        if (TM >= 4 && 3u < M) { s3 = simd_sum(s3); if (tiisg == 0) sh_g[3] = 1.0f / (1.0f + exp(-s3)); }
        if (TM >= 8 && 4u < M) { s4 = simd_sum(s4); if (tiisg == 0) sh_g[4] = 1.0f / (1.0f + exp(-s4)); }
        if (TM >= 8 && 5u < M) { s5 = simd_sum(s5); if (tiisg == 0) sh_g[5] = 1.0f / (1.0f + exp(-s5)); }
        if (TM >= 8 && 6u < M) { s6 = simd_sum(s6); if (tiisg == 0) sh_g[6] = 1.0f / (1.0f + exp(-s6)); }
        if (TM >= 8 && 7u < M) { s7 = simd_sum(s7); if (tiisg == 0) sh_g[7] = 1.0f / (1.0f + exp(-s7)); }
    }
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const uint32_t nb  = p.K >> 8;
    const uint32_t ix  = tiisg >> 3;
    const uint32_t il  = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t hc  = il & 1u;
    const uchar m_lo   = (uchar)(1u << (2u * grp));
    const uchar m_hi   = (uchar)(2u << (2u * grp));

    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;

    #define DOT_G(w, off) \
        g0 += dot(w, x[off]); \
        if (TM >= 4 && 1u < M) g1 += dot(w, x[1u*k4 + (off)]); \
        if (TM >= 4 && 2u < M) g2 += dot(w, x[2u*k4 + (off)]); \
        if (TM >= 4 && 3u < M) g3 += dot(w, x[3u*k4 + (off)]); \
        if (TM >= 8 && 4u < M) g4 += dot(w, x[4u*k4 + (off)]); \
        if (TM >= 8 && 5u < M) g5 += dot(w, x[5u*k4 + (off)]); \
        if (TM >= 8 && 6u < M) g6 += dot(w, x[6u*k4 + (off)]); \
        if (TM >= 8 && 7u < M) g7 += dot(w, x[7u*k4 + (off)])

    #define DOT_U(w, off) \
        u0 += dot(w, x[off]); \
        if (TM >= 4 && 1u < M) u1 += dot(w, x[1u*k4 + (off)]); \
        if (TM >= 4 && 2u < M) u2 += dot(w, x[2u*k4 + (off)]); \
        if (TM >= 4 && 3u < M) u3 += dot(w, x[3u*k4 + (off)]); \
        if (TM >= 8 && 4u < M) u4 += dot(w, x[4u*k4 + (off)]); \
        if (TM >= 8 && 5u < M) u5 += dot(w, x[5u*k4 + (off)]); \
        if (TM >= 8 && 6u < M) u6 += dot(w, x[6u*k4 + (off)]); \
        if (TM >= 8 && 7u < M) u7 += dot(w, x[7u*k4 + (off)])

    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint64_t idx = (uint64_t)row * nb + ib;
        const uint32_t xb  = (ib << 6) + (grp << 4) + (hc << 2);
        {
            const uint4 q0 = g_qs[(idx << 3) + il], h0 = g_qh[(idx << 1) + hc];
            const Q4KMeta mt = g_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
            uchar4 b, c;
            b = as_type<uchar4>(q0.x); c = as_type<uchar4>(h0.x);
            DOT_G(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+0u);
            DOT_G(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+8u);
            b = as_type<uchar4>(q0.y); c = as_type<uchar4>(h0.y);
            DOT_G(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+1u);
            DOT_G(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+9u);
            b = as_type<uchar4>(q0.z); c = as_type<uchar4>(h0.z);
            DOT_G(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+2u);
            DOT_G(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+10u);
            b = as_type<uchar4>(q0.w); c = as_type<uchar4>(h0.w);
            DOT_G(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+3u);
            DOT_G(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+11u);
        }
        {
            const uint4 q0 = u_qs[(idx << 3) + il], h0 = u_qh[(idx << 1) + hc];
            const Q4KMeta mt = u_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
            uchar4 b, c;
            b = as_type<uchar4>(q0.x); c = as_type<uchar4>(h0.x);
            DOT_U(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+0u);
            DOT_U(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+8u);
            b = as_type<uchar4>(q0.y); c = as_type<uchar4>(h0.y);
            DOT_U(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+1u);
            DOT_U(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+9u);
            b = as_type<uchar4>(q0.z); c = as_type<uchar4>(h0.z);
            DOT_U(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+2u);
            DOT_U(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+10u);
            b = as_type<uchar4>(q0.w); c = as_type<uchar4>(h0.w);
            DOT_U(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+3u);
            DOT_U(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+11u);
        }
    }
    #undef DOT_G
    #undef DOT_U

    #define STORE_SW(gv, uv, ti) { float _g = simd_sum(gv), _u = simd_sum(uv); if (tiisg == 0) sh_hid[(uint64_t)(ti)*p.N + row] = (_g / (1.0f + exp(-_g))) * _u; }
    STORE_SW(g0, u0, 0);
    if (TM >= 4 && 1u < M) STORE_SW(g1, u1, 1);
    if (TM >= 4 && 2u < M) STORE_SW(g2, u2, 2);
    if (TM >= 4 && 3u < M) STORE_SW(g3, u3, 3);
    if (TM >= 8 && 4u < M) STORE_SW(g4, u4, 4);
    if (TM >= 8 && 5u < M) STORE_SW(g5, u5, 5);
    if (TM >= 8 && 6u < M) STORE_SW(g6, u6, 6);
    if (TM >= 8 && 7u < M) STORE_SW(g7, u7, 7);
    #undef STORE_SW
}
template [[host_name("shexp_q5_k_gu_m1")]] kernel void shexp_q5_k_gate_up_swiglu_t<1>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device const float4*, device float*, device float*, uint3, ushort, ushort);
template [[host_name("shexp_q5_k_gu_m4")]] kernel void shexp_q5_k_gate_up_swiglu_t<4>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device const float4*, device float*, device float*, uint3, ushort, ushort);
template [[host_name("shexp_q5_k_gu_m8")]] kernel void shexp_q5_k_gate_up_swiglu_t<8>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device const float4*, device float*, device float*, uint3, ushort, ushort);

template<int TM>
kernel void moe_reduce_and_shexp_down_q5k_t(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * d_qs   [[buffer(1)]],
        device const uint4  * d_qh   [[buffer(2)]],
        device const Q4KMeta * d_m   [[buffer(3)]],
        device const float4 * x      [[buffer(4)]], // sh_hid [M, 128]
        device const float  * sh_g   [[buffer(5)]],
        device const float  * moe_dw [[buffer(6)]],
        device       float  * ffn_out[[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row0 = (tgpig.x * 4u + sgitg) * 2u;
    if (row0 >= p.N) return;
    const uint32_t rsub = tiisg >> 4;
    const uint32_t row  = row0 + rsub;
    const uint32_t ib   = (tiisg >> 3) & 1u;
    const uint32_t il   = tiisg & 7u;
    const uint32_t grp  = il >> 1;
    const uint32_t hc   = il & 1u;
    const uchar m_lo    = (uchar)(1u << (2u * grp));
    const uchar m_hi    = (uchar)(2u << (2u * grp));
    const uint32_t M    = p.M;
    const uint32_t k4   = p.K >> 2;

    float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
    if (row < p.N) {
        const uint64_t idx = (uint64_t)row * 2u + ib;
        const uint4 q0 = d_qs[(idx << 3) + il], h0 = d_qh[(idx << 1) + hc];
        const Q4KMeta mt = d_m[idx];
        const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
        const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
        const uint32_t xb = (ib << 6) + (grp << 4) + (hc << 2);
        uchar4 b, c;
        b = as_type<uchar4>(q0.x); c = as_type<uchar4>(h0.x);
        DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+0u);
        DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+8u);
        b = as_type<uchar4>(q0.y); c = as_type<uchar4>(h0.y);
        DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+1u);
        DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+9u);
        b = as_type<uchar4>(q0.z); c = as_type<uchar4>(h0.z);
        DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+2u);
        DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+10u);
        b = as_type<uchar4>(q0.w); c = as_type<uchar4>(h0.w);
        DOT_TM_F4(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, xb+3u);
        DOT_TM_F4(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, xb+11u);
    }

    #define STORE_RED(sv, ti) { \
        sv += simd_shuffle_xor(sv, 1); sv += simd_shuffle_xor(sv, 2); \
        sv += simd_shuffle_xor(sv, 4); sv += simd_shuffle_xor(sv, 8); \
        if ((tiisg & 15u) == 0u && row < p.N) { \
            const uint64_t mbase = (uint64_t)(ti) * 8u * p.N; \
            float res = sv * sh_g[ti]; \
            for (uint32_t k = 0; k < 8u; ++k) res += moe_dw[mbase + (uint64_t)k * p.N + row]; \
            ffn_out[(uint64_t)(ti) * p.N + row] = res; \
        } \
    }
    STORE_RED(s0, 0);
    if (TM >= 4 && 1u < M) STORE_RED(s1, 1);
    if (TM >= 4 && 2u < M) STORE_RED(s2, 2);
    if (TM >= 4 && 3u < M) STORE_RED(s3, 3);
    if (TM >= 8 && 4u < M) STORE_RED(s4, 4);
    if (TM >= 8 && 5u < M) STORE_RED(s5, 5);
    if (TM >= 8 && 6u < M) STORE_RED(s6, 6);
    if (TM >= 8 && 7u < M) STORE_RED(s7, 7);
    #undef STORE_RED
}
template [[host_name("moe_red_shexp_m1")]] kernel void moe_reduce_and_shexp_down_q5k_t<1>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device const float*, device const float*, device float*, uint3, ushort, ushort);
template [[host_name("moe_red_shexp_m4")]] kernel void moe_reduce_and_shexp_down_q5k_t<4>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device const float*, device const float*, device float*, uint3, ushort, ushort);
template [[host_name("moe_red_shexp_m8")]] kernel void moe_reduce_and_shexp_down_q5k_t<8>(constant GemvParams&, device const uint4*, device const uint4*, device const Q4KMeta*, device const float4*, device const float*, device const float*, device float*, uint3, ushort, ushort);
#undef DOT_TM_F4

// ----------------------------------------------------------------------------
// 6. Zero-Spill Grouped MoE Gate+Up+SwiGLU (1 row/sg -> 4 rows/TG, 8 scalar regs!)
//    Eliminates g_acc[4][4] & u_acc[4][4] thread-stack DRAM spilling completely!
//    Indirect Grid: (512/4 = 128, n_chunks, 1), TG: (32, 4, 1)
// ----------------------------------------------------------------------------
kernel void moe_route_chunks_dual_v2(
        constant MoeParams & p        [[buffer(0)]],
        device const int32_t * ids    [[buffer(1)]],
        device ExpertChunk   * chunks [[buffer(2)]],
        device uint32_t      * gpairs [[buffer(3)]],
        device IndirectArgs  * indir  [[buffer(4)]], // [0]=gate+up(4 rows/TG), [1]=down(16 rows/TG)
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
        indir[0].tg_x = (p.N + 3u) / 4u;    // 512/4 = 128 (zero-spill 1 row/sg!)
        indir[0].tg_y = tot_chk;
        indir[0].tg_z = 1u;
        indir[1].tg_x = (p.K + 15u) / 16u;  // 2048/16 = 128 (down 4 rows/sg, 1 row at a time!)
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

kernel void moe_iq3_xxs_gu_grouped_v2(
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
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t p0  = gpairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? gpairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? gpairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? gpairs[chk.p_beg + 3u] : p0;
    const uint32_t t0  = p0 / p.k_active, t1 = p1 / p.k_active, t2 = p2 / p.k_active, t3 = p3 / p.k_active;

    const uint32_t nb   = p.K >> 8; // 8
    const uint32_t k4   = p.K >> 2; // 512
    const uint32_t ib0  = tiisg >> 4;
    const uint32_t il16 = tiisg & 15u;
    const uint32_t ib32 = il16 >> 1;
    const uint32_t sub  = il16 & 1u;
    const uint64_t rbase = ((uint64_t)chk.exp_id * p.N + row) * nb;

    // 8 explicit scalar registers -> 0 array indexing, 0 spills, 0 barriers! (x is L1/L2 cached!)
    float g0=0,g1=0,g2=0,g3=0, u0=0,u1=0,u2=0,u3=0;
    for (uint32_t ib = ib0; ib < nb; ib += 2u) {
        const uint32_t xo = (ib << 6) + (il16 << 2);
        const uint64_t bidx = rbase + ib;
        // Gate
        {
            const uint32_t aux = g_gas[(bidx << 3) + ib32];
            const float dl = (float)g_d[bidx] * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t qw = g_qs[(bidx << 4) + il16];
            const uint32_t sg0 = ksigns_iq2xs[(aux >> (14u * sub)) & 127u];
            const uint32_t sg1 = ksigns_iq2xs[(aux >> (14u * sub + 7u)) & 127u];
            const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu])) * dl;
            const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8) & 0xFFu])) * dl;
            const float4 f2 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 16) & 0xFFu])) * dl;
            const float4 f3 = float4(as_type<uchar4>(iq3xxs_grid[qw >> 24])) * dl;
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            device const float4 * x0 = x + (uint64_t)t0 * k4 + xo;
            g0 += dot(w0, x0[0]) + dot(w1, x0[1]) + dot(w2, x0[2]) + dot(w3, x0[3]);
            if (cnt > 1u) { device const float4 * x1 = x + (uint64_t)t1 * k4 + xo; g1 += dot(w0, x1[0]) + dot(w1, x1[1]) + dot(w2, x1[2]) + dot(w3, x1[3]); }
            if (cnt > 2u) { device const float4 * x2 = x + (uint64_t)t2 * k4 + xo; g2 += dot(w0, x2[0]) + dot(w1, x2[1]) + dot(w2, x2[2]) + dot(w3, x2[3]); }
            if (cnt > 3u) { device const float4 * x3 = x + (uint64_t)t3 * k4 + xo; g3 += dot(w0, x3[0]) + dot(w1, x3[1]) + dot(w2, x3[2]) + dot(w3, x3[3]); }
        }
        // Up
        {
            const uint32_t aux = u_gas[(bidx << 3) + ib32];
            const float dl = (float)u_d[bidx] * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t qw = u_qs[(bidx << 4) + il16];
            const uint32_t sg0 = ksigns_iq2xs[(aux >> (14u * sub)) & 127u];
            const uint32_t sg1 = ksigns_iq2xs[(aux >> (14u * sub + 7u)) & 127u];
            const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu])) * dl;
            const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8) & 0xFFu])) * dl;
            const float4 f2 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 16) & 0xFFu])) * dl;
            const float4 f3 = float4(as_type<uchar4>(iq3xxs_grid[qw >> 24])) * dl;
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            device const float4 * x0 = x + (uint64_t)t0 * k4 + xo;
            u0 += dot(w0, x0[0]) + dot(w1, x0[1]) + dot(w2, x0[2]) + dot(w3, x0[3]);
            if (cnt > 1u) { device const float4 * x1 = x + (uint64_t)t1 * k4 + xo; u1 += dot(w0, x1[0]) + dot(w1, x1[1]) + dot(w2, x1[2]) + dot(w3, x1[3]); }
            if (cnt > 2u) { device const float4 * x2 = x + (uint64_t)t2 * k4 + xo; u2 += dot(w0, x2[0]) + dot(w1, x2[1]) + dot(w2, x2[2]) + dot(w3, x2[3]); }
            if (cnt > 3u) { device const float4 * x3 = x + (uint64_t)t3 * k4 + xo; u3 += dot(w0, x3[0]) + dot(w1, x3[1]) + dot(w2, x3[2]) + dot(w3, x3[3]); }
        }
    }
    { float gv = simd_sum(g0), uv = simd_sum(u0); if (tiisg == 0) hidden[(uint64_t)p0 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
    if (cnt > 1u) { float gv = simd_sum(g1), uv = simd_sum(u1); if (tiisg == 0) hidden[(uint64_t)p1 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
    if (cnt > 2u) { float gv = simd_sum(g2), uv = simd_sum(u2); if (tiisg == 0) hidden[(uint64_t)p2 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
    if (cnt > 3u) { float gv = simd_sum(g3), uv = simd_sum(u3); if (tiisg == 0) hidden[(uint64_t)p3 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
}

kernel void moe_iq2_s_gu_grouped_v2(
        constant MoeParams & p             [[buffer(0)]],
        device const uint32_t    * g_qs    [[buffer(1)]],
        device const uint32_t    * g_sg    [[buffer(2)]],
        device const uint8_t     * g_qh    [[buffer(3)]],
        device const uint8_t     * g_sc    [[buffer(4)]],
        device const half        * g_d     [[buffer(5)]],
        device const uint32_t    * u_qs    [[buffer(6)]],
        device const uint32_t    * u_sg    [[buffer(7)]],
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
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t p0  = gpairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? gpairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? gpairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? gpairs[chk.p_beg + 3u] : p0;
    const uint32_t t0  = p0 / p.k_active, t1 = p1 / p.k_active, t2 = p2 / p.k_active, t3 = p3 / p.k_active;

    const uint32_t nb   = p.K >> 8;
    const uint32_t k4   = p.K >> 2;
    const uint32_t ib0  = tiisg >> 4;
    const uint32_t il16 = tiisg & 15u;
    const uint32_t ib32 = il16 >> 1;
    const uint32_t hsub = il16 & 1u;
    const uint64_t rbase = ((uint64_t)chk.exp_id * p.N + row) * nb;

    float g0=0,g1=0,g2=0,g3=0, u0=0,u1=0,u2=0,u3=0;
    for (uint32_t ib = ib0; ib < nb; ib += 2u) {
        const uint32_t xo = (ib << 6) + (il16 << 2);
        const uint64_t bidx = rbase + ib;
        // Gate
        {
            const uint32_t qw = g_qs[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t sw = g_sg[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t qhb = (uint32_t)g_qh[(bidx << 3) + ib32] >> (4u * hsub);
            const uint32_t scb = (uint32_t)g_sc[(bidx << 3) + ib32];
            const float dl = (float)g_d[bidx] * (0.5f + (float)(hsub ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f;
            const uint64_t gr0 = iq2s_grid[(qw & 0xFFu) | ((qhb << 8) & 0x300u)];
            const uint64_t gr1 = iq2s_grid[((qw >> 8) & 0xFFu) | ((qhb << 6) & 0x300u)];
            const uint8_t sg0 = (uint8_t)(sw & 0xFFu), sg1 = (uint8_t)((sw >> 8) & 0xFFu);
            const float4 f0 = float4(as_type<uchar4>((uint32_t)gr0)) * dl, f1 = float4(as_type<uchar4>((uint32_t)(gr0 >> 32))) * dl;
            const float4 f2 = float4(as_type<uchar4>((uint32_t)gr1)) * dl, f3 = float4(as_type<uchar4>((uint32_t)(gr1 >> 32))) * dl;
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            device const float4 * x0 = x + (uint64_t)t0 * k4 + xo;
            g0 += dot(w0, x0[0]) + dot(w1, x0[1]) + dot(w2, x0[2]) + dot(w3, x0[3]);
            if (cnt > 1u) { device const float4 * x1 = x + (uint64_t)t1 * k4 + xo; g1 += dot(w0, x1[0]) + dot(w1, x1[1]) + dot(w2, x1[2]) + dot(w3, x1[3]); }
            if (cnt > 2u) { device const float4 * x2 = x + (uint64_t)t2 * k4 + xo; g2 += dot(w0, x2[0]) + dot(w1, x2[1]) + dot(w2, x2[2]) + dot(w3, x2[3]); }
            if (cnt > 3u) { device const float4 * x3 = x + (uint64_t)t3 * k4 + xo; g3 += dot(w0, x3[0]) + dot(w1, x3[1]) + dot(w2, x3[2]) + dot(w3, x3[3]); }
        }
        // Up
        {
            const uint32_t qw = u_qs[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t sw = u_sg[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t qhb = (uint32_t)u_qh[(bidx << 3) + ib32] >> (4u * hsub);
            const uint32_t scb = (uint32_t)u_sc[(bidx << 3) + ib32];
            const float dl = (float)u_d[bidx] * (0.5f + (float)(hsub ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f;
            const uint64_t gr0 = iq2s_grid[(qw & 0xFFu) | ((qhb << 8) & 0x300u)];
            const uint64_t gr1 = iq2s_grid[((qw >> 8) & 0xFFu) | ((qhb << 6) & 0x300u)];
            const uint8_t sg0 = (uint8_t)(sw & 0xFFu), sg1 = (uint8_t)((sw >> 8) & 0xFFu);
            const float4 f0 = float4(as_type<uchar4>((uint32_t)gr0)) * dl, f1 = float4(as_type<uchar4>((uint32_t)(gr0 >> 32))) * dl;
            const float4 f2 = float4(as_type<uchar4>((uint32_t)gr1)) * dl, f3 = float4(as_type<uchar4>((uint32_t)(gr1 >> 32))) * dl;
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            device const float4 * x0 = x + (uint64_t)t0 * k4 + xo;
            u0 += dot(w0, x0[0]) + dot(w1, x0[1]) + dot(w2, x0[2]) + dot(w3, x0[3]);
            if (cnt > 1u) { device const float4 * x1 = x + (uint64_t)t1 * k4 + xo; u1 += dot(w0, x1[0]) + dot(w1, x1[1]) + dot(w2, x1[2]) + dot(w3, x1[3]); }
            if (cnt > 2u) { device const float4 * x2 = x + (uint64_t)t2 * k4 + xo; u2 += dot(w0, x2[0]) + dot(w1, x2[1]) + dot(w2, x2[2]) + dot(w3, x2[3]); }
            if (cnt > 3u) { device const float4 * x3 = x + (uint64_t)t3 * k4 + xo; u3 += dot(w0, x3[0]) + dot(w1, x3[1]) + dot(w2, x3[2]) + dot(w3, x3[3]); }
        }
    }
    { float gv = simd_sum(g0), uv = simd_sum(u0); if (tiisg == 0) hidden[(uint64_t)p0 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
    if (cnt > 1u) { float gv = simd_sum(g1), uv = simd_sum(u1); if (tiisg == 0) hidden[(uint64_t)p1 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
    if (cnt > 2u) { float gv = simd_sum(g2), uv = simd_sum(u2); if (tiisg == 0) hidden[(uint64_t)p2 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
    if (cnt > 3u) { float gv = simd_sum(g3), uv = simd_sum(u3); if (tiisg == 0) hidden[(uint64_t)p3 * p.N + row] = (gv / (1.0f + exp(-gv))) * uv; }
}

// ----------------------------------------------------------------------------
// 7. Zero-Spill / Zero-Barrier M=1 Fast Path MoE Kernels (22 regs, 100% occupancy!)
// ----------------------------------------------------------------------------
kernel void moe_iq3_xxs_gate_up_swiglu_n1(
        constant MoeParams & p       [[buffer(0)]],
        device const uint32_t * g_qs [[buffer(1)]],
        device const uint32_t * g_gas[[buffer(2)]],
        device const half     * g_d  [[buffer(3)]],
        device const uint32_t * u_qs [[buffer(4)]],
        device const uint32_t * u_gas[[buffer(5)]],
        device const half     * u_d  [[buffer(6)]],
        device const int32_t  * ids  [[buffer(7)]],
        device const float4   * x    [[buffer(8)]],
        device       float    * hid  [[buffer(9)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row  = tgpig.x * 4u + sgitg;
    const uint32_t slot = tgpig.y;
    if (row >= p.N) return;
    const uint32_t nb   = p.K >> 8;
    const uint32_t ib0  = tiisg >> 4;
    const uint32_t il16 = tiisg & 15u;
    const uint32_t ib32 = il16 >> 1;
    const uint32_t sub  = il16 & 1u;
    const uint64_t rbase = ((uint64_t)(uint32_t)ids[slot] * p.N + row) * nb;

    float gs = 0.0f, us = 0.0f;
    for (uint32_t ib = ib0; ib < nb; ib += 2u) {
        const uint32_t xoff = (ib << 6) + (il16 << 2);
        const float4 x0 = x[xoff+0u], x1 = x[xoff+1u], x2 = x[xoff+2u], x3 = x[xoff+3u];
        const uint64_t bidx = rbase + ib;
        {
            const uint32_t aux = g_gas[(bidx << 3) + ib32];
            const float dl = (float)g_d[bidx] * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t qw = g_qs[(bidx << 4) + il16];
            const uint32_t sg0 = ksigns_iq2xs[(aux >> (14u * sub)) & 127u];
            const uint32_t sg1 = ksigns_iq2xs[(aux >> (14u * sub + 7u)) & 127u];
            const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu]));
            const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8) & 0xFFu]));
            const float4 f2 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 16) & 0xFFu]));
            const float4 f3 = float4(as_type<uchar4>(iq3xxs_grid[qw >> 24]));
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            gs += dl * (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3));
        }
        {
            const uint32_t aux = u_gas[(bidx << 3) + ib32];
            const float dl = (float)u_d[bidx] * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t qw = u_qs[(bidx << 4) + il16];
            const uint32_t sg0 = ksigns_iq2xs[(aux >> (14u * sub)) & 127u];
            const uint32_t sg1 = ksigns_iq2xs[(aux >> (14u * sub + 7u)) & 127u];
            const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu]));
            const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8) & 0xFFu]));
            const float4 f2 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 16) & 0xFFu]));
            const float4 f3 = float4(as_type<uchar4>(iq3xxs_grid[qw >> 24]));
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            us += dl * (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3));
        }
    }
    gs = simd_sum(gs); us = simd_sum(us);
    if (tiisg == 0) hid[(uint64_t)slot * p.N + row] = (gs / (1.0f + exp(-gs))) * us;
}

kernel void moe_iq2_s_gate_up_swiglu_n1(
        constant MoeParams & p         [[buffer(0)]],
        device const uint32_t * g_qs   [[buffer(1)]],
        device const uint32_t * g_sg   [[buffer(2)]],
        device const uint8_t  * g_qh   [[buffer(3)]],
        device const uint8_t  * g_sc   [[buffer(4)]],
        device const half     * g_d    [[buffer(5)]],
        device const uint32_t * u_qs   [[buffer(6)]],
        device const uint32_t * u_sg   [[buffer(7)]],
        device const uint8_t  * u_qh   [[buffer(8)]],
        device const uint8_t  * u_sc   [[buffer(9)]],
        device const half     * u_d    [[buffer(10)]],
        device const int32_t  * ids    [[buffer(11)]],
        device const float4   * x      [[buffer(12)]],
        device       float    * hid    [[buffer(13)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row  = tgpig.x * 4u + sgitg;
    const uint32_t slot = tgpig.y;
    if (row >= p.N) return;
    const uint32_t nb   = p.K >> 8;
    const uint32_t ib0  = tiisg >> 4;
    const uint32_t il16 = tiisg & 15u;
    const uint32_t ib32 = il16 >> 1;
    const uint32_t hsub = il16 & 1u;
    const uint64_t rbase = ((uint64_t)(uint32_t)ids[slot] * p.N + row) * nb;

    float gs = 0.0f, us = 0.0f;
    for (uint32_t ib = ib0; ib < nb; ib += 2u) {
        const uint32_t xoff = (ib << 6) + (il16 << 2);
        const float4 x0 = x[xoff+0u], x1 = x[xoff+1u], x2 = x[xoff+2u], x3 = x[xoff+3u];
        const uint64_t bidx = rbase + ib;
        {
            const uint32_t qw = g_qs[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t sw = g_sg[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t qhb = (uint32_t)g_qh[(bidx << 3) + ib32] >> (4u * hsub);
            const uint32_t scb = (uint32_t)g_sc[(bidx << 3) + ib32];
            const float dl = (float)g_d[bidx] * (0.5f + (float)(hsub ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f;
            const uint64_t g0 = iq2s_grid[(qw & 0xFFu) | ((qhb << 8) & 0x300u)];
            const uint64_t g1 = iq2s_grid[((qw >> 8) & 0xFFu) | ((qhb << 6) & 0x300u)];
            const uint8_t sg0 = (uint8_t)(sw & 0xFFu), sg1 = (uint8_t)((sw >> 8) & 0xFFu);
            const float4 f0 = float4(as_type<uchar4>((uint32_t)g0)), f1 = float4(as_type<uchar4>((uint32_t)(g0 >> 32)));
            const float4 f2 = float4(as_type<uchar4>((uint32_t)g1)), f3 = float4(as_type<uchar4>((uint32_t)(g1 >> 32)));
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            gs += dl * (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3));
        }
        {
            const uint32_t qw = u_qs[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t sw = u_sg[(bidx << 3) + ib32] >> (16u * hsub);
            const uint32_t qhb = (uint32_t)u_qh[(bidx << 3) + ib32] >> (4u * hsub);
            const uint32_t scb = (uint32_t)u_sc[(bidx << 3) + ib32];
            const float dl = (float)u_d[bidx] * (0.5f + (float)(hsub ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f;
            const uint64_t g0 = iq2s_grid[(qw & 0xFFu) | ((qhb << 8) & 0x300u)];
            const uint64_t g1 = iq2s_grid[((qw >> 8) & 0xFFu) | ((qhb << 6) & 0x300u)];
            const uint8_t sg0 = (uint8_t)(sw & 0xFFu), sg1 = (uint8_t)((sw >> 8) & 0xFFu);
            const float4 f0 = float4(as_type<uchar4>((uint32_t)g0)), f1 = float4(as_type<uchar4>((uint32_t)(g0 >> 32)));
            const float4 f2 = float4(as_type<uchar4>((uint32_t)g1)), f3 = float4(as_type<uchar4>((uint32_t)(g1 >> 32)));
            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));
            us += dl * (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3));
        }
    }
    gs = simd_sum(gs); us = simd_sum(us);
    if (tiisg == 0) hid[(uint64_t)slot * p.N + row] = (gs / (1.0f + exp(-gs))) * us;
}

kernel void moe_iq3_xxs_down_weighted_n1(
        constant MoeParams & p       [[buffer(0)]],
        device const uint32_t * qs   [[buffer(1)]],
        device const uint32_t * gas  [[buffer(2)]],
        device const half     * d_ar [[buffer(3)]],
        device const int32_t  * ids  [[buffer(4)]],
        device const float    * tw   [[buffer(5)]],
        device const float4   * hid  [[buffer(6)]],
        device       float    * y    [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row  = tgpig.x * 4u + sgitg;
    const uint32_t slot = tgpig.y;
    if (row >= p.N) return;
    const uint32_t ib   = tiisg >> 4;
    const uint32_t il16 = tiisg & 15u;
    const uint32_t ib32 = il16 >> 1;
    const uint32_t sub  = il16 & 1u;
    const uint64_t bidx = ((uint64_t)(uint32_t)ids[slot] * p.N + row) * 2u + ib;

    const uint32_t aux = gas[(bidx << 3) + ib32];
    const float dl = (float)d_ar[bidx] * (0.5f + (float)(aux >> 28)) * 0.5f;
    const uint32_t qw = qs[(bidx << 4) + il16];
    const uint32_t sg0 = ksigns_iq2xs[(aux >> (14u * sub)) & 127u];
    const uint32_t sg1 = ksigns_iq2xs[(aux >> (14u * sub + 7u)) & 127u];
    const float4 f0 = float4(as_type<uchar4>(iq3xxs_grid[qw & 0xFFu]));
    const float4 f1 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 8) & 0xFFu]));
    const float4 f2 = float4(as_type<uchar4>(iq3xxs_grid[(qw >> 16) & 0xFFu]));
    const float4 f3 = float4(as_type<uchar4>(iq3xxs_grid[qw >> 24]));
    const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
    const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
    const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
    const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

    device const float4 * xp = hid + (uint64_t)slot * 128u + (ib << 6) + (il16 << 2);
    float s = simd_sum(dl * (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])));
    if (tiisg == 0) y[(uint64_t)slot * p.N + row] = s * tw[slot];
}

kernel void moe_iq3_s_down_weighted_n1(
        constant MoeParams & p       [[buffer(0)]],
        device const uint64_t * qs   [[buffer(1)]],
        device const uint32_t * sg   [[buffer(2)]],
        device const uint8_t  * qh   [[buffer(3)]],
        device const uint8_t  * sc   [[buffer(4)]],
        device const half     * d_ar [[buffer(5)]],
        device const int32_t  * ids  [[buffer(6)]],
        device const float    * tw   [[buffer(7)]],
        device const float4   * hid  [[buffer(8)]],
        device       float    * y    [[buffer(9)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row  = tgpig.x * 4u + sgitg;
    const uint32_t slot = tgpig.y;
    if (row >= p.N) return;
    const uint32_t ib   = tiisg >> 4;
    const uint32_t il   = (tiisg >> 1) & 7u;
    const uint32_t hsub = tiisg & 1u;
    const uint64_t bidx = ((uint64_t)(uint32_t)ids[slot] * p.N + row) * 2u + ib;

    const uint64_t qw  = qs[(bidx << 3) + il];
    const uint32_t sw  = sg[(bidx << 3) + il];
    const uint32_t qhb = (uint32_t)qh[(bidx << 3) + il] >> (4u * hsub);
    const uint32_t scb = (uint32_t)sc[(bidx << 2) + (il >> 1)];
    const float dl = (float)d_ar[bidx] * (float)(1u + 2u * (il & 1u ? (scb >> 4) : (scb & 0x0Fu)));

    const uint32_t q32 = hsub ? (uint32_t)(qw >> 32) : (uint32_t)qw;
    const uint32_t s16 = hsub ? (sw >> 16) : (sw & 0xFFFFu);
    const uint8_t  sg0 = (uint8_t)(s16 & 0xFFu), sg1 = (uint8_t)(s16 >> 8);
    const float4 f0 = float4(as_type<uchar4>(iq3s_grid[((q32 >>  0) & 0xFFu) | ((qhb << 8) & 256u)]));
    const float4 f1 = float4(as_type<uchar4>(iq3s_grid[((q32 >>  8) & 0xFFu) | ((qhb << 7) & 256u)]));
    const float4 f2 = float4(as_type<uchar4>(iq3s_grid[((q32 >> 16) & 0xFFu) | ((qhb << 6) & 256u)]));
    const float4 f3 = float4(as_type<uchar4>(iq3s_grid[((q32 >> 24) & 0xFFu) | ((qhb << 5) & 256u)]));
    const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
    const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
    const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
    const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

    device const float4 * xp = hid + (uint64_t)slot * 128u + (ib << 6) + (il << 3) + (hsub << 2);
    float s = simd_sum(dl * (dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])));
    if (tiisg == 0) y[(uint64_t)slot * p.N + row] = s * tw[slot];
}

// ----------------------------------------------------------------------------
// 8. Fast 2-Stage GPU Argmax over [M, n_vocab] -> top1_id[M], top1_val[M]
// ----------------------------------------------------------------------------
struct ArgmaxParams {
    uint32_t n_vocab;
    uint32_t M;
    uint32_t n_blocks;
    uint32_t pad;
};

kernel void argmax_stage1_f32(
        constant ArgmaxParams & p [[buffer(0)]],
        device const float * lg   [[buffer(1)]],
        device       float * pval [[buffer(2)]],
        device       int32_t * pid[[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t stride = 256u * p.n_blocks;
    device const float * row = lg + (uint64_t)tok * p.n_vocab;

    float bv = -INFINITY;
    int32_t bi = 0;
    for (uint32_t i = tgpig.x * 256u + tiitg; i < p.n_vocab; i += stride) {
        float v = row[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }

    threadgroup float tv[256];
    threadgroup int32_t ti[256];
    tv[tiitg] = bv;
    ti[tiitg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tiitg < s && tv[tiitg + s] > tv[tiitg]) {
            tv[tiitg] = tv[tiitg + s];
            ti[tiitg] = ti[tiitg + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tiitg == 0) {
        pval[(uint64_t)tok * p.n_blocks + tgpig.x] = tv[0];
        pid [(uint64_t)tok * p.n_blocks + tgpig.x] = ti[0];
    }
}

kernel void argmax_stage2_f32(
        constant ArgmaxParams & p [[buffer(0)]],
        device const float   * pval [[buffer(1)]],
        device const int32_t * pid  [[buffer(2)]],
        device       float   * oval [[buffer(3)]],
        device       int32_t * oid  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    threadgroup float tv[256];
    threadgroup int32_t ti[256];
    tv[tiitg] = pval[(uint64_t)tok * p.n_blocks + tiitg];
    ti[tiitg] = pid [(uint64_t)tok * p.n_blocks + tiitg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tiitg < s && tv[tiitg + s] > tv[tiitg]) {
            tv[tiitg] = tv[tiitg + s];
            ti[tiitg] = ti[tiitg + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tiitg == 0) {
        oval[tok] = tv[0];
        oid [tok] = ti[0];
    }
}

// ============================================================================
// 9. MTP (blk.40) + Shortlist lm_head + Ping-Pong SSM Replay Kernels
// ============================================================================

// Fuses: RMSNorm(emb[2048])*enorm[2048] + RMSNorm(h_nextn[8192])*hnorm[8192]
//        -> concat[4, 4096] where stream h has [enorm_tok[0..2047], hnorm[h][0..2047]]!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void mtp_eh_concat_f32(
        constant HcNormParams & p [[buffer(0)]],
        device const float * emb   [[buffer(1)]], // [2048]
        device const float * enorm [[buffer(2)]], // [2048]
        device const float * hprev [[buffer(3)]], // [8192]
        device const float * hnorm [[buffer(4)]], // [8192]
        device       float * out   [[buffer(5)]], // [4, 4096]
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    float se = 0.0f, sh = 0.0f;
    for (uint32_t i = tiitg; i < 2048u; i += 256u) { float v = emb[i]; se = fma(v, v, se); }
    for (uint32_t i = tiitg; i < 8192u; i += 256u) { float v = hprev[i]; sh = fma(v, v, sh); }
    se = simd_sum(se);
    sh = simd_sum(sh);
    threadgroup float tg_e[8], tg_h[8];
    if (tiisg == 0) { tg_e[sgitg] = se; tg_h[sgitg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        float te = 0.0f, th = 0.0f;
        for (int s = 0; s < 8; ++s) { te += tg_e[s]; th += tg_h[s]; }
        tg_e[0] = rsqrt(te / 2048.0f + p.eps);
        tg_h[0] = rsqrt(th / 8192.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_e = tg_e[0], inv_h = tg_h[0];
    for (uint32_t i = tiitg; i < 2048u; i += 256u) {
        const float ev = emb[i] * inv_e * enorm[i];
        for (uint32_t h = 0; h < 4u; ++h) {
            out[h * 4096u + i]         = ev;
            out[h * 4096u + 2048u + i] = hprev[h * 2048u + i] * inv_h * hnorm[h * 2048u + i];
        }
    }
}

// Q4_K Shared Expert Gate+Up+SwiGLU for MTP blk.40 (M=1)
kernel void shexp_q4_k_gu_m1(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * g_qs   [[buffer(1)]],
        device const Q4KMeta * g_m   [[buffer(2)]],
        device const uint4  * u_qs   [[buffer(3)]],
        device const Q4KMeta * u_m   [[buffer(4)]],
        device const float4 * sg_w   [[buffer(5)]],
        device const float4 * x      [[buffer(6)]],
        device       float  * sh_hid [[buffer(7)]],
        device       float  * sh_g   [[buffer(8)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t k4 = p.K >> 2;
    if (tgpig.x == 0u && sgitg == 0u) {
        float gs = 0.0f;
        for (uint32_t i = tiisg; i < k4; i += 32u) gs += dot(sg_w[i], x[i]);
        gs = simd_sum(gs);
        if (tiisg == 0) sh_g[0] = 1.0f / (1.0f + exp(-gs));
    }
    const uint32_t row = tgpig.x * 4u + sgitg;
    if (row >= p.N) return;
    const uint32_t nb  = p.K >> 8;
    const uint32_t ix  = tiisg >> 3;
    const uint32_t il  = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t hc  = il & 1u;

    float gs = 0.0f, us = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint64_t idx = (uint64_t)row * nb + ib;
        const uint32_t xb  = (ib << 6) + (grp << 4) + (hc << 2);
        const float4 xl0 = x[xb+0], xl1 = x[xb+1], xl2 = x[xb+2], xl3 = x[xb+3];
        const float4 xh0 = x[xb+8], xh1 = x[xb+9], xh2 = x[xb+10], xh3 = x[xb+11];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w)+(xl1.x+xl1.y+xl1.z+xl1.w)+(xl2.x+xl2.y+xl2.z+xl2.w)+(xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w)+(xh1.x+xh1.y+xh1.z+xh1.w)+(xh2.x+xh2.y+xh2.z+xh2.w)+(xh3.x+xh3.y+xh3.z+xh3.w);
        {
            const uint4 q0 = g_qs[(idx << 3) + il];
            const Q4KMeta mt = g_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
            const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
            gs += (dl*(dot(xl0,float4(b0&0xFu))+dot(xl1,float4(b1&0xFu))+dot(xl2,float4(b2&0xFu))+dot(xl3,float4(b3&0xFu))) - ml*sl)
                + (dh*(dot(xh0,float4(b0>>4))  +dot(xh1,float4(b1>>4))  +dot(xh2,float4(b2>>4))  +dot(xh3,float4(b3>>4)))   - mh*sh);
        }
        {
            const uint4 q0 = u_qs[(idx << 3) + il];
            const Q4KMeta mt = u_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
            const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
            us += (dl*(dot(xl0,float4(b0&0xFu))+dot(xl1,float4(b1&0xFu))+dot(xl2,float4(b2&0xFu))+dot(xl3,float4(b3&0xFu))) - ml*sl)
                + (dh*(dot(xh0,float4(b0>>4))  +dot(xh1,float4(b1>>4))  +dot(xh2,float4(b2>>4))  +dot(xh3,float4(b3>>4)))   - mh*sh);
        }
    }
    gs = simd_sum(gs); us = simd_sum(us);
    if (tiisg == 0) sh_hid[row] = (gs / (1.0f + exp(-gs))) * us;
}

// Q4_K Routed MoE Gate+Up+SwiGLU for MTP blk.40 (M=1, Grid: (512/4, 8, 1), TG: (32, 4, 1))
kernel void moe_q4_k_gate_up_swiglu_n1(
        constant MoeParams & p       [[buffer(0)]],
        device const uint4   * g_qs  [[buffer(1)]],
        device const Q4KMeta * g_m   [[buffer(2)]],
        device const uint4   * u_qs  [[buffer(3)]],
        device const Q4KMeta * u_m   [[buffer(4)]],
        device const int32_t * ids   [[buffer(5)]],
        device const float4  * x     [[buffer(6)]],
        device       float   * hid   [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row  = tgpig.x * 4u + sgitg;
    const uint32_t slot = tgpig.y;
    if (row >= p.N) return;
    const uint32_t nb  = p.K >> 8;
    const uint32_t ix  = tiisg >> 3;
    const uint32_t il  = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t hc  = il & 1u;
    const uint64_t rbase = ((uint64_t)(uint32_t)ids[slot] * p.N + row) * nb;

    float gs = 0.0f, us = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint64_t idx = rbase + ib;
        const uint32_t xb  = (ib << 6) + (grp << 4) + (hc << 2);
        const float4 xl0 = x[xb+0], xl1 = x[xb+1], xl2 = x[xb+2], xl3 = x[xb+3];
        const float4 xh0 = x[xb+8], xh1 = x[xb+9], xh2 = x[xb+10], xh3 = x[xb+11];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w)+(xl1.x+xl1.y+xl1.z+xl1.w)+(xl2.x+xl2.y+xl2.z+xl2.w)+(xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w)+(xh1.x+xh1.y+xh1.z+xh1.w)+(xh2.x+xh2.y+xh2.z+xh2.w)+(xh3.x+xh3.y+xh3.z+xh3.w);
        {
            const uint4 q0 = g_qs[(idx << 3) + il];
            const Q4KMeta mt = g_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
            const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
            gs += (dl*(dot(xl0,float4(b0&0xFu))+dot(xl1,float4(b1&0xFu))+dot(xl2,float4(b2&0xFu))+dot(xl3,float4(b3&0xFu))) - ml*sl)
                + (dh*(dot(xh0,float4(b0>>4))  +dot(xh1,float4(b1>>4))  +dot(xh2,float4(b2>>4))  +dot(xh3,float4(b3>>4)))   - mh*sh);
        }
        {
            const uint4 q0 = u_qs[(idx << 3) + il];
            const Q4KMeta mt = u_m[idx];
            const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
            const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
            const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
            us += (dl*(dot(xl0,float4(b0&0xFu))+dot(xl1,float4(b1&0xFu))+dot(xl2,float4(b2&0xFu))+dot(xl3,float4(b3&0xFu))) - ml*sl)
                + (dh*(dot(xh0,float4(b0>>4))  +dot(xh1,float4(b1>>4))  +dot(xh2,float4(b2>>4))  +dot(xh3,float4(b3>>4)))   - mh*sh);
        }
    }
    gs = simd_sum(gs); us = simd_sum(us);
    if (tiisg == 0) hid[(uint64_t)slot * p.N + row] = (gs / (1.0f + exp(-gs))) * us;
}

// Q4_K Routed MoE Down + Router Weight for MTP blk.40 (K=512, N=2048, M=1, Grid: (2048/8, 8, 1), TG: (32, 4, 1))
kernel void moe_q4_k_down_weighted_n1(
        constant MoeParams & p       [[buffer(0)]],
        device const uint4   * qs    [[buffer(1)]],
        device const Q4KMeta * meta  [[buffer(2)]],
        device const int32_t * ids   [[buffer(3)]],
        device const float   * tw    [[buffer(4)]],
        device const float4  * hid   [[buffer(5)]],
        device       float   * y     [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row0 = (tgpig.x * 4u + sgitg) * 2u;
    const uint32_t slot = tgpig.y;
    const uint32_t row  = row0 + (tiisg >> 4);
    const uint32_t ib   = (tiisg >> 3) & 1u;
    const uint32_t il   = tiisg & 7u;
    const uint32_t grp  = il >> 1;
    const uint32_t hc   = il & 1u;
    float s = 0.0f;
    if (row < p.N) {
        const uint64_t idx = ((uint64_t)(uint32_t)ids[slot] * p.N + row) * 2u + ib;
        const uint32_t xb  = (ib << 6) + (grp << 4) + (hc << 2);
        device const float4 * xp = hid + (uint64_t)slot * 128u + xb;
        const float4 xl0 = xp[0], xl1 = xp[1], xl2 = xp[2], xl3 = xp[3];
        const float4 xh0 = xp[8], xh1 = xp[9], xh2 = xp[10], xh3 = xp[11];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w)+(xl1.x+xl1.y+xl1.z+xl1.w)+(xl2.x+xl2.y+xl2.z+xl2.w)+(xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w)+(xh1.x+xh1.y+xh1.z+xh1.w)+(xh2.x+xh2.y+xh2.z+xh2.w)+(xh3.x+xh3.y+xh3.z+xh3.w);
        const uint4 q0 = qs[(idx << 3) + il];
        const Q4KMeta mt = meta[idx];
        const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
        const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
        const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
        s = (dl*(dot(xl0,float4(b0&0xFu))+dot(xl1,float4(b1&0xFu))+dot(xl2,float4(b2&0xFu))+dot(xl3,float4(b3&0xFu))) - ml*sl)
          + (dh*(dot(xh0,float4(b0>>4))  +dot(xh1,float4(b1>>4))  +dot(xh2,float4(b2>>4))  +dot(xh3,float4(b3>>4)))   - mh*sh);
    }
    s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 4); s += simd_shuffle_xor(s, 8);
    if ((tiisg & 15u) == 0u && row < p.N) y[(uint64_t)slot * p.N + row] = s * tw[slot];
}

// Q4_K Shared Expert Down * sh_g + Sum of 8 Routed Experts for MTP blk.40 (M=1)
kernel void moe_red_shexp_q4k_m1(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4   * d_qs  [[buffer(1)]],
        device const Q4KMeta * d_m   [[buffer(2)]],
        device const float4  * x     [[buffer(3)]],
        device const float   * sh_g  [[buffer(4)]],
        device const float   * moe_dw[[buffer(5)]],
        device       float   * out   [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t row0 = (tgpig.x * 4u + sgitg) * 2u;
    const uint32_t row  = row0 + (tiisg >> 4);
    const uint32_t ib   = (tiisg >> 3) & 1u;
    const uint32_t il   = tiisg & 7u;
    const uint32_t grp  = il >> 1;
    const uint32_t hc   = il & 1u;
    float s = 0.0f;
    if (row < p.N) {
        const uint64_t idx = (uint64_t)row * 2u + ib;
        const uint32_t xb  = (ib << 6) + (grp << 4) + (hc << 2);
        device const float4 * xp = x + xb;
        const float4 xl0 = xp[0], xl1 = xp[1], xl2 = xp[2], xl3 = xp[3];
        const float4 xh0 = xp[8], xh1 = xp[9], xh2 = xp[10], xh3 = xp[11];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w)+(xl1.x+xl1.y+xl1.z+xl1.w)+(xl2.x+xl2.y+xl2.z+xl2.w)+(xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w)+(xh1.x+xh1.y+xh1.z+xh1.w)+(xh2.x+xh2.y+xh2.z+xh2.w)+(xh3.x+xh3.y+xh3.z+xh3.w);
        const uint4 q0 = d_qs[(idx << 3) + il];
        const Q4KMeta mt = d_m[idx];
        const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
        const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
        const uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
        s = (dl*(dot(xl0,float4(b0&0xFu))+dot(xl1,float4(b1&0xFu))+dot(xl2,float4(b2&0xFu))+dot(xl3,float4(b3&0xFu))) - ml*sl)
          + (dh*(dot(xh0,float4(b0>>4))  +dot(xh1,float4(b1>>4))  +dot(xh2,float4(b2>>4))  +dot(xh3,float4(b3>>4)))   - mh*sh);
    }
    s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 4); s += simd_shuffle_xor(s, 8);
    if ((tiisg & 15u) == 0u && row < p.N) {
        float res = s * sh_g[0];
        for (uint32_t k = 0; k < 8u; ++k) res += moe_dw[(uint64_t)k * p.N + row];
        out[row] = res;
    }
}

// Shortlist SoA Q5_K lm_head for ultra-fast MTP drafting (0.25 ms vs 3.8 ms full vocab!)
// Evaluates ONLY `p.N = K_short` rows listed in `vocab_ids[0..K_short-1]`!
// Grid: (ceil(K_short / 4), 1, 1), TG: (32, 4, 1)
kernel void soa_q5_k_gemv_shortlist(
        constant GemvParams & p      [[buffer(0)]], // K=2048, N=K_short
        device const uint4  * qs     [[buffer(1)]],
        device const uint4  * qh     [[buffer(2)]],
        device const Q4KMeta * meta  [[buffer(3)]],
        device const int32_t * vids  [[buffer(4)]], // [K_short]
        device const float4 * x      [[buffer(5)]], // [512] float4
        device       float  * y      [[buffer(6)]], // [K_short]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t sidx = tgpig.x * 4u + sgitg;
    if (sidx >= p.N) return;
    const uint32_t row = (uint32_t)vids[sidx];
    const uint32_t nb  = p.K >> 8;
    const uint32_t ix  = tiisg >> 3;
    const uint32_t il  = tiisg & 7u;
    const uint32_t grp = il >> 1;
    const uint32_t hc  = il & 1u;
    const uchar m_lo   = (uchar)(1u << (2u * grp));
    const uchar m_hi   = (uchar)(2u << (2u * grp));
    const uint64_t bbase = (uint64_t)row * nb;

    float sum = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        const uint64_t idx = bbase + ib;
        const uint4 q0 = qs[(idx << 3) + il], h0 = qh[(idx << 1) + hc];
        const Q4KMeta mt = meta[idx];
        const float dl = (float)mt.d * (float)mt.sc[2u*grp], ml = (float)mt.dmin * (float)mt.mn[2u*grp];
        const float dh = (float)mt.d * (float)mt.sc[2u*grp+1u], mh = (float)mt.dmin * (float)mt.mn[2u*grp+1u];
        const uint32_t xb = (ib << 6) + (grp << 4) + (hc << 2);
        uchar4 b, c;
        b = as_type<uchar4>(q0.x); c = as_type<uchar4>(h0.x);
        sum += dot(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, x[xb+0u])
             + dot(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, x[xb+8u]);
        b = as_type<uchar4>(q0.y); c = as_type<uchar4>(h0.y);
        sum += dot(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, x[xb+1u])
             + dot(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, x[xb+9u]);
        b = as_type<uchar4>(q0.z); c = as_type<uchar4>(h0.z);
        sum += dot(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, x[xb+2u])
             + dot(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, x[xb+10u]);
        b = as_type<uchar4>(q0.w); c = as_type<uchar4>(h0.w);
        sum += dot(float4((b & 0x0Fu) + select(uchar4(0), uchar4(16), (c & m_lo) != 0)) * dl - ml, x[xb+3u])
             + dot(float4((b >> 4)    + select(uchar4(0), uchar4(16), (c & m_hi) != 0)) * dh - mh, x[xb+11u]);
    }
    sum = simd_sum(sum);
    if (tiisg == 0) y[sidx] = sum;
}

// Ping-Pong Gated DeltaNet: reads `st_in`, updates `p.M` tokens, writes `st_out` (never clobbers st_in!)
// Enables 0.00 ms full-accept swap AND ~0.6 ms lightweight state replay on partial rejection!
kernel void gated_delta_net_pingpong_f32(
        constant SsmParams & p    [[buffer(0)]],
        device const float * qkv  [[buffer(1)]],
        device const float * gate [[buffer(2)]],
        device const float * beta [[buffer(3)]],
        device const float * st_i [[buffer(4)]], // [32, 128, 128] read-only!
        device       float * st_o [[buffer(5)]], // [32, 128, 128] output!
        device       float * out  [[buffer(6)]], // [M, 32, 128] (if pad0 == 0, write attn out; if pad0 == 1, replay-only!)
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]]) {
    const uint32_t tx   = tpitg.x;
    const uint32_t ty   = tpitg.y;
    const uint32_t head = tgpig.y;
    const uint32_t vrow = tgpig.x * 4u + ty;
    const uint32_t qkh  = head & 15u;

    const float scale = 1.0f / sqrt(128.0f);
    const uint64_t soff = ((uint64_t)head * 128u + vrow) * 128u;
    float4 ls = ((device const float4 *)(st_i + soff))[tx];

    for (uint32_t t = 0; t < p.M; ++t) {
        device const float * base = qkv + (uint64_t)t * 8192u;
        device const float4 * kp = (device const float4 *)(base + 2048u + qkh * 128u);
        const float vt = base[4096u + head * 128u + vrow];
        const float gt = exp(gate[(uint64_t)t * 32u + head]);
        const float bt = beta[(uint64_t)t * 32u + head];

        const float4 kv = kp[tx];
        ls *= gt;
        const float s_k = simd_sum(dot(ls, kv));
        const float d   = (vt - s_k) * bt;
        ls = fma(kv, float4(d), ls);

        if (p.pad0 == 0u) {
            device const float4 * qp = (device const float4 *)(base + qkh * 128u);
            const float y = simd_sum(dot(ls, qp[tx]));
            if (tx == 0) out[((uint64_t)t * 32u + head) * 128u + vrow] = y * scale;
        }
    }
    ((device float4 *)(st_o + soff))[tx] = ls;
}

// Conv1D with snapshot output: reads cstate_in [3, 8192], writes per-step cstate_snaps [M, 3, 8192]
kernel void ssm_conv_silu_snap_f32(
        constant SsmParams & p      [[buffer(0)]],
        device const float * qkvz   [[buffer(1)]],
        device const float * cin    [[buffer(2)]], // [3, 8192]
        device       float * csnaps [[buffer(3)]], // [M, 3, 8192]
        device const float * cw     [[buffer(4)]], // [8192, 4]
        device       float * out    [[buffer(5)]], // [M, 8192]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t ch = tgpig.x * 256u + tiitg;
    if (ch >= p.conv_ch) return;

    float s0 = cin[0u * p.conv_ch + ch];
    float s1 = cin[1u * p.conv_ch + ch];
    float s2 = cin[2u * p.conv_ch + ch];
    const float w0 = cw[ch * 4u + 0u];
    const float w1 = cw[ch * 4u + 1u];
    const float w2 = cw[ch * 4u + 2u];
    const float w3 = cw[ch * 4u + 3u];

    for (uint32_t t = 0; t < p.M; ++t) {
        const float cur = qkvz[(uint64_t)t * 12288u + ch];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        out[(uint64_t)t * p.conv_ch + ch] = y / (1.0f + exp(-y));
        s0 = s1; s1 = s2; s2 = cur;
        device float * sn = csnaps + (uint64_t)t * 3u * p.conv_ch;
        sn[0u * p.conv_ch + ch] = s0;
        sn[1u * p.conv_ch + ch] = s1;
        sn[2u * p.conv_ch + ch] = s2;
    }
}

// PLE dilated conv1d with snapshot output: reads phist_in [9, 8192], writes phist_snaps [M, 9, 8192]
kernel void ple_conv_add_snap_f32(
        constant SsmParams & p       [[buffer(0)]],
        device const float * x_prev  [[buffer(1)]],
        device const float * gated   [[buffer(2)]],
        device const float * convin  [[buffer(3)]],
        device const float * phin    [[buffer(4)]], // [9, 8192]
        device       float * phsnaps [[buffer(5)]], // [M, 9, 8192]
        device const half  * cw      [[buffer(6)]],
        device       float * x_out   [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const uint32_t ch = tgpig.x * 256u + tiitg;
    if (ch >= 8192u) return;

    float h[9];
    for (uint32_t s = 0; s < 9u; ++s) h[s] = phin[s * 8192u + ch];
    const float w0 = (float)cw[ch * 4u + 0u];
    const float w1 = (float)cw[ch * 4u + 1u];
    const float w2 = (float)cw[ch * 4u + 2u];
    const float w3 = (float)cw[ch * 4u + 3u];

    for (uint32_t t = 0; t < p.M; ++t) {
        const uint64_t idx = (uint64_t)t * 8192u + ch;
        const float cur = convin[idx];
        const float y = h[0] * w0 + h[3] * w1 + h[6] * w2 + cur * w3;
        x_out[idx] = x_prev[idx] + gated[idx] + (y / (1.0f + exp(-y)));
        for (int s = 0; s < 8; ++s) h[s] = h[s + 1];
        h[8] = cur;
        device float * sn = phsnaps + (uint64_t)t * 9u * 8192u;
        for (uint32_t s = 0; s < 9u; ++s) sn[s * 8192u + ch] = h[s];
    }
}
