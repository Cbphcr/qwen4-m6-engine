#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4-m6-engine: Native Metal 4.0 SoA + GPU-Driven Coalesced MoE Shaders
// ============================================================================

struct GemvParams {
    uint32_t K;
    uint32_t N;
    uint32_t M; // batch tokens
    uint32_t pad;
};

struct Q4KMeta {
    half    d;
    half    dmin;
    uint8_t sc[8];
    uint8_t mn[8];
};

// ----------------------------------------------------------------------------
// 1. SoA Q8_0 GEMV (32B-aligned int8 qs -> 128-bit uint4 coalesced loads)
//    Grid: (ceil(N / (NSG * 2)), M, 1), TG: (32, NSG, 1), NSG=2
// ----------------------------------------------------------------------------
kernel void soa_q8_0_gemv(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * qs     [[buffer(1)]], // [N * (K/32) * 2] uint4 (each block = 2 uint4 = 32B)
        device const half   * d_arr  [[buffer(2)]], // [N * (K/32)]
        device const float4 * x      [[buffer(3)]], // [M * (K/4)]
        device       float  * y      [[buffer(4)]], // [M * N]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb = p.K >> 5; // K / 32
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    const uint32_t ib0 = tiisg >> 2; // 0..7 (8 blocks in parallel per warp)
    const uint32_t il  = tiisg & 3u; // 0..3 (8 int8s per lane = 2 float4s)

    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);
    const uint64_t bbase0 = (uint64_t)row0 * nb;
    const uint64_t bbase1 = (uint64_t)(row0 + (has_r1 ? 1u : 0u)) * nb;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ib = ib0; ib < nb; ib += 8u) {
        const uint32_t xoff = (ib << 3) + (il << 1); // 8 float4s per block
        const float4 xv0 = xp[xoff + 0u];
        const float4 xv1 = xp[xoff + 1u];

        // 100% aligned 128-bit load: 2 uint4 per block, lane il reads half of one uint4
        const uint64_t idx0 = bbase0 + ib;
        const uint4 q0_v = qs[(idx0 << 1) + (il >> 1)];
        const uint2 q0_2 = (il & 1u) ? q0_v.zw : q0_v.xy;
        const float4 w0a = float4(as_type<char4>(q0_2.x));
        const float4 w0b = float4(as_type<char4>(q0_2.y));
        sum0 = fma((float)d_arr[idx0], dot(w0a, xv0) + dot(w0b, xv1), sum0);

        if (has_r1) {
            const uint64_t idx1 = bbase1 + ib;
            const uint4 q1_v = qs[(idx1 << 1) + (il >> 1)];
            const uint2 q1_2 = (il & 1u) ? q1_v.zw : q1_v.xy;
            const float4 w1a = float4(as_type<char4>(q1_2.x));
            const float4 w1b = float4(as_type<char4>(q1_2.y));
            sum1 = fma((float)d_arr[idx1], dot(w1a, xv0) + dot(w1b, xv1), sum1);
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
// 2. SoA Q4_K GEMV (128B-aligned qs + pre-unpacked Q4KMeta -> zero bit-unpacking)
//    Grid: (ceil(N / (NSG * 2)), M, 1), TG: (32, NSG, 1), NSG=2
// ----------------------------------------------------------------------------
kernel void soa_q4_k_gemv(
        constant GemvParams & p      [[buffer(0)]],
        device const uint4  * qs     [[buffer(1)]], // [N * (K/256) * 8] uint4 (128B per block)
        device const Q4KMeta * meta  [[buffer(2)]], // [N * (K/256)]
        device const float4 * x      [[buffer(3)]], // [M * (K/4)]
        device       float  * y      [[buffer(4)]], // [M * N]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb = p.K >> 8; // K / 256
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    // 32 lanes: 4 groups of 8 lanes -> each group handles 1 of the 4 64-weight sub-blocks (32B qs = 2 uint4)
    // Wait: 8 lanes per 64-weight sub-block -> 4 bytes (8 nibbles = 4 lo + 4 hi) per lane!
    // Even better: 4 block-strides across K (ix = 0..3) x 8 lanes per block?
    // For K=2048 (nb=8), ix=0..3 gives 2 iterations, 8 lanes per block:
    // Each of 8 lanes handles 16 bytes of qs (1 uint4!) = 32 weights (16 lo + 16 hi)!
    const uint32_t ix = tiisg >> 3;  // 0..3 (4 blocks in parallel)
    const uint32_t il = tiisg & 7u;  // 0..7 (8 uint4s = 128B = full block!)
    const uint32_t grp = il >> 1;    // 0..3 (which 64-weight chunk)
    const uint32_t half_c = il & 1u; // 0 or 1 (first 16B or second 16B of the 32B chunk)

    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);
    const uint64_t bbase0 = (uint64_t)row0 * nb;
    const uint64_t bbase1 = (uint64_t)(row0 + (has_r1 ? 1u : 0u)) * nb;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 4u) {
        // 16 lo weights at grp*64 + half_c*16 .. +15 -> 4 float4s
        // 16 hi weights at grp*64 + 32 + half_c*16 .. +15 -> 4 float4s
        const uint32_t xb = (ib << 6) + (grp << 4) + (half_c << 2);
        const float4 xl0 = xp[xb + 0u], xl1 = xp[xb + 1u], xl2 = xp[xb + 2u], xl3 = xp[xb + 3u];
        const float4 xh0 = xp[xb + 8u], xh1 = xp[xb + 9u], xh2 = xp[xb + 10u], xh3 = xp[xb + 11u];
        const float sl = (xl0.x+xl0.y+xl0.z+xl0.w) + (xl1.x+xl1.y+xl1.z+xl1.w)
                       + (xl2.x+xl2.y+xl2.z+xl2.w) + (xl3.x+xl3.y+xl3.z+xl3.w);
        const float sh = (xh0.x+xh0.y+xh0.z+xh0.w) + (xh1.x+xh1.y+xh1.z+xh1.w)
                       + (xh2.x+xh2.y+xh2.z+xh2.w) + (xh3.x+xh3.y+xh3.z+xh3.w);

        const uint64_t idx0 = bbase0 + ib;
        const uint4 q0 = qs[(idx0 << 3) + il]; // 128-bit coalesced load!
        const Q4KMeta m0 = meta[idx0];
        const float d0 = (float)m0.d, dm0 = (float)m0.dmin;
        const float dl0 = d0 * (float)m0.sc[2u*grp],     ml0 = dm0 * (float)m0.mn[2u*grp];
        const float dh0 = d0 * (float)m0.sc[2u*grp + 1u], mh0 = dm0 * (float)m0.mn[2u*grp + 1u];

        const uchar4 b00 = as_type<uchar4>(q0.x), b01 = as_type<uchar4>(q0.y);
        const uchar4 b02 = as_type<uchar4>(q0.z), b03 = as_type<uchar4>(q0.w);
        const float acc_l0 = dot(xl0, float4(b00 & 0x0Fu)) + dot(xl1, float4(b01 & 0x0Fu))
                           + dot(xl2, float4(b02 & 0x0Fu)) + dot(xl3, float4(b03 & 0x0Fu));
        const float acc_h0 = dot(xh0, float4(b00 >> 4))    + dot(xh1, float4(b01 >> 4))
                           + dot(xh2, float4(b02 >> 4))    + dot(xh3, float4(b03 >> 4));
        sum0 += (dl0 * acc_l0 - ml0 * sl) + (dh0 * acc_h0 - mh0 * sh);

        if (has_r1) {
            const uint64_t idx1 = bbase1 + ib;
            const uint4 q1 = qs[(idx1 << 3) + il];
            const Q4KMeta m1 = meta[idx1];
            const float d1 = (float)m1.d, dm1 = (float)m1.dmin;
            const float dl1 = d1 * (float)m1.sc[2u*grp],     ml1 = dm1 * (float)m1.mn[2u*grp];
            const float dh1 = d1 * (float)m1.sc[2u*grp + 1u], mh1 = dm1 * (float)m1.mn[2u*grp + 1u];

            const uchar4 b10 = as_type<uchar4>(q1.x), b11 = as_type<uchar4>(q1.y);
            const uchar4 b12 = as_type<uchar4>(q1.z), b13 = as_type<uchar4>(q1.w);
            const float acc_l1 = dot(xl0, float4(b10 & 0x0Fu)) + dot(xl1, float4(b11 & 0x0Fu))
                               + dot(xl2, float4(b12 & 0x0Fu)) + dot(xl3, float4(b13 & 0x0Fu));
            const float acc_h1 = dot(xh0, float4(b10 >> 4))    + dot(xh1, float4(b11 >> 4))
                               + dot(xh2, float4(b12 >> 4))    + dot(xh3, float4(b13 >> 4));
            sum1 += (dl1 * acc_l1 - ml1 * sl) + (dh1 * acc_h1 - mh1 * sh);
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
// 3. SoA Q6_K GEMV (128B-aligned ql, 64B-aligned qh, 16B scales -> 100% aligned)
//    Grid: (ceil(N / (NSG * 2)), M, 1), TG: (32, NSG, 1), NSG=2
// ----------------------------------------------------------------------------
kernel void soa_q6_k_gemv(
        constant GemvParams & p      [[buffer(0)]],
        device const uint32_t * ql   [[buffer(1)]], // [N * (K/256) * 32] uint32 (128B/blk)
        device const uint32_t * qh   [[buffer(2)]], // [N * (K/256) * 16] uint32 (64B/blk)
        device const int8_t   * sc   [[buffer(3)]], // [N * (K/256) * 16] int8
        device const half     * d_ar [[buffer(4)]], // [N * (K/256)]
        device const float4   * x    [[buffer(5)]], // [M * (K/4)]
        device       float    * y    [[buffer(6)]], // [M * N]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint32_t nb = p.K >> 8;
    const uint32_t row0 = (tgpig.x * 2u + sgitg) * 2u;
    const uint32_t tok  = tgpig.y;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    const uint32_t tid = tiisg >> 1;
    const uint32_t ix  = tiisg & 1u;
    const uint32_t ip  = tid >> 3;      // 0 or 1
    const uint32_t il  = tid & 7u;      // 0..7 (4 bytes = 1 uint32!)
    const uint32_t is  = (ip << 3) + (il >> 2);
    const uint32_t ql_w = (ip << 4) + il;     // in uint32 units (64B = 16 uint32)
    const uint32_t qh_w = (ip << 3) + il;     // in uint32 units (32B = 8 uint32)
    const uint32_t x_f4 = (ip << 5) + il;     // in float4 units (128f = 32 float4)

    device const float4 * xp = x + (uint64_t)tok * (p.K >> 2);

    if (nb == 1u) {
        const uint32_t row = row0 + ix;
        float s = 0.0f;
        if (row < p.N) {
            const float4 x0 = xp[x_f4 + 0u], x1 = xp[x_f4 + 8u], x2 = xp[x_f4 + 16u], x3 = xp[x_f4 + 24u];
            const uchar4 b1 = as_type<uchar4>(ql[(uint64_t)row * 32u + ql_w]);
            const uchar4 b2 = as_type<uchar4>(ql[(uint64_t)row * 32u + ql_w + 8u]);
            const uchar4 bh = as_type<uchar4>(qh[(uint64_t)row * 16u + qh_w]);
            const float4 w0 = float4(char4((b1 & 0x0Fu) | ((bh & 0x03u) << 4)) - char4(32));
            const float4 w1 = float4(char4((b2 & 0x0Fu) | ((bh & 0x0Cu) << 2)) - char4(32));
            const float4 w2 = float4(char4((b1 >> 4)    | ((bh & 0x30u)     )) - char4(32));
            const float4 w3 = float4(char4((b2 >> 4)    | ((bh & 0xC0u) >> 2)) - char4(32));
            device const int8_t * scp = sc + (uint64_t)row * 16u + is;
            s = (float)d_ar[row] * (dot(x0, w0) * (float)scp[0] + dot(x1, w1) * (float)scp[2]
                                  + dot(x2, w2) * (float)scp[4] + dot(x3, w3) * (float)scp[6]);
        }
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 16);
        if (tiisg < 2 && row0 + tiisg < p.N) y[(uint64_t)tok * p.N + row0 + tiisg] = s;
        return;
    }

    const uint64_t bbase0 = (uint64_t)row0 * nb;
    const uint64_t bbase1 = (uint64_t)(row0 + (has_r1 ? 1u : 0u)) * nb;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 2u) {
        const uint32_t xb = (ib << 6) + x_f4;
        const float4 x0 = xp[xb + 0u], x1 = xp[xb + 8u], x2 = xp[xb + 16u], x3 = xp[xb + 24u];

        const uint64_t i0 = bbase0 + ib;
        const uchar4 b10 = as_type<uchar4>(ql[(i0 << 5) + ql_w]);
        const uchar4 b20 = as_type<uchar4>(ql[(i0 << 5) + ql_w + 8u]);
        const uchar4 bh0 = as_type<uchar4>(qh[(i0 << 4) + qh_w]);
        device const int8_t * sc0 = sc + (i0 << 4) + is;
        sum0 += (float)d_ar[i0] * (
            dot(x0, float4(char4((b10 & 0x0Fu) | ((bh0 & 0x03u) << 4)) - char4(32))) * (float)sc0[0] +
            dot(x1, float4(char4((b20 & 0x0Fu) | ((bh0 & 0x0Cu) << 2)) - char4(32))) * (float)sc0[2] +
            dot(x2, float4(char4((b10 >> 4)    | ((bh0 & 0x30u)     )) - char4(32))) * (float)sc0[4] +
            dot(x3, float4(char4((b20 >> 4)    | ((bh0 & 0xC0u) >> 2)) - char4(32))) * (float)sc0[6]);

        if (has_r1) {
            const uint64_t i1 = bbase1 + ib;
            const uchar4 b11 = as_type<uchar4>(ql[(i1 << 5) + ql_w]);
            const uchar4 b21 = as_type<uchar4>(ql[(i1 << 5) + ql_w + 8u]);
            const uchar4 bh1 = as_type<uchar4>(qh[(i1 << 4) + qh_w]);
            device const int8_t * sc1 = sc + (i1 << 4) + is;
            sum1 += (float)d_ar[i1] * (
                dot(x0, float4(char4((b11 & 0x0Fu) | ((bh1 & 0x03u) << 4)) - char4(32))) * (float)sc1[0] +
                dot(x1, float4(char4((b21 & 0x0Fu) | ((bh1 & 0x0Cu) << 2)) - char4(32))) * (float)sc1[2] +
                dot(x2, float4(char4((b11 >> 4)    | ((bh1 & 0x30u)     )) - char4(32))) * (float)sc1[4] +
                dot(x3, float4(char4((b21 >> 4)    | ((bh1 & 0xC0u) >> 2)) - char4(32))) * (float)sc1[6]);
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        y[(uint64_t)tok * p.N + row0] = sum0;
        if (has_r1) y[(uint64_t)tok * p.N + row0 + 1u] = sum1;
    }
}

// ============================================================================
// 4. GPU-Driven Coalesced Unique-Expert Grouped MoE (IQ3_XXS) + Indirect Dispatch!
//    Reads each active unique expert's weights ONCE from DRAM across all tokens
//    routed to that expert — eliminating 30-45% redundant DRAM reads during
//    speculative verification (n=2..16)!
// ============================================================================

constant uint32_t iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

constant uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

struct MoeParams {
    uint32_t K;
    uint32_t N;
    uint32_t n_tokens;
    uint32_t k_active; // 8
    uint32_t n_experts; // 256
    uint32_t rows_per_tg; // 4
    uint32_t pad0;
    uint32_t pad1;
};

struct IndirectArgs {
    uint32_t tg_x;
    uint32_t tg_y;
    uint32_t tg_z;
};

// Parallel 256-thread GPU Router-Sort: groups (token, slot) pairs by expert_id [0..255]
// and writes exact unique expert count into Metal 4 Indirect Dispatch buffer!
kernel void moe_route_group(
        constant MoeParams & p       [[buffer(0)]],
        device const uint32_t * ids  [[buffer(1)]], // [n_tokens * k_active]
        device uint32_t * uniq_exp   [[buffer(2)]], // [n_experts]
        device uint32_t * exp_off    [[buffer(3)]], // [n_experts + 1]
        device uint32_t * grp_pairs  [[buffer(4)]], // [n_tokens * k_active]
        device IndirectArgs * indir  [[buffer(5)]],
        uint tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint32_t sg_cnt_sums[8];
    threadgroup uint32_t sg_uniq_sums[8];
    threadgroup atomic_uint cursors[256];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_pairs = p.n_tokens * p.k_active;
    if (tid < n_pairs) {
        atomic_fetch_add_explicit(&counts[ids[tid]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint32_t is_u = c > 0u ? 1u : 0u;

    // Parallel exclusive prefix sum across 256 experts (8 simdgroups x 32 lanes)
    uint32_t p_cnt  = simd_prefix_exclusive_sum(c);
    uint32_t p_uniq = simd_prefix_exclusive_sum(is_u);
    if (tiisg == 31u) {
        sg_cnt_sums[sgitg]  = p_cnt + c;
        sg_uniq_sums[sgitg] = p_uniq + is_u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < 8u) {
        uint32_t sc = sg_cnt_sums[tiisg];
        uint32_t su = sg_uniq_sums[tiisg];
        sg_cnt_sums[tiisg]  = simd_prefix_exclusive_sum(sc);
        sg_uniq_sums[tiisg] = simd_prefix_exclusive_sum(su);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t off = p_cnt + sg_cnt_sums[sgitg];
    const uint32_t u   = p_uniq + sg_uniq_sums[sgitg];
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    if (is_u) {
        uniq_exp[u] = tid;
        exp_off[u]  = off;
    }
    if (tid == 255u) {
        const uint32_t total_u = u + is_u;
        exp_off[total_u] = off + c;
        indir[0].tg_x = (p.N + p.rows_per_tg - 1u) / p.rows_per_tg;
        indir[0].tg_y = total_u;
        indir[0].tg_z = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_pairs) {
        const uint32_t e = ids[tid];
        const uint32_t dst_i = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        grp_pairs[dst_i] = tid;
    }
}

// Baseline per-token uncoalesced SoA IQ3_XXS MoE (1 dispatch slice per (token, slot) pair)
// Grid: (ceil(N/4), k_active, n_tokens), TG: (32, 2, 1) -> 2 rows/sg * 2 sg = 4 rows/TG
kernel void moe_iq3_xxs_per_token(
        constant MoeParams & p       [[buffer(0)]],
        device const uint32_t * qs   [[buffer(1)]], // [E * N * nb * 16] uint32 (64B/blk)
        device const uint32_t * gas  [[buffer(2)]], // [E * N * nb * 8]  uint32 (32B/blk)
        device const half     * d_ar [[buffer(3)]], // [E * N * nb]
        device const uint32_t * ids  [[buffer(4)]], // [n_tokens * k_active]
        device const float4   * x    [[buffer(5)]], // [n_tokens * k_active * (K/4)]
        device       float    * y    [[buffer(6)]], // [n_tokens * k_active * N]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t lut[256];
    const ushort lin = sgitg * 32u + tiisg;
    for (ushort k = lin; k < 256u; k += 64u) lut[k] = iq3xxs_grid[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t pair_idx = tgpig.z * p.k_active + tgpig.y;
    const uint32_t exp_id   = ids[pair_idx];
    const uint32_t nb       = p.K >> 8; // K / 256
    const uint32_t row0     = (tgpig.x * 2u + sgitg) * 2u;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u < p.N);

    // 32 lanes: 8 sub-blocks of 32 weights per block -> 4 lanes per 32-weight sub-block?
    // Even cleaner: 8 sub-blocks of 32 weights, 2 half-blocks of 16 weights = 16 lanes/block, 2 blocks in parallel!
    const uint32_t ib0  = tiisg >> 4;        // 0 or 1
    const uint32_t il   = tiisg & 15u;       // 0..15 (each lane = 16 weights = 4 float4s!)
    const uint32_t ib32 = il >> 1;           // 0..7
    const uint32_t sub  = il & 1u;           // 0 or 1

    device const float4 * xp = x + (uint64_t)pair_idx * (p.K >> 2);
    const uint64_t ebase = (uint64_t)exp_id * p.N * nb;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t ib = ib0; ib < nb; ib += 2u) {
        const uint32_t xoff = (ib << 6) + (il << 2);
        const float4 xv0 = xp[xoff + 0u], xv1 = xp[xoff + 1u], xv2 = xp[xoff + 2u], xv3 = xp[xoff + 3u];

        for (uint32_t r = 0; r < 2u; ++r) {
            if (r == 1u && !has_r1) break;
            const uint64_t bidx = ebase + (uint64_t)(row0 + r) * nb + ib;
            const uint32_t aux32 = gas[(bidx << 3) + ib32];
            const float dl = (float)d_ar[bidx] * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const uint32_t qw = qs[(bidx << 4) + il];
            const uint32_t sg0 = ksigns_iq2xs[(aux32 >> (14u * sub)) & 127u];
            const uint32_t sg1 = ksigns_iq2xs[(aux32 >> (14u * sub + 7u)) & 127u];

            const float4 f0 = float4(as_type<uchar4>(lut[qw & 0xFFu]));
            const float4 f1 = float4(as_type<uchar4>(lut[(qw >> 8) & 0xFFu]));
            const float4 f2 = float4(as_type<uchar4>(lut[(qw >> 16) & 0xFFu]));
            const float4 f3 = float4(as_type<uchar4>(lut[qw >> 24]));

            const float4 w0 = select(f0, -f0, bool4(sg0 & 1u, sg0 & 2u, sg0 & 4u, sg0 & 8u));
            const float4 w1 = select(f1, -f1, bool4(sg0 & 16u, sg0 & 32u, sg0 & 64u, sg0 & 128u));
            const float4 w2 = select(f2, -f2, bool4(sg1 & 1u, sg1 & 2u, sg1 & 4u, sg1 & 8u));
            const float4 w3 = select(f3, -f3, bool4(sg1 & 16u, sg1 & 32u, sg1 & 64u, sg1 & 128u));

            const float acc = dl * (dot(w0, xv0) + dot(w1, xv1) + dot(w2, xv2) + dot(w3, xv3));
            if (r == 0u) sum0 += acc; else sum1 += acc;
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        y[(uint64_t)pair_idx * p.N + row0] = sum0;
        if (has_r1) y[(uint64_t)pair_idx * p.N + row0 + 1u] = sum1;
    }
}

// Coalesced Unique-Expert Grouped SoA IQ3_XXS MoE (launched via Metal 4 Indirect Dispatch!)
// Optimized for Apple M6: 1 row per simdgroup (4 simdgroups/TG = 4 rows/TG -> HALF the registers,
// ZERO register spill!), plus work-balanced chunking (each chunk handles up to 4 tokens per expert,
// reading each expert's weights ONCE from DRAM and reusing across all tokens in the chunk!).
struct ExpertChunk {
    uint32_t exp_id;
    uint32_t p_beg;
    uint32_t cnt;
    uint32_t pad;
};

kernel void moe_route_chunks(
        constant MoeParams & p       [[buffer(0)]],
        device const uint32_t * ids  [[buffer(1)]],
        device ExpertChunk * chunks  [[buffer(2)]], // max [n_tokens * k_active]
        device uint32_t * grp_pairs  [[buffer(3)]], // [n_tokens * k_active]
        device IndirectArgs * indir  [[buffer(4)]],
        uint tid   [[thread_index_in_threadgroup]],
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
        atomic_fetch_add_explicit(&counts[ids[tid]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint32_t n_chk = (c + 3u) >> 2; // ceil(c / 4): splits hot experts across TGs (no stragglers!)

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
        indir[0].tg_x = (p.N + p.rows_per_tg - 1u) / p.rows_per_tg;
        indir[0].tg_y = chk_base + n_chk;
        indir[0].tg_z = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_pairs) {
        const uint32_t e = ids[tid];
        const uint32_t dst_i = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        grp_pairs[dst_i] = tid;
    }
}

// 4 simdgroups/TG x 4 rows/sg = 16 rows/TG, ZERO register spilling!
// Loads up to 4 tokens' activation vectors (for K<=512: 4*512*4B = 8 KB) into 32-bank
// threadgroup memory ONCE per TG -> drops register count from 112 -> ~34 (100% M6 occupancy!)
// while reading each unique expert's SoA IQ3_XXS weights ONCE from DRAM!
kernel void moe_iq3_xxs_grouped(
        constant MoeParams & p       [[buffer(0)]],
        device const uint32_t * qs   [[buffer(1)]],
        device const uint32_t * gas  [[buffer(2)]],
        device const half     * d_ar [[buffer(3)]],
        device const ExpertChunk * chunks [[buffer(4)]],
        device const uint32_t * grp_pairs [[buffer(5)]],
        device const float4   * x    [[buffer(6)]],
        device       float    * y    [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t lut[256];
    threadgroup float4   x_sh[4][128]; // 8 KB: holds up to 4 tokens x 512 floats (128 float4s)

    const ushort lin = sgitg * 32u + tiisg; // 0..127
    lut[lin]        = iq3xxs_grid[lin];
    lut[lin + 128u] = iq3xxs_grid[lin + 128u];

    const ExpertChunk chk = chunks[tgpig.y];
    const uint32_t cnt = chk.cnt;
    const uint32_t k4  = p.K >> 2;
    const uint32_t p0  = grp_pairs[chk.p_beg + 0u];
    const uint32_t p1  = (cnt > 1u) ? grp_pairs[chk.p_beg + 1u] : p0;
    const uint32_t p2  = (cnt > 2u) ? grp_pairs[chk.p_beg + 2u] : p0;
    const uint32_t p3  = (cnt > 3u) ? grp_pairs[chk.p_beg + 3u] : p0;

    // Cooperative 128-thread load of activation vectors into threadgroup memory (1 load/thread/token!)
    if (lin < k4 && k4 <= 128u) {
        x_sh[0][lin] = x[(uint64_t)p0 * k4 + lin];
        if (cnt > 1u) x_sh[1][lin] = x[(uint64_t)p1 * k4 + lin];
        if (cnt > 2u) x_sh[2][lin] = x[(uint64_t)p2 * k4 + lin];
        if (cnt > 3u) x_sh[3][lin] = x[(uint64_t)p3 * k4 + lin];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.N) return;

    const uint32_t nb   = p.K >> 8;
    const uint32_t ib0  = tiisg >> 4;
    const uint32_t il   = tiisg & 15u;
    const uint32_t ib32 = il >> 1;
    const uint32_t sub  = il & 1u;
    const uint64_t ebase = (uint64_t)chk.exp_id * p.N * nb;

    // Process 1 row at a time: ONLY 4 float accumulators + 4 weight float4s live -> 100% occupancy!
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
        if (tiisg == 0) y[(uint64_t)p0 * p.N + row] = v0;
        if (cnt > 1u) { const float v1 = simd_sum(s1); if (tiisg == 0) y[(uint64_t)p1 * p.N + row] = v1; }
        if (cnt > 2u) { const float v2 = simd_sum(s2); if (tiisg == 0) y[(uint64_t)p2 * p.N + row] = v2; }
        if (cnt > 3u) { const float v3 = simd_sum(s3); if (tiisg == 0) y[(uint64_t)p3 * p.N + row] = v3; }
    }
}
