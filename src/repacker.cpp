#include "repacker.hpp"
#include <cstring>

namespace q4 {

namespace {

inline void unpack_k4_scale_min(const uint8_t sc[12], uint8_t out_sc[8], uint8_t out_mn[8]) {
    for (int j = 0; j < 4; ++j) {
        out_sc[j] = sc[j] & 63;
        out_mn[j] = sc[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        out_sc[j] = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        out_mn[j] = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
    }
}

} // namespace

SoAQ8_0 repack_q8_0(const TensorDesc &td) {
    SoAQ8_0 out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1] * td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 32) * out.ne1;
    out.qs.resize(out.n_blocks * 32);
    out.d.resize(out.n_blocks);

    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 34;
        std::memcpy(&out.d[b], blk, 2);
        std::memcpy(out.qs.data() + b * 32, blk + 2, 32);
    }
    return out;
}

SoAQ4_K repack_q4_k(const TensorDesc &td) {
    SoAQ4_K out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1] * td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 256) * out.ne1;
    out.qs.resize(out.n_blocks * 128);
    out.meta.resize(out.n_blocks);

    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 144;
        Q4KMeta &m = out.meta[b];
        std::memcpy(&m.d, blk + 0, 2);
        std::memcpy(&m.dmin, blk + 2, 2);
        unpack_k4_scale_min(blk + 4, m.sc, m.mn);
        std::memcpy(out.qs.data() + b * 128, blk + 16, 128);
    }
    return out;
}

SoAQ5_K repack_q5_k(const TensorDesc &td) {
    SoAQ5_K out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1] * td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 256) * out.ne1;
    out.qs.resize(out.n_blocks * 128);
    out.qh.resize(out.n_blocks * 32);
    out.meta.resize(out.n_blocks);

    // block_q5_K (176B): d(2) + dmin(2) + scales[12] + qh[32] + qs[128]
    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 176;
        Q4KMeta &m = out.meta[b];
        std::memcpy(&m.d, blk + 0, 2);
        std::memcpy(&m.dmin, blk + 2, 2);
        unpack_k4_scale_min(blk + 4, m.sc, m.mn);
        std::memcpy(out.qh.data() + b * 32,  blk + 16, 32);
        std::memcpy(out.qs.data() + b * 128, blk + 48, 128);
    }
    return out;
}

SoAQ6_K repack_q6_k(const TensorDesc &td) {
    SoAQ6_K out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1] * td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 256) * out.ne1;
    out.ql.resize(out.n_blocks * 128);
    out.qh.resize(out.n_blocks * 64);
    out.scales.resize(out.n_blocks * 16);
    out.d.resize(out.n_blocks);

    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 210;
        std::memcpy(out.ql.data() + b * 128, blk + 0, 128);
        std::memcpy(out.qh.data() + b * 64,  blk + 128, 64);
        std::memcpy(out.scales.data() + b * 16, blk + 192, 16);
        std::memcpy(&out.d[b], blk + 208, 2);
    }
    return out;
}

SoAIQ3_XXS repack_iq3_xxs(const TensorDesc &td) {
    SoAIQ3_XXS out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1]);
    out.ne2 = static_cast<uint32_t>(td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 256) * out.ne1 * out.ne2;
    out.qs.resize(out.n_blocks * 64);
    out.gas.resize(out.n_blocks * 8);
    out.d.resize(out.n_blocks);

    // block_iq3_xxs: half d (2B) + uint8_t qs[64] + uint8_t scales_and_signs[32] = 98B
    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 98;
        std::memcpy(&out.d[b], blk + 0, 2);
        std::memcpy(out.qs.data() + b * 64, blk + 2, 64);
        std::memcpy(out.gas.data() + b * 8, blk + 66, 32);
    }
    return out;
}

SoAIQ3_S repack_iq3_s(const TensorDesc &td) {
    SoAIQ3_S out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1]);
    out.ne2 = static_cast<uint32_t>(td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 256) * out.ne1 * out.ne2;
    out.qs.resize(out.n_blocks * 64);
    out.signs.resize(out.n_blocks * 32);
    out.qh.resize(out.n_blocks * 8);
    out.scales.resize(out.n_blocks * 4);
    out.d.resize(out.n_blocks);

    // block_iq3_s (110B): d(2) + qs[64] + qh[8] + signs[32] + scales[4]
    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 110;
        std::memcpy(&out.d[b], blk + 0, 2);
        std::memcpy(out.qs.data() + b * 64,     blk + 2,  64);
        std::memcpy(out.qh.data() + b * 8,      blk + 66, 8);
        std::memcpy(out.signs.data() + b * 32,  blk + 74, 32);
        std::memcpy(out.scales.data() + b * 4,  blk + 106, 4);
    }
    return out;
}

void dequant_iq4_nl_row(const TensorDesc &td, uint32_t row_id, float *dst) {
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const uint32_t K = static_cast<uint32_t>(td.ne[0]);
    const uint32_t nb = K / 32;
    const uint8_t *rowp = td.data + static_cast<uint64_t>(row_id) * nb * 18;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = rowp + b * 18;
        _Float16 dh;
        std::memcpy(&dh, blk, 2);
        const float d = static_cast<float>(dh);
        const uint8_t *qs = blk + 2;
        float *out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = d * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
        }
    }
}

SoAIQ2_S repack_iq2_s(const TensorDesc &td) {
    SoAIQ2_S out;
    out.ne0 = static_cast<uint32_t>(td.ne[0]);
    out.ne1 = static_cast<uint32_t>(td.ne[1]);
    out.ne2 = static_cast<uint32_t>(td.ne[2]);
    out.n_blocks = (static_cast<uint64_t>(out.ne0) / 256) * out.ne1 * out.ne2;
    out.qs.resize(out.n_blocks * 32);
    out.signs.resize(out.n_blocks * 32);
    out.qh.resize(out.n_blocks * 8);
    out.scales.resize(out.n_blocks * 8);
    out.d.resize(out.n_blocks);

    // block_iq2_s: half d (2B) + qs[32] + signs[32] + qh[8] + scales[8] = 82B
    const uint8_t *src = td.data;
    for (uint64_t b = 0; b < out.n_blocks; ++b) {
        const uint8_t *blk = src + b * 82;
        std::memcpy(&out.d[b], blk + 0, 2);
        std::memcpy(out.qs.data() + b * 32,     blk + 2, 32);
        std::memcpy(out.signs.data() + b * 32,  blk + 34, 32);
        std::memcpy(out.qh.data() + b * 8,      blk + 66, 8);
        std::memcpy(out.scales.data() + b * 8,  blk + 74, 8);
    }
    return out;
}

void cpu_ref_q8_0_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows) {
    const uint32_t K = static_cast<uint32_t>(td.ne[0]);
    const uint32_t nb = K / 32;
    for (uint32_t r = 0; r < max_rows; ++r) {
        double sum = 0.0;
        const uint8_t *rowp = td.data + static_cast<uint64_t>(r) * nb * 34;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *blk = rowp + b * 34;
            _Float16 dh; std::memcpy(&dh, blk, 2);
            const double d = static_cast<double>(static_cast<float>(dh));
            const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
            const float *xp = x + b * 32;
            double bs = 0.0;
            for (int j = 0; j < 32; ++j) bs += static_cast<double>(qs[j]) * xp[j];
            sum += d * bs;
        }
        y[r] = static_cast<float>(sum);
    }
}

void cpu_ref_q4_k_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows) {
    const uint32_t K = static_cast<uint32_t>(td.ne[0]);
    const uint32_t nb = K / 256;
    for (uint32_t r = 0; r < max_rows; ++r) {
        double sum = 0.0;
        const uint8_t *rowp = td.data + static_cast<uint64_t>(r) * nb * 144;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *blk = rowp + b * 144;
            _Float16 dh, dmh;
            std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const double d = static_cast<float>(dh), dm = static_cast<float>(dmh);
            uint8_t sc[8], mn[8];
            unpack_k4_scale_min(blk + 4, sc, mn);
            const uint8_t *qs = blk + 16;
            const float *xp = x + b * 256;
            for (int j = 0; j < 4; ++j) {
                const double d1 = d * sc[2 * j + 0], m1 = dm * mn[2 * j + 0];
                const double d2 = d * sc[2 * j + 1], m2 = dm * mn[2 * j + 1];
                const uint8_t *q = qs + j * 32;
                const float *x1 = xp + j * 64;
                const float *x2 = xp + j * 64 + 32;
                for (int l = 0; l < 32; ++l) {
                    sum += (d1 * (q[l] & 0x0F) - m1) * x1[l];
                    sum += (d2 * (q[l] >> 4)   - m2) * x2[l];
                }
            }
        }
        y[r] = static_cast<float>(sum);
    }
}

void cpu_ref_q6_k_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows) {
    const uint32_t K = static_cast<uint32_t>(td.ne[0]);
    const uint32_t nb = K / 256;
    for (uint32_t r = 0; r < max_rows; ++r) {
        double sum = 0.0;
        const uint8_t *rowp = td.data + static_cast<uint64_t>(r) * nb * 210;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *blk = rowp + b * 210;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t  *sc = reinterpret_cast<const int8_t *>(blk + 192);
            _Float16 dh; std::memcpy(&dh, blk + 208, 2);
            const double d = static_cast<float>(dh);
            const float *xp = x + b * 256;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *qlp = ql + n / 2;
                const uint8_t *qhp = qh + n / 4;
                const int8_t  *scp = sc + n / 16;
                const float   *xpp = xp + n;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = static_cast<int>((qlp[l +  0] & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                    int q2 = static_cast<int>((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                    int q3 = static_cast<int>((qlp[l +  0] >> 4)  | (((qhp[l] >> 4) & 3) << 4)) - 32;
                    int q4 = static_cast<int>((qlp[l + 32] >> 4)  | (((qhp[l] >> 6) & 3) << 4)) - 32;
                    sum += d * scp[is + 0] * q1 * xpp[l +  0];
                    sum += d * scp[is + 2] * q2 * xpp[l + 32];
                    sum += d * scp[is + 4] * q3 * xpp[l + 64];
                    sum += d * scp[is + 6] * q4 * xpp[l + 96];
                }
            }
        }
        y[r] = static_cast<float>(sum);
    }
}

void cpu_ref_q5_k_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows) {
    const uint32_t K = static_cast<uint32_t>(td.ne[0]);
    const uint32_t nb = K / 256;
    for (uint32_t r = 0; r < max_rows; ++r) {
        double sum = 0.0;
        const uint8_t *rowp = td.data + static_cast<uint64_t>(r) * nb * 176;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *blk = rowp + b * 176;
            _Float16 dh, dmh;
            std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const double d = static_cast<float>(dh), dm = static_cast<float>(dmh);
            uint8_t sc[8], mn[8];
            unpack_k4_scale_min(blk + 4, sc, mn);
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            const float *xp = x + b * 256;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; ++j) {
                const double d1 = d * sc[2 * j + 0], m1 = dm * mn[2 * j + 0];
                const double d2 = d * sc[2 * j + 1], m2 = dm * mn[2 * j + 1];
                const uint8_t *q = qs + j * 32;
                const float *x1 = xp + j * 64;
                const float *x2 = xp + j * 64 + 32;
                for (int l = 0; l < 32; ++l) {
                    int ql1 = (q[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                    int ql2 = (q[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                    sum += (d1 * ql1 - m1) * x1[l];
                    sum += (d2 * ql2 - m2) * x2[l];
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        y[r] = static_cast<float>(sum);
    }
}

void cpu_ref_iq3_xxs_expert_mv(const TensorDesc &td, uint32_t expert_id, const float *x, float *y) {
    (void)td; (void)expert_id; (void)x; (void)y;
}
void cpu_ref_iq3_s_expert_mv(const TensorDesc &td, uint32_t expert_id, const float *x, float *y) {
    (void)td; (void)expert_id; (void)x; (void)y;
}
void cpu_ref_iq2_s_expert_mv(const TensorDesc &td, uint32_t expert_id, const float *x, float *y) {
    (void)td; (void)expert_id; (void)x; (void)y;
}

} // namespace q4
