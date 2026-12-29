#pragma once
#include "gguf.hpp"
#include <cstdint>
#include <vector>

namespace q4 {

// 100% lossless Apple M6 Structure-of-Arrays (SoA) repacked tensor containers.
// Eliminates unaligned 2-byte GGUF block strides (34B Q8_0, 98B IQ3_XXS, 82B IQ2_S,
// 210B Q6_K, 144B Q4_K) so every GPU load is 128-bit / cache-line coalesced with ~0% RAM overhead.

struct SoAQ8_0 {
    uint32_t ne0 = 0, ne1 = 0; // K, N
    uint64_t n_blocks = 0;
    std::vector<int8_t>   qs;  // [n_blocks * 32], 32B aligned per block
    std::vector<_Float16> d;   // [n_blocks]
};

struct Q4KMeta {
    _Float16 d;
    _Float16 dmin;
    uint8_t  sc[8]; // pre-unpacked 6-bit scales (0 bit-twiddling in GPU loop)
    uint8_t  mn[8]; // pre-unpacked 6-bit mins
};

struct SoAQ4_K {
    uint32_t ne0 = 0, ne1 = 0;
    uint64_t n_blocks = 0;
    std::vector<uint8_t> qs;   // [n_blocks * 128], 128B M6 cache-line aligned per block
    std::vector<Q4KMeta> meta; // [n_blocks] (20B each)
};

struct SoAQ5_K {
    uint32_t ne0 = 0, ne1 = 0;
    uint64_t n_blocks = 0;
    std::vector<uint8_t> qs;   // [n_blocks * 128], 128B M6 cache-line aligned
    std::vector<uint8_t> qh;   // [n_blocks * 32],   32B aligned
    std::vector<Q4KMeta> meta; // [n_blocks] (20B each, pre-unpacked 6-bit sc/mn)
};

struct SoAQ6_K {
    uint32_t ne0 = 0, ne1 = 0;
    uint64_t n_blocks = 0;
    std::vector<uint8_t>  ql;     // [n_blocks * 128], 128B aligned
    std::vector<uint8_t>  qh;     // [n_blocks * 64],   64B aligned
    std::vector<int8_t>   scales; // [n_blocks * 16],   16B aligned
    std::vector<_Float16> d;      // [n_blocks]
};

struct SoAIQ3_XXS {
    uint32_t ne0 = 0, ne1 = 0, ne2 = 1; // K, N, n_expert
    uint64_t n_blocks = 0;
    std::vector<uint8_t>  qs;  // [n_blocks * 64], 64B aligned
    std::vector<uint32_t> gas; // [n_blocks * 8],  32B aligned (8 uint32 aux words per block)
    std::vector<_Float16> d;   // [n_blocks]
};

struct SoAIQ3_S {
    uint32_t ne0 = 0, ne1 = 0, ne2 = 1; // K, N, n_expert
    uint64_t n_blocks = 0;
    std::vector<uint8_t>  qs;     // [n_blocks * 64], 64B aligned
    std::vector<uint8_t>  signs;  // [n_blocks * 32], 32B aligned
    std::vector<uint8_t>  qh;     // [n_blocks * 8],   8B aligned
    std::vector<uint8_t>  scales; // [n_blocks * 4],   4B aligned
    std::vector<_Float16> d;      // [n_blocks]
};

struct SoAIQ2_S {
    uint32_t ne0 = 0, ne1 = 0, ne2 = 1;
    uint64_t n_blocks = 0;
    std::vector<uint8_t>  qs;     // [n_blocks * 32], 32B aligned (low 8 bits of grid index)
    std::vector<uint8_t>  signs;  // [n_blocks * 32], 32B aligned
    std::vector<uint8_t>  qh;     // [n_blocks * 8],   8B aligned
    std::vector<uint8_t>  scales; // [n_blocks * 8],   8B aligned
    std::vector<_Float16> d;      // [n_blocks]
};

SoAQ8_0    repack_q8_0(const TensorDesc &td);
SoAQ4_K    repack_q4_k(const TensorDesc &td);
SoAQ5_K    repack_q5_k(const TensorDesc &td);
SoAQ6_K    repack_q6_k(const TensorDesc &td);
SoAIQ3_XXS repack_iq3_xxs(const TensorDesc &td);
SoAIQ3_S   repack_iq3_s(const TensorDesc &td);
SoAIQ2_S   repack_iq2_s(const TensorDesc &td);

// Fast CPU dequantization of a single IQ4_NL row (for token_embd.weight lookup -> 0 MB GPU RAM!)
void dequant_iq4_nl_row(const TensorDesc &td, uint32_t row_id, float *dst);

// Exact CPU FP32 reference dot products for verifying GPU SoA kernels bit-for-bit
void cpu_ref_q8_0_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows);
void cpu_ref_q4_k_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows);
void cpu_ref_q5_k_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows);
void cpu_ref_q6_k_mv(const TensorDesc &td, const float *x, float *y, uint32_t max_rows);
void cpu_ref_iq3_xxs_expert_mv(const TensorDesc &td, uint32_t expert_id, const float *x, float *y);
void cpu_ref_iq3_s_expert_mv(const TensorDesc &td, uint32_t expert_id, const float *x, float *y);
void cpu_ref_iq2_s_expert_mv(const TensorDesc &td, uint32_t expert_id, const float *x, float *y);

} // namespace q4
