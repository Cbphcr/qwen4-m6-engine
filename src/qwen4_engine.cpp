#include "qwen4_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <unistd.h>

namespace q4 {

namespace {

struct GemvParams   { uint32_t K, N, M, pad; };
struct HcNormParams { uint32_t D, H, M; float eps; };
struct HcScaleParams{ uint32_t rank, stride_in, has_inject; float scale; };
struct SsmParams    { uint32_t M, conv_ch, n_heads, d_head; float eps; uint32_t p0, p1, p2; };
struct AttnParams   {
    uint32_t M, pos0, n_kv_max, head_dim, n_head, n_head_kv, rope_dim;
    float rope_base, eps, scale;
    uint32_t p0, p1;
};
struct QsaParams    {
    uint32_t M, pos0, n_kv_max, n_blk_max, n_blk_score, top_k_blks, n_head, n_head_kv;
    float rope_base, eps, attn_scale, idx_scale;
};
struct RouterParams { uint32_t K, n_expert, n_used, M; };
struct MoeParams    { uint32_t K, N, n_tokens, k_active, n_experts, rows_per_tg, p0, p1; };
struct ArgmaxParams { uint32_t n_vocab, M, n_blocks, pad; };

static std::vector<float> load_f32_file(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<float> out(sz / sizeof(float));
    ifs.read(reinterpret_cast<char *>(out.data()), sz);
    return out;
}

static void compare_vec(const char *tag, const float *got, const std::vector<float> &ref) {
    if (ref.empty()) {
        std::printf("  [SKIP] %-22s (golden file missing)\n", tag);
        return;
    }
    double max_abs = 0.0, l2_diff = 0.0, l2_ref = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > max_abs) { max_abs = d; worst_i = i; }
        l2_diff += d * d;
        l2_ref += static_cast<double>(ref[i]) * ref[i];
    }
    double rel_l2 = std::sqrt(l2_diff) / (std::sqrt(l2_ref) + 1e-12);
    const char *status = (rel_l2 < 1e-2) ? "PASS" : "DIFF";
    std::printf("  [%s] %-22s rel_L2=%.3e max_abs=%.4e (@%zu: got=%+.5f ref=%+.5f) | g[0..2]=(%+.4f,%+.4f,%+.4f) r=(%+.4f,%+.4f,%+.4f)\n",
                status, tag, rel_l2, max_abs, worst_i, got[worst_i], ref[worst_i],
                got[0], got[1], got[2], ref[0], ref[1], ref[2]);
}

} // namespace

void Qwen4Engine::advise_dontneed(const TensorDesc *td) {
    if (!td || !td->data || td->nbytes < 65536) return;
    static const size_t page = static_cast<size_t>(getpagesize());
    uintptr_t start = reinterpret_cast<uintptr_t>(td->data);
    uintptr_t end   = start + td->nbytes;
    uintptr_t p_beg = (start + page - 1) & ~(page - 1);
    uintptr_t p_end = end & ~(page - 1);
    if (p_end > p_beg) {
        madvise(reinterpret_cast<void *>(p_beg), p_end - p_beg, MADV_DONTNEED);
    }
}

GpuQ8_0 Qwen4Engine::upload_q8_0(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_q8_0(*td);
    advise_dontneed(td);
    GpuQ8_0 g;
    g.K = soa.ne0; g.N = soa.ne1;
    g.qs = m4_.alloc_static_with_data(soa.qs.data(), soa.qs.size());
    g.d  = m4_.alloc_static_with_data(soa.d.data(), soa.d.size() * sizeof(_Float16));
    return g;
}

GpuQ4_K Qwen4Engine::upload_q4_k(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_q4_k(*td);
    advise_dontneed(td);
    GpuQ4_K g;
    g.K = soa.ne0; g.N = soa.ne1;
    g.qs   = m4_.alloc_static_with_data(soa.qs.data(), soa.qs.size());
    g.meta = m4_.alloc_static_with_data(soa.meta.data(), soa.meta.size() * sizeof(Q4KMeta));
    return g;
}

GpuQ5_K Qwen4Engine::upload_q5_k(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_q5_k(*td);
    advise_dontneed(td);
    GpuQ5_K g;
    g.K = soa.ne0; g.N = soa.ne1;
    g.qs   = m4_.alloc_static_with_data(soa.qs.data(), soa.qs.size());
    g.qh   = m4_.alloc_static_with_data(soa.qh.data(), soa.qh.size());
    g.meta = m4_.alloc_static_with_data(soa.meta.data(), soa.meta.size() * sizeof(Q4KMeta));
    return g;
}

GpuQ6_K Qwen4Engine::upload_q6_k(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_q6_k(*td);
    advise_dontneed(td);
    GpuQ6_K g;
    g.K = soa.ne0; g.N = soa.ne1;
    g.ql     = m4_.alloc_static_with_data(soa.ql.data(), soa.ql.size());
    g.qh     = m4_.alloc_static_with_data(soa.qh.data(), soa.qh.size());
    g.scales = m4_.alloc_static_with_data(soa.scales.data(), soa.scales.size());
    g.d      = m4_.alloc_static_with_data(soa.d.data(), soa.d.size() * sizeof(_Float16));
    return g;
}

GpuIQ3XXS Qwen4Engine::upload_iq3_xxs(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_iq3_xxs(*td);
    advise_dontneed(td);
    GpuIQ3XXS g;
    g.K = soa.ne0; g.N = soa.ne1; g.E = soa.ne2;
    g.qs  = m4_.alloc_static_with_data(soa.qs.data(), soa.qs.size());
    g.gas = m4_.alloc_static_with_data(soa.gas.data(), soa.gas.size() * sizeof(uint32_t));
    g.d   = m4_.alloc_static_with_data(soa.d.data(), soa.d.size() * sizeof(_Float16));
    return g;
}

GpuIQ3S Qwen4Engine::upload_iq3_s(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_iq3_s(*td);
    advise_dontneed(td);
    GpuIQ3S g;
    g.K = soa.ne0; g.N = soa.ne1; g.E = soa.ne2;
    g.qs     = m4_.alloc_static_with_data(soa.qs.data(), soa.qs.size());
    g.signs  = m4_.alloc_static_with_data(soa.signs.data(), soa.signs.size());
    g.qh     = m4_.alloc_static_with_data(soa.qh.data(), soa.qh.size());
    g.scales = m4_.alloc_static_with_data(soa.scales.data(), soa.scales.size());
    g.d      = m4_.alloc_static_with_data(soa.d.data(), soa.d.size() * sizeof(_Float16));
    return g;
}

GpuIQ2S Qwen4Engine::upload_iq2_s(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    auto soa = repack_iq2_s(*td);
    advise_dontneed(td);
    GpuIQ2S g;
    g.K = soa.ne0; g.N = soa.ne1; g.E = soa.ne2;
    g.qs     = m4_.alloc_static_with_data(soa.qs.data(), soa.qs.size());
    g.signs  = m4_.alloc_static_with_data(soa.signs.data(), soa.signs.size());
    g.qh     = m4_.alloc_static_with_data(soa.qh.data(), soa.qh.size());
    g.scales = m4_.alloc_static_with_data(soa.scales.data(), soa.scales.size());
    g.d      = m4_.alloc_static_with_data(soa.d.data(), soa.d.size() * sizeof(_Float16));
    return g;
}

GpuRaw Qwen4Engine::upload_raw(const std::string &name) {
    const auto *td = gguf_.find_tensor(name);
    if (!td) { std::fprintf(stderr, "[engine] missing %s\n", name.c_str()); return {}; }
    GpuRaw g;
    g.K = static_cast<uint32_t>(td->ne[0]);
    g.N = static_cast<uint32_t>(td->ne[1]);
    g.buf = m4_.alloc_static_with_data(td->data, td->nbytes);
    advise_dontneed(td);
    return g;
}

bool Qwen4Engine::init(const std::string &shard1_path,
                       const std::string &shard2_ple_path,
                       const std::string &shader_dir,
                       uint32_t max_ctx,
                       uint32_t max_batch) {
    auto t0 = std::chrono::steady_clock::now();
    max_ctx_ = max_ctx;
    max_batch_ = max_batch;

    if (!gguf_.load(shard1_path, shard2_ple_path)) return false;
    if (!tokenizer_.init(gguf_)) return false;
    if (!ple_.init(gguf_)) return false;

    std::vector<std::string> shaders = {
        shader_dir + "/soa_kernels.metal",
        shader_dir + "/quant_tables.metal",
        shader_dir + "/qwen4_ops.metal",
        shader_dir + "/qwen4_fast.metal",
        shader_dir + "/qwen4_prefill.metal",
        shader_dir + "/qwen4_qsa.metal",
    };
    if (!m4_.init(shaders)) return false;

    // Compile all Metal 4 PSOs
    p_q8_0_          = m4_.get_pipeline("soa_q8_0_gemv");
    p_q4_k_          = m4_.get_pipeline("soa_q4_k_gemv");
    p_q5_k_          = m4_.get_pipeline("soa_q5_k_gemv");
    p_q6_k_          = m4_.get_pipeline("soa_q6_k_gemv");
    p_bf16_          = m4_.get_pipeline("soa_bf16_gemv");
    const char *msuf[3] = {"_m1", "_m4", "_m8"};
    for (int i = 0; i < 3; ++i) {
        p_q8_0_t_[i]          = m4_.get_pipeline(std::string("soa_q8_0_gemv") + msuf[i]);
        p_q4_k_t_[i]          = m4_.get_pipeline(std::string("soa_q4_k_gemv") + msuf[i]);
        p_q5_k_t_[i]          = m4_.get_pipeline(std::string("soa_q5_k_gemv") + msuf[i]);
        p_q6_k_t_[i]          = m4_.get_pipeline(std::string("soa_q6_k_gemv") + msuf[i]);
        p_shexp_gu_t_[i]      = m4_.get_pipeline(std::string("shexp_q5_k_gu") + msuf[i]);
        p_moe_red_shexp_t_[i] = m4_.get_pipeline(std::string("moe_red_shexp") + msuf[i]);
    }
    p_pf_q8_0_       = m4_.get_pipeline("prefill_gemm_q8_0");
    p_pf_q4_k_       = m4_.get_pipeline("prefill_gemm_q4_k");
    p_pf_q5_k_       = m4_.get_pipeline("prefill_gemm_q5_k");
    p_pf_q6_k_       = m4_.get_pipeline("prefill_gemm_q6_k");
    p_pf_bf16_       = m4_.get_pipeline("prefill_gemm_bf16");
    p_pf_shexp_sw_   = m4_.get_pipeline("shexp_swiglu_and_gate_f32");
    p_pf_moe_red_    = m4_.get_pipeline("moe_reduce_add_prefill_f32");
    p_moe_chunks_c8_ = m4_.get_pipeline("moe_route_chunks_c16");
    p_moe_gu_xxs_c8_ = m4_.get_pipeline("moe_mma_iq3_xxs_gu_c16");
    p_moe_gu_iq2s_c8_= m4_.get_pipeline("moe_mma_iq2_s_gu_c16");
    p_moe_dn_xxs_c8_ = m4_.get_pipeline("moe_mma_iq3_xxs_down_c16");
    p_moe_dn_iq3s_c8_= m4_.get_pipeline("moe_mma_iq3_s_down_c16");
    p_hc_init_       = m4_.get_pipeline("hc_init_repeat_f32");
    p_hc_rmsnorm_    = m4_.get_pipeline("hc_rmsnorm_f32");
    p_hc_scale_silu_ = m4_.get_pipeline("hc_scale_silu_inject_f32");
    p_hc_pre_mix_    = m4_.get_pipeline("hc_pre_mix_f32");
    p_hc_post_add_   = m4_.get_pipeline("hc_post_add_f32");
    p_ssm_conv_      = m4_.get_pipeline("ssm_conv_silu_f32");
    p_ssm_conv_snap_ = m4_.get_pipeline("ssm_conv_silu_snap_f32");
    p_ssm_qk_norm_   = m4_.get_pipeline("ssm_qk_l2norm_f32");
    p_ssm_bg_        = m4_.get_pipeline("ssm_beta_gate_f32");
    p_gdn_           = m4_.get_pipeline("gated_delta_net_f32");
    p_gdn_pp_        = m4_.get_pipeline("gated_delta_net_pingpong_f32");
    p_ssm_out_gate_  = m4_.get_pipeline("ssm_norm_sigmoid_gate_f32");
    p_ple_gate_norm_ = m4_.get_pipeline("ple_gate_norm_f32");
    p_ple_conv_add_  = m4_.get_pipeline("ple_conv_add_f32");
    p_ple_conv_snap_ = m4_.get_pipeline("ple_conv_add_snap_f32");
    p_attn_qkv_rope_ = m4_.get_pipeline("attn_qkv_norm_rope_cache_f32");
    p_flash_attn_    = m4_.get_pipeline("flash_attn_decode_gated_f32");
    p_qsa_store_k_   = m4_.get_pipeline("qsa_store_k_raw_f32");
    p_qsa_pool_k_    = m4_.get_pipeline("qsa_pool_k_blocks_f32");
    p_qsa_q_rope_    = m4_.get_pipeline("qsa_q_norm_rope_f32");
    p_qsa_score_     = m4_.get_pipeline("qsa_lightning_score_f32");
    p_qsa_topk_      = m4_.get_pipeline("qsa_topk_blocks_f32");
    p_flash_attn_qsa_= m4_.get_pipeline("flash_attn_decode_gated_qsa_f32");
    p_moe_router_    = m4_.get_pipeline("moe_router_topk_f32");
    p_moe_chunks_    = m4_.get_pipeline("moe_route_chunks_dual_v3");
    p_moe_gu_xxs_    = m4_.get_pipeline("moe_iq3_xxs_gu_grouped_v2");
    p_moe_gu_iq2s_   = m4_.get_pipeline("moe_iq2_s_gu_grouped_v2");
    p_moe_dn_xxs_    = m4_.get_pipeline("moe_iq3_xxs_down_weighted_grouped");
    p_moe_dn_iq3s_   = m4_.get_pipeline("moe_iq3_s_down_weighted_grouped");
    p_moe_gu_xxs_n1_ = m4_.get_pipeline("moe_iq3_xxs_gate_up_swiglu_n1");
    p_moe_gu_iq2s_n1_= m4_.get_pipeline("moe_iq2_s_gate_up_swiglu_n1");
    p_moe_dn_xxs_n1_ = m4_.get_pipeline("moe_iq3_xxs_down_weighted_n1");
    p_moe_dn_iq3s_n1_= m4_.get_pipeline("moe_iq3_s_down_weighted_n1");
    p_shexp_gu_      = m4_.get_pipeline("shexp_q5_k_gate_up_swiglu");
    p_moe_red_shexp_ = m4_.get_pipeline("moe_reduce_and_shexp_down_q5k");
    p_argmax1_       = m4_.get_pipeline("argmax_stage1_f32");
    p_argmax2_       = m4_.get_pipeline("argmax_stage2_f32");
    p_mtp_eh_concat_ = m4_.get_pipeline("mtp_eh_concat_f32");
    p_shexp_q4k_m1_  = m4_.get_pipeline("shexp_q4_k_gu_m1");
    p_moe_gu_q4k_n1_ = m4_.get_pipeline("moe_q4_k_gate_up_swiglu_n1");
    p_moe_dn_q4k_n1_ = m4_.get_pipeline("moe_q4_k_down_weighted_n1");
    p_moe_red_q4k_m1_= m4_.get_pipeline("moe_red_shexp_q4k_m1");
    p_q5_k_shortlist_= m4_.get_pipeline("soa_q5_k_gemv_shortlist");

    if (!p_q5_k_t_[0].impl || !p_q5_k_t_[2].impl || !p_moe_gu_xxs_.impl || !p_moe_gu_iq2s_.impl ||
        !p_argmax1_.impl || !p_mtp_eh_concat_.impl || !p_q5_k_shortlist_.impl || !p_gdn_pp_.impl ||
        !p_pf_q8_0_.impl || !p_pf_q4_k_.impl || !p_pf_q5_k_.impl || !p_pf_q6_k_.impl || !p_pf_bf16_.impl) {
        std::fprintf(stderr, "[engine] One or more Metal 4 PSOs failed to compile\n");
        return false;
    }

    token_embd_td_ = gguf_.find_tensor("token_embd.weight");
    if (!token_embd_td_) return false;

    const auto &cfg = gguf_.config();
    layers_.resize(cfg.n_layer);
    states_.resize(cfg.n_layer);

    std::printf("[engine] Streaming lossless SoA repack of %u layers into Metal 4 arenas...\n", cfg.n_layer);
    std::fflush(stdout);

    for (uint32_t L = 0; L < cfg.n_layer; ++L) {
        const std::string pfx = "blk." + std::to_string(L) + ".";
        LayerWeights &lw = layers_[L];
        LayerState   &ls = states_[L];

        lw.is_full_attn = ((L + 1) % cfg.full_attn_interval == 0);
        lw.has_ple = (L == 1);

        // Attention/SSM HC
        lw.hc_attn_norm        = upload_raw(pfx + "hc_attn_norm.weight");
        lw.hc_attn_down_inject = upload_q8_0(pfx + "hc_attn_down_inject.weight");
        lw.hc_attn_up          = upload_q6_k(pfx + "hc_attn_up.weight");

        // Layer 1 PLE
        if (lw.has_ple) {
            lw.ple_value      = upload_raw(pfx + "ple_value.weight");
            lw.ple_key        = upload_raw(pfx + "ple_key.weight");
            lw.ple_norm_key   = upload_raw(pfx + "ple_norm_key.weight");
            lw.ple_norm_query = upload_raw(pfx + "ple_norm_query.weight");
            lw.ple_norm_conv  = upload_raw(pfx + "ple_norm_conv.weight");
            lw.ple_conv1d     = upload_raw(pfx + "ple_conv1d.weight");
            ls.ple_conv_state = m4_.alloc_buffer(9ULL * 8192 * sizeof(float));
            ls.ple_conv_snaps = m4_.alloc_buffer(8ULL * 9 * 8192 * sizeof(float));
        }

        if (lw.is_full_attn) {
            lw.attn_q      = upload_q8_0(pfx + "attn_q.weight");
            lw.attn_k      = upload_q8_0(pfx + "attn_k.weight");
            lw.attn_v      = upload_q8_0(pfx + "attn_v.weight");
            lw.attn_q_norm = upload_raw(pfx + "attn_q_norm.weight");
            lw.attn_k_norm = upload_raw(pfx + "attn_k_norm.weight");
            lw.attn_output = upload_q8_0(pfx + "attn_output.weight");
            lw.idx_k_proj  = upload_raw(pfx + "indexer.k_proj.weight");
            lw.idx_q_proj  = upload_raw(pfx + "indexer.q_proj.weight");
            lw.idx_k_norm  = upload_raw(pfx + "indexer.k_norm.weight");
            lw.idx_q_norm  = upload_raw(pfx + "indexer.q_norm.weight");
            ls.k_cache     = m4_.alloc_buffer(static_cast<size_t>(max_ctx_) * 2 * 256 * sizeof(_Float16));
            ls.v_cache     = m4_.alloc_buffer(static_cast<size_t>(max_ctx_) * 2 * 256 * sizeof(_Float16));
            ls.idx_k_raw   = m4_.alloc_buffer(static_cast<size_t>(max_ctx_) * 128 * sizeof(_Float16));
            ls.idx_k_pool  = m4_.alloc_buffer(static_cast<size_t>((max_ctx_ + 3) / 4) * 128 * sizeof(_Float16));
        } else {
            lw.attn_qkv_gate  = upload_q4_k(pfx + "attn_qkv_gate.weight");
            lw.ssm_conv1d     = upload_raw(pfx + "ssm_conv1d.weight");
            lw.ssm_beta_alpha = upload_q8_0(pfx + "ssm_beta_alpha.weight");
            lw.ssm_dt_bias    = upload_raw(pfx + "ssm_dt.bias");
            lw.ssm_a          = upload_raw(pfx + "ssm_a");
            lw.ssm_norm       = upload_raw(pfx + "ssm_norm.weight");
            lw.ssm_out        = upload_q6_k(pfx + "ssm_out.weight");
            ls.ssm_conv_state = m4_.alloc_buffer(3ULL * 8192 * sizeof(float));
            ls.ssm_conv_snaps = m4_.alloc_buffer(8ULL * 3 * 8192 * sizeof(float));
            ls.ssm_rec_state[0] = m4_.alloc_buffer(32ULL * 128 * 128 * sizeof(float));
            ls.ssm_rec_state[1] = m4_.alloc_buffer(32ULL * 128 * 128 * sizeof(float));
            ls.ssm_replay_qkv   = m4_.alloc_buffer(8ULL * 8192 * sizeof(float));
            ls.ssm_replay_gate  = m4_.alloc_buffer(8ULL * 32 * sizeof(float));
            ls.ssm_replay_beta  = m4_.alloc_buffer(8ULL * 32 * sizeof(float));
        }

        // FFN HC
        lw.hc_ffn_norm        = upload_raw(pfx + "hc_ffn_norm.weight");
        lw.hc_ffn_down_inject = upload_q8_0(pfx + "hc_ffn_down_inject.weight");
        lw.hc_ffn_up          = upload_q6_k(pfx + "hc_ffn_up.weight");

        // MoE Router + Shared Expert + Routed Experts
        lw.ffn_gate_inp       = upload_raw(pfx + "ffn_gate_inp.weight");
        lw.ffn_gate_inp_shexp = upload_raw(pfx + "ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = upload_q5_k(pfx + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = upload_q5_k(pfx + "ffn_up_shexp.weight");
        lw.ffn_down_shexp     = upload_q5_k(pfx + "ffn_down_shexp.weight");

        const auto *td_g = gguf_.find_tensor(pfx + "ffn_gate_exps.weight");
        const auto *td_d = gguf_.find_tensor(pfx + "ffn_down_exps.weight");
        if (!td_g || !td_d) return false;
        lw.gate_up_type = td_g->type;
        lw.down_type    = td_d->type;

        if (lw.gate_up_type == GGMLType::IQ3_XXS) {
            lw.gate_xxs = upload_iq3_xxs(pfx + "ffn_gate_exps.weight");
            lw.up_xxs   = upload_iq3_xxs(pfx + "ffn_up_exps.weight");
        } else {
            lw.gate_iq2s = upload_iq2_s(pfx + "ffn_gate_exps.weight");
            lw.up_iq2s   = upload_iq2_s(pfx + "ffn_up_exps.weight");
        }
        if (lw.down_type == GGMLType::IQ3_XXS) {
            lw.down_xxs = upload_iq3_xxs(pfx + "ffn_down_exps.weight");
        } else {
            lw.down_iq3s = upload_iq3_s(pfx + "ffn_down_exps.weight");
        }
    }

    // Output HC + lm_head (Q5_K)
    out_hc_norm_ = upload_raw("output_hc_norm.weight");
    out_hc_down_ = upload_q8_0("output_hc_down.weight");
    out_hc_up_   = upload_q8_0("output_hc_up.weight");
    lm_head_     = upload_q5_k("output.weight");

    // Load native blk.40 MTP (NextN) layer (ALL Q4_K, ~0.39 GB!)
    if (gguf_.find_tensor("blk.40.nextn.eh_proj.weight")) {
        const std::string p = "blk.40.";
        mtp_.enorm               = upload_raw(p + "nextn.enorm.weight");
        mtp_.hnorm               = upload_raw(p + "nextn.hnorm.weight");
        mtp_.eh_proj             = upload_q4_k(p + "nextn.eh_proj.weight");
        mtp_.hc_attn_norm        = upload_raw(p + "hc_attn_norm.weight");
        mtp_.hc_attn_down_inject = upload_q4_k(p + "hc_attn_down_inject.weight");
        mtp_.hc_attn_up          = upload_q4_k(p + "hc_attn_up.weight");
        mtp_.attn_q              = upload_q4_k(p + "attn_q.weight");
        mtp_.attn_k              = upload_q4_k(p + "attn_k.weight");
        mtp_.attn_v              = upload_q4_k(p + "attn_v.weight");
        mtp_.attn_q_norm         = upload_raw(p + "attn_q_norm.weight");
        mtp_.attn_k_norm         = upload_raw(p + "attn_k_norm.weight");
        mtp_.attn_output         = upload_q4_k(p + "attn_output.weight");
        mtp_.hc_ffn_norm         = upload_raw(p + "hc_ffn_norm.weight");
        mtp_.hc_ffn_down_inject  = upload_q4_k(p + "hc_ffn_down_inject.weight");
        mtp_.hc_ffn_up           = upload_q4_k(p + "hc_ffn_up.weight");
        mtp_.ffn_gate_inp        = upload_raw(p + "ffn_gate_inp.weight");
        mtp_.ffn_gate_inp_shexp  = upload_raw(p + "ffn_gate_inp_shexp.weight");
        mtp_.ffn_gate_shexp      = upload_q4_k(p + "ffn_gate_shexp.weight");
        mtp_.ffn_up_shexp        = upload_q4_k(p + "ffn_up_shexp.weight");
        mtp_.ffn_down_shexp      = upload_q4_k(p + "ffn_down_shexp.weight");
        mtp_.ffn_gate_exps       = upload_q4_k(p + "ffn_gate_exps.weight");
        mtp_.ffn_up_exps         = upload_q4_k(p + "ffn_up_exps.weight");
        mtp_.ffn_down_exps       = upload_q4_k(p + "ffn_down_exps.weight");
        mtp_.hc_head_norm        = upload_raw(p + "nextn.hc_head_norm.weight");
        mtp_.hc_head_down        = upload_q4_k(p + "nextn.hc_head_down.weight");
        mtp_.hc_head_up          = upload_q4_k(p + "nextn.hc_head_up.weight");
        mtp_.k_cache             = m4_.alloc_buffer(32ULL * 2 * 256 * sizeof(_Float16));
        mtp_.v_cache             = m4_.alloc_buffer(32ULL * 2 * 256 * sizeof(_Float16));
        mtp_.loaded              = true;
    }

    // Allocate reusable scratch buffers
    const size_t M = max_batch_;
    buf_emb_        = m4_.alloc_buffer(M * 2048 * sizeof(float));
    buf_ple_emb_    = m4_.alloc_buffer(M * 2048 * sizeof(float));
    buf_hc_a_       = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_hc_b_       = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_hc_norm_    = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_hc_raw_     = m4_.alloc_buffer(M * 260 * sizeof(float));
    buf_hc_gate_in_ = m4_.alloc_buffer(M * 256 * sizeof(float));
    buf_hc_gate_    = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_hc_inject_  = m4_.alloc_buffer(M * 4 * sizeof(float));
    buf_hc_mixed_   = m4_.alloc_buffer(M * 2048 * sizeof(float));

    buf_ple_v_      = m4_.alloc_buffer(M * 2048 * sizeof(float));
    buf_ple_k_      = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_ple_gated_  = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_ple_convin_ = m4_.alloc_buffer(M * 8192 * sizeof(float));

    buf_qkvz_       = m4_.alloc_buffer(M * 12288 * sizeof(float));
    buf_qkv_silu_   = m4_.alloc_buffer(M * 8192 * sizeof(float));
    buf_ba_         = m4_.alloc_buffer(M * 64 * sizeof(float));
    buf_beta_       = m4_.alloc_buffer(M * 32 * sizeof(float));
    buf_gate_       = m4_.alloc_buffer(M * 32 * sizeof(float));
    buf_ssm_attn_   = m4_.alloc_buffer(M * 4096 * sizeof(float));
    buf_ssm_final_  = m4_.alloc_buffer(M * 4096 * sizeof(float));
    buf_k_raw_      = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_v_raw_      = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_q_ready_    = m4_.alloc_buffer(M * 4096 * sizeof(float));
    buf_branch_out_ = m4_.alloc_buffer(M * 2048 * sizeof(float));
    buf_idx_k_raw_  = m4_.alloc_buffer(M * 128 * sizeof(float));
    buf_idx_q_raw_  = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_idx_q_      = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_qsa_scores_ = m4_.alloc_buffer(M * static_cast<size_t>((max_ctx_ + 3) / 4) * sizeof(float));
    buf_qsa_blks_   = m4_.alloc_buffer(M * 512 * sizeof(int32_t));
    buf_qsa_nsel_   = m4_.alloc_buffer(M * sizeof(uint32_t));

    buf_topk_i_     = m4_.alloc_buffer(M * 8 * sizeof(int32_t));
    buf_topk_w_     = m4_.alloc_buffer(M * 8 * sizeof(float));
    buf_chunks_     = m4_.alloc_buffer(M * 8 * 16);
    buf_gpairs_     = m4_.alloc_buffer(M * 8 * sizeof(uint32_t));
    buf_indir_      = m4_.alloc_buffer(64);
    buf_moe_hid_    = m4_.alloc_buffer(M * 8 * 512 * sizeof(float));
    buf_moe_dw_     = m4_.alloc_buffer(M * 8 * 2048 * sizeof(float));
    buf_sh_hid_     = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_sh_tmp_g_   = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_sh_tmp_u_   = m4_.alloc_buffer(M * 512 * sizeof(float));
    buf_sh_tmp_d_   = m4_.alloc_buffer(M * 2048 * sizeof(float));
    buf_sh_g_       = m4_.alloc_buffer(M * sizeof(float));
    buf_logits_     = m4_.alloc_buffer(8ULL * cfg.n_vocab * sizeof(float));
    buf_am_pval_    = m4_.alloc_buffer(8ULL * 256 * sizeof(float));
    buf_am_pid_     = m4_.alloc_buffer(8ULL * 256 * sizeof(int32_t));
    buf_am_oval_    = m4_.alloc_buffer(8ULL * sizeof(float));
    buf_am_oid_     = m4_.alloc_buffer(8ULL * sizeof(int32_t));
    buf_mtp_eh_in_  = m4_.alloc_buffer(4ULL * 4096 * sizeof(float));
    buf_mtp_h_      = m4_.alloc_buffer(4ULL * 2048 * sizeof(float));
    buf_short_ids_  = m4_.alloc_buffer(16384 * sizeof(int32_t));
    buf_short_lg_   = m4_.alloc_buffer(16384 * sizeof(float));

    m4_.commit_residency();
    reset_state();
    build_shortlist({});

    auto t1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[engine] Ready on %s in %.2f s | Resident Metal 4 GPU memory: %.2f GB | MTP blk.40: %s\n",
                m4_.device_name().c_str(), load_s,
                static_cast<double>(m4_.total_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
                mtp_.loaded ? "LOADED" : "OFF");
    return true;
}

void Qwen4Engine::reset_state() {
    pos_ = 0;
    mtp_pos_ = 0;
    ssm_bank_ = 0;
    token_history_.clear();
    sam_.reset();
    for (auto &ls : states_) {
        if (ls.ssm_conv_state.cpu_ptr) std::memset(ls.ssm_conv_state.cpu_ptr, 0, ls.ssm_conv_state.length);
        if (ls.ssm_rec_state[0].cpu_ptr) std::memset(ls.ssm_rec_state[0].cpu_ptr, 0, ls.ssm_rec_state[0].length);
        if (ls.ssm_rec_state[1].cpu_ptr) std::memset(ls.ssm_rec_state[1].cpu_ptr, 0, ls.ssm_rec_state[1].length);
        if (ls.ple_conv_state.cpu_ptr) std::memset(ls.ple_conv_state.cpu_ptr, 0, ls.ple_conv_state.length);
    }
}

void Qwen4Engine::build_shortlist(const std::vector<int32_t> &ctx_tokens) {
    // Base shortlist: top 12288 highest-frequency BPE token IDs (0..12287 = ASCII, code syntax,
    // indentation, common English/Python/C++ subwords) + up to 4096 unique context tokens!
    // Total <= 16384 rows (29 MB vs 438.8 MB -> 0.25 ms draft lm_head, 100% lossless via target verify!)
    static constexpr uint32_t kBase = 12288;
    static constexpr uint32_t kMax  = 16384;
    int32_t *dst = static_cast<int32_t *>(buf_short_ids_.cpu_ptr);
    for (uint32_t i = 0; i < kBase; ++i) dst[i] = static_cast<int32_t>(i);
    uint32_t cnt = kBase;
    std::vector<int32_t> extras;
    extras.reserve(ctx_tokens.size());
    for (int32_t t : ctx_tokens) {
        if (t >= static_cast<int32_t>(kBase) && t < static_cast<int32_t>(gguf_.config().n_vocab)) {
            extras.push_back(t);
        }
    }
    std::sort(extras.begin(), extras.end());
    extras.erase(std::unique(extras.begin(), extras.end()), extras.end());
    for (int32_t t : extras) {
        if (cnt >= kMax) break;
        dst[cnt++] = t;
    }
    shortlist_size_ = cnt;
}

void Qwen4Engine::encode_hc_pre(const GpuRaw &norm_w, const GpuQ8_0 &down_w, const GpuQ6_K &up_w,
                                uint64_t x_in, uint32_t M) {
    const auto &cfg = gguf_.config();
    // 1. RMSNorm(x [M,4,2048]) * norm_w -> buf_hc_norm_
    HcNormParams np{2048, 4, M, cfg.rms_eps};
    m4_.set_pipeline(p_hc_rmsnorm_);
    m4_.set_arg_const(0, &np, sizeof(np));
    m4_.set_arg_addr(1, x_in);
    m4_.set_arg_addr(2, norm_w.buf.gpu_addr);
    m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
    m4_.dispatch_tg(4, M, 1, 256, 1, 1);
    m4_.barrier_dispatch();

    const int tm_idx = (M <= 1) ? 0 : (M <= 4 ? 1 : 2);
    // 2. hc_down_inject (Q8_0 8192 -> 260) -> buf_hc_raw_
    GemvParams dp{down_w.K, down_w.N, M, 0};
    if (M <= 8) {
        m4_.set_pipeline(p_q8_0_t_[tm_idx]);
        m4_.set_arg_const(0, &dp, sizeof(dp));
        m4_.set_arg_addr(1, down_w.qs.gpu_addr);
        m4_.set_arg_addr(2, down_w.d.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_raw_.gpu_addr);
        m4_.dispatch_tg((down_w.N + 3) / 4, 1, 1, 32, 4, 1);
    } else {
        m4_.set_pipeline(p_pf_q8_0_);
        m4_.set_arg_const(0, &dp, sizeof(dp));
        m4_.set_arg_addr(1, down_w.qs.gpu_addr);
        m4_.set_arg_addr(2, down_w.d.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_raw_.gpu_addr);
        m4_.dispatch_tg((down_w.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
    }
    m4_.barrier_dispatch();

    // 3. scale 0.25 + SiLU(0..255) -> buf_hc_gate_in_ AND 2*sigmoid(256..259) -> buf_hc_inject_
    HcScaleParams sp{256, 260, 1, 0.25f};
    m4_.set_pipeline(p_hc_scale_silu_);
    m4_.set_arg_const(0, &sp, sizeof(sp));
    m4_.set_arg_addr(1, buf_hc_raw_.gpu_addr);
    m4_.set_arg_addr(2, buf_hc_gate_in_.gpu_addr);
    m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
    m4_.dispatch_tg(1, M, 1, 256, 1, 1);
    m4_.barrier_dispatch();

    // 4. hc_up (Q6_K 256 -> 8192) -> buf_hc_gate_
    GemvParams up{up_w.K, up_w.N, M, 0};
    if (M <= 8) {
        m4_.set_pipeline(p_q6_k_t_[tm_idx]);
        m4_.set_arg_const(0, &up, sizeof(up));
        m4_.set_arg_addr(1, up_w.ql.gpu_addr);
        m4_.set_arg_addr(2, up_w.qh.gpu_addr);
        m4_.set_arg_addr(3, up_w.scales.gpu_addr);
        m4_.set_arg_addr(4, up_w.d.gpu_addr);
        m4_.set_arg_addr(5, buf_hc_gate_in_.gpu_addr);
        m4_.set_arg_addr(6, buf_hc_gate_.gpu_addr);
        m4_.dispatch_tg((up_w.N + 7) / 8, 1, 1, 32, 4, 1);
    } else {
        m4_.set_pipeline(p_pf_q6_k_);
        m4_.set_arg_const(0, &up, sizeof(up));
        m4_.set_arg_addr(1, up_w.ql.gpu_addr);
        m4_.set_arg_addr(2, up_w.qh.gpu_addr);
        m4_.set_arg_addr(3, up_w.scales.gpu_addr);
        m4_.set_arg_addr(4, up_w.d.gpu_addr);
        m4_.set_arg_addr(5, buf_hc_gate_in_.gpu_addr);
        m4_.set_arg_addr(6, buf_hc_gate_.gpu_addr);
        m4_.dispatch_tg((up_w.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
    }
    m4_.barrier_dispatch();

    // 5. DSV4_HC_PRE: 0.25 * sum_{h=0..3} norm * sigmoid(gate) -> buf_hc_mixed_
    m4_.set_pipeline(p_hc_pre_mix_);
    m4_.set_arg_const(0, &np, sizeof(np));
    m4_.set_arg_addr(1, buf_hc_norm_.gpu_addr);
    m4_.set_arg_addr(2, buf_hc_gate_.gpu_addr);
    m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
    m4_.dispatch_tg(8, M, 1, 256, 1, 1);
    m4_.barrier_dispatch();
}

void Qwen4Engine::encode_layer(uint32_t L, uint32_t M, uint32_t pos0, bool save_for_rollback) {
    const auto &cfg = gguf_.config();
    const LayerWeights &lw = layers_[L];
    const LayerState   &ls = states_[L];

    uint64_t x_cur = buf_hc_a_.gpu_addr; // invariant: layer enters & exits in buf_hc_a_!

    // --- Optional Layer 1 PLE (updates x_cur -> buf_hc_b_ -> swap into x_cur) ---
    if (lw.has_ple) {
        const bool use_pf_bf16 = (M > 8);
        GemvParams pvp{lw.ple_value.K, lw.ple_value.N, M, 0};
        m4_.set_pipeline(use_pf_bf16 ? p_pf_bf16_ : p_bf16_);
        m4_.set_arg_const(0, &pvp, sizeof(pvp));
        m4_.set_arg_addr(1, lw.ple_value.buf.gpu_addr);
        m4_.set_arg_addr(2, buf_ple_emb_.gpu_addr);
        m4_.set_arg_addr(3, buf_ple_v_.gpu_addr);
        if (use_pf_bf16) m4_.dispatch_tg((lw.ple_value.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        else             m4_.dispatch_tg((lw.ple_value.N + 3) / 4, M, 1, 32, 2, 1);

        GemvParams pkp{lw.ple_key.K, lw.ple_key.N, M, 0};
        m4_.set_arg_const(0, &pkp, sizeof(pkp));
        m4_.set_arg_addr(1, lw.ple_key.buf.gpu_addr);
        m4_.set_arg_addr(2, buf_ple_emb_.gpu_addr);
        m4_.set_arg_addr(3, buf_ple_k_.gpu_addr);
        if (use_pf_bf16) m4_.dispatch_tg((lw.ple_key.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        else             m4_.dispatch_tg((lw.ple_key.N + 3) / 4, M, 1, 32, 2, 1);
        m4_.barrier_dispatch();

        HcNormParams np{2048, 4, M, cfg.rms_eps};
        m4_.set_pipeline(p_ple_gate_norm_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, x_cur);
        m4_.set_arg_addr(2, buf_ple_v_.gpu_addr);
        m4_.set_arg_addr(3, buf_ple_k_.gpu_addr);
        m4_.set_arg_addr(4, lw.ple_norm_key.buf.gpu_addr);
        m4_.set_arg_addr(5, lw.ple_norm_query.buf.gpu_addr);
        m4_.set_arg_addr(6, lw.ple_norm_conv.buf.gpu_addr);
        m4_.set_arg_addr(7, buf_ple_gated_.gpu_addr);
        m4_.set_arg_addr(8, buf_ple_convin_.gpu_addr);
        m4_.dispatch_tg(4, M, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        SsmParams sp{M, 8192, 32, 128, cfg.rms_eps, 0, 0, 0};
        if (save_for_rollback) {
            m4_.set_pipeline(p_ple_conv_snap_);
            m4_.set_arg_const(0, &sp, sizeof(sp));
            m4_.set_arg_addr(1, x_cur);
            m4_.set_arg_addr(2, buf_ple_gated_.gpu_addr);
            m4_.set_arg_addr(3, buf_ple_convin_.gpu_addr);
            m4_.set_arg_addr(4, ls.ple_conv_state.gpu_addr);
            m4_.set_arg_addr(5, ls.ple_conv_snaps.gpu_addr);
            m4_.set_arg_addr(6, lw.ple_conv1d.buf.gpu_addr);
            m4_.set_arg_addr(7, buf_hc_b_.gpu_addr);
        } else {
            m4_.set_pipeline(p_ple_conv_add_);
            m4_.set_arg_const(0, &sp, sizeof(sp));
            m4_.set_arg_addr(1, x_cur);
            m4_.set_arg_addr(2, buf_ple_gated_.gpu_addr);
            m4_.set_arg_addr(3, buf_ple_convin_.gpu_addr);
            m4_.set_arg_addr(4, ls.ple_conv_state.gpu_addr);
            m4_.set_arg_addr(5, lw.ple_conv1d.buf.gpu_addr);
            m4_.set_arg_addr(6, buf_hc_b_.gpu_addr);
        }
        m4_.dispatch_tg(32, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        x_cur = buf_hc_b_.gpu_addr; // Layer 1 Attn/SSM takes x_ple_out!
    }

    // --- 1. Attention / SSM Pre-HC ---
    encode_hc_pre(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, x_cur, M);

    // --- 2. Attention OR Gated DeltaNet SSM Branch -> buf_branch_out_ ---
    const bool use_batched = (M <= 8);
    const int  tm_idx = (M <= 1) ? 0 : (M <= 4 ? 1 : 2);
    if (!lw.is_full_attn) {
        // qkvz = attn_qkv_gate (Q4_K 2048 -> 12288)
        GemvParams qp{lw.attn_qkv_gate.K, lw.attn_qkv_gate.N, M, 0};
        m4_.set_pipeline(use_batched ? p_q4_k_t_[tm_idx] : p_pf_q4_k_);
        m4_.set_arg_const(0, &qp, sizeof(qp));
        m4_.set_arg_addr(1, lw.attn_qkv_gate.qs.gpu_addr);
        m4_.set_arg_addr(2, lw.attn_qkv_gate.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(4, buf_qkvz_.gpu_addr);
        if (use_batched) m4_.dispatch_tg((lw.attn_qkv_gate.N + 3) / 4, 1, 1, 32, 4, 1);
        else             m4_.dispatch_tg((lw.attn_qkv_gate.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);

        // beta_alpha = ssm_beta_alpha (Q8_0 2048 -> 64)
        GemvParams bap{lw.ssm_beta_alpha.K, lw.ssm_beta_alpha.N, M, 0};
        m4_.set_pipeline(use_batched ? p_q8_0_t_[tm_idx] : p_pf_q8_0_);
        m4_.set_arg_const(0, &bap, sizeof(bap));
        m4_.set_arg_addr(1, lw.ssm_beta_alpha.qs.gpu_addr);
        m4_.set_arg_addr(2, lw.ssm_beta_alpha.d.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(4, buf_ba_.gpu_addr);
        if (use_batched) m4_.dispatch_tg((lw.ssm_beta_alpha.N + 3) / 4, 1, 1, 32, 4, 1);
        else             m4_.dispatch_tg((lw.ssm_beta_alpha.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        SsmParams sp{M, 8192, 32, 128, cfg.rms_eps, 0, 0, 0};
        const uint64_t qkv_addr  = save_for_rollback ? ls.ssm_replay_qkv.gpu_addr  : buf_qkv_silu_.gpu_addr;
        const uint64_t beta_addr = save_for_rollback ? ls.ssm_replay_beta.gpu_addr : buf_beta_.gpu_addr;
        const uint64_t gate_addr = save_for_rollback ? ls.ssm_replay_gate.gpu_addr : buf_gate_.gpu_addr;

        // conv1d + SiLU (snapshots per-step conv state when save_for_rollback!)
        if (save_for_rollback) {
            m4_.set_pipeline(p_ssm_conv_snap_);
            m4_.set_arg_const(0, &sp, sizeof(sp));
            m4_.set_arg_addr(1, buf_qkvz_.gpu_addr);
            m4_.set_arg_addr(2, ls.ssm_conv_state.gpu_addr);
            m4_.set_arg_addr(3, ls.ssm_conv_snaps.gpu_addr);
            m4_.set_arg_addr(4, lw.ssm_conv1d.buf.gpu_addr);
            m4_.set_arg_addr(5, qkv_addr);
        } else {
            m4_.set_pipeline(p_ssm_conv_);
            m4_.set_arg_const(0, &sp, sizeof(sp));
            m4_.set_arg_addr(1, buf_qkvz_.gpu_addr);
            m4_.set_arg_addr(2, ls.ssm_conv_state.gpu_addr);
            m4_.set_arg_addr(3, lw.ssm_conv1d.buf.gpu_addr);
            m4_.set_arg_addr(4, qkv_addr);
        }
        m4_.dispatch_tg(32, 1, 1, 256, 1, 1);

        // beta & gate prep
        m4_.set_pipeline(p_ssm_bg_);
        m4_.set_arg_const(0, &sp, sizeof(sp));
        m4_.set_arg_addr(1, buf_ba_.gpu_addr);
        m4_.set_arg_addr(2, lw.ssm_dt_bias.buf.gpu_addr);
        m4_.set_arg_addr(3, lw.ssm_a.buf.gpu_addr);
        m4_.set_arg_addr(4, beta_addr);
        m4_.set_arg_addr(5, gate_addr);
        m4_.dispatch_tg(1, M, 1, 32, 1, 1);
        m4_.barrier_dispatch();

        // Q/K L2 norm in-place
        m4_.set_pipeline(p_ssm_qk_norm_);
        m4_.set_arg_const(0, &sp, sizeof(sp));
        m4_.set_arg_addr(1, qkv_addr);
        m4_.dispatch_tg(32, M, 1, 128, 1, 1);
        m4_.barrier_dispatch();

        // Gated DeltaNet exact state recurrence (ping-pong when save_for_rollback!)
        if (save_for_rollback) {
            m4_.set_pipeline(p_gdn_pp_);
            m4_.set_arg_const(0, &sp, sizeof(sp));
            m4_.set_arg_addr(1, qkv_addr);
            m4_.set_arg_addr(2, gate_addr);
            m4_.set_arg_addr(3, beta_addr);
            m4_.set_arg_addr(4, ls.ssm_rec_state[ssm_bank_].gpu_addr);
            m4_.set_arg_addr(5, ls.ssm_rec_state[ssm_bank_ ^ 1].gpu_addr);
            m4_.set_arg_addr(6, buf_ssm_attn_.gpu_addr);
        } else {
            m4_.set_pipeline(p_gdn_);
            m4_.set_arg_const(0, &sp, sizeof(sp));
            m4_.set_arg_addr(1, qkv_addr);
            m4_.set_arg_addr(2, gate_addr);
            m4_.set_arg_addr(3, beta_addr);
            m4_.set_arg_addr(4, ls.ssm_rec_state[ssm_bank_].gpu_addr);
            m4_.set_arg_addr(5, buf_ssm_attn_.gpu_addr);
        }
        m4_.dispatch_tg(32, 32, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        // RMSNorm * ssm_norm * sigmoid(z) -> buf_ssm_final_
        m4_.set_pipeline(p_ssm_out_gate_);
        m4_.set_arg_const(0, &sp, sizeof(sp));
        m4_.set_arg_addr(1, buf_ssm_attn_.gpu_addr);
        m4_.set_arg_addr(2, lw.ssm_norm.buf.gpu_addr);
        m4_.set_arg_addr(3, buf_qkvz_.gpu_addr);
        m4_.set_arg_addr(4, buf_ssm_final_.gpu_addr);
        m4_.dispatch_tg(32, M, 1, 128, 1, 1);
        m4_.barrier_dispatch();

        // ssm_out (Q6_K 4096 -> 2048) -> buf_branch_out_
        GemvParams sop{lw.ssm_out.K, lw.ssm_out.N, M, 0};
        m4_.set_pipeline(use_batched ? p_q6_k_t_[tm_idx] : p_pf_q6_k_);
        m4_.set_arg_const(0, &sop, sizeof(sop));
        m4_.set_arg_addr(1, lw.ssm_out.ql.gpu_addr);
        m4_.set_arg_addr(2, lw.ssm_out.qh.gpu_addr);
        m4_.set_arg_addr(3, lw.ssm_out.scales.gpu_addr);
        m4_.set_arg_addr(4, lw.ssm_out.d.gpu_addr);
        m4_.set_arg_addr(5, buf_ssm_final_.gpu_addr);
        m4_.set_arg_addr(6, buf_branch_out_.gpu_addr);
        if (use_batched) m4_.dispatch_tg((lw.ssm_out.N + 3) / 4, 1, 1, 32, 4, 1);
        else             m4_.dispatch_tg((lw.ssm_out.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        m4_.barrier_dispatch();
    } else {
        // Full Attention: Q (2048->8192), K (2048->512), V (2048->512) -- ALL 3 CONCURRENT!
        m4_.set_pipeline(use_batched ? p_q8_0_t_[tm_idx] : p_pf_q8_0_);
        {
            GemvParams qp{lw.attn_q.K, lw.attn_q.N, M, 0};
            m4_.set_arg_const(0, &qp, sizeof(qp));
            m4_.set_arg_addr(1, lw.attn_q.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.attn_q.d.gpu_addr);
            m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(4, buf_qkvz_.gpu_addr);
            if (use_batched) m4_.dispatch_tg((lw.attn_q.N + 3) / 4, 1, 1, 32, 4, 1);
            else             m4_.dispatch_tg((lw.attn_q.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        }
        {
            GemvParams kp{lw.attn_k.K, lw.attn_k.N, M, 0};
            m4_.set_arg_const(0, &kp, sizeof(kp));
            m4_.set_arg_addr(1, lw.attn_k.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.attn_k.d.gpu_addr);
            m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(4, buf_k_raw_.gpu_addr);
            if (use_batched) m4_.dispatch_tg((lw.attn_k.N + 3) / 4, 1, 1, 32, 4, 1);
            else             m4_.dispatch_tg((lw.attn_k.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        }
        {
            GemvParams vp{lw.attn_v.K, lw.attn_v.N, M, 0};
            m4_.set_arg_const(0, &vp, sizeof(vp));
            m4_.set_arg_addr(1, lw.attn_v.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.attn_v.d.gpu_addr);
            m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(4, buf_v_raw_.gpu_addr);
            if (use_batched) m4_.dispatch_tg((lw.attn_v.N + 3) / 4, 1, 1, 32, 4, 1);
            else             m4_.dispatch_tg((lw.attn_v.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        }
        m4_.barrier_dispatch();

        // Fused Q/K RMSNorm + NeoX RoPE(64) + KV cache store
        AttnParams ap{M, pos0, max_ctx_, 256, 16, 2, 64, cfg.rope_freq_base, cfg.rms_eps, 1.0f / 16.0f, 0, 0};
        m4_.set_pipeline(p_attn_qkv_rope_);
        m4_.set_arg_const(0, &ap, sizeof(ap));
        m4_.set_arg_addr(1, buf_qkvz_.gpu_addr);
        m4_.set_arg_addr(2, buf_k_raw_.gpu_addr);
        m4_.set_arg_addr(3, buf_v_raw_.gpu_addr);
        m4_.set_arg_addr(4, lw.attn_q_norm.buf.gpu_addr);
        m4_.set_arg_addr(5, lw.attn_k_norm.buf.gpu_addr);
        m4_.set_arg_addr(6, buf_q_ready_.gpu_addr);
        m4_.set_arg_addr(7, ls.k_cache.gpu_addr);
        m4_.set_arg_addr(8, ls.v_cache.gpu_addr);
        m4_.dispatch_tg(18, M, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        // FlashAttention Causal Decode + Fused Output Sigmoid Gate -> buf_ssm_final_ [M, 4096]
        // Maintain QSA Lightning Indexer K cache always; switch to O(2048) Sparse QSA when kv_len > 2048!
        const uint32_t max_kv_len = pos0 + M;
        const bool use_qsa = (max_kv_len > cfg.idx_top_k) && (lw.idx_k_proj.buf.gpu_addr != 0);
        if (lw.idx_k_proj.buf.gpu_addr != 0 && max_ctx_ > cfg.idx_top_k) {
            const bool use_pf_bf16 = (M > 8);
            GemvParams ikp{lw.idx_k_proj.K, lw.idx_k_proj.N, M, 0};
            m4_.set_pipeline(use_pf_bf16 ? p_pf_bf16_ : p_bf16_);
            m4_.set_arg_const(0, &ikp, sizeof(ikp));
            m4_.set_arg_addr(1, lw.idx_k_proj.buf.gpu_addr);
            m4_.set_arg_addr(2, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(3, buf_idx_k_raw_.gpu_addr);
            if (use_pf_bf16) m4_.dispatch_tg((lw.idx_k_proj.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
            else             m4_.dispatch_tg((lw.idx_k_proj.N + 3) / 4, M, 1, 32, 2, 1);
            m4_.barrier_dispatch();

            const uint32_t n_blk_max = (max_ctx_ + 3) / 4;
            const uint32_t n_blk_score = std::max(1u, (pos0 + M - 1) >> 2);
            QsaParams qsap{M, pos0, max_ctx_, n_blk_max, n_blk_score, cfg.idx_top_k / 4, 16, 2,
                           cfg.rope_freq_base, cfg.rms_eps, 1.0f / 16.0f, 1.0f / std::sqrt(128.0f)};
            m4_.set_pipeline(p_qsa_store_k_);
            m4_.set_arg_const(0, &qsap, sizeof(qsap));
            m4_.set_arg_addr(1, buf_idx_k_raw_.gpu_addr);
            m4_.set_arg_addr(2, ls.idx_k_raw.gpu_addr);
            m4_.dispatch_tg(1, M, 1, 128, 1, 1);
            m4_.barrier_dispatch();

            const uint32_t b0 = pos0 >> 2;
            const uint32_t b1 = (pos0 + M - 1) >> 2;
            m4_.set_pipeline(p_qsa_pool_k_);
            m4_.set_arg_const(0, &qsap, sizeof(qsap));
            m4_.set_arg_addr(1, ls.idx_k_raw.gpu_addr);
            m4_.set_arg_addr(2, lw.idx_k_norm.buf.gpu_addr);
            m4_.set_arg_addr(3, ls.idx_k_pool.gpu_addr);
            m4_.dispatch_tg(b1 - b0 + 1, 1, 1, 128, 1, 1);
            m4_.barrier_dispatch();

            if (use_qsa) {
                GemvParams iqp{lw.idx_q_proj.K, lw.idx_q_proj.N, M, 0};
                m4_.set_pipeline(use_pf_bf16 ? p_pf_bf16_ : p_bf16_);
                m4_.set_arg_const(0, &iqp, sizeof(iqp));
                m4_.set_arg_addr(1, lw.idx_q_proj.buf.gpu_addr);
                m4_.set_arg_addr(2, buf_hc_mixed_.gpu_addr);
                m4_.set_arg_addr(3, buf_idx_q_raw_.gpu_addr);
                if (use_pf_bf16) m4_.dispatch_tg((lw.idx_q_proj.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
                else             m4_.dispatch_tg((lw.idx_q_proj.N + 3) / 4, M, 1, 32, 2, 1);
                m4_.barrier_dispatch();

                m4_.set_pipeline(p_qsa_q_rope_);
                m4_.set_arg_const(0, &qsap, sizeof(qsap));
                m4_.set_arg_addr(1, buf_idx_q_raw_.gpu_addr);
                m4_.set_arg_addr(2, lw.idx_q_norm.buf.gpu_addr);
                m4_.set_arg_addr(3, buf_idx_q_.gpu_addr);
                m4_.dispatch_tg(4, M, 1, 128, 1, 1);
                m4_.barrier_dispatch();

                m4_.set_pipeline(p_qsa_score_);
                m4_.set_arg_const(0, &qsap, sizeof(qsap));
                m4_.set_arg_addr(1, buf_idx_q_.gpu_addr);
                m4_.set_arg_addr(2, ls.idx_k_pool.gpu_addr);
                m4_.set_arg_addr(3, buf_qsa_scores_.gpu_addr);
                m4_.dispatch_tg((n_blk_score + 7) / 8, M, 1, 32, 8, 1);
                m4_.barrier_dispatch();

                m4_.set_pipeline(p_qsa_topk_);
                m4_.set_arg_const(0, &qsap, sizeof(qsap));
                m4_.set_arg_addr(1, buf_qsa_scores_.gpu_addr);
                m4_.set_arg_addr(2, buf_qsa_blks_.gpu_addr);
                m4_.set_arg_addr(3, buf_qsa_nsel_.gpu_addr);
                m4_.dispatch_tg(1, M, 1, 256, 1, 1);
                m4_.barrier_dispatch();

                m4_.set_pipeline(p_flash_attn_qsa_);
                m4_.set_arg_const(0, &qsap, sizeof(qsap));
                m4_.set_arg_addr(1, buf_q_ready_.gpu_addr);
                m4_.set_arg_addr(2, buf_qkvz_.gpu_addr);
                m4_.set_arg_addr(3, ls.k_cache.gpu_addr);
                m4_.set_arg_addr(4, ls.v_cache.gpu_addr);
                m4_.set_arg_addr(5, buf_qsa_blks_.gpu_addr);
                m4_.set_arg_addr(6, buf_qsa_nsel_.gpu_addr);
                m4_.set_arg_addr(7, buf_ssm_final_.gpu_addr);
                m4_.dispatch_tg(16, M, 1, 256, 1, 1);
                m4_.barrier_dispatch();
            }
        }
        if (!use_qsa) {
            m4_.set_pipeline(p_flash_attn_);
            m4_.set_arg_const(0, &ap, sizeof(ap));
            m4_.set_arg_addr(1, buf_q_ready_.gpu_addr);
            m4_.set_arg_addr(2, buf_qkvz_.gpu_addr);
            m4_.set_arg_addr(3, ls.k_cache.gpu_addr);
            m4_.set_arg_addr(4, ls.v_cache.gpu_addr);
            m4_.set_arg_addr(5, buf_ssm_final_.gpu_addr);
            m4_.dispatch_tg(16, M, 1, 256, 1, 1);
            m4_.barrier_dispatch();
        }

        // attn_output (Q8_0 4096 -> 2048) -> buf_branch_out_
        GemvParams aop{lw.attn_output.K, lw.attn_output.N, M, 0};
        m4_.set_pipeline(use_batched ? p_q8_0_t_[tm_idx] : p_pf_q8_0_);
        m4_.set_arg_const(0, &aop, sizeof(aop));
        m4_.set_arg_addr(1, lw.attn_output.qs.gpu_addr);
        m4_.set_arg_addr(2, lw.attn_output.d.gpu_addr);
        m4_.set_arg_addr(3, buf_ssm_final_.gpu_addr);
        m4_.set_arg_addr(4, buf_branch_out_.gpu_addr);
        if (use_batched) m4_.dispatch_tg((lw.attn_output.N + 3) / 4, 1, 1, 32, 4, 1);
        else             m4_.dispatch_tg((lw.attn_output.N + 31) / 32, (M + 63) / 64, 1, 32, 4, 1);
        m4_.barrier_dispatch();
    }

    // --- 3. Attention Post-HC -> buf_hc_b_ (or buf_hc_a_ if PLE already put x_cur in buf_hc_b_) ---
    uint64_t x_mid = (x_cur == buf_hc_a_.gpu_addr) ? buf_hc_b_.gpu_addr : buf_hc_a_.gpu_addr;
    {
        HcNormParams np{2048, 4, M, cfg.rms_eps};
        m4_.set_pipeline(p_hc_post_add_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_branch_out_.gpu_addr);
        m4_.set_arg_addr(2, x_cur);
        m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
        m4_.set_arg_addr(4, x_mid);
        m4_.dispatch_tg(8, M, 1, 256, 1, 1);
        m4_.barrier_dispatch();
    }

    // --- 4. FFN Pre-HC ---
    encode_hc_pre(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, x_mid, M);

    // --- 5. MoE Router + Shared Expert Gate+Up+SwiGLU (CONCURRENT!) ---
    {
        RouterParams rp{2048, 256, 8, M};
        m4_.set_pipeline(p_moe_router_);
        m4_.set_arg_const(0, &rp, sizeof(rp));
        m4_.set_arg_addr(1, lw.ffn_gate_inp.buf.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(3, buf_topk_i_.gpu_addr);
        m4_.set_arg_addr(4, buf_topk_w_.gpu_addr);
        m4_.dispatch_tg(1, M, 1, 256, 1, 1);

        GemvParams shp{2048, 512, M, 0};
        if (M <= 8) {
            m4_.set_pipeline(p_shexp_gu_t_[tm_idx]);
            m4_.set_arg_const(0, &shp, sizeof(shp));
            m4_.set_arg_addr(1, lw.ffn_gate_shexp.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.ffn_gate_shexp.qh.gpu_addr);
            m4_.set_arg_addr(3, lw.ffn_gate_shexp.meta.gpu_addr);
            m4_.set_arg_addr(4, lw.ffn_up_shexp.qs.gpu_addr);
            m4_.set_arg_addr(5, lw.ffn_up_shexp.qh.gpu_addr);
            m4_.set_arg_addr(6, lw.ffn_up_shexp.meta.gpu_addr);
            m4_.set_arg_addr(7, lw.ffn_gate_inp_shexp.buf.gpu_addr);
            m4_.set_arg_addr(8, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(9, buf_sh_hid_.gpu_addr);
            m4_.set_arg_addr(10, buf_sh_g_.gpu_addr);
            m4_.dispatch_tg(512 / 4, 1, 1, 32, 4, 1);
            m4_.barrier_dispatch();
        } else {
            // Prefill hardware matrix-unit Q5_K GEMM for Shared Expert Gate & Up!
            m4_.set_pipeline(p_pf_q5_k_);
            m4_.set_arg_const(0, &shp, sizeof(shp));
            m4_.set_arg_addr(1, lw.ffn_gate_shexp.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.ffn_gate_shexp.qh.gpu_addr);
            m4_.set_arg_addr(3, lw.ffn_gate_shexp.meta.gpu_addr);
            m4_.set_arg_addr(4, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(5, buf_sh_tmp_g_.gpu_addr);
            m4_.dispatch_tg(512 / 32, (M + 63) / 64, 1, 32, 4, 1);

            m4_.set_arg_addr(1, lw.ffn_up_shexp.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.ffn_up_shexp.qh.gpu_addr);
            m4_.set_arg_addr(3, lw.ffn_up_shexp.meta.gpu_addr);
            m4_.set_arg_addr(4, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(5, buf_sh_tmp_u_.gpu_addr);
            m4_.dispatch_tg(512 / 32, (M + 63) / 64, 1, 32, 4, 1);
            m4_.barrier_dispatch();

            m4_.set_pipeline(p_pf_shexp_sw_);
            m4_.set_arg_const(0, &shp, sizeof(shp));
            m4_.set_arg_addr(1, buf_sh_tmp_g_.gpu_addr);
            m4_.set_arg_addr(2, buf_sh_tmp_u_.gpu_addr);
            m4_.set_arg_addr(3, lw.ffn_gate_inp_shexp.buf.gpu_addr);
            m4_.set_arg_addr(4, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(5, buf_sh_hid_.gpu_addr);
            m4_.set_arg_addr(6, buf_sh_g_.gpu_addr);
            m4_.dispatch_tg(2, M, 1, 256, 1, 1);
            m4_.barrier_dispatch();
        }
    }

    if (M == 1) {
        // --- ZERO-SPILL / ZERO-BARRIER M=1 FAST PATH (skip chunk builder!) ---
        {
            MoeParams mp{2048, 512, 1, 8, 256, 4, 0, 0};
            if (lw.gate_up_type == GGMLType::IQ3_XXS) {
                m4_.set_pipeline(p_moe_gu_xxs_n1_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.gate_xxs.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.gate_xxs.gas.gpu_addr);
                m4_.set_arg_addr(3, lw.gate_xxs.d.gpu_addr);
                m4_.set_arg_addr(4, lw.up_xxs.qs.gpu_addr);
                m4_.set_arg_addr(5, lw.up_xxs.gas.gpu_addr);
                m4_.set_arg_addr(6, lw.up_xxs.d.gpu_addr);
                m4_.set_arg_addr(7, buf_topk_i_.gpu_addr);
                m4_.set_arg_addr(8, buf_hc_mixed_.gpu_addr);
                m4_.set_arg_addr(9, buf_moe_hid_.gpu_addr);
            } else {
                m4_.set_pipeline(p_moe_gu_iq2s_n1_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.gate_iq2s.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.gate_iq2s.signs.gpu_addr);
                m4_.set_arg_addr(3, lw.gate_iq2s.qh.gpu_addr);
                m4_.set_arg_addr(4, lw.gate_iq2s.scales.gpu_addr);
                m4_.set_arg_addr(5, lw.gate_iq2s.d.gpu_addr);
                m4_.set_arg_addr(6, lw.up_iq2s.qs.gpu_addr);
                m4_.set_arg_addr(7, lw.up_iq2s.signs.gpu_addr);
                m4_.set_arg_addr(8, lw.up_iq2s.qh.gpu_addr);
                m4_.set_arg_addr(9, lw.up_iq2s.scales.gpu_addr);
                m4_.set_arg_addr(10, lw.up_iq2s.d.gpu_addr);
                m4_.set_arg_addr(11, buf_topk_i_.gpu_addr);
                m4_.set_arg_addr(12, buf_hc_mixed_.gpu_addr);
                m4_.set_arg_addr(13, buf_moe_hid_.gpu_addr);
            }
            m4_.dispatch_tg(512 / 4, 8, 1, 32, 4, 1);
            m4_.barrier_dispatch();
        }
        {
            MoeParams mp{512, 2048, 1, 8, 256, 4, 0, 0};
            if (lw.down_type == GGMLType::IQ3_XXS) {
                m4_.set_pipeline(p_moe_dn_xxs_n1_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.down_xxs.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.down_xxs.gas.gpu_addr);
                m4_.set_arg_addr(3, lw.down_xxs.d.gpu_addr);
                m4_.set_arg_addr(4, buf_topk_i_.gpu_addr);
                m4_.set_arg_addr(5, buf_topk_w_.gpu_addr);
                m4_.set_arg_addr(6, buf_moe_hid_.gpu_addr);
                m4_.set_arg_addr(7, buf_moe_dw_.gpu_addr);
            } else {
                m4_.set_pipeline(p_moe_dn_iq3s_n1_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.down_iq3s.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.down_iq3s.signs.gpu_addr);
                m4_.set_arg_addr(3, lw.down_iq3s.qh.gpu_addr);
                m4_.set_arg_addr(4, lw.down_iq3s.scales.gpu_addr);
                m4_.set_arg_addr(5, lw.down_iq3s.d.gpu_addr);
                m4_.set_arg_addr(6, buf_topk_i_.gpu_addr);
                m4_.set_arg_addr(7, buf_topk_w_.gpu_addr);
                m4_.set_arg_addr(8, buf_moe_hid_.gpu_addr);
                m4_.set_arg_addr(9, buf_moe_dw_.gpu_addr);
            }
            m4_.dispatch_tg(2048 / 4, 8, 1, 32, 4, 1);
            m4_.barrier_dispatch();
        }
    } else {
        const bool use_c8 = (M > 8);
        // --- 6. Dual-Indirect Parallel MoE Chunk Builder (Chunk-4 for M<=8, Chunk-8 for M>8!) ---
        {
            MoeParams cp{2048, 512, M, 8, 256, 16, 0, 0};
            m4_.set_pipeline(use_c8 ? p_moe_chunks_c8_ : p_moe_chunks_);
            m4_.set_arg_const(0, &cp, sizeof(cp));
            m4_.set_arg_addr(1, buf_topk_i_.gpu_addr);
            m4_.set_arg_addr(2, buf_chunks_.gpu_addr);
            m4_.set_arg_addr(3, buf_gpairs_.gpu_addr);
            m4_.set_arg_addr(4, buf_indir_.gpu_addr);
            m4_.dispatch_tg(1, 1, 1, 256, 1, 1);
            m4_.barrier_dispatch();
        }
        // --- 7. Fused Grouped MoE Gate + Up + SwiGLU (Indirect Dispatch!) ---
        {
            MoeParams mp{2048, 512, M, 8, 256, 16, 0, 0};
            if (lw.gate_up_type == GGMLType::IQ3_XXS) {
                m4_.set_pipeline(use_c8 ? p_moe_gu_xxs_c8_ : p_moe_gu_xxs_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.gate_xxs.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.gate_xxs.gas.gpu_addr);
                m4_.set_arg_addr(3, lw.gate_xxs.d.gpu_addr);
                m4_.set_arg_addr(4, lw.up_xxs.qs.gpu_addr);
                m4_.set_arg_addr(5, lw.up_xxs.gas.gpu_addr);
                m4_.set_arg_addr(6, lw.up_xxs.d.gpu_addr);
                m4_.set_arg_addr(7, buf_chunks_.gpu_addr);
                m4_.set_arg_addr(8, buf_gpairs_.gpu_addr);
                m4_.set_arg_addr(9, buf_hc_mixed_.gpu_addr);
                m4_.set_arg_addr(10, buf_moe_hid_.gpu_addr);
            } else {
                m4_.set_pipeline(use_c8 ? p_moe_gu_iq2s_c8_ : p_moe_gu_iq2s_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.gate_iq2s.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.gate_iq2s.signs.gpu_addr);
                m4_.set_arg_addr(3, lw.gate_iq2s.qh.gpu_addr);
                m4_.set_arg_addr(4, lw.gate_iq2s.scales.gpu_addr);
                m4_.set_arg_addr(5, lw.gate_iq2s.d.gpu_addr);
                m4_.set_arg_addr(6, lw.up_iq2s.qs.gpu_addr);
                m4_.set_arg_addr(7, lw.up_iq2s.signs.gpu_addr);
                m4_.set_arg_addr(8, lw.up_iq2s.qh.gpu_addr);
                m4_.set_arg_addr(9, lw.up_iq2s.scales.gpu_addr);
                m4_.set_arg_addr(10, lw.up_iq2s.d.gpu_addr);
                m4_.set_arg_addr(11, buf_chunks_.gpu_addr);
                m4_.set_arg_addr(12, buf_gpairs_.gpu_addr);
                m4_.set_arg_addr(13, buf_hc_mixed_.gpu_addr);
                m4_.set_arg_addr(14, buf_moe_hid_.gpu_addr);
            }
            m4_.dispatch_tg_indirect(buf_indir_.gpu_addr + 0, 32, 4, 1);
            m4_.barrier_dispatch();
        }
        // --- 8. Grouped MoE Down + Router Weight Multiply (Indirect Dispatch!) ---
        {
            MoeParams mp{512, 2048, M, 8, 256, 16, 0, 0};
            if (lw.down_type == GGMLType::IQ3_XXS) {
                m4_.set_pipeline(use_c8 ? p_moe_dn_xxs_c8_ : p_moe_dn_xxs_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.down_xxs.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.down_xxs.gas.gpu_addr);
                m4_.set_arg_addr(3, lw.down_xxs.d.gpu_addr);
                m4_.set_arg_addr(4, buf_chunks_.gpu_addr);
                m4_.set_arg_addr(5, buf_gpairs_.gpu_addr);
                m4_.set_arg_addr(6, buf_moe_hid_.gpu_addr);
                m4_.set_arg_addr(7, buf_topk_w_.gpu_addr);
                m4_.set_arg_addr(8, buf_moe_dw_.gpu_addr);
            } else {
                m4_.set_pipeline(use_c8 ? p_moe_dn_iq3s_c8_ : p_moe_dn_iq3s_);
                m4_.set_arg_const(0, &mp, sizeof(mp));
                m4_.set_arg_addr(1, lw.down_iq3s.qs.gpu_addr);
                m4_.set_arg_addr(2, lw.down_iq3s.signs.gpu_addr);
                m4_.set_arg_addr(3, lw.down_iq3s.qh.gpu_addr);
                m4_.set_arg_addr(4, lw.down_iq3s.scales.gpu_addr);
                m4_.set_arg_addr(5, lw.down_iq3s.d.gpu_addr);
                m4_.set_arg_addr(6, buf_chunks_.gpu_addr);
                m4_.set_arg_addr(7, buf_gpairs_.gpu_addr);
                m4_.set_arg_addr(8, buf_moe_hid_.gpu_addr);
                m4_.set_arg_addr(9, buf_topk_w_.gpu_addr);
                m4_.set_arg_addr(10, buf_moe_dw_.gpu_addr);
            }
            m4_.dispatch_tg_indirect(buf_indir_.gpu_addr + 12, 32, 4, 1);
            m4_.barrier_dispatch();
        }
    }

    // --- 9. Fused Shared Expert Down * sh_g + Sum of 8 Routed Experts -> buf_branch_out_ ---
    {
        GemvParams sdp{512, 2048, M, 0};
        if (M <= 8) {
            m4_.set_pipeline(p_moe_red_shexp_t_[tm_idx]);
            m4_.set_arg_const(0, &sdp, sizeof(sdp));
            m4_.set_arg_addr(1, lw.ffn_down_shexp.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.ffn_down_shexp.qh.gpu_addr);
            m4_.set_arg_addr(3, lw.ffn_down_shexp.meta.gpu_addr);
            m4_.set_arg_addr(4, buf_sh_hid_.gpu_addr);
            m4_.set_arg_addr(5, buf_sh_g_.gpu_addr);
            m4_.set_arg_addr(6, buf_moe_dw_.gpu_addr);
            m4_.set_arg_addr(7, buf_branch_out_.gpu_addr);
            m4_.dispatch_tg(2048 / 8, 1, 1, 32, 4, 1);
        } else {
            m4_.set_pipeline(p_pf_q5_k_);
            m4_.set_arg_const(0, &sdp, sizeof(sdp));
            m4_.set_arg_addr(1, lw.ffn_down_shexp.qs.gpu_addr);
            m4_.set_arg_addr(2, lw.ffn_down_shexp.qh.gpu_addr);
            m4_.set_arg_addr(3, lw.ffn_down_shexp.meta.gpu_addr);
            m4_.set_arg_addr(4, buf_sh_hid_.gpu_addr);
            m4_.set_arg_addr(5, buf_sh_tmp_d_.gpu_addr);
            m4_.dispatch_tg(2048 / 32, (M + 63) / 64, 1, 32, 4, 1);
            m4_.barrier_dispatch();

            m4_.set_pipeline(p_pf_moe_red_);
            m4_.set_arg_const(0, &sdp, sizeof(sdp));
            m4_.set_arg_addr(1, buf_sh_tmp_d_.gpu_addr);
            m4_.set_arg_addr(2, buf_sh_g_.gpu_addr);
            m4_.set_arg_addr(3, buf_moe_dw_.gpu_addr);
            m4_.set_arg_addr(4, buf_branch_out_.gpu_addr);
            m4_.dispatch_tg(8, M, 1, 256, 1, 1);
        }
        m4_.barrier_dispatch();
    }

    // --- 10. FFN Post-HC -> always lands in buf_hc_a_! ---
    // Note: if x_mid == buf_hc_a_ (happens on Layer 1 due to PLE), write to buf_hc_b_? Wait:
    // hc_post_add_f32 reads x_mid[i] and writes dst[i] elementwise with NO cross-index deps!
    // So writing in-place to buf_hc_a_ is 100% safe even when x_mid == buf_hc_a_!
    {
        HcNormParams np{2048, 4, M, cfg.rms_eps};
        m4_.set_pipeline(p_hc_post_add_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_branch_out_.gpu_addr);
        m4_.set_arg_addr(2, x_mid);
        m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_a_.gpu_addr);
        m4_.dispatch_tg(8, M, 1, 256, 1, 1);
        m4_.barrier_dispatch();
    }
}

StepResult Qwen4Engine::forward(const int32_t *tokens, uint32_t n_tokens,
                                bool compute_logits, std::vector<float> *out_logits,
                                bool save_for_rollback, bool only_last_logit) {
    StepResult res{};
    auto wall0 = std::chrono::steady_clock::now();
    const auto &cfg = gguf_.config();

    // 1. CPU dequant of token_embd + PLE fetch (flat parallel GCD batch for n_tokens > 1!)
    auto ple0 = std::chrono::steady_clock::now();
    float *emb_ptr = static_cast<float *>(buf_emb_.cpu_ptr);
    float *ple_ptr = static_cast<float *>(buf_ple_emb_.cpu_ptr);
    const uint32_t eos_pad = cfg.ple_eos_token_id;
    if (n_tokens == 1) {
        const uint32_t cur = static_cast<uint32_t>(tokens[0]);
        dequant_iq4_nl_row(*token_embd_td_, cur, emb_ptr);
        const size_t hist_len = token_history_.size();
        const uint32_t prev1 = (hist_len >= 1) ? static_cast<uint32_t>(token_history_[hist_len - 1]) : eos_pad;
        const uint32_t prev2 = (hist_len >= 2) ? static_cast<uint32_t>(token_history_[hist_len - 2]) : eos_pad;
        ple_.fetch_sync(prev2, prev1, cur, ple_ptr);
        token_history_.push_back(tokens[0]);
    } else {
        std::vector<uint32_t> p2(n_tokens), p1(n_tokens), pc(n_tokens);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t cur = static_cast<uint32_t>(tokens[t]);
            dequant_iq4_nl_row(*token_embd_td_, cur, emb_ptr + static_cast<size_t>(t) * 2048);
            const size_t hist_len = token_history_.size();
            p1[t] = (hist_len >= 1) ? static_cast<uint32_t>(token_history_[hist_len - 1]) : eos_pad;
            p2[t] = (hist_len >= 2) ? static_cast<uint32_t>(token_history_[hist_len - 2]) : eos_pad;
            pc[t] = cur;
            token_history_.push_back(tokens[t]);
        }
        ple_.fetch_batch_sync(n_tokens, p2.data(), p1.data(), pc.data(), ple_ptr);
    }
    auto ple1 = std::chrono::steady_clock::now();
    res.ple_ms = std::chrono::duration<double, std::milli>(ple1 - ple0).count();

    const uint32_t pos0 = pos_;

    // 2. Single Metal 4 Compute Command Encoder for ALL 40 layers + output_hc + lm_head!
    m4_.begin_frame();

    // Repeat token embedding [M, 2048] -> [M, 4, 2048]
    {
        HcNormParams np{2048, 4, n_tokens, cfg.rms_eps};
        m4_.set_pipeline(p_hc_init_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_emb_.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_a_.gpu_addr);
        m4_.dispatch_tg(8, n_tokens, 1, 256, 1, 1);
        m4_.barrier_dispatch();
    }

    for (uint32_t L = 0; L < cfg.n_layer; ++L) {
        encode_layer(L, n_tokens, pos0, save_for_rollback);
    }

    // Output HC (same formula as pre-HC, with Q8_0 out_hc_up and no inject!) -> buf_hc_mixed_ (= result_norm)
    const uint32_t m_out = (only_last_logit && n_tokens > 1) ? 1u : n_tokens;
    const uint64_t hc_out_src = (only_last_logit && n_tokens > 1)
        ? (buf_hc_a_.gpu_addr + static_cast<uint64_t>(n_tokens - 1) * 8192 * sizeof(float))
        : buf_hc_a_.gpu_addr;

    if (compute_logits) {
        HcNormParams np{2048, 4, m_out, cfg.rms_eps};
        m4_.set_pipeline(p_hc_rmsnorm_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, hc_out_src);
        m4_.set_arg_addr(2, out_hc_norm_.buf.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
        m4_.dispatch_tg(4, m_out, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        const bool use_b = (m_out <= 8);
        const int  tm_i  = (m_out <= 1) ? 0 : (m_out <= 4 ? 1 : 2);
        GemvParams dp{out_hc_down_.K, out_hc_down_.N, m_out, 0};
        m4_.set_pipeline(use_b ? p_q8_0_t_[tm_i] : p_q8_0_);
        m4_.set_arg_const(0, &dp, sizeof(dp));
        m4_.set_arg_addr(1, out_hc_down_.qs.gpu_addr);
        m4_.set_arg_addr(2, out_hc_down_.d.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_raw_.gpu_addr);
        if (use_b) m4_.dispatch_tg((out_hc_down_.N + 3) / 4, 1, 1, 32, 4, 1);
        else       m4_.dispatch_tg((out_hc_down_.N + 3) / 4, m_out, 1, 32, 2, 1);
        m4_.barrier_dispatch();

        HcScaleParams sp{256, 256, 0, 0.25f};
        m4_.set_pipeline(p_hc_scale_silu_);
        m4_.set_arg_const(0, &sp, sizeof(sp));
        m4_.set_arg_addr(1, buf_hc_raw_.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_gate_in_.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
        m4_.dispatch_tg(1, m_out, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        GemvParams up{out_hc_up_.K, out_hc_up_.N, m_out, 0};
        m4_.set_pipeline(use_b ? p_q8_0_t_[tm_i] : p_q8_0_);
        m4_.set_arg_const(0, &up, sizeof(up));
        m4_.set_arg_addr(1, out_hc_up_.qs.gpu_addr);
        m4_.set_arg_addr(2, out_hc_up_.d.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_gate_in_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_gate_.gpu_addr);
        if (use_b) m4_.dispatch_tg((out_hc_up_.N + 3) / 4, 1, 1, 32, 4, 1);
        else       m4_.dispatch_tg((out_hc_up_.N + 3) / 4, m_out, 1, 32, 2, 1);
        m4_.barrier_dispatch();

        m4_.set_pipeline(p_hc_pre_mix_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_hc_norm_.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_gate_.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr); // result_norm!
        m4_.dispatch_tg(8, m_out, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        // lm_head (output.weight Q5_K 2048 -> 248320) -> buf_logits_
        GemvParams lp{lm_head_.K, lm_head_.N, m_out, 0};
        if (use_b) {
            m4_.set_pipeline(p_q5_k_t_[tm_i]);
            m4_.set_arg_const(0, &lp, sizeof(lp));
            m4_.set_arg_addr(1, lm_head_.qs.gpu_addr);
            m4_.set_arg_addr(2, lm_head_.qh.gpu_addr);
            m4_.set_arg_addr(3, lm_head_.meta.gpu_addr);
            m4_.set_arg_addr(4, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(5, buf_logits_.gpu_addr);
            m4_.dispatch_tg((lm_head_.N + 3) / 4, 1, 1, 32, 4, 1);
        } else {
            m4_.set_pipeline(p_q5_k_);
            m4_.set_arg_const(0, &lp, sizeof(lp));
            m4_.set_arg_addr(1, lm_head_.qs.gpu_addr);
            m4_.set_arg_addr(2, lm_head_.qh.gpu_addr);
            m4_.set_arg_addr(3, lm_head_.meta.gpu_addr);
            m4_.set_arg_addr(4, buf_hc_mixed_.gpu_addr);
            m4_.set_arg_addr(5, buf_logits_.gpu_addr);
            m4_.dispatch_tg((lm_head_.N + 3) / 4, m_out, 1, 32, 2, 1);
        }
        m4_.barrier_dispatch();

        // 2-Stage GPU Argmax (eliminates 1 MB CPU logit scan!)
        ArgmaxParams amp{cfg.n_vocab, m_out, 256, 0};
        m4_.set_pipeline(p_argmax1_);
        m4_.set_arg_const(0, &amp, sizeof(amp));
        m4_.set_arg_addr(1, buf_logits_.gpu_addr);
        m4_.set_arg_addr(2, buf_am_pval_.gpu_addr);
        m4_.set_arg_addr(3, buf_am_pid_.gpu_addr);
        m4_.dispatch_tg(256, m_out, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        m4_.set_pipeline(p_argmax2_);
        m4_.set_arg_const(0, &amp, sizeof(amp));
        m4_.set_arg_addr(1, buf_am_pval_.gpu_addr);
        m4_.set_arg_addr(2, buf_am_pid_.gpu_addr);
        m4_.set_arg_addr(3, buf_am_oval_.gpu_addr);
        m4_.set_arg_addr(4, buf_am_oid_.gpu_addr);
        m4_.dispatch_tg(1, m_out, 1, 256, 1, 1);
    }

    res.gpu_ms = m4_.end_and_wait_ms();
    pos_ += n_tokens;

    if (compute_logits) {
        res.top1_id    = static_cast<const int32_t *>(buf_am_oid_.cpu_ptr)[m_out - 1];
        res.top1_logit = static_cast<const float *>(buf_am_oval_.cpu_ptr)[m_out - 1];
        if (out_logits) {
            const float *lg = static_cast<const float *>(buf_logits_.cpu_ptr) +
                              static_cast<size_t>(m_out - 1) * cfg.n_vocab;
            out_logits->assign(lg, lg + cfg.n_vocab);
        }
    }

    auto wall1 = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    return res;
}

double Qwen4Engine::commit_spec_prefix(uint32_t n_keep, uint32_t last_M, uint32_t pos0) {
    auto t0 = std::chrono::steady_clock::now();
    const auto &cfg = gguf_.config();

    // 1. Restore exact conv states from snapshot slot (n_keep - 1)
    const size_t snap_i = static_cast<size_t>(n_keep - 1);
    for (uint32_t L = 0; L < cfg.n_layer; ++L) {
        if (layers_[L].has_ple) {
            const float *src = static_cast<const float *>(states_[L].ple_conv_snaps.cpu_ptr) + snap_i * 9 * 8192;
            std::memcpy(states_[L].ple_conv_state.cpu_ptr, src, 9ULL * 8192 * sizeof(float));
        }
        if (!layers_[L].is_full_attn) {
            const float *src = static_cast<const float *>(states_[L].ssm_conv_snaps.cpu_ptr) + snap_i * 3 * 8192;
            std::memcpy(states_[L].ssm_conv_state.cpu_ptr, src, 3ULL * 8192 * sizeof(float));
        }
    }

    // 2. Ping-pong SSM recurrent states:
    //    - Full accept (n_keep == last_M): 0.00 ms bank swap!
    //    - Partial accept (n_keep < last_M): lightweight GDN-only replay from saved qkv/gate/beta (0 weight reads!)
    if (n_keep == last_M) {
        ssm_bank_ ^= 1;
    } else {
        m4_.begin_frame();
        SsmParams sp{n_keep, 8192, 32, 128, cfg.rms_eps, 1 /* replay-only */, 0, 0};
        m4_.set_pipeline(p_gdn_pp_);
        m4_.set_arg_const(0, &sp, sizeof(sp));
        for (uint32_t L = 0; L < cfg.n_layer; ++L) {
            if (layers_[L].is_full_attn) continue;
            const auto &ls = states_[L];
            m4_.set_arg_addr(1, ls.ssm_replay_qkv.gpu_addr);
            m4_.set_arg_addr(2, ls.ssm_replay_gate.gpu_addr);
            m4_.set_arg_addr(3, ls.ssm_replay_beta.gpu_addr);
            m4_.set_arg_addr(4, ls.ssm_rec_state[ssm_bank_].gpu_addr);
            m4_.set_arg_addr(5, ls.ssm_rec_state[ssm_bank_ ^ 1].gpu_addr);
            m4_.set_arg_addr(6, buf_ssm_attn_.gpu_addr);
            m4_.dispatch_tg(32, 32, 1, 32, 4, 1);
        }
        m4_.end_and_wait_ms();
        ssm_bank_ ^= 1;
    }

    // 3. Rewind KV cache position + token history (0.00 ms!)
    pos_ = pos0 + n_keep;
    token_history_.resize(pos_);

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

StepResult Qwen4Engine::mtp_step(int32_t tok_id, uint32_t mtp_pos, bool from_target_h,
                                 uint32_t target_h_idx, bool use_shortlist) {
    StepResult res{};
    if (!mtp_.loaded) return res;
    auto wall0 = std::chrono::steady_clock::now();
    const auto &cfg = gguf_.config();

    // CPU dequant of next token embedding (1 microsecond!)
    dequant_iq4_nl_row(*token_embd_td_, static_cast<uint32_t>(tok_id), static_cast<float *>(buf_emb_.cpu_ptr));

    const uint64_t h_src_addr = from_target_h
        ? (buf_hc_a_.gpu_addr + static_cast<uint64_t>(target_h_idx) * 8192 * sizeof(float))
        : buf_mtp_h_.gpu_addr;

    m4_.begin_frame();

    // 1. MTP entry: RMSNorm(emb)*enorm + RMSNorm(h_nextn)*hnorm -> concat[4, 4096]
    {
        HcNormParams np{2048, 4, 1, cfg.rms_eps};
        m4_.set_pipeline(p_mtp_eh_concat_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_emb_.gpu_addr);
        m4_.set_arg_addr(2, mtp_.enorm.buf.gpu_addr);
        m4_.set_arg_addr(3, h_src_addr);
        m4_.set_arg_addr(4, mtp_.hnorm.buf.gpu_addr);
        m4_.set_arg_addr(5, buf_mtp_eh_in_.gpu_addr);
        m4_.dispatch_tg(1, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        // eh_proj (Q4_K 4096 -> 2048) across 4 streams in 1 batched pass -> buf_mtp_h_ [4, 2048]
        GemvParams ep{mtp_.eh_proj.K, mtp_.eh_proj.N, 4, 0};
        m4_.set_pipeline(p_q4_k_t_[1]); // TM=4!
        m4_.set_arg_const(0, &ep, sizeof(ep));
        m4_.set_arg_addr(1, mtp_.eh_proj.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.eh_proj.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_mtp_eh_in_.gpu_addr);
        m4_.set_arg_addr(4, buf_mtp_h_.gpu_addr);
        m4_.dispatch_tg((mtp_.eh_proj.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();
    }

    auto encode_mtp_hc_pre = [&](const GpuRaw &nw, const GpuQ4_K &dw, const GpuQ4_K &uw, uint64_t xin, bool has_inj) {
        HcNormParams np{2048, 4, 1, cfg.rms_eps};
        m4_.set_pipeline(p_hc_rmsnorm_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, xin);
        m4_.set_arg_addr(2, nw.buf.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
        m4_.dispatch_tg(4, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        GemvParams dp{dw.K, dw.N, 1, 0};
        m4_.set_pipeline(p_q4_k_t_[0]);
        m4_.set_arg_const(0, &dp, sizeof(dp));
        m4_.set_arg_addr(1, dw.qs.gpu_addr);
        m4_.set_arg_addr(2, dw.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_norm_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_raw_.gpu_addr);
        m4_.dispatch_tg((dw.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        HcScaleParams sp{256, has_inj ? 260u : 256u, has_inj ? 1u : 0u, 0.25f};
        m4_.set_pipeline(p_hc_scale_silu_);
        m4_.set_arg_const(0, &sp, sizeof(sp));
        m4_.set_arg_addr(1, buf_hc_raw_.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_gate_in_.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
        m4_.dispatch_tg(1, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        GemvParams up{uw.K, uw.N, 1, 0};
        m4_.set_pipeline(p_q4_k_t_[0]);
        m4_.set_arg_const(0, &up, sizeof(up));
        m4_.set_arg_addr(1, uw.qs.gpu_addr);
        m4_.set_arg_addr(2, uw.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_gate_in_.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_gate_.gpu_addr);
        m4_.dispatch_tg((uw.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        m4_.set_pipeline(p_hc_pre_mix_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_hc_norm_.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_gate_.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
        m4_.dispatch_tg(8, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();
    };

    // 2. MTP Full Attention (Q4_K)
    encode_mtp_hc_pre(mtp_.hc_attn_norm, mtp_.hc_attn_down_inject, mtp_.hc_attn_up, buf_mtp_h_.gpu_addr, true);
    {
        m4_.set_pipeline(p_q4_k_t_[0]);
        GemvParams qp{mtp_.attn_q.K, mtp_.attn_q.N, 1, 0};
        m4_.set_arg_const(0, &qp, sizeof(qp));
        m4_.set_arg_addr(1, mtp_.attn_q.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.attn_q.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(4, buf_qkvz_.gpu_addr);
        m4_.dispatch_tg((mtp_.attn_q.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        GemvParams kp{mtp_.attn_k.K, mtp_.attn_k.N, 1, 0};
        m4_.set_arg_const(0, &kp, sizeof(kp));
        m4_.set_arg_addr(1, mtp_.attn_k.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.attn_k.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(4, buf_k_raw_.gpu_addr);
        m4_.dispatch_tg((mtp_.attn_k.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        GemvParams vp{mtp_.attn_v.K, mtp_.attn_v.N, 1, 0};
        m4_.set_arg_const(0, &vp, sizeof(vp));
        m4_.set_arg_addr(1, mtp_.attn_v.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.attn_v.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(4, buf_v_raw_.gpu_addr);
        m4_.dispatch_tg((mtp_.attn_v.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        AttnParams ap{1, mtp_pos, max_ctx_, 256, 16, 2, 64, cfg.rope_freq_base, cfg.rms_eps, 1.0f / 16.0f, 0, 0};
        m4_.set_pipeline(p_attn_qkv_rope_);
        m4_.set_arg_const(0, &ap, sizeof(ap));
        m4_.set_arg_addr(1, buf_qkvz_.gpu_addr);
        m4_.set_arg_addr(2, buf_k_raw_.gpu_addr);
        m4_.set_arg_addr(3, buf_v_raw_.gpu_addr);
        m4_.set_arg_addr(4, mtp_.attn_q_norm.buf.gpu_addr);
        m4_.set_arg_addr(5, mtp_.attn_k_norm.buf.gpu_addr);
        m4_.set_arg_addr(6, buf_q_ready_.gpu_addr);
        m4_.set_arg_addr(7, mtp_.k_cache.gpu_addr);
        m4_.set_arg_addr(8, mtp_.v_cache.gpu_addr);
        m4_.dispatch_tg(18, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        m4_.set_pipeline(p_flash_attn_);
        m4_.set_arg_const(0, &ap, sizeof(ap));
        m4_.set_arg_addr(1, buf_q_ready_.gpu_addr);
        m4_.set_arg_addr(2, buf_qkvz_.gpu_addr);
        m4_.set_arg_addr(3, mtp_.k_cache.gpu_addr);
        m4_.set_arg_addr(4, mtp_.v_cache.gpu_addr);
        m4_.set_arg_addr(5, buf_ssm_final_.gpu_addr);
        m4_.dispatch_tg(16, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        GemvParams aop{mtp_.attn_output.K, mtp_.attn_output.N, 1, 0};
        m4_.set_pipeline(p_q4_k_t_[0]);
        m4_.set_arg_const(0, &aop, sizeof(aop));
        m4_.set_arg_addr(1, mtp_.attn_output.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.attn_output.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_ssm_final_.gpu_addr);
        m4_.set_arg_addr(4, buf_branch_out_.gpu_addr);
        m4_.dispatch_tg((mtp_.attn_output.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        HcNormParams np{2048, 4, 1, cfg.rms_eps};
        m4_.set_pipeline(p_hc_post_add_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_branch_out_.gpu_addr);
        m4_.set_arg_addr(2, buf_mtp_h_.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
        m4_.set_arg_addr(4, buf_mtp_h_.gpu_addr); // in-place!
        m4_.dispatch_tg(8, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();
    }

    // 3. MTP MoE FFN (ALL Q4_K!)
    encode_mtp_hc_pre(mtp_.hc_ffn_norm, mtp_.hc_ffn_down_inject, mtp_.hc_ffn_up, buf_mtp_h_.gpu_addr, true);
    {
        RouterParams rp{2048, 256, 8, 1};
        m4_.set_pipeline(p_moe_router_);
        m4_.set_arg_const(0, &rp, sizeof(rp));
        m4_.set_arg_addr(1, mtp_.ffn_gate_inp.buf.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(3, buf_topk_i_.gpu_addr);
        m4_.set_arg_addr(4, buf_topk_w_.gpu_addr);
        m4_.dispatch_tg(1, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        GemvParams shp{2048, 512, 1, 0};
        m4_.set_pipeline(p_shexp_q4k_m1_);
        m4_.set_arg_const(0, &shp, sizeof(shp));
        m4_.set_arg_addr(1, mtp_.ffn_gate_shexp.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.ffn_gate_shexp.meta.gpu_addr);
        m4_.set_arg_addr(3, mtp_.ffn_up_shexp.qs.gpu_addr);
        m4_.set_arg_addr(4, mtp_.ffn_up_shexp.meta.gpu_addr);
        m4_.set_arg_addr(5, mtp_.ffn_gate_inp_shexp.buf.gpu_addr);
        m4_.set_arg_addr(6, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(7, buf_sh_hid_.gpu_addr);
        m4_.set_arg_addr(8, buf_sh_g_.gpu_addr);
        m4_.dispatch_tg(512 / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        MoeParams gup{2048, 512, 1, 8, 256, 4, 0, 0};
        m4_.set_pipeline(p_moe_gu_q4k_n1_);
        m4_.set_arg_const(0, &gup, sizeof(gup));
        m4_.set_arg_addr(1, mtp_.ffn_gate_exps.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.ffn_gate_exps.meta.gpu_addr);
        m4_.set_arg_addr(3, mtp_.ffn_up_exps.qs.gpu_addr);
        m4_.set_arg_addr(4, mtp_.ffn_up_exps.meta.gpu_addr);
        m4_.set_arg_addr(5, buf_topk_i_.gpu_addr);
        m4_.set_arg_addr(6, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(7, buf_moe_hid_.gpu_addr);
        m4_.dispatch_tg(512 / 4, 8, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        MoeParams dnp{512, 2048, 1, 8, 256, 8, 0, 0};
        m4_.set_pipeline(p_moe_dn_q4k_n1_);
        m4_.set_arg_const(0, &dnp, sizeof(dnp));
        m4_.set_arg_addr(1, mtp_.ffn_down_exps.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.ffn_down_exps.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_topk_i_.gpu_addr);
        m4_.set_arg_addr(4, buf_topk_w_.gpu_addr);
        m4_.set_arg_addr(5, buf_moe_hid_.gpu_addr);
        m4_.set_arg_addr(6, buf_moe_dw_.gpu_addr);
        m4_.dispatch_tg(2048 / 8, 8, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        GemvParams rdp{512, 2048, 1, 0};
        m4_.set_pipeline(p_moe_red_q4k_m1_);
        m4_.set_arg_const(0, &rdp, sizeof(rdp));
        m4_.set_arg_addr(1, mtp_.ffn_down_shexp.qs.gpu_addr);
        m4_.set_arg_addr(2, mtp_.ffn_down_shexp.meta.gpu_addr);
        m4_.set_arg_addr(3, buf_sh_hid_.gpu_addr);
        m4_.set_arg_addr(4, buf_sh_g_.gpu_addr);
        m4_.set_arg_addr(5, buf_moe_dw_.gpu_addr);
        m4_.set_arg_addr(6, buf_branch_out_.gpu_addr);
        m4_.dispatch_tg(2048 / 8, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        HcNormParams np{2048, 4, 1, cfg.rms_eps};
        m4_.set_pipeline(p_hc_post_add_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_branch_out_.gpu_addr);
        m4_.set_arg_addr(2, buf_mtp_h_.gpu_addr);
        m4_.set_arg_addr(3, buf_hc_inject_.gpu_addr);
        m4_.set_arg_addr(4, buf_mtp_h_.gpu_addr); // persists h_nextn-40 for multi-step k=2..3!
        m4_.dispatch_tg(8, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();
    }

    // 4. MTP Output HC Head -> Shortlist OR Full lm_head + GPU Argmax!
    encode_mtp_hc_pre(mtp_.hc_head_norm, mtp_.hc_head_down, mtp_.hc_head_up, buf_mtp_h_.gpu_addr, false);

    if (use_shortlist) {
        GemvParams lp{lm_head_.K, shortlist_size_, 1, 0};
        m4_.set_pipeline(p_q5_k_shortlist_);
        m4_.set_arg_const(0, &lp, sizeof(lp));
        m4_.set_arg_addr(1, lm_head_.qs.gpu_addr);
        m4_.set_arg_addr(2, lm_head_.qh.gpu_addr);
        m4_.set_arg_addr(3, lm_head_.meta.gpu_addr);
        m4_.set_arg_addr(4, buf_short_ids_.gpu_addr);
        m4_.set_arg_addr(5, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(6, buf_short_lg_.gpu_addr);
        m4_.dispatch_tg((shortlist_size_ + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        ArgmaxParams amp{shortlist_size_, 1, 256, 0};
        m4_.set_pipeline(p_argmax1_);
        m4_.set_arg_const(0, &amp, sizeof(amp));
        m4_.set_arg_addr(1, buf_short_lg_.gpu_addr);
        m4_.set_arg_addr(2, buf_am_pval_.gpu_addr);
        m4_.set_arg_addr(3, buf_am_pid_.gpu_addr);
        m4_.dispatch_tg(256, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        m4_.set_pipeline(p_argmax2_);
        m4_.set_arg_const(0, &amp, sizeof(amp));
        m4_.set_arg_addr(1, buf_am_pval_.gpu_addr);
        m4_.set_arg_addr(2, buf_am_pid_.gpu_addr);
        m4_.set_arg_addr(3, buf_am_oval_.gpu_addr);
        m4_.set_arg_addr(4, buf_am_oid_.gpu_addr);
        m4_.dispatch_tg(1, 1, 1, 256, 1, 1);
    } else {
        GemvParams lp{lm_head_.K, lm_head_.N, 1, 0};
        m4_.set_pipeline(p_q5_k_t_[0]);
        m4_.set_arg_const(0, &lp, sizeof(lp));
        m4_.set_arg_addr(1, lm_head_.qs.gpu_addr);
        m4_.set_arg_addr(2, lm_head_.qh.gpu_addr);
        m4_.set_arg_addr(3, lm_head_.meta.gpu_addr);
        m4_.set_arg_addr(4, buf_hc_mixed_.gpu_addr);
        m4_.set_arg_addr(5, buf_logits_.gpu_addr);
        m4_.dispatch_tg((lm_head_.N + 3) / 4, 1, 1, 32, 4, 1);
        m4_.barrier_dispatch();

        ArgmaxParams amp{cfg.n_vocab, 1, 256, 0};
        m4_.set_pipeline(p_argmax1_);
        m4_.set_arg_const(0, &amp, sizeof(amp));
        m4_.set_arg_addr(1, buf_logits_.gpu_addr);
        m4_.set_arg_addr(2, buf_am_pval_.gpu_addr);
        m4_.set_arg_addr(3, buf_am_pid_.gpu_addr);
        m4_.dispatch_tg(256, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();

        m4_.set_pipeline(p_argmax2_);
        m4_.set_arg_const(0, &amp, sizeof(amp));
        m4_.set_arg_addr(1, buf_am_pval_.gpu_addr);
        m4_.set_arg_addr(2, buf_am_pid_.gpu_addr);
        m4_.set_arg_addr(3, buf_am_oval_.gpu_addr);
        m4_.set_arg_addr(4, buf_am_oid_.gpu_addr);
        m4_.dispatch_tg(1, 1, 1, 256, 1, 1);
    }

    res.gpu_ms = m4_.end_and_wait_ms();
    int32_t raw_id = static_cast<const int32_t *>(buf_am_oid_.cpu_ptr)[0];
    res.top1_id    = use_shortlist ? static_cast<const int32_t *>(buf_short_ids_.cpu_ptr)[raw_id] : raw_id;
    res.top1_logit = static_cast<const float *>(buf_am_oval_.cpu_ptr)[0];
    auto wall1 = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    return res;
}

SpecStats Qwen4Engine::generate_greedy(const std::vector<int32_t> &prompt_tokens,
                                       uint32_t max_new_tokens,
                                       int spec_mode,
                                       uint32_t mtp_k,
                                       uint32_t sam_k) {
    SamplerParams sp{};
    sp.temperature = 0.0f;
    return generate_stream(prompt_tokens, max_new_tokens, sp, spec_mode, mtp_k, sam_k, nullptr);
}

SpecStats Qwen4Engine::generate_stream(const std::vector<int32_t> &prompt_tokens,
                                       uint32_t max_new_tokens,
                                       const SamplerParams &sp,
                                       int spec_mode,
                                       uint32_t mtp_k,
                                       uint32_t sam_k,
                                       const std::function<bool(int32_t)> &on_token) {
    SpecStats st{};
    if (prompt_tokens.empty() || max_new_tokens == 0) return st;
    reset_state();
    build_shortlist(prompt_tokens);
    sam_.extend_batch(prompt_tokens.data(), prompt_tokens.size());

    LosslessSampler sampler(sp);
    const bool greedy = sampler.is_greedy();
    const uint32_t n_vocab = gguf_.config().n_vocab;

    // Clamp prompt if it exceeds max_ctx_ - 8
    const size_t max_prompt = (max_ctx_ > 16) ? (max_ctx_ - 16) : max_ctx_;
    const size_t p_start = (prompt_tokens.size() > max_prompt) ? (prompt_tokens.size() - max_prompt) : 0;
    const size_t p_len = prompt_tokens.size() - p_start;

    // 1. Prefill prompt in chunks of up to max_batch_ (128) using FP32 Hardware-MMA GEMM + Chunk-16 MoE!
    auto pf0 = std::chrono::steady_clock::now();
    StepResult last_r{};
    size_t idx = 0;
    uint32_t last_chunk = 1;
    while (idx < p_len) {
        uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(max_batch_, p_len - idx));
        bool is_last = (idx + chunk == p_len);
        last_r = forward(prompt_tokens.data() + p_start + idx, chunk, is_last, nullptr, false, true /* only_last_logit */);
        last_chunk = chunk;
        idx += chunk;
    }
    auto pf1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(pf1 - pf0).count();

    int32_t cur_tok = greedy
        ? last_r.top1_id
        : sampler.sample(static_cast<const float *>(buf_logits_.cpu_ptr), n_vocab);
    uint32_t last_h_row = last_chunk - 1;

    const int32_t eos_id = static_cast<int32_t>(gguf_.config().eos_token_id);
    const int32_t im_end = tokenizer_.im_end_id();
    auto is_stop = [&](int32_t t) { return t == eos_id || t == im_end; };

    st.generated.push_back(cur_tok);
    sam_.extend(cur_tok);
    if (on_token && !on_token(cur_tok)) return st;
    if (max_new_tokens <= 1 || is_stop(cur_tok)) return st;

    // 2. Decode loop (100% mathematically lossless for BOTH greedy AND stochastic sampling!)
    auto dec0 = std::chrono::steady_clock::now();
    std::vector<int32_t> full_ctx(prompt_tokens.begin() + static_cast<ptrdiff_t>(p_start), prompt_tokens.end());
    full_ctx.push_back(cur_tok);

    while (st.generated.size() < max_new_tokens && !is_stop(cur_tok) && pos_ + 10 < max_ctx_) {
        if (spec_mode == 0) {
            StepResult r = forward(&cur_tok, 1, true, nullptr, false);
            st.target_steps++;
            st.verify_gpu_ms += r.gpu_ms;
            st.ple_ms += r.ple_ms;
            cur_tok = greedy
                ? r.top1_id
                : sampler.sample(static_cast<const float *>(buf_logits_.cpu_ptr), n_vocab);
            st.generated.push_back(cur_tok);
            full_ctx.push_back(cur_tok);
            if (on_token && !on_token(cur_tok)) break;
            continue;
        }

        // Draft phase: Hybrid SAM (mode==2) + Multi-Step MTP (mode==1 or SAM fallback)
        std::vector<int32_t> drafts;
        uint32_t remain = max_new_tokens - static_cast<uint32_t>(st.generated.size());
        auto dr0 = std::chrono::steady_clock::now();

        if (spec_mode == 2) {
            size_t got = sam_.draft(full_ctx, std::min<size_t>(sam_k, std::min<size_t>(7, remain - 1)), drafts, 3, 32);
            if (got > 0) st.sam_draft_steps++;
        }
        if (drafts.empty() && mtp_.loaded && mtp_k > 0 && remain > 1) {
            uint32_t k = std::min<uint32_t>(mtp_k, std::min<uint32_t>(7, remain - 1));
            int32_t m_tok = cur_tok;
            for (uint32_t d = 0; d < k; ++d) {
                StepResult mr = mtp_step(m_tok, d, (d == 0), last_h_row, true /* shortlist */);
                drafts.push_back(mr.top1_id);
                m_tok = mr.top1_id;
            }
            st.mtp_draft_steps++;
        }
        auto dr1 = std::chrono::steady_clock::now();
        st.draft_ms += std::chrono::duration<double, std::milli>(dr1 - dr0).count();

        if (drafts.empty()) {
            StepResult r = forward(&cur_tok, 1, true, nullptr, false);
            st.target_steps++;
            st.verify_gpu_ms += r.gpu_ms;
            st.ple_ms += r.ple_ms;
            cur_tok = greedy
                ? r.top1_id
                : sampler.sample(static_cast<const float *>(buf_logits_.cpu_ptr), n_vocab);
            last_h_row = 0;
            st.generated.push_back(cur_tok);
            full_ctx.push_back(cur_tok);
            sam_.extend(cur_tok);
            if (on_token && !on_token(cur_tok)) break;
            continue;
        }

        // Verify batch: [cur_tok, drafts[0], ..., drafts[k-1]] -> M = k + 1 tokens in ONE forward pass!
        std::vector<int32_t> batch;
        batch.reserve(1 + drafts.size());
        batch.push_back(cur_tok);
        for (int32_t d : drafts) batch.push_back(d);
        const uint32_t M = static_cast<uint32_t>(batch.size());
        const uint32_t pos0 = pos_;

        StepResult vr = forward(batch.data(), M, true, nullptr, true /* save_for_rollback */);
        st.target_steps++;
        st.total_drafted += static_cast<uint32_t>(drafts.size());
        st.verify_gpu_ms += vr.gpu_ms;
        st.ple_ms += vr.ple_ms;

        // Exact lossless verification (GPU argmax fast path for greedy; exact Leviathan rejection for stochastic!)
        uint32_t n_acc = 0;
        int32_t next_tok = 0;
        if (greedy) {
            const int32_t *target_top1 = static_cast<const int32_t *>(buf_am_oid_.cpu_ptr);
            while (n_acc < drafts.size() && target_top1[n_acc] == drafts[n_acc]) {
                ++n_acc;
            }
            next_tok = target_top1[n_acc];
        } else {
            const float *all_lg = static_cast<const float *>(buf_logits_.cpu_ptr);
            bool rejected = false;
            for (uint32_t i = 0; i < drafts.size(); ++i) {
                const float *row_lg = all_lg + static_cast<size_t>(i) * n_vocab;
                auto [acc_ok, corr_tok] = sampler.verify_draft_token(row_lg, n_vocab, drafts[i]);
                if (acc_ok) {
                    ++n_acc;
                } else {
                    next_tok = corr_tok;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                // All drafts accepted -> sample exact bonus token from logits[n_acc]!
                next_tok = sampler.sample(all_lg + static_cast<size_t>(n_acc) * n_vocab, n_vocab);
            }
        }
        st.total_accepted += n_acc;

        // Commit exact accepted prefix (n_keep = n_acc + 1) and rewind rejected tail!
        const uint32_t n_keep = n_acc + 1;
        st.rollback_ms += commit_spec_prefix(n_keep, M, pos0);
        last_h_row = n_acc;
        mtp_pos_ += n_keep;

        bool keep_going = true;
        for (uint32_t i = 0; i < n_acc && st.generated.size() < max_new_tokens; ++i) {
            st.generated.push_back(drafts[i]);
            full_ctx.push_back(drafts[i]);
            sam_.extend(drafts[i]);
            if (on_token && !on_token(drafts[i])) { keep_going = false; break; }
            if (is_stop(drafts[i])) { cur_tok = drafts[i]; keep_going = false; break; }
        }
        if (!keep_going) break;

        cur_tok = next_tok;
        if (st.generated.size() < max_new_tokens) {
            st.generated.push_back(cur_tok);
            full_ctx.push_back(cur_tok);
            sam_.extend(cur_tok);
            if (on_token && !on_token(cur_tok)) break;
        }
    }

    auto dec1 = std::chrono::steady_clock::now();
    st.decode_wall_ms = std::chrono::duration<double, std::milli>(dec1 - dec0).count();
    return st;
}

bool Qwen4Engine::verify_against_golden(const std::string &golden_dir) {
    std::printf("\n=== Golden Parity Verification vs llama.cpp (%s) ===\n", golden_dir.c_str());
    const auto &cfg = gguf_.config();

    // Step 0: tok=9419 ("Hello"), check layer-by-layer checkpoints!
    reset_state();
    int32_t tok0 = 9419;
    float *emb_ptr = static_cast<float *>(buf_emb_.cpu_ptr);
    float *ple_ptr = static_cast<float *>(buf_ple_emb_.cpu_ptr);
    dequant_iq4_nl_row(*token_embd_td_, tok0, emb_ptr);
    ple_.fetch_sync(cfg.ple_eos_token_id, cfg.ple_eos_token_id, tok0, ple_ptr);
    compare_vec("step0 model.input_embed", emb_ptr, load_f32_file(golden_dir + "/model.input_embed.f32"));
    compare_vec("step0 ple_embd",          ple_ptr, load_f32_file(golden_dir + "/ple_embd.f32"));

    auto run_until = [&](uint32_t stop_L, const char *label, const std::string &fname) {
        reset_state();
        dequant_iq4_nl_row(*token_embd_td_, tok0, emb_ptr);
        ple_.fetch_sync(cfg.ple_eos_token_id, cfg.ple_eos_token_id, tok0, ple_ptr);
        m4_.begin_frame();
        HcNormParams np{2048, 4, 1, cfg.rms_eps};
        m4_.set_pipeline(p_hc_init_);
        m4_.set_arg_const(0, &np, sizeof(np));
        m4_.set_arg_addr(1, buf_emb_.gpu_addr);
        m4_.set_arg_addr(2, buf_hc_a_.gpu_addr);
        m4_.dispatch_tg(8, 1, 1, 256, 1, 1);
        m4_.barrier_dispatch();
        for (uint32_t L = 0; L <= stop_L; ++L) encode_layer(L, 1, 0, false);
        m4_.end_and_wait_ms();
        compare_vec(label, static_cast<const float *>(buf_hc_a_.cpu_ptr), load_f32_file(golden_dir + "/" + fname));
    };

    run_until(0,  "step0 l_last-0 (SSM)",  "l_last-0.f32");
    run_until(1,  "step0 l_last-1 (PLE)",  "l_last-1.f32");
    run_until(3,  "step0 l_last-3 (Attn)", "l_last-3.f32");
    run_until(39, "step0 l_last-39",       "l_last-39.f32");

    // Full step 0 + blk.40 MTP golden verification!
    reset_state();
    std::vector<float> lg0, lg1;
    StepResult r0 = forward(&tok0, 1, true, &lg0, false);
    compare_vec("step0 result_norm",   static_cast<const float *>(buf_hc_mixed_.cpu_ptr), load_f32_file(golden_dir + "/result_norm.f32"));
    compare_vec("step0 result_output", lg0.data(), load_f32_file(golden_dir + "/result_output.f32"));
    std::printf("  Step 0 (tok=9419): top1=%d (golden=11), logit=%.4f (golden=14.8057) | GPU=%.2f ms (%.2f t/s)\n",
                r0.top1_id, r0.top1_logit, r0.gpu_ms, 1000.0 / r0.gpu_ms);

    bool mtp_ok = true;
    if (mtp_.loaded) {
        StepResult mr_full  = mtp_step(11, 0, true, 0, false /* full vocab */);
        StepResult mr_short = mtp_step(11, 0, true, 0, true  /* 16K shortlist */);
        mtp_ok = (mr_full.top1_id == 353) && (mr_short.top1_id == 353);
        std::printf("  [%s] blk.40 MTP (9419->11): full top1=%d (logit=%.4f, %.2f ms) | shortlist16K top1=%d (logit=%.4f, %.2f ms) | golden=353 (15.5446)\n",
                    mtp_ok ? "PASS" : "DIFF",
                    mr_full.top1_id, mr_full.top1_logit, mr_full.gpu_ms,
                    mr_short.top1_id, mr_short.top1_logit, mr_short.gpu_ms);
    }

    int32_t tok1 = 1814;
    StepResult r1 = forward(&tok1, 1, true, &lg1, false);
    compare_vec("step1 ple_embd",      static_cast<const float *>(buf_ple_emb_.cpu_ptr),  load_f32_file(golden_dir + "/step1_ple_embd.f32"));
    compare_vec("step1 result_norm",   static_cast<const float *>(buf_hc_mixed_.cpu_ptr), load_f32_file(golden_dir + "/step1_result_norm.f32"));
    compare_vec("step1 result_output", lg1.data(), load_f32_file(golden_dir + "/step1_result_output.f32"));
    std::printf("  Step 1 (tok=1814): top1=%d (golden=0),  logit=%.4f (golden=17.1344) | GPU=%.2f ms (%.2f t/s)\n",
                r1.top1_id, r1.top1_logit, r1.gpu_ms, 1000.0 / r1.gpu_ms);

    // Greedy continuation: golden = [0, 198, 13536, 310, 19202]
    const int32_t golden_seq[5] = {0, 198, 13536, 310, 19202};
    int32_t cur = r1.top1_id;
    bool seq_ok = (r0.top1_id == 11) && (cur == golden_seq[0]);
    std::printf("  Greedy continuation: %d", cur);
    for (int g = 1; g < 5; ++g) {
        StepResult rg = forward(&cur, 1, true, nullptr, false);
        cur = rg.top1_id;
        std::printf(" -> %d (%.3f, %.2fms)", cur, rg.top1_logit, rg.gpu_ms);
        if (cur != golden_seq[g]) seq_ok = false;
    }
    std::printf("\n  Golden expected:     0 -> 198 -> 13536 -> 310 -> 19202\n");

    // 100% Lossless Speculative Parity Check:
    // First check exact batch M=4 vs 4x sequential M=1 logit equality!
    {
        const int32_t seq4[4] = {9419, 1814, 0, 198};
        reset_state();
        std::vector<float> seq_lg[4];
        for (int i = 0; i < 4; ++i) forward(&seq4[i], 1, true, &seq_lg[i], false);

        reset_state();
        forward(seq4, 4, true, nullptr, true);
        const float *blg = static_cast<const float *>(buf_logits_.cpu_ptr);
        for (int i = 0; i < 4; ++i) {
            double mx = 0.0;
            for (uint32_t v = 0; v < cfg.n_vocab; ++v) {
                mx = std::max(mx, std::fabs((double)blg[(size_t)i * cfg.n_vocab + v] - (double)seq_lg[i][v]));
            }
            std::printf("  [BATCH4 vs SEQ1] tok %d: max_logit_diff=%.4e (batch_top1=%d)\n",
                        i, mx, static_cast<const int32_t *>(buf_am_oid_.cpu_ptr)[i]);
        }
        // Also test commit_spec_prefix(2, 4, 0) + step 2 (tok=0) vs seq_lg[2]!
        commit_spec_prefix(2, 4, 0);
        std::vector<float> rb_lg2;
        forward(&seq4[2], 1, true, &rb_lg2, false);
        double mx_rb = 0.0;
        for (uint32_t v = 0; v < cfg.n_vocab; ++v) {
            mx_rb = std::max(mx_rb, std::fabs((double)rb_lg2[v] - (double)seq_lg[2][v]));
        }
        std::printf("  [ROLLBACK 2/4 -> tok2] max_logit_diff=%.4e\n", mx_rb);
    }

    const std::vector<int32_t> p = {9419, 1814};
    auto base48 = generate_greedy(p, 48, 0 /* pure n=1 */);
    auto spec48 = generate_greedy(p, 48, 2 /* hybrid SAM+MTP */, 3, 7);
    int mismatches = 0;
    for (size_t i = 0; i < std::min(base48.generated.size(), spec48.generated.size()); ++i) {
        if (base48.generated[i] != spec48.generated[i]) {
            if (mismatches < 5) std::printf("    mismatch @%zu: base=%d spec=%d\n", i, base48.generated[i], spec48.generated[i]);
            ++mismatches;
        }
    }
    bool spec_ok = (mismatches == 0 && base48.generated.size() == spec48.generated.size());
    std::printf("  [%s] 48-token Lossless Spec Parity (n=1 vs Hybrid SAM+MTP): %d/%zu mismatches | n=1: %.2f t/s -> Spec: %.2f t/s (acc=%.1f%%, avg_tok/step=%.2f)\n",
                spec_ok ? "PASS" : "DIFF", mismatches, base48.generated.size(),
                (base48.generated.size() - 1) * 1000.0 / base48.decode_wall_ms,
                (spec48.generated.size() - 1) * 1000.0 / spec48.decode_wall_ms,
                spec48.total_drafted ? 100.0 * spec48.total_accepted / spec48.total_drafted : 0.0,
                spec48.target_steps ? static_cast<double>(spec48.generated.size() - 1) / spec48.target_steps : 0.0);

    bool all_ok = seq_ok && mtp_ok && spec_ok;
    std::printf("  OVERALL ENGINE PARITY: %s\n", all_ok ? "100% EXACT MATCH!" : "MISMATCH");
    return all_ok;
}

} // namespace q4
