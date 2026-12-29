#pragma once
#include "gguf.hpp"
#include "metal4_ctx.hpp"
#include "ple_prefetch.hpp"
#include "repacker.hpp"
#include "sam_drafter.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4 {

struct GpuQ8_0   { M4Buffer qs, d; uint32_t K = 0, N = 0; };
struct GpuQ4_K   { M4Buffer qs, meta; uint32_t K = 0, N = 0; };
struct GpuQ5_K   { M4Buffer qs, qh, meta; uint32_t K = 0, N = 0; };
struct GpuQ6_K   { M4Buffer ql, qh, scales, d; uint32_t K = 0, N = 0; };
struct GpuIQ3XXS { M4Buffer qs, gas, d; uint32_t K = 0, N = 0, E = 0; };
struct GpuIQ3S   { M4Buffer qs, signs, qh, scales, d; uint32_t K = 0, N = 0, E = 0; };
struct GpuIQ2S   { M4Buffer qs, signs, qh, scales, d; uint32_t K = 0, N = 0, E = 0; };
struct GpuRaw    { M4Buffer buf; uint32_t K = 0, N = 0; }; // BF16 / F32 / F16

struct LayerWeights {
    bool is_full_attn = false;
    bool has_ple = false;

    // Attention / SSM HC
    GpuRaw  hc_attn_norm;         // F32 [8192]
    GpuQ8_0 hc_attn_down_inject;  // Q8_0 [8192, 260]
    GpuQ6_K hc_attn_up;           // Q6_K [256, 8192]

    // Layer 1 PLE weights
    GpuRaw ple_value;             // BF16 [2048, 2048]
    GpuRaw ple_key;               // BF16 [2048, 8192]
    GpuRaw ple_norm_key;          // F32 [8192]
    GpuRaw ple_norm_query;        // F32 [8192]
    GpuRaw ple_norm_conv;         // F32 [8192]
    GpuRaw ple_conv1d;            // F16 [4, 8192]

    // Gated DeltaNet SSM weights (30 layers)
    GpuQ4_K attn_qkv_gate;        // Q4_K [2048, 12288]
    GpuRaw  ssm_conv1d;           // F32 [4, 8192]
    GpuQ8_0 ssm_beta_alpha;       // Q8_0 [2048, 64]
    GpuRaw  ssm_dt_bias;          // F32 [32]
    GpuRaw  ssm_a;                // F32 [32]
    GpuRaw  ssm_norm;             // F32 [128]
    GpuQ6_K ssm_out;              // Q6_K [4096, 2048]

    // Full Attention weights (10 layers)
    GpuQ8_0 attn_q;               // Q8_0 [2048, 8192]
    GpuQ8_0 attn_k;               // Q8_0 [2048, 512]
    GpuQ8_0 attn_v;               // Q8_0 [2048, 512]
    GpuRaw  attn_q_norm;          // F32 [256]
    GpuRaw  attn_k_norm;          // F32 [256]
    GpuQ8_0 attn_output;          // Q8_0 [4096, 2048]
    // QSA Lightning Indexer (Full Attention layers only, ~2.5 MB/layer!)
    GpuRaw  idx_k_proj;           // BF16 [2048, 128]
    GpuRaw  idx_q_proj;           // BF16 [2048, 512]
    GpuRaw  idx_k_norm;           // F32  [128]
    GpuRaw  idx_q_norm;           // F32  [128]

    // FFN HC
    GpuRaw  hc_ffn_norm;          // F32 [8192]
    GpuQ8_0 hc_ffn_down_inject;   // Q8_0 [8192, 260]
    GpuQ6_K hc_ffn_up;            // Q6_K [256, 8192]

    // MoE Router + Experts + Shared Expert
    GpuRaw  ffn_gate_inp;         // F32 [2048, 256]
    GpuRaw  ffn_gate_inp_shexp;   // F32 [2048]
    GpuQ5_K ffn_gate_shexp;       // Q5_K [2048, 512]
    GpuQ5_K ffn_up_shexp;         // Q5_K [2048, 512]
    GpuQ5_K ffn_down_shexp;       // Q5_K [512, 2048]

    GGMLType gate_up_type = GGMLType::IQ3_XXS;
    GGMLType down_type    = GGMLType::IQ3_XXS;
    GpuIQ3XXS gate_xxs, up_xxs, down_xxs;
    GpuIQ2S   gate_iq2s, up_iq2s;
    GpuIQ3S   down_iq3s;
};

struct MtpWeights {
    bool loaded = false;
    GpuRaw  enorm;               // F32 [2048]
    GpuRaw  hnorm;               // F32 [8192]
    GpuQ4_K eh_proj;             // Q4_K [4096, 2048]
    GpuRaw  hc_attn_norm;        // F32 [8192]
    GpuQ4_K hc_attn_down_inject; // Q4_K [8192, 260]
    GpuQ4_K hc_attn_up;          // Q4_K [256, 8192]
    GpuQ4_K attn_q;              // Q4_K [2048, 8192]
    GpuQ4_K attn_k;              // Q4_K [2048, 512]
    GpuQ4_K attn_v;              // Q4_K [2048, 512]
    GpuRaw  attn_q_norm;         // F32 [256]
    GpuRaw  attn_k_norm;         // F32 [256]
    GpuQ4_K attn_output;         // Q4_K [4096, 2048]
    GpuRaw  hc_ffn_norm;         // F32 [8192]
    GpuQ4_K hc_ffn_down_inject;  // Q4_K [8192, 260]
    GpuQ4_K hc_ffn_up;           // Q4_K [256, 8192]
    GpuRaw  ffn_gate_inp;        // F32 [2048, 256]
    GpuRaw  ffn_gate_inp_shexp;  // F32 [2048]
    GpuQ4_K ffn_gate_shexp;      // Q4_K [2048, 512]
    GpuQ4_K ffn_up_shexp;        // Q4_K [2048, 512]
    GpuQ4_K ffn_down_shexp;      // Q4_K [512, 2048]
    GpuQ4_K ffn_gate_exps;       // Q4_K [2048, 512, 256]
    GpuQ4_K ffn_up_exps;         // Q4_K [2048, 512, 256]
    GpuQ4_K ffn_down_exps;       // Q4_K [512, 2048, 256]
    GpuRaw  hc_head_norm;        // F32 [8192]
    GpuQ4_K hc_head_down;        // Q4_K [8192, 256]
    GpuQ4_K hc_head_up;          // Q4_K [256, 8192]
    M4Buffer k_cache;            // F16 [max_ctx, 2, 256]
    M4Buffer v_cache;            // F16 [max_ctx, 2, 256]
};

struct LayerState {
    // SSM state (30 layers) with ping-pong + lightweight replay buffers for lossless speculative rollback!
    M4Buffer ssm_conv_state;      // F32 [3, 8192]
    M4Buffer ssm_conv_snaps;      // F32 [max_batch, 3, 8192]
    M4Buffer ssm_rec_state[2];    // F32 [32, 128, 128] x 2 (ping-pong banks!)
    M4Buffer ssm_replay_qkv;      // F32 [max_batch, 8192]
    M4Buffer ssm_replay_gate;     // F32 [max_batch, 32]
    M4Buffer ssm_replay_beta;     // F32 [max_batch, 32]
    // PLE conv state (Layer 1 only)
    M4Buffer ple_conv_state;      // F32 [9, 8192]
    M4Buffer ple_conv_snaps;      // F32 [max_batch, 9, 8192]
    // Full Attention KV cache + QSA Lightning Indexer K cache (10 layers)
    M4Buffer k_cache;             // F16 [max_ctx, 2, 256]
    M4Buffer v_cache;             // F16 [max_ctx, 2, 256]
    M4Buffer idx_k_raw;           // F16 [max_ctx, 128]
    M4Buffer idx_k_pool;          // F16 [max_ctx / 4, 128]
};

struct StepResult {
    int32_t top1_id = 0;
    float   top1_logit = 0.0f;
    double  gpu_ms = 0.0;
    double  ple_ms = 0.0;
    double  total_ms = 0.0;
};

struct SpecStats {
    std::vector<int32_t> generated;
    uint32_t target_steps = 0;
    uint32_t total_drafted = 0;
    uint32_t total_accepted = 0;
    uint32_t sam_draft_steps = 0;
    uint32_t mtp_draft_steps = 0;
    double   prefill_ms = 0.0;
    double   decode_wall_ms = 0.0;
    double   draft_ms = 0.0;
    double   verify_gpu_ms = 0.0;
    double   rollback_ms = 0.0;
    double   ple_ms = 0.0;
};

class Qwen4Engine {
public:
    bool init(const std::string &shard1_path,
              const std::string &shard2_ple_path,
              const std::string &shader_dir,
              uint32_t max_ctx = 4096,
              uint32_t max_batch = 64);

    void reset_state();

    // Runs M tokens through all 40 layers + output_hc + lm_head (single Metal 4 frame!)
    // When save_for_rollback=true, writes SSM/conv snapshots (requires M <= 8).
    // When only_last_logit=true (prefill), evaluates output_hc + lm_head ONLY on token M-1!
    StepResult forward(const int32_t *tokens, uint32_t n_tokens,
                       bool compute_logits = true,
                       std::vector<float> *out_logits = nullptr,
                       bool save_for_rollback = false,
                       bool only_last_logit = false);

    // Commits the first `n_keep` tokens (1 <= n_keep <= last_M) of a speculative verify batch.
    // Rewinds KV pos, conv states, PLE conv state, and replays GDN state if n_keep < last_M.
    double commit_spec_prefix(uint32_t n_keep, uint32_t last_M, uint32_t pos0);

    // Single-step blk.40 MTP draft from h_nextn_row_idx in buf_hc_a_ (or buf_mtp_h_)
    // Uses Shortlist lm_head (16384 vocab -> ~0.25 ms) if use_shortlist=true, else full 248320 vocab.
    StepResult mtp_step(int32_t tok_id, uint32_t mtp_pos, bool from_target_h,
                        uint32_t target_h_idx, bool use_shortlist);

    // Full 100% lossless generation (greedy OR stochastic temp/top_p/top_k/min_p with Leviathan rejection!)
    //   mode=0: pure n=1 (no speculation)
    //   mode=1: Multi-step MTP (k=mtp_k, shortlist)
    //   mode=2: Hybrid Repo-SAM (up to sam_k) + Multi-step MTP (mtp_k, shortlist)
    // Optional callback `on_token(tok_id)` returns false to stop generation early (e.g. client disconnect).
    SpecStats generate_stream(const std::vector<int32_t> &prompt_tokens,
                              uint32_t max_new_tokens,
                              const SamplerParams &sp,
                              int spec_mode = 2,
                              uint32_t mtp_k = 2,
                              uint32_t sam_k = 7,
                              const std::function<bool(int32_t)> &on_token = nullptr);

    SpecStats generate_greedy(const std::vector<int32_t> &prompt_tokens,
                              uint32_t max_new_tokens,
                              int spec_mode,
                              uint32_t mtp_k = 3,
                              uint32_t sam_k = 7);

    // Verification helper: compares Layer 0, 1, 3, 39, result_norm, result_output + blk.40 MTP!
    bool verify_against_golden(const std::string &golden_dir);

    const Qwen4Config    &config() const { return gguf_.config(); }
    const Qwen4Tokenizer &tokenizer() const { return tokenizer_; }
    uint32_t cur_pos() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }

private:
    GpuQ8_0   upload_q8_0(const std::string &name);
    GpuQ4_K   upload_q4_k(const std::string &name);
    GpuQ5_K   upload_q5_k(const std::string &name);
    GpuQ6_K   upload_q6_k(const std::string &name);
    GpuIQ3XXS upload_iq3_xxs(const std::string &name);
    GpuIQ3S   upload_iq3_s(const std::string &name);
    GpuIQ2S   upload_iq2_s(const std::string &name);
    GpuRaw    upload_raw(const std::string &name);
    void      advise_dontneed(const TensorDesc *td);
    void      build_shortlist(const std::vector<int32_t> &ctx_tokens);

    void encode_hc_pre(const GpuRaw &norm_w, const GpuQ8_0 &down_w, const GpuQ6_K &up_w,
                       uint64_t x_in, uint32_t M);
    void encode_layer(uint32_t L, uint32_t M, uint32_t pos0, bool save_for_rollback);

    GGUFModel      gguf_;
    Qwen4Tokenizer tokenizer_;
    PLEPrefetcher  ple_;
    Metal4Context m4_;
    SuffixAutomatonDrafter sam_;

    const TensorDesc *token_embd_td_ = nullptr;
    uint32_t max_ctx_ = 4096;
    uint32_t max_batch_ = 16;
    uint32_t pos_ = 0;
    uint32_t mtp_pos_ = 0;
    int      ssm_bank_ = 0; // ping-pong bank (0 or 1)
    std::vector<int32_t> token_history_;

    std::vector<LayerWeights> layers_;
    std::vector<LayerState>   states_;
    MtpWeights                mtp_;

    // Output HC + lm_head
    GpuRaw  out_hc_norm_;
    GpuQ8_0 out_hc_down_;
    GpuQ8_0 out_hc_up_;
    GpuQ5_K lm_head_;

    // Reusable activation scratch buffers (zero per-step allocations!)
    M4Buffer buf_emb_;         // [M, 2048]
    M4Buffer buf_ple_emb_;     // [M, 2048]
    M4Buffer buf_hc_a_;        // [M, 4, 2048]
    M4Buffer buf_hc_b_;        // [M, 4, 2048]
    M4Buffer buf_hc_norm_;     // [M, 4, 2048]
    M4Buffer buf_hc_raw_;      // [M, 260]
    M4Buffer buf_hc_gate_in_;  // [M, 256]
    M4Buffer buf_hc_gate_;     // [M, 4, 2048]
    M4Buffer buf_hc_inject_;   // [M, 4]
    M4Buffer buf_hc_mixed_;    // [M, 2048]

    // PLE scratch
    M4Buffer buf_ple_v_;       // [M, 2048]
    M4Buffer buf_ple_k_;       // [M, 8192]
    M4Buffer buf_ple_gated_;   // [M, 8192]
    M4Buffer buf_ple_convin_;  // [M, 8192]

    // SSM / Attention scratch
    M4Buffer buf_qkvz_;        // [M, 12288] (also holds Qcur_full [M, 8192] on Full Attn layers!)
    M4Buffer buf_qkv_silu_;    // [M, 8192]
    M4Buffer buf_ba_;          // [M, 64]
    M4Buffer buf_beta_;        // [M, 32]
    M4Buffer buf_gate_;        // [M, 32]
    M4Buffer buf_ssm_attn_;    // [M, 4096]
    M4Buffer buf_ssm_final_;   // [M, 4096]
    M4Buffer buf_k_raw_;       // [M, 512]
    M4Buffer buf_v_raw_;       // [M, 512]
    M4Buffer buf_q_ready_;     // [M, 4096]
    M4Buffer buf_branch_out_;  // [M, 2048]
    // QSA Lightning Indexer scratch
    M4Buffer buf_idx_k_raw_;   // [M, 128] float
    M4Buffer buf_idx_q_raw_;   // [M, 512] float
    M4Buffer buf_idx_q_;       // [M, 512] float
    M4Buffer buf_qsa_scores_;  // [M, max_ctx/4] float
    M4Buffer buf_qsa_blks_;    // [M, 512] int32
    M4Buffer buf_qsa_nsel_;    // [M] uint32

    // MoE scratch
    M4Buffer buf_topk_i_;      // [M, 8] int32
    M4Buffer buf_topk_w_;      // [M, 8] float
    M4Buffer buf_chunks_;      // [M * 8] ExpertChunk (16B each)
    M4Buffer buf_gpairs_;      // [M * 8] uint32
    M4Buffer buf_indir_;       // [2] IndirectArgs (32B)
    M4Buffer buf_moe_hid_;     // [M * 8, 512]
    M4Buffer buf_moe_dw_;      // [M * 8, 2048]
    M4Buffer buf_sh_hid_;      // [M, 512]
    M4Buffer buf_sh_tmp_g_;    // [M, 512] (prefill GEMM shared expert gate)
    M4Buffer buf_sh_tmp_u_;    // [M, 512] (prefill GEMM shared expert up)
    M4Buffer buf_sh_tmp_d_;    // [M, 2048] (prefill GEMM shared expert down)
    M4Buffer buf_sh_g_;        // [M]
    M4Buffer buf_logits_;      // [8, 248320] (max 8 speculative logits; prefill only computes last 1!)
    M4Buffer buf_am_pval_;     // [8, 256] float
    M4Buffer buf_am_pid_;      // [8, 256] int32
    M4Buffer buf_am_oval_;     // [8] float
    M4Buffer buf_am_oid_;      // [8] int32

    // MTP + Shortlist scratch
    M4Buffer buf_mtp_eh_in_;   // [4, 4096] float
    M4Buffer buf_mtp_h_;       // [4, 2048] float (persists h_nextn-40 across multi-step MTP!)
    M4Buffer buf_short_ids_;   // [16384] int32
    M4Buffer buf_short_lg_;    // [16384] float
    uint32_t shortlist_size_ = 0;

    // Cached Metal 4 PSOs (index 0=m1, 1=m4, 2=m8 for zero-spill compile-time TM!)
    M4Pipeline p_q8_0_, p_q4_k_, p_q5_k_, p_q6_k_, p_bf16_;
    M4Pipeline p_q8_0_t_[3], p_q4_k_t_[3], p_q5_k_t_[3], p_q6_k_t_[3];
    M4Pipeline p_shexp_gu_t_[3], p_moe_red_shexp_t_[3];
    // Hardware Matrix-Unit (simdgroup_float8x8) Prefill GEMM + Chunk-8 MoE PSOs (M > 8)
    M4Pipeline p_pf_q8_0_, p_pf_q4_k_, p_pf_q5_k_, p_pf_q6_k_, p_pf_bf16_;
    M4Pipeline p_pf_shexp_sw_, p_pf_moe_red_;
    M4Pipeline p_moe_chunks_c8_, p_moe_gu_xxs_c8_, p_moe_gu_iq2s_c8_, p_moe_dn_xxs_c8_, p_moe_dn_iq3s_c8_;
    M4Pipeline p_hc_init_, p_hc_rmsnorm_, p_hc_scale_silu_, p_hc_pre_mix_, p_hc_post_add_;
    M4Pipeline p_ssm_conv_, p_ssm_conv_snap_, p_ssm_qk_norm_, p_ssm_bg_, p_gdn_, p_gdn_pp_, p_ssm_out_gate_;
    M4Pipeline p_ple_gate_norm_, p_ple_conv_add_, p_ple_conv_snap_;
    M4Pipeline p_attn_qkv_rope_, p_flash_attn_;
    M4Pipeline p_qsa_store_k_, p_qsa_pool_k_, p_qsa_q_rope_, p_qsa_score_, p_qsa_topk_, p_flash_attn_qsa_;
    M4Pipeline p_moe_router_, p_moe_chunks_;
    M4Pipeline p_moe_gu_xxs_, p_moe_gu_iq2s_;
    M4Pipeline p_moe_dn_xxs_, p_moe_dn_iq3s_;
    M4Pipeline p_moe_gu_xxs_n1_, p_moe_gu_iq2s_n1_;
    M4Pipeline p_moe_dn_xxs_n1_, p_moe_dn_iq3s_n1_;
    M4Pipeline p_shexp_gu_, p_moe_red_shexp_;
    M4Pipeline p_argmax1_, p_argmax2_;
    // MTP blk.40 + Shortlist PSOs
    M4Pipeline p_mtp_eh_concat_, p_shexp_q4k_m1_, p_moe_gu_q4k_n1_, p_moe_dn_q4k_n1_, p_moe_red_q4k_m1_;
    M4Pipeline p_q5_k_shortlist_;
};

} // namespace q4
