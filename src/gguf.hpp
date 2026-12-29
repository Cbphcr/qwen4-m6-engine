#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    IQ1_M   = 29,
    BF16    = 30,
};

struct TypeInfo {
    uint32_t block_size;
    uint32_t type_size;
    const char *name;
};

TypeInfo get_type_info(GGMLType t);

struct TensorDesc {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;      // relative to shard data_offset
    uint64_t nbytes = 0;
    int shard_idx = 0;
    const uint8_t *data = nullptr; // mmap pointer (Shard 1) or nullptr (lazy Shard 2)
};

struct Qwen4Config {
    uint32_t n_layer = 40;          // main layers (block_count - nextn)
    uint32_t n_layer_all = 41;      // including MTP blk.40
    uint32_t n_embd = 2048;
    uint32_t n_ctx_train = 1048576;
    uint32_t n_vocab = 248320;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim_k = 256;
    uint32_t head_dim_v = 256;
    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;
    uint32_t nextn_layers = 1;
    uint32_t hc_count = 4;
    uint32_t hc_low_rank = 256;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;
    uint32_t ssm_time_step_rank = 32;
    uint32_t ssm_inner_size = 4096;
    uint32_t full_attn_interval = 4;
    uint32_t rope_dim = 64;
    float    rope_freq_base = 10000000.0f;
    float    rms_eps = 1e-6f;
    uint32_t idx_head_count = 4;
    uint32_t idx_key_len = 128;
    uint32_t idx_top_k = 2048;
    uint32_t eos_token_id = 248046;
    uint32_t pad_token_id = 248044;

    // PLE (Shard 2) metadata
    std::vector<uint32_t> ple_layers;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_dim = 128;
    uint32_t ple_eos_token_id = 248044;
    uint32_t ple_image_token_id = 248056;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
};

struct GGUFShard {
    std::string path;
    int fd = -1;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    uint8_t *mmap_base = nullptr; // nullptr if lazy_pread=true
};

class GGUFModel {
public:
    ~GGUFModel();

    bool load(const std::string &shard1_path, const std::string &shard2_ple_path);

    const Qwen4Config &config() const { return cfg_; }
    const TensorDesc *find_tensor(const std::string &name) const;
    const std::vector<TensorDesc> &tensors() const { return tensors_; }
    const GGUFShard &shard(int idx) const { return shards_[idx]; }

    // Tokenizer arrays parsed directly from GGUF Shard 1 metadata
    const std::vector<std::string> &vocab_tokens() const { return vocab_tokens_; }
    const std::vector<int32_t>     &vocab_types()  const { return vocab_types_; }
    const std::vector<std::string> &bpe_merges()   const { return bpe_merges_; }

private:
    bool parse_shard(const std::string &path, int shard_idx, bool lazy_pread);

    Qwen4Config cfg_;
    std::vector<GGUFShard> shards_;
    std::vector<TensorDesc> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;
    std::vector<std::string> vocab_tokens_;
    std::vector<int32_t>     vocab_types_;
    std::vector<std::string> bpe_merges_;
};

} // namespace q4
