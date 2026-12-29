#include "gguf.hpp"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {

TypeInfo get_type_info(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return {1,   4,   "F32"};
        case GGMLType::F16:     return {1,   2,   "F16"};
        case GGMLType::BF16:    return {1,   2,   "BF16"};
        case GGMLType::Q4_0:    return {32,  18,  "Q4_0"};
        case GGMLType::Q4_1:    return {32,  20,  "Q4_1"};
        case GGMLType::Q5_0:    return {32,  22,  "Q5_0"};
        case GGMLType::Q5_1:    return {32,  24,  "Q5_1"};
        case GGMLType::Q8_0:    return {32,  34,  "Q8_0"};
        case GGMLType::Q2_K:    return {256, 84,  "Q2_K"};
        case GGMLType::Q3_K:    return {256, 110, "Q3_K"};
        case GGMLType::Q4_K:    return {256, 144, "Q4_K"};
        case GGMLType::Q5_K:    return {256, 176, "Q5_K"};
        case GGMLType::Q6_K:    return {256, 210, "Q6_K"};
        case GGMLType::Q8_K:    return {256, 292, "Q8_K"};
        case GGMLType::IQ2_XXS: return {256, 66,  "IQ2_XXS"};
        case GGMLType::IQ2_XS:  return {256, 74,  "IQ2_XS"};
        case GGMLType::IQ3_XXS: return {256, 98,  "IQ3_XXS"};
        case GGMLType::IQ1_S:   return {256, 50,  "IQ1_S"};
        case GGMLType::IQ4_NL:  return {32,  18,  "IQ4_NL"};
        case GGMLType::IQ3_S:   return {256, 110, "IQ3_S"};
        case GGMLType::IQ2_S:   return {256, 82,  "IQ2_S"};
        case GGMLType::IQ4_XS:  return {256, 136, "IQ4_XS"};
        case GGMLType::I8:      return {1,   1,   "I8"};
        case GGMLType::IQ1_M:   return {256, 56,  "IQ1_M"};
        default:                return {1,   1,   "UNKNOWN"};
    }
}

namespace {

struct BufReader {
    const uint8_t *p;
    const uint8_t *end;

    template <typename T>
    T read() {
        T v{};
        if (p + sizeof(T) <= end) {
            std::memcpy(&v, p, sizeof(T));
            p += sizeof(T);
        }
        return v;
    }

    std::string read_str() {
        uint64_t n = read<uint64_t>();
        if (p + n > end) return {};
        std::string s(reinterpret_cast<const char *>(p), n);
        p += n;
        return s;
    }

    void skip(uint64_t n) {
        p = (p + n <= end) ? (p + n) : end;
    }

    static uint64_t scalar_size(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }

    uint64_t read_u64_any(uint32_t vtype) {
        switch (vtype) {
            case 0: return read<uint8_t>();
            case 1: return static_cast<uint64_t>(read<int8_t>());
            case 2: return read<uint16_t>();
            case 3: return static_cast<uint64_t>(read<int16_t>());
            case 4: return read<uint32_t>();
            case 5: return static_cast<uint64_t>(read<int32_t>());
            case 10: return read<uint64_t>();
            case 11: return static_cast<uint64_t>(read<int64_t>());
            default: return 0;
        }
    }

    float read_f32_any(uint32_t vtype) {
        if (vtype == 6) return read<float>();
        if (vtype == 12) return static_cast<float>(read<double>());
        return static_cast<float>(read_u64_any(vtype));
    }

    void skip_value(uint32_t vtype) {
        if (uint64_t sz = scalar_size(vtype)) {
            skip(sz);
            return;
        }
        if (vtype == 8) {
            uint64_t n = read<uint64_t>();
            skip(n);
            return;
        }
        if (vtype == 9) {
            uint32_t et = read<uint32_t>();
            uint64_t ln = read<uint64_t>();
            if (uint64_t sz = scalar_size(et)) {
                skip(sz * ln);
            } else {
                for (uint64_t i = 0; i < ln; ++i) skip_value(et);
            }
        }
    }
};

} // namespace

GGUFModel::~GGUFModel() {
    for (auto &s : shards_) {
        if (s.mmap_base && s.mmap_base != MAP_FAILED) {
            munmap(s.mmap_base, s.file_size);
        }
        if (s.fd >= 0) close(s.fd);
    }
}

bool GGUFModel::load(const std::string &shard1_path, const std::string &shard2_ple_path) {
    shards_.resize(shard2_ple_path.empty() ? 1 : 2);
    if (!parse_shard(shard1_path, 0, /*lazy_pread=*/false)) return false;
    if (!shard2_ple_path.empty()) {
        if (!parse_shard(shard2_ple_path, 1, /*lazy_pread=*/true)) return false;
    }
    return true;
}

bool GGUFModel::parse_shard(const std::string &path, int shard_idx, bool lazy_pread) {
    GGUFShard &sh = shards_[shard_idx];
    sh.path = path;
    sh.fd = open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) {
        std::fprintf(stderr, "[gguf] failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(sh.fd, &st) != 0) return false;
    sh.file_size = static_cast<uint64_t>(st.st_size);

    // Bypass macOS unified buffer cache on Shard 1 so streaming 15.5 GB SoA repack
    // never bloats page cache alongside our 14.3 GB Metal 4 GPU arenas!
    if (!lazy_pread) {
        fcntl(sh.fd, F_NOCACHE, 1);
    }

    // For lazy Shard 2 (11.5 GB PLE), only map the header (first 4 MB) to parse metadata
    // without touching the 11.5 GB payload pages.
    const uint64_t map_len = lazy_pread ? std::min<uint64_t>(sh.file_size, 4ULL * 1024 * 1024) : sh.file_size;
    uint8_t *base = static_cast<uint8_t *>(mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, sh.fd, 0));
    if (base == MAP_FAILED) {
        std::fprintf(stderr, "[gguf] mmap failed for %s\n", path.c_str());
        return false;
    }

    BufReader r{base, base + map_len};
    char magic[4];
    std::memcpy(magic, r.p, 4); r.skip(4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "[gguf] invalid magic in %s\n", path.c_str());
        if (lazy_pread) munmap(base, map_len);
        return false;
    }
    uint32_t ver = r.read<uint32_t>();
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();
    (void)ver;

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = r.read_str();
        uint32_t vt = r.read<uint32_t>();
        if (k == "general.alignment") {
            alignment = r.read_u64_any(vt);
        } else if (k == "qwen4exp.block_count") {
            cfg_.n_layer_all = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.nextn_predict_layers") {
            cfg_.nextn_layers = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.embedding_length") {
            cfg_.n_embd = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.context_length") {
            cfg_.n_ctx_train = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.attention.head_count") {
            cfg_.n_head = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.attention.head_count_kv") {
            cfg_.n_head_kv = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.attention.key_length") {
            cfg_.head_dim_k = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.attention.value_length") {
            cfg_.head_dim_v = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.expert_count") {
            cfg_.n_expert = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.expert_used_count") {
            cfg_.n_expert_used = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.expert_feed_forward_length") {
            cfg_.n_ff_exp = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.expert_shared_feed_forward_length") {
            cfg_.n_ff_shexp = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.hyper_connection.count") {
            cfg_.hc_count = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.hyper_connection.low_rank") {
            cfg_.hc_low_rank = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.attention.layer_norm_rms_epsilon") {
            cfg_.rms_eps = r.read_f32_any(vt);
        } else if (k == "qwen4exp.rope.freq_base") {
            cfg_.rope_freq_base = r.read_f32_any(vt);
        } else if (k == "qwen4exp.rope.dimension_count") {
            cfg_.rope_dim = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.ple.ngram_size") {
            cfg_.ple_ngram_size = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.ple.heads_per_ngram") {
            cfg_.ple_heads_per_ngram = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.embedding_length_per_layer_input") {
            cfg_.ple_dim = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.ple.eos_token_id") {
            cfg_.ple_eos_token_id = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.ple.image_token_id") {
            cfg_.ple_image_token_id = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "qwen4exp.ple.layers" && vt == 9) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            cfg_.ple_layers.clear();
            for (uint64_t j = 0; j < ln; ++j) cfg_.ple_layers.push_back(static_cast<uint32_t>(r.read_u64_any(et)));
        } else if (k == "qwen4exp.ple.layer_multipliers" && vt == 9) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            cfg_.ple_multipliers.clear();
            for (uint64_t j = 0; j < ln; ++j) cfg_.ple_multipliers.push_back(r.read_u64_any(et));
        } else if (k == "qwen4exp.ple.head_offsets" && vt == 9) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            cfg_.ple_head_offsets.clear();
            for (uint64_t j = 0; j < ln; ++j) cfg_.ple_head_offsets.push_back(r.read_u64_any(et));
        } else if (k == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            cfg_.ple_head_vocab_sizes.clear();
            for (uint64_t j = 0; j < ln; ++j) cfg_.ple_head_vocab_sizes.push_back(r.read_u64_any(et));
        } else if (k == "tokenizer.ggml.eos_token_id") {
            cfg_.eos_token_id = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "tokenizer.ggml.padding_token_id") {
            cfg_.pad_token_id = static_cast<uint32_t>(r.read_u64_any(vt));
        } else if (k == "tokenizer.ggml.tokens" && vt == 9 && !lazy_pread) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            (void)et;
            vocab_tokens_.clear();
            vocab_tokens_.reserve(static_cast<size_t>(ln));
            for (uint64_t j = 0; j < ln; ++j) vocab_tokens_.push_back(r.read_str());
            cfg_.n_vocab = static_cast<uint32_t>(ln);
        } else if (k == "tokenizer.ggml.token_type" && vt == 9 && !lazy_pread) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            vocab_types_.clear();
            vocab_types_.reserve(static_cast<size_t>(ln));
            for (uint64_t j = 0; j < ln; ++j) vocab_types_.push_back(static_cast<int32_t>(r.read_u64_any(et)));
        } else if (k == "tokenizer.ggml.merges" && vt == 9 && !lazy_pread) {
            uint32_t et = r.read<uint32_t>(); uint64_t ln = r.read<uint64_t>();
            (void)et;
            bpe_merges_.clear();
            bpe_merges_.reserve(static_cast<size_t>(ln));
            for (uint64_t j = 0; j < ln; ++j) bpe_merges_.push_back(r.read_str());
        } else {
            r.skip_value(vt);
        }
    }
    cfg_.n_layer = cfg_.n_layer_all - cfg_.nextn_layers;

    const size_t first_t = tensors_.size();
    tensors_.reserve(first_t + n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorDesc td;
        td.name = r.read_str();
        td.n_dims = r.read<uint32_t>();
        uint64_t n_el = 1;
        for (uint32_t d = 0; d < td.n_dims; ++d) {
            td.ne[d] = r.read<uint64_t>();
            n_el *= td.ne[d];
        }
        td.type = static_cast<GGMLType>(r.read<uint32_t>());
        td.offset = r.read<uint64_t>();
        td.shard_idx = shard_idx;
        TypeInfo ti = get_type_info(td.type);
        td.nbytes = (n_el / ti.block_size) * ti.type_size;
        name_to_idx_[td.name] = tensors_.size();
        tensors_.push_back(std::move(td));
    }

    uint64_t header_end = static_cast<uint64_t>(r.p - base);
    sh.data_offset = ((header_end + alignment - 1) / alignment) * alignment;

    if (lazy_pread) {
        munmap(base, map_len);
        sh.mmap_base = nullptr;
    } else {
        sh.mmap_base = base;
        for (size_t i = first_t; i < tensors_.size(); ++i) {
            tensors_[i].data = sh.mmap_base + sh.data_offset + tensors_[i].offset;
        }
    }
    return true;
}

const TensorDesc *GGUFModel::find_tensor(const std::string &name) const {
    auto it = name_to_idx_.find(name);
    return (it == name_to_idx_.end()) ? nullptr : &tensors_[it->second];
}

} // namespace q4
