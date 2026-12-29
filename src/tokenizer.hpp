#pragma once
#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Native C++20 Byte-Level GPT-2 / Qwen4 BPE Tokenizer loaded directly from GGUF Shard 1.
// Zero external dependencies; supports special/control tokens, Qwen4 pre-tokenization,
// fast integer-packed BPE merges, UTF-8 streaming decode, and Qwen4 chat template.
class Qwen4Tokenizer {
public:
    bool init(const GGUFModel &model);

    // Encode UTF-8 text (including special tokens like <|im_start|>, <think>, etc.) -> token IDs
    std::vector<int32_t> encode(const std::string &text, bool parse_special = true) const;

    // Decode a sequence of token IDs -> UTF-8 string
    std::string decode(const std::vector<int32_t> &ids, bool skip_special = false) const;

    // Decode a single token ID -> raw bytes (for UTF-8 streaming assembler)
    std::string decode_piece(int32_t id, bool skip_special = false) const;

    // Format OpenAI-style chat messages using Qwen4 chat template
    // effort: "on" / "high" / "medium" / "low" -> opens <think>, "off" / "none" -> <think></think>
    std::string format_chat(const std::vector<ChatMessage> &messages,
                            bool enable_thinking = true) const;

    bool is_special(int32_t id) const;
    int32_t token_to_id(const std::string &tok) const;
    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_piece_.size()); }
    int32_t eos_id() const { return eos_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }

private:
    void encode_chunk(const std::string &chunk, std::vector<int32_t> &out) const;
    static std::vector<std::string> pretokenize_qwen4(const std::string &text);

    std::vector<std::string> id_to_piece_;   // raw token strings from GGUF (GPT-2 unicode encoded)
    std::vector<std::string> id_to_bytes_;   // decoded raw UTF-8 bytes per token
    std::vector<uint8_t>     is_special_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, uint32_t>   merge_rank_; // ((uint64_t)a << 32 | b) -> rank
    std::unordered_map<uint64_t, int32_t>    merge_id_;   // ((uint64_t)a << 32 | b) -> merged token id
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_gpt2_[256];
    int32_t     byte_to_id_[256]{};
    std::unordered_map<uint32_t, uint8_t> gpt2_cp_to_byte_;

    int32_t eos_id_ = 248046;
    int32_t im_end_id_ = 248046;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
};

// Streaming UTF-8 buffer: emits only complete valid UTF-8 codepoints so SSE chunks never split multi-byte chars!
class Utf8StreamDecoder {
public:
    std::string push(const std::string &bytes) {
        buf_ += bytes;
        size_t valid_len = 0;
        size_t i = 0;
        const size_t n = buf_.size();
        while (i < n) {
            uint8_t c = static_cast<uint8_t>(buf_[i]);
            size_t need = 1;
            if ((c & 0x80) == 0) need = 1;
            else if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            else { i++; valid_len = i; continue; } // stray byte
            if (i + need > n) break; // incomplete trailing UTF-8 sequence -> wait for next token
            i += need;
            valid_len = i;
        }
        std::string out = buf_.substr(0, valid_len);
        buf_.erase(0, valid_len);
        return out;
    }

    std::string flush() {
        std::string out = std::move(buf_);
        buf_.clear();
        return out;
    }

private:
    std::string buf_;
};

} // namespace q4
