#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>

namespace q4 {

namespace {

static std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

static size_t next_utf8_cp(const std::string &s, size_t pos, uint32_t &cp) {
    const size_t n = s.size();
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if ((c0 & 0x80) == 0) { cp = c0; return 1; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < n) {
        cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < n) {
        cp = ((c0 & 0x0F) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
             (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < n) {
        cp = ((c0 & 0x07) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) | (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        return 4;
    }
    cp = c0;
    return 1;
}

static bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || cp == 0x2000 || cp == 0x2001 || cp == 0x2002 || cp == 0x2003 || cp == 0x3000;
}

static bool is_unicode_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    // Latin-1/Extended letters, Greek, Cyrillic, CJK Unified Ideographs, Hiragana, Katakana, Hangul
    if ((cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) ||
        (cp >= 0x0370 && cp <= 0x052F) ||
        (cp >= 0x3040 && cp <= 0x30FF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x20000 && cp <= 0x2A6DF)) {
        return true;
    }
    return false;
}

static bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

static size_t match_contraction(const std::string &s, size_t pos) {
    if (pos >= s.size() || s[pos] != '\'') return 0;
    if (pos + 2 <= s.size()) {
        char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
        if (pos + 3 <= s.size()) {
            char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return 3;
            }
        }
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    }
    return 0;
}

} // namespace

bool Qwen4Tokenizer::init(const GGUFModel &model) {
    const auto &toks = model.vocab_tokens();
    const auto &types = model.vocab_types();
    const auto &merges = model.bpe_merges();
    if (toks.empty()) {
        std::fprintf(stderr, "[tokenizer] GGUF has no tokenizer.ggml.tokens\n");
        return false;
    }

    // Build exact GPT-2 byte <-> unicode mapping
    uint32_t b2u[256]{};
    bool direct[256]{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        b2u[b] = direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_gpt2_[b] = cp_to_utf8(b2u[b]);
        gpt2_cp_to_byte_[b2u[b]] = static_cast<uint8_t>(b);
    }

    const size_t nv = toks.size();
    id_to_piece_ = toks;
    id_to_bytes_.resize(nv);
    is_special_.assign(nv, 0);
    piece_to_id_.clear();
    piece_to_id_.reserve(nv * 2);
    special_tokens_.clear();

    for (size_t i = 0; i < nv; ++i) {
        const std::string &p = id_to_piece_[i];
        piece_to_id_[p] = static_cast<int32_t>(i);
        bool sp = (i < types.size() && (types[i] == 3 || types[i] == 4));
        // Also recognize Qwen4 control tags even if marked user-defined
        if (!sp && p.size() >= 4 && ((p.front() == '<' && p.back() == '>') &&
            (p.find("|>") != std::string::npos || p == "<think>" || p == "</think>"))) {
            sp = true;
        }
        is_special_[i] = sp ? 1 : 0;
        if (sp) {
            id_to_bytes_[i] = p;
            if (!p.empty()) special_tokens_.push_back({p, static_cast<int32_t>(i)});
        } else {
            // Decode GPT-2 unicode string back into raw UTF-8 bytes
            std::string raw;
            raw.reserve(p.size());
            size_t pos = 0;
            while (pos < p.size()) {
                uint32_t cp = 0;
                pos += next_utf8_cp(p, pos, cp);
                auto it = gpt2_cp_to_byte_.find(cp);
                if (it != gpt2_cp_to_byte_.end()) raw.push_back(static_cast<char>(it->second));
                else raw += cp_to_utf8(cp);
            }
            id_to_bytes_[i] = std::move(raw);
        }
    }

    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });

    for (int b = 0; b < 256; ++b) {
        auto it = piece_to_id_.find(byte_to_gpt2_[b]);
        byte_to_id_[b] = (it != piece_to_id_.end()) ? it->second : 0;
    }

    // Build integer-packed BPE merge table (0 string allocations during BPE encode!)
    merge_rank_.clear();
    merge_id_.clear();
    merge_rank_.reserve(merges.size() * 2);
    merge_id_.reserve(merges.size() * 2);
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(merges.size()); ++rank) {
        const std::string &m = merges[rank];
        size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        std::string a = m.substr(0, sp);
        std::string b = m.substr(sp + 1);
        auto ia = piece_to_id_.find(a);
        auto ib = piece_to_id_.find(b);
        auto im = piece_to_id_.find(a + b);
        if (ia == piece_to_id_.end() || ib == piece_to_id_.end() || im == piece_to_id_.end()) continue;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) |
                        static_cast<uint32_t>(ib->second);
        merge_rank_[key] = rank;
        merge_id_[key]   = im->second;
    }

    eos_id_ = static_cast<int32_t>(model.config().eos_token_id);
    im_end_id_ = token_to_id("<|im_end|>");
    if (im_end_id_ < 0) im_end_id_ = eos_id_;
    think_start_id_ = token_to_id("<think>");
    think_end_id_   = token_to_id("</think>");
    return true;
}

bool Qwen4Tokenizer::is_special(int32_t id) const {
    return (id >= 0 && static_cast<size_t>(id) < is_special_.size()) ? (is_special_[id] != 0) : false;
}

int32_t Qwen4Tokenizer::token_to_id(const std::string &tok) const {
    auto it = piece_to_id_.find(tok);
    return (it == piece_to_id_.end()) ? -1 : it->second;
}

// Qwen2 / Qwen3 / Qwen4 GPT-2 pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> Qwen4Tokenizer::pretokenize_qwen4(const std::string &text) {
    std::vector<std::string> pieces;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd
        if (size_t cl = match_contraction(text, i)) {
            pieces.push_back(text.substr(i, cl));
            i += cl;
            continue;
        }

        uint32_t cp = 0;
        size_t len = next_utf8_cp(text, i, cp);

        // 2. Single digit \p{N}
        if (is_unicode_digit(cp)) {
            pieces.push_back(text.substr(i, len));
            i += len;
            continue;
        }

        // 3. Optional non-CRLF/letter/digit prefix + \p{L}+
        if (is_unicode_letter(cp)) {
            size_t j = i + len;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = next_utf8_cp(text, j, c2);
                if (!is_unicode_letter(c2)) break;
                j += l2;
            }
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (!is_crlf(cp) && !is_unicode_digit(cp) && i + len < n) {
            uint32_t next_cp = 0;
            size_t next_len = next_utf8_cp(text, i + len, next_cp);
            if (is_unicode_letter(next_cp)) {
                size_t j = i + len + next_len;
                while (j < n) {
                    uint32_t c2 = 0;
                    size_t l2 = next_utf8_cp(text, j, c2);
                    if (!is_unicode_letter(c2)) break;
                    j += l2;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // 4. Optional single space ' ' + [^\s\p{L}\p{N}]+ + [\r\n]*
        {
            size_t j = i;
            bool has_sp = (cp == ' ');
            if (has_sp) j += len;
            if (j < n) {
                uint32_t c2 = 0;
                size_t l2 = next_utf8_cp(text, j, c2);
                if (!is_unicode_space(c2) && !is_unicode_letter(c2) && !is_unicode_digit(c2)) {
                    j += l2;
                    while (j < n) {
                        uint32_t c3 = 0;
                        size_t l3 = next_utf8_cp(text, j, c3);
                        if (is_unicode_space(c3) || is_unicode_letter(c3) || is_unicode_digit(c3)) break;
                        j += l3;
                    }
                    while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
        }

        // 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp)) {
            size_t j = i;
            size_t last_crlf = std::string::npos;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = next_utf8_cp(text, j, c2);
                if (!is_unicode_space(c2)) break;
                if (is_crlf(c2)) last_crlf = j + l2;
                j += l2;
            }
            if (last_crlf != std::string::npos) {
                pieces.push_back(text.substr(i, last_crlf - i));
                i = last_crlf;
            } else if (j < n && j > i + len) {
                // \s+(?!\S): leave the last space for the next token!
                // Find start of last space cp before j
                size_t prev = i;
                size_t cur = i;
                while (cur < j) {
                    uint32_t c2 = 0;
                    size_t l2 = next_utf8_cp(text, cur, c2);
                    if (cur + l2 == j) { prev = cur; break; }
                    cur += l2;
                }
                pieces.push_back(text.substr(i, prev - i));
                i = prev;
            } else {
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
            continue;
        }

        // Fallback single codepoint
        pieces.push_back(text.substr(i, len));
        i += len;
    }
    return pieces;
}

void Qwen4Tokenizer::encode_chunk(const std::string &chunk, std::vector<int32_t> &out) const {
    if (chunk.empty()) return;
    auto pieces = pretokenize_qwen4(chunk);
    std::vector<int32_t> syms;

    for (const auto &pc : pieces) {
        // Fast path: whole piece already in vocab?
        // Convert raw bytes to GPT-2 unicode string only for direct lookup
        std::string g2;
        g2.reserve(pc.size() * 2);
        for (unsigned char b : pc) g2 += byte_to_gpt2_[b];
        auto it_full = piece_to_id_.find(g2);
        if (it_full != piece_to_id_.end()) {
            out.push_back(it_full->second);
            continue;
        }

        syms.clear();
        syms.reserve(pc.size());
        for (unsigned char b : pc) syms.push_back(byte_to_id_[b]);

        // Iterative min-rank BPE merge using integer-packed keys (O(L^2), L is tiny <= ~20)
        while (syms.size() >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_idx = std::string::npos;
            int32_t best_new = -1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                                static_cast<uint32_t>(syms[i + 1]);
                auto it = merge_rank_.find(key);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                    best_new  = merge_id_.at(key);
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] = best_new;
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }
        for (int32_t id : syms) out.push_back(id);
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string &text, bool parse_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    if (!parse_special || special_tokens_.empty()) {
        encode_chunk(text, out);
        return out;
    }

    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t best_pos = n;
        size_t best_len = 0;
        int32_t best_id = -1;
        // Scan for earliest occurrence of any special token (quick '<' filter!)
        size_t next_lt = text.find('<', pos);
        if (next_lt != std::string::npos) {
            for (const auto &sp : special_tokens_) {
                if (sp.first[0] == '<') {
                    size_t f = text.find(sp.first, next_lt);
                    if (f != std::string::npos &&
                        (f < best_pos || (f == best_pos && sp.first.size() > best_len))) {
                        best_pos = f;
                        best_len = sp.first.size();
                        best_id  = sp.second;
                    }
                }
            }
        }
        if (best_id < 0) {
            encode_chunk(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_chunk(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode_piece(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return {};
    if (skip_special && is_special_[id]) return {};
    return id_to_bytes_[id];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t> &ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_piece(id, skip_special);
    return out;
}

std::string Qwen4Tokenizer::format_chat(const std::vector<ChatMessage> &messages,
                                        bool enable_thinking) const {
    std::string s;
    for (const auto &m : messages) {
        s += "<|im_start|>";
        s += m.role;
        s += "\n";
        s += m.content;
        s += "<|im_end|>\n";
    }
    s += "<|im_start|>assistant\n<think>";
    if (!enable_thinking) {
        s += "</think>";
    }
    return s;
}

} // namespace q4
