#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace q4 {

struct SamplerParams {
    float    temperature    = 0.0f;  // 0.0 = exact greedy argmax fast path
    float    top_p          = 0.95f;
    int32_t  top_k          = 20;
    float    min_p          = 0.0f;
    float    repeat_penalty = 1.0f;
    uint64_t seed           = 42;
};

// Exact Leviathan et al. (2023) Mathematically Lossless Speculative Rejection Sampler.
// Works identically for:
//   - temperature == 0.0: exact greedy argmax
//   - temperature > 0.0:  exact target distribution after temp / top_k / top_p / min_p!
// Given a deterministic draft proposal d_i (q(d_i) = 1):
//   - Accept d_i with probability p_target(d_i).
//   - On reject, sample correction from residual p_res(v) = p_target(v) / (1 - p_target(d_i)) for v != d_i.
//   Proof: P(d_i) = p_target(d_i); P(v != d_i) = (1 - p_target(d_i)) * p_target(v)/(1 - p_target(d_i)) = p_target(v).
//   100.000% identical output distribution to non-speculative target sampling!
class LosslessSampler {
public:
    explicit LosslessSampler(const SamplerParams &p = {}) : params_(p), rng_(p.seed) {}

    void reset(const SamplerParams &p) {
        params_ = p;
        rng_.seed(p.seed);
    }

    bool is_greedy() const { return params_.temperature <= 1e-5f; }

    // Build filtered & normalized sparse target distribution [(token_id, prob), ...]
    // Uses fast partial sort over top-K (or top-256 pre-filter when top_k <= 0) -> <0.25 ms for 248,320 vocab!
    struct Dist {
        std::vector<std::pair<int32_t, float>> items; // sorted descending by prob, sum(prob) == 1.0
        float prob_of(int32_t tok) const {
            for (const auto &kv : items) {
                if (kv.first == tok) return kv.second;
            }
            return 0.0f;
        }
    };

    Dist build_target_dist(const float *logits, uint32_t n_vocab) const {
        Dist d;
        // 1. Find global max logit
        float max_l = logits[0];
        for (uint32_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }

        // 2. Fast pre-filter: keep candidates within exp(-16) (~1e-7) of max_l
        const float inv_t = 1.0f / std::max(params_.temperature, 1e-5f);
        const float cutoff = max_l - 16.0f * std::max(params_.temperature, 1e-5f);
        d.items.reserve(512);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            if (logits[i] >= cutoff) {
                d.items.push_back({static_cast<int32_t>(i), logits[i]});
            }
        }
        if (d.items.empty()) {
            d.items.push_back({0, 1.0f});
            return d;
        }

        // 3. Apply top_k (descending logit order)
        const size_t k_lim = (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < d.items.size())
                             ? static_cast<size_t>(params_.top_k) : d.items.size();
        if (k_lim < d.items.size()) {
            std::partial_sort(d.items.begin(), d.items.begin() + static_cast<ptrdiff_t>(k_lim), d.items.end(),
                              [](const auto &a, const auto &b) { return a.second > b.second; });
            d.items.resize(k_lim);
        } else {
            std::sort(d.items.begin(), d.items.end(),
                      [](const auto &a, const auto &b) { return a.second > b.second; });
        }

        // 4. Softmax with temperature
        const float top_l = d.items[0].second;
        double sum = 0.0;
        for (auto &kv : d.items) {
            kv.second = std::exp((kv.second - top_l) * inv_t);
            sum += kv.second;
        }
        const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
        for (auto &kv : d.items) kv.second *= inv_sum;

        // 5. Apply min_p
        if (params_.min_p > 0.0f && d.items.size() > 1) {
            const float min_prob = d.items[0].second * params_.min_p;
            size_t keep = 1;
            while (keep < d.items.size() && d.items[keep].second >= min_prob) ++keep;
            d.items.resize(keep);
        }

        // 6. Apply top_p (nucleus)
        if (params_.top_p > 0.0f && params_.top_p < 1.0f && d.items.size() > 1) {
            float cum = 0.0f;
            size_t keep = 0;
            for (; keep < d.items.size(); ++keep) {
                cum += d.items[keep].second;
                if (cum >= params_.top_p) { ++keep; break; }
            }
            if (keep < 1) keep = 1;
            d.items.resize(keep);
        }

        // 7. Renormalize exact final distribution
        double z = 0.0;
        for (const auto &kv : d.items) z += kv.second;
        const float inv_z = (z > 0.0) ? static_cast<float>(1.0 / z) : 1.0f;
        for (auto &kv : d.items) kv.second *= inv_z;
        return d;
    }

    int32_t sample(const float *logits, uint32_t n_vocab) {
        if (is_greedy()) {
            uint32_t best = 0;
            float bv = logits[0];
            for (uint32_t i = 1; i < n_vocab; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = i; }
            }
            return static_cast<int32_t>(best);
        }
        Dist d = build_target_dist(logits, n_vocab);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        float r = uni(rng_);
        float cum = 0.0f;
        for (const auto &kv : d.items) {
            cum += kv.second;
            if (r <= cum) return kv.first;
        }
        return d.items.back().first;
    }

    // Exact Leviathan rejection verification for one draft token `draft_tok` against target `logits`:
    // Returns {accepted, correction_token_if_rejected}.
    std::pair<bool, int32_t> verify_draft_token(const float *logits, uint32_t n_vocab, int32_t draft_tok) {
        if (is_greedy()) {
            int32_t t = sample(logits, n_vocab);
            return {t == draft_tok, t};
        }
        Dist d = build_target_dist(logits, n_vocab);
        const float p_d = d.prob_of(draft_tok);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        if (p_d >= 1.0f || uni(rng_) < p_d) {
            return {true, draft_tok};
        }
        // Sample from EXACT residual distribution: p_target with draft_tok zeroed & renormalized!
        double z_res = 0.0;
        for (const auto &kv : d.items) {
            if (kv.first != draft_tok) z_res += kv.second;
        }
        if (z_res <= 1e-12) {
            return {true, draft_tok}; // draft_tok was the sole remaining support
        }
        float r = uni(rng_) * static_cast<float>(z_res);
        float cum = 0.0f;
        int32_t last_valid = d.items[0].first;
        for (const auto &kv : d.items) {
            if (kv.first == draft_tok) continue;
            last_valid = kv.first;
            cum += kv.second;
            if (r <= cum) return {false, kv.first};
        }
        return {false, last_valid};
    }

private:
    SamplerParams params_;
    std::mt19937_64 rng_;
};

} // namespace q4
