#pragma once
#include "gguf.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace q4 {

// Asynchronous background PLE Shard 2 (11.5 GB IQ4_NL) prefetcher & row dequantizer.
// Overlaps 16-head hashed n-gram pread() syscalls + IQ4_NL dequantization on CPU
// while the Apple M6 GPU executes Layers 2..39 of the previous forward pass.
class PLEPrefetcher {
public:
    PLEPrefetcher() = default;
    ~PLEPrefetcher();

    bool init(const GGUFModel &model);
    void shutdown();

    // Compute exact 16 hashed row indices (2-gram & 3-gram x 8 heads) for a token window (t_{i-2}, t_{i-1}, t_i)
    void compute_row_ids(uint32_t t_prev2, uint32_t t_prev1, uint32_t t_cur, uint64_t out_rows[16]) const;

    // Synchronous read + IQ4_NL dequantize into out_fp32[16 * 128] = 2048 floats
    void fetch_sync(uint32_t t_prev2, uint32_t t_prev1, uint32_t t_cur, float *out_2048) const;

    // Batched parallel fetch for M tokens (M*16 concurrent preads via single GCD dispatch_apply!)
    void fetch_batch_sync(uint32_t n_tokens,
                          const uint32_t *t_prev2,
                          const uint32_t *t_prev1,
                          const uint32_t *t_cur,
                          float *out_m_x_2048) const;

    // Enqueue async prefetch for anticipated/drafted token triple; returns ticket id
    uint64_t prefetch_async(uint32_t t_prev2, uint32_t t_prev1, uint32_t t_cur);

    // Wait for ticket and copy into dst_2048 (returns true if cache/prefetch hit)
    bool collect(uint64_t ticket, float *dst_2048);

private:
    struct Job {
        uint64_t ticket;
        uint32_t t0, t1, t2;
    };

    void worker_loop();
    static void dequant_iq4_nl_row128(const uint8_t *raw72, float *dst128);

    int fd_ = -1;
    uint64_t base_off_ = 0;
    uint32_t n_heads_total_ = 16; // (ngram_size - 1) * heads_per_ngram = 2 * 8 = 16
    uint32_t row_bytes_ = 72;     // 128 elements / 32 * 18 bytes (IQ4_NL)
    std::vector<uint64_t> mults_;
    std::vector<uint64_t> head_offsets_;
    std::vector<uint64_t> head_vocab_;

    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    std::deque<Job> queue_;
    std::unordered_map<uint64_t, std::vector<float>> ready_;
    std::atomic<uint64_t> next_ticket_{1};
    bool stop_ = false;
};

} // namespace q4
