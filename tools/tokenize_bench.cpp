#include "llama.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <shard1.gguf> <out_prompts.txt>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    const char * p1 = argv[1];
    llama_model * model = llama_model_load_from_file(p1, mp);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<std::pair<std::string, std::string>> prompts = {
        {"FromScratch_Python_LRU",
         "<|im_start|>system\nYou are a helpful coding assistant. Answer concisely with code only, no thinking.<|im_end|>\n"
         "<|im_start|>user\nWrite a clean thread-safe Python LRU Cache class using collections.OrderedDict with get, put, and stats methods.<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n```python\n"},

        {"CodeEdit_Refactor_Cpp",
         "<|im_start|>system\nYou are a helpful coding assistant. Output the updated code only.<|im_end|>\n"
         "<|im_start|>user\nRefactor the following C++ RingBuffer class to add a `try_pop_batch(T* out, size_t max_n)` method and rename `capacity_` to `cap_`:\n"
         "```cpp\n"
         "#pragma once\n"
         "#include <atomic>\n"
         "#include <cstddef>\n"
         "#include <vector>\n\n"
         "template <typename T>\n"
         "class RingBuffer {\n"
         "public:\n"
         "    explicit RingBuffer(size_t capacity)\n"
         "        : buf_(capacity + 1), capacity_(capacity + 1), head_(0), tail_(0) {}\n\n"
         "    bool try_push(const T& item) {\n"
         "        const size_t t = tail_.load(std::memory_order_relaxed);\n"
         "        const size_t next = (t + 1) % capacity_;\n"
         "        if (next == head_.load(std::memory_order_acquire)) return false;\n"
         "        buf_[t] = item;\n"
         "        tail_.store(next, std::memory_order_release);\n"
         "        return true;\n"
         "    }\n\n"
         "    bool try_pop(T& out) {\n"
         "        const size_t h = head_.load(std::memory_order_relaxed);\n"
         "        if (h == tail_.load(std::memory_order_acquire)) return false;\n"
         "        out = buf_[h];\n"
         "        head_.store((h + 1) % capacity_, std::memory_order_release);\n"
         "        return true;\n"
         "    }\n\n"
         "    size_t size() const {\n"
         "        const size_t t = tail_.load(std::memory_order_acquire);\n"
         "        const size_t h = head_.load(std::memory_order_acquire);\n"
         "        return (t >= h) ? (t - h) : (capacity_ - h + t);\n"
         "    }\n\n"
         "private:\n"
         "    std::vector<T> buf_;\n"
         "    size_t capacity_;\n"
         "    std::atomic<size_t> head_;\n"
         "    std::atomic<size_t> tail_;\n"
         "};\n"
         "```\n<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n```cpp\n"},

        {"CodeEdit_BugFix_Python",
         "<|im_start|>system\nYou are a helpful coding assistant. Return the complete fixed Python module.<|im_end|>\n"
         "<|im_start|>user\nFix the off-by-one bug in `binary_search_range` and add type annotations to the following Python file:\n"
         "```python\n"
         "def binary_search_left(nums, target):\n"
         "    lo, hi = 0, len(nums)\n"
         "    while lo < hi:\n"
         "        mid = (lo + hi) // 2\n"
         "        if nums[mid] < target:\n"
         "            lo = mid + 1\n"
         "        else:\n"
         "            hi = mid\n"
         "    return lo\n\n"
         "def binary_search_right(nums, target):\n"
         "    lo, hi = 0, len(nums)\n"
         "    while lo < hi:\n"
         "        mid = (lo + hi) // 2\n"
         "        if nums[mid] <= target:\n"
         "            lo = mid + 1\n"
         "        else:\n"
         "            hi = mid\n"
         "    return lo\n\n"
         "def binary_search_range(nums, target):\n"
         "    left = binary_search_left(nums, target)\n"
         "    if left == len(nums) or nums[left] != target:\n"
         "        return (-1, -1)\n"
         "    right = binary_search_right(nums, target)\n"
         "    return (left, right)\n"
         "```\n<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n```python\n"}
    };

    std::ofstream ofs(argv[2]);
    for (const auto &kv : prompts) {
        std::vector<llama_token> toks(4096);
        int n = llama_tokenize(vocab, kv.second.c_str(), (int)kv.second.size(), toks.data(), (int)toks.size(), false, true);
        ofs << kv.first << "|";
        for (int i = 0; i < n; ++i) ofs << (i ? " " : "") << toks[i];
        ofs << "\n";
        std::printf("Tokenized %-24s -> %d tokens\n", kv.first.c_str(), n);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
