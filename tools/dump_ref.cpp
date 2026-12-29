#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>

struct DumpState {
    int step = 0;
    int node_idx = 0;
    std::string out_dir;
    bool dump_graph = true;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<DumpState *>(user_data);
    if (ask) {
        if (!st->dump_graph) return false;
        return true; // inspect every node's name cleanly (tiny overhead on n=1)
    }

    const int idx = st->node_idx++;
    const char * nm = t->name ? t->name : "";
    std::string name(nm);

    // Save binary golden checkpoints for step 0 and step 1
    auto should_save = [&](const std::string &n) -> bool {
        return n == "model.input_embed" || n == "ple_embd" ||
               n == "hc_mixed-0" || n == "hc_combine-0" || n == "l_last-0" ||
               n == "l_last-1" || n == "l_last-3" || n == "l_last-39" ||
               n == "result_norm" || n == "result_output";
    };

    size_t nel = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32 && nel > 0 && should_save(name)) {
        std::vector<float> full(nel);
        ggml_backend_tensor_get(t, full.data(), 0, nel * sizeof(float));
        std::string prefix = st->step == 0 ? "" : ("step" + std::to_string(st->step) + "_");
        std::string fp = st->out_dir + "/" + prefix + name + ".f32";
        std::ofstream ofs(fp, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(full.data()), nel * sizeof(float));
    }

    if (st->step > 0) return true; // only print verbose trace on step 0

    // Print trace for: input/L0/L1 (idx < 260), L3 (ends with "-3" or around L3), and final L39+output (idx > 5220)
    auto ends_with = [](const std::string &s, const char *suf) {
        size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };
    const bool is_interesting =
        (idx < 250) ||
        (idx >= 390 && idx <= 560) || // Layer 3 Full Attention!
        (idx >= 5220) ||              // Layer 39 + output HC + result_norm + result_output!
        ends_with(name, "-3") || name == "result_norm" || name == "result_output";

    if (!is_interesting) return true;

    std::string srcs;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (t->src[i]) {
            if (!srcs.empty()) srcs += ", ";
            srcs += t->src[i]->name[0] ? t->src[i]->name : ggml_op_name(t->src[i]->op);
        }
    }

    float vals[4] = {0, 0, 0, 0};
    double l2 = 0.0;
    if (t->type == GGML_TYPE_F32 && nel > 0) {
        std::vector<float> buf(std::min<size_t>(nel, 262144));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        for (size_t i = 0; i < 4 && i < buf.size(); ++i) vals[i] = buf[i];
        for (float v : buf) l2 += (double)v * v;
        l2 = std::sqrt(l2);
    } else if (t->type == GGML_TYPE_I32 && nel > 0) {
        std::vector<int32_t> buf(std::min<size_t>(nel, 4));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(int32_t));
        for (size_t i = 0; i < buf.size(); ++i) vals[i] = (float)buf[i];
    }

    std::printf("%4d | %-30s | %-18s | [%lld,%lld,%lld,%lld] %-4s | L2=%9.4f | [%+.4f,%+.4f,%+.4f,%+.4f] | src=(%s)\n",
                idx, nm, ggml_op_name(t->op),
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                ggml_type_name(t->type), l2,
                vals[0], vals[1], vals[2], vals[3], srcs.c_str());
    return true;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <shard1.gguf> <shard2.gguf> <out_dir> [ggml_backend_dir]\n", argv[0]);
        return 1;
    }
    const std::string out_dir = argv[3];
    mkdir(out_dir.c_str(), 0755);

    if (argc >= 5 && argv[4][0]) {
        ggml_backend_load_all_from_path(argv[4]);
    } else if (const char *bdir = std::getenv("GGML_BACKEND_DIR"); bdir && bdir[0]) {
        ggml_backend_load_all_from_path(bdir);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();

    const char * paths[2] = { argv[1], argv[2] };
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.no_host = true;

    llama_model * model = llama_model_load_from_splits(paths, 2, mparams);
    if (!model) { std::fprintf(stderr, "Failed to load model\n"); return 1; }

    DumpState ds;
    ds.out_dir = out_dir;

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 32;
    cparams.n_ubatch = 32;
    cparams.n_threads = 2;
    cparams.cb_eval = cb_eval;
    cparams.cb_eval_user_data = &ds;

    llama_context * ctx = llama_init_from_model(model, cparams);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const char * prompt = "Hello world";
    std::vector<llama_token> toks(32);
    int n_tok = llama_tokenize(vocab, prompt, (int)std::strlen(prompt), toks.data(), (int)toks.size(), false, true);
    toks.resize(n_tok);
    std::printf("Prompt '%s' -> %d tokens:", prompt, n_tok);
    for (auto t : toks) std::printf(" %d", t);
    std::printf("\n");

    // Decode token 0 (step 0)
    ds.step = 0;
    ds.node_idx = 0;
    llama_batch batch0 = llama_batch_get_one(&toks[0], 1);
    if (llama_decode(ctx, batch0) != 0) {
        std::fprintf(stderr, "llama_decode step 0 failed\n");
        return 1;
    }

    const float * logits = llama_get_logits_ith(ctx, 0);
    int n_vocab = llama_vocab_n_tokens(vocab);
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    char piece[64] = {};
    llama_token_to_piece(vocab, best, piece, sizeof(piece) - 1, 0, true);
    std::printf("\nStep 0 (tok=%d) Top-1: id=%d ('%s') logit=%.4f\n", toks[0], best, piece, logits[best]);

    // Decode token 1 (step 1) to test KV cache, RoPE pos=1, SSM state, PLE 2-gram & conv1d state!
    ds.step = 1;
    ds.node_idx = 0;
    llama_batch batch1 = llama_batch_get_one(&toks[1], 1);
    if (llama_decode(ctx, batch1) != 0) {
        std::fprintf(stderr, "llama_decode step 1 failed\n");
        return 1;
    }
    const float * logits1 = llama_get_logits_ith(ctx, 0);
    int best1 = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits1[i] > logits1[best1]) best1 = i;
    char piece1[64] = {};
    llama_token_to_piece(vocab, best1, piece1, sizeof(piece1) - 1, 0, true);
    std::printf("Step 1 (tok=%d) Top-1: id=%d ('%s') logit=%.4f\n", toks[1], best1, piece1, logits1[best1]);

    // Decode 4 more greedy tokens to get a 6-token exact sequence reference!
    llama_token cur = best1;
    ds.dump_graph = false;
    std::printf("Greedy continuation after 'Hello world': %d ('%s')", cur, piece1);
    for (int g = 0; g < 4; ++g) {
        llama_batch bg = llama_batch_get_one(&cur, 1);
        if (llama_decode(ctx, bg) != 0) break;
        const float * lg = llama_get_logits_ith(ctx, 0);
        int b = 0;
        for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[b]) b = i;
        char pc[64] = {};
        llama_token_to_piece(vocab, b, pc, sizeof(pc) - 1, 0, true);
        std::printf(" -> %d ('%s', %.3f)", b, pc, lg[b]);
        cur = b;
    }
    std::printf("\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
