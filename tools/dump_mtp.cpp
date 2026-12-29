#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_idx = 0;
static bool cb_mtp(struct ggml_tensor * t, bool ask, void * /*ud*/) {
    if (ask) return true;
    std::string srcs;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (t->src[i]) {
            if (!srcs.empty()) srcs += ", ";
            srcs += t->src[i]->name[0] ? t->src[i]->name : ggml_op_name(t->src[i]->op);
        }
    }
    float vals[4] = {0,0,0,0};
    double l2 = 0.0;
    size_t nel = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32 && nel > 0) {
        std::vector<float> buf(std::min<size_t>(nel, 262144));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        for (size_t i = 0; i < 4 && i < buf.size(); ++i) vals[i] = buf[i];
        for (float v : buf) l2 += (double)v * v;
        l2 = std::sqrt(l2);
    }
    std::printf("%3d | %-28s | %-16s | [%lld,%lld,%lld] %-4s | L2=%8.3f | [%+.4f,%+.4f,%+.4f,%+.4f] | src=(%s)\n",
                g_idx++, t->name, ggml_op_name(t->op),
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                ggml_type_name(t->type), l2, vals[0], vals[1], vals[2], vals[3], srcs.c_str());
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <shard1.gguf> <shard2.gguf> [ggml_backend_dir]\n", argv[0]);
        return 1;
    }
    if (argc >= 4 && argv[3][0]) {
        ggml_backend_load_all_from_path(argv[3]);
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
    mparams.load_mtp = true;
    llama_model * model = llama_model_load_from_splits(paths, 2, mparams);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 512; cparams.n_batch = 32; cparams.n_ubatch = 32; cparams.n_threads = 2;
    llama_context * ctx = llama_init_from_model(model, cparams);

    auto mtp_params = cparams;
    mtp_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    mtp_params.ctx_other = ctx;
    mtp_params.cb_eval = cb_mtp;
    llama_context * ctx_mtp = llama_init_from_model(model, mtp_params);

    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_embeddings_nextn_dev(ctx, true);
    llama_set_ctx_state_src(ctx_mtp, ctx);

    // Target decode tok[0]=9419 -> predicts 11 (',')
    llama_token t0 = 9419;
    llama_batch b0 = llama_batch_get_one(&t0, 1);
    llama_decode(ctx, b0);

    // MTP decode with next token 11 at pos 0 using h_nextn row 0 from ctx!
    llama_batch_ext * bm = llama_batch_ext_init(ctx_mtp);
    int32_t idx = llama_batch_ext_add_token(bm, 0, 11);
    llama_batch_ext_set_pos(bm, idx, 0);
    llama_batch_ext_set_embd_state_row(bm, idx, 0);
    llama_batch_ext_set_output_logits(bm, idx, true);

    int rc = llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, bm);
    std::printf("MTP decode rc=%d\n", rc);
    if (rc == 0) {
        const float * lg = llama_get_logits_ith(ctx_mtp, 0);
        int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
        int best = 0;
        for (int i = 1; i < nv; ++i) if (lg[i] > lg[best]) best = i;
        std::printf("MTP Top-1 after (9419 -> 11): id=%d logit=%.4f\n", best, lg[best]);
    }
    llama_batch_ext_free(bm);
    llama_free(ctx_mtp);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
