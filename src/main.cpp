#include "gguf.hpp"
#include "http_server.hpp"
#include "metal4_ctx.hpp"
#include "ple_prefetch.hpp"
#include "qwen4_engine.hpp"
#include "repacker.hpp"
#include "tokenizer.hpp"

#include <mach-o/dyld.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace q4;

struct GemvParams { uint32_t K, N, M, pad; };
struct MoeParams  { uint32_t K, N, n_tokens, k_active, n_experts, rows_per_tg, pad0, pad1; };

static double max_abs_diff(const float *a, const float *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

static fs::path executable_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
        std::error_code ec;
        auto p = fs::weakly_canonical(fs::path(buf.c_str()), ec);
        if (!ec) return p.parent_path();
        return fs::path(buf.c_str()).parent_path();
    }
    return fs::current_path();
}

static std::string resolve_default_shader_dir() {
    if (const char *env = std::getenv("QWEN4_SHADER_DIR"); env && env[0]) {
        return std::string(env);
    }
    const fs::path exe = executable_dir();
    const fs::path candidates[] = {
        exe / ".." / "shaders",
        exe / "shaders",
        fs::current_path() / "shaders",
    };
    std::error_code ec;
    for (const auto &c : candidates) {
        if (fs::exists(c / "qwen4_ops.metal", ec)) {
            return fs::weakly_canonical(c, ec).string();
        }
    }
    return (exe / ".." / "shaders").string();
}

static bool resolve_model_shards(const std::string &model_dir,
                                 std::string &shard1,
                                 std::string &shard2) {
    if (!shard1.empty() && !shard2.empty()) return true;
    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: model path not specified. Pass --model-dir <dir> (or set QWEN4_MODEL_DIR).\n");
        return false;
    }
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) {
        std::fprintf(stderr, "Error: model directory does not exist: %s\n", model_dir.c_str());
        return false;
    }
    std::vector<std::string> ggufs;
    for (const auto &entry : fs::directory_iterator(model_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() == ".gguf") {
            ggufs.push_back(entry.path().string());
        }
    }
    std::sort(ggufs.begin(), ggufs.end());
    for (const auto &p : ggufs) {
        if (shard1.empty() && p.find("00001-of-00002") != std::string::npos) shard1 = p;
        if (shard2.empty() && p.find("00002-of-00002") != std::string::npos) shard2 = p;
    }
    if ((shard1.empty() || shard2.empty()) && ggufs.size() >= 2) {
        if (shard1.empty()) shard1 = ggufs[0];
        if (shard2.empty()) shard2 = ggufs[1];
    }
    if (shard1.empty() || shard2.empty()) {
        std::fprintf(stderr, "Error: could not find 2 GGUF shards in %s (found %zu .gguf files).\n",
                     model_dir.c_str(), ggufs.size());
        return false;
    }
    return true;
}

static void print_usage(const char *prog) {
    std::printf(
        "qwen4-m6-engine — Native Apple Metal 4.0 C++20 inference engine for Qwen4-35B-A3B\n\n"
        "Usage:\n"
        "  %s --serve --model-dir <dir> [options]\n"
        "  %s --bench --model-dir <dir> [--golden-dir <dir>] [--ctx-size <n>]\n"
        "  %s --verify --model-dir <dir> --golden-dir <dir>\n"
        "  %s --spec-bench --model-dir <dir> --prompts <file> [--max-new <n>]\n"
        "  %s --test-tok --model-dir <dir> [--prompts <file>]\n"
        "  %s --micro-bench --model-dir <dir>\n\n"
        "Common Options:\n"
        "  --model-dir <dir>     Directory containing the 2 Qwen4 GGUF shards (or env QWEN4_MODEL_DIR)\n"
        "  --shard1 <file>       Explicit path to shard 1 (weights + tokenizer)\n"
        "  --shard2 <file>       Explicit path to shard 2 (IQ4_NL PLE tables)\n"
        "  --shader-dir <dir>    Directory containing *.metal shaders (auto-detected by default)\n"
        "  -c, --ctx-size <n>    Context window size (default: 16384 for --serve, 4096 for bench)\n"
        "  -h, --help            Show this help message\n\n"
        "Server Options (--serve):\n"
        "  -H, --host <addr>     Bind address (default: 127.0.0.1)\n"
        "  -p, --port <port>     Bind port (default: 8080)\n"
        "  --spec-mode <0|1|2>   0=off, 1=MTP, 2=Hybrid SAM+MTP (default: 2)\n"
        "  --mtp-k <n>           MTP draft length (default: 2)\n"
        "  --sam-k <n>           SAM draft length (default: 7)\n",
        prog, prog, prog, prog, prog, prog);
}

int main(int argc, char **argv) {
    enum class Mode { Help, Serve, Bench, Verify, SpecBench, TestTok, MicroBench };
    Mode mode = Mode::Help;

    std::string model_dir;
    if (const char *env = std::getenv("QWEN4_MODEL_DIR"); env && env[0]) {
        model_dir = env;
    }
    std::string shard1, shard2;
    std::string shader_dir = resolve_default_shader_dir();
    std::string golden_dir;
    std::string prompt_file;
    ServerConfig scfg{};
    uint32_t ctx_size = 0; // mode-specific default below
    uint32_t max_batch = 128;
    uint32_t max_new = 128;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--serve") {
            mode = Mode::Serve;
        } else if (a == "--bench") {
            mode = Mode::Bench;
        } else if (a == "--verify") {
            mode = Mode::Verify;
        } else if (a == "--spec-bench") {
            mode = Mode::SpecBench;
        } else if (a == "--test-tok") {
            mode = Mode::TestTok;
        } else if (a == "--micro-bench") {
            mode = Mode::MicroBench;
        } else if ((a == "--model-dir" || a == "-m") && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (a == "--shard1" && i + 1 < argc) {
            shard1 = argv[++i];
        } else if (a == "--shard2" && i + 1 < argc) {
            shard2 = argv[++i];
        } else if (a == "--shader-dir" && i + 1 < argc) {
            shader_dir = argv[++i];
        } else if (a == "--golden-dir" && i + 1 < argc) {
            golden_dir = argv[++i];
        } else if (a == "--prompts" && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (a == "--max-new" && i + 1 < argc) {
            max_new = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if ((a == "--host" || a == "-H") && i + 1 < argc) {
            scfg.host = argv[++i];
        } else if ((a == "--port" || a == "-p") && i + 1 < argc) {
            scfg.port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if ((a == "--ctx-size" || a == "-c") && i + 1 < argc) {
            ctx_size = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (a == "--spec-mode" && i + 1 < argc) {
            scfg.default_spec_mode = std::atoi(argv[++i]);
        } else if (a == "--mtp-k" && i + 1 < argc) {
            scfg.default_mtp_k = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (a == "--sam-k" && i + 1 < argc) {
            scfg.default_sam_k = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (mode == Mode::SpecBench && prompt_file.empty() && a[0] != '-') {
            prompt_file = a;
        } else if (mode == Mode::SpecBench && a[0] != '-') {
            max_new = static_cast<uint32_t>(std::atoi(a.c_str()));
        } else {
            std::fprintf(stderr, "Unknown option: %s\n\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mode == Mode::Help) {
        print_usage(argv[0]);
        return 0;
    }
    if (!resolve_model_shards(model_dir, shard1, shard2)) return 1;

    if (mode == Mode::TestTok) {
        GGUFModel model;
        if (!model.load(shard1, shard2)) return 1;
        Qwen4Tokenizer tok;
        if (!tok.init(model)) return 1;
        std::printf("[tokenizer] Loaded vocab=%u, eos=%d, im_end=%d, <think>=%d, </think>=%d\n",
                    tok.vocab_size(), tok.eos_id(), tok.im_end_id(), tok.think_start_id(), tok.think_end_id());

        // 1. Round-trip tests: English, Chinese, Code, Chat template
        std::vector<std::string> tests = {
            "Hello world!",
            "你好，欢迎使用 Qwen4-35B-A3B Metal 4 推理引擎！1234567890",
            "def lru_cache(cap: int):\n    # O(1) get/put\n    return {}\n",
            tok.format_chat({{"system", "You are a helpful coding assistant."}, {"user", "Write a Python LRU cache."}}, false),
        };
        bool ok = true;
        for (const auto &t : tests) {
            auto ids = tok.encode(t, true);
            auto dec = tok.decode(ids, false);
            bool eq = (dec == t);
            if (!eq) ok = false;
            std::printf("  [roundtrip %s] len=%zu toks=%zu | sample_ids:", eq ? "PASS" : "FAIL", t.size(), ids.size());
            for (size_t i = 0; i < std::min<size_t>(6, ids.size()); ++i) std::printf(" %d", ids[i]);
            std::printf("\n");
        }
        // 2. Optional exact parity check against pre-tokenized prompt file
        if (!prompt_file.empty()) {
            std::ifstream ifs(prompt_file);
            if (!ifs) {
                std::fprintf(stderr, "Error: cannot open prompts file: %s\n", prompt_file.c_str());
                return 1;
            }
            std::string line;
            while (std::getline(ifs, line)) {
                auto bar = line.find('|');
                if (bar == std::string::npos) continue;
                std::string nm = line.substr(0, bar);
                std::istringstream iss(line.substr(bar + 1));
                std::vector<int32_t> ref_ids;
                int32_t id;
                while (iss >> id) ref_ids.push_back(id);
                std::string decoded = tok.decode(ref_ids, false);
                auto re_ids = tok.encode(decoded, true);
                int diffs = 0;
                size_t mn = std::min(ref_ids.size(), re_ids.size());
                for (size_t i = 0; i < mn; ++i) if (ref_ids[i] != re_ids[i]) ++diffs;
                diffs += static_cast<int>(std::abs((int)ref_ids.size() - (int)re_ids.size()));
                if (diffs != 0) ok = false;
                std::printf("  [llama_tokenize parity %-24s] ref=%zu got=%zu diffs=%d (%s)\n",
                            nm.c_str(), ref_ids.size(), re_ids.size(), diffs, diffs == 0 ? "EXACT" : "DIFF");
                if (diffs != 0) {
                    for (size_t i = 0; i < mn; ++i) {
                        if (ref_ids[i] != re_ids[i]) {
                            std::printf("    first diff @%zu: ref=%d('%s') got=%d('%s')\n",
                                        i, ref_ids[i], tok.decode_piece(ref_ids[i]).c_str(),
                                        re_ids[i], tok.decode_piece(re_ids[i]).c_str());
                            break;
                        }
                    }
                }
            }
        }
        return ok ? 0 : 1;
    }

    if (mode == Mode::Serve) {
        if (ctx_size == 0) ctx_size = 16384;
        Qwen4Engine eng;
        if (!eng.init(shard1, shard2, shader_dir, ctx_size, max_batch)) return 1;
        return run_http_server(eng, scfg);
    }

    if (mode == Mode::SpecBench) {
        if (prompt_file.empty()) {
            std::fprintf(stderr, "Error: --spec-bench requires --prompts <file> (format: NAME|id1 id2 ...)\n");
            return 1;
        }
        if (ctx_size == 0) ctx_size = 4096;
        Qwen4Engine eng;
        if (!eng.init(shard1, shard2, shader_dir, ctx_size, max_batch)) return 1;

        std::vector<std::pair<std::string, std::vector<int32_t>>> tasks;
        std::ifstream ifs(prompt_file);
        if (!ifs) {
            std::fprintf(stderr, "Error: cannot open prompts file: %s\n", prompt_file.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            auto bar = line.find('|');
            if (bar == std::string::npos) continue;
            std::string nm = line.substr(0, bar);
            std::istringstream iss(line.substr(bar + 1));
            std::vector<int32_t> toks;
            int32_t id;
            while (iss >> id) toks.push_back(id);
            if (!toks.empty()) tasks.push_back({nm, toks});
        }
        std::printf("\n=== Real Coding & Code-Editing Speculative Benchmark (max_new=%u, 100%% Lossless) ===\n", max_new);
        { int32_t w = 9419; eng.forward(&w, 1, true, nullptr, false); eng.reset_state(); }
        for (const auto &kv : tasks) {
            const auto &name = kv.first;
            const auto &ptoks = kv.second;
            std::printf("\n--- Task: %s (prompt=%zu tokens) ---\n", name.c_str(), ptoks.size());

            auto r_base = eng.generate_greedy(ptoks, max_new, 0);
            double tps_base = (r_base.generated.size() > 1) ? ((r_base.generated.size() - 1) * 1000.0 / r_base.decode_wall_ms) : 0.0;
            std::printf("  [n=1 baseline   ] gen=%3zu | prefill=%6.1f ms (%5.0f t/s) | decode=%6.1f ms -> %6.2f t/s (GPU %.1f ms, PLE %.1f ms)\n",
                        r_base.generated.size(), r_base.prefill_ms, ptoks.size() * 1000.0 / r_base.prefill_ms,
                        r_base.decode_wall_ms, tps_base, r_base.verify_gpu_ms, r_base.ple_ms);

            struct Cfg { const char *label; int mode; uint32_t mk; uint32_t sk; };
            Cfg cfgs[] = {
                {"MTP k=1 (short) ", 1, 1, 0},
                {"MTP k=2 (short) ", 1, 2, 0},
                {"MTP k=3 (short) ", 1, 3, 0},
                {"Hybrid SAM+MTP2 ", 2, 2, 7},
                {"Hybrid SAM+MTP3 ", 2, 3, 7},
            };
            for (const auto &c : cfgs) {
                auto rs = eng.generate_greedy(ptoks, max_new, c.mode, c.mk, c.sk);
                int mm = 0;
                for (size_t i = 0; i < std::min(r_base.generated.size(), rs.generated.size()); ++i) {
                    if (r_base.generated[i] != rs.generated[i]) ++mm;
                }
                double tps = (rs.generated.size() > 1) ? ((rs.generated.size() - 1) * 1000.0 / rs.decode_wall_ms) : 0.0;
                double acc = rs.total_drafted ? (100.0 * rs.total_accepted / rs.total_drafted) : 0.0;
                double atps = rs.target_steps ? (static_cast<double>(rs.generated.size() - 1) / rs.target_steps) : 0.0;
                std::printf("  [%s] gen=%3zu | exact=%s(%d) | decode=%6.1f ms -> %6.2f t/s (%.2fx) | acc=%5.1f%% avg=%.2f tok/step | draft=%.1fms vgpu=%.1fms rb=%.1fms ple=%.1fms (sam=%u,mtp=%u)\n",
                            c.label, rs.generated.size(), (mm == 0 ? "OK" : "FAIL"), mm,
                            rs.decode_wall_ms, tps, tps / std::max(tps_base, 1e-6),
                            acc, atps, rs.draft_ms, rs.verify_gpu_ms, rs.rollback_ms, rs.ple_ms,
                            rs.sam_draft_steps, rs.mtp_draft_steps);
            }
        }
        return 0;
    }

    if (mode == Mode::Verify || mode == Mode::Bench) {
        const bool do_bench = (mode == Mode::Bench);
        if (ctx_size == 0) ctx_size = 4096;
        if (mode == Mode::Verify && golden_dir.empty()) {
            std::fprintf(stderr, "Error: --verify requires --golden-dir <dir> (generated with tools/dump_ref.cpp).\n");
            return 1;
        }
        Qwen4Engine eng;
        if (!eng.init(shard1, shard2, shader_dir, ctx_size, max_batch)) return 1;

        bool ok = true;
        if (!golden_dir.empty()) {
            ok = eng.verify_against_golden(golden_dir);
        }
        if (!do_bench) return ok ? 0 : 1;

        std::printf("\n=== End-to-End 40-Layer Qwen4-35B-A3B Metal 4 Benchmark ===\n");
        // Warmup + tg32 (pure n=1 decode)
        eng.reset_state();
        int32_t tok = 9419;
        for (int w = 0; w < 5; ++w) {
            auto r = eng.forward(&tok, 1, true);
            tok = r.top1_id;
        }
        double sum_gpu = 0.0, sum_tot = 0.0, sum_ple = 0.0;
        const int N_GEN = 32;
        for (int i = 0; i < N_GEN; ++i) {
            auto r = eng.forward(&tok, 1, true);
            tok = r.top1_id;
            sum_gpu += r.gpu_ms;
            sum_tot += r.total_ms;
            sum_ple += r.ple_ms;
        }
        double avg_gpu = sum_gpu / N_GEN;
        double avg_tot = sum_tot / N_GEN;
        double avg_ple = sum_ple / N_GEN;
        std::printf("  n=1 tg%d | GPU: %.2f ms (%.2f t/s) | PLE: %.3f ms | Wall: %.2f ms (%.2f t/s)\n",
                    N_GEN, avg_gpu, 1000.0 / avg_gpu, avg_ple, avg_tot, 1000.0 / avg_tot);

        // Speculative verify batch benchmark (n=4, n=8)
        for (uint32_t M : {4u, 8u}) {
            eng.reset_state();
            std::vector<int32_t> batch(M, 9419);
            for (uint32_t i = 0; i < M; ++i) batch[i] = 9419 + i * 7;
            eng.forward(batch.data(), M, true); // warmup
            double bg = 0.0, bt = 0.0;
            const int IT = 8;
            for (int it = 0; it < IT; ++it) {
                auto r = eng.forward(batch.data(), M, true);
                bg += r.gpu_ms; bt += r.total_ms;
            }
            bg /= IT; bt /= IT;
            std::printf("  n=%u verify | GPU: %.2f ms (%.2f tok/s, %.2f ms/tok) | Wall: %.2f ms (%.2f tok/s)\n",
                        M, bg, M * 1000.0 / bg, bg / M, bt, M * 1000.0 / bt);
        }

        // Prefill M=64 parity check vs M=1 sequential + pp512 benchmark
        {
            std::vector<int32_t> p64(64);
            for (int i = 0; i < 64; ++i) p64[i] = 9419 + (i * 131) % 30000;
            eng.reset_state();
            std::vector<float> logits_seq;
            int32_t top1_seq = -1;
            for (int i = 0; i < 64; ++i) {
                auto r = eng.forward(&p64[i], 1, (i == 63), (i == 63) ? &logits_seq : nullptr, false);
                if (i == 63) top1_seq = r.top1_id;
            }
            eng.reset_state();
            std::vector<float> logits_m64;
            auto rm64 = eng.forward(p64.data(), 64, true, &logits_m64, false, true);
            double md = max_abs_diff(logits_seq.data(), logits_m64.data(), logits_seq.size());
            std::printf("  prefill M=64 parity vs M=1: top1=%d vs %d (%s) | max_logit_diff=%.4e | M=64 GPU=%.2f ms (%.1f t/s)\n",
                        rm64.top1_id, top1_seq, (rm64.top1_id == top1_seq ? "EXACT" : "DIFF"),
                        md, rm64.gpu_ms, 64.0 * 1000.0 / rm64.gpu_ms);
            if (rm64.top1_id != top1_seq || md > 0.1) ok = false;

            std::vector<int32_t> p512(512);
            for (int i = 0; i < 512; ++i) p512[i] = 9419 + (i * 131) % 30000;
            for (uint32_t chunk : {64u, 128u}) {
                eng.reset_state();
                auto tp0 = std::chrono::steady_clock::now();
                double sum_g = 0.0, sum_p = 0.0;
                for (uint32_t off = 0; off < 512; off += chunk) {
                    bool is_last = (off + chunk >= 512);
                    auto r = eng.forward(p512.data() + off, chunk, is_last, nullptr, false, true);
                    sum_g += r.gpu_ms;
                    sum_p += r.ple_ms;
                }
                double wall_512 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                std::printf("  pp512 (M=%3u) | GPU: %7.2f ms (%6.1f t/s) | PLE: %5.1f ms | Wall: %7.2f ms (%6.1f t/s)\n",
                            chunk, sum_g, 512.0 * 1000.0 / sum_g, sum_p, wall_512, 512.0 * 1000.0 / wall_512);
            }

            // Long-Context QSA Lightning Indexer test: prefill 3072 tokens (> 2048) + decode 16 tokens with O(2048) QSA
            if (ctx_size >= 3100) {
                std::vector<int32_t> p3072(3072);
                for (int i = 0; i < 3072; ++i) p3072[i] = 9419 + (i * 131) % 30000;
                eng.reset_state();
                auto q0 = std::chrono::steady_clock::now();
                StepResult last_q{};
                for (uint32_t off = 0; off < 3072; off += 128) {
                    last_q = eng.forward(p3072.data() + off, 128, (off + 128 >= 3072), nullptr, false, true);
                }
                double pf_qsa = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
                int32_t qt = last_q.top1_id;
                double sum_qg = 0.0, sum_qt = 0.0;
                bool finite_ok = std::isfinite(last_q.top1_logit);
                for (int i = 0; i < 16; ++i) {
                    auto r = eng.forward(&qt, 1, true, nullptr, false, true);
                    qt = r.top1_id;
                    if (!std::isfinite(r.top1_logit)) finite_ok = false;
                    sum_qg += r.gpu_ms; sum_qt += r.total_ms;
                }
                std::printf("  QSA ctx=3072 | prefill=%.1f ms (%.1f t/s) | tg16 GPU=%.2f ms (%.2f t/s) Wall=%.2f ms (%.2f t/s) | finite=%s last_tok=%d\n",
                            pf_qsa, 3072.0 * 1000.0 / pf_qsa,
                            sum_qg / 16.0, 16000.0 / sum_qg, sum_qt / 16.0, 16000.0 / sum_qt,
                            finite_ok ? "OK" : "NAN!", qt);
                if (!finite_ok) ok = false;
            }
        }
        return ok ? 0 : 1;
    }

    // Mode::MicroBench — standalone kernel micro-benchmarks (SoA GEMV + Indirect Grouped MoE)
    const std::string shader_path = shader_dir + "/soa_kernels.metal";

    auto t0 = std::chrono::steady_clock::now();
    GGUFModel model;
    if (!model.load(shard1, shard2)) return 1;
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto &cfg = model.config();
    std::printf("[qwen4-m6-engine] Loaded GGUF (%zu tensors) in %.2f ms | arch=qwen4exp layers=%u+%u embd=%u experts=%u/%u ple_layers=%zu\n",
                model.tensors().size(), load_ms, cfg.n_layer, cfg.nextn_layers, cfg.n_embd,
                cfg.n_expert, cfg.n_expert_used, cfg.ple_layers.size());

    PLEPrefetcher ple;
    if (!ple.init(model)) return 1;
    std::vector<float> ple_vec(2048);
    ple.fetch_sync(100, 200, 300, ple_vec.data());
    auto tp0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0; k < 10; ++k) {
        auto tk = ple.prefetch_async(1000 + k, 2000 + k, 3000 + k);
        ple.collect(tk, ple_vec.data());
    }
    auto tp1 = std::chrono::steady_clock::now();
    double ple_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count() / 10.0;
    double ple_norm = 0.0;
    for (float v : ple_vec) ple_norm += v * v;
    std::printf("[ple_prefetch]    16-head IQ4_NL async prefetch avg = %.1f us/tok (L2=%.4f)\n", ple_us, std::sqrt(ple_norm));

    Metal4Context m4;
    if (!m4.init(shader_path)) return 1;
    std::printf("[metal4]          Device: %s | Native MTL4CommandQueue + ArgumentTable + ResidencySet READY\n",
                m4.device_name().c_str());

    auto pso_q8  = m4.get_pipeline("soa_q8_0_gemv");
    auto pso_q4k = m4.get_pipeline("soa_q4_k_gemv");
    auto pso_q6k = m4.get_pipeline("soa_q6_k_gemv");
    auto pso_moe_sort = m4.get_pipeline("moe_route_chunks");
    auto pso_moe_tok  = m4.get_pipeline("moe_iq3_xxs_per_token");
    auto pso_moe_grp  = m4.get_pipeline("moe_iq3_xxs_grouped");

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::printf("\n=== Lossless SoA Repacking + Native Metal 4 GEMV (Real Qwen4 Weights) ===\n");
    auto bench_gemv = [&](const char *tname, GGMLType expect) {
        const auto *td = model.find_tensor(tname);
        if (!td || td->type != expect) { std::printf("  missing %s\n", tname); return; }
        const uint32_t K = static_cast<uint32_t>(td->ne[0]);
        const uint32_t N = static_cast<uint32_t>(td->ne[1]);
        std::vector<float> hx(K), href(N);
        for (float &v : hx) v = dist(rng);

        M4Buffer bx = m4.alloc_buffer_with_data(hx.data(), hx.size() * 4);
        M4Buffer by = m4.alloc_buffer(N * 4);
        GemvParams gp{K, N, 1, 0};
        M4Buffer bgp = m4.alloc_buffer_with_data(&gp, sizeof(gp));

        auto r0 = std::chrono::steady_clock::now();
        double repack_ms = 0.0, gpu_ms = 0.0;
        if (expect == GGMLType::Q8_0) {
            auto soa = repack_q8_0(*td);
            repack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
            cpu_ref_q8_0_mv(*td, hx.data(), href.data(), N);
            M4Buffer bqs = m4.alloc_buffer_with_data(soa.qs.data(), soa.qs.size());
            M4Buffer bd  = m4.alloc_buffer_with_data(soa.d.data(),  soa.d.size() * 2);
            m4.commit_residency();
            auto run = [&](int iters) {
                m4.begin_frame();
                m4.set_pipeline(pso_q8);
                m4.set_arg_addr(0, bgp.gpu_addr); m4.set_arg_addr(1, bqs.gpu_addr);
                m4.set_arg_addr(2, bd.gpu_addr);  m4.set_arg_addr(3, bx.gpu_addr);
                m4.set_arg_addr(4, by.gpu_addr);
                for (int i = 0; i < iters; ++i)
                    m4.dispatch_tg((N + 3) / 4, 1, 1, 32, 2, 1);
                return m4.end_and_wait_ms();
            };
            run(10);
            gpu_ms = run(100) / 100.0;
        } else if (expect == GGMLType::Q4_K) {
            auto soa = repack_q4_k(*td);
            repack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
            cpu_ref_q4_k_mv(*td, hx.data(), href.data(), N);
            M4Buffer bqs = m4.alloc_buffer_with_data(soa.qs.data(), soa.qs.size());
            M4Buffer bm  = m4.alloc_buffer_with_data(soa.meta.data(), soa.meta.size() * sizeof(Q4KMeta));
            m4.commit_residency();
            auto run = [&](int iters) {
                m4.begin_frame();
                m4.set_pipeline(pso_q4k);
                m4.set_arg_addr(0, bgp.gpu_addr); m4.set_arg_addr(1, bqs.gpu_addr);
                m4.set_arg_addr(2, bm.gpu_addr);  m4.set_arg_addr(3, bx.gpu_addr);
                m4.set_arg_addr(4, by.gpu_addr);
                for (int i = 0; i < iters; ++i)
                    m4.dispatch_tg((N + 3) / 4, 1, 1, 32, 2, 1);
                return m4.end_and_wait_ms();
            };
            run(10);
            gpu_ms = run(100) / 100.0;
        } else if (expect == GGMLType::Q6_K) {
            auto soa = repack_q6_k(*td);
            repack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
            cpu_ref_q6_k_mv(*td, hx.data(), href.data(), N);
            M4Buffer bql = m4.alloc_buffer_with_data(soa.ql.data(), soa.ql.size());
            M4Buffer bqh = m4.alloc_buffer_with_data(soa.qh.data(), soa.qh.size());
            M4Buffer bsc = m4.alloc_buffer_with_data(soa.scales.data(), soa.scales.size());
            M4Buffer bd  = m4.alloc_buffer_with_data(soa.d.data(), soa.d.size() * 2);
            m4.commit_residency();
            auto run = [&](int iters) {
                m4.begin_frame();
                m4.set_pipeline(pso_q6k);
                m4.set_arg_addr(0, bgp.gpu_addr); m4.set_arg_addr(1, bql.gpu_addr);
                m4.set_arg_addr(2, bqh.gpu_addr); m4.set_arg_addr(3, bsc.gpu_addr);
                m4.set_arg_addr(4, bd.gpu_addr);  m4.set_arg_addr(5, bx.gpu_addr);
                m4.set_arg_addr(6, by.gpu_addr);
                for (int i = 0; i < iters; ++i)
                    m4.dispatch_tg((N + 3) / 4, 1, 1, 32, 2, 1);
                return m4.end_and_wait_ms();
            };
            run(10);
            gpu_ms = run(100) / 100.0;
        }
        double err = max_abs_diff(static_cast<const float *>(by.cpu_ptr), href.data(), N);
        double eff_bw = (static_cast<double>(td->nbytes) / 1e9) / (gpu_ms / 1e3);
        std::printf("  %-28s [%5ux%-5u %4s %5.1f MB] | repack=%4.1f ms | max_err=%.2e | Metal4=%.3f ms (%.1f GB/s)\n",
                    tname, K, N, get_type_info(expect).name, td->nbytes / 1e6, repack_ms, err, gpu_ms, eff_bw);
    };

    bench_gemv("blk.3.attn_q.weight",        GGMLType::Q8_0);
    bench_gemv("blk.0.attn_qkv_gate.weight", GGMLType::Q4_K);
    bench_gemv("blk.0.ssm_out.weight",       GGMLType::Q6_K);
    bench_gemv("blk.0.hc_attn_up.weight",    GGMLType::Q6_K);

    std::printf("\n=== GPU-Sorted Coalesced Grouped MoE (Real blk.0..3 ffn_down_exps IQ3_XXS, 256 Experts) ===\n");
    const auto *moe_td = model.find_tensor("blk.0.ffn_down_exps.weight");
    if (moe_td && moe_td->type == GGMLType::IQ3_XXS) {
        std::vector<M4Buffer> bqs_l, bgas_l, bd_l;
        uint32_t moe_K = 0, moe_N = 0, moe_E = 0;
        double r_ms_tot = 0.0;
        for (int L = 0; L < 4; ++L) {
            std::string tn = "blk." + std::to_string(L) + ".ffn_down_exps.weight";
            const auto *td = model.find_tensor(tn);
            if (!td || td->type != GGMLType::IQ3_XXS) continue;
            auto r0 = std::chrono::steady_clock::now();
            auto soa = repack_iq3_xxs(*td);
            r_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
            moe_K = soa.ne0; moe_N = soa.ne1; moe_E = soa.ne2;
            bqs_l.push_back(m4.alloc_buffer_with_data(soa.qs.data(), soa.qs.size()));
            bgas_l.push_back(m4.alloc_buffer_with_data(soa.gas.data(), soa.gas.size() * 4));
            bd_l.push_back(m4.alloc_buffer_with_data(soa.d.data(), soa.d.size() * 2));
        }
        const int n_layers_bench = static_cast<int>(bqs_l.size());
        std::printf("  Repacked %d real MoE layers (%ux%ux%u IQ3_XXS, %.1f MB total) in %.1f ms\n",
                    n_layers_bench, moe_K, moe_N, moe_E, n_layers_bench * 102.8, r_ms_tot);

        const uint32_t max_tok = 16, k_act = 8;
        std::vector<float> hx(max_tok * k_act * moe_K);
        for (float &v : hx) v = dist(rng);
        M4Buffer bx  = m4.alloc_buffer_with_data(hx.data(), hx.size() * 4);
        M4Buffer by1 = m4.alloc_buffer(max_tok * k_act * moe_N * 4);
        M4Buffer by2 = m4.alloc_buffer(max_tok * k_act * moe_N * 4);
        M4Buffer bids = m4.alloc_buffer(max_tok * k_act * 4);
        M4Buffer bchunks = m4.alloc_buffer(max_tok * k_act * 16);
        M4Buffer bgrp    = m4.alloc_buffer(max_tok * k_act * 4);
        M4Buffer bindir = m4.alloc_buffer(16);
        M4Buffer bmp   = m4.alloc_buffer(sizeof(MoeParams));
        m4.commit_residency();

        for (uint32_t n_tok : {2u, 4u, 7u, 12u, 16u}) {
            uint32_t *idp = static_cast<uint32_t *>(bids.cpu_ptr);
            std::unordered_set<uint32_t> uniq_check;
            for (uint32_t t = 0; t < n_tok; ++t) {
                std::unordered_set<uint32_t> used;
                uint32_t s = 0;
                while (s < k_act) {
                    uint32_t e = ((rng() % 100) < 70) ? (rng() % 32) : (rng() % 256);
                    if (used.insert(e).second) {
                        idp[t * k_act + s] = e;
                        uniq_check.insert(e);
                        s++;
                    }
                }
            }
            MoeParams mp{moe_K, moe_N, n_tok, k_act, moe_E, 16, 0, 0};
            std::memcpy(bmp.cpu_ptr, &mp, sizeof(mp));

            auto run_naive = [&](int iters) {
                m4.begin_frame();
                for (int i = 0; i < iters; ++i) {
                    int li = i % n_layers_bench;
                    m4.set_pipeline(pso_moe_tok);
                    m4.set_arg_addr(0, bmp.gpu_addr);       m4.set_arg_addr(1, bqs_l[li].gpu_addr);
                    m4.set_arg_addr(2, bgas_l[li].gpu_addr); m4.set_arg_addr(3, bd_l[li].gpu_addr);
                    m4.set_arg_addr(4, bids.gpu_addr);       m4.set_arg_addr(5, bx.gpu_addr);
                    m4.set_arg_addr(6, by1.gpu_addr);
                    m4.dispatch_tg((moe_N + 3) / 4, k_act, n_tok, 32, 2, 1);
                    m4.barrier_dispatch();
                }
                return m4.end_and_wait_ms();
            };

            auto run_grouped = [&](int iters) {
                m4.begin_frame();
                for (int i = 0; i < iters; ++i) {
                    int li = i % n_layers_bench;
                    m4.set_pipeline(pso_moe_sort);
                    m4.set_arg_addr(0, bmp.gpu_addr);     m4.set_arg_addr(1, bids.gpu_addr);
                    m4.set_arg_addr(2, bchunks.gpu_addr); m4.set_arg_addr(3, bgrp.gpu_addr);
                    m4.set_arg_addr(4, bindir.gpu_addr);
                    m4.dispatch_tg(1, 1, 1, 256, 1, 1);
                    m4.barrier_dispatch();

                    m4.set_pipeline(pso_moe_grp);
                    m4.set_arg_addr(0, bmp.gpu_addr);       m4.set_arg_addr(1, bqs_l[li].gpu_addr);
                    m4.set_arg_addr(2, bgas_l[li].gpu_addr); m4.set_arg_addr(3, bd_l[li].gpu_addr);
                    m4.set_arg_addr(4, bchunks.gpu_addr);    m4.set_arg_addr(5, bgrp.gpu_addr);
                    m4.set_arg_addr(6, bx.gpu_addr);         m4.set_arg_addr(7, by2.gpu_addr);
                    m4.dispatch_tg_indirect(bindir.gpu_addr, 32, 4, 1);
                    m4.barrier_dispatch();
                }
                return m4.end_and_wait_ms();
            };

            run_naive(1);
            run_grouped(1);
            double err = max_abs_diff(static_cast<const float *>(by1.cpu_ptr),
                                      static_cast<const float *>(by2.cpu_ptr),
                                      static_cast<size_t>(n_tok) * k_act * moe_N);

            run_naive(8); run_grouped(8);
            double a1 = run_naive(40), b1 = run_grouped(40), b2 = run_grouped(40), a2 = run_naive(40);
            double t_naive = 0.5 * (a1 + a2);
            double t_grp   = 0.5 * (b1 + b2);
            double speedup = (t_naive - t_grp) / t_naive * 100.0;
            std::printf("  n_tok=%2u (%3u pairs -> %2zu unique exps) | max_err=%.2e | 40L GPU: %5.2f ms -> %5.2f ms (%+5.1f%%, %.2fx)\n",
                        n_tok, n_tok * k_act, uniq_check.size(), err, t_naive, t_grp, speedup, t_naive / t_grp);
        }
    }

    ple.shutdown();
    return 0;
}
