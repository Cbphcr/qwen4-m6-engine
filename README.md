# qwen4-m6-engine

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0_(No_Claude)-orange.svg)](./LICENSE)

**English** | [简体中文](./README_zh.md)

A standalone, zero-dependency **C++20 + native Apple Metal 4.0** inference engine for **Qwen4-35B-A3B (`UD-IQ2_M`)** on Apple Silicon (~360 KB compiled binary, numerically lossless against `llama.cpp`).

---

## Architecture & Highlights

- **Native Metal 4.0 Runtime (`MTLLanguageVersion4_0`)**: Built directly on `MTL4CommandQueue`, `MTL4ArgumentTable`, `MTLResidencySet`, `MTLSharedEvent`, and explicit `MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias` barriers to reduce per-dispatch CPU and driver overhead.
- **Load-Time SoA Weight Repacking**: Repacks all 7 GGUF quantization formats used by the model (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`) into Structure-of-Arrays layouts at load time for coalesced GPU memory reads while keeping dequantization numerically identical.
- **256 MB Best-Fit Metal 4 Arena + `F_NOCACHE`**: Packs static weights into 256 MB arenas via global best-fit allocation and opens Shard 1 with `F_NOCACHE` to avoid duplicate macOS page-cache residency (**14.32 GB** resident GPU memory at `ctx=4096`, **14.59 GB** at `ctx=16384`, fitting within 24 GB Unified Memory Macs).
- **GPU-Driven Indirect Grouped MoE & Hardware-MMA Prefill**: Uses deterministic, atomic-free expert chunk routing (`moe_route_chunks_c16`), indirect dispatch (`dispatchThreadgroupsWithIndirectBuffer`), and FP32 `simdgroup_float8x8` MMA kernels for dense projections and 256-expert MoE blocks.
- **QSA Lightning Indexer (`O(2048)` Sparse Attention)**: Implements Qwen4 Sparse Attention with parallel binary-search Top-512 block selection for `kv_len > 2048`, bounding long-context attention cost.
- **16-Head `IQ4_NL` PLE Prefetcher**: Streams Shard 2 (11.5 GB) via lazy `pread`, overlapping reads with GPU execution during decode and using batched GCD reads during prefill (`pp512` PLE overhead: **6.5 ms**).
- **Lossless Speculative Decoding (`Hybrid SAM + MTP`)**: Combines an $O(n)$ Token Suffix Automaton (SAM) with native `blk.40` Multi-Token Prediction (MTP) and exact Leviathan et al. (2023) stochastic rejection/residual resampling (`temperature`, `top_p`, `top_k`, `min_p`, `seed`).
- **Built-In Tokenizer & OpenAI-Compatible HTTP/SSE Server**: Includes a C++20 GPT-2/Qwen4 BPE tokenizer (`248,320` vocab, 0/750 token diff vs `llama_tokenize`) and a POSIX TCP HTTP/1.1 server supporting `/health`, `/v1/models`, `/v1/chat/completions`, SSE streaming, and `<think>` → `reasoning_content` splitting.

---

## Benchmarks (Apple M6, 24 GB Unified Memory)

> Model: `Qwen4-35B-A3B-UD-IQ2_M` (2-shard GGUF, 40 layers + `blk.40` MTP, 256 experts / 8 active, Hyper-Connections + Gated DeltaNet SSM + Full Attention/QSA + 16-head PLE). All speculative decoding modes were verified to match the `n=1` greedy baseline with `0` token diffs.

### Core Throughput & Memory

| Benchmark | GPU Throughput | Wall Throughput | Notes |
| --- | --- | --- | --- |
| `n=1 tg32` (single-token decode) | **48.37 t/s** (peak 49.28) | **47.05 t/s** | 20.67 ms GPU/tok, **14.32 GB** GPU RAM (`ctx=4096`) |
| `pp512` (`M=128` prefill) | **370.4 t/s** | **368.6 t/s** | PLE 6.5 ms; `M=64` vs `M=1` top-1 exact (`max_diff = 1.9e-4`) |
| `QSA ctx=3072` prefill / `tg16` | **45.86 t/s** (`tg16`) | **329.5 t/s** (pf) / **44.81 t/s** (`tg16`) | `O(2048)` sparse attention active, `finite=OK` |
| `ctx=16384` HTTP SSE (`--serve`) | — | **63.9 – 66.7 t/s** | **14.59 GB** GPU RAM, Hybrid SAM+MTP |

### Coding & Code-Editing Speculative Benchmark (`max_new=192`, Lossless)

| Task | `n=1` Baseline | Best Lossless Mode | Wall Speed | Speedup | Exact Match |
| --- | --- | --- | --- | --- | --- |
| `FromScratch_Python_LRU` | 45.28 t/s | `MTP k=2` | **73.90 t/s** | **1.63×** | 192/192 (`0` diff) |
| `CodeEdit_BugFix_Python` | 45.14 t/s | `Hybrid SAM+MTP2` | **84.40 t/s** | **1.87×** | 192/192 (`0` diff) |
| `CodeEdit_Refactor_Cpp` | 45.47 t/s | `Hybrid SAM+MTP2` | **108.24 t/s** | **2.38×** | 192/192 (`0` diff, 6.16 tok/step) |

---

## Requirements

- **Hardware**: Apple Silicon Mac (24 GB+ Unified Memory recommended for `UD-IQ2_M`).
- **OS**: macOS 26+ with native **Metal 4.0** support (`MTLLanguageVersion4_0`).
- **Toolchain**: Xcode Command Line Tools (`clang++` with C++20 and Objective-C++ ARC support).
- **Model**: 2-shard GGUF weights for `Qwen4-35B-A3B-UD-IQ2_M` (Shard 1: weights + tokenizer, Shard 2: `IQ4_NL` PLE tables).

---

## Build

```bash
./build.sh
```

Produces a single standalone binary at `build/qwen4-m6-engine`.

---

## Usage

Pass `--model-dir <path>` or set `export QWEN4_MODEL_DIR=/path/to/UD-IQ2_M`. The engine automatically locates the two `.gguf` shards in the directory, or you can pass `--shard1` and `--shard2` explicitly.

### 1. Start OpenAI-Compatible HTTP Server (`--serve`)

```bash
./build/qwen4-m6-engine --serve \
  --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 16384 \
  --spec-mode 2 \
  --mtp-k 2 \
  --sam-k 7
```

Example streaming request:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a thread-safe Python LRU cache."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true,
    "enable_thinking": false
  }'
```

### 2. End-to-End Benchmark (`--bench`)

```bash
./build/qwen4-m6-engine --bench --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M
```

### 3. Tokenizer Self-Test (`--test-tok`)

```bash
./build/qwen4-m6-engine --test-tok --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M
```

### 4. Golden Reference Parity Verification (`--verify`)

Optional utilities in `tools/` (`dump_ref.cpp`, `dump_mtp.cpp`, `tokenize_bench.cpp`) can be compiled against `llama.cpp` to export golden `.f32` checkpoints for layer-by-layer parity checks:

```bash
./build/qwen4-m6-engine --verify \
  --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M \
  --golden-dir /path/to/golden_ref
```

---

## Project Structure

```text
qwen4-m6-engine/
├── build.sh                  # Zero-dependency clang++ build script
├── LICENSE                   # MIT + NO CLAUDE License (MITNC-1.0)
├── THIRD_PARTY_NOTICES.md    # ggml MIT License notices for quantization codebooks
├── README.md                 # English documentation
├── README_zh.md              # Simplified Chinese documentation
├── src/
│   ├── gguf.{hpp,cpp}        # Zero-copy GGUF v3 parser + F_NOCACHE Shard 1 loader
│   ├── metal4_ctx.{hpp,mm}   # Native Metal 4.0 runtime + 256 MB Best-Fit Arena allocator
│   ├── repacker.{hpp,cpp}    # Load-time lossless SoA weight repacker (7 quant types)
│   ├── ple_prefetch.{hpp,cpp}# 16-head IQ4_NL async/batch PLE prefetcher
│   ├── qwen4_engine.{hpp,cpp}# 40-layer Qwen4 + blk.40 MTP + QSA + speculative engine
│   ├── sam_drafter.hpp       # O(n) Token Suffix Automaton drafter
│   ├── sampler.hpp           # Lossless stochastic + speculative rejection sampler
│   ├── tokenizer.{hpp,cpp}   # Native C++20 Qwen4 BPE tokenizer + UTF-8 stream decoder
│   ├── http_server.{hpp,cpp} # OpenAI-compatible HTTP/1.1 + Streaming SSE server
│   └── main.cpp              # CLI entry point
├── shaders/
│   ├── quant_tables.metal    # IQ2_S / IQ3_S quantization codebooks
│   ├── soa_kernels.metal     # SoA GEMV & grouped MoE micro-kernels
│   ├── qwen4_ops.metal       # Core ops (HC, Gated DeltaNet SSM, RoPE, FlashAttn, Router)
│   ├── qwen4_fast.metal      # Fused decode & speculative verify kernels
│   ├── qwen4_prefill.metal   # FP32 simdgroup_float8x8 MMA prefill & Chunk-16 MoE
│   └── qwen4_qsa.metal       # QSA Lightning Indexer & O(2048) sparse FlashAttention
└── tools/                    # Optional llama.cpp parity & prompt tokenization helpers
```

---

## License

This project is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`)**. See [LICENSE](./LICENSE) for the full text.

Quantization codebook lookup tables derived from `ggml` remain under the original **MIT License**; see [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for details.
