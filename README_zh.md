# qwen4-m6-engine

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0_(No_Claude)-orange.svg)](./LICENSE)

[English](./README.md) | **简体中文**

面向 Apple Silicon 平台的独立、零外部依赖 **C++20 + 原生 Apple Metal 4.0** 推理引擎，支持 **Qwen4-35B-A3B（`UD-IQ2_M`）**。编译后的单一可执行文件约 **360 KB**，与 `llama.cpp` 保持数值无损对齐，并内置原生 BPE 分词器与 OpenAI 兼容流式 SSE HTTP 服务。

---

## 架构与核心实现

- **原生 Apple Metal 4.0 运行时（`MTLLanguageVersion4_0`）**
  基于 `MTL4CommandQueue`、`MTL4ArgumentTable`、`MTLResidencySet`、`MTLSharedEvent` 以及显式 `MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias` 内存屏障，将 40 层前向计算编码进紧凑命令流，降低逐算子 CPU 与驱动调度开销。
- **加载期无损 SoA 权重重排（Structure-of-Arrays）**
  针对模型使用的全部 7 种 GGUF 量化格式（`Q8_0`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ3_XXS`、`IQ3_S`、`IQ2_S`），在加载期流式重排为更利于 GPU 合并访存的 SoA 布局，提升 Apple Silicon 统一内存带宽利用率，同时保持反量化结果数学等价。
- **256 MB Best-Fit Metal 4 显存池 + `F_NOCACHE`**
  采用全局 Best-Fit 策略将静态权重装入 256 MB Metal 4 Arena，并对 Shard 1 启用 `fcntl(F_NOCACHE)` 以减少 macOS 页缓存重复占用。**`ctx=4096` 时 GPU 常驻内存为 14.32 GB，`ctx=16384` 时为 14.59 GB**，可在 24 GB 统一内存的 Mac 上稳定运行。
- **GPU 端间接分组 MoE 与硬件 MMA Prefill**
  实现了无原子操作、确定性的 GPU 端专家路由分块内核（`moe_route_chunks_c16`），配合 `dispatchThreadgroupsWithIndirectBuffer` 间接派发，以及面向稠密投影和 256 专家 MoE 的 FP32 `simdgroup_float8x8` 硬件矩阵乘（MMA）Prefill 内核。
- **QSA Lightning Indexer（`O(2048)` 稀疏长上下文注意力）**
  实现了 Qwen4 Sparse Attention（QSA）与并行二分查找 Top-512 块选择器，当上下文长度超过 2048 时自动切入 `O(2048)` 稀疏 FlashAttention，控制长上下文解码计算开销。
- **16 头 `IQ4_NL` PLE 异步预取器**
  对 Shard 2（约 11.5 GB 的 Per-Layer Embedding 表）采用按需 `pread` 流式读取，在解码阶段与 GPU 计算异步重叠，在 Prefill 阶段通过 GCD 并行批量读取（`pp512` 全部 PLE 耗时约 **6.5 ms**）。
- **无损投机解码（`Hybrid SAM + MTP`）**
  结合 $O(n)$ Token 后缀自动机（SAM，适合代码编辑、重构等存在上下文复现的场景）与模型原生 `blk.40` 多 Token 预测头（MTP），并实现了 Leviathan et al. (2023) 随机拒绝采样与残差重采样（支持 `temperature`、`top_p`、`top_k`、`min_p`、`seed`），在贪心与随机采样下均保持数学无损。
- **内置原生分词器与 OpenAI 兼容 HTTP/SSE 服务**
  提供零依赖 C++20 GPT-2/Qwen4 BPE 分词器（`248,320` 词表，`247,587` 条 merge，与 `llama_tokenize` 对比 750/750 tokens 零差异）及 POSIX TCP HTTP/1.1 服务，支持 `/health`、`/v1/models`、`/v1/chat/completions`、流式 SSE 输出以及 `<think>` → `reasoning_content` 拆分。

---

## 实测基准数据（Apple M6 Mac mini，24 GB 统一内存）

> 测试模型：`Qwen4-35B-A3B-UD-IQ2_M`（双分片 GGUF，40 层主干 + `blk.40` MTP，256 专家 / 每次激活 8 专家，Hyper-Connections + Gated DeltaNet SSM + Full Attention/QSA + 16-head PLE）。所有投机解码模式均已验证与 `n=1` 贪心基线逐 token 完全一致（`0` 差异）。

### 核心吞吐与内存占用

| 基准项 | GPU 吞吐 | 端到端 Wall 吞吐 | 说明 |
| --- | --- | --- | --- |
| `n=1 tg32`（单并发解码） | **48.37 t/s**（峰值 49.28） | **47.05 t/s** | 单步 GPU 20.67 ms，**14.32 GB** GPU 内存（`ctx=4096`） |
| `pp512`（`M=128` Prefill） | **370.4 t/s** | **368.6 t/s** | PLE 6.5 ms；`M=64` 与 `M=1` top-1 一致（`max_diff = 1.9e-4`） |
| `QSA ctx=3072` 长上下文 | **45.86 t/s**（`tg16`） | **329.5 t/s**（pf）/ **44.81 t/s**（`tg16`） | 启用 `O(2048)` 稀疏注意力，`finite=OK` |
| `ctx=16384` HTTP SSE（`--serve`） | — | **63.9 – 66.7 t/s** | **14.59 GB** GPU 内存，Hybrid SAM+MTP |

### 编程与代码编辑任务投机解码基准（`max_new=192`，无损）

| 任务场景 | `n=1` 基线速度 | 最佳无损模式 | 端到端速度 | 加速比 | 精确一致性 |
| --- | --- | --- | --- | --- | --- |
| `FromScratch_Python_LRU`（从零编写代码） | 45.28 t/s | `MTP k=2` | **73.90 t/s** | **1.63×** | 192/192（`0` diff） |
| `CodeEdit_BugFix_Python`（Python 修复与补全类型） | 45.14 t/s | `Hybrid SAM+MTP2` | **84.40 t/s** | **1.87×** | 192/192（`0` diff） |
| `CodeEdit_Refactor_Cpp`（C++ 代码重构） | 45.47 t/s | `Hybrid SAM+MTP2` | **108.24 t/s** | **2.38×** | 192/192（`0` diff，平均 6.16 tok/step） |

---

## 运行环境要求

- **硬件**：Apple Silicon Mac（运行 `UD-IQ2_M` 建议 24 GB 及以上统一内存）。
- **操作系统**：支持原生 **Metal 4.0**（`MTLLanguageVersion4_0`）的 macOS 26 及以上版本。
- **编译工具链**：Xcode Command Line Tools（支持 C++20 与 Objective-C++ ARC 的 `clang++`）。
- **模型权重**：`Qwen4-35B-A3B-UD-IQ2_M` 双分片 GGUF 文件（Shard 1 包含主干权重与词表，Shard 2 包含 `IQ4_NL` PLE 表）。

---

## 编译方式

```bash
./build.sh
```

无需额外第三方依赖，编译产物位于 `build/qwen4-m6-engine`（约 360 KB）。

---

## 使用说明

可通过 `--model-dir <目录>` 或环境变量 `export QWEN4_MODEL_DIR=/path/to/UD-IQ2_M` 指定模型目录。程序会自动查找目录内的双分片 `.gguf` 文件，也可通过 `--shard1` / `--shard2` 手动指定路径。

### 1. 启动 OpenAI 兼容 HTTP / SSE 服务（`--serve`）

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

流式对话调用示例：

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用 Python 写一个线程安全的 LRU Cache"}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true,
    "enable_thinking": false
  }'
```

支持的接口与常用参数：
- `GET /health`：健康检查与服务状态。
- `GET /v1/models`：返回当前已加载的模型信息。
- `POST /v1/chat/completions`：支持 `stream`、`temperature`、`top_p`、`top_k`、`min_p`、`seed`、`max_tokens`、`enable_thinking`（思考模式开关），开启思考时自动将 `<think>...</think>` 拆分至 `reasoning_content` 字段，并在响应中附带 `timings` 统计。

### 2. 端到端性能基准测试（`--bench`）

测试 `n=1 tg32`、`n=4/8` 投机验证、`M=64` vs `M=1` 精度一致性、`pp512` Prefill 以及 `ctx=3072` QSA 长上下文性能：

```bash
./build/qwen4-m6-engine --bench --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M
```

### 3. 投机解码编码任务测试（`--spec-bench`）

读取格式为 `任务名|token_id1 token_id2 ...` 的文本文件，对比 `n=1` 基线、`MTP k=1/2/3` 与 `Hybrid SAM+MTP2/3` 的吞吐与一致性：

```bash
./build/qwen4-m6-engine --spec-bench \
  --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M \
  --prompts /path/to/bench_prompts.txt \
  --max-new 192
```

### 4. 原生分词器自检（`--test-tok`）

```bash
./build/qwen4-m6-engine --test-tok --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M
```

### 5. 逐层黄金参考精度校验（`--verify`）

`tools/` 目录提供了可选的 `llama.cpp` 辅助工具（`dump_ref.cpp`、`dump_mtp.cpp`、`tokenize_bench.cpp`），可用于导出黄金参考 `.f32` 检查点并执行逐层数值比对：

```bash
./build/qwen4-m6-engine --verify \
  --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M \
  --golden-dir /path/to/golden_ref
```

### 6. 底层算子微基准测试（`--micro-bench`）

单独测试 SoA GEMV（`Q8_0`/`Q4_K`/`Q6_K`）与 GPU 端分组 MoE 间接派发的带宽与精度：

```bash
./build/qwen4-m6-engine --micro-bench --model-dir /path/to/Qwen4-35B-A3B-UD-IQ2_M
```

### 常用命令行参数一览

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `-m, --model-dir <dir>` | 模型目录（也可通过 `QWEN4_MODEL_DIR` 设置） | — |
| `--shard1 / --shard2 <file>` | 手动指定双分片 GGUF 路径 | 自动探测 |
| `--shader-dir <dir>` | Metal 着色器目录（也可通过 `QWEN4_SHADER_DIR` 设置） | 自动定位 |
| `-c, --ctx-size <n>` | 上下文长度 | `--serve`: `16384`，其余 `4096` |
| `-H, --host <addr>` | HTTP 服务监听地址 | `127.0.0.1` |
| `-p, --port <port>` | HTTP 服务监听端口 | `8080` |
| `--spec-mode <0\|1\|2>` | 投机模式：`0`=关闭，`1`=MTP，`2`=Hybrid SAM+MTP | `2` |
| `--mtp-k <n>` | MTP 连续草稿步数 | `2` |
| `--sam-k <n>` | SAM 后缀自动机最大草稿长度 | `7` |

---

## 目录结构

```text
qwen4-m6-engine/
├── build.sh                  # 零依赖 clang++ 编译脚本
├── LICENSE                   # MIT + NO CLAUDE License (MITNC-1.0)
├── THIRD_PARTY_NOTICES.md    # ggml 量化码表原版 MIT 声明
├── README.md                 # 英文说明文档
├── README_zh.md              # 简体中文完整说明文档
├── src/
│   ├── gguf.{hpp,cpp}        # 零拷贝 GGUF v3 解析器 + Shard 1 F_NOCACHE 加载
│   ├── metal4_ctx.{hpp,mm}   # 原生 Metal 4.0 运行时 + 256 MB Best-Fit 显存池
│   ├── repacker.{hpp,cpp}    # 加载期无损 SoA 权重重排器（支持 7 种量化格式）
│   ├── ple_prefetch.{hpp,cpp}# 16 头 IQ4_NL PLE 异步/批量预取器
│   ├── qwen4_engine.{hpp,cpp}# 40 层 Qwen4 + blk.40 MTP + QSA + 投机解码主引擎
│   ├── sam_drafter.hpp       # O(n) Token 后缀自动机（SAM）草稿器
│   ├── sampler.hpp           # 无损随机采样与投机拒绝/残差重采样器
│   ├── tokenizer.{hpp,cpp}   # 原生 C++20 Qwen4 BPE 分词器与 UTF-8 流式解码器
│   ├── http_server.{hpp,cpp} # OpenAI 兼容 HTTP/1.1 + 流式 SSE 服务器
│   └── main.cpp              # 命令行入口
├── shaders/
│   ├── quant_tables.metal    # IQ2_S / IQ3_S 量化码表
│   ├── soa_kernels.metal     # SoA GEMV 与分组 MoE 微内核
│   ├── qwen4_ops.metal       # 核心基础算子（HC、Gated DeltaNet SSM、RoPE、FlashAttn、Router）
│   ├── qwen4_fast.metal      # 融合解码与投机验证内核
│   ├── qwen4_prefill.metal   # FP32 simdgroup_float8x8 MMA Prefill 与 Chunk-16 MoE 内核
│   └── qwen4_qsa.metal       # QSA Lightning Indexer 与 O(2048) 稀疏 FlashAttention 内核
└── tools/                    # 可选的 llama.cpp 对齐校验与 prompt 分词辅助工具
```

---

## 开源协议与第三方声明

- 本项目原创代码、Metal 4.0 着色器、运行时与文档采用 **MIT + NO CLAUDE License（`MITNC-1.0` / `SPDX-License-Identifier: LicenseRef-MITNC-1.0`）** 开源，完整条款请参见 [LICENSE](./LICENSE)。
- 代码中引用的 `ggml` 量化查找码表仍遵循其原始 **MIT 协议**，详见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
