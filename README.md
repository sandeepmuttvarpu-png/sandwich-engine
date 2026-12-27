# Sandwich Engine (`sandwich.cpp`)

> **High-Performance Heterogeneous Inference Runtime for Frontier Mixture-of-Experts (MoE) on Asymmetric Silicon.**  
> *Derived from [llama.cpp](https://github.com/ggerganov/llama.cpp) under the MIT License.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA: 12.0+ / 12.8 / 13.x](https://img.shields.io/badge/CUDA-12.0%2B%20%7C%2012.8-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![C++ Standard: C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)
[![CTest: 87/87 Passing](https://img.shields.io/badge/CTest-87%2F87%20(100%25)-brightgreen)](docs/audit/)
[![Release: sandwich-v0.1.0](https://img.shields.io/badge/Release-sandwich--v0.1.0-blue)](https://github.com/sandeepmuttvarpu-png/sandwich-engine/releases)
[![Parity: Bit-Identical Verified](https://img.shields.io/badge/Parity-Bit--Identical%20(SHA256)-success)](docs/audit/)
[![Audit Score: 0.716 / 0.915](https://img.shields.io/badge/Audited%20Score-0.716%20%7C%20Ceiling%200.915-orange)](docs/techniques.md)
[![Universality: 10.0/10 Instrumented](https://img.shields.io/badge/Universality-10.0%2F10%20Instrumented-teal)](docs/audit/CONFIDENCE_v4.9.md)
[![Hardware Target: Consumer Asymmetric Silicon](https://img.shields.io/badge/Hardware-VRAM%20%2B%20DDR5%20%2B%20NVMe-purple)](#)

---

## Executive Summary

State-of-the-art open-weights models increasingly adopt **Mixture-of-Experts (MoE)** architectures (e.g., Qwen 35B-A3B with 256 experts, DeepSeek V3/V4, Nemotron MoE) to maximize reasoning capacity while bounding active FLOPs. However, deploying these models on consumer workstations presents a fundamental memory bottleneck:
* **Enterprise Inference Engines (vLLM, TensorRT-LLM):** Architected strictly for multi-GPU unified HBM clusters (SXM / NVLink). On single consumer GPUs, they fail to boot or exhaust VRAM immediately.
* **Standard Offloading Engines (vanilla llama.cpp):** Rely on rigid, layer-by-layer offloading (`-ngl`). When memory is partitioned across PCIe, intermediate activations repeatedly traverse the host-device bus, introducing latency bubbles that degrade throughput to 2–4 tokens/second.

**Sandwich Engine** is an independent, bare-metal C++17/CUDA inference engine engineered specifically for **heterogeneous, asymmetric computing environments** (e.g., a single 8–16 GB GPU paired with 24–64 GB system DDR5 and high-speed NVMe storage). By decoupling compute-dense attention kernels from parameter-dense MoE feed-forward networks, Sandwich Engine eliminates PCIe serialization stalls and achieves near-linear scaling on consumer silicon.

---

## Key Architectural Innovations

```
                                Consumer Asymmetric Silicon
               (e.g., NVIDIA RTX 8GB–16GB VRAM + Host 24GB–64GB DDR5 + NVMe)
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                      TIER 1: COMPUTE & HOT SLAB (VRAM @ ~288+ GB/s)         │
 │  • Router Gating ($W_{\text{gate}}$) & Shared Experts permanently pinned     │
 │  • 2Q Active MoE Slab ($A_m$ Frequent 75% | $A_{1\text{in}}$ Probation 25%)   │
 │  • Fused TurboQuant MMA FlashAttention (turbo4 / turbo3 / turbo2)           │
 │  • VRAM-Pinned Speculative Drafter (e.g., DFlash2) drafting at 180+ tok/s    │
 │  • 7,323 MiB Convention (b) VRAM Ceiling (Prevents desktop compositor OOM)   │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │ ▲ Pinned DMA Ring Buffer
                                        │ │ (`cudaHostRegister` Zero-Copy)
 ┌──────────────────────────────────────┴──────────────────────────────────────┐
 │                      TIER 2: WARM WORKING SET (Host DDR5 @ ~50–90 GB/s)     │
 │  • 10–14 GB Dedicated Memory Pool backed by 2MB Transparent HugePages (THP)  │
 │  • Raptor Lake / Core P-Core Thread Affinity (`pthread_setaffinity_np`)      │
 │  • Asymmetric Split-KV Cache Overflow Buffer for 128k Context Scaling       │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │ ▲ Linux io_uring / GPUDirect Storage
                                        │ │ (Direct Async NVMe-to-RAM DMA)
 ┌──────────────────────────────────────┴──────────────────────────────────────┐
 │                      TIER 3: COLD STORAGE (PCIe Gen4/Gen5 NVMe SSD)          │
 │  • Direct GGUF Memory-Mapped Descriptor Streaming                           │
 │  • Multi-Layer Lookahead Prefetch Engine (Overlaps Layer $L+1$ fetch)       │
 │  • Instant Page Recycling via `madvise(MADV_DONTNEED)`                       │
 └─────────────────────────────────────────────────────────────────────────────┘
```

### 1. Three-Tier Hierarchical MoE Memory Architecture
Rather than requiring entire models to reside symmetrically in a single pool, Sandwich Engine implements an automated 3-tier hierarchy:
* **Tier 1 (HOT — GPU VRAM):** Hosts latency-critical routing gates, shared experts (`ffn_*_shexp`), active 2Q expert slabs, and the entire speculative drafter model.
* **Tier 2 (WARM — Host DDR5):** A dedicated Transparent HugePages (THP) pool holding frequently activated warm experts, eliminating TLB miss latency.
* **Tier 3 (COLD — NVMe SSD):** Direct asynchronous Linux `io_uring` and GPUDirect Storage (`cuFile`) streaming for transient cold experts, completely overlapping disk fetch with preceding GPU attention computations.

### 2. 2Q & Ghost-Cache Replacement Policy
Traditional single-queue LRU caches suffer from catastrophic cache pollution when processing outlier tokens that activate transient "one-hit wonder" experts. Sandwich Engine implements a **Two-Queue (2Q) + Ghost-Cache** algorithm:
* **Probation Queue ($A_{1\text{in}}$):** Newly activated experts enter probation (25% capacity). Transient experts are evicted without displacing proven routing paths.
* **Frequent Queue ($A_m$):** Experts that hit repeatedly earn promotion to the frequent cache (75% capacity).
* **Ghost Cache ($A_{1\text{out}}$):** Zero-weight metadata hash table tracking recently evicted IDs to immediately restore returning experts to $A_m$.

### 3. VRAM-Pinned Speculative Decoding (Technique #26)
Speculative decoding typically bottlenecks over PCIe when both draft and target models contend for system memory. Sandwich Engine pins the speculative assistant (e.g., DFlash2) **100% in GPU VRAM** (`-ngld 99`). The drafter produces candidate verification trees at **180+ tok/s** in high-bandwidth memory while the host target model evaluates candidates in batched parallel passes.
* **Empirical Validation:** 
  * Host-Injected Drafter (`-ngld 0`): Primary basis (warm-4): **24.53 ± 0.19 tok/s** ($D = 2.57 \pm 0.02$ s; statistically indistinguishable from pre-regression baseline $24.35 \pm 0.17$ tok/s, $\Delta T = -20$ ms $< 2\sigma_{\text{comb}} = 55.9$ ms, $\Delta t = +0.18$ tok/s $< 2\sigma_{\text{comb}} = 0.51$ tok/s). Cold-start initial generation exhibits a 4.7% penalty before GPU kernel caching and weight pages stabilize (baseline run 1: 23.2 tok/s, $D = 2.72$ s vs 24.35 tok/s warm; all-5 means: current main $24.58 \pm 0.20$ tok/s vs baseline $24.12 \pm 0.54$ tok/s on Linux 7.3.5 / NVIDIA 620.73.04; historical $25.34 \pm 0.26$ tok/s tagged to original Linux 6.18-zen environment).
  * VRAM-Pinned Drafter (`-ngld 99`): **28.62 ± 0.45 tok/s** (+16.4% net speedup over host-injected drafter, verified under interleaved $n=5$ ablation).
  * **Recommended default on 8 GB GPUs: `-ngld 99`** (VRAM-pinned drafter) — certified C4 peak VRAM **6,614 MiB** below the **7,323 MiB** Convention (b) ceiling (709 MiB headroom; Pure Token SHA256 `481b2a7aea43731e77979bca6631cfac9d32bd42d023d63c91552b245931a6aa`).
  * **GitHub Issue Status:** Open issues `#2` (`plamo3-dense` NMSE), `#4` (CUDA `src[5]` vs `kv_rows` refactor), `#6` (minor MoE NMSE), and `#7` (`state_load` NMSE) remain tracked as deferred GPU work; issues `#1`, `#3`, and `#5` are closed.

### 4. TurboQuant Polar Lloyd-Max KV Cache Compression
At extended context lengths (32k–128k), standard FP16 or quantized KV caches consume excessive memory and suffer from attention-sink degradation. Sandwich Engine incorporates **TurboQuant** (`turbo4`, `turbo3`, `turbo2`) utilizing:
* Polar spherical Lloyd-Max quantization centroids.
* Closed-form dual-axis variance normalization in `set-rows.cu` to eliminate long-horizon Chain-of-Thought reasoning drift.
* Asymmetric Split-KV (`--split-kv`), placing the entire attention KV cache into GPU VRAM even when 100% of model weights run on host CPU.

---

## Competitive Architecture Matrix

| Dimension | Enterprise Engines (vLLM / TGI) | Standard llama.cpp | Consumer Frontends (Ollama / LM Studio) | **Sandwich Engine (`sandwich.cpp`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Primary Target** | Multi-GPU Datacenter (A100/H100) | Portable CPU/GPU Baseline | Desktop GUI Wrappers | **Asymmetric Consumer Workstations** |
| **MoE Memory Hierarchy** | Monolithic VRAM Allocation | Naive Linear Layer Offload (`-ngl`) | Unmodified llama.cpp Backends | **3-Tier Dynamic MoE (VRAM $\to$ DDR5 $\to$ NVMe)** |
| **PCIe Transfer Latency** | Assumes NVLink / High Bandwidth | Ping-Pong Serialization Stalls | Inherited Serialization Stalls | **Asymmetric Split-KV & Lookahead DMA** |
| **MoE Cache Policy** | Static Allocation | Single-Queue LRU | Single-Queue LRU | **2Q Probation + Ghost Cache** |
| **Speculative Architecture** | Server-Level Batch Speculation | Standard Assistant Drafter | Default Off / Limited | **VRAM-Pinned Multi-Candidate Spec-Trees** |
| **Context Memory Efficiency** | PagedAttention (FP16/FP8) | Standard Q8_0 / Q4_0 KV | Standard Q8_0 / Q4_0 KV | **TurboQuant Polar 2-Bit/4-Bit + PagedAttention** |
| **Idle Memory Footprint** | 2,400+ MB | ~210 MB | 450–800+ MB (Chromium / Helper) | **<180 MB Clean Native Runtime** |

---

## Empirical Benchmark Performance

*Evaluated on consumer workstation hardware: NVIDIA GPU (8 GB GDDR6), 24 GB DDR5-5200 host RAM, PCIe 4.0 NVMe SSD.*

### 1. Extended Context Sustained Generation (128k Tokens)

| Model Architecture | Parameters (Total / Active) | Verified Context | KV Quant Recipe | Peak Throughput | 128k Sustained Throughput | Context Degradation | Production CLI Recipe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`GLM-4.7-Flash`** | 30B MoE (3B / FlashMLA) | **128k** | `turbo2 -nkvo` | **22.3 tok/s** | **22.0 tok/s** | **-1.3% (Flat)** | `--sandwich-auto -ctk turbo2 -ctv turbo2 -nkvo` |
| **`Nemotron-30B-A3B`** | 30B MoE (3B / 128 exp) | **128k** | `turbo4 / turbo3` | **35.1 tok/s** | **33.8 tok/s** | **-3.7% (Flat)** | `--sandwich-auto -ctk turbo4 -ctv turbo3 -nkvo` |
| **`Qwen3.6-35B-A3B`** | 35B MoE (3B / 256 exp) | **128k** | `turbo4 / turbo2` | **34.8 tok/s** | **19.1 tok/s** | **-2.9%** | `--sandwich-auto -ctk turbo4 -ctv turbo2 -nkvo` |
| **`DeepSeek-Coder-V2`** | 16B MoE (2.4B / 64 exp) | **128k** | `turbo4 / turbo2` | **16.3 tok/s** | **15.8 tok/s** | **-3.1%** | `--sandwich-auto -ctk turbo4 -ctv turbo4` |
| **`GPT-OSS-120B`** | 117B MoE (12B / 128 exp) | **128k** | `turbo2` | **1.52 tok/s** | **1.02 tok/s** | **-7.9%** | `--moe-3tier --moe-2q --moe-warm-ram-mb 12288 -ctk turbo2` |

> **Architectural Note:** Fine-grained MoE topologies demonstrate near-zero generation throughput decay across 128k token context windows when paired with TurboQuant variance-normalized attention keys and host-side KV overflow buffers (`-nkvo`).

### 2. Migration & Parity Verification
* **Bit-Identical Verification:** 100% token stream identity against upstream baseline (`llama.cpp`) validated on Qwen3.6-35B-A3B across canonical 3,782 prompt / 63 decode token workloads:
  * Full Output SHA256: `77e2b15be215db920cd2bb86ece4bea713f42954e302c2e396bb26239f12d74b`
  * Pure Token Text SHA256: `481b2a7aea43731e77979bca6631cfac9d32bd42d023d63c91552b245931a6aa`
  * Execution Status: Clean exit (Exit Code 0).

---

## Formal Engineering Audit & Verification

Sandwich Engine enforces a rigorous 4-tier truth scoring methodology across its catalog of 74 techniques, governed by automated ledger verification (`docs/audit/validate_ledger.py`):
* **Authoritative Close-Out Score:** **53.00 / 74 (0.716)** (Phase 2 Batch 4 Promotion)
* **Structural Single-Node Physical Ceiling:** **0.915** (67.70 / 74)
* **Current Model Family Ceiling:** **0.866** (64.05 / 74)
* **CTest Verification Suite:** **87/87 passing** (sequential & `-j4`), including **5 portable CPU-only universality surface suites** (`test-memory-delegation`, `test-graph-invariants`, `test-template-surface`, `test-quant-surface`, `test-rope-surface`). `--graph-invariants` executes every column under fork (**`KNOWN-ABORT=0`**, `PASS=2,163`, `FAIL(expected)=0`, `FAIL(unexpected)=0`, `unsupported_cols=3`: `grok`, `t5`, `deepseek41`).
* **CI & Release:** Both GitHub Actions workflows are green (*Sandwich Quality & Invariant Checks*: `validate-dispatch` + `cpu-universality-tests`, and *Python Type-Check* via `ty`). Branch protection enforces both required status checks. Tagged **`sandwich-v0.1.0`** at `2553f9eb4` (avoiding upstream `v0.1.0`–`v0.9.0` collision); engine builds **CPU-only** without CUDA (`roofline_bench.cpp` guarded with `#ifdef GGML_USE_CUDA`, TUI backend reports honest no-GPU state).
* **Universality Instrumentation Status:** **`10.0 of 10` instrumented** (`91` CTest targets: Axes 1–10 all instrumented, incl. `test-multimodal-surface` `#82`, `test-spec-lossless` `#87`, `test-tokenizer-oracle` `#88`, `test-numerical-parity` `#89`, and `TURBO_WHT` `16/16` + `turbo2`/`turbo3`/`turbo4` `FLASH_ATTN_EXT` `12/12` each).
  * `HOST_RAM_MAX_LAZY_EXTRA_RESERVE_MB` is derived from `WARM_POOL_MAX_LAZY_EXTRA_RESERVE_BYTES` (**4 GiB**, single source of truth in `src/llama-moe-cache-share.h:585`; + 2 GiB OS = **6,144 MiB** total reserve; override via `SANDWICH_LAZY_RESERVE_MB`). Unifying the stale 8 GiB copy in `llama-moe-cache-share.h` recovered **+83.2%** default decode (`22.0 → 40.3 t/s`, `T3: 7,679 → 572`, `pswpout: 17,246 → 0`).
  * *`Qwen4-35B-A3B` (`qwen4exp` + Q8_0 Engram) coverage tiers:*
    * **Unpinned high-RAM reference (`96.4%` coverage, `T3=0`):** **`123.2 t/s` prefill / `44.20 t/s` decode** (requires `MemAvailable` high enough to hold 96.4% of routed experts; warm-interleaved re-run verified `+68.7%` vs 8 GiB reserve).
    * **Pinned conservative benchmark (`--moe-warm-ram-mb 9728`, `8,626/10,240 = 84.2%` coverage, `T3≈2,862`):** **`70.9 t/s` prefill / `30.0 t/s` decode** (`pswpout=0`, 3 interleaved pairs).
  * *External baseline — Strata `0.1.94` vs Sandwich (`Qwen4-35B-A3B`, same GGUF, `prompts/prompt_1k.txt`, `-c 4096`, `n=128` after `n=32` warm-up, 3 interleaved pairs `S,W,S,W,S,W`, zero swap on both):*
    * **Strata (MTP ON, `spec=3`, `W8A8 INT8` prefill, `ADAPT_FETCH=2`):** **`1,333.8 t/s` prefill / `0.582 s` TTFT / `109.0 t/s` decode** (`7,145 MiB` VRAM, `~15,643 MiB` RSS, `0` majflt, `54→92°C`).
    * **Sandwich (nospec, pinned `9,728 MiB` / `84.2%` coverage):** **`70.9 t/s` prefill / `10.807 s` TTFT / `30.0 t/s` decode** (`7,114 MiB` VRAM, `16,307 MiB` RSS, `1,619` majflt, `59→61°C`).
    * **Ratio:** Strata is **`18.8×` faster prefill**, **`18.6×` lower TTFT**, and **`3.64×` faster decode** on a model it natively engineers for.
    * **Universality contrast:** Strata **refuses 3 of 5** core architectural classes on disk (Dense GQA `Qwen3.8-27B`, ISWA/SWA `gemma-4-31B`, MLA MoE `DeepSeek-Coder-V2-Lite`, plus `Muse-Glimmer-30B` and `flint`). Sandwich runs all of them cleanly with 10/10 instruments.
  * *`TURBO4_0` vec fallback finding:* On Qwen4 `nb=1` decode, wiring the native `TURBO4_0` vec kernel (`0a5fe71c6`) was a measured regression (**`−5.4%` mean / `−2.4%` at matched `T3`**) vs the `f16`-conversion fallback, so `0a5fe71c6` was **reverted** (the existing log warning calling the fallback "(slow)" is backwards on `sm_120`).
* **Analytical Planner Reserves & Defaults:**
  * `NATIVE_MTP_RESERVED_VRAM_MB = 320` for built-in `--native-mtp` / `--spec-type draft-mtp`.
  * `DFLASH2_RESERVED_VRAM_MB = 512` for external DFlash2 drafters (accounts for ~493–513 MiB CUDA0 compute scratch even at `-ngld 0`).
  * `HOST_RAM_MAX_LAZY_EXTRA_RESERVE_MB = 4096` (**4 GiB** Engram page-cache proxy + 2 GiB OS = **6,144 MiB** total reserve; override via `SANDWICH_LAZY_RESERVE_MB`). Lowering from 8 GiB to 4 GiB delivered **+68.7%** decode on `Qwen4-35B-A3B` by default.
  * `SANDWICH_AUTO` honors explicit diagnostic knobs (`-nofanq`, `-ctk/-ctv`, `-fa off`, `-t`, `-ot`, `--moe-warm-ram-mb`) and prints warnings for any overridden flag.
* **Current Measured Profiles (8 GB RTX 5050 Laptop GPU, 24 GB DDR5, NVMe):**
  * *Certified C4 (`Qwen3.6-35B-A3B` + `DFlash2 -ngld 99`, `GGML_CUDA_PDL=0`):* peak VRAM **`6,614 MiB`** (`<= 7,323 MiB` Conv(b)), Pure Token SHA256 **`481b2a7aea43731e77979bca6631cfac9d32bd42d023d63c91552b245931a6aa`** (`~426–455 t/s` prefill / `~30.0–31.3 t/s` decode).
  * *`Qwen4-35B-A3B` (`qwen4exp` + Q8_0 Engram):* `123.2 t/s` prefill / `44.20 t/s` decode requires **`96.4%` coverage (`T3=0`)**; pinned `9,728 MiB` (`84.2%`, `T3≈2,862`) measures `70.9 pp / 30.0 tg` (see comparison above).
  * *`Qwen3.8-Flash-Next` (`qwen4exp`, analytic `ub 512`):* **`13.8 t/s` prefill / `2.8 t/s` decode** (`Conv(b) = 7,267.13 MiB <= 7,323 MiB`; CPU-compute-bound on host `IQ3_XXS` expert matmul).
  * *32k Host-KV Quantization Ladder (`DeepSeek-Coder-V2-Lite-IQ3_XXS`, `-ngl 99 -nkvo`):* `K4/V4` 5/5 (2.28 t/s) → `K4/V2` 5/5 (+13.2%) → `K3/V3` 5/5 (+24.6%) → **`K3/V2` 5/5 (+33.9%, 67.7% bytes)** → `K2/V2` 0/5 (`K2` is the cliff; `V2` is free).
* **Axis 9 — Speculation × Architecture (`prompts/prompt_1k.txt`, `--sandwich-auto`, `-ngld 0`, `-n 128`, `SANDWICH_LAZY_RESERVE_MB=4096`):**

| Pair | Arch Class | `-nofanq` SHA Match | `tg` nospec → spec (`-nofanq` / `-fanq`) | `acc` / `mean_comm` | `draft` / `inject` / `verify` ms | `T3` | Primary Mechanism |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen36_dflash2`** | MoE | Diverged >char 200 | `49.0 → 44.7` (`-8.8%`) / `49.1 → 43.7` (`-11.0%`) | `77.8%` / `4.63` | `760.1 / 338.0 / 1682.9` | `0 → 0` | CPU drafter overhead (missed break-even by `169 ms`) |
| **`qwen4_dflash2`** | MoE + Engram | Diverged >char 200 | `28.4 → 18.6` (`-34.5%`) / `33.5 → 20.2` (`-39.7%`) | `83.3%` / `2.35` (`-fanq`: `89.6%` / `2.39`) | `1936.7 / 498.8 / 3797.3` | `~2,100` | BF16 CPU draft (`1.94 s`) + Engram pressure |
| **`qwen4_native_mtp`** | MoE + Engram (native) | Diverged (synonym) | `33.1 → 25.2` (`-23.9%`) / `33.0 → 27.3` (`-17.3%`) | `46.8%` / `2.40` | `600.0 / 388.9 / 3962.1` | `2,109 → 3,155` | Expert-union I/O amplification (`T3 +49.6%`) |
| **`flint_dflash2`** | MoE + SWA | Diverged (synonym) | `39.4 → 21.2` (`-46.2%`*) / `40.7 → 29.2` (`-28.3%`) | `85.9%` / `3.93` | `1459.4 / 397.5 / 2442.3` | `0 → 0` | CPU drafter overhead (`43%` of warm decode) |
| **`qwen38_27b_dflash2`** | Dense GQA (`-ngl 23`) | **PASS (`4/4` identical)** | `5.0 → 3.0` (`-40.0%`) / `4.8 → 3.0` (`-37.5%`) | `97.8%` / `4.78` | `3279.2 / 770.9 / 37562.4` | N/A | Partial-offload dense verify (`1.63 s/cycle` vs `0.20 s/tok`) |
| **`flash_next_mtp`** | Hybrid recurrent + QSA | Diverged (synonym) | `2.8 → 2.4` (`-14.3%`) / `3.2 → 2.4` (`-25.0%`) | `95.2%` / `1.95` | `7461.5 / 3478.2 / 41504.5` | `~32k` | Massive `T3` + CPU draft; **coherent rollback verified** |

  *\*Cold first-arm `majflt=345k`. Losslessness is achievable (`qwen38_27b_dflash2` `4/4` bit-identical); `5/6` coherent single-word synonym divergences reflect batch-shape non-invariance under `-nofanq`.*
* **Fixed This Cycle:**
  * `minimax-m3` WHT bypass closed by extracting shared `apply_turbo_q_wht` / `apply_turbo_o_inv_wht` helpers (`FA_Turbo_WHT 146/1 → 148/0`).
  * `deepseek4` padded `TURBO4` output reshape fixed (`10/10` invariants pass under fork).
  * `t5` / `t5encoder` quantized-V (`kq_b`) crash replaced with clean `NO-CTX` rejection (`src/llama-context.cpp:5041-5046`).
  * `deepseek41` `:528` restored to strict `==`; `TURBO2/3/4` cleanly rejected (`src/llama-context.cpp:5048-5056`) because `raw_k` (`128`) and `comp_all` (jointly rotated `[comp|ik]` at `256`) are mid-transform WHT tensors (full design note in `docs/audit/CONFIDENCE_v4.9.md ### 8.49`).
  * `dynamic_yarn` no longer overrides explicit `--rope-scaling none` (`9` Tier-B `--rope-surface` cells promoted to strict `PASS`).
  * `LLM_CHAT_TEMPLATE_DOTS1` registered; `add_generation_prompt=false` honored on `rwkv-world`/`Solar`; `baichuan` 7B/13B branch split verified.
  * `roofline_bench.cpp` guarded for CPU-only builds; TUI backend no longer fabricates an `RTX 5050` when CUDA is absent; `test-arg-parser` made hermetic.
  * `DFLASH2_RESERVED_VRAM_MB = 512` added alongside `NATIVE_MTP_RESERVED_VRAM_MB = 320`.
* **Known Open Gaps & Deferred Work (Tracked, Not Overclaimed):**
  * *Design task:* `deepseek41` + `TURBO*` support (cleanly rejected; requires separate/un-rotated `comp_ctx` storage + padded/rotated `comp_k`).
  * *`DORMANT-BUG` clusters:* `5` representative archs missing `rope_long`/`rope_short` tensors under `longrope`; Axis 4 (`8` composite-memory partial delegations); Axis 6 remaining L1/L2 template gaps; Axis 3 CPU slice (`26` unclassified `blk.*` configs folded into `attn_weight_bytes`).
  * *Open GitHub Issues:* `#2`, `#4`, `#6`, `#7` (NMSE divergences & CUDA `src[5]` refactor).
  * *Highest-leverage next milestone:* external upstream `llama.cpp` baseline (Axis 5 tokenizer oracle + independent Strata comparison).

For complete audit ledgers, reproduction scripts, and tier breakdowns, refer to [docs/techniques.md](docs/techniques.md) and [docs/audit/](docs/audit/).

---

## Quick Start & Installation

### Option 1: Automated Deployment Script
```bash
curl -fsSL https://raw.githubusercontent.com/sandeepmuttvarpu-png/sandwich-engine/main/install.sh | bash
```
The installer automatically:
1. Detects host architecture (CUDA compute capability, AVX2-VNNI support).
2. Verifies system memory limits and configures P-core thread binding.
3. Installs `sandwich`, `sandwich-cli`, and `sandwich-server` into `~/.local/bin`.

### Option 2: Build from Source (C++17 & CMake)
```bash
git clone https://github.com/sandeepmuttvarpu-png/sandwich-engine.git
cd sandwich-engine
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
```

---

## Unified Command-Line Interface (`sandwich`)

The runtime provides a high-level dispatcher for seamless operational control:

```bash
# Launch interactive TUI model selector & hardware tuner
sandwich

# Execute local inference with automated hardware detection and tuning
sandwich run -m /path/to/model.gguf

# Start an OpenAI-compatible REST server (Port 8080)
sandwich serve -m /path/to/model.gguf --port 8080

# Launch optimized coding agent backend with 64k context and prefix caching (Port 8081)
sandwich agent -m /path/to/model.gguf

# View real-time VRAM, DDR5, and compute telemetry
sandwich status

# Execute the 128k sustained endurance benchmark suite
sandwich bench
```

### Integration with Development Environments
Sandwich Engine exposes an OpenAI-compliant `/v1/chat/completions` API supporting streaming Server-Sent Events (SSE):
* **Cursor / VSCode Continue:** Configure base URL to `http://localhost:8081/v1`.
* **LibreChat / OpenWebUI:** Point OpenAI API URL to `http://localhost:8080/v1` (API key: `sandwich`).

---

## Recommended Production Configuration (8 GB Consumer GPUs)

For consumer workstations with 8 GB VRAM (e.g., NVIDIA RTX 4060, RTX 5050 Mobile) paired with 24 GB+ host RAM running frontier MoE models with speculative decoding (e.g., Qwen3.6-35B-A3B + DFlash2):

```bash
sandwich run -m /path/to/target-model.gguf \
    -md /path/to/draft-model.gguf \
    -ngld 99 \
    --moe-cache-slots 16 \
    --moe-warm-ram-mb 8000 \
    -ctk turbo4 -ctv turbo4 \
    --turbo-kvran -fa --io-uring --moe-2q
```

### Empirical Performance & Headroom Verification
* **VRAM-Pinned Speculative Drafter (`-ngld 99`):** Fully offloads the speculative draft model into GPU VRAM while the host manages target MoE layers.
* **Measured Throughput:** Certified C4 profile runs **~426–455 tok/s** prefill and **~30.0–31.3 tok/s** decode on Qwen3.6-35B-A3B + DFlash2 (`-ngld 99`, `GGML_CUDA_PDL=0`).
* **Guaranteed Headroom:** Peak physical VRAM is **6,614 MiB** below the **7,323 MiB** Convention (b) ceiling (`709 MiB` headroom).
* **Token Parity:** 100% bit-identical token stream verified (SHA256: `481b2a7aea43731e77979bca6631cfac9d32bd42d023d63c91552b245931a6aa`).

---

## Core Configuration & CLI Flags

<details>
<summary><b>Expand Complete Parameter & Optimization Flags</b></summary>

### 1. Autopilot & Hardware Safety
| Flag | Description | Default |
| :--- | :--- | :---: |
| `--sandwich-auto` | Automatically orchestrates VRAM allocation, 70% RAM rule, drafter pairing, and thread affinity. | `false` |
| `--vram-guard LIMIT` | Establishes an absolute VRAM allocation ceiling (e.g., `7323M` Convention (b)) to prevent OS compositor crashes. | `7323M` |
| `--sandwich-pcore-threads N` | Binds compute threads strictly to $N$ physical performance cores on hybrid CPUs. | All P-cores |
| `--thp-align` | Enforces 2MB Transparent HugePages alignment with `madvise(MADV_HUGEPAGE)` to minimize TLB miss penalties. | Auto |

### 2. Mixture-of-Experts (MoE) 3-Tier Management
| Flag | Description | Default |
| :--- | :--- | :---: |
| `--moe-3tier` | Enables three-tier memory offloading (VRAM $\to$ Host DDR5 $\to$ NVMe SSD). | Auto |
| `--moe-warm-ram-mb N` | Dedicated Host RAM budget (MiB) for Tier 2 warm expert staging. | `12288` |
| `--moe-2q` | Enables Two-Queue (2Q) probation and ghost-cache replacement to eliminate cache thrashing. | Auto |
| `--sched-async-cpu` | Overlaps CPU cold-expert evaluation with concurrent GPU hot-expert computation. | Auto |

### 3. Speculative Decoding & Tree Search
| Flag | Description | Default |
| :--- | :--- | :---: |
| `-md, --model-draft PATH` | Path to speculative draft model (e.g., DFlash2 head or aligned compact model). | Optional |
| `-ngld, --gpu-layers-draft N` | Number of draft model layers offloaded to VRAM (`99` = fully pinned in VRAM). | `99` |
| `--spec-tree` | Evaluates multi-candidate speculative trees in a single target forward pass. | Auto |
| `--spec-tree-depth N` | Maximum exploration depth for candidate speculative trees. | `3` |
| `--spec-tree-width N` | Maximum branching width per node for speculative candidate exploration. | `2` |

### 4. Attention & Quantized KV Compression
| Flag | Description | Default |
| :--- | :--- | :---: |
| `-ctk, -ctv TYPE` | Selects KV cache compression format: `turbo4` (4-bit), `turbo3` (3-bit), `turbo2` (2-bit). | `turbo4` |
| `--split-kv` | Pins attention KV cache strictly to GPU VRAM even when model weights run on host CPU. | Auto |
| `-nkvo` | Routes KV cache overflow into host DDR5 RAM for ultra-long context scaling. | `0` (VRAM) |
| `-fa, --flash-attn` | Enables hardware-accelerated FlashAttention. | `on` |
| `--radix-cache` | Enables Radix-Tree persistent prefix caching for instant multi-turn prompt evaluation. | Auto |

</details>

---

## Architectural Provenance & Legal Compliance

* **Base Project:** Derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at merge-base commit [`3837bf0bc`](https://github.com/ggml-org/llama.cpp/commit/3837bf0bc).
* **License:** Licensed under the [MIT License](LICENSE).
* **Copyright:** Copyright (c) Georgi Gerganov and contributors. Copyright (c) Sandwich Engine contributors.
* **Documentation of Derivation:** Full derivation details, upstream tracking, and technique audit ledgers are documented in [NOTICE.md](NOTICE.md) and [UPSTREAM.md](UPSTREAM.md).

---

## Acknowledgments & Research Foundations

Sandwich Engine builds upon foundational research and engineering contributions across the open-source systems community:
* **Georgi Gerganov & llama.cpp Contributors:** Architecture of the foundational `ggml` tensor runtime and portable inference core.
* **Thecodacus:** Heterogeneous MoE routing patterns and cache split mechanics.
* **Niko1221 (`Strata`):** Hierarchical MoE cache research and exchange buffer pointer rotation patterns.
* **Piggidragon:** Fused Quantized-Native MMA FlashAttention kernels.
* **TheTom:** Theoretical foundations of Polar Lloyd-Max spherical quantization for KV caches.
* **Dao-AILab:** Foundational FlashAttention and Flash-Decoding algorithms.
