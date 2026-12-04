# Project Documentation & Engineering Notes: sandwich-engine

This document collects ongoing observational notes, future refinement tasks, and citation clarifications identified during audit reviews.

---

## 1. Commit SHA Citations in Current State
- `current_state.md` previously cited `7fe588876` while commit `fc20f5298` synchronized the inventory. The snapshot describes the audited engine state as finalized in commit `fc20f5298` and its immediate documentation correction commit.

## 2. Claim 7 (Turbo2 Quantization Perplexity) Citation Note
- Claim 7 currently states catastrophic perplexity collapse ($PPL > 1000$) for uniform 2-bit quantization without per-channel codebooks.
- Note for next update: The paired empirical measurement on record in early ablation logs is $+5.50\%$ relative perplexity degradation under specific test corpora, whereas uncalibrated uniform quantization on larger models exhibited runaway divergence. Provide the exact raw log path or refine the statement to cite both the $+5.50\%$ measured baseline and the regime under which divergence occurs.

## 3. Claim 13 Statistical Wording Clarification
- In `claim_status.md` Claim 13, the statistical significance threshold is accurately expressed as $z = 0.70 < 2$ (standardized score under the standard normal distribution), rather than "< 2sigma", since the denominator of $z = |\Delta| / \sigma_{\text{comb}}$ already normalizes by standard deviation.

## 4. Workload Tagging for CURRENT Claims
- To avoid ambiguous generalization across disparate model architectures, future iterations will append explicit workload tags:
  - **P-Core Pinning (+12.4%):** Workload tagged as `[workload: Qwen3.6-35B-A3B, 6P-cores pinned, Raptor Lake, batch 1]`.
  - **2Q Ghost-Cache Hit Rate (>88%):** Workload tagged as `[workload: Samsung PM9B1 NVMe, 32k context MoE trace, 16 slots]`.
  - **io_uring Direct I/O Latency (<1.2 ms):** Workload tagged as `[workload: Linux io_uring O_DIRECT, 4k-aligned cold expert read]`.
  - **Dynamic YaRN Scaling (32k context):** Workload tagged as `[workload: Qwen3.6-35B, passkey retrieval, 32k window]`.

## 5. VRAM Matrix Command Lines per Row
- The VRAM and headroom matrix in `current_state.md` would benefit from expanding each configuration row to embed its full canonical execution command line inline for one-click operator reproducibility.

## 6. Understory & LM Studio Operational Protocol
- Understory MCP semantic queries require LM Studio's local server active on port 1234 (`lms server start`).
- **Operational Protocol:** Always start LM Studio server for memory maintenance and retrieval queries, but explicitly unload all resident models (`lms unload --all`) before running GPU benchmarks or generation parity tests (`verify_generation_parity.py`) to guarantee an idle GPU memory floor (2 MiB used) and eliminate VRAM contention.

## 7. Resolved Defect: `SANDWICH_AUTOTUNE_DISABLE=1` Does Not Gate MoE Online Warm-Up Auto-Tuning Repack
- **Symptom:** Running `llama-cli` with `SANDWICH_AUTOTUNE_DISABLE=1` (e.g. certified benchmarks in `spec_arm0_vs_head.json` and Universality Pass 2) still triggers `Online Warm-Up Auto-Tuning: Re-packed 28 layers into VRAM in ~70–80 ms` on `stderr` during Rep 1 / cold prefill.
- **Root Cause:** Two independent tuning subsystems share the "autotune" concept, but only kernel-variant tuning checks `SANDWICH_AUTOTUNE_DISABLE`:
  - `src/dispatch/autotune.cpp:43` (`run_autotune`) and `ggml/src/ggml-cuda/sandwich-kernel-cache.cuh:198` (`Cache::enabled()`) check `SANDWICH_AUTOTUNE_DISABLE`.
  - `src/llama-context.cpp:3588` (`if (!model.has_moe_cache_profile() && model.has_moe_expert_cache() && !m_warmup_repacked)`) performs the live hot-expert `repack_moe_expert_cache(live_freq)` without checking `SANDWICH_AUTOTUNE_DISABLE` (or a dedicated `SANDWICH_WARMUP_REPACK_DISABLE` gate).
- **Impact:** Any ablation or regression arm intended to run with "autotune disabled" still mutates MoE slot placement after 500 evaluations when hit rate < 65%, complicating cold-vs-warm latency attribution.
- **Resolution:** Wired `SANDWICH_AUTOTUNE_DISABLE` (matching `env_flag` semantics: non-empty and not `"0"`, `"false"`, or `"off"`) into `llama_context` constructor (`src/llama-context.cpp`) to pre-mark `m_warmup_repacked = true` and skip live warm-up repacking whenever autotuning is disabled.

## 8. Open Item: Gemma-4-31B-it QAT Nondeterministic `VmHWM` Spike
- **Symptom:** In the verified 4-model Pass 2 re-run (`scripts/benchmarks/universality/throughput_v2_verified.json`), `Gemma-4-31B-it QAT` (`-ngl 16`, `5,600–5,689 MiB` VRAM, `--spec-type none`) exhibited a `2,815 MiB` `VmHWM` spread across three identical reps:
  - Rep 1: `VmHWM = 14,539 MiB` ✓ (`tg = 2.4 t/s`)
  - Rep 2: `VmHWM = 17,354 MiB` (**+802 MiB** over 16,552 guard; `tg = 1.4 t/s`)
  - Rep 3: `VmHWM = 16,324 MiB` ✓ (`tg = 2.3 t/s`)
- **Action:** Investigate host buffer / `mmap` page-in / `ram_cache` allocation nondeterminism causing the Rep 2 `VmHWM` jump and decode drop.

## 9. Re-Examination of `Muse-Glimmer-30B`, `C4AI Command-R 08-2024`, and `Flint Preview`
- **Scope:** In the pre-fix sweep (`coverage.json`, `throughput.json` marked `INSTRUMENT-INVALID`), **every dense model row** was impacted by the `common/common.cpp` `push_to_ram` (`-ngl 0`) and silent `jit_down_quant = true` (`Q2_K`) defects, while `Flint Preview` ran the MoE branch:
  - `Muse-Glimmer-30B` (`muse-glimmer`, 27.85B, dense) — **RESOLVED (`open_items_check.json`)**: Pre-fix Pass 2 (`3.20 t/s`, `-ngl 0`, `17,762 MiB` VmHWM) vs fixed `--sandwich-auto --spec-type none` (`-ngl 18`, `-t 6`, `SANDWICH_AUTOTUNE_DISABLE=1`): completed in `38.0 s`, `125.9 t/s` pp / `2.8 t/s` tg, `6,330.0 MiB` VRAM ($\le 7,100$ ✓), `15,881.6 MiB` VmHWM ($\le 16,552$ ✓), coherent `[Start thinking]` output.
  - `C4AI Command-R 08-2024` (`command-r`, 32.30B, dense) — **RESOLVED (`open_items_check.json`)**: Pre-fix timed out at `180 s` (`-t 12` E-core pool, `-ngl 0`) vs fixed `--sandwich-auto --spec-type none` (`-ngl 15`, `-t 6`, `600s` timeout): completed in `45.05 s`, `236.7 t/s` pp / `2.0 t/s` tg, `6,692.0 MiB` VRAM ($\le 7,100$ ✓), `13,913.8 MiB` VmHWM ($\le 16,552$ ✓), coherent analysis.
  - `Flint Preview` (`flint`, 39.79B, MoE) — **OPEN**: Took the MoE branch (`12.70 t/s`, `4,192 MiB` VRAM), but breached `VmHWM` (`16,775` in Phase 1; `18,229 MiB` in Pass 2) — still needs Tier 2 `moe_warm_ram_mb` + `mmap` sizing inspection.

## 10. Unified-Planner `Qwen3.8-Flash-Next` Verification & `smaps_rollup` Findings
- **Shard Sizing Fixed:** `plan_auto_dispatch()` (`3a15ae24c`) resolved `total_model_bytes = 76,142,283,328` bytes (`70.91 GiB`) across both shards (`flash_next_unified.json`).
- **Guards (`-c 4096`):** Peak VRAM `7,222.0 MiB` (breached legacy `7,100 MiB` guard by `+122.0 MiB`, **UNDER** the unified `7,800 MiB` dGPU ceiling — not a sizing bug) and peak `VmHWM` `18,697.9 MiB` (**+2,145.9 MiB** over `16,552 MiB` guard).
- **`smaps_rollup` Decomposition at Peak:** `18,557.94 MiB` `Private_Clean` (`98.5%` reclaimable `mmap` pages) vs `253.64 MiB` `Anonymous` and `265.41 MiB` `Private_Dirty`. Raw `VmHWM` overstates memory pressure on `mmap`-heavy MoEs; private dirty/anonymous footprint is `< 300 MiB`.
- **Throughput & Output:** `5.7 t/s` pp, `23.0 t/s` tg, `LOADS+DEGENERATE` (`[Start thinking]\n\n3333...`). Universality thesis is **not proven** on `Qwen3.8-Flash-Next`: shard sizing is fixed (`70.91 GiB`), but both guards still breach (`7,222.0 MiB` VRAM, `18,697.9 MiB` VmHWM) and output collapses into repetition.
- **Open Actions:**
  - **Defect (`plan.n_ctx_eval` propagation):** `--sandwich-auto` without explicit `-c` leaves `params.n_ctx = 0` even though `plan_auto_dispatch` budgets KV at `plan.n_ctx_eval = 4096`, causing `llama_context` to allocate KV for the full 262K training context (`2,397.95 MiB` MoE cache `cudaMalloc` OOM). File/fix `if (params.n_ctx <= 0) params.n_ctx = plan.n_ctx_eval;` in `sandwich_auto_dispatch`.
  - **MoE VRAM Budget:** Cap `moe_cache_size` / `moe_cache_slots` against non-expert backbone VRAM (`4,048 MiB`) to bring Flash Next under `7,100 MiB`.

## 11. Process & Gate Reconciliation (`d08455edf` → `df00950dc`)
- **Intentional RED Checkpoint (`d08455edf`):** `d08455edf` introduced `test-sandwich-dispatch-parity` in RED (`4/4` failures) before the Phase 2 unified planner (`3a15ae24c`), temporarily breaking the all-green CTest invariant at that intermediate commit. Going forward, Phase 1 RED tests should set `set_tests_properties(... PROPERTIES WILL_FAIL TRUE)` and remove `WILL_FAIL` in Phase 2 so every commit keeps CTest green.
- **Certified `n=5` Verification on Pushed `HEAD` (`df00950dc`):** Re-running `spec_v3_cert.json` (`n=5`, idle `2 MiB` VRAM, `41.94 °C`) confirmed no regression from Phase 2: warm-4 decode **`33.15 ± 0.39 t/s`** (reference `32.72 ± 0.61 t/s`), warm-4 prefill **`472.20 ± 8.17 t/s`** (reference `479.20 ± 9.16 t/s`), peak VRAM **`6,576 MiB`**, peak VmHWM **`13,936 MiB`**, and **`5/5` SHA match**.
- **Transient `test-backend-ops` `mxfp4` Flake (`task-24351`):** During `5abb2ca40` verification (dispatch-only change), `test-backend-ops` reported `19723/19724` (`MUL_MAT(type_a=mxfp4,type_b=f32,m=1,n=64,k=256)` on CUDA0, `1/19724 = 0.0051%` sub-test flake rate); immediate re-run passed `100%` (`101.94 sec`). Recorded transparently rather than treated as a clean gate.

## 12. Harness Observer Effect (`smaps_rollup` + `nvidia-smi` 150 ms Polling)
- **Root Cause of Apparent `31.03 t/s` Certified Drift:** Polling `/proc/<pid>/smaps_rollup` (walks millions of PTEs under `mmap_read_lock` on a ~13 GiB mapping) + spawning `nvidia-smi` every 150 ms in `bench_host_mem.py` / `bench_speculation.py` depressed decode by **~1.15 t/s**. Removing that polling immediately restored certified warm-4 decode from `31.03 ± 0.43` to **`32.18 ± 0.26 t/s`** (`pp = 468.50 ± 4.09 t/s`, `5/5` SHA `481b2a7aea...`, single runs `33.0 t/s`).
- **Residual `-0.97 t/s` vs `33.15 ± 0.39` (`z = 2.07`):** Borderline and not chased. Single cold runs hit `33.0 t/s`, while rep 5 of `n=5` (`56 -> 61 °C` progressive heating) was `31.8 t/s` — consistent with boost-clock decay across consecutive reps.
- **Affinity Clarification:** Under explicit `-t 6` (without `--sandwich-auto`), all 30 threads of `llama-cli` run unpinned on `Cpus_allowed_list: 0-15`. This is a **standing condition** present in the `33.15` reference too, **not** the cause of any delta (and remains a separate future opportunity).
- **Artifact Tagging & Cross-Session Comparability:**
  - *150 ms polled (`bench_host_mem.py` / `bench_speculation.py` / `run_phase3_ceiling.py`)* — relative A/Bs within the same polling regime are valid; cross-session absolutes are understated by ~1.15 t/s: `GLM 5.87`, `Flint 35.57`, `Gemma 2.47 / 3.40`, `Muse-Glimmer 3.20 / 6.33`, and certified `31.03 / 31.37 / 32.45`.
  - *Unpolled `llama-cli` (`task-24793`, `task-24797`, `task-24801`)* — `468.50 ± 4.09` prefill / `32.18 ± 0.26` decode (warm-4), `33.0` single runs.
  - Default polling has been removed from `bench_host_mem.py` and `bench_speculation.py` (opt-in via `SANDWICH_BENCH_POLL_MEM=1` for memory investigations only).

## 13. `mask_valid` Fix (`0b22f9c33`) & Unpolled P-Core Pinning A/B
- Fixed `common/common.cpp:1426-1427` (`params.cpuparams.mask_valid = true; params.cpuparams_batch.mask_valid = true;`) and added `test_auto_dispatch_sets_mask_valid()` in `tests/test-sandwich-dispatch.cpp`. All other `common_cpu_params.cpumask` write sites (`common/arg.cpp`) already set `mask_valid = true`.
- Unpolled `n=5` interleaved A/B on Certified Qwen3.6-35B-A3B:
  - `--pin-cores` (`0-5`, 3 cores × 2 HT siblings) regressed `-7.94 t/s` (`32.22 ± 0.95 -> 24.28 ± 0.28 t/s`, `5/5 SHA ✓`).
  - Physical P-cores (`--cpu-mask 0x555 --cpu-strict 1` -> `0,2,4,6,8,10`) gave **`+0.18 ± 0.50 t/s`** (`31.72 ± 0.22 -> 31.90 ± 0.70 t/s`, `t = 0.81`, null, `5/5 SHA ✓`). The `+12.4%` audit gain did not transfer.

## 14. Defect: `--sandwich-auto` Overrides Explicit `--no-moe-3tier`
- **Symptom:** Passing `--no-moe-3tier` alongside `--sandwich-auto` on `Qwen3.8-Flash-Next` (`qwen4exp`) did not disable Tier-3 NVMe paging; the run still executed 742 Tier-3 `io_uring` fetches.
- **Root Cause:** `common/common.cpp` (`sandwich_auto_dispatch` / `--io-uring` CLI injection) unconditionally re-enables `--io-uring` / Tier-3 paging without checking whether the user explicitly passed `--no-moe-3tier` (or `--no-io-uring`).
- **Status:** Filed for follow-up; no code fix applied in the Flash Next diagnostic pass.

## 15. `ggml_gallocr` Monotonic `size_max` Aliasing Defect (`48a174a3b` → `560f20137`)
- **Defect Origin:** Commit `48a174a3b` (`ggml/src/ggml-alloc.c:867-905` in `ggml_gallocr_reserve_n_impl`) made `size_max` monotonic (`if (cur_sz > size_max) size_max = cur_sz;`) while still overwriting `.addr` unconditionally with `hn->addr` from the current reservation pass.
- **Broken Invariant:** `.addr` and `.size_max` must describe the **same** allocation. When a tensor shrank (`out_ids` `4` bytes in warmup -> `0` bytes in Chunk 1 with `n_outputs = 0`), `.addr` moved into a zero-byte slot (`0x36f40`) shared with `node_0` and `ffn_moe_gate-3..46` while `size_max` remained `4`. On Chunk 2 (`n_outputs = 1`, `4` bytes), `ggml_gallocr_needs_realloc` saw `size_max (4) >= node_size (4)`, skipped `ggml_gallocr_reserve_n`, and handed out Chunk 1's zero-byte `.addr` — causing `ffn_moe_gate` to legally write float32 logits over `out_ids->data`, which `k_get_rows_float` then read as an out-of-bounds `-11.3 TB` row index.
- **Resolution (`560f20137`):** Restored unconditional `size_max = ggml_backend_buft_get_alloc_size(...)` assignment in `ggml_gallocr_reserve_n_impl`. Verified clean on `Qwen3.8-Flash-Next` checkpointed `9 + 4` run, `compute-sanitizer --tool memcheck`, Certified `Qwen3.6-35B-A3B` SHA (`481b2a7aea...`, `GGML_SCHED_DEBUG_REALLOC=1` `0` aborts), and CPU ASan server-mode sweep.

## 16. `Qwen3.8-Flash-Next` (`qwen4exp`) Status: Explicit Config Coherent, Auto-Dispatch VRAM Exhaustion Open
- **Explicit Configuration:** **Coherent** after `560f20137` (`-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -t 6 -c 512 -ctk f16 -ctv f16 -fa off --no-moe-3tier --moe-cache-slots 0` emits `'\n\n<think>\n\n</think>\n\n'`, healthy finite logprobs `-0.3603 / -0.3523 / -0.2966 / 0.0 / -0.00010`, `compute-sanitizer` 0 errors, CPU ASan 0 errors).
- **Auto-Dispatch (`--sandwich-auto`) Defect (Open):** Running `Qwen3.8-Flash-Next` (70.91 GiB) with `--sandwich-auto -t 6 -c 512` fails in `cublas_handle` (`common.cuh:1550`) with `CUDA error: the resource allocation failed` (`cublasCreate_v2`) because the planner over-allocates `--moe-3tier` + MoE VRAM cache + `turbo4` against the 7,414 MiB VRAM ceiling on the 8 GB RTX 5050 Mobile GPU. Filed as a separate planner/auto-dispatch defect.

## 17. Phase A Real-File KV Parity, Typed GGUF Accessor Sweep & Silent-Zero Defect Class
- **Step 1 — Real-File KV Parity (`n_ctx = 4096`, `type_k = turbo4`, `type_v = turbo4`, `n_batch = 2048`, `n_ubatch = 512`, `flash_attn = ENABLED`, `swa_full = false`, `kv_unified = false`):**
  - `gemma-4-31B-it-QAT-Q4_0.gguf`: `ModelCapabilityDescriptor::kv_budget_bytes(...) = 435,749,888 B` (`415.56 MiB`) vs `llama_get_memory_breakdown(ctx)` (`ngl = 21` and `ngl = 23`, `no_alloc = true`): `435,749,888 B` (`415.56 MiB`, `DIFF = 0 B`). Note at `ngl = 21`: `CUDA0 model = 6,669,779,712 B`, `CUDA0 ctx = 147,128,320 B`, `CPU ctx = 288,621,568 B`, `CUDA0 compute = 580,917,248 B`; at `ngl = 23`: `CUDA0 model = 7,208,762,880 B`, `CUDA0 ctx = 160,661,504 B`, `CPU ctx = 275,088,384 B`, `CUDA0 compute = 580,917,248 B`.
  - `Qwen3.8-27B-UD-IQ3_XXS.gguf`: `ModelCapabilityDescriptor::kv_budget_bytes(...) = 230,687,232 B` (`220.00 MiB`) vs `llama_get_memory_breakdown(ctx)` (`ngl = 42` and `ngl = 43`, `no_alloc = true`): `230,687,232 B` (`220.00 MiB`, `DIFF = 0 B`). Note at `ngl = 42`: `CUDA0 model = 7,176,980,480 B`, `CUDA0 ctx = 144,097,280 B`, `CPU ctx = 86,589,952 B`, `CUDA0 compute = 550,506,496 B`; at `ngl = 43`: `CUDA0 model = 7,329,968,128 B`, `CUDA0 ctx = 148,701,184 B`, `CPU ctx = 81,986,048 B`, `CUDA0 compute = 550,506,496 B`.
- **Step 2 — Unpolled Interleaved A/B Verification (`n = 3` per arm, 4 s between reps, 60 s between models, `SANDWICH_AUTOTUNE_DISABLE=1`, internal `[PEAK_VRAM]` tracking + single post-load `cudaMemGetInfo`):**
  - `gemma-4-31B-it-QAT-Q4_0.gguf` (`-ngl 21` vs `-ngl 23`, `oom=False`, coherent output across all 6 reps):
    - `-ngl 21`: `pp = 105.53 ± 4.87 t/s`, `tg = 2.53 ± 0.06 t/s`, `alloc_post_load = 6,701.63 MiB`, `alloc_peak = 6,711.63 MiB` (`+10.00 MiB` mid-generation), `post_load_cudaMemGetInfo = 6,845.12 MiB`.
    - `-ngl 23`: `pp = 108.37 ± 2.51 t/s`, `tg = 2.60 ± 0.00 t/s` (`+0.07 t/s`, `+2.77%`), `alloc_post_load = 7,228.55 MiB`, `alloc_peak = 7,238.55 MiB` (`+10.00 MiB` mid-generation), `post_load_cudaMemGetInfo = 7,369.12 MiB` (verbose runtime breakdown: `CUDA0 compute = 198.52 MiB` vs `verify_real_kv` `n_batch=2048` `554.01 MiB`, explaining why `-ngl 23` did NOT OOM; `graph reallocs = 0`).
  - `Qwen3.8-27B-UD-IQ3_XXS.gguf` (`-ngl 42` vs `-ngl 43`, `oom=False`, coherent output across all 6 reps):
    - `-ngl 42`: `pp = 190.97 ± 18.57 t/s`, `tg = 4.73 ± 0.21 t/s`, `alloc_post_load = 7,202.78 MiB`, `alloc_peak = 7,422.78 MiB` (`+220.00 MiB` mid-generation), `post_load_cudaMemGetInfo = 7,315.12 MiB`.
    - `-ngl 43`: `pp = 202.83 ± 0.55 t/s`, `tg = 5.03 ± 0.06 t/s` (`+0.30 t/s`, `+6.34%`), `alloc_post_load = 7,353.07 MiB`, `alloc_peak = 7,573.07 MiB` (`+220.00 MiB` mid-generation), `post_load_cudaMemGetInfo = 7,465.12 MiB` (already `+51 MiB` above `7,414 MiB` ceiling at load; runtime VMM pool growth reaches `+220.00 MiB` over post-load across execution + 1 graph reallocation on `prompt_512.txt`).
  - **Mid-generation `alloc_peak > alloc_post_load` mechanism:** `ggml_cuda_pool_vmm::alloc` (`ggml-cuda.cu:667-679`) rounds dynamic runtime scratch allocations up to `vmm_granularity` (`2 MiB`) via `cuMemCreate` only when graph kernels actually execute (`+2.00 MiB` / `+10.00 MiB` on Gemma-4; `+202.00 MiB` / `+220.00 MiB` on Qwen3.8-27B), and retains VMM mappings in the pool until teardown (`allocator_exit == allocator_peak`).
- **Step 3 — Report-Only Typed GGUF Accessor Sweep (`src/dispatch/`, `common/`):**
  - `src/dispatch/autotune.cpp:26-40` (`get_kv_i64` returns `0` on `default:`):
    - `:87-88` `general.architecture` (string checked, scalar); `:91-92` `<arch>.attention.key_length` (scalar in `src/llama-model.cpp:1610`; returns `0` on array); **`:93-95` `<arch>.attention.head_count` (ARRAY-capable via `ml.get_key_or_arr` in `llama-model.cpp:1559`, returns `0` on `GGUF_TYPE_ARRAY`)**; **`:94-96` `<arch>.attention.head_count_kv` (ARRAY-capable via `ml.get_key_or_arr` in `llama-model.cpp:1567`, real array on `gemma4`/`nemotron_h`/`lfm2moe`/`inkling2_loop`, returns `0` on `GGUF_TYPE_ARRAY` and leaves fallback `nh=8, gqa_ratio=4`)**.
  - `src/dispatch/model_descriptor.cpp:44-85` (`get_kv_i64`/`find_kv_i64`/`find_kv_bool`/`find_kv_str`):
    - `:44-65` returns `0` on `default:` (when `id >= 0` is `GGUF_TYPE_ARRAY`, returns `0`, NOT `fallback`), but is called ONLY on scalar keys (`block_count`, `nextn_predict_layers`, `context_length`, `embedding_length`, `attention.key_length*`, `attention.value_length*`, `attention.kv_lora_rank`, `attention.sliding_window`, `full_attention_interval`, `ssm.*`, `shortconv.l_cache`, `ple.{ngram_size,heads_per_ngram,conv_kernel}`, `hyper_connection.count`, `attention.indexer.key_length`, `attention.shared_kv_layers`, `general.expert_count`, `expert_count`, `expert_shared_count`, `leading_dense_block_count`); all `get_key_or_arr` / `get_arr` array-capable keys use `read_kv_u32_or_arr` (`:87-125`) or `read_kv_u32_vec` (`:127-150`).
  - `common/common.cpp:1216-1235, 1250-1293`: checks `GGUF_TYPE_STRING` for `general.architecture` / `<arch>.decision.type`, `GGUF_TYPE_UINT32` for `<arch>.context_length` (scalar; leaves `0` if wrong type), and `sandwich_get_kv_i64` reads scalar `split.count` / `split.no` (returns `0` on `GGUF_TYPE_ARRAY`).
  - `common/speculative.cpp:2894-2905`: checks `GGUF_TYPE_STRING` for `general.architecture`; `:2905` calls raw `gguf_get_val_u32` on `<arch>.block_count` without checking `>= 0` or type (`GGML_ASSERT` abort if missing or non-u32; scalar key).
  - `common/imatrix-loader.cpp:106-118`: checks `GGUF_TYPE_ARRAY` + `GGUF_TYPE_STRING` for `LLM_KV_IMATRIX_DATASETS`; `:116-118` calls raw `gguf_get_val_u32` on `LLM_KV_IMATRIX_{CHUNK_COUNT,CHUNK_SIZE,N_LAYER_NEXTN}` (`GGML_ASSERT` abort if non-u32; scalar keys).
- **Step 4 — Silent-Zero Defect Class (4 Verified Instances):**
  1. `std::atoi` silent `0` on malformed numeric CLI flags (`src/dispatch/router.cpp`, fixed with `std::from_chars` + physical range bounds in `54e8f2407`).
  2. `mask_valid` left `false` when populating `cpumask` directly in `sandwich_auto_dispatch()` (`common/common.cpp:1426-1427`, silently no-oping CPU affinity until fixed in `0b22f9c33`).
  3. `-1` full-GPU offload sentinel treated as signed `-1` rather than all-layers offload in dense branch (`common/common.cpp:1809-1823`, fixed in `c23fb46df`).
  4. `get_kv_i64()` returning `0` on `GGUF_TYPE_ARRAY` (`src/dispatch/unified_planner.cpp:464-471` before Phase A `0a3aa8c29`/`c1ea94244`, causing Gemma-4 `head_count_kv` array to drop to `0` and trigger the hardcoded `8`-head fallback allocating `960 MiB` instead of `415.56 MiB` KV; fixed in `src/dispatch/autotune.cpp` via `ModelCapabilityDescriptor` / `probe_autotune_attention_shape`).

## 18. Planner Projected-Driver-Total Budget Fix & Record Correction
- **Record Correction:**
  - `Qwen3.8-27B -ngl 43` was a **CEILING BREACH** (`+159 MiB` allocator peak [`7,573.07` vs `7,414`], `+51 MiB` driver at load [`7,465.12` vs `7,414`], `7,685.12 MiB` measured driver peak vs `7,414 MiB` ceiling / `7,767 MiB` hardware total), NOT a pass. `-ngl 42` also breached (`7,422.78 MiB` alloc peak / `7,535.12 MiB` driver peak).
  - Both throughput A/B comparisons were statistically **NULL**: Gemma-4 `2.53 -> 2.60 t/s` (`+0.07 t/s < 2σ = 0.12`) and Qwen3.8-27B `4.73 -> 5.03 t/s` (`+0.30 t/s < 2σ = 0.44`); extra layers were a budget-correctness result, not a throughput gain.
- **Planner Budget Gap & Fix (`src/dispatch/unified_planner.cpp`):**
  - Previously, `unified_planner.cpp:211` reserved `200 MiB` compute + `0 MiB` driver overhead inside the `7,414 MiB` comparison and subtracted whole-model KV (`220 MiB`) instead of device-portion KV + output head (`682.03 MiB` on `qwen35`). Against the measured `~441 MiB` peak compute/VMM commit (`221 MiB` load + `220 MiB` lazy VMM commit) and `~112 MiB` driver overhead (`post_load_cudaMemGetInfo_used - allocator_post_load`: `112.05–112.34 MiB`), compute was under-budgeted by **`241 MiB`** and driver overhead by **`112 MiB`** (`353 MiB` combined gap).
  - Fixed `calculate_optimal_layers` and `plan_auto_dispatch` to enforce `projected_driver_total = weights(device) + kv_budget_bytes(device portion) + compute_vmm(221 load + 220 lazy VMM = 441 MiB) + driver_overhead(112 MiB) <= safe_vram_cap_mb`. `PROJECTED_COMPUTE_LAZY_VMM_MB = 220` and `PROJECTED_DRIVER_OVERHEAD_MB = 112` are marked **PROVISIONAL COLD-START FALLBACKS** derived from `Qwen3.8-27B` only (`Gemma-4-31B` counter-values are `+10.00 MiB` lazy VMM commit and `140.57 MiB` driver overhead). Verified via `test_lazy_vmm_compute_and_driver_ceiling_budget`.
- **Autotune Fix (`src/dispatch/autotune.cpp`):**
  - Removed `static int64_t get_kv_i64(...)` and routed `run_autotune` through `ModelCapabilityDescriptor` (`probe_autotune_attention_shape`), resolving array-valued `head_count` / `head_count_kv` across `gemma4`, `nemotron_h`, `nemotron_h_moe`, `lfm2moe`, and `inkling2_loop` without custom array parsing.
- **Verified Re-Run (`Qwen3.8-27B` Corrected `-ngl 41`, `n = 3` Unpolled, `SANDWICH_AUTOTUNE_DISABLE=1`):**
  - Planner projection (`vram = 7,765` or `7,767`): `-ngl 41`, `projected_driver_vram_mb = 7,387 MiB` (`weights = 6,699`, `kv_dev = 135`, `compute_vmm = 441`, `driver = 112`) `<= 7,414 MiB`.
  - Measured `n=3` unpolled: `pp = 199.77 ± 4.65 t/s`, `tg = 4.77 ± 0.15 t/s`, `alloc_post_load = 7,053.85 MiB`, `alloc_peak = 7,273.85 MiB` (`+220.00 MiB` lazy VMM commit), `post_load_cudaMemGetInfo = 7,167.12 MiB` (`driver_overhead = 113.27 MiB`), **`measured_driver_peak = 7,387.12 MiB <= 7,414 MiB`** (`oom = False`, coherent `3/3`).

## 19. Phase 4 RuntimeMemoryCache, Kernel-Surface Roofline Primitives & GLM-4.7-Flash Residual Attribution
- **Part 1 (`6bda43226`, committed):** Verified cold -> warm `RuntimeMemoryCache` unpolled `n=3` on `Gemma-4-31B-it-QAT-Q4_0` (`-ngl 22`, warm `proj=7138` vs measured `7115.5 MiB`, `tg=2.7±0.0 t/s`) and `Qwen3.8-27B-UD-IQ3_XXS` (`-ngl 40`, warm `proj=7227` vs measured `7225.5 MiB`, `tg=4.77±0.06 t/s`), both OOM-free and coherent (`3/3`).
- **Part 2 & Part 3 (Kernel Primitives + Retrodiction Stop Rule):** Extended `host_roofline.json` (`schema_version=2`, `--rebench` `1,071 ms`) with L2-resident CPU `vec_dot` ALU timings + multi-thread scaling spot-check (`4.70 GHz`, `6` P-cores, `IQ3_XXS = 0.348 cyc/val`) and a `24`-point GPU `mul_mat`/`mul_mat_id` surface (`279.3 GB/s` dense vs `140.0 GB/s` sparse `IQ3_XXS`). Re-evaluating `predict_decode_tps()` cleanly exposes ALU bounding on `Qwen3.8-27B` (`+58.4%` vs `+74.1%`) while preserving the honest `±20%` Stop Rule due to unmodeled graph-split/CPU-fallback costs on all 4 models (`Gemma-4` `354` splits/+22.5%..+24.1%, `DeepSeek-V2-Lite` `56` splits/+548.5%, `GLM-4.7-Flash` `142` splits/+318.4%). Zero fudge constants added; solver remains unwired.
- **Part 4 (`GLM-4.7-Flash` Attribution, report-only):** Measured breakdown during `prompt_512.txt` decode (`5.7–5.9 t/s`, `63` decode steps, `2,679` misses, `100%` Tier-2 warm RAM hits):
  - `FLASH_ATTN_EXT` CPU fallback across all 47 layers + `embd` (`142` splits/step = `94` GPU + `48` CPU): `cpu_join_ms = 119.6–131.5 ms/step` + `copy_non_w_ms = 14.5–18.7 ms/step`.
  - `pinned_ring.stage` (`memcpy` `157.6 MiB/step` into 64 MiB `CUDA_Host` ring): `21.2–23.9 ms/step`.
  - Remaining MoE cache / DMA / kernel dispatch: `dma_sync = 2.09 ms/step` (exposed tail on `C1`), `ids_get_sync = 0.44–0.49 ms/step`, `dma_submit = 0.59–0.76 ms/step`, `lru+warm+lookahead = 0.12–0.14 ms/step`, `gpu+cpu launch = 1.40–1.54 ms/step`.
  - Prefetch `4` vs `0`: decode skips `ggml_moe_prefetch_lookahead_step` under `--moe-3tier`, while prefill benefits (`13.3–13.9` vs `11.2 t/s`) from `MADV_WILLNEED` page warming; H2D DMA overlaps ~`2/3` behind CPU staging `memcpy` but is serialized ahead of layer `il` compute on the same stream.

## 20. KV-Type Disambiguation & Post-Context Ceiling Double-Count Fix
- **3-Model KV A/B + Certified Check:**
  - `GLM-4.7-Flash` (`hd=576/512` MLA): `turbo4` (`233/188` splits, `CUDA_Host=16.83 MiB`, `6.0 t/s`) $\to$ `q8_0`/`f16` (`139/94` splits, `5.00 MiB`, `23.1 t/s`, `3.85x`), `fattn_native=0`. `src/llama-kv-cache.cpp:240-243` pads `K` from `576` to `640`, which hits `default: return BEST_FATTN_KERNEL_NONE` in `ggml/src/ggml-cuda/fattn.cu:1014-1015`.
  - `DeepSeek-Coder-V2-Lite` (`hd=192/128`, `gqa=1`): `splits=56`, `fattn_native=0` across all 3 (`turbo4` `pp=111.8/tg=30.3`, `q8_0` `712.7/47.1`, `f16` `1186.3/39.2`); `gqa_ratio=1` misses `case 192:` (`gqa_opt_applies` & `gqa_ratio % 8 == 0`), keeping all 27 `FLASH_ATTN_EXT` on CPU.
  - `Gemma-4-31B` (`-ngl 20`): `turbo4`/`q8_0` (`735/372`, `fattn_native=200`, `47.53 MiB`, `tg=2.5`) offload all 60 FA layers to `CUDA0`; `f16` (`659/90`, `fattn_native=0`, `47.53 MiB`, `tg=2.5`) keeps the 41 CPU layers on CPU.
  - `Certified Qwen3.6-35B-A3B`: `splits=471/175` (231 after realloc), `CUDA_Host=28.12 MiB`, `fattn_native_count=0`, `pp=460.5`, `tg=28.5 t/s` (`-v`); all 10 attn layers run on `CUDA0` via `BEST_FATTN_KERNEL_MMA_F16` (`TURBO4_0` absent from `FATTN_MMA_QUANT_TYPES`).
- **Ceiling Double-Count Fix (Convention (b) Post-Context):** Subtract `incremental_driver_overhead_mb = max(0, full_driver_overhead - base_cuda_context)` against post-context `free` (`7,674` $\to$ `7,323 MiB`), using cached `cuda_context_overhead_mb` (`89` MiB). Live warm selection: **`Gemma-4-31B` `-ngl 23`** (`proj=7,312 <= 7,323`, `drv_peak=7,379.12`) and **`Qwen3.8-27B` `-ngl 41`** (`proj=7,300 <= 7,323`, `drv_peak=7,387.12`).

## 21. FA Padded-Dim Dispatch Fix & Cache Validity Guard
- **FA Padded-Dim Dispatch (`ggml/src/ggml-cuda/fattn.cu`, `fattn-mma-f16.cuh`, `fattn-tile.cu/.cuh`, `template-instances/`):** Preserved 128-alignment padding in `llama-kv-cache.cpp` (`turbo4` WHT & `set-rows.cu` require `ne00 % 128 == 0`) and wired dispatch/configs/instances for `(640,512)` (lowering `nbatch_K2=128` at `ncols=64` so Ampere+ shared memory `99,648 B <= 101,376 B`), `(256,128)` (`192->256`), and `(384,256)` (`320->384`), while gating `can_use_vector_kernel` on `Q->ne[0] == V->ne[0]`.
  - **1a (`test-backend-ops`):** `166/166` `FLASH_ATTN_EXT` (`hsk=(640|384|256)`) OK; `run_fa_turbo4_padding_isolation` (`(640,512)` `TURBO4_0` vs unpadded `(576,512)` `F16`) passed with `max_abs_err = 0.000542268` and `zero_scale_probe_diff = 0`.
  - **1b (`test-fattn-disambiguation`, `ctest` `#71` of `80`):** Regression guard passes `4/4` (`(640,512)` `gqa=20`, `(256,128)` `gqa={8,16}`, `(384,256)` `gqa=32`).
  - **1c (`GLM-4.7-Flash` `n=3` unpolled):** `--sandwich-auto --spec-type none -c 4096` on `prompt_512.txt` moved from its own prior `6.0 t/s` (`233/188` splits, `16.83 MiB` host compute) to **`139/94` splits**, `5.00 MiB` host compute, `1410/1410` `FLASH_ATTN_EXT` on `CUDA0`, **`pp = 23.00 ± 1.06 t/s`**, **`tg = 27.97 ± 0.55 t/s` (`4.66x` vs own prior)**, `alloc_peak = 6,342.22 MiB` (`6,368.22 <= 7,323` Convention (b)), coherent `3/3`. Against matched `q8_0` (`-ub 128 --moe-cache-mib 4096`: `tg = 29.1 t/s`, `CUDA0 KV = 112.38 MiB`), `turbo4` (`CUDA0 KV = 60.72 MiB`) is **`-3.9%` — parity at `-46.0%` KV bytes** (not faster; earlier `23.1 t/s` from `--moe-cache-mib 4480` excluded; arms differ in expert placement `-cmoe` vs `--sandwich-auto`).
  - **Phase B Retrodiction (`GLM-4.7-Flash`):** `predict_decode_tps() = 24.56 t/s` vs pre-fix `5.87 t/s` (`+318.4%`) -> post-fix `27.97 t/s` (**`-12.2%`, `PASS`**); retrodiction flagged the dispatch bug, not a model defect.
- **`RuntimeMemoryCache` Validity Guard (`src/dispatch/runtime_memory_cache.{hpp,cpp}`, `tools/cli/cli.cpp`):** Records `free_at_start_mb` before model load and rejects persisting samples with contended startup VRAM (`free_at_start_mb < total - base_ctx - 64`), `driver_overhead_mb` outside `[0, 1024]`, or `alloc_peak < alloc_post_load`; verified by `test_runtime_memory_cache_contended_rejection`.
- **Read-Only Audits:** Dynamic smem `> 101,376 B` appears ONLY in `fattn-mma-f16.cuh` `turing`/`volta` `(640,512, ncols=64, nbK2=160)` (`103,744 B` / `104,256 B`; `ampere` max `99,648 B` non-quant, `100,992 B` quant; `fattn-tile.cuh` max `31,744 B` `nvidia_fp16`, `51,712 B` `nvidia_fp32`, `67,584 B` AMD). DeepSeek `gqa_ratio=1` (`(192,128)`/`(256,128)`) is blocked by `fattn.cu:982-991` and `fattn-tile.cuh:1337-1350`, and is viable for `BEST_FATTN_KERNEL_TILE` routing (`ncols2=1, cols_per_block=2`).
