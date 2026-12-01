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
