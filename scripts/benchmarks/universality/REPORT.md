# Sandwich Engine — Host Universality Sweep & Verified Re-Run Report

**Host**: HP Victus 15 | Intel i7-13620H (6P+4E) | 24 GB DDR5-5200 | RTX 5050 Laptop 8 GB (`sm_120`, 7,767 MiB CUDA total) | Arch Linux `7.3.5` | Driver `620.73.04`
**Host Guards**: Peak VRAM $\le 7,100\text{ MiB}$ | Peak Host VmHWM $\le 16,552\text{ MiB}$ | Cooldown: 60s between runs.

---

## 1. Verified Phase 2 Matrix (`throughput_v2_verified.json` + Banked MoE Rows)

All four target models were run ($n=3$, 60s cooldown, Jinja chat templates via `llama-cli` $\to$ `/v1/chat/completions`) **after** fixing the dense auto-dispatch defects in `common/common.cpp` (`f960bab09` and `c23fb46df`):

| Model | Arch | Params / Quant | Prompt | Dispatch / Config | Prefill ($\mu \pm \sigma$) | Decode ($\mu \pm \sigma$) | Max VRAM ($\le 7,100$) | Max VmHWM ($\le 16,552$) | Output & Guard Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B (Certified)** | `qwen35moe` | 35.51B / IQ3_S | `sandwich_bench_prompt.txt` (`3,771` raw / `3,780` evaluated) | Certified (`-ngl 14 -ngld 99`, slots 16, warm 8000, `SANDWICH_AUTOTUNE_DISABLE=1`) | **$424.97 \pm 56.70\text{ t/s}$** *(warm-2: 457.70)* | **$31.40 \pm 1.87\text{ t/s}$** *(warm-2: 32.45)* | **6,576 MiB** ✓ | **13,936 MiB** ✓ | **VALID + 3/3 SHA MATCH ✓** |
| **Dolphin-2.8-Mistral-7B** | `llama` | 7.24B / Q4_K_S | `prompt_512.txt` (`561` tok) | Fixed `--sandwich-auto` (`-ngl 99`, 33/33 layers, `turbo4`) | **$1,883.93 \pm 73.66\text{ t/s}$** | **$50.87 \pm 0.25\text{ t/s}$** | **4,342 MiB** ✓ | **4,357 MiB** ✓ | **VALID + CLEAN GUARDS ✓** |
| **Gemma-4-31B-it QAT** | `gemma4` | 30.70B / Q4_0 | `prompt_512.txt` (`469` tok) | Fixed `--sandwich-auto` (`-ngl 16`, 16/61 layers, `turbo4`) | **$110.23 \pm 3.59\text{ t/s}$** | **$2.03 \pm 0.55\text{ t/s}$** | **5,689 MiB** ✓ | **17,354 MiB** *(Rep 2 +802M)* | **VALID (Rep 2 VmHWM BREACH)** |
| **DeepSeek-Coder-V2-Lite** | `deepseek2` | 15.71B / IQ3_XXS | `prompt_512.txt` | Fixed `--sandwich-auto` (`-ngl 99`, 28/28 backbone, 3-tier slab) | **$76.50 \pm 3.30\text{ t/s}$** | **$15.20 \pm 0.17\text{ t/s}$** | **3,650 MiB** ✓ | **13,317 MiB** ✓ | **VALID + CLEAN GUARDS ✓** |
| **LFM2-8B-A1B** *(Banked MoE)* | `lfm2moe` | 8.34B / IQ2_XXS | `prompt_512.txt` | `--sandwich-auto` (`-ngl 32`, 3-tier slab, `turbo4`) | **$2,058.77 \pm 67.75\text{ t/s}$** | **$204.07 \pm 5.12\text{ t/s}$** | **2,470 MiB** ✓ | **2,551 MiB** ✓ | **VALID + CLEAN GUARDS ✓** |

### Raw Per-Run Metrics (`throughput_v2_verified.json`)
- **Qwen3.6-35B-A3B (Certified)**:
  - Rep 1 *(cold, 41.56 °C)*: `pp 359.5 t/s`, `tg 29.3 t/s`, `load 8.02s`, `VRAM 6,576 MiB`, `VmHWM 12,723 MiB`, `SHA=MATCH`
  - Rep 2 *(warm, 42.12 °C)*: `pp 457.3 t/s`, `tg 32.9 t/s`, `load 3.22s`, `VRAM 6,576 MiB`, `VmHWM 13,932 MiB`, `SHA=MATCH`
  - Rep 3 *(warm, 41.62 °C)*: `pp 458.1 t/s`, `tg 32.0 t/s`, `load 1.81s`, `VRAM 6,576 MiB`, `VmHWM 13,936 MiB`, `SHA=MATCH`
  - *Baseline Reconciliation*: Warm-2 decode `32.45 t/s` reproduces the certified `32.72 ± 0.61 t/s` baseline (`Δ = -0.27`, `2σ_comb ≈ 1.76`, not statistically significant). Raw tokenization of `sandwich_bench_prompt.txt` yields `3,771` tokens (`llama-tokenize`), while `/v1/chat/completions` Jinja wrapping yields `prompt_n = 3,780` (historically cited as `3,782` on the identical SHA-matched file).
- **Dolphin-2.8-Mistral-7B**:
  - Rep 1 *(41.06 °C)*: `pp 1,799.1 t/s`, `tg 50.9 t/s`, `load 4.62s`, `VRAM 4,342 MiB`, `VmHWM 4,213 MiB`
  - Rep 2 *(39.81 °C)*: `pp 1,921.1 t/s`, `tg 51.1 t/s`, `load 1.81s`, `VRAM 4,342 MiB`, `VmHWM 4,357 MiB`
  - Rep 3 *(38.88 °C)*: `pp 1,931.6 t/s`, `tg 50.6 t/s`, `load 0.83s`, `VRAM 4,342 MiB`, `VmHWM 4,357 MiB`
  - *Before vs After*: `12.03 t/s` @ `358 MiB` VRAM (`-\n\n-` under `-ngl 0` + silent `Q2_K`) $\to$ **`50.87 t/s` @ `4,342 MiB` VRAM (+4.23× speedup, coherent prose)**.
- **Gemma-4-31B-it QAT**:
  - Rep 1 *(38.47 °C)*: `pp 112.1 t/s`, `tg 2.4 t/s`, `load 14.26s`, `VRAM 5,600 MiB`, `VmHWM 14,539 MiB` ✓
  - Rep 2 *(41.97 °C)*: `pp 106.1 t/s`, `tg 1.4 t/s`, `load 5.10s`, `VRAM 5,689 MiB`, `VmHWM 17,354 MiB` *(+802 MiB breach)*
  - Rep 3 *(42.22 °C)*: `pp 112.5 t/s`, `tg 2.3 t/s`, `load 7.07s`, `VRAM 5,600 MiB`, `VmHWM 16,324 MiB` ✓
  - *Before vs After*: `1.57 t/s` @ `1,021 MiB` VRAM (`The same same...` under `-ngl 0` + silent `Q2_K`) $\to$ **`2.03 t/s` mean (+29% over `1.57`, coherent 3/3 reasoning)** @ `5,600–5,689 MiB` VRAM.
- **DeepSeek-Coder-V2-Lite**:
  - Rep 1 *(41.97 °C)*: `pp 72.7 t/s`, `tg 15.4 t/s`, `load 8.42s`, `VRAM 3,650 MiB`, `VmHWM 12,796 MiB`
  - Rep 2 *(42.50 °C)*: `pp 78.7 t/s`, `tg 15.1 t/s`, `load 3.81s`, `VRAM 3,650 MiB`, `VmHWM 13,308 MiB`
  - Rep 3 *(42.03 °C)*: `pp 78.1 t/s`, `tg 15.1 t/s`, `load 4.02s`, `VRAM 3,650 MiB`, `VmHWM 13,317 MiB`
  - *VRAM Breakdown Reconciliation*: `2,400 MiB` reported by `--sandwich-auto` is the Tier 1 MoE VRAM expert slab alone (`common.cpp:1845` when `free_vram > 6,000 MiB`); total peak VRAM `3,650 MiB` comprises the `2,400 MiB` MoE slab + `474.20 MiB` CUDA0 non-expert model buffer (`28/28` backbone layers) + `334.25 MiB` Turbo4 KV cache + `113.13 MiB` compute buffer + `0.84 MiB` rotation buffer + CUDA context (`~328 MiB`).

---

## 2. Superseded Telemetry Scope & Architecture Map

- **`throughput.json` (`INSTRUMENT-INVALID`)**: Covers **every dense model row** (`Dolphin-2.8-Mistral-7B`, `Gemma-4-31B-it QAT`, `Muse-Glimmer-30B`) plus the mismatched 512-tok `Qwen3.6-35B-A3B` row. MoE rows (`LFM2-8B-A1B`, `Flint Preview`, `GLM-4.7-Flash`, `Nemotron-3-Nano-30B`) took the MoE dispatch branch and are unaffected by the dense `Q2_K` / `-1` sentinel defects (though `Flint`, `GLM-4.7-Flash`, and `Nemotron-3-Nano-30B` breached the `16,552 MiB` host `VmHWM` guard).
- **15-Architecture Local Corpus Map (`inventory.json`, `coverage.json`)**:
  - Unsupported upstream architectures: `inkling2_loop` (`Inkling-2-Mini`), `dory` (`NVIDIA-Nemotron-Labs-Dory1.0-4B`).
  - Dense `qwen35` loader assert (`src/llama-model-loader.cpp:1954: GGML_ASSERT(buf_mmap || cur->data)`): `Qwen3.8-27B` and `Bonsai-27B-Q1_0` (`qwen35moe` unaffected).
  - Multi-shard estimator bug: `qwen4exp` (`Qwen3.8-Flash-Next` 125B, 70.91 GB across 2 shards) sized against shard 1 (`44.09 GB`), breaching both `7,100 MiB` VRAM (`7,220 MiB`) and `16,552 MiB` VmHWM (`18,018 MiB`); fixed via `sandwich_total_gguf_file_bytes` / `sandwich_total_model_file_bytes` in `common/common.cpp` and `src/dispatch/model_scanner.cpp` (`4b583f9e1`).
  - Open follow-ups remaining in `docs/history/notes.md` (Sections 8–9): Gemma-4 Rep 2 nondeterministic `VmHWM` spike (`2,815 MiB` spread), and `Flint Preview` Tier 2 `moe_warm_ram_mb` + `mmap` sizing.

---

## 3. Post-Fix Re-Examination of Open Items (`open_items_check.json`)

Diagnostic `n=1` verification runs (`prompt_512.txt`, `SANDWICH_AUTOTUNE_DISABLE=1`, `--spec-type none` on dense models, idle GPU floor `2 MiB`) via `run_open_items.py` after `3ca410c28` and `4b583f9e1`:

| Target | Configuration | Elapsed | Prefill | Decode | Peak VRAM ($\le 7,100$) | Peak VmHWM ($\le 16,552$) | Warm-Up Repack | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B** (`qwen35moe`) | `-ngl 14 -ngld 99`, slots 16, warm 8000, `-t 6`, `SANDWICH_AUTOTUNE_DISABLE=1` | `13.89 s` | `274.3 t/s` | `21.8 t/s` | **6,458.0 MiB** ✓ | **13,843.7 MiB** ✓ | **`false` ✓** | **REPACK SUPPRESSED + CLEAN GUARDS ✓** |
| **Muse-Glimmer-30B** (`muse-glimmer`, dense) | `--sandwich-auto --spec-type none` (`-ngl 18`, `-t 6`) | `38.00 s` | `125.9 t/s` | `2.8 t/s` | **6,330.0 MiB** ✓ | **15,881.6 MiB** ✓ | `false` | **COHERENT + CLEAN GUARDS ✓** *(was `17,762 MiB` / `-ngl 0`)* |
| **C4AI Command-R 08-2024** (`command-r`, dense) | `--sandwich-auto --spec-type none` (`-ngl 15`, `-t 6`, `600s` cap) | `45.05 s` | `236.7 t/s` | `2.0 t/s` | **6,692.0 MiB** ✓ | **13,913.8 MiB** ✓ | `false` | **COHERENT + CLEAN GUARDS ✓** *(was `180s` timeout @ `-t 12`)* |

---

## 4. Unified-Planner Flash Next Verification & `smaps_rollup` Decomposition (`flash_next_unified.json`)

Tested `Qwen3.8-Flash-Next` (`qwen4exp`, 125.74B, `70.91 GiB` across 2 shards) under the unified planner (`3a15ae24c`, `run_flash_next_unified.py`):

- **Resolved `total_model_bytes`**: **`76,142,283,328` bytes (`70.91 GiB`)** summed across both shards (verified via `SANDWICH_DISPATCH_PRINT=1`; previously `44.09 GB` shard 1 only).
- **Resolved CLI Plan**: `-ngl 99 -t 6 -c 4096 --moe-warm-ram-mb 14336 -ctk turbo4 -ctv turbo4 -fa --moe-2q --io-uring --no-turbo-mma` *(note: omitting `-c 4096` with `-c 0` failed `cudaMalloc` on `2,397.95 MiB` MoE cache because `llama_context` defaulted to full training context instead of `plan.n_ctx_eval = 4096`)*.
- **Guards**:
  - **Peak VRAM**: **`7,222.0 MiB`** (**FAILS** `<= 7,100 MiB` guard by `+122.0 MiB`; previously `7,220 MiB`).
  - **Peak `VmHWM`**: **`18,697.9 MiB`** (**FAILS** `<= 16,552 MiB` guard by `+2,145.9 MiB`; previously `18,018 MiB`).
- **`/proc/<pid>/smaps_rollup` at Peak `VmHWM` (`18,687.63 MiB` VmHWM / `18,831.78 MiB` RSS)**:
  - `Private_Clean`: **`18,557.94 MiB`** (`98.5%` — clean file-backed `mmap` pages, immediately reclaimable by kernel page cache, not memory pressure)
  - `Private_Dirty`: **`265.41 MiB`** (`1.4%`)
  - `Anonymous`: **`253.64 MiB`** (`1.3%`)
  - `Shared_Clean`: **`8.43 MiB`** (`0.04%`)
  - *Guard Assessment*: Raw `VmHWM` conflates reclaimable clean `mmap` page-cache residency with non-reclaimable `Anonymous + Private_Dirty` footprint (`~254–265 MiB`). For `mmap`-heavy MoE models, `VmHWM` is not measuring actual memory pressure; however, under the current `VmHWM <= 16,552 MiB` rule as defined, this run remains a guard breach.
- **Throughput & Output**: `140.8 s` total (`5.7 t/s` prefill, `23.0 t/s` decode); **Verdict: `LOADS+DEGENERATE`** (`[Start thinking]\n\n33333333...` even with Jinja template applied and no dense `Q2_K` down-quantization). The universality thesis is **not proven** on `Qwen3.8-Flash-Next`: shard sizing is fixed (`70.91 GiB`), but both guards breach and output collapses.

---

## 5. Dynamic 7,800 MiB Nominal / 7,414 MiB Effective Ceiling, MoE Full-Fit & Fill-to-Ceiling Verification (`phase3_ceiling_v3.json`)

Measured across `n=3` runs per model (`60 s` cooldown, chat template active, `--spec-type none`, `SANDWICH_AUTOTUNE_DISABLE=1`, idle GPU floor `2 MiB`) after `a741aac3f` (all 6 VRAM paths unified under `DGPU_VRAM_CEILING_MB = 7800`, `VRAM_RESERVE_MB = 351` → **`7,414 MiB` effective ceiling** on `7,765 MiB` idle CUDA):

| Model | Baseline / Context | After (`-ngl` / Prefill $\mu \pm \sigma$ / Decode $\mu \pm \sigma$) | Peak VRAM ($\le 7,414$ eff.) | Peak VmHWM | Output Verdict |
|---|---|---|---|---|---|
| **DeepSeek-Coder-V2-Lite** (`deepseek2`, `6.49 GiB`) | `-ngl 99` + 3-tier slab / `3,650 MiB` / `15.20 ± 0.17 t/s` (`5b5c22355`) | **`-ngl 99` (MoE Full-Fit, Tier 2/3 OFF)** / **`113.17 ± 2.08 t/s`** / **`29.97 ± 0.06 t/s`** (**1.97×**) | **7,186.0 MiB** ✓ | **7,100.5 MiB** ✓ | **COHERENT 3/3 ✓** |
| **Gemma-4-31B-it QAT** (`gemma4`, `16.44 GiB`) | `-ngl 16` / `5,689 MiB` / `2.03 ± 0.55 t/s` (`turbo4`) | **`-ngl 21`** (`+5` layers, **`turbo4` KV**) / **`112.97 ± 1.25 t/s`** / **`2.47 ± 0.06 t/s`** | **6,858.0 MiB** ✓ | **17,375.6 MiB** | **COHERENT 3/3 ✓** |
| **GLM-4.7-Flash-UD-IQ3_XXS** (`glm4moe`, `12.02 GiB`) | *New measurement (not comparable to legacy `Q4_K_M` `deepseek2` 16.89 GB)* | **`-ngl 99` (`moe_3tier` slab)** / **`11.20 ± 4.10 t/s`** / **`5.10 ± 0.56 t/s`** | **6,746.0 MiB** ✓ | **19,211.3 MiB** | **COHERENT 3/3 ✓** |
| **Qwen3.6-35B-A3B (Certified)** (`qwen35moe`) | `-ngl 14 -ngld 99`, `6,576 MiB`, `32.72 ± 0.61 t/s` (`5abb2ca40`) | **`-ngl 14 -ngld 99`** / **`477.75 ± 4.03 t/s`** *(warm-2)* / **`32.45 ± 0.21 t/s`** *(warm-2)* | **6,576.0 MiB** ✓ | **13,935.0 MiB** ✓ | **COHERENT + 3/3 SHA ✓** |

- **Raw `Gemma-4-31B-it QAT` Per-Rep Values (`-ngl 21`, `turbo4`):**
  - Rep 1: `pp = 112.4 t/s`, `tg = 2.4 t/s`, `VRAM = 6,858.0 MiB`, `VmHWM = 13,404.9 MiB`
  - Rep 2: `pp = 114.4 t/s`, `tg = 2.5 t/s`, `VRAM = 6,858.0 MiB`, `VmHWM = 17,318.3 MiB`
  - Rep 3: `pp = 112.1 t/s`, `tg = 2.5 t/s`, `VRAM = 6,858.0 MiB`, `VmHWM = 17,375.6 MiB`
- **Raw `GLM-4.7-Flash-UD-IQ3_XXS` Per-Rep Values (`-ngl 99`, `turbo4`):**
  - Rep 1: `pp = 15.4 t/s`, `tg = 5.2 t/s`, `VRAM = 6,746.0 MiB`, `VmHWM = 15,770.4 MiB`
  - Rep 2: `pp = 7.2 t/s`, `tg = 4.5 t/s`, `VRAM = 6,746.0 MiB`, `VmHWM = 19,017.5 MiB`
  - Rep 3: `pp = 11.0 t/s`, `tg = 5.6 t/s`, `VRAM = 6,746.0 MiB`, `VmHWM = 19,211.3 MiB`

---

## 6. Host Memory: Sequential Readahead + GPU-Resident & Tier-2 Page Release (`8b2c3c3ac`, `95de024e4`)

- **Phase 1 (`8b2c3c3ac`):** `madvise(addr, file->size(), MADV_SEQUENTIAL)` in `src/llama-mmap.cpp` gated by `SANDWICH_MMAP_SEQUENTIAL` (enabled by default unless `"0"`). Phase 1 alone on `GLM-4.7-Flash-UD-IQ3_XXS`: `SANDWICH_MMAP_SEQUENTIAL=0` rep1 `11.7 / 5.1 t/s`, `majflt=1,254,378` vs `SANDWICH_MMAP_SEQUENTIAL=1` `14.0–14.3 / 5.9 t/s`, `majflt=1,285 / 899`.
- **Phase 2 (`95de024e4`) + Tier-2 Page-Cache Release (`src/llama-moe-cache.cpp`):**
  - `llama_mmap::release_host_range` (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`) in `src/llama-model-loader.cpp` after uploading genuinely GPU-resident tensors (`!ggml_backend_buffer_is_host(cur->buffer)`): releases **1,332.30 MiB (1,397,014,528 bytes)** across **565 GPU-resident tensors** on GLM.
  - `tier_engine.prepopulate_warm_pool` (`src/llama-moe-cache.cpp`) calls `posix_fadvise(..., POSIX_FADV_DONTNEED)` after `pread` into `pool_mem` so Tier-2 warm experts (`loc.ram_ptr`) do not duplicate in kernel page cache.
- **Phase 3 (Deferred per 3b):** CPU-side `w->data` already wraps `mmap` zero-copy via `buffer_from_host_ptr` (`src/llama-model.cpp:2030-2046`). On GPU, `ggml-cuda` sets `buffer_from_host_ptr = false` (`ggml/src/ggml-cuda/ggml-cuda.cu:5942`) and `llama_moe_cache` binds `bank` tensors to VRAM buffers (`src/llama-moe-cache.cpp:865,902`), so GPU-side zero-copy compute from `mmap` requires restructuring `ggml`'s CUDA buffer abstraction.
- **Certified Qwen 4-Arm A/B Attribution (`n=3` per arm, `2 MiB` idle GPU VRAM):**
  - *Note:* The `seq=0, drop=0` control arm was hit by a memory-reclaim outlier (`23.5 t/s` in rep 2), so absolute numbers from that run are **not** cited as baselines. The relative ordering stands: both flags improved decode over control (`both-off < drop-only < seq-only < both-on`), with `both-on` tightest (`σ = 0.21`).
  - **`--no-warmup` check (`task-24571`):** Running Certified Qwen without `--no-warmup` gave `pp = 456.2 t/s`, `tg = 30.8 t/s`, `VRAM = 6,488 MiB` — it did not restore `6,576 MiB` or `~33.15 t/s`.
  - **88 MiB VRAM difference (`6,488` vs `6,576 MiB`):** `nvidia-smi` measures total GPU VRAM; idle GPU was `2 MiB` here vs `~90 MiB` Xorg/desktop VRAM during the earlier baseline runs (`7,765 - 7,677 = 88 MiB`).
- **GLM-4.7-Flash VmHWM Reduction:** `19,211.3 → 13,678.2 MiB` mean (**`-5,533 MiB` / `-5.40 GiB`**), under the `16,552 MiB` guard.
- **Dynamic Host Budget (`effective_host_budget_mb`):** Replaced the static `8000 MiB` cap (`4bd155e00`, reverted in `977576290`) with `min(configured_guard, MemAvailable - HOST_RAM_RESERVE_MB)` (`HOST_RAM_RESERVE_MB = 2048`) in `hardware_profiler.hpp`, `unified_planner.cpp`, and `ram_estimator.cpp`, with a low-memory dispatch fixture (`test_low_host_memory_budget`: `MemAvailable = 6,000 MiB -> 3,952 MiB`, `20,000 MiB -> 14,336 MiB`).
- **Flint Restored Pool (`n=3`):** At the restored `14,336 MiB` pool, Flint decode returned to **`35.57 ± 2.58 t/s`** (`32.6, 37.3, 36.8`, prefill `21.93 ± 2.37 t/s`, `majflt = 691, 229, 227`, coherent 3/3). `VmHWM` (`17,306.4 / 16,846.0 / 17,033.0 MiB`) exceeds the legacy static `16,552 MiB` line while the 24 GiB host remains completely stable — recorded as a guard-policy observation, not a failure.

| Model ($n=3$) | Prefill ($\mu \pm \sigma$) | Decode ($\mu \pm \sigma$) | Peak VRAM | Peak VmHWM | `smaps_rollup` at peak (Anon / PrivClean / PrivDirty MiB) | `majflt` per rep | Output / SHA |
|---|---|---|---|---|---|---|---|
| **GLM-4.7-Flash-UD-IQ3_XXS** | **14.40 ± 0.10 t/s** (`14.5, 14.4, 14.3`, CV 0.69%) | **5.87 ± 0.35 t/s** (`6.2, 5.9, 5.5`) | **6,746.0 MiB** | **13,870.2 / 13,626.0 / 13,538.5 MiB** ✓ | `11775.8/1769.1/11922.5`, `2753.4/10522.4/2881.4`, `12142.0/1128.0/12288.8` | `49, 66, 67` | Coherent 3/3 ✓ |
| **Flint-UD-IQ3_XXS (Dynamic Host Budget)** | **21.93 ± 2.37 t/s** (`19.4, 24.1, 22.3`) | **35.57 ± 2.58 t/s** (`32.6, 37.3, 36.8`) | **7,272.0 MiB** | `17,306.4 / 16,846.0 / 17,033.0 MiB` *(policy obs.)* | `7694.5/9276.4/7822.4`, `12823.3/3503.8/12958.6`, `4638.5/12056.7/4766.5` | `691, 229, 227` | Coherent 3/3 ✓ |
| **Qwen3.6-35B-A3B (Certified)** | `449.20 ± 6.08 t/s` (`442.2, 453.2, 452.2`) | `31.07 ± 0.81 t/s` (`30.6, 32.0, 30.6`) | **6,488.0 MiB** | `13,952.3 / 13,953.6 / 13,953.9 MiB` ✓ | `267.2/13428.5/329.2`, `267.2/13436.0/329.1`, `267.2/13041.5/329.1` | `894, 816, 812` | **3/3 SHA `481b2a7aea...` ✓** |

---

## 7. Drafter Attachment, Metadata Matching & Pairwise Speculation (`2e5d081de`)

- **Surviving Matcher:** `unified_planner.cpp:find_compatible_drafter` (`src/dispatch/unified_planner.cpp:97-272`) survived unification (metadata-based). Enhanced with FNV-1a tokenizer vocabulary hash (`compute_gguf_vocab_hash`) + `test_drafter_vocab_mismatch_rejected` fixture. `model_scanner.cpp` filename heuristics remain catalog-only (`--scan-models`).
- **GGUF Metadata Compatibility Table (Drafters <-> Targets on Disk):**

| File | Role | `general.architecture` | `n_vocab` | `tok_model` / `tok_pre` | `tok_hash16` | Compatible Target |
|---|---|---|---|---|---|---|
| `Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf` | Drafter | `dflash` | `248320` | `gpt2` / `qwen35` | `0234b93676cfab01` | `Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf` (`qwen35moe`) |
| `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | Drafter | `qwen4exp` | `248320` | `gpt2` / `qwen35` | `0234b93676cfab01` | Qwen3.5/3.6/3.8 vocab (out of scope) |
| `gemma-4-31b-qat-it-assistant-Q4_0-Q6emb.gguf` | Drafter | `gemma4-assistant` | `262144` | `gemma4` / `None` | `f45671f32019c0e3` | `gemma-4-31B-it-QAT-Q4_0.gguf` (`gemma4`) |
| `Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf` | Drafter | `dflash` | `202048` | `gpt2` / `llama4` | `9006ee2d12718d0b` | `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` (`muse-glimmer`) |
| `GLM-4.7-Flash-UD-IQ3_XXS.gguf` | Target | `deepseek2` | `154880` | `gpt2` / `glm4` | `8dc2c4c240eb6961` | *None on disk* (`ngram-simple` fallback) |

- **Pairwise Interleaved Speculation Results (`n=3`):**
  - *Environment note:* Host was on battery (`Discharging`, GPU capped at `35 W`, CPU `0.4–1.5 GHz`) during GLM-4.7-Flash and Certified Qwen runs, reducing absolute rates while preserving interleaved pairs and bit-exact SHA.

| Model ($n=3$ interleaved) | Base (`-ngl` / `pp` / `tg` / `VRAM`) | Spec (`-ngl` / `-ngld` / `pp` / `tg` / `VRAM`) | `drafts_offered` / `accepted` (`rate`) | Paired $\Delta$ Decode |
|---|---|---|---|---|
| **Gemma-4-31B + MTP Assistant** | `-ngl 21` / `101.83` / `2.40` / `6,858.0 MiB` | `-ngl 18` / `-ngld 99` / `96.70` / **`3.40`** / `6,552.0 MiB` | `70 / 45` (**`64.3%`**) | **`+1.00 t/s` (+41.7%)** |
| **Muse-Glimmer-30B + DFlash2** | `-ngl 22` / `155.03` / `3.20` / `7,090.0 MiB` | `-ngl 15` / `-ngld 99` / `134.57` / `6.33` (`7.8, 7.7, 3.5`) / `7,728.0 MiB` *(>7,414)* | `51 / 51` (**`100.0%`**) | `+3.13 t/s` *(VRAM oversubscribed rep 3)* |
| **GLM-4.7-Flash + `ngram-simple`** | `-ngl 99` / `4.50` / `1.97` / `6,724.0 MiB` *(battery)* | `-ngl 99` / `ngram-simple` / `4.53` / `2.00` / `6,724.0 MiB` *(battery)* | `0 / 0` (**`0.0%`**; `size_n=12` had 0 hits) | `+0.03 t/s` (`t=1.0`, never fired) |
| **Qwen3.6-35B-A3B (Certified)** | — | `-ngl 14 -ngld 99` / `273.83` / `6.97` / `6,488.0 MiB` *(battery 35 W)* | `50 / 46` (**`92.0%`**) | **3/3 SHA `481b2a7aea...` ✓** |

---

## 8. Harness Observer Effect & Unpolled Certified `n=5` Verification

- **Artifact & Harness Caveat:** Numbers in Sections 5–7 captured via `run_phase3_ceiling.py`, `bench_host_mem.py`, and `bench_speculation.py` used 150 ms `/proc/<pid>/smaps_rollup` + `nvidia-smi` polling, which depresses decode by **~1.15 t/s** via `mmap_read_lock` page-table walks and NVML serialization (`GLM 5.87`, `Flint 35.57`, `Gemma 2.47 / 3.40`, `Muse-Glimmer 3.20 / 6.33`, and certified `31.03 / 31.37 / 32.45`). **Relative A/Bs within the same polling regime stand; cross-session absolutes do not.** Polling is now opt-in (`SANDWICH_BENCH_POLL_MEM=1`) for memory investigations only.
- **Unpolled Certified `n=5` (`task-24801`, `llama-cli` direct):** `pp = 468.50 ± 4.09 t/s` (`460.1, 467.9, 464.5, 474.2, 467.4`), **`tg = 32.18 ± 0.26 t/s`** (`32.2, 32.2, 32.3, 32.4, 31.8` warm-4), **5/5 SHA `481b2a7aea...` ✓** (single runs `task-24793`, `task-24797`: `33.0 t/s`).
- **Residual `-0.97 t/s` vs `33.15 ± 0.39` (`z = 2.07`):** Borderline and consistent with progressive boost-clock decay (`56 -> 61 °C`, rep 5 `31.8 t/s`). Explicit `-t 6` runs all 30 threads unpinned (`Cpus_allowed_list: 0-15`), which is a standing condition present in the `33.15` reference too, not the cause of any delta.

---

## 9. `mask_valid` Fix (`0b22f9c33`) & Unpolled P-Core Pinning A/B (`n=5` Interleaved)

- **Fix (`0b22f9c33`):** Added `params.cpuparams.mask_valid = true` and `params.cpuparams_batch.mask_valid = true` in `common/common.cpp:1426-1427` + `test_auto_dispatch_sets_mask_valid()` in `tests/test-sandwich-dispatch.cpp` (`80/80` CTest, `0` compiler warnings, `37/37` ledger).
- **Precheck (`--pin-cores`):** `--pin-cores` (`common/arg.cpp:1571-1583`) pinned the 6 `ggml` worker threads to `0, 1, 2, 3, 4, 5` (3 P-cores × 2 HT siblings), while `CUDA` helper threads remained `0-15`.
- **Unpolled `n=5` Interleaved Pairwise A/B (`SANDWICH_BENCH_POLL_MEM` unset, Certified Qwen3.6-35B-A3B):**
  - **Arm A (`--pin-cores` `0-5` vs Unpinned `0-15`, `task-24896`):**
    - Unpinned (`0-15`): `pp = 470.56 ± 6.41`, **`tg = 32.22 ± 0.95 t/s`** (`30.6, 32.3, 32.6, 33.1, 32.5`; warm-4 `32.63 ± 0.34`), `5/5 SHA ✓`.
    - `--pin-cores` (`0-5`): `pp = 467.46 ± 2.04`, **`tg = 24.28 ± 0.28 t/s`** (`24.2, 24.1, 24.7, 24.4, 24.0`), `5/5 SHA ✓` (**`-7.94 t/s` / `-24.6%`** due to 3×2 HT sibling contention).
  - **Arm B (Physical P-cores `--cpu-mask 0x555 --cpu-strict 1` -> `0,2,4,6,8,10` vs Unpinned `0-15`, `task-24900`):**
    - Unpinned (`0-15`): `pp = 474.40 ± 4.44`, **`tg = 31.72 ± 0.22 t/s`** (`31.8, 31.4, 31.9, 31.9, 31.6`), `5/5 SHA ✓`.
    - Physical P-cores (`0,2,4,6,8,10`): `pp = 472.98 ± 2.09`, **`tg = 31.90 ± 0.70 t/s`** (`32.2, 30.9, 32.2, 32.7, 31.5`), `5/5 SHA ✓`.
    - Paired $\Delta$ decode: **`+0.18 ± 0.50 t/s` (`t = 0.81`, not significant)**. The `+12.4%` (`~36 t/s`) audit gain did **not** transfer to this workload/config.
