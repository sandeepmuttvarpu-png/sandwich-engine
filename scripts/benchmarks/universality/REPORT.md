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
- **Flint Rep-2 & Warm-Pool Cap (`8000 MiB`):** In the pre-Tier-2-release run, Flint rep 2 took `1,136,723` major faults (`12.3 / 19.1 t/s`) due to `kswapd` reclaim (`~12.8 GiB` anonymous + `~4.2 GiB` file cache on 24 GiB RAM; clean reps 1 & 3 averaged `21.3 / 34.7 t/s`). Capping `--moe-warm-ram-mb` at `8000` on `<30,000 MiB` hosts (`src/dispatch/unified_planner.cpp`) brought Flint `VmHWM` under `16,552 MiB` (`15,571.3 / 16,084.0 / 16,059.4 MiB`, `Anon = 3,338.5–3,664.5 MiB`, `majflt = 853, 225, 250`), with decode `11.50 ± 0.20 t/s` (`11.3, 11.7, 11.5`) vs `35.67 ± 1.06 t/s` with the `14,336 MiB` pool.

| Model ($n=3$) | Prefill ($\mu \pm \sigma$) | Decode ($\mu \pm \sigma$) | Peak VRAM | Peak VmHWM | `smaps_rollup` at peak (Anon / PrivClean / PrivDirty MiB) | `majflt` per rep | Output / SHA |
|---|---|---|---|---|---|---|---|
| **GLM-4.7-Flash-UD-IQ3_XXS** | **14.40 ± 0.10 t/s** (`14.5, 14.4, 14.3`, CV 0.69%) | **5.87 ± 0.35 t/s** (`6.2, 5.9, 5.5`) | **6,746.0 MiB** | **13,870.2 / 13,626.0 / 13,538.5 MiB** ✓ | `11775.8/1769.1/11922.5`, `2753.4/10522.4/2881.4`, `12142.0/1128.0/12288.8` | `49, 66, 67` | Coherent 3/3 ✓ |
| **Flint-UD-IQ3_XXS (`14,336 MiB` pool)** | `24.30 ± 2.61 t/s` (`27.0, 21.8, 24.1`) | `35.67 ± 1.06 t/s` (`35.5, 34.7, 36.8`) | **7,272.0 MiB** | `17,441.4 / 17,870.5 / 17,137.8 MiB` | `12598.0/4262.1/12732.8`, `10173.4/7422.7/10301.3`, `12810.2/3975.0/12945.3` | `14746, 1160, 1299` | Coherent 3/3 ✓ |
| **Flint-UD-IQ3_XXS (`8,000 MiB` cap)** | `21.30 ± 1.82 t/s` (`23.4, 20.2, 20.3`) | `11.50 ± 0.20 t/s` (`11.3, 11.7, 11.5`) | **7,272.0 MiB** | **15,571.3 / 16,084.0 / 16,059.4 MiB** ✓ | `3664.5/11532.8/3792.5`, `3423.7/12293.2/3551.7`, `3338.5/12418.4/3466.5` | `853, 225, 250` | Coherent 3/3 ✓ |
| **Qwen3.6-35B-A3B (Certified)** | `449.20 ± 6.08 t/s` (`442.2, 453.2, 452.2`) | `31.07 ± 0.81 t/s` (`30.6, 32.0, 30.6`) | **6,488.0 MiB** | `13,952.3 / 13,953.6 / 13,953.9 MiB` ✓ | `267.2/13428.5/329.2`, `267.2/13436.0/329.1`, `267.2/13041.5/329.1` | `894, 816, 812` | **3/3 SHA `481b2a7aea...` ✓** |
