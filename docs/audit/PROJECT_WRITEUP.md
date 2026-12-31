# Sandwich Engine — Project Writeup & Post-Mortem

**Date:** 2026-12-31  
**Baseline Commit:** `78acbf382` (clean tree, `91` CTest targets, tagged release prior: `sandwich-v0.1.0` at `2553f9eb4`)  
**Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`8,151 MiB` VRAM, `sm_120`, 20 SMs), `23.09 GiB` usable DDR5 RAM, NVMe SSD, Linux x86_64.

---

## 1. Thesis & Scope

Sandwich Engine is a heterogeneous 3-tier (VRAM / DDR5 / NVMe) `llama.cpp` fork built around **architectural universality on consumer hardware**: running fine-grained MoE, hybrid-recurrent MoE, dense GQA, ISWA/SWA, and MLA MoE models with automated VRAM/RAM budgeting and persistent structural verification — rather than hand-tuning peak throughput on one or two target models.

That thesis was tested directly against an external competitor (**Strata `0.1.94`**) on the same host and exact GGUF files.

---

## 2. Universality Suite (`10.0 / 10` Instrumented, `91` CTest Targets)

Every axis is implemented as a persistent CTest target with explicit `expected_gaps` lists enforcing `stale_gaps == 0` so promoted fixes stay guarded:

| Axis | Target | Coverage & Key Notes |
| :---: | :--- | :--- |
| 1 | `test-sandwich-dispatch` | Planner budgeting, warm-pool pin preservation, VRAM caps, `moe_cache` sizing. |
| 2 | `test-graph-invariants` | Fork-isolated graph invariants across `306` columns (arch × `{F16, TURBO4}`), WHT rotation placement, padded MLA dims, indexer F16 forcing. |
| 3 | `test-quant-surface` + `test-backend-ops` | Descriptor quant classification + GPU-vs-CPU ops (`TURBO_WHT` `16/16`, `FLASH_ATTN_EXT` `4,540/4,540` incl. symmetric `turbo2`/`turbo3`/`turbo4` `12/12` each). |
| 4 | `test-memory-delegation` | `20` virtuals × `9` composite wrappers (`165` matrix cells, `0 ABSENT+SENTINEL`, `4` known `dsv4` partials). |
| 5 | `test-tokenizer-oracle` (`#88`) | `10` local model families × `5` adversarial categories × `2` modes vs upstream `9835ebd` (`100/100` PASS). |
| 6 | `test-template-surface` | L1/L2 chat templates + `67`-enum pre-type audit (`PASS=920`, `0 DORMANT-BUG`, `18 BENIGN`). |
| 7 | `test-rope-surface` | Two-tier RoPE type × scaling audit, `dynamic_yarn` explicit-flag fix (`9` Tier-B cells promoted). |
| 8 | `test-multimodal-surface` (`#82`) | Weight-free preprocessing (`4` families, `mtmd_bitmap` C API) + `no_alloc` `mmproj` load + fork-isolated vision graph (`6/7` local `mmproj` PASS; `inkling2v` tracked as `LIVE-BUG`). |
| 9 | `test-spec-lossless` (`#87`) | Persistent speculation × arch losslessness check under `-nofanq` (captures near-tie batch-shape divergences honestly). |
| 10 | `test-numerical-parity` (`#89`) | Sandwich vs upstream `9835ebd` PPL parity across `3` diverse arch classes (`ran=6, hard_fails=0`; flags `gemma4_31b/turbo4` `17.553%` PPL delta). |

---

## 3. Five Key Engineering Findings

1. **KV Quantization Floor & V2 Free Lunch (`Qwen3.6-35B-A3B` at 32k):**  
   `K4/V4` 5/5, `K4/V2` 5/5 (`+13.2%`), `K3/V3` 5/5 (`+24.6%`), `K3/V2` 5/5 (`+33.9%` at `67.7%` bytes — best rung), `K2/V2` 0/5. K2 is the cliff; V2 is effectively free.
2. **Coverage Coupling & `p_min` Non-Inversion:**  
   At low coverage, speculative verification expands the expert union and preferentially samples uncached tail experts (`T3` amplification). Once cold-start and pool-drift confounds were removed, `p_min = 0.75` was monotonically optimal across all tested coverages.
3. **Two-Constant Reserve Bug (`+83.2%` Default Decode Recovery, `b6e93bd78`):**  
   Updating `HOST_RAM_MAX_LAZY_EXTRA_RESERVE_MB` (`8 → 4 GiB`) in `src/dispatch/hardware_profiler.hpp` left a duplicate stale `WARM_POOL_MAX_LAZY_EXTRA_RESERVE_BYTES = 8 GiB` in `src/llama-moe-cache-share.h:585`, silently clamping `Qwen4-35B-A3B`'s warm pool from `11.0 → 6.44 GiB`. Unifying both to a single source of truth recovered **`22.0 → 40.3 t/s`** (`T3: 7,679 → 572`, `pswpout: 17,246 → 0`).
4. **Native `TURBO4_0` Vec Kernel Slower Than `f16` Fallback (`985985331`):**  
   Wiring the already-compiled `TURBO4_0` vec dispatch entries (`0a5fe71c6`) eliminated the log warning, but a verified interleaved A/B (`warn=3/3` vs `0/3`, pool pinned `9.50 GiB / 8,626` slots) measured a **`−5.4%` mean regression** (`30.10 → 28.47 t/s`; `−2.4%` at matched `T3`). `0a5fe71c6` was reverted.
5. **C4 Anchor Blind Spot (`mma_f16` vs `vec`):**  
   Canonical C4 (`481b2a7aea43731e77979bca6631cfac9d32bd42d023d63c91552b245931a6aa`) uses DFlash2 verify batches (`nb > 1`), routing `113` calls to `mma_f16` and `0` to `vec`. It structurally cannot detect `vec`-path regressions; `FLASH_ATTN_EXT` op cases and Axis 10 PPL parity are what guard `vec`.

---

## 4. External Baseline — Strata `0.1.94` vs Sandwich

### 4.1 Clean Interleaved Head-to-Head (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`)

Same GGUF (shard1 + shard2 Engram), `prompts/prompt_1k.txt`, `-c 4096`, `temp=0`, `seed=42`, `-n 128` after `-n 32` warm-up, **3 interleaved pairs (`S, W, S, W, S, W`)**, zero swap on both engines, `<= 68°C` start gate:

| Engine | Speculation State | `TTFT` (s) | `pp` (t/s) | `tg` (t/s) | VRAM (MiB) | RSS (MiB) | `majflt` / `pswpout` | Temp (`°C`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strata `0.1.94`** (default, uncached) | MTP ON (`spec=3`, `W8A8 INT8` pp, `ADAPT_FETCH=2`) | **`0.582`** | **`1,333.8`** | **`109.0`** | `7,145` | **`~15,643`** | **`0 / 0`** | `54 → 92` |
| **Sandwich `0a5fe71c6`** (pinned `9,728 MiB`) | nospec (`84.2%` coverage, `T3≈2,862`) | `10.807` | `70.9` | `30.0` | **`7,114`** | `16,307` | `1,619 / 0` | `59 → 61` |
| **Ratio (`S / W`)** | — | **`18.6×` lower** | **`18.8×` faster** | **`3.64×` faster** | Tie | `−664 MiB` | Strata `0` | — |

*Coverage-tier note:* Sandwich's unpinned high-RAM reference (`123.2 pp / 44.20 tg`) requires **`96.4%` coverage (`T3=0`)**. Pinned `9,728 MiB` (`8,626/10,240 = 84.2%`, `T3≈2,862`) trades `~1,245` slots for worst-case `MemAvailable` stability.

### 4.2 Architectural Universality Matrix (`strata scan` on Local GGUFs)

| Class | Model | Strata | Sandwich |
| :--- | :--- | :---: | :---: |
| Fine-grained MoE | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` | **SUPPORTED** | **SUPPORTED** |
| Hybrid-recurrent MoE | `Qwen3.6-35B-A3B-UD-IQ3_XXS` | **SUPPORTED** | **SUPPORTED** |
| Dense GQA | `Qwen3.8-27B-UD-IQ3_XXS` | **UNSUPPORTED** | **SUPPORTED** |
| ISWA / SWA | `gemma-4-31B-it-QAT-Q4_0` | **UNSUPPORTED** | **SUPPORTED** |
| MLA MoE | `DeepSeek-Coder-V2-Lite-Instruct-IQ3_XXS` | **UNSUPPORTED** | **SUPPORTED** |

*Extra local models:* `Inkling-2-Mini` (`SUPPORTED` by Strata; vision `inkling2v` missing in Sandwich `mtmd`), `Muse-Glimmer-30B` & `flint` (`UNSUPPORTED` by Strata; `SUPPORTED` by Sandwich).

**Bottom line:** Strata is substantially faster on the two models it natively engineers for (even while throttling at `86–99°C`). Sandwich's strength is **universality, not peak throughput**.

---

## 5. Multimodal Verification

- `test-multimodal-surface`: `6/7` local `mmproj` graphs build cleanly (`no_alloc=true`, fork-isolated).
- End-to-end `llama-mtmd-cli` on `Qwen3.8-27B-UD-IQ3_XXS` + `mmproj-F16.gguf` + `tools/mtmd/test-1.jpeg` (`--no-mmproj-offload`):
  - `f16` KV: `rc=0`, peak VRAM `6,464 MiB`, `2,810 ms` encode — accurate description of the July 21, 1969 *New York Times* Apollo 11 front page.
  - `turbo4` KV: `rc=0`, peak VRAM `6,424 MiB`, `2,889 ms` encode — equally accurate, coherent output.

---

## 6. Deferred / Post-Project Backlog

- **Upstream sync** (`3837bf0bc..a7309679f`): `1,481` upstream / `588` local commits ahead, `64` conflicts (`52` content-conflict files, `0` in `src/dispatch/`). See [UPSTREAM_MERGE_ASSESSMENT.md](UPSTREAM_MERGE_ASSESSMENT.md).
- **`inkling2v` vision projector** (`mmproj-Inkling-2-Mini-BF16.gguf`): genuine new architecture (LayerScale, `v.class_embd`, split Q/K/V, biasless 2-layer merger, 23 blocks at `640px`/patch `20`), not an alias.
- **`llama_kv_cache_dsv4` partials** (`seq_add`, `seq_div`, `next`, `get_turbo_innerq_scale_inv`).
- **GitHub issues `#2 / #4 / #6 / #7`** (open-ended numerical debugging).
- **Non-FA `turbo2`/`turbo3` op cases** (`GET_ROWS`, `CPY`, `SET_ROWS`).
