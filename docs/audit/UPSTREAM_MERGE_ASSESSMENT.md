# Upstream Merge Assessment (Read-Only)

**Assessed Date:** 2026-12-27  
**Local HEAD:** `473cb4a04` (subsequently `78acbf382`)  
**Upstream Ref:** `upstream/master` (`a7309679f`, 2026-12-27)  
**Merge Base:** `3837bf0bc` (2026-11-10)

> Read-only assessment via `git fetch upstream --no-tags` and in-memory `git merge-tree --write-tree HEAD upstream/master`. No merge, rebase, or working-tree edits were performed.

## Divergence Summary

- **Upstream commits ahead of merge-base:** `1,481`
- **Local commits ahead of merge-base:** `588`
- **Total `CONFLICT` lines reported by `merge-tree`:** `64`
- **Distinct content-conflict files:** `52`
- **Conflicts inside `src/dispatch/`:** **`0`**

## Conflicts by Area

| Count | Area |
| :---: | :--- |
| `21` | `ggml/src/*` |
| `12` | tree/other |
| `3` | `src/models/*` |
| `1` each | `include/llama.h`, `ggml/include`, `src/llama-{batch,context,graph,kv-cache,memory-hybrid-idx,model,moe-cache}.{h,cpp}`, `tests/CMakeLists.txt`, `tests/test-{llama-archs,quantize-fns}.cpp`, `tests/.gitignore`, `tools/CMakeLists.txt`, `tools/llama-bench`, `tools/server`, `README.md` |

## Top 15 Highest-Risk Conflicts (Sum of Lines Changed on Both Sides)

| Total | Upstream | Local | File |
| :---: | :---: | :---: | :--- |
| `5,653` | `627` | `5,026` | `tests/test-llama-archs.cpp` |
| `4,005` | `3,853` | `152` | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| `3,982` | `2,588` | `1,394` | `src/llama-moe-cache.cpp` |
| `1,882` | `834` | `1,048` | `ggml/src/ggml-cuda/fattn.cu` |
| `1,753` | `1,480` | `273` | `src/llama-model.cpp` |
| `1,737` | `1,377` | `360` | `ggml/src/ggml-cpu/ops.cpp` |
| `1,663` | `836` | `827` | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` |
| `1,646` | `1,038` | `608` | `src/llama-context.cpp` |
| `1,536` | `1,532` | `4` | `ggml/src/ggml-cuda/common.cuh` |
| `1,473` | `1,249` | `224` | `src/llama-graph.cpp` |
| `1,367` | `269` | `1,098` | `common/arg.cpp` |
| `1,354` | `1,074` | `280` | `ggml/src/ggml-cuda/fattn-common.cuh` |
| `1,334` | `1,231` | `103` | `ggml/src/ggml-cuda/fattn-tile.cuh` |
| `1,315` | `576` | `739` | `common/common.cpp` |
| `1,004` | `986` | `18` | `ggml/src/ggml-cuda/mmvq.cu` |

## Recommendation

**Defer the full upstream merge to a dedicated post-exam project.**  
While `src/dispatch/` is cleanly isolated (`0` conflicts), the `3,982`-line overlap in `src/llama-moe-cache.cpp`, `ggml-cuda/fattn*` churn, and `5,653`-line `tests/test-llama-archs.cpp` conflict require multi-session resolution, full instrument re-baselining, and C4 re-certification.
