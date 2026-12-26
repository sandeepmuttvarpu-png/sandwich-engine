#pragma once

#include "hardware_profiler.hpp"
#include "common.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace sandwich {
namespace dispatch {

struct DispatchRequest {
    common_params_model model;
    int32_t     n_ctx                    = 0;
    int32_t     n_threads                = -1;
    bool        n_threads_user_set       = false;
    std::string vram_guard;
    bool        sandwich_predict         = false;
    bool        explicit_non_model_spec  = false;
    std::string explicit_drafter_path;
    int32_t     drafter_gpu_layers       = -1;
    bool        moe_3tier                = false;
    bool        moe_2q                   = true;
    bool        moe_2q_user_set          = false;
    int32_t     moe_cache_slots          = 0;
    size_t      moe_cache_size           = 0;
    int32_t     moe_warm_ram_mb          = 12288;
    bool        moe_warm_ram_mb_user_set = false;
    std::string dsv41_engram_path;
    int32_t     cache_ram_mib            = 0;
    bool        chunked_prefill          = false;
    int32_t     n_ubatch                 = 0;
    int32_t     prefill_chunk_size       = 0;
    int32_t     n_parallel               = -1;
    bool        split_kv                 = false;
    bool        flash_attn_user_set      = false;
    bool        user_flash_attn          = true;
    bool        flash_attn_native_quants = false;
    bool        flash_attn_native_quants_user_set = false;
    bool        kv_type_k_user_set       = false;
    bool        kv_type_v_user_set       = false;
    std::string user_kv_type_k;
    std::string user_kv_type_v;
    int32_t     logits_topk              = 0;
    bool        asym_kv_squeeze          = false;
    bool        kv_is_turbo4_k           = false;
    bool        kv_is_turbo2_v           = false;
    bool        turbo_mma                = false;
    bool        turboquant_varn          = false;
    bool        turboquant_varn_user_set = false;
    bool        sched_async_cpu          = true;
    bool        sched_async_cpu_user_set = false;
    bool        asym_prefetch            = false;
    bool        asym_prefetch_user_set   = false;
    bool        kva_prefill              = false;
    bool        kva_prefill_user_set     = false;
    bool        native_mtp               = false;
    bool        load_mtp                 = false;
    bool        jit_down_quant           = false;
    // Optional overrides for deterministic unit-test fixtures (-1 = probe live hardware / measured defaults)
    int64_t     override_total_vram_mb       = -1;
    int64_t     override_free_vram_mb        = -1;
    int64_t     override_avail_ram_mb        = -1;
    int64_t     override_compute_load_mb     = -1;
    int64_t     override_compute_lazy_vmm_mb = -1;
    int64_t     override_driver_overhead_mb  = -1; // Incremental driver overhead above base CUDA ctx (-1 = derive full - base_ctx)
    int64_t     override_base_cuda_context_mb = -1; // Base CUDA context MiB (-1 = load HostRooflineProfile / fallback 89 MiB)
};

struct AnalyticComputeVramModel {
    double base_mb  = 450.09;    // Fixed graph/scheduler/workspace MiB as ub -> 0
    double slope_mb = 0.2453125; // Marginal MiB per physical micro-batch token

    double compute_mb(int32_t n_ubatch) const noexcept {
        return base_mb + slope_mb * static_cast<double>(std::max<int32_t>(1, n_ubatch));
    }

    int64_t compute_mb_ceil(int32_t n_ubatch) const noexcept {
        return static_cast<int64_t>(std::ceil(compute_mb(n_ubatch)));
    }
};

// Explicit Conv(b) safety margin when selecting n_ubatch analytically:
// 1 MoE Tier-1 64-MiB slab quantum, absorbing ~25 MiB cross-arch linear-fit residual
// (e.g. flint) plus ~10-20 MiB CUDA VMM/driver alignment rounding under safe_vram_cap_mb.
constexpr int64_t ANALYTIC_UBATCH_SAFETY_MARGIN_MB = 64;

// Analytical GPU reserve for native built-in MTP (--native-mtp / --spec-type draft-mtp):
// ctx_dft shares the target model (no duplicate llama_moe_cache), but still keeps
// ~64 MiB h_nextn staging + ~229 MiB ctx_dft CUDA compute + ~10 MiB NextN KV/indexer +
// NextN graph/alignment headroom resident alongside target buffers (5 x 64-MiB quanta).
constexpr int64_t NATIVE_MTP_RESERVED_VRAM_MB = 320;

// Analytical GPU reserve for external DFlash2 drafters (-md *DFlash* --spec-type draft-dflash):
// Even with -ngld 0, ctx_dft allocates ~493-513 MiB CUDA0 compute scratch
// (measured: qwen36_dflash2 512.68 MiB, qwen4_dflash2 493.01 MiB; 8 x 64-MiB quanta).
// Paired with ANALYTIC_UBATCH_SAFETY_MARGIN_MB (64 MiB), gives 576 MiB headroom in MoE auto-sizing.
constexpr int64_t DFLASH2_RESERVED_VRAM_MB = 512;

// Derive linear CUDA compute buffer model compute_mb(ub) = base + slope * ub from descriptor
// dimensions, calibrated on Flash Next (H=2560, active_ffn=6400 -> base=450.09, slope=0.2453125).
AnalyticComputeVramModel estimate_analytic_compute_vram(const ModelCapabilityDescriptor & desc) noexcept;

// Detect physical P-core logical CPU IDs on Linux via cpuinfo_max_freq + thread_siblings_list
void detect_pcore_ids(std::vector<int> & out_pcores);

// Single authoritative auto-dispatch planner used by both `llama-cli --sandwich-auto`
// and `sandwich` CLI (`Router`). Always computes `plan.total_model_bytes` across all shards.
TieringPlan plan_auto_dispatch(const DispatchRequest & req);

} // namespace dispatch
} // namespace sandwich
