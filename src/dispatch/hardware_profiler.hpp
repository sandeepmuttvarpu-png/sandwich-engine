#pragma once

#include "ggml.h"
#include "../llama-moe-cache-share.h"

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sandwich {
namespace dispatch {

struct ModelCapabilityDescriptor;

// Invariant Constants
constexpr uint64_t DGPU_VRAM_CEILING_MB  = 7800; // Single dGPU VRAM ceiling (351 MiB reserve below 8,151 MiB physical; compositor runs on iGPU)
constexpr uint64_t VRAM_RESERVE_MB       = 351;  // Runtime reserve subtracted from cudaMemGetInfo free VRAM
// PROVISIONAL COLD-START FALLBACKS (measured on Qwen3.8-27B only; Gemma-4-31B
// counter-values are +10.00 MiB lazy VMM commit and 140.57 MiB driver overhead).
// Phase 2 replaces these with per-model cached runtime memory measurements when
// available; these constants apply ONLY on cache miss.
// Convention (b) (Post-Context Uniform Ceiling):
//   `ggml_backend_dev_memory` initializes the primary CUDA context before reporting
//   `free_vram_mb` (7,674 MiB on 7,767 MiB RTX 5050), so `effective_vram_ceiling_mb`
//   (`free_vram_mb - VRAM_RESERVE_MB` = 7,323 MiB) ALREADY excludes the base CUDA context.
//   Full `driver_overhead_mb` (`post_load_cudaMemGetInfo_used - allocator_post_load`)
//   INCLUDES that same base context (~89 MiB measured by `HostRooflineProfile`), so
//   the planner subtracts ONLY the incremental overhead `max(0, full - base_context)`.
constexpr int64_t  BASE_CUDA_CONTEXT_OVERHEAD_MB = 89;  // Fallback when HostRooflineProfile is uncached (Host measured: 89.125 MiB)
constexpr int64_t  PROJECTED_COMPUTE_LOAD_MB     = 221;
constexpr int64_t  PROJECTED_COMPUTE_LAZY_VMM_MB = 220; // PROVISIONAL COLD-START FALLBACK (Qwen3.8-27B: +220 MiB; Gemma-4-31B: +10.00 MiB)
constexpr int64_t  PROJECTED_DRIVER_OVERHEAD_MB  = 112; // PROVISIONAL COLD-START FALLBACK (full overhead incl. base CUDA ctx: Qwen3.8 112 MiB; Gemma-4 140.57 MiB)

inline int64_t incremental_driver_overhead_mb(int64_t full_driver_overhead_mb, int64_t base_cuda_context_mb) {
    return std::max<int64_t>(0, full_driver_overhead_mb - std::max<int64_t>(0, base_cuda_context_mb));
}
constexpr double   RAM_RULE_42_RATIO     = 0.70; // Hard invariant: Technique #42 (70% Max Host RAM = 16,552 MB)
constexpr uint64_t HOST_RAM_CEILING_MB                = 16552;
constexpr uint64_t HOST_RAM_RESERVE_MB                = 2048; // OS/desktop reserve subtracted from /proc/meminfo MemAvailable
constexpr uint64_t HOST_RAM_MAX_LAZY_EXTRA_RESERVE_MB =
    llama_moe_cache_detail::WARM_POOL_MAX_LAZY_EXTRA_RESERVE_BYTES / (1024ULL * 1024ULL); // Derived from single source of truth in llama-moe-cache-share.h (4 GiB)
constexpr uint64_t MIN_VIABLE_WARM_POOL_MB            = 2048; // Minimum viable Tier-2 warm pool floor (when feasible)

struct HostBudgetEvaluation {
    bool     feasible          = true;
    bool     thrashing_warning = false;
    uint64_t effective_cap_mb  = 0;
    uint64_t total_reserve_mb  = HOST_RAM_RESERVE_MB;
    uint64_t extra_reserve_mb  = 0;
    uint64_t min_resident_mb   = 0;
    uint64_t page_cache_mb     = 0;
};

inline std::optional<uint64_t> parse_sandwich_lazy_reserve_mb() {
    const char * s = std::getenv("SANDWICH_LAZY_RESERVE_MB");
    if (s == nullptr || s[0] == '\0') {
        return std::nullopt;
    }
    uint64_t val = 0;
    const size_t len = std::strlen(s);
    const auto res = std::from_chars(s, s + len, val);
    if (res.ec != std::errc() || res.ptr != s + len) {
        return std::nullopt;
    }
    return val;
}

// Mirror of runtime warm_pool_compute_budget(): scales reserve with sparse lazy lookup table size,
// caps extra reserve at 4 GiB (or SANDWICH_LAZY_RESERVE_MB override as a working-set target for
// reclaimable clean page cache), keeps base 2 GiB OS reserve fixed, and floors viable pool at 2 GiB;
// NO-GO keys strictly on RESIDENT requirement (OS reserve + viable pool + non-lazy/KV/recurrent host bytes
// vs MemAvailable), while a lazy table larger than post-pool page cache emits a thrashing WARN.
inline HostBudgetEvaluation evaluate_host_ram_budget(
        uint64_t configured_guard_mb,
        uint64_t mem_available_mb,
        uint64_t lazy_table_mb     = 0,
        uint64_t resident_extra_mb = 0,
        uint64_t min_viable_mb     = MIN_VIABLE_WARM_POOL_MB) {
    HostBudgetEvaluation out;
    const uint64_t floor_mb = std::min<uint64_t>(configured_guard_mb, min_viable_mb);
    out.extra_reserve_mb = std::min<uint64_t>(lazy_table_mb / 2ULL, HOST_RAM_MAX_LAZY_EXTRA_RESERVE_MB);
    if (lazy_table_mb > 0) {
        if (const auto ovr_mb = parse_sandwich_lazy_reserve_mb()) {
            out.extra_reserve_mb = *ovr_mb;
        }
    }
    out.total_reserve_mb = HOST_RAM_RESERVE_MB + out.extra_reserve_mb;

    const uint64_t min_needed_mb = HOST_RAM_RESERVE_MB + floor_mb + resident_extra_mb;
    out.min_resident_mb = min_needed_mb;

    if (mem_available_mb == 0) {
        out.effective_cap_mb  = configured_guard_mb;
        out.feasible          = true;
        out.thrashing_warning = (lazy_table_mb > 0);
        return out;
    }

    if (mem_available_mb < min_needed_mb) {
        out.feasible          = false;
        out.thrashing_warning = false;
        out.effective_cap_mb  = 0;
        return out;
    }

    const uint64_t reserve_plus_resident = out.total_reserve_mb + resident_extra_mb;
    const uint64_t avail_after_reserve   = (mem_available_mb > reserve_plus_resident)
        ? (mem_available_mb - reserve_plus_resident)
        : 0ULL;
    const uint64_t max_safe_pool = mem_available_mb - HOST_RAM_RESERVE_MB - resident_extra_mb;
    const uint64_t capped_pool   = std::min<uint64_t>(configured_guard_mb, max_safe_pool);
    const uint64_t runtime_cap   = std::max<uint64_t>(floor_mb, avail_after_reserve);
    out.effective_cap_mb = std::min<uint64_t>(capped_pool, runtime_cap);
    out.feasible         = (out.effective_cap_mb >= floor_mb);

    const uint64_t used_host = HOST_RAM_RESERVE_MB + out.effective_cap_mb + resident_extra_mb;
    out.page_cache_mb        = (mem_available_mb > used_host) ? (mem_available_mb - used_host) : 0ULL;
    out.thrashing_warning    = (lazy_table_mb > 0 && lazy_table_mb > out.page_cache_mb);
    return out;
}

inline uint64_t effective_host_budget_mb(uint64_t configured_guard_mb, uint64_t mem_available_mb) {
    return evaluate_host_ram_budget(configured_guard_mb, mem_available_mb, 0).effective_cap_mb;
}
constexpr int      FALLBACK_THREADS      = 6;    // Optimal physical P-cores on i7-13620H
constexpr uint64_t FALLBACK_VRAM_MB      = 7800;
constexpr uint64_t FALLBACK_RAM_MB       = 16552;

inline uint64_t effective_vram_ceiling_mb(uint64_t total_vram_mb, uint64_t free_vram_mb) {
    const uint64_t avail = (free_vram_mb > 0) ? free_vram_mb : total_vram_mb;
    if (avail == 0) {
        return 0;
    }
    const uint64_t runtime_cap = (avail > VRAM_RESERVE_MB) ? (avail - VRAM_RESERVE_MB) : (avail / 2);
    return std::min<uint64_t>(DGPU_VRAM_CEILING_MB, runtime_cap);
}

struct CPUProfile {
    std::string model_name           = "Generic x86_64";
    int         total_logical_cores  = 8;
    int         p_cores              = 4;  // Performance cores
    int         e_cores              = 0;  // Efficiency cores
    int         optimal_threads      = 4;  // Bound to physical P-cores
    double      max_freq_ghz         = 2.5;
};

struct RAMProfile {
    uint64_t total_mb               = FALLBACK_RAM_MB;
    uint64_t available_mb           = FALLBACK_RAM_MB / 2;
    uint64_t max_safe_allocation_mb = static_cast<uint64_t>(FALLBACK_RAM_MB * RAM_RULE_42_RATIO);
    double   est_bandwidth_gbps     = 64.0; // DDR5 typical dual-channel bandwidth
};

struct GPUProfile {
    std::string device_name            = "NVIDIA GPU (Autodetected)";
    uint64_t    total_vram_mb          = FALLBACK_VRAM_MB;
    uint64_t    free_vram_mb           = FALLBACK_VRAM_MB;
    uint64_t    wayland_guard_vram_mb  = std::min(FALLBACK_VRAM_MB, DGPU_VRAM_CEILING_MB);
    double      est_bandwidth_gbps     = 224.0; // GDDR6 mobile bus bandwidth
    bool        cuda_available         = false;
};

struct StorageProfile {
    std::string nvme_model             = "Standard NVMe / SSD";
    std::string pcie_link_speed        = "16.0 GT/s PCIe";
    int         pcie_link_width        = 4;
    double      est_read_bandwidth_mbps = 5000.0; // Gen4 x4 sequential
};

struct OSProfile {
    std::string pretty_name            = "Linux";
    std::string id                     = "linux";
    std::string kernel_release         = "";
    bool        is_wayland             = false;
};

struct HardwareProfile {
    std::string    timestamp;
    OSProfile      os;
    CPUProfile     cpu;
    RAMProfile     ram;
    GPUProfile     gpu;
    StorageProfile storage;

    std::string to_json() const;
    static HardwareProfile from_json(const std::string & json_str);
    static HardwareProfile get_conservative_fallback();
};

struct TieringPlan {
    uint64_t total_model_bytes    = 0; // Authoritative sum across ALL shards
    uint64_t model_total_mb       = 0;
    uint64_t tier1_hot_vram_mb    = 0; // GPU VRAM (capped by DGPU_VRAM_CEILING_MB)
    uint64_t tier2_warm_ddr5_mb   = 0; // Host RAM (capped by 70% RAM Rule)
    uint64_t tier3_cold_nvme_mb   = 0; // Direct NVMe mmap paging
    int      gpu_layers           = 0;
    int      total_layers         = 0;
    double   est_tokens_sec_best  = 0.0;
    double   est_tokens_sec_hybrid= 0.0;
    double   est_tokens_sec_worst = 0.0;
    std::string recommended_flags;

    // Unified auto-dispatch plan fields (shared by sandwich_auto_dispatch & Router)
    bool        valid                    = false;
    std::string model_arch               = "UNKNOWN";
    bool        is_moe                   = false;
    bool        is_fine_grained          = false;
    bool        is_mla                   = false;
    int64_t     expert_count             = 0;
    size_t      vocab_size               = 0;
    size_t      embedding_length         = 0;
    int64_t     head_count_kv            = 0;
    int64_t     head_dim                 = 0;
    int32_t     n_ctx_eval               = 0;
    int64_t     n_ctx_train              = 0;
    int64_t     gpu_total_vram_mb        = 8192;
    size_t      gpu_free_vram_b          = 0;
    int64_t     vram_ceiling_mb          = (int64_t) DGPU_VRAM_CEILING_MB;
    int64_t     vram_runtime_available_mb = 0;
    int64_t     safe_vram_cap_mb         = 0;
    // Projected peak driver VRAM components bounded against safe_vram_cap_mb:
    // weights + device_kv + compute_vmm (load + lazy VMM commit) + driver_overhead.
    int64_t     projected_weights_vram_mb    = 0;
    int64_t     projected_device_kv_vram_mb  = 0;
    int64_t     projected_compute_load_mb    = 0;
    int64_t     projected_compute_vmm_mb     = 0;
    int64_t     projected_driver_overhead_mb = 0;
    int64_t     projected_driver_vram_mb     = 0;
    bool        used_runtime_mem_cache       = false;
    std::string runtime_mem_cache_key;
    int32_t     threads                  = 0;
    std::vector<int> p_core_ids;
    bool        use_split_kv             = false;
    bool        no_kv_offload            = false;
    std::string kv_type_k                = "turbo4";
    std::string kv_type_v                = "turbo4";
    std::string kv_guard_reason; // Non-empty when auto-dispatch overrides KV type for arch correctness
    bool        flash_attn               = true;
    bool        flash_attn_native_quants = false;
    bool        turboquant_varn          = false;
    bool        turbo_mma                = false;
    bool        moe_3tier                = false;
    bool        moe_2q                   = true;
    int32_t     moe_cache_slots          = 0;
    size_t      moe_cache_size           = 0;
    int32_t     moe_warm_ram_mb          = 12288;
    uint64_t    projected_lazy_table_mb    = 0;
    uint64_t    host_avail_ram_mb          = 0;
    uint64_t    moe_routed_experts_mb      = 0;
    double      moe_expert_coverage_pct    = 0.0;
    bool        host_ram_feasible          = true;
    bool        host_ram_thrashing_warning = false;
    std::string host_ram_reason;
    std::string host_ram_warning;
    bool        moe_cpu_override         = false;
    int32_t     cache_ram_mib            = 0;
    bool        chunked_prefill          = false;
    int32_t     n_ubatch                 = 0;
    int32_t     prefill_chunk_size       = 0;
    bool        sched_async_cpu          = false;
    bool        asym_prefetch            = false;
    int32_t     moe_prefetch_threads     = 0;
    bool        parallel_decoding        = true;
    int32_t     n_parallel               = 4;
    bool        cont_batching            = true;
    bool        thp_align                = true;
    float       early_exit_thresh        = 0.0f;
    bool        logits_topk_default      = false;
    bool        spec_pipe                = false;
    std::string drafter_path;
    int32_t     drafter_gpu_layers       = -1;
    std::string spec_type                = "none"; // "none", "draft", "ngram-simple"
    int32_t     spec_n_max               = 5;
    float       spec_p_min               = 0.75f;
    bool        spec_tree                = false;
    std::string drafter_kv_type          = "turbo4";
    bool        kva_prefill              = false;
    bool        jit_down_quant           = false;
};

class HardwareProfiler {
public:
    static std::string get_config_dir();
    static bool profile_exists();
    static std::string get_profile_path();
    static std::string get_flag_path();
    static HardwareProfile get_conservative_fallback();

    // Runs full hardware profiling and writes to ~/.config/sandwich/hardware_profile.json
    static HardwareProfile run_profiling(bool force = false);

    // Loads cached profile, or runs profiling if missing or corrupted
    static HardwareProfile load_or_profile();

    // Calculates 3-tier memory allocation & throughput simulation strictly from ModelCapabilityDescriptor
    static TieringPlan calculate_tiering(
        const HardwareProfile & profile,
        const ModelCapabilityDescriptor & desc,
        int context_length = 0,
        const std::string & kv_quant = "turbo4"
    );

private:
    static OSProfile      detect_os();
    static CPUProfile     detect_cpu();
    static RAMProfile     detect_ram();
    static GPUProfile     detect_gpu();
    static StorageProfile detect_storage();
};

} // namespace dispatch
} // namespace sandwich
