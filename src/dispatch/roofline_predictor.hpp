#pragma once

#include "hardware_profiler.hpp"
#include "model_descriptor.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace sandwich {
namespace dispatch {

struct ScatterBenchMetric {
    double gbps   = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;

    bool operator==(const ScatterBenchMetric & o) const noexcept {
        return gbps == o.gbps && p50_us == o.p50_us && p95_us == o.p95_us;
    }
};

struct HostRooflineKey {
    std::string gpu_name;
    int         cuda_driver_version  = 0;
    int         cuda_runtime_version = 0;
    std::string cpu_model;
    uint64_t    ram_total_mb         = 0;
    std::string storage_path;

    bool operator==(const HostRooflineKey & o) const noexcept {
        return gpu_name == o.gpu_name &&
               cuda_driver_version == o.cuda_driver_version &&
               cuda_runtime_version == o.cuda_runtime_version &&
               cpu_model == o.cpu_model &&
               ram_total_mb == o.ram_total_mb &&
               storage_path == o.storage_path;
    }
    bool operator!=(const HostRooflineKey & o) const noexcept {
        return !(*this == o);
    }
};

// Host-cached empirical hardware roofline measured by HostRooflineBench (`--rebench`).
struct HostRooflineProfile {
    int                schema_version           = 1;
    std::string        timestamp;
    HostRooflineKey    key;

    double             vram_bw_gbps             = 0.0; // 1a: Sustained VRAM D2D bandwidth (GB/s)
    double             host_ddr5_bw_gbps        = 0.0; // 1b: Multi-core P-core DDR5 streaming read BW (GB/s)
    ScatterBenchMetric thp_scatter;                    // 1c(i):  2 MiB THP anonymous random 1 MiB @ top-k concurrency
    ScatterBenchMetric mmap_hot_scatter;               // 1c(ii): 4 KiB page-cache-hot mmap random 1 MiB @ top-k
    ScatterBenchMetric nvme_cold_scatter;              // 1c(iii): Cold NVMe random 1 MiB @ top-k (io_uring / pread)
    double             h2d_dma_gbps             = 0.0; // 1d: Pinned H2D DMA asymptotic bandwidth (GB/s)
    double             h2d_launch_overhead_us   = 0.0; // 1d: Per-transfer/batch H2D DMA launch latency (us)
    double             cuda_context_overhead_mb = 0.0; // 1e: Base CUDA context VRAM overhead (MiB)

    std::string        nvme_backend             = "pread";
    double             benchmark_duration_ms    = 0.0;

    bool valid() const noexcept;
    std::string to_json() const;
    static std::optional<HostRooflineProfile> from_json(const std::string & json_str);

    static std::string default_cache_path();
    static std::optional<HostRooflineProfile> load_if_matches(
        const HostRooflineKey & expected_key,
        const std::string & cache_path = default_cache_path());
    static std::optional<HostRooflineProfile> load_cached(
        const std::string & cache_path = default_cache_path());
    bool save(const std::string & cache_path = default_cache_path()) const;
};

struct RooflinePrediction {
    bool        valid                  = false;
    double      predicted_tps          = 0.0;
    double      step_time_ms           = 0.0;
    std::string limiting_regime        = "unknown";

    // Exact active bytes moved per generated decode token
    double      gpu_weight_bytes       = 0.0;
    double      gpu_active_exp_bytes   = 0.0;
    double      gpu_kv_bytes           = 0.0;
    double      cpu_weight_bytes       = 0.0;
    double      cpu_kv_bytes           = 0.0;
    double      ram_scatter_bytes      = 0.0;
    double      nvme_scatter_bytes     = 0.0;
    double      pcie_dma_bytes         = 0.0;
    double      total_bytes_per_tok    = 0.0;
    double      total_weight_elems     = 0.0;
    double      active_flops_per_tok   = 0.0;

    // Effective rates & per-tier time decomposition (ms/token)
    double      tier1_cache_bytes      = 0.0;
    double      tier1_hit_rate         = 0.0;
    double      n_dma_transfers        = 0.0;
    double      gpu_bw_ms              = 0.0;
    double      cpu_bw_ms              = 0.0;
    double      ram_scatter_ms         = 0.0;
    double      nvme_scatter_ms        = 0.0;
    double      pcie_dma_ms            = 0.0;
    double      launch_overhead_ms     = 0.0;
};

// Pure read-only Phase 3 roofline predictor combining per-role byte inventory with
// measured HostRooflineProfile rates under a resolved TieringPlan. Does NOT mutate plan
// or drive solver decisions.
RooflinePrediction predict_decode_tps(
    const ModelCapabilityDescriptor & desc,
    const HostRooflineProfile & hw,
    const TieringPlan & plan,
    uint32_t active_kv_tokens = 256);

} // namespace dispatch
} // namespace sandwich
