#include "ram_estimator.hpp"

#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdlib>

#if defined(__has_include)
    #if __has_include(<cuda_runtime.h>)
        #define HAS_CUDA_RUNTIME 1
        #include <cuda_runtime.h>
    #endif
#endif

namespace sandwich {
namespace dispatch {

RealtimeRAMStats RAMEstimator::sample_realtime_ram() {
    RealtimeRAMStats stats;

    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo.is_open()) {
        // Fallback if /proc/meminfo cannot be opened
        stats.total_mb = 16384;
        stats.available_mb = 8192;
        stats.free_mb = 4096;
        stats.used_percentage = 50.0;
        return stats;
    }

    std::string line;
    uint64_t mem_total_kb = 0;
    uint64_t mem_free_kb = 0;
    uint64_t mem_available_kb = 0;
    uint64_t buffers_kb = 0;
    uint64_t cached_kb = 0;
    uint64_t swap_total_kb = 0;
    uint64_t swap_free_kb = 0;

    while (std::getline(meminfo, line)) {
        std::istringstream iss(line);
        std::string key;
        uint64_t value = 0;
        std::string unit;

        if (iss >> key >> value) {
            if (key == "MemTotal:")       mem_total_kb = value;
            else if (key == "MemFree:")      mem_free_kb = value;
            else if (key == "MemAvailable:") mem_available_kb = value;
            else if (key == "Buffers:")      buffers_kb = value;
            else if (key == "Cached:")       cached_kb = value;
            else if (key == "SwapTotal:")    swap_total_kb = value;
            else if (key == "SwapFree:")     swap_free_kb = value;
        }
    }

    stats.total_mb      = mem_total_kb / 1024;
    stats.free_mb       = mem_free_kb / 1024;
    stats.available_mb  = (mem_available_kb > 0) ? (mem_available_kb / 1024) : ((mem_free_kb + cached_kb) / 1024);
    stats.cached_mb     = cached_kb / 1024;
    stats.buffers_mb    = buffers_kb / 1024;
    stats.swap_total_mb = swap_total_kb / 1024;
    stats.swap_free_mb  = swap_free_kb / 1024;

    if (stats.total_mb > 0) {
        uint64_t used_mb = (stats.total_mb > stats.available_mb) ? (stats.total_mb - stats.available_mb) : 0;
        stats.used_percentage = (static_cast<double>(used_mb) / stats.total_mb) * 100.0;
    }

    return stats;
}

RealtimeVRAMStats RAMEstimator::sample_realtime_vram() {
    RealtimeVRAMStats stats;

#if defined(HAS_CUDA_RUNTIME)
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err == cudaSuccess && total_bytes > 0) {
        stats.cuda_available = true;
        stats.total_mb = total_bytes / (1024 * 1024);
        stats.free_mb = free_bytes / (1024 * 1024);
        stats.used_mb = (stats.total_mb > stats.free_mb) ? (stats.total_mb - stats.free_mb) : 0;
        stats.used_percentage = (static_cast<double>(stats.used_mb) / stats.total_mb) * 100.0;

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            stats.device_name = prop.name;
        } else {
            stats.device_name = "NVIDIA CUDA Device";
        }
        return stats;
    }
#endif

    // Fallback: nvidia-smi pipe query
    FILE * pipe = popen("nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used --format=csv,noheader,nounits 2>/dev/null", "r");
    if (pipe) {
        char buf[256];
        if (fgets(buf, sizeof(buf), pipe)) {
            std::string line(buf);
            std::vector<std::string> tokens;
            std::stringstream ss(line);
            std::string item;
            while (std::getline(ss, item, ',')) {
                while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(0, 1);
                while (!item.empty() && (item.back() == ' ' || item.back() == '\t' || item.back() == '\n' || item.back() == '\r')) item.pop_back();
                tokens.push_back(item);
            }

            if (tokens.size() >= 3) {
                stats.cuda_available = true;
                stats.device_name = tokens[0];
                stats.total_mb = std::strtoull(tokens[1].c_str(), nullptr, 10);
                stats.free_mb  = std::strtoull(tokens[2].c_str(), nullptr, 10);
                stats.used_mb  = (tokens.size() >= 4) ? std::strtoull(tokens[3].c_str(), nullptr, 10) : (stats.total_mb - stats.free_mb);
                if (stats.total_mb > 0) {
                    stats.used_percentage = (static_cast<double>(stats.used_mb) / stats.total_mb) * 100.0;
                }
            }
        }
        pclose(pipe);
    }

    if (!stats.cuda_available) {
        stats.device_name = "CPU Direct Compute (No CUDA)";
        stats.total_mb = 0;
        stats.free_mb = 0;
        stats.used_mb = 0;
        stats.used_percentage = 0.0;
    }

    return stats;
}

ModelMemoryFootprint RAMEstimator::calculate_footprint(
    const ModelCapabilityDescriptor & desc,
    int context_length,
    const std::string & kv_quant
) {
    ModelMemoryFootprint fp;
    fp.total_weights_mb = desc.total_model_bytes / (1024ULL * 1024ULL);
    const uint32_t trunk_layers = desc.trunk_layers > 0 ? desc.trunk_layers : desc.total_layers;
    fp.total_layers = static_cast<int>(trunk_layers);

    if (trunk_layers == 0 || desc.unknown_architecture) {
        fp.kv_cache_mb = 0;
        fp.scratchpad_vram_mb = 0;
        fp.estimated_total_mb = fp.total_weights_mb;
        return fp;
    }

    if (desc.has_tensor_inventory && desc.total_model_bytes > 0) {
        const uint64_t expert_bytes = desc.total_expert_bytes();
        const uint64_t dense_bytes  = desc.total_model_bytes > expert_bytes
            ? (desc.total_model_bytes - expert_bytes)
            : 0ULL;
        fp.dense_weights_mb = dense_bytes / (1024ULL * 1024ULL);
        fp.moe_weights_mb   = expert_bytes / (1024ULL * 1024ULL);
        fp.mb_per_dense_layer = static_cast<double>(fp.dense_weights_mb) / trunk_layers;
        if (desc.is_moe && desc.max_routed_experts > 0) {
            fp.mb_per_expert = static_cast<double>(fp.moe_weights_mb) / (static_cast<double>(trunk_layers) * desc.max_routed_experts);
            fp.mb_per_moe_layer = fp.mb_per_dense_layer + (fp.mb_per_expert * desc.max_active_experts);
        } else {
            fp.mb_per_expert = 0.0;
            fp.mb_per_moe_layer = fp.mb_per_dense_layer;
        }
    } else if (desc.is_moe && desc.max_routed_experts > 0 && desc.max_active_experts > 0) {
        fp.dense_weights_mb = static_cast<uint64_t>(fp.total_weights_mb * 0.20);
        fp.moe_weights_mb   = fp.total_weights_mb - fp.dense_weights_mb;
        fp.mb_per_expert = static_cast<double>(fp.moe_weights_mb) / (static_cast<double>(trunk_layers) * desc.max_routed_experts);
        fp.mb_per_dense_layer = static_cast<double>(fp.dense_weights_mb) / trunk_layers;
        fp.mb_per_moe_layer = fp.mb_per_dense_layer + (fp.mb_per_expert * desc.max_active_experts);
    } else {
        fp.dense_weights_mb = fp.total_weights_mb;
        fp.moe_weights_mb   = 0;
        fp.mb_per_dense_layer = static_cast<double>(fp.total_weights_mb) / trunk_layers;
        fp.mb_per_expert = 0.0;
        fp.mb_per_moe_layer = fp.mb_per_dense_layer;
    }

    // Exact KV + recurrent + indexer budget derived per layer from descriptor
    const uint32_t eff_ctx = (context_length > 0) ? static_cast<uint32_t>(context_length) : desc.n_ctx_train;
    const uint64_t kv_bytes = desc.kv_budget_bytes(eff_ctx, kv_quant, kv_quant);
    if (kv_bytes > 0) {
        fp.kv_cache_mb = std::max<uint64_t>(1, (kv_bytes + (1024ULL * 1024ULL - 1ULL)) / (1024ULL * 1024ULL));
    } else {
        fp.kv_cache_mb = 0;
    }

    // Scratchpad activation workspace scales with model embedding width
    if (desc.embedding_length > 0) {
        fp.scratchpad_vram_mb = static_cast<uint64_t>((512.0 * desc.embedding_length * 4.0 * 8.0) / (1024.0 * 1024.0));
        if (fp.scratchpad_vram_mb < 120) fp.scratchpad_vram_mb = 120;
        if (fp.scratchpad_vram_mb > 450) fp.scratchpad_vram_mb = 450;
    } else {
        fp.scratchpad_vram_mb = 120;
    }

    fp.estimated_total_mb = fp.total_weights_mb + fp.kv_cache_mb + fp.scratchpad_vram_mb;
    return fp;
}

DynamicDispatchRecommendation RAMEstimator::compute_realtime_dispatch(
    const ModelMemoryFootprint & footprint,
    const RealtimeRAMStats & ram,
    const RealtimeVRAMStats & vram,
    const ModelCapabilityDescriptor & desc,
    int context_length,
    uint64_t max_guard_mb
) {
    const bool is_moe = desc.is_moe;
    DynamicDispatchRecommendation rec;

    // 1. Determine safe GPU VRAM ceiling via the single unified helper
    uint64_t vram_safe_ceiling = max_guard_mb;
    if (vram.cuda_available && vram.total_mb > 0) {
        vram_safe_ceiling = std::min<uint64_t>(max_guard_mb, effective_vram_ceiling_mb(vram.total_mb, vram.free_mb));
    }

    // 2. Reserve VRAM for KV cache and scratchpad activations
    uint64_t vram_reserved_for_attn = footprint.kv_cache_mb + footprint.scratchpad_vram_mb;
    uint64_t vram_for_weights = 0;
    if (vram_safe_ceiling > vram_reserved_for_attn + 200) {
        vram_for_weights = vram_safe_ceiling - vram_reserved_for_attn;
    } else {
        vram_for_weights = vram_safe_ceiling / 2;
    }

    rec.target_vram_budget_mb = vram_safe_ceiling;

    // 3. Compute GPU Layer Offload
    double mb_per_full_layer = (footprint.total_layers > 0)
        ? (static_cast<double>(footprint.total_weights_mb) / footprint.total_layers)
        : footprint.mb_per_dense_layer;

    if (vram.cuda_available && mb_per_full_layer > 0.0) {
        if (footprint.total_weights_mb <= vram_for_weights) {
            // Full offload
            rec.recommended_gpu_layers = 999;
            rec.warm_ddr5_pool_mb = 0;
            rec.status_reason = "Model fits 100% in GPU VRAM with full KV cache allocation.";
        } else {
            // Partial offload: Sandwich 3-Tier Split
            int layers_offload = static_cast<int>(vram_for_weights / mb_per_full_layer);
            rec.recommended_gpu_layers = std::min(footprint.total_layers, std::max(0, layers_offload));

            uint64_t unoffloaded_weights_mb = (footprint.total_weights_mb > vram_for_weights)
                                                ? (footprint.total_weights_mb - vram_for_weights)
                                                : 0;

            // Dynamic host budget: min(HOST_RAM_CEILING_MB, MemAvailable - HOST_RAM_RESERVE_MB)
            uint64_t max_safe_host_ram = effective_host_budget_mb(HOST_RAM_CEILING_MB, ram.available_mb);
            rec.warm_ddr5_pool_mb = std::min(unoffloaded_weights_mb, max_safe_host_ram);

            rec.status_reason = "3-Tier Hybrid: Offloaded " + std::to_string(rec.recommended_gpu_layers) +
                                " layers to VRAM, " + std::to_string(rec.warm_ddr5_pool_mb) + " MB to WARM DDR5 pool.";
        }
    } else {
        // Pure CPU execution
        rec.recommended_gpu_layers = 0;
        rec.warm_ddr5_pool_mb = std::min(footprint.total_weights_mb, static_cast<uint64_t>(ram.available_mb * 0.70));
        rec.status_reason = "Pure CPU execution using host DDR5 memory.";
    }

    // 4. Chunked Prefill & Dynamic Scheduling Configuration
    if (is_moe) {
        // In MoE models (e.g. Qwen Flash Next 125B), large ubatches cause all experts to activate,
        // saturating memory channels and stalling PCIe. Micro-chunking (64 to 128) concentrates
        // activations on a small subset of experts, yielding >4x expert cache locality!
        rec.enable_chunked_prefill = true;
        rec.prefill_chunk_size = (context_length > 16384) ? 64 : 128;
        rec.enable_asym_prefetch = true;
    } else {
        // Dense models: chunked prefill activated for contexts >= 16k to cap transient activation spikes
        if (context_length >= 16384) {
            rec.enable_chunked_prefill = true;
            rec.prefill_chunk_size = 256;
        } else {
            rec.enable_chunked_prefill = false;
            rec.prefill_chunk_size = 512;
        }
        rec.enable_asym_prefetch = (rec.warm_ddr5_pool_mb > 0);
    }

    // 5. Host RAM Caching Layer
    if (rec.warm_ddr5_pool_mb > 0) {
        rec.enable_ram_cache = true;
        // Allocate 15% of the warm pool or at least 1024 MB for evicted KV blocks and hot expert cache
        rec.ram_cache_budget_mb = std::max<uint64_t>(1024, static_cast<uint64_t>(rec.warm_ddr5_pool_mb * 0.15));
    } else {
        rec.enable_ram_cache = false;
        rec.ram_cache_budget_mb = 0;
    }

    return rec;
}

} // namespace dispatch
} // namespace sandwich
