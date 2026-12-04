#pragma once

#include "ggml.h"

#include <cstdint>
#include <optional>
#include <string>

namespace sandwich {
namespace dispatch {

// Authoritative Sandwich config directory (`$SANDWICH_CONFIG_DIR` or `$HOME/.config/sandwich`).
std::string get_sandwich_config_dir();

// Canonical KV cache type string shared between planner cache lookups and CLI persistence.
std::string canonical_kv_type_name(ggml_type t);

// Deterministic 64-bit FNV-1a model file fingerprint over shard 0 header (64 KiB) + file size + basename.
std::string compute_model_file_fingerprint(const std::string & model_path);

struct RuntimeMemoryKey {
    std::string model_fingerprint;
    int32_t     n_ctx      = 4096;
    int32_t     n_ubatch   = 512;
    std::string kv_type_k  = "turbo4";
    std::string kv_type_v  = "turbo4";

    std::string canonical_key_string() const;
    bool valid() const noexcept;
};

struct RuntimeMemoryEntry {
    RuntimeMemoryKey key;
    double           lazy_vmm_commit_mb  = 0.0; // allocator_peak - allocator_post_load
    double           driver_overhead_mb  = 0.0; // post_load_cudaMemGetInfo_used - allocator_post_load
    double           alloc_post_load_mb  = 0.0;
    double           alloc_peak_mb       = 0.0;
    double           driver_post_load_mb = 0.0;
    double           free_at_start_mb    = 0.0; // cudaMemGetInfo free VRAM captured before model load
    std::string      timestamp;

    bool valid() const noexcept;
};

// Persistent per-model runtime memory cache replacing provisional cold-start constants
// after a model's first clean execution at a given (model_fingerprint, n_ctx, n_ubatch, kv_k, kv_v).
class RuntimeMemoryCache {
public:
    static constexpr double MAX_PLAUSIBLE_DRIVER_OVERHEAD_MB = 1024.0;
    static constexpr double STARTUP_VRAM_CONTENTION_TOLERANCE_MB = 64.0;

    static std::string default_cache_path();

    static bool is_clean_sample(
        const RuntimeMemoryEntry & entry,
        double total_vram_mb = 0.0,
        double base_ctx_mb = 89.0,
        std::string * reject_reason = nullptr);

    static std::optional<RuntimeMemoryEntry> lookup(
        const RuntimeMemoryKey & key,
        const std::string & cache_path = default_cache_path());

    static bool upsert(
        const RuntimeMemoryEntry & entry,
        const std::string & cache_path = default_cache_path(),
        double total_vram_mb = 0.0,
        double base_ctx_mb = 89.0);

    static std::string entry_to_json(const RuntimeMemoryEntry & entry);
    static std::optional<RuntimeMemoryEntry> entry_from_json(const std::string & json_str);
};

} // namespace dispatch
} // namespace sandwich
