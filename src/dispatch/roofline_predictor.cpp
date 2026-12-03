#include "roofline_predictor.hpp"
#include "runtime_memory_cache.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace sandwich {
namespace dispatch {

namespace {

std::atomic<uint64_t> g_roofline_tmp_seq{0};

bool write_json_atomic(const std::string & path, const std::string & contents) {
    std::error_code ec;
    const fs::path target(path);
    if (target.has_parent_path()) {
        fs::create_directories(target.parent_path(), ec);
        if (ec) {
            return false;
        }
    }
#ifdef _WIN32
    const long pid = static_cast<long>(_getpid());
#else
    const long pid = static_cast<long>(getpid());
#endif
    const uint64_t seq = g_roofline_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const fs::path tmp = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    {
        std::ofstream out(tmp, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
            return false;
        }
        out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        out.flush();
        if (!out.good()) {
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::rename(tmp, target, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

json scatter_to_json(const ScatterBenchMetric & m) {
    return json{
        {"gbps",   m.gbps},
        {"p50_us", m.p50_us},
        {"p95_us", m.p95_us},
    };
}

ScatterBenchMetric scatter_from_json(const json & j) {
    ScatterBenchMetric m;
    if (j.is_object()) {
        m.gbps   = j.value("gbps", 0.0);
        m.p50_us = j.value("p50_us", 0.0);
        m.p95_us = j.value("p95_us", 0.0);
    }
    return m;
}

} // namespace

bool HostRooflineProfile::valid() const noexcept {
    const bool cuda_ok = (key.gpu_name == "CPU-Only") ||
                         (vram_bw_gbps > 0.0 && h2d_dma_gbps > 0.0);
    return !key.gpu_name.empty() &&
           !key.cpu_model.empty() &&
           !key.storage_path.empty() &&
           cuda_ok &&
           host_ddr5_bw_gbps > 0.0 &&
           thp_scatter.gbps > 0.0 &&
           mmap_hot_scatter.gbps > 0.0 &&
           nvme_cold_scatter.gbps > 0.0;
}

std::string HostRooflineProfile::to_json() const {
    json j;
    j["schema_version"] = schema_version;
    j["timestamp"]      = timestamp;
    j["key"] = {
        {"gpu_name",             key.gpu_name},
        {"cuda_driver_version",  key.cuda_driver_version},
        {"cuda_runtime_version", key.cuda_runtime_version},
        {"cpu_model",            key.cpu_model},
        {"ram_total_mb",         key.ram_total_mb},
        {"storage_path",         key.storage_path},
    };
    j["metrics"] = {
        {"vram_bw_gbps",             vram_bw_gbps},
        {"host_ddr5_bw_gbps",        host_ddr5_bw_gbps},
        {"thp_scatter",              scatter_to_json(thp_scatter)},
        {"mmap_hot_scatter",         scatter_to_json(mmap_hot_scatter)},
        {"nvme_cold_scatter",        scatter_to_json(nvme_cold_scatter)},
        {"h2d_dma_gbps",             h2d_dma_gbps},
        {"h2d_launch_overhead_us",   h2d_launch_overhead_us},
        {"cuda_context_overhead_mb", cuda_context_overhead_mb},
    };
    j["nvme_backend"]          = nvme_backend;
    j["benchmark_duration_ms"] = benchmark_duration_ms;
    return j.dump(2);
}

std::optional<HostRooflineProfile> HostRooflineProfile::from_json(const std::string & json_str) {
    try {
        const json j = json::parse(json_str);
        if (!j.is_object() || !j.contains("key") || !j.contains("metrics")) {
            return std::nullopt;
        }
        const json & jk = j.at("key");
        const json & jm = j.at("metrics");
        if (!jk.is_object() || !jm.is_object()) {
            return std::nullopt;
        }

        HostRooflineProfile p;
        p.schema_version = j.value("schema_version", 1);
        p.timestamp      = j.value("timestamp", "");

        p.key.gpu_name             = jk.value("gpu_name", "");
        p.key.cuda_driver_version  = jk.value("cuda_driver_version", 0);
        p.key.cuda_runtime_version = jk.value("cuda_runtime_version", 0);
        p.key.cpu_model            = jk.value("cpu_model", "");
        p.key.ram_total_mb         = jk.value("ram_total_mb", uint64_t{0});
        p.key.storage_path         = jk.value("storage_path", "");

        p.vram_bw_gbps             = jm.value("vram_bw_gbps", 0.0);
        p.host_ddr5_bw_gbps        = jm.value("host_ddr5_bw_gbps", 0.0);
        if (jm.contains("thp_scatter")) {
            p.thp_scatter = scatter_from_json(jm.at("thp_scatter"));
        }
        if (jm.contains("mmap_hot_scatter")) {
            p.mmap_hot_scatter = scatter_from_json(jm.at("mmap_hot_scatter"));
        }
        if (jm.contains("nvme_cold_scatter")) {
            p.nvme_cold_scatter = scatter_from_json(jm.at("nvme_cold_scatter"));
        }
        p.h2d_dma_gbps             = jm.value("h2d_dma_gbps", 0.0);
        p.h2d_launch_overhead_us   = jm.value("h2d_launch_overhead_us", 0.0);
        p.cuda_context_overhead_mb = jm.value("cuda_context_overhead_mb", 0.0);

        p.nvme_backend          = j.value("nvme_backend", "pread");
        p.benchmark_duration_ms = j.value("benchmark_duration_ms", 0.0);

        if (!p.valid()) {
            return std::nullopt;
        }
        return p;
    } catch (...) {
        return std::nullopt;
    }
}

std::string HostRooflineProfile::default_cache_path() {
    if (const char * env_path = std::getenv("SANDWICH_ROOFLINE_CACHE");
        env_path != nullptr && env_path[0] != '\0') {
        return std::string(env_path);
    }
    return (fs::path(get_sandwich_config_dir()) / "host_roofline.json").string();
}

std::optional<HostRooflineProfile> HostRooflineProfile::load_cached(const std::string & cache_path) {
    if (cache_path.empty()) {
        return std::nullopt;
    }
    std::ifstream in(cache_path);
    if (!in.is_open()) {
        return std::nullopt;
    }
    std::string contents((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return from_json(contents);
}

std::optional<HostRooflineProfile> HostRooflineProfile::load_if_matches(
    const HostRooflineKey & expected_key,
    const std::string & cache_path) {

    const auto cached = load_cached(cache_path);
    if (!cached.has_value() || cached->key != expected_key) {
        return std::nullopt;
    }
    return cached;
}

bool HostRooflineProfile::save(const std::string & cache_path) const {
    if (!valid() || cache_path.empty()) {
        return false;
    }
    return write_json_atomic(cache_path, to_json() + "\n");
}

namespace {

ggml_type ggml_type_from_quant_str(const std::string & name) noexcept {
    if (name.empty() || name == "UNKNOWN") {
        return GGML_TYPE_COUNT;
    }
    std::string lower = name;
    for (char & c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * tn = ggml_type_name(static_cast<ggml_type>(t));
        if (!tn) {
            continue;
        }
        std::string tn_lower(tn);
        for (char & c : tn_lower) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (lower == tn_lower) {
            return static_cast<ggml_type>(t);
        }
    }
    return GGML_TYPE_COUNT;
}

double bits_per_weight_for_quant(const std::string & quant_name) noexcept {
    const ggml_type t = ggml_type_from_quant_str(quant_name);
    if (t != GGML_TYPE_COUNT && ggml_blck_size(t) > 0) {
        return (8.0 * static_cast<double>(ggml_type_size(t))) / static_cast<double>(ggml_blck_size(t));
    }
    return 4.5; // Neutral Q4 fallback only when tensor type is unspecified
}

uint64_t estimate_output_weight_bytes(const ModelCapabilityDescriptor & desc) noexcept {
    if (desc.total_global_weight_bytes == 0) {
        return 0;
    }
    if (desc.quant.output_tied) {
        return desc.total_global_weight_bytes;
    }
    const ggml_type out_t = ggml_type_from_quant_str(desc.quant.output);
    if (out_t != GGML_TYPE_COUNT && desc.vocab_size > 0 && desc.embedding_length > 0) {
        const uint64_t out_b =
            static_cast<uint64_t>(ggml_row_size(out_t, static_cast<int64_t>(desc.embedding_length))) *
            desc.vocab_size;
        return std::min<uint64_t>(out_b, desc.total_global_weight_bytes);
    }
    if (desc.vocab_size > 0 && desc.embedding_length > 0) {
        const uint64_t approx = (desc.vocab_size * desc.embedding_length * 6ULL) / 10ULL;
        return std::min<uint64_t>(approx, desc.total_global_weight_bytes);
    }
    return desc.total_global_weight_bytes / 2ULL;
}

} // namespace

RooflinePrediction predict_decode_tps(
    const ModelCapabilityDescriptor & desc,
    const HostRooflineProfile & hw,
    const TieringPlan & plan,
    uint32_t active_kv_tokens) {

    RooflinePrediction pred;
    if (!desc.valid || !hw.valid() || desc.total_layers == 0 || desc.layers.empty()) {
        return pred;
    }

    const uint32_t n_ctx_active = std::max<uint32_t>(
        1,
        plan.n_ctx_eval > 0 ? std::min<uint32_t>(active_kv_tokens, static_cast<uint32_t>(plan.n_ctx_eval))
                            : active_kv_tokens);

    const ggml_type kv_k = kv_type_from_string(plan.kv_type_k);
    const ggml_type kv_v = kv_type_from_string(plan.kv_type_v);

    // Layer placement follows llama-model.cpp: i_gpu_start = max(total_layers + 1 - gpu_layers, 0).
    const int64_t total_blocks = static_cast<int64_t>(desc.total_layers);
    int64_t i_gpu_start = total_blocks + 1;
    if (plan.gpu_layers > total_blocks) {
        i_gpu_start = 0;
    } else if (plan.gpu_layers > 0) {
        i_gpu_start = std::max<int64_t>(0, total_blocks + 1 - plan.gpu_layers);
    }

    const uint64_t output_bytes = estimate_output_weight_bytes(desc);
    const bool output_on_gpu = (plan.gpu_layers >= 1);

    // One token lookup from embedding table (`token_embd` row) + full `output.weight` projection.
    const double emb_row_bytes = static_cast<double>(desc.embedding_length) * 2.0;
    if (output_on_gpu) {
        pred.gpu_weight_bytes += static_cast<double>(output_bytes);
        pred.cpu_weight_bytes += emb_row_bytes;
    } else {
        pred.cpu_weight_bytes += static_cast<double>(output_bytes) + emb_row_bytes;
    }

    // Compute Tier-1 / Tier-2 capacity fractions for MoE 3-tier execution directly from plan + descriptor.
    double routed_all_bytes = static_cast<double>(desc.total_expert_bytes(false));
    double avg_expert_bytes = 0.0;
    size_t moe_layer_count  = 0;
    for (const auto & L : desc.layers) {
        if (!L.is_nextn && L.has_routed_experts && L.routed_expert_bytes > 0) {
            avg_expert_bytes += static_cast<double>(L.expert_byte_size);
            ++moe_layer_count;
        }
    }
    if (moe_layer_count > 0) {
        avg_expert_bytes /= static_cast<double>(moe_layer_count);
    }

    // Separate non-expert backbone & routed expert accounting per trunk layer.
    double non_expert_gpu_bytes = static_cast<double>(output_on_gpu ? output_bytes : 0);
    double moe_active_routed_gpu_plan = 0.0;

    for (const auto & L : desc.layers) {
        if (L.is_nextn) {
            continue;
        }
        const bool on_gpu = (static_cast<int64_t>(L.layer_idx) >= i_gpu_start);

        // Single-layer KV / recurrent state touched at `n_ctx_active` history tokens.
        ModelCapabilityDescriptor single_layer_desc = desc;
        single_layer_desc.layers.clear();
        single_layer_desc.layers.push_back(L);
        single_layer_desc.total_layers = 1;
        single_layer_desc.trunk_layers = 1;
        const uint32_t layer_ctx = (L.attn_kind == LayerAttentionKind::SLIDING_WINDOW && L.swa_window > 0)
            ? std::min(n_ctx_active, L.swa_window)
            : n_ctx_active;
        const uint64_t layer_kv_b = single_layer_desc.kv_budget_bytes(
            layer_ctx, kv_k, kv_v, 512, 1, 0, false, plan.flash_attn, false, true);

        if (on_gpu && !plan.no_kv_offload) {
            pred.gpu_kv_bytes += static_cast<double>(layer_kv_b);
        } else {
            pred.cpu_kv_bytes += static_cast<double>(layer_kv_b);
        }

        const uint64_t non_exp = L.non_expert_weight_bytes();
        if (on_gpu) {
            pred.gpu_weight_bytes += static_cast<double>(non_exp);
            non_expert_gpu_bytes  += static_cast<double>(non_exp);
        } else {
            pred.cpu_weight_bytes += static_cast<double>(non_exp);
        }

        if (L.has_routed_experts && L.routed_expert_bytes > 0) {
            const double active_layer_exp =
                static_cast<double>(L.active_expert_count) * static_cast<double>(L.expert_byte_size);
            if (plan.moe_3tier && on_gpu) {
                moe_active_routed_gpu_plan += active_layer_exp;
            } else if (on_gpu) {
                pred.gpu_active_exp_bytes += active_layer_exp;
            } else {
                pred.cpu_weight_bytes += active_layer_exp;
            }
        }
    }

    if (plan.moe_3tier && routed_all_bytes > 0.0 && moe_active_routed_gpu_plan > 0.0) {
        constexpr double kMiB = 1024.0 * 1024.0;
        double tier1_bytes = 0.0;
        if (plan.moe_cache_size > 0) {
            tier1_bytes = static_cast<double>(plan.moe_cache_size);
        } else if (plan.moe_cache_slots > 0 && avg_expert_bytes > 0.0 && moe_layer_count > 0) {
            tier1_bytes = static_cast<double>(plan.moe_cache_slots) *
                          static_cast<double>(moe_layer_count) * avg_expert_bytes;
        } else {
            // Remaining safe VRAM budget after non-expert backbone, full-ctx KV, compute/VMM & driver.
            const double full_kv_b = static_cast<double>(desc.kv_budget_bytes(
                static_cast<uint32_t>(plan.n_ctx_eval > 0 ? plan.n_ctx_eval : 4096),
                kv_k, kv_v, 512, 1, 0, false, plan.flash_attn, false, true));
            const double ceiling_b = static_cast<double>(
                plan.safe_vram_cap_mb > 0 ? plan.safe_vram_cap_mb : effective_vram_ceiling_mb(7767, 7767)) * kMiB;
            const double non_cache_b =
                non_expert_gpu_bytes +
                (plan.no_kv_offload ? 0.0 : full_kv_b) +
                static_cast<double>(PROJECTED_COMPUTE_LOAD_MB + PROJECTED_COMPUTE_LAZY_VMM_MB + PROJECTED_DRIVER_OVERHEAD_MB) * kMiB;
            tier1_bytes = std::max(0.0, ceiling_b - non_cache_b);
        }
        tier1_bytes = std::min(tier1_bytes, routed_all_bytes);
        pred.tier1_cache_bytes = tier1_bytes;

        // Pure uniform capacity hit rate `tier1_bytes / routed_all_bytes` (no tuned heuristics).
        const double h1   = std::clamp(tier1_bytes / routed_all_bytes, 0.0, 1.0);
        const double miss = 1.0 - h1;
        pred.tier1_hit_rate = h1;

        const double remaining_after_t1 = std::max(0.0, routed_all_bytes - tier1_bytes);
        const double tier2_bytes = static_cast<double>(std::max<int32_t>(0, plan.moe_warm_ram_mb)) * kMiB;
        const double t2_cov = (remaining_after_t1 > 0.0)
            ? std::clamp(tier2_bytes / remaining_after_t1, 0.0, 1.0)
            : 1.0;

        // On cache hit: read directly from Tier-1 VRAM cache.
        // On cache miss: gather expert from Tier-2 THP / Tier-3 cold NVMe -> H2D DMA -> compute in VRAM.
        pred.gpu_active_exp_bytes += moe_active_routed_gpu_plan;
        pred.ram_scatter_bytes    += moe_active_routed_gpu_plan * miss * t2_cov;
        pred.nvme_scatter_bytes   += moe_active_routed_gpu_plan * miss * (1.0 - t2_cov);
        pred.pcie_dma_bytes       += moe_active_routed_gpu_plan * miss;

        if (avg_expert_bytes > 0.0) {
            pred.n_dma_transfers = (moe_active_routed_gpu_plan * miss) / avg_expert_bytes;
        }
    }

    pred.total_bytes_per_tok =
        pred.gpu_weight_bytes + pred.gpu_active_exp_bytes + pred.gpu_kv_bytes +
        pred.cpu_weight_bytes + pred.cpu_kv_bytes +
        pred.ram_scatter_bytes + pred.nvme_scatter_bytes + pred.pcie_dma_bytes;

    // Theoretical dequantized element count & FMA FLOP count (2 FLOPs per weight element)
    const double attn_bpw = bits_per_weight_for_quant(desc.quant.attention);
    const double exp_bpw  = bits_per_weight_for_quant(desc.quant.routed_experts);
    const double non_exp_elems = (pred.gpu_weight_bytes + pred.cpu_weight_bytes) * (8.0 / attn_bpw);
    const double exp_elems     = pred.gpu_active_exp_bytes * (8.0 / exp_bpw);
    pred.total_weight_elems    = non_exp_elems + exp_elems;
    pred.active_flops_per_tok  = 2.0 * pred.total_weight_elems;

    // Transport times (ms/token) from empirical Phase 1 hardware rates (SI GB/s = 1e9 B/s)
    pred.gpu_bw_ms = (hw.vram_bw_gbps > 0.0)
        ? ((pred.gpu_weight_bytes + pred.gpu_active_exp_bytes + pred.gpu_kv_bytes) / (hw.vram_bw_gbps * 1e9)) * 1000.0
        : 0.0;
    pred.cpu_bw_ms = (hw.host_ddr5_bw_gbps > 0.0)
        ? ((pred.cpu_weight_bytes + pred.cpu_kv_bytes) / (hw.host_ddr5_bw_gbps * 1e9)) * 1000.0
        : 0.0;
    pred.ram_scatter_ms = (hw.thp_scatter.gbps > 0.0)
        ? ((pred.ram_scatter_bytes / (hw.thp_scatter.gbps * 1e9)) * 1000.0)
        : 0.0;
    pred.nvme_scatter_ms = (hw.nvme_cold_scatter.gbps > 0.0)
        ? ((pred.nvme_scatter_bytes / (hw.nvme_cold_scatter.gbps * 1e9)) * 1000.0)
        : 0.0;
    pred.pcie_dma_ms = (hw.h2d_dma_gbps > 0.0)
        ? ((pred.pcie_dma_bytes / (hw.h2d_dma_gbps * 1e9)) * 1000.0)
        : 0.0;
    pred.launch_overhead_ms = (pred.n_dma_transfers * hw.h2d_launch_overhead_us) / 1000.0;

    pred.step_time_ms =
        pred.gpu_bw_ms + pred.cpu_bw_ms +
        pred.ram_scatter_ms + pred.nvme_scatter_ms +
        pred.pcie_dma_ms + pred.launch_overhead_ms;

    if (pred.step_time_ms <= 0.0) {
        return pred;
    }

    pred.predicted_tps = 1000.0 / pred.step_time_ms;
    pred.valid = true;

    const std::pair<double, const char *> components[] = {
        {pred.gpu_bw_ms,          "vram_bw"},
        {pred.cpu_bw_ms,          "host_ddr5_bw"},
        {pred.ram_scatter_ms,     "thp_scatter"},
        {pred.nvme_scatter_ms,    "nvme_cold_scatter"},
        {pred.pcie_dma_ms,        "pcie_h2d_dma"},
        {pred.launch_overhead_ms, "h2d_launch_overhead"},
    };
    double max_ms = -1.0;
    for (const auto & c : components) {
        if (c.first > max_ms) {
            max_ms = c.first;
            pred.limiting_regime = c.second;
        }
    }
    return pred;
}

} // namespace dispatch
} // namespace sandwich
