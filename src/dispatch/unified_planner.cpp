#include "unified_planner.hpp"
#include "model_descriptor.hpp"
#include "roofline_predictor.hpp"
#include "runtime_memory_cache.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <sys/sysctl.h>
#endif

namespace sandwich {
namespace dispatch {

void detect_pcore_ids(std::vector<int> & out_pcores) {
    out_pcores.clear();
#if defined(__linux__)
    namespace fs = std::filesystem;
    std::vector<std::pair<int, int64_t>> cpu_freqs;
    int64_t highest_freq = 0;

    for (int i = 0; i < 256; ++i) {
        std::string fpath = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(fpath);
        if (f.is_open()) {
            int64_t freq = 0;
            if (f >> freq) {
                cpu_freqs.push_back({i, freq});
                if (freq > highest_freq) highest_freq = freq;
            }
        }
    }

    if (cpu_freqs.empty() || highest_freq <= 0) {
        return;
    }

    int64_t pcore_threshold = (int64_t) ((double) highest_freq * 0.90);
    for (const auto & cf : cpu_freqs) {
        if (cf.second >= pcore_threshold) {
            std::string sib_path = "/sys/devices/system/cpu/cpu" + std::to_string(cf.first) + "/topology/thread_siblings_list";
            std::ifstream sf(sib_path);
            bool is_primary = true;
            if (sf.is_open()) {
                int first_sib = -1;
                if (sf >> first_sib && first_sib != cf.first) {
                    is_primary = false;
                }
            }
            if (is_primary) {
                out_pcores.push_back(cf.first);
            }
        }
    }

    const int n_total_hw = (int) std::thread::hardware_concurrency();
    if (out_pcores.size() < 4 || (int) out_pcores.size() >= n_total_hw) {
        out_pcores.clear();
    }
#endif
}

namespace {

std::string find_compatible_drafter(
    const std::string & model_path,
    const ModelCapabilityDescriptor & target_desc) {

    namespace fs = std::filesystem;
    std::error_code ec;

    fs::path target_p(model_path);
    fs::path anchor_dir = target_p.has_parent_path() ? target_p.parent_path() : fs::current_path();
    std::string best_candidate;
    uintmax_t best_size = UINTMAX_MAX;

    std::vector<fs::path> search_roots;
    search_roots.push_back(anchor_dir);

    if (anchor_dir.has_parent_path()) {
        fs::path parent_dir = anchor_dir.parent_path();
        search_roots.push_back(parent_dir);
        if (parent_dir.has_parent_path()) {
            fs::path grand_dir = parent_dir.parent_path();
            for (const auto & entry : fs::directory_iterator(grand_dir, ec)) {
                if (entry.is_directory(ec)) {
                    std::string dname = entry.path().filename().string();
                    std::string lower_d = dname;
                    std::transform(lower_d.begin(), lower_d.end(), lower_d.begin(), ::tolower);
                    if (lower_d.find("draft") != std::string::npos || lower_d.find("unsloth") != std::string::npos) {
                        search_roots.push_back(entry.path());
                    }
                }
            }
        }
    }

    if (const char * home = std::getenv("HOME")) {
        const fs::path home_p(home);
        const fs::path explicit_roots[] = {
            home_p / "ai-models" / "drafters",
            home_p / "ai-models" / "draft"
        };
        for (const auto & r : explicit_roots) {
            if (fs::exists(r, ec) && fs::is_directory(r, ec)) {
                search_roots.push_back(r);
            }
        }
    }

    std::vector<fs::path> unique_dirs;
    for (const auto & root : search_roots) {
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        unique_dirs.push_back(root);
        for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); ++it) {
            if (ec) { ec.clear(); continue; }
            if (it.depth() > 2) { it.disable_recursion_pending(); continue; }
            if (it->is_directory(ec)) {
                unique_dirs.push_back(it->path());
            }
        }
    }

    for (const auto & dir : unique_dirs) {
        for (const auto & entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            fs::path p = entry.path();
            if (p.extension() != ".gguf") continue;

            std::string full_path = p.string();
            if (full_path == model_path) continue;

            uintmax_t fsize = fs::file_size(p, ec);
            if (ec || fsize < 50ULL * 1024 * 1024 || fsize > 4ULL * 1024 * 1024 * 1024) {
                continue;
            }

            const ModelCapabilityDescriptor cand = ModelCapabilityDescriptor::from_gguf(full_path);
            if (!cand.valid || cand.unknown_architecture || !cand.causal_attn || cand.total_layers == 0) {
                continue;
            }

            // Compatibility via descriptor properties: explicit drafter/shared-KV metadata, same architecture,
            // or compact causal model sharing tokenizer model + vocab.
            const bool same_arch = (cand.architecture == target_desc.architecture);
            const bool compat_candidate = cand.is_drafter || same_arch ||
                (!target_desc.tokenizer_model.empty() &&
                 cand.tokenizer_model == target_desc.tokenizer_model &&
                 cand.total_layers <= 16);
            if (!compat_candidate) {
                continue;
            }

            if (cand.is_drafter && cand.embedding_length > 0 && target_desc.embedding_length > 0 &&
                cand.embedding_length != target_desc.embedding_length) {
                continue;
            }

            if (cand.vocab_size == 0 || cand.vocab_size != target_desc.vocab_size) {
                continue;
            }
            if (target_desc.vocab_hash != 0 && cand.vocab_hash != 0 && cand.vocab_hash != target_desc.vocab_hash) {
                continue;
            }
            if (!target_desc.tokenizer_model.empty() && !cand.tokenizer_model.empty() &&
                cand.tokenizer_model != target_desc.tokenizer_model) {
                continue;
            }

            if (fsize < best_size) {
                best_size = fsize;
                best_candidate = full_path;
            }
        }
    }

    return best_candidate;
}

int64_t bytes_to_mib_ceil(uint64_t bytes) noexcept {
    return static_cast<int64_t>((bytes + (1024ULL * 1024ULL) - 1ULL) / (1024ULL * 1024ULL));
}

ggml_type ggml_type_from_name_str(const std::string & name) noexcept {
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

uint64_t estimate_gpu_output_weight_bytes(
    const ModelCapabilityDescriptor & desc,
    uint64_t file_bytes) noexcept {

    if (desc.has_tensor_inventory && desc.total_global_weight_bytes > 0) {
        if (desc.quant.output_tied) {
            return desc.total_global_weight_bytes;
        }
        const ggml_type out_type = ggml_type_from_name_str(desc.quant.output);
        if (out_type != GGML_TYPE_COUNT && desc.vocab_size > 0 && desc.embedding_length > 0) {
            const uint64_t out_bytes =
                static_cast<uint64_t>(ggml_row_size(out_type, static_cast<int64_t>(desc.embedding_length))) *
                desc.vocab_size;
            return std::min<uint64_t>(out_bytes, desc.total_global_weight_bytes);
        }
        if (desc.vocab_size > 0 && desc.embedding_length > 0) {
            const uint64_t approx_out = (desc.vocab_size * desc.embedding_length * 6ULL) / 10ULL;
            return std::min<uint64_t>(approx_out, desc.total_global_weight_bytes);
        }
        return desc.total_global_weight_bytes / 2ULL;
    }

    // Synthetic GGUF without tensor inventory: approximate output head within file_bytes.
    if (desc.vocab_size > 0 && desc.embedding_length > 0) {
        const uint64_t approx_out = (desc.vocab_size * desc.embedding_length * 6ULL) / 10ULL;
        return std::min<uint64_t>(approx_out, file_bytes / 4ULL);
    }
    return 0;
}

uint64_t project_device_weights_bytes(
    const ModelCapabilityDescriptor & desc,
    uint64_t file_bytes,
    int32_t gpu_layers) noexcept {

    if (gpu_layers <= 0 || desc.total_layers == 0 || file_bytes == 0) {
        return 0;
    }
    if (static_cast<uint32_t>(gpu_layers) > desc.total_layers) {
        // 100% offload (`total_layers + 1` or `-1` sentinel -> 99)
        if (desc.has_tensor_inventory && !desc.layers.empty()) {
            uint64_t total = estimate_gpu_output_weight_bytes(desc, file_bytes);
            for (const auto & L : desc.layers) {
                if (!L.is_nextn) {
                    total += L.total_weight_bytes();
                }
            }
            return total;
        }
        return file_bytes;
    }

    const uint64_t output_bytes = estimate_gpu_output_weight_bytes(desc, file_bytes);
    if (desc.has_tensor_inventory && !desc.layers.empty()) {
        // Matches llama-model.cpp: i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0).
        const int64_t i_gpu_start = std::max<int64_t>(static_cast<int64_t>(desc.total_layers) + 1 - gpu_layers, 0);
        uint64_t layer_sum = 0;
        for (const auto & L : desc.layers) {
            if (!L.is_nextn && static_cast<int64_t>(L.layer_idx) >= i_gpu_start) {
                layer_sum += L.total_weight_bytes();
            }
        }
        return layer_sum + output_bytes;
    }

    // Synthetic GGUF without tensor inventory: split remaining bytes across trunk blocks.
    const uint64_t layer_pool = (file_bytes > output_bytes) ? (file_bytes - output_bytes) : file_bytes;
    const uint64_t avg_layer_bytes = layer_pool / desc.total_layers;
    const int64_t i_gpu_start = std::max<int64_t>(static_cast<int64_t>(desc.total_layers) + 1 - gpu_layers, 0);
    const uint64_t offloaded_blocks = static_cast<uint64_t>(std::max<int64_t>(0, static_cast<int64_t>(desc.total_layers) - i_gpu_start));
    return std::min<uint64_t>(file_bytes, output_bytes + offloaded_blocks * avg_layer_bytes);
}

uint64_t project_device_kv_bytes(
    const ModelCapabilityDescriptor & desc,
    uint32_t n_ctx_eval,
    ggml_type kv_type_k,
    ggml_type kv_type_v,
    int32_t gpu_layers,
    bool no_kv_offload,
    bool flash_attn = true) {

    if (no_kv_offload || desc.unknown_architecture || desc.trunk_layers == 0) {
        return 0;
    }
    if (gpu_layers <= 0 || static_cast<uint32_t>(gpu_layers) > desc.total_layers || desc.layers.empty()) {
        // Wait: gpu_layers == 0 only uses GPU KV under split_kv; caller handles no_kv_offload.
        return desc.kv_budget_bytes(
            n_ctx_eval, kv_type_k, kv_type_v,
            512, 1, 0, false, flash_attn, false, true);
    }

    const int64_t i_gpu_start = std::max<int64_t>(static_cast<int64_t>(desc.total_layers) + 1 - gpu_layers, 0);
    ModelCapabilityDescriptor gpu_sub = desc;
    gpu_sub.layers.clear();
    for (const auto & L : desc.layers) {
        if (!L.is_nextn && static_cast<int64_t>(L.layer_idx) >= i_gpu_start) {
            gpu_sub.layers.push_back(L);
        }
    }
    if (gpu_sub.layers.empty()) {
        return 0;
    }
    gpu_sub.total_layers = static_cast<uint32_t>(gpu_sub.layers.size());
    gpu_sub.trunk_layers = gpu_sub.total_layers;
    return gpu_sub.kv_budget_bytes(
        n_ctx_eval, kv_type_k, kv_type_v,
        512, 1, 0, false, flash_attn, false, true);
}

struct DriverVramBudgetParams {
    int64_t compute_load_mb     = PROJECTED_COMPUTE_LOAD_MB;
    int64_t compute_lazy_vmm_mb = PROJECTED_COMPUTE_LAZY_VMM_MB;
    int64_t driver_overhead_mb  = PROJECTED_DRIVER_OVERHEAD_MB;
    int64_t extra_reserved_mb   = 0;
};

struct DriverVramProjection {
    int64_t weights_mb         = 0;
    int64_t device_kv_mb       = 0;
    int64_t compute_load_mb    = 0;
    int64_t compute_vmm_mb     = 0;
    int64_t driver_overhead_mb = 0;
    int64_t total_driver_mb    = 0;
};

DriverVramProjection project_driver_vram_for_layers(
    const ModelCapabilityDescriptor & desc,
    uint64_t file_bytes,
    uint32_t n_ctx_eval,
    ggml_type kv_type_k,
    ggml_type kv_type_v,
    int32_t gpu_layers,
    bool no_kv_offload,
    const DriverVramBudgetParams & budget,
    bool flash_attn = true) {

    DriverVramProjection p;
    const uint64_t w_bytes = project_device_weights_bytes(desc, file_bytes, gpu_layers);
    const uint64_t kv_bytes = project_device_kv_bytes(desc, n_ctx_eval, kv_type_k, kv_type_v, gpu_layers, no_kv_offload, flash_attn);

    p.weights_mb         = bytes_to_mib_ceil(w_bytes);
    p.device_kv_mb       = bytes_to_mib_ceil(kv_bytes);
    p.compute_load_mb    = budget.compute_load_mb;
    p.compute_vmm_mb     = budget.compute_load_mb + budget.compute_lazy_vmm_mb;
    p.driver_overhead_mb = budget.driver_overhead_mb;
    p.total_driver_mb    = p.weights_mb + p.device_kv_mb + p.compute_vmm_mb +
                           p.driver_overhead_mb + budget.extra_reserved_mb;
    return p;
}

int32_t calculate_optimal_layers(
    const ModelCapabilityDescriptor & desc,
    uint64_t file_bytes,
    uint32_t n_ctx_eval,
    ggml_type kv_type_k,
    ggml_type kv_type_v,
    bool no_kv_offload,
    int64_t safe_vram_cap_mb,
    const DriverVramBudgetParams & budget,
    bool flash_attn = true) {

    const int64_t total_blocks = static_cast<int64_t>(desc.total_layers);
    if (desc.unknown_architecture || total_blocks <= 0 || file_bytes == 0 || safe_vram_cap_mb <= 0) {
        return 0; // Conservative fallback on unknown geometry
    }

    // Check 100% offload (`total_blocks + 1` including output head) first, then step down to 1.
    for (int32_t k = static_cast<int32_t>(total_blocks + 1); k >= 1; --k) {
        const DriverVramProjection proj = project_driver_vram_for_layers(
            desc, file_bytes, n_ctx_eval, kv_type_k, kv_type_v, k, no_kv_offload, budget, flash_attn);
        if (proj.total_driver_mb <= safe_vram_cap_mb) {
            return (k > total_blocks) ? -1 : k;
        }
    }
    return 0;
}

static bool is_turbo_kv_name(const std::string & s) {
    return s == "turbo4" || s == "turbo3" || s == "turbo2";
}

struct ResolvedKvPolicy {
    std::string type_k;
    std::string type_v;
    ggml_type   ggml_k = GGML_TYPE_TURBO4_0;
    ggml_type   ggml_v = GGML_TYPE_TURBO4_0;
    bool        long_ctx_host_placement = false;
    std::string guard_reason;
};

// Single source of truth for auto-dispatch KV precision vs. long-context host placement.
// Precision gating keeps default KV at turbo4 (unless explicit -ctk/-ctv or asym squeeze),
// requiring --sandwich-predict opt-in for turbo3/turbo2 while keeping >=32k host placement active.
// If Flash Attention is disabled (-fa off), invert dependency: fall back from turbo/quantized-V
// KV to f16 so KV budget & context allocation stay valid.
ResolvedKvPolicy resolve_auto_kv_policy(
    const ModelCapabilityDescriptor & desc,
    const DispatchRequest & req,
    int64_t n_ctx_eval,
    bool flash_attn) {
    (void) desc;
    ResolvedKvPolicy pol;
    const bool asym_requested = req.asym_kv_squeeze || (req.kv_is_turbo4_k && req.kv_is_turbo2_v);

    pol.long_ctx_host_placement = (n_ctx_eval >= 32768);
    if (asym_requested) {
        pol.type_k = "turbo4";
        pol.type_v = "turbo2";
    } else if (req.sandwich_predict && n_ctx_eval >= 48000) {
        pol.type_k = "turbo2";
        pol.type_v = "turbo2";
    } else if (req.sandwich_predict && n_ctx_eval >= 32768) {
        pol.type_k = "turbo3";
        pol.type_v = "turbo3";
    } else {
        pol.type_k = "turbo4";
        pol.type_v = "turbo4";
    }

    if (req.kv_type_k_user_set && !req.user_kv_type_k.empty()) {
        pol.type_k = req.user_kv_type_k;
    }
    if (req.kv_type_v_user_set && !req.user_kv_type_v.empty()) {
        pol.type_v = req.user_kv_type_v;
    }

    if (!flash_attn) {
        bool forced_fa_fallback = false;
        if (is_turbo_kv_name(pol.type_k)) {
            pol.type_k = "f16";
            forced_fa_fallback = true;
        }
        const ggml_type v_cur = kv_type_from_string(pol.type_v);
        if (is_turbo_kv_name(pol.type_v) || ggml_is_quantized(v_cur)) {
            pol.type_v = "f16";
            forced_fa_fallback = true;
        }
        if (forced_fa_fallback) {
            pol.guard_reason = "f16 (fallback: -fa off disables TurboQuant / quantized V KV)";
        }
    }

    if (pol.guard_reason.empty()) {
        if (req.kv_type_k_user_set || req.kv_type_v_user_set) {
            pol.guard_reason = "user-pinned (-ctk " + pol.type_k + " -ctv " + pol.type_v + ")";
        } else if (pol.long_ctx_host_placement && pol.type_k == "turbo4" && pol.type_v == "turbo4") {
            pol.guard_reason = "turbo4 (low-bit ladder opt-in only — #44 retired, turbo3 unvalidated)";
        }
    }

    pol.ggml_k = kv_type_from_string(pol.type_k);
    pol.ggml_v = kv_type_from_string(pol.type_v);
    return pol;
}

} // namespace

AnalyticComputeVramModel estimate_analytic_compute_vram(const ModelCapabilityDescriptor & desc) noexcept {
    const double h = (desc.embedding_length > 0)
        ? static_cast<double>(desc.embedding_length)
        : 2560.0;
    const double active_exp_ffn =
        static_cast<double>(desc.max_active_experts) * static_cast<double>(desc.expert_ffn_length);
    double f_act = std::max(static_cast<double>(desc.dense_ffn_length), active_exp_ffn);
    if (f_act <= 0.0) {
        // Fallback when expert/dense FFN metadata is omitted on minimal test fixtures (2.5x H matches Flash Next).
        f_act = 2.5 * h;
    }
    AnalyticComputeVramModel model;
    model.base_mb  = 390.09 + 60.0 * (h / 2560.0);
    model.slope_mb = 0.2453125 * ((h + f_act) / 8960.0);
    return model;
}

TieringPlan plan_auto_dispatch(const DispatchRequest & req) {
    TieringPlan plan;
    if (req.model.path.empty()) {
        return plan;
    }

    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(req.model.path.c_str(), gguf_params));
    if (!gguf_ctx) {
        LOG_WRN("🥪 [Sandwich Auto-Dispatch] Failed to open GGUF file: %s\n", req.model.path.c_str());
        return plan;
    }

    // 1. P-core affinity (explicit -t N wins when user specified)
    detect_pcore_ids(plan.p_core_ids);
    if (req.n_threads_user_set && req.n_threads > 0) {
        plan.threads = req.n_threads;
    } else {
        plan.threads = !plan.p_core_ids.empty()
            ? (int32_t) plan.p_core_ids.size()
            : req.n_threads;
    }

    // 2. Model Capability Descriptor (derived from GGUF KV + per-layer tensor inventory, no_alloc = true)
    const ModelCapabilityDescriptor desc = ModelCapabilityDescriptor::from_gguf_context(
        gguf_ctx.get(), req.model.path, req.dsv41_engram_path);
    plan.model_arch       = desc.architecture;
    plan.expert_count     = desc.max_routed_experts > 0
        ? static_cast<int64_t>(desc.max_routed_experts)
        : static_cast<int64_t>(desc.max_active_experts);
    plan.vocab_size       = desc.vocab_size;
    plan.embedding_length = desc.embedding_length;
    plan.is_moe           = desc.is_moe;
    plan.is_fine_grained  = desc.is_fine_grained_moe;
    plan.is_mla           = desc.is_mla;

    // 3. GPU VRAM discovery & dynamic ceiling: min(DGPU_VRAM_CEILING_MB=7800, free_mib - VRAM_RESERVE_MB=351)
    size_t gpu_free_vram_b  = 0;
    size_t gpu_total_vram_b = 0;
    if (req.override_total_vram_mb >= 0 && req.override_free_vram_mb >= 0) {
        gpu_total_vram_b = (size_t) req.override_total_vram_mb * 1024ULL * 1024ULL;
        gpu_free_vram_b  = (size_t) req.override_free_vram_mb * 1024ULL * 1024ULL;
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                size_t free_b = 0, total_b = 0;
                ggml_backend_dev_memory(dev, &free_b, &total_b);
                gpu_free_vram_b  += free_b;
                gpu_total_vram_b += total_b;
            }
        }
    }
    plan.gpu_free_vram_b   = gpu_free_vram_b;
    plan.gpu_total_vram_mb = (gpu_total_vram_b > 0) ? (int64_t) (gpu_total_vram_b / (1024 * 1024)) : 8192;

    const int64_t static_ceiling_mb = (int64_t) DGPU_VRAM_CEILING_MB; // 7,800 MiB nominal
    const int64_t free_mib = (gpu_free_vram_b > 0)
        ? (int64_t) (gpu_free_vram_b / (1024ULL * 1024ULL))
        : plan.gpu_total_vram_mb;
    const int64_t runtime_available_mb = (int64_t) effective_vram_ceiling_mb((uint64_t) plan.gpu_total_vram_mb, (uint64_t) free_mib);

    int64_t safe_vram_cap_mb = runtime_available_mb;
    if (!req.vram_guard.empty()) {
        const std::string & vg = req.vram_guard;
        if (vg == "none" || vg == "uncapped" || vg == "max" || vg == "0") {
            safe_vram_cap_mb = std::min<int64_t>(static_ceiling_mb, std::max<int64_t>(0, free_mib - 80));
        } else {
            try {
                size_t end_idx = 0;
                double val = std::stod(vg, &end_idx);
                std::string unit = vg.substr(end_idx);
                int64_t parsed_mb = (unit == "G" || unit == "g" || unit == "GB" || unit == "gb" || unit == "GiB")
                    ? (int64_t) (val * 1024.0)
                    : (int64_t) val;
                safe_vram_cap_mb = std::min<int64_t>(parsed_mb, runtime_available_mb > 0 ? runtime_available_mb : parsed_mb);
            } catch (...) {
            }
        }
    }
    plan.vram_ceiling_mb           = static_ceiling_mb;
    plan.vram_runtime_available_mb = runtime_available_mb;
    plan.safe_vram_cap_mb          = safe_vram_cap_mb;

    // 4. Per-layer capability, KV budget, and shard size metadata from descriptor
    const int64_t total_blocks = static_cast<int64_t>(desc.total_layers);
    plan.total_layers  = static_cast<int>(desc.total_layers);
    plan.head_count_kv = static_cast<int64_t>(desc.max_head_count_kv);
    plan.head_dim      = static_cast<int64_t>(std::max(desc.max_head_dim_k, desc.max_head_dim_v));

    const uint64_t explicit_shard_bytes = sandwich_total_model_file_bytes(req.model, gguf_ctx.get());
    plan.total_model_bytes = (explicit_shard_bytes > desc.total_model_bytes) ? explicit_shard_bytes : desc.total_model_bytes;
    plan.model_total_mb    = plan.total_model_bytes / (1024ULL * 1024ULL);
    // Sparse CPU-only lookup tables (e.g. per_layer_token_embd) stay demand-paged in host RAM
    // and never consume GPU VRAM weights or MoE backbone budget.
    const uint64_t gpu_model_bytes = (plan.total_model_bytes > desc.total_lazy_table_bytes)
        ? (plan.total_model_bytes - desc.total_lazy_table_bytes)
        : plan.total_model_bytes;
    plan.projected_lazy_table_mb = bytes_to_mib_ceil(desc.total_lazy_table_bytes);

    plan.n_ctx_eval = (req.n_ctx > 0) ? req.n_ctx : 4096;

    const bool resolved_fa = req.flash_attn_user_set ? req.user_flash_attn : true;
    const uint32_t plan_n_rs_seq = req.native_mtp ? 3u : 0u;
    const ResolvedKvPolicy kv_policy = resolve_auto_kv_policy(desc, req, plan.n_ctx_eval, resolved_fa);
    const uint64_t kv_planned_bytes = desc.kv_budget_bytes(
        static_cast<uint32_t>(plan.n_ctx_eval), kv_policy.ggml_k, kv_policy.ggml_v,
        512, 1, plan_n_rs_seq, false, resolved_fa, false, true);
    const int64_t kv_planned_mb = bytes_to_mib_ceil(kv_planned_bytes);
    plan.kv_guard_reason = kv_policy.guard_reason;

    RuntimeMemoryKey mem_key;
    mem_key.model_fingerprint = compute_model_file_fingerprint(req.model.path);
    mem_key.n_ctx             = plan.n_ctx_eval;
    // Match post-dispatch params.n_ubatch: prefill_chunk_size only overrides n_ubatch when
    // chunked prefill activates (n_ctx >= 32768, explicit --chunked-prefill, or paged MoE).
    const bool dense_chunked_active = !desc.is_moe && (req.chunked_prefill || plan.n_ctx_eval >= 32768);
    mem_key.n_ubatch = (dense_chunked_active && req.prefill_chunk_size > 0)
        ? req.prefill_chunk_size
        : ((req.n_ubatch > 0) ? req.n_ubatch : 512);
    mem_key.kv_type_k = kv_policy.type_k;
    mem_key.kv_type_v = kv_policy.type_v;
    plan.runtime_mem_cache_key = mem_key.canonical_key_string();

    const std::optional<RuntimeMemoryEntry> cached_mem = RuntimeMemoryCache::lookup(mem_key);
    plan.used_runtime_mem_cache = cached_mem.has_value();

    int64_t base_cuda_context_mb = BASE_CUDA_CONTEXT_OVERHEAD_MB;
    if (req.override_base_cuda_context_mb >= 0) {
        base_cuda_context_mb = req.override_base_cuda_context_mb;
    } else if (const auto cached_hw = HostRooflineProfile::load_cached();
               cached_hw && cached_hw->cuda_context_overhead_mb > 0.0) {
        base_cuda_context_mb = static_cast<int64_t>(std::llround(cached_hw->cuda_context_overhead_mb));
    }

    DriverVramBudgetParams base_budget;
    base_budget.compute_load_mb = (req.override_compute_load_mb >= 0)
        ? req.override_compute_load_mb
        : PROJECTED_COMPUTE_LOAD_MB;
    base_budget.compute_lazy_vmm_mb = (req.override_compute_lazy_vmm_mb >= 0)
        ? req.override_compute_lazy_vmm_mb
        : (cached_mem ? static_cast<int64_t>(std::ceil(std::max(0.0, cached_mem->lazy_vmm_commit_mb)))
                      : PROJECTED_COMPUTE_LAZY_VMM_MB);
    const int64_t full_driver_overhead_mb = cached_mem
        ? static_cast<int64_t>(std::ceil(std::max(0.0, cached_mem->driver_overhead_mb)))
        : PROJECTED_DRIVER_OVERHEAD_MB;
    base_budget.driver_overhead_mb = (req.override_driver_overhead_mb >= 0)
        ? req.override_driver_overhead_mb
        : incremental_driver_overhead_mb(full_driver_overhead_mb, base_cuda_context_mb);
    if (req.native_mtp) {
        base_budget.extra_reserved_mb += NATIVE_MTP_RESERVED_VRAM_MB;
    }
    if (!req.explicit_drafter_path.empty()) {
        std::string lower_dft = req.explicit_drafter_path;
        std::transform(lower_dft.begin(), lower_dft.end(), lower_dft.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower_dft.find("dflash") != std::string::npos) {
            base_budget.extra_reserved_mb += DFLASH2_RESERVED_VRAM_MB;
        }
    }

    auto assign_projection = [&](const DriverVramProjection & proj) {
        plan.projected_weights_vram_mb    = proj.weights_mb;
        plan.projected_device_kv_vram_mb  = proj.device_kv_mb;
        plan.projected_compute_load_mb    = proj.compute_load_mb;
        plan.projected_compute_vmm_mb     = proj.compute_vmm_mb;
        plan.projected_driver_overhead_mb = proj.driver_overhead_mb;
        plan.projected_driver_vram_mb     = proj.total_driver_mb;
    };

    plan.n_ctx_train = static_cast<int64_t>(desc.n_ctx_train);

    // Never silently force Q2_K down-quantization
    plan.jit_down_quant = req.jit_down_quant;
    plan.thp_align      = true;
    plan.flash_attn     = resolved_fa;
    plan.parallel_decoding = true;
    plan.n_parallel     = (req.n_parallel < 0) ? 4 : req.n_parallel;
    plan.cont_batching  = true;

    // Preserve explicit `--spec-type none` or explicit drafter path
    plan.drafter_path       = req.explicit_drafter_path;
    plan.drafter_gpu_layers = req.drafter_gpu_layers;
    plan.moe_3tier          = req.moe_3tier;
    plan.moe_2q             = req.moe_2q;
    plan.sched_async_cpu    = req.sched_async_cpu;
    plan.moe_cache_slots    = req.moe_cache_slots;
    plan.moe_cache_size     = req.moe_cache_size;
    plan.moe_warm_ram_mb    = req.moe_warm_ram_mb;
    plan.cache_ram_mib      = req.cache_ram_mib;
    plan.n_ubatch           = req.n_ubatch;
    plan.prefill_chunk_size = req.prefill_chunk_size;
    plan.chunked_prefill    = req.chunked_prefill;
    plan.turbo_mma          = req.turbo_mma;
    plan.turboquant_varn    = req.turboquant_varn;
    plan.asym_prefetch      = req.asym_prefetch;
    plan.kva_prefill        = req.kva_prefill;

    auto resolve_dense_offload = [&](int32_t opt_layers) -> int32_t {
        if (opt_layers < 0) {
            return std::max<int32_t>(99, (int32_t) total_blocks + 1);
        }
        if (opt_layers > 0) {
            return opt_layers;
        }
        return 0;
    };

    // Probe Linux MemAvailable once for plan visibility & host feasibility budgeting
    uint64_t avail_ram_mb = 0;
    if (req.override_avail_ram_mb >= 0) {
        avail_ram_mb = (uint64_t) req.override_avail_ram_mb;
    } else {
#if defined(__linux__)
        if (FILE * fmem = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), fmem)) {
                uint64_t kb = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", (unsigned long long *) &kb) == 1) {
                    avail_ram_mb = kb / 1024ULL;
                    break;
                }
            }
            std::fclose(fmem);
        }
#endif
    }
    plan.host_avail_ram_mb = avail_ram_mb;

    bool moe_full_fit = false;
    int32_t selected_moe_ubatch = (plan.prefill_chunk_size > 0) ? plan.prefill_chunk_size : 512;
    if (plan.is_moe) {
        plan.moe_routed_experts_mb = bytes_to_mib_ceil(desc.total_expert_bytes(true));
        const size_t total_free_vram = gpu_free_vram_b;
        const int64_t model_mb = bytes_to_mib_ceil(gpu_model_bytes);
        const int64_t compute_vmm_mb = base_budget.compute_load_mb + base_budget.compute_lazy_vmm_mb;
        const DriverVramProjection full_moe_proj = project_driver_vram_for_layers(
            desc, gpu_model_bytes, static_cast<uint32_t>(plan.n_ctx_eval),
            kv_policy.ggml_k, kv_policy.ggml_v, static_cast<int32_t>(total_blocks + 1), false, base_budget, resolved_fa);
        const bool fits_in_vram = (safe_vram_cap_mb > 0 && gpu_model_bytes > 0 &&
                                   full_moe_proj.total_driver_mb <= safe_vram_cap_mb);

        if (fits_in_vram && plan.moe_cache_size == 0 && plan.moe_cache_slots <= 0) {
            // MoE Full-Fit: 100% GPU offload; disable Tier 2/3 paging, hot-pack, and warm pool
            moe_full_fit              = true;
            plan.gpu_layers           = 99;
            plan.moe_cpu_override     = false;
            plan.moe_3tier            = false;
            plan.moe_2q               = req.moe_2q_user_set ? req.moe_2q : false;
            plan.moe_cache_slots      = 0;
            plan.moe_cache_size       = 0;
            plan.moe_warm_ram_mb      = 0;
            plan.cache_ram_mib        = 0;
            plan.sched_async_cpu      = req.sched_async_cpu_user_set ? req.sched_async_cpu : false;
            plan.asym_prefetch        = req.asym_prefetch_user_set ? req.asym_prefetch : false;
            plan.moe_prefetch_threads = 0;
            assign_projection(full_moe_proj);
        } else {
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
            if (!req.moe_warm_ram_mb_user_set) {
                int64_t total_host_ram_mb = ((int64_t) sysconf(_SC_PHYS_PAGES) * (int64_t) sysconf(_SC_PAGE_SIZE)) / (1024 * 1024);
                if (total_host_ram_mb >= 22000 && plan.moe_warm_ram_mb <= 14336) {
                    plan.moe_warm_ram_mb = 14336;
                }
                if (plan.moe_warm_ram_mb > 16552) {
                    plan.moe_warm_ram_mb = 16384;
                }
            }
            // Dynamic host budget: min(configured_guard, MemAvailable - reserve) unless user explicitly pinned warm RAM
            if (avail_ram_mb > 0 && plan.moe_warm_ram_mb > 0) {
                const uint64_t host_kv_recr_mb = kv_policy.long_ctx_host_placement ? (uint64_t) kv_planned_mb : 0ULL;
                const int64_t  non_expert_blk_mb = bytes_to_mib_ceil(desc.total_non_expert_layer_bytes(true));
                const int64_t  avail_trunk_vram_mb = std::max<int64_t>(0,
                    safe_vram_cap_mb - kv_planned_mb - compute_vmm_mb - base_budget.driver_overhead_mb - base_budget.extra_reserved_mb);
                const uint64_t trunk_overflow_mb = (non_expert_blk_mb > avail_trunk_vram_mb)
                    ? (uint64_t) (non_expert_blk_mb - avail_trunk_vram_mb)
                    : 0ULL;
                const uint64_t resident_extra_mb = host_kv_recr_mb + trunk_overflow_mb;

                const HostBudgetEvaluation host_eval = evaluate_host_ram_budget(
                    (uint64_t) plan.moe_warm_ram_mb, avail_ram_mb, plan.projected_lazy_table_mb, resident_extra_mb);
                plan.host_ram_feasible          = host_eval.feasible;
                plan.host_ram_thrashing_warning = host_eval.thrashing_warning;
                if (!req.moe_warm_ram_mb_user_set) {
                    plan.moe_warm_ram_mb = (int32_t) host_eval.effective_cap_mb;
                }
                if (!host_eval.feasible) {
                    plan.host_ram_reason = "NO-GO: resident host requirement (" +
                        std::to_string(host_eval.min_resident_mb) + " MiB: reserve + viable pool + host KV/weights) exceeds MemAvailable (" +
                        std::to_string(avail_ram_mb) + " MiB)";
                    LOG_WRN("🥪 [Sandwich Auto-Dispatch] %s\n", plan.host_ram_reason.c_str());
                } else if (host_eval.thrashing_warning) {
                    plan.host_ram_warning = "WARN: sparse lazy table (" +
                        std::to_string(plan.projected_lazy_table_mb) + " MiB) exceeds post-pool OS page cache (" +
                        std::to_string(host_eval.page_cache_mb) + " MiB); Tier-2 pool reduced to " +
                        std::to_string(host_eval.effective_cap_mb) + " MiB (reserve " +
                        std::to_string(host_eval.total_reserve_mb) + " MiB) — expect NVMe demand-paging thrashing (GO)";
                    LOG_WRN("🥪 [Sandwich Auto-Dispatch] %s\n", plan.host_ram_warning.c_str());
                }
            }
            if (plan.moe_routed_experts_mb > 0 && plan.moe_warm_ram_mb > 0) {
                plan.moe_expert_coverage_pct = std::min(
                    100.0, 100.0 * static_cast<double>(plan.moe_warm_ram_mb) / static_cast<double>(plan.moe_routed_experts_mb));
            }
#endif
            plan.gpu_layers       = 99;
            plan.moe_cpu_override = true;

            const size_t free_vram_mib = total_free_vram / (1024 * 1024);
            const bool has_compute_override =
                (req.override_compute_load_mb >= 0 || req.override_compute_lazy_vmm_mb >= 0);
            const AnalyticComputeVramModel compute_model = estimate_analytic_compute_vram(desc);
            const int64_t eff_ubatch_ceiling_mb = (safe_vram_cap_mb > ANALYTIC_UBATCH_SAFETY_MARGIN_MB)
                ? (safe_vram_cap_mb - ANALYTIC_UBATCH_SAFETY_MARGIN_MB)
                : safe_vram_cap_mb;
            int64_t est_backbone_mb = 0;
            selected_moe_ubatch = (plan.prefill_chunk_size > 0) ? plan.prefill_chunk_size : 64;
            int64_t selected_compute_mb = has_compute_override
                ? compute_vmm_mb
                : compute_model.compute_mb_ceil(selected_moe_ubatch);

            if (plan.moe_3tier) {
                plan.moe_cache_slots = 0;
                const uint64_t non_exp_layer_bytes = desc.total_non_expert_layer_bytes(true);
                const uint64_t non_embd_global_bytes = (desc.total_global_weight_bytes > desc.total_token_embd_bytes)
                    ? (desc.total_global_weight_bytes - desc.total_token_embd_bytes)
                    : 0ULL;
                if (desc.has_tensor_inventory && non_exp_layer_bytes >= 16ULL * 1024ULL * 1024ULL) {
                    // Exact GPU-resident trunk + non-embedding global head/norms from GGUF inventory.
                    est_backbone_mb = bytes_to_mib_ceil(non_exp_layer_bytes + non_embd_global_bytes);
                } else {
                    const double backbone_frac = (plan.expert_count >= 256) ? 0.06 : ((plan.expert_count >= 64) ? 0.16 : 0.22);
                    est_backbone_mb = std::max<int64_t>(600, (int64_t) ((double) model_mb * backbone_frac));
                }
                if (plan.moe_cache_size == 0) {
                    if (plan.prefill_chunk_size > 0) {
                        selected_moe_ubatch = plan.prefill_chunk_size;
                        selected_compute_mb = has_compute_override
                            ? compute_vmm_mb
                            : compute_model.compute_mb_ceil(selected_moe_ubatch);
                        int64_t slab_mb = safe_vram_cap_mb - est_backbone_mb - kv_planned_mb - selected_compute_mb - base_budget.driver_overhead_mb - base_budget.extra_reserved_mb;
                        slab_mb = std::max<int64_t>(1024, std::min<int64_t>(slab_mb, 5600));
                        slab_mb = (slab_mb / 64) * 64;
                        plan.moe_cache_size = (size_t) slab_mb * 1024ULL * 1024ULL;
                    } else {
                        // Select largest n_ubatch in {512, 256, 128, 64} + 64-MiB aligned Tier-1 slab
                        // whose projected Conv(b) fits eff_ubatch_ceiling_mb (safe_vram_cap_mb - 64 MiB margin).
                        bool found = false;
                        for (const int32_t cand_ub : { 512, 256, 128, 64 }) {
                            const int64_t cand_compute_mb = has_compute_override
                                ? compute_vmm_mb
                                : compute_model.compute_mb_ceil(cand_ub);
                            const int64_t raw_slab_mb =
                                eff_ubatch_ceiling_mb - est_backbone_mb - kv_planned_mb - cand_compute_mb - base_budget.driver_overhead_mb - base_budget.extra_reserved_mb;
                            if (raw_slab_mb >= 1024) {
                                const int64_t slab_mb = (std::min<int64_t>(raw_slab_mb, 5600) / 64) * 64;
                                selected_moe_ubatch = cand_ub;
                                selected_compute_mb = cand_compute_mb;
                                plan.moe_cache_size = (size_t) slab_mb * 1024ULL * 1024ULL;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            selected_moe_ubatch = 64;
                            selected_compute_mb = has_compute_override
                                ? compute_vmm_mb
                                : compute_model.compute_mb_ceil(64);
                            plan.moe_cache_size = 1024ULL * 1024ULL * 1024ULL;
                        }
                    }
                } else if (plan.prefill_chunk_size == 0) {
                    const int64_t fixed_slab_mb = static_cast<int64_t>(plan.moe_cache_size / (1024ULL * 1024ULL));
                    selected_moe_ubatch = 64;
                    selected_compute_mb = has_compute_override
                        ? compute_vmm_mb
                        : compute_model.compute_mb_ceil(64);
                    for (const int32_t cand_ub : { 512, 256, 128, 64 }) {
                        const int64_t cand_compute_mb = has_compute_override
                            ? compute_vmm_mb
                            : compute_model.compute_mb_ceil(cand_ub);
                        if (est_backbone_mb + fixed_slab_mb + kv_planned_mb + cand_compute_mb + base_budget.driver_overhead_mb + base_budget.extra_reserved_mb <= eff_ubatch_ceiling_mb) {
                            selected_moe_ubatch = cand_ub;
                            selected_compute_mb = cand_compute_mb;
                            break;
                        }
                    }
                }
            } else if (plan.moe_cache_slots <= 0 && plan.moe_cache_size == 0) {
                if (plan.expert_count >= 256) {
                    plan.moe_cache_slots = (free_vram_mib > 6000) ? 24 : 16;
                } else if (plan.expert_count >= 64) {
                    plan.moe_cache_slots = 36;
                } else {
                    plan.moe_cache_slots = std::min<int32_t>(32, (int32_t) plan.expert_count);
                }
                plan.moe_cache_size = 0;
            } else if (plan.moe_cache_slots > 0) {
                plan.moe_cache_size = 0;
            } else {
                if (free_vram_mib > 2000)      plan.moe_cache_size = (free_vram_mib - 800) * 1024 * 1024;
                else if (free_vram_mib > 1000) plan.moe_cache_size = (free_vram_mib - 500) * 1024 * 1024;
                else if (free_vram_mib > 400)  plan.moe_cache_size = (free_vram_mib - 200) * 1024 * 1024;
                else                           plan.moe_cache_size = 512ULL * 1024 * 1024;
            }

            if (!plan.moe_3tier && plan.prefill_chunk_size == 0) {
                const int64_t fixed_slab_mb = static_cast<int64_t>(plan.moe_cache_size / (1024ULL * 1024ULL));
                selected_moe_ubatch = 64;
                selected_compute_mb = has_compute_override
                    ? compute_vmm_mb
                    : compute_model.compute_mb_ceil(64);
                for (const int32_t cand_ub : { 512, 256, 128, 64 }) {
                    const int64_t cand_compute_mb = has_compute_override
                        ? compute_vmm_mb
                        : compute_model.compute_mb_ceil(cand_ub);
                    if (safe_vram_cap_mb <= 0 ||
                        fixed_slab_mb + kv_planned_mb + cand_compute_mb + base_budget.driver_overhead_mb <= eff_ubatch_ceiling_mb) {
                        selected_moe_ubatch = cand_ub;
                        selected_compute_mb = cand_compute_mb;
                        break;
                    }
                }
            }

            const int64_t slab_cache_mb = static_cast<int64_t>(plan.moe_cache_size / (1024ULL * 1024ULL));
            DriverVramProjection tier_proj;
            tier_proj.weights_mb         = est_backbone_mb + slab_cache_mb;
            tier_proj.device_kv_mb       = kv_planned_mb;
            tier_proj.compute_load_mb    = base_budget.compute_load_mb;
            tier_proj.compute_vmm_mb     = selected_compute_mb;
            tier_proj.driver_overhead_mb = base_budget.driver_overhead_mb;
            tier_proj.total_driver_mb    = tier_proj.weights_mb + tier_proj.device_kv_mb + selected_compute_mb + base_budget.driver_overhead_mb + base_budget.extra_reserved_mb;
            assign_projection(tier_proj);

            plan.moe_2q          = req.moe_2q_user_set ? req.moe_2q : true;
            plan.moe_3tier       = true;
            plan.sched_async_cpu = req.sched_async_cpu_user_set ? req.sched_async_cpu : true;
            if (plan.cache_ram_mib <= 0) {
                plan.cache_ram_mib = 6144;
            }
            plan.moe_prefetch_threads = 4;
        }

        plan.no_kv_offload = kv_policy.long_ctx_host_placement;
        plan.kv_type_k     = kv_policy.type_k;
        plan.kv_type_v     = kv_policy.type_v;

        if (plan.drafter_path.empty() && !req.explicit_non_model_spec && !req.native_mtp) {
            plan.drafter_path = find_compatible_drafter(req.model.path, desc);
        }
        if (!plan.drafter_path.empty()) {
            const ModelCapabilityDescriptor draft_desc = ModelCapabilityDescriptor::from_gguf(plan.drafter_path);
            const bool is_mtp = (draft_desc.n_layer_nextn > 0);
            plan.spec_type          = "draft";
            plan.spec_n_max         = is_mtp ? 1 : 6;
            plan.spec_p_min         = 0.75f;
            plan.drafter_kv_type    = plan.flash_attn ? "turbo4" : "f16";
            if (plan.drafter_gpu_layers < 0) {
                plan.drafter_gpu_layers = (plan.gpu_total_vram_mb >= 6000) ? 99 : 0;
            }
        } else if (req.native_mtp) {
            plan.spec_type = "draft-mtp";
        }
    } else {
        // DENSE TRANSFORMER
        plan.moe_cache_size = 0;
        plan.moe_prefetch_threads = 0;

        bool route_kv_to_host = kv_policy.long_ctx_host_placement;

        if (plan.drafter_path.empty() && !req.explicit_non_model_spec && !req.native_mtp) {
            plan.drafter_path = find_compatible_drafter(req.model.path, desc);
        }

        if (!plan.drafter_path.empty()) {
            const ModelCapabilityDescriptor draft_desc = ModelCapabilityDescriptor::from_gguf(plan.drafter_path);
            const bool is_dflash    = (draft_desc.architecture == "dflash");
            const bool is_mtp       = (draft_desc.n_layer_nextn > 0);
            const bool is_assistant = draft_desc.drafter_shares_kv || (draft_desc.valid && !is_dflash && !is_mtp);

            const int64_t drafter_mb = (draft_desc.total_model_bytes > 0)
                ? bytes_to_mib_ceil(draft_desc.total_model_bytes)
                : 600;
            // When -ngld 0 keeps drafter weights on CPU, reserve only CUDA0 compute scratch
            // (measured on 5L/5120 Qwen3.8-27B-DFlash2-Q8_0: -ngl 34 peaks at 7,181.24 MiB;
            // -ngl 36 aborts in cublasCreate_v2 -> ~1,024 MiB reserve avoids OOM without
            // reserving the full 2,030+ MiB CPU-resident drafter weights).
            const int64_t drafter_headroom_mb = (req.drafter_gpu_layers == 0)
                ? (is_dflash ? 1024 : (is_assistant ? 350 : 450))
                : (drafter_mb + (is_dflash ? 650 : (is_assistant ? 350 : 450)));

            DriverVramBudgetParams draft_budget = base_budget;
            draft_budget.extra_reserved_mb = drafter_headroom_mb;

            const int32_t opt_layers = calculate_optimal_layers(
                desc, gpu_model_bytes, static_cast<uint32_t>(plan.n_ctx_eval),
                kv_policy.ggml_k, kv_policy.ggml_v, route_kv_to_host, safe_vram_cap_mb, draft_budget, resolved_fa);
            const int32_t target_gpu_layers = resolve_dense_offload(opt_layers);
            const bool predict_asymmetric_split = (target_gpu_layers == 0);

            if (predict_asymmetric_split) {
                route_kv_to_host = false;
                plan.use_split_kv = true;
            }
            const DriverVramProjection chosen_proj = project_driver_vram_for_layers(
                desc, gpu_model_bytes, static_cast<uint32_t>(plan.n_ctx_eval),
                kv_policy.ggml_k, kv_policy.ggml_v, target_gpu_layers, route_kv_to_host, draft_budget, resolved_fa);
            assign_projection(chosen_proj);

            plan.gpu_layers         = target_gpu_layers;
            plan.no_kv_offload      = route_kv_to_host;
            plan.kv_type_k          = kv_policy.type_k;
            plan.kv_type_v          = kv_policy.type_v;
            if (plan.drafter_gpu_layers < 0) {
                plan.drafter_gpu_layers = (chosen_proj.total_driver_mb <= safe_vram_cap_mb) ? 99 : 0;
            }
            plan.spec_type          = "draft";
            plan.spec_n_max         = 5;
            plan.spec_p_min         = 0.75f;
            plan.spec_tree          = true;
            plan.drafter_kv_type    = (is_assistant || !plan.flash_attn) ? "f16" : "turbo4";
            plan.early_exit_thresh  = predict_asymmetric_split ? 0.0f : 0.92f;
        } else {
            const int32_t opt_layers = calculate_optimal_layers(
                desc, gpu_model_bytes, static_cast<uint32_t>(plan.n_ctx_eval),
                kv_policy.ggml_k, kv_policy.ggml_v, route_kv_to_host, safe_vram_cap_mb, base_budget, resolved_fa);
            const int32_t target_gpu_layers = resolve_dense_offload(opt_layers);
            const bool push_to_ram = (target_gpu_layers == 0);

            if (push_to_ram) {
                route_kv_to_host = false;
                plan.use_split_kv = true;
            }
            const DriverVramProjection chosen_proj = project_driver_vram_for_layers(
                desc, gpu_model_bytes, static_cast<uint32_t>(plan.n_ctx_eval),
                kv_policy.ggml_k, kv_policy.ggml_v, target_gpu_layers, route_kv_to_host, base_budget, resolved_fa);
            assign_projection(chosen_proj);

            plan.gpu_layers    = target_gpu_layers;
            plan.no_kv_offload = route_kv_to_host;
            plan.kv_type_k     = kv_policy.type_k;
            plan.kv_type_v     = kv_policy.type_v;
            if (req.native_mtp) {
                plan.spec_type  = "draft-mtp";
            } else if (!req.explicit_non_model_spec) {
                plan.spec_type  = "ngram-simple";
                plan.spec_n_max = 5;
            } else {
                plan.spec_type  = "none";
            }
        }
    }

    // 5. Shared post-branch pipeline & defensive guards
    if (plan.use_split_kv || (!plan.is_moe && plan.gpu_layers == 0)) {
        plan.use_split_kv        = true;
        plan.no_kv_offload       = false;
        plan.spec_pipe           = true;
        plan.logits_topk_default = (req.logits_topk <= 0);
    }

    if (req.flash_attn_native_quants_user_set) {
        plan.flash_attn_native_quants = req.flash_attn_native_quants;
    } else if (gpu_free_vram_b > 0 && plan.flash_attn) {
        plan.flash_attn_native_quants = true;
    } else {
        plan.flash_attn_native_quants = false;
    }

    if (!plan.flash_attn || (!is_turbo_kv_name(plan.kv_type_k) && !is_turbo_kv_name(plan.kv_type_v))) {
        plan.turboquant_varn = false;
        plan.turbo_mma       = false;
    } else if (req.turboquant_varn_user_set) {
        plan.turboquant_varn = req.turboquant_varn;
    } else if (gpu_free_vram_b > 0) {
        plan.turboquant_varn = true;
    }

    if (plan.chunked_prefill || plan.n_ctx_eval >= 32768 || (plan.is_moe && !moe_full_fit)) {
        plan.chunked_prefill = true;
        if (plan.prefill_chunk_size > 0) {
            plan.n_ubatch = plan.prefill_chunk_size;
        } else if (plan.is_moe && !moe_full_fit) {
            plan.n_ubatch = selected_moe_ubatch;
            plan.prefill_chunk_size = plan.n_ubatch;
        } else {
            const AnalyticComputeVramModel dense_compute = estimate_analytic_compute_vram(desc);
            const int64_t eff_ceiling = (safe_vram_cap_mb > ANALYTIC_UBATCH_SAFETY_MARGIN_MB)
                ? (safe_vram_cap_mb - ANALYTIC_UBATCH_SAFETY_MARGIN_MB)
                : safe_vram_cap_mb;
            int32_t chosen_ub = 64;
            for (const int32_t cand_ub : { 512, 256, 128, 64 }) {
                const int64_t cand_proj =
                    plan.projected_weights_vram_mb + plan.projected_device_kv_vram_mb +
                    dense_compute.compute_mb_ceil(cand_ub) + plan.projected_driver_overhead_mb +
                    base_budget.extra_reserved_mb;
                if (safe_vram_cap_mb <= 0 || cand_proj <= eff_ceiling) {
                    chosen_ub = cand_ub;
                    break;
                }
            }
            plan.n_ubatch = chosen_ub;
        }
    } else if (plan.n_ubatch > 512 || plan.n_ubatch <= 0) {
        plan.n_ubatch = 512;
    }

    if (req.kva_prefill_user_set) {
        plan.kva_prefill = req.kva_prefill;
    } else if (plan.kva_prefill || (plan.n_ctx_eval >= 32768 && (plan.is_moe || plan.is_mla))) {
        plan.kva_prefill = true;
    }

    if (req.asym_prefetch_user_set) {
        plan.asym_prefetch = req.asym_prefetch;
    } else if (plan.asym_prefetch || (plan.is_moe && !moe_full_fit && plan.expert_count >= 256)) {
        plan.asym_prefetch = true;
    }

    if (plan.turbo_mma && (plan.kv_type_k == "turbo4" || plan.kv_type_k == "turbo3" || plan.kv_type_k == "turbo2") && plan.head_dim >= 256) {
        plan.turbo_mma = false;
    }

    if (plan.drafter_gpu_layers >= 99 && plan.gpu_total_vram_mb < 6000) {
        plan.drafter_gpu_layers = 0;
    }

    if (!req.moe_warm_ram_mb_user_set && plan.moe_warm_ram_mb > 16552) {
        plan.moe_warm_ram_mb = 16384;
    }

    if (plan.moe_cache_slots > 0 && plan.moe_cache_size > 0) {
        plan.moe_cache_size = 0;
    }

    plan.valid = true;
    return plan;
}

} // namespace dispatch
} // namespace sandwich
