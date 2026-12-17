#include "model_descriptor.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <regex>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace sandwich {
namespace dispatch {

namespace {

struct GgufDeleter {
    void operator()(struct gguf_context * ctx) const noexcept {
        if (ctx != nullptr) {
            gguf_free(ctx);
        }
    }
};
using GgufPtr = std::unique_ptr<struct gguf_context, GgufDeleter>;

std::string upper_type_name(ggml_type t) {
    const char * raw = ggml_type_name(t);
    if (raw == nullptr || raw[0] == '\0') {
        return "UNKNOWN";
    }
    std::string out(raw);
    for (char & c : out) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return out;
}

int64_t get_kv_i64(const struct gguf_context * ctx, int64_t key_id) {
    if (ctx == nullptr || key_id < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(ctx, key_id)) {
        case GGUF_TYPE_UINT8:  return static_cast<int64_t>(gguf_get_val_u8(ctx, key_id));
        case GGUF_TYPE_INT8:   return static_cast<int64_t>(gguf_get_val_i8(ctx, key_id));
        case GGUF_TYPE_UINT16: return static_cast<int64_t>(gguf_get_val_u16(ctx, key_id));
        case GGUF_TYPE_INT16:  return static_cast<int64_t>(gguf_get_val_i16(ctx, key_id));
        case GGUF_TYPE_UINT32: return static_cast<int64_t>(gguf_get_val_u32(ctx, key_id));
        case GGUF_TYPE_INT32:  return static_cast<int64_t>(gguf_get_val_i32(ctx, key_id));
        case GGUF_TYPE_UINT64: return static_cast<int64_t>(gguf_get_val_u64(ctx, key_id));
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(ctx, key_id);
        case GGUF_TYPE_BOOL:   return gguf_get_val_bool(ctx, key_id) ? 1 : 0;
        default:               return 0;
    }
}

int64_t find_kv_i64(const struct gguf_context * ctx, const std::string & key, int64_t fallback = 0) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    return id >= 0 ? get_kv_i64(ctx, id) : fallback;
}

bool find_kv_bool(const struct gguf_context * ctx, const std::string & key, bool fallback) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return fallback;
    }
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_BOOL) {
        return gguf_get_val_bool(ctx, id);
    }
    return get_kv_i64(ctx, id) != 0;
}

std::string find_kv_str(const struct gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return "";
    }
    const char * s = gguf_get_val_str(ctx, id);
    return s != nullptr ? std::string(s) : "";
}

bool read_kv_u32_or_arr(
    const struct gguf_context * ctx,
    const std::string & key,
    uint32_t n_layers,
    std::vector<uint32_t> & out) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || n_layers == 0) {
        return false;
    }
    const enum gguf_type kt = gguf_get_kv_type(ctx, id);
    if (kt != GGUF_TYPE_ARRAY) {
        const uint32_t v = static_cast<uint32_t>(std::max<int64_t>(0, get_kv_i64(ctx, id)));
        out.assign(n_layers, v);
        return true;
    }
    const size_t n = gguf_get_arr_n(ctx, id);
    const void * raw = gguf_get_arr_data(ctx, id);
    if (raw == nullptr || n == 0) {
        return false;
    }
    const enum gguf_type et = gguf_get_arr_type(ctx, id);
    out.assign(n_layers, 0);
    const size_t count = std::min<size_t>(n, n_layers);
    for (size_t i = 0; i < count; ++i) {
        switch (et) {
            case GGUF_TYPE_BOOL:   out[i] = static_cast<const int8_t *>(raw)[i] ? 1u : 0u; break;
            case GGUF_TYPE_UINT8:  out[i] = static_cast<const uint8_t *>(raw)[i]; break;
            case GGUF_TYPE_INT8:   out[i] = static_cast<uint32_t>(std::max<int8_t>(0, static_cast<const int8_t *>(raw)[i])); break;
            case GGUF_TYPE_UINT16: out[i] = static_cast<const uint16_t *>(raw)[i]; break;
            case GGUF_TYPE_INT16:  out[i] = static_cast<uint32_t>(std::max<int16_t>(0, static_cast<const int16_t *>(raw)[i])); break;
            case GGUF_TYPE_UINT32: out[i] = static_cast<const uint32_t *>(raw)[i]; break;
            case GGUF_TYPE_INT32:  out[i] = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<const int32_t *>(raw)[i])); break;
            case GGUF_TYPE_UINT64: out[i] = static_cast<uint32_t>(static_cast<const uint64_t *>(raw)[i]); break;
            case GGUF_TYPE_INT64:  out[i] = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<const int64_t *>(raw)[i])); break;
            default: break;
        }
    }
    return true;
}

bool read_kv_u32_vec(
    const struct gguf_context * ctx,
    const std::string & key,
    std::vector<uint32_t> & out) {
    out.clear();
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return false;
    }
    const size_t n = gguf_get_arr_n(ctx, id);
    const void * raw = gguf_get_arr_data(ctx, id);
    if (raw == nullptr || n == 0) {
        return false;
    }
    const enum gguf_type et = gguf_get_arr_type(ctx, id);
    out.resize(n, 0);
    for (size_t i = 0; i < n; ++i) {
        switch (et) {
            case GGUF_TYPE_UINT32: out[i] = static_cast<const uint32_t *>(raw)[i]; break;
            case GGUF_TYPE_INT32:  out[i] = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<const int32_t *>(raw)[i])); break;
            case GGUF_TYPE_UINT64: out[i] = static_cast<uint32_t>(static_cast<const uint64_t *>(raw)[i]); break;
            case GGUF_TYPE_INT64:  out[i] = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<const int64_t *>(raw)[i])); break;
            default: break;
        }
    }
    return true;
}

uint64_t compute_gguf_vocab_hash(const struct gguf_context * ctx, int64_t tokens_id) {
    if (ctx == nullptr || tokens_id < 0) {
        return 0;
    }
    const size_t n = gguf_get_arr_n(ctx, tokens_id);
    if (n == 0) {
        return 0;
    }
    uint64_t h = 14695981039346656037ULL ^ n;
    auto feed = [&](size_t idx) {
        const char * s = gguf_get_arr_str(ctx, tokens_id, idx);
        if (s != nullptr) {
            for (const unsigned char * p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
                h ^= *p;
                h *= 1099511628211ULL;
            }
        }
        h ^= 0xff;
        h *= 1099511628211ULL;
    };
    const size_t head_n = std::min<size_t>(n, 512);
    for (size_t i = 0; i < head_n; ++i) {
        feed(i);
    }
    const size_t tail_beg = std::max<size_t>(head_n, (n > 64) ? (n - 64) : head_n);
    for (size_t i = tail_beg; i < n; ++i) {
        feed(i);
    }
    return h;
}

struct RoleQuantAccum {
    std::map<ggml_type, uint64_t> bytes_by_type;
    void add(ggml_type t, uint64_t bytes) {
        bytes_by_type[t] += std::max<uint64_t>(1, bytes);
    }
    std::string dominant() const {
        if (bytes_by_type.empty()) {
            return "UNKNOWN";
        }
        ggml_type best_t = GGML_TYPE_F32;
        uint64_t  best_b = 0;
        for (const auto & [t, b] : bytes_by_type) {
            if (b > best_b) {
                best_b = b;
                best_t = t;
            }
        }
        return upper_type_name(best_t);
    }
};

struct TensorScanAccum {
    RoleQuantAccum attention;
    RoleQuantAccum router_gates;
    RoleQuantAccum shared_experts;
    RoleQuantAccum routed_experts;
    RoleQuantAccum routed_experts_down;
    RoleQuantAccum lazy_lookup_tables;
    RoleQuantAccum all_matrix_weights;
};

bool starts_with(const std::string & s, const char * prefix) {
    const size_t len = std::strlen(prefix);
    return s.size() >= len && s.compare(0, len, prefix) == 0;
}

// Sparse CPU-only lookup tables (e.g. per_layer_token_embd.weight / Engram PLE tables)
// are mapped lazily and gathered via ggml_get_rows, so they never enter GPU weights.
bool is_sparse_lazy_lookup_table(const std::string & name) {
    return name == "per_layer_token_embd.weight" ||
           name == "per_layer_token_embd" ||
           starts_with(name, "per_layer_token_embd.") ||
           starts_with(name, "per_layer_tok_embd.") ||
           starts_with(name, "engram_embd.") ||
           starts_with(name, "engram_table.");
}

bool parse_blk_tensor(const std::string & name, uint32_t & out_layer, std::string & out_suffix) {
    if (!starts_with(name, "blk.")) {
        return false;
    }
    size_t pos = 4;
    if (pos >= name.size() || !std::isdigit(static_cast<unsigned char>(name[pos]))) {
        return false;
    }
    uint64_t idx = 0;
    while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos]))) {
        idx = idx * 10 + static_cast<uint64_t>(name[pos] - '0');
        ++pos;
    }
    if (pos >= name.size() || name[pos] != '.') {
        return false;
    }
    out_layer  = static_cast<uint32_t>(idx);
    out_suffix = name.substr(pos + 1);
    return true;
}

std::vector<std::string> discover_split_shards(
    const struct gguf_context * primary_ctx,
    const std::string & primary_path,
    const std::string & external_engram_path = "") {
    std::vector<std::string> shards;
    if (primary_path.empty()) {
        return shards;
    }
    shards.push_back(primary_path);
    const int64_t sc = find_kv_i64(primary_ctx, "split.count", 1);
    if (sc > 1) {
        static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
        std::smatch m;
        if (std::regex_match(primary_path, m, split_re)) {
            const std::string prefix = m[1].str();
            const int total = static_cast<int>(sc);
            for (int i = 0; i < total; ++i) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i + 1, total);
                const std::string cand = prefix + buf;
                if (cand == primary_path) {
                    continue;
                }
                std::error_code ec;
                if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
                    shards.push_back(cand);
                }
            }
        }
    }

    if (!external_engram_path.empty()) {
        std::error_code ec;
        if (fs::exists(external_engram_path, ec) && fs::is_regular_file(external_engram_path, ec)) {
            const bool already_present = std::any_of(shards.begin(), shards.end(), [&](const std::string & s) {
                std::error_code eq_ec;
                return s == external_engram_path || fs::equivalent(s, external_engram_path, eq_ec);
            });
            if (!already_present) {
                shards.push_back(external_engram_path);
            }
        }
    }
    return shards;
}

void scan_gguf_tensors(
    const struct gguf_context * ctx,
    ModelCapabilityDescriptor & desc,
    TensorScanAccum & qacc) {
    if (ctx == nullptr) {
        return;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    if (n_tensors > 0) {
        desc.has_tensor_inventory = true;
    }

    for (int64_t tid = 0; tid < n_tensors; ++tid) {
        const char * raw_name = gguf_get_tensor_name(ctx, tid);
        if (raw_name == nullptr) {
            continue;
        }
        const std::string name(raw_name);
        const ggml_type   ttype = gguf_get_tensor_type(ctx, tid);
        const int64_t *   ne    = gguf_get_tensor_ne(ctx, tid);
        const uint64_t    bytes = gguf_get_tensor_size(ctx, tid);
        const bool        is_matrix = (ne != nullptr && ne[1] > 1);

        uint32_t    layer_idx = 0;
        std::string suffix;
        if (!parse_blk_tensor(name, layer_idx, suffix)) {
            if (is_sparse_lazy_lookup_table(name)) {
                desc.total_lazy_table_bytes += bytes;
                qacc.lazy_lookup_tables.add(ttype, bytes);
                continue;
            }
            desc.total_global_weight_bytes += bytes;
            if (name == "token_embd.weight") {
                desc.total_token_embd_bytes += bytes;
                desc.quant.embeddings = upper_type_name(ttype);
            } else if (name == "output.weight") {
                desc.quant.output = upper_type_name(ttype);
                desc.quant.output_tied = false;
            }
            if (is_matrix) {
                qacc.all_matrix_weights.add(ttype, bytes);
            }
            continue;
        }

        if (layer_idx >= desc.layers.size()) {
            desc.layers.resize(layer_idx + 1);
            for (uint32_t k = 0; k < desc.layers.size(); ++k) {
                desc.layers[k].layer_idx = k;
            }
        }
        LayerCapability & L = desc.layers[layer_idx];

        // 1. Attention projections
        const bool is_attn_proj =
            starts_with(suffix, "attn_q.") || starts_with(suffix, "attn_k.") ||
            starts_with(suffix, "attn_v.") || starts_with(suffix, "attn_qkv.") ||
            starts_with(suffix, "attn_output.") || starts_with(suffix, "attn_kv_a_mqa.") ||
            starts_with(suffix, "attn_kv_b.") || starts_with(suffix, "attn_k_b.") ||
            starts_with(suffix, "attn_v_b.") || starts_with(suffix, "attn_q_a.") ||
            starts_with(suffix, "attn_q_b.");
        const bool is_attn_misc =
            starts_with(suffix, "attn_norm") || starts_with(suffix, "attn_q_norm") ||
            starts_with(suffix, "attn_k_norm") || starts_with(suffix, "attn_kv_a_norm") ||
            starts_with(suffix, "attn_q_a_norm") || starts_with(suffix, "attn_gate.") ||
            starts_with(suffix, "attn_sinks") || starts_with(suffix, "post_attention_norm");

        if (is_attn_proj || is_attn_misc) {
            L.attn_weight_bytes += bytes;
            if (is_attn_proj) {
                L.has_attn_tensors = true;
            }
            if (starts_with(suffix, "attn_k.") || starts_with(suffix, "attn_output.") ||
                starts_with(suffix, "attn_kv_a_mqa.") || starts_with(suffix, "attn_kv_b.") ||
                starts_with(suffix, "attn_k_b.")) {
                L.has_attn_k_or_out = true;
            }
            if (starts_with(suffix, "attn_kv_a_mqa.") || starts_with(suffix, "attn_kv_b.") ||
                starts_with(suffix, "attn_k_b.") || starts_with(suffix, "attn_v_b.")) {
                L.has_mla_tensors = true;
                desc.has_mla_projections = true;
            }
            if (is_attn_proj && is_matrix) {
                qacc.attention.add(ttype, bytes);
                qacc.all_matrix_weights.add(ttype, bytes);
            }
            continue;
        }

        // 2. Recurrent / SSM / ShortConv tensors
        if (starts_with(suffix, "ssm_") || starts_with(suffix, "shortconv") ||
            starts_with(suffix, "rwkv") || starts_with(suffix, "wkv") ||
            starts_with(suffix, "kda")) {
            L.has_recurrent_tensors = true;
            L.recurrent_weight_bytes += bytes;
            if (is_matrix) {
                qacc.all_matrix_weights.add(ttype, bytes);
            }
            continue;
        }

        // 3. Indexer tensors (DSA / QSA)
        if (starts_with(suffix, "indexer")) {
            L.has_indexer_tensors = true;
            L.attn_weight_bytes += bytes;
            continue;
        }

        // 4. Router gates
        if (starts_with(suffix, "ffn_gate_inp") || starts_with(suffix, "exp_probs_b")) {
            L.dense_ffn_bytes += bytes;
            if (starts_with(suffix, "ffn_gate_inp.weight")) {
                qacc.router_gates.add(ttype, bytes);
            }
            continue;
        }

        // 5. Shared experts
        if (starts_with(suffix, "ffn_gate_shexp") || starts_with(suffix, "ffn_up_shexp") ||
            starts_with(suffix, "ffn_down_shexp") || starts_with(suffix, "ffn_gate_up_shexp")) {
            L.has_shared_expert = true;
            L.shared_expert_bytes += bytes;
            if (is_matrix) {
                qacc.shared_experts.add(ttype, bytes);
                qacc.all_matrix_weights.add(ttype, bytes);
            }
            continue;
        }

        // 6. Routed experts (packed 3D *_exps OR per-expert ffn_{gate,up,down}.<e>.weight)
        if (starts_with(suffix, "ffn_gate_exps") || starts_with(suffix, "ffn_up_exps") ||
            starts_with(suffix, "ffn_down_exps") || starts_with(suffix, "ffn_gate_up_exps")) {
            L.has_routed_experts = true;
            L.routed_expert_bytes += bytes;
            if (ne != nullptr && ne[2] > 0) {
                L.routed_expert_count = std::max<uint32_t>(L.routed_expert_count, static_cast<uint32_t>(ne[2]));
            }
            qacc.routed_experts.add(ttype, bytes);
            if (starts_with(suffix, "ffn_down_exps")) {
                qacc.routed_experts_down.add(ttype, bytes);
            }
            qacc.all_matrix_weights.add(ttype, bytes);
            continue;
        }

        // Split per-expert fallback naming: ffn_{gate,up,down}.<expert_idx>.weight
        if ((starts_with(suffix, "ffn_gate.") || starts_with(suffix, "ffn_up.") ||
             starts_with(suffix, "ffn_down.")) && suffix.size() > 9) {
            const size_t dot1 = suffix.find('.');
            const size_t dot2 = suffix.find('.', dot1 + 1);
            if (dot2 != std::string::npos && std::isdigit(static_cast<unsigned char>(suffix[dot1 + 1]))) {
                uint32_t exp_id = 0;
                bool ok_num = true;
                for (size_t p = dot1 + 1; p < dot2; ++p) {
                    if (!std::isdigit(static_cast<unsigned char>(suffix[p]))) {
                        ok_num = false;
                        break;
                    }
                    exp_id = exp_id * 10 + static_cast<uint32_t>(suffix[p] - '0');
                }
                if (ok_num) {
                    L.has_routed_experts = true;
                    L.routed_expert_bytes += bytes;
                    L.routed_expert_count = std::max<uint32_t>(L.routed_expert_count, exp_id + 1);
                    qacc.routed_experts.add(ttype, bytes);
                    if (starts_with(suffix, "ffn_down.")) {
                        qacc.routed_experts_down.add(ttype, bytes);
                    }
                    qacc.all_matrix_weights.add(ttype, bytes);
                    continue;
                }
            }
        }

        // 7. Dense FFN (and layer norms)
        if (starts_with(suffix, "ffn_gate.") || starts_with(suffix, "ffn_up.") ||
            starts_with(suffix, "ffn_down.") || starts_with(suffix, "ffn_gate_up.")) {
            L.has_dense_ffn = true;
            L.dense_ffn_bytes += bytes;
            if (is_matrix) {
                qacc.all_matrix_weights.add(ttype, bytes);
            }
            continue;
        }

        // Other per-layer weights (norms, hyper-connections, PLE weights, etc.)
        if (starts_with(suffix, "ple_")) {
            L.is_ple_recurrent = true;
        }
        L.attn_weight_bytes += bytes;
    }
}

uint32_t pad_up(uint32_t v, uint32_t align) noexcept {
    return (align == 0) ? v : (((v + align - 1u) / align) * align);
}

bool is_turbo_type(ggml_type t) noexcept {
    return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
}

uint64_t compute_subcache_bytes(
    const std::vector<const LayerCapability *> & layers,
    uint32_t  kv_size,
    uint32_t  n_stream,
    ggml_type type_k,
    ggml_type type_v,
    bool      v_trans,
    bool      attn_rot) noexcept {
    if (layers.empty() || kv_size == 0 || n_stream == 0) {
        return 0;
    }

    bool     any_mla = false;
    int32_t  head_k_all = 0;
    int32_t  head_v_all = 0;
    uint32_t max_v_gqa  = 0;
    uint32_t first_v_gqa = 0;
    bool     v_gqa_var = false;

    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerCapability * L = layers[i];
        if (L->is_mla) {
            any_mla = true;
        }
        if (head_k_all == 0) {
            head_k_all = static_cast<int32_t>(L->head_dim_k);
        } else if (head_k_all > 0 && head_k_all != static_cast<int32_t>(L->head_dim_k)) {
            head_k_all = -1;
        }
        if (!L->is_mla) {
            if (head_v_all == 0) {
                head_v_all = static_cast<int32_t>(L->head_dim_v);
            } else if (head_v_all > 0 && head_v_all != static_cast<int32_t>(L->head_dim_v)) {
                head_v_all = -1;
            }
            const uint32_t vgqa = L->n_head_kv * L->head_dim_v;
            if (i == 0) {
                first_v_gqa = vgqa;
            } else if (vgqa != first_v_gqa) {
                v_gqa_var = true;
            }
            max_v_gqa = std::max(max_v_gqa, vgqa);
        }
    }

    const bool k_is_turbo = is_turbo_type(type_k);
    const bool v_is_turbo = is_turbo_type(type_v);

    uint64_t total = 0;
    for (const LayerCapability * L : layers) {
        const uint32_t n_head_kv = L->n_head_kv;
        if (n_head_kv == 0 || L->head_dim_k == 0) {
            continue;
        }

        const uint32_t hd_k = (k_is_turbo && (L->head_dim_k % 128u != 0u)) ? pad_up(L->head_dim_k, 128u) : L->head_dim_k;
        const uint64_t k_elems = static_cast<uint64_t>(n_head_kv) * hd_k;
        total += static_cast<uint64_t>(ggml_row_size(type_k, static_cast<int64_t>(k_elems))) * kv_size * n_stream;

        if (!any_mla && L->head_dim_v > 0) {
            const uint32_t raw_v_gqa = (v_trans && v_gqa_var) ? max_v_gqa : (n_head_kv * L->head_dim_v);
            uint32_t eff_v_gqa = raw_v_gqa;
            if (v_is_turbo && (L->head_dim_v % 128u != 0u)) {
                const uint32_t v_heads = raw_v_gqa / L->head_dim_v;
                eff_v_gqa = v_heads * pad_up(L->head_dim_v, 128u);
            }
            total += static_cast<uint64_t>(ggml_row_size(type_v, static_cast<int64_t>(eff_v_gqa))) * kv_size * n_stream;
        }
    }

    // TurboQuant shared rotation matrices per llama_kv_cache instance: 2 x [128,128] F32 + [128] F32
    if (k_is_turbo || v_is_turbo) {
        total += (2ULL * 128ULL * 128ULL + 128ULL) * sizeof(float);
    }

    // Per-layer Hadamard rotation matrices in attn_rot_bufs (llama_kv_cache::init_rotation)
    if (attn_rot) {
        if (head_k_all > 0 && ggml_is_quantized(type_k) && (head_k_all % 64) == 0) {
            uint32_t n_rot_k = 64;
            while (head_k_all % static_cast<int32_t>(2 * n_rot_k) == 0) {
                n_rot_k *= 2;
            }
            total += static_cast<uint64_t>(layers.size()) * n_rot_k * n_rot_k * sizeof(float);
        }
        if (!any_mla && head_v_all > 0 && ggml_is_quantized(type_v) && (head_v_all % 64) == 0) {
            const uint32_t n_rot_v = 64;
            total += static_cast<uint64_t>(layers.size()) * n_rot_v * n_rot_v * sizeof(float);
        }
    }

    return total;
}

} // namespace

uint64_t LayerCapability::non_expert_weight_bytes() const noexcept {
    return attn_weight_bytes + recurrent_weight_bytes + shared_expert_bytes + dense_ffn_bytes;
}

uint64_t LayerCapability::total_weight_bytes() const noexcept {
    return non_expert_weight_bytes() + routed_expert_bytes;
}

ggml_type kv_type_from_string(const std::string & name) noexcept {
    std::string low = name;
    for (char & c : low) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (low == "f32" || low == "fp32") return GGML_TYPE_F32;
    if (low == "f16" || low == "fp16") return GGML_TYPE_F16;
    if (low == "bf16")                 return GGML_TYPE_BF16;
    if (low == "q8_0" || low == "q8")  return GGML_TYPE_Q8_0;
    if (low == "q4_0" || low == "q4")  return GGML_TYPE_Q4_0;
    if (low == "q4_1")                 return GGML_TYPE_Q4_1;
    if (low == "q5_0")                 return GGML_TYPE_Q5_0;
    if (low == "q5_1")                 return GGML_TYPE_Q5_1;
    if (low == "turbo2" || low == "turbo2_0") return GGML_TYPE_TURBO2_0;
    if (low == "turbo3" || low == "turbo3_0") return GGML_TYPE_TURBO3_0;
    if (low == "turbo4" || low == "turbo4_0") return GGML_TYPE_TURBO4_0;
    return GGML_TYPE_TURBO4_0;
}

const char * attention_kind_name(LayerAttentionKind k) noexcept {
    switch (k) {
        case LayerAttentionKind::FULL_KV:         return "full_kv";
        case LayerAttentionKind::SLIDING_WINDOW:  return "sliding_window";
        case LayerAttentionKind::RECURRENT_STATE: return "recurrent_state";
        case LayerAttentionKind::NONE:            return "none";
        case LayerAttentionKind::UNKNOWN:         return "UNKNOWN";
    }
    return "UNKNOWN";
}

LayerAttentionKind attention_kind_from_name(const std::string & s) noexcept {
    if (s == "full_kv")         return LayerAttentionKind::FULL_KV;
    if (s == "sliding_window")  return LayerAttentionKind::SLIDING_WINDOW;
    if (s == "recurrent_state") return LayerAttentionKind::RECURRENT_STATE;
    if (s == "none")            return LayerAttentionKind::NONE;
    return LayerAttentionKind::UNKNOWN;
}

const char * ffn_kind_name(LayerFfnKind k) noexcept {
    switch (k) {
        case LayerFfnKind::DENSE:   return "dense";
        case LayerFfnKind::MOE:     return "moe";
        case LayerFfnKind::NONE:    return "none";
        case LayerFfnKind::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

LayerFfnKind ffn_kind_from_name(const std::string & s) noexcept {
    if (s == "dense") return LayerFfnKind::DENSE;
    if (s == "moe")   return LayerFfnKind::MOE;
    if (s == "none")  return LayerFfnKind::NONE;
    return LayerFfnKind::UNKNOWN;
}

ModelCapabilityDescriptor ModelCapabilityDescriptor::from_gguf(
    const std::string & primary_path,
    const std::string & external_engram_path) {
    if (primary_path.empty()) {
        return ModelCapabilityDescriptor{};
    }
    std::error_code ec;
    if (!fs::exists(primary_path, ec) || !fs::is_regular_file(primary_path, ec)) {
        return ModelCapabilityDescriptor{};
    }
    struct gguf_init_params params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    GgufPtr ctx(gguf_init_from_file(primary_path.c_str(), params));
    if (!ctx) {
        return ModelCapabilityDescriptor{};
    }
    return from_gguf_context(ctx.get(), primary_path, external_engram_path);
}

ModelCapabilityDescriptor ModelCapabilityDescriptor::from_gguf_context(
    const struct gguf_context * primary_ctx,
    const std::string & primary_path,
    const std::string & external_engram_path) {
    ModelCapabilityDescriptor desc;
    if (primary_ctx == nullptr) {
        return desc;
    }

    desc.model_path = primary_path;

    // 1. Architecture & core counts
    std::string raw_arch = find_kv_str(primary_ctx, "general.architecture");
    if (raw_arch.empty() || raw_arch == "unknown" || raw_arch == "UNKNOWN") {
        desc.architecture         = "UNKNOWN";
        desc.unknown_architecture = true;
    } else {
        desc.architecture = raw_arch;
    }

    const std::string pfx = (desc.architecture != "UNKNOWN") ? (desc.architecture + ".") : "";

    const int64_t kv_blocks = pfx.empty() ? 0 : find_kv_i64(primary_ctx, pfx + "block_count", 0);
    if (kv_blocks <= 0) {
        desc.unknown_architecture = true;
        desc.total_layers         = 0;
    } else {
        desc.total_layers = static_cast<uint32_t>(kv_blocks);
    }

    desc.n_layer_nextn = pfx.empty() ? 0 : static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "nextn_predict_layers", 0)));
    if (desc.total_layers > desc.n_layer_nextn) {
        desc.trunk_layers = desc.total_layers - desc.n_layer_nextn;
    } else {
        desc.trunk_layers = desc.total_layers;
        desc.n_layer_nextn = 0;
    }

    desc.n_ctx_train      = pfx.empty() ? 0 : static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "context_length", 0)));
    desc.embedding_length = pfx.empty() ? 0 : static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "embedding_length", 0)));
    desc.causal_attn      = pfx.empty() ? true : find_kv_bool(primary_ctx, pfx + "causal_attn", true);

    const int64_t tok_id = gguf_find_key(primary_ctx, "tokenizer.ggml.tokens");
    if (tok_id >= 0) {
        desc.vocab_size = gguf_get_arr_n(primary_ctx, tok_id);
        desc.vocab_hash = compute_gguf_vocab_hash(primary_ctx, tok_id);
    }
    desc.tokenizer_model = find_kv_str(primary_ctx, "tokenizer.ggml.model");

    // 2. Scan primary + all split shards + optional external Engram/PLE file (no_alloc = true, metadata only)
    const std::vector<std::string> shards = discover_split_shards(primary_ctx, primary_path, external_engram_path);
    desc.shard_count = static_cast<uint32_t>(shards.empty() ? 1 : shards.size());

    if (desc.total_layers > 0) {
        desc.layers.resize(desc.total_layers);
        for (uint32_t il = 0; il < desc.total_layers; ++il) {
            desc.layers[il].layer_idx = il;
        }
    }

    TensorScanAccum qacc;
    scan_gguf_tensors(primary_ctx, desc, qacc);

    for (const auto & shard_path : shards) {
        std::error_code ec;
        const uintmax_t fsz = fs::file_size(shard_path, ec);
        if (!ec) {
            desc.total_model_bytes += static_cast<uint64_t>(fsz);
        }
        if (shard_path == primary_path) {
            continue;
        }
        struct gguf_init_params sp = {
            /* .no_alloc = */ true,
            /* .ctx      = */ nullptr,
        };
        GgufPtr sctx(gguf_init_from_file(shard_path.c_str(), sp));
        if (sctx) {
            scan_gguf_tensors(sctx.get(), desc, qacc);
        }
    }

    if (desc.total_layers == 0 && !desc.layers.empty()) {
        desc.total_layers = static_cast<uint32_t>(desc.layers.size());
        desc.trunk_layers = desc.total_layers;
    }

    // 3. Populate per-role FILE quant types (preserving file type; runtime repacks stay in planner)
    desc.quant.attention          = qacc.attention.dominant();
    desc.quant.router_gates       = qacc.router_gates.dominant();
    desc.quant.shared_experts     = qacc.shared_experts.dominant();
    desc.quant.routed_experts     = !qacc.routed_experts_down.bytes_by_type.empty()
        ? qacc.routed_experts_down.dominant()
        : qacc.routed_experts.dominant();
    desc.quant.lazy_lookup_tables = qacc.lazy_lookup_tables.dominant();
    if (desc.quant.output == "UNKNOWN" && desc.quant.embeddings != "UNKNOWN") {
        desc.quant.output      = desc.quant.embeddings;
        desc.quant.output_tied = true;
    }
    desc.primary_quant = qacc.all_matrix_weights.dominant();

    if (desc.unknown_architecture || desc.total_layers == 0) {
        desc.valid = true;
        return desc;
    }

    const uint32_t N = desc.total_layers;

    // 4. Per-layer attention, SWA window, MLA, recurrent, and FFN metadata
    std::vector<uint32_t> head_arr(N, 0);
    read_kv_u32_or_arr(primary_ctx, pfx + "attention.head_count", N, head_arr);

    std::vector<uint32_t> head_kv_arr = head_arr;
    read_kv_u32_or_arr(primary_ctx, pfx + "attention.head_count_kv", N, head_kv_arr);

    const uint32_t default_head_dim = (desc.embedding_length > 0 && head_arr[0] > 0)
        ? (desc.embedding_length / head_arr[0])
        : 0;
    const uint32_t key_len_full = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "attention.key_length", default_head_dim)));
    const uint32_t val_len_full = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "attention.value_length", default_head_dim)));
    const uint32_t key_len_swa = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "attention.key_length_swa", key_len_full)));
    const uint32_t val_len_swa = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "attention.value_length_swa", val_len_full)));

    const uint32_t kv_lora_rank   = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "attention.kv_lora_rank", 0)));
    const uint32_t key_len_mla    = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "attention.key_length_mla", 0)));
    const uint32_t val_len_mla    = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "attention.value_length_mla", 0)));
    const bool     mla_compressed = (kv_lora_rank > 0 && key_len_mla > 0 && val_len_mla > 0);
    if (kv_lora_rank > 0) {
        desc.has_mla_projections = true;
    }
    desc.is_mla = mla_compressed;

    desc.swa_window = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "attention.sliding_window", 0)));

    std::vector<uint32_t> swa_pattern;
    const bool has_swa_pattern = read_kv_u32_or_arr(primary_ctx, pfx + "attention.sliding_window_pattern", N, swa_pattern);

    std::vector<uint32_t> recr_kv_arr;
    const bool has_recr_kv = read_kv_u32_or_arr(primary_ctx, pfx + "attention.recurrent_layers", N, recr_kv_arr);
    const int64_t full_attn_interval = find_kv_i64(primary_ctx, pfx + "full_attention_interval", 0);

    // Recurrent state dimensions (from GGUF SSM / ShortConv keys, matching llama_hparams)
    const uint32_t ssm_d_conv  = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ssm.conv_kernel", 0)));
    const uint32_t ssm_d_inner = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ssm.inner_size", 0)));
    const uint32_t ssm_d_state = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ssm.state_size", 0)));
    const uint32_t ssm_n_group = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ssm.group_count", 0)));
    const uint32_t shortconv_l = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "shortconv.l_cache", 0)));

    if (shortconv_l > 0) {
        desc.ssm_r_elems = desc.embedding_length * (shortconv_l - 1);
    } else if (ssm_d_inner > 0) {
        desc.ssm_r_elems = (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state);
    }
    desc.ssm_s_elems = ssm_d_state * ssm_d_inner;

    // PLE conv state
    std::vector<uint32_t> ple_layers;
    read_kv_u32_vec(primary_ctx, pfx + "ple.layers", ple_layers);
    const uint32_t ple_ngram   = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ple.ngram_size", 0)));
    const uint32_t ple_heads_n = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ple.heads_per_ngram", 0)));
    const uint32_t ple_conv_k  = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "ple.conv_kernel", 0)));
    const uint32_t hc_mult     = static_cast<uint32_t>(std::max<int64_t>(1, find_kv_i64(primary_ctx, pfx + "hyper_connection.count", 1)));
    if (ple_ngram > 0 && ple_heads_n > 0 && ple_conv_k > 0) {
        desc.ple_conv_elems = (ple_conv_k - 1) * ple_ngram * hc_mult * desc.embedding_length;
    }

    // DSA / QSA Indexer
    desc.indexer_head_size = static_cast<uint32_t>(std::max<int64_t>(0, find_kv_i64(primary_ctx, pfx + "attention.indexer.key_length", 0)));
    std::vector<uint32_t> compress_ratios;
    const bool has_compress_ratios = read_kv_u32_or_arr(primary_ctx, pfx + "attention.compress_ratios", N, compress_ratios);
    if (has_compress_ratios) {
        for (uint32_t r : compress_ratios) {
            if (r > 0) {
                desc.indexer_kpool_row = 2; // raw key | pooled key (qwen4exp QSA)
                break;
            }
        }
    }

    // Shared KV layers (e.g. gemma4 / gemma4-assistant)
    const uint32_t shared_kv_layers = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "attention.shared_kv_layers", 0)));
    const uint32_t n_layer_kv_from_start = (shared_kv_layers <= N) ? (N - shared_kv_layers) : 0;

    // Drafter detection strictly from GGUF metadata (no filename heuristics)
    const std::string gen_type = find_kv_str(primary_ctx, "general.type");
    const bool has_dflash_kv = gguf_find_key(primary_ctx, (pfx + "dflash.block_size").c_str()) >= 0 ||
                               desc.architecture == "dflash" ||
                               desc.architecture == "eagle3" ||
                               (desc.architecture.size() >= 10 &&
                                desc.architecture.compare(desc.architecture.size() - 10, 10, "-assistant") == 0);
    desc.drafter_shares_kv = (shared_kv_layers > 0 && shared_kv_layers >= desc.total_layers);
    desc.is_drafter = has_dflash_kv || desc.drafter_shares_kv || gen_type == "drafter";

    // MoE metadata
    int64_t kv_expert_count = find_kv_i64(primary_ctx, "general.expert_count", 0);
    if (kv_expert_count == 0) {
        kv_expert_count = find_kv_i64(primary_ctx, pfx + "expert_count", 0);
    }
    std::vector<uint32_t> exp_used_arr(N, 0);
    read_kv_u32_or_arr(primary_ctx, pfx + "expert_used_count", N, exp_used_arr);
    desc.shared_expert_count = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "expert_shared_count", 0)));

    std::vector<uint32_t> ff_exp_arr(N, 0);
    read_kv_u32_or_arr(primary_ctx, pfx + "expert_feed_forward_length", N, ff_exp_arr);
    desc.expert_ffn_length = ff_exp_arr.empty() ? 0 : ff_exp_arr[0];

    std::vector<uint32_t> ff_dense_arr(N, 0);
    read_kv_u32_or_arr(primary_ctx, pfx + "feed_forward_length", N, ff_dense_arr);
    desc.dense_ffn_length = ff_dense_arr.empty() ? 0 : ff_dense_arr[0];

    const uint32_t leading_dense = static_cast<uint32_t>(std::max<int64_t>(0,
        find_kv_i64(primary_ctx, pfx + "leading_dense_block_count", 0)));

    for (uint32_t il = 0; il < N; ++il) {
        LayerCapability & L = desc.layers[il];
        L.layer_idx = il;
        L.is_nextn  = (il >= desc.trunk_layers);
        L.n_head    = head_arr[il];
        L.n_head_kv = head_kv_arr[il];
        L.is_mla    = mla_compressed;

        if (std::find(ple_layers.begin(), ple_layers.end(), il) != ple_layers.end()) {
            L.is_ple_recurrent = true;
        }

        // Determine recurrent vs attention vs no-attn structurally first, then KV SWA pattern
        const bool structurally_recurrent =
            (desc.has_tensor_inventory && L.has_recurrent_tensors && !L.has_attn_k_or_out);
        const bool kv_says_recurrent =
            (has_recr_kv && recr_kv_arr[il] != 0) ||
            (!has_recr_kv && full_attn_interval > 0 && (ssm_d_inner > 0 || desc.ssm_s_elems > 0) &&
             (il < desc.trunk_layers) && ((il + 1) % static_cast<uint32_t>(full_attn_interval) != 0)) ||
            (desc.ssm_r_elems > 0 && L.n_head_kv == 0 && (L.has_recurrent_tensors || !L.has_attn_tensors));
        const bool pure_ffn_or_no_attn =
            desc.has_tensor_inventory && !L.has_attn_tensors && !L.has_recurrent_tensors;

        if (pure_ffn_or_no_attn) {
            // Interleaved FFN-only / MoE-only layers (e.g. nemotron_h / nemotron_h_moe)
            // have neither attention nor recurrent state; check before kv_says_recurrent
            // so ssm_r_elems > 0 && n_head_kv == 0 never charges false state bytes.
            L.attn_kind = LayerAttentionKind::NONE;
        } else if (structurally_recurrent || (!desc.has_tensor_inventory && kv_says_recurrent) ||
                   (kv_says_recurrent && !L.has_attn_k_or_out)) {
            L.attn_kind = LayerAttentionKind::RECURRENT_STATE;
            L.n_head_kv = 0;
            const uint32_t r_e = desc.ssm_r_elems;
            const uint32_t s_e = desc.ssm_s_elems;
            const uint32_t p_e = L.is_ple_recurrent ? desc.ple_conv_elems : 0;
            L.fixed_state_bytes = (static_cast<uint64_t>(r_e) + s_e + p_e) * sizeof(float);
            desc.has_recurrent  = true;
        } else if (!desc.has_tensor_inventory && L.n_head_kv == 0 && L.n_head == 0) {
            L.attn_kind = LayerAttentionKind::NONE;
        } else {
            const bool is_swa_layer =
                desc.swa_window > 0 &&
                (has_swa_pattern ? (swa_pattern[il] != 0) : !L.is_nextn);
            if (is_swa_layer) {
                L.attn_kind  = LayerAttentionKind::SLIDING_WINDOW;
                L.swa_window = desc.swa_window;
                L.head_dim_k = key_len_swa;
                L.head_dim_v = val_len_swa;
                desc.has_swa = true;
            } else {
                L.attn_kind  = LayerAttentionKind::FULL_KV;
                L.swa_window = 0;
                L.head_dim_k = key_len_full;
                L.head_dim_v = val_len_full;
            }
            if (shared_kv_layers > 0 && il >= n_layer_kv_from_start) {
                if (n_layer_kv_from_start >= 2) {
                    L.kv_source_layer = static_cast<int32_t>(n_layer_kv_from_start - (is_swa_layer ? 2u : 1u));
                } else {
                    L.kv_source_layer = 0;
                }
            }
            if (desc.indexer_head_size > 0 && !L.is_nextn &&
                (!has_compress_ratios || compress_ratios[il] > 0 || L.has_indexer_tensors)) {
                L.has_indexer = true;
            }
        }

        if (L.attn_kind != LayerAttentionKind::RECURRENT_STATE && L.attn_kind != LayerAttentionKind::NONE) {
            desc.max_head_count_kv = std::max(desc.max_head_count_kv, L.n_head_kv);
            desc.max_head_dim_k    = std::max(desc.max_head_dim_k,    L.head_dim_k);
            desc.max_head_dim_v    = std::max(desc.max_head_dim_v,    L.head_dim_v);
        }

        // Per-layer FFN classification
        const bool is_moe_layer =
            L.has_routed_experts ||
            (!desc.has_tensor_inventory && kv_expert_count > 0 && il >= leading_dense);
        if (is_moe_layer) {
            L.ffn_kind = LayerFfnKind::MOE;
            if (L.routed_expert_count == 0 && kv_expert_count > 0) {
                L.routed_expert_count = static_cast<uint32_t>(kv_expert_count);
            }
            L.active_expert_count = exp_used_arr[il];
            L.shared_expert_count = (desc.shared_expert_count > 0)
                ? desc.shared_expert_count
                : (L.has_shared_expert ? 1u : 0u);
            L.expert_byte_size = (L.routed_expert_count > 0)
                ? (L.routed_expert_bytes / L.routed_expert_count)
                : 0;
            desc.is_moe = true;
            desc.max_routed_experts = std::max(desc.max_routed_experts, L.routed_expert_count);
            desc.max_active_experts = std::max(desc.max_active_experts, L.active_expert_count);
        } else if (L.has_dense_ffn || (!desc.has_tensor_inventory && ff_dense_arr[il] > 0)) {
            L.ffn_kind = LayerFfnKind::DENSE;
        } else {
            L.ffn_kind = LayerFfnKind::NONE;
        }
    }

    if (desc.is_moe && desc.max_routed_experts == 0 && kv_expert_count > 0) {
        desc.max_routed_experts = static_cast<uint32_t>(kv_expert_count);
    }

    // Fine-grained MoE derived structurally from expert geometry (no arch names):
    // >= 256 experts, OR >= 64 experts with small per-expert FFN width (< embedding_length)
    desc.is_fine_grained_moe = desc.is_moe && (
        desc.max_routed_experts >= 256 ||
        (desc.max_routed_experts >= 64 && desc.expert_ffn_length > 0 &&
         desc.embedding_length > 0 && desc.expert_ffn_length < desc.embedding_length)
    );

    const uint32_t n_full = desc.count_layers(LayerAttentionKind::FULL_KV);
    const uint32_t n_swa  = desc.count_layers(LayerAttentionKind::SLIDING_WINDOW);
    const uint32_t n_recr = desc.count_layers(LayerAttentionKind::RECURRENT_STATE);
    desc.is_hybrid = (n_recr > 0 && (n_full > 0 || n_swa > 0)) || (n_swa > 0 && n_full > 0);

    desc.valid = true;
    return desc;
}

uint32_t ModelCapabilityDescriptor::count_layers(LayerAttentionKind kind, bool include_nextn) const noexcept {
    uint32_t count = 0;
    for (const auto & L : layers) {
        if (!include_nextn && L.is_nextn) {
            continue;
        }
        if (L.attn_kind == kind) {
            ++count;
        }
    }
    return count;
}

uint32_t ModelCapabilityDescriptor::count_ffn_layers(LayerFfnKind kind, bool include_nextn) const noexcept {
    uint32_t count = 0;
    for (const auto & L : layers) {
        if (!include_nextn && L.is_nextn) {
            continue;
        }
        if (L.ffn_kind == kind) {
            ++count;
        }
    }
    return count;
}

uint32_t ModelCapabilityDescriptor::effective_kv_window() const noexcept {
    const uint32_t n_full = count_layers(LayerAttentionKind::FULL_KV);
    if (n_full > 0) {
        return 0; // Full-context attention present
    }
    uint32_t max_w = 0;
    for (const auto & L : layers) {
        if (!L.is_nextn && L.attn_kind == LayerAttentionKind::SLIDING_WINDOW) {
            max_w = std::max(max_w, L.swa_window);
        }
    }
    return max_w;
}

uint64_t ModelCapabilityDescriptor::total_expert_bytes(bool include_nextn) const noexcept {
    uint64_t total = 0;
    for (const auto & L : layers) {
        if (!include_nextn && L.is_nextn) {
            continue;
        }
        total += L.routed_expert_bytes;
    }
    return total;
}

uint64_t ModelCapabilityDescriptor::total_non_expert_layer_bytes(bool include_nextn) const noexcept {
    uint64_t total = 0;
    for (const auto & L : layers) {
        if (!include_nextn && L.is_nextn) {
            continue;
        }
        total += L.non_expert_weight_bytes();
    }
    return total;
}

uint64_t ModelCapabilityDescriptor::active_expert_bytes_per_token(bool include_nextn) const noexcept {
    uint64_t total = 0;
    for (const auto & L : layers) {
        if (!include_nextn && L.is_nextn) {
            continue;
        }
        if (L.ffn_kind == LayerFfnKind::MOE) {
            total += static_cast<uint64_t>(L.active_expert_count) * L.expert_byte_size + L.shared_expert_bytes;
        }
    }
    return total;
}

uint64_t ModelCapabilityDescriptor::max_layer_weight_bytes() const noexcept {
    uint64_t best = 0;
    for (const auto & L : layers) {
        best = std::max(best, L.total_weight_bytes());
    }
    return best;
}

uint64_t ModelCapabilityDescriptor::gpu_eligible_model_bytes() const noexcept {
    if (total_model_bytes > total_lazy_table_bytes) {
        return total_model_bytes - total_lazy_table_bytes;
    }
    return total_model_bytes;
}

uint64_t ModelCapabilityDescriptor::kv_budget_bytes(
    uint32_t  n_ctx,
    ggml_type kv_type_k,
    ggml_type kv_type_v,
    uint32_t  n_ubatch,
    uint32_t  n_seq_max,
    uint32_t  n_rs_seq,
    bool      kv_unified,
    bool      flash_attn,
    bool      swa_full,
    bool      attn_rot) const noexcept {
    if (unknown_architecture || trunk_layers == 0) {
        return 0;
    }
    uint32_t eff_ctx = (n_ctx > 0) ? n_ctx : n_ctx_train;
    if (eff_ctx == 0) {
        return 0;
    }

    const uint32_t safe_seq_max = std::max<uint32_t>(1u, n_seq_max);
    const uint32_t aligned_ctx  = pad_up(eff_ctx, 256u);
    const uint32_t n_stream     = kv_unified ? 1u : safe_seq_max;
    const uint32_t kv_size_base = kv_unified
        ? aligned_ctx
        : pad_up(std::max<uint32_t>(1u, aligned_ctx / safe_seq_max), 256u);

    std::vector<const LayerCapability *> full_layers;
    std::vector<const LayerCapability *> swa_layers;
    uint64_t recurrent_total = 0;
    uint64_t indexer_layers_cnt = 0;
    uint32_t max_swa_win = swa_window;

    const uint64_t rs_rows = static_cast<uint64_t>(safe_seq_max) * (1ULL + n_rs_seq);

    for (const auto & L : layers) {
        if (L.is_nextn) {
            continue;
        }
        if (L.attn_kind == LayerAttentionKind::RECURRENT_STATE) {
            recurrent_total += L.fixed_state_bytes * rs_rows;
            continue;
        }
        if (L.attn_kind == LayerAttentionKind::NONE || L.attn_kind == LayerAttentionKind::UNKNOWN) {
            continue;
        }
        if (L.kv_source_layer >= 0) {
            continue; // Shares KV buffer with source layer
        }
        if (L.has_indexer) {
            ++indexer_layers_cnt;
        }
        if (L.attn_kind == LayerAttentionKind::SLIDING_WINDOW) {
            swa_layers.push_back(&L);
            max_swa_win = std::max(max_swa_win, L.swa_window);
        } else {
            full_layers.push_back(&L);
        }
    }

    const bool v_trans = !flash_attn;
    uint64_t total = recurrent_total;

    if (!swa_layers.empty()) {
        const uint32_t kv_size_swa = swa_full
            ? kv_size_base
            : pad_up(std::min<uint32_t>(kv_size_base, max_swa_win * (kv_unified ? safe_seq_max : 1u) + n_ubatch), 256u);
        total += compute_subcache_bytes(full_layers, kv_size_base, n_stream, kv_type_k, kv_type_v, v_trans, attn_rot);
        total += compute_subcache_bytes(swa_layers,  kv_size_swa,  n_stream, kv_type_k, kv_type_v, v_trans, attn_rot);
    } else {
        total += compute_subcache_bytes(full_layers, kv_size_base, n_stream, kv_type_k, kv_type_v, v_trans, attn_rot);
    }

    if (indexer_layers_cnt > 0 && indexer_head_size > 0) {
        const ggml_type idx_type_k = is_turbo_type(kv_type_k) ? GGML_TYPE_F16 : kv_type_k;
        const uint32_t  idx_elems  = indexer_head_size * std::max<uint32_t>(1u, indexer_kpool_row);
        total += static_cast<uint64_t>(ggml_row_size(idx_type_k, static_cast<int64_t>(idx_elems))) *
                 kv_size_base * n_stream * indexer_layers_cnt;
        if (attn_rot && ggml_is_quantized(idx_type_k) && (idx_elems % 64u) == 0u) {
            uint32_t n_rot_idx = 64u;
            while (idx_elems % (2u * n_rot_idx) == 0u) {
                n_rot_idx *= 2u;
            }
            total += indexer_layers_cnt * n_rot_idx * n_rot_idx * sizeof(float);
        }
    }

    return total;
}

uint64_t ModelCapabilityDescriptor::kv_budget_bytes(
    uint32_t            n_ctx,
    const std::string & kv_type_k_name,
    const std::string & kv_type_v_name,
    uint32_t            n_ubatch,
    uint32_t            n_seq_max,
    uint32_t            n_rs_seq,
    bool                kv_unified,
    bool                flash_attn,
    bool                swa_full,
    bool                attn_rot) const noexcept {
    return kv_budget_bytes(
        n_ctx,
        kv_type_from_string(kv_type_k_name),
        kv_type_from_string(kv_type_v_name),
        n_ubatch, n_seq_max, n_rs_seq, kv_unified, flash_attn, swa_full, attn_rot);
}

std::string ModelCapabilityDescriptor::to_json() const {
    json j;
    j["valid"]                     = valid;
    j["unknown_architecture"]      = unknown_architecture;
    j["has_tensor_inventory"]      = has_tensor_inventory;
    j["architecture"]              = architecture;
    j["primary_quant"]             = primary_quant;
    j["model_path"]                = model_path;
    j["tokenizer_model"]           = tokenizer_model;
    j["total_model_bytes"]         = total_model_bytes;
    j["total_global_weight_bytes"] = total_global_weight_bytes;
    j["total_lazy_table_bytes"]    = total_lazy_table_bytes;
    j["shard_count"]               = shard_count;
    j["total_layers"]              = total_layers;
    j["trunk_layers"]              = trunk_layers;
    j["n_layer_nextn"]             = n_layer_nextn;
    j["n_ctx_train"]               = n_ctx_train;
    j["embedding_length"]          = embedding_length;
    j["vocab_size"]                = vocab_size;
    j["vocab_hash"]                = vocab_hash;

    j["is_moe"]                    = is_moe;
    j["is_fine_grained_moe"]       = is_fine_grained_moe;
    j["is_mla"]                    = is_mla;
    j["has_mla_projections"]       = has_mla_projections;
    j["has_swa"]                   = has_swa;
    j["has_recurrent"]             = has_recurrent;
    j["is_hybrid"]                 = is_hybrid;
    j["is_drafter"]                = is_drafter;
    j["drafter_shares_kv"]         = drafter_shares_kv;
    j["causal_attn"]               = causal_attn;

    j["max_routed_experts"]        = max_routed_experts;
    j["max_active_experts"]        = max_active_experts;
    j["shared_expert_count"]       = shared_expert_count;
    j["expert_ffn_length"]         = expert_ffn_length;
    j["dense_ffn_length"]          = dense_ffn_length;
    j["swa_window"]                = swa_window;
    j["max_head_count_kv"]         = max_head_count_kv;
    j["max_head_dim_k"]            = max_head_dim_k;
    j["max_head_dim_v"]            = max_head_dim_v;
    j["ssm_r_elems"]               = ssm_r_elems;
    j["ssm_s_elems"]               = ssm_s_elems;
    j["ple_conv_elems"]            = ple_conv_elems;
    j["indexer_head_size"]         = indexer_head_size;
    j["indexer_kpool_row"]         = indexer_kpool_row;

    j["quant"] = {
        {"attention",          quant.attention},
        {"router_gates",       quant.router_gates},
        {"shared_experts",     quant.shared_experts},
        {"routed_experts",     quant.routed_experts},
        {"embeddings",         quant.embeddings},
        {"lazy_lookup_tables", quant.lazy_lookup_tables},
        {"output",             quant.output},
        {"output_tied",        quant.output_tied},
    };

    json larr = json::array();
    for (const auto & L : layers) {
        larr.push_back({
            {"layer_idx",              L.layer_idx},
            {"attn_kind",              attention_kind_name(L.attn_kind)},
            {"swa_window",             L.swa_window},
            {"kv_source_layer",        L.kv_source_layer},
            {"is_mla",                 L.is_mla},
            {"has_mla_tensors",        L.has_mla_tensors},
            {"has_indexer",            L.has_indexer},
            {"is_ple_recurrent",       L.is_ple_recurrent},
            {"is_nextn",               L.is_nextn},
            {"n_head",                 L.n_head},
            {"n_head_kv",              L.n_head_kv},
            {"head_dim_k",             L.head_dim_k},
            {"head_dim_v",             L.head_dim_v},
            {"fixed_state_bytes",      L.fixed_state_bytes},
            {"ffn_kind",               ffn_kind_name(L.ffn_kind)},
            {"routed_expert_count",    L.routed_expert_count},
            {"active_expert_count",    L.active_expert_count},
            {"shared_expert_count",    L.shared_expert_count},
            {"expert_byte_size",       L.expert_byte_size},
            {"routed_expert_bytes",    L.routed_expert_bytes},
            {"shared_expert_bytes",    L.shared_expert_bytes},
            {"dense_ffn_bytes",        L.dense_ffn_bytes},
            {"attn_weight_bytes",      L.attn_weight_bytes},
            {"recurrent_weight_bytes", L.recurrent_weight_bytes},
            {"has_attn_tensors",       L.has_attn_tensors},
            {"has_attn_k_or_out",      L.has_attn_k_or_out},
            {"has_recurrent_tensors",  L.has_recurrent_tensors},
            {"has_routed_experts",     L.has_routed_experts},
            {"has_shared_expert",      L.has_shared_expert},
            {"has_dense_ffn",          L.has_dense_ffn},
            {"has_indexer_tensors",    L.has_indexer_tensors},
        });
    }
    j["layers"] = larr;
    return j.dump(2);
}

ModelCapabilityDescriptor ModelCapabilityDescriptor::from_json(const std::string & json_str) {
    ModelCapabilityDescriptor d;
    try {
        json j = json::parse(json_str);
        d.valid                     = j.value("valid", false);
        d.unknown_architecture      = j.value("unknown_architecture", false);
        d.has_tensor_inventory      = j.value("has_tensor_inventory", false);
        d.architecture              = j.value("architecture", "UNKNOWN");
        d.primary_quant             = j.value("primary_quant", "UNKNOWN");
        d.model_path                = j.value("model_path", "");
        d.tokenizer_model           = j.value("tokenizer_model", "");
        d.total_model_bytes         = j.value("total_model_bytes", 0ULL);
        d.total_global_weight_bytes = j.value("total_global_weight_bytes", 0ULL);
        d.total_lazy_table_bytes    = j.value("total_lazy_table_bytes", 0ULL);
        d.shard_count               = j.value("shard_count", 0u);
        d.total_layers              = j.value("total_layers", 0u);
        d.trunk_layers              = j.value("trunk_layers", 0u);
        d.n_layer_nextn             = j.value("n_layer_nextn", 0u);
        d.n_ctx_train               = j.value("n_ctx_train", 0u);
        d.embedding_length          = j.value("embedding_length", 0u);
        d.vocab_size                = j.value("vocab_size", 0ULL);
        d.vocab_hash                = j.value("vocab_hash", 0ULL);

        d.is_moe                    = j.value("is_moe", false);
        d.is_fine_grained_moe       = j.value("is_fine_grained_moe", false);
        d.is_mla                    = j.value("is_mla", false);
        d.has_mla_projections       = j.value("has_mla_projections", false);
        d.has_swa                   = j.value("has_swa", false);
        d.has_recurrent             = j.value("has_recurrent", false);
        d.is_hybrid                 = j.value("is_hybrid", false);
        d.is_drafter                = j.value("is_drafter", false);
        d.drafter_shares_kv         = j.value("drafter_shares_kv", false);
        d.causal_attn               = j.value("causal_attn", true);

        d.max_routed_experts        = j.value("max_routed_experts", 0u);
        d.max_active_experts        = j.value("max_active_experts", 0u);
        d.shared_expert_count       = j.value("shared_expert_count", 0u);
        d.expert_ffn_length         = j.value("expert_ffn_length", 0u);
        d.dense_ffn_length          = j.value("dense_ffn_length", 0u);
        d.swa_window                = j.value("swa_window", 0u);
        d.max_head_count_kv         = j.value("max_head_count_kv", 0u);
        d.max_head_dim_k            = j.value("max_head_dim_k", 0u);
        d.max_head_dim_v            = j.value("max_head_dim_v", 0u);
        d.ssm_r_elems               = j.value("ssm_r_elems", 0u);
        d.ssm_s_elems               = j.value("ssm_s_elems", 0u);
        d.ple_conv_elems            = j.value("ple_conv_elems", 0u);
        d.indexer_head_size         = j.value("indexer_head_size", 0u);
        d.indexer_kpool_row         = j.value("indexer_kpool_row", 1u);

        if (j.contains("quant") && j["quant"].is_object()) {
            const auto & q = j["quant"];
            d.quant.attention          = q.value("attention", "UNKNOWN");
            d.quant.router_gates       = q.value("router_gates", "UNKNOWN");
            d.quant.shared_experts     = q.value("shared_experts", "UNKNOWN");
            d.quant.routed_experts     = q.value("routed_experts", "UNKNOWN");
            d.quant.embeddings         = q.value("embeddings", "UNKNOWN");
            d.quant.lazy_lookup_tables = q.value("lazy_lookup_tables", "UNKNOWN");
            d.quant.output             = q.value("output", "UNKNOWN");
            d.quant.output_tied        = q.value("output_tied", false);
        }

        if (j.contains("layers") && j["layers"].is_array()) {
            for (const auto & item : j["layers"]) {
                LayerCapability L;
                L.layer_idx              = item.value("layer_idx", 0u);
                L.attn_kind              = attention_kind_from_name(item.value("attn_kind", "UNKNOWN"));
                L.swa_window             = item.value("swa_window", 0u);
                L.kv_source_layer        = item.value("kv_source_layer", -1);
                L.is_mla                 = item.value("is_mla", false);
                L.has_mla_tensors        = item.value("has_mla_tensors", false);
                L.has_indexer            = item.value("has_indexer", false);
                L.is_ple_recurrent       = item.value("is_ple_recurrent", false);
                L.is_nextn               = item.value("is_nextn", false);
                L.n_head                 = item.value("n_head", 0u);
                L.n_head_kv              = item.value("n_head_kv", 0u);
                L.head_dim_k             = item.value("head_dim_k", 0u);
                L.head_dim_v             = item.value("head_dim_v", 0u);
                L.fixed_state_bytes      = item.value("fixed_state_bytes", 0ULL);
                L.ffn_kind               = ffn_kind_from_name(item.value("ffn_kind", "UNKNOWN"));
                L.routed_expert_count    = item.value("routed_expert_count", 0u);
                L.active_expert_count    = item.value("active_expert_count", 0u);
                L.shared_expert_count    = item.value("shared_expert_count", 0u);
                L.expert_byte_size       = item.value("expert_byte_size", 0ULL);
                L.routed_expert_bytes    = item.value("routed_expert_bytes", 0ULL);
                L.shared_expert_bytes    = item.value("shared_expert_bytes", 0ULL);
                L.dense_ffn_bytes        = item.value("dense_ffn_bytes", 0ULL);
                L.attn_weight_bytes      = item.value("attn_weight_bytes", 0ULL);
                L.recurrent_weight_bytes = item.value("recurrent_weight_bytes", 0ULL);
                L.has_attn_tensors       = item.value("has_attn_tensors", false);
                L.has_attn_k_or_out      = item.value("has_attn_k_or_out", false);
                L.has_recurrent_tensors  = item.value("has_recurrent_tensors", false);
                L.has_routed_experts     = item.value("has_routed_experts", false);
                L.has_shared_expert      = item.value("has_shared_expert", false);
                L.has_dense_ffn          = item.value("has_dense_ffn", false);
                L.has_indexer_tensors    = item.value("has_indexer_tensors", false);
                d.layers.push_back(L);
            }
        }
    } catch (...) {
        return ModelCapabilityDescriptor{};
    }
    return d;
}

} // namespace dispatch
} // namespace sandwich
