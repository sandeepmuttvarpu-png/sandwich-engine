#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace sandwich {
namespace dispatch {

enum class LayerAttentionKind {
    UNKNOWN = 0,
    FULL_KV,
    SLIDING_WINDOW,
    RECURRENT_STATE,
    NONE, // Blocks with neither KV cache nor recurrent state (e.g. FFN-only layers)
};

enum class LayerFfnKind {
    UNKNOWN = 0,
    DENSE,
    MOE,
    NONE, // Blocks without FFN weights (e.g. attention-only or SSM-only layers)
};

// Per-layer capability and weight-size inventory derived from GGUF KV metadata and tensor inventory.
struct LayerCapability {
    uint32_t           layer_idx              = 0;
    LayerAttentionKind attn_kind              = LayerAttentionKind::UNKNOWN;
    uint32_t           swa_window             = 0;     // W_i when SLIDING_WINDOW, else 0
    int32_t            kv_source_layer        = -1;    // -1 if owns KV/state; >= 0 if shares KV from source layer
    bool               is_mla                 = false; // Compressed K-only MLA KV cache active
    bool               has_mla_tensors        = false; // Structural MLA projections present (attn_kv_a_mqa / kv_b / k_b)
    bool               has_indexer            = false; // Per-layer QSA/DSA indexer key cache
    bool               is_ple_recurrent       = false; // Recurrent layer also holds a PLE conv history row
    bool               is_nextn               = false; // Auxiliary MTP/NextN block outside main trunk

    uint32_t           n_head                 = 0;
    uint32_t           n_head_kv              = 0;
    uint32_t           head_dim_k             = 0;
    uint32_t           head_dim_v             = 0;
    uint64_t           fixed_state_bytes      = 0;     // Per-sequence recurrent state (r + s + ple) in F32

    LayerFfnKind       ffn_kind               = LayerFfnKind::UNKNOWN;
    uint32_t           routed_expert_count    = 0;
    uint32_t           active_expert_count    = 0;
    uint32_t           shared_expert_count    = 0;
    uint64_t           expert_byte_size       = 0;     // Bytes of one routed expert in this layer
    uint64_t           routed_expert_bytes    = 0;
    uint64_t           shared_expert_bytes    = 0;
    uint64_t           dense_ffn_bytes        = 0;
    uint64_t           attn_weight_bytes      = 0;
    uint64_t           recurrent_weight_bytes = 0;

    // Raw tensor inventory signals observed across shards
    bool               has_attn_tensors       = false;
    bool               has_attn_k_or_out      = false;
    bool               has_recurrent_tensors  = false;
    bool               has_routed_experts     = false;
    bool               has_shared_expert      = false;
    bool               has_dense_ffn          = false;
    bool               has_indexer_tensors    = false;

    uint64_t non_expert_weight_bytes() const noexcept;
    uint64_t total_weight_bytes() const noexcept;
};

// File quantization types stored in the GGUF (without baking in runtime repacking assumptions).
struct RoleQuantProfile {
    std::string attention          = "UNKNOWN";
    std::string router_gates       = "UNKNOWN";
    std::string shared_experts     = "UNKNOWN";
    std::string routed_experts     = "UNKNOWN";
    std::string embeddings         = "UNKNOWN";
    std::string lazy_lookup_tables = "UNKNOWN"; // CPU-only sparse lookup tables (e.g. per_layer_token_embd.weight)
    std::string output             = "UNKNOWN";
    bool        output_tied        = false;
};

// Architecture-agnostic model capability descriptor derived strictly from GGUF headers and tensor inventory.
struct ModelCapabilityDescriptor {
    bool        valid                     = false;
    bool        unknown_architecture      = false;
    bool        has_tensor_inventory      = false;

    std::string architecture              = "UNKNOWN";
    std::string primary_quant             = "UNKNOWN";
    std::string model_path;
    std::string tokenizer_model;

    uint64_t    total_model_bytes         = 0;
    uint64_t    total_global_weight_bytes = 0;
    uint64_t    total_token_embd_bytes    = 0; // token_embd.weight bytes (CPU-resident when experts are overridden)
    uint64_t    total_lazy_table_bytes    = 0; // CPU-only sparse lookup tables (e.g. PLE/Engram), excluded from GPU weights
    uint32_t    shard_count               = 0;
    uint32_t    total_layers              = 0;
    uint32_t    trunk_layers              = 0;
    uint32_t    n_layer_nextn             = 0;
    uint32_t    n_ctx_train               = 0;
    uint32_t    embedding_length          = 0;
    uint64_t    vocab_size                = 0;
    uint64_t    vocab_hash                = 0;

    bool        is_moe                    = false;
    bool        is_fine_grained_moe       = false;
    bool        is_mla                    = false;
    bool        has_mla_projections       = false;
    bool        has_swa                   = false;
    bool        has_recurrent             = false;
    bool        is_hybrid                 = false;
    bool        is_drafter                = false;
    bool        drafter_shares_kv         = false;
    bool        causal_attn               = true;

    uint32_t    max_routed_experts        = 0;
    uint32_t    max_active_experts        = 0;
    uint32_t    shared_expert_count       = 0;
    uint32_t    expert_ffn_length         = 0;
    uint32_t    dense_ffn_length          = 0;
    uint32_t    swa_window                = 0;

    uint32_t    max_head_count_kv         = 0;
    uint32_t    max_head_dim_k            = 0;
    uint32_t    max_head_dim_v            = 0;

    uint32_t    ssm_r_elems               = 0;
    uint32_t    ssm_s_elems               = 0;
    uint32_t    ple_conv_elems            = 0;

    uint32_t    indexer_head_size         = 0;
    uint32_t    indexer_kpool_row         = 1;

    RoleQuantProfile             quant;
    std::vector<LayerCapability> layers;

    // Derive from GGUF file(s) across all split shards + optional external Engram/PLE path with no_alloc = true.
    static ModelCapabilityDescriptor from_gguf(
        const std::string & primary_path,
        const std::string & external_engram_path = "");

    // Derive from an already-opened GGUF context (and optional shard files at primary_path + external Engram/PLE path).
    static ModelCapabilityDescriptor from_gguf_context(
        const struct gguf_context * primary_ctx,
        const std::string & primary_path = "",
        const std::string & external_engram_path = "");

    uint32_t count_layers(LayerAttentionKind kind, bool include_nextn = false) const noexcept;
    uint32_t count_ffn_layers(LayerFfnKind kind, bool include_nextn = false) const noexcept;
    uint32_t effective_kv_window() const noexcept;
    uint64_t total_expert_bytes(bool include_nextn = false) const noexcept;
    uint64_t total_non_expert_layer_bytes(bool include_nextn = true) const noexcept;
    uint64_t active_expert_bytes_per_token(bool include_nextn = false) const noexcept;
    uint64_t max_layer_weight_bytes() const noexcept;
    uint64_t gpu_eligible_model_bytes() const noexcept;

    // Exact KV + recurrent + indexer buffer budget in bytes for (n_ctx, kv_type_k, kv_type_v).
    uint64_t kv_budget_bytes(
        uint32_t  n_ctx,
        ggml_type kv_type_k,
        ggml_type kv_type_v,
        uint32_t  n_ubatch    = 512,
        uint32_t  n_seq_max   = 1,
        uint32_t  n_rs_seq    = 0,
        bool      kv_unified  = false,
        bool      flash_attn  = true,
        bool      swa_full    = false,
        bool      attn_rot    = true) const noexcept;

    uint64_t kv_budget_bytes(
        uint32_t            n_ctx,
        const std::string & kv_type_k_name,
        const std::string & kv_type_v_name,
        uint32_t            n_ubatch    = 512,
        uint32_t            n_seq_max   = 1,
        uint32_t            n_rs_seq    = 0,
        bool                kv_unified  = false,
        bool                flash_attn  = true,
        bool                swa_full    = false,
        bool                attn_rot    = true) const noexcept;

    std::string to_json() const;
    static ModelCapabilityDescriptor from_json(const std::string & json_str);
};

ggml_type          kv_type_from_string(const std::string & name) noexcept;
const char *       attention_kind_name(LayerAttentionKind k) noexcept;
LayerAttentionKind attention_kind_from_name(const std::string & s) noexcept;
const char *       ffn_kind_name(LayerFfnKind k) noexcept;
LayerFfnKind       ffn_kind_from_name(const std::string & s) noexcept;

} // namespace dispatch
} // namespace sandwich
