#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;
struct llama_test_moe_cache_borrow_info;

// Phase 12: 3-Tier Hierarchical MoE Memory System
enum class moe_tier_level : uint8_t {
    TIER_HOT_VRAM  = 0, // In GPU VRAM bank (zero-copy compute)
    TIER_WARM_RAM  = 1, // In pinned DDR5 host RAM (ready for PCIe DMA)
    TIER_COLD_SSD  = 2  // On NVMe disk (requires io_uring fetch)
};

struct expert_locator {
    moe_tier_level tier        = moe_tier_level::TIER_COLD_SSD;
    int32_t        vram_slot   = -1;      // index in Tier 1 VRAM bank (-1 if not in VRAM)
    int32_t        warm_slot   = -1;      // index in Tier 2 WARM pool (-1 if not in RAM)
    void *         ram_ptr     = nullptr; // pointer in Tier 2 WARM RAM pool (nullptr if on disk)
    size_t         file_offset = 0;       // file offset on NVMe SSD
    size_t         bytes       = 0;       // size in bytes
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // [n_expert_used, n_tokens] misses of a lookup within the graph that the cache computes from the host experts while the graph runs,
    // -1 for the other experts, or nullptr
    ggml_tensor * host_ids = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of MoE layers in CPU memory (host or other CPU buffers) in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
// with a CPU share it then also calls the host from within the graph for the misses it leaves to the CPU, which are computed while the device computes the others
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model,
                    const std::vector<ggml_backend_t> & backends,
                    const std::vector<ggml_backend_buffer_type_t> & bufts,
                    size_t size,
                    float  cpu_share = 0.0f,
                    size_t warm_ram_bytes = 0,
                    bool   moe_3tier = false,
                    bool   moe_2q = true,
                    bool   dma_batch = true,
                    bool   disjoint_guard = true,
                    bool   exchange_rot = true,
                    int32_t io_uring_qd = 128);

    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // true if some experts are in a CPU buffer that is not host memory: they can only be read from the cache
    static bool required(const llama_model & model);

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part = false) const;

    // the experts of w in the cache of the device of layer il, nullptr if w is not cached there
    // for borrowed layers, the banks of the graph being built, nullptr if it has none
    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const;

    // the experts of w in the caches of all devices
    std::vector<ggml_tensor *> get_experts_all(const ggml_tensor * w) const;

    // a matmul that reads the cached experts of w runs on the device of the cache
    // unlike weights, the banks in a compute buffer do not keep the matmul on their device
    void set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // Phase 5: Query pinned host memory DMA status and capacity
    bool is_pinned_dma_enabled() const;
    size_t pinned_buffer_size() const;

    // Phase 6: Query fine-grained micro-expert status and total slot capacity
    bool is_fine_grained() const;
    int32_t total_cached_slots() const;

    // Phase 12: 3-Tier Hierarchical MoE Cache Engine
    struct warm_group_info {
        size_t  slot_stride = 0;
        int32_t n_slots     = 0;
        int32_t slots_used  = 0;
        size_t  base_offset = 0;
        size_t  pool_bytes  = 0;
    };
    const expert_locator * get_locator(int32_t il, int32_t expert) const;
    moe_tier_level         get_tier(int32_t il, int32_t expert) const;
    size_t                 warm_pool_size() const;
    size_t                 warm_pool_used() const;
    size_t                 warm_group_count() const;
    warm_group_info        warm_group_stats(size_t ig) const;
    const void *           warm_pool_base() const;
    size_t                 cold_fetches() const;
    bool                   is_3tier_enabled() const;

    // Phase 12: 2Q & Ghost-Cache Replacement Policy Telemetry
    bool   is_2q_enabled() const;
    size_t ghost_hits() const;
    size_t promotions_2q() const;
    size_t pollution_quarantined() const;

    // fill the empty slots of every group with whole layers, front to back, until each group is full, once, after borrowing
    // LLAMA_MOE_CACHE_WARMUP=0 disables it
    void warmup();

    // borrowing: each device caches its last layers in the part of its compute buffer that only the large ubatches use
    // the graphs of small ubatches have the banks as their first tensors, the large ubatches overwrite them

    // the largest ubatch that copies no host experts to a device, 0 if none
    uint32_t borrow_n_tokens() const;

    // the same for one device of a model, before a cache exists: 0 also if the device cannot lend its compute buffer (see borrow_backends)
    static uint32_t borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev);

    // the devices that can lend their compute buffer
    std::vector<ggml_backend_t> borrow_backends() const;

    // borrow up to size bytes of the compute buffer of the device, once per context
    // plan_only: nothing moves to the compute buffer, borrow_size gives what would (for a model that is loaded without allocations)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only = false);
    bool borrow_active() const;

    // size of the experts that the compute buffer of a device holds, nullptr for all the devices
    size_t borrow_size(ggml_backend_dev_t dev) const;

    // the banks must be filled again, e.g. a graph without them used the compute buffer
    void borrow_invalidate();

    // add the banks to the graph of a small ubatch (decoder: not an encoder graph)
    void build_borrow(const llm_graph_context & g, bool decoder) const;

    llama_test_moe_cache_borrow_info borrow_info(ggml_backend_dev_t dev) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
