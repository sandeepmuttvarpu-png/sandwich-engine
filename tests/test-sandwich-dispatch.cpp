#include "ram_estimator.hpp"
#include "memory_watermark.hpp"
#include "prefetch_scheduler.hpp"
#include "ram_cache_layer.hpp"
#include "h2o_cache_compressor.hpp"
#include "paged_block_allocator.hpp"
#include "flash_decoding_scheduler.hpp"
#include "gpudirect_storage.hpp"
#include "sandwich_tui_backend.h"
#include "common.h"
#include "arg.h"
#include "log.h"
#include "unified_planner.hpp"
#include "model_descriptor.hpp"
#include "model_scanner.hpp"
#include "sandwich-peer.hpp"
#include "router.hpp"
#include "autotune.hpp"
#include "roofline_predictor.hpp"
#include "roofline_bench.hpp"
#include "runtime_memory_cache.hpp"
#include "../src/llama-ext.h"
#include "../src/llama-moe-cache-share.h"
#include "llama-cpp.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"

#include <cinttypes>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <unistd.h>

#define SANDWICH_TEST_CHECK(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "TEST ASSERTION FAILED: %s at %s:%d\n", #cond, __FILE__, __LINE__); \
            std::abort(); \
        } \
    } while (0)

using namespace sandwich::dispatch;

static void test_ram_estimator() {
    printf("[test_ram_estimator] Starting...\n");

    // 1. Host RAM sampling
    RealtimeRAMStats ram = RAMEstimator::sample_realtime_ram();
    SANDWICH_TEST_CHECK(ram.total_mb > 0);
    SANDWICH_TEST_CHECK(ram.available_mb > 0);
    SANDWICH_TEST_CHECK(ram.available_mb <= ram.total_mb);
    printf("  RAM: Total=%zu MB, Available=%zu MB, Free=%zu MB\n",
           (size_t)ram.total_mb, (size_t)ram.available_mb, (size_t)ram.free_mb);

    // 2. VRAM sampling
    RealtimeVRAMStats vram = RAMEstimator::sample_realtime_vram();
    if (vram.cuda_available) {
        SANDWICH_TEST_CHECK(vram.total_mb > 0);
        SANDWICH_TEST_CHECK(vram.free_mb <= vram.total_mb);
        printf("  VRAM: Detected %s (Total=%zu MB, Free=%zu MB)\n",
               vram.device_name.c_str(), (size_t)vram.total_mb, (size_t)vram.free_mb);
    } else {
        printf("  VRAM: No CUDA device active in current environment (handled gracefully)\n");
    }

    // 3. Footprint calculation using ModelCapabilityDescriptor (48-layer MoE fixture)
    sandwich::dispatch::ModelCapabilityDescriptor desc_fn;
    desc_fn.valid               = true;
    desc_fn.architecture        = "qwen3moe";
    desc_fn.total_model_bytes   = 70ULL * 1024ULL * 1024ULL * 1024ULL;
    desc_fn.total_layers        = 48;
    desc_fn.trunk_layers        = 48;
    desc_fn.n_ctx_train         = 65536;
    desc_fn.embedding_length    = 4096;
    desc_fn.is_moe              = true;
    desc_fn.max_routed_experts  = 64;
    desc_fn.max_active_experts  = 4;
    desc_fn.max_head_count_kv   = 8;
    desc_fn.max_head_dim_k      = 128;
    desc_fn.max_head_dim_v      = 128;
    desc_fn.layers.resize(48);
    for (uint32_t i = 0; i < 48; ++i) {
        auto & L = desc_fn.layers[i];
        L.layer_idx           = i;
        L.attn_kind           = sandwich::dispatch::LayerAttentionKind::FULL_KV;
        L.n_head              = 32;
        L.n_head_kv           = 8;
        L.head_dim_k          = 128;
        L.head_dim_v          = 128;
        L.ffn_kind            = sandwich::dispatch::LayerFfnKind::MOE;
        L.routed_expert_count = 64;
        L.active_expert_count = 4;
    }

    int ctx_64k = 65536;
    int ctx_4k  = 4096;

    ModelMemoryFootprint fp_turbo4 = RAMEstimator::calculate_footprint(desc_fn, ctx_64k, "turbo4");
    SANDWICH_TEST_CHECK(fp_turbo4.total_weights_mb > 0);
    SANDWICH_TEST_CHECK(fp_turbo4.kv_cache_mb > 0);
    SANDWICH_TEST_CHECK(fp_turbo4.estimated_total_mb >= fp_turbo4.total_weights_mb + fp_turbo4.kv_cache_mb);

    // KV cache scaling test: 64k context vs 4k context
    ModelMemoryFootprint fp_4k = RAMEstimator::calculate_footprint(desc_fn, ctx_4k, "turbo4");
    SANDWICH_TEST_CHECK(fp_turbo4.kv_cache_mb > fp_4k.kv_cache_mb);

    // KV quantization scaling: turbo2 vs turbo4
    ModelMemoryFootprint fp_turbo2 = RAMEstimator::calculate_footprint(desc_fn, ctx_64k, "turbo2");
    SANDWICH_TEST_CHECK(fp_turbo2.kv_cache_mb < fp_turbo4.kv_cache_mb);

    // 4. Real-time dynamic dispatch recommendation
    DynamicDispatchRecommendation rec = RAMEstimator::compute_realtime_dispatch(
        fp_turbo4, ram, vram, desc_fn, ctx_64k, 7800
    );
    SANDWICH_TEST_CHECK(rec.recommended_gpu_layers >= 0);
    SANDWICH_TEST_CHECK(rec.prefill_chunk_size > 0);
    printf("  Recommendation: %d GPU layers, chunk size %u, reason: %s\n",
           rec.recommended_gpu_layers, rec.prefill_chunk_size, rec.status_reason.c_str());

    printf("  [PASS] test_ram_estimator\n");
}

static void test_memory_watermarker() {
    printf("[test_memory_watermarker] Starting...\n");

    WatermarkThresholds thresholds;
    thresholds.vram_hwm_ratio = 0.90;
    thresholds.ram_hwm_ratio = 0.85;
    thresholds.ram_min_headroom_mb = 2048;

    MemoryWatermarker wm(thresholds);

    bool callback_triggered = false;
    wm.set_pressure_callback([&](WatermarkLevel lvl) {
        if (lvl == WatermarkLevel::CRITICAL_THROTTLE || lvl == WatermarkLevel::PRESSURE_WARNING) {
            callback_triggered = true;
        }
    });

    // Case 1: Healthy normal conditions
    RealtimeRAMStats normal_ram;
    normal_ram.total_mb = 32768;
    normal_ram.available_mb = 20000;
    normal_ram.free_mb = 18000;

    RealtimeVRAMStats normal_vram;
    normal_vram.cuda_available = true;
    normal_vram.total_mb = 8192;
    normal_vram.free_mb = 4096;

    WatermarkLevel lvl1 = wm.update_realtime(normal_ram, normal_vram);
    SANDWICH_TEST_CHECK(lvl1 == WatermarkLevel::NORMAL);
    SANDWICH_TEST_CHECK(!wm.is_throttled());
    SANDWICH_TEST_CHECK(!wm.is_critical());
    SANDWICH_TEST_CHECK(!callback_triggered);

    // Case 2: Severe RAM exhaustion (available memory drops below headroom)
    RealtimeRAMStats exhausted_ram = normal_ram;
    exhausted_ram.available_mb = 500; // < 2048 MB headroom

    WatermarkLevel lvl2 = wm.update_realtime(exhausted_ram, normal_vram);
    SANDWICH_TEST_CHECK(lvl2 == WatermarkLevel::CRITICAL_THROTTLE);
    SANDWICH_TEST_CHECK(wm.is_throttled());
    SANDWICH_TEST_CHECK(wm.is_critical());
    SANDWICH_TEST_CHECK(callback_triggered);

    // Adapt prefill chunk size under pressure
    uint32_t base_chunk = 512;
    uint32_t adapted = wm.adapt_prefill_chunk_size(base_chunk);
    SANDWICH_TEST_CHECK(adapted < base_chunk);

    // Case 3: Recovery back to normal
    RealtimeRAMStats recovered_ram = normal_ram;
    recovered_ram.available_mb = 22000;
    wm.update_realtime(recovered_ram, normal_vram);
    WatermarkTelemetry telem = wm.get_telemetry();
    SANDWICH_TEST_CHECK(telem.recovery_events > 0);

    printf("  [PASS] test_memory_watermarker\n");
}

static void test_prefetch_scheduler() {
    printf("[test_prefetch_scheduler] Starting...\n");

    // 1. Chunked Prefill Schedule calculation from ModelCapabilityDescriptor
    sandwich::dispatch::ModelCapabilityDescriptor desc;
    desc.valid              = true;
    desc.architecture       = "qwen3moe";
    desc.total_layers       = 48;
    desc.trunk_layers       = 48;
    desc.is_moe             = true;
    desc.max_routed_experts = 64;
    desc.max_active_experts = 4;

    int prompt_tokens = 4096;
    ChunkedPrefillSchedule sched = PrefetchScheduler::calculate_chunked_schedule(
        desc,
        prompt_tokens,
        6000,   // available_vram_mb
        64.0    // ddr5_bandwidth_gbps
    );

    SANDWICH_TEST_CHECK(sched.enabled == true);
    SANDWICH_TEST_CHECK(sched.chunk_size <= 512);
    SANDWICH_TEST_CHECK(sched.chunk_size > 0);
    SANDWICH_TEST_CHECK(sched.estimated_chunks == (uint32_t)std::ceil((double)prompt_tokens / sched.chunk_size));
    SANDWICH_TEST_CHECK(sched.est_chunk_ms > 0.0);
    printf("  Schedule: chunk_size=%u, chunks=%u, est_total=%.2fs\n",
           sched.chunk_size, sched.estimated_chunks, sched.est_total_prefill_s);

    // 2. Asymmetric Prefetch Worker Config from ModelCapabilityDescriptor
    AsymmetricPrefetchConfig cfg = PrefetchScheduler::calculate_prefetch_config(
        desc,
        8,  // p_cores
        8,  // e_cores
        true  // has_nvme_gen4
    );

    SANDWICH_TEST_CHECK(cfg.enabled == true);
    SANDWICH_TEST_CHECK(cfg.shared_dense_threads >= 2);
    SANDWICH_TEST_CHECK(cfg.moe_lookahead_threads >= 2);
    SANDWICH_TEST_CHECK(cfg.io_uring_queue_depth >= 64);
    SANDWICH_TEST_CHECK(cfg.lookahead_depth_layers >= 2);

    // 3. Flags synthesis
    std::string flags = PrefetchScheduler::synthesize_scheduler_flags(sched, cfg);
    SANDWICH_TEST_CHECK(!flags.empty());
    SANDWICH_TEST_CHECK(flags.find("-ub") != std::string::npos);
    SANDWICH_TEST_CHECK(flags.find("--chunked-prefill") != std::string::npos);
    printf("  Synthesized flags: %s\n", flags.c_str());

    printf("  [PASS] test_prefetch_scheduler\n");
}

static void test_ram_cache_layer() {
    printf("[test_ram_cache_layer] Starting...\n");

    // Allocate 4 MB test cache
    RAMCacheLayer cache(4);
    bool init_ok = cache.initialize();
    SANDWICH_TEST_CHECK(init_ok);

    RAMCacheStats s1 = cache.get_stats();
    SANDWICH_TEST_CHECK(s1.capacity_bytes == 4ULL * 1024ULL * 1024ULL);
    SANDWICH_TEST_CHECK(s1.cache_hits == 0);
    SANDWICH_TEST_CHECK(s1.cache_misses == 0);

    // Record cache hit and miss events
    cache.record_hit(65536);
    cache.record_hit(65536);
    cache.record_miss(65536);
    cache.record_eviction(65536);

    RAMCacheStats s2 = cache.get_stats();
    SANDWICH_TEST_CHECK(s2.cache_hits == 2);
    SANDWICH_TEST_CHECK(s2.cache_misses == 1);
    SANDWICH_TEST_CHECK(s2.evictions == 1);
    SANDWICH_TEST_CHECK(s2.hit_ratio > 0.60 && s2.hit_ratio < 0.70); // 2/3 = 66.7%

    cache.release();
    printf("  [PASS] test_ram_cache_layer\n");
}

static void test_h2o_cache_compressor() {
    printf("[test_h2o_cache_compressor] Starting...\n");

    H2OConfig cfg;
    cfg.enabled = true;
    cfg.sink_tokens = 4;
    cfg.heavy_hitters = 16;
    cfg.rolling_window = 16;
    cfg.max_budget = 36; // 4 sinks + 16 heavy + 16 window

    H2OCacheCompressor h2o(cfg);

    // Context length = 20 (below budget of 36) -> no eviction
    SANDWICH_TEST_CHECK(!h2o.needs_eviction(20));
    std::vector<int32_t> ev1 = h2o.compute_eviction_indices(20);
    SANDWICH_TEST_CHECK(ev1.empty());

    // Generate simulated attention distribution over 100 tokens
    size_t ctx_len = 100;
    std::vector<float> attn(ctx_len, 0.01f);
    // Spike attention on specific key tokens (e.g. tokens 10, 25, 42)
    attn[10] = 5.0f;
    attn[25] = 8.0f;
    attn[42] = 12.0f;

    h2o.accumulate_attention(attn);

    SANDWICH_TEST_CHECK(h2o.needs_eviction(ctx_len));
    std::vector<int32_t> ev_indices = h2o.compute_eviction_indices(ctx_len);
    SANDWICH_TEST_CHECK(!ev_indices.empty());

    // Total tokens minus evictions must be <= max_budget
    size_t retained_count = ctx_len - ev_indices.size();
    SANDWICH_TEST_CHECK(retained_count <= cfg.max_budget);

    // Verify Sinks (0..3) are NEVER evicted
    for (int32_t idx : ev_indices) {
        SANDWICH_TEST_CHECK(idx >= 4);
        SANDWICH_TEST_CHECK(idx < static_cast<int32_t>(ctx_len - cfg.rolling_window));
    }

    // Verify top Heavy Hitters (10, 25, 42) are retained
    std::vector<int32_t> retained = h2o.get_retained_indices(ctx_len);
    SANDWICH_TEST_CHECK(std::find(retained.begin(), retained.end(), 10) != retained.end());
    SANDWICH_TEST_CHECK(std::find(retained.begin(), retained.end(), 25) != retained.end());
    SANDWICH_TEST_CHECK(std::find(retained.begin(), retained.end(), 42) != retained.end());

    H2OTelemetry telem = h2o.get_telemetry();
    SANDWICH_TEST_CHECK(telem.total_evictions > 0);
    SANDWICH_TEST_CHECK(telem.compression_ratio > 1.0);
    printf("  H2O Telemetry: %s, compression ratio: %.2fx\n",
           telem.status_desc.c_str(), telem.compression_ratio);

    // Verify descriptor-driven H2O excludes SWA and recurrent layers
    sandwich::dispatch::ModelCapabilityDescriptor hybrid_desc;
    hybrid_desc.valid        = true;
    hybrid_desc.architecture = "qwen4exp";
    hybrid_desc.total_layers = 4;
    hybrid_desc.trunk_layers = 4;
    hybrid_desc.layers.resize(4);
    for (uint32_t i = 0; i < 4; ++i) {
        hybrid_desc.layers[i].layer_idx = i;
        hybrid_desc.layers[i].attn_kind = (i == 3)
            ? sandwich::dispatch::LayerAttentionKind::FULL_KV
            : sandwich::dispatch::LayerAttentionKind::RECURRENT_STATE;
    }
    H2OCacheCompressor hybrid_h2o(hybrid_desc, 4096);
    SANDWICH_TEST_CHECK(hybrid_h2o.get_config().enabled);
    SANDWICH_TEST_CHECK(hybrid_h2o.get_config().skipped_recurrent_layers == 3);
    SANDWICH_TEST_CHECK(hybrid_h2o.get_config().eligible_full_kv_layers.size() == 1);
    SANDWICH_TEST_CHECK(!hybrid_h2o.is_layer_eligible(0));
    SANDWICH_TEST_CHECK(!hybrid_h2o.is_layer_eligible(1));
    SANDWICH_TEST_CHECK(!hybrid_h2o.is_layer_eligible(2));
    SANDWICH_TEST_CHECK(hybrid_h2o.is_layer_eligible(3));

    // Pure SWA model must disable H2O completely
    sandwich::dispatch::ModelCapabilityDescriptor swa_only;
    swa_only.valid        = true;
    swa_only.architecture = "flint";
    swa_only.total_layers = 4;
    swa_only.trunk_layers = 4;
    swa_only.layers.resize(4);
    for (uint32_t i = 0; i < 4; ++i) {
        swa_only.layers[i].layer_idx = i;
        swa_only.layers[i].attn_kind = sandwich::dispatch::LayerAttentionKind::SLIDING_WINDOW;
        swa_only.layers[i].swa_window = 513;
    }
    H2OCacheCompressor swa_h2o(swa_only, 4096);
    SANDWICH_TEST_CHECK(!swa_h2o.get_config().enabled);
    SANDWICH_TEST_CHECK(swa_h2o.get_config().skipped_swa_layers == 4);
    SANDWICH_TEST_CHECK(!swa_h2o.is_layer_eligible(0));

    printf("  [PASS] test_h2o_cache_compressor\n");
}

static void test_paged_block_allocator() {
    printf("[test_paged_block_allocator] Starting...\n");

    PagedBlockConfig cfg;
    cfg.tokens_per_block = 16;
    cfg.total_blocks = 128; // 128 * 16 = 2048 tokens capacity

    PagedBlockAllocator alloc(cfg);

    // 1. Create Sequence and append tokens
    int32_t seq1 = alloc.create_sequence();
    SANDWICH_TEST_CHECK(seq1 > 0);

    // Append 40 tokens -> requires ceil(40/16) = 3 physical blocks
    bool ok1 = alloc.append_tokens(seq1, 40);
    SANDWICH_TEST_CHECK(ok1);
    SANDWICH_TEST_CHECK(alloc.get_sequence_tokens(seq1) == 40);

    std::vector<int32_t> tbl1 = alloc.get_block_table(seq1);
    SANDWICH_TEST_CHECK(tbl1.size() == 3);

    PagedBlockStats st1 = alloc.get_stats();
    SANDWICH_TEST_CHECK(st1.allocated_blocks == 3);
    SANDWICH_TEST_CHECK(st1.shared_blocks == 0);

    // 2. Fork Sequence (Copy-on-Write for Speculative Trees / Chat Prefix)
    int32_t seq2 = alloc.fork_sequence(seq1);
    SANDWICH_TEST_CHECK(seq2 > seq1);
    SANDWICH_TEST_CHECK(alloc.get_sequence_tokens(seq2) == 40);

    std::vector<int32_t> tbl2 = alloc.get_block_table(seq2);
    SANDWICH_TEST_CHECK(tbl2 == tbl1); // Shares identical physical blocks!

    PagedBlockStats st2 = alloc.get_stats();
    SANDWICH_TEST_CHECK(st2.allocated_blocks == 3); // Zero new blocks allocated!
    SANDWICH_TEST_CHECK(st2.shared_blocks == 3);    // All 3 blocks shared via refcount!

    // 3. Append to forked sequence (CoW test)
    bool ok2 = alloc.append_tokens(seq2, 10);
    SANDWICH_TEST_CHECK(ok2);
    SANDWICH_TEST_CHECK(alloc.get_sequence_tokens(seq2) == 50);

    // 4. Free sequence 1
    alloc.free_sequence(seq1);
    PagedBlockStats st3 = alloc.get_stats();
    SANDWICH_TEST_CHECK(st3.active_sequences == 1);

    // 5. Free sequence 2 -> all blocks returned to free list
    alloc.free_sequence(seq2);
    PagedBlockStats st4 = alloc.get_stats();
    SANDWICH_TEST_CHECK(st4.allocated_blocks == 0);
    SANDWICH_TEST_CHECK(st4.free_blocks == cfg.total_blocks);
    printf("  PagedAttention Stats: %s\n", st2.diagnostics.c_str());

    // 6. Verify descriptor-configured PagedBlockAllocator from KV budget and per-layer types
    sandwich::dispatch::ModelCapabilityDescriptor pdesc;
    pdesc.valid             = true;
    pdesc.architecture      = "flint";
    pdesc.total_layers      = 4;
    pdesc.trunk_layers      = 4;
    pdesc.n_ctx_train       = 32768;
    pdesc.swa_window        = 513;
    pdesc.has_swa           = true;
    pdesc.max_head_count_kv = 2;
    pdesc.max_head_dim_k    = 64;
    pdesc.max_head_dim_v    = 64;
    pdesc.layers.resize(4);
    for (uint32_t i = 0; i < 4; ++i) {
        pdesc.layers[i].layer_idx = i;
        pdesc.layers[i].n_head    = 8;
        pdesc.layers[i].n_head_kv = 2;
        pdesc.layers[i].head_dim_k = 64;
        pdesc.layers[i].head_dim_v = 64;
        pdesc.layers[i].attn_kind = (i < 3)
            ? sandwich::dispatch::LayerAttentionKind::SLIDING_WINDOW
            : sandwich::dispatch::LayerAttentionKind::FULL_KV;
        pdesc.layers[i].swa_window = (i < 3) ? 513u : 0u;
    }
    PagedBlockAllocator desc_alloc(pdesc, 4096, "turbo4", "turbo4", 16);
    const PagedBlockStats dst = desc_alloc.get_stats();
    SANDWICH_TEST_CHECK(dst.full_kv_layers == 1);
    SANDWICH_TEST_CHECK(dst.swa_layers == 3);
    SANDWICH_TEST_CHECK(dst.recurrent_layers == 0);
    SANDWICH_TEST_CHECK(dst.kv_budget_bytes == pdesc.kv_budget_bytes(4096, "turbo4", "turbo4"));
    SANDWICH_TEST_CHECK(dst.total_blocks >= 256);

    printf("  [PASS] test_paged_block_allocator\n");
}

static void test_flash_decoding_scheduler() {
    printf("[test_flash_decoding_scheduler] Starting...\n");

    // Case 1: Short context (512 tokens) -> Standard FlashAttention (disabled)
    FlashDecodingPlan p_short = FlashDecodingScheduler::calculate_plan(512, 32, 1024, 256);
    SANDWICH_TEST_CHECK(!p_short.enabled);
    SANDWICH_TEST_CHECK(p_short.num_splits == 1);
    SANDWICH_TEST_CHECK(p_short.active_sms_utilized == 1);

    // Case 2: Long context (65,536 tokens on 32-SM RTX 5050 Mobile)
    FlashDecodingPlan p_long = FlashDecodingScheduler::calculate_plan(65536, 32, 1024, 256);
    SANDWICH_TEST_CHECK(p_long.enabled);
    SANDWICH_TEST_CHECK(p_long.num_splits == 256); // 65536 / 256 = 256 chunks
    SANDWICH_TEST_CHECK(p_long.active_sms_utilized == 32); // All 32 SMs saturated!
    SANDWICH_TEST_CHECK(p_long.theoretical_speedup > 20.0);
    printf("  Flash-Decoding 64k: %s\n", p_long.diagnostics.c_str());

    // Case 2b: Moderate context (2,048 tokens on 32-SM RTX 5050 Mobile) -> Adaptive chunking
    FlashDecodingPlan p_mod = FlashDecodingScheduler::calculate_plan(2048, 32, 1024, 256);
    SANDWICH_TEST_CHECK(p_mod.enabled);
    SANDWICH_TEST_CHECK(p_mod.chunk_size == 64); // Scaled from 256 down to 64
    SANDWICH_TEST_CHECK(p_mod.active_sms_utilized == 32); // All 32 SMs saturated even at 2k context!
    SANDWICH_TEST_CHECK(p_mod.theoretical_speedup > 20.0);
    printf("  Flash-Decoding 2k Adaptive: %s\n", p_mod.diagnostics.c_str());

    // Case 3: Logarithmic reduction merge of partial reductions
    size_t head_dim = 128;
    std::vector<PartialAttentionReduction> partials;

    // Chunk 0: max logit 2.0, sum 10.0, pre-normalized output ō_0 = 1.0f
    PartialAttentionReduction r0;
    r0.max_logit = 2.0f;
    r0.sum_exp = 10.0f;
    r0.accum_out.assign(head_dim, 1.0f);
    partials.push_back(r0);

    // Chunk 1: max logit 5.0 (dominant chunk!), sum 20.0, pre-normalized output ō_1 = 3.0f
    PartialAttentionReduction r1;
    r1.max_logit = 5.0f;
    r1.sum_exp = 20.0f;
    r1.accum_out.assign(head_dim, 3.0f);
    partials.push_back(r1);

    std::vector<float> merged = FlashDecodingScheduler::merge_partial_reductions(partials, head_dim);
    SANDWICH_TEST_CHECK(merged.size() == head_dim);
    // Since chunk 1 has max_logit 5.0 vs 2.0 (e^(2-5) = e^-3 ~= 0.05), chunk 1 heavily dominates output
    SANDWICH_TEST_CHECK(merged[0] > 2.8f && merged[0] <= 3.0f);
    printf("  Logarithmic reduction verified: merged head[0] = %.4f (expected ~2.99f)\n", merged[0]);

    printf("  [PASS] test_flash_decoding_scheduler\n");
}

static void test_gpudirect_storage() {
    printf("[test_gpudirect_storage] Starting...\n");

    // 1. Test 4KB alignment arithmetic
    uint64_t aligned_off = 0;
    size_t aligned_len = 0;
    size_t pad = 0;

    GDSManager::align_bounds(0, 4096, 4096, aligned_off, aligned_len, pad);
    SANDWICH_TEST_CHECK(aligned_off == 0);
    SANDWICH_TEST_CHECK(aligned_len == 4096);
    SANDWICH_TEST_CHECK(pad == 0);

    GDSManager::align_bounds(100, 500, 4096, aligned_off, aligned_len, pad);
    SANDWICH_TEST_CHECK(aligned_off == 0);
    SANDWICH_TEST_CHECK(aligned_len == 4096);
    SANDWICH_TEST_CHECK(pad == 100);

    GDSManager::align_bounds(4500, 8192, 4096, aligned_off, aligned_len, pad);
    SANDWICH_TEST_CHECK(aligned_off == 4096);
    SANDWICH_TEST_CHECK(aligned_len == 12288);
    SANDWICH_TEST_CHECK(pad == (4500 - 4096));

    // 2. Test initialization and diagnostics
    GDSConfig cfg;
    cfg.enabled = true;
    GDSManager gds(cfg);
    SANDWICH_TEST_CHECK(gds.is_active());

    GDSStatus st = gds.get_status();
    SANDWICH_TEST_CHECK(st.enabled);
    SANDWICH_TEST_CHECK(!st.backend_name.empty());
    printf("  Initial GDS Backend: %s\n", st.backend_name.c_str());

    // 3. Test direct DMA transfer on a temporary file
    char tmp_path[] = "/tmp/sandwich_gds_test_XXXXXX";
    int tmp_fd = mkstemp(tmp_path);
    SANDWICH_TEST_CHECK(tmp_fd >= 0);

    // Populate file with 16KB of pseudo-random known data
    const size_t file_size = 16384;
    std::vector<uint8_t> test_data(file_size);
    for (size_t i = 0; i < file_size; ++i) {
        test_data[i] = static_cast<uint8_t>((i * 31 + 17) & 0xFF);
    }
    ssize_t written = write(tmp_fd, test_data.data(), file_size);
    SANDWICH_TEST_CHECK(written == static_cast<ssize_t>(file_size));
    fsync(tmp_fd);

    // Test Case A: Aligned 4096 byte read
    std::vector<uint8_t> read_buf_a(4096, 0);
    GDSTransferRequest req_a;
    req_a.fd = tmp_fd;
    req_a.file_offset = 4096;
    req_a.length = 4096;
    req_a.dest_ptr = read_buf_a.data();
    req_a.is_gpu_vram = false;

    GDSTransferResult res_a = gds.transfer(req_a);
    SANDWICH_TEST_CHECK(res_a.success);
    SANDWICH_TEST_CHECK(res_a.bytes_transferred == 4096);
    SANDWICH_TEST_CHECK(std::memcmp(read_buf_a.data(), test_data.data() + 4096, 4096) == 0);

    // Test Case B: Unaligned read (offset 512, length 1024)
    std::vector<uint8_t> read_buf_b(1024, 0);
    GDSTransferRequest req_b;
    req_b.fd = tmp_fd;
    req_b.file_offset = 512;
    req_b.length = 1024;
    req_b.dest_ptr = read_buf_b.data();
    req_b.is_gpu_vram = false;

    GDSTransferResult res_b = gds.transfer(req_b);
    SANDWICH_TEST_CHECK(res_b.success);
    SANDWICH_TEST_CHECK(res_b.bytes_transferred == 1024);
    SANDWICH_TEST_CHECK(std::memcmp(read_buf_b.data(), test_data.data() + 512, 1024) == 0);

    // 4. Test Batch DMA transfers
    std::vector<uint8_t> batch_buf(4096 * 2, 0);
    std::vector<GDSTransferRequest> batch_reqs(2);
    batch_reqs[0].fd = tmp_fd;
    batch_reqs[0].file_offset = 0;
    batch_reqs[0].length = 4096;
    batch_reqs[0].dest_ptr = batch_buf.data();

    batch_reqs[1].fd = tmp_fd;
    batch_reqs[1].file_offset = 8192;
    batch_reqs[1].length = 4096;
    batch_reqs[1].dest_ptr = batch_buf.data() + 4096;

    auto batch_results = gds.transfer_batch(batch_reqs);
    SANDWICH_TEST_CHECK(batch_results.size() == 2);
    SANDWICH_TEST_CHECK(batch_results[0].success && batch_results[0].bytes_transferred == 4096);
    SANDWICH_TEST_CHECK(batch_results[1].success && batch_results[1].bytes_transferred == 4096);

    // Cleanup temp file
    close(tmp_fd);
    unlink(tmp_path);

    // 5. Test metrics & diagnostics
    GDSStatus st_after = gds.get_status();
    SANDWICH_TEST_CHECK(st_after.total_transfers == 4); // req_a + req_b + 2 batch
    SANDWICH_TEST_CHECK(st_after.total_bytes == (4096 + 1024 + 4096 + 4096));
    printf("  Diagnostics after transfers: %s\n", st_after.diagnostics.c_str());

    gds.reset_metrics();
    SANDWICH_TEST_CHECK(gds.get_status().total_transfers == 0);
    SANDWICH_TEST_CHECK(gds.get_status().total_bytes == 0);

    // 6. Test Error Handling
    GDSTransferRequest req_err;
    req_err.fd = -1;
    req_err.dest_ptr = read_buf_a.data();
    req_err.length = 4096;
    GDSTransferResult res_err = gds.transfer(req_err);
    SANDWICH_TEST_CHECK(!res_err.success);

    printf("  [PASS] test_gpudirect_storage\n");
}

static void test_strata_backend() {
    printf("[test_strata_backend] Starting...\n");

    // 1. Model & Drafter Discovery
    auto models = sandwich::tui::strata_discover_models();
    const std::string model_path = models.empty() ? "/tmp/synthetic-model.gguf" : models[0];
    if (models.empty()) {
        printf("  [SKIP] No local target GGUF found; using synthetic model path for CLI synthesis\n");
    } else {
        printf("  Discovered %zu models (Default: %s)\n", models.size(), models[0].c_str());
    }

    auto drafters = sandwich::tui::strata_discover_drafters();
    const std::string drafter_path = drafters.empty() ? "/tmp/synthetic-drafter.gguf" : drafters[0];
    if (drafters.empty()) {
        printf("  [SKIP] No local drafter GGUF found; using synthetic drafter path for CLI synthesis\n");
    } else {
        printf("  Discovered %zu drafters (Default: %s)\n", drafters.size(), drafters[0].c_str());
    }

    // 2. Hardware Telemetry & Memory Wrappers
    uint64_t free_vram = 0, total_vram = 0;
    sandwich::tui::strata_get_vram_usage(free_vram, total_vram);
    SANDWICH_TEST_CHECK(free_vram <= total_vram);
    if (total_vram > 0) {
        printf("  VRAM: Total=%zu MB, Free=%zu MB\n", (size_t)(total_vram / (1024*1024)), (size_t)(free_vram / (1024*1024)));
    } else {
        printf("  VRAM: none (CPU-only host; no fabricated fallback)\n");
    }

    sandwich::tui::StrataTelemetry telem = sandwich::tui::strata_get_telemetry();
    if (total_vram > 0) {
        SANDWICH_TEST_CHECK(telem.vram_total_mib > 0.0);
    } else {
        SANDWICH_TEST_CHECK(telem.vram_total_mib == 0.0 && telem.vram_used_mib == 0.0);
    }
    printf("  Telemetry HUD: VRAM=%.1f/%.1f MiB, Decode=%.2f tok/s, Latency=%.1f ms\n",
           telem.vram_used_mib, telem.vram_total_mib, telem.decode_tokens_per_sec, telem.latency_ms);

    // 3. Auto-Dispatch Command Synthesis
    sandwich::tui::StrataInferenceConfig auto_cfg;
    auto_cfg.model_path = model_path;
    auto_cfg.auto_mode = true;
    auto_cfg.n_ctx = 4096;
    auto_cfg.n_threads = 6;
    auto_cfg.n_gpu_layers = 14;

    std::string auto_cmd = sandwich::tui::strata_construct_cli_command(auto_cfg);
    SANDWICH_TEST_CHECK(auto_cmd.find("--sandwich-auto") != std::string::npos);
    SANDWICH_TEST_CHECK(auto_cmd.find("-m ") != std::string::npos);
    // Regression: auto path must reference a drafter via -md, never the target model.
    auto_cfg.drafter_path = drafter_path;
    auto_cfg.drafter_gpu_layers = 99;
    std::string auto_cmd_drafter = sandwich::tui::strata_construct_cli_command(auto_cfg);
    SANDWICH_TEST_CHECK(auto_cmd_drafter.find("-md \"" + drafter_path + "\"") != std::string::npos);
    SANDWICH_TEST_CHECK(auto_cmd_drafter.find("-md \"" + model_path + "\"") == std::string::npos);
    printf("  Auto-Dispatch Command synthesized: %s\n", auto_cmd.c_str());

    // 4. Manual Configuration Command Synthesis
    sandwich::tui::StrataInferenceConfig manual_cfg;
    manual_cfg.model_path = model_path;
    manual_cfg.auto_mode = false;
    manual_cfg.n_ctx = 4096;
    manual_cfg.n_threads = 6;
    manual_cfg.n_gpu_layers = 14;
    manual_cfg.drafter_path = drafter_path;
    manual_cfg.drafter_gpu_layers = 99;
    manual_cfg.moe_cache_slots = 16;
    manual_cfg.moe_warm_ram_mb = 16552;
    manual_cfg.ctk = "turbo4";
    manual_cfg.ctv = "turbo4";
    manual_cfg.io_uring = true;
    manual_cfg.moe_2q = true;
    manual_cfg.moe_exchange_rot = true;

    std::string manual_cmd = sandwich::tui::strata_construct_cli_command(manual_cfg);
    SANDWICH_TEST_CHECK(manual_cmd.find("-ngl 14") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("-t 6") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("-c 4096") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("-ngld 99") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("--moe-cache-slots 16") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("--moe-warm-ram-mb 16552") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("-ctk turbo4") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("--io-uring") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("--moe-2q") != std::string::npos);
    SANDWICH_TEST_CHECK(manual_cmd.find("--moe-exchange-rot") != std::string::npos);
    printf("  Manual Configuration Command synthesized successfully.\n");

    // 5. Host RAM usage and Telemetry Bounds Validation
    uint64_t rss_bytes = sandwich::tui::strata_get_ram_usage();
    SANDWICH_TEST_CHECK(rss_bytes > 0);
    printf("  Host RAM RSS measured: %zu MB\n", (size_t)(rss_bytes / (1024 * 1024)));

    SANDWICH_TEST_CHECK(telem.moe_cache_hit_rate_pct >= 0.0 && telem.moe_cache_hit_rate_pct <= 100.0);
    SANDWICH_TEST_CHECK(telem.vram_used_mib >= 0.0);
    SANDWICH_TEST_CHECK(telem.ram_rss_mib >= 0.0);

    // 6. Path handling edge cases with whitespace quoting
    sandwich::tui::StrataInferenceConfig edge_cfg = manual_cfg;
    edge_cfg.model_path = "/tmp/test model with spaces.gguf";
    edge_cfg.drafter_path = "/tmp/drafter with spaces.gguf";
    std::string edge_cmd = sandwich::tui::strata_construct_cli_command(edge_cfg);
    SANDWICH_TEST_CHECK(edge_cmd.find("-m \"/tmp/test model with spaces.gguf\"") != std::string::npos);
    SANDWICH_TEST_CHECK(edge_cmd.find("-md \"/tmp/drafter with spaces.gguf\"") != std::string::npos);
    printf("  Whitespace path quoting verified in command synthesis.\n");

    // 7. Config and Telemetry Invariant Defaults
    sandwich::tui::StrataInferenceConfig def_cfg;
    SANDWICH_TEST_CHECK(def_cfg.auto_mode == true);
    SANDWICH_TEST_CHECK(def_cfg.n_ctx == 4096);
    SANDWICH_TEST_CHECK(def_cfg.n_threads == 6);
    SANDWICH_TEST_CHECK(def_cfg.n_gpu_layers == 14);
    SANDWICH_TEST_CHECK(def_cfg.drafter_gpu_layers == 99);
    SANDWICH_TEST_CHECK(def_cfg.ctk == "turbo4");
    SANDWICH_TEST_CHECK(def_cfg.ctv == "turbo4");
    SANDWICH_TEST_CHECK(def_cfg.io_uring == true);
    SANDWICH_TEST_CHECK(def_cfg.moe_2q == true);
    SANDWICH_TEST_CHECK(def_cfg.moe_exchange_rot == true);
    printf("  Config invariant defaults verified.\n");

    // 8. Architecture MoE vs Dense Classification strictly from GGUF descriptor (never filename!)
    {
        namespace fs = std::filesystem;
        const fs::path moe_tmp = fs::temp_directory_path() / ("sandwich_strata_moe_" + std::to_string((int) getpid()));
        fs::remove_all(moe_tmp);
        fs::create_directories(moe_tmp);

        // Dense GGUF misleadingly named with MoE keywords
        const fs::path fake_moe_name = moe_tmp / "dense-named-qwen-a3b-mixtral-moe.gguf";
        {
            struct gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "llama");
            gguf_set_val_u32(g, "llama.block_count", 4);
            gguf_set_val_u32(g, "llama.attention.head_count", 8);
            gguf_set_val_u32(g, "llama.attention.head_count_kv", 2);
            gguf_set_val_u32(g, "llama.embedding_length", 256);
            SANDWICH_TEST_CHECK(gguf_write_to_file(g, fake_moe_name.c_str(), true));
            gguf_free(g);
        }
        // MoE GGUF misleadingly named with dense keywords
        const fs::path fake_dense_name = moe_tmp / "dense-dolphin-mistral-7b.gguf";
        {
            struct gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "qwen3moe");
            gguf_set_val_u32(g, "qwen3moe.block_count", 4);
            gguf_set_val_u32(g, "qwen3moe.expert_count", 64);
            gguf_set_val_u32(g, "qwen3moe.expert_used_count", 4);
            gguf_set_val_u32(g, "qwen3moe.attention.head_count", 8);
            gguf_set_val_u32(g, "qwen3moe.attention.head_count_kv", 2);
            gguf_set_val_u32(g, "qwen3moe.embedding_length", 256);
            SANDWICH_TEST_CHECK(gguf_write_to_file(g, fake_dense_name.c_str(), true));
            gguf_free(g);
        }
        SANDWICH_TEST_CHECK(!sandwich::tui::strata_is_model_moe(fake_moe_name.string()));
        SANDWICH_TEST_CHECK(sandwich::tui::strata_is_model_moe(fake_dense_name.string()));
        fs::remove_all(moe_tmp);
    }
    if (const char * model_root = std::getenv("SANDWICH_MODEL_ROOT"); model_root && model_root[0] != '\0') {
        namespace fs = std::filesystem;
        const fs::path dolphin = fs::path(model_root) / "dense/dolphin-2.8-mistral-7b-v02-GGUF/dolphin-2.8-mistral-7b-v02-Q4_K_S.gguf";
        if (fs::exists(dolphin)) {
            SANDWICH_TEST_CHECK(!sandwich::tui::strata_is_model_moe(dolphin.string()));
        }
        const fs::path qwen36 = fs::path(model_root) / "moe/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf";
        if (fs::exists(qwen36)) {
            SANDWICH_TEST_CHECK(sandwich::tui::strata_is_model_moe(qwen36.string()));
        }
    } else {
        printf("  [SKIP] Optional real-model MoE/Dense check (SANDWICH_MODEL_ROOT not set).\n");
    }
    printf("  Model MoE vs Dense classification verified.\n");

    // 9. Terminal Markdown-LITE Formatter & OSC52 Copy Sequences
    std::string md_sample = "Here is **bold** text and `inline code`.\n```\nint y = 42;\n```";
    std::string formatted_md = sandwich::tui::strata_format_markdown_lite(md_sample);
    SANDWICH_TEST_CHECK(formatted_md.find("\033[1m") != std::string::npos);
    SANDWICH_TEST_CHECK(formatted_md.find("\033[7m") != std::string::npos);
    SANDWICH_TEST_CHECK(formatted_md.find("┌─── code") != std::string::npos);
    SANDWICH_TEST_CHECK(formatted_md.find("└────────") != std::string::npos);

    std::string osc52 = sandwich::tui::strata_make_osc52_copy_sequence("echo 'sandwich'");
    SANDWICH_TEST_CHECK(osc52.rfind("\033]52;c;", 0) == 0);
    SANDWICH_TEST_CHECK(osc52.back() == '\a');
    printf("  Terminal Markdown-LITE formatter & OSC52 clipboard sequence verified.\n");

    printf("  [PASS] test_strata_backend\n");
}

static void test_multi_shard_size_aggregation() {
    printf("[test_multi_shard_size_aggregation] Starting...\n");
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_shard_test_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    auto write_dummy = [](const fs::path & p, size_t nbytes) {
        std::ofstream f(p, std::ios::binary);
        SANDWICH_TEST_CHECK(f.is_open());
        std::vector<char> buf(nbytes, 'S');
        f.write(buf.data(), (std::streamsize) buf.size());
        SANDWICH_TEST_CHECK(f.good());
    };

    // 1. Unsharded file
    const fs::path single_path = tmp_dir / "model-single.gguf";
    write_dummy(single_path, 4096);
    SANDWICH_TEST_CHECK(sandwich_total_gguf_file_bytes(single_path.string()) == 4096);

    // 2. Canonical split naming (-00001-of-00002.gguf + -00002-of-00002.gguf) with only primary path passed
    const fs::path shard1 = tmp_dir / "Qwen3.8-Flash-Next-Q4_K_S-00001-of-00002.gguf";
    const fs::path shard2 = tmp_dir / "Qwen3.8-Flash-Next-Q4_K_S-00002-of-00002.gguf";
    write_dummy(shard1, 10000);
    write_dummy(shard2, 6100);

    common_params_model split_model;
    split_model.path = shard1.string();
    SANDWICH_TEST_CHECK(sandwich_total_gguf_file_bytes(shard1.string()) == 16100);
    SANDWICH_TEST_CHECK(sandwich_total_model_file_bytes(split_model) == 16100);

    // 3. Explicit shards list with duplicate path is deduplicated cleanly
    common_params_model explicit_model;
    explicit_model.path = shard1.string();
    explicit_model.shards = { shard1.string(), shard2.string(), shard2.string() };
    SANDWICH_TEST_CHECK(sandwich_total_model_file_bytes(explicit_model) == 16100);

    // 4. Missing sibling shard gracefully sums existing shards
    fs::remove(shard2);
    SANDWICH_TEST_CHECK(sandwich_total_gguf_file_bytes(shard1.string()) == 10000);

    fs::remove_all(tmp_dir);
    printf("  [PASS] test_multi_shard_size_aggregation\n");
}

static void test_dense_auto_dispatch_regressions() {
    printf("[test_dense_auto_dispatch_regressions] Starting...\n");
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_dense_dispatch_test_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    auto write_synthetic_dense_gguf = [](const fs::path & p, uint32_t blocks, uint64_t sparse_total_bytes) {
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        gguf_set_val_str(g, "general.architecture", "llama");
        gguf_set_val_u32(g, "llama.block_count", blocks);
        gguf_set_val_u32(g, "llama.attention.head_count", 32);
        gguf_set_val_u32(g, "llama.attention.head_count_kv", 8);
        gguf_set_val_u32(g, "llama.embedding_length", 4096);
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), /*only_meta =*/ true));
        gguf_free(g);
        if (sparse_total_bytes > 0) {
            const uint64_t actual = (uint64_t) fs::file_size(p);
            if (sparse_total_bytes > actual) {
                fs::resize_file(p, sparse_total_bytes);
            }
        }
    };

    const char * prev_disable = std::getenv("SANDWICH_AUTOTUNE_DISABLE");
    const std::string saved_disable = prev_disable ? prev_disable : "";
    setenv("SANDWICH_AUTOTUNE_DISABLE", "1", 1);

    const RealtimeVRAMStats vram = RAMEstimator::sample_realtime_vram();

    // 1. Compatible drafter sitting beside target + full-fit (-1 sentinel) dense GGUF (~2 GiB sparse)
    const fs::path small_target = tmp_dir / "small-dense-7b.gguf";
    const fs::path small_draft  = tmp_dir / "small-dense-draft.gguf";
    write_synthetic_dense_gguf(small_target, 32, 2000ULL * 1024ULL * 1024ULL);
    write_synthetic_dense_gguf(small_draft,   4,  300ULL * 1024ULL * 1024ULL);

    {
        common_params params;
        params.sandwich_auto = true;
        params.model.path = small_target.string();
        params.n_ctx = 4096;
        params.jit_down_quant = false;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };

        sandwich_auto_dispatch(params);

        // Correctness: CPU fallback must never silently force Q2_K down-quantization
        SANDWICH_TEST_CHECK(params.sandwich_dispatched);
        SANDWICH_TEST_CHECK(!params.jit_down_quant);
        // Flag contract: explicit `--spec-type none` must disable drafter scan and N-gram fallback
        SANDWICH_TEST_CHECK(params.speculative.draft.mparams.path.empty());
        SANDWICH_TEST_CHECK(params.speculative.types.size() == 1 &&
                            params.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE);
        if (vram.cuda_available && vram.free_mb >= 4000) {
            // Sentinel -1 (100% VRAM fit) must resolve to full GPU offload (99), never 0
            SANDWICH_TEST_CHECK(params.n_gpu_layers == 99);
            printf("  Full-fit dense offload: ngl=%d, jit_down_quant=%d\n",
                   params.n_gpu_layers, (int) params.jit_down_quant);
        }
    }

    // 2. Large partial-fit dense GGUF (28 GiB sparse, 60 blocks): <= 30% fit ratio must retain
    //    partial GPU layers (never push_to_ram -> ngl 0) and preserve jit_down_quant = false.
    const fs::path large_target = tmp_dir / "large-dense-30b.gguf";
    write_synthetic_dense_gguf(large_target, 60, 28000ULL * 1024ULL * 1024ULL);
    {
        common_params params;
        params.sandwich_auto = true;
        params.model.path = large_target.string();
        params.n_ctx = 4096;
        params.jit_down_quant = false;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };

        sandwich_auto_dispatch(params);

        SANDWICH_TEST_CHECK(params.sandwich_dispatched);
        SANDWICH_TEST_CHECK(!params.jit_down_quant);
        SANDWICH_TEST_CHECK(params.speculative.types.size() == 1 &&
                            params.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE);
        if (vram.cuda_available && vram.free_mb >= 4000) {
            SANDWICH_TEST_CHECK(params.n_gpu_layers > 0 && params.n_gpu_layers < 60);
            printf("  Partial-fit dense offload: ngl=%d/60, jit_down_quant=%d\n",
                   params.n_gpu_layers, (int) params.jit_down_quant);
        }
    }

    if (prev_disable) {
        setenv("SANDWICH_AUTOTUNE_DISABLE", saved_disable.c_str(), 1);
    } else {
        unsetenv("SANDWICH_AUTOTUNE_DISABLE");
    }

    fs::remove_all(tmp_dir);
    printf("  [PASS] test_dense_auto_dispatch_regressions\n");
}

static void test_dynamic_vram_ceiling_occupied() {
    printf("[test_dynamic_vram_ceiling_occupied] Starting...\n");
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_vram_occ_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    const fs::path model_path = tmp_dir / "dense-2gb.gguf";
    struct gguf_context * g = gguf_init_empty();
    SANDWICH_TEST_CHECK(g != nullptr);
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 32);
    gguf_set_val_u32(g, "llama.attention.head_count", 32);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", 8);
    gguf_set_val_u32(g, "llama.embedding_length", 4096);
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    const char * toks[2] = { "<unk>", "<s>" };
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
    SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
    gguf_free(g);
    fs::resize_file(model_path, 2000ULL * 1024ULL * 1024ULL);

    // 1. Idle 8 GB GPU (7,767 MiB CUDA, 2 MiB used -> 7,765 MiB free): fits 100% -> ngl=99
    sandwich::dispatch::DispatchRequest req_idle;
    req_idle.model.path = model_path.string();
    req_idle.n_ctx = 4096;
    req_idle.explicit_non_model_spec = true;
    req_idle.override_total_vram_mb = 7767;
    req_idle.override_free_vram_mb  = 7765;
    req_idle.override_avail_ram_mb  = 18000;
    const auto plan_idle = sandwich::dispatch::plan_auto_dispatch(req_idle);
    SANDWICH_TEST_CHECK(plan_idle.valid);
    SANDWICH_TEST_CHECK(plan_idle.vram_ceiling_mb == 7800);
    SANDWICH_TEST_CHECK(plan_idle.vram_runtime_available_mb == 7765 - 351);
    SANDWICH_TEST_CHECK(plan_idle.gpu_layers == 99);
    SANDWICH_TEST_CHECK(plan_idle.flash_attn_native_quants == true);
    SANDWICH_TEST_CHECK(llama_context_default_params().flash_attn_native_quants == true);

    sandwich::dispatch::DispatchRequest req_no_gpu = req_idle;
    req_no_gpu.override_total_vram_mb = 0;
    req_no_gpu.override_free_vram_mb  = 0;
    const auto plan_no_gpu = sandwich::dispatch::plan_auto_dispatch(req_no_gpu);
    SANDWICH_TEST_CHECK(plan_no_gpu.valid);
    SANDWICH_TEST_CHECK(plan_no_gpu.flash_attn_native_quants == false);

    // 2. 6,130 MiB occupied by external process (e.g. LM Studio) -> free = 1,635 MiB
    //    runtime_available = min(7800, 1635 - 351) = 1,284 MiB -> planner MUST reduce offload, not OOM
    sandwich::dispatch::DispatchRequest req_occ = req_idle;
    req_occ.override_free_vram_mb = 7765 - 6130; // 1,635 MiB free
    const auto plan_occ = sandwich::dispatch::plan_auto_dispatch(req_occ);
    SANDWICH_TEST_CHECK(plan_occ.valid);
    SANDWICH_TEST_CHECK(plan_occ.vram_ceiling_mb == 7800);
    SANDWICH_TEST_CHECK(plan_occ.vram_runtime_available_mb == 1635 - 351);
    SANDWICH_TEST_CHECK(plan_occ.gpu_layers < 32);
    printf("  Occupied 6130 MiB -> ceiling=%ld, runtime_avail=%ld, reduced ngl=%d\n",
           (long) plan_occ.vram_ceiling_mb, (long) plan_occ.vram_runtime_available_mb, plan_occ.gpu_layers);

    fs::remove_all(tmp_dir);
    printf("  [PASS] test_dynamic_vram_ceiling_occupied\n");
}

static void test_moe_full_fit_disables_tiering() {
    printf("[test_moe_full_fit_disables_tiering] Starting...\n");
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_moe_fit_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    const fs::path model_path = tmp_dir / "moe-90pct.gguf";
    struct gguf_context * g = gguf_init_empty();
    SANDWICH_TEST_CHECK(g != nullptr);
    gguf_set_val_str(g, "general.architecture", "qwen35moe");
    gguf_set_val_u32(g, "qwen35moe.block_count", 28);
    gguf_set_val_u32(g, "qwen35moe.attention.head_count", 16);
    gguf_set_val_u32(g, "qwen35moe.attention.head_count_kv", 4);
    gguf_set_val_u32(g, "qwen35moe.embedding_length", 2048);
    gguf_set_val_u32(g, "general.expert_count", 64);
    gguf_set_val_u32(g, "qwen35moe.expert_count", 64);
    gguf_set_val_u32(g, "qwen35moe.expert_used_count", 6);
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    const char * toks[2] = { "<unk>", "<s>" };
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
    SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
    gguf_free(g);
    // 90% of 7,414 MiB runtime ceiling = 6,672 MiB
    fs::resize_file(model_path, 6672ULL * 1024ULL * 1024ULL);

    sandwich::dispatch::DispatchRequest req;
    req.model.path = model_path.string();
    req.n_ctx = 4096;
    req.explicit_non_model_spec = true;
    req.override_total_vram_mb = 7767;
    req.override_free_vram_mb  = 7765;
    req.override_avail_ram_mb  = 18000;
    const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
    SANDWICH_TEST_CHECK(plan.valid);
    SANDWICH_TEST_CHECK(plan.is_moe);
    SANDWICH_TEST_CHECK(plan.gpu_layers == 99);
    SANDWICH_TEST_CHECK(!plan.moe_cpu_override);
    SANDWICH_TEST_CHECK(!plan.moe_3tier);
    SANDWICH_TEST_CHECK(!plan.moe_2q);
    SANDWICH_TEST_CHECK(plan.moe_cache_slots == 0);
    SANDWICH_TEST_CHECK(plan.moe_cache_size == 0);
    SANDWICH_TEST_CHECK(plan.moe_warm_ram_mb == 0);
    SANDWICH_TEST_CHECK(!plan.sched_async_cpu);
    SANDWICH_TEST_CHECK(plan.moe_prefetch_threads == 0);

    fs::remove_all(tmp_dir);
    printf("  [PASS] test_moe_full_fit_disables_tiering\n");
}

static void test_all_vram_paths_agree() {
    printf("[test_all_vram_paths_agree] Starting...\n");
    namespace fs = std::filesystem;

    // Fixed host fixture: 7,767 MiB CUDA total, 7,765 MiB idle free -> effective ceiling = 7,414 MiB
    const uint64_t total_mb = 7767;
    const uint64_t free_mb  = 7765;
    const uint64_t expected = sandwich::dispatch::effective_vram_ceiling_mb(total_mb, free_mb);
    SANDWICH_TEST_CHECK(expected == 7414);

    // 1. Unified planner
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_agree_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    const fs::path model_path = tmp_dir / "agree.gguf";
    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 32);
    gguf_set_val_u32(g, "llama.attention.head_count", 32);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", 8);
    gguf_set_val_u32(g, "llama.embedding_length", 4096);
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    const char * toks[2] = { "<unk>", "<s>" };
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
    SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
    gguf_free(g);

    sandwich::dispatch::DispatchRequest req;
    req.model.path = model_path.string();
    req.n_ctx = 4096;
    req.explicit_non_model_spec = true;
    req.override_total_vram_mb = (int64_t) total_mb;
    req.override_free_vram_mb  = (int64_t) free_mb;
    req.override_avail_ram_mb  = 18000;
    const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
    SANDWICH_TEST_CHECK(plan.valid);
    SANDWICH_TEST_CHECK((uint64_t) plan.vram_runtime_available_mb == expected);
    SANDWICH_TEST_CHECK((uint64_t) plan.safe_vram_cap_mb == expected);

    // 2. RAMEstimator
    RealtimeRAMStats ram{};
    ram.total_mb = 24000;
    ram.available_mb = 16000;
    ram.free_mb = 16000;
    RealtimeVRAMStats vram{};
    vram.cuda_available = true;
    vram.total_mb = total_mb;
    vram.free_mb = free_mb;
    auto desc_agree = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(model_path.string());
    desc_agree.total_model_bytes = 2000ULL * 1024 * 1024;
    ModelMemoryFootprint fp = RAMEstimator::calculate_footprint(desc_agree, 4096, "turbo4");
    DynamicDispatchRecommendation rec = RAMEstimator::compute_realtime_dispatch(fp, ram, vram, desc_agree, 4096);
    SANDWICH_TEST_CHECK(rec.target_vram_budget_mb == expected);

    // 3. MemoryWatermarker
    MemoryWatermarker wm;
    SANDWICH_TEST_CHECK(wm.get_dynamic_vram_limit_mb(free_mb) == expected);

    // 4. fit_params default margin
    common_params def_params;
    SANDWICH_TEST_CHECK(def_params.fit_params_target[0] == sandwich::dispatch::VRAM_RESERVE_MB * 1024ULL * 1024ULL);
    SANDWICH_TEST_CHECK(std::min<uint64_t>(sandwich::dispatch::DGPU_VRAM_CEILING_MB,
                                           free_mb - def_params.fit_params_target[0] / (1024ULL * 1024ULL)) == expected);

    // 5. sandwich_peer_mesh
    sandwich_peer_config pcfg;
    sandwich_peer_mesh mesh(pcfg);
    mesh.set_local_vram(free_mb);
    SANDWICH_TEST_CHECK(mesh.solve_heterogeneous_topology(10, 7414));
    SANDWICH_TEST_CHECK(mesh.local_end_layer() == 10); // fits 100% at 7,414 MiB effective ceiling

    // 6. HardwareProfiler ceiling helper
    SANDWICH_TEST_CHECK(sandwich::dispatch::effective_vram_ceiling_mb(total_mb, free_mb) == expected);

    fs::remove_all(tmp_dir);
    printf("  All 6 VRAM paths agreed on effective ceiling = %zu MiB\n", (size_t) expected);
    printf("  [PASS] test_all_vram_paths_agree\n");
}

static void test_low_host_memory_budget() {
    printf("Testing dynamic host RAM budget under low MemAvailable...\n");
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_low_host_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    const fs::path model_path = tmp_dir / "moe_large.gguf";
    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qwen3moe");
    gguf_set_val_u32(g, "qwen3moe.block_count", 32);
    gguf_set_val_u32(g, "qwen3moe.expert_count", 128);
    gguf_set_val_u32(g, "qwen3moe.attention.head_count", 32);
    gguf_set_val_u32(g, "qwen3moe.attention.head_count_kv", 4);
    gguf_set_val_u32(g, "qwen3moe.embedding_length", 2048);
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    const char * toks[2] = { "<unk>", "<s>" };
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
    SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
    gguf_free(g);
    fs::resize_file(model_path, 14ULL * 1024 * 1024 * 1024);

    // 1. Helper unit check
    SANDWICH_TEST_CHECK(sandwich::dispatch::effective_host_budget_mb(14336, 6000) == 6000 - sandwich::dispatch::HOST_RAM_RESERVE_MB);
    SANDWICH_TEST_CHECK(sandwich::dispatch::effective_host_budget_mb(14336, 20000) == 14336);

    // 2. Low available host RAM (6,000 MiB) -> planner must shrink warm pool to 3,952 MiB
    sandwich::dispatch::DispatchRequest low_req;
    low_req.model.path             = model_path.string();
    low_req.n_ctx                  = 4096;
    low_req.explicit_non_model_spec = true;
    low_req.override_total_vram_mb = 7767;
    low_req.override_free_vram_mb  = 7765;
    low_req.override_avail_ram_mb  = 6000;
    sandwich::dispatch::TieringPlan low_plan = sandwich::dispatch::plan_auto_dispatch(low_req);
    SANDWICH_TEST_CHECK(low_plan.valid);
    SANDWICH_TEST_CHECK(low_plan.moe_3tier);
    SANDWICH_TEST_CHECK(low_plan.moe_warm_ram_mb == (int32_t)(6000 - sandwich::dispatch::HOST_RAM_RESERVE_MB));

    // 3. Ample available host RAM (20,000 MiB) -> keeps configured guard (14,336 on >=22 GiB host, 12,288 otherwise)
    int32_t expected_high_pool = 12288;
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    {
        const int64_t total_host_ram_mb = ((int64_t) sysconf(_SC_PHYS_PAGES) * (int64_t) sysconf(_SC_PAGE_SIZE)) / (1024 * 1024);
        if (total_host_ram_mb >= 22000) {
            expected_high_pool = 14336;
        }
    }
#endif
    sandwich::dispatch::DispatchRequest high_req = low_req;
    high_req.override_avail_ram_mb = 20000;
    sandwich::dispatch::TieringPlan high_plan = sandwich::dispatch::plan_auto_dispatch(high_req);
    SANDWICH_TEST_CHECK(high_plan.valid);
    SANDWICH_TEST_CHECK(high_plan.moe_warm_ram_mb == expected_high_pool);

    fs::remove_all(tmp_dir);
    printf("  Low-RAM pool: %d MiB, Ample-RAM pool: %d MiB\n",
           low_plan.moe_warm_ram_mb, high_plan.moe_warm_ram_mb);
    printf("  [PASS] test_low_host_memory_budget\n");
}

static void test_drafter_vocab_mismatch_rejected() {
    printf("Testing GGUF metadata drafter matching rejects vocab/tokenizer mismatch...\n");
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_drafter_vocab_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    auto write_dummy = [&](const fs::path & p, const char * arch, uint32_t embd, uint32_t n_toks, const char * tok_prefix, size_t sparse_bytes) {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", arch);
        gguf_set_val_u32(g, (std::string(arch) + ".block_count").c_str(), 16);
        gguf_set_val_u32(g, (std::string(arch) + ".attention.head_count").c_str(), 16);
        gguf_set_val_u32(g, (std::string(arch) + ".attention.head_count_kv").c_str(), 4);
        gguf_set_val_u32(g, (std::string(arch) + ".embedding_length").c_str(), embd);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        std::vector<std::string> owned(n_toks);
        std::vector<const char *> ptrs(n_toks);
        for (uint32_t i = 0; i < n_toks; ++i) {
            owned[i] = std::string(tok_prefix) + "_" + std::to_string(i);
            ptrs[i] = owned[i].c_str();
        }
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", ptrs.data(), n_toks);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), true));
        gguf_free(g);
        fs::resize_file(p, sparse_bytes);
    };

    const fs::path target_path = tmp_dir / "target_dense.gguf";
    write_dummy(target_path, "llama", 2048, 256, "tokA", 2ULL * 1024 * 1024 * 1024);

    // 1. Wrong vocab size (128 != 256) -> must be REJECTED
    const fs::path bad_len_draft = tmp_dir / "draft_bad_len.gguf";
    write_dummy(bad_len_draft, "dflash", 2048, 128, "tokA", 100ULL * 1024 * 1024);

    // 2. Same vocab size (256 == 256) but different token strings -> must be REJECTED by vocab hash
    const fs::path bad_hash_draft = tmp_dir / "draft_bad_hash.gguf";
    write_dummy(bad_hash_draft, "dflash", 2048, 256, "tokB", 100ULL * 1024 * 1024);

    sandwich::dispatch::DispatchRequest req;
    req.model.path = target_path.string();
    req.n_ctx = 4096;
    req.explicit_non_model_spec = false;
    req.override_total_vram_mb = 7767;
    req.override_free_vram_mb  = 7765;
    req.override_avail_ram_mb  = 18000;
    // Note: find_compatible_drafter also scans $SANDWICH_MODEL_ROOT/drafters, none have vocab=256
    sandwich::dispatch::TieringPlan rejected_plan = sandwich::dispatch::plan_auto_dispatch(req);
    SANDWICH_TEST_CHECK(rejected_plan.valid);
    SANDWICH_TEST_CHECK(rejected_plan.drafter_path.empty());

    // 3. Matching vocab size AND token strings -> must be ACCEPTED
    const fs::path good_draft = tmp_dir / "draft_good.gguf";
    write_dummy(good_draft, "dflash", 2048, 256, "tokA", 100ULL * 1024 * 1024);
    sandwich::dispatch::TieringPlan accepted_plan = sandwich::dispatch::plan_auto_dispatch(req);
    SANDWICH_TEST_CHECK(accepted_plan.valid);
    SANDWICH_TEST_CHECK(accepted_plan.drafter_path == good_draft.string());

    fs::remove_all(tmp_dir);
    printf("  Vocab-mismatched drafters rejected; matched drafter accepted: %s\n", accepted_plan.drafter_path.c_str());
    printf("  [PASS] test_drafter_vocab_mismatch_rejected\n");
}

static void test_auto_dispatch_sets_mask_valid() {
    printf("Testing sandwich_auto_dispatch sets mask_valid=true on both cpu_params...\n");
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_mask_valid_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    const fs::path model_path = tmp_dir / "dense_mask.gguf";
    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 8);
    gguf_set_val_u32(g, "llama.attention.head_count", 16);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", 4);
    gguf_set_val_u32(g, "llama.embedding_length", 2048);
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    const char * toks[2] = { "<unk>", "<s>" };
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
    SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
    gguf_free(g);
    fs::resize_file(model_path, 512ULL * 1024ULL * 1024ULL);

    common_params params;
    params.sandwich_auto = true;
    params.model.path = model_path.string();
    params.n_ctx = 4096;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };

    sandwich_auto_dispatch(params);
    SANDWICH_TEST_CHECK(params.sandwich_dispatched);

    auto count_bits = [](const bool * mask) {
        int c = 0;
        for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
            if (mask[i]) ++c;
        }
        return c;
    };
    if (params.cpuparams.n_threads > 0) {
        SANDWICH_TEST_CHECK(params.cpuparams.mask_valid);
        SANDWICH_TEST_CHECK(params.cpuparams_batch.mask_valid);
        SANDWICH_TEST_CHECK(params.cpuparams.strict_cpu);
        SANDWICH_TEST_CHECK(params.cpuparams_batch.strict_cpu);
        SANDWICH_TEST_CHECK(count_bits(params.cpuparams.cpumask) == params.cpuparams.n_threads);
        SANDWICH_TEST_CHECK(count_bits(params.cpuparams_batch.cpumask) == params.cpuparams_batch.n_threads);
    }

    fs::remove_all(tmp_dir);
    printf("  [PASS] test_auto_dispatch_sets_mask_valid\n");
}

static void test_pin_cores_uses_physical_pcores() {
    printf("Testing --pin-cores uses physical P-cores, not adjacent HT siblings...\n");
    std::vector<int> pcores;
    sandwich::dispatch::detect_pcore_ids(pcores);

    common_params params;
    char arg0[] = "test", arg1[] = "-t", arg2[] = "6", arg3[] = "--pin-cores";
    char * argv[] = { arg0, arg1, arg2, arg3 };
    SANDWICH_TEST_CHECK(common_params_parse(4, argv, params, LLAMA_EXAMPLE_SERVER));
    SANDWICH_TEST_CHECK(params.cpuparams.mask_valid);
    SANDWICH_TEST_CHECK(params.cpuparams_batch.mask_valid);
    SANDWICH_TEST_CHECK(params.cpuparams.strict_cpu);
    SANDWICH_TEST_CHECK(params.cpuparams_batch.strict_cpu);

    if (!pcores.empty()) {
        for (size_t i = 0; i < std::min<size_t>(6, pcores.size()); ++i) {
            SANDWICH_TEST_CHECK(params.cpuparams.cpumask[pcores[i]]);
            SANDWICH_TEST_CHECK(params.cpuparams_batch.cpumask[pcores[i]]);
        }
        // On hosts with adjacent HT sibling numbering (e.g. 0,2,4,6,8,10), odd siblings 1,3,5 must NOT be set
        if (pcores.size() >= 6 && pcores[0] == 0 && pcores[1] == 2) {
            SANDWICH_TEST_CHECK(!params.cpuparams.cpumask[1]);
            SANDWICH_TEST_CHECK(!params.cpuparams.cpumask[3]);
            SANDWICH_TEST_CHECK(!params.cpuparams.cpumask[5]);
        }
    }
    printf("  [PASS] test_pin_cores_uses_physical_pcores\n");
}

static void test_router_numeric_flag_validation() {
    printf("Testing Router::validate_numeric_flags (from_chars + physical bounds)...\n");

    const sandwich::dispatch::NumericBounds bounds{
        /* total_vram_mb = */ 8192,
        /* total_ram_mb  = */ 32768,
        /* hw_threads    = */ 16,
    };

    auto check_case = [&](std::vector<std::string> raw_args, bool expect_ok,
                          const char * expect_flag = nullptr, const char * expect_val = nullptr) {
        std::vector<char *> argv;
        argv.reserve(raw_args.size());
        for (auto & s : raw_args) {
            argv.push_back(s.data());
        }
        std::string err;
        const bool ok = sandwich::dispatch::Router::validate_numeric_flags(
            static_cast<int>(argv.size()), argv.data(), &bounds, &err);
        SANDWICH_TEST_CHECK(ok == expect_ok);
        if (!expect_ok) {
            SANDWICH_TEST_CHECK(!err.empty());
            SANDWICH_TEST_CHECK(err.find("range:") != std::string::npos);
            if (expect_flag) {
                SANDWICH_TEST_CHECK(err.find(expect_flag) != std::string::npos);
            }
            if (expect_val) {
                SANDWICH_TEST_CHECK(err.find(expect_val) != std::string::npos);
            }
        }
    };

    // Malformed strings (including trailing garbage and empty value after '=')
    check_case({"sandwich", "--vram-mb", "abc"},      false, "--vram-mb", "abc");
    check_case({"sandwich", "-c", "12x"},             false, "-c",        "12x");
    check_case({"sandwich", "-t", "six"},             false, "-t",        "six");
    check_case({"sandwich", "--ctx-size="},           false, "--ctx-size", "");
    check_case({"sandwich", "-fitt", "512,notanint"}, false, "-fitt",     "notanint");
    check_case({"sandwich", "--vram-mb"},             false, "--vram-mb", nullptr);

    // Out-of-range high
    check_case({"sandwich", "--vram-mb", "999999"},       false, "--vram-mb",       "999999");
    check_case({"sandwich", "-t", "999999"},              false, "-t",              "999999");
    check_case({"sandwich", "--moe-cache-slots", "9999"}, false, "--moe-cache-slots","9999");
    check_case({"sandwich", "--ram-cache-mb", "999999"},  false, "--ram-cache-mb",  "999999");

    // Out-of-range low (negative)
    check_case({"sandwich", "--vram-mb", "-1"},         false, "--vram-mb",         "-1");
    check_case({"sandwich", "-c", "-5"},                false, "-c",                "-5");
    check_case({"sandwich", "-t", "-1"},                false, "-t",                "-1");
    check_case({"sandwich", "--moe-cache-slots", "-1"}, false, "--moe-cache-slots", "-1");

    // Zero checks
    check_case({"sandwich", "--vram-mb", "0"},         false, "--vram-mb", "0");
    check_case({"sandwich", "-c", "0"},                false, "-c",        "0");
    check_case({"sandwich", "-t", "0"},                false, "-t",        "0");
    check_case({"sandwich", "-b", "0"},                false, "-b",        "0");
    check_case({"sandwich", "--moe-cache-slots", "0"}, true);
    check_case({"sandwich", "--ram-cache-mb", "0"},    true);
    check_case({"sandwich", "-fitt", "0"},             true);

    // Exact boundary values & '=' syntax & non-numeric prompt guard
    check_case({"sandwich", "--vram-mb", "1"},                   true);
    check_case({"sandwich", "--vram-mb", "8192"},                true);
    check_case({"sandwich", "-t", "1", "-tb", "16"},             true);
    check_case({"sandwich", "-c", "1", "-b", "1", "-ub", "1"},   true);
    check_case({"sandwich", "--ctx-size=4096", "--vram-mb=8192"}, true);
    check_case({"sandwich", "--moe-cache-slots", "4096"},        true);
    check_case({"sandwich", "--ram-cache-mb", "32768"},          true);
    check_case({"sandwich", "-fitt", "512,8192"},                true);
    check_case({"sandwich", "-p", "-c"},                         true);

    // Live route entrypoint returns non-zero on invalid flag without launching engine
    {
        char arg0[] = "sandwich", arg1[] = "--vram-mb", arg2[] = "abc";
        char * argv[] = { arg0, arg1, arg2 };
        SANDWICH_TEST_CHECK(sandwich::dispatch::Router::route(3, argv) != 0);
    }

    // Physical hardware bounds sanity check
    {
        const auto live = sandwich::dispatch::Router::detect_physical_bounds();
        SANDWICH_TEST_CHECK(live.hw_threads >= 1);
        SANDWICH_TEST_CHECK(live.total_ram_mb > 0);
    }

    printf("  [PASS] test_router_numeric_flag_validation\n");
}

static void add_dummy_tensor(
    struct gguf_context * g,
    struct ggml_context * ctx,
    const std::string & name,
    enum ggml_type ttype,
    std::initializer_list<int64_t> dims) {
    struct ggml_tensor * t = nullptr;
    auto it = dims.begin();
    if (dims.size() == 1) {
        t = ggml_new_tensor_1d(ctx, ttype, *it);
    } else if (dims.size() == 2) {
        int64_t a = *it++;
        int64_t b = *it++;
        t = ggml_new_tensor_2d(ctx, ttype, a, b);
    } else if (dims.size() == 3) {
        int64_t a = *it++;
        int64_t b = *it++;
        int64_t c = *it++;
        t = ggml_new_tensor_3d(ctx, ttype, a, b, c);
    }
    SANDWICH_TEST_CHECK(t != nullptr);
    ggml_set_name(t, name.c_str());
    gguf_add_tensor(g, t);
}

static void noop_set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
}

static uint64_t measure_llama_context_kv_bytes(
    const struct gguf_context * g_const,
    uint32_t n_ctx,
    enum ggml_type type_k,
    enum ggml_type type_v,
    uint32_t n_ubatch = 512,
    bool flash_attn = true,
    bool swa_full = false) {
    struct gguf_context * g = const_cast<struct gguf_context *>(g_const);
    llama_model_params mparams = llama_model_default_params();
    mparams.no_alloc     = true;
    mparams.n_gpu_layers = 0;
    mparams.load_mtp     = true;

    llama_model_ptr model(llama_model_init_from_user(g, noop_set_tensor_data, nullptr, mparams));
    SANDWICH_TEST_CHECK(model != nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = std::min<uint32_t>(n_ctx, 2048);
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = 1;
    cparams.n_rs_seq        = 0;
    cparams.type_k          = type_k;
    cparams.type_v          = type_v;
    cparams.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.swa_full        = swa_full;
    cparams.kv_unified      = false;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    SANDWICH_TEST_CHECK(ctx != nullptr);

    const auto breakdown = llama_get_memory_breakdown(ctx.get());
    uint64_t total_ctx_bytes = 0;
    for (const auto & kv : breakdown) {
        total_ctx_bytes += static_cast<uint64_t>(kv.second.context);
    }
    return total_ctx_bytes;
}

static void test_model_capability_descriptor_and_kv_parity() {
    namespace fs = std::filesystem;
    printf("Testing ModelCapabilityDescriptor + Phase 4a/4b KV budget vs llama_context...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_desc_test_" + std::to_string((int) getpid()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    auto make_ggml_ctx = []() -> ggml_context_ptr {
        struct ggml_init_params gp = {
            /* .mem_size   = */ size_t(2048) * ggml_tensor_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        return ggml_context_ptr(ggml_init(gp));
    };

    auto finalize_gguf = [&](struct gguf_context * g, const std::string & name) -> fs::path {
        const fs::path p = tmp_dir / name;
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), /*only_meta=*/true));
        return p;
    };

    struct KvCheckPoint {
        uint32_t       n_ctx;
        enum ggml_type tk;
        enum ggml_type tv;
    };

    auto assert_kv_points = [&](
        const char * label,
        const sandwich::dispatch::ModelCapabilityDescriptor & desc,
        const fs::path & path,
        const KvCheckPoint & p0,
        const KvCheckPoint & p1) {
        struct gguf_init_params gip = { /*no_alloc=*/true, /*ctx=*/nullptr };
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(), gip), &gguf_free);
        SANDWICH_TEST_CHECK(g != nullptr);

        for (const auto & pt : { p0, p1 }) {
            const uint64_t est = desc.kv_budget_bytes(pt.n_ctx, pt.tk, pt.tv, 512, 1, 0, false, true, false, true);
            const uint64_t act = measure_llama_context_kv_bytes(g.get(), pt.n_ctx, pt.tk, pt.tv, 512, true, false);
            printf("  [%s] n_ctx=%u kv=(%s,%s): desc=%" PRIu64 " B vs llama_context=%" PRIu64 " B\n",
                   label, pt.n_ctx, ggml_type_name(pt.tk), ggml_type_name(pt.tv), est, act);
            SANDWICH_TEST_CHECK(est == act);
        }
    };

    // 1. Dense Llama fixture (4 full-KV layers, dense FFN)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "llama");
        gguf_set_val_u32(g.get(), "llama.block_count", 4);
        gguf_set_val_u32(g.get(), "llama.context_length", 32768);
        gguf_set_val_u32(g.get(), "llama.embedding_length", 256);
        gguf_set_val_u32(g.get(), "llama.feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "llama.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "llama.attention.head_count_kv", 2);
        gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {256, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {256, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate.weight", GGML_TYPE_Q4_K, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_K, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_K, {512, 256});
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_llama_dense.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && !desc.unknown_architecture && desc.has_tensor_inventory);
        SANDWICH_TEST_CHECK(desc.architecture == "llama");
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 4);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::SLIDING_WINDOW) == 0);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::RECURRENT_STATE) == 0);
        SANDWICH_TEST_CHECK(!desc.is_moe && !desc.is_mla && !desc.has_swa);
        SANDWICH_TEST_CHECK(desc.quant.attention == "Q4_K");
        SANDWICH_TEST_CHECK(desc.quant.embeddings == "Q4_K");
        SANDWICH_TEST_CHECK(desc.quant.output == "Q6_K");

        const auto rt = sandwich::dispatch::ModelCapabilityDescriptor::from_json(desc.to_json());
        SANDWICH_TEST_CHECK(rt.layers.size() == 4 && rt.quant.output == "Q6_K");

        assert_kv_points("Llama-Dense", desc, p,
            {4096, GGML_TYPE_F16, GGML_TYPE_F16},
            {8192, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0});
    }

    // 2. Flint sliding-window MoE fixture (513-token SWA on 3 of 4 layers, 1 leading dense + 3 MoE)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "flint");
        gguf_set_val_u32(g.get(), "flint.block_count", 4);
        gguf_set_val_u32(g.get(), "flint.context_length", 262144);
        gguf_set_val_u32(g.get(), "flint.embedding_length", 256);
        gguf_set_val_u32(g.get(), "flint.feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "flint.expert_feed_forward_length", 256);
        gguf_set_val_u32(g.get(), "flint.expert_shared_feed_forward_length", 128);
        gguf_set_val_u32(g.get(), "flint.expert_count", 8);
        gguf_set_val_u32(g.get(), "flint.expert_used_count", 2);
        gguf_set_val_u32(g.get(), "flint.expert_shared_count", 1);
        gguf_set_val_u32(g.get(), "flint.leading_dense_block_count", 1);
        gguf_set_val_bool(g.get(), "flint.expert_weights_norm", true);
        gguf_set_val_u32(g.get(), "flint.expert_gating_func", 1);
        gguf_set_val_u32(g.get(), "flint.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "flint.attention.head_count_kv", 2);
        gguf_set_val_u32(g.get(), "flint.attention.key_length", 64);
        gguf_set_val_u32(g.get(), "flint.attention.value_length", 64);
        gguf_set_val_f32(g.get(), "flint.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(g.get(), "flint.attention.sliding_window", 513);
        const int8_t swa_pat[4]  = { 1, 1, 1, 0 };
        const int8_t rope_pat[4] = { 1, 1, 1, 0 };
        gguf_set_arr_data(g.get(), "flint.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, 4);
        gguf_set_arr_data(g.get(), "flint.attention.rope_pattern", GGUF_TYPE_BOOL, rope_pat, 4);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_0, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {256, 128});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {256, 128});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {512, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q_norm.weight", GGML_TYPE_F32, {64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k_norm.weight", GGML_TYPE_F32, {64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_sinks.weight", GGML_TYPE_F32, {8});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {256});
            if (i == 0) {
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate.weight", GGML_TYPE_Q4_K, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_K, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_K, {512, 256});
            } else {
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_shexp.weight", GGML_TYPE_Q8_0, {256, 128});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_shexp.weight", GGML_TYPE_Q8_0, {256, 128});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_shexp.weight", GGML_TYPE_Q8_0, {128, 256});
            }
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_flint_513.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && !desc.unknown_architecture);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::SLIDING_WINDOW) == 3);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 1);
        SANDWICH_TEST_CHECK(desc.swa_window == 513);
        SANDWICH_TEST_CHECK(desc.count_ffn_layers(sandwich::dispatch::LayerFfnKind::DENSE) == 1);
        SANDWICH_TEST_CHECK(desc.count_ffn_layers(sandwich::dispatch::LayerFfnKind::MOE) == 3);
        SANDWICH_TEST_CHECK(desc.quant.routed_experts == "IQ3_XXS");
        SANDWICH_TEST_CHECK(desc.quant.shared_experts == "Q8_0");
        SANDWICH_TEST_CHECK(desc.quant.router_gates == "F32");
        SANDWICH_TEST_CHECK(desc.layers[1].expert_byte_size > 0);
        // SWA budget scales only full layer past window 513
        SANDWICH_TEST_CHECK(desc.kv_budget_bytes(32768, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0) <
                            desc.kv_budget_bytes(32768, GGML_TYPE_F16, GGML_TYPE_F16));

        assert_kv_points("Flint-SWA513", desc, p,
            {4096, GGML_TYPE_F16, GGML_TYPE_F16},
            {16384, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0});
    }

    // 3. Gemma-4 interleaved sliding window with per-layer head_count_kv and head_dim_swa != head_dim_full
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "gemma4");
        gguf_set_val_u32(g.get(), "gemma4.block_count", 4);
        gguf_set_val_u32(g.get(), "gemma4.context_length", 262144);
        gguf_set_val_u32(g.get(), "gemma4.embedding_length", 256);
        gguf_set_val_u32(g.get(), "gemma4.feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "gemma4.embedding_length_per_layer_input", 0);
        gguf_set_val_u32(g.get(), "gemma4.attention.head_count", 8);
        const uint32_t hkv_arr[4] = { 4, 4, 4, 2 };
        gguf_set_arr_data(g.get(), "gemma4.attention.head_count_kv", GGUF_TYPE_UINT32, hkv_arr, 4);
        gguf_set_val_u32(g.get(), "gemma4.attention.key_length", 128);
        gguf_set_val_u32(g.get(), "gemma4.attention.value_length", 128);
        gguf_set_val_u32(g.get(), "gemma4.attention.key_length_swa", 64);
        gguf_set_val_u32(g.get(), "gemma4.attention.value_length_swa", 64);
        gguf_set_val_u32(g.get(), "gemma4.attention.sliding_window", 1024);
        gguf_set_val_u32(g.get(), "gemma4.attention.shared_kv_layers", 0);
        const int8_t swa_pat[4] = { 1, 1, 1, 0 };
        gguf_set_arr_data(g.get(), "gemma4.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, 4);
        gguf_set_val_f32(g.get(), "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_0, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const int64_t hd = (i < 3) ? 64 : 128;
            const int64_t kv = (i < 3) ? 4 * hd : 2 * hd;
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_0, {256, 8 * hd});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_0, {256, kv});
            if (i < 3) {
                add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_0, {256, kv});
            }
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_0, {8 * hd, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q_norm.weight", GGML_TYPE_F32, {hd});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k_norm.weight", GGML_TYPE_F32, {hd});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_post_norm.weight", GGML_TYPE_F32, {256});
            if (i == 3) {
                add_dummy_tensor(g.get(), gc.get(), b + "rope_freqs.weight", GGML_TYPE_F32, {hd / 2});
            }
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate.weight", GGML_TYPE_Q4_0, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_0, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_0, {512, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_post_norm.weight", GGML_TYPE_F32, {256});
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_gemma4_swa.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && !desc.unknown_architecture);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::SLIDING_WINDOW) == 3);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 1);
        SANDWICH_TEST_CHECK(desc.layers[0].n_head_kv == 4 && desc.layers[0].head_dim_k == 64);
        SANDWICH_TEST_CHECK(desc.layers[3].n_head_kv == 2 && desc.layers[3].head_dim_k == 128);
        SANDWICH_TEST_CHECK(desc.quant.output_tied && desc.quant.output == "Q4_0");

        assert_kv_points("Gemma4-SWA", desc, p,
            {4096, GGML_TYPE_F16, GGML_TYPE_F16},
            {16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0});
    }

    // 4. DeepSeek-V2 compressed MLA + MoE fixture
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "deepseek2");
        gguf_set_val_u32(g.get(), "deepseek2.block_count", 4);
        gguf_set_val_u32(g.get(), "deepseek2.context_length", 163840);
        gguf_set_val_u32(g.get(), "deepseek2.embedding_length", 256);
        gguf_set_val_u32(g.get(), "deepseek2.feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "deepseek2.leading_dense_block_count", 1);
        gguf_set_val_u32(g.get(), "deepseek2.expert_count", 16);
        gguf_set_val_u32(g.get(), "deepseek2.expert_used_count", 2);
        gguf_set_val_u32(g.get(), "deepseek2.expert_shared_count", 1);
        gguf_set_val_u32(g.get(), "deepseek2.expert_feed_forward_length", 256);
        gguf_set_val_u32(g.get(), "deepseek2.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "deepseek2.attention.head_count_kv", 1);
        gguf_set_val_u32(g.get(), "deepseek2.attention.q_lora_rank", 64);
        gguf_set_val_u32(g.get(), "deepseek2.attention.kv_lora_rank", 128);
        gguf_set_val_u32(g.get(), "deepseek2.attention.key_length", 192);
        gguf_set_val_u32(g.get(), "deepseek2.attention.value_length", 128);
        gguf_set_val_u32(g.get(), "deepseek2.attention.key_length_mla", 128);
        gguf_set_val_u32(g.get(), "deepseek2.attention.value_length_mla", 64);
        gguf_set_val_u32(g.get(), "deepseek2.rope.dimension_count", 64);
        gguf_set_val_f32(g.get(), "deepseek2.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q_a_norm.weight", GGML_TYPE_F32, {64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_kv_a_norm.weight", GGML_TYPE_F32, {128});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q_a.weight", GGML_TYPE_Q8_0, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q_b.weight", GGML_TYPE_Q8_0, {64, 8 * 128});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_kv_a_mqa.weight", GGML_TYPE_Q8_0, {256, 128 + 64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k_b.weight", GGML_TYPE_Q8_0, {64, 128, 8});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_v_b.weight", GGML_TYPE_Q8_0, {128, 64, 8});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {8 * 64, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {256});
            if (i == 0) {
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate.weight", GGML_TYPE_Q4_K, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_K, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_K, {512, 256});
            } else {
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {256, 16});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 16});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 16});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 16});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_shexp.weight", GGML_TYPE_Q8_0, {256, 128});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_shexp.weight", GGML_TYPE_Q8_0, {256, 128});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_shexp.weight", GGML_TYPE_Q8_0, {128, 256});
            }
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_deepseek2_mla.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.is_mla && desc.has_mla_projections);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 4);
        SANDWICH_TEST_CHECK(desc.count_ffn_layers(sandwich::dispatch::LayerFfnKind::DENSE) == 1);
        SANDWICH_TEST_CHECK(desc.count_ffn_layers(sandwich::dispatch::LayerFfnKind::MOE) == 3);

        assert_kv_points("DeepSeek-V2-MLA", desc, p,
            {4096, GGML_TYPE_F16, GGML_TYPE_F16},
            {16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0});
    }

    // 5. Qwen3.6-35B-A3B-style hybrid MoE (3:1 SSM + full-KV, 256 experts + shared expert + NextN MTP)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "qwen35moe");
        gguf_set_val_u32(g.get(), "qwen35moe.block_count", 5); // 4 trunk (3 recr + 1 full) + 1 nextn
        gguf_set_val_u32(g.get(), "qwen35moe.nextn_predict_layers", 1);
        gguf_set_val_u32(g.get(), "qwen35moe.context_length", 262144);
        gguf_set_val_u32(g.get(), "qwen35moe.embedding_length", 256);
        gguf_set_val_u32(g.get(), "qwen35moe.expert_count", 32);
        gguf_set_val_u32(g.get(), "qwen35moe.expert_used_count", 4);
        gguf_set_val_u32(g.get(), "qwen35moe.expert_feed_forward_length", 256);
        gguf_set_val_u32(g.get(), "qwen35moe.expert_shared_feed_forward_length", 64);
        gguf_set_val_u32(g.get(), "qwen35moe.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "qwen35moe.attention.head_count_kv", 2);
        gguf_set_val_u32(g.get(), "qwen35moe.attention.key_length", 128);
        gguf_set_val_u32(g.get(), "qwen35moe.attention.value_length", 128);
        gguf_set_val_u32(g.get(), "qwen35moe.ssm.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "qwen35moe.ssm.state_size", 32);
        gguf_set_val_u32(g.get(), "qwen35moe.ssm.group_count", 4);
        gguf_set_val_u32(g.get(), "qwen35moe.ssm.time_step_rank", 8);
        gguf_set_val_u32(g.get(), "qwen35moe.ssm.inner_size", 256);
        gguf_set_val_u32(g.get(), "qwen35moe.full_attention_interval", 4);
        const int32_t rope_sec[4] = { 8, 8, 8, 0 };
        gguf_set_arr_data(g.get(), "qwen35moe.rope.dimension_sections", GGUF_TYPE_INT32, rope_sec, 4);
        gguf_set_val_f32(g.get(), "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        for (int i = 0; i < 5; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "post_attention_norm.weight", GGML_TYPE_F32, {256});
            const bool is_recr = (i < 4) && ((i + 1) % 4 != 0);
            if (!is_recr) {
                add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {256, 2048});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {1024, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_q_norm.weight", GGML_TYPE_F32, {128});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_k_norm.weight", GGML_TYPE_F32, {128});
            } else {
                const int64_t kd = 32 * 4;
                const int64_t vd = 32 * 8;
                const int64_t cd = kd * 2 + vd;
                add_dummy_tensor(g.get(), gc.get(), b + "attn_qkv.weight", GGML_TYPE_Q4_K, {256, cd});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_gate.weight", GGML_TYPE_Q4_K, {256, vd});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, cd});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_dt.bias", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_a", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_beta.weight", GGML_TYPE_F32, {256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_alpha.weight", GGML_TYPE_F32, {256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_norm.weight", GGML_TYPE_F32, {32});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_out.weight", GGML_TYPE_Q4_K, {vd, 256});
            }
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {256, 32});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 32});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 32});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 32});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp_shexp.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_shexp.weight", GGML_TYPE_Q8_0, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_shexp.weight", GGML_TYPE_Q8_0, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_shexp.weight", GGML_TYPE_Q8_0, {64, 256});
            if (i == 4) {
                add_dummy_tensor(g.get(), gc.get(), b + "nextn.eh_proj.weight", GGML_TYPE_Q4_K, {512, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "nextn.enorm.weight", GGML_TYPE_F32, {256});
                add_dummy_tensor(g.get(), gc.get(), b + "nextn.hnorm.weight", GGML_TYPE_F32, {256});
            }
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_qwen35moe.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.is_moe && desc.is_hybrid && desc.has_recurrent);
        SANDWICH_TEST_CHECK(desc.trunk_layers == 4 && desc.n_layer_nextn == 1);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::RECURRENT_STATE) == 3);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 1);

        assert_kv_points("Qwen3.6-MoE", desc, p,
            {4096, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0},
            {16384, GGML_TYPE_F16, GGML_TYPE_F16});
    }

    // 6. Qwen4Exp Flash Next hybrid (3:1 SSM + PLE + full-KV + QSA indexer + hyper-connections)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "qwen4exp");
        gguf_set_val_u32(g.get(), "qwen4exp.block_count", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.context_length", 262144);
        gguf_set_val_u32(g.get(), "qwen4exp.embedding_length", 256);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_count", 16);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_used_count", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_feed_forward_length", 256);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_shared_feed_forward_length", 64);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count_kv", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.key_length", 128);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.value_length", 128);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.state_size", 32);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.group_count", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.time_step_rank", 8);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.inner_size", 256);
        gguf_set_val_u32(g.get(), "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.hyper_connection.count", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.hyper_connection.low_rank", 64);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.head_count", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.key_length", 64);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.indexer.top_k", 16);
        const uint32_t cr[4] = { 0, 0, 0, 4 };
        gguf_set_arr_data(g.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, cr, 4);
        const uint32_t ple_l[1] = { 1 };
        const uint64_t ple_m[2] = { 11, 23 };
        const uint64_t ple_o[2] = { 0, 4 };
        const uint64_t ple_v[2] = { 4, 4 };
        gguf_set_arr_data(g.get(), "qwen4exp.ple.layers", GGUF_TYPE_UINT32, ple_l, 1);
        gguf_set_val_u32(g.get(), "qwen4exp.ple.ngram_size", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.ple.heads_per_ngram", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.ple.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ple.eos_token_id", 1);
        gguf_set_val_u32(g.get(), "qwen4exp.embedding_length_per_layer_input", 128);
        gguf_set_arr_data(g.get(), "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, ple_m, 2);
        gguf_set_arr_data(g.get(), "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, ple_o, 2);
        gguf_set_arr_data(g.get(), "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, ple_v, 2);
        const int32_t rope_sec[4] = { 8, 8, 8, 0 };
        gguf_set_arr_data(g.get(), "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sec, 4);
        gguf_set_val_f32(g.get(), "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_hc_norm.weight", GGML_TYPE_F32, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_hc_down.weight", GGML_TYPE_F32, {512, 64});
        add_dummy_tensor(g.get(), gc.get(), "output_hc_up.weight", GGML_TYPE_F32, {64, 512});
        add_dummy_tensor(g.get(), gc.get(), "per_layer_token_embd.weight", GGML_TYPE_Q8_0, {128, 8});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "hc_attn_norm.weight", GGML_TYPE_F32, {256, 2});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_attn_up.weight", GGML_TYPE_F32, {64, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_attn_down.weight", GGML_TYPE_F32, {512, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_attn_inject.weight", GGML_TYPE_F32, {512, 2});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_ffn_norm.weight", GGML_TYPE_F32, {256, 2});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_ffn_up.weight", GGML_TYPE_F32, {64, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_ffn_down.weight", GGML_TYPE_F32, {512, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "hc_ffn_inject.weight", GGML_TYPE_F32, {512, 2});
            if (i == 3) {
                add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {256, 2048});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {1024, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_q_norm.weight", GGML_TYPE_F32, {128});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_k_norm.weight", GGML_TYPE_F32, {128});
                add_dummy_tensor(g.get(), gc.get(), b + "indexer.q_proj.weight", GGML_TYPE_F32, {256, 128});
                add_dummy_tensor(g.get(), gc.get(), b + "indexer.k_proj.weight", GGML_TYPE_F32, {256, 64});
                add_dummy_tensor(g.get(), gc.get(), b + "indexer.q_norm.weight", GGML_TYPE_F32, {64});
                add_dummy_tensor(g.get(), gc.get(), b + "indexer.k_norm.weight", GGML_TYPE_F32, {64});
            } else {
                const int64_t kd = 32 * 4;
                const int64_t vd = 32 * 8;
                const int64_t cd = kd * 2 + vd;
                add_dummy_tensor(g.get(), gc.get(), b + "attn_qkv.weight", GGML_TYPE_Q4_K, {256, cd});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_gate.weight", GGML_TYPE_Q4_K, {256, vd});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, cd});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_dt.bias", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_a", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_beta.weight", GGML_TYPE_F32, {256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_alpha.weight", GGML_TYPE_F32, {256, 8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_norm.weight", GGML_TYPE_F32, {32});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_out.weight", GGML_TYPE_Q4_K, {vd, 256});
            }
            if (i == 1) {
                add_dummy_tensor(g.get(), gc.get(), b + "ple_key.weight", GGML_TYPE_F32, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "ple_value.weight", GGML_TYPE_F32, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "ple_norm_key.weight", GGML_TYPE_F32, {256, 2});
                add_dummy_tensor(g.get(), gc.get(), b + "ple_norm_query.weight", GGML_TYPE_F32, {256, 2});
                add_dummy_tensor(g.get(), gc.get(), b + "ple_norm_conv.weight", GGML_TYPE_F32, {256, 2});
                add_dummy_tensor(g.get(), gc.get(), b + "ple_conv1d.weight", GGML_TYPE_F32, {4, 512});
            }
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {256, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_exps.weight", GGML_TYPE_IQ3_XXS, {256, 256, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp_shexp.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_shexp.weight", GGML_TYPE_Q8_0, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_shexp.weight", GGML_TYPE_Q8_0, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_shexp.weight", GGML_TYPE_Q8_0, {64, 256});
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_qwen4exp_flashnext.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.is_moe && desc.is_hybrid && desc.has_recurrent);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::RECURRENT_STATE) == 3);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 1);
        SANDWICH_TEST_CHECK(desc.layers[1].is_ple_recurrent && desc.layers[3].has_indexer);

        assert_kv_points("Qwen4Exp-FlashNext", desc, p,
            {4096, GGML_TYPE_F16, GGML_TYPE_F16},
            {16384, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0});

        // 6b. Explicitly verify QSA indexer byte contribution and pinned_ring separation:
        // QSA indexer allocates K+scores pool (`indexer_head_size * indexer_kpool_row`) on indexed FULL_KV layer 3.
        // Removing the indexer flag drops kv_budget_bytes by exact indexer bytes while preserving recurrent/KV state.
        SANDWICH_TEST_CHECK(desc.indexer_head_size == 64 && desc.indexer_kpool_row == 2);
        auto desc_no_idx = desc;
        desc_no_idx.layers[3].has_indexer = false;
        const uint64_t expected_idx_4096_f16 =
            static_cast<uint64_t>(ggml_row_size(GGML_TYPE_F16, 64 * 2)) * 4096ULL;
        const uint64_t expected_idx_16384_turbo4 =
            static_cast<uint64_t>(ggml_row_size(GGML_TYPE_F16, 64 * 2)) * 16384ULL;
        SANDWICH_TEST_CHECK(desc.kv_budget_bytes(4096, GGML_TYPE_F16, GGML_TYPE_F16) -
                            desc_no_idx.kv_budget_bytes(4096, GGML_TYPE_F16, GGML_TYPE_F16) == expected_idx_4096_f16);
        SANDWICH_TEST_CHECK(desc.kv_budget_bytes(16384, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0) -
                            desc_no_idx.kv_budget_bytes(16384, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0) == expected_idx_16384_turbo4);

        // Verify llama_moe_cache::pinned_ring (64 MiB CUDA_Host when active on GPU) is separate from KV/indexer memory:
        // under no_alloc=true, CUDA_Host context is 0 and CPU context == kv_budget_bytes (exact 0 B diff).
        {
            struct gguf_init_params gp = { /* .no_alloc = */ true, /* .ctx = */ nullptr };
            std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g_read(
                gguf_init_from_file(p.c_str(), gp), &gguf_free);
            SANDWICH_TEST_CHECK(g_read != nullptr);
            llama_model_params mp = llama_model_default_params();
            mp.no_alloc = true;
            mp.n_gpu_layers = 0;
            llama_model_ptr m(llama_model_init_from_user(g_read.get(), noop_set_tensor_data, nullptr, mp));
            SANDWICH_TEST_CHECK(m != nullptr);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 4096;
            cp.n_batch = 2048;
            cp.n_ubatch = 512;
            cp.n_seq_max = 1;
            cp.n_rs_seq = 0;
            cp.type_k = GGML_TYPE_TURBO4_0;
            cp.type_v = GGML_TYPE_TURBO4_0;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.kv_unified = false;
            llama_context_ptr c(llama_init_from_model(m.get(), cp));
            SANDWICH_TEST_CHECK(c != nullptr);
            uint64_t cpu_ctx_bytes = 0;
            uint64_t cuda_host_ctx_bytes = 0;
            for (const auto & kv : llama_get_memory_breakdown(c.get())) {
                const std::string buft_name = kv.first ? ggml_backend_buft_name(kv.first) : "";
                if (buft_name == "CUDA_Host") {
                    cuda_host_ctx_bytes += static_cast<uint64_t>(kv.second.context);
                } else {
                    cpu_ctx_bytes += static_cast<uint64_t>(kv.second.context);
                }
            }
            SANDWICH_TEST_CHECK(cuda_host_ctx_bytes == 0);
            SANDWICH_TEST_CHECK(cpu_ctx_bytes == desc.kv_budget_bytes(4096, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0));
        }
    }

    // 6c. Nemotron-H with interleaved FFN-only layers must classify FFN-only layers as NONE (0 state bytes)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        auto gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "nemotron_h");
        gguf_set_val_u32(g.get(), "nemotron_h.block_count", 6);
        gguf_set_val_u32(g.get(), "nemotron_h.context_length", 131072);
        gguf_set_val_u32(g.get(), "nemotron_h.embedding_length", 256);
        const uint32_t ffn_lens[6] = { 0, 512, 0, 0, 512, 0 };
        gguf_set_arr_data(g.get(), "nemotron_h.feed_forward_length", GGUF_TYPE_UINT32, ffn_lens, 6);
        gguf_set_val_u32(g.get(), "nemotron_h.attention.head_count", 8);
        const uint32_t kv_heads[6] = { 0, 0, 4, 0, 0, 4 };
        gguf_set_arr_data(g.get(), "nemotron_h.attention.head_count_kv", GGUF_TYPE_UINT32, kv_heads, 6);
        gguf_set_val_u32(g.get(), "nemotron_h.attention.key_length", 64);
        gguf_set_val_u32(g.get(), "nemotron_h.attention.value_length", 64);
        gguf_set_val_f32(g.get(), "nemotron_h.attention.layer_norm_epsilon", 1e-5f);
        gguf_set_val_f32(g.get(), "nemotron_h.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(g.get(), "nemotron_h.rope.dimension_count", 64);
        gguf_set_val_u32(g.get(), "nemotron_h.ssm.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "nemotron_h.ssm.state_size", 64);
        gguf_set_val_u32(g.get(), "nemotron_h.ssm.group_count", 4);
        gguf_set_val_u32(g.get(), "nemotron_h.ssm.inner_size", 256);
        gguf_set_val_u32(g.get(), "nemotron_h.ssm.time_step_rank", 8);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        for (int i = 0; i < 6; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            if (i == 0 || i == 3) {
                // Mamba/SSM recurrent layers
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_in.weight", GGML_TYPE_Q4_K, {256, 656});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, 768});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_conv1d.bias", GGML_TYPE_F32, {768});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_dt.bias", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_a", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_d", GGML_TYPE_F32, {8});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_norm.weight", GGML_TYPE_F32, {256});
                add_dummy_tensor(g.get(), gc.get(), b + "ssm_out.weight", GGML_TYPE_Q4_K, {256, 256});
            } else if (i == 1 || i == 4) {
                // Interleaved FFN-only layers (no attn_*, no ssm_*) -> NONE
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_K, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_K, {512, 256});
            } else {
                // Attention layers (i == 2 || i == 5)
                add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {256, 512});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {256, 256});
                add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {512, 256});
            }
        }

        const fs::path p = finalize_gguf(g.get(), "fixture_nemotron_h_interleaved.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.is_hybrid && desc.has_recurrent);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::RECURRENT_STATE) == 2);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 2);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::NONE) == 2);
        SANDWICH_TEST_CHECK(desc.layers[1].attn_kind == sandwich::dispatch::LayerAttentionKind::NONE &&
                            desc.layers[1].fixed_state_bytes == 0);
        SANDWICH_TEST_CHECK(desc.layers[4].attn_kind == sandwich::dispatch::LayerAttentionKind::NONE &&
                            desc.layers[4].fixed_state_bytes == 0);

        assert_kv_points("Nemotron-H-Interleaved", desc, p,
            {4096, GGML_TYPE_F16, GGML_TYPE_F16},
            {16384, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0});
    }

    // 7. Unknown architecture produces explicit UNKNOWN fields (never silent 32 layers)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        gguf_set_val_str(g.get(), "general.name", "mysterious-unnamed-weights");
        const fs::path p = finalize_gguf(g.get(), "fixture_unknown.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid);
        SANDWICH_TEST_CHECK(desc.unknown_architecture);
        SANDWICH_TEST_CHECK(desc.architecture == "UNKNOWN");
        SANDWICH_TEST_CHECK(desc.total_layers == 0);
        SANDWICH_TEST_CHECK(desc.n_ctx_train == 0);
        SANDWICH_TEST_CHECK(desc.primary_quant == "UNKNOWN");
        SANDWICH_TEST_CHECK(desc.kv_budget_bytes(4096, GGML_TYPE_F16, GGML_TYPE_F16) == 0);

        // ModelScanner must derive from descriptor and NEVER guess from misleading filename substrings
        const fs::path misleading_unknown = tmp_dir / "Qwen3.6-35B-A3B-IQ3_XXS-DFlash.gguf";
        SANDWICH_TEST_CHECK(gguf_write_to_file(g.get(), misleading_unknown.c_str(), /*only_meta=*/true));
        sandwich::dispatch::ModelMetadata scanned_unknown;
        SANDWICH_TEST_CHECK(sandwich::dispatch::ModelScanner::inspect_gguf_file(misleading_unknown.string(), scanned_unknown));
        SANDWICH_TEST_CHECK(scanned_unknown.architecture == "UNKNOWN");
        SANDWICH_TEST_CHECK(scanned_unknown.quantization == "UNKNOWN");
        SANDWICH_TEST_CHECK(scanned_unknown.total_layers == 0);
        SANDWICH_TEST_CHECK(scanned_unknown.context_length == 0);
        SANDWICH_TEST_CHECK(!scanned_unknown.is_moe);
        SANDWICH_TEST_CHECK(!scanned_unknown.is_drafter);

        // Non-GGUF file must be rejected cleanly
        const fs::path junk_file = tmp_dir / "not-a-model.gguf";
        {
            std::ofstream jf(junk_file, std::ios::binary);
            std::string junk(256, 'S');
            jf.write(junk.data(), (std::streamsize) junk.size());
        }
        sandwich::dispatch::ModelMetadata scanned_junk;
        SANDWICH_TEST_CHECK(!sandwich::dispatch::ModelScanner::inspect_gguf_file(junk_file.string(), scanned_junk));
    }

    // 8. ModelScanner on a real GGUF fixture with misleading filename gets actual Flint metadata
    {
        const fs::path flint_path = tmp_dir / "fixture_flint_513.gguf";
        const fs::path aliased_flint = tmp_dir / "llama-7b-Q4_K_M-misnamed.gguf";
        fs::copy_file(flint_path, aliased_flint, fs::copy_options::overwrite_existing);
        sandwich::dispatch::ModelMetadata meta;
        SANDWICH_TEST_CHECK(sandwich::dispatch::ModelScanner::inspect_gguf_file(aliased_flint.string(), meta));
        SANDWICH_TEST_CHECK(meta.architecture == "flint");
        SANDWICH_TEST_CHECK(meta.total_layers == 4);
        SANDWICH_TEST_CHECK(meta.expert_count == 8);
        SANDWICH_TEST_CHECK(meta.active_experts == 2);
        SANDWICH_TEST_CHECK(meta.is_moe);
        SANDWICH_TEST_CHECK(meta.quantization == "IQ3_XXS");
        SANDWICH_TEST_CHECK(meta.context_length == 262144);
        SANDWICH_TEST_CHECK(meta.descriptor.valid && !meta.descriptor.unknown_architecture);
    }

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_model_capability_descriptor_and_kv_parity\n");
}

static void test_lazy_vmm_compute_and_driver_ceiling_budget() {
    printf("[test_lazy_vmm_compute_and_driver_ceiling_budget] Starting...\n");
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_vmm_budget_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    // Hybrid dense GGUF shaped like a 27B model (65 layers, 64 trunk + 1 nextn, sparse ~10,428 MiB):
    // Tests that lazy VMM compute commit (+220 MiB across graph transition, 441 MiB peak vs 221 MiB load)
    // and driver overhead (+112 MiB) are bounded by projected_driver_vram_mb <= safe_vram_cap_mb (7,414 MiB).
    const fs::path model_path = tmp_dir / "fixture_lazy_vmm_27b.gguf";
    {
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        gguf_set_val_str(g, "general.architecture", "qwen35");
        gguf_set_val_u32(g, "qwen35.block_count", 65);
        gguf_set_val_u32(g, "qwen35.nextn_predict_layers", 1);
        gguf_set_val_u32(g, "qwen35.context_length", 262144);
        gguf_set_val_u32(g, "qwen35.embedding_length", 5120);
        gguf_set_val_u32(g, "qwen35.attention.head_count", 24);
        gguf_set_val_u32(g, "qwen35.attention.head_count_kv", 4);
        gguf_set_val_u32(g, "qwen35.attention.key_length", 256);
        gguf_set_val_u32(g, "qwen35.attention.value_length", 256);
        gguf_set_val_u32(g, "qwen35.ssm.conv_kernel", 4);
        gguf_set_val_u32(g, "qwen35.ssm.state_size", 128);
        gguf_set_val_u32(g, "qwen35.ssm.group_count", 16);
        gguf_set_val_u32(g, "qwen35.ssm.inner_size", 6144);
        gguf_set_val_u32(g, "qwen35.full_attention_interval", 4);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
        gguf_free(g);
        // 65 * 146 MiB = 9,490 MiB: leaves ~25 MiB slack at load_only (48 layers),
        // so +112 MiB driver drops to 47 layers, and +220 MiB lazy VMM drops to 45 layers.
        fs::resize_file(model_path, 65ULL * 146ULL * 1024ULL * 1024ULL);
    }

    sandwich::dispatch::DispatchRequest req_peak;
    req_peak.model.path = model_path.string();
    req_peak.n_ctx = 4096;
    req_peak.explicit_non_model_spec = true;
    req_peak.override_total_vram_mb = 7767;
    req_peak.override_free_vram_mb  = 7674; // post-context free -> safe_vram_cap_mb = 7,323 MiB
    req_peak.override_avail_ram_mb  = 18000;
    req_peak.override_base_cuda_context_mb = 89;

    // 1. Naive load-only baseline (lazy VMM commit = 0, incremental driver overhead = 0) over-commits layers
    sandwich::dispatch::DispatchRequest req_load_only = req_peak;
    req_load_only.override_compute_lazy_vmm_mb = 0;
    req_load_only.override_driver_overhead_mb  = 0;
    const auto plan_load_only = sandwich::dispatch::plan_auto_dispatch(req_load_only);
    SANDWICH_TEST_CHECK(plan_load_only.valid);

    // 2. Load allocator + incremental driver overhead, still missing +220 MiB lazy VMM transition commit
    sandwich::dispatch::DispatchRequest req_no_lazy = req_peak;
    req_no_lazy.override_compute_lazy_vmm_mb = 0;
    const auto plan_no_lazy = sandwich::dispatch::plan_auto_dispatch(req_no_lazy);
    SANDWICH_TEST_CHECK(plan_no_lazy.valid);

    // 3. Convention (b) budget: 221 MiB load compute + 220 MiB lazy VMM (441 MiB peak) + incremental driver (112 - 89 = 23 MiB)
    const int64_t expected_inc_driver = sandwich::dispatch::incremental_driver_overhead_mb(
        sandwich::dispatch::PROJECTED_DRIVER_OVERHEAD_MB, 89);
    const auto plan_peak = sandwich::dispatch::plan_auto_dispatch(req_peak);
    SANDWICH_TEST_CHECK(plan_peak.valid);
    SANDWICH_TEST_CHECK(plan_peak.safe_vram_cap_mb == 7323);
    SANDWICH_TEST_CHECK(plan_peak.projected_compute_load_mb == sandwich::dispatch::PROJECTED_COMPUTE_LOAD_MB);
    SANDWICH_TEST_CHECK(plan_peak.projected_compute_vmm_mb ==
                        sandwich::dispatch::PROJECTED_COMPUTE_LOAD_MB + sandwich::dispatch::PROJECTED_COMPUTE_LAZY_VMM_MB);
    SANDWICH_TEST_CHECK(plan_peak.projected_driver_overhead_mb == expected_inc_driver);
    SANDWICH_TEST_CHECK(plan_peak.projected_driver_vram_mb <= plan_peak.safe_vram_cap_mb);
    SANDWICH_TEST_CHECK(plan_peak.gpu_layers < plan_load_only.gpu_layers);

    // Adding the 220 MiB lazy VMM + incremental driver to load_only's selected ngl must exceed 7,323 MiB
    SANDWICH_TEST_CHECK(plan_load_only.projected_weights_vram_mb +
                        plan_load_only.projected_device_kv_vram_mb +
                        plan_peak.projected_compute_vmm_mb +
                        plan_peak.projected_driver_overhead_mb > plan_peak.safe_vram_cap_mb);

    // Explicitly verify base CUDA context is not double-counted when full driver_overhead <= base_ctx vs > base_ctx
    sandwich::dispatch::DispatchRequest req_zero_inc = req_peak;
    req_zero_inc.override_base_cuda_context_mb = sandwich::dispatch::PROJECTED_DRIVER_OVERHEAD_MB;
    const auto plan_zero_inc = sandwich::dispatch::plan_auto_dispatch(req_zero_inc);
    SANDWICH_TEST_CHECK(plan_zero_inc.valid);
    SANDWICH_TEST_CHECK(plan_zero_inc.projected_driver_overhead_mb == 0);

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_lazy_vmm_compute_and_driver_ceiling_budget (load_only ngl=%d, no_lazy ngl=%d, peak ngl=%d, proj=%ld/%ld MiB)\n",
           plan_load_only.gpu_layers, plan_no_lazy.gpu_layers, plan_peak.gpu_layers,
           (long) plan_peak.projected_driver_vram_mb, (long) plan_peak.safe_vram_cap_mb);
}

static void test_autotune_array_heads_across_five_archs() {
    printf("[test_autotune_array_heads_across_five_archs] Starting...\n");
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_autotune_arr_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    auto check_arch = [&](const char * arch, bool array_head_count, const uint32_t * hc, const uint32_t * hkv,
                          uint32_t key_len, uint32_t key_len_swa, int exp_dim, int exp_nh, int exp_gqa) {
        const fs::path p = tmp_dir / (std::string(arch) + ".gguf");
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        gguf_set_val_str(g, "general.architecture", arch);
        gguf_set_val_u32(g, (std::string(arch) + ".block_count").c_str(), 4);
        gguf_set_val_u32(g, (std::string(arch) + ".context_length").c_str(), 8192);
        gguf_set_val_u32(g, (std::string(arch) + ".embedding_length").c_str(), 2048);
        if (array_head_count) {
            gguf_set_arr_data(g, (std::string(arch) + ".attention.head_count").c_str(), GGUF_TYPE_UINT32, hc, 4);
        } else {
            gguf_set_val_u32(g, (std::string(arch) + ".attention.head_count").c_str(), hc[0]);
        }
        gguf_set_arr_data(g, (std::string(arch) + ".attention.head_count_kv").c_str(), GGUF_TYPE_UINT32, hkv, 4);
        gguf_set_val_u32(g, (std::string(arch) + ".attention.key_length").c_str(), key_len);
        if (key_len_swa > 0) {
            gguf_set_val_u32(g, (std::string(arch) + ".attention.key_length_swa").c_str(), key_len_swa);
            const uint32_t swa_pat[4] = { 1, 1, 1, 0 };
            gguf_set_val_u32(g, (std::string(arch) + ".attention.sliding_window").c_str(), 1024);
            gguf_set_arr_data(g, (std::string(arch) + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_UINT32, swa_pat, 4);
        }
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), true));
        gguf_free(g);

        const auto shape = sandwich::autotune::probe_autotune_attention_shape(p.string());
        SANDWICH_TEST_CHECK(shape.head_dim == exp_dim);
        SANDWICH_TEST_CHECK(shape.nh == exp_nh);
        SANDWICH_TEST_CHECK(shape.gqa_ratio == exp_gqa);
    };

    const uint32_t gemma_hc[4]   = { 32, 32, 32, 32 };
    const uint32_t gemma_hkv[4]  = { 16, 16, 16, 4 };
    check_arch("gemma4", false, gemma_hc, gemma_hkv, 512, 256, 512, 4, 8);

    const uint32_t hyb_hc[4]     = { 32, 32, 32, 32 };
    const uint32_t hyb_hkv[4]    = { 0, 0, 8, 0 };
    check_arch("nemotron_h", false, hyb_hc, hyb_hkv, 128, 0, 128, 8, 4);
    check_arch("nemotron_h_moe", false, hyb_hc, hyb_hkv, 128, 0, 128, 8, 4);

    const uint32_t lfm_hc[4]     = { 24, 24, 24, 24 };
    const uint32_t lfm_hkv[4]    = { 0, 0, 0, 6 };
    check_arch("lfm2moe", false, lfm_hc, lfm_hkv, 64, 0, 64, 6, 4);

    const uint32_t ink_hc[4]     = { 0, 48, 0, 48 };
    const uint32_t ink_hkv[4]    = { 0, 8, 0, 8 };
    check_arch("inkling2_loop", true, ink_hc, ink_hkv, 128, 0, 128, 8, 6);

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_autotune_array_heads_across_five_archs\n");
}

static void test_host_roofline_profile_json_roundtrip_and_invalidation() {
    printf("[test_host_roofline_profile_json_roundtrip_and_invalidation] Starting...\n");
    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_roofline_json_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);
    const fs::path cache_file = tmp_dir / "host_roofline.json";

    sandwich::dispatch::HostRooflineProfile p;
    p.timestamp               = "2026-12-02T16:00:00";
    p.key.gpu_name            = "NVIDIA GeForce RTX 5050 Laptop GPU";
    p.key.cuda_driver_version = 13000;
    p.key.cuda_runtime_version = 13000;
    p.key.cpu_model           = "13th Gen Intel(R) Core(TM) i7-13620H";
    p.key.ram_total_mb        = 23683;
    p.key.storage_path        = "/tmp/sandwich-test-config";

    p.vram_bw_gbps             = 198.4;
    p.host_ddr5_bw_gbps        = 49.2;
    p.thp_scatter              = {31.5, 118.2, 165.4};
    p.mmap_hot_scatter         = {18.7, 195.0, 290.1};
    p.nvme_cold_scatter        = {3.85, 880.5, 1420.0};
    p.h2d_dma_gbps             = 21.4;
    p.h2d_launch_overhead_us   = 7.25;
    p.cuda_context_overhead_mb = 118.5;
    p.cpu_pcore_freq_ghz       = 4.70;
    p.cpu_configured_threads   = 6;
    p.cpu_measured_scaling_eff = 0.85;
    p.cpu_applied_scaling_eff  = 1.0;
    p.cpu_scaling_probe_quant  = "IQ3_XXS";
    p.cpu_alu_metrics          = {
        {"Q4_0",    0.19, 14.0},
        {"IQ3_XXS", 0.62, 2.9},
    };
    p.gpu_kernel_launch_us     = 8.4;
    p.gpu_kernel_surface       = {
        {"mul_mat",    "Q4_0",   1, 4096, 4096, 1,  1, 210.5, 4.2},
        {"mul_mat_id", "IQ4_NL", 1, 1408, 2048, 6, 64,  34.2, 8.4},
    };
    p.nvme_backend             = "io_uring";
    p.benchmark_duration_ms    = 940.2;

    const std::string encoded = p.to_json();
    const auto decoded = sandwich::dispatch::HostRooflineProfile::from_json(encoded);
    SANDWICH_TEST_CHECK(decoded.has_value());
    SANDWICH_TEST_CHECK(decoded->schema_version == 2);
    SANDWICH_TEST_CHECK(decoded->key == p.key);
    SANDWICH_TEST_CHECK(std::abs(decoded->vram_bw_gbps - p.vram_bw_gbps) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(decoded->host_ddr5_bw_gbps - p.host_ddr5_bw_gbps) < 1e-6);
    SANDWICH_TEST_CHECK(decoded->thp_scatter == p.thp_scatter);
    SANDWICH_TEST_CHECK(decoded->mmap_hot_scatter == p.mmap_hot_scatter);
    SANDWICH_TEST_CHECK(decoded->nvme_cold_scatter == p.nvme_cold_scatter);
    SANDWICH_TEST_CHECK(std::abs(decoded->h2d_dma_gbps - p.h2d_dma_gbps) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(decoded->h2d_launch_overhead_us - p.h2d_launch_overhead_us) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(decoded->cuda_context_overhead_mb - p.cuda_context_overhead_mb) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(decoded->cpu_pcore_freq_ghz - 4.70) < 1e-6);
    SANDWICH_TEST_CHECK(decoded->cpu_configured_threads == 6);
    SANDWICH_TEST_CHECK(decoded->cpu_alu_metrics == p.cpu_alu_metrics);
    SANDWICH_TEST_CHECK(std::abs(decoded->gpu_kernel_launch_us - 8.4) < 1e-6);
    SANDWICH_TEST_CHECK(decoded->gpu_kernel_surface == p.gpu_kernel_surface);
    SANDWICH_TEST_CHECK(decoded->nvme_backend == "io_uring");

    SANDWICH_TEST_CHECK(p.save(cache_file.string()));
    const auto hit = sandwich::dispatch::HostRooflineProfile::load_if_matches(p.key, cache_file.string());
    SANDWICH_TEST_CHECK(hit.has_value());

    // Changing any cache key field must invalidate lookup
    auto miss_gpu = p.key; miss_gpu.gpu_name = "Other GPU";
    SANDWICH_TEST_CHECK(!sandwich::dispatch::HostRooflineProfile::load_if_matches(miss_gpu, cache_file.string()).has_value());
    auto miss_cuda = p.key; miss_cuda.cuda_driver_version = 12040;
    SANDWICH_TEST_CHECK(!sandwich::dispatch::HostRooflineProfile::load_if_matches(miss_cuda, cache_file.string()).has_value());
    auto miss_cpu = p.key; miss_cpu.cpu_model = "Other CPU";
    SANDWICH_TEST_CHECK(!sandwich::dispatch::HostRooflineProfile::load_if_matches(miss_cpu, cache_file.string()).has_value());
    auto miss_ram = p.key; miss_ram.ram_total_mb = 32768;
    SANDWICH_TEST_CHECK(!sandwich::dispatch::HostRooflineProfile::load_if_matches(miss_ram, cache_file.string()).has_value());
    auto miss_stor = p.key; miss_stor.storage_path = "/mnt/other";
    SANDWICH_TEST_CHECK(!sandwich::dispatch::HostRooflineProfile::load_if_matches(miss_stor, cache_file.string()).has_value());

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_host_roofline_profile_json_roundtrip_and_invalidation\n");
}

static void test_runtime_memory_cache_roundtrip_miss_and_ngl_divergence() {
    printf("[test_runtime_memory_cache_roundtrip_miss_and_ngl_divergence] Starting...\n");
    namespace fs = std::filesystem;

    struct EnvGuard {
        std::string name;
        std::string prev;
        bool had_prev = false;
        EnvGuard(const char * n, const char * val) : name(n) {
            if (const char * p = std::getenv(n)) {
                had_prev = true;
                prev = p;
            }
            setenv(n, val, 1);
        }
        ~EnvGuard() {
            if (had_prev) {
                setenv(name.c_str(), prev.c_str(), 1);
            } else {
                unsetenv(name.c_str());
            }
        }
    };

    std::error_code ec;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_rtmem_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);
    const fs::path cache_file = tmp_dir / "runtime_memory_cache.json";
    EnvGuard cache_env("SANDWICH_RUNTIME_MEM_CACHE", cache_file.c_str());

    auto make_synth_dense_gguf = [&](const std::string & fname) -> fs::path {
        const fs::path p = tmp_dir / fname;
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        gguf_set_val_str(g, "general.architecture", "qwen35");
        gguf_set_val_u32(g, "qwen35.block_count", 65);
        gguf_set_val_u32(g, "qwen35.nextn_predict_layers", 1);
        gguf_set_val_u32(g, "qwen35.context_length", 262144);
        gguf_set_val_u32(g, "qwen35.embedding_length", 5120);
        gguf_set_val_u32(g, "qwen35.attention.head_count", 24);
        gguf_set_val_u32(g, "qwen35.attention.head_count_kv", 4);
        gguf_set_val_u32(g, "qwen35.attention.key_length", 256);
        gguf_set_val_u32(g, "qwen35.attention.value_length", 256);
        gguf_set_val_u32(g, "qwen35.ssm.conv_kernel", 4);
        gguf_set_val_u32(g, "qwen35.ssm.state_size", 128);
        gguf_set_val_u32(g, "qwen35.ssm.group_count", 16);
        gguf_set_val_u32(g, "qwen35.ssm.inner_size", 6144);
        gguf_set_val_u32(g, "qwen35.full_attention_interval", 4);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), true));
        gguf_free(g);
        fs::resize_file(p, 65ULL * 146ULL * 1024ULL * 1024ULL);
        return p;
    };

    const fs::path model_a = make_synth_dense_gguf("model_a.gguf");
    const fs::path model_b = make_synth_dense_gguf("model_b.gguf");

    sandwich::dispatch::DispatchRequest req_a;
    req_a.model.path               = model_a.string();
    req_a.n_ctx                    = 4096;
    req_a.n_ubatch                 = 512;
    req_a.explicit_non_model_spec  = true;
    req_a.override_total_vram_mb   = 7767;
    req_a.override_free_vram_mb    = 7674; // post-context free -> safe_vram_cap_mb = 7323
    req_a.override_avail_ram_mb    = 18000;
    req_a.override_base_cuda_context_mb = 89;

    sandwich::dispatch::DispatchRequest req_b = req_a;
    req_b.model.path               = model_b.string();

    // 1. Cold miss must use provisional cold-start fallback constants (220 lazy VMM; incremental driver = 112 - 89 = 23)
    const auto plan_cold_a = sandwich::dispatch::plan_auto_dispatch(req_a);
    SANDWICH_TEST_CHECK(plan_cold_a.valid);
    SANDWICH_TEST_CHECK(!plan_cold_a.used_runtime_mem_cache);
    SANDWICH_TEST_CHECK(plan_cold_a.projected_compute_vmm_mb ==
                        sandwich::dispatch::PROJECTED_COMPUTE_LOAD_MB +
                        sandwich::dispatch::PROJECTED_COMPUTE_LAZY_VMM_MB);
    SANDWICH_TEST_CHECK(plan_cold_a.projected_driver_overhead_mb ==
                        sandwich::dispatch::incremental_driver_overhead_mb(
                            sandwich::dispatch::PROJECTED_DRIVER_OVERHEAD_MB, 89));

    // 2. JSON round-trip and persistence for two models with distinct runtime memory observations
    sandwich::dispatch::RuntimeMemoryEntry entry_a;
    entry_a.key.model_fingerprint = sandwich::dispatch::compute_model_file_fingerprint(model_a.string());
    entry_a.key.n_ctx             = 4096;
    entry_a.key.n_ubatch          = 512;
    entry_a.key.kv_type_k         = "turbo4";
    entry_a.key.kv_type_v         = "turbo4";
    entry_a.lazy_vmm_commit_mb    = 10.0;
    entry_a.driver_overhead_mb    = 140.57;
    entry_a.alloc_post_load_mb    = 7228.55;
    entry_a.alloc_peak_mb         = 7238.55;
    entry_a.driver_post_load_mb   = 7369.12;

    const auto entry_rt = sandwich::dispatch::RuntimeMemoryCache::entry_from_json(
        sandwich::dispatch::RuntimeMemoryCache::entry_to_json(entry_a));
    SANDWICH_TEST_CHECK(entry_rt.has_value());
    SANDWICH_TEST_CHECK(entry_rt->key.canonical_key_string() == entry_a.key.canonical_key_string());
    SANDWICH_TEST_CHECK(std::abs(entry_rt->lazy_vmm_commit_mb - 10.0) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(entry_rt->driver_overhead_mb - 140.57) < 1e-6);

    sandwich::dispatch::RuntimeMemoryEntry entry_b = entry_a;
    entry_b.key.model_fingerprint = sandwich::dispatch::compute_model_file_fingerprint(model_b.string());
    entry_b.lazy_vmm_commit_mb    = 220.0;
    entry_b.driver_overhead_mb    = 113.27;

    SANDWICH_TEST_CHECK(sandwich::dispatch::RuntimeMemoryCache::upsert(entry_a));
    SANDWICH_TEST_CHECK(sandwich::dispatch::RuntimeMemoryCache::upsert(entry_b));

    const auto plan_warm_a = sandwich::dispatch::plan_auto_dispatch(req_a);
    const auto plan_warm_b = sandwich::dispatch::plan_auto_dispatch(req_b);
    SANDWICH_TEST_CHECK(plan_warm_a.valid && plan_warm_a.used_runtime_mem_cache);
    SANDWICH_TEST_CHECK(plan_warm_b.valid && plan_warm_b.used_runtime_mem_cache);

    // Model A (+10 / incremental ceil(140.57)-89=52) vs Model B (+220 / incremental ceil(113.27)-89=25) must diverge in budget & -ngl
    SANDWICH_TEST_CHECK(plan_warm_a.projected_compute_vmm_mb == sandwich::dispatch::PROJECTED_COMPUTE_LOAD_MB + 10);
    SANDWICH_TEST_CHECK(plan_warm_a.projected_driver_overhead_mb == 141 - 89);
    SANDWICH_TEST_CHECK(plan_warm_b.projected_compute_vmm_mb == sandwich::dispatch::PROJECTED_COMPUTE_LOAD_MB + 220);
    SANDWICH_TEST_CHECK(plan_warm_b.projected_driver_overhead_mb == 114 - 89);
    SANDWICH_TEST_CHECK(plan_warm_a.gpu_layers > plan_warm_b.gpu_layers);

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_runtime_memory_cache_roundtrip_miss_and_ngl_divergence (warm_a ngl=%d, warm_b ngl=%d)\n",
           plan_warm_a.gpu_layers, plan_warm_b.gpu_layers);
}

static void test_runtime_memory_cache_contended_rejection() {
    printf("[test_runtime_memory_cache_contended_rejection] Starting...\n");

    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "sandwich_test_mem_cache_contended";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    const fs::path cache_file = tmp_dir / "runtime_memory_cache.json";

    constexpr double TOTAL_VRAM_MB = 7680.0;
    constexpr double BASE_CTX_MB   = 93.0;

    sandwich::dispatch::RuntimeMemoryEntry clean;
    clean.key.model_fingerprint = "fnv1a64:deadbeefcafebabe";
    clean.key.n_ctx             = 4096;
    clean.key.n_ubatch          = 512;
    clean.key.kv_type_k         = "turbo4";
    clean.key.kv_type_v         = "turbo4";
    clean.lazy_vmm_commit_mb    = 10.0;
    clean.driver_overhead_mb    = 140.57;
    clean.alloc_post_load_mb    = 6800.0;
    clean.alloc_peak_mb         = 6810.0;
    clean.driver_post_load_mb   = 6940.57;
    clean.free_at_start_mb      = 7580.0; // clean: >= 7680 - 93 - 64 = 7523.0

    SANDWICH_TEST_CHECK(sandwich::dispatch::RuntimeMemoryCache::is_clean_sample(clean, TOTAL_VRAM_MB, BASE_CTX_MB));
    SANDWICH_TEST_CHECK(sandwich::dispatch::RuntimeMemoryCache::upsert(clean, cache_file.string(), TOTAL_VRAM_MB, BASE_CTX_MB));

    // (a) Contended VRAM at start (another process holds ~3.4 GiB -> free_at_start < total - base_ctx - 64)
    auto contended_free = clean;
    contended_free.free_at_start_mb   = 4100.0;
    contended_free.driver_overhead_mb = 500.0;
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::is_clean_sample(contended_free, TOTAL_VRAM_MB, BASE_CTX_MB));
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::upsert(contended_free, cache_file.string(), TOTAL_VRAM_MB, BASE_CTX_MB));

    // (b) Implausible driver overhead (> 1024 MiB, e.g. observed 7221.77 MiB under contention, or < 0)
    auto contended_oh_high = clean;
    contended_oh_high.driver_overhead_mb = 7221.77;
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::is_clean_sample(contended_oh_high, TOTAL_VRAM_MB, BASE_CTX_MB));
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::upsert(contended_oh_high, cache_file.string(), TOTAL_VRAM_MB, BASE_CTX_MB));

    auto negative_oh = clean;
    negative_oh.driver_overhead_mb = -1.0;
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::is_clean_sample(negative_oh, TOTAL_VRAM_MB, BASE_CTX_MB));
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::upsert(negative_oh, cache_file.string(), TOTAL_VRAM_MB, BASE_CTX_MB));

    // (c) Allocator peak below allocator post-load
    auto bad_peak = clean;
    bad_peak.alloc_peak_mb = clean.alloc_post_load_mb - 1.0;
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::is_clean_sample(bad_peak, TOTAL_VRAM_MB, BASE_CTX_MB));
    SANDWICH_TEST_CHECK(!sandwich::dispatch::RuntimeMemoryCache::upsert(bad_peak, cache_file.string(), TOTAL_VRAM_MB, BASE_CTX_MB));

    // Clean entry MUST remain intact and un-overwritten, preserving free_at_start_mb provenance
    const auto reloaded = sandwich::dispatch::RuntimeMemoryCache::lookup(clean.key, cache_file.string());
    SANDWICH_TEST_CHECK(reloaded.has_value());
    SANDWICH_TEST_CHECK(std::abs(reloaded->driver_overhead_mb - 140.57) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(reloaded->alloc_peak_mb - 6810.0) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(reloaded->free_at_start_mb - 7580.0) < 1e-6);

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_runtime_memory_cache_contended_rejection (clean entry preserved across 4 rejections)\n");
}

static void test_roofline_predictor_pure_and_monotone() {
    printf("[test_roofline_predictor_pure_and_monotone] Starting...\n");

    sandwich::dispatch::HostRooflineProfile hw;
    hw.key.gpu_name            = "Test GPU";
    hw.key.cpu_model           = "Test CPU";
    hw.key.ram_total_mb        = 32768;
    hw.key.storage_path        = "/tmp";
    hw.vram_bw_gbps            = 250.0;
    hw.host_ddr5_bw_gbps       = 35.0;
    hw.thp_scatter             = {30.0, 120.0, 160.0};
    hw.mmap_hot_scatter        = {28.0, 130.0, 175.0};
    hw.nvme_cold_scatter       = {2.5, 1200.0, 2200.0};
    hw.h2d_dma_gbps            = 26.0;
    hw.h2d_launch_overhead_us  = 2.0;

    sandwich::dispatch::ModelCapabilityDescriptor desc;
    desc.valid                    = true;
    desc.architecture             = "llama";
    desc.total_layers             = 16;
    desc.trunk_layers             = 16;
    desc.embedding_length         = 4096;
    desc.vocab_size               = 32000;
    desc.quant.attention          = "Q4_0";
    desc.quant.output             = "Q6_K";
    desc.total_global_weight_bytes = 256ULL * 1024ULL * 1024ULL;
    for (uint32_t i = 0; i < desc.total_layers; ++i) {
        sandwich::dispatch::LayerCapability L;
        L.layer_idx         = i;
        L.attn_kind         = sandwich::dispatch::LayerAttentionKind::FULL_KV;
        L.ffn_kind          = sandwich::dispatch::LayerFfnKind::DENSE;
        L.n_head            = 32;
        L.n_head_kv         = 8;
        L.head_dim_k        = 128;
        L.head_dim_v        = 128;
        L.attn_weight_bytes = 64ULL * 1024ULL * 1024ULL;
        L.dense_ffn_bytes   = 192ULL * 1024ULL * 1024ULL;
        desc.layers.push_back(L);
    }

    sandwich::dispatch::TieringPlan plan_low;
    plan_low.gpu_layers = 4;
    plan_low.n_ctx_eval = 4096;
    plan_low.kv_type_k  = "turbo4";
    plan_low.kv_type_v  = "turbo4";

    sandwich::dispatch::TieringPlan plan_high = plan_low;
    plan_high.gpu_layers = 12;

    const auto pred_low  = sandwich::dispatch::predict_decode_tps(desc, hw, plan_low, 256);
    const auto pred_high = sandwich::dispatch::predict_decode_tps(desc, hw, plan_high, 256);
    SANDWICH_TEST_CHECK(pred_low.valid && pred_high.valid);
    SANDWICH_TEST_CHECK(pred_low.predicted_tps > 0.0 && pred_high.predicted_tps > pred_low.predicted_tps);
    SANDWICH_TEST_CHECK(pred_low.cpu_weight_bytes > pred_high.cpu_weight_bytes);
    SANDWICH_TEST_CHECK(pred_high.gpu_weight_bytes > pred_low.gpu_weight_bytes);

    printf("  [PASS] test_roofline_predictor_pure_and_monotone (ngl=4 -> %.2f t/s, ngl=12 -> %.2f t/s)\n",
           pred_low.predicted_tps, pred_high.predicted_tps);
}

static void test_real_fleet_kv_parity_15_models() {
    namespace fs = std::filesystem;
    printf("[test_real_fleet_kv_parity_15_models] Starting...\n");

    const char * model_root = std::getenv("SANDWICH_MODEL_ROOT");
    if (!model_root || model_root[0] == '\0') {
        printf("[test_real_fleet_kv_parity_15_models] SKIP (SANDWICH_MODEL_ROOT not set).\n");
        return;
    }

    // 15 loadable fleet models relative to $SANDWICH_MODEL_ROOT
    // (the 2 excluded local models are unsupported arches: dory and inkling2_loop)
    const char * rel_paths[] = {
        "dense/Supra2.5-Pro-Instruct/Supra2.5-65M.F16.gguf",
        "dense/Bonsai-27B-GGUF/Bonsai-27B-Q1_0.gguf",
        "dense/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
        "dense/NVIDIA-Nemotron-3-Nano-4B-GGUF/NVIDIA-Nemotron-3-Nano-4B-Q6_K.gguf",
        "dense/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ3_XXS.gguf",
        "dense/c4ai-command-r-08-2024-GGUF/c4ai-command-r-08-2024-IQ3_XS.gguf",
        "dense/dolphin-2.8-mistral-7b-v02-GGUF/dolphin-2.8-mistral-7b-v02-Q4_K_S.gguf",
        "dense/gemma-4-31B-it-QAT-GGUF/gemma-4-31B-it-QAT-Q4_0.gguf",
        "moe/DeepSeek-Coder-V2-Lite-Instruct-GGUF/DeepSeek-Coder-V2-Lite-Instruct-IQ3_XXS.gguf",
        "moe/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-IQ3_XXS.gguf",
        "moe/LFM2-8B-A1B-Instruct-Quantum-IQ1C-Qwen3.6-35B-A3B-DISTILL-i1-GGUF/LFM2-8B-A1B-Instruct-Quantum-IQ1C-Qwen3.6-35B-A3B-DISTILL.i1-IQ2_XXS.gguf",
        "moe/Nemotron-3-Nano-30B-A3B-GGUF/Nemotron-3-Nano-30B-A3B-UD-IQ3_XXS.gguf",
        "moe/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
        "moe/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf",
        "moe/flint-GGUF/flint-UD-IQ3_XXS.gguf",
    };

    int tested = 0;
    for (const char * rel : rel_paths) {
        const std::string p_str = (fs::path(model_root) / rel).string();
        const char * p = p_str.c_str();
        std::error_code ec;
        if (!fs::exists(p, ec)) {
            continue;
        }
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p);
        SANDWICH_TEST_CHECK(desc.valid && !desc.unknown_architecture);

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        mparams.load_mtp     = true;

        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(nullptr, &gguf_free);
        llama_model_ptr model(nullptr);
        if (desc.shard_count <= 1) {
            mparams.no_alloc = true;
            struct gguf_init_params gip = { /* .no_alloc = */ true, /* .ctx = */ nullptr };
            g.reset(gguf_init_from_file(p, gip));
            SANDWICH_TEST_CHECK(g != nullptr);
            model.reset(llama_model_init_from_user(g.get(), noop_set_tensor_data, nullptr, mparams));
        } else {
            mparams.no_alloc = false;
            model.reset(llama_model_load_from_file(p, mparams));
        }
        SANDWICH_TEST_CHECK(model != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 4096;
        cparams.n_batch         = 2048;
        cparams.n_ubatch        = 512;
        cparams.n_seq_max       = 1;
        cparams.n_rs_seq        = 0;
        cparams.type_k          = GGML_TYPE_TURBO4_0;
        cparams.type_v          = GGML_TYPE_TURBO4_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.swa_full        = false;
        cparams.kv_unified      = false;
        cparams.moe_3tier       = false;
        cparams.moe_cache_size  = 0;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        SANDWICH_TEST_CHECK(ctx != nullptr);

        uint64_t kv_ctx_bytes = 0;
        for (const auto & kv : llama_get_memory_breakdown(ctx.get())) {
            kv_ctx_bytes += static_cast<uint64_t>(kv.second.context);
        }
        const uint64_t pred_bytes = desc.kv_budget_bytes(
            4096, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0, 512, 1, 0, false, true, false, true);
        if (kv_ctx_bytes != pred_bytes) {
            fprintf(stderr, "  [FAIL] Fleet KV mismatch for %s (%s): desc=%llu alloc=%llu diff=%lld\n",
                    desc.architecture.c_str(), p,
                    (unsigned long long) pred_bytes,
                    (unsigned long long) kv_ctx_bytes,
                    (long long) pred_bytes - (long long) kv_ctx_bytes);
            SANDWICH_TEST_CHECK(kv_ctx_bytes == pred_bytes);
        }
        ++tested;
    }

    if (tested == 0) {
        printf("  [SKIP] test_real_fleet_kv_parity_15_models (no local fleet GGUFs present)\n");
    } else {
        SANDWICH_TEST_CHECK(tested == 15);
        printf("  [PASS] test_real_fleet_kv_parity_15_models (%d/15 models at exact 0 B diff)\n", tested);
    }
}

static void test_qwen4exp_auto_kv_guard_narrow_scope() {
    namespace fs = std::filesystem;
    printf("[test_qwen4exp_auto_kv_guard_narrow_scope] Starting...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_qwen4exp_guard_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    auto make_arch_gguf = [&](const std::string & filename, const std::string & arch, bool is_moe, bool is_mla, bool has_indexer) -> fs::path {
        const fs::path p = tmp_dir / filename;
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        gguf_set_val_str(g, "general.architecture", arch.c_str());
        gguf_set_val_u32(g, (arch + ".block_count").c_str(), 16);
        gguf_set_val_u32(g, (arch + ".context_length").c_str(), 131072);
        gguf_set_val_u32(g, (arch + ".embedding_length").c_str(), 2048);
        gguf_set_val_u32(g, (arch + ".attention.head_count").c_str(), 16);
        gguf_set_val_u32(g, (arch + ".attention.head_count_kv").c_str(), 4);
        gguf_set_val_u32(g, (arch + ".attention.key_length").c_str(), 256);
        gguf_set_val_u32(g, (arch + ".attention.value_length").c_str(), 256);
        if (is_moe) {
            gguf_set_val_u32(g, "general.expert_count", 64);
            gguf_set_val_u32(g, (arch + ".expert_count").c_str(), 64);
            gguf_set_val_u32(g, (arch + ".expert_used_count").c_str(), 4);
        }
        if (is_mla) {
            gguf_set_val_u32(g, (arch + ".attention.kv_lora_rank").c_str(), 512);
            gguf_set_val_u32(g, (arch + ".attention.key_length_mla").c_str(), 576);
            gguf_set_val_u32(g, (arch + ".attention.value_length_mla").c_str(), 512);
        }
        if (has_indexer) {
            gguf_set_val_u32(g, (arch + ".attention.indexer.head_count").c_str(), 4);
            gguf_set_val_u32(g, (arch + ".attention.indexer.key_length").c_str(), 64);
            gguf_set_val_u32(g, (arch + ".attention.indexer.top_k").c_str(), 16);
            const uint32_t cr[4] = { 0, 0, 0, 4 };
            gguf_set_arr_data(g, (arch + ".attention.compress_ratios").c_str(), GGUF_TYPE_UINT32, cr, 4);
        }
        if (arch == "gemma4") {
            gguf_set_val_u32(g, "gemma4.attention.sliding_window", 512);
            gguf_set_val_u32(g, "gemma4.attention.key_length_swa", 256);
            gguf_set_val_u32(g, "gemma4.attention.value_length_swa", 256);
        }
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), true));
        gguf_free(g);
        fs::resize_file(p, 16000ULL * 1024ULL * 1024ULL);
        return p;
    };

    struct CaseSpec {
        const char * filename;
        const char * arch;
        bool         is_moe;
        bool         is_mla;
        bool         has_indexer;
        const char * expected_kv;
        bool         expect_guard_reason;
    };

    const CaseSpec cases[] = {
        // qwen4exp auto-KV guard retired after build_attn_qsa forward turbo-Q WHT fix: all 5 archs select turbo4 at 4096
        { "neutral-model-name.gguf",   "qwen4exp",  true,  false, true,  "turbo4", false },
        { "qwen35moe-control.gguf",    "qwen35moe", true,  false, false, "turbo4", false },
        { "deepseek2-mla-control.gguf","deepseek2", true,  true,  true,  "turbo4", false },
        { "glm4moe-control.gguf",      "glm4moe",   true,  false, true,  "turbo4", false },
        { "gemma4-control.gguf",       "gemma4",    false, false, false, "turbo4", false },
    };

    for (const auto & c : cases) {
        const fs::path p = make_arch_gguf(c.filename, c.arch, c.is_moe, c.is_mla, c.has_indexer);
        sandwich::dispatch::DispatchRequest req;
        req.model.path              = p.string();
        req.n_ctx                   = 4096;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
        SANDWICH_TEST_CHECK(plan.valid);
        SANDWICH_TEST_CHECK(plan.model_arch == c.arch);
        SANDWICH_TEST_CHECK(plan.kv_type_k == c.expected_kv);
        SANDWICH_TEST_CHECK(plan.kv_type_v == c.expected_kv);
        SANDWICH_TEST_CHECK(plan.kv_guard_reason.empty() == !c.expect_guard_reason);
        SANDWICH_TEST_CHECK(plan.turboquant_varn);
        SANDWICH_TEST_CHECK(plan.runtime_mem_cache_key.find("|turbo4|turbo4") != std::string::npos);
        printf("  arch=%-10s -> kv=%s/%s guard=%s\n",
               c.arch, plan.kv_type_k.c_str(), plan.kv_type_v.c_str(),
               plan.kv_guard_reason.empty() ? "<none>" : plan.kv_guard_reason.c_str());
    }

    // Long context (>= 32k / >= 48k):
    // - Both qwen4exp and qwen35moe stay safe at turbo4/turbo4 by default (sandwich_predict=false),
    //   while keeping long-context host placement (no_kv_offload=true) and reporting the suppression reason;
    // - turbo3 (32k) and turbo2 (49k) activate ONLY on explicit opt-in (sandwich_predict=true).
    {
        const fs::path pq4 = tmp_dir / "neutral-model-name.gguf";
        const fs::path pq3 = tmp_dir / "qwen35moe-control.gguf";
        sandwich::dispatch::DispatchRequest rq4;
        rq4.model.path              = pq4.string();
        rq4.n_ctx                   = 49152;
        rq4.explicit_non_model_spec = true;
        rq4.override_total_vram_mb  = 7767;
        rq4.override_free_vram_mb   = 7674;
        rq4.override_avail_ram_mb   = 18000;
        const auto pq4_long = sandwich::dispatch::plan_auto_dispatch(rq4);
        SANDWICH_TEST_CHECK(pq4_long.kv_type_k == "turbo4" && pq4_long.kv_type_v == "turbo4");
        SANDWICH_TEST_CHECK(pq4_long.no_kv_offload);
        SANDWICH_TEST_CHECK(!pq4_long.kv_guard_reason.empty());
        SANDWICH_TEST_CHECK(pq4_long.kv_guard_reason.find("low-bit ladder opt-in only") != std::string::npos);

        sandwich::dispatch::DispatchRequest rq4_opt49 = rq4;
        rq4_opt49.sandwich_predict = true;
        const auto pq4_opt49 = sandwich::dispatch::plan_auto_dispatch(rq4_opt49);
        SANDWICH_TEST_CHECK(pq4_opt49.kv_type_k == "turbo2" && pq4_opt49.kv_type_v == "turbo2");
        SANDWICH_TEST_CHECK(pq4_opt49.no_kv_offload);
        SANDWICH_TEST_CHECK(pq4_opt49.kv_guard_reason.empty());

        // Default (sandwich_predict = false): qwen35moe at 49152 uses safe turbo4/turbo4 + host placement
        sandwich::dispatch::DispatchRequest rq3_default;
        rq3_default.model.path              = pq3.string();
        rq3_default.n_ctx                   = 49152;
        rq3_default.explicit_non_model_spec = true;
        rq3_default.override_total_vram_mb  = 7767;
        rq3_default.override_free_vram_mb   = 7674;
        rq3_default.override_avail_ram_mb   = 18000;
        SANDWICH_TEST_CHECK(!rq3_default.sandwich_predict);
        const auto pq3_default = sandwich::dispatch::plan_auto_dispatch(rq3_default);
        SANDWICH_TEST_CHECK(pq3_default.kv_type_k == "turbo4" && pq3_default.kv_type_v == "turbo4");
        SANDWICH_TEST_CHECK(pq3_default.no_kv_offload);
        SANDWICH_TEST_CHECK(pq3_default.kv_guard_reason.find("low-bit ladder opt-in only") != std::string::npos);

        // Opt-in (sandwich_predict = true) at 32768 -> turbo3/turbo3 + host placement
        sandwich::dispatch::DispatchRequest rq3_opt32 = rq3_default;
        rq3_opt32.n_ctx            = 32768;
        rq3_opt32.sandwich_predict = true;
        const auto pq3_opt32 = sandwich::dispatch::plan_auto_dispatch(rq3_opt32);
        SANDWICH_TEST_CHECK(pq3_opt32.kv_type_k == "turbo3" && pq3_opt32.kv_type_v == "turbo3");
        SANDWICH_TEST_CHECK(pq3_opt32.no_kv_offload);
        SANDWICH_TEST_CHECK(pq3_opt32.kv_guard_reason.empty());

        // Opt-in (sandwich_predict = true) at 49152 -> turbo2/turbo2 + host placement
        sandwich::dispatch::DispatchRequest rq3_opt49 = rq3_default;
        rq3_opt49.sandwich_predict = true;
        const auto pq3_opt49 = sandwich::dispatch::plan_auto_dispatch(rq3_opt49);
        SANDWICH_TEST_CHECK(pq3_opt49.kv_type_k == "turbo2" && pq3_opt49.kv_type_v == "turbo2");
        SANDWICH_TEST_CHECK(pq3_opt49.no_kv_offload);
        SANDWICH_TEST_CHECK(pq3_opt49.kv_guard_reason.empty());
    }

    fs::remove_all(tmp_dir);
    printf("  [PASS] test_qwen4exp_auto_kv_guard_narrow_scope (5/5 archs verified)\n");
}

// Structural coverage fixtures for architecture shapes under-represented in local on-disk weights.
// Limitation: synthetic metadata GGUFs test planning, descriptor sizing, and dispatch logic ONLY;
// they contain no trained weights and CANNOT validate generation quality or numerical accuracy.
static void test_synthetic_architecture_structural_coverage() {
    namespace fs = std::filesystem;
    printf("Testing synthetic architecture structural coverage (planning/dispatch/sizing ONLY; no real-weight generation quality)...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_synth_struct_" + std::to_string(static_cast<int>(getpid())));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    auto make_ggml_ctx = []() -> ggml_context_ptr {
        struct ggml_init_params gp = {
            /* .mem_size   = */ size_t(2048) * ggml_tensor_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        return ggml_context_ptr(ggml_init(gp));
    };

    auto finalize_gguf = [&](struct gguf_context * g, const std::string & name, uint64_t simulated_bytes = 0) -> fs::path {
        const fs::path p = tmp_dir / name;
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), /*only_meta=*/true));
        if (simulated_bytes > 0) {
            fs::resize_file(p, simulated_bytes);
        }
        return p;
    };

    // (a) Coarse MoE (8 large experts): is_moe == true, is_fine_grained_moe == false
    {
        // 16 layers x 8 experts x (4096x14336 Q4_K) = ~12.7 GiB total weight inventory (> 8 GiB VRAM)
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "llama");
        gguf_set_val_u32(g.get(), "llama.block_count", 16);
        gguf_set_val_u32(g.get(), "llama.context_length", 32768);
        gguf_set_val_u32(g.get(), "llama.embedding_length", 4096);
        gguf_set_val_u32(g.get(), "llama.feed_forward_length", 14336);
        gguf_set_val_u32(g.get(), "llama.expert_count", 8);
        gguf_set_val_u32(g.get(), "llama.expert_used_count", 2);
        gguf_set_val_u32(g.get(), "llama.expert_feed_forward_length", 14336);
        gguf_set_val_u32(g.get(), "llama.attention.head_count", 32);
        gguf_set_val_u32(g.get(), "llama.attention.head_count_kv", 8);
        gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {4096, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {4096});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {4096, 2});
        for (int i = 0; i < 16; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {4096});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {4096, 4096});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {4096, 1024});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {4096, 1024});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {4096, 4096});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {4096});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {4096, 8});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_exps.weight", GGML_TYPE_Q4_K, {4096, 14336, 8});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_exps.weight", GGML_TYPE_Q4_K, {4096, 14336, 8});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_exps.weight", GGML_TYPE_Q4_K, {14336, 4096, 8});
        }

        const fs::path p = finalize_gguf(g.get(), "synth_coarse_moe_8x.gguf", 16ULL * 1024ULL * 1024ULL * 1024ULL);
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.is_moe && !desc.is_fine_grained_moe);
        SANDWICH_TEST_CHECK(desc.max_routed_experts == 8 && desc.max_active_experts == 2);
        SANDWICH_TEST_CHECK(desc.count_ffn_layers(sandwich::dispatch::LayerFfnKind::MOE) == 16);

        sandwich::dispatch::DispatchRequest req;
        req.model.path              = p.string();
        req.n_ctx                   = 4096;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
        SANDWICH_TEST_CHECK(plan.valid && plan.is_moe && !plan.is_fine_grained);
        SANDWICH_TEST_CHECK(plan.expert_count == 8);
        SANDWICH_TEST_CHECK(plan.moe_3tier && plan.moe_cache_slots == 8);
        printf("  [PASS] (a) coarse MoE (8 experts, is_fine_grained=0, cache_slots=%d)\n",
               plan.moe_cache_slots);
    }

    // (b) Zero attention, all recurrent: kv_total contains fixed recurrent state only (0 dynamic KV)
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "mamba");
        gguf_set_val_u32(g.get(), "mamba.block_count", 4);
        gguf_set_val_u32(g.get(), "mamba.context_length", 131072);
        gguf_set_val_u32(g.get(), "mamba.embedding_length", 256);
        gguf_set_val_u32(g.get(), "mamba.feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "mamba.attention.head_count", 0);
        gguf_set_val_u32(g.get(), "mamba.attention.head_count_kv", 0);
        const uint32_t recr_arr[4] = { 1, 1, 1, 1 };
        gguf_set_arr_data(g.get(), "mamba.attention.recurrent_layers", GGUF_TYPE_UINT32, recr_arr, 4);
        gguf_set_val_u32(g.get(), "mamba.ssm.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "mamba.ssm.state_size", 16);
        gguf_set_val_u32(g.get(), "mamba.ssm.group_count", 1);
        gguf_set_val_u32(g.get(), "mamba.ssm.inner_size", 512);
        gguf_set_val_f32(g.get(), "mamba.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ssm_in.weight", GGML_TYPE_Q4_K, {256, 1024});
            add_dummy_tensor(g.get(), gc.get(), b + "ssm_out.weight", GGML_TYPE_Q4_K, {512, 256});
        }

        const fs::path p = finalize_gguf(g.get(), "synth_zero_attn_all_recurrent.gguf", 512ULL * 1024ULL * 1024ULL);
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.has_recurrent && !desc.is_hybrid);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::RECURRENT_STATE) == 4);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 0);
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::SLIDING_WINDOW) == 0);
        SANDWICH_TEST_CHECK(desc.max_head_count_kv == 0 && desc.max_head_dim_k == 0 && desc.max_head_dim_v == 0);

        const uint64_t kv_4k   = desc.kv_budget_bytes(4096,   GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
        const uint64_t kv_128k = desc.kv_budget_bytes(131072, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
        const uint64_t expected_recr = 4ULL * (desc.ssm_r_elems + desc.ssm_s_elems) * sizeof(float);
        SANDWICH_TEST_CHECK(expected_recr > 0);
        SANDWICH_TEST_CHECK(kv_4k == expected_recr && kv_128k == expected_recr);

        sandwich::dispatch::DispatchRequest req;
        req.model.path              = p.string();
        req.n_ctx                   = 32768;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
        SANDWICH_TEST_CHECK(plan.valid && plan.head_dim == 0);
        printf("  [PASS] (b) zero-attention all-recurrent (recr=4, full_kv=0, context-invariant budget=%" PRIu64 " B)\n",
               kv_4k);
    }

    // (c) 250k vocab, small hidden -> output head projection (~580 MiB)
    {
        constexpr uint32_t kVocab  = 250000;
        constexpr uint32_t kHidden = 2304;
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "llama");
        gguf_set_val_u32(g.get(), "llama.block_count", 4);
        gguf_set_val_u32(g.get(), "llama.context_length", 32768);
        gguf_set_val_u32(g.get(), "llama.embedding_length", kHidden);
        gguf_set_val_u32(g.get(), "llama.feed_forward_length", 256);
        gguf_set_val_u32(g.get(), "llama.attention.head_count", 18);
        gguf_set_val_u32(g.get(), "llama.attention.head_count_kv", 2);
        gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        std::vector<const char *> toks(kVocab, "t");
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks.data(), kVocab);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {kHidden, kVocab});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {kHidden});
        // Q8_0 row size for 2304 = 72 * 34 = 2448 B -> 250000 * 2448 = 612,000,000 B (~583.6 MiB)
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q8_0, {kHidden, kVocab});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {kHidden});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {kHidden, kHidden});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {kHidden, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {kHidden, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {kHidden, kHidden});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {kHidden});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate.weight", GGML_TYPE_Q4_K, {kHidden, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_K, {kHidden, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_K, {256, kHidden});
        }

        const fs::path p = finalize_gguf(g.get(), "synth_vocab250k_small_hidden.gguf", 960ULL * 1024ULL * 1024ULL);
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.vocab_size == kVocab);
        SANDWICH_TEST_CHECK(!desc.quant.output_tied && desc.quant.output == "Q8_0");

        const uint64_t expected_out_bytes =
            static_cast<uint64_t>(ggml_row_size(GGML_TYPE_Q8_0, kHidden)) * kVocab; // 612,000,000 B (~583.6 MiB)
        const int64_t out_mib = static_cast<int64_t>(expected_out_bytes / (1024ULL * 1024ULL));
        SANDWICH_TEST_CHECK(out_mib >= 575 && out_mib <= 595);
        SANDWICH_TEST_CHECK(desc.total_global_weight_bytes > expected_out_bytes);

        // Full-fit tight VRAM budget: partial layer offload still pays the ~584 MiB output head projection
        sandwich::dispatch::DispatchRequest req;
        req.model.path                    = p.string();
        req.n_ctx                         = 4096;
        req.explicit_non_model_spec       = true;
        req.override_total_vram_mb        = 1500;
        req.override_free_vram_mb         = 1450;
        req.override_avail_ram_mb         = 18000;
        req.override_compute_load_mb      = 100;
        req.override_compute_lazy_vmm_mb  = 150;
        req.override_driver_overhead_mb   = 100;
        const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
        SANDWICH_TEST_CHECK(plan.valid && plan.gpu_layers > 0);
        SANDWICH_TEST_CHECK(plan.projected_weights_vram_mb >= out_mib);
        printf("  [PASS] (c) 250k vocab small hidden (output_head=%" PRId64 " MiB, gpu_layers=%d, proj_weights=%" PRId64 " MiB)\n",
               out_mib, plan.gpu_layers, plan.projected_weights_vram_mb);
    }

    // (d) Fused attn_qkv -> RoleQuantProfile classifies merged QKV tensor under attention role
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "phi3");
        gguf_set_val_u32(g.get(), "phi3.block_count", 4);
        gguf_set_val_u32(g.get(), "phi3.context_length", 32768);
        gguf_set_val_u32(g.get(), "phi3.embedding_length", 256);
        gguf_set_val_u32(g.get(), "phi3.feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "phi3.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "phi3.attention.head_count_kv", 2);
        gguf_set_val_f32(g.get(), "phi3.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            // Merged QKV is Q8_0 (104,448 B) > attn_output Q4_K (36,864 B), forcing attention dominant = Q8_0
            add_dummy_tensor(g.get(), gc.get(), b + "attn_qkv.weight", GGML_TYPE_Q8_0, {256, 384});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {256, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate.weight", GGML_TYPE_Q4_K, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up.weight", GGML_TYPE_Q4_K, {256, 512});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down.weight", GGML_TYPE_Q4_K, {512, 256});
        }

        const fs::path p = finalize_gguf(g.get(), "synth_fused_attn_qkv.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.has_tensor_inventory);
        SANDWICH_TEST_CHECK(desc.quant.attention == "Q8_0");
        SANDWICH_TEST_CHECK(desc.count_layers(sandwich::dispatch::LayerAttentionKind::FULL_KV) == 4);
        SANDWICH_TEST_CHECK(desc.layers[0].has_attn_tensors && desc.layers[0].attn_weight_bytes > 140000);
        printf("  [PASS] (d) fused attn_qkv (attention quant=%s, blk0 attn_bytes=%" PRIu64 ")\n",
               desc.quant.attention.c_str(), desc.layers[0].attn_weight_bytes);
    }

    // (e) Heterogeneous expert sizes across layers -> distinct expert_byte_size + per-group Tier-3 strides
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        ggml_context_ptr gc = make_ggml_ctx();
        gguf_set_val_str(g.get(), "general.architecture", "qwen3moe");
        gguf_set_val_u32(g.get(), "qwen3moe.block_count", 4);
        gguf_set_val_u32(g.get(), "qwen3moe.context_length", 32768);
        gguf_set_val_u32(g.get(), "qwen3moe.embedding_length", 256);
        gguf_set_val_u32(g.get(), "qwen3moe.expert_count", 16);
        gguf_set_val_u32(g.get(), "qwen3moe.expert_used_count", 4);
        gguf_set_val_u32(g.get(), "qwen3moe.expert_feed_forward_length", 512);
        gguf_set_val_u32(g.get(), "qwen3moe.attention.head_count", 8);
        gguf_set_val_u32(g.get(), "qwen3moe.attention.head_count_kv", 2);
        gguf_set_val_f32(g.get(), "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        add_dummy_tensor(g.get(), gc.get(), "token_embd.weight", GGML_TYPE_Q4_K, {256, 2});
        add_dummy_tensor(g.get(), gc.get(), "output_norm.weight", GGML_TYPE_F32, {256});
        add_dummy_tensor(g.get(), gc.get(), "output.weight", GGML_TYPE_Q6_K, {256, 2});

        const ggml_type exp_types[4] = {
            GGML_TYPE_IQ3_XXS, // smallest: group 0 would overflow groups 1..3 if single stride used
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_Q8_0,
        };
        for (int i = 0; i < 4; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add_dummy_tensor(g.get(), gc.get(), b + "attn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {256, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {256, 64});
            add_dummy_tensor(g.get(), gc.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {256, 256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_norm.weight", GGML_TYPE_F32, {256});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {256, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_gate_exps.weight", exp_types[i], {256, 512, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_up_exps.weight", exp_types[i], {256, 512, 16});
            add_dummy_tensor(g.get(), gc.get(), b + "ffn_down_exps.weight", exp_types[i], {512, 256, 16});
        }

        const fs::path p = finalize_gguf(g.get(), "synth_heterogeneous_experts.gguf");
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        SANDWICH_TEST_CHECK(desc.valid && desc.is_moe && desc.layers.size() == 4);

        // Verify per-layer expert_byte_size is strictly increasing (mixed quants across layers)
        std::vector<llama_moe_cache_detail::warm_group_spec> specs;
        for (size_t i = 0; i < 4; ++i) {
            SANDWICH_TEST_CHECK(desc.layers[i].expert_byte_size > 0);
            if (i > 0) {
                SANDWICH_TEST_CHECK(desc.layers[i].expert_byte_size > desc.layers[i - 1].expert_byte_size);
            }
            specs.push_back({
                static_cast<size_t>(desc.layers[i].expert_byte_size),
                static_cast<size_t>(desc.layers[i].routed_expert_bytes)
            });
        }

        const size_t cap_bytes = 64ULL * 1024ULL * 1024ULL;
        const auto plans = llama_moe_cache_detail::partition_warm_pool_groups(specs, cap_bytes);
        SANDWICH_TEST_CHECK(plans.size() == 4);
        size_t sum_pool = 0;
        size_t expected_base = 0;
        for (size_t i = 0; i < 4; ++i) {
            const size_t aligned = (specs[i].expert_bytes + 4095ULL) & ~size_t(4095);
            SANDWICH_TEST_CHECK(plans[i].slot_stride == aligned);
            SANDWICH_TEST_CHECK(plans[i].n_slots > 0);
            SANDWICH_TEST_CHECK(plans[i].base_offset == expected_base);
            expected_base += plans[i].pool_bytes;
            sum_pool += plans[i].pool_bytes;
        }
        SANDWICH_TEST_CHECK(plans[0].slot_stride < plans[3].slot_stride);
        SANDWICH_TEST_CHECK(sum_pool <= cap_bytes);
        printf("  [PASS] (e) heterogeneous experts (strides=[%zu, %zu, %zu, %zu], pool=%zu/%zu B)\n",
               plans[0].slot_stride, plans[1].slot_stride, plans[2].slot_stride, plans[3].slot_stride,
               sum_pool, cap_bytes);
    }

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_synthetic_architecture_structural_coverage (5/5 fixtures verified)\n");
}

static void test_kv_budget_matches_final_types() {
    namespace fs = std::filesystem;
    printf("Testing KV budget/type ordering (VRAM projection matches FINAL kv_type_k/v)...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_kv_budget_" + std::to_string(static_cast<int>(getpid())));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    auto make_model = [&](const char * fname, bool is_moe, uint64_t size_gb = 256) -> fs::path {
        const fs::path p = tmp_dir / fname;
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        const std::string arch = is_moe ? "qwen35moe" : "llama";
        gguf_set_val_str(g, "general.architecture", arch.c_str());
        gguf_set_val_u32(g, (arch + ".block_count").c_str(), 32);
        gguf_set_val_u32(g, (arch + ".context_length").c_str(), 131072);
        gguf_set_val_u32(g, (arch + ".embedding_length").c_str(), 4096);
        gguf_set_val_u32(g, (arch + ".attention.head_count").c_str(), 32);
        gguf_set_val_u32(g, (arch + ".attention.head_count_kv").c_str(), 8);
        gguf_set_val_u32(g, (arch + ".attention.key_length").c_str(), 128);
        gguf_set_val_u32(g, (arch + ".attention.value_length").c_str(), 128);
        if (is_moe) {
            gguf_set_val_u32(g, "general.expert_count", 128);
            gguf_set_val_u32(g, (arch + ".expert_count").c_str(), 128);
            gguf_set_val_u32(g, (arch + ".expert_used_count").c_str(), 8);
        }
        gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, p.c_str(), true));
        gguf_free(g);
        // Sparse oversized model so dense uses asymmetric split or partial offload (0 actual bytes used)
        fs::resize_file(p, size_gb * 1024ULL * 1024ULL * 1024ULL);
        return p;
    };

    auto ceil_mib = [](uint64_t b) -> int64_t {
        return static_cast<int64_t>((b + (1024ULL * 1024ULL) - 1ULL) / (1024ULL * 1024ULL));
    };

    // (1) Dense asym-squeeze + sandwich_predict at 49152 (split-KV path, gpu_layers == 0):
    // Previously budgeted (TURBO2_0, TURBO2_0) at :789-801/:818-830 before :861-864 swapped K -> turbo4!
    {
        const fs::path p = make_model("dense_asym_budget.gguf", false);
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        const uint64_t bytes_t2_t2 = desc.kv_budget_bytes(
            49152, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0, 512, 1, 0, false, true, false, true);
        const uint64_t bytes_t4_t2 = desc.kv_budget_bytes(
            49152, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0, 512, 1, 0, false, true, false, true);
        SANDWICH_TEST_CHECK(bytes_t4_t2 > bytes_t2_t2);

        sandwich::dispatch::DispatchRequest req;
        req.model.path                    = p.string();
        req.n_ctx                         = 49152;
        req.sandwich_predict              = true;
        req.asym_kv_squeeze               = true;
        req.explicit_non_model_spec       = true;
        // Force opt_layers=0 (split_kv=true, GPU holds KV) without needing a giant output head tensor
        req.override_total_vram_mb        = 7767;
        req.override_free_vram_mb         = 7674;
        req.override_avail_ram_mb         = 18000;
        req.vram_guard                    = "400M";
        const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
        SANDWICH_TEST_CHECK(plan.valid);
        SANDWICH_TEST_CHECK(plan.gpu_layers == 0 && plan.use_split_kv && !plan.no_kv_offload);
        SANDWICH_TEST_CHECK(plan.kv_type_k == "turbo4" && plan.kv_type_v == "turbo2");
        SANDWICH_TEST_CHECK(plan.projected_device_kv_vram_mb == ceil_mib(bytes_t4_t2));
        SANDWICH_TEST_CHECK(plan.projected_device_kv_vram_mb > ceil_mib(bytes_t2_t2));
        SANDWICH_TEST_CHECK(plan.runtime_mem_cache_key.find("|turbo4|turbo2") != std::string::npos);
        printf("  [PASS] Dense asym-squeeze@49152: final=turbo4/turbo2 proj_kv=%lld MiB (matches %llu B; old turbo2/turbo2 under-budgeted by %llu B)\n",
               (long long) plan.projected_device_kv_vram_mb,
               (unsigned long long) bytes_t4_t2,
               (unsigned long long) (bytes_t4_t2 - bytes_t2_t2));

        // Partial offload (~64 GiB = 2 GiB/layer -> gpu_layers > 1) at n_ctx=4096 with asym_kv_squeeze:
        // projected_device_kv_vram_mb matches active GPU layers at (TURBO4, TURBO2)
        const fs::path p_part = make_model("dense_partial_asym.gguf", false, 64);
        sandwich::dispatch::DispatchRequest req_part;
        req_part.model.path              = p_part.string();
        req_part.n_ctx                   = 4096;
        req_part.asym_kv_squeeze         = true;
        req_part.explicit_non_model_spec = true;
        req_part.override_total_vram_mb  = 7767;
        req_part.override_free_vram_mb   = 7674;
        req_part.override_avail_ram_mb   = 18000;
        const auto plan_part = sandwich::dispatch::plan_auto_dispatch(req_part);
        SANDWICH_TEST_CHECK(plan_part.valid && plan_part.gpu_layers > 1 && !plan_part.no_kv_offload);
        SANDWICH_TEST_CHECK(plan_part.kv_type_k == "turbo4" && plan_part.kv_type_v == "turbo2");
        const int64_t gpu_layers_active = std::max<int64_t>(0, 32 - std::max<int64_t>(0, 32 + 1 - plan_part.gpu_layers));
        SANDWICH_TEST_CHECK(gpu_layers_active > 0);
        const uint64_t full_4k_t4_t2 = desc.kv_budget_bytes(
            4096, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0, 512, 1, 0, false, true, false, true);
        const uint64_t gpu_4k_t4_t2 = (full_4k_t4_t2 * static_cast<uint64_t>(gpu_layers_active)) / 32ULL;
        SANDWICH_TEST_CHECK(plan_part.projected_device_kv_vram_mb == ceil_mib(gpu_4k_t4_t2));
    }

    // (2) MoE asym-squeeze at 49152: kv_planned_bytes matches FINAL (TURBO4_0, TURBO2_0), not TURBO4_0/TURBO4_0
    {
        const fs::path p = make_model("moe_asym_budget.gguf", true);
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p.string());
        const uint64_t bytes_t4_t4 = desc.kv_budget_bytes(
            49152, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0, 512, 1, 0, false, true, false, true);
        const uint64_t bytes_t4_t2 = desc.kv_budget_bytes(
            49152, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO2_0, 512, 1, 0, false, true, false, true);
        SANDWICH_TEST_CHECK(bytes_t4_t4 > bytes_t4_t2);

        sandwich::dispatch::DispatchRequest req;
        req.model.path              = p.string();
        req.n_ctx                   = 49152;
        req.sandwich_predict        = true;
        req.asym_kv_squeeze         = true;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        const auto plan = sandwich::dispatch::plan_auto_dispatch(req);
        SANDWICH_TEST_CHECK(plan.valid && plan.is_moe);
        SANDWICH_TEST_CHECK(plan.kv_type_k == "turbo4" && plan.kv_type_v == "turbo2");
        SANDWICH_TEST_CHECK(plan.projected_device_kv_vram_mb == ceil_mib(bytes_t4_t2));
        SANDWICH_TEST_CHECK(plan.projected_device_kv_vram_mb < ceil_mib(bytes_t4_t4));
        printf("  [PASS] MoE asym-squeeze@49152: final=turbo4/turbo2 proj_kv=%lld MiB (matches %llu B; old turbo4/turbo4 delta=%llu B)\n",
               (long long) plan.projected_device_kv_vram_mb,
               (unsigned long long) bytes_t4_t2,
               (unsigned long long) (bytes_t4_t4 - bytes_t4_t2));
    }

    fs::remove_all(tmp_dir, ec);
}

static void test_lazy_table_role_and_gpu_projection_invariance() {
    namespace fs = std::filesystem;
    printf("Testing sparse lazy lookup table role exclusion & GPU-projection invariance...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_lazy_role_" + std::to_string(static_cast<int>(getpid())));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    auto make_synth_qwen4_with_lazy = [&](const char * name, int64_t lazy_rows, ggml_type lazy_type, uint32_t head_count_kv = 2) -> fs::path {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        std::unique_ptr<struct ggml_context, decltype(&ggml_free)> gc(
            ggml_init({ 1024ULL * 1024ULL, nullptr, true }), &ggml_free);

        gguf_set_val_str(g.get(), "general.architecture", "qwen4exp");
        gguf_set_val_u32(g.get(), "qwen4exp.block_count", 12);
        gguf_set_val_u32(g.get(), "qwen4exp.context_length", 131072);
        gguf_set_val_u32(g.get(), "qwen4exp.embedding_length", 2048);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_count", 256);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_used_count", 8);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_feed_forward_length", 1024);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count", 32);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count_kv", head_count_kv);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.key_length", 128);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.value_length", 128);
        gguf_set_val_u32(g.get(), "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.state_size", 64);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.group_count", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.time_step_rank", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.inner_size", 2048);
        const uint32_t ratios[12] = { 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4 };
        gguf_set_arr_data(g.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, ratios, 12);
        const uint8_t recr[12] = { 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0 };
        gguf_set_arr_data(g.get(), "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recr, 12);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "gpt2");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        auto add_meta_tensor = [&](const std::string & tname, ggml_type ttype, std::initializer_list<int64_t> ne) {
            std::vector<int64_t> dims(ne);
            struct ggml_tensor * t = ggml_new_tensor(gc.get(), ttype, static_cast<int>(dims.size()), dims.data());
            ggml_set_name(t, tname.c_str());
            gguf_add_tensor(g.get(), t);
        };

        add_meta_tensor("token_embd.weight", GGML_TYPE_BF16, {2048, 2});
        add_meta_tensor("output.weight", GGML_TYPE_Q6_K, {2048, 2});
        if (lazy_rows > 0) {
            add_meta_tensor("per_layer_token_embd.weight", lazy_type, {128, lazy_rows});
        }
        for (int il = 0; il < 12; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            if ((il + 1) % 4 != 0) {
                add_meta_tensor(b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, 512});
                add_meta_tensor(b + "ssm_out.weight", GGML_TYPE_Q4_K, {2048, 2048});
            } else {
                add_meta_tensor(b + "attn_q.weight", GGML_TYPE_Q4_K, {2048, 512});
                add_meta_tensor(b + "attn_k.weight", GGML_TYPE_Q4_K, {2048, 256});
                add_meta_tensor(b + "attn_v.weight", GGML_TYPE_Q4_K, {2048, 256});
                add_meta_tensor(b + "attn_output.weight", GGML_TYPE_Q4_K, {512, 2048});
            }
            add_meta_tensor(b + "ffn_gate_inp.weight", GGML_TYPE_F32, {2048, 256});
            add_meta_tensor(b + "ffn_gate_exps.weight", GGML_TYPE_Q4_K, {2048, 1024, 256});
            add_meta_tensor(b + "ffn_up_exps.weight", GGML_TYPE_Q4_K, {2048, 1024, 256});
            add_meta_tensor(b + "ffn_down_exps.weight", GGML_TYPE_Q4_K, {1024, 2048, 256});
        }

        const fs::path p = tmp_dir / name;
        SANDWICH_TEST_CHECK(gguf_write_to_file(g.get(), p.c_str(), true));
        return p;
    };

    const fs::path p_base = make_synth_qwen4_with_lazy("qwen4_no_lazy.gguf", 0, GGML_TYPE_BF16);
    const int64_t rows_10g = (10LL * 1024LL * 1024LL * 1024LL) / 256LL; // 41,943,040 rows * 256 B = 10 GiB
    const int64_t rows_q8  = 160003584LL; // 160,003,584 * 136 B/row (Q8_0 [128]) = 21,760,487,424 B (~20.27 GiB)
    const int64_t rows_40g = (40LL * 1024LL * 1024LL * 1024LL) / 256LL; // 167,772,160 rows * 256 B = 40 GiB

    const fs::path p_10g   = make_synth_qwen4_with_lazy("qwen4_10g_lazy.gguf", rows_10g, GGML_TYPE_BF16);
    const fs::path p_q8    = make_synth_qwen4_with_lazy("qwen4_20g_q8.gguf",   rows_q8,  GGML_TYPE_Q8_0);
    const fs::path p_40g   = make_synth_qwen4_with_lazy("qwen4_40g_lazy.gguf", rows_40g, GGML_TYPE_BF16);
    const fs::path p_kvhi  = make_synth_qwen4_with_lazy("qwen4_kv_heavy.gguf", 0,        GGML_TYPE_BF16, 32);
    // Simulate realistic Qwen4 Shard 1 size (15,537,914,144 B = 14,818 MiB) + 10 / 20.27 / 40 GiB lazy table
    const uint64_t backbone_file_bytes = 15537914144ULL;
    fs::resize_file(p_base, backbone_file_bytes);
    fs::resize_file(p_10g,  backbone_file_bytes + 10ULL * 1024ULL * 1024ULL * 1024ULL);
    fs::resize_file(p_q8,   backbone_file_bytes + 21760487424ULL);
    fs::resize_file(p_40g,  backbone_file_bytes + 40ULL * 1024ULL * 1024ULL * 1024ULL);
    fs::resize_file(p_kvhi, backbone_file_bytes);

    const auto d0   = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p_base.string());
    const auto d10  = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p_10g.string());
    const auto dq8  = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p_q8.string());
    const auto d40  = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(p_40g.string());

    SANDWICH_TEST_CHECK(d0.valid && d10.valid && dq8.valid && d40.valid);
    SANDWICH_TEST_CHECK(d0.total_lazy_table_bytes == 0 && d0.quant.lazy_lookup_tables == "UNKNOWN");
    SANDWICH_TEST_CHECK(d10.total_lazy_table_bytes == 10ULL * 1024ULL * 1024ULL * 1024ULL);
    SANDWICH_TEST_CHECK(dq8.total_lazy_table_bytes == 21760487424ULL);
    SANDWICH_TEST_CHECK(d40.total_lazy_table_bytes == 40ULL * 1024ULL * 1024ULL * 1024ULL);
    SANDWICH_TEST_CHECK(d10.quant.lazy_lookup_tables == "BF16" && dq8.quant.lazy_lookup_tables == "Q8_0" && d40.quant.lazy_lookup_tables == "BF16");
    SANDWICH_TEST_CHECK(d10.total_global_weight_bytes == d0.total_global_weight_bytes);
    SANDWICH_TEST_CHECK(dq8.total_global_weight_bytes == d0.total_global_weight_bytes);
    SANDWICH_TEST_CHECK(d40.total_global_weight_bytes == d0.total_global_weight_bytes);

    auto run_plan = [](const fs::path & p, uint64_t avail_ram_mb, int32_t n_ctx = 4096) {
        sandwich::dispatch::DispatchRequest req;
        req.model.path              = p.string();
        req.n_ctx                   = n_ctx;
        req.moe_3tier               = true;
        req.moe_warm_ram_mb         = 14336;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        req.override_avail_ram_mb   = (int64_t) avail_ram_mb;
        return sandwich::dispatch::plan_auto_dispatch(req);
    };

    const auto pl0  = run_plan(p_base, 16436);
    const auto pl10 = run_plan(p_10g,  16436);
    const auto plq8 = run_plan(p_q8,   16436);
    const auto pl40 = run_plan(p_40g,  16436);
    // Genuinely infeasible resident requirement: 1M ctx with head_count_kv=32 (no_kv_offload=true -> host KV > MemAvailable)
    const auto pl_nogo = run_plan(p_kvhi, 16436, 1048576);
    // Also infeasible on low-RAM host (< 2 GiB OS reserve + 2 GiB viable pool floor)
    const auto pl_lowram = run_plan(p_base, 3500);

    // GPU VRAM projections MUST be invariant to sparse lazy table size
    SANDWICH_TEST_CHECK(pl10.projected_weights_vram_mb == pl0.projected_weights_vram_mb);
    SANDWICH_TEST_CHECK(plq8.projected_weights_vram_mb == pl0.projected_weights_vram_mb);
    SANDWICH_TEST_CHECK(pl40.projected_weights_vram_mb == pl0.projected_weights_vram_mb);
    SANDWICH_TEST_CHECK(pl10.projected_driver_vram_mb  == pl0.projected_driver_vram_mb);
    SANDWICH_TEST_CHECK(plq8.projected_driver_vram_mb  == pl0.projected_driver_vram_mb);
    SANDWICH_TEST_CHECK(pl40.projected_driver_vram_mb  == pl0.projected_driver_vram_mb);

    // Demand-paged lazy tables remain GO (20.27 GiB on 16.05 GiB avail -> GO with 10,292 MiB pool + WARN);
    // NO-GO triggers ONLY when resident set (reserve + floor + host KV/weights) exceeds MemAvailable.
    SANDWICH_TEST_CHECK(pl0.host_ram_feasible  && !pl0.host_ram_thrashing_warning  && pl0.moe_warm_ram_mb  == 14336);
    SANDWICH_TEST_CHECK(pl10.host_ram_feasible &&  pl10.host_ram_thrashing_warning && pl10.moe_warm_ram_mb == 10292);
    SANDWICH_TEST_CHECK(plq8.host_ram_feasible &&  plq8.host_ram_thrashing_warning && plq8.moe_warm_ram_mb == 10292);
    SANDWICH_TEST_CHECK(pl0.host_avail_ram_mb == 16436 && plq8.host_avail_ram_mb == 16436);
    SANDWICH_TEST_CHECK(pl0.moe_routed_experts_mb > 0 && plq8.moe_expert_coverage_pct > 0.0 && plq8.moe_expert_coverage_pct < pl0.moe_expert_coverage_pct);
    SANDWICH_TEST_CHECK(!plq8.host_ram_warning.empty());
    SANDWICH_TEST_CHECK(pl40.host_ram_feasible &&  pl40.host_ram_thrashing_warning && pl40.moe_warm_ram_mb == 10292);
    SANDWICH_TEST_CHECK(!pl_nogo.host_ram_feasible && pl_nogo.moe_warm_ram_mb == 0);
    SANDWICH_TEST_CHECK(!pl_lowram.host_ram_feasible && pl_lowram.moe_warm_ram_mb == 0);

    printf("  [PASS] lazy-role invariant: weights_vram=%lld MiB convB=%lld MiB across {0, 10, 20.27, 40} GiB; host_warm_mb={%d GO, %d GO+WARN, %d GO+WARN, %d GO+WARN, %d NO-GO resident-kv, %d NO-GO low-ram}\n",
           (long long) pl0.projected_weights_vram_mb, (long long) pl0.projected_driver_vram_mb,
           pl0.moe_warm_ram_mb, pl10.moe_warm_ram_mb, plq8.moe_warm_ram_mb, pl40.moe_warm_ram_mb, pl_nogo.moe_warm_ram_mb, pl_lowram.moe_warm_ram_mb);
    printf("  [INFO] 20.27 GiB lazy plan warning: %s\n", plq8.host_ram_warning.c_str());
    printf("  [INFO] resident-kv NO-GO reason: %s\n", pl_nogo.host_ram_reason.c_str());

    fs::remove_all(tmp_dir, ec);
}

static void test_analytic_compute_ubatch_selection() {
    printf("[test_analytic_compute_ubatch_selection] Starting...\n");
    namespace fs = std::filesystem;

    // 1. Verify Flash Next linear calibration: compute_mb(ub) = 450.09 + 0.2453125 * ub
    sandwich::dispatch::ModelCapabilityDescriptor fn_desc;
    fn_desc.embedding_length   = 2560;
    fn_desc.max_active_experts = 10;
    fn_desc.expert_ffn_length  = 640;
    const auto fn_model = sandwich::dispatch::estimate_analytic_compute_vram(fn_desc);
    SANDWICH_TEST_CHECK(std::abs(fn_model.base_mb - 450.09) < 1e-6);
    SANDWICH_TEST_CHECK(std::abs(fn_model.slope_mb - 0.2453125) < 1e-9);

    const struct { int32_t ub; double meas_compute; double meas_convb; } pts[4] = {
        {  64, 465.79, 7021.25 },
        { 128, 481.49, 7037.25 },
        { 256, 512.89, 7073.25 },
        { 512, 575.69, 7141.25 },
    };
    const double base_non_compute = 7021.25 - 465.79;
    for (const auto & p : pts) {
        const double pred_c = fn_model.compute_mb(p.ub);
        const double pred_b = base_non_compute + pred_c;
        SANDWICH_TEST_CHECK(std::abs(pred_c - p.meas_compute) < 0.01);
        SANDWICH_TEST_CHECK(std::abs(pred_b - p.meas_convb) < 15.0);
    }

    // 2. Verify flint cross-arch prediction (H=2048, dense_ffn=6144) reports un-clamped analytic estimate
    sandwich::dispatch::ModelCapabilityDescriptor flint_desc;
    flint_desc.embedding_length = 2048;
    flint_desc.dense_ffn_length = 6144;
    const auto flint_model = sandwich::dispatch::estimate_analytic_compute_vram(flint_desc);
    SANDWICH_TEST_CHECK(flint_model.compute_mb(512) > 540.0 && flint_model.compute_mb(512) < 570.0);

    // 3. Synthetic 48L 512-expert Flash-Next-shaped MoE GGUF verifying {512, 256, 128, 64} down-selection
    std::error_code ec;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_ub_analytic_" + std::to_string((int) getpid()));
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);
    const fs::path model_path = tmp_dir / "fixture_flashnext_shape.gguf";
    {
        struct gguf_context * g = gguf_init_empty();
        SANDWICH_TEST_CHECK(g != nullptr);
        gguf_set_val_str(g, "general.architecture", "qwen4exp");
        gguf_set_val_u32(g, "qwen4exp.block_count", 48);
        gguf_set_val_u32(g, "qwen4exp.context_length", 262144);
        gguf_set_val_u32(g, "qwen4exp.embedding_length", 2560);
        gguf_set_val_u32(g, "qwen4exp.expert_count", 512);
        gguf_set_val_u32(g, "qwen4exp.expert_used_count", 10);
        gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 640);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count", 24);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 2);
        gguf_set_val_u32(g, "qwen4exp.attention.key_length", 256);
        gguf_set_val_u32(g, "qwen4exp.attention.value_length", 256);
        gguf_set_val_u32(g, "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g, "qwen4exp.ssm.inner_size", 6144);
        gguf_set_val_u32(g, "qwen4exp.ssm.state_size", 128);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, model_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(model_path, 70910ULL * 1024ULL * 1024ULL);
    }

    auto plan_at_vram = [&](int64_t safe_cap_mb, int32_t override_chunk = 0) {
        const int64_t free_mb = safe_cap_mb + (int64_t) sandwich::dispatch::VRAM_RESERVE_MB;
        sandwich::dispatch::DispatchRequest req;
        req.model.path                    = model_path.string();
        req.n_ctx                         = 4096;
        req.moe_3tier                     = true;
        req.explicit_non_model_spec       = true;
        req.prefill_chunk_size            = override_chunk;
        req.override_total_vram_mb        = free_mb + 93;
        req.override_free_vram_mb         = free_mb;
        req.override_avail_ram_mb         = 18000;
        req.override_base_cuda_context_mb = 89;
        return sandwich::dispatch::plan_auto_dispatch(req);
    };

    // Roomy 8 GiB box (free=7674 -> safe_vram_cap_mb=7323): selects 512 with >= 64 MiB Conv(b) headroom
    const auto p_512 = plan_at_vram(7323);
    SANDWICH_TEST_CHECK(p_512.valid && p_512.moe_3tier && p_512.safe_vram_cap_mb == 7323);
    SANDWICH_TEST_CHECK(p_512.n_ubatch == 512);
    SANDWICH_TEST_CHECK(p_512.projected_compute_vmm_mb == fn_model.compute_mb_ceil(512));
    SANDWICH_TEST_CHECK(p_512.projected_driver_vram_mb <= p_512.safe_vram_cap_mb - sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB);

    // Explicit --prefill-chunk-size override honored
    const auto p_ovr = plan_at_vram(7323, 128);
    SANDWICH_TEST_CHECK(p_ovr.n_ubatch == 128);

    // Tight headroom cleanly steps down 512 -> 256 -> 128 -> 64
    const int64_t non_comp = (p_512.projected_weights_vram_mb - (int64_t) (p_512.moe_cache_size / (1024ULL * 1024ULL)))
                           + 1024 + p_512.projected_device_kv_vram_mb + p_512.projected_driver_overhead_mb;
    const auto p_256 = plan_at_vram(non_comp + fn_model.compute_mb_ceil(256) + sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB);
    const auto p_128 = plan_at_vram(non_comp + fn_model.compute_mb_ceil(128) + sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB);
    const auto p_64  = plan_at_vram(non_comp + fn_model.compute_mb_ceil(64)  + sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB);
    SANDWICH_TEST_CHECK(p_256.n_ubatch == 256);
    SANDWICH_TEST_CHECK(p_128.n_ubatch == 128);
    SANDWICH_TEST_CHECK(p_64.n_ubatch  == 64);

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] analytic ubatch: compute(512)=%.2f (Flash Next), selected={512, ovr=128, step=%d->%d->%d}\n",
           fn_model.compute_mb(512), p_256.n_ubatch, p_128.n_ubatch, p_64.n_ubatch);
}

static void test_analytic_ubatch_margin_regression() {
    printf("[test_analytic_ubatch_margin_regression] Starting...\n");
    // Worst observed cross-architecture analytic compute residual (measured - predicted) and Conv(b)
    // page/VMM rounding delta. Update these constants whenever a newly profiled model exceeds them.
    constexpr double WORST_KNOWN_CROSS_ARCH_RESIDUAL_MB = 24.89; // flint ub=512: 577.81 - 552.92 MiB
    constexpr double WORST_KNOWN_CONVB_ROUNDING_MB      = 10.10; // Flash Next ub=512 live Conv(b) delta

    struct CalibratedPoint {
        const char * name;
        uint32_t     embedding_length;
        uint32_t     dense_ffn_length;
        uint32_t     max_active_experts;
        uint32_t     expert_ffn_length;
        int32_t      n_ubatch;
        double       measured_compute_mb;
    };

    const CalibratedPoint calibration_set[] = {
        { "FlashNext-ub64",   2560,    0, 10, 640,  64, 465.79 },
        { "FlashNext-ub128",  2560,    0, 10, 640, 128, 481.49 },
        { "FlashNext-ub256",  2560,    0, 10, 640, 256, 512.89 },
        { "FlashNext-ub512",  2560,    0, 10, 640, 512, 575.69 },
        { "flint-ub512",      2048, 6144,  0,   0, 512, 577.81 },
    };

    double observed_max_underpredict_mb = 0.0;
    for (const auto & c : calibration_set) {
        sandwich::dispatch::ModelCapabilityDescriptor d;
        d.embedding_length   = c.embedding_length;
        d.dense_ffn_length   = c.dense_ffn_length;
        d.max_active_experts = c.max_active_experts;
        d.expert_ffn_length  = c.expert_ffn_length;
        const auto m = sandwich::dispatch::estimate_analytic_compute_vram(d);
        const double underpredict_mb = c.measured_compute_mb - m.compute_mb(c.n_ubatch);
        SANDWICH_TEST_CHECK(underpredict_mb <= WORST_KNOWN_CROSS_ARCH_RESIDUAL_MB + 0.01);
        if (underpredict_mb > observed_max_underpredict_mb) {
            observed_max_underpredict_mb = underpredict_mb;
        }
    }

    SANDWICH_TEST_CHECK(std::abs(observed_max_underpredict_mb - WORST_KNOWN_CROSS_ARCH_RESIDUAL_MB) < 0.05);
    SANDWICH_TEST_CHECK(static_cast<double>(sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB) >
                        observed_max_underpredict_mb);
    SANDWICH_TEST_CHECK(static_cast<double>(sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB) >
                        observed_max_underpredict_mb + WORST_KNOWN_CONVB_ROUNDING_MB);

    printf("  [PASS] analytic ubatch margin regression: margin=%lld MiB > worst_compute_residual=%.2f MiB (flint) + convB_round=%.2f MiB (Flash Next) = %.2f MiB\n",
           (long long) sandwich::dispatch::ANALYTIC_UBATCH_SAFETY_MARGIN_MB,
           observed_max_underpredict_mb,
           WORST_KNOWN_CONVB_ROUNDING_MB,
           observed_max_underpredict_mb + WORST_KNOWN_CONVB_ROUNDING_MB);
}

static void test_moe_warm_ram_mb_user_set_pin() {
    namespace fs = std::filesystem;
    printf("[test_moe_warm_ram_mb_user_set_pin] Starting...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_pin_warm_" + std::to_string(static_cast<int>(getpid())));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    auto write_qwen4_with_lazy = [&](const char * name, int64_t lazy_rows) -> fs::path {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        std::unique_ptr<struct ggml_context, decltype(&ggml_free)> gc(
            ggml_init({ 1024ULL * 1024ULL, nullptr, true }), &ggml_free);

        gguf_set_val_str(g.get(), "general.architecture", "qwen4exp");
        gguf_set_val_u32(g.get(), "qwen4exp.block_count", 12);
        gguf_set_val_u32(g.get(), "qwen4exp.context_length", 131072);
        gguf_set_val_u32(g.get(), "qwen4exp.embedding_length", 2048);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_count", 256);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_used_count", 8);
        gguf_set_val_u32(g.get(), "qwen4exp.expert_feed_forward_length", 1024);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count", 32);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count_kv", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.key_length", 128);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.value_length", 128);
        gguf_set_val_u32(g.get(), "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.conv_kernel", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.state_size", 64);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.group_count", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.time_step_rank", 4);
        gguf_set_val_u32(g.get(), "qwen4exp.ssm.inner_size", 2048);
        const uint32_t ratios[12] = { 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4 };
        gguf_set_arr_data(g.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, ratios, 12);
        const uint8_t recr[12] = { 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0 };
        gguf_set_arr_data(g.get(), "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recr, 12);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "gpt2");
        const char * toks[2] = { "<unk>", "<s>" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, 2);

        auto add_meta_tensor = [&](const std::string & tname, ggml_type ttype, std::initializer_list<int64_t> ne) {
            std::vector<int64_t> dims(ne);
            struct ggml_tensor * t = ggml_new_tensor(gc.get(), ttype, static_cast<int>(dims.size()), dims.data());
            ggml_set_name(t, tname.c_str());
            gguf_add_tensor(g.get(), t);
        };

        add_meta_tensor("token_embd.weight", GGML_TYPE_BF16, {2048, 2});
        add_meta_tensor("output.weight", GGML_TYPE_Q6_K, {2048, 2});
        if (lazy_rows > 0) {
            add_meta_tensor("per_layer_token_embd.weight", GGML_TYPE_Q8_0, {128, lazy_rows});
        }
        for (int il = 0; il < 12; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            if ((il + 1) % 4 != 0) {
                add_meta_tensor(b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, 512});
                add_meta_tensor(b + "ssm_out.weight", GGML_TYPE_Q4_K, {2048, 2048});
            } else {
                add_meta_tensor(b + "attn_q.weight", GGML_TYPE_Q4_K, {2048, 512});
                add_meta_tensor(b + "attn_k.weight", GGML_TYPE_Q4_K, {2048, 256});
                add_meta_tensor(b + "attn_v.weight", GGML_TYPE_Q4_K, {2048, 256});
                add_meta_tensor(b + "attn_output.weight", GGML_TYPE_Q4_K, {512, 2048});
            }
            add_meta_tensor(b + "ffn_gate_inp.weight", GGML_TYPE_F32, {2048, 256});
            add_meta_tensor(b + "ffn_gate_exps.weight", GGML_TYPE_Q4_K, {2048, 1024, 256});
            add_meta_tensor(b + "ffn_up_exps.weight", GGML_TYPE_Q4_K, {2048, 1024, 256});
            add_meta_tensor(b + "ffn_down_exps.weight", GGML_TYPE_Q4_K, {1024, 2048, 256});
        }

        const fs::path p = tmp_dir / name;
        SANDWICH_TEST_CHECK(gguf_write_to_file(g.get(), p.c_str(), true));
        return p;
    };

    const int64_t rows_q8 = 160003584LL; // 21,760,487,424 B (~20.27 GiB)
    const fs::path p_q8   = write_qwen4_with_lazy("qwen4_pin_test.gguf", rows_q8);
    fs::resize_file(p_q8, 15537914144ULL + 21760487424ULL);

    auto run_pin_plan = [&](int32_t warm_mb, bool user_set) {
        sandwich::dispatch::DispatchRequest req;
        req.model.path              = p_q8.string();
        req.n_ctx                   = 4096;
        req.moe_3tier               = true;
        req.moe_warm_ram_mb         = warm_mb;
        req.moe_warm_ram_mb_user_set = user_set;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        req.override_avail_ram_mb   = 16436;
        return sandwich::dispatch::plan_auto_dispatch(req);
    };

    // Unpinned request must get dynamic cap (10,292 MiB on 16,436 MiB avail with 20.27 GiB lazy table, 4 GiB extra reserve)
    const auto pl_unpinned = run_pin_plan(14336, false);
    SANDWICH_TEST_CHECK(pl_unpinned.moe_warm_ram_mb == 10292);
    SANDWICH_TEST_CHECK(pl_unpinned.host_ram_feasible && pl_unpinned.host_ram_thrashing_warning);

    // Pinned 7168 MiB and pinned 5120 MiB must survive auto-dispatch unchanged
    const auto pl_pin_7168 = run_pin_plan(7168, true);
    SANDWICH_TEST_CHECK(pl_pin_7168.moe_warm_ram_mb == 7168);
    SANDWICH_TEST_CHECK(pl_pin_7168.host_ram_feasible && pl_pin_7168.host_ram_thrashing_warning);

    const auto pl_pin_5120 = run_pin_plan(5120, true);
    SANDWICH_TEST_CHECK(pl_pin_5120.moe_warm_ram_mb == 5120);
    SANDWICH_TEST_CHECK(pl_pin_5120.host_ram_feasible && pl_pin_5120.host_ram_thrashing_warning);

    printf("  [PASS] moe_warm_ram_mb_user_set pin: unpinned(14336)->%d MiB, pinned(7168)->%d MiB, pinned(5120)->%d MiB\n",
           pl_unpinned.moe_warm_ram_mb, pl_pin_7168.moe_warm_ram_mb, pl_pin_5120.moe_warm_ram_mb);

    fs::remove_all(tmp_dir, ec);
}

static void test_external_engram_path_two_consumers() {
    namespace fs = std::filesystem;
    printf("[test_external_engram_path_two_consumers] Starting...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_ext_engram_" + std::to_string(static_cast<int>(getpid())));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    // Default llama_model_params must initialize dsv41_engram_path to nullptr
    const llama_model_params def_mp = llama_model_default_params();
    SANDWICH_TEST_CHECK(def_mp.dsv41_engram_path == nullptr);

    // Consumer 1 (llama-model-loader via llama_model_load_from_file):
    // Build a minimal 2-layer split-2 gemma4 model (shard 1 only, NO 00002-of-00002 symlink)
    // plus a standalone external PLE GGUF holding per_layer_token_embd.weight.
    const fs::path gemma_shard1 = tmp_dir / "gemma_ext-00001-of-00002.gguf";
    const fs::path gemma_ext_ple = tmp_dir / "standalone_ngram_table.gguf";
    {
        const int64_t n_vocab = 4;
        const int64_t n_embd = 32;
        const int64_t n_ff = 64;
        const int64_t n_head = 2;
        const int64_t n_head_kv = 1;
        const int64_t head_dim = 16;
        const int64_t n_layer = 2;
        const int64_t n_embd_per_layer = 4;

        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g1(gguf_init_empty(), &gguf_free);
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g2(gguf_init_empty(), &gguf_free);
        std::unique_ptr<struct ggml_context, decltype(&ggml_free)> gc(
            ggml_init({ 32ULL * 1024ULL * 1024ULL, nullptr, false }), &ggml_free);

        auto populate_kv = [&](struct gguf_context * g) {
            gguf_set_val_str(g, "general.architecture", "gemma4");
            gguf_set_val_str(g, "general.name", "test-gemma4-ext-ple");
            gguf_set_val_u32(g, "gemma4.block_count", (uint32_t) n_layer);
            gguf_set_val_u32(g, "gemma4.context_length", 64);
            gguf_set_val_u32(g, "gemma4.embedding_length", (uint32_t) n_embd);
            gguf_set_val_u32(g, "gemma4.feed_forward_length", (uint32_t) n_ff);
            gguf_set_val_u32(g, "gemma4.attention.head_count", (uint32_t) n_head);
            gguf_set_val_u32(g, "gemma4.attention.head_count_kv", (uint32_t) n_head_kv);
            gguf_set_val_u32(g, "gemma4.attention.key_length", (uint32_t) head_dim);
            gguf_set_val_u32(g, "gemma4.attention.value_length", (uint32_t) head_dim);
            gguf_set_val_u32(g, "gemma4.attention.key_length_swa", (uint32_t) head_dim);
            gguf_set_val_u32(g, "gemma4.attention.value_length_swa", (uint32_t) head_dim);
            gguf_set_val_u32(g, "gemma4.attention.sliding_window", 32);
            const uint8_t swa_pat[2] = { 1, 0 };
            gguf_set_arr_data(g, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, 2);
            gguf_set_val_f32(g, "gemma4.rope.freq_base_swa", 10000.0f);
            gguf_set_val_f32(g, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
            gguf_set_val_u32(g, "gemma4.embedding_length_per_layer_input", (uint32_t) n_embd_per_layer);
            gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
            const char * toks[4] = { "<unk>", "<s>", "</s>", "a" };
            const float scores[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const int32_t types[4] = { 2, 3, 3, 1 };
            gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 4);
            gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, 4);
            gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 4);
            gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
            gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
            gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
        };
        populate_kv(g1.get());
        populate_kv(g2.get());

        auto add_data_tensor = [&](struct gguf_context * g, const std::string & tname, ggml_type ttype, std::initializer_list<int64_t> ne) {
            std::vector<int64_t> dims(ne);
            struct ggml_tensor * t = ggml_new_tensor(gc.get(), ttype, static_cast<int>(dims.size()), dims.data());
            ggml_set_name(t, tname.c_str());
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(g, t);
        };

        int32_t shard1_tensors = 0;
        auto add_s1 = [&](const std::string & tname, std::initializer_list<int64_t> ne) {
            add_data_tensor(g1.get(), tname, GGML_TYPE_F32, ne);
            ++shard1_tensors;
        };
        add_s1("token_embd.weight", {n_embd, n_vocab});
        add_s1("per_layer_model_proj.weight", {n_embd, n_embd_per_layer * n_layer});
        add_s1("per_layer_proj_norm.weight", {n_embd_per_layer});
        add_s1("output_norm.weight", {n_embd});
        for (int il = 0; il < n_layer; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            add_s1(b + "attn_norm.weight", {n_embd});
            add_s1(b + "attn_q.weight", {n_embd, head_dim * n_head});
            add_s1(b + "attn_k.weight", {n_embd, head_dim * n_head_kv});
            add_s1(b + "attn_output.weight", {head_dim * n_head, n_embd});
            add_s1(b + "attn_q_norm.weight", {head_dim});
            add_s1(b + "attn_k_norm.weight", {head_dim});
            add_s1(b + "post_attention_norm.weight", {n_embd});
            if (il == 1) {
                add_s1("rope_freqs.weight", {head_dim / 2});
            }
            add_s1(b + "ffn_norm.weight", {n_embd});
            add_s1(b + "ffn_gate.weight", {n_embd, n_ff});
            add_s1(b + "ffn_up.weight", {n_embd, n_ff});
            add_s1(b + "ffn_down.weight", {n_ff, n_embd});
            add_s1(b + "post_ffw_norm.weight", {n_embd});
            add_s1(b + "inp_gate.weight", {n_embd, n_embd_per_layer});
            add_s1(b + "proj.weight", {n_embd_per_layer, n_embd});
            add_s1(b + "post_norm.weight", {n_embd});
        }

        gguf_set_val_u16(g1.get(), "split.no", 0);
        gguf_set_val_u16(g1.get(), "split.count", 2);
        gguf_set_val_i32(g1.get(), "split.tensors.count", shard1_tensors + 1);

        // External standalone table (no split.* keys, non-split filename, zero symlink)
        add_data_tensor(g2.get(), "per_layer_token_embd.weight", GGML_TYPE_F32, {n_embd_per_layer * n_layer, n_vocab});

        SANDWICH_TEST_CHECK(gguf_write_to_file(g1.get(), gemma_shard1.c_str(), false));
        SANDWICH_TEST_CHECK(gguf_write_to_file(g2.get(), gemma_ext_ple.c_str(), false));

        // Without dsv41_engram_path and without 00002 symlink, loading must fail
        llama_model_params mp_fail = llama_model_default_params();
        mp_fail.n_gpu_layers = 0;
        mp_fail.no_alloc = false;
        llama_model * m_fail = llama_model_load_from_file(gemma_shard1.c_str(), mp_fail);
        SANDWICH_TEST_CHECK(m_fail == nullptr);

        // (i) With dsv41_engram_path pointing to standalone external GGUF and NO symlink, load succeeds
        llama_model_params mp_ok = llama_model_default_params();
        mp_ok.n_gpu_layers = 0;
        mp_ok.no_alloc = false;
        std::string ext_ple_str = gemma_ext_ple.string();
        mp_ok.dsv41_engram_path = ext_ple_str.c_str();
        llama_model * m_ok = llama_model_load_from_file(gemma_shard1.c_str(), mp_ok);
        SANDWICH_TEST_CHECK(m_ok != nullptr);
        llama_model_free(m_ok);
    }

    // Consumer 2 (model_descriptor + unified_planner):
    // Build a 12L qwen4exp primary shard (no 00002 symlink) + standalone external 20.27 GiB Q8_0 engram GGUF.
    const fs::path qwen_shard1   = tmp_dir / "qwen4_ext-00001-of-00002.gguf";
    const fs::path qwen_ext_q8   = tmp_dir / "Qwen4-35B-A3B-ngram-Q8_0.gguf";
    const int64_t  rows_q8       = 160003584LL;
    const uint64_t expected_lazy = 21760487424ULL;
    {
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g1(gguf_init_empty(), &gguf_free);
        std::unique_ptr<struct gguf_context, decltype(&gguf_free)> g2(gguf_init_empty(), &gguf_free);
        std::unique_ptr<struct ggml_context, decltype(&ggml_free)> gc(
            ggml_init({ 1024ULL * 1024ULL, nullptr, true }), &ggml_free);

        auto set_qwen4_kv = [](struct gguf_context * g) {
            gguf_set_val_str(g, "general.architecture", "qwen4exp");
            gguf_set_val_u32(g, "qwen4exp.block_count", 12);
            gguf_set_val_u32(g, "qwen4exp.context_length", 131072);
            gguf_set_val_u32(g, "qwen4exp.embedding_length", 2048);
            gguf_set_val_u32(g, "qwen4exp.expert_count", 256);
            gguf_set_val_u32(g, "qwen4exp.expert_used_count", 8);
            gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 1024);
            gguf_set_val_u32(g, "qwen4exp.attention.head_count", 32);
            gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 2);
            gguf_set_val_u32(g, "qwen4exp.attention.key_length", 128);
            gguf_set_val_u32(g, "qwen4exp.attention.value_length", 128);
            gguf_set_val_u32(g, "qwen4exp.full_attention_interval", 4);
            gguf_set_val_u32(g, "qwen4exp.ssm.conv_kernel", 4);
            gguf_set_val_u32(g, "qwen4exp.ssm.state_size", 64);
            gguf_set_val_u32(g, "qwen4exp.ssm.group_count", 2);
            gguf_set_val_u32(g, "qwen4exp.ssm.time_step_rank", 4);
            gguf_set_val_u32(g, "qwen4exp.ssm.inner_size", 2048);
            const uint32_t ratios[12] = { 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4 };
            gguf_set_arr_data(g, "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, ratios, 12);
            const uint8_t recr[12] = { 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0 };
            gguf_set_arr_data(g, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recr, 12);
            gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
            const char * toks[2] = { "<unk>", "<s>" };
            gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 2);
        };
        set_qwen4_kv(g1.get());
        gguf_set_val_u16(g1.get(), "split.no", 0);
        gguf_set_val_u16(g1.get(), "split.count", 2);
        gguf_set_val_str(g2.get(), "general.architecture", "qwen4exp");

        auto add_meta_tensor = [&](struct gguf_context * g, const std::string & tname, ggml_type ttype, std::initializer_list<int64_t> ne) {
            std::vector<int64_t> dims(ne);
            struct ggml_tensor * t = ggml_new_tensor(gc.get(), ttype, static_cast<int>(dims.size()), dims.data());
            ggml_set_name(t, tname.c_str());
            gguf_add_tensor(g, t);
        };
        add_meta_tensor(g1.get(), "token_embd.weight", GGML_TYPE_BF16, {2048, 2});
        add_meta_tensor(g1.get(), "output.weight", GGML_TYPE_Q6_K, {2048, 2});
        for (int il = 0; il < 12; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            if ((il + 1) % 4 != 0) {
                add_meta_tensor(g1.get(), b + "ssm_conv1d.weight", GGML_TYPE_F32, {4, 512});
                add_meta_tensor(g1.get(), b + "ssm_out.weight", GGML_TYPE_Q4_K, {2048, 2048});
            } else {
                add_meta_tensor(g1.get(), b + "attn_q.weight", GGML_TYPE_Q4_K, {2048, 512});
                add_meta_tensor(g1.get(), b + "attn_k.weight", GGML_TYPE_Q4_K, {2048, 256});
                add_meta_tensor(g1.get(), b + "attn_v.weight", GGML_TYPE_Q4_K, {2048, 256});
                add_meta_tensor(g1.get(), b + "attn_output.weight", GGML_TYPE_Q4_K, {512, 2048});
            }
            add_meta_tensor(g1.get(), b + "ffn_gate_inp.weight", GGML_TYPE_F32, {2048, 256});
            add_meta_tensor(g1.get(), b + "ffn_gate_exps.weight", GGML_TYPE_Q4_K, {2048, 1024, 256});
            add_meta_tensor(g1.get(), b + "ffn_up_exps.weight", GGML_TYPE_Q4_K, {2048, 1024, 256});
            add_meta_tensor(g1.get(), b + "ffn_down_exps.weight", GGML_TYPE_Q4_K, {1024, 2048, 256});
        }
        add_meta_tensor(g2.get(), "per_layer_token_embd.weight", GGML_TYPE_Q8_0, {128, rows_q8});

        SANDWICH_TEST_CHECK(gguf_write_to_file(g1.get(), qwen_shard1.c_str(), true));
        SANDWICH_TEST_CHECK(gguf_write_to_file(g2.get(), qwen_ext_q8.c_str(), true));
        fs::resize_file(qwen_shard1, 15537914144ULL);
        fs::resize_file(qwen_ext_q8, expected_lazy);
    }

    // Without external path and without symlink, descriptor sees lazy=0 and planner misses it
    const auto desc_missing = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(qwen_shard1.string());
    SANDWICH_TEST_CHECK(desc_missing.valid && desc_missing.total_lazy_table_bytes == 0);

    // (ii) With external path (no symlink), descriptor sees exact external tensor bytes
    const auto desc_ext = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(
        qwen_shard1.string(), qwen_ext_q8.string());
    SANDWICH_TEST_CHECK(desc_ext.valid && desc_ext.total_lazy_table_bytes == expected_lazy);
    SANDWICH_TEST_CHECK(desc_ext.quant.lazy_lookup_tables == "Q8_0");

    // (iii)-(iv) Planner with req.dsv41_engram_path reflects reserve/cap reduction and emits thrashing WARN
    auto run_ext_plan = [&](const std::string & ext_path) {
        sandwich::dispatch::DispatchRequest req;
        req.model.path              = qwen_shard1.string();
        req.dsv41_engram_path       = ext_path;
        req.n_ctx                   = 4096;
        req.moe_3tier               = true;
        req.moe_warm_ram_mb         = 14336;
        req.explicit_non_model_spec = true;
        req.override_total_vram_mb  = 7767;
        req.override_free_vram_mb   = 7674;
        req.override_avail_ram_mb   = 18000;
        req.override_avail_ram_mb   = 16436;
        return sandwich::dispatch::plan_auto_dispatch(req);
    };

    const auto pl_no_ext = run_ext_plan("");
    SANDWICH_TEST_CHECK(!pl_no_ext.host_ram_thrashing_warning);
    SANDWICH_TEST_CHECK(pl_no_ext.moe_warm_ram_mb == 14336);

    const auto pl_with_ext = run_ext_plan(qwen_ext_q8.string());
    SANDWICH_TEST_CHECK(pl_with_ext.host_ram_feasible);
    SANDWICH_TEST_CHECK(pl_with_ext.moe_warm_ram_mb == 10292);
    SANDWICH_TEST_CHECK(pl_with_ext.host_ram_thrashing_warning);
    SANDWICH_TEST_CHECK(!pl_with_ext.host_ram_warning.empty());
    SANDWICH_TEST_CHECK(pl_with_ext.host_ram_warning.find("reserve 6144 MiB") != std::string::npos);

    printf("  [PASS] external engram two-consumers (no symlink): load_without_ext=nullptr, load_with_ext=ok, lazy=%llu B, warm_mb=%d (reserve 6144 MiB), warn=%s\n",
           (unsigned long long) desc_ext.total_lazy_table_bytes,
           pl_with_ext.moe_warm_ram_mb,
           pl_with_ext.host_ram_warning.c_str());

    fs::remove_all(tmp_dir, ec);
}

static void test_explicit_mtp_bypasses_drafter_discovery() {
    namespace fs = std::filesystem;
    printf("[test_explicit_mtp_bypasses_drafter_discovery] Starting...\n");

    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_mtp_bypass_" + std::to_string(static_cast<int>(getpid())));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    const fs::path target_moe_path   = tmp_dir / "qwen4_target.gguf";
    const fs::path target_dense_path = tmp_dir / "dense_target.gguf";
    const fs::path draft_path        = tmp_dir / "qwen4_dflash_draft.gguf";

    // Matching tokenizer vocab=256 and embd=2048 so find_compatible_drafter finds draft_path automatically
    {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen4exp");
        gguf_set_val_u32(g, "qwen4exp.block_count", 41);
        gguf_set_val_u32(g, "qwen4exp.embedding_length", 2048);
        gguf_set_val_u32(g, "qwen4exp.expert_count", 256);
        gguf_set_val_u32(g, "qwen4exp.expert_used_count", 8);
        gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 1024);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count", 16);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 2);
        gguf_set_val_u32(g, "qwen4exp.attention.key_length", 256);
        gguf_set_val_u32(g, "qwen4exp.attention.value_length", 256);
        gguf_set_val_u32(g, "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g, "qwen4exp.nextn_predict_layers", 1);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        std::vector<std::string> tok_strs(256);
        std::vector<const char *> tok_ptrs(256);
        for (int i = 0; i < 256; ++i) {
            tok_strs[i] = "tok_" + std::to_string(i);
            tok_ptrs[i] = tok_strs[i].c_str();
        }
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, target_moe_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(target_moe_path, 15ULL * 1024ULL * 1024ULL * 1024ULL);
    }
    {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "llama");
        gguf_set_val_u32(g, "llama.block_count", 32);
        gguf_set_val_u32(g, "llama.embedding_length", 2048);
        gguf_set_val_u32(g, "llama.attention.head_count", 16);
        gguf_set_val_u32(g, "llama.attention.head_count_kv", 8);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        std::vector<std::string> tok_strs(256);
        std::vector<const char *> tok_ptrs(256);
        for (int i = 0; i < 256; ++i) {
            tok_strs[i] = "tok_" + std::to_string(i);
            tok_ptrs[i] = tok_strs[i].c_str();
        }
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, target_dense_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(target_dense_path, 2000ULL * 1024ULL * 1024ULL);
    }
    {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "dflash");
        gguf_set_val_u32(g, "dflash.block_count", 5);
        gguf_set_val_u32(g, "dflash.embedding_length", 2048);
        gguf_set_val_u32(g, "dflash.attention.head_count", 16);
        gguf_set_val_u32(g, "dflash.attention.head_count_kv", 2);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        std::vector<std::string> tok_strs(256);
        std::vector<const char *> tok_ptrs(256);
        for (int i = 0; i < 256; ++i) {
            tok_strs[i] = "tok_" + std::to_string(i);
            tok_ptrs[i] = tok_strs[i].c_str();
        }
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, draft_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(draft_path, 64ULL * 1024ULL * 1024ULL); // >= 50 MiB discovery threshold
    }

    // 1. Unset speculative request still gets automatic drafter discovery
    {
        common_params params;
        params.sandwich_auto = true;
        params.model.path = target_moe_path.string();
        params.n_ctx = 4096;
        params.speculative.types.clear(); // unset (Router / direct API style)
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.speculative.draft.mparams.path == draft_path.string());
        SANDWICH_TEST_CHECK(!params.native_mtp);
        SANDWICH_TEST_CHECK(std::fabs(params.speculative.draft.p_min - 0.75f) < 1e-6f);
    }

    // 1b. Explicit --draft-p-min (p_min_user_set) survives --sandwich-auto drafter assignment
    {
        common_params params;
        params.sandwich_auto = true;
        params.model.path = target_moe_path.string();
        params.n_ctx = 4096;
        params.speculative.types.clear();
        params.speculative.draft.p_min = 0.30f;
        params.speculative.draft.p_min_user_set = true;
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.speculative.draft.mparams.path == draft_path.string());
        SANDWICH_TEST_CHECK(std::fabs(params.speculative.draft.p_min - 0.30f) < 1e-6f);
    }

    // 2. Explicit --native-mtp bypasses find_compatible_drafter and survives auto-dispatch
    {
        common_params params;
        params.sandwich_auto = true;
        params.model.path = target_moe_path.string();
        params.n_ctx = 4096;
        params.native_mtp = true;
        params.load_mtp = true;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.speculative.draft.mparams.path.empty());
        SANDWICH_TEST_CHECK(params.native_mtp && params.load_mtp);
        SANDWICH_TEST_CHECK(std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                      COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end());
    }

    // 3. Explicit --spec-type draft-mtp (without --native-mtp) ALSO bypasses find_compatible_drafter
    for (const auto & init_types : std::vector<std::vector<common_speculative_type>>{
            { COMMON_SPECULATIVE_TYPE_DRAFT_MTP },
            { COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP } }) {
        common_params params;
        params.sandwich_auto = true;
        params.model.path = target_moe_path.string();
        params.n_ctx = 4096;
        params.native_mtp = false;
        params.load_mtp = false;
        params.speculative.types = init_types;
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.speculative.draft.mparams.path.empty());
        SANDWICH_TEST_CHECK(params.native_mtp && params.load_mtp);
        SANDWICH_TEST_CHECK(std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                      COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end());
    }

    // 4. Dense target: unset discovers draft_path, explicit req.native_mtp bypasses discovery AND ngram-simple
    {
        sandwich::dispatch::DispatchRequest req_unset;
        req_unset.model.path = target_dense_path.string();
        req_unset.n_ctx = 4096;
        req_unset.override_total_vram_mb = 7767;
        req_unset.override_free_vram_mb  = 7674;
        req_unset.override_avail_ram_mb  = 16436;
        const auto pl_unset = sandwich::dispatch::plan_auto_dispatch(req_unset);
        SANDWICH_TEST_CHECK(pl_unset.drafter_path == draft_path.string());
        SANDWICH_TEST_CHECK(pl_unset.spec_type == "draft");

        auto req_nospec = req_unset;
        req_nospec.explicit_non_model_spec = true;
        const auto pl_nospec = sandwich::dispatch::plan_auto_dispatch(req_nospec);

        auto req_mtp = req_unset;
        req_mtp.native_mtp = true;
        const auto pl_mtp = sandwich::dispatch::plan_auto_dispatch(req_mtp);
        SANDWICH_TEST_CHECK(pl_mtp.drafter_path.empty());
        SANDWICH_TEST_CHECK(pl_mtp.spec_type == "draft-mtp");
        SANDWICH_TEST_CHECK(pl_mtp.projected_driver_vram_mb ==
                            pl_nospec.projected_driver_vram_mb + sandwich::dispatch::NATIVE_MTP_RESERVED_VRAM_MB);
    }

    // 5. MoE Tier-1 target: native_mtp analytically reserves NATIVE_MTP_RESERVED_VRAM_MB from Tier-1 slab
    {
        sandwich::dispatch::DispatchRequest req_moe_nospec;
        req_moe_nospec.model.path = target_moe_path.string();
        req_moe_nospec.n_ctx = 4096;
        req_moe_nospec.moe_3tier = true;
        req_moe_nospec.explicit_non_model_spec = true;
        req_moe_nospec.override_total_vram_mb = 7767;
        req_moe_nospec.override_free_vram_mb  = 7000; // keep raw slab inside (1024, 5600) unclamped range
        req_moe_nospec.override_avail_ram_mb  = 16436;
        const auto pl_nospec = sandwich::dispatch::plan_auto_dispatch(req_moe_nospec);

        auto req_moe_mtp = req_moe_nospec;
        req_moe_mtp.explicit_non_model_spec = false;
        req_moe_mtp.native_mtp = true;
        const auto pl_mtp = sandwich::dispatch::plan_auto_dispatch(req_moe_mtp);

        const int64_t slab_nospec_mb = static_cast<int64_t>(pl_nospec.moe_cache_size / (1024ULL * 1024ULL));
        const int64_t slab_mtp_mb    = static_cast<int64_t>(pl_mtp.moe_cache_size / (1024ULL * 1024ULL));
        SANDWICH_TEST_CHECK(slab_nospec_mb > slab_mtp_mb);
        SANDWICH_TEST_CHECK(slab_nospec_mb - slab_mtp_mb == sandwich::dispatch::NATIVE_MTP_RESERVED_VRAM_MB);
        SANDWICH_TEST_CHECK(pl_mtp.projected_driver_vram_mb <= pl_mtp.safe_vram_cap_mb);
        SANDWICH_TEST_CHECK(pl_mtp.spec_type == "draft-mtp");

        // 6. MoE Tier-1 target: explicit DFlash2 drafter analytically reserves DFLASH2_RESERVED_VRAM_MB from Tier-1 slab
        auto req_moe_dflash = req_moe_nospec;
        req_moe_dflash.explicit_non_model_spec = false;
        req_moe_dflash.explicit_drafter_path = (tmp_dir / "Target-DFlash2-Q4_K_M.gguf").string();
        req_moe_dflash.drafter_gpu_layers = 0;
        const auto pl_dflash = sandwich::dispatch::plan_auto_dispatch(req_moe_dflash);
        const int64_t slab_dflash_mb = static_cast<int64_t>(pl_dflash.moe_cache_size / (1024ULL * 1024ULL));
        SANDWICH_TEST_CHECK(slab_nospec_mb > slab_dflash_mb);
        SANDWICH_TEST_CHECK(slab_nospec_mb - slab_dflash_mb == sandwich::dispatch::DFLASH2_RESERVED_VRAM_MB);
        SANDWICH_TEST_CHECK(pl_dflash.projected_driver_vram_mb <= pl_dflash.safe_vram_cap_mb);
    }

    // 7. Dense target with -ngld 0 reserves only compute scratch (not full drafter weights)
    {
        sandwich::dispatch::DispatchRequest req_dense;
        req_dense.model.path = target_dense_path.string();
        req_dense.n_ctx = 4096;
        req_dense.explicit_drafter_path = draft_path.string();
        req_dense.override_total_vram_mb = 7767;
        req_dense.override_free_vram_mb  = 7700;
        req_dense.override_avail_ram_mb  = 16436;

        auto req_gpu = req_dense;
        req_gpu.drafter_gpu_layers = 99;
        const auto pl_gpu = sandwich::dispatch::plan_auto_dispatch(req_gpu);

        auto req_cpu = req_dense;
        req_cpu.drafter_gpu_layers = 0;
        const auto pl_cpu = sandwich::dispatch::plan_auto_dispatch(req_cpu);

        SANDWICH_TEST_CHECK(pl_cpu.projected_driver_vram_mb <= pl_cpu.safe_vram_cap_mb);
        SANDWICH_TEST_CHECK(pl_cpu.gpu_layers >= pl_gpu.gpu_layers);
    }

    printf("  [PASS] explicit --native-mtp / --spec-type draft-mtp bypass drafter discovery while unset still discovers\n");
    fs::remove_all(tmp_dir, ec);
}

static void test_explicit_diagnostic_knobs_and_override_warnings() {
    printf("[test_explicit_diagnostic_knobs_and_override_warnings] Starting...\n");
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / ("sandwich_diag_knobs_" + std::to_string((int) getpid()));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path dense_path = tmp_dir / "Dense-7B-Q4_K_M.gguf";
    {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen3");
        gguf_set_val_u32(g, "qwen3.block_count", 32);
        gguf_set_val_u32(g, "qwen3.attention.head_count", 32);
        gguf_set_val_u32(g, "qwen3.attention.head_count_kv", 8);
        gguf_set_val_u32(g, "qwen3.attention.key_length", 128);
        gguf_set_val_u32(g, "qwen3.attention.value_length", 128);
        gguf_set_val_u32(g, "qwen3.embedding_length", 4096);
        gguf_set_val_u32(g, "qwen3.feed_forward_length", 11008);
        gguf_set_val_u32(g, "qwen3.context_length", 32768);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        const char * toks[4] = { "<unk>", "<s>", "a", "b" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 4);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, dense_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(dense_path, 4096ULL * 1024ULL * 1024ULL);
    }

    const fs::path moe_path = tmp_dir / "MoE-30B-Q4_K_M.gguf";
    {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen3moe");
        gguf_set_val_u32(g, "qwen3moe.block_count", 32);
        gguf_set_val_u32(g, "qwen3moe.attention.head_count", 32);
        gguf_set_val_u32(g, "qwen3moe.attention.head_count_kv", 4);
        gguf_set_val_u32(g, "qwen3moe.attention.key_length", 128);
        gguf_set_val_u32(g, "qwen3moe.attention.value_length", 128);
        gguf_set_val_u32(g, "qwen3moe.embedding_length", 2048);
        gguf_set_val_u32(g, "qwen3moe.expert_count", 256);
        gguf_set_val_u32(g, "qwen3moe.expert_used_count", 8);
        gguf_set_val_u32(g, "qwen3moe.expert_feed_forward_length", 768);
        gguf_set_val_u32(g, "qwen3moe.context_length", 32768);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        const char * toks[4] = { "<unk>", "<s>", "a", "b" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 4);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, moe_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(moe_path, 16000ULL * 1024ULL * 1024ULL);
    }

    const fs::path draft_path = tmp_dir / "Dense-7B-DFlash2-BF16.gguf";
    {
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "dflash");
        gguf_set_val_u32(g, "dflash.block_count", 4);
        gguf_set_val_u32(g, "dflash.attention.head_count", 8);
        gguf_set_val_u32(g, "dflash.attention.head_count_kv", 2);
        gguf_set_val_u32(g, "dflash.embedding_length", 1024);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        const char * toks[4] = { "<unk>", "<s>", "a", "b" };
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", toks, 4);
        SANDWICH_TEST_CHECK(gguf_write_to_file(g, draft_path.c_str(), true));
        gguf_free(g);
        fs::resize_file(draft_path, 400ULL * 1024ULL * 1024ULL);
    }

    // 1. -nofanq is explicit-wins under --sandwich-auto; unset still enables -fanq on GPU
    {
        sandwich::dispatch::DispatchRequest req_unset;
        req_unset.model.path = dense_path.string();
        req_unset.n_ctx = 4096;
        req_unset.override_total_vram_mb = 7767;
        req_unset.override_free_vram_mb  = 7674;
        req_unset.override_avail_ram_mb  = 16436;
        const auto pl_unset = sandwich::dispatch::plan_auto_dispatch(req_unset);
        SANDWICH_TEST_CHECK(pl_unset.flash_attn_native_quants == true);

        auto req_nofanq = req_unset;
        req_nofanq.flash_attn_native_quants = false;
        req_nofanq.flash_attn_native_quants_user_set = true;
        const auto pl_nofanq = sandwich::dispatch::plan_auto_dispatch(req_nofanq);
        SANDWICH_TEST_CHECK(pl_nofanq.flash_attn_native_quants == false);

        common_params params;
        std::string mpath = dense_path.string();
        char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-nofanq", a4[] = "-c", a5[] = "4096";
        char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, a4, a5 };
        SANDWICH_TEST_CHECK(common_params_parse(7, argv, params, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.flash_attn_native_quants_user_set);
        SANDWICH_TEST_CHECK(!params.flash_attn_native_quants);
    }

    // 2. Coupling 3a: user -ctk f16 -ctv f16 scales KV budget ~4x vs turbo4 and stays inside ceiling
    {
        sandwich::dispatch::DispatchRequest req_t4;
        req_t4.model.path = moe_path.string();
        req_t4.n_ctx = 16384;
        req_t4.moe_3tier = true;
        req_t4.explicit_non_model_spec = true;
        req_t4.override_total_vram_mb = 7767;
        req_t4.override_free_vram_mb  = 7674;
        req_t4.override_avail_ram_mb  = 16436;
        const auto pl_t4 = sandwich::dispatch::plan_auto_dispatch(req_t4);
        SANDWICH_TEST_CHECK(pl_t4.kv_type_k == "turbo4" && pl_t4.kv_type_v == "turbo4");

        auto req_f16 = req_t4;
        req_f16.kv_type_k_user_set = true;
        req_f16.kv_type_v_user_set = true;
        req_f16.user_kv_type_k = "f16";
        req_f16.user_kv_type_v = "f16";
        const auto pl_f16 = sandwich::dispatch::plan_auto_dispatch(req_f16);
        SANDWICH_TEST_CHECK(pl_f16.kv_type_k == "f16" && pl_f16.kv_type_v == "f16");
        SANDWICH_TEST_CHECK(pl_f16.projected_device_kv_vram_mb >= 3 * pl_t4.projected_device_kv_vram_mb);
        SANDWICH_TEST_CHECK(pl_f16.projected_driver_vram_mb <= pl_f16.safe_vram_cap_mb);
        SANDWICH_TEST_CHECK(!pl_f16.turboquant_varn);

        common_params params;
        std::string mpath = moe_path.string();
        char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-ctk", a4[] = "f16", a5[] = "-ctv", a6[] = "f16";
        char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, a4, a5, a6 };
        SANDWICH_TEST_CHECK(common_params_parse(8, argv, params, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.cache_type_k == GGML_TYPE_F16);
        SANDWICH_TEST_CHECK(params.cache_type_v == GGML_TYPE_F16);
    }

    // 3. Coupling 3b: -fa off forces non-turbo f16 KV + f16-sized budget + drafter f16, never turbo KV with FA off
    {
        sandwich::dispatch::DispatchRequest req_fa_off;
        req_fa_off.model.path = moe_path.string();
        req_fa_off.n_ctx = 16384;
        req_fa_off.moe_3tier = true;
        req_fa_off.explicit_non_model_spec = true;
        req_fa_off.flash_attn_user_set = true;
        req_fa_off.user_flash_attn = false;
        req_fa_off.override_total_vram_mb = 7767;
        req_fa_off.override_free_vram_mb  = 7674;
        req_fa_off.override_avail_ram_mb  = 16436;
        const auto pl_fa_off = sandwich::dispatch::plan_auto_dispatch(req_fa_off);
        SANDWICH_TEST_CHECK(!pl_fa_off.flash_attn);
        SANDWICH_TEST_CHECK(pl_fa_off.kv_type_k == "f16" && pl_fa_off.kv_type_v == "f16");
        SANDWICH_TEST_CHECK(!pl_fa_off.turboquant_varn && !pl_fa_off.turbo_mma);
        SANDWICH_TEST_CHECK(pl_fa_off.projected_driver_vram_mb <= pl_fa_off.safe_vram_cap_mb);

        // Even if caller also asks for turbo4 or --asym-kv-squeeze, -fa off must never emit turbo KV
        auto req_combo = req_fa_off;
        req_combo.kv_type_k_user_set = true;
        req_combo.kv_type_v_user_set = true;
        req_combo.user_kv_type_k = "turbo4";
        req_combo.user_kv_type_v = "turbo4";
        req_combo.asym_kv_squeeze = true;
        const auto pl_combo = sandwich::dispatch::plan_auto_dispatch(req_combo);
        SANDWICH_TEST_CHECK(!pl_combo.flash_attn);
        SANDWICH_TEST_CHECK(pl_combo.kv_type_k == "f16" && pl_combo.kv_type_v == "f16");

        // Compare KV budget parity with explicit f16 request
        auto req_f16 = req_fa_off;
        req_f16.flash_attn_user_set = true;
        req_f16.user_flash_attn = true;
        req_f16.kv_type_k_user_set = true;
        req_f16.kv_type_v_user_set = true;
        req_f16.user_kv_type_k = "f16";
        req_f16.user_kv_type_v = "f16";
        const auto pl_f16 = sandwich::dispatch::plan_auto_dispatch(req_f16);
        SANDWICH_TEST_CHECK(pl_fa_off.projected_device_kv_vram_mb == pl_f16.projected_device_kv_vram_mb);

        common_params params;
        std::string mpath = dense_path.string();
        char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-fa", a4[] = "off";
        char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, a4 };
        SANDWICH_TEST_CHECK(common_params_parse(6, argv, params, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED);
        SANDWICH_TEST_CHECK(params.cache_type_k == GGML_TYPE_F16 && params.cache_type_v == GGML_TYPE_F16);
        SANDWICH_TEST_CHECK(params.speculative.draft.cache_type_k == GGML_TYPE_F16);
        SANDWICH_TEST_CHECK(params.speculative.draft.cache_type_v == GGML_TYPE_F16);
    }

    // 4. -t is explicit-wins (2 threads and 12 threads both survive)
    {
        for (const int req_t : { 2, 12 }) {
            common_params params;
            std::string mpath = dense_path.string();
            std::string tstr = std::to_string(req_t);
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-t";
            char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, const_cast<char *>(tstr.c_str()) };
            SANDWICH_TEST_CHECK(common_params_parse(6, argv, params, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(params);
            SANDWICH_TEST_CHECK(params.cpuparams.n_threads == req_t);
            SANDWICH_TEST_CHECK(params.cpuparams_batch.n_threads == req_t);
            if (req_t == 12) {
                // Must not clamp 12 threads into a 6-core cpumask
                std::vector<int> pcores;
                sandwich::dispatch::detect_pcore_ids(pcores);
                if (!pcores.empty() && pcores.size() < 12) {
                    SANDWICH_TEST_CHECK(!params.cpuparams.mask_valid);
                }
            }
        }
    }

    // 5. --override-tensor preserves user rule first alongside MoE ffn_exps=CPU rule
    {
        common_params params;
        std::string mpath = moe_path.string();
        char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-ot", a4[] = "blk\\.0\\.attn_q.*=CPU";
        char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, a4 };
        SANDWICH_TEST_CHECK(common_params_parse(6, argv, params, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params);
        SANDWICH_TEST_CHECK(!params.tensor_buft_overrides.empty());
        SANDWICH_TEST_CHECK(params.tensor_buft_overrides[0].pattern != nullptr);
        SANDWICH_TEST_CHECK(std::string(params.tensor_buft_overrides[0].pattern) == "blk\\.0\\.attn_q.*");
        bool saw_exps_override = false;
        for (const auto & ov : params.tensor_buft_overrides) {
            if (ov.pattern != nullptr && std::string(ov.pattern) == LLM_FFN_EXPS_REGEX) {
                saw_exps_override = true;
                break;
            }
        }
        SANDWICH_TEST_CHECK(saw_exps_override);
    }

    // 6. Loud override warnings: explicit overwritten flags warn; clean unset invocation is silent
    {
        const fs::path log_path = tmp_dir / "override_warn.log";
        common_log_set_file(common_log_main(), log_path.c_str());

        common_params params_warn;
        std::string mpath = moe_path.string();
        char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m",
             a3[] = "-ngl", a4[] = "12",
             a5[] = "--no-moe-3tier";
        char * argv_w[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, a4, a5 };
        SANDWICH_TEST_CHECK(common_params_parse(7, argv_w, params_warn, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params_warn);

        common_params params_slots;
        char s0[] = "test", s1[] = "--sandwich-auto", s2[] = "-m",
             s3[] = "--moe-cache-slots", s4[] = "4";
        char * argv_s[] = { s0, s1, s2, const_cast<char *>(mpath.c_str()), s3, s4 };
        SANDWICH_TEST_CHECK(common_params_parse(6, argv_s, params_slots, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params_slots);
        common_log_flush(common_log_main());
        common_log_set_file(common_log_main(), nullptr);

        std::ifstream ifs(log_path);
        std::string log_text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        SANDWICH_TEST_CHECK(log_text.find("auto overrode -ngl (user 12 -> auto 99)") != std::string::npos);
        SANDWICH_TEST_CHECK(log_text.find("auto overrode --moe-3tier (user disabled -> auto enabled)") != std::string::npos);
        SANDWICH_TEST_CHECK(log_text.find("auto overrode --moe-cache-slots (user 4 -> auto 0)") != std::string::npos);

        const fs::path clean_log_path = tmp_dir / "clean_auto.log";
        common_log_set_file(common_log_main(), clean_log_path.c_str());
        common_params params_clean;
        char c0[] = "test", c1[] = "--sandwich-auto", c2[] = "-m";
        char * argv_c[] = { c0, c1, c2, const_cast<char *>(mpath.c_str()) };
        SANDWICH_TEST_CHECK(common_params_parse(4, argv_c, params_clean, LLAMA_EXAMPLE_CLI));
        sandwich_auto_dispatch(params_clean);
        common_log_flush(common_log_main());
        common_log_set_file(common_log_main(), nullptr);

        std::ifstream cfs(clean_log_path);
        std::string clean_text((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
        SANDWICH_TEST_CHECK(clean_text.find("auto overrode ") == std::string::npos);
    }

    // 7. A/B diagnostic toggles & CPU controls are explicit-wins (one fixture each)
    {
        std::string mpath = moe_path.string();

        // 7a. Baseline unset enables all 5 MoE/KV toggles automatically
        sandwich::dispatch::DispatchRequest req_def;
        req_def.model.path = mpath;
        req_def.n_ctx = 32768;
        req_def.moe_3tier = true;
        req_def.explicit_non_model_spec = true;
        req_def.override_total_vram_mb = 7767;
        req_def.override_free_vram_mb  = 7674;
        req_def.override_avail_ram_mb  = 18000;
        const auto pl_def = sandwich::dispatch::plan_auto_dispatch(req_def);
        SANDWICH_TEST_CHECK(pl_def.moe_2q);
        SANDWICH_TEST_CHECK(pl_def.turboquant_varn);
        SANDWICH_TEST_CHECK(pl_def.sched_async_cpu);
        SANDWICH_TEST_CHECK(pl_def.asym_prefetch);
        SANDWICH_TEST_CHECK(pl_def.kva_prefill);

        // 7b. --no-moe-2q survives --sandwich-auto
        {
            auto r = req_def; r.moe_2q = false; r.moe_2q_user_set = true;
            SANDWICH_TEST_CHECK(!sandwich::dispatch::plan_auto_dispatch(r).moe_2q);

            common_params p;
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "--no-moe-2q";
            char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3 };
            SANDWICH_TEST_CHECK(common_params_parse(5, argv, p, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p);
            SANDWICH_TEST_CHECK(!p.moe_2q);
        }

        // 7c. --no-turbo-varn survives --sandwich-auto
        {
            auto r = req_def; r.turboquant_varn = false; r.turboquant_varn_user_set = true;
            SANDWICH_TEST_CHECK(!sandwich::dispatch::plan_auto_dispatch(r).turboquant_varn);

            common_params p;
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "--no-turbo-varn";
            char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3 };
            SANDWICH_TEST_CHECK(common_params_parse(5, argv, p, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p);
            SANDWICH_TEST_CHECK(!p.turboquant_varn);
        }

        // 7d. --no-sched-async-cpu survives --sandwich-auto
        {
            auto r = req_def; r.sched_async_cpu = false; r.sched_async_cpu_user_set = true;
            SANDWICH_TEST_CHECK(!sandwich::dispatch::plan_auto_dispatch(r).sched_async_cpu);

            common_params p;
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "--no-sched-async-cpu";
            char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3 };
            SANDWICH_TEST_CHECK(common_params_parse(5, argv, p, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p);
            SANDWICH_TEST_CHECK(!p.sched_async_cpu);
        }

        // 7e. --no-asym-prefetch survives --sandwich-auto
        {
            auto r = req_def; r.asym_prefetch = false; r.asym_prefetch_user_set = true;
            SANDWICH_TEST_CHECK(!sandwich::dispatch::plan_auto_dispatch(r).asym_prefetch);

            common_params p;
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "--no-asym-prefetch";
            char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3 };
            SANDWICH_TEST_CHECK(common_params_parse(5, argv, p, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p);
            SANDWICH_TEST_CHECK(!p.asym_prefetch);
        }

        // 7f. --no-kva-prefill survives --sandwich-auto (even at -c 32768)
        {
            auto r = req_def; r.kva_prefill = false; r.kva_prefill_user_set = true;
            SANDWICH_TEST_CHECK(!sandwich::dispatch::plan_auto_dispatch(r).kva_prefill);

            common_params p;
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-c", a4[] = "32768", a5[] = "--no-kva-prefill";
            char * argv[] = { a0, a1, a2, const_cast<char *>(mpath.c_str()), a3, a4, a5 };
            SANDWICH_TEST_CHECK(common_params_parse(7, argv, p, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p);
            SANDWICH_TEST_CHECK(!p.kva_prefill);
        }

        // 7g. -tb 4 and -tb 12 survive --sandwich-auto without overriding batch thread count
        for (const int req_tb : { 4, 12 }) {
            common_params p;
            std::string dpath = dense_path.string();
            std::string tbstr = std::to_string(req_tb);
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-tb";
            char * argv[] = { a0, a1, a2, const_cast<char *>(dpath.c_str()), a3, const_cast<char *>(tbstr.c_str()) };
            SANDWICH_TEST_CHECK(common_params_parse(6, argv, p, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p);
            SANDWICH_TEST_CHECK(p.cpuparams_batch.n_threads == req_tb);
            if (req_tb == 12) {
                std::vector<int> pcores;
                sandwich::dispatch::detect_pcore_ids(pcores);
                if (!pcores.empty() && pcores.size() < 12) {
                    SANDWICH_TEST_CHECK(!p.cpuparams_batch.mask_valid);
                }
            }
        }

        // 7h. -C 0x5, -Cr 1-3, and --cpu-strict 0 survive --sandwich-auto
        {
            common_params p_mask;
            std::string dpath = dense_path.string();
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-C", a4[] = "0x5";
            char * argv[] = { a0, a1, a2, const_cast<char *>(dpath.c_str()), a3, a4 };
            SANDWICH_TEST_CHECK(common_params_parse(6, argv, p_mask, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p_mask);
            SANDWICH_TEST_CHECK(p_mask.cpuparams.mask_valid);
            SANDWICH_TEST_CHECK(p_mask.cpuparams.cpumask[0] && !p_mask.cpuparams.cpumask[1] && p_mask.cpuparams.cpumask[2] && !p_mask.cpuparams.cpumask[4]);
            SANDWICH_TEST_CHECK(!p_mask.cpuparams.strict_cpu);
        }
        {
            common_params p_range;
            std::string dpath = dense_path.string();
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "-Cr", a4[] = "1-3";
            char * argv[] = { a0, a1, a2, const_cast<char *>(dpath.c_str()), a3, a4 };
            SANDWICH_TEST_CHECK(common_params_parse(6, argv, p_range, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p_range);
            SANDWICH_TEST_CHECK(p_range.cpuparams.mask_valid);
            SANDWICH_TEST_CHECK(!p_range.cpuparams.cpumask[0] && p_range.cpuparams.cpumask[1] && p_range.cpuparams.cpumask[2] && p_range.cpuparams.cpumask[3] && !p_range.cpuparams.cpumask[4]);
        }
        {
            common_params p_strict;
            std::string dpath = dense_path.string();
            char a0[] = "test", a1[] = "--sandwich-auto", a2[] = "-m", a3[] = "--cpu-strict", a4[] = "0";
            char * argv[] = { a0, a1, a2, const_cast<char *>(dpath.c_str()), a3, a4 };
            SANDWICH_TEST_CHECK(common_params_parse(6, argv, p_strict, LLAMA_EXAMPLE_CLI));
            sandwich_auto_dispatch(p_strict);
            SANDWICH_TEST_CHECK(!p_strict.cpuparams.strict_cpu);
            SANDWICH_TEST_CHECK(!p_strict.cpuparams_batch.strict_cpu);
        }
    }

    printf("  [PASS] explicit diagnostic knobs (-nofanq, -ctk/-ctv, -fa off, -t/-tb, -C/-Cr/--cpu-strict, -ot, A/B --no-* toggles) + budget couplings + override warnings\n");
    fs::remove_all(tmp_dir, ec);
}

int main() {
    printf("=== Running sandwich.cpp Dispatch Subsystem Unit Tests ===\n");
    test_ram_estimator();
    test_memory_watermarker();
    test_prefetch_scheduler();
    test_ram_cache_layer();
    test_h2o_cache_compressor();
    test_paged_block_allocator();
    test_flash_decoding_scheduler();
    test_gpudirect_storage();
    test_strata_backend();
    test_multi_shard_size_aggregation();
    test_dense_auto_dispatch_regressions();
    test_dynamic_vram_ceiling_occupied();
    test_moe_full_fit_disables_tiering();
    test_all_vram_paths_agree();
    test_low_host_memory_budget();
    test_drafter_vocab_mismatch_rejected();
    test_auto_dispatch_sets_mask_valid();
    test_pin_cores_uses_physical_pcores();
    test_router_numeric_flag_validation();
    test_model_capability_descriptor_and_kv_parity();
    test_lazy_vmm_compute_and_driver_ceiling_budget();
    test_autotune_array_heads_across_five_archs();
    test_host_roofline_profile_json_roundtrip_and_invalidation();
    test_runtime_memory_cache_roundtrip_miss_and_ngl_divergence();
    test_runtime_memory_cache_contended_rejection();
    test_roofline_predictor_pure_and_monotone();
    test_real_fleet_kv_parity_15_models();
    test_qwen4exp_auto_kv_guard_narrow_scope();
    test_synthetic_architecture_structural_coverage();
    test_kv_budget_matches_final_types();
    test_lazy_table_role_and_gpu_projection_invariance();
    test_analytic_compute_ubatch_selection();
    test_analytic_ubatch_margin_regression();
    test_moe_warm_ram_mb_user_set_pin();
    test_external_engram_path_two_consumers();
    test_explicit_mtp_bypasses_drafter_discovery();
    test_explicit_diagnostic_knobs_and_override_warnings();
    printf("=== All Sandwich Dispatch Tests Passed Successfully! ===\n");
    return 0;
}
