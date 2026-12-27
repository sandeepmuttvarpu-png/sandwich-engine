#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "../src/llama-moe-cache.h"
#include "../src/llama-moe-cache-share.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static bool check(const char * name, const std::vector<float> & cumulative,
        const std::vector<bool> & eligible, const std::vector<double> & expected) {
    const auto actual = llama_moe_cache_detail::device_shares(cumulative, eligible);
    if (actual.size() != expected.size()) {
        std::fprintf(stderr, "%s: share count mismatch\n", name);
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::abs(actual[i] - expected[i]) > 1e-9) {
            std::fprintf(stderr, "%s: share %zu was %.12f, expected %.12f\n",
                    name, i, actual[i], expected[i]);
            return false;
        }
    }
    return true;
}

static bool test_tier3_partition_and_assert_contracts() {
    // 1b. Dynamic ceiling: min(configured, MemAvailable - reserve)
    {
        constexpr size_t GiB = 1024ULL * 1024ULL * 1024ULL;
        constexpr size_t reserve = llama_moe_cache_detail::WARM_POOL_HOST_RESERVE_BYTES; // 2 GiB
        if (llama_moe_cache_detail::warm_pool_effective_cap_bytes(12 * GiB, 20 * GiB) != 12 * GiB) {
            std::fprintf(stderr, "warm_pool_effective_cap_bytes: expected configured when plenty available\n");
            return false;
        }
        if (llama_moe_cache_detail::warm_pool_effective_cap_bytes(14 * GiB, 10 * GiB) != 10 * GiB - reserve) {
            std::fprintf(stderr, "warm_pool_effective_cap_bytes: failed MemAvailable - reserve clamp\n");
            return false;
        }
        if (llama_moe_cache_detail::warm_pool_effective_cap_bytes(12 * GiB, 0) != 12 * GiB) {
            std::fprintf(stderr, "warm_pool_effective_cap_bytes: failed zero MemAvailable passthrough\n");
            return false;
        }
    }

    // 1b + 1d. Single-group uniform MoE partition identity
    {
        const size_t cap = 512ULL * 1024ULL * 1024ULL;
        const size_t exp_bytes = 1868800ULL;
        const size_t exp_stride = (exp_bytes + 4095ULL) & ~4095ULL; // 1871872 B
        const std::vector<llama_moe_cache_detail::warm_group_spec> specs = {
            { exp_bytes, 4ULL * 1024ULL * 1024ULL * 1024ULL }
        };
        const auto plans = llama_moe_cache_detail::partition_warm_pool_groups(specs, cap);
        if (plans.size() != 1 || plans[0].slot_stride != exp_stride || plans[0].base_offset != 0 ||
            plans[0].n_slots != (int32_t)(cap / exp_stride) || plans[0].pool_bytes > cap) {
            std::fprintf(stderr, "partition_warm_pool_groups uniform mismatch\n");
            return false;
        }
    }

    // 1a + 1b. Flash Next exact 10-group mixed-quant partition verification
    {
        // Exact per-group expert_bytes and layer counts of Qwen3.8-Flash-Next (512 experts/layer)
        struct GroupInfo { size_t exp_bytes; size_t n_layers; };
        const GroupInfo fn_groups[10] = {
            { 1868800ULL, 4 }, // layers [0, 2, 4, 39] (old groups[0]!)
            { 1305600ULL, 8 },
            { 1408000ULL, 6 },
            { 1510400ULL, 6 },
            { 1868800ULL, 7 },
            { 2329600ULL, 6 }, // max upper mixed-quant group (stride 2,330,624)
            { 1971200ULL, 4 },
            { 1766400ULL, 1 },
            { 2176000ULL, 3 },
            { 1715200ULL, 3 },
        };
        std::vector<llama_moe_cache_detail::warm_group_spec> specs;
        for (const auto & gi : fn_groups) {
            specs.push_back({ gi.exp_bytes, gi.n_layers * 512ULL * gi.exp_bytes });
        }
        const size_t cap_12g = 12ULL * 1024ULL * 1024ULL * 1024ULL;
        const auto plans = llama_moe_cache_detail::partition_warm_pool_groups(specs, cap_12g);
        if (plans.size() != 10) {
            std::fprintf(stderr, "partition_warm_pool_groups mixed count mismatch\n");
            return false;
        }
        size_t total_committed = 0;
        size_t prev_end = 0;
        for (size_t i = 0; i < plans.size(); ++i) {
            if (plans[i].n_slots <= 0) {
                std::fprintf(stderr, "mixed group %zu received 0 slots under 12 GiB cap\n", i);
                return false;
            }
            if (plans[i].slot_stride < specs[i].expert_bytes || (plans[i].slot_stride % 4096) != 0) {
                std::fprintf(stderr, "mixed group %zu bad stride %zu < %zu\n", i, plans[i].slot_stride, specs[i].expert_bytes);
                return false;
            }
            if (plans[i].base_offset != prev_end || plans[i].pool_bytes != (size_t)plans[i].n_slots * plans[i].slot_stride) {
                std::fprintf(stderr, "mixed group %zu non-contiguous pool segment\n", i);
                return false;
            }
            prev_end = plans[i].base_offset + plans[i].pool_bytes;
            total_committed += plans[i].pool_bytes;
        }
        if (total_committed > cap_12g || prev_end != total_committed) {
            std::fprintf(stderr, "mixed group partition exceeded cap: %zu > %zu\n", total_committed, cap_12g);
            return false;
        }
        // Confirm heterogeneous strides are genuinely distinct (not blanket-max across all groups)
        if (plans[1].slot_stride == plans[5].slot_stride) {
            std::fprintf(stderr, "mixed group strides collapsed to blanket max\n");
            return false;
        }
    }

    // 1f. 100% existing-expert slot cap: excess budget remains unallocated (reclaimed for page cache)
    {
        constexpr size_t MiB = 1024ULL * 1024ULL;
        const size_t exp_bytes = 1769472ULL; // Qwen4 G00 Q4_K (exact 4 KiB multiple)
        const std::vector<llama_moe_cache_detail::warm_group_spec> cap_single = {
            { exp_bytes, 256ULL * exp_bytes, 256ULL }
        };
        const auto single_plans = llama_moe_cache_detail::partition_warm_pool_groups(cap_single, 512ULL * MiB);
        if (single_plans[0].n_slots != 256 || single_plans[0].pool_bytes != 256ULL * exp_bytes) {
            std::fprintf(stderr, "100%% expert cap failed on single group: slots=%d pool=%zu\n",
                    single_plans[0].n_slots, single_plans[0].pool_bytes);
            return false;
        }

        // Real Qwen4-35B-A3B 14-group inventory (11,980 MiB total experts vs 14,262.96 MiB cap):
        // must cap at 10,496 routed slots (41 * 256) and reclaim ~2,282.88 MiB as unallocated page cache.
        struct Q4G { size_t n_layers; size_t exp_b; };
        const Q4G q4[14] = {
            {1, 1769472}, {1, 843776}, {4, 991232}, {1, 1007616}, {2, 1056768},
            {1, 942080},  {1, 1204224}, {2, 1253376}, {17, 1351680}, {1, 1236992},
            {2, 1073152}, {5, 1122304}, {2, 1007616}, {1, 729088},
        };
        std::vector<llama_moe_cache_detail::warm_group_spec> q4_specs;
        size_t total_expert_bytes = 0;
        size_t total_experts = 0;
        for (const auto & g : q4) {
            const size_t hb = g.n_layers * 256ULL * g.exp_b;
            q4_specs.push_back({ g.exp_b, hb, g.n_layers * 256ULL });
            total_expert_bytes += hb;
            total_experts += g.n_layers * 256ULL;
        }
        const size_t eff_cap = (size_t) (14262.96 * 1024.0 * 1024.0);
        const auto q4_plans = llama_moe_cache_detail::partition_warm_pool_groups(q4_specs, eff_cap);
        size_t sum_pool = 0;
        size_t sum_slots = 0;
        for (size_t i = 0; i < 14; ++i) {
            if ((size_t) q4_plans[i].n_slots != q4_specs[i].max_slots) {
                std::fprintf(stderr, "Qwen4 group %zu expected exact cap %zu slots, got %d\n",
                        i, q4_specs[i].max_slots, q4_plans[i].n_slots);
                return false;
            }
            sum_pool += q4_plans[i].pool_bytes;
            sum_slots += (size_t) q4_plans[i].n_slots;
        }
        if (sum_slots != total_experts || sum_pool != total_expert_bytes || eff_cap - sum_pool < 2280ULL * MiB) {
            std::fprintf(stderr, "Qwen4 reclaim mismatch: pool=%zu experts=%zu\n", sum_pool, total_expert_bytes);
            return false;
        }
    }

    // 1g. Clamped lazy-table reserve policy & resident-only NO-GO (0 / 10 / 20.27 / 40 GiB / infeasible resident)
    {
        constexpr uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
        constexpr uint64_t MiB = 1024ULL * 1024ULL;
        const uint64_t box_avail = 16436ULL * MiB; // ~16.05 GiB idle MemAvailable on 24 GB DDR5

        // 0 GiB lazy -> base 2 GiB reserve -> 14 GiB cap, no thrashing warning
        const auto b0 = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, 0);
        if (!b0.feasible || b0.thrashing_warning || b0.lazy_extra_reserve != 0 || b0.effective_cap != 14ULL * GiB) {
            std::fprintf(stderr, "warm_pool_compute_budget 0 GiB failed\n");
            return false;
        }
        // 10 GiB lazy on 16.05 GiB box -> 50% (5 GiB) clamps to 4 GiB, total_reserve=6 GiB -> 10,292 MiB pool (GO + WARN)
        const auto b10 = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, 10ULL * GiB);
        if (!b10.feasible || !b10.thrashing_warning || b10.lazy_extra_reserve != 4ULL * GiB ||
            b10.total_reserve != 6ULL * GiB || b10.effective_cap != box_avail - 6ULL * GiB) {
            std::fprintf(stderr, "warm_pool_compute_budget 10 GiB failed: feas=%d warn=%d cap=%zu\n",
                    (int) b10.feasible, (int) b10.thrashing_warning, b10.effective_cap);
            return false;
        }
        // 20.27 GiB (Q8_0 ngram) lazy on 16.05 GiB box -> extra clamps 4 GiB (matching planner HOST_RAM_MAX_LAZY_EXTRA_RESERVE_MB),
        // total 6 GiB -> 10,292 MiB (10.05 GiB) GO + WARN!
        const uint64_t q8_ngram = 21760487616ULL;
        const auto b20 = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, q8_ngram);
        if (!b20.feasible || !b20.thrashing_warning || b20.lazy_extra_reserve != 4ULL * GiB ||
            b20.total_reserve != 6ULL * GiB || b20.effective_cap != box_avail - 6ULL * GiB) {
            std::fprintf(stderr, "warm_pool_compute_budget 20.27 GiB failed: feas=%d warn=%d extra=%zu total=%zu cap=%zu\n",
                    (int) b20.feasible, (int) b20.thrashing_warning,
                    b20.lazy_extra_reserve, b20.total_reserve, b20.effective_cap);
            return false;
        }
        // 40 GiB lazy on 16.05 GiB box -> STILL GO (demand-paged mmap) with 10.05 GiB pool + WARN
        const auto b40_small = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, 40ULL * GiB);
        if (!b40_small.feasible || !b40_small.thrashing_warning || b40_small.effective_cap != box_avail - 6ULL * GiB) {
            std::fprintf(stderr, "warm_pool_compute_budget 40 GiB on 24GB box must return GO + WARN\n");
            return false;
        }
        // 40 GiB lazy on 64 GiB workstation (56 GiB avail) -> 40 GiB fits in 42 GiB page cache -> GO, NO warning
        const auto b40_big = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, 56ULL * GiB, 40ULL * GiB);
        if (!b40_big.feasible || b40_big.thrashing_warning || b40_big.lazy_extra_reserve != 4ULL * GiB ||
            b40_big.effective_cap != 14ULL * GiB) {
            std::fprintf(stderr, "warm_pool_compute_budget 40 GiB on 64GB box failed\n");
            return false;
        }
        // Floor clamp: 6 GiB lazy under 6.5 GiB avail -> reserve 5 GiB leaves 1.5 GiB -> floored to 2 GiB min viable pool + WARN
        const auto b_floor = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, 6656ULL * MiB, 6ULL * GiB);
        if (!b_floor.feasible || !b_floor.thrashing_warning || b_floor.effective_cap != 2ULL * GiB) {
            std::fprintf(stderr, "warm_pool_compute_budget min-viable floor failed: feas=%d cap=%zu\n",
                    (int) b_floor.feasible, b_floor.effective_cap);
            return false;
        }
        // Genuinely infeasible resident set: 13 GiB non-lazy weights/KV/recurrent + 2 GiB OS reserve + 2 GiB pool floor = 17 GiB > 16.05 GiB -> NO-GO!
        const auto b_res_nogo = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, 0, 13ULL * GiB);
        if (b_res_nogo.feasible || b_res_nogo.effective_cap != 0) {
            std::fprintf(stderr, "warm_pool_compute_budget infeasible resident set must return NO-GO\n");
            return false;
        }
#ifdef __linux__
        // SANDWICH_LAZY_RESERVE_MB overrides ONLY extra lazy reserve while fixed 2 GiB OS reserve stays intact.
        setenv("SANDWICH_LAZY_RESERVE_MB", "4096", 1);
        const auto b_ovr4 = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, q8_ngram);
        setenv("SANDWICH_LAZY_RESERVE_MB", "2048", 1);
        const auto b_ovr2 = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, q8_ngram);
        const auto b_nolazy = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, 0);
        setenv("SANDWICH_LAZY_RESERVE_MB", "12abc", 1);
        const auto b_bad = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, box_avail, q8_ngram);
        unsetenv("SANDWICH_LAZY_RESERVE_MB");
        if (!b_ovr4.feasible || b_ovr4.lazy_extra_reserve != 4ULL * GiB || b_ovr4.total_reserve != 6ULL * GiB ||
            b_ovr4.effective_cap != box_avail - 6ULL * GiB ||
            !b_ovr2.feasible || b_ovr2.lazy_extra_reserve != 2ULL * GiB || b_ovr2.total_reserve != 4ULL * GiB ||
            b_ovr2.effective_cap != box_avail - 4ULL * GiB ||
            b_nolazy.lazy_extra_reserve != 0 || b_nolazy.total_reserve != 2ULL * GiB ||
            b_bad.lazy_extra_reserve != 4ULL * GiB || b_bad.total_reserve != 6ULL * GiB) {
            std::fprintf(stderr, "SANDWICH_LAZY_RESERVE_MB override test failed\n");
            return false;
        }
        // Composition check: at MemAvailable=17613 MiB & SANDWICH_LAZY_RESERVE_MB=2048,
        // budget gives ~13517 MiB > 11980 MiB, so the 100%-expert slot cap binds at 11980 MiB (needed_bytes).
        setenv("SANDWICH_LAZY_RESERVE_MB", "2048", 1);
        const auto b_comp = llama_moe_cache_detail::warm_pool_compute_budget(14ULL * GiB, 17613ULL * MiB, q8_ngram);
        unsetenv("SANDWICH_LAZY_RESERVE_MB");
        const size_t expert_b = 11980ULL * MiB / (40ULL * 256ULL); // ~1.17 MiB/expert across 40x256=10240 experts
        std::vector<llama_moe_cache_detail::warm_group_spec> comp_specs = {
            { expert_b, expert_b * 10240ULL, 10240ULL }
        };
        const auto comp_plans = llama_moe_cache_detail::partition_warm_pool_groups(comp_specs, b_comp.effective_cap);
        const size_t needed_b = comp_plans[0].pool_bytes;
        const size_t target_cap = std::min<size_t>(b_comp.effective_cap, needed_b);
        if (b_comp.effective_cap != 13517ULL * MiB || comp_plans[0].n_slots != 10240 || target_cap >= b_comp.effective_cap) {
            std::fprintf(stderr, "SANDWICH_LAZY_RESERVE_MB=2048 slot-cap composition failed: cap=%zu slots=%d needed=%zu\n",
                    b_comp.effective_cap, comp_plans[0].n_slots, needed_b);
            return false;
        }
#endif
    }

#ifdef __linux__
    // 1c + 1e. Verify GGML_ASSERT(tensor_off + len <= group_slot_stride) survives Release/NDEBUG via fork()
    {
        std::fflush(nullptr);
        pid_t pid = fork();
        if (pid < 0) {
            std::fprintf(stderr, "fork failed for Release GGML_ASSERT check\n");
            return false;
        }
        if (pid == 0) {
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                dup2(devnull, STDERR_FILENO);
                dup2(devnull, STDOUT_FILENO);
                close(devnull);
            }
            // Exact Flash Next Layer 28 overflow signature: tensor_off=1,408,000, len=921,600 vs old groups[0] stride=1,871,872
            volatile size_t tensor_off = 1408000ULL;
            volatile size_t len = 921600ULL;
            volatile size_t group_slot_stride = 1871872ULL;
            GGML_ASSERT(tensor_off + len <= group_slot_stride);
            _exit(0); // Fail: assert was compiled out!
        }
        int status = 0;
        if (waitpid(pid, &status, 0) != pid) {
            std::fprintf(stderr, "waitpid failed\n");
            return false;
        }
        if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
            std::fprintf(stderr, "CRITICAL: GGML_ASSERT did NOT abort in this build (status=%d)\n", status);
            return false;
        }
#ifdef NDEBUG
        std::printf("  [PASS] Release (NDEBUG) GGML_ASSERT survival confirmed (SIGABRT caught)\n");
#else
        std::printf("  [PASS] Debug GGML_ASSERT survival confirmed (SIGABRT caught)\n");
#endif
    }
#endif

    return true;
}

static bool test_tier3_live_moe_cache_uniform_and_mixed() {
    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        std::printf("  [SKIP] live llama_moe_cache tests (no GPU backend present)\n");
        return true;
    }

    struct TempFileGuard {
        std::filesystem::path path;
        ~TempFileGuard() {
            std::error_code ec;
            if (!path.empty()) std::filesystem::remove(path, ec);
        }
    };

    auto build_qwen3moe_gguf = [](const std::filesystem::path & out_path, const ggml_type layer_types[3]) -> bool {
        const int n_layer = 3;
        const int n_embd = 64;
        const int n_ff_exp = 256;
        const int n_expert = 16;
        const int n_expert_used = 2;
        const int n_head = 2;
        const int n_head_kv = 2;
        const int n_embd_head = 32;
        const int n_vocab = 8;

        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), &gguf_free);
        if (!g) return false;

        gguf_set_val_str(g.get(), "general.architecture", "qwen3moe");
        gguf_set_val_str(g.get(), "general.name", "synthetic-moe-tier3-test");
        gguf_set_val_u32(g.get(), "qwen3moe.block_count", n_layer);
        gguf_set_val_u32(g.get(), "qwen3moe.context_length", 128);
        gguf_set_val_u32(g.get(), "qwen3moe.embedding_length", n_embd);
        gguf_set_val_u32(g.get(), "qwen3moe.feed_forward_length", 128);
        gguf_set_val_u32(g.get(), "qwen3moe.expert_feed_forward_length", n_ff_exp);
        gguf_set_val_u32(g.get(), "qwen3moe.expert_count", n_expert);
        gguf_set_val_u32(g.get(), "qwen3moe.expert_used_count", n_expert_used);
        gguf_set_val_u32(g.get(), "qwen3moe.attention.head_count", n_head);
        gguf_set_val_u32(g.get(), "qwen3moe.attention.head_count_kv", n_head_kv);
        gguf_set_val_u32(g.get(), "qwen3moe.attention.key_length", n_embd_head);
        gguf_set_val_u32(g.get(), "qwen3moe.attention.value_length", n_embd_head);
        gguf_set_val_f32(g.get(), "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
        const char * toks[n_vocab] = { "<unk>", "<s>", "</s>", "a", "b", "c", "d", "e" };
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", toks, n_vocab);
        const int32_t ttypes[n_vocab] = { 3, 3, 3, 1, 1, 1, 1, 1 };
        gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes, n_vocab);
        const float scores[n_vocab] = { 0 };
        gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, n_vocab);
        gguf_set_val_u32(g.get(), "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(g.get(), "tokenizer.ggml.eos_token_id", 2);

        struct ggml_init_params gp = { 32 * 1024 * 1024, nullptr, /*no_alloc=*/false };
        ggml_context * gc = ggml_init(gp);
        if (!gc) return false;

        auto add_t = [&](const std::string & name, ggml_type t, int64_t ne0, int64_t ne1 = 0, int64_t ne2 = 0, int tag_seed = -1) {
            ggml_tensor * ten = nullptr;
            if (ne2 > 0) {
                ten = ggml_new_tensor_3d(gc, t, ne0, ne1, ne2);
            } else if (ne1 > 0) {
                ten = ggml_new_tensor_2d(gc, t, ne0, ne1);
            } else {
                ten = ggml_new_tensor_1d(gc, t, ne0);
            }
            ggml_set_name(ten, name.c_str());
            const size_t nb = ggml_nbytes(ten);
            if (t == GGML_TYPE_F32) {
                float * f = (float *)ten->data;
                const size_t nf = nb / sizeof(float);
                for (size_t k = 0; k < nf; ++k) {
                    f[k] = (tag_seed >= 0) ? 0.01f * (float)((k + (size_t)tag_seed) % 7) : 1.0f;
                }
            } else if (tag_seed >= 0 && ne2 > 0) {
                // Stamp unique recognizable per-expert, per-layer, per-tensor pattern across bytes
                uint8_t * raw = (uint8_t *)ten->data;
                const size_t exp_b = ten->nb[2];
                for (int64_t e = 0; e < ne2; ++e) {
                    uint8_t * ep = raw + (size_t)e * exp_b;
                    for (size_t j = 0; j < exp_b; ++j) {
                        // Zero out d (first 2 bytes of every quant block) only cleanly or write pattern;
                        // for mmap-read integrity test every byte is preserved verbatim
                        ep[j] = (uint8_t)(((size_t)tag_seed * 41ULL + (size_t)e * 17ULL + j * 13ULL + (j >> 5)) & 0xffU);
                    }
                }
            } else {
                std::memset(ten->data, 0, nb);
            }
            gguf_add_tensor(g.get(), ten);
        };

        add_t("token_embd.weight", GGML_TYPE_F32, n_embd, n_vocab, 0, 1);
        add_t("output_norm.weight", GGML_TYPE_F32, n_embd);
        add_t("output.weight", GGML_TYPE_F32, n_embd, n_vocab, 0, 2);

        for (int i = 0; i < n_layer; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const ggml_type lt = layer_types[i];
            add_t(b + "attn_norm.weight", GGML_TYPE_F32, n_embd);
            add_t(b + "attn_q.weight", GGML_TYPE_Q8_0, n_embd, n_head * n_embd_head);
            add_t(b + "attn_k.weight", GGML_TYPE_Q8_0, n_embd, n_head_kv * n_embd_head);
            add_t(b + "attn_v.weight", GGML_TYPE_Q8_0, n_embd, n_head_kv * n_embd_head);
            add_t(b + "attn_output.weight", GGML_TYPE_Q8_0, n_head * n_embd_head, n_embd);
            add_t(b + "attn_k_norm.weight", GGML_TYPE_F32, n_embd_head);
            add_t(b + "attn_q_norm.weight", GGML_TYPE_F32, n_embd_head);
            add_t(b + "ffn_norm.weight", GGML_TYPE_F32, n_embd);
            add_t(b + "ffn_gate_inp.weight", GGML_TYPE_F32, n_embd, n_expert, 0, 10 + i);
            add_t(b + "ffn_gate_exps.weight", lt, n_embd, n_ff_exp, n_expert, 100 + i * 10 + 0);
            add_t(b + "ffn_up_exps.weight",   lt, n_embd, n_ff_exp, n_expert, 100 + i * 10 + 1);
            add_t(b + "ffn_down_exps.weight", lt, n_ff_exp, n_embd, n_expert, 100 + i * 10 + 2);
        }

        const bool wrote = gguf_write_to_file(g.get(), out_path.c_str(), /*only_meta=*/false);
        ggml_free(gc);
        return wrote;
    };

    const ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t b_gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_t b_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!b_gpu || !b_cpu) {
        if (b_gpu) ggml_backend_free(b_gpu);
        if (b_cpu) ggml_backend_free(b_cpu);
        std::fprintf(stderr, "Failed to initialize GPU/CPU backends\n");
        return false;
    }

    llama_model_tensor_buft_override ov[2] = {
        { "\\.ffn_.*_exps\\.", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr }
    };
    const size_t warm_cap = 2ULL * 1024ULL * 1024ULL; // 2 MiB test budget (well below MemAvailable - reserve)

    // 1d. Uniform-quant MoE degeneration test (all 3 layers Q4_0 -> 1 group, offset 0, identical slot stride/addresses)
    {
        TempFileGuard tf;
        tf.path = std::filesystem::temp_directory_path() / ("test_moe_uniform_" + std::to_string(getpid()) + ".gguf");
        const ggml_type uniform_types[3] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 };
        if (!build_qwen3moe_gguf(tf.path, uniform_types)) {
            std::fprintf(stderr, "Failed to build uniform synthetic MoE GGUF\n");
            ggml_backend_free(b_gpu);
            ggml_backend_free(b_cpu);
            return false;
        }

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 99;
        mparams.tensor_buft_overrides = ov;
        llama_model * model = llama_model_load_from_file(tf.path.c_str(), mparams);
        if (!model) {
            std::fprintf(stderr, "Failed to load uniform synthetic MoE model\n");
            ggml_backend_free(b_gpu);
            ggml_backend_free(b_cpu);
            return false;
        }

        std::vector<ggml_backend_t> backends = { b_gpu, b_cpu };
        std::vector<ggml_backend_buffer_type_t> bufts = {
            ggml_backend_dev_buffer_type(gpu_dev),
            ggml_backend_dev_buffer_type(cpu_dev),
        };
        llama_moe_cache cache(*model, backends, bufts, 16ULL * 1024ULL * 1024ULL, 0.0f, warm_cap, /*moe_3tier=*/true);

        const size_t ng = cache.warm_group_count();
        const auto gs = cache.warm_group_stats(0);
        size_t exp_bytes = 0;
        exp_bytes += model->layers[0].ffn_gate_exps->nb[2];
        exp_bytes += model->layers[0].ffn_up_exps->nb[2];
        exp_bytes += model->layers[0].ffn_down_exps->nb[2];
        const size_t expected_stride = (exp_bytes + 4095ULL) & ~4095ULL;
        const int32_t expected_slots = std::min<int32_t>(
            (int32_t)(model->hparams.n_layer() * model->hparams.n_expert),
            (int32_t)(warm_cap / expected_stride));

        if (!cache.is_3tier_enabled() || ng != 1 || gs.base_offset != 0 ||
            gs.slot_stride != expected_stride || gs.n_slots != expected_slots) {
            std::fprintf(stderr, "1d FAIL: ng=%zu stride=%zu (exp %zu) offset=%zu slots=%d (exp %d)\n",
                ng, gs.slot_stride, expected_stride, gs.base_offset, gs.n_slots, expected_slots);
            llama_model_free(model);
            ggml_backend_free(b_gpu);
            ggml_backend_free(b_cpu);
            return false;
        }

        const uint8_t * pool_base = (const uint8_t *)cache.warm_pool_base();
        for (int il = 0; il < 3; ++il) {
            for (int e = 0; e < 16; ++e) {
                const expert_locator * loc = cache.get_locator(il, e);
                if (loc && loc->ram_ptr != nullptr && loc->warm_slot >= 0) {
                    const void * expected_ptr = pool_base + (size_t)loc->warm_slot * expected_stride;
                    if (loc->ram_ptr != expected_ptr) {
                        std::fprintf(stderr, "1d FAIL: slot address mismatch at layer %d expert %d\n", il, e);
                        llama_model_free(model);
                        ggml_backend_free(b_gpu);
                        ggml_backend_free(b_cpu);
                        return false;
                    }
                }
            }
        }
        std::printf("  [PASS] 1d Uniform-quant degeneration: 1 group, stride=%zu B, offset=0, slots=%d, exact slot addresses\n",
            gs.slot_stride, gs.n_slots);
        llama_model_free(model);
    }

    // 1e. Mixed-quant MoE fixture: heterogeneous expert_bytes (Q4_0 < Q5_0 < Q8_0 across layers)
    // Asserts sum(group_slots*group_stride) <= cap, no slot overflow at every tensor_off, and byte-exact warm storage
    {
        TempFileGuard tf;
        tf.path = std::filesystem::temp_directory_path() / ("test_moe_mixed_" + std::to_string(getpid()) + ".gguf");
        const ggml_type mixed_types[3] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0 };
        if (!build_qwen3moe_gguf(tf.path, mixed_types)) {
            std::fprintf(stderr, "Failed to build mixed synthetic MoE GGUF\n");
            ggml_backend_free(b_gpu);
            ggml_backend_free(b_cpu);
            return false;
        }

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 99;
        mparams.tensor_buft_overrides = ov;
        llama_model * model = llama_model_load_from_file(tf.path.c_str(), mparams);
        if (!model) {
            std::fprintf(stderr, "Failed to load mixed synthetic MoE model\n");
            ggml_backend_free(b_gpu);
            ggml_backend_free(b_cpu);
            return false;
        }

        // First test direct llama_moe_cache prepopulation & byte verification across all 3 heterogeneous groups
        {
            std::vector<ggml_backend_t> backends = { b_gpu, b_cpu };
            std::vector<ggml_backend_buffer_type_t> bufts = {
                ggml_backend_dev_buffer_type(gpu_dev),
                ggml_backend_dev_buffer_type(cpu_dev),
            };
            llama_moe_cache cache(*model, backends, bufts, 16ULL * 1024ULL * 1024ULL, 0.0f, warm_cap, /*moe_3tier=*/true);

            const size_t ng = cache.warm_group_count();
            if (!cache.is_3tier_enabled() || ng != 3) {
                std::fprintf(stderr, "1e FAIL: expected 3 groups for mixed quant, got %zu\n", ng);
                llama_model_free(model);
                ggml_backend_free(b_gpu);
                ggml_backend_free(b_cpu);
                return false;
            }

            size_t total_pool_bytes = 0;
            size_t prev_stride = 0;
            bool distinct_strides = false;
            for (size_t ig = 0; ig < ng; ++ig) {
                const auto gs = cache.warm_group_stats(ig);
                if (ig > 0 && gs.slot_stride != prev_stride) {
                    distinct_strides = true;
                }
                prev_stride = gs.slot_stride;
                total_pool_bytes += gs.pool_bytes;

                // Verify tensor_off + len <= group_slot_stride for every tensor in this layer
                const ggml_tensor * exps[3] = {
                    model->layers[ig].ffn_gate_exps,
                    model->layers[ig].ffn_up_exps,
                    model->layers[ig].ffn_down_exps,
                };
                size_t tensor_off = 0;
                for (int ip = 0; ip < 3; ++ip) {
                    const size_t len = exps[ip]->nb[2];
                    if (tensor_off + len > gs.slot_stride) {
                        std::fprintf(stderr, "1e FAIL: tensor %d layer %zu overflows stride (%zu + %zu > %zu)\n",
                            ip, ig, tensor_off, len, gs.slot_stride);
                        llama_model_free(model);
                        ggml_backend_free(b_gpu);
                        ggml_backend_free(b_cpu);
                        return false;
                    }
                    tensor_off += len;
                }
            }
            if (!distinct_strides || total_pool_bytes > warm_cap) {
                std::fprintf(stderr, "1e FAIL: distinct_strides=%d total_pool_bytes=%zu cap=%zu\n",
                    (int)distinct_strides, total_pool_bytes, warm_cap);
                llama_model_free(model);
                ggml_backend_free(b_gpu);
                ggml_backend_free(b_cpu);
                return false;
            }

            // Verify ZERO cross-slot byte corruption on every warmed slot across all 3 heterogeneous groups
            size_t verified_slots = 0;
            for (int il = 0; il < 3; ++il) {
                const ggml_tensor * exps[3] = {
                    model->layers[il].ffn_gate_exps,
                    model->layers[il].ffn_up_exps,
                    model->layers[il].ffn_down_exps,
                };
                for (int e = 0; e < 16; ++e) {
                    const expert_locator * loc = cache.get_locator(il, e);
                    if (loc && loc->ram_ptr != nullptr && loc->warm_slot >= 0) {
                        const uint8_t * slot_mem = (const uint8_t *)loc->ram_ptr;
                        size_t tensor_off = 0;
                        for (int ip = 0; ip < 3; ++ip) {
                            const size_t len = exps[ip]->nb[2];
                            const uint8_t * expected = (const uint8_t *)exps[ip]->data + (size_t)e * len;
                            const uint8_t * actual   = slot_mem + tensor_off;
                            if (std::memcmp(expected, actual, len) != 0) {
                                std::fprintf(stderr, "1e FAIL: warm byte corruption at layer=%d expert=%d tensor=%d\n", il, e, ip);
                                llama_model_free(model);
                                ggml_backend_free(b_gpu);
                                ggml_backend_free(b_cpu);
                                return false;
                            }
                            tensor_off += len;
                        }
                        ++verified_slots;
                    }
                }
            }
            if (verified_slots == 0) {
                std::fprintf(stderr, "1e FAIL: no warm slots were prepopulated\n");
                llama_model_free(model);
                ggml_backend_free(b_gpu);
                ggml_backend_free(b_cpu);
                return false;
            }
            std::printf("  [PASS] 1e Mixed-quant 3-group verification: %zu warmed slots byte-exact across Q4_0/Q8_0/Q5_0 (total=%zu B <= %zu B)\n",
                verified_slots, total_pool_bytes, warm_cap);
        }

        llama_model_free(model);
    }

    ggml_backend_free(b_gpu);
    ggml_backend_free(b_cpu);
    return true;
}

int main() {
    bool ok = true;
    ok &= check("equal", {0.5f, 1.0f}, {true, true}, {0.5, 0.5});
    ok &= check("asymmetric", {0.25f, 1.0f}, {true, true}, {0.25, 0.75});
    ok &= check("single device", {1.0f}, {true}, {1.0});
    ok &= check("zero fallback", {0.0f, 0.0f}, {true, true}, {0.5, 0.5});
    ok &= check("ineligible device", {0.25f, 1.0f}, {false, true}, {0.0, 1.0});
    ok &= check("fallback with ineligible device", {0.0f, 0.0f}, {true, false}, {1.0, 0.0});

    // Phase 6 tests: fine-grained MoE topology & binary search slot solver
    if (!llama_moe_cache_detail::is_fine_grained_moe(24576, 64)) {
        std::fprintf(stderr, "is_fine_grained_moe failed for 24576 micro-experts\n");
        ok = false;
    }
    if (llama_moe_cache_detail::is_fine_grained_moe(8, 2)) {
        std::fprintf(stderr, "is_fine_grained_moe failed: 8 macro-experts should not be fine-grained\n");
        ok = false;
    }

    // Binary search slot solver test: 4.6 GB budget, 512 KB per micro-expert
    const size_t budget = 4600ULL * 1024 * 1024;
    const size_t slice_size = 512 * 1024;
    const int32_t max_possible = 20000;
    int32_t slots = llama_moe_cache_detail::compute_optimal_slots(budget, slice_size, 256, max_possible);
    if (slots <= 0 || (size_t)slots * slice_size > budget) {
        std::fprintf(stderr, "compute_optimal_slots produced invalid slot count: %d\n", slots);
        ok = false;
    }

    // Micro-expert mapping test
    if (llama_moe_cache_detail::map_micro_expert_to_slot(12345, 1000) != 345) {
        std::fprintf(stderr, "map_micro_expert_to_slot mismatch\n");
        ok = false;
    }

    // Phase 12: 3-Tier Hierarchical MoE locator & tier state machine tests
    expert_locator loc;
    if (loc.tier != moe_tier_level::TIER_COLD_SSD || loc.vram_slot != -1 || loc.ram_ptr != nullptr) {
        std::fprintf(stderr, "Phase 12: expert_locator default init failed\n");
        ok = false;
    }
    // Transition to WARM
    loc.tier = moe_tier_level::TIER_WARM_RAM;
    loc.warm_slot = 42;
    loc.ram_ptr = (void *)0x1000;
    if (loc.tier != moe_tier_level::TIER_WARM_RAM || loc.warm_slot != 42 || loc.ram_ptr == nullptr) {
        std::fprintf(stderr, "Phase 12: WARM transition failed\n");
        ok = false;
    }
    // Transition to HOT
    loc.tier = moe_tier_level::TIER_HOT_VRAM;
    loc.vram_slot = 7;
    if (loc.tier != moe_tier_level::TIER_HOT_VRAM || loc.vram_slot != 7) {
        std::fprintf(stderr, "Phase 12: HOT transition failed\n");
        ok = false;
    }
    // Demote on VRAM eviction back to WARM
    loc.tier = moe_tier_level::TIER_WARM_RAM;
    loc.vram_slot = -1;
    if (loc.tier != moe_tier_level::TIER_WARM_RAM || loc.vram_slot != -1 || loc.ram_ptr == nullptr) {
        std::fprintf(stderr, "Phase 12: Demote to WARM failed\n");
        ok = false;
    }

    // Phase 12: 2Q & Ghost-Cache Replacement Policy Unit Tests
    {
        llama_moe_cache_detail::moe_cache_lru lru_2q;
        lru_2q.init(2, 16, 4, true); // 2 layers, 16 experts, 4 slots (Kin=1 probation, Km=3 frequent)
        std::vector<int32_t> map0(16, -1);
        std::vector<int32_t> map1(16, -1);
        lru_2q.slot_map[0] = map0.data();
        lru_2q.slot_map[1] = map1.data();

        if (lru_2q.k_in != 1 || lru_2q.k_am != 3 || lru_2q.size_free != 4) {
            std::fprintf(stderr, "Phase 12 2Q: Initial partition sizing failed (Kin=%d, Km=%d, free=%d)\n",
                lru_2q.k_in, lru_2q.k_am, lru_2q.size_free);
            ok = false;
        }

        std::vector<llama_moe_cache_detail::moe_cache_lru::fill> fills;
        std::vector<llama_moe_cache_detail::moe_cache_lru::eviction> evictions;
        size_t n_hit = 0;

        // 1. First reference to expert 5: should enter A1in (probation)
        int32_t req1[] = { 5 };
        lru_2q.plan(0, req1, 1, fills, evictions, n_hit);
        if (n_hit != 0 || fills.size() != 1 || fills[0].expert != 5) {
            std::fprintf(stderr, "Phase 12 2Q: First reference failed\n");
            ok = false;
        }
        int32_t slot_exp5 = fills[0].slot;
        if (lru_2q.queue_of[slot_exp5] != llama_moe_cache_detail::moe_slot_queue::QUEUE_A1IN) {
            std::fprintf(stderr, "Phase 12 2Q: Expert 5 not placed into A1in probation queue\n");
            ok = false;
        }

        // 2. Second reference to expert 5: should PROMOTE from A1in to Am
        lru_2q.plan(0, req1, 1, fills, evictions, n_hit);
        if (n_hit != 1 || lru_2q.stat_promotions_2q != 1 ||
            lru_2q.queue_of[slot_exp5] != llama_moe_cache_detail::moe_slot_queue::QUEUE_AM) {
            std::fprintf(stderr, "Phase 12 2Q: Promotion to Am failed (n_hit=%zu, promotions=%zu)\n",
                n_hit, lru_2q.stat_promotions_2q);
            ok = false;
        }

        // 3. Fill remaining slots with transient one-hit wonders: experts 6, 7, 8
        int32_t req2[] = { 6 }; lru_2q.plan(0, req2, 1, fills, evictions, n_hit);
        int32_t req3[] = { 7 }; lru_2q.plan(0, req3, 1, fills, evictions, n_hit);
        int32_t req4[] = { 8 }; lru_2q.plan(0, req4, 1, fills, evictions, n_hit);
        if (lru_2q.size_free != 0) {
            std::fprintf(stderr, "Phase 12 2Q: Cache should be full (free=%d)\n", lru_2q.size_free);
            ok = false;
        }

        // 4. Introduce expert 9: A1in probation is full, so expert 6 (oldest in probation) must be evicted to Ghost Cache
        int32_t req5[] = { 9 };
        lru_2q.plan(0, req5, 1, fills, evictions, n_hit);
        if (evictions.empty() || evictions[0].expert != 6) {
            std::fprintf(stderr, "Phase 12 2Q: Expected expert 6 eviction to ghost cache\n");
            ok = false;
        }
        if (map0[6] != lru_2q.empty) {
            std::fprintf(stderr, "Phase 12 2Q: Evicted expert 6 slot_map=%d, expected empty=%d (not -1)\n", map0[6], lru_2q.empty);
            ok = false;
        }
        if (!lru_2q.in_ghost(0, 6)) {
            std::fprintf(stderr, "Phase 12 2Q: Expert 6 missing from Ghost Cache\n");
            ok = false;
        }
        if (lru_2q.stat_pollution_quarantined != 1) {
            std::fprintf(stderr, "Phase 12 2Q: Pollution quarantine counter mismatch (%zu != 1)\n",
                lru_2q.stat_pollution_quarantined);
            ok = false;
        }
        // Crucial: Frequent expert 5 in Am was NOT evicted!
        if (map0[5] < 0 || lru_2q.queue_of[map0[5]] != llama_moe_cache_detail::moe_slot_queue::QUEUE_AM) {
            std::fprintf(stderr, "Phase 12 2Q: Pollution resistance failed! Expert 5 was evicted from Am\n");
            ok = false;
        }

        // 5. Ghost hit test: Request expert 6 again (should hit Ghost Cache and promote directly to Am)
        int32_t req6[] = { 6 };
        lru_2q.plan(0, req6, 1, fills, evictions, n_hit);
        if (lru_2q.stat_ghost_hits != 1) {
            std::fprintf(stderr, "Phase 12 2Q: Ghost hit counter mismatch (%zu != 1)\n", lru_2q.stat_ghost_hits);
            ok = false;
        }
        if (lru_2q.in_ghost(0, 6)) {
            std::fprintf(stderr, "Phase 12 2Q: Expert 6 should be removed from Ghost Cache after hit\n");
            ok = false;
        }
        int32_t slot_exp6 = map0[6];
        if (slot_exp6 < 0 || lru_2q.queue_of[slot_exp6] != llama_moe_cache_detail::moe_slot_queue::QUEUE_AM) {
            std::fprintf(stderr, "Phase 12 2Q: Ghost hit did not promote expert 6 directly to Am\n");
            ok = false;
        }
    }

    // Test Technique #81: CPU Miss Sharing with Zero-Slot Allocation & Continuous CRF Decay
    {
        llama_moe_cache_detail::moe_cache_lru lru;
        lru.init(1, 16, 4, false); // 1 layer, 16 experts, 4 slots
        std::vector<int32_t> slot_map(16, -1);
        lru.slot_map[0] = slot_map.data();
        const int32_t n_zero = 2;
        std::vector<llama_moe_cache_detail::moe_cache_lru::fill> fills;
        std::vector<llama_moe_cache_detail::moe_cache_lru::fill> cpu;
        std::vector<llama_moe_cache_detail::moe_cache_lru::eviction> evictions;
        size_t n_hit = 0;

        // 1. Fill the 4 real slots with experts 0, 1, 2, 3
        int32_t req1[] = { 0, 1, 2, 3 };
        auto no_cpu = [](size_t) -> size_t { return 0; };
        lru.plan(0, req1, 4, 1, 4, n_zero, no_cpu, fills, cpu, evictions, n_hit);
        if (fills.size() != 4 || cpu.size() != 0 || n_hit != 0) {
            std::fprintf(stderr, "CPU Share Test: Initial fill failed (fills=%zu, cpu=%zu)\n", fills.size(), cpu.size());
            ok = false;
        }

        // 2. Next request with cache full: 2 misses (experts 4, 5). Let n_cpu request 1 miss to CPU.
        int32_t req2[] = { 0, 1, 4, 5 };
        auto half_cpu = [](size_t n_miss) -> size_t { return n_miss / 2; };
        lru.plan(0, req2, 4, 1, 4, n_zero, half_cpu, fills, cpu, evictions, n_hit);
        if (n_hit != 2) {
            std::fprintf(stderr, "CPU Share Test: Expected 2 hits, got %zu\n", n_hit);
            ok = false;
        }
        if (cpu.size() != 1) {
            std::fprintf(stderr, "CPU Share Test: Expected 1 CPU miss, got %zu\n", cpu.size());
            ok = false;
        }
        if (fills.size() != 1) {
            std::fprintf(stderr, "CPU Share Test: Expected 1 GPU fill, got %zu\n", fills.size());
            ok = false;
        }
        // Check that the CPU miss was assigned a zero slot (4 <= slot < 4 + n_zero)
        if (!cpu.empty()) {
            int32_t cpu_slot = cpu[0].slot;
            if (cpu_slot < 4 || cpu_slot >= 4 + n_zero) {
                std::fprintf(stderr, "CPU Share Test: CPU slot %d not in zero slot range [4, 6)\n", cpu_slot);
                ok = false;
            }
        }
        // Check single-queue LRU eviction restores slot_map to empty (n_slots), never -1
        if (evictions.empty()) {
            std::fprintf(stderr, "LRU Eviction Sentinel Test: expected at least one eviction\n");
            ok = false;
        }
        for (const auto & ev : evictions) {
            if (slot_map[ev.expert] != lru.empty) {
                std::fprintf(stderr, "LRU Eviction Sentinel Test: slot_map[%d]=%d, expected empty=%d\n",
                    ev.expert, slot_map[ev.expert], lru.empty);
                ok = false;
            }
        }
    }

    ok &= test_tier3_partition_and_assert_contracts();
    ok &= test_tier3_live_moe_cache_uniform_and_mixed();

    if (ok) {
        std::printf("test-moe-cache-shares: ALL PASS (including Phase 6 Fine-Grained, Phase 12 3-Tier MoE Engine, Phase 12 2Q & Ghost-Cache, and Technique #81 CPU Miss Sharing)\n");
        return 0;
    }
    return 1;
}
