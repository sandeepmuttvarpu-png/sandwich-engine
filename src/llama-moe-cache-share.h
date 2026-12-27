#pragma once

#include <vector>
#include <deque>
#include <unordered_set>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>

#ifndef GGML_ASSERT
#include <cassert>
#define GGML_ASSERT(x) assert(x)
#endif

namespace llama_moe_cache_detail {

// Computes normalized per-device fractional shares from cumulative split points.
// Handles single device, asymmetric splits, zero fallback (equal distribution among eligible devices),
// and filters out ineligible devices (e.g. GPUs with no host-resident layers assigned).
inline std::vector<double> device_shares(
        const std::vector<float> & cumulative,
        const std::vector<bool>  & eligible) {
    if (cumulative.size() != eligible.size()) {
        throw std::invalid_argument("cumulative and eligible vectors must have the same size");
    }

    const size_t n_dev = cumulative.size();
    std::vector<double> shares(n_dev, 0.0);
    double prev_point = 0.0;

    for (size_t i = 0; i < n_dev; ++i) {
        const double cur_point = (std::isfinite(cumulative[i]) && cumulative[i] >= 0.0f)
            ? std::max(prev_point, (double) cumulative[i])
            : prev_point;
        shares[i] = std::max(0.0, cur_point - prev_point);
        prev_point = cur_point;
    }

    double total_share = 0.0;
    size_t n_eligible = 0;
    for (size_t i = 0; i < n_dev; ++i) {
        if (eligible[i]) {
            total_share += shares[i];
            n_eligible++;
        } else {
            shares[i] = 0.0;
        }
    }

    if (n_eligible == 0) {
        return shares;
    }

    // Fallback: if all cumulative values are zero or sum is non-positive, distribute equally
    if (!std::isfinite(total_share) || total_share <= 0.0) {
        const double uniform_share = 1.0 / (double) n_eligible;
        for (size_t i = 0; i < n_dev; ++i) {
            shares[i] = eligible[i] ? uniform_share : 0.0;
        }
        return shares;
    }

    // Normalize so shares of eligible devices sum to 1.0
    for (size_t i = 0; i < n_dev; ++i) {
        shares[i] = eligible[i] ? (shares[i] / total_share) : 0.0;
    }

    return shares;
}

// Phase 6: Fine-Grained MoE Topology Support (Micro-Experts)
// Detects architectures with thousands of fine-grained micro-experts (e.g. Qwen3.8-Flash-Next, DeepSeek V2/V3)
inline bool is_fine_grained_moe(int64_t n_expert, int64_t n_expert_used) {
    return (n_expert >= 256) || (n_expert > 0 && n_expert_used >= 16);
}

// Solves for the maximum number of expert slots that fit into a VRAM budget using binary search in O(log N)
// Avoids slow linear while loops when sizing caches for models with up to 24,576 micro-experts
inline int32_t compute_optimal_slots(
        size_t vram_budget,
        size_t expert_slice_bytes,
        size_t alignment,
        int32_t max_possible_slots) {
    if (vram_budget == 0 || expert_slice_bytes == 0 || max_possible_slots <= 0) {
        return 0;
    }
    int32_t low = 0;
    int32_t high = max_possible_slots;
    int32_t best = 0;
    while (low <= high) {
        int32_t mid = low + (high - low) / 2;
        const size_t raw_size = expert_slice_bytes * (size_t)(mid + 1);
        const size_t padded_size = alignment > 0 ? ((raw_size + alignment - 1) / alignment) * alignment : raw_size;
        if (padded_size <= vram_budget) {
            best = mid;
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }
    return best;
}

// Micro-expert routing map: maps routed micro-expert IDs to cache slots
inline int32_t map_micro_expert_to_slot(int32_t expert_id, int32_t n_slots) {
    if (n_slots <= 0) return -1;
    return expert_id % n_slots;
}

// Phase 12: 2Q & Ghost-Cache Replacement Policy Engine
enum class moe_slot_queue : uint8_t {
    QUEUE_FREE = 0,
    QUEUE_A1IN = 1, // Probation queue (FIFO)
    QUEUE_AM   = 2  // Main frequent queue (LRU)
};

struct moe_cache_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    bool    use_2q   = true;

    // Phase 6: Fast struct key to eliminate 64-bit hardware integer division on hot eviction path
    struct slot_key {
        int32_t il = -1;
        int32_t expert = -1;
    };

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    struct eviction {
        int32_t il;
        int32_t expert;
        int32_t slot;
    };

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, empty (n_slots) or < 0 if not cached
    std::vector<slot_key>  key_of;   // [n_slots] layer and expert key, {-1, -1} if empty
    int32_t empty = 0;               // slot of the experts that are not cached (PR #30966)

    // doubly linked list of the slots
    std::vector<int32_t> prev;
    std::vector<int32_t> next;

    // standard single-queue LRU state (when use_2q == false)
    int32_t head = -1;
    int32_t tail = -1;

    // 2Q state (when use_2q == true)
    std::vector<moe_slot_queue> queue_of;
    int32_t head_free = -1;
    int32_t tail_free = -1;
    int32_t size_free = 0;

    int32_t head_in = -1;
    int32_t tail_in = -1;
    int32_t size_in = 0;

    int32_t head_am = -1;
    int32_t tail_am = -1;
    int32_t size_am = 0;

    int32_t k_in = 0;
    int32_t k_am = 0;

    // Ghost Cache (A1out) - metadata tracking evicted keys with zero weight storage
    size_t max_ghost_keys = 0;
    std::deque<uint64_t> ghost_queue;
    std::unordered_set<uint64_t> ghost_set;

    // Current batch lock tracking to prevent in-flight eviction of slots needed in the current plan() call
    std::vector<uint32_t> slot_locked;
    uint32_t plan_gen = 0;

    // Technique #57: Disjoint Peer Cache Guard (STRATA_DISJOINT_ADAPT)
    bool disjoint_guard_enabled = true;
    std::function<bool(int32_t il, int32_t expert)> peer_holds_fn;
    size_t stat_disjoint_conflicts_prevented = 0;

    bool peer_holds(int32_t il, int32_t expert) const {
        if (!disjoint_guard_enabled || !peer_holds_fn) return false;
        return peer_holds_fn(il, expert);
    }

    // Telemetry statistics
    size_t stat_ghost_hits = 0;
    size_t stat_promotions_2q = 0;
    size_t stat_pollution_quarantined = 0;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    // CPU Miss Sharing state (PR #30966 / Technique #81)
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero;
    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer
    static constexpr float crf_half_life = 64.0f; // half-life in tokens

    int32_t make_key(int32_t il, int32_t e) const { return il * n_expert + e; }
    float decayed_crf(int32_t il, int32_t key) const {
        return crf.empty() ? 0.0f : crf[key] * std::exp2(-(clock[il] - last_use[key]) / crf_half_life);
    }
    void use_expert(int32_t il, int32_t e) {
        if (!crf.empty()) {
            int32_t key = make_key(il, e);
            crf[key] = decayed_crf(il, key) + 1.0f;
            last_use[key] = clock[il];
        }
    }
    bool is_full() const {
        return use_2q ? (size_free == 0) : (n_slots > 0);
    }

    void list_remove(int32_t & l_head, int32_t & l_tail, int32_t & l_size, int32_t s) {
        if (s < 0) return;
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else if (l_head == s) {
            l_head = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else if (l_tail == s) {
            l_tail = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
        l_size--;
    }

    void list_push_tail(int32_t & l_head, int32_t & l_tail, int32_t & l_size, int32_t s) {
        prev[s] = l_tail;
        next[s] = -1;
        if (l_tail >= 0) {
            next[l_tail] = s;
        }
        l_tail = s;
        if (l_head < 0) {
            l_head = s;
        }
        l_size++;
    }

    int32_t list_pop_head(int32_t & l_head, int32_t & l_tail, int32_t & l_size) {
        if (l_head < 0) return -1;
        int32_t s = l_head;
        list_remove(l_head, l_tail, l_size, s);
        return s;
    }

    int32_t pop_unlocked(int32_t & l_head, int32_t & l_tail, int32_t & l_size) {
        int32_t curr = l_head;
        while (curr >= 0) {
            if (slot_locked[curr] != plan_gen) {
                list_remove(l_head, l_tail, l_size, curr);
                return curr;
            }
            curr = next[curr];
        }
        return -1;
    }

    static inline uint64_t make_ghost_key(int32_t il, int32_t expert) {
        return ((uint64_t)(uint32_t)il << 32) | (uint64_t)(uint32_t)expert;
    }

    bool in_ghost(int32_t il, int32_t expert) const {
        return ghost_set.count(make_ghost_key(il, expert)) > 0;
    }

    void add_ghost(int32_t il, int32_t expert) {
        if (il < 0 || expert < 0) return;
        uint64_t k = make_ghost_key(il, expert);
        if (ghost_set.insert(k).second) {
            ghost_queue.push_back(k);
            while (ghost_set.size() > max_ghost_keys && !ghost_queue.empty()) {
                uint64_t oldest = ghost_queue.front();
                ghost_queue.pop_front();
                ghost_set.erase(oldest);
            }
        }
    }

    void remove_ghost(int32_t il, int32_t expert) {
        uint64_t k = make_ghost_key(il, expert);
        ghost_set.erase(k);
        while (!ghost_queue.empty() && ghost_set.count(ghost_queue.front()) == 0) {
            ghost_queue.pop_front();
        }
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, bool use_2q = true) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        this->use_2q   = use_2q;

        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, { -1, -1 });
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
        seen.assign(n_expert, 0);
        seen_gen = 0;

        crf.assign((size_t) n_layer * n_expert, 0.0f);
        last_use.assign((size_t) n_layer * n_expert, -1);
        clock.assign(n_layer, 0);

        stat_ghost_hits = 0;
        stat_promotions_2q = 0;
        stat_pollution_quarantined = 0;

        if (use_2q) {
            queue_of.assign(n_slots, moe_slot_queue::QUEUE_FREE);
            slot_locked.assign(n_slots, 0);
            plan_gen = 0;

            head_free = -1;
            tail_free = -1;
            size_free = 0;

            head_in = -1;
            tail_in = -1;
            size_in = 0;

            head_am = -1;
            tail_am = -1;
            size_am = 0;

            for (int32_t s = 0; s < n_slots; ++s) {
                list_push_tail(head_free, tail_free, size_free, s);
            }

            k_in = std::max(1, n_slots / 4);
            k_am = n_slots - k_in;
            max_ghost_keys = std::max((size_t)128, std::min((size_t)n_slots * 2, (size_t)2048));
            ghost_queue.clear();
            ghost_set.clear();
        } else {
            for (int32_t s = 0; s < n_slots; ++s) {
                prev[s] = s - 1;
                next[s] = s + 1 < n_slots ? s + 1 : -1;
            }
            head = n_slots > 0 ? 0 : -1;
            tail = n_slots > 0 ? n_slots - 1 : -1;
        }
    }

    // Standard LRU touch (move slot s to tail)
    void touch_lru(int32_t s) {
        if (s == tail) return;
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head = next[s];
        }
        prev[next[s]] = prev[s];

        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, std::vector<eviction> & evictions, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        evictions.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        if (il >= 0 && (size_t)il < clock.size()) {
            clock[il] += n_tokens;
        }

        int32_t * slots = slot_map[il];

        misses.clear();
        if (!use_2q) {
            // Naive single-queue LRU fallback
            for (int32_t e : uniq) {
                use_expert(il, e);
                if (slots[e] >= 0 && slots[e] < n_slots) {
                    touch_lru(slots[e]);
                    n_hit++;
                } else {
                    misses.push_back(e);
                }
            }
        } else {
            // Phase 12: 2Q & Ghost-Cache Replacement Policy
            if (++plan_gen == 0) {
                std::fill(slot_locked.begin(), slot_locked.end(), 0);
                plan_gen = 1;
            }

            // Step 1: Process HITS
            for (int32_t e : uniq) {
                use_expert(il, e);
                if (slots[e] >= 0 && slots[e] < n_slots) {
                    const int32_t s = slots[e];
                    n_hit++;
                    slot_locked[s] = plan_gen;

                    if (queue_of[s] == moe_slot_queue::QUEUE_A1IN) {
                        // Hit while in probation: recurrent access proven -> promote to Am!
                        list_remove(head_in, tail_in, size_in, s);
                        list_push_tail(head_am, tail_am, size_am, s);
                        queue_of[s] = moe_slot_queue::QUEUE_AM;
                        stat_promotions_2q++;
                    } else if (queue_of[s] == moe_slot_queue::QUEUE_AM) {
                        // Hit in frequent queue: touch to MRU of Am
                        list_remove(head_am, tail_am, size_am, s);
                        list_push_tail(head_am, tail_am, size_am, s);
                    }
                } else {
                    misses.push_back(e);
                }
            }
        }

        // Step 2: CPU Miss Partitioning (PR #30966 & Technique #81)
        const size_t n_c = (n_zero > 0 && n_used > 0 && n_tokens > 0) ? std::min(n_cpu(misses.size()), misses.size()) : 0;
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = !crf.empty() ? crf[make_key(il, a)] : 0.0f;
                const float crf_b = !crf.empty() ? crf[make_key(il, b)] : 0.0f;
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });

            GGML_ASSERT((size_t) n_tokens * n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it * n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it * n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // Step 3: Process remaining MISSES into real VRAM slots
        std::sort(misses.begin(), misses.end());
        if (!use_2q) {
            for (int32_t e : misses) {
                const int32_t s = head;
                if (key_of[s].il >= 0 && key_of[s].expert >= 0) {
                    evictions.push_back({ key_of[s].il, key_of[s].expert, s });
                    slot_map[key_of[s].il][key_of[s].expert] = empty;
                }
                key_of[s] = { il, e };
                slots[e] = s;
                touch_lru(s);
                fills.push_back({ e, s });
            }
            return true;
        }

        for (int32_t e : misses) {
            const bool is_ghost = in_ghost(il, e);
            if (is_ghost) {
                stat_ghost_hits++;
                remove_ghost(il, e);
            }

            int32_t s = -1;
            // 1. Take free slot if available
            if (size_free > 0) {
                s = list_pop_head(head_free, tail_free, size_free);
            } else if (is_ghost) {
                // Ghost hit target is Am: evict from Am if over capacity, else A1in, else Am
                if (size_am > k_am) {
                    s = pop_unlocked(head_am, tail_am, size_am);
                }
                if (s < 0 && size_in > 0) {
                    s = pop_unlocked(head_in, tail_in, size_in);
                }
                if (s < 0 && size_am > 0) {
                    s = pop_unlocked(head_am, tail_am, size_am);
                }
            } else {
                // Cold miss target is A1in (probation): evict from A1in if at capacity, else Am, else A1in
                if (size_in >= k_in) {
                    s = pop_unlocked(head_in, tail_in, size_in);
                }
                if (s < 0 && size_am > 0) {
                    s = pop_unlocked(head_am, tail_am, size_am);
                }
                if (s < 0 && size_in > 0) {
                    s = pop_unlocked(head_in, tail_in, size_in);
                }
            }

            GGML_ASSERT(s >= 0 && "MoE cache 2Q allocator could not find an unlocked slot");

            const bool was_in_a1in = (queue_of[s] == moe_slot_queue::QUEUE_A1IN);
            if (key_of[s].il >= 0 && key_of[s].expert >= 0) {
                evictions.push_back({ key_of[s].il, key_of[s].expert, s });
                slot_map[key_of[s].il][key_of[s].expert] = empty;
                if (was_in_a1in) {
                    add_ghost(key_of[s].il, key_of[s].expert);
                    stat_pollution_quarantined++;
                }
            }

            key_of[s] = { il, e };
            slots[e] = s;
            slot_locked[s] = plan_gen;

            if (is_ghost) {
                queue_of[s] = moe_slot_queue::QUEUE_AM;
                list_push_tail(head_am, tail_am, size_am, s);
            } else {
                queue_of[s] = moe_slot_queue::QUEUE_A1IN;
                list_push_tail(head_in, tail_in, size_in, s);
            }
            fills.push_back({ e, s });
        }
        return true;
    }

    // Overload for backwards compatibility
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, std::vector<eviction> & evictions, size_t & n_hit) {
        std::vector<fill> dummy_cpu;
        return plan(il, ids, n_ids, 1, (int32_t)n_ids, 0, [](size_t) -> size_t { return 0; }, fills, dummy_cpu, evictions, n_hit);
    }
};

constexpr size_t WARM_POOL_HOST_RESERVE_BYTES           = 2048ULL * 1024ULL * 1024ULL;
constexpr size_t WARM_POOL_MAX_LAZY_EXTRA_RESERVE_BYTES = 4096ULL * 1024ULL * 1024ULL; // Single source of truth (4 GiB; measured +68.7% decode & lower majflt vs 8 GiB)
constexpr size_t WARM_POOL_MIN_VIABLE_BYTES             = 2048ULL * 1024ULL * 1024ULL;

struct warm_pool_budget {
    bool   feasible           = true;
    bool   thrashing_warning  = false;
    size_t effective_cap      = 0;
    size_t total_reserve      = WARM_POOL_HOST_RESERVE_BYTES;
    size_t lazy_extra_reserve = 0;
    size_t min_resident_bytes = 0;
};

inline uint64_t read_linux_mem_available_bytes() {
#if defined(__linux__)
    if (FILE * fmem = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        uint64_t avail_bytes = 0;
        while (std::fgets(line, sizeof(line), fmem)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail_bytes = (uint64_t) kb * 1024ULL;
                break;
            }
        }
        std::fclose(fmem);
        return avail_bytes;
    }
#endif
    return 0;
}

inline std::optional<uint64_t> parse_sandwich_lazy_reserve_mb() {
    const char * s = std::getenv("SANDWICH_LAZY_RESERVE_MB");
    if (s == nullptr || s[0] == '\0') {
        return std::nullopt;
    }
    uint64_t val = 0;
    const size_t len = std::strlen(s);
    const auto res = std::from_chars(s, s + len, val);
    if (res.ec != std::errc() || res.ptr != s + len) {
        return std::nullopt;
    }
    return val;
}

// Compute effective Tier-2 warm-pool budget and host feasibility while scaling
// OS page-cache headroom for demand-paged sparse lazy lookup tables (e.g. Engram/PLE):
//   - extra reserve scales at 50% of lazy_table_bytes, capped at WARM_POOL_MAX_LAZY_EXTRA_RESERVE_BYTES (4 GiB)
//     as a working-set target for reclaimable clean page cache (or overridden by SANDWICH_LAZY_RESERVE_MB);
//     never blocks feasibility, and the 2 GiB base OS reserve stays fixed
//   - NO-GO keys strictly on RESIDENT requirement (base OS reserve + viable pool floor + non-lazy/KV/recurrent state
//     via resident_extra_bytes) vs MemAvailable
//   - thrashing_warning = true (GO with WARN) when lazy_table_bytes exceeds remaining post-pool page cache headroom
inline warm_pool_budget warm_pool_compute_budget(
        size_t   configured_bytes,
        uint64_t mem_available_bytes,
        uint64_t lazy_table_bytes     = 0,
        uint64_t resident_extra_bytes = 0,
        size_t   min_viable_pool      = WARM_POOL_MIN_VIABLE_BYTES) {
    warm_pool_budget out;
    const size_t floor_pool = std::min<size_t>(configured_bytes, min_viable_pool);
    const size_t raw_extra  = (lazy_table_bytes / 2ULL > (uint64_t) SIZE_MAX)
        ? SIZE_MAX
        : (size_t) (lazy_table_bytes / 2ULL);
    out.lazy_extra_reserve = std::min<size_t>(raw_extra, WARM_POOL_MAX_LAZY_EXTRA_RESERVE_BYTES);
    if (lazy_table_bytes > 0) {
        if (const auto ovr_mb = parse_sandwich_lazy_reserve_mb()) {
            const uint64_t max_mib = (uint64_t) (SIZE_MAX / (1024ULL * 1024ULL));
            out.lazy_extra_reserve = (*ovr_mb > max_mib)
                ? SIZE_MAX
                : (size_t) (*ovr_mb * 1024ULL * 1024ULL);
        }
    }
    out.total_reserve      = WARM_POOL_HOST_RESERVE_BYTES + out.lazy_extra_reserve;

    const uint64_t min_needed = (uint64_t) WARM_POOL_HOST_RESERVE_BYTES + (uint64_t) floor_pool + resident_extra_bytes;
    out.min_resident_bytes = (min_needed > (uint64_t) SIZE_MAX) ? SIZE_MAX : (size_t) min_needed;

    if (mem_available_bytes == 0) {
        out.effective_cap     = configured_bytes;
        out.feasible          = true;
        out.thrashing_warning = (lazy_table_bytes > 0);
        return out;
    }

    if (mem_available_bytes < min_needed) {
        out.feasible          = false;
        out.thrashing_warning = false;
        out.effective_cap     = 0;
        return out;
    }

    const uint64_t reserve_plus_resident = (uint64_t) out.total_reserve + resident_extra_bytes;
    const uint64_t avail_after_reserve   = (mem_available_bytes > reserve_plus_resident)
        ? (mem_available_bytes - reserve_plus_resident)
        : 0ULL;
    const uint64_t max_safe_pool = mem_available_bytes - (uint64_t) WARM_POOL_HOST_RESERVE_BYTES - resident_extra_bytes;
    const size_t   capped_pool   = std::min<size_t>(configured_bytes, (size_t) std::min<uint64_t>(max_safe_pool, (uint64_t) SIZE_MAX));
    const size_t   runtime_cap   = std::max<size_t>(floor_pool, (size_t) std::min<uint64_t>(avail_after_reserve, (uint64_t) SIZE_MAX));
    out.effective_cap = std::min<size_t>(capped_pool, runtime_cap);
    out.feasible      = (out.effective_cap >= floor_pool);

    const uint64_t used_host = (uint64_t) WARM_POOL_HOST_RESERVE_BYTES + (uint64_t) out.effective_cap + resident_extra_bytes;
    const uint64_t page_cache_headroom = (mem_available_bytes > used_host) ? (mem_available_bytes - used_host) : 0ULL;
    out.thrashing_warning = (lazy_table_bytes > 0 && lazy_table_bytes > page_cache_headroom);
    return out;
}

// Dynamic warm RAM cap: min(configured_bytes, MemAvailable - reserve)
inline size_t warm_pool_effective_cap_bytes(
        size_t   configured_bytes,
        uint64_t mem_available_bytes,
        size_t   reserve_bytes = WARM_POOL_HOST_RESERVE_BYTES) {
    if (mem_available_bytes == 0) {
        return configured_bytes;
    }
    if (reserve_bytes == WARM_POOL_HOST_RESERVE_BYTES) {
        return warm_pool_compute_budget(configured_bytes, mem_available_bytes, 0).effective_cap;
    }
    const uint64_t runtime_cap = (mem_available_bytes > reserve_bytes)
        ? (mem_available_bytes - reserve_bytes)
        : (mem_available_bytes / 2);
    return (size_t) std::min<uint64_t>(configured_bytes, runtime_cap);
}

struct warm_group_spec {
    size_t  expert_bytes = 0; // sum of w->nb[2] across routed expert projections in group
    size_t  host_bytes   = 0; // total host bytes belonging to this group
    size_t  max_slots    = 0; // upper slot cap (layers * routed_experts); 0 derives host_bytes / expert_bytes
};

struct warm_group_plan {
    size_t  slot_stride = 0; // 4KB-aligned per-group slot stride
    int32_t n_slots     = 0;
    size_t  base_offset = 0; // byte offset inside the single pool_mem allocation
    size_t  pool_bytes  = 0; // (size_t)n_slots * slot_stride
};

// Partition cap_bytes across size groups so that:
//   - no group exceeds 100% of its existing distinct experts (max_slots or host_bytes/expert_bytes);
//     excess capacity above existing experts remains unallocated for OS page cache
//   - a single active group allocates min(cap_bytes/stride, max_slots) at offset 0
//   - multiple groups receive proportional partitions summing to <= cap_bytes
inline std::vector<warm_group_plan> partition_warm_pool_groups(
        const std::vector<warm_group_spec> & specs,
        size_t                               cap_bytes) {
    std::vector<warm_group_plan> plans(specs.size());
    std::vector<size_t> active_indices;
    active_indices.reserve(specs.size());

    auto group_max_slots = [&](size_t idx) -> int32_t {
        size_t limit = specs[idx].max_slots;
        if (limit == 0 && specs[idx].expert_bytes > 0 && specs[idx].host_bytes >= specs[idx].expert_bytes) {
            limit = specs[idx].host_bytes / specs[idx].expert_bytes;
        }
        if (limit == 0) {
            return INT32_MAX;
        }
        return (int32_t) std::min<size_t>(limit, (size_t) INT32_MAX);
    };

    for (size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].expert_bytes > 0) {
            plans[i].slot_stride = (specs[i].expert_bytes + 4095) & ~((size_t)4095);
            active_indices.push_back(i);
        }
    }

    if (active_indices.empty() || cap_bytes == 0) {
        return plans;
    }

    if (active_indices.size() == 1) {
        const size_t idx = active_indices[0];
        const size_t stride = plans[idx].slot_stride;
        const size_t raw_slots = stride > 0 ? (cap_bytes / stride) : 0;
        const int32_t cap_n = group_max_slots(idx);
        plans[idx].n_slots     = (int32_t) std::min<size_t>(raw_slots, (size_t) cap_n);
        plans[idx].base_offset = 0;
        plans[idx].pool_bytes  = (size_t) plans[idx].n_slots * stride;
        return plans;
    }

    // Weight proportionally by host_bytes when available, else equal weight per active group
    std::vector<size_t> weights(specs.size(), 0);
    long double total_weight = 0.0L;
    for (size_t idx : active_indices) {
        weights[idx] = specs[idx].host_bytes > 0 ? specs[idx].host_bytes : plans[idx].slot_stride;
        total_weight += (long double) weights[idx];
    }

    std::vector<size_t> group_budgets(specs.size(), 0);
    size_t used_bytes = 0;
    for (size_t idx : active_indices) {
        const size_t stride = plans[idx].slot_stride;
        const size_t share = (total_weight > 0.0L)
            ? (size_t) std::floor((long double) cap_bytes * ((long double) weights[idx] / total_weight))
            : 0;
        const size_t bounded_share = std::min<size_t>(share, cap_bytes);
        group_budgets[idx] = bounded_share;
        const size_t raw_slots = stride > 0 ? (bounded_share / stride) : 0;
        const size_t max_rem_slots = (stride > 0 && cap_bytes > used_bytes)
            ? ((cap_bytes - used_bytes) / stride)
            : 0;
        const size_t cap_n = (size_t) group_max_slots(idx);
        plans[idx].n_slots = (int32_t) std::min<size_t>(raw_slots, std::min<size_t>(max_rem_slots, cap_n));
        used_bytes += (size_t) plans[idx].n_slots * stride;
    }

    size_t rem_bytes = cap_bytes > used_bytes ? (cap_bytes - used_bytes) : 0;

    // Guarantee at least 1 slot for small groups if capacity and distinct expert count permit
    for (size_t idx : active_indices) {
        if (plans[idx].n_slots == 0 && group_max_slots(idx) >= 1 &&
                plans[idx].slot_stride > 0 && plans[idx].slot_stride <= rem_bytes) {
            plans[idx].n_slots = 1;
            rem_bytes -= plans[idx].slot_stride;
        }
    }

    // Greedily assign leftover rounding bytes to groups with highest unallocated share without
    // exceeding cap_bytes or a group's distinct-expert count
    bool assigned = true;
    while (assigned && rem_bytes > 0) {
        assigned = false;
        size_t best_idx = specs.size();
        size_t best_deficit = 0;
        for (size_t idx : active_indices) {
            const size_t stride = plans[idx].slot_stride;
            if (stride == 0 || stride > rem_bytes || plans[idx].n_slots >= group_max_slots(idx)) {
                continue;
            }
            const size_t alloc = (size_t) plans[idx].n_slots * stride;
            const size_t deficit = group_budgets[idx] > alloc ? (group_budgets[idx] - alloc) : 0;
            if (best_idx == specs.size() || deficit > best_deficit) {
                best_idx = idx;
                best_deficit = deficit;
            }
        }
        if (best_idx < specs.size() && best_deficit > 0) {
            plans[best_idx].n_slots += 1;
            rem_bytes -= plans[best_idx].slot_stride;
            assigned = true;
        }
    }

    size_t cur_offset = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        if (plans[i].n_slots > 0) {
            plans[i].base_offset = cur_offset;
            plans[i].pool_bytes  = (size_t) plans[i].n_slots * plans[i].slot_stride;
            cur_offset += plans[i].pool_bytes;
        } else {
            plans[i].base_offset = 0;
            plans[i].pool_bytes  = 0;
        }
    }
    return plans;
}

} // namespace llama_moe_cache_detail
