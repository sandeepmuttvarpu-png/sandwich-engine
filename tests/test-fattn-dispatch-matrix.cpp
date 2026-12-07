#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr int64_t kDecodeBatch   = 1;
constexpr int64_t kPrefillBatch  = 8;
constexpr int64_t kKvLen         = 512; // multiple of FATTN_KQ_STRIDE (256)
constexpr int     kMaxGqa        = 32;
constexpr size_t  kScratchCtxSz  = 4ULL * 1024ULL * 1024ULL;

struct HeadShape {
    int64_t raw_k;
    int64_t raw_v;
    bool    is_mla;
};

struct BackendDeleter {
    void operator()(ggml_backend_t b) const noexcept {
        if (b != nullptr) {
            ggml_backend_free(b);
        }
    }
};

struct CtxDeleter {
    void operator()(ggml_context * c) const noexcept {
        if (c != nullptr) {
            ggml_free(c);
        }
    }
};

constexpr bool is_turbo_kv(ggml_type t) noexcept {
    return t == GGML_TYPE_TURBO4_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO2_0;
}

// Mirrors src/llama-kv-cache.cpp:236-262 128-alignment padding for turbo KV types.
constexpr int64_t pad_128(int64_t d) noexcept {
    return (d % 128 != 0) ? ((d + 127) / 128) * 128 : d;
}

const char * kernel_name(int k) noexcept {
    switch (k) {
        case 0:   return "NONE";
        case 100: return "VEC";
        case 200: return "TILE";
        case 400: return "MMA_F16";
        case 500: return "MMA_NATIVE";
        default:  return "UNKNOWN";
    }
}

struct DispatchProbeResult {
    int  kernel    = 0;
    int  ncols2    = 0;
    bool supported = false;
};

DispatchProbeResult query_fattn_dispatch(
        ggml_backend_dev_t dev,
        int64_t            eff_k,
        int64_t            eff_v,
        int64_t            gqa,
        int64_t            nb,
        ggml_type          kv_type,
        bool               use_v_view) {
    struct ggml_init_params params = { kScratchCtxSz, nullptr, /*no_alloc=*/true };
    std::unique_ptr<ggml_context, CtxDeleter> ctx(ggml_init(params));

    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, eff_k, nb, gqa, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), kv_type,       eff_k, kKvLen, 1, 1);
    ggml_tensor * v = (use_v_view && eff_v <= eff_k)
        ? ggml_view_4d(ctx.get(), k, eff_v, kKvLen, 1, 1, k->nb[1], k->nb[2], k->nb[3], 0)
        : ggml_new_tensor_4d(ctx.get(), kv_type, eff_v, kKvLen, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, kKvLen, nb, 1, 1);

    ggml_tensor * out = ggml_flash_attn_ext(
        ctx.get(), q, k, v, m, 1.0f / std::sqrt(static_cast<float>(eff_k)), 0.0f, 0.0f);

    DispatchProbeResult res;
    res.kernel    = ggml_backend_cuda_fattn_heuristic_kernel(0, out);
    res.ncols2    = ggml_backend_cuda_fattn_heuristic_ncols2(0, out);
    res.supported = ggml_backend_dev_supports_op(dev, out);
    return res;
}

struct NoneRow {
    int64_t   raw_k;
    int64_t   raw_v;
    int64_t   eff_k;
    int64_t   eff_v;
    bool      is_mla;
    int       gqa;
    ggml_type kv_type;
    int       kernel;
    bool      supported;
};

} // namespace

int main(int argc, char ** argv) {
    bool dump_all_none = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full-none") == 0) {
            dump_all_none = true;
        }
    }

    ggml_backend_load_all();
    std::unique_ptr<ggml_backend, BackendDeleter> backend(ggml_backend_cuda_init(0));
    if (!backend) {
        std::fprintf(stderr, "CUDA backend not available; skipping test-fattn-dispatch-matrix.\n");
        return 0;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());

    constexpr std::array<HeadShape, 16> kShapes = {{
        // 10 Symmetric
        {  64,  64, false },
        {  80,  80, false },
        {  96,  96, false },
        { 112, 112, false },
        { 128, 128, false },
        { 192, 192, false },
        { 256, 256, false },
        { 320, 320, false },
        { 512, 512, false },
        { 576, 576, false },
        // 6 Asymmetric MLA
        { 192, 128, true  },
        { 256, 128, true  },
        { 320, 256, true  },
        { 384, 256, true  },
        { 576, 512, true  },
        { 640, 512, true  },
    }};

    constexpr std::array<ggml_type, 11> kKvTypes = {{
        GGML_TYPE_F32,
        GGML_TYPE_F16,
        GGML_TYPE_BF16,
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0,
        GGML_TYPE_Q5_1,
        GGML_TYPE_Q8_0,
        GGML_TYPE_TURBO4_0,
        GGML_TYPE_TURBO3_0,
        GGML_TYPE_TURBO2_0,
    }};

    constexpr int kExpectedTotal =
        static_cast<int>(kShapes.size()) * kMaxGqa * static_cast<int>(kKvTypes.size());
    static_assert(kExpectedTotal == 5632, "Expected 16 * 32 * 11 = 5632 matrix combinations");

    int total_rows        = 0;
    int count_none        = 0;
    int count_vec         = 0;
    int count_tile        = 0;
    int count_mma_f16     = 0;
    int count_mma_native  = 0;
    int mismatch_support  = 0;
    int mismatch_prefill  = 0;
    int mismatch_vview    = 0;

    std::vector<NoneRow> none_rows;
    none_rows.reserve(2048);

    std::printf("=== CUDA FlashAttention Dispatch-Surface Matrix (CPU Heuristic, No GPU Exec) ===\n");
    std::printf("Probe params: nb=%lld (cross-checked nb=%lld), n_kv=%lld, mask=F16 (non-null)\n",
                static_cast<long long>(kDecodeBatch),
                static_cast<long long>(kPrefillBatch),
                static_cast<long long>(kKvLen));
    std::printf("%-7s %-6s %-4s %-7s | %5s %5s %5s %7s %10s | %5s\n",
                "raw(K,V)", "mla", "pad", "eff(K,V)",
                "NONE", "VEC", "TILE", "MMA_F16", "MMA_NATIVE", "TOTAL");
    std::printf("--------------------------------------------------------------------------------\n");

    for (const HeadShape & s : kShapes) {
        // Track per-shape x unpadded(0)/turbo-padded(1) counts
        struct BucketStats {
            int64_t eff_k      = 0;
            int64_t eff_v      = 0;
            int     n_none     = 0;
            int     n_vec      = 0;
            int     n_tile     = 0;
            int     n_mma_f16  = 0;
            int     n_native   = 0;
            int     total      = 0;
        } buckets[2];

        for (const ggml_type kv : kKvTypes) {
            const bool    turbo = is_turbo_kv(kv);
            const int     bidx  = turbo ? 1 : 0;
            const int64_t eff_k = turbo ? pad_128(s.raw_k) : s.raw_k;
            const int64_t eff_v = (turbo && !s.is_mla) ? pad_128(s.raw_v) : s.raw_v;

            buckets[bidx].eff_k = eff_k;
            buckets[bidx].eff_v = eff_v;

            for (int gqa = 1; gqa <= kMaxGqa; ++gqa) {
                const DispatchProbeResult r = query_fattn_dispatch(
                    dev, eff_k, eff_v, gqa, kDecodeBatch, kv, /*use_v_view=*/false);

                // Invariant 1: heuristic NONE iff dev_supports_op is false
                if ((r.kernel != 0) != r.supported) {
                    ++mismatch_support;
                    std::fprintf(stderr,
                        "MISMATCH heuristic vs dev_supports_op: raw=(%lld,%lld) eff=(%lld,%lld) gqa=%d kv=%s kernel=%d supported=%d\n",
                        static_cast<long long>(s.raw_k), static_cast<long long>(s.raw_v),
                        static_cast<long long>(eff_k), static_cast<long long>(eff_v),
                        gqa, ggml_type_name(kv), r.kernel, static_cast<int>(r.supported));
                }

                // Invariant 2: prefill batch nb=8 preserves supported vs NONE partition
                const DispatchProbeResult r_prefill = query_fattn_dispatch(
                    dev, eff_k, eff_v, gqa, kPrefillBatch, kv, /*use_v_view=*/false);
                if ((r_prefill.kernel == 0) != (r.kernel == 0) ||
                    (r_prefill.supported != r.supported)) {
                    ++mismatch_prefill;
                    std::fprintf(stderr,
                        "MISMATCH decode vs prefill NONE: raw=(%lld,%lld) eff=(%lld,%lld) gqa=%d kv=%s nb1=(%d,%d) nb8=(%d,%d)\n",
                        static_cast<long long>(s.raw_k), static_cast<long long>(s.raw_v),
                        static_cast<long long>(eff_k), static_cast<long long>(eff_v),
                        gqa, ggml_type_name(kv),
                        r.kernel, static_cast<int>(r.supported),
                        r_prefill.kernel, static_cast<int>(r_prefill.supported));
                }

                // Invariant 3: MLA V-view vs standalone V produces identical kernel & support
                if (s.is_mla) {
                    const DispatchProbeResult r_view = query_fattn_dispatch(
                        dev, eff_k, eff_v, gqa, kDecodeBatch, kv, /*use_v_view=*/true);
                    if (r_view.kernel != r.kernel || r_view.supported != r.supported) {
                        ++mismatch_vview;
                        std::fprintf(stderr,
                            "MISMATCH MLA v_view: raw=(%lld,%lld) eff=(%lld,%lld) gqa=%d kv=%s\n",
                            static_cast<long long>(s.raw_k), static_cast<long long>(s.raw_v),
                            static_cast<long long>(eff_k), static_cast<long long>(eff_v),
                            gqa, ggml_type_name(kv));
                    }
                }

                ++total_rows;
                ++buckets[bidx].total;
                switch (r.kernel) {
                    case 0:   ++count_none;       ++buckets[bidx].n_none;    break;
                    case 100: ++count_vec;        ++buckets[bidx].n_vec;     break;
                    case 200: ++count_tile;       ++buckets[bidx].n_tile;    break;
                    case 400: ++count_mma_f16;    ++buckets[bidx].n_mma_f16; break;
                    case 500: ++count_mma_native; ++buckets[bidx].n_native;  break;
                    default:
                        std::fprintf(stderr, "Unexpected kernel id: %d\n", r.kernel);
                        return 1;
                }

                if (r.kernel == 0 || !r.supported) {
                    none_rows.push_back({
                        s.raw_k, s.raw_v, eff_k, eff_v, s.is_mla, gqa, kv, r.kernel, r.supported
                    });
                }
            }
        }

        for (int bidx = 0; bidx < 2; ++bidx) {
            const auto & b = buckets[bidx];
            std::printf("(%3lld,%3lld) %-4s %-3s (%3lld,%3lld) | %5d %5d %5d %7d %10d | %5d\n",
                        static_cast<long long>(s.raw_k), static_cast<long long>(s.raw_v),
                        s.is_mla ? "MLA" : "SYM",
                        bidx == 1 ? "TRB" : "STD",
                        static_cast<long long>(b.eff_k), static_cast<long long>(b.eff_v),
                        b.n_none, b.n_vec, b.n_tile, b.n_mma_f16, b.n_native, b.total);
        }
    }

    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("TOTALS (%d rows): NONE=%d (%s) VEC=%d TILE=%d MMA_F16=%d MMA_NATIVE=%d\n",
                total_rows, count_none, kernel_name(0),
                count_vec, count_tile, count_mma_f16, count_mma_native);
    std::printf("Invariants: support_mismatches=%d prefill_mismatches=%d v_view_mismatches=%d\n",
                mismatch_support, mismatch_prefill, mismatch_vview);

    // Compact grouped NONE summary (still exact: every (raw,eff,kv_group) x gqa enumerated)
    std::printf("\n=== FULL NONE TABLE SUMMARY (%zu rows) ===\n", none_rows.size());
    for (size_t i = 0; i < none_rows.size();) {
        size_t j = i;
        while (j < none_rows.size() &&
               none_rows[j].raw_k   == none_rows[i].raw_k &&
               none_rows[j].raw_v   == none_rows[i].raw_v &&
               none_rows[j].eff_k   == none_rows[i].eff_k &&
               none_rows[j].eff_v   == none_rows[i].eff_v &&
               none_rows[j].kv_type == none_rows[i].kv_type) {
            ++j;
        }
        // Print gqa list concisely as contiguous ranges for this (raw, eff, kv_type)
        const auto & ref = none_rows[i];
        std::printf("NONE raw=(%3lld,%3lld) eff=(%3lld,%3lld) kv=%-8s count=%2zu gqa=",
                    static_cast<long long>(ref.raw_k), static_cast<long long>(ref.raw_v),
                    static_cast<long long>(ref.eff_k), static_cast<long long>(ref.eff_v),
                    ggml_type_name(ref.kv_type), j - i);
        for (size_t k = i; k < j;) {
            size_t r = k;
            while (r + 1 < j && none_rows[r + 1].gqa == none_rows[r].gqa + 1) {
                ++r;
            }
            if (k > i) {
                std::printf(",");
            }
            if (r == k) {
                std::printf("%d", none_rows[k].gqa);
            } else {
                std::printf("%d..%d", none_rows[k].gqa, none_rows[r].gqa);
            }
            k = r + 1;
        }
        std::printf("\n");
        i = j;
    }

    if (dump_all_none) {
        std::printf("\n=== ALL INDIVIDUAL NONE ROWS (%zu) ===\n", none_rows.size());
        for (const auto & r : none_rows) {
            std::printf("raw=(%3lld,%3lld) eff=(%3lld,%3lld) mla=%d gqa=%2d kv=%-8s kernel=%d supported=%d\n",
                        static_cast<long long>(r.raw_k), static_cast<long long>(r.raw_v),
                        static_cast<long long>(r.eff_k), static_cast<long long>(r.eff_v),
                        static_cast<int>(r.is_mla), r.gqa, ggml_type_name(r.kv_type),
                        r.kernel, static_cast<int>(r.supported));
        }
    }

    if (total_rows != kExpectedTotal ||
        (count_none + count_vec + count_tile + count_mma_f16 + count_mma_native) != total_rows ||
        mismatch_support != 0 || mismatch_prefill != 0 || mismatch_vview != 0) {
        return 1;
    }

    std::printf("[PASS] test-fattn-dispatch-matrix (%d configs enumerated, 0 invariant mismatches)\n",
                total_rows);
    return 0;
}
