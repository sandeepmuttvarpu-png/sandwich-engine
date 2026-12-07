#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Step 3 Gate: Dual-Path Regression Test for FlashAttention Role Disambiguation
// Path A: Sparse tile index list (GGML_FATTN_SRC5_ROLE_SPARSE_TILES) -> executes sparse MMA path
// Path B: Multi-sequence kv_rows (GGML_FATTN_SRC5_ROLE_KV_ROWS) -> executes unified gather path
// Path C: Alternating interleaved execution (A -> B -> A -> B ...) verifying zero state bleed

static void fill_f32(float * data, size_t n, float val) {
    for (size_t i = 0; i < n; ++i) {
        data[i] = val;
    }
}

static void fill_random_f32(float * data, size_t n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < n; ++i) {
        data[i] = dist(rng);
    }
}

static void fill_random_f16(ggml_fp16_t * data, size_t n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < n; ++i) {
        data[i] = ggml_fp32_to_fp16(dist(rng));
    }
}

struct PathA_Context {
    ggml_context * ctx = nullptr;
    ggml_tensor  * q   = nullptr;
    ggml_tensor  * k   = nullptr;
    ggml_tensor  * v   = nullptr;
    ggml_tensor  * m   = nullptr;
    ggml_tensor  * r   = nullptr;
    ggml_tensor  * out = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int64_t out_elements = 0;
};

struct PathB_Context {
    ggml_context * ctx = nullptr;
    ggml_tensor  * q   = nullptr;
    ggml_tensor  * k0  = nullptr;
    ggml_tensor  * v0  = nullptr;
    ggml_tensor  * k   = nullptr;
    ggml_tensor  * v   = nullptr;
    ggml_tensor  * m   = nullptr;
    ggml_tensor  * r   = nullptr;
    ggml_tensor  * out = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int64_t out_elements = 0;
};

static PathA_Context create_path_a(ggml_backend_t backend) {
    PathA_Context ctx_a;
    const int64_t hs = 128;
    const int64_t nh = 8;
    const int64_t gqa = 8;
    const int64_t n_q_heads = nh * gqa; // 64
    const int64_t q1 = 1;
    const int64_t n_kv = 3840; // multiple of 256
    const float scale = 1.0f / sqrtf((float)hs);

    struct ggml_init_params params = { 128 * 1024 * 1024, NULL, true };
    ctx_a.ctx = ggml_init(params);

    ctx_a.q = ggml_new_tensor_4d(ctx_a.ctx, GGML_TYPE_F32, hs, q1, n_q_heads, 1);
    ggml_set_name(ctx_a.q, "q_a");

    ctx_a.k = ggml_new_tensor_4d(ctx_a.ctx, GGML_TYPE_F16, hs, n_kv, nh, 1);
    ggml_set_name(ctx_a.k, "k_a");

    ctx_a.v = ggml_new_tensor_4d(ctx_a.ctx, GGML_TYPE_F16, hs, n_kv, nh, 1);
    ggml_set_name(ctx_a.v, "v_a");

    ctx_a.m = ggml_new_tensor_4d(ctx_a.ctx, GGML_TYPE_F16, n_kv, q1, 1, 1);
    ggml_set_name(ctx_a.m, "mask_a");

    ctx_a.r = ggml_new_tensor_2d(ctx_a.ctx, GGML_TYPE_I32, n_kv, 1);
    ggml_set_name(ctx_a.r, "sparse_tiles_a");

    ctx_a.out = ggml_flash_attn_ext_rows(ctx_a.ctx, ctx_a.q, ctx_a.k, ctx_a.v, ctx_a.m, ctx_a.r, scale, 0.0f, 0.0f);
    ggml_set_name(ctx_a.out, "fattn_a");
    ggml_flash_attn_ext_set_src5_role(ctx_a.out, GGML_FATTN_SRC5_ROLE_SPARSE_TILES);
    ggml_prec_set_acc(ctx_a.out, GGML_PREC_F32);

    ctx_a.gf = ggml_new_graph(ctx_a.ctx);
    ggml_build_forward_expand(ctx_a.gf, ctx_a.out);

    ctx_a.buf = ggml_backend_alloc_ctx_tensors(ctx_a.ctx, backend);
    assert(ctx_a.buf != nullptr);

    // Initialize data
    std::vector<int32_t> r_data(n_kv);
    for (int64_t i = 0; i < n_kv; ++i) {
        r_data[i] = (i * 13) % n_kv;
    }
    ggml_backend_tensor_set(ctx_a.r, r_data.data(), 0, ggml_nbytes(ctx_a.r));

    std::vector<ggml_fp16_t> m_data(n_kv);
    for (int64_t i = 0; i < n_kv; ++i) {
        m_data[i] = ggml_fp32_to_fp16(0.0f);
    }
    ggml_backend_tensor_set(ctx_a.m, m_data.data(), 0, ggml_nbytes(ctx_a.m));

    std::vector<float> q_data(hs * q1 * n_q_heads);
    fill_random_f32(q_data.data(), q_data.size(), 101);
    ggml_backend_tensor_set(ctx_a.q, q_data.data(), 0, ggml_nbytes(ctx_a.q));

    std::vector<ggml_fp16_t> kv_data(hs * n_kv * nh);
    fill_random_f16(kv_data.data(), kv_data.size(), 202);
    ggml_backend_tensor_set(ctx_a.k, kv_data.data(), 0, ggml_nbytes(ctx_a.k));
    ggml_backend_tensor_set(ctx_a.v, kv_data.data(), 0, ggml_nbytes(ctx_a.v));

    ctx_a.out_elements = ggml_nelements(ctx_a.out);
    return ctx_a;
}

static PathB_Context create_path_b(ggml_backend_t backend) {
    PathB_Context ctx_b;
    const int64_t hs = 128;
    const int64_t nh = 8;
    const int64_t gqa = 8;
    const int64_t n_q_heads = nh * gqa; // 64
    const int64_t n_cells = 2048;
    const int64_t kv = 512; // multiple of 256
    const int64_t nb = 1;
    const int64_t n_slices = 2;
    const float scale = 1.0f / sqrtf((float)hs);

    struct ggml_init_params params = { 128 * 1024 * 1024, NULL, true };
    ctx_b.ctx = ggml_init(params);

    ctx_b.q = ggml_new_tensor_4d(ctx_b.ctx, GGML_TYPE_F32, hs, nb, n_q_heads, n_slices);
    ggml_set_name(ctx_b.q, "q_b");

    ctx_b.k0 = ggml_new_tensor_3d(ctx_b.ctx, GGML_TYPE_F16, hs, nh, n_cells);
    ctx_b.v0 = ggml_new_tensor_3d(ctx_b.ctx, GGML_TYPE_F16, hs, nh, n_cells);
    ggml_set_name(ctx_b.k0, "k0_b");
    ggml_set_name(ctx_b.v0, "v0_b");

    ctx_b.k = ggml_permute(ctx_b.ctx, ctx_b.k0, 0, 2, 1, 3);
    ctx_b.v = ggml_permute(ctx_b.ctx, ctx_b.v0, 0, 2, 1, 3);

    ctx_b.m = ggml_new_tensor_4d(ctx_b.ctx, GGML_TYPE_F16, kv, nb, 1, n_slices);
    ggml_set_name(ctx_b.m, "mask_b");

    ctx_b.r = ggml_new_tensor_2d(ctx_b.ctx, GGML_TYPE_I32, kv, n_slices);
    ggml_set_name(ctx_b.r, "kv_rows_b");

    ctx_b.out = ggml_flash_attn_ext_rows(ctx_b.ctx, ctx_b.q, ctx_b.k, ctx_b.v, ctx_b.m, ctx_b.r, scale, 0.0f, 0.0f);
    ggml_set_name(ctx_b.out, "fattn_b");
    ggml_flash_attn_ext_set_src5_role(ctx_b.out, GGML_FATTN_SRC5_ROLE_KV_ROWS);
    ggml_prec_set_acc(ctx_b.out, GGML_PREC_F32);

    ctx_b.gf = ggml_new_graph(ctx_b.ctx);
    ggml_build_forward_expand(ctx_b.gf, ctx_b.out);

    ctx_b.buf = ggml_backend_alloc_ctx_tensors(ctx_b.ctx, backend);
    assert(ctx_b.buf != nullptr);

    // Initialize data
    std::vector<int32_t> r_data(kv * n_slices);
    for (int64_t s = 0; s < n_slices; ++s) {
        for (int64_t i = 0; i < kv; ++i) {
            r_data[s * kv + i] = (int32_t)((s * 256 + i) % n_cells);
        }
    }
    ggml_backend_tensor_set(ctx_b.r, r_data.data(), 0, ggml_nbytes(ctx_b.r));

    std::vector<ggml_fp16_t> m_data(kv * nb * n_slices);
    for (size_t i = 0; i < m_data.size(); ++i) {
        m_data[i] = ggml_fp32_to_fp16(0.0f);
    }
    ggml_backend_tensor_set(ctx_b.m, m_data.data(), 0, ggml_nbytes(ctx_b.m));

    std::vector<float> q_data(hs * nb * n_q_heads * n_slices);
    fill_random_f32(q_data.data(), q_data.size(), 303);
    ggml_backend_tensor_set(ctx_b.q, q_data.data(), 0, ggml_nbytes(ctx_b.q));

    std::vector<ggml_fp16_t> kv_data(hs * nh * n_cells);
    fill_random_f16(kv_data.data(), kv_data.size(), 404);
    ggml_backend_tensor_set(ctx_b.k0, kv_data.data(), 0, ggml_nbytes(ctx_b.k0));
    ggml_backend_tensor_set(ctx_b.v0, kv_data.data(), 0, ggml_nbytes(ctx_b.v0));

    ctx_b.out_elements = ggml_nelements(ctx_b.out);
    return ctx_b;
}

static void verify_finite(const std::vector<float> & data, const char * label) {
    size_t nan_count = 0;
    size_t inf_count = 0;
    for (float v : data) {
        if (std::isnan(v)) nan_count++;
        if (std::isinf(v)) inf_count++;
    }
    printf("[%s] Verified %zu output elements: NaNs=%zu, Infs=%zu\n", label, data.size(), nan_count, inf_count);
    assert(nan_count == 0 && "Found NaN in output");
    assert(inf_count == 0 && "Found Inf in output");
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    printf("================================================================================\n");
    printf(" TEST: FlashAttention src[5] Role Disambiguation Dual-Path Regression\n");
    printf(" Path A: Sparse Tiles MMA fast path (GGML_FATTN_SRC5_ROLE_SPARSE_TILES)\n");
    printf(" Path B: Multi-Sequence KV Rows unified gather (GGML_FATTN_SRC5_ROLE_KV_ROWS)\n");
    printf(" Path C: Alternating Interleaved Execution (Zero State Bleed Verification)\n");
    printf("================================================================================\n");

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "CUDA backend not available; skipping test.\n");
        return 0;
    }

    // Path A Standalone Run
    printf("\n[1/3] Executing Path A (Sparse Tile Index List)...\n");
    PathA_Context path_a = create_path_a(backend);
    ggml_backend_graph_compute(backend, path_a.gf);

    std::vector<float> out_a_baseline(path_a.out_elements);
    ggml_backend_tensor_get(path_a.out, out_a_baseline.data(), 0, ggml_nbytes(path_a.out));
    verify_finite(out_a_baseline, "Path A Standalone");

    // Path B Standalone Run
    printf("\n[2/3] Executing Path B (Multi-Sequence KV Rows Unified Gather)...\n");
    PathB_Context path_b = create_path_b(backend);
    ggml_backend_graph_compute(backend, path_b.gf);

    std::vector<float> out_b_baseline(path_b.out_elements);
    ggml_backend_tensor_get(path_b.out, out_b_baseline.data(), 0, ggml_nbytes(path_b.out));
    verify_finite(out_b_baseline, "Path B Standalone");

    // Path C Interleaved Alternating Run (10 cycles: A -> B -> A -> B ...)
    printf("\n[3/3] Executing Path C (Interleaved 10-iteration A/B cycle)...\n");
    const ggml_cuda_fattn_kernel_counts init_counts = ggml_backend_cuda_fattn_kernel_counts();
    const int64_t initial_native_count = ggml_backend_cuda_fattn_native_count();
    if (init_counts.mma_native != initial_native_count) {
        fprintf(stderr, "FAIL: init mma_native mismatch (%ld != %ld)\n",
                (long)init_counts.mma_native, (long)initial_native_count);
        return 1;
    }
    printf("Initial fattn counts: vec=%ld tile=%ld mma_f16=%ld mma_native=%ld\n",
           (long)init_counts.vec, (long)init_counts.tile, (long)init_counts.mma_f16, (long)init_counts.mma_native);

    for (int iter = 0; iter < 10; ++iter) {
        // Step A: Run Path A
        ggml_backend_graph_compute(backend, path_a.gf);
        std::vector<float> out_a_iter(path_a.out_elements);
        ggml_backend_tensor_get(path_a.out, out_a_iter.data(), 0, ggml_nbytes(path_a.out));

        // Step B: Run Path B
        ggml_backend_graph_compute(backend, path_b.gf);
        std::vector<float> out_b_iter(path_b.out_elements);
        ggml_backend_tensor_get(path_b.out, out_b_iter.data(), 0, ggml_nbytes(path_b.out));

        // Verify exact numerical invariance against standalone baselines
        for (size_t i = 0; i < out_a_baseline.size(); ++i) {
            float diff = std::abs(out_a_baseline[i] - out_a_iter[i]);
            (void)diff;
            assert(diff < 1e-5f && "State bleed detected in Path A during interleaved execution!");
        }

        for (size_t i = 0; i < out_b_baseline.size(); ++i) {
            float diff = std::abs(out_b_baseline[i] - out_b_iter[i]);
            (void)diff;
            assert(diff < 1e-5f && "State bleed detected in Path B during interleaved execution!");
        }
    }
    printf("10 interleaved iterations completed with bit-identical outputs (diff < 1e-5).\n");

    const ggml_cuda_fattn_kernel_counts final_counts = ggml_backend_cuda_fattn_kernel_counts();
    const int64_t final_native_count = ggml_backend_cuda_fattn_native_count();
    if (final_counts.mma_native != final_native_count || final_counts.mma_f16 <= init_counts.mma_f16) {
        fprintf(stderr, "FAIL: unexpected final fattn counts (mma_native=%ld vs %ld, mma_f16=%ld vs init %ld)\n",
                (long)final_counts.mma_native, (long)final_native_count,
                (long)final_counts.mma_f16, (long)init_counts.mma_f16);
        return 1;
    }
    printf("Final fattn counts: vec=%ld tile=%ld mma_f16=%ld mma_native=%ld\n",
           (long)final_counts.vec, (long)final_counts.tile, (long)final_counts.mma_f16, (long)final_counts.mma_native);

    // Cleanup
    ggml_backend_buffer_free(path_a.buf);
    ggml_free(path_a.ctx);

    ggml_backend_buffer_free(path_b.buf);
    ggml_free(path_b.ctx);

    // Step 4 Gate: Regression guard for turbo4 padded-head-dim FA dispatch predicate
    {
        struct PaddedCase {
            int64_t hsk;
            int64_t hsv;
            int64_t gqa;
            bool    v_view;
        };
        const PaddedCase cases[] = {
            {640, 512, 20, true},  // 576->640 MLA (GLM-4.7-Flash)
            {256, 128,  8, false}, // 192->256 GQA=8
            {256, 128, 16, false}, // 192->256 GQA=16
            {384, 256, 32, false}, // 320->384 GQA=32 (Mistral Small 4)
        };
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        for (const auto & pc : cases) {
            struct ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,      pc.hsk, 1, pc.gqa, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_TURBO4_0, pc.hsk, 256, 1,    1);
            ggml_tensor * v = pc.v_view
                ? ggml_view_4d(ctx, k, pc.hsv, 256, 1, 1, k->nb[1], k->nb[2], k->nb[3], 0)
                : ggml_new_tensor_4d(ctx, GGML_TYPE_TURBO4_0, pc.hsv, 256, 1, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,      256, 1, 1, 1);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) pc.hsk), 0.0f, 0.0f);
            const int heuristic_kernel = ggml_backend_cuda_fattn_heuristic_kernel(0, out);
            const int ncols2           = ggml_backend_cuda_fattn_heuristic_ncols2(0, out);
            const bool dev_supported   = ggml_backend_dev_supports_op(dev, out);
            printf("[Padded FA Dispatch] (%lld,%lld) gqa=%lld TURBO4_0 -> heuristic_kernel=%d ncols2=%d supported=%d\n",
                   (long long) pc.hsk, (long long) pc.hsv, (long long) pc.gqa,
                   heuristic_kernel, ncols2, (int) dev_supported);
            if (heuristic_kernel == 0 || !dev_supported) {
                fprintf(stderr, "FAIL: padded FA dispatch guard failed for (%lld,%lld) gqa=%lld (kernel=%d supported=%d)\n",
                        (long long) pc.hsk, (long long) pc.hsv, (long long) pc.gqa,
                        heuristic_kernel, (int) dev_supported);
                ggml_free(ctx);
                ggml_backend_free(backend);
                return 1;
            }
            ggml_free(ctx);
        }
        printf("[RESULT] PADDED TURBO4 FA DISPATCH PREDICATE REGRESSION GUARD PASSED (4/4).\n");

        // Part 1b: Existing supported dims kernel + ncols2 invariance matrix (exact 27-config 0-diff assertion)
        struct ExistingDimCase {
            int64_t   hsk;
            int64_t   hsv;
            int64_t   gqa;
            int64_t   nb;
            int64_t   kv;
            ggml_type kv_type;
            bool      v_view;
            int       exp_kernel;
            int       exp_ncols2;
            bool      exp_supported;
        };
        const ExistingDimCase existing_cases[] = {
            { 64,  64,  1, 1, 256, GGML_TYPE_F16,      false, 100,  1, true },
            { 64,  64,  8, 1, 256, GGML_TYPE_F16,      false, 100,  1, true },
            { 64,  64,  8, 8, 256, GGML_TYPE_Q8_0,     false, 400,  8, true },
            { 80,  80,  4, 1, 256, GGML_TYPE_F16,      false, 400,  4, true },
            { 96,  96,  4, 1, 256, GGML_TYPE_F16,      false, 400,  4, true },
            {112, 112,  4, 1, 256, GGML_TYPE_F16,      false, 400,  4, true },
            {128, 128,  1, 1, 256, GGML_TYPE_F16,      false, 200,  1, true },
            {128, 128,  1, 8, 256, GGML_TYPE_TURBO4_0, false, 200,  1, true },
            {128, 128,  8, 1, 256, GGML_TYPE_Q8_0,     false, 100,  1, true },
            {128, 128,  8, 8, 256, GGML_TYPE_F16,      false, 400,  8, true },
            {192, 128,  8, 1, 256, GGML_TYPE_F16,      false, 400,  8, true },
            {192, 128, 16, 1, 256, GGML_TYPE_Q8_0,     false, 400, 16, true },
            {192, 128, 16, 8, 256, GGML_TYPE_F16,      false, 400, 16, true },
            {256, 128,  8, 1, 256, GGML_TYPE_TURBO4_0, false, 400,  8, true },
            {256, 128, 16, 1, 256, GGML_TYPE_TURBO4_0, true,  400, 16, true },
            {256, 256,  1, 1, 256, GGML_TYPE_F16,      false, 100,  1, true },
            {256, 256,  8, 1, 256, GGML_TYPE_TURBO4_0, false, 100,  1, true },
            {320, 256, 32, 1, 256, GGML_TYPE_F16,      false, 400, 32, true },
            {384, 256, 32, 1, 256, GGML_TYPE_TURBO4_0, false, 400, 32, true },
            {512, 512,  4, 1, 256, GGML_TYPE_F16,      false, 400,  4, true },
            {512, 512,  8, 1, 256, GGML_TYPE_Q8_0,     false, 400,  8, true },
            {576, 512,  4, 1, 256, GGML_TYPE_F16,      true,  400,  4, true },
            {576, 512, 16, 1, 256, GGML_TYPE_F16,      true,  400, 16, true },
            {576, 512, 20, 1, 256, GGML_TYPE_Q8_0,     true,  400,  4, true },
            {576, 512, 20, 8, 256, GGML_TYPE_F16,      true,  400,  4, true },
            {640, 512, 20, 1, 256, GGML_TYPE_TURBO4_0, true,  400, 16, true },
            {640, 512, 20, 8, 256, GGML_TYPE_TURBO4_0, true,  400, 16, true },
        };
        int matrix_diffs = 0;
        for (const auto & ec : existing_cases) {
            struct ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ec.hsk, ec.nb, ec.gqa, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, ec.kv_type,   ec.hsk, ec.kv, 1,      1);
            ggml_tensor * v = ec.v_view
                ? ggml_view_4d(ctx, k, ec.hsv, ec.kv, 1, 1, k->nb[1], k->nb[2], k->nb[3], 0)
                : ggml_new_tensor_4d(ctx, ec.kv_type, ec.hsv, ec.kv, 1, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ec.kv, ec.nb, 1, 1);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) ec.hsk), 0.0f, 0.0f);
            const int heuristic_kernel = ggml_backend_cuda_fattn_heuristic_kernel(0, out);
            const int ncols2           = ggml_backend_cuda_fattn_heuristic_ncols2(0, out);
            const bool dev_supported   = ggml_backend_dev_supports_op(dev, out);
            const bool row_match = (heuristic_kernel == ec.exp_kernel && ncols2 == ec.exp_ncols2 && dev_supported == ec.exp_supported);
            printf("[Existing FA Matrix] (%3lld,%3lld) gqa=%2lld nb=%lld kv=%3lld type=%-8s v_view=%d -> kernel=%3d ncols2=%2d supported=%d\n",
                   (long long) ec.hsk, (long long) ec.hsv, (long long) ec.gqa, (long long) ec.nb,
                   (long long) ec.kv, ggml_type_name(ec.kv_type), (int) ec.v_view,
                   heuristic_kernel, ncols2, (int) dev_supported);
            if (!row_match) {
                ++matrix_diffs;
                fprintf(stderr, "FAIL: 27-config matrix diff at (%lld,%lld) gqa=%lld expected=(%d,%d,%d) got=(%d,%d,%d)\n",
                        (long long) ec.hsk, (long long) ec.hsv, (long long) ec.gqa,
                        ec.exp_kernel, ec.exp_ncols2, (int) ec.exp_supported,
                        heuristic_kernel, ncols2, (int) dev_supported);
                ggml_free(ctx);
                ggml_backend_free(backend);
                return 1;
            }
            ggml_free(ctx);
        }
        printf("[RESULT] 27-CONFIG EXISTING FA MATRIX INVARIANCE PASSED (%zu/%zu, %d DIFFS).\n",
               sizeof(existing_cases) / sizeof(existing_cases[0]),
               sizeof(existing_cases) / sizeof(existing_cases[0]), matrix_diffs);

        // Part 2d: Additive gqa_ratio=1 (192/256,128) & non-8-multiple / short-KV (128,128) TILE routing guard
        struct TileGqaCase {
            int64_t   hsk;
            int64_t   hsv;
            int64_t   gqa;
            int64_t   nb;
            int64_t   kv;
            ggml_type kv_type;
            bool      v_view;
            int       expected_kernel;
            int       expected_ncols2;
        };
        const TileGqaCase tile_cases[] = {
            {192, 128, 1,  1, 256, GGML_TYPE_F16,      false, 200,  1},
            {192, 128, 1,  1, 256, GGML_TYPE_F16,      true,  200,  1},
            {192, 128, 1, 16, 256, GGML_TYPE_Q8_0,     true,  200,  1},
            {256, 128, 1,  1, 256, GGML_TYPE_TURBO4_0, true,  200,  1},
            {256, 128, 1, 16, 256, GGML_TYPE_TURBO4_0, false, 200,  1},
            {256, 128, 1,  1, 256, GGML_TYPE_Q8_0,     true,  200,  1},
            {256, 128, 1,  1, 256, GGML_TYPE_F16,      true,  200,  1},
            {192, 128, 4,  1, 256, GGML_TYPE_Q8_0,     true,  200,  4},
            {256, 128, 4,  1, 256, GGML_TYPE_TURBO4_0, true,  200,  4},
            // (128,128) gqa=1 (Supra2.5-65M turbo4 padded 64->128), non-8-multiple GQA, & short-KV TILE routing:
            {128, 128, 1,  1, 256, GGML_TYPE_F16,      false, 200,  1},
            {128, 128, 1,  4, 256, GGML_TYPE_Q8_0,     true,  200,  1},
            {128, 128, 1,  8, 256, GGML_TYPE_TURBO4_0, true,  200,  1},
            {128, 128, 1,  1,  64, GGML_TYPE_TURBO4_0, false, 200,  1},
            {128, 128, 4,  1, 256, GGML_TYPE_F16,      false, 200,  4},
            {128, 128, 4,  4, 256, GGML_TYPE_Q8_0,     true,  200,  4},
            {128, 128, 4,  8, 256, GGML_TYPE_TURBO4_0, true,  200,  4},
            {128, 128, 4,  1,  64, GGML_TYPE_Q8_0,     false, 200,  1}, // short KV -> ncols2=1
            {128, 128, 5,  1, 256, GGML_TYPE_F16,      false, 200,  1}, // prime gqa=5 -> ncols2=1 fallthrough
            {128, 128, 5,  4, 256, GGML_TYPE_Q8_0,     true,  200,  1},
            {128, 128, 5,  8, 256, GGML_TYPE_TURBO4_0, true,  200,  1},
            {128, 128, 3,  1, 256, GGML_TYPE_F16,      false, 200,  1}, // prime gqa=3 -> ncols2=1
            {128, 128, 2,  1, 256, GGML_TYPE_Q8_0,     false, 200,  2},
            // Preserved MMA_F16 regression guards:
            {640, 512, 20, 1, 256, GGML_TYPE_TURBO4_0, true,  400, 16},
            {256, 128,  8, 1, 256, GGML_TYPE_TURBO4_0, false, 400,  8},
            {256, 128, 16, 1, 256, GGML_TYPE_TURBO4_0, false, 400, 16},
            {384, 256, 32, 1, 256, GGML_TYPE_TURBO4_0, false, 400, 32},
        };
        int tile_passed = 0;
        for (const auto & tc : tile_cases) {
            struct ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.hsk, tc.nb, 4 * tc.gqa, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, tc.kv_type,   tc.hsk, tc.kv, 4,          1);
            ggml_tensor * v = tc.v_view
                ? ggml_view_4d(ctx, k, tc.hsv, tc.kv, 4, 1, k->nb[1], k->nb[2], k->nb[3], 0)
                : ggml_new_tensor_4d(ctx, tc.kv_type, tc.hsv, tc.kv, 4, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.kv, tc.nb, 1, 1);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) tc.hsk), 0.0f, 0.0f);
            const int heuristic_kernel = ggml_backend_cuda_fattn_heuristic_kernel(0, out);
            const int ncols2           = ggml_backend_cuda_fattn_heuristic_ncols2(0, out);
            const bool dev_supported   = ggml_backend_dev_supports_op(dev, out);
            printf("[Tile/MMA FA Dispatch] (%3lld,%3lld) gqa=%2lld nb=%2lld type=%-8s v_view=%d -> kernel=%3d (exp=%d) ncols2=%2d (exp=%d) supported=%d\n",
                   (long long) tc.hsk, (long long) tc.hsv, (long long) tc.gqa, (long long) tc.nb,
                   ggml_type_name(tc.kv_type), (int) tc.v_view,
                   heuristic_kernel, tc.expected_kernel, ncols2, tc.expected_ncols2, (int) dev_supported);
            if (!dev_supported || heuristic_kernel != tc.expected_kernel || ncols2 != tc.expected_ncols2) {
                fprintf(stderr, "FAIL: dispatch expectation mismatch!\n");
                ggml_free(ctx);
                ggml_backend_free(backend);
                return 1;
            }
            ++tile_passed;
            ggml_free(ctx);
        }
        printf("[RESULT] GQA=1 TILE ROUTING + PRESERVED MMA_F16 GUARD PASSED (%d/%d).\n",
               tile_passed, (int) (sizeof(tile_cases) / sizeof(tile_cases[0])));

        // Regression guard for case 128 shared-block regression introduced in 421503c49:
        // Commit 421503c49 added `if (V->ne[0] == 128) { if (!gqa_opt_applies || gqa_ratio % 8 != 0) return BEST_FATTN_KERNEL_NONE; }`
        // inside the shared `case 128: case 112: case 256:` switch, silently rejecting hd=128 at gqa=4 (e.g. dolphin) and gqa=5 (Nemotron-3-Nano-4B).
        // Assert hd=128 with gqa=1 (Supra2.5-65M turbo4), gqa=4 (dolphin), and gqa=5 (Nemotron-3-Nano-4B) always reach a CUDA FA kernel (!= BEST_FATTN_KERNEL_NONE).
        const ggml_type kv_types_128[] = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_TURBO4_0 };
        const int64_t gqas_128[] = { 1, 4, 5 };
        int guard128_passed = 0;
        for (int64_t gqa : gqas_128) {
            for (ggml_type kv_t : kv_types_128) {
                struct ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 1, 4 * gqa, 1);
                ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_t,          128, 512, 4, 1);
                ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_t,          128, 512, 4, 1);
                ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 512, 1, 1, 1);
                ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf(128.0f), 0.0f, 0.0f);
                const int heuristic_kernel = ggml_backend_cuda_fattn_heuristic_kernel(0, out);
                const bool dev_supported   = ggml_backend_dev_supports_op(dev, out);
                if (heuristic_kernel == 0 || !dev_supported) {
                    fprintf(stderr, "FAIL: case 128 regression guard (origin 421503c49) failed for gqa=%lld type=%s (kernel=%d supported=%d)\n",
                            (long long) gqa, ggml_type_name(kv_t), heuristic_kernel, (int) dev_supported);
                    ggml_free(ctx);
                    ggml_backend_free(backend);
                    return 1;
                }
                ++guard128_passed;
                ggml_free(ctx);
            }
        }
        printf("[RESULT] CASE 128 (hd=128, gqa={1,4,5}) NON-NONE REGRESSION GUARD PASSED (%d/9).\n", guard128_passed);

        // Part 3: Op-level accuracy + head-independence verification for (128,128) gqa=1 on TILE (ncols2=1) vs CPU F16 reference
        ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend_cpu) {
            fprintf(stderr, "FAIL: CPU backend unavailable for (128,128) gqa=1 reference check.\n");
            ggml_backend_free(backend);
            return 1;
        }
        const ggml_type_traits * turbo4_traits = ggml_get_type_traits(GGML_TYPE_TURBO4_0);
        const ggml_type_traits * q8_0_traits   = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const ggml_type_traits * f16_traits    = ggml_get_type_traits(GGML_TYPE_F16);

        auto eval_case128_gqa1 = [&](ggml_backend_t b, int64_t nhkv, int64_t kv_len, int64_t nb_len,
                                     ggml_type t_kv, bool v_view, bool tree_mask, float scale_val,
                                     const void * q_ptr, const void * k_ptr, const void * v_ptr) -> std::vector<float> {
            const int64_t D = 128;
            ggml_init_params p = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, nb_len, nhkv,   1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, t_kv,          D, kv_len, nhkv,   1);
            ggml_tensor * v = v_view
                ? ggml_view_4d(ctx, k, D, kv_len, nhkv, 1, k->nb[1], k->nb[2], k->nb[3], 0)
                : ggml_new_tensor_4d(ctx, t_kv, D, kv_len, nhkv, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv_len, nb_len, 1, 1);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, scale_val, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
            assert(buf != nullptr);
            ggml_backend_tensor_set(q, q_ptr, 0, ggml_nbytes(q));
            ggml_backend_tensor_set(k, k_ptr, 0, ggml_nbytes(k));
            if (!v_view) {
                ggml_backend_tensor_set(v, v_ptr, 0, ggml_nbytes(v));
            }
            std::vector<ggml_fp16_t> mask_f16(kv_len * nb_len);
            const int64_t prefix = kv_len - nb_len;
            for (int64_t j = 0; j < nb_len; ++j) {
                for (int64_t i = 0; i < kv_len; ++i) {
                    bool allow = false;
                    if (!tree_mask) {
                        allow = (i <= prefix + j);
                    } else if (i < prefix) {
                        allow = true;
                    } else {
                        int64_t cur = j;
                        while (cur >= 0) {
                            if (i == prefix + cur) {
                                allow = true;
                                break;
                            }
                            cur = (cur == 0) ? -1 : (cur - 1) / 2;
                        }
                    }
                    mask_f16[j * kv_len + i] = ggml_fp32_to_fp16(allow ? 0.0f : -INFINITY);
                }
            }
            ggml_backend_tensor_set(m, mask_f16.data(), 0, ggml_nbytes(m));
            ggml_backend_graph_compute(b, gf);
            std::vector<float> res(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        struct Gqa1OpCfg {
            int64_t   nhkv;
            int64_t   kv;
            ggml_type type_kv;
            bool      v_view;
        };
        const Gqa1OpCfg gqa1_cfgs[] = {
            {2, 256, GGML_TYPE_F16,      false},
            {2, 256, GGML_TYPE_F16,      true },
            {2, 256, GGML_TYPE_Q8_0,     false},
            {2, 256, GGML_TYPE_Q8_0,     true },
            {2, 256, GGML_TYPE_TURBO4_0, false},
            {2, 256, GGML_TYPE_TURBO4_0, true },
            {2,  64, GGML_TYPE_TURBO4_0, false},
        };
        const int64_t D128 = 128;
        const float scale128 = 1.0f / sqrtf((float) D128);
        const ggml_cuda_fattn_kernel_counts gqa1_counts_before = ggml_backend_cuda_fattn_kernel_counts();
        int gqa1_op_cases = 0;

        for (const auto & cfg : gqa1_cfgs) {
            const auto * tr = cfg.type_kv == GGML_TYPE_TURBO4_0 ? turbo4_traits
                            : (cfg.type_kv == GGML_TYPE_Q8_0     ? q8_0_traits : f16_traits);
            float case_worst_err = 0.0f;
            for (int64_t nb : {1, 4, 8}) {
                for (bool tree_mask : {false, true}) {
                    std::mt19937 rng(9128 + (uint32_t)(cfg.kv + nb * 13 + (int)cfg.type_kv * 7 + (cfg.v_view ? 17 : 0) + (tree_mask ? 99 : 0)));
                    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

                    std::vector<float> q_data(D128 * nb * cfg.nhkv);
                    std::vector<float> k_src(D128 * cfg.kv * cfg.nhkv);
                    std::vector<float> v_src(D128 * cfg.kv * cfg.nhkv);
                    for (auto & x : q_data) x = dist(rng);
                    for (auto & x : k_src)  x = dist(rng);
                    for (auto & x : v_src)  x = dist(rng);

                    const size_t row_bytes = ggml_row_size(cfg.type_kv, D128);
                    std::vector<uint8_t> k_buf(row_bytes * cfg.kv * cfg.nhkv);
                    std::vector<uint8_t> v_buf(row_bytes * cfg.kv * cfg.nhkv);
                    ggml_quantize_chunk(cfg.type_kv, k_src.data(), k_buf.data(), 0, cfg.kv * cfg.nhkv, D128, nullptr);
                    if (!cfg.v_view) {
                        ggml_quantize_chunk(cfg.type_kv, v_src.data(), v_buf.data(), 0, cfg.kv * cfg.nhkv, D128, nullptr);
                    }

                    std::vector<float> k_deq(D128 * cfg.kv * cfg.nhkv), v_deq(D128 * cfg.kv * cfg.nhkv);
                    tr->to_float(k_buf.data(), k_deq.data(), D128 * cfg.kv * cfg.nhkv);
                    if (!cfg.v_view) {
                        tr->to_float(v_buf.data(), v_deq.data(), D128 * cfg.kv * cfg.nhkv);
                    }
                    std::vector<ggml_fp16_t> k_ref_f16(D128 * cfg.kv * cfg.nhkv);
                    std::vector<ggml_fp16_t> v_ref_f16(D128 * cfg.kv * cfg.nhkv);
                    for (int64_t r = 0; r < cfg.kv * cfg.nhkv; ++r) {
                        for (int64_t d = 0; d < D128; ++d) {
                            k_ref_f16[r * D128 + d] = ggml_fp32_to_fp16(k_deq[r * D128 + d]);
                            v_ref_f16[r * D128 + d] = ggml_fp32_to_fp16(cfg.v_view ? k_deq[r * D128 + d] : v_deq[r * D128 + d]);
                        }
                    }

                    const std::vector<float> out_gpu = eval_case128_gqa1(
                        backend, cfg.nhkv, cfg.kv, nb, cfg.type_kv, cfg.v_view, tree_mask, scale128,
                        q_data.data(), k_buf.data(), cfg.v_view ? nullptr : v_buf.data());
                    const std::vector<float> out_ref = eval_case128_gqa1(
                        backend_cpu, cfg.nhkv, cfg.kv, nb, GGML_TYPE_F16, false, tree_mask, scale128,
                        q_data.data(), k_ref_f16.data(), v_ref_f16.data());

                    float max_err = 0.0f;
                    for (size_t i = 0; i < out_gpu.size(); ++i) {
                        max_err = std::max(max_err, std::abs(out_gpu[i] - out_ref[i]));
                    }
                    case_worst_err = std::max(case_worst_err, max_err);
                    if (!std::isfinite(max_err) || max_err > 2e-3f) {
                        fprintf(stderr, "FAIL: case128 gqa=1 (128,128) kv=%lld nb=%lld type=%s v_view=%d mask=%s max_err=%g\n",
                                (long long)cfg.kv, (long long)nb, ggml_type_name(cfg.type_kv),
                                (int)cfg.v_view, tree_mask ? "tree" : "causal", max_err);
                        ggml_backend_free(backend_cpu);
                        ggml_backend_free(backend);
                        return 1;
                    }
                    ++gqa1_op_cases;
                }
            }
            printf("  [case128_gqa1_tile] (128,128) gqa=1 kv=%3lld type=%-8s v_view=%d nb={1,4,8} mask={causal,tree} max_abs_err=%.6g (PASS)\n",
                   (long long)cfg.kv, ggml_type_name(cfg.type_kv), (int)cfg.v_view, case_worst_err);
        }

        // Distinct per-head K/V head-independence check for gqa=1 across {F16, Q8_0, TURBO4_0}
        for (ggml_type kv_t : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_TURBO4_0}) {
            const auto * tr = kv_t == GGML_TYPE_TURBO4_0 ? turbo4_traits
                            : (kv_t == GGML_TYPE_Q8_0     ? q8_0_traits : f16_traits);
            const int64_t nhkv = 4;
            const int64_t kv_s = 256;
            for (int64_t nb : {1, 8}) {
                std::vector<float> q_data(D128 * nb * nhkv, 0.0f);
                std::vector<float> k_src(D128 * kv_s * nhkv, 0.0f);
                std::vector<float> v_src(D128 * kv_s * nhkv, 0.0f);
                for (int64_t hk = 0; hk < nhkv; ++hk) {
                    for (int64_t b = 0; b < nb; ++b) {
                        const int64_t qr = (hk * nb + b) * D128;
                        for (int64_t d = 0; d < 8; ++d) {
                            q_data[qr + ((hk * 16 + d) % D128)] = (hk % 2 == 0 ? 1.0f : -1.0f) * (1.0f + 0.2f * (float)hk);
                        }
                    }
                    const float head_vals[4] = { 0.85f, -0.85f, 0.25f, -0.25f };
                    for (int64_t r = 0; r < kv_s; ++r) {
                        const int64_t kr = (hk * kv_s + r) * D128;
                        const float head_val = head_vals[hk];
                        for (int64_t d = 0; d < D128; ++d) {
                            k_src[kr + d] = 0.35f * std::sin(0.17f * (float)r + 0.31f * (float)d + 1.1f * (float)hk);
                            v_src[kr + d] = head_val * (d < 64 ? 1.0f : 0.4f) + 0.05f * (float)(hk + 1) * std::cos(0.2f * (float)d);
                        }
                    }
                }

                const size_t row_bytes = ggml_row_size(kv_t, D128);
                std::vector<uint8_t> k_buf(row_bytes * kv_s * nhkv);
                std::vector<uint8_t> v_buf(row_bytes * kv_s * nhkv);
                ggml_quantize_chunk(kv_t, k_src.data(), k_buf.data(), 0, kv_s * nhkv, D128, nullptr);
                ggml_quantize_chunk(kv_t, v_src.data(), v_buf.data(), 0, kv_s * nhkv, D128, nullptr);
                std::vector<float> k_deq(D128 * kv_s * nhkv), v_deq(D128 * kv_s * nhkv);
                tr->to_float(k_buf.data(), k_deq.data(), D128 * kv_s * nhkv);
                tr->to_float(v_buf.data(), v_deq.data(), D128 * kv_s * nhkv);
                std::vector<ggml_fp16_t> k_ref_f16(D128 * kv_s * nhkv), v_ref_f16(D128 * kv_s * nhkv);
                for (int64_t i = 0; i < D128 * kv_s * nhkv; ++i) {
                    k_ref_f16[i] = ggml_fp32_to_fp16(k_deq[i]);
                    v_ref_f16[i] = ggml_fp32_to_fp16(v_deq[i]);
                }

                const std::vector<float> out_gpu = eval_case128_gqa1(
                    backend, nhkv, kv_s, nb, kv_t, false, false, scale128,
                    q_data.data(), k_buf.data(), v_buf.data());
                const std::vector<float> out_ref = eval_case128_gqa1(
                    backend_cpu, nhkv, kv_s, nb, GGML_TYPE_F16, false, false, scale128,
                    q_data.data(), k_ref_f16.data(), v_ref_f16.data());

                float max_err = 0.0f;
                for (size_t i = 0; i < out_gpu.size(); ++i) {
                    max_err = std::max(max_err, std::abs(out_gpu[i] - out_ref[i]));
                }
                float min_kv_head_diff = 1e9f;
                for (int64_t b = 0; b < nb; ++b) {
                    for (int64_t h0 = 0; h0 < nhkv; ++h0) {
                        for (int64_t h1 = h0 + 1; h1 < nhkv; ++h1) {
                            float dmax = 0.0f;
                            for (int64_t d = 0; d < D128; ++d) {
                                dmax = std::max(dmax, std::abs(out_gpu[(b * nhkv + h1) * D128 + d] - out_gpu[(b * nhkv + h0) * D128 + d]));
                            }
                            min_kv_head_diff = std::min(min_kv_head_diff, dmax);
                        }
                    }
                }
                if (!std::isfinite(max_err) || max_err > 1.5e-2f || min_kv_head_diff < 0.25f) {
                    fprintf(stderr, "FAIL: case128_gqa1_head_indep type=%s nb=%lld max_err=%g min_kv_head_diff=%g\n",
                            ggml_type_name(kv_t), (long long)nb, max_err, min_kv_head_diff);
                    ggml_backend_free(backend_cpu);
                    ggml_backend_free(backend);
                    return 1;
                }
                printf("  [case128_gqa1_head_indep] (128,128) gqa=1 type=%-8s nb=%lld -> max_abs_err=%.6g min_kv_head_diff=%.6g (PASS)\n",
                       ggml_type_name(kv_t), (long long)nb, max_err, min_kv_head_diff);
            }
        }
        const ggml_cuda_fattn_kernel_counts gqa1_counts_after = ggml_backend_cuda_fattn_kernel_counts();
        if (gqa1_counts_after.tile <= gqa1_counts_before.tile) {
            fprintf(stderr, "FAIL: (128,128) gqa=1 op tests did not increment TILE counter (%ld -> %ld)\n",
                    (long)gqa1_counts_before.tile, (long)gqa1_counts_after.tile);
            ggml_backend_free(backend_cpu);
            ggml_backend_free(backend);
            return 1;
        }
        printf("[RESULT] CASE 128 (hd=128, gqa=1) OP ACCURACY + HEAD-INDEP PASSED (%d op cases + 6 head-indep, TILE calls +%ld).\n",
               gqa1_op_cases, (long)(gqa1_counts_after.tile - gqa1_counts_before.tile));
        ggml_backend_free(backend_cpu);
    }

    ggml_backend_free(backend);

    printf("\n[RESULT] ALL 3 PATHS (A, B, C) PASSED ZERO-STATE-BLEED REGRESSION GATE.\n");
    return 0;
}
