// Axis 8: Multimodal surface instrument (test-multimodal-surface)
//
// Minimal, portable, weight-free foundation for verifying:
//   1. Image preprocessing produces well-formed, finite, non-zero patch-aligned tensors
//      across core mtmd_image_preprocessor families + mtmd_bitmap C API round-trip.
//   2. mmproj loader path succeeds with no_alloc=true (descriptors only, no weight I/O)
//      and fails cleanly on a non-existent path.
//   3. Vision computation graph builds cleanly inside fork() isolation with synthetic
//      image inputs (no real weights needed).
//
// When no mmproj GGUF is available (no --mmproj and SANDWICH_MODEL_ROOT unset/empty),
// Part 1 still runs and the process exits with code 77 (CTest SKIP_RETURN_CODE).

#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-graph.h"
#include "mtmd-image.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#define HAS_FORK 1
#else
#define HAS_FORK 0
#endif

namespace fs = std::filesystem;

static int g_assertions = 0;
static int g_failures   = 0;

static void check(bool cond, const std::string & label, const std::string & detail = "") {
    ++g_assertions;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s%s%s\n", label.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    }
}

// Deterministic pseudo-random RGB image (matches test-mtmd-impl.cpp pattern).
static mtmd_image_u8 make_synthetic_image(int width, int height) {
    mtmd_image_u8 img;
    img.set_size({ width, height }, false);
    uint32_t s = 1337u;
    auto next = [&s]() -> uint8_t {
        s = s * 1103515245u + 12345u;
        return static_cast<uint8_t>((s >> 16) & 0xFFu);
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            img.set_pixel(x, y, { next(), next(), next() });
        }
    }
    return img;
}

static mtmd_image_f32 make_synthetic_f32(int width, int height) {
    mtmd_image_u8 u8 = make_synthetic_image(width, height);
    mtmd_image_f32 f32;
    f32.from_u8(u8);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    f32.normalize(mean, stdv);
    return f32;
}

static void verify_preproc_output(const std::string & name,
                                  const mtmd_image_preproc_out & out,
                                  int patch_size) {
    check(!out.entries.empty(), name + " non-empty entries");
    if (out.entries.empty()) {
        return;
    }
    for (size_t i = 0; i < out.entries.size(); ++i) {
        const auto & e = out.entries[i];
        const std::string pfx = name + "[" + std::to_string(i) + "]";
        check(!e.is_placeholder(), pfx + " not placeholder");
        check(e.nx() > 0 && e.ny() > 0, pfx + " positive dims",
              std::to_string(e.nx()) + "x" + std::to_string(e.ny()));
        check(e.nx() % patch_size == 0 && e.ny() % patch_size == 0,
              pfx + " patch-aligned dims",
              std::to_string(e.nx()) + "x" + std::to_string(e.ny()) + " % " + std::to_string(patch_size));

        const auto & buf = e.get_ro_buf();
        const size_t expected_elems = static_cast<size_t>(e.nx()) * static_cast<size_t>(e.ny()) * 3;
        check(buf.size() == expected_elems, pfx + " F32 RGB element count",
              std::to_string(buf.size()) + " vs " + std::to_string(expected_elems));

        bool all_finite = true;
        double sum_sq = 0.0;
        for (float v : buf) {
            if (!std::isfinite(v)) {
                all_finite = false;
                break;
            }
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        check(all_finite, pfx + " all finite floats");
        check(sum_sq > 0.0, pfx + " non-zero energy");
    }
}

static void run_part_a_preprocessing() {
    std::printf("Part A: Weight-free image preprocessing & C API checks\n");

    const mtmd_image_u8 img_sq   = make_synthetic_image(224, 224);
    const mtmd_image_u8 img_rect = make_synthetic_image(448, 280);

    // 1. fixed_size
    {
        mtmd_model m;
        m.hparams.patch_size = 14;
        m.hparams.image_size = 224;
        m.hparams.n_merge    = 1;
        m.hparams.image_mean[0] = m.hparams.image_mean[1] = m.hparams.image_mean[2] = 0.5f;
        m.hparams.image_std[0]  = m.hparams.image_std[1]  = m.hparams.image_std[2]  = 0.5f;
        mtmd_image_preprocessor_fixed_size pre(&m);
        verify_preproc_output("fixed_size/224x224", pre.preprocess(img_sq), m.hparams.patch_size);
        verify_preproc_output("fixed_size/448x280", pre.preprocess(img_rect), m.hparams.patch_size);
    }

    // 2. longest_edge
    {
        mtmd_model m;
        m.hparams.patch_size = 14;
        m.hparams.n_merge    = 2;
        m.hparams.image_longest_edge = 1540;
        m.hparams.image_mean[0] = m.hparams.image_mean[1] = m.hparams.image_mean[2] = 0.5f;
        m.hparams.image_std[0]  = m.hparams.image_std[1]  = m.hparams.image_std[2]  = 0.5f;
        mtmd_image_preprocessor_longest_edge pre(&m);
        verify_preproc_output("longest_edge/448x280", pre.preprocess(img_rect), m.hparams.patch_size);
    }

    // 3. dyn_size
    {
        mtmd_hparams hp;
        hp.patch_size = 16;
        hp.n_merge    = 2;
        hp.image_round_half_even = true;
        hp.set_limit_image_tokens(8, 1024);
        hp.image_mean[0] = hp.image_mean[1] = hp.image_mean[2] = 0.5f;
        hp.image_std[0]  = hp.image_std[1]  = hp.image_std[2]  = 0.5f;
        mtmd_image_preprocessor_dyn_size pre(hp);
        verify_preproc_output("dyn_size/448x280", pre.preprocess(img_rect), hp.patch_size);
    }

    // 4. qwen3vl
    {
        mtmd_hparams hp;
        hp.patch_size = 16;
        hp.n_merge    = 2;
        hp.image_round_half_even = true;
        hp.set_limit_image_tokens(8, 1024);
        hp.image_mean[0] = hp.image_mean[1] = hp.image_mean[2] = 0.5f;
        hp.image_std[0]  = hp.image_std[1]  = hp.image_std[2]  = 0.5f;
        mtmd_image_preprocessor_qwen3vl pre(hp);
        verify_preproc_output("qwen3vl/448x280", pre.preprocess(img_rect), hp.patch_size);
    }

    // 5. mtmd_bitmap C API round-trip
    {
        const uint32_t w = 32, h = 24;
        std::vector<unsigned char> rgb(w * h * 3);
        for (size_t i = 0; i < rgb.size(); ++i) {
            rgb[i] = static_cast<unsigned char>((i * 37u + 13u) & 0xFFu);
        }
        mtmd_bitmap * bm = mtmd_bitmap_init(w, h, rgb.data());
        check(bm != nullptr, "mtmd_bitmap_init non-null");
        if (bm) {
            check(mtmd_bitmap_get_nx(bm) == w, "mtmd_bitmap_get_nx");
            check(mtmd_bitmap_get_ny(bm) == h, "mtmd_bitmap_get_ny");
            check(mtmd_bitmap_get_n_bytes(bm) == rgb.size(), "mtmd_bitmap_get_n_bytes");
            const unsigned char * out_data = mtmd_bitmap_get_data(bm);
            check(out_data != nullptr && std::memcmp(out_data, rgb.data(), rgb.size()) == 0,
                  "mtmd_bitmap_get_data matches input");
            mtmd_bitmap_free(bm);
        }
    }

    // 6. Negative loader path check
    {
        bool threw = false;
        try {
            mtmd_model_get_caps("/nonexistent/path/to/missing-mmproj.gguf");
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "mtmd_model_get_caps rejects missing file");
    }

    std::printf("  Part A complete: assertions=%d failures=%d\n", g_assertions, g_failures);
}

struct expected_gap {
    const char * key;
    const char * severity;
    const char * reason;
};

static const expected_gap k_expected_gaps[] = {
    { "Inkling-2-Mini-GSQ-RCO-GGUF/mmproj-Inkling-2-Mini-BF16.gguf", "LIVE-BUG",
      "load_hparams: unknown projector type: inkling2v" },
};

static const expected_gap * find_expected_gap(const std::string & key) {
    for (const auto & g : k_expected_gaps) {
        if (key == g.key) {
            return &g;
        }
    }
    return nullptr;
}

static bool g_all_expected_checked = false;

static void check_with_gap(bool cond, const std::string & label, const std::string & key,
                           const std::string & detail, int & expected_fails,
                           std::vector<std::string> & matched_gaps) {
    ++g_assertions;
    if (cond) {
        return;
    }
    if (const auto * gap = find_expected_gap(key)) {
        ++expected_fails;
        if (std::find(matched_gaps.begin(), matched_gaps.end(), key) == matched_gaps.end()) {
            matched_gaps.push_back(key);
        }
        std::printf("  [EXPECTED-FAIL | %s] %s: %s\n", gap->severity, key.c_str(),
                    detail.empty() ? gap->reason : detail.c_str());
        return;
    }
    ++g_failures;
    std::fprintf(stderr, "  [FAIL] %s%s%s\n", label.c_str(), detail.empty() ? "" : ": ", detail.c_str());
}

struct graph_probe_result {
    bool ok = false;
    int signal = 0;
    int n_nodes = 0;
    int graph_cap = 0;
    int64_t out_ne0 = 0;
    int64_t out_ne1 = 0;
    int img_w = 0;
    int img_h = 0;
    std::string error;
};

static mtmd_image_size pick_probe_image_size(const mtmd_hparams & hp) {
    const int p = std::max(1, hp.patch_size);
    const int m = std::max(1, hp.n_merge);
    if (hp.image_size > 0 && hp.image_size % p == 0) {
        return { hp.image_size, hp.image_size };
    }
    // Small, patch+merge-aligned synthetic resolution (e.g. 112x112 or 128x128).
    const int side = p * m * 4;
    return { side, side };
}

static graph_probe_result probe_vision_graph_forked(const mtmd_model & model) {
    graph_probe_result res;
    const mtmd_image_size sz = pick_probe_image_size(model.hparams);
    res.img_w = sz.width;
    res.img_h = sz.height;

    auto run_probe = [&]() -> int {
        mtmd_subctx_params sctx_params;
        sctx_params.device = nullptr; // CPU, weight-free
        sctx_params.threadpool = nullptr;
        sctx_params.flash_attn_type = MTMD_FLASH_ATTN_TYPE_AUTO;
        sctx_params.warmup = false;
        sctx_params.cb_eval = nullptr;
        sctx_params.cb_eval_user_data = nullptr;

        mtmd_subcontext subctx(model, sctx_params);

        mtmd_image_f32_batch batch;
        batch.entries.push_back(make_synthetic_f32(sz.width, sz.height));

        auto builder = mtmd_get_graph_builder(&subctx, batch);
        if (!builder) {
            res.error = "mtmd_get_graph_builder returned nullptr";
            return 1;
        }
        ggml_cgraph * gf = builder->build();
        if (!gf) {
            res.error = "builder->build() returned nullptr";
            return 2;
        }
        res.n_nodes = ggml_graph_n_nodes(gf);
        res.graph_cap = ggml_graph_size(gf);
        if (res.n_nodes <= 0) {
            res.error = "graph has 0 nodes";
            return 3;
        }
        for (int i = 0; i < res.n_nodes; ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (!node || node->op < 0 || node->op >= GGML_OP_COUNT) {
                res.error = "invalid node/op at index " + std::to_string(i);
                return 4;
            }
        }
        ggml_tensor * out = ggml_graph_node(gf, -1);
        if (!out || out->ne[0] <= 0 || out->ne[1] <= 0) {
            res.error = "invalid output tensor shape";
            return 5;
        }
        res.out_ne0 = out->ne[0];
        res.out_ne1 = out->ne[1];
        res.ok = true;
        return 0;
    };

#if HAS_FORK
    int fds[2];
    if (pipe(fds) != 0) {
        res.error = "pipe() failed";
        return res;
    }
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        res.error = "fork() failed";
        return res;
    }
    if (pid == 0) {
        close(fds[0]);
        int rc = 10;
        try {
            rc = run_probe();
        } catch (const std::exception & e) {
            res.error = e.what();
            rc = 9;
        }
        char buf[512];
        int n = std::snprintf(buf, sizeof(buf), "%d %d %d %lld %lld %s",
                              res.ok ? 1 : 0, res.n_nodes, res.graph_cap,
                              static_cast<long long>(res.out_ne0),
                              static_cast<long long>(res.out_ne1),
                              res.error.c_str());
        if (n > 0) {
            const ssize_t ignored = write(fds[1], buf, static_cast<size_t>(std::min<int>(n, sizeof(buf) - 1)));
            (void) ignored;
        }
        close(fds[1]);
        _exit(rc);
    }
    close(fds[1]);
    char buf[512] = {};
    const ssize_t n = read(fds[0], buf, sizeof(buf) - 1);
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);

    if (WIFSIGNALED(status)) {
        res.signal = WTERMSIG(status);
        res.error = "CHILD_SIGNAL " + std::to_string(res.signal);
        res.ok = false;
        return res;
    }
    if (n > 0) {
        int ok_int = 0;
        long long ne0 = 0, ne1 = 0;
        std::istringstream iss(std::string(buf, static_cast<size_t>(n)));
        iss >> ok_int >> res.n_nodes >> res.graph_cap >> ne0 >> ne1;
        std::string rest;
        std::getline(iss, rest);
        if (!rest.empty() && rest[0] == ' ') {
            rest.erase(0, 1);
        }
        res.ok = (ok_int != 0) && WIFEXITED(status) && (WEXITSTATUS(status) == 0);
        res.out_ne0 = ne0;
        res.out_ne1 = ne1;
        if (!rest.empty()) {
            res.error = rest;
        }
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        res.error = "child exited with status " + std::to_string(WEXITSTATUS(status));
    }
#else
    try {
        run_probe();
    } catch (const std::exception & e) {
        res.error = e.what();
        res.ok = false;
    }
#endif
    return res;
}

static std::vector<std::string> discover_mmproj_files(const std::string & root) {
    std::vector<std::string> out;
    if (root.empty() || !fs::exists(root)) {
        return out;
    }
    std::error_code ec;
    for (const auto & entry : fs::recursive_directory_iterator(root, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.find("mmproj") != std::string::npos && entry.path().extension() == ".gguf") {
            out.push_back(entry.path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

int main(int argc, char ** argv) {
    std::vector<std::string> mmproj_paths;
    std::string model_root;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mmproj" && i + 1 < argc) {
            mmproj_paths.push_back(argv[++i]);
        } else if (arg == "--model-root" && i + 1 < argc) {
            model_root = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: %s [--mmproj <path>]... [--model-root <dir>]\n", argv[0]);
            return 0;
        }
    }

    if (mmproj_paths.empty()) {
        if (model_root.empty()) {
            if (const char * env_root = std::getenv("SANDWICH_MODEL_ROOT")) {
                model_root = env_root;
            }
        }
        mmproj_paths = discover_mmproj_files(model_root);
    }

    ggml_backend_load_all();

    // Part A always runs (weight-free, portable).
    run_part_a_preprocessing();

    if (mmproj_paths.empty()) {
        std::printf("Part B: [SKIP] no mmproj GGUF found (set SANDWICH_MODEL_ROOT or pass --mmproj); exiting 77\n");
        return g_failures == 0 ? 77 : 1;
    }

    std::printf("Part B: mmproj loader (no_alloc=true) + fork-isolated vision graph verification (%zu file(s))\n",
                mmproj_paths.size());

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu_dev != nullptr, "CPU backend device available");
    if (!cpu_dev) {
        return 1;
    }
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);

    int passed_models = 0;
    int expected_fails = 0;
    int failed_models = 0;
    std::vector<std::string> matched_gaps;
    std::vector<std::string> seen_models;
    (void) g_all_expected_checked;

    for (const auto & path : mmproj_paths) {
        const std::string short_name = fs::path(path).parent_path().filename().string() + "/" +
                                       fs::path(path).filename().string();
        seen_models.push_back(short_name);
        try {
            const mtmd_model_caps caps = mtmd_model_get_caps(path.c_str());
            check(caps.has_vision || caps.has_audio || caps.has_gen_audio,
                  short_name + " caps non-empty");

            mtmd_model_params mp;
            mp.no_alloc = true; // descriptors only, no weight I/O
            mtmd_models models = mtmd_model_load(path.c_str(), mp, cpu_buft);

            if (!models.v) {
                std::printf("  [SKIP] %-55s (no vision encoder)\n", short_name.c_str());
                continue;
            }

            const mtmd_model & v = *models.v;
            const auto & hp = v.hparams;
            check(v.n_mmproj_embd() > 0, short_name + " n_mmproj_embd > 0");
            check(hp.patch_size > 0, short_name + " patch_size > 0");
            check(hp.n_embd > 0, short_name + " n_embd > 0");
            check(hp.n_head > 0, short_name + " n_head > 0");
            check(hp.n_layer > 0, short_name + " n_layer > 0");

            const graph_probe_result gr = probe_vision_graph_forked(v);
            check_with_gap(gr.ok, short_name + " vision graph build", short_name, gr.error,
                           expected_fails, matched_gaps);

            if (gr.ok) {
                ++passed_models;
                std::printf("  [PASS] %-55s L=%-2d E=%-4d out_E=%-4d p=%-2d img=%dx%d nodes=%-4d cap=%-4d out=[%lld,%lld]\n",
                            short_name.c_str(), hp.n_layer, hp.n_embd, v.n_mmproj_embd(),
                            hp.patch_size, gr.img_w, gr.img_h, gr.n_nodes, gr.graph_cap,
                            static_cast<long long>(gr.out_ne0), static_cast<long long>(gr.out_ne1));
            } else if (!find_expected_gap(short_name)) {
                ++failed_models;
                std::printf("  [FAIL] %-55s %s\n", short_name.c_str(), gr.error.c_str());
            }
        } catch (const std::exception & e) {
            const bool is_expected = (find_expected_gap(short_name) != nullptr);
            check_with_gap(false, short_name + " load exception", short_name, e.what(),
                           expected_fails, matched_gaps);
            if (!is_expected) {
                ++failed_models;
                std::printf("  [FAIL] %-55s exception: %s\n", short_name.c_str(), e.what());
            }
        }
    }

    int stale_gaps = 0;
    for (const auto & g : k_expected_gaps) {
        const bool present = std::find(seen_models.begin(), seen_models.end(), g.key) != seen_models.end();
        const bool matched = std::find(matched_gaps.begin(), matched_gaps.end(), g.key) != matched_gaps.end();
        if (present && !matched) {
            ++stale_gaps;
            std::fprintf(stderr, "  [STALE-GAP] %s now passes — remove from k_expected_gaps\n", g.key);
        }
    }

    std::printf("\nMultimodal Surface Summary: models=%zu passed=%d expected_fail=%d failed=%d stale_gaps=%d assertions=%d failures=%d\n",
                mmproj_paths.size(), passed_models, expected_fails, failed_models, stale_gaps, g_assertions, g_failures);

    return (g_failures == 0 && failed_models == 0 && stale_gaps == 0) ? 0 : 1;
}
