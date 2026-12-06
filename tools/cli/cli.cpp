#include "arg.h"
#include "common.h"
#include "hardware_profiler.hpp"
#include "log.h"
#include "roofline_predictor.hpp"
#include "runtime_memory_cache.hpp"

#include "cli-context.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <signal.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void signal_handler(int) {
    if (cli_context::interrupted().load()) {
        // second Ctrl+C - exit immediately
        // make sure to clear colors before exiting (not using LOG or console.cpp here to avoid deadlock)
        fprintf(stdout, "\033[0m\n");
        fflush(stdout);
        std::exit(130);
    }
    cli_context::interrupted().store(true);
}
#endif

// satisfies -Wmissing-declarations
int llama_cli(int argc, char ** argv);

int llama_cli(int argc, char ** argv) {
    common_params params;

    params.verbosity = LOG_LEVEL_ERROR; // by default, less verbose logs

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    cli_context ctx_cli(params);

#ifdef GGML_USE_CUDA
    size_t   pre_load_free_b  = 0;
    size_t   pre_load_total_b = 0;
    if (ggml_backend_cuda_get_device_count() > 0) {
        ggml_backend_cuda_get_device_memory(0, &pre_load_free_b, &pre_load_total_b);
    }
#endif

    const bool init_ok = ctx_cli.init();
#ifdef GGML_USE_CUDA
    size_t   post_load_free_b  = 0;
    size_t   post_load_total_b = 0;
    uint64_t post_load_alloc_b = ggml_backend_cuda_get_cur_allocated_bytes(0);
    if (init_ok && ggml_backend_cuda_get_device_count() > 0) {
        ggml_backend_cuda_get_device_memory(0, &post_load_free_b, &post_load_total_b);
    }
#endif
    auto print_peak_vram_once = [&]() {
#ifdef GGML_USE_CUDA
        const uint64_t peak_b      = ggml_backend_cuda_get_peak_allocated_bytes(0);
        const uint64_t cur_b       = ggml_backend_cuda_get_cur_allocated_bytes(0);
        const uint64_t post_used_b = (post_load_total_b > post_load_free_b) ? (post_load_total_b - post_load_free_b) : 0;
        if (peak_b > 0 || post_used_b > 0) {
            fprintf(stderr,
                    "[PEAK_VRAM] device=0 allocator_peak=%llu B (%.2f MiB) allocator_post_load=%llu B (%.2f MiB) allocator_exit=%llu B (%.2f MiB) post_load_cudaMemGetInfo_used=%llu B (%.2f MiB)\n",
                    (unsigned long long) peak_b, peak_b / (1024.0 * 1024.0),
                    (unsigned long long) post_load_alloc_b, post_load_alloc_b / (1024.0 * 1024.0),
                    (unsigned long long) cur_b, cur_b / (1024.0 * 1024.0),
                    (unsigned long long) post_used_b, post_used_b / (1024.0 * 1024.0));
        }
#endif
    };

    if (!init_ok) {
        print_peak_vram_once();
        return 1;
    }

    const int res = ctx_cli.run();
#ifdef GGML_USE_CUDA
    if (getenv("SANDWICH_LOG_FATTN_COUNT") != nullptr) {
        const ggml_cuda_fattn_kernel_counts fc = ggml_backend_cuda_fattn_kernel_counts();
        fprintf(stderr, "[FATTN_TELEMETRY] vec=%ld tile=%ld mma_f16=%ld mma_native=%ld\n",
                (long)fc.vec, (long)fc.tile, (long)fc.mma_f16, (long)fc.mma_native);
    }
#endif
    if (getenv("SANDWICH_LOG_REALLOC") != nullptr) {
        fprintf(stderr, "[REALLOC_TELEMETRY] total_realloc_events = %ld, total_realloc_ms = %.3f\n",
                (long)ggml_backend_sched_get_realloc_count(),
                (double)ggml_backend_sched_get_realloc_total_us() / 1000.0);
    }
    print_peak_vram_once();
#ifdef GGML_USE_CUDA
    if (init_ok && res == 0 && !cli_context::interrupted().load() && !params.model.path.empty()) {
        const uint64_t peak_b      = ggml_backend_cuda_get_peak_allocated_bytes(0);
        const uint64_t post_used_b = (post_load_total_b > post_load_free_b) ? (post_load_total_b - post_load_free_b) : 0;
        if (post_load_alloc_b > 0 && peak_b >= post_load_alloc_b && post_used_b >= post_load_alloc_b) {
            sandwich::dispatch::RuntimeMemoryEntry mem_entry;
            mem_entry.key.model_fingerprint = sandwich::dispatch::compute_model_file_fingerprint(params.model.path);
            mem_entry.key.n_ctx             = (params.n_ctx > 0) ? params.n_ctx : 4096;
            mem_entry.key.n_ubatch          = (params.n_ubatch > 0) ? params.n_ubatch : 512;
            mem_entry.key.kv_type_k         = sandwich::dispatch::canonical_kv_type_name(params.cache_type_k);
            mem_entry.key.kv_type_v         = sandwich::dispatch::canonical_kv_type_name(params.cache_type_v);
            mem_entry.lazy_vmm_commit_mb    = static_cast<double>(peak_b - post_load_alloc_b) / (1024.0 * 1024.0);
            mem_entry.driver_overhead_mb    = static_cast<double>(post_used_b - post_load_alloc_b) / (1024.0 * 1024.0);
            mem_entry.alloc_post_load_mb    = static_cast<double>(post_load_alloc_b) / (1024.0 * 1024.0);
            mem_entry.alloc_peak_mb         = static_cast<double>(peak_b) / (1024.0 * 1024.0);
            mem_entry.driver_post_load_mb   = static_cast<double>(post_used_b) / (1024.0 * 1024.0);
            mem_entry.free_at_start_mb      = static_cast<double>(pre_load_free_b) / (1024.0 * 1024.0);

            const double total_vram_mb = static_cast<double>(pre_load_total_b > 0 ? pre_load_total_b : post_load_total_b) / (1024.0 * 1024.0);
            double base_ctx_mb = static_cast<double>(sandwich::dispatch::BASE_CUDA_CONTEXT_OVERHEAD_MB);
            if (const auto cached_hw = sandwich::dispatch::HostRooflineProfile::load_cached();
                cached_hw && cached_hw->cuda_context_overhead_mb > 0.0) {
                base_ctx_mb = cached_hw->cuda_context_overhead_mb;
            }
            std::string reject_reason;
            if (sandwich::dispatch::RuntimeMemoryCache::is_clean_sample(mem_entry, total_vram_mb, base_ctx_mb, &reject_reason)) {
                (void) sandwich::dispatch::RuntimeMemoryCache::upsert(
                    mem_entry,
                    sandwich::dispatch::RuntimeMemoryCache::default_cache_path(),
                    total_vram_mb,
                    base_ctx_mb);
            } else {
                fprintf(stderr,
                        "[RUNTIME_MEM_CACHE] skipped persisting contended/implausible sample (%s): free_at_start=%.2f MiB total=%.2f MiB driver_overhead=%.2f MiB alloc_post_load=%.2f MiB alloc_peak=%.2f MiB\n",
                        reject_reason.c_str(),
                        mem_entry.free_at_start_mb,
                        total_vram_mb,
                        mem_entry.driver_overhead_mb,
                        mem_entry.alloc_post_load_mb,
                        mem_entry.alloc_peak_mb);
            }
        }
    }
#endif
    return res;
}
