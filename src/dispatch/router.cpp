#include "router.hpp"
#include "hardware_profiler.hpp"
#include "roofline_bench.hpp"
#include "model_scanner.hpp"
#include "ram_estimator.hpp"
#include "autotune.hpp"
#include "common.h"
#include "../../ggml/src/ggml-cuda/sandwich-kernel-cache.cuh"

#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <cstring>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <string_view>
#include <thread>

// Forward declaration of engine execution entry point
int llama_cli(int argc, char ** argv);

namespace sandwich {
namespace dispatch {

namespace {

bool parse_int64_strict(std::string_view sv, int64_t & out) {
    if (sv.empty()) {
        return false;
    }
    const char * begin = sv.data();
    const char * end   = begin + sv.size();
    const auto res     = std::from_chars(begin, end, out);
    return res.ec == std::errc() && res.ptr == end;
}

bool validate_int64_range(
    std::string_view flag,
    std::string_view val,
    int64_t min_v,
    int64_t max_v,
    int64_t & out,
    std::string & err) {
    if (!parse_int64_strict(val, out)) {
        err = "Error: invalid numeric value '" + std::string(val) + "' for " + std::string(flag) +
              " (valid integer range: [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "])";
        return false;
    }
    if (out < min_v || out > max_v) {
        err = "Error: out-of-range value '" + std::string(val) + "' for " + std::string(flag) +
              " (valid range: [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "])";
        return false;
    }
    return true;
}

enum class BoundKind {
    FIXED,
    VRAM_MB,
    HOST_RAM_MB,
    THREADS,
    VRAM_CSV,
};

struct NumericFlagSpec {
    const char * flag;
    BoundKind    kind;
    int64_t      min_val;
    int64_t      max_val;
};

constexpr NumericFlagSpec kNumericFlagSpecs[] = {
    { "-c",               BoundKind::FIXED,       1, 16777216 },
    { "--ctx-size",       BoundKind::FIXED,       1, 16777216 },
    { "-b",               BoundKind::FIXED,       1,  1048576 },
    { "--batch-size",     BoundKind::FIXED,       1,  1048576 },
    { "-ub",              BoundKind::FIXED,       1,  1048576 },
    { "--ubatch-size",    BoundKind::FIXED,       1,  1048576 },
    { "-t",               BoundKind::THREADS,     1,        0 },
    { "--threads",        BoundKind::THREADS,     1,        0 },
    { "-tb",              BoundKind::THREADS,     1,        0 },
    { "--threads-batch",  BoundKind::THREADS,     1,        0 },
    { "--vram-mb",        BoundKind::VRAM_MB,     1,        0 },
    { "-fitt",            BoundKind::VRAM_CSV,    0,        0 },
    { "--fit-target",     BoundKind::VRAM_CSV,    0,        0 },
    { "--moe-cache-slots",BoundKind::FIXED,       0,     4096 },
    { "--moe-cache-mib",  BoundKind::VRAM_MB,     0,        0 },
    { "--moe-warm-ram-mb",BoundKind::HOST_RAM_MB, 0,        0 },
    { "--ram-cache",      BoundKind::HOST_RAM_MB, 0,        0 },
    { "--ram-cache-mb",   BoundKind::HOST_RAM_MB, 0,        0 },
};

const NumericFlagSpec * find_numeric_flag_spec(std::string_view flag) {
    for (const auto & spec : kNumericFlagSpecs) {
        if (flag == spec.flag) {
            return &spec;
        }
    }
    return nullptr;
}

bool is_non_numeric_value_flag(std::string_view flag) {
    return flag == "-m" || flag == "--model" ||
           flag == "-md" || flag == "--model-draft" ||
           flag == "-p" || flag == "--prompt" ||
           flag == "-f" || flag == "--file" ||
           flag == "--moe-cache-profile" || flag == "--moe-tiers" ||
           flag == "--vram-guard" || flag == "--vram-slab" ||
           flag == "--cache-type-k" || flag == "-ctk" ||
           flag == "--cache-type-v" || flag == "-ctv";
}

int64_t resolve_max_bound(const NumericFlagSpec & spec, const NumericBounds & bounds) {
    switch (spec.kind) {
        case BoundKind::FIXED:       return spec.max_val;
        case BoundKind::VRAM_MB:
        case BoundKind::VRAM_CSV:    return bounds.total_vram_mb;
        case BoundKind::HOST_RAM_MB: return bounds.total_ram_mb;
        case BoundKind::THREADS:     return bounds.hw_threads;
    }
    return spec.max_val;
}

bool validate_csv_int64_range(
    std::string_view flag,
    std::string_view val,
    int64_t min_v,
    int64_t max_v,
    std::string & err) {
    if (val.empty()) {
        err = "Error: invalid numeric value '' for " + std::string(flag) +
              " (valid integer range: [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "])";
        return false;
    }
    size_t pos = 0;
    while (pos <= val.size()) {
        const size_t sep = val.find_first_of(",/", pos);
        const std::string_view token = (sep == std::string_view::npos)
            ? val.substr(pos)
            : val.substr(pos, sep - pos);
        int64_t parsed = 0;
        if (!validate_int64_range(flag, token, min_v, max_v, parsed, err)) {
            return false;
        }
        if (sep == std::string_view::npos) {
            break;
        }
        pos = sep + 1;
    }
    return true;
}

} // namespace

NumericBounds Router::detect_physical_bounds() {
    NumericBounds b;
    const unsigned int hc = std::thread::hardware_concurrency();
    b.hw_threads = hc > 0 ? static_cast<int64_t>(hc) : 1;

    const RealtimeVRAMStats vram = RAMEstimator::sample_realtime_vram();
    b.total_vram_mb = static_cast<int64_t>(vram.total_mb);

    const RealtimeRAMStats ram = RAMEstimator::sample_realtime_ram();
    b.total_ram_mb = static_cast<int64_t>(ram.total_mb);
    return b;
}

bool Router::validate_numeric_flags(
    int argc,
    char ** argv,
    const NumericBounds * bounds_override,
    std::string * err_out) {
    bool bounds_loaded = false;
    NumericBounds bounds;
    if (bounds_override != nullptr &&
        bounds_override->total_vram_mb >= 0 &&
        bounds_override->total_ram_mb >= 0 &&
        bounds_override->hw_threads >= 0) {
        bounds = *bounds_override;
        bounds_loaded = true;
    }

    auto get_bounds = [&]() -> const NumericBounds & {
        if (!bounds_loaded) {
            bounds = detect_physical_bounds();
            if (bounds_override != nullptr) {
                if (bounds_override->total_vram_mb >= 0) bounds.total_vram_mb = bounds_override->total_vram_mb;
                if (bounds_override->total_ram_mb >= 0)  bounds.total_ram_mb  = bounds_override->total_ram_mb;
                if (bounds_override->hw_threads >= 0)    bounds.hw_threads    = bounds_override->hw_threads;
            }
            bounds_loaded = true;
        }
        return bounds;
    };

    auto report_err = [&](const std::string & msg) {
        if (err_out != nullptr) {
            *err_out = msg;
        } else {
            std::cerr << msg << "\n";
        }
    };

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            continue;
        }
        const std::string_view arg(argv[i]);
        if (arg == "--") {
            break;
        }

        const size_t eq = arg.find('=');
        const std::string_view flag = (eq != std::string_view::npos) ? arg.substr(0, eq) : arg;

        const NumericFlagSpec * spec = find_numeric_flag_spec(flag);
        if (spec == nullptr) {
            if (eq == std::string_view::npos && is_non_numeric_value_flag(flag) && i + 1 < argc) {
                ++i;
            }
            continue;
        }

        const NumericBounds & b = get_bounds();
        const int64_t min_v = spec->min_val;
        const int64_t max_v = resolve_max_bound(*spec, b);

        std::string_view val;
        if (eq != std::string_view::npos) {
            val = arg.substr(eq + 1);
        } else {
            if (i + 1 >= argc || argv[i + 1] == nullptr) {
                report_err("Error: missing numeric value for " + std::string(flag) +
                           " (valid range: [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "])");
                return false;
            }
            val = std::string_view(argv[++i]);
        }

        std::string err;
        int64_t parsed = 0;
        const bool ok = (spec->kind == BoundKind::VRAM_CSV)
            ? validate_csv_int64_range(flag, val, min_v, max_v, err)
            : validate_int64_range(flag, val, min_v, max_v, parsed, err);
        if (!ok) {
            report_err(err);
            return false;
        }
    }

    return true;
}

bool Router::is_manual_cli_invocation(int argc, char ** argv) {
    if (argc <= 1) return false;

    // Check if any argument is a standard inference flag
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-m" || arg == "--model" ||
            arg == "-ngl" || arg == "--n-gpu-layers" ||
            arg == "-fitt" || arg == "--fit-target" ||
            arg == "-t" || arg == "--threads" ||
            arg == "-c" || arg == "--ctx-size" ||
            arg == "-p" || arg == "--prompt" ||
            arg == "-i" || arg == "--interactive" ||
            arg == "run" || arg == "cli" || arg == "serve" || arg == "bench") {
            return true;
        }
    }
    return false;
}

void Router::print_help(const char * progname) {
    std::cout << "\033[1;38;2;229;169;59m🥪 Sandwich.cpp ── Next-Generation Independent Inference Engine\033[0m\n\n";
    std::cout << "\033[1mUSAGE:\033[0m\n";
    std::cout << "  " << progname << "                  Launch Interactive Strata TUI Wizard\n";
    std::cout << "  " << progname << " --tui            Explicitly launch Strata TUI Wizard\n";
    std::cout << "  " << progname << " [flags...]       Run direct CLI inference (bypasses TUI)\n\n";

    std::cout << "\033[1mAUTO-DISPATCH & PROFILING COMMANDS:\033[0m\n";
    std::cout << "  --tune, --profile           Run hardware profiling and display JSON diagnostics\n";
    std::cout << "  --rebench                   Force re-run of ~2s empirical hardware roofline benchmark\n";
    std::cout << "  --scan-models               Force rescan of local GGUF models into cache\n";
    std::cout << "  --autotune                  Benchmark FlashAttention kernels and cache >2σ winners\n";
    std::cout << "  --autotune-disable          Disable kernel autotuning cache lookup & storage\n";
    std::cout << "  --autotune-invalidate       Clear kernel autotuning cache and re-tune\n";
    std::cout << "  -h, --help                  Show this help overview\n\n";

    std::cout << "\033[1mCORE INFERENCE FLAGS (Bypass Mode):\033[0m\n";
    std::cout << "  -m, --model <path>          Path to GGUF model file\n";
    std::cout << "  -md, --model-draft <path>   Path to speculative decoding drafter GGUF\n";
    std::cout << "  -fitt <mb>                  Target VRAM budget in MB (Enforces 7,100 MB Guard)\n";
    std::cout << "  -t, --threads <n>           Number of compute threads (Optimal: physical P-cores)\n";
    std::cout << "  -c, --ctx-size <n>          Context window size (default: 4096)\n";
    std::cout << "  -fa, --flash-attn           Enable Flash Attention 2\n";
    std::cout << "  -sm row                     MoE row-split cache tiering across VRAM/RAM/NVMe\n";
    std::cout << "  -ctk, -ctv <type>           KV cache quantization (e.g. turbo3, turbo4, turbo2, f16)\n";
    std::cout << "  --chunked-prefill           Enable micro-chunked prompt prefill (prevents MoE memory stalls)\n";
    std::cout << "  --dynamic-watermark         Live memory watermarking (HWM 85% / LWM 70% Wayland protection)\n";
    std::cout << "  --asym-prefetch             Asymmetric parallel prefetch (pinned DMA + async lookahead)\n";
    std::cout << "  --ram-cache-mb <mb>         Dedicated Host RAM L2 Cache budget (2MB THP Pinned)\n";
}

int Router::run_standalone_profiling(bool force) {
    std::cout << "\033[1;38;2;78;201;176mExecuting Sandwich Hardware Profiler...\033[0m\n";
    HardwareProfile p = HardwareProfiler::run_profiling(force);
    std::cout << p.to_json() << std::endl;
    std::cout << "\n\033[38;2;34;197;94m✔ Hardware profile stored at " << HardwareProfiler::get_profile_path() << "\033[0m\n";
    return 0;
}

int Router::run_standalone_rebench(bool force) {
    std::cout << "\033[1;38;2;78;201;176mRunning Sandwich Host Roofline Micro-Benchmark...\033[0m\n";
    const HostRooflineProfile p = HostRooflineBench::load_or_run(force);
    std::cout << p.to_json() << std::endl;
    if (!p.valid()) {
        std::cerr << "\033[31m✘ Host roofline benchmark produced invalid results.\033[0m\n";
        return 1;
    }
    std::cout << "\n\033[38;2;34;197;94m✔ Host roofline cached at "
              << HostRooflineProfile::default_cache_path()
              << " (" << std::fixed << std::setprecision(1) << p.benchmark_duration_ms << " ms)\033[0m\n";
    return 0;
}

int Router::run_standalone_scan(const std::vector<std::string> & paths) {
    std::cout << "\033[1;38;2;78;201;176mScanning filesystem for GGUF models and speculative drafters...\033[0m\n";
    ModelCatalog cat = ModelScanner::run_full_scan(paths);

    std::cout << "\n\033[1mDiscovered Base Models (" << cat.models.size() << "):\033[0m\n";
    for (const auto & m : cat.models) {
        std::cout << "  • " << std::left << std::setw(42) << m.display_name
                  << " [" << std::setw(8) << m.quantization << "] "
                  << std::fixed << std::setprecision(2) << std::setw(6) << m.size_gb << " GB  "
                  << (m.is_moe ? "(MoE)" : "(Dense)") << "\n";
    }

    std::cout << "\n\033[1mDiscovered Speculative Drafters (" << cat.drafters.size() << "):\033[0m\n";
    for (const auto & d : cat.drafters) {
        std::cout << "  • " << std::left << std::setw(42) << d.filename
                  << " [" << std::setw(8) << d.quantization << "] "
                  << std::fixed << std::setprecision(2) << std::setw(6) << d.size_gb << " GB\n";
    }

    std::cout << "\n\033[38;2;34;197;94m✔ Model catalog written to " << ModelScanner::get_cache_path() << "\033[0m\n";
    return 0;
}

int Router::run_standalone_autotune(int argc, char ** argv) {
    if (!validate_numeric_flags(argc, argv)) {
        return 1;
    }

    sandwich::autotune::TuneOptions opts;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if ((a == "-c" || a == "--ctx-size") && i + 1 < argc) {
            int64_t val = 0;
            if (!parse_int64_strict(argv[++i], val)) {
                return 1;
            }
            opts.ctx_size = static_cast<int>(val);
        } else if ((a == "-b" || a == "--batch-size") && i + 1 < argc) {
            int64_t val = 0;
            if (!parse_int64_strict(argv[++i], val)) {
                return 1;
            }
            opts.batch_size = static_cast<int>(val);
        } else if (a == "--autotune-invalidate") {
            opts.force = true;
        }
    }
    if (opts.model_path.empty()) {
        ModelCatalog cat = ModelScanner::load_or_scan();
        std::error_code ec;
        for (const auto & m : cat.models) {
            if (!m.file_path.empty() && std::filesystem::exists(m.file_path, ec)) {
                if (m.filename.find("Qwen") != std::string::npos && m.is_moe) {
                    opts.model_path = m.file_path;
                    break;
                }
                if (opts.model_path.empty()) {
                    opts.model_path = m.file_path;
                }
            }
        }
        if (opts.model_path.empty()) {
            std::cerr << "Error: no model specified (-m <path>) and ModelScanner found no local GGUF models.\n";
            return 1;
        }
    }
    sandwich::autotune::run_autotune(opts);
    return 0;
}

int Router::auto_calibrate_and_dispatch(int argc, char ** argv) {
    bool has_model         = false;
    bool has_ngl           = false;
    bool has_sandwich_auto = false;

    int start_i = 1;
    if (argc >= 2 && std::strcmp(argv[1], "run") == 0) {
        start_i = 2;
    }

    for (int i = start_i; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) {
            has_model = true;
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            has_ngl = true;
        } else if (a == "--sandwich-auto") {
            has_sandwich_auto = true;
        }
    }

    // If no model specified or user explicitly supplied manual -ngl, pass through directly to llama_cli
    if (!has_model || has_ngl) {
        if (argc >= 2 && std::strcmp(argv[1], "run") == 0) {
            return llama_cli(argc - 1, argv + 1);
        }
        return llama_cli(argc, argv);
    }

    // Delegate auto-calibration to the single unified planner in llama_cli (`sandwich_auto_dispatch`).
    std::vector<std::string> args;
    args.reserve((size_t) argc + 2);
    args.push_back(argv[0]);
    for (int i = start_i; i < argc; ++i) {
        args.push_back(argv[i]);
    }
    if (!has_sandwich_auto) {
        args.push_back("--sandwich-auto");
    }

    std::vector<char *> c_args;
    c_args.reserve(args.size());
    for (const auto & s : args) {
        c_args.push_back(const_cast<char *>(s.c_str()));
    }

    return llama_cli(static_cast<int>(c_args.size()), c_args.data());
}

int Router::route(int argc, char ** argv) {
    if (!validate_numeric_flags(argc, argv)) {
        return 1;
    }

    sandwich_set_autotune_fn(&sandwich::autotune::ensure_autotuned);

    // Process autotuning control flags globally across any subcommand
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--autotune-disable") == 0) {
            setenv("SANDWICH_AUTOTUNE_DISABLE", "1", 1);
            sandwich::autotune::Cache::notify_env_change();
        } else if (std::strcmp(argv[i], "--autotune-invalidate") == 0) {
            sandwich::autotune::Cache::instance().clear();
            setenv("SANDWICH_AUTOTUNE_INVALIDATE", "1", 1);
            sandwich::autotune::Cache::notify_env_change();
        }
    }

    // Case 1: Standalone Profiler flag
    if (argc >= 2 && (std::strcmp(argv[1], "--tune") == 0 || std::strcmp(argv[1], "--profile") == 0)) {
        return run_standalone_profiling(true);
    }

    // Case 1b: Standalone Host Roofline Micro-Benchmark flag
    if (argc >= 2 && std::strcmp(argv[1], "--rebench") == 0) {
        return run_standalone_rebench(true);
    }

    // Case 2: Standalone Autotuner flag
    if (argc >= 2 && std::strcmp(argv[1], "--autotune") == 0) {
        return run_standalone_autotune(argc, argv);
    }

    // Case 3: Standalone Model Scanner flag
    if (argc >= 2 && std::strcmp(argv[1], "--scan-models") == 0) {
        std::vector<std::string> custom_paths;
        for (int i = 2; i < argc; ++i) {
            custom_paths.push_back(argv[i]);
        }
        return run_standalone_scan(custom_paths);
    }

    // Case 3: Help
    if (argc >= 2 && (std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0)) {
        print_help(argv[0]);
        return 0;
    }

    // Case 4: Manual CLI flags or auto-dispatch
    if (is_manual_cli_invocation(argc, argv)) {
        return auto_calibrate_and_dispatch(argc, argv);
    }

    // Case 5: Interactive Strata TUI (default for argc == 1 or --tui)
    if (argc == 1 || (argc == 2 && (std::strcmp(argv[1], "--tui") == 0 || std::strcmp(argv[1], "-ui") == 0))) {
        if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
            print_help(argv[0]);
            return 0;
        }

        std::filesystem::path prog = argv[0];
        std::filesystem::path tui_path = prog.parent_path() / "sandwich-tui";
        std::error_code ec;

        if (std::filesystem::exists(tui_path, ec)) {
            char * const tui_argv[] = { const_cast<char*>("sandwich-tui"), nullptr };
            execv(tui_path.c_str(), tui_argv);
        } else if (std::filesystem::exists("./build/bin/sandwich-tui", ec)) {
            char * const tui_argv[] = { const_cast<char*>("sandwich-tui"), nullptr };
            execv("./build/bin/sandwich-tui", tui_argv);
        } else {
            char * const tui_argv[] = { const_cast<char*>("sandwich-tui"), nullptr };
            execvp("sandwich-tui", tui_argv);
        }

        print_help(argv[0]);
        return 0;
    }

    // Fallback: print help
    print_help(argv[0]);
    return 1;
}

} // namespace dispatch
} // namespace sandwich
