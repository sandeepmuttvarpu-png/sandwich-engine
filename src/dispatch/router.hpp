#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sandwich {
namespace dispatch {

struct NumericBounds {
    int64_t total_vram_mb = -1; // < 0 means query live device total
    int64_t total_ram_mb  = -1; // < 0 means query live host RAM total
    int64_t hw_threads    = -1; // < 0 means query std::thread::hardware_concurrency()
};

class Router {
public:
    // Queries physical hardware bounds (VRAM total, host RAM total, hardware concurrency).
    static NumericBounds detect_physical_bounds();

    // Validates numeric CLI flags using std::from_chars and physical bounds.
    // On failure, writes a clear diagnostic (flag, received value, valid range) to err_out
    // (or std::cerr if err_out is null) and returns false.
    static bool validate_numeric_flags(
        int argc,
        char ** argv,
        const NumericBounds * bounds_override = nullptr,
        std::string * err_out = nullptr);

    // Main routing entry point for sandwich binary
    static int route(int argc, char ** argv);

    // Prints CLI help and command overview
    static void print_help(const char * progname);

    // Runs standalone hardware profiling and prints diagnostic JSON
    static int run_standalone_profiling(bool force);

    // Runs standalone machine roofline micro-benchmark (~2s) and updates cache
    static int run_standalone_rebench(bool force);

    // Runs standalone model scan and prints discovery table
    static int run_standalone_scan(const std::vector<std::string> & paths);

    // Runs standalone kernel autotuning for FlashAttention variants
    static int run_standalone_autotune(int argc, char ** argv);

    // Auto-tunes hardware offloading and launches inference
    static int auto_calibrate_and_dispatch(int argc, char ** argv);

private:
    static bool is_manual_cli_invocation(int argc, char ** argv);
};

} // namespace dispatch
} // namespace sandwich
