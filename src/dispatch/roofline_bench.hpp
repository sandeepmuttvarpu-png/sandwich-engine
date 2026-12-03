#pragma once

#include "roofline_predictor.hpp"

#include <string>

namespace sandwich {
namespace dispatch {

// Empirical ~2s machine roofline micro-benchmark capturing VRAM, host DDR5,
// scattered 1 MiB expert reads across 2 MiB THP / 4 KiB hot mmap / cold NVMe,
// pinned H2D DMA bandwidth + launch overhead, and base CUDA context overhead.
class HostRooflineBench {
public:
    static HostRooflineKey detect_machine_key(const std::string & storage_dir = "");

    static HostRooflineProfile run_live(const std::string & storage_dir = "");

    static HostRooflineProfile load_or_run(
        bool force_rebench = false,
        const std::string & cache_path = HostRooflineProfile::default_cache_path(),
        const std::string & storage_dir = "");
};

} // namespace dispatch
} // namespace sandwich
