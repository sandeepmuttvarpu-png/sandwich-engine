#include "roofline_bench.hpp"
#include "runtime_memory_cache.hpp"
#include "unified_planner.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#endif

#ifdef GGML_USE_IO_URING
#include <liburing.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace sandwich {
namespace dispatch {

namespace {

using SteadyClock = std::chrono::steady_clock;

std::string iso_timestamp_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm_buf) == 0) {
        return "";
    }
    return std::string(buf);
}

std::string resolve_storage_dir(const std::string & requested) {
    if (!requested.empty()) {
        std::error_code ec;
        fs::create_directories(requested, ec);
        const fs::path canon = fs::weakly_canonical(requested, ec);
        return ec ? requested : canon.string();
    }
    if (const char * env_dir = std::getenv("SANDWICH_ROOFLINE_STORAGE_DIR");
        env_dir != nullptr && env_dir[0] != '\0') {
        std::error_code ec;
        fs::create_directories(env_dir, ec);
        const fs::path canon = fs::weakly_canonical(env_dir, ec);
        return ec ? std::string(env_dir) : canon.string();
    }
    // Use sandwich config dir (~/.config/sandwich), NOT /tmp which may be tmpfs.
    std::error_code ec;
    const std::string dir = get_sandwich_config_dir();
    const fs::path canon = fs::weakly_canonical(dir, ec);
    return ec ? dir : canon.string();
}

std::string probe_cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    if (f.is_open()) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                const auto pos = line.find(':');
                if (pos != std::string::npos) {
                    std::string m = line.substr(pos + 1);
                    while (!m.empty() && (m.front() == ' ' || m.front() == '\t')) {
                        m.erase(0, 1);
                    }
                    if (!m.empty()) {
                        return m;
                    }
                }
            }
        }
    }
    return "Generic x86_64";
}

uint64_t probe_ram_total_mb() {
    std::ifstream f("/proc/meminfo");
    if (f.is_open()) {
        std::string key;
        uint64_t val_kb = 0;
        std::string unit;
        while (f >> key >> val_kb >> unit) {
            if (key == "MemTotal:") {
                return val_kb / 1024ULL;
            }
        }
    }
    return 0;
}

#ifdef GGML_USE_CUDA
double probe_nvidia_smi_used_mb() {
    FILE * pipe = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!pipe) {
        return -1.0;
    }
    char buf[128] = {};
    double val = -1.0;
    if (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        char * endp = nullptr;
        const double parsed = std::strtod(buf, &endp);
        if (endp != buf && parsed >= 0.0) {
            val = parsed;
        }
    }
    pclose(pipe);
    return val;
}

struct CudaDeviceBuffer {
    void * ptr = nullptr;
    size_t bytes = 0;

    explicit CudaDeviceBuffer(size_t n) {
        if (n > 0 && cudaMalloc(&ptr, n) == cudaSuccess) {
            bytes = n;
        } else {
            ptr = nullptr;
        }
    }
    ~CudaDeviceBuffer() {
        if (ptr) {
            cudaFree(ptr);
        }
    }
    CudaDeviceBuffer(const CudaDeviceBuffer &) = delete;
    CudaDeviceBuffer & operator=(const CudaDeviceBuffer &) = delete;
};

struct CudaPinnedBuffer {
    void * ptr = nullptr;
    size_t bytes = 0;

    explicit CudaPinnedBuffer(size_t n) {
        if (n > 0 && cudaHostAlloc(&ptr, n, cudaHostAllocDefault) == cudaSuccess) {
            bytes = n;
        } else {
            ptr = nullptr;
        }
    }
    ~CudaPinnedBuffer() {
        if (ptr) {
            cudaFreeHost(ptr);
        }
    }
    CudaPinnedBuffer(const CudaPinnedBuffer &) = delete;
    CudaPinnedBuffer & operator=(const CudaPinnedBuffer &) = delete;
};
#endif // GGML_USE_CUDA

struct ThpBuffer {
    void * ptr = nullptr;
    size_t bytes = 0;

    explicit ThpBuffer(size_t n) {
        if (n == 0) {
            return;
        }
        constexpr size_t kAlign = 2ULL * 1024ULL * 1024ULL;
        if (posix_memalign(&ptr, kAlign, n) == 0 && ptr != nullptr) {
            bytes = n;
#ifdef MADV_HUGEPAGE
            madvise(ptr, n, MADV_HUGEPAGE);
#endif
        } else {
            ptr = nullptr;
        }
    }
    ~ThpBuffer() {
        std::free(ptr);
    }
    ThpBuffer(const ThpBuffer &) = delete;
    ThpBuffer & operator=(const ThpBuffer &) = delete;
};

struct TempFileGuard {
    int         fd = -1;
    std::string path;

    TempFileGuard() = default;
    ~TempFileGuard() {
        if (fd >= 0) {
            close(fd);
        }
        if (!path.empty()) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
    TempFileGuard(const TempFileGuard &) = delete;
    TempFileGuard & operator=(const TempFileGuard &) = delete;
};

struct MmapGuard {
    void * ptr = MAP_FAILED;
    size_t len = 0;

    ~MmapGuard() {
        if (ptr != MAP_FAILED && len > 0) {
            munmap(ptr, len);
        }
    }
    void release() {
        if (ptr != MAP_FAILED && len > 0) {
            munmap(ptr, len);
            ptr = MAP_FAILED;
            len = 0;
        }
    }
};

double percentile_sorted(const std::vector<double> & sorted_vals, double p) {
    if (sorted_vals.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted_vals.size() - 1);
    const size_t lo  = static_cast<size_t>(idx);
    const size_t hi  = std::min(lo + 1, sorted_vals.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

ScatterBenchMetric summarize_scatter_samples(
    std::vector<double> & read_latencies_us,
    size_t total_bytes,
    double total_wall_sec) {

    ScatterBenchMetric m;
    if (total_wall_sec > 0.0) {
        m.gbps = static_cast<double>(total_bytes) / (total_wall_sec * 1e9);
    }
    if (!read_latencies_us.empty()) {
        std::sort(read_latencies_us.begin(), read_latencies_us.end());
        m.p50_us = percentile_sorted(read_latencies_us, 0.50);
        m.p95_us = percentile_sorted(read_latencies_us, 0.95);
    }
    return m;
}

volatile uint64_t g_stream_sink = 0;

void fill_non_zero_parallel(uint8_t * buf, size_t total_bytes, int n_threads) {
    const int threads = std::max(1, n_threads);
    const size_t chunk = total_bytes / static_cast<size_t>(threads);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end   = (t == threads - 1) ? total_bytes : (begin + chunk);
        workers.emplace_back([buf, begin, end, t]() {
            uint64_t state = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(t + 1) * 0xbf58476d1ce4e5b9ULL);
            auto * words = reinterpret_cast<uint64_t *>(buf + begin);
            const size_t n_words = (end - begin) / sizeof(uint64_t);
            for (size_t i = 0; i < n_words; ++i) {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                words[i] = state * 0x2545F4914F6CDD1DULL;
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
}

double measure_host_ddr5_streaming_gbps(
    const uint8_t * buf,
    size_t total_bytes,
    int n_threads,
    const std::vector<int> & pcore_ids) {

    const int threads = std::max(1, n_threads);
    const size_t chunk = (total_bytes / static_cast<size_t>(threads)) & ~size_t{63};

    std::atomic<int> epoch{-1}; // -2 = exit, >=0 = run pass
    std::atomic<int> done_count{0};
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        const size_t begin = static_cast<size_t>(t) * chunk;
        const size_t end   = (t == threads - 1) ? total_bytes : (begin + chunk);
        workers.emplace_back([buf, begin, end, t, &pcore_ids, &epoch, &done_count, &sink]() {
            if (t < static_cast<int>(pcore_ids.size())) {
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                CPU_SET(pcore_ids[static_cast<size_t>(t)], &cpuset);
                (void) pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
            }
            int seen = -1;
            while (true) {
                int ep = epoch.load(std::memory_order_acquire);
                while (ep == seen) {
                    ep = epoch.load(std::memory_order_acquire);
                }
                if (ep <= -2) {
                    break;
                }
                seen = ep;
                const auto * p = reinterpret_cast<const uint64_t *>(buf + begin);
                const size_t n = (end - begin) / sizeof(uint64_t);
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                uint64_t a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                size_t i = 0;
                for (; i + 8 <= n; i += 8) {
                    a0 += p[i + 0];
                    a1 += p[i + 1];
                    a2 += p[i + 2];
                    a3 += p[i + 3];
                    a4 += p[i + 4];
                    a5 += p[i + 5];
                    a6 += p[i + 6];
                    a7 += p[i + 7];
                }
                for (; i < n; ++i) {
                    a0 += p[i];
                }
                sink.fetch_add(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7, std::memory_order_relaxed);
                done_count.fetch_add(1, std::memory_order_release);
            }
        });
    }

    auto run_pass = [&](int ep) -> double {
        done_count.store(0, std::memory_order_relaxed);
        const auto t0 = SteadyClock::now();
        epoch.store(ep, std::memory_order_release);
        while (done_count.load(std::memory_order_acquire) < threads) {
            std::this_thread::yield();
        }
        const auto t1 = SteadyClock::now();
        g_stream_sink = sink.load(std::memory_order_relaxed);
        return std::chrono::duration<double>(t1 - t0).count();
    };

    // Warmup
    (void) run_pass(0);
    constexpr int kPasses = 5;
    std::vector<double> pass_secs;
    pass_secs.reserve(kPasses);
    for (int p = 1; p <= kPasses; ++p) {
        pass_secs.push_back(run_pass(p));
    }

    epoch.store(-2, std::memory_order_release);
    for (auto & w : workers) {
        w.join();
    }

    std::sort(pass_secs.begin(), pass_secs.end());
    // Use 2nd-fastest pass (p25) to reject OS/compositor preemption spikes without cherry-picking an outlier.
    const double clean_sec = pass_secs[std::min<size_t>(1, pass_secs.size() - 1)];
    return static_cast<double>(total_bytes) / (std::max(1e-9, clean_sec) * 1e9);
}

ScatterBenchMetric measure_mem_scatter(
    const uint8_t * base,
    size_t working_set_bytes,
    size_t read_bytes,
    int topk,
    int num_batches,
    uint64_t seed) {

    const size_t n_slots = working_set_bytes / read_bytes;
    if (n_slots < static_cast<size_t>(topk)) {
        return {};
    }

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> dist(0, n_slots - 1);

    std::vector<size_t> slots(static_cast<size_t>(num_batches) * static_cast<size_t>(topk));
    for (size_t & s : slots) {
        s = dist(rng);
    }

    std::vector<std::vector<uint8_t>> scratch(
        static_cast<size_t>(topk), std::vector<uint8_t>(read_bytes, 1));
    std::vector<double> read_latencies_us(slots.size(), 0.0);

    // Persistent worker pool synchronized by atomic batch epochs so pthread_create/join
    // latency does not pollute scattered memory read bandwidth or p50/p95 latencies.
    std::atomic<int> current_epoch{-2}; // -2 = idle/start, -1 = exit, >=0 = batch index
    std::atomic<int> done_count{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(topk));
    for (int k = 0; k < topk; ++k) {
        uint8_t * dst = scratch[static_cast<size_t>(k)].data();
        workers.emplace_back([&, k, dst]() {
            int seen_epoch = -2;
            while (true) {
                int ep = current_epoch.load(std::memory_order_acquire);
                while (ep == seen_epoch) {
                    ep = current_epoch.load(std::memory_order_acquire);
                }
                if (ep < 0) {
                    break;
                }
                seen_epoch = ep;
                const int    batch = (ep == 0) ? 0 : (ep - 1);
                const size_t idx   = static_cast<size_t>(batch * topk + k);
                const size_t sidx  = slots[idx];
                const auto t0 = SteadyClock::now();
                std::memcpy(dst, base + sidx * read_bytes, read_bytes);
                const auto t1 = SteadyClock::now();
                read_latencies_us[idx] = std::chrono::duration<double, std::micro>(t1 - t0).count();
                done_count.fetch_add(1, std::memory_order_release);
            }
        });
    }

    auto dispatch_epoch = [&](int epoch_val) {
        done_count.store(0, std::memory_order_relaxed);
        current_epoch.store(epoch_val, std::memory_order_release);
        while (done_count.load(std::memory_order_acquire) < topk) {
        }
    };

    // Warmup batch 0 using epoch 0; timed batches use strictly increasing epochs 1..num_batches.
    dispatch_epoch(0);

    const auto wall0 = SteadyClock::now();
    for (int b = 0; b < num_batches; ++b) {
        dispatch_epoch(b + 1);
    }
    const auto wall1 = SteadyClock::now();

    current_epoch.store(-1, std::memory_order_release);
    for (auto & w : workers) {
        w.join();
    }

    const double wall_sec = std::chrono::duration<double>(wall1 - wall0).count();
    const size_t total_bytes = slots.size() * read_bytes;
    return summarize_scatter_samples(read_latencies_us, total_bytes, wall_sec);
}

ScatterBenchMetric measure_nvme_cold_scatter(
    int fd,
    size_t working_set_bytes,
    size_t read_bytes,
    int topk,
    int num_batches,
    std::string & out_backend) {

    const size_t n_slots = working_set_bytes / read_bytes;
    const size_t total_reads = static_cast<size_t>(num_batches) * static_cast<size_t>(topk);
    if (fd < 0 || n_slots < total_reads) {
        return {};
    }

    // Generate unique shuffled slot indices so zero slots repeat during the cold sweep.
    std::vector<size_t> shuffled_slots(n_slots);
    std::iota(shuffled_slots.begin(), shuffled_slots.end(), 0);
    std::mt19937_64 rng(0x5A17D1C3B29E4011ULL);
    std::shuffle(shuffled_slots.begin(), shuffled_slots.end(), rng);
    shuffled_slots.resize(total_reads);

    std::vector<std::vector<uint8_t>> scratch(
        static_cast<size_t>(topk), std::vector<uint8_t>(read_bytes, 0));
    std::vector<double> read_latencies_us;
    read_latencies_us.reserve(total_reads);

#ifdef GGML_USE_IO_URING
    struct io_uring ring{};
    if (io_uring_queue_init(static_cast<unsigned>(topk * 2), &ring, 0) == 0) {
        out_backend = "io_uring";
        const auto wall0 = SteadyClock::now();
        for (int b = 0; b < num_batches; ++b) {
            const auto batch_t0 = SteadyClock::now();
            for (int k = 0; k < topk; ++k) {
                struct io_uring_sqe * sqe = io_uring_get_sqe(&ring);
                const size_t sidx = shuffled_slots[static_cast<size_t>(b * topk + k)];
                io_uring_prep_read(
                    sqe, fd,
                    scratch[static_cast<size_t>(k)].data(),
                    static_cast<unsigned>(read_bytes),
                    static_cast<__u64>(sidx * read_bytes));
                io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(k));
            }
            const int submitted = io_uring_submit(&ring);
            if (submitted < 0) {
                break;
            }
            for (int c = 0; c < topk; ++c) {
                struct io_uring_cqe * cqe = nullptr;
                if (io_uring_wait_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
                    const auto cqe_t1 = SteadyClock::now();
                    read_latencies_us.push_back(
                        std::chrono::duration<double, std::micro>(cqe_t1 - batch_t0).count());
                    io_uring_cqe_seen(&ring, cqe);
                }
            }
        }
        const auto wall1 = SteadyClock::now();
        io_uring_queue_exit(&ring);
        const double wall_sec = std::chrono::duration<double>(wall1 - wall0).count();
        return summarize_scatter_samples(read_latencies_us, total_reads * read_bytes, wall_sec);
    }
#endif

    out_backend = "pread";
    std::vector<double> batch_latencies(static_cast<size_t>(topk), 0.0);
    const auto wall0 = SteadyClock::now();
    for (int b = 0; b < num_batches; ++b) {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(topk));
        for (int k = 0; k < topk; ++k) {
            const size_t sidx = shuffled_slots[static_cast<size_t>(b * topk + k)];
            uint8_t * dst = scratch[static_cast<size_t>(k)].data();
            double & lat_out = batch_latencies[static_cast<size_t>(k)];
            workers.emplace_back([fd, sidx, read_bytes, dst, &lat_out]() {
                const auto t0 = SteadyClock::now();
                size_t done = 0;
                const off_t base_off = static_cast<off_t>(sidx * read_bytes);
                while (done < read_bytes) {
                    const ssize_t r = pread(fd, dst + done, read_bytes - done, base_off + static_cast<off_t>(done));
                    if (r <= 0) {
                        break;
                    }
                    done += static_cast<size_t>(r);
                }
                const auto t1 = SteadyClock::now();
                lat_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
            });
        }
        for (int k = 0; k < topk; ++k) {
            workers[static_cast<size_t>(k)].join();
            read_latencies_us.push_back(batch_latencies[static_cast<size_t>(k)]);
        }
    }
    const auto wall1 = SteadyClock::now();
    const double wall_sec = std::chrono::duration<double>(wall1 - wall0).count();
    return summarize_scatter_samples(read_latencies_us, total_reads * read_bytes, wall_sec);
}

bool write_all(int fd, const uint8_t * data, size_t total_bytes) {
    size_t offset = 0;
    while (offset < total_bytes) {
        const size_t chunk = std::min<size_t>(8ULL * 1024ULL * 1024ULL, total_bytes - offset);
        const ssize_t w = write(fd, data + offset, chunk);
        if (w <= 0) {
            return false;
        }
        offset += static_cast<size_t>(w);
    }
    return true;
}

#ifdef GGML_USE_CUDA
double g_cached_ctx_overhead_mb = -1.0;
#endif

double probe_pcore_freq_ghz(const std::vector<int> & pcore_ids) {
    std::vector<uint64_t> khz_list;
    const size_t limit = pcore_ids.empty() ? 6 : pcore_ids.size();
    for (size_t i = 0; i < limit; ++i) {
        const int cpu = pcore_ids.empty() ? static_cast<int>(i * 2) : pcore_ids[i];
        const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(p);
        uint64_t khz = 0;
        if (f >> khz) {
            khz_list.push_back(khz);
        }
    }
    if (!khz_list.empty()) {
        std::sort(khz_list.begin(), khz_list.end());
        return static_cast<double>(khz_list[khz_list.size() / 2]) / 1e6;
    }
    std::ifstream f("/proc/cpuinfo");
    if (f.is_open()) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("cpu MHz", 0) == 0) {
                const auto pos = line.find(':');
                if (pos != std::string::npos) {
                    const double mhz = std::strtod(line.substr(pos + 1).c_str(), nullptr);
                    if (mhz > 500.0) {
                        return mhz / 1000.0;
                    }
                }
            }
        }
    }
    return 4.0;
}

struct VecDotL2Buffers {
    ggml_vec_dot_t vec_dot   = nullptr;
    size_t         row_bytes = 0;
    int            K         = 4096;
    int            n_rows    = 32;
    std::vector<uint8_t> x;
    std::vector<uint8_t> y;

    bool init(ggml_type t, int k_vals = 4096, int rows = 32, uint32_t seed_salt = 0) {
        K      = k_vals;
        n_rows = rows;
        const auto * traits  = ggml_get_type_traits(t);
        const auto * ctraits = ggml_get_type_traits_cpu(t);
        if (!ctraits || !ctraits->vec_dot) {
            return false;
        }
        ggml_from_float_t x_from_float = ctraits->from_float;
        if (!x_from_float && traits) {
            x_from_float = traits->from_float_ref;
        }
        if (!x_from_float) {
            return false;
        }
        ggml_quantize_init(t);

        const auto * ytraits  = ggml_get_type_traits(ctraits->vec_dot_type);
        const auto * cytraits = ggml_get_type_traits_cpu(ctraits->vec_dot_type);
        ggml_from_float_t y_from_float = (cytraits && cytraits->from_float)
            ? cytraits->from_float
            : (ytraits ? ytraits->from_float_ref : nullptr);
        if (!y_from_float) {
            return false;
        }
        ggml_quantize_init(ctraits->vec_dot_type);

        vec_dot   = ctraits->vec_dot;
        row_bytes = ggml_row_size(t, K);
        const size_t y_bytes = ggml_row_size(ctraits->vec_dot_type, K);

        // 64B-pad row stride for clean SIMD alignment inside L2.
        row_bytes = ((row_bytes + 63ULL) / 64ULL) * 64ULL;
        x.assign(static_cast<size_t>(n_rows) * row_bytes + 64ULL, 0);
        y.assign(y_bytes + 64ULL, 0);

        std::vector<float> tmp(static_cast<size_t>(K));
        for (int r = 0; r < n_rows; ++r) {
            for (int i = 0; i < K; ++i) {
                tmp[static_cast<size_t>(i)] =
                    0.01f * static_cast<float>(((i * 13 + r * 7 + static_cast<int>(seed_salt)) % 37) - 18);
            }
            x_from_float(tmp.data(), x.data() + static_cast<size_t>(r) * row_bytes, K);
        }
        for (int i = 0; i < K; ++i) {
            tmp[static_cast<size_t>(i)] =
                0.02f * static_cast<float>(((i * 5 + static_cast<int>(seed_salt)) % 29) - 14);
        }
        y_from_float(tmp.data(), y.data(), K);
        return true;
    }

    float run_passes(int passes) const {
        float acc = 0.0f;
        const uint8_t * xb = x.data();
        const uint8_t * yb = y.data();
        for (int p = 0; p < passes; ++p) {
            for (int r = 0; r < n_rows; ++r) {
                float s = 0.0f;
                vec_dot(K, &s, 0, xb + static_cast<size_t>(r) * row_bytes, 0, yb, 0, 1);
                acc += s;
            }
        }
        return acc;
    }
};

volatile float g_vec_dot_sink = 0.0f;

void measure_cpu_vec_dot_alu(HostRooflineProfile & prof, const std::vector<int> & pcore_ids) {
    ggml_cpu_init();
    // Ensure ggml IQ quant lookup tables are initialized cleanly.
    {
        struct ggml_init_params p = { 4096, nullptr, true };
        struct ggml_context * ctx = ggml_init(p);
        if (ctx) {
            ggml_free(ctx);
        }
    }

    prof.cpu_pcore_freq_ghz      = probe_pcore_freq_ghz(pcore_ids);
    const int n_threads          = pcore_ids.empty() ? 6 : std::clamp(static_cast<int>(pcore_ids.size()), 1, 16);
    prof.cpu_configured_threads  = n_threads;
    prof.cpu_scaling_probe_quant = "IQ3_XXS";

    struct QuantSpec {
        ggml_type    type;
        const char * name;
    };
    const QuantSpec quants[] = {
        {GGML_TYPE_Q4_0,    "Q4_0"},
        {GGML_TYPE_Q4_K,    "Q4_K"},
        {GGML_TYPE_Q8_0,    "Q8_0"},
        {GGML_TYPE_IQ3_XXS, "IQ3_XXS"},
        {GGML_TYPE_IQ4_NL,  "IQ4_NL"},
    };

    struct AffinityGuard {
        cpu_set_t prev{};
        bool      restored = false;
        explicit AffinityGuard(int target_cpu) {
            if (target_cpu >= 0 && pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &prev) == 0) {
                cpu_set_t next;
                CPU_ZERO(&next);
                CPU_SET(target_cpu, &next);
                if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &next) == 0) {
                    restored = true;
                }
            }
        }
        ~AffinityGuard() {
            if (restored) {
                (void) pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &prev);
            }
        }
    };

    double iq3_1t_vals_per_sec = 0.0;
    int    iq3_calibrated_passes = 256;

    {
        AffinityGuard pin_pcore(pcore_ids.empty() ? -1 : pcore_ids[0]);
        for (const auto & q : quants) {
            VecDotL2Buffers buf;
            if (!buf.init(q.type, 4096, 32, 1)) {
                continue;
            }
            // Warmup L2 cache residency
            g_vec_dot_sink = buf.run_passes(8);

            // Quick 64-pass probe to calibrate ~5 ms trial window (3 trials -> median)
            int passes = 64;
            const auto cal0 = SteadyClock::now();
            g_vec_dot_sink = buf.run_passes(passes);
            const auto cal1 = SteadyClock::now();
            const double cal_ms = std::chrono::duration<double, std::milli>(cal1 - cal0).count();
            if (cal_ms > 0.05 && cal_ms < 5.0) {
                passes = std::clamp(static_cast<int>(static_cast<double>(passes) * (5.0 / cal_ms)), 64, 4096);
            }

            std::vector<double> trial_secs;
            trial_secs.reserve(5);
            for (int tr = 0; tr < 5; ++tr) {
                const auto t0 = SteadyClock::now();
                g_vec_dot_sink = buf.run_passes(passes);
                const auto t1 = SteadyClock::now();
                trial_secs.push_back(std::max(1e-9, std::chrono::duration<double>(t1 - t0).count()));
            }
            std::sort(trial_secs.begin(), trial_secs.end());
            const double elapsed_sec = trial_secs[1];

            const double total_vals = static_cast<double>(passes) * static_cast<double>(buf.n_rows) * static_cast<double>(buf.K);
            const double exact_row_bytes = static_cast<double>(ggml_row_size(q.type, buf.K));
            const double total_bytes = static_cast<double>(passes) * static_cast<double>(buf.n_rows) * exact_row_bytes;
            const double total_cycles = elapsed_sec * prof.cpu_pcore_freq_ghz * 1e9;

            CpuQuantAluMetric m;
            m.quant            = q.name;
            m.cycles_per_value = total_cycles / total_vals;
            m.l2_1t_gbps       = total_bytes / (elapsed_sec * 1e9);
            prof.cpu_alu_metrics.push_back(m);

            if (q.type == GGML_TYPE_IQ3_XXS) {
                iq3_1t_vals_per_sec   = total_vals / elapsed_sec;
                iq3_calibrated_passes = passes;
            }
        }
    }

    // Spot-check multi-thread ALU scaling at configured P-core count with private L2 buffers per thread.
    if (n_threads > 1 && iq3_1t_vals_per_sec > 0.0) {
        std::vector<VecDotL2Buffers> tbufs(static_cast<size_t>(n_threads));
        bool ok = true;
        for (int t = 0; t < n_threads; ++t) {
            if (!tbufs[static_cast<size_t>(t)].init(GGML_TYPE_IQ3_XXS, 4096, 32, static_cast<uint32_t>(t + 10))) {
                ok = false;
                break;
            }
        }
        if (ok) {
            std::mutex mtx;
            std::condition_variable cv_worker;
            std::condition_variable cv_main;
            int epoch = -1;
            int start_arrived = 0;
            int done_count = 0;
            bool stop = false;
            std::vector<double> thread_sec(static_cast<size_t>(n_threads), 0.0);
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n_threads));
            const int passes_mt = std::max(128, iq3_calibrated_passes);

            for (int t = 0; t < n_threads; ++t) {
                workers.emplace_back([&, t]() {
                    if (t < static_cast<int>(pcore_ids.size())) {
                        cpu_set_t cpuset;
                        CPU_ZERO(&cpuset);
                        CPU_SET(pcore_ids[static_cast<size_t>(t)], &cpuset);
                        (void) pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
                    }
                    g_vec_dot_sink = tbufs[static_cast<size_t>(t)].run_passes(8);
                    int seen = -1;
                    while (true) {
                        int cur_ep = -1;
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_worker.wait(lk, [&]() { return stop || epoch != seen; });
                            if (stop) {
                                break;
                            }
                            cur_ep = epoch;
                            seen = cur_ep;
                            ++start_arrived;
                            if (start_arrived == n_threads) {
                                cv_worker.notify_all();
                            } else {
                                cv_worker.wait(lk, [&]() { return stop || start_arrived == n_threads || epoch != cur_ep; });
                            }
                        }
                        const auto tw0 = SteadyClock::now();
                        g_vec_dot_sink = tbufs[static_cast<size_t>(t)].run_passes(passes_mt);
                        const auto tw1 = SteadyClock::now();
                        thread_sec[static_cast<size_t>(t)] = std::max(1e-9, std::chrono::duration<double>(tw1 - tw0).count());
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            ++done_count;
                            if (done_count == n_threads) {
                                cv_main.notify_one();
                            }
                        }
                    }
                });
            }

            auto run_mt_epoch = [&](int ep) -> double {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    start_arrived = 0;
                    done_count = 0;
                    epoch = ep;
                }
                cv_worker.notify_all();
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_main.wait(lk, [&]() { return done_count == n_threads; });
                }
                // All threads aligned at start_arrived barrier; use max worker runtime (slowest P-core sets aggregate barrier).
                return *std::max_element(thread_sec.begin(), thread_sec.end());
            };

            (void) run_mt_epoch(0); // Warmup barriers & private L2s
            std::vector<double> mt_secs;
            mt_secs.reserve(5);
            for (int tr = 1; tr <= 5; ++tr) {
                mt_secs.push_back(run_mt_epoch(tr));
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv_worker.notify_all();
            for (auto & w : workers) {
                w.join();
            }

            std::sort(mt_secs.begin(), mt_secs.end());
            const double wall_sec = mt_secs[1];
            const double total_vals_mt = static_cast<double>(n_threads) * static_cast<double>(passes_mt) * 32.0 * 4096.0;
            const double rate_nt = total_vals_mt / wall_sec;
            const double raw_eff = rate_nt / (static_cast<double>(n_threads) * iq3_1t_vals_per_sec);

            prof.cpu_measured_scaling_eff = raw_eff;
            prof.cpu_applied_scaling_eff  = (std::abs(1.0 - raw_eff) > 0.20) ? raw_eff : 1.0;
        }
    }
}

#ifdef GGML_USE_CUDA
void populate_quant_tensor_finite(struct ggml_tensor * t, ggml_type type, int K) {
    const auto * traits  = ggml_get_type_traits(type);
    const auto * ctraits = ggml_get_type_traits_cpu(type);
    ggml_from_float_t from_fn = (ctraits && ctraits->from_float)
        ? ctraits->from_float
        : (traits ? traits->from_float_ref : nullptr);
    if (!from_fn || !t || !t->data) {
        return;
    }
    ggml_quantize_init(type);
    const size_t row_bytes = ggml_row_size(type, K);
    std::vector<float> tmp_f(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        tmp_f[static_cast<size_t>(i)] = 0.01f * static_cast<float>((i % 19) - 9);
    }
    std::vector<uint8_t> one_row(row_bytes);
    from_fn(tmp_f.data(), one_row.data(), K);

    // Tile valid quantized rows (1 MiB staging chunk -> cudaMemcpy H2D) for fast finite init.
    const size_t total_b = ggml_nbytes(t);
    const size_t rows_per_chunk = std::max<size_t>(1, (1ULL * 1024ULL * 1024ULL) / row_bytes);
    const size_t chunk_bytes = std::min(total_b, rows_per_chunk * row_bytes);
    std::vector<uint8_t> staging(chunk_bytes);
    for (size_t off = 0; off + row_bytes <= chunk_bytes; off += row_bytes) {
        std::memcpy(staging.data() + off, one_row.data(), row_bytes);
    }
    size_t offset = 0;
    while (offset < total_b) {
        const size_t n = std::min(chunk_bytes, total_b - offset);
        ggml_backend_tensor_set(t, staging.data(), offset, n);
        offset += n;
    }
}

struct GpuSurfaceGroupSpec {
    std::string op;
    ggml_type   type;
    std::string quant_name;
    int         N;
    int         K;
    int         n_experts;
    std::vector<std::pair<int, int>> m_topk_points; // (M, topk)
};

double measure_graph_mean_us(
    ggml_backend_t backend,
    struct ggml_cgraph * gf,
    int warmup,
    int iters) {

    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    const auto t0 = SteadyClock::now();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    const auto t1 = SteadyClock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
}

void measure_gpu_kernel_surface(HostRooflineProfile & prof) {
    ggml_backend_ptr cuda(ggml_backend_cuda_init(0));
    if (!cuda) {
        return;
    }

    // Calibrate host graph_sync overhead & per-op in-graph kernel launch latency via R=1 vs R=6 tiny ops.
    auto calibrate_launch = [&](bool is_mmid, double & out_sync_us, double & out_launch_us) {
        constexpr int kTinyN = 128;
        constexpr int kTinyK = 256;
        constexpr int kTinyE = 8;
        constexpr int kTinyTopK = 2;
        constexpr int kStack = 6;

        auto run_tiny = [&](int n_ops) -> double {
            const size_t meta_sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ meta_sz, nullptr, true }));
            std::vector<struct ggml_tensor *> w_list(static_cast<size_t>(n_ops));
            std::vector<struct ggml_tensor *> x_list(static_cast<size_t>(n_ops));
            std::vector<struct ggml_tensor *> ids_list(static_cast<size_t>(n_ops), nullptr);
            for (int r = 0; r < n_ops; ++r) {
                if (is_mmid) {
                    w_list[static_cast<size_t>(r)]   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_0, kTinyK, kTinyN, kTinyE);
                    x_list[static_cast<size_t>(r)]   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, kTinyK, 1, 1);
                    ids_list[static_cast<size_t>(r)] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, kTinyTopK, 1);
                } else {
                    w_list[static_cast<size_t>(r)] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, kTinyK, kTinyN);
                    x_list[static_cast<size_t>(r)] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kTinyK, 1);
                }
            }
            struct ggml_cgraph * gf = ggml_new_graph(ctx.get());
            for (int r = 0; r < n_ops; ++r) {
                struct ggml_tensor * out = is_mmid
                    ? ggml_mul_mat_id(ctx.get(), w_list[static_cast<size_t>(r)], x_list[static_cast<size_t>(r)], ids_list[static_cast<size_t>(r)])
                    : ggml_mul_mat(ctx.get(), w_list[static_cast<size_t>(r)], x_list[static_cast<size_t>(r)]);
                ggml_build_forward_expand(gf, out);
            }
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cuda.get()));
            if (!buf) {
                return 0.0;
            }
            std::vector<float> zero_x(kTinyK, 0.01f);
            std::vector<int32_t> tiny_ids = {0, 1};
            for (int r = 0; r < n_ops; ++r) {
                populate_quant_tensor_finite(w_list[static_cast<size_t>(r)], GGML_TYPE_Q4_0, kTinyK);
                ggml_backend_tensor_set(x_list[static_cast<size_t>(r)], zero_x.data(), 0, zero_x.size() * sizeof(float));
                if (is_mmid) {
                    ggml_backend_tensor_set(ids_list[static_cast<size_t>(r)], tiny_ids.data(), 0, tiny_ids.size() * sizeof(int32_t));
                }
            }
            return measure_graph_mean_us(cuda.get(), gf, 4, 24);
        };

        const double t1 = run_tiny(1);
        const double t6 = run_tiny(kStack);
        out_launch_us = std::max(0.5, (t6 - t1) / static_cast<double>(kStack - 1));
        out_sync_us   = std::max(0.0, t1 - out_launch_us);
    };

    double sync_mm_us = 0.0, launch_mm_us = 0.0;
    double sync_mmid_us = 0.0, launch_mmid_us = 0.0;
    calibrate_launch(false, sync_mm_us, launch_mm_us);
    calibrate_launch(true, sync_mmid_us, launch_mmid_us);
    prof.gpu_kernel_launch_us = launch_mmid_us;

    // 24-point grid across 10 allocation groups:
    //   Dense mul_mat: 8 points (M sweep on Q4_0 + IQ3_XXS, shape sweep at M=1)
    //   Sparse mul_mat_id: 16 points (M sweep on IQ4_NL + IQ3_XXS, Q4_0/Q4_K, topk sweep, (N,K) sweep)
    const std::vector<GpuSurfaceGroupSpec> groups = {
        {"mul_mat",    GGML_TYPE_Q4_0,    "Q4_0",    4096, 4096,  1, {{1, 1}, {4, 1}, {16, 1}, {64, 1}}},
        {"mul_mat",    GGML_TYPE_IQ3_XXS, "IQ3_XXS", 4096, 4096,  1, {{1, 1}, {64, 1}}},
        {"mul_mat",    GGML_TYPE_Q4_0,    "Q4_0",    2048, 8192,  1, {{1, 1}}},
        {"mul_mat",    GGML_TYPE_Q4_0,    "Q4_0",    5120, 5120,  1, {{1, 1}}},

        {"mul_mat_id", GGML_TYPE_IQ4_NL,  "IQ4_NL",  1408, 2048, 64, {{1, 6}, {2, 6}, {4, 6}, {16, 6}, {64, 6}, {1, 2}, {1, 4}, {1, 8}}},
        {"mul_mat_id", GGML_TYPE_IQ3_XXS, "IQ3_XXS", 2048, 1536, 64, {{1, 4}, {4, 4}, {16, 4}, {64, 4}}},
        {"mul_mat_id", GGML_TYPE_Q4_0,    "Q4_0",    1408, 2048, 64, {{1, 6}}},
        {"mul_mat_id", GGML_TYPE_Q4_K,    "Q4_K",    1408, 2048, 64, {{1, 6}}},
        {"mul_mat_id", GGML_TYPE_IQ3_XXS, "IQ3_XXS", 1024, 1024, 64, {{1, 4}}},
        {"mul_mat_id", GGML_TYPE_IQ3_XXS, "IQ3_XXS", 2048, 4096, 64, {{1, 4}}},
    };

    for (const auto & g : groups) {
        const bool is_mmid = (g.op == "mul_mat_id");
        const size_t single_slice_b = ggml_row_size(g.type, g.K) * static_cast<size_t>(g.N);
        // For dense ops, allocate R independent weight tensors totaling >48 MiB to exceed GPU L2.
        // For sparse mul_mat_id, n_experts=64 already holds >L2; stack 4 disjoint topk slices.
        const int n_weight_tensors = is_mmid ? 1 : std::clamp(static_cast<int>(56ULL * 1024ULL * 1024ULL / std::max<size_t>(1, single_slice_b)), 4, 8);

        const size_t w_meta_sz = ggml_tensor_overhead() * static_cast<size_t>(n_weight_tensors + 4);
        ggml_context_ptr w_ctx(ggml_init({ w_meta_sz, nullptr, true }));
        std::vector<struct ggml_tensor *> w_tensors(static_cast<size_t>(n_weight_tensors));
        for (int i = 0; i < n_weight_tensors; ++i) {
            w_tensors[static_cast<size_t>(i)] = is_mmid
                ? ggml_new_tensor_3d(w_ctx.get(), g.type, g.K, g.N, g.n_experts)
                : ggml_new_tensor_2d(w_ctx.get(), g.type, g.K, g.N);
        }
        ggml_backend_buffer_ptr w_buf(ggml_backend_alloc_ctx_tensors(w_ctx.get(), cuda.get()));
        if (!w_buf) {
            continue;
        }
        for (auto * wt : w_tensors) {
            populate_quant_tensor_finite(wt, g.type, g.K);
        }

        for (const auto & mt : g.m_topk_points) {
            const int M    = mt.first;
            const int topk = mt.second;
            // Choose stack count R_ops so experts across stacked mul_mat_id ops remain strictly disjoint
            // (eliminating intra-graph L2 cache hits between r and r+1).
            const int R_ops = is_mmid
                ? std::max(1, std::min(4, g.n_experts / std::max(1, M * topk)))
                : n_weight_tensors;

            const size_t g_meta_sz = ggml_tensor_overhead() * static_cast<size_t>(R_ops * 4 + 16) + ggml_graph_overhead_custom(R_ops * 2 + 8, false);
            ggml_context_ptr g_ctx(ggml_init({ g_meta_sz, nullptr, true }));
            struct ggml_cgraph * gf = ggml_new_graph_custom(g_ctx.get(), R_ops * 2 + 8, false);

            std::vector<struct ggml_tensor *> b_list(static_cast<size_t>(R_ops));
            std::vector<struct ggml_tensor *> ids_list(static_cast<size_t>(R_ops), nullptr);
            for (int r = 0; r < R_ops; ++r) {
                if (is_mmid) {
                    b_list[static_cast<size_t>(r)]   = ggml_new_tensor_3d(g_ctx.get(), GGML_TYPE_F32, g.K, 1, M);
                    ids_list[static_cast<size_t>(r)] = ggml_new_tensor_2d(g_ctx.get(), GGML_TYPE_I32, topk, M);
                    struct ggml_tensor * out = ggml_mul_mat_id(
                        g_ctx.get(), w_tensors[0], b_list[static_cast<size_t>(r)], ids_list[static_cast<size_t>(r)]);
                    ggml_build_forward_expand(gf, out);
                } else {
                    b_list[static_cast<size_t>(r)] = ggml_new_tensor_2d(g_ctx.get(), GGML_TYPE_F32, g.K, M);
                    struct ggml_tensor * out = ggml_mul_mat(
                        g_ctx.get(), w_tensors[static_cast<size_t>(r)], b_list[static_cast<size_t>(r)]);
                    ggml_build_forward_expand(gf, out);
                }
            }

            ggml_backend_buffer_ptr io_buf(ggml_backend_alloc_ctx_tensors(g_ctx.get(), cuda.get()));
            if (!io_buf) {
                continue;
            }

            std::vector<float> b_data(static_cast<size_t>(g.K) * static_cast<size_t>(M), 0.01f);
            for (int r = 0; r < R_ops; ++r) {
                ggml_backend_tensor_set(b_list[static_cast<size_t>(r)], b_data.data(), 0, b_data.size() * sizeof(float));
                if (is_mmid) {
                    std::vector<int32_t> ids_data(static_cast<size_t>(M) * static_cast<size_t>(topk));
                    const int base_exp = r * M * topk;
                    for (int m = 0; m < M; ++m) {
                        for (int k = 0; k < topk; ++k) {
                            ids_data[static_cast<size_t>(m * topk + k)] =
                                (base_exp + m * topk + k) % g.n_experts;
                        }
                    }
                    ggml_backend_tensor_set(ids_list[static_cast<size_t>(r)], ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
                }
            }

            const double t_graph_us = measure_graph_mean_us(cuda.get(), gf, 2, 10);
            const double sync_us    = is_mmid ? sync_mmid_us : sync_mm_us;
            const double launch_us  = is_mmid ? launch_mmid_us : launch_mm_us;
            const double per_op_us  = std::max(0.5, (t_graph_us - sync_us) / static_cast<double>(R_ops));
            const double net_exec_us = std::max(0.25, per_op_us - launch_us);

            double active_weight_bytes = 0.0;
            double active_io_bytes     = 0.0;
            if (is_mmid) {
                const int unique_experts = std::min(g.n_experts, M * topk);
                active_weight_bytes = static_cast<double>(unique_experts) * static_cast<double>(single_slice_b);
                active_io_bytes     = static_cast<double>(M) * static_cast<double>(g.K + topk * g.N) * sizeof(float);
            } else {
                active_weight_bytes = static_cast<double>(single_slice_b);
                active_io_bytes     = static_cast<double>(M) * static_cast<double>(g.K + g.N) * sizeof(float);
            }
            const double total_active_bytes = active_weight_bytes + active_io_bytes;

            GpuKernelSurfacePoint pt;
            pt.op                = g.op;
            pt.quant             = g.quant_name;
            pt.M                 = M;
            pt.N                 = g.N;
            pt.K                 = g.K;
            pt.topk              = topk;
            pt.n_experts         = g.n_experts;
            pt.achieved_gbps     = total_active_bytes / (net_exec_us * 1e3);
            pt.launch_latency_us = launch_us;
            prof.gpu_kernel_surface.push_back(std::move(pt));
        }
    }
}
#endif // GGML_USE_CUDA

} // namespace

HostRooflineKey HostRooflineBench::detect_machine_key(const std::string & storage_dir) {
    HostRooflineKey key;
    key.cpu_model    = probe_cpu_model();
    key.ram_total_mb = probe_ram_total_mb();
    key.storage_path = resolve_storage_dir(storage_dir);

#ifdef GGML_USE_CUDA
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            key.gpu_name = prop.name;
        }
    }
    cudaDriverGetVersion(&key.cuda_driver_version);
    cudaRuntimeGetVersion(&key.cuda_runtime_version);
#endif
    if (key.gpu_name.empty()) {
        key.gpu_name = "CPU-Only";
    }
    return key;
}

HostRooflineProfile HostRooflineBench::run_live(const std::string & storage_dir) {
    const auto t_bench_start = SteadyClock::now();

    HostRooflineProfile prof;
    prof.timestamp = iso_timestamp_now();
    prof.key       = detect_machine_key(storage_dir);

#ifdef GGML_USE_CUDA
    int dev_count = 0;
    const bool has_cuda = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
#else
    const bool has_cuda = false;
#endif

#ifdef GGML_USE_CUDA
    // 1e: Measure base CUDA context overhead BEFORE creating/allocating CUDA buffers.
    if (has_cuda) {
        const double before_used_mb = probe_nvidia_smi_used_mb();
        const cudaError_t ctx_err = cudaFree(0);
        size_t free_after = 0;
        size_t total_after = 0;
        if (ctx_err == cudaSuccess && cudaMemGetInfo(&free_after, &total_after) == cudaSuccess) {
            const double after_used_mb = static_cast<double>(total_after - free_after) / (1024.0 * 1024.0);
            if (g_cached_ctx_overhead_mb > 0.0) {
                prof.cuda_context_overhead_mb = g_cached_ctx_overhead_mb;
            } else if (before_used_mb >= 0.0 && after_used_mb > before_used_mb + 20.0) {
                prof.cuda_context_overhead_mb = after_used_mb - before_used_mb;
                g_cached_ctx_overhead_mb = prof.cuda_context_overhead_mb;
            } else if (after_used_mb > 0.0) {
                prof.cuda_context_overhead_mb = after_used_mb;
                g_cached_ctx_overhead_mb = prof.cuda_context_overhead_mb;
            }
        }
    }

    // 1a: Sustained VRAM D2D bandwidth (256 MiB > GPU L2)
    if (has_cuda) {
        size_t free_b = 0;
        size_t total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const size_t d2d_bytes = (free_b > 768ULL * 1024ULL * 1024ULL)
            ? (256ULL * 1024ULL * 1024ULL)
            : (free_b > 192ULL * 1024ULL * 1024ULL ? 64ULL * 1024ULL * 1024ULL : 16ULL * 1024ULL * 1024ULL);

        CudaDeviceBuffer src(d2d_bytes);
        CudaDeviceBuffer dst(d2d_bytes);
        if (src.ptr && dst.ptr) {
            cudaMemset(src.ptr, 0x5A, d2d_bytes);
            cudaMemcpyAsync(dst.ptr, src.ptr, d2d_bytes, cudaMemcpyDeviceToDevice);
            cudaDeviceSynchronize();

            constexpr int kIters = 6;
            const auto t0 = SteadyClock::now();
            for (int i = 0; i < kIters; ++i) {
                cudaMemcpyAsync(dst.ptr, src.ptr, d2d_bytes, cudaMemcpyDeviceToDevice);
            }
            cudaDeviceSynchronize();
            const auto t1 = SteadyClock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            if (sec > 0.0) {
                // D2D reads src + writes dst = 2 * d2d_bytes DRAM traffic per copy
                prof.vram_bw_gbps = (2.0 * static_cast<double>(d2d_bytes) * kIters) / (sec * 1e9);
            }
        }
    }

    // 1d: Pinned H2D DMA bandwidth + per-transfer launch overhead at top-k = 4 concurrency
    if (has_cuda) {
        constexpr int kTopK = 4;
        constexpr size_t kLargeTransfer = 1ULL * 1024ULL * 1024ULL;
        constexpr size_t kSmallTransfer = 4096ULL;

        CudaPinnedBuffer h_pool(static_cast<size_t>(kTopK) * kLargeTransfer);
        CudaDeviceBuffer d_pool(static_cast<size_t>(kTopK) * kLargeTransfer);
        std::vector<cudaStream_t> streams(kTopK, nullptr);
        bool dma_ok = (h_pool.ptr != nullptr && d_pool.ptr != nullptr);
        if (dma_ok) {
            std::memset(h_pool.ptr, 0x37, h_pool.bytes);
            for (int k = 0; k < kTopK; ++k) {
                if (cudaStreamCreateWithFlags(&streams[static_cast<size_t>(k)], cudaStreamNonBlocking) != cudaSuccess) {
                    dma_ok = false;
                    break;
                }
            }
        }

        if (dma_ok) {
            auto * h_base = static_cast<uint8_t *>(h_pool.ptr);
            auto * d_base = static_cast<uint8_t *>(d_pool.ptr);
            auto run_h2d_batches = [&](size_t transfer_bytes, int iters) -> double {
                const auto t0 = SteadyClock::now();
                for (int it = 0; it < iters; ++it) {
                    for (int k = 0; k < kTopK; ++k) {
                        const size_t off = static_cast<size_t>(k) * kLargeTransfer;
                        cudaMemcpyAsync(d_base + off, h_base + off, transfer_bytes,
                                        cudaMemcpyHostToDevice, streams[static_cast<size_t>(k)]);
                    }
                    for (int k = 0; k < kTopK; ++k) {
                        cudaStreamSynchronize(streams[static_cast<size_t>(k)]);
                    }
                }
                const auto t1 = SteadyClock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            };

            // Warmup 4-stream H2D DMA
            (void) run_h2d_batches(kLargeTransfer, 1);

            const double small_batch_us = run_h2d_batches(kSmallTransfer, 64);
            const double large_batch_us = run_h2d_batches(kLargeTransfer, 32);

            const double total_batch_bytes = static_cast<double>(kTopK) * static_cast<double>(kLargeTransfer);
            const double delta_bytes       = static_cast<double>(kTopK) * static_cast<double>(kLargeTransfer - kSmallTransfer);
            const double delta_us          = large_batch_us - small_batch_us;
            if (delta_us > 5.0) {
                prof.h2d_dma_gbps = delta_bytes / (delta_us * 1e-6 * 1e9);
            } else if (large_batch_us > 0.0) {
                prof.h2d_dma_gbps = total_batch_bytes / (large_batch_us * 1e-6 * 1e9);
            }
            // Per-transfer launch overhead inside a top-k=4 concurrent DMA batch.
            const double payload_us_small = (prof.h2d_dma_gbps > 0.0)
                ? (static_cast<double>(kTopK) * static_cast<double>(kSmallTransfer)) / (prof.h2d_dma_gbps * 1e3)
                : 0.0;
            prof.h2d_launch_overhead_us = std::max(0.0, (small_batch_us - payload_us_small) / kTopK);
        }

        for (cudaStream_t s : streams) {
            if (s) {
                cudaStreamDestroy(s);
            }
        }
    }
#endif // GGML_USE_CUDA

    // 1b + 1c: Host DDR5 streaming & scattered 1 MiB random reads across 256 MiB (> 24 MiB L3) at top-k=4
    constexpr size_t kWorkingSetBytes = 256ULL * 1024ULL * 1024ULL;
    constexpr size_t kExpertReadBytes = 1ULL * 1024ULL * 1024ULL;
    constexpr int    kScatterTopK     = 4;

    std::vector<int> pcore_ids;
    detect_pcore_ids(pcore_ids);
    const int n_stream_threads = pcore_ids.empty()
        ? 6
        : std::clamp(static_cast<int>(pcore_ids.size()), 2, 12);

    ThpBuffer thp(kWorkingSetBytes);
    if (thp.ptr) {
        auto * thp_bytes = static_cast<uint8_t *>(thp.ptr);
        fill_non_zero_parallel(thp_bytes, kWorkingSetBytes, n_stream_threads);

        // 1b: Streaming DDR5 bandwidth
        prof.host_ddr5_bw_gbps = measure_host_ddr5_streaming_gbps(thp_bytes, kWorkingSetBytes, n_stream_threads, pcore_ids);

        // 1c(i): 2 MiB THP anonymous scattered random 1 MiB reads
        prof.thp_scatter = measure_mem_scatter(
            thp_bytes, kWorkingSetBytes, kExpertReadBytes, kScatterTopK,
            128, 0x1122334455667788ULL);

        // 1c(ii) + 1c(iii): Backed on real storage_path (NVMe)
        TempFileGuard tmp_file;
        tmp_file.path = (fs::path(prof.key.storage_path) / (".sandwich_roofline_" + std::to_string(getpid()) + ".bin")).string();
        tmp_file.fd = open(tmp_file.path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (tmp_file.fd >= 0 && write_all(tmp_file.fd, thp_bytes, kWorkingSetBytes)) {
            fsync(tmp_file.fd);

            // 1c(ii): 4 KiB page-cache-hot mmap
            {
                posix_fadvise(tmp_file.fd, 0, static_cast<off_t>(kWorkingSetBytes), POSIX_FADV_WILLNEED);
                MmapGuard map;
                map.ptr = mmap(nullptr, kWorkingSetBytes, PROT_READ, MAP_SHARED, tmp_file.fd, 0);
                if (map.ptr != MAP_FAILED) {
                    map.len = kWorkingSetBytes;
#ifdef MADV_NOHUGEPAGE
                    madvise(map.ptr, kWorkingSetBytes, MADV_NOHUGEPAGE);
#endif
                    madvise(map.ptr, kWorkingSetBytes, MADV_RANDOM);

                    // Touch 1 byte per 4 KiB page to ensure hot PTEs + page-cache residency
                    const auto * mbytes = static_cast<const uint8_t *>(map.ptr);
                    uint64_t fault_sum = 0;
                    for (size_t off = 0; off < kWorkingSetBytes; off += 4096ULL) {
                        fault_sum += mbytes[off];
                    }
                    g_stream_sink = fault_sum;

                    prof.mmap_hot_scatter = measure_mem_scatter(
                        mbytes, kWorkingSetBytes, kExpertReadBytes, kScatterTopK,
                        128, 0x8877665544332211ULL);
                }
                map.release();
            }

            // 1c(iii): Cold NVMe via io_uring or pread after dropping clean page cache for this file
            close(tmp_file.fd);
            tmp_file.fd = open(tmp_file.path.c_str(), O_RDONLY);
            if (tmp_file.fd >= 0) {
                posix_fadvise(tmp_file.fd, 0, static_cast<off_t>(kWorkingSetBytes), POSIX_FADV_DONTNEED);
                posix_fadvise(tmp_file.fd, 0, static_cast<off_t>(kWorkingSetBytes), POSIX_FADV_RANDOM);
                prof.nvme_cold_scatter = measure_nvme_cold_scatter(
                    tmp_file.fd, kWorkingSetBytes, kExpertReadBytes, kScatterTopK,
                    16, prof.nvme_backend);
            }
        }
    }

    // 2a: Single-threaded L2 CPU vec_dot ALU cost + private-L2 multi-thread scaling check
    measure_cpu_vec_dot_alu(prof, pcore_ids);

    // 2b: Real ggml-cuda dense mul_mat & sparse mul_mat_id kernel efficiency surface
#ifdef GGML_USE_CUDA
    if (has_cuda) {
        measure_gpu_kernel_surface(prof);
    }
#else
    (void) has_cuda;
#endif

    const auto t_bench_end = SteadyClock::now();
    prof.benchmark_duration_ms = std::chrono::duration<double, std::milli>(t_bench_end - t_bench_start).count();
    return prof;
}

HostRooflineProfile HostRooflineBench::load_or_run(
    bool force_rebench,
    const std::string & cache_path,
    const std::string & storage_dir) {

    const std::string resolved_storage = resolve_storage_dir(storage_dir);
    const HostRooflineKey expected_key = detect_machine_key(resolved_storage);

    if (!force_rebench) {
        if (const auto cached = HostRooflineProfile::load_if_matches(expected_key, cache_path)) {
            return *cached;
        }
    }

    const HostRooflineProfile fresh = run_live(resolved_storage);
    if (fresh.valid()) {
        (void) fresh.save(cache_path);
    }
    return fresh;
}

} // namespace dispatch
} // namespace sandwich
