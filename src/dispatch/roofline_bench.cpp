#include "roofline_bench.hpp"
#include "runtime_memory_cache.hpp"
#include "unified_planner.hpp"

#include <cuda_runtime.h>

#ifdef GGML_USE_IO_URING
#include <liburing.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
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

double measure_host_ddr5_streaming_gbps(const uint8_t * buf, size_t total_bytes, int n_threads) {
    const int threads = std::max(1, n_threads);
    auto run_pass = [&]() -> double {
        std::atomic<uint64_t> sink{0};
        const size_t chunk = (total_bytes / static_cast<size_t>(threads)) & ~size_t{63};
        const auto t0 = SteadyClock::now();
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            const size_t begin = static_cast<size_t>(t) * chunk;
            const size_t end   = (t == threads - 1) ? total_bytes : (begin + chunk);
            workers.emplace_back([buf, begin, end, &sink]() {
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
            });
        }
        for (auto & w : workers) {
            w.join();
        }
        const auto t1 = SteadyClock::now();
        g_stream_sink = sink.load(std::memory_order_relaxed);
        return std::chrono::duration<double>(t1 - t0).count();
    };

    // Warmup
    (void) run_pass();
    constexpr int kPasses = 4;
    double elapsed_sec = 0.0;
    for (int p = 0; p < kPasses; ++p) {
        elapsed_sec += run_pass();
    }
    return (static_cast<double>(total_bytes) * kPasses) / (std::max(1e-9, elapsed_sec) * 1e9);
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

double g_cached_ctx_overhead_mb = -1.0;

} // namespace

HostRooflineKey HostRooflineBench::detect_machine_key(const std::string & storage_dir) {
    HostRooflineKey key;
    key.cpu_model    = probe_cpu_model();
    key.ram_total_mb = probe_ram_total_mb();
    key.storage_path = resolve_storage_dir(storage_dir);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            key.gpu_name = prop.name;
        }
    }
    if (key.gpu_name.empty()) {
        key.gpu_name = "CPU-Only";
    }
    cudaDriverGetVersion(&key.cuda_driver_version);
    cudaRuntimeGetVersion(&key.cuda_runtime_version);
    return key;
}

HostRooflineProfile HostRooflineBench::run_live(const std::string & storage_dir) {
    const auto t_bench_start = SteadyClock::now();

    HostRooflineProfile prof;
    prof.timestamp = iso_timestamp_now();
    prof.key       = detect_machine_key(storage_dir);

    int dev_count = 0;
    const bool has_cuda = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);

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
        prof.host_ddr5_bw_gbps = measure_host_ddr5_streaming_gbps(thp_bytes, kWorkingSetBytes, n_stream_threads);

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
