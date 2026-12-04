#include "runtime_memory_cache.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace sandwich {
namespace dispatch {

namespace {

constexpr uint64_t FNV1A_OFFSET_BASIS = 14695981039346656037ULL;
constexpr uint64_t FNV1A_PRIME        = 1099511628211ULL;

void fnv1a_bytes(uint64_t & h, const void * data, size_t len) noexcept {
    const auto * bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= FNV1A_PRIME;
    }
}

void fnv1a_u64(uint64_t & h, uint64_t v) noexcept {
    fnv1a_bytes(h, &v, sizeof(v));
}

void fnv1a_str(uint64_t & h, const std::string & s) noexcept {
    const uint64_t len = static_cast<uint64_t>(s.size());
    fnv1a_u64(h, len);
    if (!s.empty()) {
        fnv1a_bytes(h, s.data(), s.size());
    }
}

std::string current_iso_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm_buf) == 0) {
        return "";
    }
    return std::string(buf);
}

std::atomic<uint64_t> g_atomic_seq{0};

bool write_file_atomic(const std::string & path, const std::string & contents) {
    std::error_code ec;
    const fs::path target(path);
    if (target.has_parent_path()) {
        fs::create_directories(target.parent_path(), ec);
        if (ec) {
            return false;
        }
    }

#ifdef _WIN32
    const long pid = static_cast<long>(_getpid());
#else
    const long pid = static_cast<long>(getpid());
#endif
    const uint64_t seq = g_atomic_seq.fetch_add(1, std::memory_order_relaxed);
    const fs::path tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);

    {
        std::ofstream out(tmp_path, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
            return false;
        }
        out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        out.flush();
        if (!out.good()) {
            fs::remove(tmp_path, ec);
            return false;
        }
    }

    fs::rename(tmp_path, target, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return false;
    }
    return true;
}

json key_to_json(const RuntimeMemoryKey & k) {
    return json{
        {"model_fingerprint", k.model_fingerprint},
        {"n_ctx",             k.n_ctx},
        {"n_ubatch",          k.n_ubatch},
        {"kv_type_k",         k.kv_type_k},
        {"kv_type_v",         k.kv_type_v},
    };
}

RuntimeMemoryKey key_from_json(const json & j) {
    RuntimeMemoryKey k;
    k.model_fingerprint = j.value("model_fingerprint", "");
    k.n_ctx             = j.value("n_ctx", 4096);
    k.n_ubatch          = j.value("n_ubatch", 512);
    k.kv_type_k         = j.value("kv_type_k", "turbo4");
    k.kv_type_v         = j.value("kv_type_v", "turbo4");
    return k;
}

json entry_to_json_obj(const RuntimeMemoryEntry & e) {
    return json{
        {"key",                 key_to_json(e.key)},
        {"lazy_vmm_commit_mb",  e.lazy_vmm_commit_mb},
        {"driver_overhead_mb",  e.driver_overhead_mb},
        {"alloc_post_load_mb",  e.alloc_post_load_mb},
        {"alloc_peak_mb",       e.alloc_peak_mb},
        {"driver_post_load_mb", e.driver_post_load_mb},
        {"free_at_start_mb",    e.free_at_start_mb},
        {"timestamp",           e.timestamp},
    };
}

std::optional<RuntimeMemoryEntry> entry_from_json_obj(const json & j) {
    if (!j.is_object() || !j.contains("key") || !j.at("key").is_object()) {
        return std::nullopt;
    }
    RuntimeMemoryEntry e;
    e.key                 = key_from_json(j.at("key"));
    e.lazy_vmm_commit_mb  = j.value("lazy_vmm_commit_mb", -1.0);
    e.driver_overhead_mb  = j.value("driver_overhead_mb", -1.0);
    e.alloc_post_load_mb  = j.value("alloc_post_load_mb", 0.0);
    e.alloc_peak_mb       = j.value("alloc_peak_mb", 0.0);
    e.driver_post_load_mb = j.value("driver_post_load_mb", 0.0);
    e.free_at_start_mb    = j.value("free_at_start_mb", 0.0);
    e.timestamp           = j.value("timestamp", "");
    if (!e.valid()) {
        return std::nullopt;
    }
    return e;
}

} // namespace

std::string get_sandwich_config_dir() {
    if (const char * override_dir = std::getenv("SANDWICH_CONFIG_DIR");
        override_dir != nullptr && override_dir[0] != '\0') {
        std::error_code ec;
        fs::create_directories(override_dir, ec);
        return std::string(override_dir);
    }
    const char * home = std::getenv("HOME");
    if (!home) {
        home = "/tmp";
    }
    const fs::path dir = fs::path(home) / ".config" / "sandwich";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir.string();
}

std::string canonical_kv_type_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_TURBO4_0: return "turbo4";
        case GGML_TYPE_TURBO3_0: return "turbo3";
        case GGML_TYPE_TURBO2_0: return "turbo2";
        default: {
            const char * name = ggml_type_name(t);
            return name ? std::string(name) : "unknown";
        }
    }
}

std::string compute_model_file_fingerprint(const std::string & model_path) {
    if (model_path.empty()) {
        return "";
    }

    uint64_t h = FNV1A_OFFSET_BASIS;
    std::error_code ec;
    const fs::path p(model_path);
    const fs::path canon = fs::weakly_canonical(p, ec);
    const std::string basename = ec ? p.filename().string() : canon.filename().string();
    fnv1a_str(h, basename);

    if (fs::exists(p, ec) && fs::is_regular_file(p, ec)) {
        const uint64_t fsz = fs::file_size(p, ec);
        if (!ec) {
            fnv1a_u64(h, fsz);
        }
        std::ifstream f(p, std::ios::binary);
        if (f.is_open()) {
            std::vector<char> hdr(65536);
            f.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            const std::streamsize got = f.gcount();
            if (got > 0) {
                fnv1a_bytes(h, hdr.data(), static_cast<size_t>(got));
            }
        }
    } else {
        fnv1a_str(h, model_path);
    }

    char hex[32];
    std::snprintf(hex, sizeof(hex), "fnv1a64:%016llx", static_cast<unsigned long long>(h));
    return std::string(hex);
}

std::string RuntimeMemoryKey::canonical_key_string() const {
    const int32_t eff_ctx    = (n_ctx > 0) ? n_ctx : 4096;
    const int32_t eff_ubatch = (n_ubatch > 0) ? n_ubatch : 512;
    return model_fingerprint + "|" + std::to_string(eff_ctx) + "|" +
           std::to_string(eff_ubatch) + "|" + kv_type_k + "|" + kv_type_v;
}

bool RuntimeMemoryKey::valid() const noexcept {
    return !model_fingerprint.empty() && n_ctx > 0 && n_ubatch > 0 &&
           !kv_type_k.empty() && !kv_type_v.empty();
}

bool RuntimeMemoryEntry::valid() const noexcept {
    return key.valid() &&
           std::isfinite(lazy_vmm_commit_mb)  && lazy_vmm_commit_mb >= 0.0 &&
           std::isfinite(driver_overhead_mb)  && driver_overhead_mb >= 0.0 &&
           driver_overhead_mb <= RuntimeMemoryCache::MAX_PLAUSIBLE_DRIVER_OVERHEAD_MB &&
           std::isfinite(alloc_post_load_mb)  && alloc_post_load_mb >= 0.0 &&
           std::isfinite(alloc_peak_mb)       && alloc_peak_mb >= alloc_post_load_mb &&
           std::isfinite(driver_post_load_mb) && driver_post_load_mb >= 0.0 &&
           std::isfinite(free_at_start_mb)    && free_at_start_mb >= 0.0;
}

bool RuntimeMemoryCache::is_clean_sample(
    const RuntimeMemoryEntry & entry,
    double total_vram_mb,
    double base_ctx_mb,
    std::string * reject_reason) {

    auto fail = [&](const std::string & msg) {
        if (reject_reason) {
            *reject_reason = msg;
        }
        return false;
    };

    if (!entry.key.valid()) {
        return fail("invalid cache key");
    }
    if (!std::isfinite(entry.driver_overhead_mb) ||
        entry.driver_overhead_mb < 0.0 ||
        entry.driver_overhead_mb > MAX_PLAUSIBLE_DRIVER_OVERHEAD_MB) {
        return fail("implausible driver_overhead_mb");
    }
    if (!std::isfinite(entry.alloc_post_load_mb) || !std::isfinite(entry.alloc_peak_mb) ||
        entry.alloc_peak_mb < entry.alloc_post_load_mb) {
        return fail("allocator_peak < allocator_post_load");
    }
    if (!std::isfinite(entry.lazy_vmm_commit_mb) || entry.lazy_vmm_commit_mb < 0.0) {
        return fail("negative lazy_vmm_commit_mb");
    }
    if (total_vram_mb > 0.0) {
        const double min_clean_free_mb = total_vram_mb - std::max(0.0, base_ctx_mb) - STARTUP_VRAM_CONTENTION_TOLERANCE_MB;
        if (!std::isfinite(entry.free_at_start_mb) || entry.free_at_start_mb < min_clean_free_mb) {
            return fail("contended free_at_start_mb below clean baseline");
        }
    }
    return true;
}

std::string RuntimeMemoryCache::default_cache_path() {
    if (const char * env_path = std::getenv("SANDWICH_RUNTIME_MEM_CACHE");
        env_path != nullptr && env_path[0] != '\0') {
        return std::string(env_path);
    }
    return (fs::path(get_sandwich_config_dir()) / "runtime_memory_cache.json").string();
}

std::optional<RuntimeMemoryEntry> RuntimeMemoryCache::lookup(
    const RuntimeMemoryKey & key,
    const std::string & cache_path) {

    if (!key.valid() || cache_path.empty()) {
        return std::nullopt;
    }

    std::ifstream in(cache_path);
    if (!in.is_open()) {
        return std::nullopt;
    }

    try {
        json root = json::parse(in);
        if (!root.is_object() || !root.contains("entries") || !root.at("entries").is_object()) {
            return std::nullopt;
        }
        const std::string ks = key.canonical_key_string();
        const auto & entries = root.at("entries");
        if (!entries.contains(ks)) {
            return std::nullopt;
        }
        return entry_from_json_obj(entries.at(ks));
    } catch (...) {
        return std::nullopt;
    }
}

bool RuntimeMemoryCache::upsert(
    const RuntimeMemoryEntry & entry,
    const std::string & cache_path,
    double total_vram_mb,
    double base_ctx_mb) {

    if (!entry.valid() || !is_clean_sample(entry, total_vram_mb, base_ctx_mb) || cache_path.empty()) {
        return false;
    }

    json root;
    root["schema_version"] = 1;
    root["entries"]        = json::object();

    {
        std::ifstream in(cache_path);
        if (in.is_open()) {
            try {
                json existing = json::parse(in);
                if (existing.is_object() && existing.contains("entries") && existing.at("entries").is_object()) {
                    root["entries"] = existing.at("entries");
                }
            } catch (...) {
                // Corrupt existing file: overwrite with clean structure
            }
        }
    }

    RuntimeMemoryEntry stamped = entry;
    if (stamped.timestamp.empty()) {
        stamped.timestamp = current_iso_timestamp();
    }
    root["entries"][stamped.key.canonical_key_string()] = entry_to_json_obj(stamped);

    return write_file_atomic(cache_path, root.dump(2) + "\n");
}

std::string RuntimeMemoryCache::entry_to_json(const RuntimeMemoryEntry & entry) {
    return entry_to_json_obj(entry).dump(2);
}

std::optional<RuntimeMemoryEntry> RuntimeMemoryCache::entry_from_json(const std::string & json_str) {
    try {
        return entry_from_json_obj(json::parse(json_str));
    } catch (...) {
        return std::nullopt;
    }
}

} // namespace dispatch
} // namespace sandwich
