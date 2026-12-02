#include "model_scanner.hpp"
#include "hardware_profiler.hpp"
#include "common.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <iostream>
#include <filesystem>
#include <chrono>
#include <algorithm>
#include <regex>
#include <thread>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace sandwich {
namespace dispatch {

std::string ModelScanner::get_cache_path() {
    return (fs::path(HardwareProfiler::get_config_dir()) / "model_cache.json").string();
}

bool ModelScanner::cache_exists() {
    std::error_code ec;
    return fs::exists(get_cache_path(), ec);
}

bool ModelScanner::is_cache_fresh(int max_age_seconds) {
    std::string path = get_cache_path();
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        return false;
    }
    auto now = std::time(nullptr);
    return (now - st.st_mtime) < max_age_seconds;
}

std::string ModelCatalog::to_json() const {
    json j;
    j["scan_timestamp"] = scan_timestamp;
    j["scanned_paths"]   = scanned_paths;

    auto serialize_model = [](const ModelMetadata & m) {
        json item;
        item["file_path"]           = m.file_path;
        item["filename"]            = m.filename;
        item["display_name"]        = m.display_name;
        item["architecture"]        = m.architecture;
        item["quantization"]        = m.quantization;
        item["size_bytes"]          = m.size_bytes;
        item["size_gb"]             = m.size_gb;
        item["total_layers"]        = m.total_layers;
        item["expert_count"]        = m.expert_count;
        item["active_experts"]      = m.active_experts;
        item["context_length"]      = m.context_length;
        item["is_moe"]              = m.is_moe;
        item["is_drafter"]          = m.is_drafter;
        item["drafter_target"]      = m.drafter_target;
        item["last_modified_epoch"] = m.last_modified_epoch;
        if (m.descriptor.valid) {
            item["descriptor"] = json::parse(m.descriptor.to_json());
        }
        return item;
    };

    json m_arr = json::array();
    for (const auto & m : models) {
        m_arr.push_back(serialize_model(m));
    }
    j["models"] = m_arr;

    json d_arr = json::array();
    for (const auto & d : drafters) {
        d_arr.push_back(serialize_model(d));
    }
    j["drafters"] = d_arr;

    return j.dump(4);
}

ModelCatalog ModelCatalog::from_json(const std::string & json_str) {
    ModelCatalog cat;
    try {
        json j = json::parse(json_str);
        cat.scan_timestamp = j.value("scan_timestamp", 0LL);
        if (j.contains("scanned_paths") && j["scanned_paths"].is_array()) {
            for (const auto & p : j["scanned_paths"]) {
                cat.scanned_paths.push_back(p.get<std::string>());
            }
        }

        auto deserialize_model = [](const json & item) {
            ModelMetadata m;
            m.file_path           = item.value("file_path", "");
            m.filename            = item.value("filename", "");
            m.display_name        = item.value("display_name", "");
            m.architecture        = item.value("architecture", "UNKNOWN");
            m.quantization        = item.value("quantization", "UNKNOWN");
            m.size_bytes          = item.value("size_bytes", 0ULL);
            m.size_gb             = item.value("size_gb", 0.0);
            m.total_layers        = item.value("total_layers", 0);
            m.expert_count        = item.value("expert_count", 0);
            m.active_experts      = item.value("active_experts", 0);
            m.context_length      = item.value("context_length", 0);
            m.is_moe              = item.value("is_moe", false);
            m.is_drafter          = item.value("is_drafter", false);
            m.drafter_target      = item.value("drafter_target", "");
            m.last_modified_epoch = item.value("last_modified_epoch", 0LL);
            if (item.contains("descriptor") && item["descriptor"].is_object()) {
                m.descriptor = ModelCapabilityDescriptor::from_json(item["descriptor"].dump());
            }
            return m;
        };

        if (j.contains("models") && j["models"].is_array()) {
            for (const auto & item : j["models"]) {
                cat.models.push_back(deserialize_model(item));
            }
        }
        if (j.contains("drafters") && j["drafters"].is_array()) {
            for (const auto & item : j["drafters"]) {
                cat.drafters.push_back(deserialize_model(item));
            }
        }
    } catch (...) {
        // Return empty on parse failure
    }
    return cat;
}

std::vector<std::string> ModelScanner::get_default_scan_paths() {
    std::vector<std::string> paths;
    const char * home = std::getenv("HOME");
    if (home) {
        fs::path h(home);
        paths.push_back((h / "ai-models").string());
        paths.push_back((h / "models").string());
        paths.push_back((h / ".cache" / "huggingface" / "hub").string());
    }
    // Also include current working directory
    std::error_code ec;
    paths.push_back(fs::current_path(ec).string());
    return paths;
}

static std::string strip_gguf_display_suffix(const std::string & filename) {
    std::string out = filename;
    if (out.size() > 5 && out.substr(out.size() - 5) == ".gguf") {
        out = out.substr(0, out.size() - 5);
    }
    return out;
}

bool ModelScanner::inspect_gguf_file(const std::string & file_path, ModelMetadata & out_meta) {
    std::error_code ec;
    const uintmax_t single_sz = fs::file_size(file_path, ec);
    if (ec || single_sz < 64) {
        return false;
    }

    const ModelCapabilityDescriptor desc = ModelCapabilityDescriptor::from_gguf(file_path);
    if (!desc.valid) {
        return false;
    }

    out_meta = ModelMetadata{};
    out_meta.descriptor     = desc;
    out_meta.file_path      = file_path;
    out_meta.filename       = fs::path(file_path).filename().string();
    out_meta.display_name   = strip_gguf_display_suffix(out_meta.filename);
    out_meta.architecture   = desc.architecture;
    out_meta.quantization   = desc.primary_quant;
    out_meta.size_bytes     = desc.total_model_bytes > 0 ? desc.total_model_bytes : static_cast<uint64_t>(single_sz);
    out_meta.size_gb        = static_cast<double>(out_meta.size_bytes) / (1024.0 * 1024.0 * 1024.0);
    out_meta.total_layers   = static_cast<int>(desc.total_layers);
    out_meta.expert_count   = static_cast<int>(desc.max_routed_experts);
    out_meta.active_experts = static_cast<int>(desc.max_active_experts);
    out_meta.context_length = static_cast<int>(desc.n_ctx_train);
    out_meta.is_moe         = desc.is_moe;
    out_meta.is_drafter     = desc.is_drafter;
    out_meta.drafter_target = "";

    const auto ftime = fs::last_write_time(file_path, ec);
    if (!ec) {
        out_meta.last_modified_epoch = std::chrono::duration_cast<std::chrono::seconds>(ftime.time_since_epoch()).count();
    }

    return true;
}

ModelCatalog ModelScanner::run_full_scan(const std::vector<std::string> & custom_paths) {
    ModelCatalog cat;
    cat.scan_timestamp = std::time(nullptr);

    std::vector<std::string> targets = custom_paths.empty() ? get_default_scan_paths() : custom_paths;
    cat.scanned_paths = targets;

    std::set<std::string> visited_files;

    for (const auto & dir_path : targets) {
        std::error_code ec;
        if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) {
            continue;
        }

        // Recursive directory search with error suppression for permissions
        for (auto it = fs::recursive_directory_iterator(dir_path, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) {
                ec.clear();
                continue;
            }

            const auto & entry = *it;
            if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
                std::string full_path = entry.path().string();
                if (visited_files.count(full_path)) {
                    continue;
                }
                visited_files.insert(full_path);

                ModelMetadata meta;
                if (inspect_gguf_file(full_path, meta)) {
                    // Filter out tiny tokenizer/vocabulary test GGUFs from directory catalog scans
                    if (meta.size_bytes < 50ULL * 1024 * 1024 && !meta.is_drafter) {
                        continue;
                    }
                    if (meta.is_drafter) {
                        cat.drafters.push_back(meta);
                    } else {
                        cat.models.push_back(meta);
                    }
                }
            }
        }
    }

    // Sort models alphabetically by display name
    auto comp = [](const ModelMetadata & a, const ModelMetadata & b) {
        return a.display_name < b.display_name;
    };
    std::sort(cat.models.begin(), cat.models.end(), comp);
    std::sort(cat.drafters.begin(), cat.drafters.end(), comp);

    // Save to ~/.config/sandwich/model_cache.json
    std::string cache_p = get_cache_path();
    std::ofstream out(cache_p);
    if (out.is_open()) {
        out << cat.to_json() << std::endl;
        out.close();
    }

    return cat;
}

ModelCatalog ModelScanner::load_or_scan() {
    std::string cache_p = get_cache_path();
    if (cache_exists()) {
        std::ifstream in(cache_p);
        if (in.is_open()) {
            std::stringstream buffer;
            buffer << in.rdbuf();
            ModelCatalog cat = ModelCatalog::from_json(buffer.str());
            if (!cat.models.empty() || !cat.drafters.empty()) {
                // If cache is older than 24 hours, fire background thread to refresh cache asynchronously
                if (!is_cache_fresh(86400)) {
                    std::thread([]() {
                        ModelScanner::run_full_scan();
                    }).detach();
                }
                return cat;
            }
        }
    }

    // If cache missing or corrupt, run synchronous scan
    return run_full_scan();
}

} // namespace dispatch
} // namespace sandwich
