#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-kv-cache-dsa.h"
#include "../src/llama-kv-cache-dsa-iswa.h"
#include "../src/llama-kv-cache-msa.h"
#include "../src/llama-kv-cache-dsv4.h"
#include "../src/llama-memory.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-memory-recurrent.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --turbo-wht-graph        Verify every TURBO* FLASH_ATTN_EXT node has a forward TURBO_WHT Q ancestor\n");
    LOG("  --memory-delegation      Audit composite memory/context delegation matrix and run CPU behavioral checks\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_per_layer.push_back(il == 1 ? 0 : n_head);
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_RICURSIVE) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_METIS16:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the attention scale depends on the absolute position, so the hidden states of the prefix do too
            const double thold = arch == LLM_ARCH_MISTRAL_LARGE4 ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

struct turbo_wht_graph_audit {
    size_t n_turbo_fa_nodes = 0;
    size_t n_missing_fwd_wht = 0;
    std::string first_missing;
};

static bool is_turbo_kv_type(enum ggml_type t) {
    return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
}

static bool has_forward_turbo_wht_q_ancestor(const struct ggml_tensor * t, int depth = 0) {
    if (!t || depth > 16) {
        return false;
    }
    if (t->op == GGML_OP_TURBO_WHT) {
        int dir = -1;
        std::memcpy(&dir, t->op_params, sizeof(int));
        return dir == 0;
    }
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CONT:
            return has_forward_turbo_wht_q_ancestor(t->src[0], depth + 1);
        default:
            return false;
    }
}

static bool turbo_wht_graph_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask || t == nullptr) {
        return true;
    }
    auto * audit = static_cast<turbo_wht_graph_audit *>(user_data);
    if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1] != nullptr && is_turbo_kv_type(t->src[1]->type)) {
        audit->n_turbo_fa_nodes++;
        if (!has_forward_turbo_wht_q_ancestor(t->src[0])) {
            audit->n_missing_fwd_wht++;
            if (audit->first_missing.empty()) {
                audit->first_missing = ggml_get_name(t);
            }
        }
    }
    return false;
}

static int test_turbo_wht_graph(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int level_verbosity = common_log_get_verbosity(level);
        if (level_verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        LOG_ERR("%s: CPU backend device not found\n", __func__);
        llama_log_set(ud.log_old.callback, ud.log_old.user_data);
        return 1;
    }

    struct target_arch {
        llm_arch     arch;
        bool         moe;
        const char * label;
        uint32_t     idx_n_head = 0;
        uint32_t     idx_key_len = 0;
    };
    const std::vector<target_arch> targets = {
        { LLM_ARCH_LLAMA,      false, "standard KV" },
        { LLM_ARCH_DEEPSEEK2,  true,  "MLA" },
        { LLM_ARCH_GEMMA4,     false, "ISWA" },
        { LLM_ARCH_QWEN4EXP,   true,  "QSA idx 64/64 -> 128 pad", 64, 64 },
        { LLM_ARCH_QWEN4EXP,   true,  "QSA idx 4/128 aligned",     4,  128 },
        { LLM_ARCH_DEEPSEEK32, true,  "k_dsa" },
        { LLM_ARCH_GLM5_NEXT,  true,  "glm5-next" },
        { LLM_ARCH_KIMI_K31,   true,  "kimi-k31" },
    };

    size_t n_tests  = 0;
    size_t n_failed = 0;
    size_t n_total_fa_nodes = 0;

    for (const auto & target : targets) {
        if (!arch_matches(arch_filter, target.arch)) {
            continue;
        }
        n_tests++;
        const char * aname = llama_arch_name(target.arch);

        gguf_context_ptr gguf_ctx = get_gguf_ctx(target.arch, target.moe);
        if (target.idx_n_head > 0) {
            kv_writer ms(target.arch, gguf_ctx.get());
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, target.idx_n_head);
        }
        if (target.idx_key_len > 0) {
            kv_writer ms(target.arch, gguf_ctx.get());
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, target.idx_key_len);
            if (target.idx_key_len == 64 && target.arch == LLM_ARCH_QWEN4EXP) {
                ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, uint32_t(64));
                ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({ 11, 11, 10, 0 }));
            }
        }
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { cpu_dev });

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_batch         = 64;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_threads       = 2;
        ctx_params.n_threads_batch = 2;
        ctx_params.type_k          = GGML_TYPE_TURBO4_0;
        ctx_params.type_v          = GGML_TYPE_TURBO4_0;
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        turbo_wht_graph_audit audit;
        ctx_params.cb_eval           = turbo_wht_graph_cb;
        ctx_params.cb_eval_user_data = &audit;

        ud.verbosity = LOG_LEVEL_OUTPUT;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        ud.verbosity = verbosity;
        if (!lctx) {
            LOG("FAIL [%s (%s)]: failed to create context with TURBO4_0 KV\n", aname, target.label);
            n_failed++;
            continue;
        }

        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto tokens = get_tokens(4, n_vocab, seed);
        (void) get_logits(model.get(), lctx.get(), tokens, false);

        if (audit.n_turbo_fa_nodes == 0 || audit.n_missing_fwd_wht > 0) {
            LOG("FAIL [%s (%s)]: turbo_fa_nodes=%zu, missing_fwd_wht=%zu (%s)\n",
                    aname, target.label, audit.n_turbo_fa_nodes, audit.n_missing_fwd_wht, audit.first_missing.c_str());
            n_failed++;
        } else {
            n_total_fa_nodes += audit.n_turbo_fa_nodes;
            LOG("PASS [%s (%s)]: %zu TURBO* FLASH_ATTN_EXT node(s), 0 missing forward TURBO_WHT Q ancestor\n",
                    aname, target.label, audit.n_turbo_fa_nodes);
        }
    }

    if (n_tests > 0 && n_failed == 0) {
        LOG("Summary: verified %zu TURBO* FLASH_ATTN_EXT node(s) across %zu architecture(s), 0 missing forward TURBO_WHT\n",
                n_total_fa_nodes, n_tests);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return (n_tests > 0 && n_failed == 0) ? 0 : 1;
}

namespace mem_deleg_audit {

enum class base_kind {
    PURE_VIRTUAL,
    SENTINEL,
    MEANINGFUL,
};

enum class cell_kind {
    OVERRIDDEN,
    OVERRIDDEN_LOCAL,
    OVERRIDDEN_PARTIAL,
    ABSENT_SENTINEL,
    ABSENT_MEANINGFUL,
    NA,
};

struct iface_method {
    std::string iface; // "llama_memory_i" or "llama_memory_context_i"
    std::string name;
    base_kind   kind;
};

struct discovered_class {
    std::string name;
    std::string base;
    std::string file;
    std::string body;
    bool        is_context = false;
};

struct composite_spec {
    std::string              col_name;
    std::string              class_name;
    std::string              parent_class; // non-empty for hybrid_idx -> hybrid
    bool                     is_context = false;
    std::string              cpp_file;
    std::vector<std::string> sub_members;  // canonical identifiers expected in forwarding
    std::vector<std::string> helpers;      // 1-hop helper method names to inline
};

struct known_suspect {
    std::string class_name;
    std::string method_name;
    std::string status;    // "ABSENT+SENTINEL" or "OVERRIDDEN-PARTIAL"
    std::string forwarded;
    std::string omitted;
    std::string severity;  // "LIVE-BUG" | "DORMANT-BUG" | "BENIGN" | "UNKNOWN"
    std::string reason;
};

static std::string read_file_strict(const std::filesystem::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("failed to open source file: " + p.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::string strip_comments(const std::string & src) {
    std::string out;
    out.reserve(src.size());
    enum state_t { CODE, SLASH, LINE_COMMENT, BLOCK_COMMENT, BLOCK_STAR, STR, CHR };
    state_t st = CODE;
    bool escape = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        switch (st) {
            case CODE:
                if (c == '/') {
                    st = SLASH;
                } else if (c == '"') {
                    out.push_back(c);
                    st = STR;
                    escape = false;
                } else if (c == '\'') {
                    out.push_back(c);
                    st = CHR;
                    escape = false;
                } else {
                    out.push_back(c);
                }
                break;
            case SLASH:
                if (c == '/') {
                    out.push_back(' ');
                    st = LINE_COMMENT;
                } else if (c == '*') {
                    out.push_back(' ');
                    st = BLOCK_COMMENT;
                } else {
                    out.push_back('/');
                    if (c == '"') {
                        out.push_back(c);
                        st = STR;
                        escape = false;
                    } else if (c == '\'') {
                        out.push_back(c);
                        st = CHR;
                        escape = false;
                    } else {
                        out.push_back(c);
                        st = CODE;
                    }
                }
                break;
            case LINE_COMMENT:
                if (c == '\n') {
                    out.push_back('\n');
                    st = CODE;
                }
                break;
            case BLOCK_COMMENT:
                if (c == '\n') {
                    out.push_back('\n');
                }
                if (c == '*') {
                    st = BLOCK_STAR;
                }
                break;
            case BLOCK_STAR:
                if (c == '\n') {
                    out.push_back('\n');
                }
                if (c == '/') {
                    st = CODE;
                } else if (c != '*') {
                    st = BLOCK_COMMENT;
                }
                break;
            case STR:
                out.push_back(c);
                if (escape) {
                    escape = false;
                } else if (c == '\\') {
                    escape = true;
                } else if (c == '"') {
                    st = CODE;
                }
                break;
            case CHR:
                out.push_back(c);
                if (escape) {
                    escape = false;
                } else if (c == '\\') {
                    escape = true;
                } else if (c == '\'') {
                    st = CODE;
                }
                break;
        }
    }
    if (st == SLASH) {
        out.push_back('/');
    }
    return out;
}

static bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
}

static bool contains_ident(const std::string & hay, const std::string & needle) {
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        const bool left_ok  = (pos == 0) || !is_ident_char(hay[pos - 1]);
        const size_t end    = pos + needle.size();
        const bool right_ok = (end >= hay.size()) || !is_ident_char(hay[end]);
        if (left_ok && right_ok) {
            return true;
        }
        pos = end;
    }
    return false;
}

static size_t find_matching_brace(const std::string & code, size_t open_brace) {
    int depth = 0;
    for (size_t i = open_brace; i < code.size(); ++i) {
        if (code[i] == '{') {
            depth++;
        } else if (code[i] == '}') {
            depth--;
            if (depth == 0) {
                return i;
            }
        }
    }
    return std::string::npos;
}

static size_t find_matching_paren(const std::string & code, size_t open_paren) {
    int depth = 0;
    for (size_t i = open_paren; i < code.size(); ++i) {
        if (code[i] == '(') {
            depth++;
        } else if (code[i] == ')') {
            depth--;
            if (depth == 0) {
                return i;
            }
        }
    }
    return std::string::npos;
}

static std::string extract_top_struct_body(const std::string & code, const std::string & name) {
    std::regex re("(?:^|[\\r\\n])\\s*(?:struct|class)\\s+" + name + "\\s*\\{");
    std::smatch m;
    if (!std::regex_search(code, m, re)) {
        throw std::runtime_error("failed to locate top-level definition of " + name);
    }
    const size_t open_brace = code.find('{', static_cast<size_t>(m.position(0)));
    const size_t close_brace = find_matching_brace(code, open_brace);
    if (close_brace == std::string::npos) {
        throw std::runtime_error("unbalanced braces in " + name);
    }
    return code.substr(open_brace + 1, close_brace - open_brace - 1);
}

static std::vector<iface_method> parse_interface_virtuals(const std::string & body, const std::string & iface_name) {
    std::vector<iface_method> res;
    size_t pos = 0;
    while (pos < body.size()) {
        pos = body.find("virtual", pos);
        if (pos == std::string::npos) {
            break;
        }
        const bool left_ok  = (pos == 0) || !is_ident_char(body[pos - 1]);
        const bool right_ok = (pos + 7 < body.size()) && std::isspace(static_cast<unsigned char>(body[pos + 7])) != 0;
        if (!left_ok || !right_ok) {
            pos += 7;
            continue;
        }
        // Skip nested structs if any by checking brace depth up to pos
        int depth = 0;
        for (size_t k = 0; k < pos; ++k) {
            if (body[k] == '{') depth++;
            else if (body[k] == '}') depth--;
        }
        if (depth != 0) {
            pos += 7;
            continue;
        }
        const size_t paren = body.find('(', pos);
        if (paren == std::string::npos) {
            break;
        }
        const std::string prefix = body.substr(pos + 7, paren - (pos + 7));
        if (prefix.find('~') != std::string::npos) {
            const size_t semi = body.find(';', paren);
            pos = (semi == std::string::npos) ? body.size() : semi + 1;
            continue;
        }
        // Last identifier in prefix
        size_t j = prefix.size();
        while (j > 0 && !is_ident_char(prefix[j - 1])) {
            --j;
        }
        size_t i = j;
        while (i > 0 && is_ident_char(prefix[i - 1])) {
            --i;
        }
        const std::string mname = prefix.substr(i, j - i);

        const size_t close_p = find_matching_paren(body, paren);
        if (close_p == std::string::npos) {
            throw std::runtime_error("unbalanced parens for virtual method " + mname);
        }
        // Scan until ';' or inline '{ ... }'
        size_t cur = close_p + 1;
        base_kind bk = base_kind::MEANINGFUL;
        bool parsed = false;
        while (cur < body.size()) {
            if (body[cur] == ';') {
                const std::string tail = body.substr(close_p + 1, cur - (close_p + 1));
                if (std::regex_search(tail, std::regex("=\\s*0\\s*$"))) {
                    bk = base_kind::PURE_VIRTUAL;
                }
                pos = cur + 1;
                parsed = true;
                break;
            }
            if (body[cur] == '{') {
                const size_t close_b = find_matching_brace(body, cur);
                if (close_b == std::string::npos) {
                    throw std::runtime_error("unbalanced inline body for " + mname);
                }
                const std::string inline_body = body.substr(cur + 1, close_b - cur - 1);
                if (std::regex_search(inline_body, std::regex("^\\s*return\\s+(nullptr|false|0|\\{\\s*\\})\\s*;\\s*$"))) {
                    bk = base_kind::SENTINEL;
                } else {
                    bk = base_kind::MEANINGFUL;
                }
                pos = close_b + 1;
                parsed = true;
                break;
            }
            ++cur;
        }
        if (!parsed) {
            throw std::runtime_error("unterminated virtual decl for " + mname);
        }
        res.push_back({ iface_name, mname, bk });
    }
    return res;
}

static bool header_declares_override(const std::string & class_body, const std::string & method_name) {
    // Strip nested class/struct blocks so inner helper types don't confuse method matching
    std::string top;
    int depth = 0;
    for (char c : class_body) {
        if (c == '{') {
            depth++;
        } else if (c == '}') {
            if (depth > 0) depth--;
        } else if (depth == 0) {
            top.push_back(c);
        }
    }
    const std::regex re("\\b" + method_name + "\\s*\\([^;{}]*\\)[^;{}]*\\boverride\\b[^;]*;");
    return std::regex_search(top, re);
}

static std::string extract_cpp_method_body(const std::string & cpp, const std::string & class_name, const std::string & method_name) {
    const std::string target = class_name + "::" + method_name;
    size_t pos = 0;
    while ((pos = cpp.find(target, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || !is_ident_char(cpp[pos - 1]);
        size_t after = pos + target.size();
        while (after < cpp.size() && std::isspace(static_cast<unsigned char>(cpp[after])) != 0) {
            ++after;
        }
        if (!left_ok || after >= cpp.size() || cpp[after] != '(') {
            pos += target.size();
            continue;
        }
        const size_t close_p = find_matching_paren(cpp, after);
        if (close_p == std::string::npos) {
            pos = after + 1;
            continue;
        }
        size_t brace = close_p + 1;
        while (brace < cpp.size() && cpp[brace] != '{' && cpp[brace] != ';') {
            ++brace;
        }
        if (brace < cpp.size() && cpp[brace] == '{') {
            const size_t close_b = find_matching_brace(cpp, brace);
            if (close_b != std::string::npos) {
                return cpp.substr(brace + 1, close_b - brace - 1);
            }
        }
        pos = close_p + 1;
    }
    return "";
}

static std::vector<std::string> extract_cpp_ctors(const std::string & cpp, const std::string & class_name) {
    std::vector<std::string> res;
    const std::string target = class_name + "::" + class_name;
    size_t pos = 0;
    while ((pos = cpp.find(target, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || !is_ident_char(cpp[pos - 1]);
        size_t after = pos + target.size();
        while (after < cpp.size() && std::isspace(static_cast<unsigned char>(cpp[after])) != 0) {
            ++after;
        }
        if (!left_ok || after >= cpp.size() || cpp[after] != '(') {
            pos += target.size();
            continue;
        }
        const size_t close_p = find_matching_paren(cpp, after);
        if (close_p == std::string::npos) {
            pos = after + 1;
            continue;
        }
        size_t brace = close_p + 1;
        while (brace < cpp.size() && cpp[brace] != '{' && cpp[brace] != ';') {
            ++brace;
        }
        if (brace < cpp.size() && cpp[brace] == '{') {
            const size_t close_b = find_matching_brace(cpp, brace);
            if (close_b != std::string::npos) {
                // include member initializer list because ctx_* sub-contexts are initialized there
                res.push_back(cpp.substr(pos, close_b - pos + 1));
                pos = close_b + 1;
                continue;
            }
        }
        pos = close_p + 1;
    }
    return res;
}

static bool has_short_circuit_turbo_return(const std::string & body, const std::string & first_member) {
    const std::regex re("if\\s*\\(\\s*" + first_member + "\\s*\\)\\s*\\{?\\s*return\\s+" + first_member + "\\s*->\\s*get_turbo_innerq_scale_inv\\s*\\(\\s*\\)\\s*;");
    return std::regex_search(body, re);
}

static std::string to_upper_status(cell_kind k) {
    switch (k) {
        case cell_kind::OVERRIDDEN:         return "OVERRIDDEN";
        case cell_kind::OVERRIDDEN_LOCAL:   return "OVERRIDDEN-LOCAL";
        case cell_kind::OVERRIDDEN_PARTIAL: return "OVERRIDDEN-PARTIAL";
        case cell_kind::ABSENT_SENTINEL:    return "ABSENT+SENTINEL";
        case cell_kind::ABSENT_MEANINGFUL:  return "ABSENT+MEANINGFUL";
        case cell_kind::NA:                 return "N/A";
    }
    return "?";
}

} // namespace mem_deleg_audit

static int test_memory_delegation(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    using namespace mem_deleg_audit;

#ifndef LLAMA_TEST_SRC_DIR
    LOG_ERR("LLAMA_TEST_SRC_DIR compile definition missing\n");
    return 1;
#else
    const std::filesystem::path src_dir(LLAMA_TEST_SRC_DIR);
    size_t n_assertions = 0;
    size_t n_failures   = 0;

    auto check = [&](bool cond, const std::string & desc) {
        n_assertions++;
        if (!cond) {
            n_failures++;
            LOG("FAIL [assert %zu]: %s\n", n_assertions, desc.c_str());
        }
    };

    // 1. Parse base interfaces from src/llama-memory.h
    const std::string mem_h_raw = read_file_strict(src_dir / "llama-memory.h");
    const std::string mem_h     = strip_comments(mem_h_raw);

    const std::string ctx_i_body = extract_top_struct_body(mem_h, "llama_memory_context_i");
    const std::string mem_i_body = extract_top_struct_body(mem_h, "llama_memory_i");

    const std::vector<iface_method> ctx_virtuals = parse_interface_virtuals(ctx_i_body, "llama_memory_context_i");
    const std::vector<iface_method> mem_virtuals = parse_interface_virtuals(mem_i_body, "llama_memory_i");

    std::vector<iface_method> all_virtuals;
    all_virtuals.insert(all_virtuals.end(), mem_virtuals.begin(), mem_virtuals.end());
    all_virtuals.insert(all_virtuals.end(), ctx_virtuals.begin(), ctx_virtuals.end());

    const std::set<std::string> expected_mem_methods = {
        "init_batch", "init_full", "init_update", "get_can_shift", "clear",
        "seq_rm", "seq_cp", "seq_keep", "seq_add", "seq_div",
        "seq_pos_min", "seq_pos_max", "memory_breakdown", "state_write", "state_read"
    };
    const std::set<std::string> expected_ctx_methods = {
        "next", "apply", "get_ubatch", "get_status", "get_turbo_innerq_scale_inv"
    };

    check(mem_virtuals.size() == expected_mem_methods.size(), "llama_memory_i virtual method count == 15");
    check(ctx_virtuals.size() == expected_ctx_methods.size(), "llama_memory_context_i virtual method count == 5");
    size_t n_pure = 0, n_sentinel = 0, n_meaningful = 0;
    for (const auto & vm : mem_virtuals) {
        check(expected_mem_methods.count(vm.name) == 1, "known llama_memory_i method: " + vm.name);
        check(vm.kind == base_kind::PURE_VIRTUAL, vm.name + " is PURE-VIRTUAL");
        n_pure++;
    }
    for (const auto & vm : ctx_virtuals) {
        check(expected_ctx_methods.count(vm.name) == 1, "known llama_memory_context_i method: " + vm.name);
        if (vm.kind == base_kind::PURE_VIRTUAL) {
            n_pure++;
        } else if (vm.kind == base_kind::SENTINEL) {
            n_sentinel++;
            check(vm.name == "get_turbo_innerq_scale_inv", "SENTINEL method is get_turbo_innerq_scale_inv");
        } else {
            n_meaningful++;
        }
    }
    check(n_pure == 19 && n_sentinel == 1 && n_meaningful == 0,
            "interface base split == 19 PURE-VIRTUAL / 1 SENTINEL / 0 MEANINGFUL");

    // 2. Deterministic discovery scan of ALL src/llama-*.{h,cpp} files
    std::vector<std::filesystem::path> scan_files;
    for (const auto & entry : std::filesystem::directory_iterator(src_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.rfind("llama-", 0) != 0) {
            continue;
        }
        const std::string ext = entry.path().extension().string();
        if (ext == ".h" || ext == ".cpp") {
            scan_files.push_back(entry.path());
        }
    }
    std::sort(scan_files.begin(), scan_files.end());
    check(!scan_files.empty(), "src/llama-*.{h,cpp} deterministic file list non-empty");

    std::map<std::string, discovered_class> all_classes;
    std::map<std::string, std::string> stripped_files;
    const std::regex inherit_re("(?:^|[\\r\\n])\\s*(?:class|struct)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*:\\s*(?:public|protected|private)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*\\{");

    for (const auto & fp : scan_files) {
        const std::string clean = strip_comments(read_file_strict(fp));
        const std::string fname = fp.filename().string();
        stripped_files[fname] = clean;
        for (std::sregex_iterator it(clean.begin(), clean.end(), inherit_re), end; it != end; ++it) {
            const std::string cname = (*it)[1].str();
            const std::string bname = (*it)[2].str();
            const size_t open_brace  = clean.find('{', static_cast<size_t>(it->position(0)));
            const size_t close_brace = find_matching_brace(clean, open_brace);
            std::string body;
            if (close_brace != std::string::npos) {
                body = clean.substr(open_brace + 1, close_brace - open_brace - 1);
            }
            all_classes[cname] = { cname, bname, fname, body, false };
        }
    }

    auto resolves_to_iface = [&](const std::string & start, const std::string & root_iface) -> bool {
        std::string cur = start;
        for (int hop = 0; hop < 8; ++hop) {
            auto it = all_classes.find(cur);
            if (it == all_classes.end()) {
                return false;
            }
            if (it->second.base == root_iface) {
                return true;
            }
            cur = it->second.base;
        }
        return false;
    };

    std::set<std::string> found_mem_classes;
    std::set<std::string> found_ctx_classes;
    for (auto & [cname, info] : all_classes) {
        if (resolves_to_iface(cname, "llama_memory_i")) {
            info.is_context = false;
            found_mem_classes.insert(cname);
        } else if (resolves_to_iface(cname, "llama_memory_context_i")) {
            info.is_context = true;
            found_ctx_classes.insert(cname);
        }
    }

    const std::set<std::string> known_mem_classes = {
        "llama_kv_cache",
        "llama_memory_recurrent",
        "llama_memory_hybrid",
        "llama_memory_hybrid_iswa",
        "llama_memory_hybrid_idx",
        "llama_kv_cache_iswa",
        "llama_kv_cache_dsa",
        "llama_kv_cache_dsa_iswa",
        "llama_kv_cache_msa",
        "llama_kv_cache_dsv4",
    };
    const std::set<std::string> known_ctx_classes = {
        "llama_kv_cache_context",
        "llama_memory_recurrent_context",
        "llama_memory_hybrid_context",
        "llama_memory_hybrid_iswa_context",
        "llama_memory_hybrid_idx_context",
        "llama_kv_cache_iswa_context",
        "llama_kv_cache_dsa_context",
        "llama_kv_cache_dsa_iswa_context",
        "llama_kv_cache_msa_context",
        "llama_kv_cache_dsv4_raw_context",
        "llama_kv_cache_dsv4_context",
    };

    check(found_mem_classes == known_mem_classes,
            "discovered llama_memory_i hierarchy == exact known 10 classes (2 leaf + 8 composite)");
    check(found_ctx_classes == known_ctx_classes,
            "discovered llama_memory_context_i hierarchy == exact known 11 classes (2 leaf + 9 composite)");

    // 3. Enforce full class x method matrix across all 8 memory composites + 9 context composites
    const std::vector<composite_spec> specs = {
        // Memory classes (8)
        { "hybrid",      "llama_memory_hybrid",      "",                   false, "llama-memory-hybrid.cpp",      {"mem_attn", "mem_recr"}, {} },
        { "iswa",        "llama_kv_cache_iswa",      "",                   false, "llama-kv-cache-iswa.cpp",      {"kv_base", "kv_swa"}, {} },
        { "hybrid-iswa", "llama_memory_hybrid_iswa", "",                   false, "llama-memory-hybrid-iswa.cpp", {"mem_attn", "mem_recr"}, {} },
        { "hybrid-idx",  "llama_memory_hybrid_idx",  "llama_memory_hybrid",false, "llama-memory-hybrid-idx.cpp",  {"mem_attn", "mem_recr", "mem_idx"}, {"state_drop"} },
        { "dsa",         "llama_kv_cache_dsa",       "",                   false, "llama-kv-cache-dsa.cpp",       {"kv_mla", "kv_lid"}, {} },
        { "dsa-iswa",    "llama_kv_cache_dsa_iswa",  "",                   false, "llama-kv-cache-dsa-iswa.cpp",  {"kv_dsa", "kv_swa"}, {} },
        { "msa",         "llama_kv_cache_msa",       "",                   false, "llama-kv-cache-msa.cpp",       {"kv_base", "kv_idx"}, {} },
        { "dsv4",        "llama_kv_cache_dsv4",      "",                   false, "llama-kv-cache-dsv4.cpp",      {"kv_raw", "kv_csa", "kv_hca", "kv_lid", "csa_state", "hca_state", "lid_state"}, {"clear_compressed"} },
        // Context classes (9)
        { "hybrid",      "llama_memory_hybrid_context",      "",                             true, "llama-memory-hybrid.cpp",      {"ctx_attn", "ctx_recr"}, {} },
        { "iswa",        "llama_kv_cache_iswa_context",      "",                             true, "llama-kv-cache-iswa.cpp",      {"ctx_base", "ctx_swa"}, {} },
        { "hybrid-iswa", "llama_memory_hybrid_iswa_context", "",                             true, "llama-memory-hybrid-iswa.cpp", {"ctx_attn", "ctx_recr"}, {} },
        { "hybrid-idx",  "llama_memory_hybrid_idx_context",  "llama_memory_hybrid_context",  true, "llama-memory-hybrid-idx.cpp",  {"ctx_attn", "ctx_recr", "ctx_idx"}, {} },
        { "dsa",         "llama_kv_cache_dsa_context",       "",                             true, "llama-kv-cache-dsa.cpp",       {"ctx_mla", "ctx_lid"}, {} },
        { "dsa-iswa",    "llama_kv_cache_dsa_iswa_context",  "",                             true, "llama-kv-cache-dsa-iswa.cpp",  {"ctx_dsa", "ctx_swa"}, {} },
        { "msa",         "llama_kv_cache_msa_context",       "",                             true, "llama-kv-cache-msa.cpp",       {"ctx_base", "ctx_idx"}, {} },
        { "dsv4",        "llama_kv_cache_dsv4_context",      "",                             true, "llama-kv-cache-dsv4.cpp",      {"ctx_raw", "ctx_csa_mem", "ctx_hca_mem", "ctx_lid_mem", "ctx_csa", "ctx_hca", "ctx_lid"}, {} },
        { "dsv4_raw",    "llama_kv_cache_dsv4_raw_context",  "",                             true, "llama-kv-cache-dsv4.cpp",      {"ctx_base_mem", "ctx_swa_mem"}, {} },
    };

    const std::vector<known_suspect> expected_suspects = {
        { "llama_memory_hybrid",             "get_can_shift",              "OVERRIDDEN-PARTIAL", "mem_attn",               "mem_recr",               "BENIGN",      "llama_memory_recurrent::get_can_shift() returns hardcoded true" },
        { "llama_memory_hybrid_context",     "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_attn",               "ctx_recr",               "BENIGN",      "recurrent cache stores F32 state, no TURBO* KV or WHT" },
        { "llama_memory_hybrid_iswa",        "get_can_shift",              "OVERRIDDEN-PARTIAL", "mem_attn",               "mem_recr",               "BENIGN",      "llama_memory_recurrent::get_can_shift() returns hardcoded true" },
        { "llama_memory_hybrid_iswa_context","get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_attn",               "ctx_recr",               "BENIGN",      "recurrent cache has no TURBO* KV; ctx_attn delegates to iswa" },
        { "llama_memory_hybrid_idx",         "get_can_shift",              "OVERRIDDEN-PARTIAL", "mem_attn",               "mem_recr, mem_idx",      "BENIGN",      "inherits hybrid::get_can_shift; mem_idx shares kv_size & n_pos_per_embd" },
        { "llama_memory_hybrid_idx",         "seq_pos_min",                "OVERRIDDEN-PARTIAL", "mem_attn, mem_recr",     "mem_idx",                "BENIGN",      "inherits hybrid::seq_pos_min; mem_idx slots mirror heads_attn in init_batch" },
        { "llama_memory_hybrid_idx",         "seq_pos_max",                "OVERRIDDEN-PARTIAL", "mem_attn, mem_recr",     "mem_idx",                "BENIGN",      "inherits hybrid::seq_pos_max; mem_idx slots mirror heads_attn in init_batch" },
        { "llama_memory_hybrid_idx_context", "get_status",                 "OVERRIDDEN-PARTIAL", "ctx_attn, ctx_recr",     "ctx_idx",                "DORMANT-BUG", "no get_status override: status never combines ctx_idx->get_status() on init_full/init_update" },
        { "llama_memory_hybrid_idx_context", "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_attn",               "ctx_recr, ctx_idx",      "BENIGN",      "mem_idx forces GGML_TYPE_F16 under TURBO* and reads via get_rows" },
        { "llama_kv_cache_iswa",             "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_base",                "BENIGN",      "by design checks kv_swa (tighter/equal boundary when base is superset)" },
        { "llama_kv_cache_iswa",             "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_base",                "BENIGN",      "paired init_batch advances kv_base and kv_swa identically" },
        { "llama_kv_cache_iswa_context",     "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_base (short-circuit)","ctx_swa (if base scale null)", "DORMANT-BUG", "returns ctx_base->get_turbo_innerq_scale_inv() without fallback to ctx_swa when base has 0 layers (all-SWA)" },
        { "llama_kv_cache_dsa",              "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_mla",                 "kv_lid",                 "BENIGN",      "paired init_batch/seq_* keep kv_mla and kv_lid positions identical" },
        { "llama_kv_cache_dsa",              "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_mla",                 "kv_lid",                 "BENIGN",      "paired init_batch/seq_* keep kv_mla and kv_lid positions identical" },
        { "llama_kv_cache_dsa_context",      "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_mla",                "ctx_lid",                "BENIGN",      "kv_lid is K-only indexer cache read by ggml_lightning_indexer" },
        { "llama_kv_cache_dsa_iswa",         "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_dsa",                 "BENIGN",      "by design checks kv_swa under paired DSA+SWA init_batch" },
        { "llama_kv_cache_dsa_iswa",         "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_dsa",                 "BENIGN",      "paired init_batch advances kv_dsa and kv_swa identically" },
        { "llama_kv_cache_dsa_iswa_context", "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_dsa (short-circuit)", "ctx_swa (if dsa scale null)",  "DORMANT-BUG", "returns ctx_dsa->get_turbo_innerq_scale_inv() without fallback to ctx_swa when ctx_dsa has no scale" },
        { "llama_kv_cache_msa",              "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_base",                "kv_idx",                 "BENIGN",      "paired init_batch/seq_* keep kv_base and kv_idx in sync" },
        { "llama_kv_cache_msa",              "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_base",                "kv_idx",                 "BENIGN",      "paired init_batch/seq_* keep kv_base and kv_idx in sync" },
        { "llama_kv_cache_msa_context",      "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_base",               "ctx_idx",                "BENIGN",      "kv_idx forces GGML_TYPE_F16 under TURBO* and reads via get_rows" },
        { "llama_kv_cache_dsv4",             "seq_add",                    "OVERRIDDEN-PARTIAL", "kv_raw",                 "kv_csa, kv_hca, kv_lid, *_state", "DORMANT-BUG", "public llama_memory_seq_add shifts kv_raw without shifting compressed caches" },
        { "llama_kv_cache_dsv4",             "seq_div",                    "OVERRIDDEN-PARTIAL", "kv_raw",                 "kv_csa, kv_hca, kv_lid, *_state", "DORMANT-BUG", "public llama_memory_seq_div divides kv_raw without dividing compressed caches" },
        { "llama_kv_cache_dsv4",             "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_raw (pos_max)",       "kv_csa, kv_hca, kv_lid", "BENIGN",      "intentionally returns kv_raw->seq_pos_max to bound rollback window" },
        { "llama_kv_cache_dsv4",             "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_raw",                 "kv_csa, kv_hca, kv_lid", "BENIGN",      "kv_raw->seq_pos_max tracks compressed token boundary" },
        { "llama_kv_cache_dsv4_context",     "next",                       "OVERRIDDEN-PARTIAL", "ctx_raw, ctx_csa/hca/lid", "ctx_csa_mem, ctx_hca_mem, ctx_lid_mem", "DORMANT-BUG", "ignores ctx_*_mem and would null-deref ctx_csa if next() called on init_update context" },
        { "llama_kv_cache_dsv4_context",     "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_raw",                "ctx_csa_mem, ctx_hca_mem, ctx_lid_mem", "DORMANT-BUG", "only queries ctx_raw; dsv4 is also documented broken under TURBO* KV" },
        { "llama_kv_cache_dsv4_raw_context", "next",                       "OVERRIDDEN-PARTIAL", "ctx_base_mem",           "ctx_swa_mem",            "BENIGN",      "ctx_swa_mem only non-null on init_update where ubatches.empty() returns early" },
        { "llama_kv_cache_dsv4_raw_context", "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_base_mem (short-circuit)", "ctx_swa_mem (and nullptr in init_full)", "DORMANT-BUG", "init_full leaves both ctx_*_mem null -> always nullptr; batch short-circuits ctx_base_mem" },
    };

    auto find_expected_suspect = [&](const std::string & cname, const std::string & mname) -> const known_suspect * {
        for (const auto & ks : expected_suspects) {
            if (ks.class_name == cname && ks.method_name == mname) {
                return &ks;
            }
        }
        return nullptr;
    };

    // Member aliases mapping parent accessors or ctor-style child construction -> canonical member name
    auto check_member_touched = [&](const std::string & code_blob, const std::string & member) -> bool {
        if (contains_ident(code_blob, member)) {
            return true;
        }
        if (member == "mem_attn") return contains_ident(code_blob, "get_mem_attn");
        if (member == "mem_recr") return contains_ident(code_blob, "get_mem_recr");
        if (member == "mem_idx")  return contains_ident(code_blob, "get_mem_idx");
        if (member == "kv_base")  return contains_ident(code_blob, "get_base");
        if (member == "kv_swa")   return contains_ident(code_blob, "get_swa");
        if (member == "kv_mla")   return contains_ident(code_blob, "get_mla");
        if (member == "kv_lid")   return contains_ident(code_blob, "get_lid");
        if (member == "kv_dsa")   return contains_ident(code_blob, "get_dsa");
        if (member == "kv_idx")   return contains_ident(code_blob, "get_idx");
        if (member == "kv_raw")   return contains_ident(code_blob, "get_raw");
        if (member == "kv_csa")   return contains_ident(code_blob, "get_csa");
        if (member == "kv_hca")   return contains_ident(code_blob, "get_hca");
        return false;
    };

    size_t observed_absent_sentinel   = 0;
    size_t observed_partial           = 0;
    std::set<std::string> matched_suspect_keys;

    for (const auto & spec : specs) {
        const auto & cinfo = all_classes.at(spec.class_name);
        const std::string & cpp_text = stripped_files.at(spec.cpp_file);
        const std::string & parent_cpp = spec.parent_class.empty() ? std::string() :
            stripped_files.at(all_classes.at(spec.parent_class).file.substr(0, all_classes.at(spec.parent_class).file.size() - 2) + ".cpp");

        // Context class name associated with memory spec (for init_batch/init_full/init_update inspection)
        const std::string ctx_class_name = spec.is_context ? std::string() : (spec.class_name + "_context");
        const std::vector<std::string> ctx_ctors = ctx_class_name.empty() ? std::vector<std::string>() : extract_cpp_ctors(cpp_text, ctx_class_name);

        const auto & vlist = spec.is_context ? ctx_virtuals : mem_virtuals;
        for (const auto & vm : vlist) {
            const bool own_override    = header_declares_override(cinfo.body, vm.name);
            const bool parent_override = !spec.parent_class.empty() && header_declares_override(all_classes.at(spec.parent_class).body, vm.name);

            if (!own_override && !parent_override) {
                if (vm.kind == base_kind::SENTINEL) {
                    observed_absent_sentinel++;
                    check(false, "ABSENT+SENTINEL on " + spec.class_name + "::" + vm.name);
                } else {
                    check(false, "missing override for PURE-VIRTUAL " + spec.class_name + "::" + vm.name);
                }
                continue;
            }

            std::string method_owner = own_override ? spec.class_name : spec.parent_class;
            std::string body = own_override
                ? extract_cpp_method_body(cpp_text, spec.class_name, vm.name)
                : extract_cpp_method_body(parent_cpp, spec.parent_class, vm.name);

            // If derived method calls Parent::method(), append Parent's implementation
            if (own_override && !spec.parent_class.empty() && contains_ident(body, spec.parent_class)) {
                body += "\n" + extract_cpp_method_body(parent_cpp, spec.parent_class, vm.name);
            }
            // Expand 1-hop class helpers (e.g., clear_compressed / state_drop)
            for (const auto & hname : spec.helpers) {
                if (contains_ident(body, hname)) {
                    body += "\n" + extract_cpp_method_body(cpp_text, spec.class_name, hname);
                }
            }
            // For memory init_batch / init_full / init_update, append the matching context constructor body (and parent context ctor if inherited)
            if (!spec.is_context && (vm.name == "init_batch" || vm.name == "init_full" || vm.name == "init_update")) {
                std::vector<std::string> ctors_to_check = ctx_ctors;
                if (!spec.parent_class.empty()) {
                    const auto p_ctors = extract_cpp_ctors(parent_cpp, spec.parent_class + "_context");
                    ctors_to_check.insert(ctors_to_check.end(), p_ctors.begin(), p_ctors.end());
                }
                for (const auto & ctor : ctors_to_check) {
                    const size_t open_p  = ctor.find('(');
                    const size_t close_p = (open_p == std::string::npos) ? std::string::npos : find_matching_paren(ctor, open_p);
                    const std::string params = (close_p == std::string::npos) ? std::string() : ctor.substr(open_p + 1, close_p - open_p - 1);
                    const bool is_status = params.find("llama_memory_status") != std::string::npos;
                    const bool is_update = params.find("llama_context") != std::string::npos;
                    const bool is_batch  = params.find("slot_info_vec_t") != std::string::npos;
                    const bool is_full   = !is_status && !is_update && !is_batch;
                    if ((vm.name == "init_full" && is_full) ||
                        (vm.name == "init_update" && is_update) ||
                        (vm.name == "init_batch" && is_batch)) {
                        body += "\n" + ctor;
                    }
                }
                // dsv4::init_full/init_update also create dsv4_raw_context
                if (spec.class_name == "llama_kv_cache_dsv4") {
                    for (const auto & rctor : extract_cpp_ctors(cpp_text, "llama_kv_cache_dsv4_raw_context")) {
                        body += "\n" + rctor;
                    }
                }
            }

            // Classify cell
            cell_kind ck = cell_kind::OVERRIDDEN;
            if (vm.name == "get_ubatch") {
                ck = cell_kind::OVERRIDDEN_LOCAL;
            } else if (spec.class_name == "llama_kv_cache_dsv4" && vm.name == "get_can_shift") {
                ck = cell_kind::OVERRIDDEN_LOCAL;
            } else if (vm.name == "get_status") {
                // Local only if all wrapped children's statuses were combined in constructors!
                if (spec.class_name == "llama_memory_hybrid_idx_context") {
                    ck = cell_kind::OVERRIDDEN_PARTIAL; // base status ignores ctx_idx->get_status()
                } else {
                    ck = cell_kind::OVERRIDDEN_LOCAL;
                }
            } else {
                // Check which sub-members are forwarded vs omitted
                size_t touched = 0;
                for (const auto & sm : spec.sub_members) {
                    if (check_member_touched(body, sm)) {
                        touched++;
                    }
                }
                if (touched == 0) {
                    ck = cell_kind::OVERRIDDEN_LOCAL;
                } else if (touched < spec.sub_members.size()) {
                    // Special allowance: dsv4_context::apply only applies apply()-capable members (not comp_context ctx_csa/hca/lid)
                    if (spec.class_name == "llama_kv_cache_dsv4_context" && vm.name == "apply") {
                        const bool has_apply_set =
                            contains_ident(body, "ctx_raw") &&
                            contains_ident(body, "ctx_csa_mem") &&
                            contains_ident(body, "ctx_hca_mem") &&
                            contains_ident(body, "ctx_lid_mem") &&
                            contains_ident(body, "csa_state") &&
                            contains_ident(body, "hca_state") &&
                            contains_ident(body, "lid_state");
                        ck = has_apply_set ? cell_kind::OVERRIDDEN : cell_kind::OVERRIDDEN_PARTIAL;
                    } else if (spec.class_name == "llama_kv_cache_dsv4_context" && vm.name == "init_batch") {
                        ck = cell_kind::OVERRIDDEN;
                    } else {
                        ck = cell_kind::OVERRIDDEN_PARTIAL;
                    }
                } else {
                    // All member names appeared: check for the short-circuit trap on get_turbo_innerq_scale_inv
                    if (vm.name == "get_turbo_innerq_scale_inv" &&
                        !spec.sub_members.empty() &&
                        has_short_circuit_turbo_return(body, spec.sub_members[0])) {
                        ck = cell_kind::OVERRIDDEN_PARTIAL;
                    } else {
                        ck = cell_kind::OVERRIDDEN;
                    }
                }
            }

            const known_suspect * ks = find_expected_suspect(spec.class_name, vm.name);
            if (ck == cell_kind::OVERRIDDEN_PARTIAL) {
                observed_partial++;
                check(ks != nullptr,
                        "expected-gap match for OVERRIDDEN-PARTIAL " + spec.class_name + "::" + vm.name);
                if (ks != nullptr) {
                    matched_suspect_keys.insert(spec.class_name + "::" + vm.name);
                }
            } else {
                check(ks == nullptr,
                        "unexpected fix / mismatch: expected OVERRIDDEN-PARTIAL for " + spec.class_name + "::" + vm.name +
                        " but saw " + to_upper_status(ck));
            }
        }
    }

    check(observed_absent_sentinel == 0, "ABSENT+SENTINEL suspect count == 0");
    check(observed_partial == expected_suspects.size(), "OVERRIDDEN-PARTIAL suspect count == 29");
    check(matched_suspect_keys.size() == expected_suspects.size(), "all 29 expected suspects verified in source");

    LOG("Source Scan: 20 interface virtuals (19 PURE-VIRTUAL / 1 SENTINEL / 0 MEANINGFUL), "
        "8 composite memories + 9 composite contexts (165 active matrix cells), "
        "0 ABSENT+SENTINEL, %zu OVERRIDDEN-PARTIAL (0 LIVE / 8 DORMANT-BUG / 21 BENIGN / 0 UNKNOWN)\n",
        observed_partial);

    // 4. Behavioral verification (CPU-only, zero src/ edits)
    LOG("Behavioral Spies: 0/8 composite memories and 0/9 composite contexts accept mock/injected sub-contexts without src/ edits; "
        "running CPU synthetic child-accessor probes across all 8 composite families.\n");

    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;
        int verbosity;
        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * d = static_cast<const user_data_t *>(user_data);
        if (common_log_get_verbosity(level) <= d->verbosity) {
            d->log_old.callback(level, text, d->log_old.user_data);
        }
    }, &ud);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu_dev != nullptr, "CPU backend device present");
    if (cpu_dev == nullptr) {
        llama_log_set(ud.log_old.callback, ud.log_old.user_data);
        return 1;
    }

    struct behav_target {
        llm_arch     arch;
        bool         moe;
        const char * family;
        bool         turbo_supported;
    };
    const std::vector<behav_target> targets = {
        { LLM_ARCH_QWEN35,     false, "hybrid",      true },
        { LLM_ARCH_GEMMA4,     false, "iswa",        true },
        { LLM_ARCH_LFM3,       false, "hybrid-iswa", true },
        { LLM_ARCH_QWEN4EXP,   true,  "hybrid-idx",  true },
        { LLM_ARCH_DEEPSEEK32, true,  "dsa",         true },
        { LLM_ARCH_DOTS3NOTE,  true,  "dsa-iswa",    true },
        { LLM_ARCH_MINIMAX_M3, true,  "msa",         true },
        { LLM_ARCH_DEEPSEEK4,  true,  "dsv4",        false },
    };

    auto sum_breakdown = [](const std::map<ggml_backend_buffer_type_t, size_t> & mb) -> size_t {
        size_t tot = 0;
        for (const auto & kv : mb) {
            tot += kv.second;
        }
        return tot;
    };

    size_t n_behav_models = 0;
    for (const auto & tgt : targets) {
        if (!arch_matches(arch_filter, tgt.arch)) {
            continue;
        }
        n_behav_models++;
        gguf_context_ptr gguf_ctx = get_gguf_ctx(tgt.arch, tgt.moe);
        if (tgt.arch == LLM_ARCH_QWEN4EXP) {
            kv_writer ms(tgt.arch, gguf_ctx.get());
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(4));
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
        }
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { cpu_dev });
        check(model != nullptr, std::string("load synthetic CPU model for ") + tgt.family);
        if (!model) {
            continue;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 2;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        cparams.flash_attn_type = tgt.turbo_supported ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        cparams.type_k          = tgt.turbo_supported ? GGML_TYPE_TURBO4_0 : GGML_TYPE_F16;
        cparams.type_v          = tgt.turbo_supported ? GGML_TYPE_TURBO4_0 : GGML_TYPE_F16;

        ud.verbosity = LOG_LEVEL_OUTPUT;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
        ud.verbosity = verbosity;
        check(lctx != nullptr, std::string("init llama_context for ") + tgt.family);
        if (!lctx) {
            continue;
        }

        llama_memory_i * mem = lctx->get_memory();
        check(mem != nullptr, std::string("non-null memory for ") + tgt.family);
        if (!mem) {
            continue;
        }

        // Decode 4 tokens on seq 0 to populate all sub-memories
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto tokens = get_tokens(4, n_vocab, seed);
        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(tokens.data()), static_cast<int32_t>(tokens.size()));
        const int rc_dec = llama_decode(lctx.get(), batch);
        check(rc_dec == 0, std::string("llama_decode seq 0 rc == 0 for ") + tgt.family);

        // Verify memory_breakdown sums + child seq_pos_max(0) == 3 + seq_cp/seq_keep + clear + turbo scale
        const size_t total_mb = sum_breakdown(mem->memory_breakdown());

        auto check_kv_recr_pair = [&](const llama_memory_i * c0, const llama_memory_i * c1, const std::string & tag) {
            check(c0 != nullptr && c1 != nullptr, tag + ": both children non-null");
            check(total_mb == sum_breakdown(c0->memory_breakdown()) + sum_breakdown(c1->memory_breakdown()),
                    tag + ": memory_breakdown matches sum of wrapped children");
            check(c0->seq_pos_max(0) == 3 && c1->seq_pos_max(0) == 3,
                    tag + ": decode populated seq 0 [pos_max=3] in both children");
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            check(c0->seq_pos_max(1) == 3 && c1->seq_pos_max(1) == 3,
                    tag + ": seq_cp propagated to both children");
            llama_memory_seq_rm(mem, 1, -1, -1);
            check(c0->seq_pos_max(1) == -1 && c1->seq_pos_max(1) == -1,
                    tag + ": seq_rm dropped seq 1 in both children");
            llama_memory_clear(mem, true);
            check(c0->seq_pos_max(0) == -1 && c1->seq_pos_max(0) == -1,
                    tag + ": clear reset seq 0 in both children");
        };

        if (std::string(tgt.family) == "hybrid-idx") {
            const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx *>(mem);
            check(hyb != nullptr, "dynamic_cast<llama_memory_hybrid_idx>");
            if (hyb) {
                const auto * c0 = hyb->get_mem_attn();
                const auto * c1 = hyb->get_mem_recr();
                const auto * c2 = hyb->get_mem_idx();
                check(c0 && c1 && c2, "hybrid-idx: attn, recr, idx children non-null");
                check(total_mb == sum_breakdown(c0->memory_breakdown()) + sum_breakdown(c1->memory_breakdown()) + sum_breakdown(c2->memory_breakdown()),
                        "hybrid-idx: memory_breakdown matches 3 children");
                check(c0->seq_pos_max(0) == 3 && c1->seq_pos_max(0) == 3 && c2->seq_pos_max(0) == 3,
                        "hybrid-idx: decode populated seq 0 in all 3 children");
                llama_memory_seq_cp(mem, 0, 1, -1, -1);
                check(c0->seq_pos_max(1) == 3 && c1->seq_pos_max(1) == 3 && c2->seq_pos_max(1) == 3,
                        "hybrid-idx: seq_cp populated seq 1 in all 3 children");
                llama_memory_seq_rm(mem, 1, -1, -1);
                check(c0->seq_pos_max(1) == -1 && c1->seq_pos_max(1) == -1 && c2->seq_pos_max(1) == -1,
                        "hybrid-idx: seq_rm cleared seq 1 in all 3 children");
                llama_memory_clear(mem, true);
                check(c0->seq_pos_max(0) == -1 && c1->seq_pos_max(0) == -1 && c2->seq_pos_max(0) == -1,
                        "hybrid-idx: clear reset all 3 children");
            }
        } else if (std::string(tgt.family) == "hybrid") {
            const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem);
            check(hyb != nullptr, "dynamic_cast<llama_memory_hybrid>");
            if (hyb) check_kv_recr_pair(hyb->get_mem_attn(), hyb->get_mem_recr(), "hybrid");
        } else if (std::string(tgt.family) == "iswa") {
            const auto * iswa = dynamic_cast<const llama_kv_cache_iswa *>(mem);
            check(iswa != nullptr, "dynamic_cast<llama_kv_cache_iswa>");
            if (iswa) check_kv_recr_pair(iswa->get_base(), iswa->get_swa(), "iswa");
        } else if (std::string(tgt.family) == "hybrid-iswa") {
            const auto * hiswa = dynamic_cast<const llama_memory_hybrid_iswa *>(mem);
            check(hiswa != nullptr, "dynamic_cast<llama_memory_hybrid_iswa>");
            if (hiswa) check_kv_recr_pair(hiswa->get_mem_attn(), hiswa->get_mem_recr(), "hybrid-iswa");
        } else if (std::string(tgt.family) == "dsa") {
            const auto * dsa = dynamic_cast<const llama_kv_cache_dsa *>(mem);
            check(dsa != nullptr, "dynamic_cast<llama_kv_cache_dsa>");
            if (dsa) check_kv_recr_pair(dsa->get_mla(), dsa->get_lid(), "dsa");
        } else if (std::string(tgt.family) == "dsa-iswa") {
            const auto * diswa = dynamic_cast<const llama_kv_cache_dsa_iswa *>(mem);
            check(diswa != nullptr, "dynamic_cast<llama_kv_cache_dsa_iswa>");
            if (diswa) check_kv_recr_pair(diswa->get_dsa(), diswa->get_swa(), "dsa-iswa");
        } else if (std::string(tgt.family) == "msa") {
            const auto * msa = dynamic_cast<const llama_kv_cache_msa *>(mem);
            check(msa != nullptr, "dynamic_cast<llama_kv_cache_msa>");
            if (msa) check_kv_recr_pair(msa->get_base(), msa->get_idx(), "msa");
        } else if (std::string(tgt.family) == "dsv4") {
            const auto * dsv4 = dynamic_cast<const llama_kv_cache_dsv4 *>(mem);
            check(dsv4 != nullptr, "dynamic_cast<llama_kv_cache_dsv4>");
            if (dsv4) {
                const size_t parts_sum =
                    sum_breakdown(dsv4->get_raw()->memory_breakdown()) +
                    sum_breakdown(dsv4->get_csa()->memory_breakdown()) +
                    sum_breakdown(dsv4->get_hca()->memory_breakdown()) +
                    sum_breakdown(dsv4->get_lid()->memory_breakdown()) +
                    sum_breakdown(dsv4->get_csa_state()->memory_breakdown()) +
                    sum_breakdown(dsv4->get_hca_state()->memory_breakdown()) +
                    sum_breakdown(dsv4->get_lid_state()->memory_breakdown());
                check(total_mb == parts_sum, "dsv4: memory_breakdown matches all 7 sub-components");
                check(dsv4->get_raw()->seq_pos_max(0) == 3, "dsv4: decode populated kv_raw seq 0");
                // Confirm known OVERRIDDEN-PARTIAL DORMANT-BUG: seq_add shifts kv_raw without shifting kv_hca (ratio 1)
                const llama_pos hca_before = dsv4->get_hca()->seq_pos_max(0);
                llama_memory_seq_add(mem, 0, 0, -1, 4);
                check(dsv4->get_raw()->seq_pos_max(0) == 7 && dsv4->get_hca()->seq_pos_max(0) == hca_before,
                        "dsv4: seq_add known partial gap verified at runtime (kv_raw shifted, kv_hca unshifted)");
                llama_memory_clear(mem, true);
                check(dsv4->get_raw()->seq_pos_max(0) == -1 && dsv4->get_hca()->seq_pos_max(0) == -1,
                        "dsv4: clear reset seq 0 across raw & compressed");
            }
        }

        if (tgt.turbo_supported) {
            llama_memory_context_ptr mctx = mem->init_full();
            check(mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS,
                    std::string("init_full succeeds on ") + tgt.family);
            if (mctx) {
                check(mctx->get_turbo_innerq_scale_inv() != nullptr,
                        std::string("get_turbo_innerq_scale_inv != nullptr on TURBO4 ") + tgt.family);
            }
        }
    }

    LOG("Behavioral Probes: %zu composite family(s) verified on CPU; total assertions=%zu, failures=%zu\n",
            n_behav_models, n_assertions, n_failures);

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failures == 0 ? 0 : 1;
#endif
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool turbo_wht_graph = false;
    bool memory_delegation = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--turbo-wht-graph") == 0) {
            turbo_wht_graph = true;
        } else if (strcmp(argv[i], "--memory-delegation") == 0) {
            memory_delegation = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (turbo_wht_graph) {
            return test_turbo_wht_graph(arch_filter, seed, stdev, verbosity);
        }
        if (memory_delegation) {
            return test_memory_delegation(arch_filter, seed, stdev, verbosity);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
