#include "common.h"
#include "chat.h"
#include "log.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-chat.h"
#include "../src/llama-ext.h"
#include "../src/llama-context.h"
#include "../src/llama-model.h"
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
#include "../src/dispatch/model_descriptor.hpp"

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

#include <functional>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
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

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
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
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --turbo-wht-graph        Verify every TURBO* FLASH_ATTN_EXT node has a forward TURBO_WHT Q ancestor\n");
    LOG("  --memory-delegation      Audit composite memory/context delegation matrix and run CPU behavioral checks\n");
    LOG("  --graph-invariants       Audit (arch x KV policy) x graph-construction invariants in fork-isolated CPU children\n");
    LOG("  --template-surface       Audit Layer 1/2 chat templates and tokenizer pre-type tables (weight-free CPU)\n");
    LOG("  --quant-surface          Audit Axis 3 CPU slice: descriptor quant classification vs synthetic graph\n");
    LOG("  --rope-surface           Audit Axis 7: RoPE type x scaling surface & op_params decoding (two-tier CPU)\n");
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

// a CPU buffer type that is not host memory, e.g. experts read from a file on demand
// the base cannot be dereferenced, so a read through tensor->data crashes; the data is only accessible with set_tensor/get_tensor
static constexpr uintptr_t NON_HOST_BASE = 0x1000;

static uint8_t * non_host_data(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset) {
    return (uint8_t *) buffer->context + ((uintptr_t) tensor->data - NON_HOST_BASE) + offset;
}

static ggml_backend_buffer_type_t non_host_buffer_type() {
    static ggml_backend_buffer_i buffer_iface = {
        /* .free_buffer   = */ [](ggml_backend_buffer_t buffer) { free(buffer->context); },
        /* .get_base      = */ [](ggml_backend_buffer_t) { return (void *) NON_HOST_BASE; },
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            memset(non_host_data(buffer, tensor, offset), value, size);
        },
        /* .set_tensor    = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
            memcpy(non_host_data(buffer, tensor, offset), data, size);
        },
        /* .get_tensor    = */ [](ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
            memcpy(data, non_host_data(buffer, tensor, offset), size);
        },
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ [](ggml_backend_buffer_t buffer, uint8_t value) { memset(buffer->context, value, buffer->size); },
        /* .reset         = */ nullptr,
        /* .set_tensor_n  = */ nullptr,
        /* .get_tensor_n  = */ nullptr,
        /* .cpy_tensor_n  = */ nullptr,
    };
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "NonHost"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t buft, size_t size) {
                return ggml_backend_buffer_init(buft, buffer_iface, calloc(1, size), size);
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return (size_t) 64; },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /* .context = */ nullptr,
    };
    return &buft;
}

static bool supports_moe_cache(ggml_backend_dev_t dev) {
    ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * bank    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 128, 5);
    ggml_tensor * experts = ggml_view_3d(ctx.get(), bank, 192, 128, 4, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * cur     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 2, 2);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 2);

    return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx.get(), experts, cur, ids));
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_INKLING2_LOOP:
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
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_AION) {
        n_head  = 6;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_GLM_LOOP) {
            n_layer = 5;
        }
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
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
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_AION) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = arch == LLM_ARCH_AION
        ? 64
        : (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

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
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            // plamo2: the first layer is recurrent, like in the released models
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == (arch == LLM_ARCH_PLAMO2 ? 0u : 1u) ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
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
    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head);
    } else if (arch == LLM_ARCH_PLAMO2) {
        // no heads on the first layer, the head size comes from the metadata
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
    } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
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
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    if (arch == LLM_ARCH_GLM_LOOP) {
        ms.add_kv(LLM_KV_LOOP_START, uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,   uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>({1, 0, 1, 0, 0}));
    }
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 1});
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  32000.0f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,               "yarn");
        ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR,             16.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,       uint32_t(16));
    } else if (arch == LLM_ARCH_MAION_CODER) {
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
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else if (arch == LLM_ARCH_QUARK) {
        // three local layers, then a global one
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({1, 1, 1, 0}));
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

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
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
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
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

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_LLAMA4) {
        // NoPE layer in the middle instead of the default "every 4th layer", to exercise loading and the K-shift path with a non-default pattern
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, std::vector<uint32_t>({1, 0, 1, 1}));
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

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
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
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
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

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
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
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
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
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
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
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0, const float moe_cache_cpu_share = 0.0f) {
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
        ctx_params.moe_cache_cpu_share = moe_cache_cpu_share;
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
        std::vector<float> & ret, ggml_backend_dev_t dev = nullptr) {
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
            if (dev && i == i_embd_0 + 1) {
                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
                auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, i_embd_1 - i_embd_0);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
                GGML_ASSERT(buf);
                ggml_backend_tensor_set(src, embd.data(), 0, ggml_nbytes(src));

                const int32_t n = i_embd_1 - i - 1;
                GGML_ASSERT(llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n + 2) < 0);
                const int32_t first = llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n);
                GGML_ASSERT(first == (int32_t) (i - bounds[c]));
                for (int32_t j = 0; j < n; ++j) {
                    const llama_pos p = i + j;
                    const llama_pos pos[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(batch.get(), first + j, pos);
                    llama_batch_ext_set_output_logits(batch.get(), first + j, true);
                }
                i += n - 1;
                continue;
            }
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

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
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
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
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
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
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
        case LLM_ARCH_GEMMA4:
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
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_CLEF2 || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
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
        const llama_model_tensor_buft_override * experts; // where to keep the experts instead of the devices, see host_experts_test
        size_t                          moe_cache_size;
        float                           moe_cache_cpu_share;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, const llama_model_tensor_buft_override * experts = nullptr, size_t moe_cache_size = 0,
                float moe_cache_cpu_share = 0.0f)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), experts(experts), moe_cache_size(moe_cache_size),
              moe_cache_cpu_share(moe_cache_cpu_share) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    const llama_model_tensor_buft_override non_host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, non_host_buffer_type() },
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
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // room for all the experts that are used, so after the first tokens every lookup is a hit
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, no eviction", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 4096*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // the cache reads the experts with ggml_backend_tensor_get
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, non-host", LLAMA_SPLIT_MODE_LAYER, non_host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // once the cache is full, the CPU computes half of the misses from the host experts
                // the experts of the CPU read zero slots, which take part of the budget: 5 slots are left
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, CPU share", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 2304*1024, 0.5f);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it, the budget is split between the GPUs
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024*devices_meta.size());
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

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            // the router picks the same experts for every token (see fill_exp_probs_b) and the layers share the MoE cache:
            // the experts of 3 MoE layers do not fit, so the cache fills and evicts
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, moe && host_experts_test(arch) ? 4 : 0);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.experts;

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

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty()) ||
                    (dc.experts == non_host_experts_overrides && !supports_moe_cache(dc.devs[0]));
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (arch == LLM_ARCH_GLM_LOOP) {
                            GGML_ASSERT(llama_model_n_layer(model_and_ctx_cpu.first.get()) == 7);
                            GGML_ASSERT(llama_model_n_layer_offload(model_and_ctx_cpu.first.get()) == 5);
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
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
                                double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                if ((arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN3VL || arch == LLM_ARCH_GEMMA4) && dc.split_mode == LLAMA_SPLIT_MODE_LAYER) {
                                    for (bool mixed : {false, true}) {
                                        if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, mixed, logits_mixed, dc.devs[0]) != 0) {
                                            throw std::runtime_error("failed to decode tensor embeddings");
                                        }
                                        nmse_mixed = std::max(nmse_mixed, nmse(logits_chunks, logits_mixed));
                                    }
                                }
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

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_GLM_LOOP ||
                                 arch == LLM_ARCH_NEMOCHONK) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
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
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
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
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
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

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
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

// LLAMA4 reads the per-layer RoPE pattern from the GGUF: all-RoPE layouts (BOOL array as written by the converter,
// scalar UINT32 as written by llama-model-saver) must differ from the default "every 4th layer is NoPE", and the two encodings must agree
static int test_llama4_rope_pattern(const size_t seed, const float stdev, const int verbosity) {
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

    const std::vector<llama_token> tokens = get_tokens(16, 128, seed);
    const std::string key = llama_arch_kv_name(LLM_ARCH_LLAMA4, LLM_KV_ATTENTION_ROPE_PATTERN);

    auto run = [&](const char * name, const std::function<void(gguf_context *)> & set_pattern) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA4, true);
        gguf_remove_key(gguf_ctx.get(), key.c_str());
        set_pattern(gguf_ctx.get());
        auto mc = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        std::vector<float> logits = get_logits(mc.first.get(), mc.second.get(), tokens);
        LOG_INF("%s: %s\n", __func__, name);
        return logits;
    };

    const uint8_t all_rope[4] = {1, 1, 1, 1};
    const std::vector<float> l_default = run("default", [](gguf_context *) {});
    const std::vector<float> l_bool    = run("BOOL array 1,1,1,1", [&](gguf_context * g) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_BOOL, all_rope, 4);
    });
    const std::vector<float> l_u32     = run("UINT32 scalar 1", [&](gguf_context * g) {
        gguf_set_val_u32(g, key.c_str(), 1);
    });
    const std::vector<float> l_mixed   = run("UINT32 array 1,0,1,1", [&](gguf_context * g) {
        const uint32_t v[4] = {1, 0, 1, 1};
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, v, 4);
    });

    const double nmse_enc     = nmse(l_bool, l_u32);
    const double nmse_default = nmse(l_default, l_bool);
    const double nmse_mixed   = nmse(l_mixed, l_bool);
    LOG("llama4 rope_pattern: nmse(BOOL, scalar) = %.2e, nmse(default, all-RoPE) = %.2e, nmse(1,0,1,1, all-RoPE) = %.2e\n",
        nmse_enc, nmse_default, nmse_mixed);

    size_t n_failed = 0;
    if (!(nmse_enc < 1e-10)) {
        LOG("FAIL: BOOL array and scalar UINT32 all-RoPE patterns disagree\n");
        n_failed++;
    }
    if (!(nmse_default > 1e-6)) {
        LOG("FAIL: all-RoPE pattern behaves like the default pattern (rope_pattern ignored?)\n");
        n_failed++;
    }
    if (!(nmse_mixed > 1e-6)) {
        LOG("FAIL: pattern 1,0,1,1 behaves like all-RoPE\n");
        n_failed++;
    }
    LOG(n_failed == 0 ? "Summary: llama4 rope_pattern test passed\n" : "Summary: llama4 rope_pattern test failed\n");

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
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
        { "llama_memory_hybrid_idx_context", "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_attn",               "ctx_recr, ctx_idx",      "BENIGN",      "mem_idx forces GGML_TYPE_F16 under TURBO* and reads via get_rows" },
        { "llama_kv_cache_iswa",             "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_base",                "BENIGN",      "by design checks kv_swa (tighter/equal boundary when base is superset)" },
        { "llama_kv_cache_iswa",             "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_base",                "BENIGN",      "paired init_batch advances kv_base and kv_swa identically" },
        { "llama_kv_cache_dsa",              "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_mla",                 "kv_lid",                 "BENIGN",      "paired init_batch/seq_* keep kv_mla and kv_lid positions identical" },
        { "llama_kv_cache_dsa",              "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_mla",                 "kv_lid",                 "BENIGN",      "paired init_batch/seq_* keep kv_mla and kv_lid positions identical" },
        { "llama_kv_cache_dsa_context",      "get_turbo_innerq_scale_inv", "OVERRIDDEN-PARTIAL", "ctx_mla",                "ctx_lid",                "BENIGN",      "kv_lid is K-only indexer cache read by ggml_lightning_indexer" },
        { "llama_kv_cache_dsa_iswa",         "seq_pos_min",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_dsa",                 "BENIGN",      "by design checks kv_swa under paired DSA+SWA init_batch" },
        { "llama_kv_cache_dsa_iswa",         "seq_pos_max",                "OVERRIDDEN-PARTIAL", "kv_swa",                 "kv_dsa",                 "BENIGN",      "paired init_batch advances kv_dsa and kv_swa identically" },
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
                // Local only if all wrapped children's statuses are combined (either in ctors or override)
                if (spec.class_name == "llama_memory_hybrid_idx_context") {
                    const bool combines_idx =
                        contains_ident(body, "ctx_idx") &&
                        contains_ident(body, "llama_memory_status_combine");
                    ck = combines_idx ? cell_kind::OVERRIDDEN : cell_kind::OVERRIDDEN_PARTIAL;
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
    check(observed_partial == expected_suspects.size(), "OVERRIDDEN-PARTIAL suspect count == 25");
    check(matched_suspect_keys.size() == expected_suspects.size(), "all 25 expected suspects verified in source");

    LOG("Source Scan: 20 interface virtuals (19 PURE-VIRTUAL / 1 SENTINEL / 0 MEANINGFUL), "
        "8 composite memories + 9 composite contexts (165 active matrix cells), "
        "0 ABSENT+SENTINEL, %zu OVERRIDDEN-PARTIAL (0 LIVE / 4 DORMANT-BUG / 21 BENIGN / 0 UNKNOWN)\n",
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

namespace graph_inv_audit {

static const char * INV_NAMES[] = {
    "FA_Mask",
    "FA_KV_Type",
    "FA_Head_Dim",
    "FA_Turbo_WHT",
    "RoPE",
    "Norm_Weight",
    "MoE_Graph",
    "MoE_SlotStride",
    "Comp_Mem",
    "Out_PreReshape",
};
static constexpr size_t NUM_INVS = sizeof(INV_NAMES) / sizeof(INV_NAMES[0]);

enum class cell_status : uint8_t {
    PASS = 0,
    FAIL = 1,
    NA   = 2,
    NC   = 3,
    ABORT = 4,
};

struct inv_result {
    cell_status status = cell_status::NA;
    std::string detail;
};

struct target_cfg {
    llm_arch    arch;
    bool        moe = false;
    std::string label;       // "Dense" / "MoE" / "MoE_idx64_64" / "MoE_idx4_128"
    uint32_t    idx_n_head  = 0;
    uint32_t    idx_key_len = 0;
};

static const struct ggml_tensor * find_ancestor_op(
        const struct ggml_tensor * t,
        enum ggml_op target_op,
        int max_depth = 32) {
    for (int d = 0; t && d < max_depth; ++d) {
        if (t->op == target_op) {
            return t;
        }
        switch (t->op) {
            case GGML_OP_NONE:
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
            case GGML_OP_TURBO_WHT:
                t = t->src[0];
                break;
            default:
                return nullptr;
        }
    }
    return nullptr;
}

static bool has_direct_norm_ancestor(
        const struct ggml_tensor * t,
        const struct ggml_tensor * & out_norm) {
    for (int d = 0; t && d < 16; ++d) {
        if (t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_NORM ||
            t->op == GGML_OP_GROUP_NORM || t->op == GGML_OP_L2_NORM) {
            out_norm = t;
            return true;
        }
        switch (t->op) {
            case GGML_OP_NONE:
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
                t = t->src[0];
                break;
            default:
                return false;
        }
    }
    return false;
}

static bool has_view_slice_after_fa(
        const struct ggml_tensor * start,
        uint32_t expected_hv,
        const struct ggml_tensor * fa_node) {
    const struct ggml_tensor * t = start;
    for (int d = 0; t && d < 24; ++d) {
        if (t == fa_node) {
            return false; // reached fa_node without ever seeing an explicit slice/view to expected_hv
        }
        if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT || t->op == GGML_OP_RESHAPE) &&
            t->ne[0] == expected_hv) {
            return true;
        }
        switch (t->op) {
            case GGML_OP_NONE:
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
            case GGML_OP_TURBO_WHT:
            case GGML_OP_SCALE:
                t = t->src[0];
                break;
            default:
                return false;
        }
    }
    return false;
}

struct node_capture_t {
    std::vector<const struct ggml_tensor *> nodes;
};

static bool graph_node_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask && t) {
        static_cast<node_capture_t *>(user_data)->nodes.push_back(t);
    }
    return false;
}

static const struct ggml_tensor * unwrap_view_chain(const struct ggml_tensor * t) {
    int depth = 0;
    while (t && t->view_src && depth < 16) {
        t = t->view_src;
        depth++;
    }
    return t;
}

static void collect_kv_cache_ptrs(
        const llama_kv_cache * kv,
        const llama_hparams & hparams,
        std::set<const void *> & out_ptrs) {
    if (!kv) {
        return;
    }
    llama_memory_context_ptr mctx = const_cast<llama_kv_cache *>(kv)->init_full();
    const auto * kctx = dynamic_cast<const llama_kv_cache_context *>(mctx.get());
    if (!kctx) {
        return;
    }
    struct ggml_init_params gp = { 1024 * 1024, nullptr, true };
    ggml_context_ptr tmp(ggml_init(gp));
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        try {
            const ggml_tensor * tk = kctx->get_k(tmp.get(), (int32_t) il);
            if (tk) {
                const ggml_tensor * base_k = unwrap_view_chain(tk);
                if (base_k && base_k->data) {
                    out_ptrs.insert(base_k->data);
                }
            }
        } catch (const std::out_of_range &) {
        }
    }
}

static void collect_recr_ptrs(
        const llama_memory_recurrent * recr,
        const llama_hparams & hparams,
        std::set<const void *> & out_ptrs) {
    if (!recr) {
        return;
    }
    llama_memory_context_ptr mctx = const_cast<llama_memory_recurrent *>(recr)->init_full();
    const auto * rctx = dynamic_cast<const llama_memory_recurrent_context *>(mctx.get());
    if (!rctx) {
        return;
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (const ggml_tensor * tr = rctx->get_r_l((int32_t) il)) {
            if (tr->data) out_ptrs.insert(tr->data);
        }
        if (const ggml_tensor * ts = rctx->get_s_l((int32_t) il)) {
            if (ts->data) out_ptrs.insert(ts->data);
        }
        if (const ggml_tensor * tp = rctx->get_p_l((int32_t) il)) {
            if (tp->data) out_ptrs.insert(tp->data);
        }
    }
}

static void collect_dsv4_state_ptrs(
        const llama_dsv4_comp_state * cs,
        const llama_hparams & hparams,
        std::set<const void *> & out_ptrs) {
    if (!cs) {
        return;
    }
    struct ggml_init_params gp = { 1024 * 1024, nullptr, true };
    ggml_context_ptr tmp(ggml_init(gp));
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        try {
            if (const ggml_tensor * kv = cs->get_kv(tmp.get(), (int32_t) il)) {
                const ggml_tensor * b = unwrap_view_chain(kv);
                if (b && b->data) out_ptrs.insert(b->data);
            }
            if (const ggml_tensor * sc = cs->get_score(tmp.get(), (int32_t) il)) {
                const ggml_tensor * b = unwrap_view_chain(sc);
                if (b && b->data) out_ptrs.insert(b->data);
            }
        } catch (const std::out_of_range &) {
        }
    }
}

struct child_audit_packet {
    int32_t rc = 0; // 0 = ok, 1 = no context (clean nullptr), 2 = decode/encode failed
    int32_t is_turbo_kv = 0;
    uint32_t n_nodes = 0;
    uint32_t n_fa    = 0;
    uint32_t n_rope  = 0;
    uint32_t n_norm  = 0;
    uint32_t n_moe   = 0;
    uint8_t  status[10] = {};
    char     detail[10][256] = {};
    char     ctx_err[256] = {};
    char     comp_family[64] = {};
};

static void set_inv(child_audit_packet & pkt, size_t idx, cell_status st, const std::string & msg = "") {
    pkt.status[idx] = static_cast<uint8_t>(st);
    if (!msg.empty()) {
        snprintf(pkt.detail[idx], sizeof(pkt.detail[idx]), "%s", msg.c_str());
    } else {
        pkt.detail[idx][0] = '\0';
    }
}

static void fail_inv(child_audit_packet & pkt, size_t idx, const std::string & msg) {
    if (pkt.status[idx] != static_cast<uint8_t>(cell_status::FAIL)) {
        set_inv(pkt, idx, cell_status::FAIL, msg);
    }
}

static void collect_tensor_ptrs_rec(
        const struct ggml_tensor * t,
        std::set<const struct ggml_tensor *> & visited,
        std::set<const void *> & ptrs,
        int depth = 0) {
    if (!t || depth > 12 || !visited.insert(t).second) {
        return;
    }
    if (const auto * base = unwrap_view_chain(t)) {
        if (base->data) {
            ptrs.insert(base->data);
        }
    }
    if (t->data) {
        ptrs.insert(t->data);
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (t->src[s]) {
            collect_tensor_ptrs_rec(t->src[s], visited, ptrs, depth + 1);
        }
    }
}

static void check_graph_bundle(
        const std::vector<const struct ggml_tensor *> & nodes,
        const llama_model * model,
        const llama_context * lctx,
        bool is_turbo_policy,
        bool encode_model,
        child_audit_packet & pkt) {
    const llama_hparams & hparams = model->hparams;
    const ggml_type expected_kv_type = is_turbo_policy ? GGML_TYPE_TURBO4_0 : GGML_TYPE_F16;

    // Pre-collect inverse TURBO_WHT -> FLASH_ATTN_EXT links by backwards walk
    std::set<const struct ggml_tensor *> fa_has_inv_wht;
    std::set<const struct ggml_tensor *> fa_has_slice;
    for (const struct ggml_tensor * t : nodes) {
        if (!t) continue;
        if (t->op == GGML_OP_TURBO_WHT) {
            int dir = -1;
            std::memcpy(&dir, t->op_params, sizeof(int));
            if (dir == 1) {
                if (const auto * fa = find_ancestor_op(t->src[0], GGML_OP_FLASH_ATTN_EXT)) {
                    fa_has_inv_wht.insert(fa);
                }
            }
        }
        // Track downstream consumers (MUL_MAT / RESHAPE / ADD / VIEW) for V-pad slice verification
        for (int s = 0; s < 2; ++s) {
            if (!t->src[s]) continue;
            if (const auto * fa = find_ancestor_op(t->src[s], GGML_OP_FLASH_ATTN_EXT)) {
                int il = -1;
                const char * fn = ggml_get_name(fa);
                if (fn && strncmp(fn, "fattn_l", 7) == 0) {
                    il = std::atoi(fn + 7);
                }
                if (il >= 0 && (uint32_t) il < hparams.n_layer()) {
                    const uint32_t hv = hparams.n_embd_head_v((uint32_t) il);
                    if (hv > 0 && has_view_slice_after_fa(t->src[s], hv, fa)) {
                        fa_has_slice.insert(fa);
                    }
                }
            }
        }
    }

    for (const struct ggml_tensor * t : nodes) {
        if (!t) continue;
        pkt.n_nodes++;

        // 1-4 & 10: FLASH_ATTN_EXT checks
        if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            pkt.n_fa++;
            const struct ggml_tensor * q    = t->src[0];
            const struct ggml_tensor * k    = t->src[1];
            const struct ggml_tensor * v    = t->src[2];
            const struct ggml_tensor * mask = t->src[3];
            const struct ggml_tensor * kv_rows = t->src[5];

            int il = -1;
            const char * tname = ggml_get_name(t);
            if (tname && strncmp(tname, "fattn_l", 7) == 0) {
                il = std::atoi(tname + 7);
            }

            // INV 0: FA_Mask
            const bool mask_required = hparams.causal_attn || !encode_model;
            if (mask_required && mask == nullptr) {
                fail_inv(pkt, 0, std::string(tname ? tname : "fattn") + ": null kq_mask under causal/decoder attn");
            } else if (mask != nullptr) {
                if (mask->type != GGML_TYPE_F16) {
                    fail_inv(pkt, 0, std::string(tname ? tname : "fattn") + ": mask type != F16");
                } else {
                    const int64_t need_kv = kv_rows ? kv_rows->ne[0] : (k ? k->ne[1] : 0);
                    if (mask->ne[0] < need_kv || mask->ne[1] < (q ? q->ne[1] : 0)) {
                        fail_inv(pkt, 0, std::string(tname ? tname : "fattn") + ": mask shape too small");
                    }
                }
            }

            // INV 1: FA_KV_Type
            const bool has_kv_mem = (llama_get_memory(const_cast<llama_context *>(lctx)) != nullptr);
            if (k && v) {
                if (has_kv_mem) {
                    if (k->type != expected_kv_type || v->type != expected_kv_type) {
                        char buf[200];
                        snprintf(buf, sizeof(buf), "%s: K=%s V=%s != policy %s",
                                tname ? tname : "fattn", ggml_type_name(k->type), ggml_type_name(v->type),
                                ggml_type_name(expected_kv_type));
                        fail_inv(pkt, 1, buf);
                    }
                } else {
                    if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
                        fail_inv(pkt, 1, std::string(tname ? tname : "fattn") + ": no-mem FA K/V not F16");
                    }
                }
            }

            // INV 2: FA_Head_Dim
            if (!q || !k || !v || q->ne[0] != k->ne[0] || k->ne[1] != v->ne[1] ||
                k->ne[2] != v->ne[2] || (q->ne[2] % k->ne[2] != 0) ||
                (!kv_rows && (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3]))) {
                char buf[220];
                snprintf(buf, sizeof(buf), "%s: Q[%lld,*,*,%lld] K[%lld,%lld,%lld,%lld] V[%lld,%lld,%lld,%lld]",
                        tname ? tname : "fattn",
                        q ? (long long)q->ne[0] : -1LL, q ? (long long)q->ne[3] : -1LL,
                        k ? (long long)k->ne[0] : -1LL, k ? (long long)k->ne[1] : -1LL, k ? (long long)k->ne[2] : -1LL, k ? (long long)k->ne[3] : -1LL,
                        v ? (long long)v->ne[0] : -1LL, v ? (long long)v->ne[1] : -1LL, v ? (long long)v->ne[2] : -1LL, v ? (long long)v->ne[3] : -1LL);
                fail_inv(pkt, 2, buf);
            } else if (il >= 0 && (uint32_t) il < hparams.n_layer()) {
                const uint32_t hk = hparams.n_embd_head_k((uint32_t) il);
                const uint32_t hv = hparams.n_embd_head_v((uint32_t) il);
                const uint32_t hk_pad = (is_turbo_kv_type(k->type) && hk % 128 != 0) ? ((hk + 127) / 128) * 128 : hk;
                const uint32_t hv_pad = (is_turbo_kv_type(v->type) && !hparams.is_mla() && hv % 128 != 0) ? ((hv + 127) / 128) * 128 : hv;
                const uint32_t hk_mla = hparams.n_embd_head_k_mla();
                const uint32_t hv_mla = hparams.n_embd_head_v_mla();
                const uint32_t hk_mla_pad = (is_turbo_kv_type(k->type) && hk_mla % 128 != 0) ? ((hk_mla + 127) / 128) * 128 : hk_mla;
                const uint32_t nh = hparams.n_head((uint32_t) il);
                const uint32_t nh_kv = hparams.n_head_kv((uint32_t) il);
                const uint32_t idx_hs = hparams.indexer_head_size;
                const uint32_t idx_hs_pad = (is_turbo_kv_type(k->type) && idx_hs % 128 != 0) ? ((idx_hs + 127) / 128) * 128 : idx_hs;
                const bool k_ok = (k->ne[0] == hk || k->ne[0] == hk_pad ||
                                   k->ne[0] == hparams.n_lora_kv + hparams.n_rot((uint32_t) il) ||
                                   (hk_mla > 0 && (k->ne[0] == hk_mla || k->ne[0] == hk_mla_pad)) ||
                                   (hparams.n_embd_head_k_mla_swa > 0 && k->ne[0] == hparams.n_embd_head_k_mla_swa) ||
                                   (idx_hs > 0 && (k->ne[0] == idx_hs || k->ne[0] == idx_hs_pad)));
                const bool v_ok = (v->ne[0] == hv || v->ne[0] == hv_pad ||
                                   (hparams.n_lora_kv > 0 && v->ne[0] == hparams.n_lora_kv) ||
                                   (hv_mla > 0 && v->ne[0] == hv_mla) ||
                                   (hparams.n_embd_head_v_mla_swa > 0 && v->ne[0] == hparams.n_embd_head_v_mla_swa) ||
                                   (idx_hs > 0 && (v->ne[0] == idx_hs || v->ne[0] == idx_hs_pad)) ||
                                   v->ne[0] == k->ne[0]);
                const bool head_ok = (nh == 0 || q->ne[2] == nh || q->ne[2] == nh_kv ||
                                      (hparams.indexer_n_head > 0 && q->ne[2] == hparams.indexer_n_head));
                if (!k_ok || !v_ok || !head_ok) {
                    char buf[220];
                    snprintf(buf, sizeof(buf), "%s (il=%d): K0=%lld V0=%lld Q2=%lld vs hparams hk=%u hv=%u nh=%u",
                            tname ? tname : "fattn", il, (long long)k->ne[0], (long long)v->ne[0], (long long)q->ne[2],
                            hk, hv, nh);
                    fail_inv(pkt, 2, buf);
                }
            }

            // INV 3: FA_Turbo_WHT
            if (is_turbo_policy && ((k && is_turbo_kv_type(k->type)) || (v && is_turbo_kv_type(v->type)))) {
                const bool miss_fwd = (k && is_turbo_kv_type(k->type) && !has_forward_turbo_wht_q_ancestor(q));
                const bool miss_inv = (v && is_turbo_kv_type(v->type) && !fa_has_inv_wht.count(t));
                if (miss_fwd && miss_inv) {
                    fail_inv(pkt, 3, std::string(tname ? tname : "fattn") + ": missing forward TURBO_WHT(Q) AND inverse TURBO_WHT(O)");
                } else if (miss_fwd) {
                    fail_inv(pkt, 3, std::string(tname ? tname : "fattn") + ": missing forward TURBO_WHT Q ancestor");
                } else if (miss_inv) {
                    fail_inv(pkt, 3, std::string(tname ? tname : "fattn") + ": missing inverse TURBO_WHT consumer");
                }
            }

            // INV 9: Out_PreReshape
            if (v && k && is_turbo_kv_type(v->type) && il >= 0 && (uint32_t) il < hparams.n_layer() && !hparams.is_mla()) {
                const uint32_t hv = hparams.n_embd_head_v((uint32_t) il);
                if (v->ne[0] > hv && hv > 0 && !fa_has_slice.count(t)) {
                    char buf[180];
                    snprintf(buf, sizeof(buf), "%s (il=%d): padded V=%lld > orig hv=%u without slice before reshape/proj",
                            tname ? tname : "fattn", il, (long long)v->ne[0], hv);
                    fail_inv(pkt, 9, buf);
                }
            }
        }

        // INV 4: RoPE
        if (t->op == GGML_OP_ROPE) {
            pkt.n_rope++;
            const struct ggml_tensor * x    = t->src[0];
            const struct ggml_tensor * pos  = t->src[1];
            const struct ggml_tensor * freq = t->src[2];
            int32_t params[16] = {};
            std::memcpy(params, t->op_params, sizeof(params));
            const int32_t n_dims = params[1];
            const int32_t mode   = params[2];
            const bool    mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
            if (!x || n_dims <= 0 || n_dims > x->ne[0] || (n_dims % 2 != 0)) {
                char buf[160];
                snprintf(buf, sizeof(buf), "RoPE node %s invalid n_dims=%d vs x->ne[0]=%lld",
                        ggml_get_name(t), n_dims, x ? (long long)x->ne[0] : -1LL);
                fail_inv(pkt, 4, buf);
            } else if (!pos || pos->type != GGML_TYPE_I32 || !ggml_is_vector(pos) ||
                       pos->ne[0] != x->ne[2] * (mrope ? 4 : 1)) {
                char buf[180];
                snprintf(buf, sizeof(buf), "RoPE node %s pos invalid (pos0=%lld vs x2=%lld mrope=%d)",
                        ggml_get_name(t), pos ? (long long)pos->ne[0] : -1LL, (long long)x->ne[2], (int)mrope);
                fail_inv(pkt, 4, buf);
            } else if (freq && (freq->type != GGML_TYPE_F32 || freq->ne[0] < n_dims / 2)) {
                fail_inv(pkt, 4, std::string("RoPE freq invalid on ") + ggml_get_name(t));
            } else if (mrope) {
                const int64_t sum_sec = int64_t(params[11]) + params[12] + params[13] + params[14];
                if (sum_sec <= 0 || sum_sec > n_dims) {
                    char buf[160];
                    snprintf(buf, sizeof(buf), "M-RoPE sections sum %lld out of range for n_dims=%d",
                            (long long)sum_sec, n_dims);
                    fail_inv(pkt, 4, buf);
                }
            }
        }

        // INV 5: Norm_Weight
        if (t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_NORM ||
            t->op == GGML_OP_GROUP_NORM || t->op == GGML_OP_L2_NORM) {
            pkt.n_norm++;
            if (t->op == GGML_OP_GROUP_NORM) {
                int32_t ng = 0;
                float eps = 0.0f;
                std::memcpy(&ng,  t->op_params,     sizeof(int32_t));
                std::memcpy(&eps, t->op_params + 1, sizeof(float));
                if (ng <= 0 || !t->src[0] || (t->src[0]->ne[0] % ng != 0) || eps < 0.0f) {
                    fail_inv(pkt, 5, "GROUP_NORM invalid groups or negative eps");
                }
            } else {
                float eps = 0.0f;
                std::memcpy(&eps, t->op_params, sizeof(float));
                if (eps < 0.0f || std::isnan(eps)) {
                    fail_inv(pkt, 5, "NORM invalid negative/NaN eps");
                }
            }
        }
        if (t->op == GGML_OP_MUL) {
            for (int s = 0; s < 2; ++s) {
                const struct ggml_tensor * norm_node = nullptr;
                if (t->src[s] && has_direct_norm_ancestor(t->src[s], norm_node)) {
                    const struct ggml_tensor * mw = t->src[1 - s];
                    if (!mw || !ggml_can_repeat(mw, t->src[s]) ||
                        (mw->ne[0] != t->src[s]->ne[0] && mw->ne[0] != 1)) {
                        char buf[180];
                        snprintf(buf, sizeof(buf), "Norm MUL weight mismatch: norm_in0=%lld mw0=%lld on %s",
                                (long long)t->src[s]->ne[0], mw ? (long long)mw->ne[0] : -1LL, ggml_get_name(t));
                        fail_inv(pkt, 5, buf);
                    }
                }
            }
        }

        // INV 6: MoE_Graph (MUL_MAT_ID graph-checkable properties)
        if (t->op == GGML_OP_MUL_MAT_ID) {
            pkt.n_moe++;
            const struct ggml_tensor * as  = t->src[0];
            const struct ggml_tensor * b   = t->src[1];
            const struct ggml_tensor * ids = t->src[2];
            if (!as || !b || !ids || ids->type != GGML_TYPE_I32 ||
                b->ne[0] != as->ne[0] || ids->ne[1] != b->ne[2] ||
                (b->ne[1] != 1 && b->ne[1] != ids->ne[0]) ||
                ids->ne[0] > as->ne[2] ||
                (hparams.n_expert > 0 && as->ne[2] != hparams.n_expert && as->ne[2] != 2) ||
                (as->ne[0] % 2 != 0 || as->ne[1] % 2 != 0)) {
                char buf[220];
                snprintf(buf, sizeof(buf), "MUL_MAT_ID mismatch: as=[%lld,%lld,%lld] b=[%lld,%lld,%lld] ids=[%lld,%lld]",
                        as ? (long long)as->ne[0] : -1LL, as ? (long long)as->ne[1] : -1LL, as ? (long long)as->ne[2] : -1LL,
                        b ? (long long)b->ne[0] : -1LL, b ? (long long)b->ne[1] : -1LL, b ? (long long)b->ne[2] : -1LL,
                        ids ? (long long)ids->ne[0] : -1LL, ids ? (long long)ids->ne[1] : -1LL);
                fail_inv(pkt, 6, buf);
            }
        }

        // INV 9: Generic GGML_OP_RESHAPE element-count invariant
        if (t->op == GGML_OP_RESHAPE) {
            const struct ggml_tensor * s = t->src[0];
            if (!s || !ggml_is_contiguous(s) || ggml_nelements(s) != ggml_nelements(t)) {
                fail_inv(pkt, 9, std::string("RESHAPE mismatch on ") + ggml_get_name(t));
            }
        }
    }

    // INV 8: Comp_Mem — cross-check active graph backing pointers against Axis 4 wrap set
    llama_memory_t mem = llama_get_memory(const_cast<llama_context *>(lctx));
    if (mem) {
        std::set<const struct ggml_tensor *> vis_t;
        std::set<const void *> graph_ptrs;
        for (const struct ggml_tensor * n : nodes) {
            collect_tensor_ptrs_rec(n, vis_t, graph_ptrs);
        }

        auto any_ptr_used = [&](const std::set<const void *> & child_ptrs) -> bool {
            for (const void * p : child_ptrs) {
                if (graph_ptrs.count(p)) {
                    return true;
                }
            }
            return false;
        };

        if (const auto * hidx = dynamic_cast<const llama_memory_hybrid_idx *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "hybrid-idx");
            std::set<const void *> p_attn, p_recr, p_idx;
            collect_kv_cache_ptrs(hidx->get_mem_attn(), hparams, p_attn);
            collect_recr_ptrs(hidx->get_mem_recr(), hparams, p_recr);
            collect_kv_cache_ptrs(hidx->get_mem_idx(), hparams, p_idx);
            if (!any_ptr_used(p_attn) || !any_ptr_used(p_recr) || (hidx->get_mem_idx() && !any_ptr_used(p_idx))) {
                fail_inv(pkt, 8, "hybrid-idx omitted wrapped child in graph");
            }
        } else if (const auto * hiswa = dynamic_cast<const llama_memory_hybrid_iswa *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "hybrid-iswa");
            std::set<const void *> p_base, p_swa, p_recr;
            if (hiswa->get_mem_attn()) {
                collect_kv_cache_ptrs(hiswa->get_mem_attn()->get_base(), hparams, p_base);
                collect_kv_cache_ptrs(hiswa->get_mem_attn()->get_swa(),  hparams, p_swa);
            }
            collect_recr_ptrs(hiswa->get_mem_recr(), hparams, p_recr);
            if ((!p_base.empty() && !any_ptr_used(p_base)) || (!p_swa.empty() && !any_ptr_used(p_swa)) || !any_ptr_used(p_recr)) {
                fail_inv(pkt, 8, "hybrid-iswa omitted wrapped child in graph");
            }
        } else if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "hybrid");
            std::set<const void *> p_attn, p_recr;
            collect_kv_cache_ptrs(hyb->get_mem_attn(), hparams, p_attn);
            collect_recr_ptrs(hyb->get_mem_recr(), hparams, p_recr);
            if ((!p_attn.empty() && !any_ptr_used(p_attn)) || (!p_recr.empty() && !any_ptr_used(p_recr))) {
                fail_inv(pkt, 8, "hybrid omitted wrapped child in graph");
            }
        } else if (const auto * iswa = dynamic_cast<const llama_kv_cache_iswa *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "iswa");
            std::set<const void *> p_base, p_swa;
            collect_kv_cache_ptrs(iswa->get_base(), hparams, p_base);
            collect_kv_cache_ptrs(iswa->get_swa(),  hparams, p_swa);
            if ((!p_base.empty() && !any_ptr_used(p_base)) || (!p_swa.empty() && !any_ptr_used(p_swa))) {
                fail_inv(pkt, 8, "iswa omitted wrapped child in graph");
            }
        } else if (const auto * diswa = dynamic_cast<const llama_kv_cache_dsa_iswa *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "dsa-iswa");
            std::set<const void *> p_mla, p_lid, p_swa;
            if (diswa->get_dsa()) {
                collect_kv_cache_ptrs(diswa->get_dsa()->get_mla(), hparams, p_mla);
                collect_kv_cache_ptrs(diswa->get_dsa()->get_lid(), hparams, p_lid);
            }
            collect_kv_cache_ptrs(diswa->get_swa(), hparams, p_swa);
            if ((!p_mla.empty() && !any_ptr_used(p_mla)) || (!p_lid.empty() && !any_ptr_used(p_lid)) || (!p_swa.empty() && !any_ptr_used(p_swa))) {
                fail_inv(pkt, 8, "dsa-iswa omitted wrapped child in graph");
            }
        } else if (const auto * dsa = dynamic_cast<const llama_kv_cache_dsa *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "dsa");
            std::set<const void *> p_mla, p_lid;
            collect_kv_cache_ptrs(dsa->get_mla(), hparams, p_mla);
            collect_kv_cache_ptrs(dsa->get_lid(), hparams, p_lid);
            if ((!p_mla.empty() && !any_ptr_used(p_mla)) || (!p_lid.empty() && !any_ptr_used(p_lid))) {
                fail_inv(pkt, 8, "dsa omitted wrapped child in graph");
            }
        } else if (const auto * msa = dynamic_cast<const llama_kv_cache_msa *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "msa");
            std::set<const void *> p_base, p_idx;
            collect_kv_cache_ptrs(msa->get_base(), hparams, p_base);
            collect_kv_cache_ptrs(msa->get_idx(),  hparams, p_idx);
            if ((!p_base.empty() && !any_ptr_used(p_base)) || (!p_idx.empty() && !any_ptr_used(p_idx))) {
                fail_inv(pkt, 8, "msa omitted wrapped child in graph");
            }
        } else if (const auto * dsv4 = dynamic_cast<const llama_kv_cache_dsv4 *>(mem)) {
            snprintf(pkt.comp_family, sizeof(pkt.comp_family), "dsv4");
            std::set<const void *> p_raw_base, p_raw_swa, p_csa, p_hca, p_lid, p_st_csa, p_st_hca, p_st_lid;
            if (dsv4->get_raw()) {
                collect_kv_cache_ptrs(dsv4->get_raw()->get_base(), hparams, p_raw_base);
                collect_kv_cache_ptrs(dsv4->get_raw()->get_swa(),  hparams, p_raw_swa);
            }
            collect_kv_cache_ptrs(dsv4->get_csa(), hparams, p_csa);
            collect_kv_cache_ptrs(dsv4->get_hca(), hparams, p_hca);
            collect_kv_cache_ptrs(dsv4->get_lid(), hparams, p_lid);
            collect_dsv4_state_ptrs(dsv4->get_csa_state(), hparams, p_st_csa);
            collect_dsv4_state_ptrs(dsv4->get_hca_state(), hparams, p_st_hca);
            collect_dsv4_state_ptrs(dsv4->get_lid_state(), hparams, p_st_lid);
            if ((!p_raw_base.empty() && !any_ptr_used(p_raw_base)) || (!p_raw_swa.empty() && !any_ptr_used(p_raw_swa)) ||
                (!p_csa.empty() && !any_ptr_used(p_csa)) || (!p_hca.empty() && !any_ptr_used(p_hca)) ||
                (!p_lid.empty() && !any_ptr_used(p_lid)) || (!p_st_csa.empty() && !any_ptr_used(p_st_csa)) ||
                (!p_st_hca.empty() && !any_ptr_used(p_st_hca)) || (!p_st_lid.empty() && !any_ptr_used(p_st_lid))) {
                fail_inv(pkt, 8, "dsv4 omitted wrapped child/state in graph");
            }
        }
    }
}

static child_audit_packet run_single_child(
        const target_cfg & tgt,
        bool is_turbo_kv,
        ggml_backend_dev_t cpu_dev,
        size_t seed,
        float stdev) {
    child_audit_packet pkt;
    pkt.is_turbo_kv = is_turbo_kv ? 1 : 0;
#if defined(__unix__) || defined(__APPLE__)
    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) {
        pkt.rc = 2;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "pipe() failed");
        return pkt;
    }
    fflush(nullptr);
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        pkt.rc = 2;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "fork() failed");
        return pkt;
    }
    if (pid == 0) {
        close(pipefd[0]);
        child_audit_packet cpkt;
        cpkt.is_turbo_kv = is_turbo_kv ? 1 : 0;
        for (size_t i = 0; i < NUM_INVS; ++i) {
            set_inv(cpkt, i, cell_status::PASS);
        }

        // Capture last error log in child so init failures are explanatory
        struct log_cap_t {
            char last_err[256] = {};
        } lcap;
        llama_log_set([](ggml_log_level level, const char * text, void * ud) {
            if (level == GGML_LOG_LEVEL_ERROR && text && *text) {
                auto * lc = static_cast<log_cap_t *>(ud);
                std::string s(text);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
                snprintf(lc->last_err, sizeof(lc->last_err), "%s", s.c_str());
            }
        }, &lcap);

        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(tgt.arch, tgt.moe);
            if (tgt.arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            if (tgt.idx_n_head > 0) {
                kv_writer ms(tgt.arch, gguf_ctx.get());
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, tgt.idx_n_head);
            }
            if (tgt.idx_key_len > 0) {
                kv_writer ms(tgt.arch, gguf_ctx.get());
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, tgt.idx_key_len);
                if (tgt.idx_key_len == 64 && tgt.arch == LLM_ARCH_QWEN4EXP) {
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
            ctx_params.type_k          = is_turbo_kv ? GGML_TYPE_TURBO4_0 : GGML_TYPE_F16;
            ctx_params.type_v          = is_turbo_kv ? GGML_TYPE_TURBO4_0 : GGML_TYPE_F16;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            node_capture_t cap;
            ctx_params.cb_eval           = graph_node_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                cpkt.rc = 1;
                snprintf(cpkt.ctx_err, sizeof(cpkt.ctx_err), "%s",
                        lcap.last_err[0] ? lcap.last_err : "llama_init_from_model returned nullptr");
            } else {
                const bool encode_model =
                    tgt.arch == LLM_ARCH_T5 || tgt.arch == LLM_ARCH_DREAM ||
                    tgt.arch == LLM_ARCH_LLADA || tgt.arch == LLM_ARCH_LLADA_MOE ||
                    tgt.arch == LLM_ARCH_RND1;

                const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                const auto tokens = get_tokens(4, n_vocab, seed);
                common_batch batch(lctx.get());
                for (uint32_t pos = 0; pos < tokens.size(); ++pos) {
                    batch.add(tokens[pos], (llama_pos) pos, 0, true);
                }

                if (encode_model) {
                    cap.nodes.clear();
                    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) != 0) {
                        cpkt.rc = 2;
                        snprintf(cpkt.ctx_err, sizeof(cpkt.ctx_err), "llama_process(ENCODE) failed: %s", lcap.last_err);
                    } else {
                        check_graph_bundle(cap.nodes, model.get(), lctx.get(), is_turbo_kv, true, cpkt);
                    }
                }
                if (cpkt.rc == 0) {
                    cap.nodes.clear();
                    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        cpkt.rc = 2;
                        snprintf(cpkt.ctx_err, sizeof(cpkt.ctx_err), "llama_process(DECODE) failed: %s", lcap.last_err);
                    } else {
                        check_graph_bundle(cap.nodes, model.get(), lctx.get(), is_turbo_kv, encode_model, cpkt);
                    }
                }

                if (cpkt.rc == 0) {
                    // Finalize NOT-APPLICABLE vs NOT-CHECKABLE cells
                    if (cpkt.n_fa == 0) {
                        set_inv(cpkt, 0, cell_status::NA);
                        set_inv(cpkt, 1, cell_status::NA);
                        set_inv(cpkt, 2, cell_status::NA);
                        set_inv(cpkt, 3, cell_status::NA);
                    } else if (!is_turbo_kv) {
                        set_inv(cpkt, 3, cell_status::NA);
                    }
                    if (cpkt.n_rope == 0) {
                        set_inv(cpkt, 4, cell_status::NA);
                    }
                    if (cpkt.n_norm == 0) {
                        set_inv(cpkt, 5, cell_status::NA);
                    }
                    if (cpkt.n_moe == 0 && model->hparams.n_expert == 0) {
                        set_inv(cpkt, 6, cell_status::NA);
                        set_inv(cpkt, 7, cell_status::NA);
                    } else {
                        if (cpkt.n_moe == 0) {
                            set_inv(cpkt, 6, cell_status::NA);
                        }
                        // Slot stride lives in llama_moe_cache runtime, not ggml_cgraph
                        set_inv(cpkt, 7, cell_status::NC, "MoE cache slot_stride requires runtime weights/Tier-3 cache");
                    }
                    if (cpkt.comp_family[0] == '\0') {
                        set_inv(cpkt, 8, cell_status::NA);
                    }
                }
            }
        } catch (const std::exception & err) {
            cpkt.rc = 2;
            snprintf(cpkt.ctx_err, sizeof(cpkt.ctx_err), "exception: %s", err.what());
        }

        const uint8_t * ptr = reinterpret_cast<const uint8_t *>(&cpkt);
        size_t rem = sizeof(cpkt);
        while (rem > 0) {
            const ssize_t n = write(pipefd[1], ptr, rem);
            if (n <= 0) break;
            ptr += n;
            rem -= static_cast<size_t>(n);
        }
        close(pipefd[1]);
        _exit(0);
    }

    close(pipefd[1]);
    std::vector<uint8_t> buf;
    buf.reserve(sizeof(child_audit_packet));
    uint8_t tmp[512];
    for (;;) {
        const ssize_t n = read(pipefd[0], tmp, sizeof(tmp));
        if (n > 0) {
            buf.insert(buf.end(), tmp, tmp + n);
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    close(pipefd[0]);

    int wstatus = 0;
    while (waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}

    if (WIFSIGNALED(wstatus)) {
        pkt.rc = 3;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "CHILD_SIGNALED(sig=%d)", WTERMSIG(wstatus));
        for (size_t i = 0; i < NUM_INVS; ++i) {
            set_inv(pkt, i, cell_status::FAIL, pkt.ctx_err);
        }
        return pkt;
    }
    if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0 || buf.size() != sizeof(child_audit_packet)) {
        pkt.rc = 2;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "child exited abnormally (status=%d, bytes=%zu)", wstatus, buf.size());
        return pkt;
    }
    std::memcpy(&pkt, buf.data(), sizeof(pkt));
#else
    (void) tgt; (void) cpu_dev; (void) seed; (void) stdev;
    pkt.rc = 2;
    snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "fork isolation requires POSIX");
#endif
    return pkt;
}

} // namespace graph_inv_audit

static int test_graph_invariants(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;
        int verbosity;
        user_data_t(int v) : verbosity(v) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * u = static_cast<const user_data_t *>(user_data);
        if (common_log_get_verbosity(level) <= u->verbosity) {
            u->log_old.callback(level, text, u->log_old.user_data);
        }
    }, &ud);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        LOG_ERR("%s: CPU backend device not found\n", __func__);
        llama_log_set(ud.log_old.callback, ud.log_old.user_data);
        return 1;
    }

    using namespace graph_inv_audit;

    std::vector<target_cfg> targets;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) continue;
            if (!moe && moe_mandatory(arch)) continue;
            targets.push_back({ arch, moe, moe ? "MoE" : "Dense", 0, 0 });
        }
    }
    if (arch_matches(arch_filter, LLM_ARCH_QWEN4EXP)) {
        targets.push_back({ LLM_ARCH_QWEN4EXP, true, "MoE_idx64_64", 64, 64 });
        targets.push_back({ LLM_ARCH_QWEN4EXP, true, "MoE_idx4_128", 4, 128 });
    }

    struct expected_gap_t {
        std::string arch;
        std::string label;
        std::string kv;
        std::string inv;       // primary invariant name, "CHILD_SIGNAL", or "KNOWN-ABORT"
        std::string alt_inv;   // optional secondary manifestation (e.g. UB crash vs FA_KV_Type)
        std::string severity;  // "LIVE-BUG" | "DORMANT-BUG" | "BENIGN" | "UNKNOWN"
        std::string reason;
    };
    const std::vector<expected_gap_t> expected_gaps = {
        // Empty: deepseek41 x TURBO* is cleanly rejected at context creation (llama-context.cpp:5048),
        // matching t5/t5encoder (llama-context.cpp:5041). :528 assert restored to strict ==.
    };
    auto find_gap = [&](const char * a, const std::string & l, const char * kv, const char * inv) -> const expected_gap_t * {
        for (const auto & g : expected_gaps) {
            if (g.arch == a && g.label == l && g.kv == kv && (g.inv == inv || (!g.alt_inv.empty() && g.alt_inv == inv))) {
                return &g;
            }
        }
        return nullptr;
    };
    std::set<std::string> matched_gaps;

    const std::set<std::string> known_target_keys = {
        "llama:Dense", "llama:MoE", "llama4:MoE", "deci:Dense", "falcon:Dense", "baichuan:Dense",
        "grok:MoE", "gpt2:Dense", "gptneox:Dense", "mpt:Dense", "starcoder:Dense", "refact:Dense",
        "refact:MoE", "bloom:Dense", "stablelm:Dense", "qwen:Dense", "qwen2:Dense", "qwen2moe:MoE",
        "qwen2vl:Dense", "sensenova_u1:Dense", "qwen3:Dense", "qwen3moe:MoE", "flint:MoE", "qwen3next:MoE",
        "qwen3vl:Dense", "qwen3vlmoe:MoE", "qwen35:Dense", "qwen35moe:MoE", "clover_moe:MoE", "qwen4exp:MoE",
        "phi2:Dense", "phi3:Dense", "phimoe:MoE", "plamo:Dense", "plamo2:Dense", "plamo3:Dense",
        "codeshell:Dense", "orion:Dense", "internlm2:Dense", "minicpm:Dense", "minicpm:MoE", "minicpm3:Dense",
        "gemma:Dense", "gemma2:Dense", "gemma3:Dense", "gemma3n:Dense", "gemma4:Dense", "starcoder2:Dense",
        "mamba:Dense", "mamba2:Dense", "maple:MoE", "jamba:Dense", "falcon-h1:Dense", "xverse:Dense",
        "command-r:Dense", "cohere2:Dense", "cohere2moe:MoE", "dbrx:MoE", "olmo:Dense", "olmo2:Dense",
        "olmoe:MoE", "muse-glimmer:Dense", "muse-spark:MoE", "openelm:Dense", "arctic:MoE", "deepseek:MoE",
        "deepseek2:MoE", "deepseek32:MoE", "deepseek4:MoE", "deepseek41:MoE", "xing4_0:MoE", "chatglm:Dense",
        "glm4:Dense", "glm4moe:MoE", "glm-dsa:MoE", "bitnet:Dense", "t5:Dense", "jais:Dense",
        "jais2:Dense", "nemotron:Dense", "nemotron_h:Dense", "nemotron_h_moe:Dense", "metis16:MoE", "exaone:Dense",
        "exaone4:Dense", "exaone-moe:MoE", "granite:Dense", "granite:MoE", "granitemoe:Dense", "granitemoe:MoE",
        "granitehybrid:Dense", "granite_swa:Dense", "bailingmoe:MoE", "bailingmoe2:MoE", "bailingmoe3:MoE", "dots1:MoE",
        "dots3note:MoE", "arcee:Dense", "afmoe:MoE", "laguna:MoE", "ernie4_5:MoE", "ernie4_5-moe:MoE",
        "hunyuan-moe:MoE", "hunyuan-dense:Dense", "hunyuan_vl:Dense", "hy_v3:MoE", "hy_v4:MoE", "smollm3:Dense",
        "gpt-oss:MoE", "lfm2:Dense", "lfm2moe:MoE", "lfm3:Dense", "dream:Dense", "smallthinker:MoE",
        "llada:Dense", "llada-moe:MoE", "seed_oss:Dense", "grovemoe:MoE", "apertus:Dense", "minimax-m2:MoE",
        "cogvlm:Dense", "rnd1:MoE", "pangu-embedded:Dense", "mistral3:Dense", "mistral3:MoE", "mistral4:MoE",
        "mistral-large4:MoE", "paddleocr:MoE", "mimo2:MoE", "step35:MoE", "spark2_5:Dense", "maincoder:Dense",
        "maion-coder:MoE", "kimi-linear:MoE", "kimi-k3:MoE", "kimi-k31:MoE", "glm5-next:MoE", "talkie:Dense",
        "mellum:MoE", "minimax-m3:MoE", "nanbeige:Dense", "qwen3tts:Dense", "pockettts:Dense", "minimax-01:MoE",
        "hrm_text:Dense", "k2-horizon:Dense", "k2-horizon:MoE", "beam:MoE", "kolibri1:MoE", "limite:Dense",
        "ricursive:Dense", "qwen4exp:MoE_idx64_64", "qwen4exp:MoE_idx4_128",
    };
    std::set<std::string> discovered_target_keys;

    size_t n_cols = 0;
    size_t n_assertions = 0;
    size_t n_unexpected_fails = 0;
    size_t n_known_abort = 0;
    size_t n_na_cols = 0;
    size_t n_cell_pass = 0;
    size_t n_cell_fail_exp = 0;
    size_t n_cell_fail_unexp = 0;
    size_t n_cell_na = 0;
    size_t n_cell_nc = 0;
    std::array<size_t, NUM_INVS> inv_pass = {};
    std::array<size_t, NUM_INVS> inv_fail = {};
    std::array<size_t, NUM_INVS> inv_na   = {};
    std::array<size_t, NUM_INVS> inv_nc   = {};
    std::array<size_t, NUM_INVS> inv_abt  = {};
    std::map<std::string, size_t> comp_counts;

    for (const auto & tgt : targets) {
        const char * aname = llama_arch_name(tgt.arch);
        discovered_target_keys.insert(std::string(aname) + ":" + tgt.label);
        if (verbosity >= LOG_LEVEL_INFO) {
            LOG("TARGET_KEY: \"%s:%s\"\n", aname, tgt.label.c_str());
        }
        for (bool is_turbo : {false, true}) {
            n_cols++;
            const char * kv_lbl = is_turbo ? "TURBO4" : "F16";

            // Execute every column under fork (never skip KNOWN-ABORTs — skipping hides stacked asserts).
            if (const auto * kg = find_gap(aname, tgt.label, kv_lbl, "KNOWN-ABORT")) {
                LOG("KNOWN-ABORT [%s (%s) x %s] executing under fork to surface death site (%s)\n",
                        aname, tgt.label.c_str(), kv_lbl, kg->reason.c_str());
            }

            const child_audit_packet pkt = run_single_child(tgt, is_turbo, cpu_dev, seed, stdev);
            if (pkt.rc == 3) {
                n_assertions++;
                if (const auto * eg = find_gap(aname, tgt.label, kv_lbl, "CHILD_SIGNAL")) {
                    matched_gaps.insert(eg->arch + ":" + eg->label + ":" + eg->kv);
                    // Mark signal-terminated column's active failure on FA_KV_Type / column signal & remaining NA
                    n_cell_fail_exp++;
                    inv_fail[1]++;
                    for (size_t i = 0; i < NUM_INVS; ++i) {
                        if (i != 1) { n_cell_na++; inv_na[i]++; }
                    }
                    LOG("EXPECTED-FAIL [%s (%s) x %s] CHILD_SIGNAL (%s): %s (%s)\n",
                            aname, tgt.label.c_str(), kv_lbl, eg->severity.c_str(), pkt.ctx_err, eg->reason.c_str());
                } else {
                    n_unexpected_fails++;
                    n_cell_fail_unexp++;
                    inv_fail[9]++;
                    for (size_t i = 0; i + 1 < NUM_INVS; ++i) {
                        n_cell_na++;
                        inv_na[i]++;
                    }
                    LOG("UNEXPECTED-SIGNAL-FAIL [%s (%s) x %s]: %s\n",
                            aname, tgt.label.c_str(), kv_lbl, pkt.ctx_err);
                }
                continue;
            }
            if (pkt.rc == 1) {
                n_assertions++;
                if (is_turbo && (tgt.arch == LLM_ARCH_GROK || tgt.arch == LLM_ARCH_T5 || tgt.arch == LLM_ARCH_T5ENCODER || tgt.arch == LLM_ARCH_DEEPSEEK41)) {
                    n_na_cols++;
                    n_cell_na += NUM_INVS;
                    for (size_t i = 0; i < NUM_INVS; ++i) inv_na[i]++;
                } else {
                    n_unexpected_fails++;
                    n_cell_fail_unexp += NUM_INVS;
                    for (size_t i = 0; i < NUM_INVS; ++i) inv_fail[i]++;
                    LOG("UNEXPECTED-NO-CTX [%s (%s) x %s]: %s\n", aname, tgt.label.c_str(), kv_lbl, pkt.ctx_err);
                }
                continue;
            }
            if (pkt.rc == 2) {
                n_assertions++;
                n_unexpected_fails++;
                n_cell_fail_unexp += NUM_INVS;
                for (size_t i = 0; i < NUM_INVS; ++i) inv_fail[i]++;
                LOG("UNEXPECTED-PROC-FAIL [%s (%s) x %s]: %s\n", aname, tgt.label.c_str(), kv_lbl, pkt.ctx_err);
                continue;
            }

            if (pkt.comp_family[0] != '\0') {
                comp_counts[pkt.comp_family]++;
            }

            size_t col_active = 0;
            for (size_t inv = 0; inv < NUM_INVS; ++inv) {
                const auto st = static_cast<cell_status>(pkt.status[inv]);
                n_assertions++;
                if (st == cell_status::PASS) {
                    n_cell_pass++;
                    inv_pass[inv]++;
                    col_active++;
                } else if (st == cell_status::NA) {
                    n_cell_na++;
                    inv_na[inv]++;
                } else if (st == cell_status::NC) {
                    n_cell_nc++;
                    inv_nc[inv]++;
                    col_active++;
                } else if (st == cell_status::FAIL) {
                    col_active++;
                    if (const auto * eg = find_gap(aname, tgt.label, kv_lbl, INV_NAMES[inv])) {
                        matched_gaps.insert(eg->arch + ":" + eg->label + ":" + eg->kv);
                        n_cell_fail_exp++;
                        inv_fail[inv]++;
                        LOG("EXPECTED-FAIL [%s (%s) x %s] %s (%s): %s\n",
                                aname, tgt.label.c_str(), kv_lbl, INV_NAMES[inv], eg->severity.c_str(), pkt.detail[inv]);
                    } else {
                        n_unexpected_fails++;
                        n_cell_fail_unexp++;
                        inv_fail[inv]++;
                        LOG("UNEXPECTED-INV-FAIL [%s (%s) x %s] %s: %s\n",
                                aname, tgt.label.c_str(), kv_lbl, INV_NAMES[inv], pkt.detail[inv]);
                    }
                }
            }
            if (col_active == 0) {
                n_unexpected_fails++;
                LOG("COVERAGE-FAIL [%s (%s) x %s]: zero active invariants checked\n",
                        aname, tgt.label.c_str(), kv_lbl);
            }
            if (verbosity >= LOG_LEVEL_INFO) {
                auto st_ch = [](uint8_t s) -> char {
                    switch (static_cast<cell_status>(s)) {
                        case cell_status::PASS: return 'P';
                        case cell_status::FAIL: return 'F';
                        case cell_status::NA:   return '.';
                        case cell_status::NC:   return '?';
                        default:                return 'A';
                    }
                };
                LOG("COL [%s:%s x %s] %c%c%c%c%c%c%c%c%c%c comp=%s\n",
                        aname, tgt.label.c_str(), kv_lbl,
                        st_ch(pkt.status[0]), st_ch(pkt.status[1]), st_ch(pkt.status[2]), st_ch(pkt.status[3]),
                        st_ch(pkt.status[4]), st_ch(pkt.status[5]), st_ch(pkt.status[6]), st_ch(pkt.status[7]),
                        st_ch(pkt.status[8]), st_ch(pkt.status[9]),
                        pkt.comp_family[0] ? pkt.comp_family : "-");
            }
        }
    }

    if (arch_filter.empty()) {
        n_assertions++;
        if (discovered_target_keys != known_target_keys) {
            n_unexpected_fails++;
            LOG("SURFACE-LOCK-FAIL: discovered=%zu vs known=%zu target configs (new arch/config requires invariant audit)\n",
                    discovered_target_keys.size(), known_target_keys.size());
        }
        n_assertions++;
        if (matched_gaps.size() != expected_gaps.size()) {
            n_unexpected_fails++;
            LOG("GAP-DRIFT: matched %zu of %zu expected gaps\n", matched_gaps.size(), expected_gaps.size());
        }
        n_assertions++;
        if (comp_counts.size() != 8) {
            n_unexpected_fails++;
            LOG("COMP-COVERAGE-FAIL: observed %zu composite families, expected 8\n", comp_counts.size());
        }
    }

    LOG("Graph Invariants Matrix: %zu invariants x %zu (arch/config, KV) cols = %zu cells (targets=%zu, unsupported_cols=%zu)\n",
            NUM_INVS, n_cols, NUM_INVS * n_cols, targets.size(), n_na_cols);
    LOG("Cell Totals: PASS=%zu, FAIL(expected)=%zu, FAIL(unexpected)=%zu, KNOWN-ABORT=%zu, NOT-APPLICABLE=%zu, NOT-CHECKABLE=%zu, assertions=%zu\n",
            n_cell_pass, n_cell_fail_exp, n_cell_fail_unexp, n_known_abort, n_cell_na, n_cell_nc, n_assertions);
    for (size_t i = 0; i < NUM_INVS; ++i) {
        LOG("  %-14s: PASS=%3zu  FAIL=%zu  ABORT=%zu  NC=%3zu  NA=%3zu\n",
                INV_NAMES[i], inv_pass[i], inv_fail[i], inv_abt[i], inv_nc[i], inv_na[i]);
    }
    std::string comp_summary;
    for (const auto & kv : comp_counts) {
        if (!comp_summary.empty()) comp_summary += ", ";
        comp_summary += kv.first + "=" + std::to_string(kv.second);
    }
    LOG("Composite Families (%zu/8 cols): %s\n", comp_counts.size(), comp_summary.c_str());

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_unexpected_fails == 0 ? 0 : 1;
}

namespace template_surface_audit {

static const char * TMPL_INV_NAMES[] = {
    "SysUser",
    "UserOnly",
    "MultiTurn",
    "ContinueFinal",
    "BosEosDelim",
    "Tools",
    "GenPrompt",
    "BalancedNoEmpty",
    "VocabSpecial",
    "TokenType",
    "HfOracle",
};
static constexpr size_t NUM_TMPL_INVS = sizeof(TMPL_INV_NAMES) / sizeof(TMPL_INV_NAMES[0]);

enum class ts_status : uint8_t {
    PASS = 0,
    FAIL = 1,
    NA   = 2,
    NC   = 3,
};

struct tmpl_row {
    std::string layer; // "L1-builtin" or "L2-jinja"
    std::string name;
    ts_status   st[NUM_TMPL_INVS];
    std::string msg[NUM_TMPL_INVS];
};

static size_t count_substr(const std::string & s, const std::string & needle) {
    size_t cnt = 0;
    size_t pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        cnt++;
        pos += needle.size();
    }
    return cnt;
}

static bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::string read_file_str(const std::filesystem::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("cannot open " + p.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static bool check_balanced_delims(const std::string & s, bool add_gen, const std::string & name, std::string & err) {
    if (s.empty()) {
        err = "empty rendered output";
        return false;
    }
    // Check paired structural delimiters (skip known asymmetric BOS usage like smolvlm <|im_start|>)
    struct delim_pair { const char * open; const char * close; };
    const delim_pair pairs[] = {
        { "<|im_start|>",       "<|im_end|>" },
        { "[INST]",             "[/INST]" },
        { "<<SYS>>",            "<</SYS>>" },
        { "[SYSTEM_PROMPT]",    "[/SYSTEM_PROMPT]" },
        { "<start_of_turn>",    "<end_of_turn>" },
        { "<role>",             "</role>" },
        { "<|start_header_id|>", "<|end_header_id|>" },
        { "<|role_start|>",     "<|role_end|>" },
        { "<|header_start|>",   "<|header_end|>" },
    };
    for (const auto & p : pairs) {
        if (name == "smolvlm" && strcmp(p.open, "<|im_start|>") == 0) {
            continue;
        }
        const size_t no = count_substr(s, p.open);
        const size_t nc = count_substr(s, p.close);
        if (no == 0 && nc == 0) {
            continue;
        }
        // Some families (Kimi-K2: <|im_system|>/<|im_user|>/<|im_assistant|>...<|im_end|>;
        // Bailing2/Ling-3.0: <role>...</role>...<|role_end|>) reuse <|im_end|> or <|role_end|>
        // as an unpaired turn terminator without <|im_start|> or <|role_start|>.
        if (no == 0 && (strcmp(p.open, "<|im_start|>") == 0 || strcmp(p.open, "<|role_start|>") == 0)) {
            continue;
        }
        // header_start/end & start/end_header_id close the role header itself, so always balanced
        const bool always_balanced =
            strcmp(p.open, "<|start_header_id|>") == 0 ||
            strcmp(p.open, "<|role_start|>") == 0 ||
            strcmp(p.open, "<|header_start|>") == 0 ||
            strcmp(p.open, "<<SYS>>") == 0 ||
            strcmp(p.open, "[SYSTEM_PROMPT]") == 0 ||
            strcmp(p.open, "<role>") == 0;
        if (always_balanced) {
            if (no != nc) {
                err = std::string("unbalanced ") + p.open + "(" + std::to_string(no) + ") vs " + p.close + "(" + std::to_string(nc) + ")";
                return false;
            }
        } else {
            if (nc > no || no > nc + (add_gen ? 1 : 0)) {
                err = std::string("unbalanced ") + p.open + "(" + std::to_string(no) + ") vs " + p.close + "(" + std::to_string(nc) + ")";
                return false;
            }
        }
    }
    const char * dup_tokens[] = {
        "<|im_end|><|im_end|>",
        "[INST][INST]",
        "</s></s>",
        "<|eot_id|><|eot_id|>",
        "<end_of_turn><end_of_turn>",
    };
    for (const char * dt : dup_tokens) {
        if (s.find(dt) != std::string::npos) {
            err = std::string("duplicated delimiter: ") + dt;
            return false;
        }
    }
    return true;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

static bool has_closing_tail(const std::string & s) {
    // trim trailing whitespace/newlines
    size_t e = s.size();
    while (e > 0 && isspace(static_cast<unsigned char>(s[e - 1]))) {
        e--;
    }
    const std::string t = s.substr(0, e);
    // Megrez uses "<|role_start|>assistant<|role_end|>" as its assistant header opener (turn closer is "<|turn_end|>").
    if (ends_with(t, "<|role_start|>assistant<|role_end|>")) {
        return false;
    }
    const char * closers[] = {
        "</s>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|role_end|>", "<|return|>",
        "<|endoftext|>", "<|EOT|>", "<|END_OF_TURN_TOKEN|>", "[|endofturn|]", "<|end_of_text|>",
        "<|turn_end|>", "<|eot|>", "<end_of_utterance>", "<|endofresponse|>", "<|eos|>", "<seed:eos>",
        "<|separator|>", "[unused10]",
    };
    for (const char * c : closers) {
        if (ends_with(t, c)) {
            return true;
        }
    }
    return false;
}

static std::string l1_render(llm_chat_template tmpl, const std::vector<llama_chat_message> & msgs, bool add_ass, int32_t & out_rc) {
    std::vector<const llama_chat_message *> ptrs;
    ptrs.reserve(msgs.size());
    for (const auto & m : msgs) {
        ptrs.push_back(&m);
    }
    std::string dst;
    out_rc = llm_chat_apply_template(tmpl, ptrs, dst, add_ass);
    return dst;
}

static bool l1_has_delims(const std::string & out, const std::vector<llama_chat_message> & msgs) {
    size_t content_len = 0;
    for (const auto & m : msgs) {
        content_len += strlen(m.content);
    }
    return out.size() > content_len;
}

struct pretype_enum_info {
    std::string name;
    int         val = -1;
    bool        in_str_map = false;
    bool        in_switch  = false;
    std::vector<std::string> mapped_strings;
};

static std::vector<pretype_enum_info> audit_pre_types(const std::filesystem::path & src_dir) {
    const std::string vh = read_file_str(src_dir / "llama-vocab.h");
    const std::string vc = read_file_str(src_dir / "llama-vocab.cpp");

    std::vector<std::string> vc_lines;
    {
        std::istringstream iss(vc);
        std::string line;
        while (std::getline(iss, line)) {
            vc_lines.push_back(line);
        }
    }

    // Parse enum llama_vocab_pre_type
    std::vector<pretype_enum_info> infos;
    const size_t e_start = vh.find("enum llama_vocab_pre_type");
    const size_t e_brace = (e_start == std::string::npos) ? std::string::npos : vh.find('{', e_start);
    const size_t e_end   = (e_brace == std::string::npos) ? std::string::npos : vh.find("};", e_brace);
    if (e_brace != std::string::npos && e_end != std::string::npos) {
        const std::string body = vh.substr(e_brace + 1, e_end - e_brace - 1);
        std::regex re_enum(R"((LLAMA_VOCAB_PRE_TYPE_\w+)\s*=\s*(\d+))");
        auto it = std::sregex_iterator(body.begin(), body.end(), re_enum);
        auto end = std::sregex_iterator();
        for (; it != end; ++it) {
            pretype_enum_info info;
            info.name = (*it)[1].str();
            info.val  = std::stoi((*it)[2].str());
            infos.push_back(std::move(info));
        }
    }

    // Locate switch (vocab.get_pre_type())
    size_t sw_lo = 0, sw_hi = vc_lines.size();
    for (size_t i = 0; i < vc_lines.size(); ++i) {
        if (vc_lines[i].find("switch (vocab.get_pre_type())") != std::string::npos) {
            sw_lo = i;
        } else if (sw_lo > 0 && vc_lines[i].find("std::vector<std::string> regex_exprs;") != std::string::npos) {
            sw_hi = i;
            break;
        }
    }
    std::set<std::string> sw_cases;
    std::regex re_case(R"(case\s+(LLAMA_VOCAB_PRE_TYPE_\w+)\s*:)");
    for (size_t i = sw_lo; i < sw_hi; ++i) {
        auto it = std::sregex_iterator(vc_lines[i].begin(), vc_lines[i].end(), re_case);
        for (; it != std::sregex_iterator(); ++it) {
            sw_cases.insert((*it)[1].str());
        }
    }

    // Locate tokenizer_pre string map
    size_t sm_lo = 0, sm_hi = vc_lines.size();
    for (size_t i = 0; i < vc_lines.size(); ++i) {
        if (vc_lines[i].find("if (tokenizer_pre.empty())") != std::string::npos) {
            sm_lo = i;
        } else if (sm_lo > 0 && vc_lines[i].find("unknown pre-tokenizer type:") != std::string::npos) {
            sm_hi = i;
            break;
        }
    }
    std::map<std::string, std::vector<std::string>> sm_map;
    std::vector<std::string> cur_strs;
    std::regex re_str(R"(tokenizer_pre\s*==\s*\"([^\"]+)\")");
    std::regex re_assign(R"(pre_type\s*=\s*(LLAMA_VOCAB_PRE_TYPE_\w+)\s*;)");
    for (size_t i = sm_lo; i < sm_hi; ++i) {
        if (vc_lines[i].find("tokenizer_pre.empty()") != std::string::npos) {
            cur_strs.push_back("(empty)");
        }
        auto sit = std::sregex_iterator(vc_lines[i].begin(), vc_lines[i].end(), re_str);
        for (; sit != std::sregex_iterator(); ++sit) {
            cur_strs.push_back((*sit)[1].str());
        }
        std::smatch am;
        if (std::regex_search(vc_lines[i], am, re_assign)) {
            auto & vec = sm_map[am[1].str()];
            vec.insert(vec.end(), cur_strs.begin(), cur_strs.end());
            cur_strs.clear();
        }
    }

    for (auto & info : infos) {
        info.in_switch = sw_cases.count(info.name) > 0;
        auto it = sm_map.find(info.name);
        if (it != sm_map.end()) {
            info.in_str_map = true;
            info.mapped_strings = it->second;
        }
    }
    return infos;
}

static void audit_l1_enum_sync(
        const std::filesystem::path & src_dir,
        std::vector<std::string> & enum_names,
        std::map<std::string, std::string> & map_entries) {
    const std::string ch = read_file_str(src_dir / "llama-chat.h");
    const std::string cc = read_file_str(src_dir / "llama-chat.cpp");

    const size_t e_start = ch.find("enum llm_chat_template");
    const size_t e_end   = (e_start == std::string::npos) ? std::string::npos : ch.find("};", e_start);
    if (e_start != std::string::npos && e_end != std::string::npos) {
        const std::string body = ch.substr(e_start, e_end - e_start);
        std::regex re(R"((LLM_CHAT_TEMPLATE_\w+)\s*,)");
        for (auto it = std::sregex_iterator(body.begin(), body.end(), re); it != std::sregex_iterator(); ++it) {
            const std::string n = (*it)[1].str();
            if (n != "LLM_CHAT_TEMPLATE_UNKNOWN") {
                enum_names.push_back(n);
            }
        }
    }

    const size_t m_start = cc.find("LLM_CHAT_TEMPLATES = {");
    const size_t m_end   = (m_start == std::string::npos) ? std::string::npos : cc.find("};", m_start);
    if (m_start != std::string::npos && m_end != std::string::npos) {
        const std::string body = cc.substr(m_start, m_end - m_start);
        std::regex re(R"(\{\s*\"([^\"]+)\"\s*,\s*(LLM_CHAT_TEMPLATE_\w+)\s*\})");
        for (auto it = std::sregex_iterator(body.begin(), body.end(), re); it != std::sregex_iterator(); ++it) {
            map_entries[(*it)[2].str()] = (*it)[1].str();
        }
    }
}

static bool template_references_caller_token(const std::string & src, const char * tok_var) {
    // Skip templates that hardcode a non-empty literal override like:
    //   {%- set bos_token = '<seed:bos>' -%}
    const std::regex re_override(std::string(R"(set\s+)") + tok_var + R"(\s*=\s*['"][^'"]+['"])");
    if (std::regex_search(src, re_override)) {
        return false;
    }
    // Check lines excluding pure default-initialization boilerplate like:
    //   {%- set eos_token = eos_token or '' -%}
    const std::regex re_default(std::string(R"(set\s+)") + tok_var + R"(\s*=\s*)" + tok_var + R"(\s+or\s+['"]['"])");
    const std::regex re_use(std::string(R"(\b)") + tok_var + R"(\b)");
    std::istringstream iss(src);
    std::string line;
    while (std::getline(iss, line)) {
        if (std::regex_search(line, re_default)) {
            continue;
        }
        if (std::regex_search(line, re_use)) {
            return true;
        }
    }
    return false;
}

static bool l1_tmpl_has_tool_branch(const std::string & name) {
    return name == "exaone4" || name == "exaone-moe" || name == "granite" ||
           name == "granite-4.0" || name == "granite-4.1" || name == "kimi-k2" ||
           name == "pangu-embedded";
}

} // namespace template_surface_audit

static int test_template_surface(const std::string & /*arch_filter*/, const int verbosity) {
#ifndef LLAMA_TEST_SRC_DIR
    (void) verbosity;
    LOG_ERR("%s: LLAMA_TEST_SRC_DIR not defined\n", __func__);
    return 1;
#else
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;
        int verbosity;
        user_data_t(int v) : verbosity(v) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * u = static_cast<const user_data_t *>(user_data);
        if (common_log_get_verbosity(level) <= u->verbosity) {
            u->log_old.callback(level, text, u->log_old.user_data);
        }
    }, &ud);

    const int old_log_thold = common_log_get_verbosity_thold();
    common_log_set_verbosity_thold(verbosity);
    struct log_thold_guard {
        int old_thold;
        ~log_thold_guard() { common_log_set_verbosity_thold(old_thold); }
    } _thold_guard{old_log_thold};

    using namespace template_surface_audit;
    const std::filesystem::path src_dir(LLAMA_TEST_SRC_DIR);
    const std::filesystem::path tmpl_dir = src_dir / "../models/templates";

    std::vector<tmpl_row> rows;

    // ------------------------------------------------------------------
    // Layer 1: src/llama-chat.{h,cpp} built-in named templates
    // ------------------------------------------------------------------
    std::vector<std::string> l1_enum_names;
    std::map<std::string, std::string> l1_enum_to_str;
    audit_l1_enum_sync(src_dir, l1_enum_names, l1_enum_to_str);

    const int32_t n_builtin = llama_chat_builtin_templates(nullptr, 0);
    std::vector<const char *> builtin_names((size_t) std::max(0, n_builtin), nullptr);
    llama_chat_builtin_templates(builtin_names.data(), builtin_names.size());

    auto eval_l1 = [&](const std::string & name, llm_chat_template tid) {
        tmpl_row row;
        row.layer = "L1-builtin";
        row.name  = name;
        for (size_t i = 0; i < NUM_TMPL_INVS; ++i) row.st[i] = ts_status::PASS;
        row.st[8]  = ts_status::NC; row.msg[8]  = "requires GGUF tokenizer.ggml.tokens";
        row.st[9]  = ts_status::NC; row.msg[9]  = "requires GGUF tokenizer.ggml.token_type";
        row.st[10] = ts_status::NC; row.msg[10] = "no HF reference oracle installed";
        row.st[3]  = ts_status::NA; row.msg[3]  = "L1 API lacks continue_final_message";

        int32_t rc = -1;
        // 0: SysUser
        const std::vector<llama_chat_message> m_su = {
            { "system", "PROBE_SYS" },
            { "user",   "PROBE_USR" },
        };
        const std::string out_su = l1_render(tid, m_su, true, rc);
        if (rc < 0 || out_su.empty()) {
            row.st[0] = ts_status::FAIL; row.msg[0] = "render failed or empty";
        } else if (out_su.find("PROBE_USR") == std::string::npos) {
            row.st[0] = ts_status::FAIL; row.msg[0] = "dropped user content";
        } else if (out_su.find("PROBE_SYS") == std::string::npos) {
            row.st[0] = ts_status::FAIL; row.msg[0] = "silently dropped system message";
        }

        // 1: UserOnly
        const std::vector<llama_chat_message> m_u = { { "user", "PROBE_USR" } };
        const std::string out_u_gen   = l1_render(tid, m_u, true,  rc);
        const std::string out_u_nogen = l1_render(tid, m_u, false, rc);
        if (rc < 0 || out_u_gen.empty() || out_u_gen.find("PROBE_USR") == std::string::npos) {
            row.st[1] = ts_status::FAIL; row.msg[1] = "render failed, empty, or dropped user";
        }

        // 2: MultiTurn
        const std::vector<llama_chat_message> m_mt = {
            { "system",    "PROBE_SYS" },
            { "user",      "PROBE_U1" },
            { "assistant", "PROBE_A1" },
            { "user",      "PROBE_U2" },
        };
        const std::string out_mt = l1_render(tid, m_mt, true, rc);
        const std::string out_mt_closed = l1_render(tid, {
            { "system", "PROBE_SYS" }, { "user", "PROBE_U1" }, { "assistant", "PROBE_A1" }
        }, false, rc);
        const size_t p1 = out_mt.find("PROBE_U1");
        const size_t p2 = out_mt.find("PROBE_A1");
        const size_t p3 = out_mt.find("PROBE_U2");
        if (rc < 0 || p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos || !(p1 < p2 && p2 < p3)) {
            row.st[2] = ts_status::FAIL; row.msg[2] = "missing or out-of-order turn content";
        }

        // 4: BosEosDelim (L1 uses hardcoded delimiters, no bos/eos params)
        if (!l1_has_delims(out_u_gen, m_u)) {
            row.st[4] = ts_status::FAIL; row.msg[4] = "no role/turn delimiters emitted (raw pass-through)";
        }

        // 5: Tools
        if (l1_tmpl_has_tool_branch(name)) {
            const std::vector<llama_chat_message> m_tl = {
                { "user", "PROBE_USR" },
                { "assistant_tool_call", "PROBE_TC" },
                { "tool", "PROBE_TOOL_RES" },
            };
            const std::string out_tl = l1_render(tid, m_tl, true, rc);
            if (rc < 0 || out_tl.find("PROBE_TOOL_RES") == std::string::npos) {
                row.st[5] = ts_status::FAIL; row.msg[5] = "declared tool branch dropped tool content";
            }
        } else {
            row.st[5] = ts_status::NA;
        }

        // 6: GenPrompt
        if (out_u_gen == out_u_nogen || out_u_gen.size() <= out_u_nogen.size()) {
            row.st[6] = ts_status::FAIL; row.msg[6] = "add_ass=true identical to add_ass=false (no assistant opener)";
        } else if (has_closing_tail(out_u_gen)) {
            row.st[6] = ts_status::FAIL; row.msg[6] = "generation prompt ends in closing/EOS token";
        }

        // 7: BalancedNoEmpty
        std::string berr;
        if (!check_balanced_delims(out_mt_closed, false, name, berr)) {
            row.st[7] = ts_status::FAIL; row.msg[7] = "closed: " + berr;
        } else if (!check_balanced_delims(out_mt, true, name, berr)) {
            row.st[7] = ts_status::FAIL; row.msg[7] = "open: " + berr;
        }

        rows.push_back(std::move(row));
    };

    for (const char * nm : builtin_names) {
        if (!nm) continue;
        eval_l1(nm, llm_chat_template_from_str(nm));
    }
    // Check for enum entries missing from LLM_CHAT_TEMPLATES map (e.g. DOTS1)
    size_t l1_missing_from_map = 0;
    for (const auto & en : l1_enum_names) {
        if (!l1_enum_to_str.count(en)) {
            l1_missing_from_map++;
            LOG("L1-MAP-GAP: %s exists in src/llama-chat.h enum but is MISSING from LLM_CHAT_TEMPLATES map (src/llama-chat.cpp:28-83)\n", en.c_str());
        }
    }
    // Also exercise DOTS1 directly via enum only if missing from LLM_CHAT_TEMPLATES map
    if (!l1_enum_to_str.count("LLM_CHAT_TEMPLATE_DOTS1")) {
        eval_l1("dots1(enum-only)", LLM_CHAT_TEMPLATE_DOTS1);
    }

    // ------------------------------------------------------------------
    // Layer 2: common/chat.cpp Jinja fallback + bundled models/templates/*.jinja
    // ------------------------------------------------------------------
    auto eval_l2 = [&](const std::string & name, const std::string & tmpl_src) {
        tmpl_row row;
        row.layer = "L2-jinja";
        row.name  = name;
        for (size_t i = 0; i < NUM_TMPL_INVS; ++i) row.st[i] = ts_status::PASS;
        row.st[8]  = ts_status::NC; row.msg[8]  = "requires GGUF tokenizer.ggml.tokens";
        row.st[9]  = ts_status::NC; row.msg[9]  = "requires GGUF tokenizer.ggml.token_type";
        row.st[10] = ts_status::NC; row.msg[10] = "no HF reference oracle installed";

        common_chat_templates_ptr tmpls;
        try {
            tmpls = common_chat_templates_init(nullptr, tmpl_src, "<BOS_SENTINEL>", "<EOS_SENTINEL>");
        } catch (const std::exception & e) {
            for (size_t i = 0; i < 8; ++i) {
                row.st[i] = ts_status::FAIL;
                row.msg[i] = std::string("init error: ") + e.what();
            }
            rows.push_back(std::move(row));
            return;
        }

        const auto caps = common_chat_templates_get_caps(tmpls.get());
        const bool sup_tools      = caps.value("supports_tools", false);
        const bool sup_tool_calls = caps.value("supports_tool_calls", false);
        const bool sup_sys        = caps.value("supports_system_role", true);
        const bool uses_bos       = template_references_caller_token(tmpl_src, "bos_token");
        const bool uses_eos       = template_references_caller_token(tmpl_src, "eos_token");

        auto mk_msg = [](const char * role, const char * content) {
            common_chat_msg m;
            m.role = role;
            m.content = content;
            return m;
        };

        auto apply_try = [&](const common_chat_templates_inputs & inp, std::string & out, std::string & err) -> bool {
            try {
                out = common_chat_templates_apply(tmpls.get(), inp).prompt.str();
                return true;
            } catch (const std::exception & e) {
                err = e.what();
                return false;
            }
        };

        std::string out, out2, err;
        // 0: SysUser
        {
            common_chat_templates_inputs inp;
            inp.use_jinja = true;
            inp.add_generation_prompt = true;
            inp.messages = { mk_msg("system", "PROBE_SYS"), mk_msg("user", "PROBE_USR") };
            if (!apply_try(inp, out, err) || out.empty()) {
                row.st[0] = ts_status::FAIL; row.msg[0] = err.empty() ? "empty" : err;
            } else if (out.find("PROBE_USR") == std::string::npos) {
                row.st[0] = ts_status::FAIL; row.msg[0] = "dropped user";
            } else if (sup_sys && out.find("PROBE_SYS") == std::string::npos) {
                row.st[0] = ts_status::FAIL; row.msg[0] = "declared system support but dropped system content";
            }
        }
        // 1: UserOnly (gen vs no_gen)
        {
            common_chat_templates_inputs inp;
            inp.use_jinja = true;
            inp.add_generation_prompt = true;
            inp.messages = { mk_msg("user", "PROBE_USR") };
            const bool ok1 = apply_try(inp, out, err);
            std::string err2;
            inp.add_generation_prompt = false;
            const bool ok2 = apply_try(inp, out2, err2);
            if (!ok1 || out.empty() || out.find("PROBE_USR") == std::string::npos) {
                row.st[1] = ts_status::FAIL; row.msg[1] = err.empty() ? "empty/dropped user" : err;
            }
            const bool gen_same = !ok1 || !ok2 || out == out2;
            const bool gen_ends_eos = ok2 && ends_with(out2, "<EOS_SENTINEL>");
            const bool gen_bad_len = !gen_ends_eos && out.size() <= out2.size();
            if (gen_same || gen_bad_len || ends_with(out, "<EOS_SENTINEL>")) {
                row.st[6] = ts_status::FAIL; row.msg[6] = "add_generation_prompt did not extend output";
            } else if (has_closing_tail(out)) {
                row.st[6] = ts_status::FAIL; row.msg[6] = "generation prompt ends in closing/EOS token";
            }
        }
        // 2: MultiTurn (open + closed)
        std::string mt_open, mt_closed;
        {
            common_chat_templates_inputs inp;
            inp.use_jinja = true;
            inp.add_generation_prompt = true;
            inp.messages = { mk_msg("system", "PROBE_SYS"), mk_msg("user", "PROBE_U1"), mk_msg("assistant", "PROBE_A1"), mk_msg("user", "PROBE_U2") };
            const bool ok1 = apply_try(inp, mt_open, err);
            inp.add_generation_prompt = false;
            inp.messages = { mk_msg("system", "PROBE_SYS"), mk_msg("user", "PROBE_U1"), mk_msg("assistant", "PROBE_A1") };
            std::string err2;
            const bool ok2 = apply_try(inp, mt_closed, err2);
            if (!ok1 || mt_open.empty()) {
                row.st[2] = ts_status::FAIL; row.msg[2] = err.empty() ? "empty" : err;
            } else {
                const size_t p1 = mt_open.find("PROBE_U1");
                const size_t p2 = mt_open.find("PROBE_A1");
                const size_t p3 = mt_open.find("PROBE_U2");
                if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos || !(p1 < p2 && p2 < p3)) {
                    row.st[2] = ts_status::FAIL; row.msg[2] = "missing/out-of-order turn content";
                }
            }
            // 4: BosEosDelim
            if (ok2) {
                if (uses_bos && mt_closed.find("<BOS_SENTINEL>") == std::string::npos && mt_open.find("<BOS_SENTINEL>") == std::string::npos) {
                    row.st[4] = ts_status::FAIL; row.msg[4] = "references bos_token but omitted BOS sentinel";
                } else if (uses_eos && mt_closed.find("<EOS_SENTINEL>") == std::string::npos) {
                    row.st[4] = ts_status::FAIL; row.msg[4] = "references eos_token but omitted EOS sentinel on closed turn";
                }
            }
            // 7: BalancedNoEmpty
            std::string berr;
            if (!ok2 || !check_balanced_delims(mt_closed, false, name, berr)) {
                row.st[7] = ts_status::FAIL; row.msg[7] = ok2 ? ("closed: " + berr) : err2;
            } else if (!ok1 || !check_balanced_delims(mt_open, true, name, berr)) {
                row.st[7] = ts_status::FAIL; row.msg[7] = ok1 ? ("open: " + berr) : err;
            }
        }
        // 3: ContinueFinal
        {
            common_chat_templates_inputs inp;
            inp.use_jinja = true;
            inp.add_generation_prompt = false;
            inp.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
            inp.messages = { mk_msg("user", "PROBE_USR"), mk_msg("assistant", "PROBE_PREFILL") };
            if (!apply_try(inp, out, err) || out.empty()) {
                row.st[3] = ts_status::FAIL; row.msg[3] = err.empty() ? "empty" : err;
            } else {
                const size_t pf = out.find("PROBE_PREFILL");
                if (pf == std::string::npos) {
                    row.st[3] = ts_status::FAIL; row.msg[3] = "prefill marker dropped";
                } else if (has_closing_tail(out.substr(pf))) {
                    row.st[3] = ts_status::FAIL; row.msg[3] = "appended closer after continue_final_message";
                }
            }
        }
        // 5: Tools
        if (sup_tools || sup_tool_calls) {
            common_chat_templates_inputs inp;
            inp.use_jinja = true;
            inp.add_generation_prompt = true;
            common_chat_tool tl;
            tl.name = "probe_fn";
            tl.description = "probe_desc";
            tl.parameters = R"({"type":"object","properties":{"arg":{"type":"string"}}})";
            inp.tools = { tl };
            common_chat_msg m_asst;
            m_asst.role = "assistant";
            m_asst.tool_calls.push_back({ "probe_fn", R"({"arg":"probe_arg"})", "call00001" });
            common_chat_msg m_tool;
            m_tool.role = "tool";
            m_tool.tool_name = "probe_fn";
            m_tool.tool_call_id = "call00001";
            m_tool.content = "PROBE_TOOL_RES";
            inp.messages = { mk_msg("user", "call"), m_asst, m_tool };
            if (!apply_try(inp, out, err) || out.empty()) {
                row.st[5] = ts_status::FAIL; row.msg[5] = err.empty() ? "empty" : err;
            } else if (out.find("probe_fn") == std::string::npos) {
                row.st[5] = ts_status::FAIL; row.msg[5] = "declared tools but dropped tool name";
            } else if (out.find("PROBE_TOOL_RES") == std::string::npos) {
                row.st[5] = ts_status::FAIL; row.msg[5] = "declared tools but dropped tool result";
            }
        } else {
            row.st[5] = ts_status::NA;
        }

        rows.push_back(std::move(row));
    };

    // Built-in default Layer 2 fallback ("chatml")
    eval_l2("chatml(L2-fallback)", "chatml");

    // All bundled models/templates/*.jinja (sorted)
    std::vector<std::filesystem::path> jinja_files;
    for (const auto & entry : std::filesystem::directory_iterator(tmpl_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".jinja") {
            jinja_files.push_back(entry.path());
        }
    }
    std::sort(jinja_files.begin(), jinja_files.end());
    for (const auto & p : jinja_files) {
        eval_l2(p.filename().string(), read_file_str(p));
    }

    // ------------------------------------------------------------------
    // Surface lock (fail loudly if new templates or pre-types appear without audit)
    // ------------------------------------------------------------------
    auto fnv1a_sorted = [](std::vector<std::string> items) -> uint64_t {
        std::sort(items.begin(), items.end());
        uint64_t h = 14695981039346656037ULL;
        for (const auto & s : items) {
            for (unsigned char c : s) {
                h ^= c;
                h *= 1099511628211ULL;
            }
            h ^= static_cast<unsigned char>('\n');
            h *= 1099511628211ULL;
        }
        return h;
    };

    size_t n_assertions = 0;
    size_t n_unexpected_fails = 0;
    size_t n_stale_gaps = 0;

    auto assert_cond = [&](bool ok, const std::string & msg) {
        n_assertions++;
        if (!ok) {
            n_unexpected_fails++;
            LOG_ERR("ASSERT FAIL: %s\n", msg.c_str());
        }
    };

    // 1. Lock L1 enum surface (55 enums excl. UNKNOWN)
    static constexpr size_t   EXPECTED_L1_COUNT = 55;
    static constexpr uint64_t EXPECTED_L1_FNV   = 0xaf680d8935e972ffULL;
    assert_cond(l1_enum_names.size() == EXPECTED_L1_COUNT && fnv1a_sorted(l1_enum_names) == EXPECTED_L1_FNV,
            "L1 enum surface changed (expected 55 enums, hash 0xaf680d8935e972ff); re-audit --template-surface");

    // 2. Lock L2 bundled jinja template surface (75 files)
    std::vector<std::string> l2_names;
    l2_names.reserve(jinja_files.size());
    for (const auto & p : jinja_files) {
        l2_names.push_back(p.filename().string());
    }
    static constexpr size_t   EXPECTED_L2_COUNT = 75;
    static constexpr uint64_t EXPECTED_L2_FNV   = 0x25cae3cde3396727ULL;
    assert_cond(l2_names.size() == EXPECTED_L2_COUNT && fnv1a_sorted(l2_names) == EXPECTED_L2_FNV,
            "L2 bundled template surface changed (expected 75 .jinja files, hash 0x25cae3cde3396727); re-audit --template-surface");

    // 3. Lock L1 enum->map gap set (empty after registering dots1)
    const std::set<std::string> expected_l1_map_gaps = {};
    std::set<std::string> actual_l1_map_gaps;
    for (const auto & en : l1_enum_names) {
        if (!l1_enum_to_str.count(en)) {
            actual_l1_map_gaps.insert(en);
        }
    }
    assert_cond(actual_l1_map_gaps == expected_l1_map_gaps,
            "L1 enum->LLM_CHAT_TEMPLATES gap set changed (expected {})");

    // ------------------------------------------------------------------
    // Pre-type bidirectional audit (src/llama-vocab.{h,cpp})
    // ------------------------------------------------------------------
    const auto pre_infos = audit_pre_types(src_dir);
    std::vector<std::string> pt_lock_items;
    pt_lock_items.reserve(pre_infos.size());
    size_t pre_in_map = 0, pre_in_sw = 0, pre_silent_reachable = 0;
    std::map<std::string, std::pair<bool, bool>> actual_pt_gaps;
    for (const auto & pi : pre_infos) {
        pt_lock_items.push_back(pi.name + "=" + std::to_string(pi.val));
        if (pi.in_str_map) pre_in_map++;
        if (pi.in_switch)  pre_in_sw++;
        if (!pi.in_str_map || !pi.in_switch) {
            actual_pt_gaps[pi.name] = { pi.in_str_map, pi.in_switch };
        }
        if (pi.in_str_map && !pi.in_switch && pi.name != "LLAMA_VOCAB_PRE_TYPE_DEFAULT") {
            pre_silent_reachable++;
            LOG_ERR("LIVE-BUG PRETYPE-SILENT-DEFAULT: %s=%d is mapped from GGUF string but absent from switch(pre_type)\n",
                    pi.name.c_str(), pi.val);
        }
    }
    static constexpr size_t   EXPECTED_PT_COUNT = 67;
    static constexpr uint64_t EXPECTED_PT_FNV   = 0x52402acb38c0a937ULL;
    assert_cond(pre_infos.size() == EXPECTED_PT_COUNT && fnv1a_sorted(pt_lock_items) == EXPECTED_PT_FNV,
            "Pre-type enum surface changed (expected 67 enums, hash 0x52402acb38c0a937); re-audit --template-surface");
    assert_cond(pre_silent_reachable == 0,
            "Found GGUF-reachable pre-type enum missing from switch(pre_type) (silent regex fallthrough)");

    const std::map<std::string, std::pair<bool, bool>> expected_pt_gaps = {
        { "LLAMA_VOCAB_PRE_TYPE_DEFAULT",  { true,  false } }, // intentional default fallthrough
        { "LLAMA_VOCAB_PRE_TYPE_CHATGLM3", { false, false } }, // dead enum ("chatglm-bpe" -> CHATGLM4)
        { "LLAMA_VOCAB_PRE_TYPE_LLAMA4",   { false, false } }, // dead enum ("llama4" -> GPT4O)
        { "LLAMA_VOCAB_PRE_TYPE_PIXTRAL",  { false, false } }, // dead enum ("pixtral" -> TEKKEN)
    };
    assert_cond(actual_pt_gaps == expected_pt_gaps,
            "Pre-type gap set changed (expected DEFAULT, CHATGLM3, LLAMA4, PIXTRAL)");

    // ------------------------------------------------------------------
    // Expected cell gaps (triaged Axis 6 findings; zero silent regressions)
    // ------------------------------------------------------------------
    struct gap_spec {
        const char * layer;
        const char * name;
        size_t       inv;
        const char * severity; // "DORMANT-BUG" or "BENIGN"
        const char * reason;
    };
    const gap_spec expected_gaps[] = {
        // L1 built-in gaps (18 cells)
        { "L1-builtin", "deepseek-ocr",       4, "BENIGN",      "src/llama-chat.cpp:563-567 raw pass-through (no template)" },
        { "L1-builtin", "deepseek-ocr",       6, "BENIGN",      "src/llama-chat.cpp:563-567 raw pass-through (ignores add_ass)" },
        { "L1-builtin", "hunyuan-dense",      6, "BENIGN",      "src/llama-chat.cpp:830-845 ignores add_ass (always emits assistant opener on user turn)" },
        { "L1-builtin", "llama2",             6, "BENIGN",      "src/llama-chat.cpp:300-335 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "llama2-sys",         6, "BENIGN",      "src/llama-chat.cpp:300-335 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "llama2-sys-bos",     6, "BENIGN",      "src/llama-chat.cpp:300-335 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "llama2-sys-strip",   6, "BENIGN",      "src/llama-chat.cpp:300-335 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "minicpm",            6, "BENIGN",      "src/llama-chat.cpp:521-532 ignores add_ass (always emits <AI>)" },
        { "L1-builtin", "mistral-v1",         6, "BENIGN",      "src/llama-chat.cpp:274-298 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "mistral-v3",         6, "BENIGN",      "src/llama-chat.cpp:274-298 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "mistral-v3-tekken",  6, "BENIGN",      "src/llama-chat.cpp:274-298 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "mistral-v7",         6, "BENIGN",      "src/llama-chat.cpp:258-273 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "mistral-v7-tekken",  6, "BENIGN",      "src/llama-chat.cpp:258-273 ignores add_ass (always emits [/INST])" },
        { "L1-builtin", "rwkv-world",         6, "BENIGN",      "src/llama-chat.cpp:616-630 ignores add_ass (always emits Assistant: on last user)" },
        // L2 Jinja gaps (4 BENIGN cells remaining; all DORMANT-BUG cells promoted to PASS)
        { "L2-jinja",   "Mistral-Small-3.2-24B-Instruct-2506.jinja",           6, "BENIGN",      "classic [INST]...[/INST] format omits add_generation_prompt" },
        { "L2-jinja",   "mistralai-Ministral-3-14B-Reasoning-2512.jinja",      6, "BENIGN",      "classic [INST]...[/INST] format omits add_generation_prompt" },
        { "L2-jinja",   "mistralai-Mistral-Nemo-Instruct-2407.jinja",          6, "BENIGN",      "classic [INST]...[/INST] format omits add_generation_prompt" },
        { "L2-jinja",   "unsloth-mistral-Devstral-Small-2507.jinja",           6, "BENIGN",      "classic [INST]...[/INST] format omits add_generation_prompt" },
    };

    using gap_key = std::tuple<std::string, std::string, size_t>;
    std::map<gap_key, const gap_spec *> expected_map;
    for (const auto & g : expected_gaps) {
        expected_map[{ g.layer, g.name, g.inv }] = &g;
    }

    size_t c_pass = 0, c_fail = 0, c_na = 0, c_nc = 0;
    size_t n_expected_hit = 0, n_dormant = 0, n_benign = 0;
    std::set<gap_key> matched_keys;
    for (const auto & r : rows) {
        for (size_t i = 0; i < NUM_TMPL_INVS; ++i) {
            if (r.st[i] == ts_status::NA) { c_na++; continue; }
            if (r.st[i] == ts_status::NC) { c_nc++; continue; }
            n_assertions++;
            const gap_key k{ r.layer, r.name, i };
            const auto git = expected_map.find(k);
            if (r.st[i] == ts_status::PASS) {
                c_pass++;
                if (git != expected_map.end()) {
                    n_stale_gaps++;
                    LOG_ERR("STALE EXPECTED GAP (now PASS!): [%s | %s] %s — remove from expected_gaps\n",
                            r.layer.c_str(), r.name.c_str(), TMPL_INV_NAMES[i]);
                }
            } else {
                c_fail++;
                if (git != expected_map.end()) {
                    n_expected_hit++;
                    matched_keys.insert(k);
                    if (strcmp(git->second->severity, "DORMANT-BUG") == 0) n_dormant++;
                    else n_benign++;
                } else {
                    n_unexpected_fails++;
                    LOG_ERR("UNEXPECTED FAIL [%s | %s] %s: %s\n",
                            r.layer.c_str(), r.name.c_str(), TMPL_INV_NAMES[i], r.msg[i].c_str());
                }
            }
        }
    }
    for (const auto & kv : expected_map) {
        if (!matched_keys.count(kv.first)) {
            n_stale_gaps++;
            LOG_ERR("STALE EXPECTED GAP (missing cell!): [%s | %s] %s\n",
                    kv.second->layer, kv.second->name, TMPL_INV_NAMES[kv.second->inv]);
        }
    }

    LOG("Template Surface Audit: L1=%zu (%zu map + %zu enum-only), L2=%zu (1 fallback + %zu bundled), Total=%zu x %zu invs = %zu cells\n",
            builtin_names.size() + l1_missing_from_map, builtin_names.size(), l1_missing_from_map,
            1 + jinja_files.size(), jinja_files.size(),
            rows.size(), NUM_TMPL_INVS, rows.size() * NUM_TMPL_INVS);
    LOG("Cell Totals: PASS=%zu, FAIL=%zu (expected=%zu: %zu DORMANT-BUG + %zu BENIGN, unexpected=%zu), NA=%zu, NC=%zu, stale_gaps=%zu\n",
            c_pass, c_fail, n_expected_hit, n_dormant, n_benign, n_unexpected_fails, c_na, c_nc, n_stale_gaps);
    LOG("Pre-Types: total=%zu, in_str_map=%zu, in_switch=%zu, reachable_silent_default=%zu\n",
            pre_infos.size(), pre_in_map, pre_in_sw, pre_silent_reachable);
    LOG("Assertions=%zu, unexpected_fails=%zu, stale_gaps=%zu\n",
            n_assertions, n_unexpected_fails, n_stale_gaps);

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return (n_unexpected_fails == 0 && n_stale_gaps == 0) ? 0 : 1;
#endif
}

namespace quant_surface_audit {

// Axis 3 (CPU slice): descriptor quant classification vs synthetic graph & cpu_dev.
// OP half (GPU test-backend-ops cross-product) is explicitly out of scope here.
static const char * QINV_NAMES[] = {
    "Role_Coverage",
    "Decl_vs_Emit",
    "Block_Align",
    "Lazy_Excl",
    "Fallback_Honest",
    "CPU_Backend_Op",
    "Real_Quant_Mix",
};
static constexpr size_t NUM_QINVS = sizeof(QINV_NAMES) / sizeof(QINV_NAMES[0]);

enum class q_status : uint8_t {
    PASS  = 0,
    FAIL  = 1,
    NA    = 2,
    NC_GPU = 3, // NOT-CHECKABLE: intentionally GPU-only op/type
    NC_WT  = 4, // NOT-CHECKABLE: needs real quantized weights
    ABORT  = 5,
};

static std::string upper_type(ggml_type t) {
    const char * raw = ggml_type_name(t);
    if (!raw || !*raw) return "UNKNOWN";
    std::string s(raw);
    for (char & c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

static bool is_turbo_type(ggml_type t) noexcept {
    return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
}

static bool is_gpu_only_op(const struct ggml_tensor * node) noexcept {
    if (!node) return false;
    if (node->op == GGML_OP_TURBO_WHT || node->op == GGML_OP_LIGHTNING_INDEXER) {
        return true;
    }
    if (is_turbo_type(node->type)) {
        return true;
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (node->src[s] && is_turbo_type(node->src[s]->type)) {
            return true;
        }
    }
    return false;
}

static bool qstarts(const std::string & s, const char * pfx) {
    const size_t n = strlen(pfx);
    return s.size() >= n && s.compare(0, n, pfx) == 0;
}

static bool is_known_blk_role_suffix(const std::string & suffix) {
    // Mirrors src/dispatch/model_descriptor.cpp:353-488
    if (qstarts(suffix, "attn_q.") || qstarts(suffix, "attn_k.") || qstarts(suffix, "attn_v.") ||
        qstarts(suffix, "attn_qkv.") || qstarts(suffix, "attn_output.") || qstarts(suffix, "attn_kv_a_mqa.") ||
        qstarts(suffix, "attn_kv_b.") || qstarts(suffix, "attn_k_b.") || qstarts(suffix, "attn_v_b.") ||
        qstarts(suffix, "attn_q_a.") || qstarts(suffix, "attn_q_b.") ||
        qstarts(suffix, "attn_norm") || qstarts(suffix, "attn_q_norm") || qstarts(suffix, "attn_k_norm") ||
        qstarts(suffix, "attn_kv_a_norm") || qstarts(suffix, "attn_q_a_norm") || qstarts(suffix, "attn_gate.") ||
        qstarts(suffix, "attn_sinks") || qstarts(suffix, "post_attention_norm") ||
        qstarts(suffix, "ssm_") || qstarts(suffix, "shortconv") || qstarts(suffix, "rwkv") ||
        qstarts(suffix, "wkv") || qstarts(suffix, "kda") ||
        qstarts(suffix, "indexer") ||
        qstarts(suffix, "ffn_gate_inp") || qstarts(suffix, "exp_probs_b") ||
        qstarts(suffix, "ffn_gate_shexp") || qstarts(suffix, "ffn_up_shexp") ||
        qstarts(suffix, "ffn_down_shexp") || qstarts(suffix, "ffn_gate_up_shexp") ||
        qstarts(suffix, "ffn_gate_exps") || qstarts(suffix, "ffn_up_exps") ||
        qstarts(suffix, "ffn_down_exps") || qstarts(suffix, "ffn_gate_up_exps") ||
        qstarts(suffix, "ffn_gate.") || qstarts(suffix, "ffn_up.") ||
        qstarts(suffix, "ffn_down.") || qstarts(suffix, "ffn_gate_up.") ||
        qstarts(suffix, "ffn_norm") || qstarts(suffix, "post_ffw_norm") ||
        qstarts(suffix, "layer_output_norm") || qstarts(suffix, "ple_")) {
        return true;
    }
    return false;
}

static bool is_lazy_name(const std::string & name) {
    return name == "per_layer_token_embd.weight" ||
           name == "per_layer_token_embd" ||
           qstarts(name, "per_layer_token_embd.") ||
           qstarts(name, "per_layer_tok_embd.") ||
           qstarts(name, "engram_embd.") ||
           qstarts(name, "engram_table.");
}

static bool split_blk_name(const std::string & name, std::string & suffix) {
    if (!qstarts(name, "blk.")) return false;
    size_t pos = 4;
    if (pos >= name.size() || !isdigit(static_cast<unsigned char>(name[pos]))) return false;
    while (pos < name.size() && isdigit(static_cast<unsigned char>(name[pos]))) pos++;
    if (pos >= name.size() || name[pos] != '.') return false;
    suffix = name.substr(pos + 1);
    return true;
}

struct q_child_packet {
    int32_t  rc = 0; // 0 = ok, 1 = no ctx, 2 = error, 3 = signaled
    uint8_t  status[NUM_QINVS] = {};
    char     detail[NUM_QINVS][256] = {};
    char     ctx_err[256] = {};
    uint32_t n_roles_mask = 0; // bit0=attn,1=ffn_exp,2=ffn_dense,3=norms,4=embd,5=lazy,6=indexer,7=recurrent,8=output
    uint32_t n_gpu_only_ops = 0;
    uint32_t n_cpu_unsupported_non_gpu = 0;
    uint32_t n_unclassified_blk = 0;
    uint32_t n_lazy_tensors = 0;
    char     unclassified_sample[96] = {};
    char     cpu_unsup_sample[96] = {};
    char     role_attn_q[24] = {};
    char     role_rexp_q[24] = {};
    char     role_sexp_q[24] = {};
    char     role_embd_q[24] = {};
    char     role_gate_q[24] = {};
    char     role_out_q[24]  = {};
    char     role_lazy_q[24] = {};
    uint8_t  is_moe = 0;
};

static void qset(q_child_packet & p, size_t i, q_status st, const std::string & msg = "") {
    p.status[i] = static_cast<uint8_t>(st);
    if (!msg.empty()) {
        snprintf(p.detail[i], sizeof(p.detail[i]), "%s", msg.c_str());
    } else {
        p.detail[i][0] = '\0';
    }
}

static void qfail(q_child_packet & p, size_t i, const std::string & msg) {
    if (p.status[i] != static_cast<uint8_t>(q_status::FAIL)) {
        qset(p, i, q_status::FAIL, msg);
    }
}

static q_child_packet run_quant_child(
        const graph_inv_audit::target_cfg & tgt,
        bool is_turbo_kv,
        ggml_backend_dev_t cpu_dev,
        size_t seed,
        float stdev) {
    q_child_packet pkt;
#if defined(__unix__) || defined(__APPLE__)
    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) {
        pkt.rc = 2;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "pipe() failed");
        return pkt;
    }
    fflush(nullptr);
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        pkt.rc = 2;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "fork() failed");
        return pkt;
    }
    if (pid == 0) {
        close(pipefd[0]);
        q_child_packet cp;
        for (size_t i = 0; i < NUM_QINVS; ++i) qset(cp, i, q_status::PASS);
        qset(cp, 6, q_status::NC_WT, "synthetic weights use F32/F16/BF16, not real mixed IQ/K-quant GGUFs");

        struct log_cap_t { char last_err[256] = {}; } lcap;
        llama_log_set([](ggml_log_level level, const char * text, void * ud) {
            if (level == GGML_LOG_LEVEL_ERROR && text && *text) {
                auto * lc = static_cast<log_cap_t *>(ud);
                std::string s(text);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
                snprintf(lc->last_err, sizeof(lc->last_err), "%s", s.c_str());
            }
        }, &lcap);

        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(tgt.arch, tgt.moe);
            if (tgt.arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            if (tgt.idx_n_head > 0) {
                kv_writer ms(tgt.arch, gguf_ctx.get());
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, tgt.idx_n_head);
            }
            if (tgt.idx_key_len > 0) {
                kv_writer ms(tgt.arch, gguf_ctx.get());
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, tgt.idx_key_len);
                if (tgt.idx_key_len == 64 && tgt.arch == LLM_ARCH_QWEN4EXP) {
                    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, uint32_t(64));
                    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({ 11, 11, 10, 0 }));
                }
            }

            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { cpu_dev });

            // Bridge (b): build a header-only gguf_context copying KV + tensor headers (zero weight data)
            // and invoke public ModelCapabilityDescriptor::from_gguf_context().
            gguf_context_ptr hdr_ctx(gguf_init_empty());
            gguf_set_kv(hdr_ctx.get(), gguf_ctx.get());
            std::set<std::string> seen_hdr_names;
            for (const auto & kv : model->tensors_by_name) {
                if (kv.second && kv.second->name[0] != '\0' && seen_hdr_names.insert(kv.second->name).second) {
                    gguf_add_tensor(hdr_ctx.get(), kv.second);
                }
            }
            const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf_context(hdr_ctx.get(), "");

            cp.is_moe = desc.is_moe ? 1 : 0;
            snprintf(cp.role_attn_q, sizeof(cp.role_attn_q), "%s", desc.quant.attention.c_str());
            snprintf(cp.role_rexp_q, sizeof(cp.role_rexp_q), "%s", desc.quant.routed_experts.c_str());
            snprintf(cp.role_sexp_q, sizeof(cp.role_sexp_q), "%s", desc.quant.shared_experts.c_str());
            snprintf(cp.role_embd_q, sizeof(cp.role_embd_q), "%s", desc.quant.embeddings.c_str());
            snprintf(cp.role_gate_q, sizeof(cp.role_gate_q), "%s", desc.quant.router_gates.c_str());
            snprintf(cp.role_out_q,  sizeof(cp.role_out_q),  "%s", desc.quant.output.c_str());
            snprintf(cp.role_lazy_q, sizeof(cp.role_lazy_q), "%s", desc.quant.lazy_lookup_tables.c_str());

            // Scan model tensors for role occupancy, block alignment, fallback honesty, and expected dominant types
            std::map<ggml_type, uint64_t> obs_attn, obs_rexp, obs_sexp, obs_embd, obs_gate, obs_out, obs_lazy;
            bool has_attn_proj = false, has_rexp = false, has_sexp = false, has_embd = false;
            bool has_gate = false, has_out = false, has_lazy = false;
            bool has_norm = false, has_idx = false, has_recr = false, has_dense_ffn = false;

            for (const auto & kv : model->tensors_by_name) {
                const std::string & name = kv.first;
                const ggml_tensor * t = kv.second;
                if (!t) continue;
                const int64_t blck = ggml_blck_size(t->type);
                const uint64_t sz = ggml_nbytes(t);
                if (ggml_is_quantized(t->type) && blck > 1 && (t->ne[0] % blck) != 0) {
                    qfail(cp, 2, "weight tensor " + name + " type=" + upper_type(t->type) +
                                 " ne0=" + std::to_string(t->ne[0]) + " % blck=" + std::to_string(blck) + " != 0");
                }
                std::string suffix;
                if (!split_blk_name(name, suffix)) {
                    if (is_lazy_name(name)) {
                        has_lazy = true; cp.n_lazy_tensors++; obs_lazy[t->type] += std::max<uint64_t>(1, sz);
                    } else if (name == "token_embd.weight") {
                        has_embd = true; obs_embd[t->type] += std::max<uint64_t>(1, sz);
                    } else if (name == "output.weight") {
                        has_out = true; obs_out[t->type] += std::max<uint64_t>(1, sz);
                    } else if (name.find("norm") != std::string::npos) {
                        has_norm = true;
                    }
                    continue;
                }
                const bool is_mat = (t->ne[1] > 1);
                if (qstarts(suffix, "attn_q.") || qstarts(suffix, "attn_k.") || qstarts(suffix, "attn_v.") ||
                    qstarts(suffix, "attn_qkv.") || qstarts(suffix, "attn_output.") || qstarts(suffix, "attn_kv_a_mqa.") ||
                    qstarts(suffix, "attn_kv_b.") || qstarts(suffix, "attn_k_b.") || qstarts(suffix, "attn_v_b.") ||
                    qstarts(suffix, "attn_q_a.") || qstarts(suffix, "attn_q_b.")) {
                    if (is_mat) { has_attn_proj = true; obs_attn[t->type] += std::max<uint64_t>(1, sz); }
                } else if (qstarts(suffix, "ssm_") || qstarts(suffix, "shortconv") || qstarts(suffix, "rwkv") ||
                           qstarts(suffix, "wkv") || qstarts(suffix, "kda")) {
                    has_recr = true;
                } else if (qstarts(suffix, "indexer")) {
                    has_idx = true;
                } else if (qstarts(suffix, "ffn_gate_inp") || qstarts(suffix, "exp_probs_b")) {
                    if (qstarts(suffix, "ffn_gate_inp.weight")) { has_gate = true; obs_gate[t->type] += std::max<uint64_t>(1, sz); }
                } else if (qstarts(suffix, "ffn_gate_shexp") || qstarts(suffix, "ffn_up_shexp") ||
                           qstarts(suffix, "ffn_down_shexp") || qstarts(suffix, "ffn_gate_up_shexp")) {
                    if (is_mat) { has_sexp = true; obs_sexp[t->type] += std::max<uint64_t>(1, sz); }
                } else if (qstarts(suffix, "ffn_gate_exps") || qstarts(suffix, "ffn_up_exps") ||
                           qstarts(suffix, "ffn_down_exps") || qstarts(suffix, "ffn_gate_up_exps")) {
                    has_rexp = true; obs_rexp[t->type] += std::max<uint64_t>(1, sz);
                } else if (qstarts(suffix, "ffn_gate.") || qstarts(suffix, "ffn_up.") ||
                           qstarts(suffix, "ffn_down.") || qstarts(suffix, "ffn_gate_up.")) {
                    has_dense_ffn = true;
                } else if (suffix.find("norm") != std::string::npos) {
                    has_norm = true;
                }
                if (!is_known_blk_role_suffix(suffix)) {
                    cp.n_unclassified_blk++;
                    if (cp.unclassified_sample[0] == '\0') {
                        snprintf(cp.unclassified_sample, sizeof(cp.unclassified_sample), "%s", name.c_str());
                    }
                }
            }

            if (has_attn_proj) cp.n_roles_mask |= (1u << 0);
            if (has_rexp)      cp.n_roles_mask |= (1u << 1);
            if (has_dense_ffn) cp.n_roles_mask |= (1u << 2);
            if (has_norm)      cp.n_roles_mask |= (1u << 3);
            if (has_embd)      cp.n_roles_mask |= (1u << 4);
            if (has_lazy)      cp.n_roles_mask |= (1u << 5);
            if (has_idx)       cp.n_roles_mask |= (1u << 6);
            if (has_recr)      cp.n_roles_mask |= (1u << 7);
            if (has_out)       cp.n_roles_mask |= (1u << 8);

            // Invariant 0: Role_Coverage
            if (!desc.valid || desc.unknown_architecture) {
                qfail(cp, 0, "descriptor invalid or unknown_architecture (" + desc.architecture + ")");
            } else if (has_attn_proj && desc.quant.attention == "UNKNOWN") {
                qfail(cp, 0, "attn projection matrices present but desc.quant.attention=UNKNOWN");
            } else if (has_rexp && desc.quant.routed_experts == "UNKNOWN") {
                qfail(cp, 0, "routed expert tensors present but desc.quant.routed_experts=UNKNOWN");
            } else if (has_sexp && desc.quant.shared_experts == "UNKNOWN") {
                qfail(cp, 0, "shared expert tensors present but desc.quant.shared_experts=UNKNOWN");
            } else if (has_embd && desc.quant.embeddings == "UNKNOWN") {
                qfail(cp, 0, "token_embd present but desc.quant.embeddings=UNKNOWN");
            } else if (has_gate && desc.quant.router_gates == "UNKNOWN") {
                qfail(cp, 0, "ffn_gate_inp present but desc.quant.router_gates=UNKNOWN");
            } else if (has_out && desc.quant.output == "UNKNOWN") {
                qfail(cp, 0, "output.weight present but desc.quant.output=UNKNOWN");
            }

            // Invariant 1 (part A): weight role declared-vs-emitted agreement
            auto dominant_of = [](const std::map<ggml_type, uint64_t> & m) -> std::string {
                if (m.empty()) return "UNKNOWN";
                ggml_type bt = GGML_TYPE_F32; uint64_t bb = 0;
                for (const auto & [t, b] : m) { if (b > bb) { bb = b; bt = t; } }
                return upper_type(bt);
            };
            auto chk_role = [&](bool present, const std::string & role_name,
                                const std::string & decl, const std::map<ggml_type, uint64_t> & obs) {
                if (!present) return;
                const std::string got = dominant_of(obs);
                if (decl != got) {
                    qfail(cp, 1, role_name + " decl=" + decl + " vs model=" + got);
                }
            };
            chk_role(has_attn_proj, "attention",      desc.quant.attention,      obs_attn);
            chk_role(has_sexp,      "shared_experts", desc.quant.shared_experts, obs_sexp);
            chk_role(has_embd,      "embeddings",     desc.quant.embeddings,     obs_embd);
            chk_role(has_gate,      "router_gates",   desc.quant.router_gates,   obs_gate);
            chk_role(has_out,       "output",         desc.quant.output,         obs_out);
            if (has_rexp) {
                // descriptor prefers ffn_down_exps dominant when present (model_descriptor.cpp:771-773)
                std::map<ggml_type, uint64_t> obs_down;
                for (const auto & kv : model->tensors_by_name) {
                    std::string sfx;
                    if (split_blk_name(kv.first, sfx) && qstarts(sfx, "ffn_down_exps") && kv.second) {
                        obs_down[kv.second->type] += std::max<uint64_t>(1, ggml_nbytes(kv.second));
                    }
                }
                const std::string got = dominant_of(!obs_down.empty() ? obs_down : obs_rexp);
                if (desc.quant.routed_experts != got) {
                    qfail(cp, 1, "routed_experts decl=" + desc.quant.routed_experts + " vs model=" + got);
                }
            }

            // Invariant 3: Lazy_Excl
            if (!has_lazy) {
                qset(cp, 3, q_status::NA);
            } else {
                if (desc.total_lazy_table_bytes == 0 || desc.quant.lazy_lookup_tables == "UNKNOWN") {
                    qfail(cp, 3, "lazy lookup table present but total_lazy_table_bytes=0 or quant=UNKNOWN");
                }
            }

            // Invariant 4: Fallback_Honest (per-arch check for unclassified blk.i.* silently folded into attn_weight_bytes)
            if (cp.n_unclassified_blk > 0) {
                qfail(cp, 4, std::to_string(cp.n_unclassified_blk) + " unclassified blk.* tensor(s) folded into attn_weight_bytes, e.g. " +
                             std::string(cp.unclassified_sample));
            }

            // Build graph under declared KV policy (F16 or TURBO4)
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_batch         = 64;
            ctx_params.n_ubatch        = 64;
            ctx_params.n_threads       = 2;
            ctx_params.n_threads_batch = 2;
            const ggml_type kv_t = is_turbo_kv ? GGML_TYPE_TURBO4_0 : GGML_TYPE_F16;
            ctx_params.type_k          = kv_t;
            ctx_params.type_v          = kv_t;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            graph_inv_audit::node_capture_t cap;
            ctx_params.cb_eval           = graph_inv_audit::graph_node_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                cp.rc = 1;
                snprintf(cp.ctx_err, sizeof(cp.ctx_err), "%s",
                        lcap.last_err[0] ? lcap.last_err : "llama_init_from_model returned nullptr");
            } else {
                const bool encode_model =
                    tgt.arch == LLM_ARCH_T5 || tgt.arch == LLM_ARCH_DREAM ||
                    tgt.arch == LLM_ARCH_LLADA || tgt.arch == LLM_ARCH_LLADA_MOE ||
                    tgt.arch == LLM_ARCH_RND1;
                const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                const auto tokens = get_tokens(4, n_vocab, seed);
                common_batch batch(lctx.get());
                for (uint32_t pos = 0; pos < tokens.size(); ++pos) {
                    batch.add(tokens[pos], (llama_pos) pos, 0, true);
                }

                auto inspect_nodes = [&](const std::vector<const struct ggml_tensor *> & nodes) {
                    for (const struct ggml_tensor * node : nodes) {
                        if (!node) continue;
                        // Invariant 2: Block_Align on node and operands
                        auto chk_align = [&](const struct ggml_tensor * t, const char * role) {
                            if (!t || !ggml_is_quantized(t->type)) return;
                            const int64_t blck = ggml_blck_size(t->type);
                            if (blck > 1 && (t->ne[0] % blck) != 0) {
                                qfail(cp, 2, std::string(ggml_op_name(node->op)) + " " + role +
                                             " type=" + upper_type(t->type) + " ne0=" + std::to_string(t->ne[0]) +
                                             " % blck=" + std::to_string(blck) + " != 0");
                            }
                        };
                        chk_align(node, "out");
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (node->src[s]) chk_align(node->src[s], "src");
                        }

                        // Invariant 1 (part B): FA_KV_Type matches declared policy
                        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                            const ggml_tensor * k = node->src[1];
                            const ggml_tensor * v = node->src[2];
                            if (k && k->type != kv_t) {
                                qfail(cp, 1, "FA K type=" + upper_type(k->type) + " != declared " + upper_type(kv_t));
                            }
                            if (v && v->type != kv_t) {
                                qfail(cp, 1, "FA V type=" + upper_type(v->type) + " != declared " + upper_type(kv_t));
                            }
                        }

                        // Invariant 5: CPU_Backend_Op
                        // Note: ggml_backend_cpu_device_supports_op() (ggml-cpu.cpp:485-486) defaults to `return true;`
                        // for TURBO_WHT, LIGHTNING_INDEXER, and FLASH_ATTN_EXT(TURBO*). Explicitly mark any node using
                        // GPU-only ops or TURBO* operands as NC_GPU so CPU support is never overclaimed.
                        if (is_gpu_only_op(node)) {
                            cp.n_gpu_only_ops++;
                        } else if (!ggml_backend_dev_supports_op(cpu_dev, node)) {
                            cp.n_cpu_unsupported_non_gpu++;
                            if (cp.cpu_unsup_sample[0] == '\0') {
                                snprintf(cp.cpu_unsup_sample, sizeof(cp.cpu_unsup_sample), "%s(%s)",
                                        ggml_op_name(node->op), upper_type(node->type).c_str());
                            }
                            qfail(cp, 5, std::string("cpu_dev rejects non-GPU op ") + ggml_op_name(node->op) +
                                         " type=" + upper_type(node->type));
                        }
                    }
                };

                if (encode_model) {
                    cap.nodes.clear();
                    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) != 0) {
                        cp.rc = 2;
                        snprintf(cp.ctx_err, sizeof(cp.ctx_err), "ENCODE failed: %s", lcap.last_err);
                    } else {
                        inspect_nodes(cap.nodes);
                    }
                }
                if (cp.rc == 0) {
                    cap.nodes.clear();
                    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        cp.rc = 2;
                        snprintf(cp.ctx_err, sizeof(cp.ctx_err), "DECODE failed: %s", lcap.last_err);
                    } else {
                        inspect_nodes(cap.nodes);
                    }
                }
                if (cp.rc == 0 && cp.status[5] == static_cast<uint8_t>(q_status::PASS) && cp.n_gpu_only_ops > 0) {
                    qset(cp, 5, q_status::NC_GPU, std::to_string(cp.n_gpu_only_ops) + " GPU-only op/turbo node(s) skipped on cpu_dev");
                }
            }
        } catch (const std::exception & err) {
            cp.rc = 2;
            snprintf(cp.ctx_err, sizeof(cp.ctx_err), "exception: %s", err.what());
        }

        const uint8_t * ptr = reinterpret_cast<const uint8_t *>(&cp);
        size_t rem = sizeof(cp);
        while (rem > 0) {
            const ssize_t n = write(pipefd[1], ptr, rem);
            if (n <= 0) break;
            ptr += n;
            rem -= static_cast<size_t>(n);
        }
        close(pipefd[1]);
        _exit(0);
    }

    close(pipefd[1]);
    std::vector<uint8_t> buf;
    buf.reserve(sizeof(q_child_packet));
    uint8_t tmp[512];
    for (;;) {
        const ssize_t n = read(pipefd[0], tmp, sizeof(tmp));
        if (n > 0) buf.insert(buf.end(), tmp, tmp + n);
        else if (n == 0) break;
        else if (errno != EINTR) break;
    }
    close(pipefd[0]);
    int wstatus = 0;
    while (waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}
    if (WIFSIGNALED(wstatus)) {
        pkt.rc = 3;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "CHILD_SIGNALED(sig=%d)", WTERMSIG(wstatus));
        return pkt;
    }
    if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0 || buf.size() != sizeof(q_child_packet)) {
        pkt.rc = 2;
        snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "abnormal exit (status=%d, bytes=%zu)", wstatus, buf.size());
        return pkt;
    }
    std::memcpy(&pkt, buf.data(), sizeof(pkt));
#else
    (void) tgt; (void) is_turbo_kv; (void) cpu_dev; (void) seed; (void) stdev;
    pkt.rc = 2;
    snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "fork isolation requires POSIX");
#endif
    return pkt;
}

static void run_tmp_gguf_probes(size_t & n_assertions, size_t & n_unexpected_fails) {
    auto mk_tmp = [](const char * tag) -> std::filesystem::path {
        return std::filesystem::temp_directory_path() /
               ("test-quant-surface-" + std::string(tag) + "-" + std::to_string(getpid()) + ".gguf");
    };
    struct file_guard {
        std::filesystem::path p;
        ~file_guard() { std::error_code ec; std::filesystem::remove(p, ec); }
    };
    auto chk = [&](bool ok, const std::string & msg) {
        n_assertions++;
        if (!ok) {
            n_unexpected_fails++;
            LOG_ERR("PROBE FAIL: %s\n", msg.c_str());
        }
    };

    // Standalone Probe A (Bridge (b): header-only /tmp GGUF -> ModelCapabilityDescriptor::from_gguf)
    // Verifies lazy-role exclusion across all 4 lazy-table prefixes (8.30/8.33 regression guard).
    {
        file_guard fg{ mk_tmp("lazy") };
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", "qwen4exp");
        gguf_set_val_u32(g.get(), "qwen4exp.block_count", 1);
        gguf_set_val_u32(g.get(), "qwen4exp.embedding_length", 64);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count", 2);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.head_count_kv", 1);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.key_length", 32);
        gguf_set_val_u32(g.get(), "qwen4exp.attention.value_length", 32);

        struct ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context_ptr gctx(ggml_init(gp));
        auto add_t = [&](const char * name, ggml_type t, int64_t ne0, int64_t ne1) -> uint64_t {
            ggml_tensor * ten = ggml_new_tensor_2d(gctx.get(), t, ne0, ne1);
            ggml_set_name(ten, name);
            gguf_add_tensor(g.get(), ten);
            return ggml_nbytes(ten);
        };
        const uint64_t b_embd = add_t("token_embd.weight",          GGML_TYPE_F16,  64, 64);
        (void)                  add_t("blk.0.attn_q.weight",        GGML_TYPE_F16,  64, 64);
        const uint64_t b_l1   = add_t("per_layer_token_embd.weight", GGML_TYPE_Q8_0, 64, 16);
        const uint64_t b_l2   = add_t("per_layer_tok_embd.0.weight", GGML_TYPE_F16,  64, 16);
        const uint64_t b_l3   = add_t("engram_embd.0.weight",        GGML_TYPE_Q8_0, 64, 16);
        const uint64_t b_l4   = add_t("engram_table.0.weight",       GGML_TYPE_Q4_0, 64, 16);
        const uint64_t b_lazy = b_l1 + b_l2 + b_l3 + b_l4;

        gguf_write_to_file(g.get(), fg.p.c_str(), /*only_meta=*/true);
        // Make sparse file larger than lazy table bytes so gpu_eligible_model_bytes() exercises subtraction (0 real blocks)
        std::error_code ec;
        const uint64_t hdr_sz = std::filesystem::file_size(fg.p, ec);
        const uint64_t sparse_sz = hdr_sz + b_lazy + b_embd + 8192;
        std::filesystem::resize_file(fg.p, sparse_sz, ec);

        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(fg.p.string());
        chk(desc.total_lazy_table_bytes == b_lazy, "lazy probe: total_lazy_table_bytes mismatch");
        chk(desc.total_global_weight_bytes == b_embd, "lazy probe: lazy table leaked into total_global_weight_bytes");
        chk(desc.gpu_eligible_model_bytes() == sparse_sz - b_lazy, "lazy probe: gpu_eligible_model_bytes mismatch");
        chk(desc.quant.lazy_lookup_tables == "Q8_0", "lazy probe: quant.lazy_lookup_tables != Q8_0");
        LOG("PROBE_LAZY_EXCL: PASS total_lazy=%" PRIu64 " global=%" PRIu64 " gpu_elig=%" PRIu64 " quant_lazy=%s\n",
            desc.total_lazy_table_bytes, desc.total_global_weight_bytes,
            desc.gpu_eligible_model_bytes(), desc.quant.lazy_lookup_tables.c_str());
    }

    // Standalone Probe B (Bridge (b): header-only /tmp GGUF -> ModelCapabilityDescriptor::from_gguf)
    // Locks known fallback-honesty gap: unknown blk.0.mystery_proj.weight, ffn_norm, and indexer fold into
    // attn_weight_bytes (model_descriptor.cpp:402-406,485-490), and absent roles default to "UNKNOWN" not "UNCLASSIFIED".
    {
        file_guard fg{ mk_tmp("fallback") };
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", "llama");
        gguf_set_val_u32(g.get(), "llama.block_count", 1);
        gguf_set_val_u32(g.get(), "llama.embedding_length", 64);
        gguf_set_val_u32(g.get(), "llama.attention.head_count", 2);
        gguf_set_val_u32(g.get(), "llama.attention.head_count_kv", 2);

        struct ggml_init_params gp = { 1024 * 1024, nullptr, true };
        ggml_context_ptr gctx(ggml_init(gp));
        auto add_t = [&](const char * name, ggml_type t, int64_t ne0, int64_t ne1) -> uint64_t {
            ggml_tensor * ten = ggml_new_tensor_2d(gctx.get(), t, ne0, ne1);
            ggml_set_name(ten, name);
            gguf_add_tensor(g.get(), ten);
            return ggml_nbytes(ten);
        };
        const uint64_t b_attn = add_t("blk.0.attn_q.weight",       GGML_TYPE_F16, 64, 64);
        const uint64_t b_myst = add_t("blk.0.mystery_proj.weight", GGML_TYPE_Q4_0, 64, 64);
        const uint64_t b_norm = add_t("blk.0.ffn_norm.weight",     GGML_TYPE_F32, 64, 1);
        (void) add_t("blk.0.ffn_gate.weight",   GGML_TYPE_F32, 64, 64);
        (void) add_t("blk.0.ssm_in.weight",     GGML_TYPE_F32, 64, 64);
        const uint64_t b_idx  = add_t("blk.0.indexer.wk.weight",   GGML_TYPE_Q8_0, 64, 64);

        gguf_write_to_file(g.get(), fg.p.c_str(), /*only_meta=*/true);
        const auto desc = sandwich::dispatch::ModelCapabilityDescriptor::from_gguf(fg.p.string());
        const uint64_t attn_bytes = desc.layers.empty() ? 0 : desc.layers[0].attn_weight_bytes;
        // Expected-gap assertions (flip loudly if model_descriptor.cpp adds UNCLASSIFIED tracking)
        chk(attn_bytes == b_attn + b_myst + b_norm + b_idx,
            "fallback probe: expected silent fold changed — re-audit model_descriptor.cpp:402-406,485-490");
        chk(desc.quant.routed_experts == "UNKNOWN",
            "fallback probe: absent role default changed from UNKNOWN — re-audit model_descriptor.hpp:72-78");
        LOG("PROBE_FALLBACK: EXPECTED-GAP (DORMANT-BUG) attn_only=%" PRIu64 " mystery=%" PRIu64 " ffn_norm=%" PRIu64
            " indexer=%" PRIu64 " folded_attn_bytes=%" PRIu64 " absent_default=%s\n",
            b_attn, b_myst, b_norm, b_idx, attn_bytes, desc.quant.routed_experts.c_str());
    }
}

} // namespace quant_surface_audit

static int test_quant_surface(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    const int old_log_thold = common_log_get_verbosity_thold();
    common_log_set_verbosity_thold(verbosity);
    struct log_thold_guard {
        int old_thold;
        ~log_thold_guard() { common_log_set_verbosity_thold(old_thold); }
    } _thold_guard{old_log_thold};

    struct user_data_t {
        struct { ggml_log_callback callback; void * user_data; } log_old;
        int verbosity;
        user_data_t(int v) : verbosity(v) { llama_log_get(&log_old.callback, &log_old.user_data); }
    };
    user_data_t ud(verbosity);
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * u = static_cast<const user_data_t *>(user_data);
        if (common_log_get_verbosity(level) <= u->verbosity) {
            u->log_old.callback(level, text, u->log_old.user_data);
        }
    }, &ud);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        LOG_ERR("%s: CPU backend device not found\n", __func__);
        llama_log_set(ud.log_old.callback, ud.log_old.user_data);
        return 1;
    }

    using namespace quant_surface_audit;
    size_t n_assertions = 0;
    size_t n_unexpected_fails = 0;
    size_t n_stale_gaps = 0;
    run_tmp_gguf_probes(n_assertions, n_unexpected_fails);

    std::vector<graph_inv_audit::target_cfg> targets;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) continue;
            if (!moe && moe_mandatory(arch)) continue;
            targets.push_back({ arch, moe, moe ? "MoE" : "Dense", 0, 0 });
        }
    }
    if (arch_matches(arch_filter, LLM_ARCH_QWEN4EXP)) {
        targets.push_back({ LLM_ARCH_QWEN4EXP, true, "MoE_idx64_64", 64, 64 });
        targets.push_back({ LLM_ARCH_QWEN4EXP, true, "MoE_idx4_128", 4, 128 });
    }

    // Expected gaps (logged, NOT fixed — ZERO src/ edits)
    const std::set<std::string> expected_aborts = {
        "deepseek4:MoE:TURBO4",   // DORMANT-BUG: deepseek4.cpp:1207 ggml_reshape_3d vs 128-padded TURBO4 out
        "deepseek41:MoE:TURBO4",  // DORMANT-BUG: deepseek41.cpp:751 ggml_reshape_3d vs 128-padded TURBO4 out
    };
    const std::set<std::string> expected_no_ctx = {
        "grok:MoE:TURBO4",        // Unsupported: flash_attn disabled (llama-context.cpp:5001,5031)
        "t5:Dense:TURBO4",        // Unsupported: kq_b disables FA -> rejected cleanly at llama-context.cpp:5041
    };
    const std::set<std::string> expected_signals = {};
    const std::set<std::string> expected_decl_vs_emit = {
        "dream:Dense:TURBO4",     // BENIGN: dream.cpp:68 build_attn_inp_no_cache() bypasses KV cache
        "llada:Dense:TURBO4",     // BENIGN: llada.cpp:90 build_attn_inp_no_cache() bypasses KV cache
        "llada-moe:MoE:TURBO4",   // BENIGN: llada-moe.cpp:68 build_attn_inp_no_cache() bypasses KV cache
        "rnd1:MoE:TURBO4",        // BENIGN: rnd1.cpp:80 build_attn_inp_no_cache() bypasses KV cache
    };
    // 26 arch configs with blk.i.* tensors falling through model_descriptor.cpp:485-490 into attn_weight_bytes
    const std::set<std::string> expected_unclassified_configs = {
        "bitnet:Dense", "cogvlm:Dense", "dbrx:MoE", "deepseek41:MoE", "deepseek4:MoE",
        "gemma3n:Dense", "gemma4:Dense", "glm5-next:MoE", "grok:MoE", "grovemoe:MoE",
        "hy_v4:MoE", "k2-horizon:MoE", "kimi-k31:MoE", "kimi-k3:MoE", "limite:Dense",
        "maion-coder:MoE", "metis16:MoE", "mistral-large4:MoE", "mpt:Dense", "muse-spark:MoE",
        "qwen4exp:MoE", "qwen4exp:MoE_idx4_128", "qwen4exp:MoE_idx64_64",
        "ricursive:Dense", "talkie:Dense", "xing4_0:MoE",
    };

    std::set<std::string> seen_targets, seen_aborts, seen_no_ctx, seen_signals, seen_dve, seen_uncl;
    std::set<std::string> lazy_configs, idx_configs, recr_configs;
    std::array<size_t, 9> role_arch_cnt = {}; // counted once per target config (F16 pass)

    size_t n_cols = 0, n_pass = 0, n_fail_exp = 0, n_fail_unexp = 0;
    size_t n_na = 0, n_nc_gpu = 0, n_nc_wt = 0, n_abt = 0;
    std::array<size_t, NUM_QINVS> ip={}, ifa={}, ina={}, incg={}, incw={}, iab={};

    for (const auto & tgt : targets) {
        const char * aname = llama_arch_name(tgt.arch);
        const std::string tkey = std::string(aname) + ":" + tgt.label;
        seen_targets.insert(tkey);

        for (bool is_turbo : {false, true}) {
            n_cols++;
            const char * kv = is_turbo ? "TURBO4" : "F16";
            const std::string ckey = tkey + ":" + kv;

            if (expected_aborts.count(ckey)) {
                n_assertions++;
                seen_aborts.insert(ckey);
                n_abt++; iab[2]++;
                for (size_t i = 0; i < NUM_QINVS; ++i) if (i != 2) { n_na++; ina[i]++; }
                continue;
            }
            const q_child_packet p = run_quant_child(tgt, is_turbo, cpu_dev, seed, stdev);
            if (p.rc == 3) {
                n_assertions++;
                if (expected_signals.count(ckey)) {
                    seen_signals.insert(ckey);
                    n_fail_exp++; ifa[2]++;
                } else {
                    n_unexpected_fails++; n_fail_unexp++; ifa[2]++;
                    LOG_ERR("UNEXPECTED SIGNAL [%s]: %s\n", ckey.c_str(), p.ctx_err);
                }
                for (size_t i = 0; i < NUM_QINVS; ++i) if (i != 2) { n_na++; ina[i]++; }
                continue;
            }
            if (p.rc == 1) {
                n_assertions++;
                if (expected_no_ctx.count(ckey)) {
                    seen_no_ctx.insert(ckey);
                    n_na += NUM_QINVS; for (size_t i = 0; i < NUM_QINVS; ++i) ina[i]++;
                } else {
                    n_unexpected_fails++; n_fail_unexp++; ifa[0]++;
                    LOG_ERR("UNEXPECTED NO-CTX [%s]: %s\n", ckey.c_str(), p.ctx_err);
                }
                continue;
            }
            if (p.rc == 2) {
                n_assertions++; n_unexpected_fails++; n_fail_unexp++; ifa[0]++;
                for (size_t i = 1; i < NUM_QINVS; ++i) { n_na++; ina[i]++; }
                LOG_ERR("UNEXPECTED PROC-FAIL [%s]: %s\n", ckey.c_str(), p.ctx_err);
                continue;
            }

            if (!is_turbo) {
                for (size_t b = 0; b < 9; ++b) {
                    if (p.n_roles_mask & (1u << b)) role_arch_cnt[b]++;
                }
                if (p.n_roles_mask & (1u << 5)) lazy_configs.insert(tkey);
                if (p.n_roles_mask & (1u << 6)) idx_configs.insert(tkey);
                if (p.n_roles_mask & (1u << 7)) recr_configs.insert(tkey);
            }
            if (p.n_unclassified_blk > 0) seen_uncl.insert(tkey);

            for (size_t i = 0; i < NUM_QINVS; ++i) {
                const auto st = static_cast<q_status>(p.status[i]);
                if (st == q_status::NA)     { n_na++;     ina[i]++;  continue; }
                if (st == q_status::NC_GPU) { n_nc_gpu++; incg[i]++; continue; }
                if (st == q_status::NC_WT)  { n_nc_wt++;  incw[i]++; continue; }
                n_assertions++;
                if (st == q_status::PASS) {
                    n_pass++; ip[i]++;
                } else {
                    bool expected = false;
                    if (i == 1 && expected_decl_vs_emit.count(ckey)) { expected = true; seen_dve.insert(ckey); }
                    if (i == 4 && expected_unclassified_configs.count(tkey)) { expected = true; }
                    if (expected) {
                        n_fail_exp++; ifa[i]++;
                    } else {
                        n_unexpected_fails++; n_fail_unexp++; ifa[i]++;
                        LOG_ERR("UNEXPECTED FAIL [%s] %s: %s\n", ckey.c_str(), QINV_NAMES[i], p.detail[i]);
                    }
                }
            }
        }
    }

    if (arch_filter.empty()) {
        auto fnv1a_sorted = [](std::set<std::string> items) -> uint64_t {
            uint64_t h = 14695981039346656037ULL;
            for (const auto & s : items) {
                for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
                h ^= static_cast<unsigned char>('\n'); h *= 1099511628211ULL;
            }
            return h;
        };
        auto chk_lock = [&](bool ok, const std::string & msg) {
            n_assertions++;
            if (!ok) { n_unexpected_fails++; LOG_ERR("LOCK FAIL: %s\n", msg.c_str()); }
        };
        auto chk_gap = [&](bool ok, const std::string & msg) {
            n_assertions++;
            if (!ok) { n_stale_gaps++; LOG_ERR("STALE GAP: %s\n", msg.c_str()); }
        };
        static constexpr size_t   EXPECTED_TARGET_COUNT = 153;
        static constexpr uint64_t EXPECTED_TARGET_FNV   = 0xb0b3ace6f5993ad2ULL;
        chk_lock(seen_targets.size() == EXPECTED_TARGET_COUNT && fnv1a_sorted(seen_targets) == EXPECTED_TARGET_FNV,
                "target surface changed (expected 153 configs, hash 0xb0b3ace6f5993ad2)");
        chk_gap(seen_aborts == expected_aborts, "expected_aborts drift");
        chk_gap(seen_no_ctx == expected_no_ctx, "expected_no_ctx drift");
        chk_gap(seen_signals == expected_signals, "expected_signals drift");
        chk_gap(seen_dve == expected_decl_vs_emit, "expected_decl_vs_emit drift");
        chk_gap(seen_uncl == expected_unclassified_configs, "expected_unclassified_configs drift");
    }

    LOG("Quant Surface Audit (Axis 3 CPU slice — descriptor half; GPU op half deferred): %zu invs x %zu cols = %zu cells (targets=%zu)\n",
            NUM_QINVS, n_cols, NUM_QINVS * n_cols, targets.size());
    LOG("Totals: PASS=%zu, FAIL(expected)=%zu, FAIL(unexpected)=%zu, ABORT=%zu, NA=%zu, NC_GPU=%zu, NC_WT=%zu, stale_gaps=%zu\n",
            n_pass, n_fail_exp, n_fail_unexp, n_abt, n_na, n_nc_gpu, n_nc_wt, n_stale_gaps);
    for (size_t i = 0; i < NUM_QINVS; ++i) {
        LOG("  %-15s: PASS=%3zu  FAIL=%3zu  ABORT=%zu  NA=%3zu  NC_GPU=%3zu  NC_WT=%3zu\n",
                QINV_NAMES[i], ip[i], ifa[i], iab[i], ina[i], incg[i], incw[i]);
    }
    LOG("Role Occupancy (of %zu configs): attn=%zu, ffn_exp=%zu, ffn_dense=%zu, norms=%zu, embd=%zu, lazy=%zu, indexer=%zu, recurrent=%zu, output=%zu\n",
            targets.size(), role_arch_cnt[0], role_arch_cnt[1], role_arch_cnt[2], role_arch_cnt[3],
            role_arch_cnt[4], role_arch_cnt[5], role_arch_cnt[6], role_arch_cnt[7], role_arch_cnt[8]);
    auto join_set = [](const std::set<std::string> & s) {
        std::string out;
        for (const auto & x : s) { if (!out.empty()) out += ", "; out += x; }
        return out;
    };
    LOG("  lazy configs    (%zu): %s\n", lazy_configs.size(), join_set(lazy_configs).c_str());
    LOG("  indexer configs (%zu): %s\n", idx_configs.size(),  join_set(idx_configs).c_str());
    LOG("  recurrent cnt   (%zu)\n", recr_configs.size());
    LOG("Assertions=%zu, unexpected_fails=%zu, stale_gaps=%zu\n",
            n_assertions, n_unexpected_fails, n_stale_gaps);

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return (n_unexpected_fails == 0 && n_stale_gaps == 0) ? 0 : 1;
}

namespace rope_surface_audit {

// Decoded from ggml/src/ggml.c:4405-4416 (ggml_rope_impl)
struct rope_op_params {
    int32_t n_past      = 0;  // params[0]
    int32_t n_dims      = 0;  // params[1]
    int32_t mode        = 0;  // params[2]
    int32_t no_trunc    = 0;  // params[3]
    int32_t n_ctx_orig  = 0;  // params[4]
    float   freq_base   = 0;  // params[5]
    float   freq_scale  = 0;  // params[6]
    float   ext_factor  = 0;  // params[7]
    float   attn_factor = 0;  // params[8]
    float   beta_fast   = 0;  // params[9]
    float   beta_slow   = 0;  // params[10]
    int32_t sections[4] = {}; // params[11..14]
};

static rope_op_params decode_rope_op_params(const struct ggml_tensor * node) {
    rope_op_params r;
    int32_t p[16] = {};
    std::memcpy(p, node->op_params, sizeof(p));
    r.n_past     = p[0];
    r.n_dims     = p[1];
    r.mode       = p[2];
    r.no_trunc   = p[3];
    r.n_ctx_orig = p[4];
    std::memcpy(&r.freq_base,   p +  5, sizeof(float));
    std::memcpy(&r.freq_scale,  p +  6, sizeof(float));
    std::memcpy(&r.ext_factor,  p +  7, sizeof(float));
    std::memcpy(&r.attn_factor, p +  8, sizeof(float));
    std::memcpy(&r.beta_fast,   p +  9, sizeof(float));
    std::memcpy(&r.beta_slow,   p + 10, sizeof(float));
    std::memcpy(r.sections,     p + 11, sizeof(int32_t) * 4);
    return r;
}

static const char * rope_type_name(int t) {
    switch (t) {
        case LLAMA_ROPE_TYPE_NONE:   return "NONE";
        case LLAMA_ROPE_TYPE_NORM:   return "NORM";
        case LLAMA_ROPE_TYPE_NEOX:   return "NEOX";
        case LLAMA_ROPE_TYPE_MROPE:  return "MROPE";
        case LLAMA_ROPE_TYPE_VISION: return "VISION";
        case LLAMA_ROPE_TYPE_IMROPE: return "IMROPE";
        default:                     return "UNKNOWN";
    }
}

static const char * scaling_type_name(llama_rope_scaling_type t) {
    switch (t) {
        case LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED: return "UNSPECIFIED";
        case LLAMA_ROPE_SCALING_TYPE_NONE:        return "NONE";
        case LLAMA_ROPE_SCALING_TYPE_LINEAR:      return "LINEAR";
        case LLAMA_ROPE_SCALING_TYPE_YARN:        return "YARN";
        case LLAMA_ROPE_SCALING_TYPE_LONGROPE:    return "LONGROPE";
        default:                                  return "UNKNOWN";
    }
}

static const char * RINV_NAMES[] = {
    "Type_Match",
    "Dims_Sections",
    "Pos_Tensor",
    "Scaling_Params",
    "Partial_Rope",
    "LongCtx_Graph",
    "LongCtx_Num",
};
static constexpr size_t NUM_RINVS = sizeof(RINV_NAMES) / sizeof(RINV_NAMES[0]);

enum class r_status : uint8_t {
    PASS = 0,
    FAIL = 1,
    NA   = 2,
    NC   = 3,
};

struct rope_child_pkt {
    int32_t  rc = 0; // 0=ok, 1=no_ctx, 2=err, 3=signal
    int32_t  decl_rope_type = -99;
    int32_t  decl_scaling_type = -99;
    int32_t  obs_rope_mode = -99;
    uint32_t n_rope = 0;
    uint32_t n_ctx_train = 0;
    uint32_t n_ctx_used  = 0;
    int32_t  obs_n_dims = 0;
    int32_t  obs_head_dim = 0;
    int32_t  obs_n_ctx_orig = 0;
    float    obs_freq_scale = 0.0f;
    float    obs_ext_factor = 0.0f;
    float    obs_attn_factor = 0.0f;
    float    obs_beta_fast = 0.0f;
    float    obs_beta_slow = 0.0f;
    int32_t  obs_sections[4] = {};
    int32_t  obs_src2_kind = 0; // 0=none, 1=rope_short, 2=rope_long, 3=rope_freqs, 4=other
    uint8_t  has_rope_short_t = 0;
    uint8_t  has_rope_long_t  = 0;
    uint8_t  has_rope_freqs_t = 0;
    uint8_t  status[NUM_RINVS] = {};
    char     detail[NUM_RINVS][220] = {};
    char     ctx_err[220] = {};
};

static void rset(rope_child_pkt & p, size_t i, r_status st, const std::string & msg = "") {
    p.status[i] = static_cast<uint8_t>(st);
    snprintf(p.detail[i], sizeof(p.detail[i]), "%s", msg.c_str());
}

static void rfail(rope_child_pkt & p, size_t i, const std::string & msg) {
    if (p.status[i] != static_cast<uint8_t>(r_status::FAIL)) {
        rset(p, i, r_status::FAIL, msg);
    }
}

struct tier_b_opts {
    bool                    active = false;
    llama_rope_scaling_type scaling = LLAMA_ROPE_SCALING_TYPE_NONE;
    llama_rope_scaling_type ctx_scaling_override = LLAMA_ROPE_SCALING_TYPE_NONE; // allows UNSPECIFIED dynamic_yarn fixture
    bool                    use_ctx_scaling_override = false;
    bool                    long_ctx = false;       // false: n_ctx=256, pos={0,64,128,200}; true: n_ctx=512, pos={0,128,256,400}
    bool                    force_partial = false;  // set n_rot = head_dim / 2 (even)
    uint32_t                n_layer_override = 0;   // if > 0, passed as n_layer_min to get_gguf_ctx()
};

static rope_child_pkt run_rope_child(
        const graph_inv_audit::target_cfg & tgt,
        const tier_b_opts & opts,
        ggml_backend_dev_t cpu_dev,
        size_t seed,
        float stdev) {
    rope_child_pkt pkt;
#if defined(__unix__) || defined(__APPLE__)
    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) {
        pkt.rc = 2; snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "pipe() failed"); return pkt;
    }
    fflush(nullptr);
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        pkt.rc = 2; snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "fork() failed"); return pkt;
    }
    if (pid == 0) {
        close(pipefd[0]);
        rope_child_pkt cp;
        for (size_t i = 0; i < NUM_RINVS; ++i) rset(cp, i, r_status::PASS);
        rset(cp, 6, r_status::NC, "numerical long-context position accuracy requires real model weights");

        struct log_cap_t { char last_err[220] = {}; } lcap;
        llama_log_set([](ggml_log_level level, const char * text, void * ud) {
            if (level == GGML_LOG_LEVEL_ERROR && text && *text) {
                auto * lc = static_cast<log_cap_t *>(ud);
                std::string s(text);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
                snprintf(lc->last_err, sizeof(lc->last_err), "%s", s.c_str());
            }
        }, &lcap);

        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(tgt.arch, tgt.moe, opts.n_layer_override);
            if (tgt.arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            const bool is_long_positions = !opts.active || opts.long_ctx;
            // Respect GGML_PAD(cparams.n_ctx, 256) at src/llama-context.cpp:496 so LONGROPE actually
            // exercises short (n_ctx_seq=256 <= 256) vs long (n_ctx_seq=512 > 256) in Tier B!
            const uint32_t target_ctx = opts.active ? (opts.long_ctx ? 512u : 256u) : 256u;
            std::vector<llama_pos> positions = opts.active
                ? (opts.long_ctx ? std::vector<llama_pos>{ 0, 128, 256, 400 }
                                 : std::vector<llama_pos>{ 0,  64, 128, 200 })
                : std::vector<llama_pos>{ 0, 64, 128, 200 };
            (void) is_long_positions;

            if (opts.active) {
                kv_writer ms(tgt.arch, gguf_ctx.get());
                ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(256));
                ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,
                    opts.scaling == LLAMA_ROPE_SCALING_TYPE_NONE ? "none" :
                    opts.scaling == LLAMA_ROPE_SCALING_TYPE_LINEAR ? "linear" :
                    opts.scaling == LLAMA_ROPE_SCALING_TYPE_YARN ? "yarn" : "longrope");
                ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, uint32_t(256));
                if (opts.scaling != LLAMA_ROPE_SCALING_TYPE_NONE) {
                    ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR, 2.0f);
                }
                if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_YARN) {
                    ms.add_kv(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR, 1.0f);
                    ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 32.0f);
                    ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,  1.0f);
                }
                if (opts.force_partial && tgt.arch != LLM_ARCH_DEEPSEEK2) {
                    // deepseek2 MLA is already natively partial (n_embd_head_qk_nope >= 1).
                    // For qwen2vl / qwen35 / glm4, set n_rot = head_dim / 2 and clamp M-RoPE sections.
                    const std::string pfx = std::string(llama_arch_name(tgt.arch)) + ".";
                    const int64_t kl_id = gguf_find_key(gguf_ctx.get(), (pfx + "attention.key_length").c_str());
                    uint32_t hd = 0;
                    if (kl_id >= 0) {
                        hd = gguf_get_val_u32(gguf_ctx.get(), kl_id);
                    } else {
                        const int64_t em_id = gguf_find_key(gguf_ctx.get(), (pfx + "embedding_length").c_str());
                        const int64_t hc_id = gguf_find_key(gguf_ctx.get(), (pfx + "attention.head_count").c_str());
                        if (em_id >= 0 && hc_id >= 0 && gguf_get_val_u32(gguf_ctx.get(), hc_id) > 0) {
                            hd = gguf_get_val_u32(gguf_ctx.get(), em_id) / gguf_get_val_u32(gguf_ctx.get(), hc_id);
                        }
                    }
                    if (hd >= 8) {
                        uint32_t partial = (hd / 2) & ~1u;
                        if (tgt.arch == LLM_ARCH_QWEN2VL || tgt.arch == LLM_ARCH_QWEN35 || tgt.arch == LLM_ARCH_GLM4) {
                            const uint32_t s0 = (partial / 4) & ~1u;
                            const uint32_t s1 = s0;
                            const uint32_t s2 = partial - s0 - s1;
                            ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>{ s0, s1, s2, 0 });
                        }
                        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, partial);
                    }
                }
            }

            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { cpu_dev });
            const llama_rope_type rtype = llama_model_rope_type(model.get());
            cp.decl_rope_type    = static_cast<int32_t>(rtype);
            cp.decl_scaling_type = static_cast<int32_t>(model->hparams.rope_scaling_type_train);
            cp.n_ctx_train       = model->hparams.n_ctx_train;
            cp.n_ctx_used        = target_ctx;

            if (!model->layers.empty()) {
                cp.has_rope_short_t = (model->layers[0].rope_short != nullptr) ? 1 : 0;
                cp.has_rope_long_t  = (model->layers[0].rope_long  != nullptr) ? 1 : 0;
                cp.has_rope_freqs_t = (model->layers[0].rope_freqs != nullptr) ? 1 : 0;
            }

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = target_ctx;
            ctx_params.n_batch         = 64;
            ctx_params.n_ubatch        = 64;
            ctx_params.n_seq_max       = (tgt.arch == LLM_ARCH_T5) ? 1 : 4;
            ctx_params.kv_unified      = (tgt.arch != LLM_ARCH_T5);
            ctx_params.n_threads       = 2;
            ctx_params.n_threads_batch = 2;
            ctx_params.type_k          = GGML_TYPE_F16;
            ctx_params.type_v          = GGML_TYPE_F16;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            if (opts.active) {
                ctx_params.rope_scaling_type = opts.use_ctx_scaling_override ? opts.ctx_scaling_override : opts.scaling;
                if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_LINEAR || opts.scaling == LLAMA_ROPE_SCALING_TYPE_YARN) {
                    // Explicit ratio n_ctx_train/n_ctx = 256/512 = 0.5 when long_ctx, else 1.0f
                    ctx_params.rope_freq_scale = opts.long_ctx ? 0.5f : 1.0f;
                } else {
                    ctx_params.rope_freq_scale = 0.0f;
                }
                if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_YARN) {
                    ctx_params.yarn_orig_ctx   = 256;
                    ctx_params.yarn_ext_factor = 1.0f;
                    ctx_params.yarn_beta_fast  = 32.0f;
                    ctx_params.yarn_beta_slow  = 1.0f;
                }
            }

            graph_inv_audit::node_capture_t cap;
            ctx_params.cb_eval           = graph_inv_audit::graph_node_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                cp.rc = 1;
                snprintf(cp.ctx_err, sizeof(cp.ctx_err), "%s",
                        lcap.last_err[0] ? lcap.last_err : "llama_init_from_model returned nullptr");
            } else {
                const bool encode_model =
                    tgt.arch == LLM_ARCH_T5 || tgt.arch == LLM_ARCH_DREAM ||
                    tgt.arch == LLM_ARCH_LLADA || tgt.arch == LLM_ARCH_LLADA_MOE ||
                    tgt.arch == LLM_ARCH_RND1;
                const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                const auto tokens = get_tokens(4, n_vocab, seed);
                common_batch batch(lctx.get());
                for (size_t i = 0; i < tokens.size(); ++i) {
                    // Distinct seq_id per token lets non-M-RoPE archs evaluate non-contiguous positions
                    // {0, 64, 128, 200} / {0, 128, 256, 400} in a single batch (llama-batch.cpp:439-463).
                    // Non-RoPE encoder t5 uses seq_id=0 with contiguous positions to avoid kv_unified assert.
                    const llama_pos p = (tgt.arch == LLM_ARCH_T5) ? static_cast<llama_pos>(i) : positions[i];
                    const llama_seq_id sid = (tgt.arch == LLM_ARCH_T5) ? 0 : static_cast<llama_seq_id>(i);
                    batch.add(tokens[i], p, sid, true);
                }

                // Track known rope factor tensor pointers across layers for LONGROPE switch check
                std::set<const void *> short_ptrs, long_ptrs, freq_ptrs;
                for (const auto & L : model->layers) {
                    if (L.rope_short && L.rope_short->data) short_ptrs.insert(L.rope_short->data);
                    if (L.rope_long  && L.rope_long->data)  long_ptrs.insert(L.rope_long->data);
                    if (L.rope_freqs && L.rope_freqs->data) freq_ptrs.insert(L.rope_freqs->data);
                }

                auto inspect = [&](const std::vector<const struct ggml_tensor *> & nodes) {
                    for (const struct ggml_tensor * node : nodes) {
                        if (!node || node->op != GGML_OP_ROPE) continue;
                        cp.n_rope++;
                        const rope_op_params rp = decode_rope_op_params(node);
                        const ggml_tensor * x = node->src[0];
                        const ggml_tensor * pos = node->src[1];
                        const ggml_tensor * freq = node->src[2];
                        if (cp.n_rope == 1) {
                            cp.obs_rope_mode   = rp.mode;
                            cp.obs_n_dims      = rp.n_dims;
                            cp.obs_head_dim    = x ? static_cast<int32_t>(x->ne[0]) : 0;
                            cp.obs_n_ctx_orig  = rp.n_ctx_orig;
                            cp.obs_freq_scale  = rp.freq_scale;
                            cp.obs_ext_factor  = rp.ext_factor;
                            cp.obs_attn_factor = rp.attn_factor;
                            cp.obs_beta_fast   = rp.beta_fast;
                            cp.obs_beta_slow   = rp.beta_slow;
                            std::memcpy(cp.obs_sections, rp.sections, sizeof(rp.sections));
                            if (freq && freq->data) {
                                if (short_ptrs.count(freq->data))      cp.obs_src2_kind = 1;
                                else if (long_ptrs.count(freq->data))  cp.obs_src2_kind = 2;
                                else if (freq_ptrs.count(freq->data))  cp.obs_src2_kind = 3;
                                else                                   cp.obs_src2_kind = 4;
                            }
                        }
                        // Inv 0: Type_Match (allow indexer NEOX=2 on NORM archs per llama-model.cpp:3132-3142)
                        const bool is_indexer_neox = (rtype == LLAMA_ROPE_TYPE_NORM && rp.mode == GGML_ROPE_TYPE_NEOX &&
                                                      (tgt.arch == LLM_ARCH_DEEPSEEK32 || tgt.arch == LLM_ARCH_DOTS3NOTE));
                        if (rtype == LLAMA_ROPE_TYPE_NONE) {
                            rfail(cp, 0, "ROPE_TYPE_NONE arch emitted GGML_OP_ROPE mode=" + std::to_string(rp.mode));
                        } else if (rp.mode != static_cast<int32_t>(rtype) && !is_indexer_neox) {
                            rfail(cp, 0, "mode=" + std::to_string(rp.mode) + " != decl " + std::to_string(static_cast<int32_t>(rtype)));
                        }
                        // Inv 1: Dims_Sections (Axis 2 #5 + type consistency)
                        const bool mrope_used = (rp.mode & GGML_ROPE_TYPE_MROPE) != 0;
                        if (!x || rp.n_dims <= 0 || rp.n_dims > x->ne[0] || (rp.n_dims % 2) != 0) {
                            rfail(cp, 1, "bad n_dims=" + std::to_string(rp.n_dims) + " vs x->ne[0]=" + std::to_string(x ? x->ne[0] : -1));
                        }
                        if (freq && (freq->type != GGML_TYPE_F32 || freq->ne[0] < rp.n_dims / 2)) {
                            rfail(cp, 1, "bad freq tensor type/ne0=" + std::to_string(freq->ne[0]) + " vs n_dims/2=" + std::to_string(rp.n_dims / 2));
                        }
                        const int32_t ssum = rp.sections[0] + rp.sections[1] + rp.sections[2] + rp.sections[3];
                        if (mrope_used) {
                            if (rp.sections[0] < 0 || rp.sections[1] < 0 || rp.sections[2] < 0 || rp.sections[3] < 0 ||
                                ssum <= 0 || ssum > rp.n_dims) {
                                rfail(cp, 1, "mrope sections sum=" + std::to_string(ssum) + " out of (0," + std::to_string(rp.n_dims) + "]");
                            }
                        } else if (ssum != 0) {
                            rfail(cp, 1, "non-mrope mode=" + std::to_string(rp.mode) + " has non-zero sections sum=" + std::to_string(ssum));
                        }
                        // Inv 2: Pos_Tensor
                        const int64_t exp_pos_ne0 = x ? x->ne[2] * (mrope_used ? 4 : 1) : -1;
                        if (!pos || pos->type != GGML_TYPE_I32 || pos->ne[0] != exp_pos_ne0) {
                            rfail(cp, 2, "bad pos tensor ne0=" + std::to_string(pos ? pos->ne[0] : -1) + " expected=" + std::to_string(exp_pos_ne0));
                        }
                        // Inv 4: Partial_Rope check (when requested or naturally partial; skip deepseek2 where n_dims is already qk_rope < k_mla)
                        if (opts.force_partial && tgt.arch != LLM_ARCH_DEEPSEEK2 && x && rp.n_dims >= x->ne[0]) {
                            rfail(cp, 4, "force_partial requested but n_dims=" + std::to_string(rp.n_dims) + " == head_dim=" + std::to_string(x->ne[0]));
                        }
                    }
                };

                if (encode_model) {
                    cap.nodes.clear();
                    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) != 0) {
                        cp.rc = 2; snprintf(cp.ctx_err, sizeof(cp.ctx_err), "ENCODE failed: %s", lcap.last_err);
                    } else {
                        inspect(cap.nodes);
                    }
                }
                if (cp.rc == 0) {
                    cap.nodes.clear();
                    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        cp.rc = 2; snprintf(cp.ctx_err, sizeof(cp.ctx_err), "DECODE failed: %s", lcap.last_err);
                    } else {
                        inspect(cap.nodes);
                    }
                }
                if (cp.rc == 0) {
                    if (rtype == LLAMA_ROPE_TYPE_NONE && cp.n_rope == 0) {
                        for (size_t i = 0; i < NUM_RINVS; ++i) rset(cp, i, r_status::NA);
                    } else if (cp.n_rope == 0) {
                        rfail(cp, 5, "RoPE arch emitted 0 GGML_OP_ROPE nodes");
                    } else {
                        // Inv 3: Scaling_Params verification (Tier B only — Tier A uses arch default NONE)
                        if (!opts.active) {
                            rset(cp, 3, r_status::NA);
                        } else if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_NONE) {
                            if (fabsf(cp.obs_freq_scale - 1.0f) > 1e-5f || fabsf(cp.obs_ext_factor) > 1e-5f) {
                                rfail(cp, 3, "NONE scaling leaked freq_scale=" + std::to_string(cp.obs_freq_scale) + " ext=" + std::to_string(cp.obs_ext_factor));
                            }
                        } else if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_LINEAR) {
                            const float exp_fs = opts.long_ctx ? 0.5f : 1.0f;
                            if (fabsf(cp.obs_freq_scale - exp_fs) > 1e-4f) {
                                rfail(cp, 3, "LINEAR freq_scale=" + std::to_string(cp.obs_freq_scale) + " != expected " + std::to_string(exp_fs));
                            }
                        } else if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_YARN) {
                            const float exp_fs = opts.long_ctx ? 0.5f : 1.0f;
                            if (fabsf(cp.obs_freq_scale - exp_fs) > 1e-4f || fabsf(cp.obs_ext_factor - 1.0f) > 1e-4f ||
                                fabsf(cp.obs_beta_fast - 32.0f) > 1e-4f || fabsf(cp.obs_beta_slow - 1.0f) > 1e-4f ||
                                cp.obs_n_ctx_orig != 256) {
                                rfail(cp, 3, "YARN params mismatch: fs=" + std::to_string(cp.obs_freq_scale) +
                                             " ext=" + std::to_string(cp.obs_ext_factor) +
                                             " bf=" + std::to_string(cp.obs_beta_fast) +
                                             " bs=" + std::to_string(cp.obs_beta_slow) +
                                             " n_orig=" + std::to_string(cp.obs_n_ctx_orig));
                            }
                        } else if (opts.scaling == LLAMA_ROPE_SCALING_TYPE_LONGROPE) {
                            if (!cp.has_rope_long_t || !cp.has_rope_short_t) {
                                rfail(cp, 3, "LONGROPE arch missing rope_long/rope_short tensors (short=" +
                                             std::to_string(cp.has_rope_short_t) + " long=" + std::to_string(cp.has_rope_long_t) + ")");
                            } else {
                                const int32_t exp_kind = opts.long_ctx ? 2 : 1;
                                if (cp.obs_src2_kind != exp_kind) {
                                    rfail(cp, 3, "LONGROPE src[2] kind=" + std::to_string(cp.obs_src2_kind) + " != expected " + std::to_string(exp_kind));
                                }
                            }
                        }
                        // Inv 4: NA when not force_partial and model uses full head dim
                        if (!opts.force_partial && cp.obs_n_dims == cp.obs_head_dim) {
                            rset(cp, 4, r_status::NA);
                        }
                    }
                }
            }
        } catch (const std::exception & err) {
            cp.rc = 2; snprintf(cp.ctx_err, sizeof(cp.ctx_err), "exception: %s", err.what());
        }

        const uint8_t * ptr = reinterpret_cast<const uint8_t *>(&cp);
        size_t rem = sizeof(cp);
        while (rem > 0) {
            const ssize_t n = write(pipefd[1], ptr, rem);
            if (n <= 0) break;
            ptr += n; rem -= static_cast<size_t>(n);
        }
        close(pipefd[1]);
        _exit(0);
    }

    close(pipefd[1]);
    std::vector<uint8_t> buf;
    buf.reserve(sizeof(rope_child_pkt));
    uint8_t tmp[512];
    for (;;) {
        const ssize_t n = read(pipefd[0], tmp, sizeof(tmp));
        if (n > 0) buf.insert(buf.end(), tmp, tmp + n);
        else if (n == 0) break;
        else if (errno != EINTR) break;
    }
    close(pipefd[0]);
    int wstatus = 0;
    while (waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}
    if (WIFSIGNALED(wstatus)) {
        pkt.rc = 3; snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "CHILD_SIGNALED(sig=%d)", WTERMSIG(wstatus)); return pkt;
    }
    if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0 || buf.size() != sizeof(rope_child_pkt)) {
        pkt.rc = 2; snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "abnormal exit (status=%d, bytes=%zu)", wstatus, buf.size()); return pkt;
    }
    std::memcpy(&pkt, buf.data(), sizeof(pkt));
#else
    (void) tgt; (void) opts; (void) cpu_dev; (void) seed; (void) stdev;
    pkt.rc = 2; snprintf(pkt.ctx_err, sizeof(pkt.ctx_err), "fork isolation requires POSIX");
#endif
    return pkt;
}

static bool verify_vision_rope_op() {
    struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
    ggml_context_ptr ctx(ggml_init(gp));
    ggml_tensor * x   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 16, 2, 4);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 16); // 4 * ne[2]
    int sections[4] = { 4, 4, 0, 0 };
    ggml_tensor * r = ggml_rope_multi(ctx.get(), x, pos, nullptr, 16, sections, GGML_ROPE_TYPE_VISION, 64, 10000.0f, 0.25f, 1.0f, 1.0f, 32.0f, 1.0f);
    const rope_op_params rp = decode_rope_op_params(r);
    return rp.mode == GGML_ROPE_TYPE_VISION && rp.n_dims == 16 && rp.n_ctx_orig == 64 &&
           fabsf(rp.freq_scale - 0.25f) < 1e-5f && fabsf(rp.ext_factor - 1.0f) < 1e-5f &&
           rp.sections[0] == 4 && rp.sections[1] == 4 && rp.sections[2] == 0 && rp.sections[3] == 0 &&
           pos->type == GGML_TYPE_I32 && pos->ne[0] == 16;
}

} // namespace rope_surface_audit

static int test_rope_surface(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    const int old_log_thold = common_log_get_verbosity_thold();
    common_log_set_verbosity_thold(verbosity);
    struct log_thold_guard {
        int old_thold;
        ~log_thold_guard() { common_log_set_verbosity_thold(old_thold); }
    } _thold_guard{old_log_thold};

    struct user_data_t {
        struct { ggml_log_callback callback; void * user_data; } log_old;
        int verbosity;
        user_data_t(int v) : verbosity(v) { llama_log_get(&log_old.callback, &log_old.user_data); }
    };
    user_data_t ud(verbosity);
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * u = static_cast<const user_data_t *>(user_data);
        if (common_log_get_verbosity(level) <= u->verbosity) {
            u->log_old.callback(level, text, u->log_old.user_data);
        }
    }, &ud);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        LOG_ERR("%s: CPU backend device not found\n", __func__);
        llama_log_set(ud.log_old.callback, ud.log_old.user_data);
        return 1;
    }

    using namespace rope_surface_audit;
    std::vector<graph_inv_audit::target_cfg> targets;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) continue;
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) continue;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) continue;
            if (!moe && moe_mandatory(arch)) continue;
            targets.push_back({ arch, moe, moe ? "MoE" : "Dense", 0, 0 });
        }
    }
    if (arch_matches(arch_filter, LLM_ARCH_QWEN4EXP)) {
        targets.push_back({ LLM_ARCH_QWEN4EXP, true, "MoE_idx64_64", 64, 64 });
        targets.push_back({ LLM_ARCH_QWEN4EXP, true, "MoE_idx4_128", 4, 128 });
    }

    std::map<std::string, size_t> type_combo_counts;
    std::array<size_t, NUM_RINVS> ip={}, ifa={}, ina={}, inc={};
    size_t tier_a_children = 0, tier_b_children = 0;
    size_t n_pass = 0, n_fail_exp = 0, n_fail_unexp = 0, n_na = 0, n_nc = 0;
    size_t n_assertions = 0, n_stale_gaps = 0;

    // Expected gaps (logged, NOT fixed — dynamic_yarn 9 cells promoted to strict PASS!)
    // Keys: "<tier>:<arch>:<label>[:<scaling>:<ctx>]:<inv>"
    const std::set<std::string> expected_gaps = {
        // Tier A findings
        "A:sensenova_u1:Dense:Type_Match",            // BENIGN: sensenova-u1.cpp:116-118 split-axis NEOX+offset; llama-model.cpp:4096 declares MROPE
        // Tier B: DORMANT-BUG — 5 of 6 rep archs omit layer.rope_long/rope_short tensor creation when GGUF sets longrope
        "B:qwen3:Dense:LONGROPE:short:Scaling_Params",
        "B:qwen3:Dense:LONGROPE:long:Scaling_Params",
        "B:qwen2vl:Dense:LONGROPE:short:Scaling_Params",
        "B:qwen2vl:Dense:LONGROPE:long:Scaling_Params",
        "B:qwen35:Dense:LONGROPE:short:Scaling_Params",
        "B:qwen35:Dense:LONGROPE:long:Scaling_Params",
        "B:glm4:Dense:LONGROPE:short:Scaling_Params",
        "B:glm4:Dense:LONGROPE:long:Scaling_Params",
        "B:deepseek2:MoE:LONGROPE:short:Scaling_Params",
        "B:deepseek2:MoE:LONGROPE:long:Scaling_Params",
    };
    std::set<std::string> seen_targets, seen_gaps;
    int llama_longrope_short_kind = -1, llama_longrope_long_kind = -1;

    auto record_pkt = [&](const std::string & prefix, const rope_child_pkt & p, bool is_proc_fail, size_t proc_inv) {
        if (is_proc_fail) {
            n_assertions++; n_fail_unexp++; ifa[proc_inv]++;
            LOG_ERR("UNEXPECTED PROC/SIG FAIL [%s]: rc=%d %s\n", prefix.c_str(), p.rc, p.ctx_err);
            return;
        }
        for (size_t i = 0; i < NUM_RINVS; ++i) {
            const auto st = static_cast<r_status>(p.status[i]);
            if (st == r_status::NA) { n_na++; ina[i]++; continue; }
            if (st == r_status::NC) { n_nc++; inc[i]++; continue; }
            n_assertions++;
            if (st == r_status::PASS) {
                n_pass++; ip[i]++;
            } else {
                const std::string gkey = prefix + ":" + RINV_NAMES[i];
                if (expected_gaps.count(gkey)) {
                    seen_gaps.insert(gkey);
                    n_fail_exp++; ifa[i]++;
                } else {
                    n_fail_unexp++; ifa[i]++;
                    LOG_ERR("UNEXPECTED FAIL [%s]: %s\n", gkey.c_str(), p.detail[i]);
                }
            }
        }
    };

    // TIER A: all 153 targets at F16, native (rope_type, scaling), positions={0,64,128,200}
    for (const auto & tgt : targets) {
        tier_a_children++;
        const char * aname = llama_arch_name(tgt.arch);
        const std::string tkey = std::string(aname) + ":" + tgt.label;
        seen_targets.insert(tkey);
        tier_b_opts opts; opts.active = false;
        const rope_child_pkt p = run_rope_child(tgt, opts, cpu_dev, seed, stdev);
        if (p.rc != 0) {
            record_pkt("A:" + tkey, p, true, 5);
            continue;
        }
        const std::string combo = std::string(rope_type_name(p.decl_rope_type)) + "/" +
                                  scaling_type_name(static_cast<llama_rope_scaling_type>(p.decl_scaling_type)) +
                                  (p.obs_n_dims > 0 && p.obs_n_dims < p.obs_head_dim ? "/partial" : "");
        type_combo_counts[combo]++;
        record_pkt("A:" + tkey, p, false, 5);
    }

    // TIER B: 6 representative archs x 4 scaling types x {short(256), long(512)} + 4 partial-rope checks = 52 children
    // Note: llama (llama.cpp:103) and qwen3 (qwen3.cpp:71) hard-assert n_embd_head == n_rot, so partial-rope
    // runs on the 4 partial-capable reps (qwen2vl, qwen35, glm4, deepseek2).
    const std::vector<graph_inv_audit::target_cfg> reps = {
        { LLM_ARCH_LLAMA,     false, "Dense", 0, 0 }, // NORM (+ rope_short/rope_long tensors)
        { LLM_ARCH_QWEN3,     false, "Dense", 0, 0 }, // NEOX
        { LLM_ARCH_QWEN2VL,   false, "Dense", 0, 0 }, // MROPE
        { LLM_ARCH_QWEN35,    false, "Dense", 0, 0 }, // IMROPE
        { LLM_ARCH_GLM4,      false, "Dense", 0, 0 }, // partial-RoPE / GLM
        { LLM_ARCH_DEEPSEEK2, true,  "MoE",   0, 0 }, // MLA + YaRN log_mul
    };
    const llama_rope_scaling_type scalings[4] = {
        LLAMA_ROPE_SCALING_TYPE_NONE,
        LLAMA_ROPE_SCALING_TYPE_LINEAR,
        LLAMA_ROPE_SCALING_TYPE_YARN,
        LLAMA_ROPE_SCALING_TYPE_LONGROPE,
    };
    if (arch_filter.empty()) {
        for (const auto & rep : reps) {
            const char * aname = llama_arch_name(rep.arch);
            const std::string tkey = std::string(aname) + ":" + rep.label;
            for (auto sc : scalings) {
                for (bool lc : {false, true}) {
                    tier_b_children++;
                    tier_b_opts opts; opts.active = true; opts.scaling = sc; opts.long_ctx = lc;
                    const rope_child_pkt p = run_rope_child(rep, opts, cpu_dev, seed, stdev);
                    if (rep.arch == LLM_ARCH_LLAMA && sc == LLAMA_ROPE_SCALING_TYPE_LONGROPE && p.rc == 0) {
                        if (lc) llama_longrope_long_kind = p.obs_src2_kind;
                        else    llama_longrope_short_kind = p.obs_src2_kind;
                    }
                    const std::string pfx = "B:" + tkey + ":" + scaling_type_name(sc) + ":" + (lc ? "long" : "short");
                    record_pkt(pfx, p, p.rc != 0, 3);
                }
            }
            // llama.cpp:103, qwen3.cpp:71, qwen2vl.cpp:46 all hard-assert n_embd_head == n_rot.
            if (rep.arch != LLM_ARCH_LLAMA && rep.arch != LLM_ARCH_QWEN3 && rep.arch != LLM_ARCH_QWEN2VL) {
                tier_b_children++;
                tier_b_opts popts; popts.active = true; popts.scaling = LLAMA_ROPE_SCALING_TYPE_NONE;
                popts.long_ctx = true; popts.force_partial = true;
                const rope_child_pkt pp = run_rope_child(rep, popts, cpu_dev, seed, stdev);
                record_pkt("B:" + tkey + ":PARTIAL", pp, pp.rc != 0, 4);
            }
        }
        const bool vis_ok = verify_vision_rope_op();
        n_assertions++;
        if (!vis_ok) { n_fail_unexp++; LOG_ERR("VISION_ROPE_DIRECT_OP FAIL\n"); }
        LOG("VISION_ROPE_DIRECT_OP: %s (GGML_ROPE_TYPE_VISION=24, mtmd-only, 0 LLM archs reach it)\n", vis_ok ? "PASS" : "FAIL");
        LOG("LONGROPE_SWITCH (llama n_ctx_train=256): short_src2_kind=%d (exp 1=rope_short), long_src2_kind=%d (exp 2=rope_long)\n",
                llama_longrope_short_kind, llama_longrope_long_kind);

        // dynamic_yarn fixture: explicit NONE stays NONE (1.0/0.0); UNSPECIFIED still engages YaRN (0.5/1.0)
        {
            const graph_inv_audit::target_cfg llama_tgt = { LLM_ARCH_LLAMA, false, "Dense", 0, 0 };
            tier_b_opts exp_none;
            exp_none.active = true; exp_none.scaling = LLAMA_ROPE_SCALING_TYPE_NONE; exp_none.long_ctx = true;
            const rope_child_pkt pn = run_rope_child(llama_tgt, exp_none, cpu_dev, seed, stdev);

            tier_b_opts unspec;
            unspec.active = true; unspec.scaling = LLAMA_ROPE_SCALING_TYPE_NONE;
            unspec.use_ctx_scaling_override = true;
            unspec.ctx_scaling_override = LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
            unspec.long_ctx = true;
            const rope_child_pkt pu = run_rope_child(llama_tgt, unspec, cpu_dev, seed, stdev);

            const bool none_ok = (pn.rc == 0 && fabsf(pn.obs_freq_scale - 1.0f) < 1e-5f && fabsf(pn.obs_ext_factor) < 1e-5f);
            const bool unspec_ok = (pu.rc == 0 && fabsf(pu.obs_freq_scale - 0.5f) < 1e-4f && fabsf(pu.obs_ext_factor - 1.0f) < 1e-4f);
            n_assertions++;
            if (!none_ok) {
                n_fail_unexp++;
                LOG_ERR("DYNAMIC_YARN_FIXTURE FAIL (explicit NONE): fs=%f ext=%f\n", pn.obs_freq_scale, pn.obs_ext_factor);
            }
            n_assertions++;
            if (!unspec_ok) {
                n_fail_unexp++;
                LOG_ERR("DYNAMIC_YARN_FIXTURE FAIL (UNSPECIFIED): fs=%f ext=%f\n", pu.obs_freq_scale, pu.obs_ext_factor);
            }
            LOG("DYNAMIC_YARN_FIXTURE: explicit_NONE(fs=%.2f,ext=%.2f)=%s UNSPECIFIED(fs=%.2f,ext=%.2f)=%s\n",
                    pn.obs_freq_scale, pn.obs_ext_factor, none_ok ? "PASS" : "FAIL",
                    pu.obs_freq_scale, pu.obs_ext_factor, unspec_ok ? "PASS" : "FAIL");
        }

        // Targeted fixture: verify BOTH Baichuan branches (default n_layer=2 hits LLM_TYPE_UNKNOWN)
        if (arch_matches(arch_filter, LLM_ARCH_BAICHUAN)) {
            const graph_inv_audit::target_cfg bc_tgt = { LLM_ARCH_BAICHUAN, false, "Dense", 0, 0 };
            tier_b_opts o7;  o7.n_layer_override  = 32;
            tier_b_opts o13; o13.n_layer_override = 40;
            const rope_child_pkt p7  = run_rope_child(bc_tgt, o7,  cpu_dev, seed, stdev);
            const rope_child_pkt p13 = run_rope_child(bc_tgt, o13, cpu_dev, seed, stdev);
            const bool ok7  = (p7.rc  == 0 && p7.decl_rope_type  == LLAMA_ROPE_TYPE_NORM && p7.n_rope  >  0);
            const bool ok13 = (p13.rc == 0 && p13.decl_rope_type == LLAMA_ROPE_TYPE_NONE && p13.n_rope == 0);
            n_assertions++;
            if (!ok7) {
                n_fail_unexp++;
                LOG_ERR("BAICHUAN_BRANCHES FAIL (7B): rc=%d type=%s n_rope=%u\n",
                        p7.rc, rope_type_name(p7.decl_rope_type), p7.n_rope);
            }
            n_assertions++;
            if (!ok13) {
                n_fail_unexp++;
                LOG_ERR("BAICHUAN_BRANCHES FAIL (13B): rc=%d type=%s n_rope=%u\n",
                        p13.rc, rope_type_name(p13.decl_rope_type), p13.n_rope);
            }
            LOG("BAICHUAN_BRANCHES: 7B(n_layer=32,type=%s,n_rope=%u)=%s 13B(n_layer=40,type=%s,n_rope=%u)=%s\n",
                    rope_type_name(p7.decl_rope_type),  p7.n_rope,  ok7  ? "PASS" : "FAIL",
                    rope_type_name(p13.decl_rope_type), p13.n_rope, ok13 ? "PASS" : "FAIL");
        }

        // Surface locks
        auto fnv1a_sorted = [](std::set<std::string> items) -> uint64_t {
            uint64_t h = 14695981039346656037ULL;
            for (const auto & s : items) {
                for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
                h ^= static_cast<unsigned char>('\n'); h *= 1099511628211ULL;
            }
            return h;
        };
        auto chk_lock = [&](bool ok, const std::string & msg) {
            n_assertions++;
            if (!ok) { n_fail_unexp++; LOG_ERR("LOCK FAIL: %s\n", msg.c_str()); }
        };
        static constexpr size_t   EXPECTED_TARGET_COUNT = 153;
        static constexpr uint64_t EXPECTED_TARGET_FNV   = 0xb0b3ace6f5993ad2ULL;
        chk_lock(seen_targets.size() == EXPECTED_TARGET_COUNT && fnv1a_sorted(seen_targets) == EXPECTED_TARGET_FNV,
                "target surface changed (expected 153 configs, hash 0xb0b3ace6f5993ad2)");
        chk_lock(LLAMA_ROPE_TYPE_NONE == -1 && LLAMA_ROPE_TYPE_NORM == 0 && LLAMA_ROPE_TYPE_NEOX == 2 &&
                 LLAMA_ROPE_TYPE_MROPE == 8 && LLAMA_ROPE_TYPE_VISION == 24 && LLAMA_ROPE_TYPE_IMROPE == 40,
                "llama_rope_type enum values drifted");
        chk_lock(LLAMA_ROPE_SCALING_TYPE_NONE == 0 && LLAMA_ROPE_SCALING_TYPE_LINEAR == 1 &&
                 LLAMA_ROPE_SCALING_TYPE_YARN == 2 && LLAMA_ROPE_SCALING_TYPE_LONGROPE == 3 &&
                 LLAMA_ROPE_SCALING_TYPE_MAX_VALUE == LLAMA_ROPE_SCALING_TYPE_LONGROPE,
                "llama_rope_scaling_type enum values drifted");
        chk_lock(llama_longrope_short_kind == 1 && llama_longrope_long_kind == 2,
                "LONGROPE short->long factor switch did not occur on llama (256->512)");
        n_assertions++;
        if (seen_gaps != expected_gaps) {
            n_stale_gaps++;
            LOG_ERR("GAP DRIFT: seen=%zu vs expected=%zu\n", seen_gaps.size(), expected_gaps.size());
        }
    }

    LOG("Rope Surface Audit (Axis 7): TierA=%zu children, TierB=%zu children, Total=%zu children\n",
            tier_a_children, tier_b_children, tier_a_children + tier_b_children);
    LOG("Totals: PASS=%zu, FAIL(expected)=%zu, FAIL(unexpected)=%zu, NA=%zu, NC=%zu, stale_gaps=%zu\n",
            n_pass, n_fail_exp, n_fail_unexp, n_na, n_nc, n_stale_gaps);
    for (size_t i = 0; i < NUM_RINVS; ++i) {
        LOG("  %-15s: PASS=%3zu  FAIL=%3zu  NA=%3zu  NC=%3zu\n", RINV_NAMES[i], ip[i], ifa[i], ina[i], inc[i]);
    }
    LOG("Tier A native (rope_type/scaling) combos:\n");
    for (const auto & kv : type_combo_counts) {
        LOG("  %s: %zu\n", kv.first.c_str(), kv.second);
    }
    LOG("Assertions=%zu, unexpected_fails=%zu, stale_gaps=%zu\n", n_assertions, n_fail_unexp, n_stale_gaps);

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return (n_fail_unexp == 0 && n_stale_gaps == 0) ? 0 : 1;
}


int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();

    bool req_graph_invariants = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--graph-invariants") == 0 || strcmp(argv[i], "--quant-surface") == 0 || strcmp(argv[i], "--rope-surface") == 0) {
            req_graph_invariants = true;
            break;
        }
    }
    if (req_graph_invariants && ggml_backend_reg_count() == 0) {
        std::error_code ec;
        std::filesystem::path exe_dir = std::filesystem::read_symlink("/proc/self/exe", ec).parent_path();
        if (ec || exe_dir.empty()) {
            exe_dir = std::filesystem::path(argv[0]).parent_path();
        }
        const std::filesystem::path cpu_so = exe_dir / "libggml-cpu.so";
        if (std::filesystem::exists(cpu_so, ec)) {
            ggml_backend_load(cpu_so.c_str());
        }
    }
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
    bool graph_invariants = false;
    bool template_surface = false;
    bool quant_surface = false;
    bool rope_surface = false;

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
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!template_surface_audit::add_rpc_devices(argv[++i])) {
                    return 1;
                }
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
        } else if (strcmp(argv[i], "--graph-invariants") == 0) {
            graph_invariants = true;
        } else if (strcmp(argv[i], "--template-surface") == 0) {
            template_surface = true;
        } else if (strcmp(argv[i], "--quant-surface") == 0) {
            quant_surface = true;
        } else if (strcmp(argv[i], "--rope-surface") == 0) {
            rope_surface = true;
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
        if (graph_invariants) {
            return test_graph_invariants(arch_filter, seed, stdev, verbosity);
        }
        if (template_surface) {
            return test_template_surface(arch_filter, verbosity);
        }
        if (quant_surface) {
            return test_quant_surface(arch_filter, seed, stdev, verbosity);
        }
        if (rope_surface) {
            return test_rope_surface(arch_filter, seed, stdev, verbosity);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);

        const int ret = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (ret == 0 && arch_matches(arch_filter, LLM_ARCH_LLAMA4) && target_backend == nullptr) {
            return test_llama4_rope_pattern(seed, stdev, verbosity);
        }
        return ret;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
