#if defined(ENABLE_ATEN) && defined(ENABLE_ILUVATAR_VENDOR_OPS)
#include "infinicore/adaptor/iluvatar_vendor_adaptor.hpp"
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"
#include "infinicore/graph/graph.hpp"

#if defined(ENABLE_ILUVATAR_API)
#define INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD() \
    infinicore::adaptor::set_aten_stream_to_infinicore()
#else
#define INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD() ((void)0)
#endif

#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace infinicore::adaptor::iluvatar_vendor {
namespace {

using fused_add_rms_norm_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, float);
using rotary_embedding_fn = void (*)(at::Tensor &, at::Tensor &, std::optional<at::Tensor>, int64_t, at::Tensor &, bool);
using dynamic_scaled_int8_quant_fn = void (*)(at::Tensor &, at::Tensor &, const at::Tensor &);
using concat_mla_q_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &);
using concat_and_cache_mla_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, const std::string &, at::Tensor &);
using concat_and_cache_mla_int8_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &);
using paged_attention_mla_fn = at::Tensor (*)(at::Tensor &, at::Tensor &, at::Tensor &, double, at::Tensor &, at::Tensor &, int64_t, bool, at::Tensor &);
using topk_softmax_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, const at::Tensor &, bool, std::optional<at::Tensor>);
using topk_sigmoid_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, const at::Tensor &, bool, std::optional<at::Tensor>);
using grouped_topk_fn = void (*)(at::Tensor &, at::Tensor &, const at::Tensor &, const std::optional<at::Tensor> &, int64_t, int64_t, std::string, bool);
using scaled_mm_w4a8_fn = void (*)(at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const std::optional<at::Tensor> &, bool);
using scaled_mm_w8a8_fn = scaled_mm_w4a8_fn;
using w4a8_group_gemm_fn = void (*)(at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const std::optional<at::Tensor> &, const std::optional<at::Tensor> &, bool, bool);
using w8a8_group_gemm_fn = void (*)(at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const std::optional<at::Tensor> &, const std::optional<at::Tensor> &, bool, bool);
using w16a16_group_gemm_fn = void (*)(at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const std::optional<at::Tensor> &, const std::optional<at::Tensor> &, bool, bool);
using argsort_bincount_with_inv_pos_fn = void (*)(const at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, int64_t);
using expand_moe_input_with_inv_pos_fn = void (*)(at::Tensor &, std::optional<at::Tensor>, const at::Tensor &, const at::Tensor &, int64_t, int64_t, int64_t);
using silu_and_mul_quant_fn = void (*)(at::Tensor &, std::optional<at::Tensor>, const at::Tensor &, int64_t);

// ixformer exports the W8A8 MoE ABI under ixformer::infer. These signatures
// intentionally remain separate from the legacy pyinfer ABI above.
using ixformer_index_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &,
                                   const std::optional<at::Tensor> &,
                                   const std::optional<at::Tensor> &,
                                   const std::optional<at::Tensor> &, int64_t, int64_t, int64_t);
using ixformer_expand_fn = void (*)(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                    const std::optional<at::Tensor> &,
                                    const std::optional<at::Tensor> &,
                                    const std::optional<at::Tensor> &, int64_t, int64_t,
                                    int64_t, int64_t, bool);
using ixformer_group_gemm_fn = void (*)(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &, std::string, int64_t, int64_t,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &);
using ixformer_group_gemv_fn = void (*)(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &, int64_t, int64_t, int64_t, int64_t);
using ixformer_silu_quant_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &,
                                        const std::optional<at::Tensor> &, std::string,
                                        const std::optional<at::Tensor> &, int64_t, int64_t, bool);
using ixformer_reduce_fn = void (*)(at::Tensor, at::Tensor,
                                    const std::optional<at::Tensor> &,
                                    const std::optional<at::Tensor> &,
                                    const std::optional<at::Tensor> &, double);

template <typename Fn>
class IluvatarVendorGraphOperator final : public graph::GraphOperator {
public:
    explicit IluvatarVendorGraphOperator(Fn fn) : fn_(std::move(fn)) {}

    void run() const override {
        fn_();
    }

private:
    mutable Fn fn_;
};

template <typename Fn>
void record_or_run(Fn &&fn) {
    if (context::isGraphRecording()) {
        using Op = IluvatarVendorGraphOperator<std::decay_t<Fn>>;
        context::addGraphOperator(std::make_shared<Op>(std::forward<Fn>(fn)));
    } else {
        fn();
    }
}

bool valid_expert_counts(const at::Tensor &counts, int64_t rows) {
    const auto n = counts.numel();
    if (!n) {
        return false;
    }
    // The op passes dense int32 host counts. Preserve ATen semantics for
    // other layouts, dtypes and lazy views passed directly to the adaptor.
    if (counts.scalar_type() != at::kInt || counts.layout() != at::kStrided
        || !counts.is_contiguous() || counts.is_neg() || counts._is_zerotensor()) {
        return counts.sum().item<int64_t>() == rows && counts.min().item<int32_t>() >= 0;
    }
    const auto *data = counts.const_data_ptr<int32_t>();
    for (int64_t i = 0; i < n; ++i) {
        if (data[i] < 0 || data[i] > rows) {
            return false;
        }
        rows -= data[i];
    }
    return rows == 0;
}

using moe_sum_vendor_fn = void (*)(at::Tensor &, const at::Tensor &, std::optional<at::Tensor>, std::optional<at::Tensor>, double, double);
using fused_indexer_postprocess_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, int64_t, bool, double, double);
using indexer_k_cache_fn = void (*)(const at::Tensor &, at::Tensor &, const at::Tensor &);
using indexer_k_quant_and_cache_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, int64_t, const std::string &);
using block_sparse_logits_fn = void (*)(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor &, int64_t, int64_t, int64_t);
using select_prefill_topk_fn = void (*)(const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor &);
using select_decode_topk_fn = void (*)(const at::Tensor &, const at::Tensor &, at::Tensor &);
using map_prefill_result = std::tuple<at::Tensor, std::optional<at::Tensor>>;
using map_prefill_indices_fn = map_prefill_result (*)(const at::Tensor &, const at::Tensor &, const at::Tensor &, int64_t, bool, std::optional<at::Tensor>, std::optional<at::Tensor>, bool, std::optional<at::Tensor>);
using map_decode_indices_fn = at::Tensor (*)(const at::Tensor &, const at::Tensor &, const at::Tensor &, int64_t, std::optional<at::Tensor>);
using sparse_flash_attn_fn = void (*)(at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, double);
using topk_indices_context_lens_fn = void (*)(at::Tensor &, const at::Tensor &);
using flash_mla_sparse_v2_fn = void (*)(at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, float, const std::optional<at::Tensor> &);

struct Symbols {
    void *handle = nullptr;
    fused_add_rms_norm_fn fused_add_rms_norm = nullptr;
    rotary_embedding_fn rotary_embedding = nullptr;
    dynamic_scaled_int8_quant_fn dynamic_scaled_int8_quant = nullptr;
    concat_mla_q_fn concat_mla_q = nullptr;
    concat_and_cache_mla_fn concat_and_cache_mla = nullptr;
    concat_and_cache_mla_int8_fn concat_and_cache_mla_int8 = nullptr;
    paged_attention_mla_fn paged_attention_mla = nullptr;
    topk_softmax_fn topk_softmax = nullptr;
    topk_sigmoid_fn topk_sigmoid = nullptr;
    grouped_topk_fn grouped_topk = nullptr;
    scaled_mm_w4a8_fn scaled_mm_w4a8 = nullptr;
    scaled_mm_w8a8_fn scaled_mm_w8a8 = nullptr;
    w4a8_group_gemm_fn w4a8_group_gemm = nullptr;
    w8a8_group_gemm_fn w8a8_group_gemm = nullptr;
    w16a16_group_gemm_fn w16a16_group_gemm = nullptr;
    argsort_bincount_with_inv_pos_fn argsort_bincount_with_inv_pos = nullptr;
    expand_moe_input_with_inv_pos_fn expand_moe_input_with_inv_pos = nullptr;
    silu_and_mul_quant_fn silu_and_mul_quant = nullptr;
    moe_sum_vendor_fn moe_sum_vendor = nullptr;
    fused_indexer_postprocess_fn fused_indexer_postprocess = nullptr;
    indexer_k_cache_fn indexer_k_cache = nullptr;
    indexer_k_quant_and_cache_fn indexer_k_quant_and_cache = nullptr;
    block_sparse_logits_fn block_sparse_logits = nullptr;
    select_prefill_topk_fn select_prefill_topk = nullptr;
    select_decode_topk_fn select_decode_topk = nullptr;
    map_prefill_indices_fn map_prefill_indices = nullptr;
    map_decode_indices_fn map_decode_indices = nullptr;
    sparse_flash_attn_fn sparse_flash_attn = nullptr;
    void *ix_handle = nullptr;
    std::string ixformer_error;
    ixformer_index_fn ixformer_index = nullptr;
    ixformer_expand_fn ixformer_expand = nullptr;
    ixformer_group_gemm_fn ixformer_group_gemm = nullptr;
    ixformer_group_gemv_fn ixformer_group_gemv = nullptr;
    ixformer_silu_quant_fn ixformer_silu_quant = nullptr;
    ixformer_reduce_fn ixformer_reduce = nullptr;
    topk_indices_context_lens_fn topk_indices_context_lens = nullptr;
    flash_mla_sparse_v2_fn flash_mla_sparse_v2 = nullptr;
    std::string error;
    std::string ix_error;
};

Symbols &symbols() {
    static Symbols syms;
    static std::once_flag once;
    std::call_once(once, []() {
#if defined(ENABLE_ILUVATAR_API)
        const char *env_path = std::getenv("INFINICORE_ILUVATAR_VENDOR_SO");
        const char *paths[] = {
            env_path,
            "/usr/local/lib/python3.12/site-packages/vllm_iluvatar/_C.cpython-312-x86_64-linux-gnu.so",
            "/usr/local/lib/python3.10/site-packages/vllm_iluvatar/_C.cpython-310-x86_64-linux-gnu.so",
        };

        for (const char *path : paths) {
            if (path == nullptr || path[0] == '\0') {
                continue;
            }
            void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!handle) {
                syms.error = dlerror();
                continue;
            }
            auto fused_fn = reinterpret_cast<fused_add_rms_norm_fn>(
                dlsym(handle, "_ZN7pyinfer4perf18fused_add_rms_normERN2at6TensorES3_S3_f"));
            auto rotary_embedding_fn_ptr = reinterpret_cast<rotary_embedding_fn>(
                dlsym(handle, "_ZN7pyinfer4perf16rotary_embeddingERN2at6TensorES3_St8optionalIS2_ElS3_b"));
            auto quant_fn = reinterpret_cast<dynamic_scaled_int8_quant_fn>(
                dlsym(handle, "_ZN7pyinfer4perf25dynamic_scaled_int8_quantERN2at6TensorES3_RKS2_"));
            auto concat_mla_q_fn_ptr = reinterpret_cast<concat_mla_q_fn>(
                dlsym(handle, "_ZN7pyinfer4perf12concat_mla_qERN2at6TensorES3_S3_"));
            auto concat_and_cache_mla_fn_ptr = reinterpret_cast<concat_and_cache_mla_fn>(
                dlsym(handle, "_ZN7pyinfer4perf20concat_and_cache_mlaERN2at6TensorES3_S3_S3_RKSsS3_"));
            auto concat_and_cache_mla_int8_fn_ptr = reinterpret_cast<concat_and_cache_mla_int8_fn>(
                dlsym(handle, "_ZN7pyinfer4perf25concat_and_cache_mla_int8ERN2at6TensorES3_S3_S3_S3_S3_S3_"));
            auto paged_attention_mla_fn_ptr = reinterpret_cast<paged_attention_mla_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer24vllm_paged_attention_mlaERN2at6TensorES3_S3_dS3_S3_lbS3_"));
            auto topk_softmax_fn_ptr = reinterpret_cast<topk_softmax_fn>(
                dlsym(handle, "_ZN7pyinfer4perf12topk_softmaxERN2at6TensorES3_S3_RKS2_bSt8optionalIS2_E"));
            auto topk_sigmoid_fn_ptr = reinterpret_cast<topk_sigmoid_fn>(
                dlsym(handle, "_ZN7pyinfer4perf12topk_sigmoidERN2at6TensorES3_S3_RKS2_bSt8optionalIS2_E"));
            auto grouped_topk_fn_ptr = reinterpret_cast<grouped_topk_fn>(
                dlsym(handle, "_ZN7pyinfer4perf16moe_grouped_topkERN2at6TensorES3_RKS2_RKSt8optionalIS2_EllSsb"));
            auto scaled_mm_w4a8_fn_ptr = reinterpret_cast<scaled_mm_w4a8_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer14scaled_mm_w4a8ERN2at6TensorERKS2_S5_S5_S5_RKSt8optionalIS2_Eb"));
            auto scaled_mm_w8a8_fn_ptr = reinterpret_cast<scaled_mm_w8a8_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer9scaled_mmERN2at6TensorERKS2_S5_S5_S5_RKSt8optionalIS2_Eb"));
            auto w4a8_group_gemm_fn_ptr = reinterpret_cast<w4a8_group_gemm_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer15w4a8_group_gemmERN2at6TensorERKS2_S5_S5_S5_S5_RKSt8optionalIS2_ES9_bb"));
            auto w8a8_group_gemm_fn_ptr = reinterpret_cast<w8a8_group_gemm_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer15w8a8_group_gemmERN2at6TensorERKS2_S5_S5_S5_S5_RKSt8optionalIS2_ES9_bb"));
            auto w16a16_group_gemm_fn_ptr = reinterpret_cast<w16a16_group_gemm_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer17w16a16_group_gemmERN2at6TensorERKS2_S5_S5_RKSt8optionalIS2_ES9_bb"));
            auto argsort_bincount_with_inv_pos_fn_ptr = reinterpret_cast<argsort_bincount_with_inv_pos_fn>(
                dlsym(handle, "_ZN7pyinfer4perf29argsort_bincount_with_inv_posERKN2at6TensorERS2_S5_S5_l"));
            auto expand_moe_input_with_inv_pos_fn_ptr = reinterpret_cast<expand_moe_input_with_inv_pos_fn>(
                dlsym(handle, "_ZN7pyinfer4perf29expand_moe_input_with_inv_posERN2at6TensorESt8optionalIS2_ERKS2_S7_lll"));
            auto silu_and_mul_quant_fn_ptr = reinterpret_cast<silu_and_mul_quant_fn>(
                dlsym(handle, "_ZN7pyinfer4perf18silu_and_mul_quantERN2at6TensorESt8optionalIS2_ERKS2_l"));
            auto moe_sum_vendor_fn_ptr = reinterpret_cast<moe_sum_vendor_fn>(
                dlsym(handle, "_ZN7pyinfer4perf7moe_sumERN2at6TensorERKS2_St8optionalIS2_ES7_dd"));
            auto fused_indexer_postprocess_fn_ptr = reinterpret_cast<fused_indexer_postprocess_fn>(
                dlsym(handle, "_ZN7pyinfer4perf37fused_deepseek_v2_indexer_postprocessERN2at6TensorES3_S3_S3_RKS2_S5_S5_S5_S5_S5_S5_lbdd"));
            auto indexer_k_cache_fn_ptr = reinterpret_cast<indexer_k_cache_fn>(
                dlsym(handle, "_ZN7pyinfer4perf15indexer_k_cacheERKN2at6TensorERS2_S4_"));
            auto indexer_k_quant_and_cache_fn_ptr = reinterpret_cast<indexer_k_quant_and_cache_fn>(
                dlsym(handle, "_ZN7pyinfer4perf25indexer_k_quant_and_cacheERN2at6TensorES3_S3_lRKSs"));
            auto block_sparse_logits_fn_ptr = reinterpret_cast<block_sparse_logits_fn>(
                dlsym(handle, "_ZN7pyinfer4perf31compute_block_sparse_mqa_logitsERKN2at6TensorES4_S4_S4_S4_S4_RS2_lll"));
            auto select_prefill_topk_fn_ptr = reinterpret_cast<select_prefill_topk_fn>(
                dlsym(handle, "_ZN7pyinfer4perf33select_prefill_topk_block_indicesERKN2at6TensorES4_S4_RS2_"));
            auto select_decode_topk_fn_ptr = reinterpret_cast<select_decode_topk_fn>(
                dlsym(handle, "_ZN7pyinfer4perf32select_decode_topk_block_indicesERKN2at6TensorES4_RS2_"));
            auto map_prefill_indices_fn_ptr = reinterpret_cast<map_prefill_indices_fn>(
                dlsym(handle, "_ZN7pyinfer4perf50map_prefill_request_block_indices_to_global_blocksERKN2at6TensorES4_S4_lbSt8optionalIS2_ES6_bS6_"));
            auto map_decode_indices_fn_ptr = reinterpret_cast<map_decode_indices_fn>(
                dlsym(handle, "_ZN7pyinfer4perf49map_decode_request_block_indices_to_global_blocksERKN2at6TensorES4_S4_lSt8optionalIS2_E"));
            auto sparse_flash_attn_fn_ptr = reinterpret_cast<sparse_flash_attn_fn>(
                dlsym(handle, "_ZN7pyinfer7cuinfer17sparse_flash_attnERN2at6TensorERKS2_S5_S5_d"));
            if (!fused_fn && !rotary_embedding_fn_ptr && !quant_fn && !concat_mla_q_fn_ptr && !concat_and_cache_mla_fn_ptr && !concat_and_cache_mla_int8_fn_ptr && !paged_attention_mla_fn_ptr && !topk_softmax_fn_ptr && !topk_sigmoid_fn_ptr && !grouped_topk_fn_ptr && !scaled_mm_w4a8_fn_ptr && !scaled_mm_w8a8_fn_ptr && !w4a8_group_gemm_fn_ptr && !w8a8_group_gemm_fn_ptr && !w16a16_group_gemm_fn_ptr && !argsort_bincount_with_inv_pos_fn_ptr && !expand_moe_input_with_inv_pos_fn_ptr && !silu_and_mul_quant_fn_ptr && !moe_sum_vendor_fn_ptr) {
                syms.error = dlerror();
                dlclose(handle);
                continue;
            }
            syms.handle = handle;
            syms.fused_add_rms_norm = fused_fn;
            syms.rotary_embedding = rotary_embedding_fn_ptr;
            syms.dynamic_scaled_int8_quant = quant_fn;
            syms.concat_mla_q = concat_mla_q_fn_ptr;
            syms.concat_and_cache_mla = concat_and_cache_mla_fn_ptr;
            syms.concat_and_cache_mla_int8 = concat_and_cache_mla_int8_fn_ptr;
            syms.paged_attention_mla = paged_attention_mla_fn_ptr;
            syms.topk_softmax = topk_softmax_fn_ptr;
            syms.topk_sigmoid = topk_sigmoid_fn_ptr;
            syms.grouped_topk = grouped_topk_fn_ptr;
            syms.scaled_mm_w4a8 = scaled_mm_w4a8_fn_ptr;
            syms.scaled_mm_w8a8 = scaled_mm_w8a8_fn_ptr;
            syms.w4a8_group_gemm = w4a8_group_gemm_fn_ptr;
            syms.w8a8_group_gemm = w8a8_group_gemm_fn_ptr;
            syms.w16a16_group_gemm = w16a16_group_gemm_fn_ptr;
            syms.argsort_bincount_with_inv_pos = argsort_bincount_with_inv_pos_fn_ptr;
            syms.expand_moe_input_with_inv_pos = expand_moe_input_with_inv_pos_fn_ptr;
            syms.silu_and_mul_quant = silu_and_mul_quant_fn_ptr;
            syms.moe_sum_vendor = moe_sum_vendor_fn_ptr;
            syms.fused_indexer_postprocess = fused_indexer_postprocess_fn_ptr;
            syms.indexer_k_cache = indexer_k_cache_fn_ptr;
            syms.indexer_k_quant_and_cache = indexer_k_quant_and_cache_fn_ptr;
            syms.block_sparse_logits = block_sparse_logits_fn_ptr;
            syms.select_prefill_topk = select_prefill_topk_fn_ptr;
            syms.select_decode_topk = select_decode_topk_fn_ptr;
            syms.map_prefill_indices = map_prefill_indices_fn_ptr;
            syms.map_decode_indices = map_decode_indices_fn_ptr;
            syms.sparse_flash_attn = sparse_flash_attn_fn_ptr;
            syms.error.clear();
            break;
        }
        if (!syms.handle && syms.error.empty()) {
            syms.error = "Iluvatar vendor extension not found";
        }

        // Current CoreX images expose the required MoE kernels from ixformer.
        // Keep this independent from the legacy vllm _C/pyinfer probe above.
        // The "Ss" symbols below pass libstdc++ ABI 0 strings by value.
        // dlsym alone cannot verify that our caller uses the same layout.
#if !defined(_GLIBCXX_USE_CXX11_ABI) || _GLIBCXX_USE_CXX11_ABI != 0
        syms.ixformer_error = "ixformer MoE requires libstdc++ C++11 ABI 0";
#else
        const char *ixformer_env_path = std::getenv("INFINICORE_IXFORMER_SO");
        const char *ixformer_paths[] = {
            ixformer_env_path,
            "libixformer.so",
        };
        for (const char *path : ixformer_paths) {
            if (path == nullptr || path[0] == '\0') {
                continue;
            }
            void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!handle) {
                syms.ixformer_error = dlerror();
                continue;
            }
            auto index_fn = reinterpret_cast<ixformer_index_fn>(dlsym(
                handle, "_ZN8ixformer5infer27moe_compute_token_index_apiERN2at6TensorES3_S3_S3_RKSt8optionalIS2_ES7_S7_lll"));
            auto expand_fn = reinterpret_cast<ixformer_expand_fn>(dlsym(
                handle, "_ZN8ixformer5infer36moe_expand_input_dynamic_scaled_int8EN2at6TensorES2_S2_S2_RKSt8optionalIS2_ES6_S6_llllb"));
            auto group_gemm_fn = reinterpret_cast<ixformer_group_gemm_fn>(dlsym(
                handle, "_ZN8ixformer5infer19moe_w8a8_group_gemmEN2at6TensorES2_S2_S2_S2_S2_RKSt8optionalIS2_ES6_SsllS6_S6_"));
            auto group_gemv_fn = reinterpret_cast<ixformer_group_gemv_fn>(dlsym(
                handle, "_ZN8ixformer5infer19moe_w8a8_group_gemvEN2at6TensorES2_S2_S2_S2_S2_RKSt8optionalIS2_ES6_S6_S6_S6_llll"));
            auto silu_fn = reinterpret_cast<ixformer_silu_quant_fn>(dlsym(
                handle, "_ZN8ixformer5infer30activation_dynamic_scaled_int8ERN2at6TensorES3_S3_RKSt8optionalIS2_ES7_S7_SsS7_llb"));
            auto reduce_fn = reinterpret_cast<ixformer_reduce_fn>(dlsym(
                handle, "_ZN8ixformer5infer21moe_output_reduce_sumEN2at6TensorES2_RKSt8optionalIS2_ES6_S6_d"));
            if (!index_fn || !expand_fn || !group_gemm_fn || !group_gemv_fn || !silu_fn || !reduce_fn) {
                syms.ixformer_error = "incomplete ixformer MoE ABI";
                dlclose(handle);
                continue;
            }
            // Keep the provider loaded while its function pointers are registered.
            syms.ixformer_error.clear();
            syms.ixformer_index = index_fn;
            syms.ixformer_expand = expand_fn;
            syms.ixformer_group_gemm = group_gemm_fn;
            syms.ixformer_group_gemv = group_gemv_fn;
            syms.ixformer_silu_quant = silu_fn;
            syms.ixformer_reduce = reduce_fn;
            break;
        }
#endif

        const char *ix_env_path = std::getenv("INFINICORE_IXTRITURBO_OPS_SO");
        const char *ix_paths[] = {
            ix_env_path,
            "/usr/local/corex-4.5.0.20260619/lib64/python3/dist-packages/ixtriturbo/_C/ops.cpython-312-x86_64-linux-gnu.so",
        };
        for (const char *path : ix_paths) {
            if (path == nullptr || path[0] == '\0') {
                continue;
            }
            void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!handle) {
                syms.ix_error = dlerror();
                continue;
            }
            auto lens_fn = reinterpret_cast<topk_indices_context_lens_fn>(
                dlsym(handle, "_ZN7pyinfer4perf25topk_indices_context_lensERN2at6TensorERKS2_"));
            auto sparse_v2_fn = reinterpret_cast<flash_mla_sparse_v2_fn>(
                dlsym(handle, "_ZN7pyinfer4perf19flash_mla_sparse_v2ERN2at6TensorES3_S3_S3_S3_fRKSt8optionalIS2_E"));
            if (!lens_fn || !sparse_v2_fn) {
                const char *error = dlerror();
                syms.ix_error = error ? error : "ixtriturbo sparse MLA symbols not found";
                dlclose(handle);
                continue;
            }
            syms.ix_handle = handle;
            syms.topk_indices_context_lens = lens_fn;
            syms.flash_mla_sparse_v2 = sparse_v2_fn;
            syms.ix_error.clear();
            break;
        }
        if (!syms.ix_handle && syms.ix_error.empty()) {
            syms.ix_error = "ixtriturbo ops extension not found";
        }
#else
        syms.error = "InfiniCore was not built with ENABLE_ILUVATAR_API";
#endif
    });
    return syms;
}

} // namespace

bool available() {
    return symbols().fused_add_rms_norm != nullptr;
}

bool rotary_embedding_available() {
    return symbols().rotary_embedding != nullptr;
}

bool dynamic_scaled_int8_quant_available() {
    return symbols().dynamic_scaled_int8_quant != nullptr;
}

bool concat_mla_q_available() {
    return symbols().concat_mla_q != nullptr;
}

bool concat_and_cache_mla_available() {
    return symbols().concat_and_cache_mla != nullptr;
}

bool concat_and_cache_mla_int8_available() {
    return symbols().concat_and_cache_mla_int8 != nullptr;
}

bool paged_attention_mla_available() {
    return symbols().paged_attention_mla != nullptr;
}

bool topk_softmax_available() {
    return symbols().topk_softmax != nullptr;
}

bool topk_sigmoid_available() {
    return symbols().topk_sigmoid != nullptr;
}

bool grouped_topk_available() {
    return symbols().grouped_topk != nullptr;
}

bool scaled_mm_w4a8_available() {
    return symbols().scaled_mm_w4a8 != nullptr;
}

bool scaled_mm_w8a8_available() {
    return symbols().scaled_mm_w8a8 != nullptr;
}

bool w4a8_group_gemm_available() {
    return symbols().w4a8_group_gemm != nullptr;
}

bool w8a8_group_gemm_available() {
    const auto &syms = symbols();
    return syms.w8a8_group_gemm != nullptr || syms.ixformer_group_gemm != nullptr;
}

bool w16a16_group_gemm_available() {
    return symbols().w16a16_group_gemm != nullptr;
}

bool argsort_bincount_with_inv_pos_available() {
    const auto &syms = symbols();
    return syms.argsort_bincount_with_inv_pos != nullptr || syms.ixformer_index != nullptr;
}

bool expand_moe_input_with_inv_pos_available() {
    const auto &syms = symbols();
    return syms.expand_moe_input_with_inv_pos != nullptr || syms.ixformer_expand != nullptr;
}

bool silu_and_mul_quant_available() {
    const auto &syms = symbols();
    return syms.silu_and_mul_quant != nullptr || syms.ixformer_silu_quant != nullptr;
}

bool moe_sum_vendor_available() {
    const auto &syms = symbols();
    return syms.moe_sum_vendor != nullptr || syms.ixformer_reduce != nullptr;
}

bool fused_deepseek_v2_indexer_postprocess_available() { return symbols().fused_indexer_postprocess != nullptr; }
bool indexer_k_cache_available() { return symbols().indexer_k_cache != nullptr; }
bool indexer_k_quant_and_cache_available() { return symbols().indexer_k_quant_and_cache != nullptr; }
bool compute_block_sparse_mqa_logits_available() { return symbols().block_sparse_logits != nullptr; }
bool select_prefill_topk_block_indices_available() { return symbols().select_prefill_topk != nullptr; }
bool select_decode_topk_block_indices_available() { return symbols().select_decode_topk != nullptr; }
bool map_prefill_request_block_indices_available() { return symbols().map_prefill_indices != nullptr; }
bool map_decode_request_block_indices_available() { return symbols().map_decode_indices != nullptr; }
bool sparse_flash_mla_available() { return symbols().flash_mla_sparse_v2 != nullptr || symbols().sparse_flash_attn != nullptr; }
bool topk_indices_context_lens_available() { return symbols().topk_indices_context_lens != nullptr; }

void fused_add_rms_norm(at::Tensor &input, at::Tensor &residual, at::Tensor &weight, float epsilon) {
    auto &syms = symbols();
    if (!syms.fused_add_rms_norm) {
        throw std::runtime_error("Iluvatar vendor extension fused_add_rms_norm unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.fused_add_rms_norm(input, residual, weight, epsilon);
    });
}

void rotary_embedding(at::Tensor &positions,
                      at::Tensor &query,
                      std::optional<at::Tensor> key,
                      int64_t head_size,
                      at::Tensor &cos_sin_cache,
                      bool is_neox) {
    auto &syms = symbols();
    if (!syms.rotary_embedding) {
        throw std::runtime_error("Iluvatar vendor extension rotary_embedding unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox);
    });
}

void dynamic_scaled_int8_quant(at::Tensor &output, at::Tensor &input_scales, const at::Tensor &input) {
    auto &syms = symbols();
    if (!syms.dynamic_scaled_int8_quant) {
        throw std::runtime_error("Iluvatar vendor extension dynamic_scaled_int8_quant unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.dynamic_scaled_int8_quant(output, input_scales, input);
    });
}

void concat_mla_q(at::Tensor &ql_nope, at::Tensor &q_pe, at::Tensor &q_out) {
    auto &syms = symbols();
    if (!syms.concat_mla_q) {
        throw std::runtime_error("Iluvatar vendor extension concat_mla_q unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.concat_mla_q(ql_nope, q_pe, q_out);
    });
}

void concat_and_cache_mla(at::Tensor &kv_c, at::Tensor &k_pe, at::Tensor &kv_cache, at::Tensor &slot_mapping, const std::string &kv_cache_dtype, at::Tensor &scale) {
    auto &syms = symbols();
    if (!syms.concat_and_cache_mla) {
        throw std::runtime_error("Iluvatar vendor extension concat_and_cache_mla unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale);
    });
}

void concat_and_cache_mla_int8(at::Tensor &kv_c_int8, at::Tensor &kv_c_scale, at::Tensor &k_pe_int8, at::Tensor &k_pe_scale, at::Tensor &kv_cache, at::Tensor &kv_cache_scale, at::Tensor &slot_mapping) {
    auto &syms = symbols();
    if (!syms.concat_and_cache_mla_int8) {
        throw std::runtime_error("Iluvatar vendor extension concat_and_cache_mla_int8 unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.concat_and_cache_mla_int8(kv_c_int8, kv_c_scale, k_pe_int8, k_pe_scale, kv_cache, kv_cache_scale, slot_mapping);
    });
}

void paged_attention_mla(at::Tensor &output,
                         at::Tensor &query,
                         at::Tensor &kv_cache,
                         double scale,
                         at::Tensor &block_tables,
                         at::Tensor &context_lens,
                         int64_t max_context_len,
                         bool use_cuda_graph,
                         at::Tensor &softmax_lse) {
    auto &syms = symbols();
    if (!syms.paged_attention_mla) {
        throw std::runtime_error("Iluvatar vendor extension paged_attention_mla unavailable: " + syms.error);
    }
    const bool graph_recording = context::isGraphRecording();
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.paged_attention_mla(
            output, query, kv_cache, scale, block_tables, context_lens, max_context_len, (use_cuda_graph || graph_recording), softmax_lse);
    });
}

void topk_softmax(at::Tensor &topk_weights, at::Tensor &topk_ids, at::Tensor &token_expert_indices, const at::Tensor &gating_output, bool renormalize, std::optional<at::Tensor> correction_bias) {
    auto &syms = symbols();
    if (!syms.topk_softmax) {
        throw std::runtime_error("Iluvatar vendor extension topk_softmax unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize, correction_bias);
    });
}

void topk_sigmoid(at::Tensor &topk_weights, at::Tensor &topk_ids, at::Tensor &token_expert_indices, const at::Tensor &gating_output, bool renormalize, std::optional<at::Tensor> correction_bias) {
    auto &syms = symbols();
    if (!syms.topk_sigmoid) {
        throw std::runtime_error("Iluvatar vendor extension topk_sigmoid unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.topk_sigmoid(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize, correction_bias);
    });
}

void grouped_topk(at::Tensor &topk_weights, at::Tensor &topk_ids, const at::Tensor &scores, std::optional<at::Tensor> bias, int64_t num_expert_group, int64_t topk_group, const std::string &scoring_func, bool renormalize) {
    auto &syms = symbols();
    if (!syms.grouped_topk) {
        throw std::runtime_error("Iluvatar vendor extension grouped_topk unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.grouped_topk(topk_weights, topk_ids, scores, bias, num_expert_group, topk_group, scoring_func, renormalize);
    });
}

void scaled_mm_w4a8(at::Tensor &out, const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scales, const at::Tensor &b_scales, std::optional<at::Tensor> bias, bool trans_weight) {
    auto &syms = symbols();
    if (!syms.scaled_mm_w4a8) {
        throw std::runtime_error("Iluvatar vendor extension scaled_mm_w4a8 unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.scaled_mm_w4a8(out, a, b, a_scales, b_scales, bias, trans_weight);
    });
}

void scaled_mm_w8a8(at::Tensor &out, const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scales, const at::Tensor &b_scales, std::optional<at::Tensor> bias, bool trans_weight) {
    auto &syms = symbols();
    if (!syms.scaled_mm_w8a8) {
        throw std::runtime_error("Iluvatar vendor extension scaled_mm W8A8 unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.scaled_mm_w8a8(out, a, b, a_scales, b_scales, bias, trans_weight);
    });
}

void w4a8_group_gemm(at::Tensor &out, const at::Tensor &input, const at::Tensor &weight, const at::Tensor &input_scale, const at::Tensor &weight_scale, const at::Tensor &tokens_per_experts, std::optional<at::Tensor> sorted_token_ids, std::optional<at::Tensor> bias, bool trans_weight, bool is_decode) {
    auto &syms = symbols();
    if (!syms.w4a8_group_gemm) {
        throw std::runtime_error("Iluvatar vendor extension w4a8_group_gemm unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.w4a8_group_gemm(out, input, weight, input_scale, weight_scale, tokens_per_experts, sorted_token_ids, bias, trans_weight, is_decode);
    });
}

void w8a8_group_gemm(at::Tensor &out, const at::Tensor &input, const at::Tensor &weight, const at::Tensor &input_scale, const at::Tensor &weight_scale, const at::Tensor &tokens_per_experts, std::optional<at::Tensor> sorted_token_ids, std::optional<at::Tensor> bias, bool trans_weight, bool is_decode) {
    auto &syms = symbols();
    if ((!trans_weight || is_decode || !syms.w8a8_group_gemm) && !syms.ixformer_group_gemm) {
        throw std::runtime_error("W8A8 layout requires ixformer: " + syms.ixformer_error);
    }
    if (is_decode && (trans_weight || tokens_per_experts.is_cpu())) {
        throw std::runtime_error("ixformer W8A8 decode requires NN weights and device counts");
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        if (trans_weight && !is_decode && run_syms.w8a8_group_gemm) {
            run_syms.w8a8_group_gemm(out, input, weight, input_scale, weight_scale, tokens_per_experts, sorted_token_ids, bias, trans_weight, is_decode);
            return;
        }
        if (sorted_token_ids && sorted_token_ids->device() != input.device()) {
            throw std::runtime_error("ixformer requires device-local sorted indices");
        }
        auto xs = input_scale.squeeze(-1);
        auto ws = weight_scale.squeeze(-1);
        if (is_decode) {
            const std::optional<at::Tensor> empty;
            run_syms.ixformer_group_gemv(
                out, input, weight, xs, ws, tokens_per_experts,
                empty, empty, sorted_token_ids, bias, empty, 0, -1, 0, out.size(0));
            return;
        }
        const std::optional<at::Tensor> empty;
        // Only the prefill GEMM takes host counts. GEMV stays on device.
        const auto counts = tokens_per_experts.cpu();
        if (!valid_expert_counts(counts, out.size(0))) {
            throw std::invalid_argument("ixformer expert counts must partition the input rows");
        }
        run_syms.ixformer_group_gemm(
            out, input, weight, xs, ws, counts,
            sorted_token_ids, bias, trans_weight ? std::string("TN") : std::string("NN"),
            0, out.size(0), empty, empty);
    });
}

void w16a16_group_gemm(at::Tensor &out, const at::Tensor &input, const at::Tensor &weight, const at::Tensor &tokens_per_experts, std::optional<at::Tensor> sorted_token_ids, std::optional<at::Tensor> bias, bool trans_weight, bool is_decode) {
    auto &syms = symbols();
    if (!syms.w16a16_group_gemm) {
        throw std::runtime_error("Iluvatar vendor extension w16a16_group_gemm unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        run_syms.w16a16_group_gemm(out, input, weight, tokens_per_experts, sorted_token_ids, bias, trans_weight, is_decode);
    });
}

void argsort_bincount_with_inv_pos(const at::Tensor &topk_ids, at::Tensor &tokens_per_experts, at::Tensor &sorted_indices, at::Tensor &inv_pos, int64_t num_experts) {
    auto &syms = symbols();
    if (!syms.argsort_bincount_with_inv_pos && !syms.ixformer_index) {
        throw std::runtime_error("Iluvatar MoE routing extension unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        if (run_syms.argsort_bincount_with_inv_pos) {
            run_syms.argsort_bincount_with_inv_pos(topk_ids, tokens_per_experts, sorted_indices, inv_pos, num_experts);
            return;
        }
        const std::optional<at::Tensor> empty;
        auto ids = topk_ids;
        run_syms.ixformer_index(ids, inv_pos, sorted_indices,
                                tokens_per_experts, empty, empty, empty,
                                0, num_experts, num_experts);
    });
}

void expand_moe_input_with_inv_pos(at::Tensor &expand_states, std::optional<at::Tensor> expand_scales, const at::Tensor &hidden_states, const at::Tensor &inv_pos, int64_t top_k, int64_t group_size, int64_t format) {
    auto &syms = symbols();
    if (!syms.expand_moe_input_with_inv_pos && !syms.ixformer_expand) {
        throw std::runtime_error("Iluvatar MoE input expansion extension unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        if (run_syms.expand_moe_input_with_inv_pos) {
            run_syms.expand_moe_input_with_inv_pos(expand_states, expand_scales, hidden_states, inv_pos, top_k, group_size, format);
            return;
        }
        if (format != 1 || !expand_scales || !expand_scales->defined()) {
            throw std::runtime_error("ixformer dynamic expansion requires format=1 and an output scale tensor");
        }
        const std::optional<at::Tensor> empty;
        // CoreX uses src_to_dst when supplied. The required dst_to_src
        // argument is unused in this mode, so reuse the index storage.
        run_syms.ixformer_expand(
            expand_states, expand_scales->squeeze(-1), hidden_states, inv_pos, inv_pos, empty, empty,
            expand_states.size(0), top_k, 0, expand_states.size(1) - hidden_states.size(1), false);
    });
}

void silu_and_mul_quant(at::Tensor &output, std::optional<at::Tensor> output_scale, const at::Tensor &input, int64_t format) {
    auto &syms = symbols();
    if (!syms.silu_and_mul_quant && !syms.ixformer_silu_quant) {
        throw std::runtime_error("Iluvatar SiLU quant extension unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        if (run_syms.silu_and_mul_quant) {
            run_syms.silu_and_mul_quant(output, output_scale, input, format);
            return;
        }
        if (format != 1 || !output_scale) {
            throw std::runtime_error("ixformer SiLU quant requires an output scale tensor");
        }
        auto x = input;
        auto scales = output_scale->squeeze(-1);
        run_syms.ixformer_silu_quant(output, scales, x, std::nullopt, std::nullopt, std::nullopt,
                                     "swiglu", std::nullopt, 0, 0, false);
    });
}

void moe_sum_vendor(at::Tensor &output, const at::Tensor &input, std::optional<at::Tensor> topk_weights, std::optional<at::Tensor> extra_residual, double routed_scale, double residual_scale) {
    auto &syms = symbols();
    if (!syms.moe_sum_vendor && !syms.ixformer_reduce) {
        throw std::runtime_error("Iluvatar MoE reduction extension unavailable: " + syms.error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        if (run_syms.moe_sum_vendor) {
            run_syms.moe_sum_vendor(output, input, topk_weights, extra_residual, routed_scale, residual_scale);
            return;
        }
        if (extra_residual && residual_scale != 1.0) {
            throw std::runtime_error("ixformer requires unit residual scale");
        }
        run_syms.ixformer_reduce(output, input, topk_weights, std::nullopt, extra_residual, routed_scale);
    });
}

void fused_deepseek_v2_indexer_postprocess(at::Tensor &q_out, at::Tensor &k_out, at::Tensor &weights_out, at::Tensor &kv_cache, const at::Tensor &slot_mapping, const at::Tensor &q, const at::Tensor &kw, const at::Tensor &norm_weight, const at::Tensor &norm_bias, const at::Tensor &positions, const at::Tensor &cos_sin_cache, int64_t num_cache_tokens, bool is_neox, double eps, double weights_scale) {
    if (!symbols().fused_indexer_postprocess) {
        throw std::runtime_error("Iluvatar vendor extension fused indexer postprocess unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().fused_indexer_postprocess(q_out, k_out, weights_out, kv_cache, slot_mapping, q, kw, norm_weight, norm_bias, positions, cos_sin_cache, num_cache_tokens, is_neox, eps, weights_scale); });
}

void indexer_k_cache(const at::Tensor &k, at::Tensor &kv_cache, const at::Tensor &slot_mapping) {
    if (!symbols().indexer_k_cache) {
        throw std::runtime_error("Iluvatar vendor extension indexer_k_cache unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().indexer_k_cache(k, kv_cache, slot_mapping); });
}

void indexer_k_quant_and_cache(at::Tensor &k, at::Tensor &kv_cache, at::Tensor &slot_mapping, int64_t quant_block_size, const std::string &scale_fmt) {
    if (!symbols().indexer_k_quant_and_cache) {
        throw std::runtime_error("Iluvatar vendor extension indexer_k_quant_and_cache unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().indexer_k_quant_and_cache(k, kv_cache, slot_mapping, quant_block_size, scale_fmt); });
}

void compute_block_sparse_mqa_logits(const at::Tensor &q, const at::Tensor &kv_cache, const at::Tensor &cu_seqlens_q, const at::Tensor &cu_seqlens_kv, const at::Tensor &block_table, const at::Tensor &weights, at::Tensor &logits, int64_t max_q_len, int64_t max_kv_len, int64_t max_context_len) {
    if (!symbols().block_sparse_logits) {
        throw std::runtime_error("Iluvatar vendor extension block sparse logits unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().block_sparse_logits(q, kv_cache, cu_seqlens_q, cu_seqlens_kv, block_table, weights, logits, max_q_len, max_kv_len, max_context_len); });
}

void select_prefill_topk_block_indices(const at::Tensor &logits, const at::Tensor &cu_seqlen_ks, const at::Tensor &cu_seqlen_ke, at::Tensor &topk_indices) {
    if (!symbols().select_prefill_topk) {
        throw std::runtime_error("Iluvatar vendor extension prefill topk unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().select_prefill_topk(logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices); });
}

void select_decode_topk_block_indices(const at::Tensor &logits, const at::Tensor &seq_lens, at::Tensor &topk_indices) {
    if (!symbols().select_decode_topk) {
        throw std::runtime_error("Iluvatar vendor extension decode topk unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().select_decode_topk(logits, seq_lens, topk_indices); });
}

void map_prefill_request_block_indices(at::Tensor &output, const at::Tensor &req_id, const at::Tensor &block_table, const at::Tensor &token_indices, int64_t block_size, bool has_prefill_workspace, std::optional<at::Tensor> prefill_workspace_request_ids, std::optional<at::Tensor> prefill_workspace_starts) {
    if (!symbols().map_prefill_indices) {
        throw std::runtime_error("Iluvatar vendor extension prefill index mapping unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); (void)symbols().map_prefill_indices(req_id, block_table, token_indices, block_size, has_prefill_workspace, prefill_workspace_request_ids, prefill_workspace_starts, false, output); });
}

void map_decode_request_block_indices(at::Tensor &output, const at::Tensor &req_id, const at::Tensor &block_table, const at::Tensor &token_indices, int64_t block_size) {
    if (!symbols().map_decode_indices) {
        throw std::runtime_error("Iluvatar vendor extension decode index mapping unavailable: " + symbols().error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); (void)symbols().map_decode_indices(req_id, block_table, token_indices, block_size, output); });
}

void topk_indices_context_lens(at::Tensor &topk_lens, const at::Tensor &indices) {
    if (!symbols().topk_indices_context_lens) {
        throw std::runtime_error("ixtriturbo topk_indices_context_lens unavailable: " + symbols().ix_error);
    }
    record_or_run([=]() mutable { INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD(); symbols().topk_indices_context_lens(topk_lens, indices); });
}

void sparse_flash_mla(at::Tensor &output, at::Tensor &query, at::Tensor &kv_cache, at::Tensor &indices, at::Tensor &topk_lens, float scale, std::optional<at::Tensor> attn_sink) {
    auto &syms = symbols();
    if (!syms.flash_mla_sparse_v2 && !syms.sparse_flash_attn) {
        throw std::runtime_error("Iluvatar sparse FlashMLA unavailable: " + syms.error + "; " + syms.ix_error);
    }
    record_or_run([=]() mutable {
        INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD();
        auto &run_syms = symbols();
        if (run_syms.flash_mla_sparse_v2) {
            run_syms.flash_mla_sparse_v2(output, query, kv_cache, indices, topk_lens, scale, attn_sink);
        } else {
            run_syms.sparse_flash_attn(output, query, kv_cache, indices, scale);
        }
    });
}

#undef INFINICORE_ILUVATAR_VENDOR_STREAM_GUARD

} // namespace infinicore::adaptor::iluvatar_vendor
#endif // ENABLE_ATEN
