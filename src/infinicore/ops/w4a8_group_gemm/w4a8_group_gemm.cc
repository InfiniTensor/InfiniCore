#include "infinicore/ops/w4a8_group_gemm.hpp"
#include "../../utils.hpp"
#include "../vendor_ops/vendor_ops_dispatch.hpp"

#include <stdexcept>

#ifdef ENABLE_ILUVATAR_API
#include "infinicore/context/context.hpp"
#include <infiniop/ops/w4a8_group_gemm.h>

#include <cstdint>
#include <cstring>
#include <vector>
#endif
namespace infinicore::op {
void w4a8_group_gemm_(Tensor out, const Tensor &input, const Tensor &weight, const Tensor &input_scale, const Tensor &weight_scale, const Tensor &tokens_per_experts, std::optional<Tensor> sorted_token_ids, std::optional<Tensor> bias, bool trans_weight, bool is_decode) {
    if (bias) {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, input, weight, input_scale, weight_scale, *bias);
    } else {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, input, weight, input_scale, weight_scale);
    }
    if (sorted_token_ids && (*sorted_token_ids)->device().getType() != Device::Type::CPU) {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, *sorted_token_ids);
    }
    if (out->ndim() != 2 || input->ndim() != 2 || weight->ndim() != 3 || input_scale->ndim() != 2 || weight_scale->ndim() != 3 || tokens_per_experts->ndim() != 1) {
        throw std::runtime_error("w4a8_group_gemm expects out/input 2D, weight/weight_scale 3D, tokens_per_experts 1D");
    }
    if (out->dtype() != DataType::F16 && out->dtype() != DataType::BF16) {
        throw std::runtime_error("w4a8_group_gemm expects fp16/bfloat16 output");
    }
    if (input->dtype() != DataType::I8 || weight->dtype() != DataType::I8) {
        throw std::runtime_error("w4a8_group_gemm expects int8 input and packed int8 weight");
    }
    if (input_scale->dtype() != DataType::F32 || weight_scale->dtype() != DataType::F32) {
        throw std::runtime_error("w4a8_group_gemm expects float32 scales");
    }
    if (tokens_per_experts->dtype() != DataType::I32) {
        throw std::runtime_error("w4a8_group_gemm expects int32 tokens_per_experts");
    }
    if (sorted_token_ids && (*sorted_token_ids)->dtype() != DataType::I32) {
        throw std::runtime_error("w4a8_group_gemm expects int32 sorted_token_ids");
    }
    if (bias && ((*bias)->ndim() != 2 || (*bias)->dtype() != out->dtype())) {
        throw std::runtime_error("w4a8_group_gemm expects bias shape (E,N) and same dtype as out");
    }
    if (!out->is_contiguous() || !input->is_contiguous() || !weight->is_contiguous() || !input_scale->is_contiguous() || !weight_scale->is_contiguous() || !tokens_per_experts->is_contiguous() || (sorted_token_ids && !(*sorted_token_ids)->is_contiguous()) || (bias && !(*bias)->is_contiguous())) {
        throw std::runtime_error("w4a8_group_gemm expects contiguous tensors");
    }
    const size_t e = weight->size(0);
    if (tokens_per_experts->numel() != e || weight_scale->size(0) != e) {
        throw std::runtime_error("w4a8_group_gemm expert count mismatch");
    }
    if (trans_weight) {
        if (weight_scale->size(1) != weight->size(1) || weight_scale->size(2) != 1 || input->size(1) != weight->size(2) * 2 || out->size(1) != weight->size(1)) {
            throw std::runtime_error("w4a8_group_gemm TN shape mismatch");
        }
    } else {
        if (weight_scale->size(0) != e || input->size(1) != weight->size(1) || out->size(1) != weight->size(2) * 2) {
            throw std::runtime_error("w4a8_group_gemm NN shape mismatch");
        }
    }
    if (out->size(0) != input->size(0) || input_scale->size(0) != input->size(0) || input_scale->size(1) != 1) {
        throw std::runtime_error("w4a8_group_gemm input/output scale shape mismatch");
    }
    if (sorted_token_ids && (*sorted_token_ids)->numel() != out->size(0)) {
        throw std::runtime_error("w4a8_group_gemm sorted_token_ids length mismatch");
    }
    if (bias && ((*bias)->size(0) != e || (*bias)->size(1) != out->size(1))) {
        throw std::runtime_error("w4a8_group_gemm bias shape mismatch");
    }
#ifdef ENABLE_ILUVATAR_API
    if (out->device().getType() == infinicore::Device::Type::ILUVATAR) {
        if (!trans_weight || sorted_token_ids.has_value() || bias.has_value()) {
            throw std::runtime_error("Iluvatar w4a8_group_gemm supports contiguous TN groups without bias or sorted token ids");
        }
        std::vector<int32_t> counts(e);
        if (tokens_per_experts->device().getType() == infinicore::Device::Type::CPU) {
            std::memcpy(counts.data(), tokens_per_experts->data(), e * sizeof(int32_t));
        } else {
            infinicore::context::syncStream();
            infinicore::context::memcpyD2H(counts.data(), tokens_per_experts->data(), e * sizeof(int32_t));
        }
        infiniopW4A8GroupGemmDescriptor_t desc = nullptr;
        INFINICORE_CHECK_ERROR(infiniopCreateW4A8GroupGemmDescriptor(
            infinicore::context::getInfiniopHandle(out->device()),
            &desc,
            out->desc(),
            input->desc(),
            weight->desc(),
            input_scale->desc(),
            weight_scale->desc()));
        const infiniStatus_t status = infiniopW4A8GroupGemm(
            desc,
            out->data(),
            input->data(),
            weight->data(),
            input_scale->data(),
            weight_scale->data(),
            counts.data(),
            infinicore::context::getStream());
        infiniopDestroyW4A8GroupGemmDescriptor(desc);
        if (status != INFINI_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("infiniopW4A8GroupGemm failed: ") + infini_status_string(status));
        }
        return;
    }
#endif
    auto kernel = vendor_ops::lookup(
        vendor_ops::w4a8_group_gemm_dispatcher(),
        out->device().getType(),
        "w4a8_group_gemm");
    kernel(out, input, weight, input_scale, weight_scale, tokens_per_experts, sorted_token_ids, bias, trans_weight, is_decode);
}
} // namespace infinicore::op
