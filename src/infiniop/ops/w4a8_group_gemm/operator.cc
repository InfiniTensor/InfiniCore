#include "../../operator.h"
#include "../../handle.h"
#include "infiniop/ops/w4a8_group_gemm.h"

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/w4a8_group_gemm_iluvatar.cuh"
#endif

__INFINI_C infiniStatus_t infiniopCreateW4A8GroupGemmDescriptor(
    infiniopHandle_t handle,
    infiniopW4A8GroupGemmDescriptor_t *desc_ptr,
    infiniopTensorDescriptor_t out_desc,
    infiniopTensorDescriptor_t input_desc,
    infiniopTensorDescriptor_t weight_desc,
    infiniopTensorDescriptor_t input_scale_desc,
    infiniopTensorDescriptor_t weight_scale_desc) {

#define CREATE(CASE, NAMESPACE)                                                        \
    case CASE:                                                                         \
        return op::w4a8_group_gemm::NAMESPACE::Descriptor::create(                     \
            handle,                                                                    \
            reinterpret_cast<op::w4a8_group_gemm::NAMESPACE::Descriptor **>(desc_ptr), \
            out_desc,                                                                  \
            input_desc,                                                                \
            weight_desc,                                                               \
            input_scale_desc,                                                          \
            weight_scale_desc)

    switch (handle->device) {
#ifdef ENABLE_ILUVATAR_API
        CREATE(INFINI_DEVICE_ILUVATAR, iluvatar);
#endif
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef CREATE
}

__INFINI_C infiniStatus_t infiniopW4A8GroupGemm(infiniopW4A8GroupGemmDescriptor_t desc,
                                                void *out,
                                                const void *input,
                                                const void *weight,
                                                const void *input_scale,
                                                const void *weight_scale,
                                                const void *tokens_per_experts,
                                                void *stream) {
#define CALCULATE(CASE, NAMESPACE)                                                         \
    case CASE:                                                                             \
        return reinterpret_cast<const op::w4a8_group_gemm::NAMESPACE::Descriptor *>(desc)  \
            ->calculate(out, input, weight, input_scale, weight_scale, tokens_per_experts, \
                        stream)

    switch (desc->device_type) {
#ifdef ENABLE_ILUVATAR_API
        CALCULATE(INFINI_DEVICE_ILUVATAR, iluvatar);
#endif
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef CALCULATE
}

__INFINI_C infiniStatus_t infiniopDestroyW4A8GroupGemmDescriptor(infiniopW4A8GroupGemmDescriptor_t desc) {
    if (desc == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }

#define DELETE(CASE, NAMESPACE)                                                            \
    case CASE:                                                                             \
        delete reinterpret_cast<const op::w4a8_group_gemm::NAMESPACE::Descriptor *>(desc); \
        return INFINI_STATUS_SUCCESS;

    switch (desc->device_type) {
#ifdef ENABLE_ILUVATAR_API
        DELETE(INFINI_DEVICE_ILUVATAR, iluvatar);
#endif
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef DELETE
}
