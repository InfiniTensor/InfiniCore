#ifndef __W4A8_GROUP_GEMM_H__
#define __W4A8_GROUP_GEMM_H__

#include "../../../utils.h"
#include "../../operator.h"
#include "info.h"

#define DESCRIPTOR(NAMESPACE)                                                         \
                                                                                      \
    namespace op::w4a8_group_gemm::NAMESPACE {                                        \
    class Descriptor final : public InfiniopDescriptor {                              \
        W4A8GroupGemmInfo _info;                                                      \
        Descriptor(W4A8GroupGemmInfo info, infiniDevice_t device_type, int device_id) \
            : InfiniopDescriptor{device_type, device_id}, _info(info) {}              \
                                                                                      \
    public:                                                                           \
        static infiniStatus_t create(                                                 \
            infiniopHandle_t handle,                                                  \
            Descriptor **desc_ptr,                                                    \
            infiniopTensorDescriptor_t out_desc,                                      \
            infiniopTensorDescriptor_t input_desc,                                    \
            infiniopTensorDescriptor_t weight_desc,                                   \
            infiniopTensorDescriptor_t input_scale_desc,                              \
            infiniopTensorDescriptor_t weight_scale_desc);                            \
                                                                                      \
        infiniStatus_t calculate(                                                     \
            void *out,                                                                \
            const void *input,                                                        \
            const void *weight,                                                       \
            const void *input_scale,                                                  \
            const void *weight_scale,                                                 \
            const void *tokens_per_experts,                                           \
            void *stream) const;                                                      \
    };                                                                                \
    }

#endif // __W4A8_GROUP_GEMM_H__
