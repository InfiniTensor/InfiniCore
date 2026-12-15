#ifndef __INFINIOP_W4A8_GROUP_GEMM_API_H__
#define __INFINIOP_W4A8_GROUP_GEMM_API_H__

#include "../operator_descriptor.h"

typedef struct InfiniopDescriptor *infiniopW4A8GroupGemmDescriptor_t;

// TN grouped GEMM for packed int4 weights. `tokens_per_experts` is a host
// `int32` array of length `E`. Rows of `input` are contiguous groups in expert
// order. Each packed weight byte holds two signed nibbles, low nibble first,
// and each nibble is multiplied by 18 before the int8 wrap.
__INFINI_C __export infiniStatus_t infiniopCreateW4A8GroupGemmDescriptor(infiniopHandle_t handle,
                                                                         infiniopW4A8GroupGemmDescriptor_t *desc_ptr,
                                                                         infiniopTensorDescriptor_t out_desc,
                                                                         infiniopTensorDescriptor_t input_desc,
                                                                         infiniopTensorDescriptor_t weight_desc,
                                                                         infiniopTensorDescriptor_t input_scale_desc,
                                                                         infiniopTensorDescriptor_t weight_scale_desc);

__INFINI_C __export infiniStatus_t infiniopW4A8GroupGemm(infiniopW4A8GroupGemmDescriptor_t desc,
                                                         void *out,
                                                         const void *input,
                                                         const void *weight,
                                                         const void *input_scale,
                                                         const void *weight_scale,
                                                         const void *tokens_per_experts,
                                                         void *stream);

__INFINI_C __export infiniStatus_t infiniopDestroyW4A8GroupGemmDescriptor(infiniopW4A8GroupGemmDescriptor_t desc);

#endif // __INFINIOP_W4A8_GROUP_GEMM_API_H__
