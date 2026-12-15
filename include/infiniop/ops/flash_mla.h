#ifndef __INFINIOP_FLASH_MLA_API_H__
#define __INFINIOP_FLASH_MLA_API_H__

#include "../operator_descriptor.h"

#include <stdint.h>

typedef struct InfiniopDescriptor *infiniopFlashMlaDescriptor_t;

// Fused attention for one query group per token. `query` and `out` are
// [tokens, heads, dim]. `key` is the packed key/value rows [rows, dim].
// `starts` and `lens` are host int32 arrays of length `tokens`: token t reads
// `key[starts[t] : starts[t] + lens[t]]`. `sink` is a float logit per head
// that enters softmax and does not multiply a value row.
__INFINI_C __export infiniStatus_t infiniopCreateFlashMlaDescriptor(infiniopHandle_t handle,
                                                                    infiniopFlashMlaDescriptor_t *desc_ptr,
                                                                    infiniopTensorDescriptor_t out_desc,
                                                                    infiniopTensorDescriptor_t query_desc,
                                                                    infiniopTensorDescriptor_t key_desc,
                                                                    infiniopTensorDescriptor_t sink_desc);

__INFINI_C __export infiniStatus_t infiniopFlashMla(infiniopFlashMlaDescriptor_t desc,
                                                    void *out,
                                                    const void *query,
                                                    const void *key,
                                                    const void *sink,
                                                    float scale,
                                                    const int32_t *starts,
                                                    const int32_t *lens,
                                                    void *stream);

__INFINI_C __export infiniStatus_t infiniopDestroyFlashMlaDescriptor(infiniopFlashMlaDescriptor_t desc);

#endif // __INFINIOP_FLASH_MLA_API_H__
