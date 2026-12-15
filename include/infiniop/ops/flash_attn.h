#ifndef __INFINIOP_FLASH_ATTN_API_H__
#define __INFINIOP_FLASH_ATTN_API_H__

#include "infinicore.h"

#include <stdint.h>

// Iluvatar paged flash attention. `query` and `out` are
// [total_q, num_heads, head_dim]. `key` and `value` are
// [num_blocks, block_size, num_kv_heads, head_dim]. `block_table` is a
// device int32 matrix [batch, max_blocks]. `req_of` and `kv_limit` are host
// int32 arrays of length `total_q`: query row t belongs to request
// `req_of[t]` and attends to KV positions `[0, kv_limit[t])`.
// `dtype_bf16` selects BF16 when non-zero, otherwise FP16.
// `head_dim` must be in 1..256.
__INFINI_C __export infiniStatus_t infiniopIluvatarFlashAttnPaged(void *out,
                                                                  const void *query,
                                                                  const void *key,
                                                                  const void *value,
                                                                  const int32_t *block_table,
                                                                  const int32_t *req_of,
                                                                  const int32_t *kv_limit,
                                                                  int total_q,
                                                                  int num_heads,
                                                                  int num_kv_heads,
                                                                  int head_dim,
                                                                  int max_blocks,
                                                                  int block_size,
                                                                  int num_blocks,
                                                                  float scale,
                                                                  int dtype_bf16,
                                                                  void *stream);

#endif // __INFINIOP_FLASH_ATTN_API_H__
