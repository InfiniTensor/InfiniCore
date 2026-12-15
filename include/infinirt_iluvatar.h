#ifndef __INFINIRT_ILUVATAR_API_H__
#define __INFINIRT_ILUVATAR_API_H__

#include "infinirt.h"

// Iluvatar-only scheduling helpers. Other device builds do not export these
// symbols. Priority follows the CUDA convention: a smaller value is higher
// priority, and the legal range comes from infinirtIluvatarStreamPriorityRange.

__INFINI_C __export infiniStatus_t infinirtIluvatarStreamPriorityRange(int *least, int *greatest);

__INFINI_C __export infiniStatus_t infinirtIluvatarStreamCreateWithPriority(infinirtStream_t *stream_ptr,
                                                                            int priority);

// Copy `size` bytes as chunks of `chunk_bytes`. When `chunk_events` is not
// null it must hold one event per chunk; each event is recorded on `stream`
// after that chunk's copy. `num_chunks` receives the chunk count.
__INFINI_C __export infiniStatus_t infinirtIluvatarMemcpyChunkedAsync(void *dst,
                                                                      const void *src,
                                                                      size_t size,
                                                                      infinirtMemcpyKind_t kind,
                                                                      infinirtStream_t stream,
                                                                      size_t chunk_bytes,
                                                                      infinirtEvent_t *chunk_events,
                                                                      size_t *num_chunks);

#endif // __INFINIRT_ILUVATAR_API_H__
