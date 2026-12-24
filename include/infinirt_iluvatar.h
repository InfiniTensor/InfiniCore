#ifndef __INFINIRT_ILUVATAR_API_H__
#define __INFINIRT_ILUVATAR_API_H__

#include "infinirt.h"

// Iluvatar-only scheduling and low-latency communication completion helpers.
// Other device builds do not export these symbols. Priority follows the CUDA
// convention: a smaller value is higher priority, and the legal range comes
// from infinirtIluvatarStreamPriorityRange.

typedef struct InfinirtIluvatarCommSignal *infinirtIluvatarCommSignal_t;

__INFINI_C __export infiniStatus_t infinirtIluvatarStreamPriorityRange(int *least, int *greatest);

__INFINI_C __export infiniStatus_t infinirtIluvatarStreamCreateWithPriority(infinirtStream_t *stream_ptr,
                                                                            int priority);

// Hardware stream memory-op communication completion signal for BI-V150.
// Uses ixdrvStreamWriteValue32 / ixdrvStreamWaitValue32 when crossing streams
// and bypasses synchronization completely when producer_stream == consumer_stream.
__INFINI_C __export infiniStatus_t infinirtIluvatarCommSignalCreate(infinirtIluvatarCommSignal_t *sig_ptr);

__INFINI_C __export infiniStatus_t infinirtIluvatarCommSignalDestroy(infinirtIluvatarCommSignal_t sig);

__INFINI_C __export infiniStatus_t infinirtIluvatarCommSignalNotify(infinirtIluvatarCommSignal_t sig,
                                                                    infinirtStream_t stream,
                                                                    uint32_t *seq_out);

__INFINI_C __export infiniStatus_t infinirtIluvatarCommSignalWait(infinirtIluvatarCommSignal_t sig,
                                                                  infinirtStream_t stream,
                                                                  uint32_t seq);

__INFINI_C __export infiniStatus_t infinirtIluvatarCommSignalNotifyAndWait(infinirtIluvatarCommSignal_t sig,
                                                                           infinirtStream_t producer_stream,
                                                                           infinirtStream_t consumer_stream);

__INFINI_C __export infiniStatus_t infinirtIluvatarCommSignalIsHardwareAccelerated(int *enabled_out);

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

// ============================================================================
// Metric 7: Batched Compute+Comm Submission, Queue Batching, and Doorbell API
// ============================================================================

typedef struct InfinirtIluvatarTaskBatch *infinirtIluvatarTaskBatch_t;

// Unified compute+communication task batching via single-doorbell device graph.
__INFINI_C __export infiniStatus_t infinirtIluvatarTaskBatchCreate(infinirtIluvatarTaskBatch_t *batch_ptr);
__INFINI_C __export infiniStatus_t infinirtIluvatarTaskBatchDestroy(infinirtIluvatarTaskBatch_t batch);
__INFINI_C __export infiniStatus_t infinirtIluvatarTaskBatchBeginCapture(infinirtIluvatarTaskBatch_t batch,
                                                                         infinirtStream_t stream);
__INFINI_C __export infiniStatus_t infinirtIluvatarTaskBatchEndCapture(infinirtIluvatarTaskBatch_t batch,
                                                                       infinirtStream_t stream);
__INFINI_C __export infiniStatus_t infinirtIluvatarTaskBatchLaunch(infinirtIluvatarTaskBatch_t batch,
                                                                   infinirtStream_t stream);

// Batched stream queue memory-op submission (uses ixdrvStreamBatchMemOp to
// coalesce N wait/write queue operations into a single driver submission).
typedef enum {
    INFINIRT_ILUVATAR_MEMOP_WAIT32_GEQ = 1,
    INFINIRT_ILUVATAR_MEMOP_WRITE32 = 2,
} infinirtIluvatarMemOpKind_t;

typedef struct {
    infinirtIluvatarMemOpKind_t kind;
    void *dev_addr;
    uint32_t value;
    uint32_t flags;
} infinirtIluvatarMemOpDesc_t;

__INFINI_C __export infiniStatus_t infinirtIluvatarStreamBatchMemOp(infinirtStream_t stream,
                                                                   const infinirtIluvatarMemOpDesc_t *ops,
                                                                   uint32_t count);

__INFINI_C __export infiniStatus_t infinirtIluvatarStreamBatchMemOpAvailable(int *available_out);

// Zero-IOCTL UVA host-mapped persistent command ring with single atomic host doorbell.
typedef struct InfinirtIluvatarDoorbellQueue *infinirtIluvatarDoorbellQueue_t;

typedef enum {
    INFINIRT_ILUVATAR_DB_OP_AFFINE_F32 = 0,  // dst[i] = src[i] * alpha + beta
    INFINIRT_ILUVATAR_DB_OP_AFFINE_BF16 = 1, // dst[i] = bf16(float(src[i]) * alpha + beta)
} infinirtIluvatarDoorbellOp_t;

typedef struct {
    uint32_t op_type;
    uint32_t numel;
    void *dst;
    const void *src;
    float alpha;
    float beta;
} infinirtIluvatarDoorbellTask_t;

__INFINI_C __export infiniStatus_t infinirtIluvatarDoorbellQueueCreate(infinirtIluvatarDoorbellQueue_t *queue_ptr,
                                                                       infinirtStream_t stream,
                                                                       uint32_t max_tasks_per_batch);
__INFINI_C __export infiniStatus_t infinirtIluvatarDoorbellQueueSubmit(infinirtIluvatarDoorbellQueue_t queue,
                                                                       const infinirtIluvatarDoorbellTask_t *tasks,
                                                                       uint32_t num_tasks,
                                                                       uint32_t *seq_out);
__INFINI_C __export infiniStatus_t infinirtIluvatarDoorbellQueueWaitHost(infinirtIluvatarDoorbellQueue_t queue,
                                                                         uint32_t seq);
__INFINI_C __export infiniStatus_t infinirtIluvatarDoorbellQueueDestroy(infinirtIluvatarDoorbellQueue_t queue);

// Single-launch batched greedy BF16 argmax (replaces B x serial CUB reduce launches).
__INFINI_C __export infiniStatus_t infinirtIluvatarArgmaxBF16Batched(int64_t *out_ids,
                                                                     const void *logits_bf16,
                                                                     uint32_t n_rows,
                                                                     uint32_t vocab_size,
                                                                     infinirtStream_t stream);

// ============================================================================
// Metric 8: Hardware Chunked Comm Status Exposure & Comm-Compute Pipeline API
// ============================================================================

typedef struct InfinirtIluvatarChunkChannel *infinirtIluvatarChunkChannel_t;

// Allocates a UVA host-mapped monotonic chunk completion counter so each
// collective chunk exposes completion status to both host CPU (zero-IOCTL
// atomic read) and downstream compute streams (cuStreamWaitValue32 GEQ).
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelCreate(infinirtIluvatarChunkChannel_t *ch_ptr,
                                                                      uint32_t max_chunks);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelDestroy(infinirtIluvatarChunkChannel_t ch);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelReset(infinirtIluvatarChunkChannel_t ch);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelNotify(infinirtIluvatarChunkChannel_t ch,
                                                                      infinirtStream_t comm_stream,
                                                                      uint32_t chunk_seq);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelWaitStream(infinirtIluvatarChunkChannel_t ch,
                                                                          infinirtStream_t compute_stream,
                                                                          uint32_t chunk_seq);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelPollHost(infinirtIluvatarChunkChannel_t ch,
                                                                        uint32_t *completed_seq_out);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelWaitHost(infinirtIluvatarChunkChannel_t ch,
                                                                        uint32_t chunk_seq);
__INFINI_C __export infiniStatus_t infinirtIluvatarChunkChannelIsHardwareAccelerated(int *enabled_out);

#endif // __INFINIRT_ILUVATAR_API_H__
