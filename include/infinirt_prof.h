#ifndef __INFINIRT_PROF_H__
#define __INFINIRT_PROF_H__

#include "infinicore.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *infinirtStream_t;

// 13专项观测项 + 1步级跨层时间线锚点（指标 11 & 指标 12 统一内置低扰动 Profiler）
typedef enum {
    INFINI_PROF_FLASH_MLA      = 0,  // #1  FlashMLA
    INFINI_PROF_MOE_ROUTE      = 1,  // #2  MoE 路由
    INFINI_PROF_MTP_BRANCH     = 2,  // #3  MTP 多分支
    INFINI_PROF_NSA_ATTN       = 3,  // #4  NSA 稀疏注意力
    INFINI_PROF_MAMBA_STATE    = 4,  // #5  Mamba 状态更新
    INFINI_PROF_COMM_WAIT      = 5,  // #6  通信等待
    INFINI_PROF_ASYNC_COMPLETE = 6,  // #7  异步任务完成延迟
    INFINI_PROF_KERNEL_LAUNCH  = 7,  // #8  kernel launch
    INFINI_PROF_LOWPREC_HIT    = 8,  // #9  低精度路径命中率
    INFINI_PROF_QUANT_DEQUANT  = 9,  // #10 量化/反量化开销
    INFINI_PROF_STATE_CACHE    = 10, // #11 状态缓存更新
    INFINI_PROF_DYNAMIC_SHAPE  = 11, // #12 动态 shape
    INFINI_PROF_CHUNK_COMM     = 12, // #13 分 chunk 通信
    INFINI_PROF_STEP           = 13, // Step 跨层时间线边界
    INFINI_PROF_CAT_COUNT      = 14
} infiniProfCategory_t;

typedef enum {
    INFINI_PROF_LAYER_RUNTIME      = 0,
    INFINI_PROF_LAYER_OP_DISPATCH  = 1,
    INFINI_PROF_LAYER_COMM_LIB     = 2,
    INFINI_PROF_LAYER_DRIVER_UVA   = 3,
    INFINI_PROF_LAYER_DEVICE_TRACE = 4,
} infiniProfLayer_t;

typedef enum {
    INFINI_PROF_TS_STEADY_CLOCK = 0, // Host std::chrono::steady_clock (monotonic ns)
    INFINI_PROF_TS_UVA_MEMOP    = 1, // Driver UVA cuStreamWriteValue32 hardware timestamp
    INFINI_PROF_TS_DEVICE_EVENT = 2, // Device hardware event elapsed timestamp (GPU execution time)
} infiniProfTsSource_t;

// 0 = off, 1 = full, 2 = sample
__export int infinirtSpecProfMode(void);

// Pointer to cached 1-byte active flag (0 = inactive, 1 = active for current step).
__export const uint8_t *infinirtSpecProfActiveFlagPtr(void);

__export uint64_t infinirtSpecProfNowNs(void);

// Step boundary hooks (updates sampling gate, prefill/decode phase, drains completed GPU events)
__export int infinirtSpecProfBeginStep(int is_prefill, int num_reqs, int max_seq, uint32_t *out_step_id);
__export void infinirtSpecProfEndStep(uint32_t step_id, uint64_t t0_ns,
                                      int is_prefill, int num_reqs, int out_tokens, int max_seq);

// Wait-free per-rank ring-buffer event record (64-bit dur_ns, zero GPU sync, zero mutex)
__export void infinirtSpecProfRecord(uint8_t cat, uint8_t layer, uint8_t ts_src,
                                     int rank, uint64_t ts_ns, uint64_t dur_ns,
                                     int32_t arg0, int32_t arg1, int32_t arg2,
                                     uint32_t flags, const char *tag);

// Non-blocking GPU hardware event timer (Rank 0 only, pre-allocated event ring, ZERO GPU sync).
// Records true GPU kernel execution time (infinirtEventElapsedTime -> device_event_hw_ns).
__export int infinirtSpecProfAsyncBegin(int rank, infinirtStream_t stream,
                                        uint8_t cat, uint8_t layer,
                                        int32_t arg0, int32_t arg1, int32_t arg2,
                                        const char *tag);
__export void infinirtSpecProfAsyncEnd(int slot, infinirtStream_t stream);

// Exact AllReduce-end -> next-compute-op-start GPU hardware interval (Metric 6)
__export void infinirtSpecProfMarkCommDone(int rank, infinirtStream_t stream);
__export void infinirtSpecProfOnNextOpStart(int rank, infinirtStream_t stream);

// Flush ring buffer & summary JSON to INFINI_SPEC_PROF_OUT (also auto-called via atexit)
__export void infinirtSpecProfFlush(void);

#ifdef __cplusplus
} // extern "C"

namespace infinirt_prof {

inline bool is_active() noexcept {
    static const uint8_t *const flag = infinirtSpecProfActiveFlagPtr();
    return __builtin_expect(*flag != 0, 0);
}

struct ScopedEvent {
    bool active;
    uint8_t cat;
    uint8_t layer;
    uint8_t ts_src;
    int rank;
    int32_t arg0;
    int32_t arg1;
    int32_t arg2;
    uint32_t flags;
    const char *tag;
    uint64_t t0_ns;

    ScopedEvent(uint8_t cat_, uint8_t layer_, uint8_t ts_src_, int rank_,
                int32_t arg0_, int32_t arg1_, int32_t arg2_, uint32_t flags_,
                const char *tag_) noexcept
        : active(is_active()), cat(cat_), layer(layer_), ts_src(ts_src_),
          rank(rank_), arg0(arg0_), arg1(arg1_), arg2(arg2_), flags(flags_),
          tag(tag_), t0_ns(0) {
        if (__builtin_expect(active, 0)) {
            t0_ns = infinirtSpecProfNowNs();
        }
    }

    ~ScopedEvent() noexcept {
        if (__builtin_expect(active, 0)) {
            const uint64_t t1 = infinirtSpecProfNowNs();
            const uint64_t diff = (t1 >= t0_ns) ? (t1 - t0_ns) : 0ULL;
            infinirtSpecProfRecord(cat, layer, ts_src, rank, t0_ns, diff,
                                   arg0, arg1, arg2, flags, tag);
        }
    }
};

} // namespace infinirt_prof
#endif

#endif // __INFINIRT_PROF_H__
