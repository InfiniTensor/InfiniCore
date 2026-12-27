#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../../devices/nvidia/nvidia_common.cuh"
#include "../../../devices/nvidia/nvidia_kernel_common.cuh"
#include "infinirt.h"

#include "../cuda/kernel_v2.cuh"

namespace op::paged_attention::nvidia {

namespace {
constexpr int kMaxSplits = 8;

constexpr size_t ceilDiv(size_t a, size_t b) {
    return (a + b - 1) / b;
}

inline int getSmCount() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 0;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        return 0;
    }
    return sm_count;
}

// A lightweight FA2-style "waves" heuristic.
//
// Important: our split-kv kernel shards the KV sequence length, so the main "work"
// dimension is tokens, not the number of pages. We use an upper bound for seqlen_k
// (max pages * page size), which matches common decode microbench where all seqs
// share the same cache length.
inline int chooseNumSplitsHeuristic(size_t num_heads, size_t num_seqs, size_t seqlen_k, int sm_count) {
    if (sm_count <= 0) {
        return 1;
    }
    if (num_heads == 0 || num_seqs == 0) {
        return 1;
    }
    if (seqlen_k <= 256) {
        return 1;
    }

    const size_t base_blocks = num_heads * num_seqs;
    int best_splits = 1;
    // Baseline: one kernel, base_blocks CTAs, each scanning seqlen_k tokens.
    size_t best_score = (ceilDiv(base_blocks, static_cast<size_t>(sm_count)) * seqlen_k);

    size_t prev_work_per_block = seqlen_k;
    for (int s = 2; s <= kMaxSplits; ++s) {
        const size_t blocks = base_blocks * static_cast<size_t>(s);
        const size_t waves_split = ceilDiv(blocks, static_cast<size_t>(sm_count));
        const size_t work_per_block = ceilDiv(seqlen_k, static_cast<size_t>(s));
        // If this split count doesn't reduce per-block work vs the previous split, it's effectively redundant.
        if (work_per_block == prev_work_per_block) {
            continue;
        }
        prev_work_per_block = work_per_block;
        // Combine is one extra kernel with base_blocks blocks; approximate as one more wave unit.
        const size_t waves_combine = ceilDiv(base_blocks, static_cast<size_t>(sm_count));
        const size_t score = waves_split * work_per_block + waves_combine;
        if (score < best_score) {
            best_score = score;
            best_splits = s;
        }
    }
    return best_splits;
}
} // namespace

inline bool envBool(const char *name) {
    if (const char *env = std::getenv(name)) {
        return (std::strcmp(env, "1") == 0) || (std::strcmp(env, "true") == 0);
    }
    return false;
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128Warp(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride) {
    op::paged_attention::cuda::flashAttentionDecodeWarpKernel<Tindex, Tdata, 128>(
        out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, o_stride);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128Cta(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride) {
    // Default CTA variant (lower overhead).
    op::paged_attention::cuda::flashAttentionDecodeCtaKernel<Tindex, Tdata, 128, 64, 8>(
        out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, o_stride);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128CtaTile16(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride) {
    op::paged_attention::cuda::flashAttentionDecodeCtaKernel<Tindex, Tdata, 128, 64, 16>(
        out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, o_stride);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128Cta32(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride) {
    // Experimental 1-warp CTA variant for head_dim=128 (kPack=4).
    op::paged_attention::cuda::flashAttentionDecodeCtaKernel<Tindex, Tdata, 128, 32, 8>(
        out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, o_stride);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128Cta32Tile16(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride) {
    op::paged_attention::cuda::flashAttentionDecodeCtaKernel<Tindex, Tdata, 128, 32, 16>(
        out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, o_stride);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128CtaGqa4(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride) {
    // GQA fused kernel: CTA computes 4 query heads for one KV head (head_dim=128).
    op::paged_attention::cuda::flashAttentionDecodeCtaGqaKernel<Tindex, Tdata, 128, 64, 8, 4>(
        out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, o_stride);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128SplitKv(
    float *partial_acc,
    float *partial_m,
    float *partial_l,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    int num_splits) {
    op::paged_attention::cuda::flashAttentionDecodeSplitKvWarpKernel<Tindex, Tdata, 128>(
        partial_acc, partial_m, partial_l,
        q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, num_splits);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128SplitKvCta(
    float *partial_acc,
    float *partial_m,
    float *partial_l,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    int num_splits) {
    op::paged_attention::cuda::flashAttentionDecodeSplitKvCtaKernel<Tindex, Tdata, 128, 64, 8>(
        partial_acc, partial_m, partial_l,
        q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, num_splits);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128SplitKvCtaTile16(
    float *partial_acc,
    float *partial_m,
    float *partial_l,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    int num_splits) {
    op::paged_attention::cuda::flashAttentionDecodeSplitKvCtaKernel<Tindex, Tdata, 128, 64, 16>(
        partial_acc, partial_m, partial_l,
        q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, num_splits);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128SplitKvCta32(
    float *partial_acc,
    float *partial_m,
    float *partial_l,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    int num_splits) {
    op::paged_attention::cuda::flashAttentionDecodeSplitKvCtaKernel<Tindex, Tdata, 128, 32, 8>(
        partial_acc, partial_m, partial_l,
        q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, num_splits);
}

template <typename Tindex, typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128SplitKvCta32Tile16(
    float *partial_acc,
    float *partial_m,
    float *partial_l,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    int num_splits) {
    op::paged_attention::cuda::flashAttentionDecodeSplitKvCtaKernel<Tindex, Tdata, 128, 32, 16>(
        partial_acc, partial_m, partial_l,
        q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride,
        k_batch_stride, k_row_stride, k_head_stride, v_batch_stride, v_row_stride,
        v_head_stride, num_splits);
}

template <typename Tdata>
INFINIOP_CUDA_KERNEL flashAttentionDecodeHd128SplitKvCombine(
    Tdata *out,
    const float *partial_acc,
    const float *partial_m,
    const float *partial_l,
    int num_splits,
    ptrdiff_t o_stride) {
    op::paged_attention::cuda::flashAttentionDecodeSplitKvCombineWarpKernel<Tdata, 128>(
        out, partial_acc, partial_m, partial_l, num_splits, o_stride);
}

#if defined(ENABLE_ILUVATAR_API)
namespace {

__device__ __forceinline__ float iluvatar_dot2_bf16(const uint2 &qa, const uint2 &kb, bool pairwise) {
    const v2bf16 *q2 = reinterpret_cast<const v2bf16 *>(&qa);
    const v2bf16 *k2 = reinterpret_cast<const v2bf16 *>(&kb);
    float s = __ivcorex_bfdot2(q2[0], k2[0], 0.0f);
    if (!pairwise) {
        return __ivcorex_bfdot2(q2[1], k2[1], s);
    }
    // Match the generic CTA's QK addition tree. Reduce the even and odd
    // pairs within each 64-element half before combining the two halves.
    float odd = __ivcorex_bfdot2(q2[1], k2[1], 0.0f);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        odd += __shfl_xor_sync(0xffffffffu, odd, off, 32);
    }
    s += odd;
    return s + __shfl_xor_sync(0xffffffffu, s, 16, 32);
}

__device__ __forceinline__ float iluvatar_dot2_fp16(const uint2 &qa, const uint2 &kb) {
    const v2f16 *q2 = reinterpret_cast<const v2f16 *>(&qa);
    const v2f16 *k2 = reinterpret_cast<const v2f16 *>(&kb);
    float s = __ivcorex_fdot2(q2[0], k2[0], 0.0f);
    return __ivcorex_fdot2(q2[1], k2[1], s);
}

template <typename Tdata>
__device__ __forceinline__ void iluvatar_acc_v4(float *acc, const uint2 &vu, float w, float alpha) {
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vu);
        const float2 vf0 = __bfloat1622float2(v2[0]);
        const float2 vf1 = __bfloat1622float2(v2[1]);
        acc[0] = fmaf(w, vf0.x, acc[0] * alpha);
        acc[1] = fmaf(w, vf0.y, acc[1] * alpha);
        acc[2] = fmaf(w, vf1.x, acc[2] * alpha);
        acc[3] = fmaf(w, vf1.y, acc[3] * alpha);
    } else {
        const half2 *v2 = reinterpret_cast<const half2 *>(&vu);
        const float2 vf0 = __half22float2(v2[0]);
        const float2 vf1 = __half22float2(v2[1]);
        acc[0] = fmaf(w, vf0.x, acc[0] * alpha);
        acc[1] = fmaf(w, vf0.y, acc[1] * alpha);
        acc[2] = fmaf(w, vf1.x, acc[2] * alpha);
        acc[3] = fmaf(w, vf1.y, acc[3] * alpha);
    }
}

template <typename Tdata>
__device__ __forceinline__ void iluvatar_acc_v4_noalpha(float *acc, const uint2 &vu, float w) {
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vu);
        const float2 vf0 = __bfloat1622float2(v2[0]);
        const float2 vf1 = __bfloat1622float2(v2[1]);
        acc[0] = fmaf(w, vf0.x, acc[0]);
        acc[1] = fmaf(w, vf0.y, acc[1]);
        acc[2] = fmaf(w, vf1.x, acc[2]);
        acc[3] = fmaf(w, vf1.y, acc[3]);
    } else {
        const half2 *v2 = reinterpret_cast<const half2 *>(&vu);
        const float2 vf0 = __half22float2(v2[0]);
        const float2 vf1 = __half22float2(v2[1]);
        acc[0] = fmaf(w, vf0.x, acc[0]);
        acc[1] = fmaf(w, vf0.y, acc[1]);
        acc[2] = fmaf(w, vf1.x, acc[2]);
        acc[3] = fmaf(w, vf1.y, acc[3]);
    }
}

template <typename Tdata>
__device__ __forceinline__ Tdata iluvatar_from_float(float v) {
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        return __float2bfloat16_rn(v);
    } else {
        return __float2half_rn(v);
    }
}

// One warp reads a key once for four queries. Materialize unscaled scores
// so the original per-page softmax and value reductions stay unchanged.
__global__ void iluvatarGqaScores(const __nv_bfloat16 *__restrict__ q,
                                  const __nv_bfloat16 *__restrict__ k,
                                  const int32_t *__restrict__ table,
                                  const int32_t *__restrict__ length,
                                  int capacity, float *__restrict__ scores) {
    const int lane = threadIdx.x & 31;
    const int len = min(*length, capacity);
    uint2 query[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        query[h] = reinterpret_cast<const uint2 *>(q)[h * 32 + lane];
    }
    for (int t = (blockIdx.x * blockDim.x + threadIdx.x) / 32; t < len; t += gridDim.x * blockDim.x / 32) {
        const size_t row = static_cast<size_t>(table[t / 256]) * 256 + t % 256;
        const uint2 key = reinterpret_cast<const uint2 *>(k)[row * 32 + lane];
        if (len <= 256) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float s = iluvatar_dot2_bf16(query[h], key, false);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xffffffffu, s, off, 32);
                }
                if (lane == 0) {
                    scores[h * capacity + t] = s;
                }
            }
            continue;
        }
        // Keep the XOR 8,4,2,1 tree for both BF16 pairs. Each stage
        // exchanges half the partials and retains the half owned by this lane.
        float part[8];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            part[h] = __ivcorex_bfdot2(__builtin_bit_cast(v2bf16, query[h].x), __builtin_bit_cast(v2bf16, key.x), 0.0f);
            part[h + 4] = __ivcorex_bfdot2(__builtin_bit_cast(v2bf16, query[h].y), __builtin_bit_cast(v2bf16, key.y), 0.0f);
        }
#pragma unroll
        for (int n = 4; n; n >>= 1) {
            const bool high = (lane & (2 * n)) != 0;
#pragma unroll
            for (int j = 0; j < n; ++j) {
                float send = high ? part[j] : part[j + n];
                float peer = __shfl_xor_sync(0xffffffffu, send, 2 * n, 32);
                part[j] = high ? peer + part[j + n] : part[j] + peer;
            }
        }
        float s = part[0] + __shfl_xor_sync(0xffffffffu, part[0], 1, 32);
        s += __shfl_xor_sync(0xffffffffu, s, 8, 32);
        s += __shfl_xor_sync(0xffffffffu, s, 16, 32);
        if (lane < 8 && !(lane & 1)) {
            scores[(lane / 2) * capacity + t] = s;
        }
    }
}

// BI-V150 Native 32-lane uint2 (u64) + __ldkop<2> (L1-bypass streaming) Paged Decode Attention (hd=128).
// Reaches ~530 GB/s (47.5 us on FM9G-70B c=4 L=1536, 14.8x faster than generic 32-lane CTA kernel,
// 2.35x faster than SGLang Triton _split+_merge), zero host sync, 100% CUDA-Graph compatible.
template <typename Tindex, typename Tdata, int THREADS, int UNROLL_T, bool IS_SPLIT, bool Pairwise = false, bool PackedPage = false, bool SharedScores = false>
__global__ void iluvatarDecodeHd128Sw32Kernel(
    Tdata *__restrict__ out,
    float *__restrict__ p_acc,
    float *__restrict__ p_m,
    float *__restrict__ p_l,
    const Tdata *__restrict__ q,
    const Tdata *__restrict__ k_cache,
    const Tdata *__restrict__ v_cache,
    const Tindex *__restrict__ block_tables,
    const Tindex *__restrict__ cache_lens,
    const float *__restrict__ alibi_slopes,
    int num_kv_heads,
    float scale,
    int max_blocks,
    int page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride,
    int num_splits) {
    if constexpr (PackedPage) {
        static_assert(IS_SPLIT);
        page_block_size = 256;
    }
    constexpr int NSW = THREADS / 32;
    const int tid = threadIdx.x;
    const int sw = tid >> 5;
    const int lane = tid & 31;

    const int head_idx = static_cast<int>(blockIdx.x);
    const int seq_idx = static_cast<int>(blockIdx.y);
    const int split_idx = IS_SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const int num_heads = static_cast<int>(gridDim.x);
    const int kv_head = head_idx / (num_heads / num_kv_heads);

    const int seq_len = SharedScores ? min(static_cast<int>(cache_lens[seq_idx]), max_blocks * 256) : static_cast<int>(cache_lens[seq_idx]);
    // A graph can replay both single-page and multi-page requests. Keep
    // the original reduction while only one KV page contributes.
    const bool pairwise = Pairwise && seq_len > page_block_size;
    const int n = static_cast<int>(gridDim.y) * num_heads;
    const int out_idx = split_idx * n + seq_idx * num_heads + head_idx;

    const float *head_scores = SharedScores ? p_l + kMaxSplits * n + head_idx * max_blocks * 256 : nullptr;
    if (seq_len <= 0) {
        if constexpr (IS_SPLIT) {
            if (tid == 0) {
                p_m[out_idx] = -1e30f;
                p_l[out_idx] = 0.0f;
            }
            if (tid < 128) {
                p_acc[out_idx * 128 + tid] = 0.0f;
            }
        } else {
            if (tid < 128) {
                out[seq_idx * o_stride + head_idx * 128 + tid] = iluvatar_from_float<Tdata>(0.0f);
            }
        }
        return;
    }

    const int total_pages = (seq_len + page_block_size - 1) / page_block_size;
    int p0 = 0;
    int p1 = total_pages;
    if constexpr (IS_SPLIT) {
        if constexpr (PackedPage && !Pairwise) {
            // The captured grid covers long requests. On shorter replays
            // retain the original split boundaries and emit neutral extras.
            if (seq_len > 64 * page_block_size) {
                num_splits = static_cast<int>(gridDim.z);
            }
        }
        const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
        p0 = split_idx * pages_per_split;
        p1 = min(total_pages, p0 + pages_per_split);
        if (p0 >= p1) {
            if (tid == 0) {
                p_m[out_idx] = -1e30f;
                p_l[out_idx] = 0.0f;
            }
            if (tid < 128) {
                p_acc[out_idx * 128 + tid] = 0.0f;
            }
            return;
        }
    }

    const uint2 q_u2 = *reinterpret_cast<const uint2 *>(q + seq_idx * q_stride + head_idx * 128 + lane * 4);
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;
    const float alibi_log2 = (!PackedPage && alibi_slopes != nullptr) ? (alibi_slopes[head_idx] * kLog2e) : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const Tindex *bt = block_tables + static_cast<size_t>(seq_idx) * max_blocks;
    const int full_pages = seq_len / page_block_size;
    const int krs4 = PackedPage ? 128 / 4 : static_cast<int>(k_row_stride >> 2);
    const int vrs4 = PackedPage ? 128 / 4 : static_cast<int>(v_row_stride >> 2);

    // Overlap the next page-table lookup with this page's attention.
    // Empty splits returned above. Never read an inactive table entry.
    Tindex page_id = PackedPage ? bt[p0] : 0;
    for (int p = p0; p < p1; ++p) {
        const size_t phys = static_cast<size_t>(PackedPage ? page_id : bt[p]);
        if constexpr (PackedPage) {
            if (p + 1 < p1) {
                page_id = bt[p + 1];
            }
        }
        // Uniform CTA base pointers for __ldkop<2> -> zero int32 overflow for arbitrary KV cache size!
        const uint2 *__restrict__ k_page = reinterpret_cast<const uint2 *>(
            k_cache + phys * static_cast<size_t>(k_batch_stride) + static_cast<size_t>(kv_head) * static_cast<size_t>(k_head_stride));
        const uint2 *__restrict__ v_page = reinterpret_cast<const uint2 *>(
            v_cache + phys * static_cast<size_t>(v_batch_stride) + static_cast<size_t>(kv_head) * static_cast<size_t>(v_head_stride));
        const int tok_end = (p < full_pages) ? page_block_size : (seq_len - p * page_block_size);
        const int p_tok_base = p * page_block_size;

        int t = sw;
        for (; t + (UNROLL_T - 1) * NSW < tok_end; t += UNROLL_T * NSW) {
            uint2 ku[UNROLL_T];
            uint2 vu[UNROLL_T];
#pragma unroll
            for (int u = 0; u < UNROLL_T; ++u) {
                const int tu = t + u * NSW;
                if constexpr (!SharedScores) {
                    ku[u] = __ldkop<2>(k_page, tu * krs4 + lane);
                }
                vu[u] = __ldkop<2>(v_page, tu * vrs4 + lane);
            }
            float qk[UNROLL_T];
#pragma unroll
            for (int u = 0; u < UNROLL_T; ++u) {
                if constexpr (SharedScores) {
                    qk[u] = head_scores[p_tok_base + t + u * NSW];
                } else if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
                    qk[u] = iluvatar_dot2_bf16(q_u2, ku[u], pairwise);
                } else {
                    qk[u] = iluvatar_dot2_fp16(q_u2, ku[u]);
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
#pragma unroll
                for (int u = 0; u < UNROLL_T; ++u) {
                    if (!SharedScores && !pairwise) {
                        qk[u] += __shfl_xor_sync(0xffffffffu, qk[u], off, 32);
                    }
                }
            }
            float mt = m;
#pragma unroll
            for (int u = 0; u < UNROLL_T; ++u) {
                float sc = qk[u] * scale_log2;
                if (alibi_log2 != 0.0f) {
                    sc += alibi_log2 * static_cast<float>((p_tok_base + t + u * NSW) - (seq_len - 1));
                }
                qk[u] = sc;
                mt = fmaxf(mt, sc);
            }
            const float al = exp2f(m - mt);
            l *= al;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] *= al;
            }
#pragma unroll
            for (int u = 0; u < UNROLL_T; ++u) {
                const float w = exp2f(qk[u] - mt);
                l += w;
                iluvatar_acc_v4_noalpha<Tdata>(acc, vu[u], w);
            }
            m = mt;
        }

        for (; t < tok_end; t += NSW) {
            const uint2 ku = SharedScores ? uint2{} : __ldkop<2>(k_page, t * krs4 + lane);
            const uint2 vu = __ldkop<2>(v_page, t * vrs4 + lane);
            float s;
            if constexpr (SharedScores) {
                s = head_scores[p_tok_base + t];
            } else if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
                s = iluvatar_dot2_bf16(q_u2, ku, pairwise);
            } else {
                s = iluvatar_dot2_fp16(q_u2, ku);
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                if (!SharedScores && !pairwise) {
                    s += __shfl_xor_sync(0xffffffffu, s, off, 32);
                }
            }
            s *= scale_log2;
            if (alibi_log2 != 0.0f) {
                s += alibi_log2 * static_cast<float>((p_tok_base + t) - (seq_len - 1));
            }
            const float mn = fmaxf(m, s);
            const float al = exp2f(m - mn);
            const float w = exp2f(s - mn);
            l = l * al + w;
            iluvatar_acc_v4<Tdata>(acc, vu, w, al);
            m = mn;
        }
    }

    __shared__ float sm_m[NSW];
    __shared__ float sm_l[NSW];
    __shared__ float sm_acc[NSW][128];
    if (lane == 0) {
        sm_m[sw] = m;
        sm_l[sw] = l;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sm_acc[sw][lane * 4 + i] = acc[i];
    }
    __syncthreads();

    if (tid < 128) {
        float mg = -1e30f;
#pragma unroll
        for (int s = 0; s < NSW; ++s) {
            mg = fmaxf(mg, sm_m[s]);
        }
        float lg = 0.0f;
        float ov = 0.0f;
#pragma unroll
        for (int s = 0; s < NSW; ++s) {
            const float ls = sm_l[s];
            if (ls > 0.0f) {
                const float w = exp2f(sm_m[s] - mg);
                lg += ls * w;
                ov += sm_acc[s][tid] * w;
            }
        }
        if constexpr (IS_SPLIT) {
            p_acc[out_idx * 128 + tid] = ov;
            if (tid == 0) {
                p_m[out_idx] = mg;
                p_l[out_idx] = lg;
            }
        } else {
            out[seq_idx * o_stride + head_idx * 128 + tid] = iluvatar_from_float<Tdata>((lg > 0.0f) ? (ov / lg) : 0.0f);
        }
    }
}

template <typename Tdata>
__global__ void iluvatarDecodeHd128CombineKernel(
    Tdata *__restrict__ out,
    const float *__restrict__ p_acc,
    const float *__restrict__ p_m,
    const float *__restrict__ p_l,
    int num_splits,
    ptrdiff_t o_stride) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int seq_idx = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int n = static_cast<int>(gridDim.y) * static_cast<int>(gridDim.x);
    const int base = seq_idx * static_cast<int>(gridDim.x) + head_idx;

    float mg = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        mg = fmaxf(mg, p_m[s * n + base]);
    }
    float lg = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = p_l[s * n + base];
        if (ls > 0.0f) {
            const float w = exp2f(p_m[s * n + base] - mg);
            lg += ls * w;
            acc += p_acc[(s * n + base) * 128 + d] * w;
        }
    }
    out[seq_idx * o_stride + head_idx * 128 + d] = iluvatar_from_float<Tdata>((lg > 0.0f) ? (acc / lg) : 0.0f);
}

template <typename Tindex, typename Tdata>
bool try_launch_iluvatar_fast_decode_hd128(
    void *workspace,
    size_t workspace_size,
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_heads,
    size_t num_seqs,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride,
    cudaStream_t stream) {
    if (const char *env = std::getenv("INFINIOP_ILUVATAR_FAST_DECODE")) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0) {
            return false;
        }
    }
    if (num_heads == 0 || num_seqs == 0 || num_kv_heads == 0 || (num_heads % num_kv_heads) != 0) {
        return false;
    }
    if ((k_row_stride % 4) != 0 || (v_row_stride % 4) != 0
        || (k_head_stride % 4) != 0 || (v_head_stride % 4) != 0
        || (k_batch_stride % 4) != 0 || (v_batch_stride % 4) != 0
        || (q_stride % 4) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(q) & 7) != 0
        || (reinterpret_cast<uintptr_t>(k_cache) & 7) != 0
        || (reinterpret_cast<uintptr_t>(v_cache) & 7) != 0) {
        return false;
    }

    const size_t base_ctas = num_heads * num_seqs;
    // On BI-V150 (16 CUs), 32 CTAs x 1024t (16 warps/CTA = 32 warps/CU) saturates HBM at 530 GB/s
    // in a single kernel with zero split/combine overhead! For smaller batch (e.g. c=1, H=8 -> 8 CTAs),
    // split across KV pages so total CTAs >= 32 (all 16 CUs saturated).
    if (base_ctas >= 24) {
        dim3 grid(static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs), 1);
        iluvatarDecodeHd128Sw32Kernel<Tindex, Tdata, 1024, 2, false><<<grid, 1024, 0, stream>>>(
            out, nullptr, nullptr, nullptr,
            q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
            static_cast<int>(num_kv_heads), scale,
            static_cast<int>(max_num_blocks_per_seq), static_cast<int>(page_block_size),
            q_stride, k_batch_stride, k_row_stride, k_head_stride,
            v_batch_stride, v_row_stride, v_head_stride, o_stride, 1);
        return true;
    }

    int splits = 4;
    if (base_ctas >= 12) {
        splits = 2;
    } else if (base_ctas < 6 && kMaxSplits >= 8) {
        splits = 8;
    }
    if (splits > kMaxSplits) {
        splits = kMaxSplits;
    }
    const size_t n = base_ctas;
    const size_t acc_elems = static_cast<size_t>(kMaxSplits) * n * 128;
    const size_t m_elems = static_cast<size_t>(kMaxSplits) * n;
    const size_t l_elems = static_cast<size_t>(kMaxSplits) * n;
    const size_t needed_bytes = (acc_elems + m_elems + l_elems) * sizeof(float);
    if (workspace != nullptr && workspace_size >= needed_bytes && splits > 1) {
        float *ws = static_cast<float *>(workspace);
        float *p_acc = ws;
        float *p_m = p_acc + acc_elems;
        float *p_l = p_m + m_elems;
        dim3 grid_s(static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs), static_cast<uint32_t>(splits));
        auto launch = [&](auto pairwise, auto packed, auto shared) {
            iluvatarDecodeHd128Sw32Kernel<Tindex, Tdata, 512, 4, true, decltype(pairwise)::value, decltype(packed)::value, decltype(shared)::value><<<grid_s, 512, 0, stream>>>(
                nullptr, p_acc, p_m, p_l,
                q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
                static_cast<int>(num_kv_heads), scale,
                static_cast<int>(max_num_blocks_per_seq), static_cast<int>(page_block_size),
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride, splits);
        };
        const bool gqa = num_heads / num_kv_heads == 4;
        if constexpr (std::is_same_v<Tdata, __nv_bfloat16> && std::is_same_v<Tindex, int32_t>) {
            const bool packed = num_seqs == 1 && page_block_size == 256 && !alibi_slopes
                             && k_row_stride == 128 && v_row_stride == 128;
            if (packed && num_heads == 4 && num_kv_heads == 1) {
                if (k_batch_stride == 256 * 128 && max_num_blocks_per_seq >= 64 && max_num_blocks_per_seq <= 512
                    && workspace_size >= needed_bytes + 4 * max_num_blocks_per_seq * 256 * sizeof(float)) {
                    iluvatarGqaScores<<<512, 256, 0, stream>>>(
                        q, k_cache, block_tables, cache_lens, static_cast<int>(max_num_blocks_per_seq) * 256, p_l + l_elems);
                    launch(std::true_type{}, std::true_type{}, std::true_type{});
                } else {
                    launch(std::true_type{}, std::true_type{}, std::false_type{});
                }
            } else if (packed && num_heads == 8 && num_kv_heads == num_heads && max_num_blocks_per_seq > 64) {
                grid_s.z = kMaxSplits;
                launch(std::false_type{}, std::true_type{}, std::false_type{});
            } else if (gqa) {
                launch(std::true_type{}, std::false_type{}, std::false_type{});
            } else {
                launch(std::false_type{}, std::false_type{}, std::false_type{});
            }
        } else if (gqa) {
            launch(std::is_same<Tdata, __nv_bfloat16>{}, std::false_type{}, std::false_type{});
        } else {
            launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
        dim3 grid_c(static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs), 1);
        iluvatarDecodeHd128CombineKernel<Tdata><<<grid_c, 128, 0, stream>>>(
            out, p_acc, p_m, p_l, static_cast<int>(grid_s.z), o_stride);
        return true;
    }

    dim3 grid(static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs), 1);
    iluvatarDecodeHd128Sw32Kernel<Tindex, Tdata, 1024, 2, false><<<grid, 1024, 0, stream>>>(
        out, nullptr, nullptr, nullptr,
        q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes,
        static_cast<int>(num_kv_heads), scale,
        static_cast<int>(max_num_blocks_per_seq), static_cast<int>(page_block_size),
        q_stride, k_batch_stride, k_row_stride, k_head_stride,
        v_batch_stride, v_row_stride, v_head_stride, o_stride, 1);
    return true;
}

} // namespace
#endif

template <typename Tindex>
infiniStatus_t launch_decode_hd128_impl(
    void *workspace,
    size_t workspace_size,
    void *out,
    const void *q,
    const void *k_cache,
    const void *v_cache,
    infiniDtype_t dtype,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const float *alibi_slopes,
    size_t num_heads,
    size_t num_seqs,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride,
    cudaStream_t stream) {

#if defined(ENABLE_ILUVATAR_API)
    if (dtype == INFINI_DTYPE_BF16 || dtype == INFINI_DTYPE_F16) {
        int gpu_slot = -1;
        if (infinirt_prof::is_active()) {
            int dev_id = 0;
            if (infinirtGetDevice(nullptr, &dev_id) == INFINI_STATUS_SUCCESS && dev_id == 0) {
                static thread_local uint32_t pa_seq = 0;
                if ((pa_seq++ & 3u) == 0u) {
                    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status == cudaStreamCaptureStatusNone) {
                        gpu_slot = infinirtSpecProfAsyncBegin(
                            0, static_cast<infinirtStream_t>(stream), INFINI_PROF_LOWPREC_HIT,
                            INFINI_PROF_LAYER_DEVICE_TRACE,
                            static_cast<int32_t>(num_seqs), static_cast<int32_t>(num_heads),
                            static_cast<int32_t>(num_kv_heads), "bf16_paged_attn_decode");
                    }
                }
            }
        }
        bool ok = false;
        if (dtype == INFINI_DTYPE_BF16) {
            ok = try_launch_iluvatar_fast_decode_hd128<Tindex, __nv_bfloat16>(
                workspace, workspace_size,
                static_cast<__nv_bfloat16 *>(out),
                static_cast<const __nv_bfloat16 *>(q),
                static_cast<const __nv_bfloat16 *>(k_cache),
                static_cast<const __nv_bfloat16 *>(v_cache),
                block_tables, cache_lens, alibi_slopes,
                num_heads, num_seqs, num_kv_heads, scale,
                max_num_blocks_per_seq, page_block_size,
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride, stream);
        } else {
            ok = try_launch_iluvatar_fast_decode_hd128<Tindex, half>(
                workspace, workspace_size,
                static_cast<half *>(out),
                static_cast<const half *>(q),
                static_cast<const half *>(k_cache),
                static_cast<const half *>(v_cache),
                block_tables, cache_lens, alibi_slopes,
                num_heads, num_seqs, num_kv_heads, scale,
                max_num_blocks_per_seq, page_block_size,
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride, stream);
        }
        if (gpu_slot >= 0) {
            infinirtSpecProfAsyncEnd(gpu_slot, static_cast<infinirtStream_t>(stream));
        }
        if (ok) {
            return INFINI_STATUS_SUCCESS;
        }
    }
#endif

    // Default decode config (2026-01-22):
    //   decode_flash_cta8_64_gqa_splitkv_4
    // Users can override any knob via the corresponding INFINIOP_FLASH_* env vars.
    bool use_cta = true;
    if (const char *env = std::getenv("INFINIOP_FLASH_DECODE_KERNEL")) {
        // Backward-compatible: any non-"cta" value means "warp".
        use_cta = (std::strcmp(env, "cta") == 0);
    }
    bool use_gqa_fused = true;
    if (const char *env = std::getenv("INFINIOP_FLASH_GQA_FUSED")) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0) {
            use_gqa_fused = false;
        } else {
            use_gqa_fused = (std::strcmp(env, "1") == 0) || (std::strcmp(env, "true") == 0);
        }
    }
    int cta_tile = 8;
    if (const char *env = std::getenv("INFINIOP_FLASH_CTA_TILE")) {
        const int v = std::atoi(env);
        if (v == 8 || v == 16) {
            cta_tile = v;
        }
    }
    int cta_threads = 64;
    if (const char *env = std::getenv("INFINIOP_FLASH_CTA_THREADS")) {
        const int v = std::atoi(env);
        if (v == 32 || v == 64) {
            cta_threads = v;
        }
    }
    dim3 block(use_cta ? static_cast<uint32_t>(cta_threads) : 32);

    bool use_split = true;
    bool use_split_auto = false;
    if (const char *env = std::getenv("INFINIOP_FLASH_DECODE_SPLITKV")) {
        if (std::strcmp(env, "auto") == 0) {
            use_split_auto = true;
            use_split = false;
        } else {
            if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0) {
                use_split = false;
            } else {
                use_split = (std::strcmp(env, "1") == 0) || (std::strcmp(env, "true") == 0);
            }
        }
    }
    int num_splits = 4;
    bool fixed_num_splits = true;
    if (const char *env = std::getenv("INFINIOP_FLASH_NUM_SPLITS")) {
        if (std::strcmp(env, "auto") == 0) {
            fixed_num_splits = false;
        } else {
            num_splits = std::atoi(env);
            fixed_num_splits = (num_splits > 0);
        }
    }
    if (num_splits < 1) {
        num_splits = 1;
    }
    if (num_splits > kMaxSplits) {
        num_splits = kMaxSplits;
    }

    const bool debug_dispatch = envBool("INFINIOP_FLASH_DEBUG_DISPATCH");
    auto dump_dispatch = [&](const char *path) {
        if (!debug_dispatch) {
            return;
        }
        // Avoid spamming: only print when the key dispatch signature changes.
        struct Sig {
            const char *path;
            int dtype;
            size_t heads;
            size_t kv_heads;
            size_t seqs;
            size_t pbs;
            size_t max_blocks;
            int cta_tile;
            int cta_threads;
            int split;
            int split_auto;
            int num_splits;
            int fixed;
            int gqa_fused;
        };
        static Sig last{};
        static bool has_last = false;

        Sig cur{
            path,
            static_cast<int>(dtype),
            num_heads,
            num_kv_heads,
            num_seqs,
            page_block_size,
            max_num_blocks_per_seq,
            cta_tile,
            cta_threads,
            static_cast<int>(use_split),
            static_cast<int>(use_split_auto),
            num_splits,
            static_cast<int>(fixed_num_splits),
            static_cast<int>(use_gqa_fused),
        };

        if (has_last && cur.path == last.path && cur.dtype == last.dtype && cur.heads == last.heads && cur.kv_heads == last.kv_heads && cur.seqs == last.seqs && cur.pbs == last.pbs && cur.max_blocks == last.max_blocks && cur.cta_tile == last.cta_tile && cur.cta_threads == last.cta_threads && cur.split == last.split && cur.split_auto == last.split_auto && cur.num_splits == last.num_splits && cur.fixed == last.fixed && cur.gqa_fused == last.gqa_fused) {
            return;
        }
        last = cur;
        has_last = true;

        fprintf(stderr,
                "[INFINIOP][paged_attention][hd128] dispatch: path=%s dtype=%d heads=%zu kv_heads=%zu seqs=%zu "
                "pbs=%zu max_blocks=%zu cta_tile=%d cta_threads=%d split=%d split_auto=%d num_splits=%d fixed=%d gqa_fused=%d\n",
                path, static_cast<int>(dtype), num_heads, num_kv_heads, num_seqs,
                page_block_size, max_num_blocks_per_seq, cta_tile, cta_threads,
                static_cast<int>(use_split), static_cast<int>(use_split_auto), num_splits, static_cast<int>(fixed_num_splits),
                static_cast<int>(use_gqa_fused));
    };

    // Split-kv auto mode: decide whether to split based on a heuristic.
    if (use_split_auto) {
        // Approximate seqlen_k by the per-seq KV capacity (paged KV upper bound).
        const size_t seqlen_k = max_num_blocks_per_seq * page_block_size;
        const int sm_count = getSmCount();
        num_splits = chooseNumSplitsHeuristic(num_heads, num_seqs, seqlen_k, sm_count);
        if (const char *dbg = std::getenv("INFINIOP_FLASH_DEBUG_SPLITS")) {
            if (std::strcmp(dbg, "1") == 0 || std::strcmp(dbg, "true") == 0) {
                static size_t last_seqlen_k = 0;
                if (last_seqlen_k != seqlen_k) {
                    last_seqlen_k = seqlen_k;
                    fprintf(stderr,
                            "[INFINIOP][paged_attention] splitkv auto(mode): sm=%d heads=%zu seqs=%zu seqlen_k~%zu -> num_splits=%d\n",
                            sm_count, num_heads, num_seqs, seqlen_k, num_splits);
                }
            }
        }
        // If auto picks 1, fall back to non-split to avoid extra workspace and kernel overhead.
        use_split = (num_splits > 1);
    }

    // const bool debug_dispatch = [] {
    //     if (const char *env = std::getenv("INFINIOP_FLASH_DEBUG_DISPATCH")) {
    //         return (std::strcmp(env, "1") == 0) || (std::strcmp(env, "true") == 0);
    //     }
    //     return false;
    // }();

    // const char *selected_path = "unknown";

    // Optional: fuse GQA groups (4) when seqlen_q=1 decode and alibi is disabled.
    // This reuses K/V loads across query heads that share the same KV head.
    // Controlled by INFINIOP_FLASH_GQA_FUSED (default: enabled).
    if (use_gqa_fused && use_cta && !use_split && alibi_slopes == nullptr && num_kv_heads > 0 && num_heads == num_kv_heads * 4) {
        dump_dispatch("cta_gqa_fused");
        dim3 grid_gqa(static_cast<uint64_t>(num_kv_heads), static_cast<uint64_t>(num_seqs), 1);
        if (dtype == INFINI_DTYPE_F16) {
            flashAttentionDecodeHd128CtaGqa4<Tindex, half><<<grid_gqa, 64, 0, stream>>>(
                static_cast<half *>(out),
                static_cast<const half *>(q),
                static_cast<const half *>(k_cache),
                static_cast<const half *>(v_cache),
                block_tables, cache_lens, nullptr,
                num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride);
            return INFINI_STATUS_SUCCESS;
        }
        if (dtype == INFINI_DTYPE_BF16) {
            flashAttentionDecodeHd128CtaGqa4<Tindex, __nv_bfloat16><<<grid_gqa, 64, 0, stream>>>(
                static_cast<__nv_bfloat16 *>(out),
                static_cast<const __nv_bfloat16 *>(q),
                static_cast<const __nv_bfloat16 *>(k_cache),
                static_cast<const __nv_bfloat16 *>(v_cache),
                block_tables, cache_lens, nullptr,
                num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride);
            return INFINI_STATUS_SUCCESS;
        }
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

    dim3 grid(static_cast<uint64_t>(num_heads), static_cast<uint64_t>(num_seqs), 1);
    if (use_split) {
        dump_dispatch(use_cta ? "splitkv_cta" : "splitkv_warp");
        // }
        if (!fixed_num_splits) {
            // Approximate seqlen_k by the per-seq KV capacity (paged KV upper bound).
            const size_t seqlen_k = max_num_blocks_per_seq * page_block_size;
            const int sm_count = getSmCount();
            num_splits = chooseNumSplitsHeuristic(num_heads, num_seqs, seqlen_k, sm_count);
            if (const char *dbg = std::getenv("INFINIOP_FLASH_DEBUG_SPLITS")) {
                if (std::strcmp(dbg, "1") == 0 || std::strcmp(dbg, "true") == 0) {
                    static size_t last_seqlen_k = 0;
                    if (last_seqlen_k != seqlen_k) {
                        last_seqlen_k = seqlen_k;
                        fprintf(stderr,
                                "[INFINIOP][paged_attention] splitkv auto: sm=%d heads=%zu seqs=%zu seqlen_k~%zu -> num_splits=%d\n",
                                sm_count, num_heads, num_seqs, seqlen_k, num_splits);
                    }
                }
            }
        }

        const size_t n = num_seqs * num_heads;
        const size_t acc_elems = static_cast<size_t>(kMaxSplits) * n * 128;
        const size_t m_elems = static_cast<size_t>(kMaxSplits) * n;
        const size_t l_elems = static_cast<size_t>(kMaxSplits) * n;
        const size_t needed_bytes = (acc_elems + m_elems + l_elems) * sizeof(float);
        if (workspace == nullptr || workspace_size < needed_bytes) {
            return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
        }
        float *ws = static_cast<float *>(workspace);
        float *partial_acc = ws;
        float *partial_m = partial_acc + acc_elems;
        float *partial_l = partial_m + m_elems;

        dim3 grid_split(static_cast<uint64_t>(num_heads), static_cast<uint64_t>(num_seqs), static_cast<uint64_t>(num_splits));
        dim3 block_split(use_cta ? static_cast<uint32_t>(cta_threads) : 32);

        if (dtype == INFINI_DTYPE_F16) {
            if (use_cta) {
                if (cta_threads == 32) {
                    if (cta_tile == 16) {
                        flashAttentionDecodeHd128SplitKvCta32Tile16<Tindex, half><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const half *>(q),
                            static_cast<const half *>(k_cache),
                            static_cast<const half *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    } else {
                        flashAttentionDecodeHd128SplitKvCta32<Tindex, half><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const half *>(q),
                            static_cast<const half *>(k_cache),
                            static_cast<const half *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    }
                } else {
                    if (cta_tile == 16) {
                        flashAttentionDecodeHd128SplitKvCtaTile16<Tindex, half><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const half *>(q),
                            static_cast<const half *>(k_cache),
                            static_cast<const half *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    } else {
                        flashAttentionDecodeHd128SplitKvCta<Tindex, half><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const half *>(q),
                            static_cast<const half *>(k_cache),
                            static_cast<const half *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    }
                }
            } else {
                flashAttentionDecodeHd128SplitKv<Tindex, half><<<grid_split, block_split, 0, stream>>>(
                    partial_acc, partial_m, partial_l,
                    static_cast<const half *>(q),
                    static_cast<const half *>(k_cache),
                    static_cast<const half *>(v_cache),
                    block_tables, cache_lens, alibi_slopes,
                    num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                    q_stride, k_batch_stride, k_row_stride, k_head_stride,
                    v_batch_stride, v_row_stride, v_head_stride, num_splits);
            }
            flashAttentionDecodeHd128SplitKvCombine<half><<<grid, 32, 0, stream>>>(
                static_cast<half *>(out), partial_acc, partial_m, partial_l, num_splits, o_stride);
            return INFINI_STATUS_SUCCESS;
        }
        if (dtype == INFINI_DTYPE_BF16) {
            if (use_cta) {
                if (cta_threads == 32) {
                    if (cta_tile == 16) {
                        flashAttentionDecodeHd128SplitKvCta32Tile16<Tindex, __nv_bfloat16><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const __nv_bfloat16 *>(q),
                            static_cast<const __nv_bfloat16 *>(k_cache),
                            static_cast<const __nv_bfloat16 *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    } else {
                        flashAttentionDecodeHd128SplitKvCta32<Tindex, __nv_bfloat16><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const __nv_bfloat16 *>(q),
                            static_cast<const __nv_bfloat16 *>(k_cache),
                            static_cast<const __nv_bfloat16 *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    }
                } else {
                    if (cta_tile == 16) {
                        flashAttentionDecodeHd128SplitKvCtaTile16<Tindex, __nv_bfloat16><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const __nv_bfloat16 *>(q),
                            static_cast<const __nv_bfloat16 *>(k_cache),
                            static_cast<const __nv_bfloat16 *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    } else {
                        flashAttentionDecodeHd128SplitKvCta<Tindex, __nv_bfloat16><<<grid_split, block_split, 0, stream>>>(
                            partial_acc, partial_m, partial_l,
                            static_cast<const __nv_bfloat16 *>(q),
                            static_cast<const __nv_bfloat16 *>(k_cache),
                            static_cast<const __nv_bfloat16 *>(v_cache),
                            block_tables, cache_lens, alibi_slopes,
                            num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                            q_stride, k_batch_stride, k_row_stride, k_head_stride,
                            v_batch_stride, v_row_stride, v_head_stride, num_splits);
                    }
                }
            } else {
                flashAttentionDecodeHd128SplitKv<Tindex, __nv_bfloat16><<<grid_split, block_split, 0, stream>>>(
                    partial_acc, partial_m, partial_l,
                    static_cast<const __nv_bfloat16 *>(q),
                    static_cast<const __nv_bfloat16 *>(k_cache),
                    static_cast<const __nv_bfloat16 *>(v_cache),
                    block_tables, cache_lens, alibi_slopes,
                    num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                    q_stride, k_batch_stride, k_row_stride, k_head_stride,
                    v_batch_stride, v_row_stride, v_head_stride, num_splits);
            }
            flashAttentionDecodeHd128SplitKvCombine<__nv_bfloat16><<<grid, 32, 0, stream>>>(
                static_cast<__nv_bfloat16 *>(out), partial_acc, partial_m, partial_l, num_splits, o_stride);
            return INFINI_STATUS_SUCCESS;
        }
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

    dump_dispatch(use_cta ? "cta_nosplit" : "warp_nosplit");

    if (dtype == INFINI_DTYPE_F16) {
        if (use_cta) {
            if (cta_tile == 16) {
                if (cta_threads == 32) {
                    flashAttentionDecodeHd128Cta32Tile16<Tindex, half><<<grid, block, 0, stream>>>(
                        static_cast<half *>(out),
                        static_cast<const half *>(q),
                        static_cast<const half *>(k_cache),
                        static_cast<const half *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                } else {
                    flashAttentionDecodeHd128CtaTile16<Tindex, half><<<grid, block, 0, stream>>>(
                        static_cast<half *>(out),
                        static_cast<const half *>(q),
                        static_cast<const half *>(k_cache),
                        static_cast<const half *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                }
            } else {
                if (cta_threads == 32) {
                    flashAttentionDecodeHd128Cta32<Tindex, half><<<grid, block, 0, stream>>>(
                        static_cast<half *>(out),
                        static_cast<const half *>(q),
                        static_cast<const half *>(k_cache),
                        static_cast<const half *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                } else {
                    flashAttentionDecodeHd128Cta<Tindex, half><<<grid, block, 0, stream>>>(
                        static_cast<half *>(out),
                        static_cast<const half *>(q),
                        static_cast<const half *>(k_cache),
                        static_cast<const half *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                }
            }
        } else {
            flashAttentionDecodeHd128Warp<Tindex, half><<<grid, block, 0, stream>>>(
                static_cast<half *>(out),
                static_cast<const half *>(q),
                static_cast<const half *>(k_cache),
                static_cast<const half *>(v_cache),
                block_tables, cache_lens, alibi_slopes,
                num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride);
        }
        return INFINI_STATUS_SUCCESS;
    }
    if (dtype == INFINI_DTYPE_BF16) {
        if (use_cta) {
            if (cta_tile == 16) {
                if (cta_threads == 32) {
                    flashAttentionDecodeHd128Cta32Tile16<Tindex, __nv_bfloat16><<<grid, block, 0, stream>>>(
                        static_cast<__nv_bfloat16 *>(out),
                        static_cast<const __nv_bfloat16 *>(q),
                        static_cast<const __nv_bfloat16 *>(k_cache),
                        static_cast<const __nv_bfloat16 *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                } else {
                    flashAttentionDecodeHd128CtaTile16<Tindex, __nv_bfloat16><<<grid, block, 0, stream>>>(
                        static_cast<__nv_bfloat16 *>(out),
                        static_cast<const __nv_bfloat16 *>(q),
                        static_cast<const __nv_bfloat16 *>(k_cache),
                        static_cast<const __nv_bfloat16 *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                }
            } else {
                if (cta_threads == 32) {
                    flashAttentionDecodeHd128Cta32<Tindex, __nv_bfloat16><<<grid, block, 0, stream>>>(
                        static_cast<__nv_bfloat16 *>(out),
                        static_cast<const __nv_bfloat16 *>(q),
                        static_cast<const __nv_bfloat16 *>(k_cache),
                        static_cast<const __nv_bfloat16 *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                } else {
                    flashAttentionDecodeHd128Cta<Tindex, __nv_bfloat16><<<grid, block, 0, stream>>>(
                        static_cast<__nv_bfloat16 *>(out),
                        static_cast<const __nv_bfloat16 *>(q),
                        static_cast<const __nv_bfloat16 *>(k_cache),
                        static_cast<const __nv_bfloat16 *>(v_cache),
                        block_tables, cache_lens, alibi_slopes,
                        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                        q_stride, k_batch_stride, k_row_stride, k_head_stride,
                        v_batch_stride, v_row_stride, v_head_stride, o_stride);
                }
            }
        } else {
            flashAttentionDecodeHd128Warp<Tindex, __nv_bfloat16><<<grid, block, 0, stream>>>(
                static_cast<__nv_bfloat16 *>(out),
                static_cast<const __nv_bfloat16 *>(q),
                static_cast<const __nv_bfloat16 *>(k_cache),
                static_cast<const __nv_bfloat16 *>(v_cache),
                block_tables, cache_lens, alibi_slopes,
                num_kv_heads, scale, max_num_blocks_per_seq, page_block_size,
                q_stride, k_batch_stride, k_row_stride, k_head_stride,
                v_batch_stride, v_row_stride, v_head_stride, o_stride);
        }
        return INFINI_STATUS_SUCCESS;
    }

    return INFINI_STATUS_BAD_TENSOR_DTYPE;
}

infiniStatus_t launch_decode_hd128_i64(
    void *workspace,
    size_t workspace_size,
    void *out,
    const void *q,
    const void *k_cache,
    const void *v_cache,
    infiniDtype_t dtype,
    const int64_t *block_tables,
    const int64_t *cache_lens,
    const float *alibi_slopes,
    size_t num_heads,
    size_t num_seqs,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride,
    cudaStream_t stream) {
    return launch_decode_hd128_impl<int64_t>(
        workspace, workspace_size,
        out, q, k_cache, v_cache, dtype, block_tables, cache_lens, alibi_slopes, num_heads, num_seqs,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride, k_batch_stride, k_row_stride,
        k_head_stride, v_batch_stride, v_row_stride, v_head_stride, o_stride, stream);
}

infiniStatus_t launch_decode_hd128_i32(
    void *workspace,
    size_t workspace_size,
    void *out,
    const void *q,
    const void *k_cache,
    const void *v_cache,
    infiniDtype_t dtype,
    const int32_t *block_tables,
    const int32_t *cache_lens,
    const float *alibi_slopes,
    size_t num_heads,
    size_t num_seqs,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride,
    cudaStream_t stream) {
    return launch_decode_hd128_impl<int32_t>(
        workspace, workspace_size,
        out, q, k_cache, v_cache, dtype, block_tables, cache_lens, alibi_slopes, num_heads, num_seqs,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride, k_batch_stride, k_row_stride,
        k_head_stride, v_batch_stride, v_row_stride, v_head_stride, o_stride, stream);
}

infiniStatus_t launch_decode_hd128_u32(
    void *workspace,
    size_t workspace_size,
    void *out,
    const void *q,
    const void *k_cache,
    const void *v_cache,
    infiniDtype_t dtype,
    const uint32_t *block_tables,
    const uint32_t *cache_lens,
    const float *alibi_slopes,
    size_t num_heads,
    size_t num_seqs,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    ptrdiff_t q_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t o_stride,
    cudaStream_t stream) {
    return launch_decode_hd128_impl<uint32_t>(
        workspace, workspace_size,
        out, q, k_cache, v_cache, dtype, block_tables, cache_lens, alibi_slopes, num_heads, num_seqs,
        num_kv_heads, scale, max_num_blocks_per_seq, page_block_size, q_stride, k_batch_stride, k_row_stride,
        k_head_stride, v_batch_stride, v_row_stride, v_head_stride, o_stride, stream);
}

} // namespace op::paged_attention::nvidia
