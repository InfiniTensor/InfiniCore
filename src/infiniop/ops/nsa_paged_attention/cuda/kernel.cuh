#ifndef __NSA_PAGED_ATTENTION_CUDA_KERNEL_CUH__
#define __NSA_PAGED_ATTENTION_CUDA_KERNEL_CUH__

#include <cmath>
#include <cstddef>
#include <cstdint>
// On MetaX these headers do not exist; the equivalents come from
// devices/metax/metax_kernel_common.h, which the .maca translation unit
// includes before this one.
#if !defined(ENABLE_METAX_API)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace op::nsa_paged_attention::cuda {

template <typename T>
__device__ __forceinline__ float loadFloat(const T *ptr) {
    return static_cast<float>(*ptr);
}

template <>
__device__ __forceinline__ float loadFloat<__half>(const __half *ptr) {
    return __half2float(*ptr);
}

template <>
__device__ __forceinline__ float loadFloat<__nv_bfloat16>(const __nv_bfloat16 *ptr) {
    return __bfloat162float(*ptr);
}

template <typename T>
__device__ __forceinline__ void loadFloat2(const T *ptr, float &v0, float &v1) {
    v0 = loadFloat(ptr);
    v1 = loadFloat(ptr + 1);
}

template <>
__device__ __forceinline__ void loadFloat2<__half>(const __half *ptr, float &v0, float &v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const __half2 h2 = *reinterpret_cast<const __half2 *>(ptr);
        const float2 f2 = __half22float2(h2);
        v0 = f2.x;
        v1 = f2.y;
    } else {
        v0 = __half2float(ptr[0]);
        v1 = __half2float(ptr[1]);
    }
}

template <>
__device__ __forceinline__ void loadFloat2<__nv_bfloat16>(const __nv_bfloat16 *ptr, float &v0, float &v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162 *>(ptr);
        const float2 f2 = __bfloat1622float2(b2);
        v0 = f2.x;
        v1 = f2.y;
    } else {
        v0 = __bfloat162float(ptr[0]);
        v1 = __bfloat162float(ptr[1]);
    }
}

template <typename T>
__device__ __forceinline__ void loadFloat4(const T *ptr, float out[4]) {
    loadFloat2(ptr, out[0], out[1]);
    loadFloat2(ptr + 2, out[2], out[3]);
}

template <>
__device__ __forceinline__ void loadFloat4<__half>(const __half *ptr, float out[4]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
        const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        loadFloat2(ptr, out[0], out[1]);
        loadFloat2(ptr + 2, out[2], out[3]);
    }
}

template <>
__device__ __forceinline__ void loadFloat4<__nv_bfloat16>(const __nv_bfloat16 *ptr, float out[4]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        loadFloat2(ptr, out[0], out[1]);
        loadFloat2(ptr + 2, out[2], out[3]);
    }
}

template <typename T>
__device__ __forceinline__ void storeFloat(T *ptr, float value) {
    *ptr = static_cast<T>(value);
}

template <>
__device__ __forceinline__ void storeFloat<__half>(__half *ptr, float value) {
    *ptr = __float2half(value);
}

template <>
__device__ __forceinline__ void storeFloat<__nv_bfloat16>(__nv_bfloat16 *ptr, float value) {
    *ptr = __float2bfloat16(value);
}

template <typename T>
__device__ __forceinline__ void storeFloat2(T *ptr, float v0, float v1) {
    storeFloat(ptr, v0);
    storeFloat(ptr + 1, v1);
}

template <>
__device__ __forceinline__ void storeFloat2<__half>(__half *ptr, float v0, float v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<__half2 *>(ptr) = __floats2half2_rn(v0, v1);
    } else {
        ptr[0] = __float2half(v0);
        ptr[1] = __float2half(v1);
    }
}

template <>
__device__ __forceinline__ void storeFloat2<__nv_bfloat16>(__nv_bfloat16 *ptr, float v0, float v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<__nv_bfloat162 *>(ptr) = __floats2bfloat162_rn(v0, v1);
    } else {
        ptr[0] = __float2bfloat16(v0);
        ptr[1] = __float2bfloat16(v1);
    }
}

template <typename T>
__device__ __forceinline__ void storeFloat4(T *ptr, float v0, float v1, float v2, float v3) {
    storeFloat2(ptr, v0, v1);
    storeFloat2(ptr + 2, v2, v3);
}

template <>
__device__ __forceinline__ void storeFloat4<__half>(__half *ptr, float v0, float v1, float v2, float v3) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        uint2 raw;
        __half2 *h2 = reinterpret_cast<__half2 *>(&raw);
        h2[0] = __floats2half2_rn(v0, v1);
        h2[1] = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2 *>(ptr) = raw;
    } else {
        storeFloat2(ptr, v0, v1);
        storeFloat2(ptr + 2, v2, v3);
    }
}

template <>
__device__ __forceinline__ void storeFloat4<__nv_bfloat16>(__nv_bfloat16 *ptr, float v0, float v1, float v2, float v3) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        uint2 raw;
        __nv_bfloat162 *b2 = reinterpret_cast<__nv_bfloat162 *>(&raw);
        b2[0] = __floats2bfloat162_rn(v0, v1);
        b2[1] = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2 *>(ptr) = raw;
    } else {
        storeFloat2(ptr, v0, v1);
        storeFloat2(ptr + 2, v2, v3);
    }
}

// 32-lane sub-warps x 8 sub-warps = 256 threads (4 x 64-lane BI-V150 wavefronts).
// Shared-memory Top-K eliminates per-thread local-memory stack spills completely.
constexpr int kNsaWarpSize = 32;
constexpr int kNsaNumWarps = 8;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float warpReduceSumNsa(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    }
    return value;
}

__device__ __forceinline__ void onlineSoftmaxUpdate4(
    float score_log2,
    const float v_reg[4],
    float &m,
    float &l,
    float acc[4]) {
    if (score_log2 > m) {
        const float alpha = (l > 0.0f) ? exp2f(m - score_log2) : 0.0f;
        acc[0] = acc[0] * alpha + v_reg[0];
        acc[1] = acc[1] * alpha + v_reg[1];
        acc[2] = acc[2] * alpha + v_reg[2];
        acc[3] = acc[3] * alpha + v_reg[3];
        l = l * alpha + 1.0f;
        m = score_log2;
    } else {
        const float beta = exp2f(score_log2 - m);
        acc[0] += beta * v_reg[0];
        acc[1] += beta * v_reg[1];
        acc[2] += beta * v_reg[2];
        acc[3] += beta * v_reg[3];
        l += beta;
    }
}

template <typename Tindex, typename Tdata, typename Tgate, int kMaxSelectBlocks = 32>
__device__ void nsaPagedDecodeHd128Kernel(
    Tdata *out,
    const Tdata *q,
    const Tdata *k_cmp,
    const Tdata *v_cmp,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    const Tgate *gates,
    size_t num_heads,
    size_t num_kv_heads,
    float scale,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    size_t subblocks_per_page,
    int nsa_block_size,
    int window_size,
    int select_blocks,
    ptrdiff_t q_stride,
    ptrdiff_t q_head_stride,
    ptrdiff_t k_cmp_block_stride,
    ptrdiff_t k_cmp_head_stride,
    ptrdiff_t v_cmp_block_stride,
    ptrdiff_t v_cmp_head_stride,
    ptrdiff_t k_batch_stride,
    ptrdiff_t k_head_stride,
    ptrdiff_t k_row_stride,
    ptrdiff_t v_batch_stride,
    ptrdiff_t v_head_stride,
    ptrdiff_t v_row_stride,
    ptrdiff_t o_stride,
    ptrdiff_t o_head_stride,
    ptrdiff_t block_table_batch_stride,
    ptrdiff_t cache_lens_stride,
    ptrdiff_t gates_seq_stride,
    ptrdiff_t gates_branch_stride,
    ptrdiff_t gates_head_stride) {
    constexpr int kHeadDim = 128;
    constexpr int kVec = kHeadDim / kNsaWarpSize; // 4

    const size_t seq = static_cast<size_t>(blockIdx.x);
    const size_t head = static_cast<size_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp >= kNsaNumWarps) {
        return;
    }

    const int d_base = lane * kVec;
    const size_t kv_head = head / (num_heads / num_kv_heads);
    const uint32_t seq_len = static_cast<uint32_t>(cache_lens[seq * cache_lens_stride]);
    const uint32_t u_page_bs = static_cast<uint32_t>(page_block_size);
    const uint32_t u_nsa_bs = static_cast<uint32_t>(nsa_block_size);
    const uint32_t u_sub_per_page = static_cast<uint32_t>(subblocks_per_page);
    const uint32_t u_max_pages = static_cast<uint32_t>(max_num_blocks_per_seq);
    const bool sub_is_pow2 = (u_sub_per_page & (u_sub_per_page - 1u)) == 0u;
    const uint32_t sub_shift = sub_is_pow2 ? static_cast<uint32_t>(__ffs(u_sub_per_page) - 1) : 0u;
    const uint32_t sub_mask = u_sub_per_page - 1u;

    const Tindex *bt_row = block_tables + seq * block_table_batch_stride;

    // Load Q slice once (64-bit uint2) and pre-scale by scale * log2(e).
    float q_reg[kVec];
    loadFloat4(q + seq * q_stride + head * q_head_stride + d_base, q_reg);
    const float scale_log2 = scale * kLog2E;
    q_reg[0] *= scale_log2;
    q_reg[1] *= scale_log2;
    q_reg[2] *= scale_log2;
    q_reg[3] *= scale_log2;

    const int active_select_blocks = max(1, min(select_blocks, kMaxSelectBlocks));

    // Shared memory ONLY for Top-K candidates and bank-conflict-free warp merge (zero local-memory spills!).
    __shared__ float s_m[kNsaNumWarps];
    __shared__ float s_l[kNsaNumWarps];
    __shared__ float s_acc[kNsaNumWarps][kVec][kNsaWarpSize];
    __shared__ float s_cand_scores[kNsaNumWarps][kMaxSelectBlocks];
    __shared__ int s_cand_blocks[kNsaNumWarps][kMaxSelectBlocks];
    __shared__ float s_best_scores[kMaxSelectBlocks];
    __shared__ int s_top_blocks[kMaxSelectBlocks];

    auto merge_and_accum = [&](float local_m, float local_l, const float local_acc[kVec], float gate, float accum_out[kVec]) {
        if (lane == 0) {
            s_m[warp] = local_m;
            s_l[warp] = local_l;
        }
        s_acc[warp][0][lane] = local_acc[0];
        s_acc[warp][1][lane] = local_acc[1];
        s_acc[warp][2][lane] = local_acc[2];
        s_acc[warp][3][lane] = local_acc[3];
        __syncthreads();
        if (warp == 0) {
            float gm = s_m[0];
#pragma unroll
            for (int w = 1; w < kNsaNumWarps; ++w) {
                gm = fmaxf(gm, s_m[w]);
            }
            float gl = 0.0f;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
#pragma unroll
            for (int w = 0; w < kNsaNumWarps; ++w) {
                const float wl = s_l[w];
                if (wl > 0.0f) {
                    const float coeff = exp2f(s_m[w] - gm);
                    gl += wl * coeff;
                    g0 += s_acc[w][0][lane] * coeff;
                    g1 += s_acc[w][1][lane] * coeff;
                    g2 += s_acc[w][2][lane] * coeff;
                    g3 += s_acc[w][3][lane] * coeff;
                }
            }
            const float scale_out = (gl > 0.0f) ? (gate / gl) : 0.0f;
            accum_out[0] += g0 * scale_out;
            accum_out[1] += g1 * scale_out;
            accum_out[2] += g2 * scale_out;
            accum_out[3] += g3 * scale_out;
        }
    };

    float final_out[kVec] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float g_cmp = (warp == 0) ? loadFloat(gates + seq * gates_seq_stride + 0 * gates_branch_stride + head * gates_head_stride) : 0.0f;
    const float g_sel = (warp == 0) ? loadFloat(gates + seq * gates_seq_stride + 1 * gates_branch_stride + head * gates_head_stride) : 0.0f;
    const float g_swa = (warp == 0) ? loadFloat(gates + seq * gates_seq_stride + 2 * gates_branch_stride + head * gates_head_stride) : 0.0f;

    // =========================================================================
    // Branch 1: Compressed block attention + shared-memory per-warp Top-K
    // =========================================================================
    float comp_acc[kVec] = {0.0f, 0.0f, 0.0f, 0.0f};
    float comp_m = -INFINITY;
    float comp_l = 0.0f;

    if (lane == 0) {
        for (int i = 0; i < active_select_blocks; ++i) {
            s_cand_scores[warp][i] = -INFINITY;
            s_cand_blocks[warp][i] = -1;
        }
    }

    const Tdata *k_cmp_head_base = k_cmp + kv_head * k_cmp_head_stride + d_base;
    const Tdata *v_cmp_head_base = v_cmp + kv_head * v_cmp_head_stride + d_base;
    const uint32_t nsa_blocks = (seq_len + u_nsa_bs - 1u) / u_nsa_bs;

    for (uint32_t nsa_block = static_cast<uint32_t>(warp); nsa_block < nsa_blocks; nsa_block += kNsaNumWarps) {
        const uint32_t logical_page = sub_is_pow2 ? (nsa_block >> sub_shift) : (nsa_block / u_sub_per_page);
        if (logical_page >= u_max_pages) {
            continue;
        }
        const uint32_t subblock = sub_is_pow2 ? (nsa_block & sub_mask) : (nsa_block - logical_page * u_sub_per_page);
        const size_t physical = static_cast<size_t>(bt_row[logical_page]);
        const size_t cmp_block = physical * subblocks_per_page + subblock;

        float k_reg[kVec], v_reg[kVec];
        loadFloat4(k_cmp_head_base + cmp_block * k_cmp_block_stride, k_reg);
        loadFloat4(v_cmp_head_base + cmp_block * v_cmp_block_stride, v_reg);

        const float dot = q_reg[0] * k_reg[0] + q_reg[1] * k_reg[1] + q_reg[2] * k_reg[2] + q_reg[3] * k_reg[3];
        const float score = warpReduceSumNsa(dot);

        if (lane == 0 && score > s_cand_scores[warp][active_select_blocks - 1]) {
            int pos = active_select_blocks - 1;
            while (pos > 0 && score > s_cand_scores[warp][pos - 1]) {
                s_cand_scores[warp][pos] = s_cand_scores[warp][pos - 1];
                s_cand_blocks[warp][pos] = s_cand_blocks[warp][pos - 1];
                --pos;
            }
            s_cand_scores[warp][pos] = score;
            s_cand_blocks[warp][pos] = static_cast<int>(nsa_block);
        }

        onlineSoftmaxUpdate4(score, v_reg, comp_m, comp_l, comp_acc);
    }

    merge_and_accum(comp_m, comp_l, comp_acc, g_cmp, final_out);

    // Thread 0 merges the kNsaNumWarps * active_select_blocks candidates into s_top_blocks.
    if (tid == 0) {
        for (int i = 0; i < active_select_blocks; ++i) {
            s_best_scores[i] = -INFINITY;
            s_top_blocks[i] = -1;
        }
        for (int w = 0; w < kNsaNumWarps; ++w) {
            for (int i = 0; i < active_select_blocks; ++i) {
                const int blk = s_cand_blocks[w][i];
                if (blk < 0) {
                    break;
                }
                const float sc = s_cand_scores[w][i];
                if (sc > s_best_scores[active_select_blocks - 1]) {
                    int pos = active_select_blocks - 1;
                    while (pos > 0 && sc > s_best_scores[pos - 1]) {
                        s_best_scores[pos] = s_best_scores[pos - 1];
                        s_top_blocks[pos] = s_top_blocks[pos - 1];
                        --pos;
                    }
                    s_best_scores[pos] = sc;
                    s_top_blocks[pos] = blk;
                }
            }
        }
    }
    __syncthreads();

    // =========================================================================
    // Branch 2: Selected fine-grained blocks (ALL 8 warps active, zero inner div)
    // =========================================================================
    const Tdata *k_cache_head_base = k_cache + kv_head * k_head_stride + d_base;
    const Tdata *v_cache_head_base = v_cache + kv_head * v_head_stride + d_base;

    float sel_acc[kVec] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sel_m = -INFINITY;
    float sel_l = 0.0f;

    const int valid_sel_blocks = min(active_select_blocks, static_cast<int>(nsa_blocks));
    const bool split_within_block = (valid_sel_blocks > 0) && (valid_sel_blocks <= kNsaNumWarps) && ((kNsaNumWarps % valid_sel_blocks) == 0);
    if (split_within_block) {
        const int warps_per_blk = kNsaNumWarps / valid_sel_blocks;
        const int sel_idx = warp / warps_per_blk;
        const int sub_w = warp - sel_idx * warps_per_blk;
        const int nsa_block = s_top_blocks[sel_idx];
        if (nsa_block >= 0) {
            const uint32_t u_blk = static_cast<uint32_t>(nsa_block);
            const uint32_t tok_begin = u_blk * u_nsa_bs;
            const uint32_t valid_len = (tok_begin < seq_len) ? min(u_nsa_bs, seq_len - tok_begin) : 0u;
            const uint32_t chunk = (u_nsa_bs + static_cast<uint32_t>(warps_per_blk) - 1u) / static_cast<uint32_t>(warps_per_blk);
            const uint32_t off_begin = static_cast<uint32_t>(sub_w) * chunk;
            const uint32_t off_end = min(off_begin + chunk, valid_len);
            if (off_begin < off_end) {
                const uint32_t logical_page = sub_is_pow2 ? (u_blk >> sub_shift) : (u_blk / u_sub_per_page);
                if (logical_page < u_max_pages) {
                    const uint32_t subblock = sub_is_pow2 ? (u_blk & sub_mask) : (u_blk - logical_page * u_sub_per_page);
                    const size_t phys = static_cast<size_t>(bt_row[logical_page]);
                    const uint32_t row_start = subblock * u_nsa_bs + off_begin;
                    const uint32_t n_rows = off_end - off_begin;
                    const Tdata *k_ptr = k_cache_head_base + phys * k_batch_stride + static_cast<size_t>(row_start) * k_row_stride;
                    const Tdata *v_ptr = v_cache_head_base + phys * v_batch_stride + static_cast<size_t>(row_start) * v_row_stride;
                    for (uint32_t r = 0; r < n_rows; ++r) {
                        float k_reg[kVec], v_reg[kVec];
                        loadFloat4(k_ptr, k_reg);
                        loadFloat4(v_ptr, v_reg);
                        k_ptr += k_row_stride;
                        v_ptr += v_row_stride;
                        const float dot = q_reg[0] * k_reg[0] + q_reg[1] * k_reg[1] + q_reg[2] * k_reg[2] + q_reg[3] * k_reg[3];
                        const float score = warpReduceSumNsa(dot);
                        onlineSoftmaxUpdate4(score, v_reg, sel_m, sel_l, sel_acc);
                    }
                }
            }
        }
    } else {
        for (int selected = warp; selected < active_select_blocks; selected += kNsaNumWarps) {
            const int nsa_block = s_top_blocks[selected];
            if (nsa_block < 0) {
                continue;
            }
            const uint32_t u_blk = static_cast<uint32_t>(nsa_block);
            const uint32_t tok_begin = u_blk * u_nsa_bs;
            if (tok_begin >= seq_len) {
                continue;
            }
            const uint32_t logical_page = sub_is_pow2 ? (u_blk >> sub_shift) : (u_blk / u_sub_per_page);
            if (logical_page >= u_max_pages) {
                continue;
            }
            const uint32_t subblock = sub_is_pow2 ? (u_blk & sub_mask) : (u_blk - logical_page * u_sub_per_page);
            const size_t phys = static_cast<size_t>(bt_row[logical_page]);
            const uint32_t row_start = subblock * u_nsa_bs;
            const uint32_t n_rows = min(u_nsa_bs, seq_len - tok_begin);
            const Tdata *k_ptr = k_cache_head_base + phys * k_batch_stride + static_cast<size_t>(row_start) * k_row_stride;
            const Tdata *v_ptr = v_cache_head_base + phys * v_batch_stride + static_cast<size_t>(row_start) * v_row_stride;
            for (uint32_t r = 0; r < n_rows; ++r) {
                float k_reg[kVec], v_reg[kVec];
                loadFloat4(k_ptr, k_reg);
                loadFloat4(v_ptr, v_reg);
                k_ptr += k_row_stride;
                v_ptr += v_row_stride;
                const float dot = q_reg[0] * k_reg[0] + q_reg[1] * k_reg[1] + q_reg[2] * k_reg[2] + q_reg[3] * k_reg[3];
                const float score = warpReduceSumNsa(dot);
                onlineSoftmaxUpdate4(score, v_reg, sel_m, sel_l, sel_acc);
            }
        }
    }

    merge_and_accum(sel_m, sel_l, sel_acc, g_sel, final_out);
    __syncthreads();

    // =========================================================================
    // Branch 3: Sliding window attention (hoisted page lookup, zero inner div)
    // =========================================================================
    float win_acc[kVec] = {0.0f, 0.0f, 0.0f, 0.0f};
    float win_m = -INFINITY;
    float win_l = 0.0f;

    const uint32_t u_win = (window_size > 0) ? static_cast<uint32_t>(window_size) : 0u;
    const uint32_t win_begin = (u_win > 0u) ? ((seq_len > u_win) ? (seq_len - u_win) : 0u) : seq_len;
    const uint32_t win_len = seq_len - win_begin;
    const uint32_t chunk = (win_len + kNsaNumWarps - 1u) / kNsaNumWarps;
    const uint32_t w_start = win_begin + static_cast<uint32_t>(warp) * chunk;
    const uint32_t w_end = min(seq_len, w_start + chunk);

    if (w_start < w_end) {
        uint32_t tok = w_start;
        uint32_t logical_block = tok / u_page_bs;
        uint32_t block_offset = tok - logical_block * u_page_bs;
        while (tok < w_end && logical_block < u_max_pages) {
            const size_t phys = static_cast<size_t>(bt_row[logical_block]);
            const uint32_t seg = min(w_end - tok, u_page_bs - block_offset);
            const Tdata *k_ptr = k_cache_head_base + phys * k_batch_stride + static_cast<size_t>(block_offset) * k_row_stride;
            const Tdata *v_ptr = v_cache_head_base + phys * v_batch_stride + static_cast<size_t>(block_offset) * v_row_stride;
            for (uint32_t r = 0; r < seg; ++r) {
                float k_reg[kVec], v_reg[kVec];
                loadFloat4(k_ptr, k_reg);
                loadFloat4(v_ptr, v_reg);
                k_ptr += k_row_stride;
                v_ptr += v_row_stride;
                const float dot = q_reg[0] * k_reg[0] + q_reg[1] * k_reg[1] + q_reg[2] * k_reg[2] + q_reg[3] * k_reg[3];
                const float score = warpReduceSumNsa(dot);
                onlineSoftmaxUpdate4(score, v_reg, win_m, win_l, win_acc);
            }
            tok += seg;
            ++logical_block;
            block_offset = 0u;
        }
    }

    merge_and_accum(win_m, win_l, win_acc, g_swa, final_out);

    if (warp == 0) {
        storeFloat4(
            out + seq * o_stride + head * o_head_stride + d_base,
            final_out[0], final_out[1], final_out[2], final_out[3]);
    }
}

} // namespace op::nsa_paged_attention::cuda

#endif // __NSA_PAGED_ATTENTION_CUDA_KERNEL_CUH__
