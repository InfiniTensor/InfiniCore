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

// Use 32-lane sub-warps uniformly (even on 64-lane BI-V150 wavefronts):
// CoreX sm_30_intrinsics clamps butterfly shuffle maxLane with 0x1f, so width=32
// works cleanly on both lanes 0..31 and 32..63 while giving 8 parallel sub-warps.
constexpr int kNsaWarpSize = 32;
constexpr int kNsaNumWarps = 8; // 8 * 32 = 256 threads

__device__ __forceinline__ float warpReduceSumNsa(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    }
    return value;
}

template <typename Tindex, typename Tdata, typename Tgate>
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
    constexpr int kMaxSelectBlocks = 32;
    constexpr int kVec = kHeadDim / kNsaWarpSize; // 2 on 64-lane BI-V150, 4 on 32-lane NVIDIA

    const size_t seq = static_cast<size_t>(blockIdx.x);
    const size_t head = static_cast<size_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid / kNsaWarpSize;
    const int lane = tid % kNsaWarpSize;
    if (warp >= kNsaNumWarps) {
        return;
    }

    const int d_base = lane * kVec;
    const size_t kv_head = head / (num_heads / num_kv_heads);
    const int64_t seq_len = static_cast<int64_t>(cache_lens[seq * cache_lens_stride]);
    const Tindex *bt_row = block_tables + seq * block_table_batch_stride;

    // Load Q slice for this lane once into registers.
    const Tdata *q_ptr = q + seq * q_stride + head * q_head_stride + d_base;
    float q_reg[kVec];
    if constexpr (kVec == 2) {
        loadFloat2(q_ptr, q_reg[0], q_reg[1]);
    } else {
        loadFloat2(q_ptr, q_reg[0], q_reg[1]);
        loadFloat2(q_ptr + 2, q_reg[2], q_reg[3]);
    }

    const int active_select_blocks = max(1, min(select_blocks, kMaxSelectBlocks));

    // Shared reduction workspace across warps.
    __shared__ float s_m[kNsaNumWarps];
    __shared__ float s_l[kNsaNumWarps];
    __shared__ float s_acc[kNsaNumWarps][kHeadDim];
    __shared__ float s_cand_scores[kNsaNumWarps][kMaxSelectBlocks];
    __shared__ int s_cand_blocks[kNsaNumWarps][kMaxSelectBlocks];
    __shared__ int s_top_blocks[kMaxSelectBlocks];

    auto merge_warps = [&](float local_m, float local_l, const float local_acc[kVec], float out_val[kVec]) {
        if (lane == 0) {
            s_m[warp] = local_m;
            s_l[warp] = local_l;
        }
        for (int i = 0; i < kVec; ++i) {
            s_acc[warp][d_base + i] = local_acc[i];
        }
        __syncthreads();
        if (warp == 0) {
            float gm = -INFINITY;
            for (int w = 0; w < kNsaNumWarps; ++w) {
                gm = fmaxf(gm, s_m[w]);
            }
            float gl = 0.0f;
            float gacc[kVec];
            for (int i = 0; i < kVec; ++i) {
                gacc[i] = 0.0f;
            }
            for (int w = 0; w < kNsaNumWarps; ++w) {
                const float wl = s_l[w];
                if (wl > 0.0f) {
                    const float coeff = expf(s_m[w] - gm);
                    gl += wl * coeff;
                    for (int i = 0; i < kVec; ++i) {
                        gacc[i] += s_acc[w][d_base + i] * coeff;
                    }
                }
            }
            const float inv_l = gl > 0.0f ? (1.0f / gl) : 0.0f;
            for (int i = 0; i < kVec; ++i) {
                out_val[i] = gacc[i] * inv_l;
            }
        }
    };

    // =========================================================================
    // Branch 1: Compressed block attention + per-warp Top-K block selection
    // =========================================================================
    float comp_acc[kVec];
    for (int i = 0; i < kVec; ++i) {
        comp_acc[i] = 0.0f;
    }
    float comp_m = -INFINITY;
    float comp_l = 0.0f;

    float local_top_scores[kMaxSelectBlocks];
    int local_top_blocks[kMaxSelectBlocks];
    if (lane == 0) {
        for (int i = 0; i < active_select_blocks; ++i) {
            local_top_scores[i] = -INFINITY;
            local_top_blocks[i] = -1;
        }
    }

    const int64_t nsa_blocks = (seq_len + nsa_block_size - 1) / nsa_block_size;
    for (int64_t nsa_block = warp; nsa_block < nsa_blocks; nsa_block += kNsaNumWarps) {
        const int64_t tok_begin = nsa_block * nsa_block_size;
        const size_t logical_page = static_cast<size_t>(tok_begin / static_cast<int64_t>(page_block_size));
        if (logical_page >= max_num_blocks_per_seq) {
            continue;
        }
        const size_t subblock = static_cast<size_t>((tok_begin % static_cast<int64_t>(page_block_size)) / nsa_block_size);
        const Tindex physical = bt_row[logical_page];
        const size_t cmp_block = static_cast<size_t>(physical) * subblocks_per_page + subblock;
        const Tdata *k_ptr = k_cmp + cmp_block * k_cmp_block_stride + kv_head * k_cmp_head_stride + d_base;
        const Tdata *v_ptr = v_cmp + cmp_block * v_cmp_block_stride + kv_head * v_cmp_head_stride + d_base;

        float k_reg[kVec], v_reg[kVec];
        if constexpr (kVec == 2) {
            loadFloat2(k_ptr, k_reg[0], k_reg[1]);
            loadFloat2(v_ptr, v_reg[0], v_reg[1]);
        } else {
            loadFloat2(k_ptr, k_reg[0], k_reg[1]);
            loadFloat2(k_ptr + 2, k_reg[2], k_reg[3]);
            loadFloat2(v_ptr, v_reg[0], v_reg[1]);
            loadFloat2(v_ptr + 2, v_reg[2], v_reg[3]);
        }

        float dot = 0.0f;
        for (int i = 0; i < kVec; ++i) {
            dot += q_reg[i] * k_reg[i];
        }
        const float score = warpReduceSumNsa(dot) * scale;

        if (lane == 0 && score > local_top_scores[active_select_blocks - 1]) {
            int pos = active_select_blocks - 1;
            while (pos > 0 && score > local_top_scores[pos - 1]) {
                local_top_scores[pos] = local_top_scores[pos - 1];
                local_top_blocks[pos] = local_top_blocks[pos - 1];
                --pos;
            }
            local_top_scores[pos] = score;
            local_top_blocks[pos] = static_cast<int>(nsa_block);
        }

        const float new_m = fmaxf(comp_m, score);
        const float alpha = expf(comp_m - new_m);
        const float beta = expf(score - new_m);
        for (int i = 0; i < kVec; ++i) {
            comp_acc[i] = comp_acc[i] * alpha + beta * v_reg[i];
        }
        comp_l = comp_l * alpha + beta;
        comp_m = new_m;
    }

    if (lane == 0) {
        for (int i = 0; i < active_select_blocks; ++i) {
            s_cand_scores[warp][i] = local_top_scores[i];
            s_cand_blocks[warp][i] = local_top_blocks[i];
        }
    }

    float comp_out[kVec];
    merge_warps(comp_m, comp_l, comp_acc, comp_out);

    // Thread 0 merges the kNsaNumWarps * active_select_blocks candidates into global Top-K.
    if (tid == 0) {
        float best_s[kMaxSelectBlocks];
        int best_b[kMaxSelectBlocks];
        for (int i = 0; i < active_select_blocks; ++i) {
            best_s[i] = -INFINITY;
            best_b[i] = -1;
        }
        for (int w = 0; w < kNsaNumWarps; ++w) {
            for (int i = 0; i < active_select_blocks; ++i) {
                const int blk = s_cand_blocks[w][i];
                if (blk < 0) {
                    break;
                }
                const float sc = s_cand_scores[w][i];
                if (sc > best_s[active_select_blocks - 1]) {
                    int pos = active_select_blocks - 1;
                    while (pos > 0 && sc > best_s[pos - 1]) {
                        best_s[pos] = best_s[pos - 1];
                        best_b[pos] = best_b[pos - 1];
                        --pos;
                    }
                    best_s[pos] = sc;
                    best_b[pos] = blk;
                }
            }
        }
        for (int i = 0; i < active_select_blocks; ++i) {
            s_top_blocks[i] = best_b[i];
        }
    }
    __syncthreads();

    // =========================================================================
    // Branch 2: Selected fine-grained blocks (parallel across warps)
    // =========================================================================
    float sel_acc[kVec];
    for (int i = 0; i < kVec; ++i) {
        sel_acc[i] = 0.0f;
    }
    float sel_m = -INFINITY;
    float sel_l = 0.0f;

    for (int selected = warp; selected < active_select_blocks; selected += kNsaNumWarps) {
        const int nsa_block = s_top_blocks[selected];
        if (nsa_block < 0) {
            continue;
        }
        const int64_t tok_begin = static_cast<int64_t>(nsa_block) * nsa_block_size;
        const int64_t tok_end = min(tok_begin + static_cast<int64_t>(nsa_block_size), seq_len);
        size_t cached_logical = static_cast<size_t>(-1);
        size_t cached_phys = 0;
        for (int64_t tok = tok_begin; tok < tok_end; ++tok) {
            const size_t logical_block = static_cast<size_t>(tok / static_cast<int64_t>(page_block_size));
            const size_t block_offset = static_cast<size_t>(tok % static_cast<int64_t>(page_block_size));
            if (logical_block >= max_num_blocks_per_seq) {
                continue;
            }
            if (logical_block != cached_logical) {
                cached_logical = logical_block;
                cached_phys = static_cast<size_t>(bt_row[logical_block]);
            }
            const Tdata *k_ptr = k_cache + cached_phys * k_batch_stride + kv_head * k_head_stride + block_offset * k_row_stride + d_base;
            const Tdata *v_ptr = v_cache + cached_phys * v_batch_stride + kv_head * v_head_stride + block_offset * v_row_stride + d_base;

            float k_reg[kVec], v_reg[kVec];
            if constexpr (kVec == 2) {
                loadFloat2(k_ptr, k_reg[0], k_reg[1]);
                loadFloat2(v_ptr, v_reg[0], v_reg[1]);
            } else {
                loadFloat2(k_ptr, k_reg[0], k_reg[1]);
                loadFloat2(k_ptr + 2, k_reg[2], k_reg[3]);
                loadFloat2(v_ptr, v_reg[0], v_reg[1]);
                loadFloat2(v_ptr + 2, v_reg[2], v_reg[3]);
            }

            float dot = 0.0f;
            for (int i = 0; i < kVec; ++i) {
                dot += q_reg[i] * k_reg[i];
            }
            const float score = warpReduceSumNsa(dot) * scale;
            const float new_m = fmaxf(sel_m, score);
            const float alpha = expf(sel_m - new_m);
            const float beta = expf(score - new_m);
            for (int i = 0; i < kVec; ++i) {
                sel_acc[i] = sel_acc[i] * alpha + beta * v_reg[i];
            }
            sel_l = sel_l * alpha + beta;
            sel_m = new_m;
        }
    }

    float sel_out[kVec];
    merge_warps(sel_m, sel_l, sel_acc, sel_out);
    __syncthreads();

    // =========================================================================
    // Branch 3: Sliding window attention (contiguous partition across warps)
    // =========================================================================
    float win_acc[kVec];
    for (int i = 0; i < kVec; ++i) {
        win_acc[i] = 0.0f;
    }
    float win_m = -INFINITY;
    float win_l = 0.0f;

    const int64_t win_begin = window_size > 0 ? ((seq_len > window_size) ? (seq_len - window_size) : 0) : seq_len;
    const int64_t win_len = seq_len - win_begin;
    const int64_t chunk = (win_len + kNsaNumWarps - 1) / kNsaNumWarps;
    const int64_t w_start = win_begin + static_cast<int64_t>(warp) * chunk;
    const int64_t w_end = min(seq_len, w_start + chunk);

    size_t cached_logical = static_cast<size_t>(-1);
    size_t cached_phys = 0;
    for (int64_t tok = w_start; tok < w_end; ++tok) {
        const size_t logical_block = static_cast<size_t>(tok / static_cast<int64_t>(page_block_size));
        const size_t block_offset = static_cast<size_t>(tok % static_cast<int64_t>(page_block_size));
        if (logical_block >= max_num_blocks_per_seq) {
            continue;
        }
        if (logical_block != cached_logical) {
            cached_logical = logical_block;
            cached_phys = static_cast<size_t>(bt_row[logical_block]);
        }
        const Tdata *k_ptr = k_cache + cached_phys * k_batch_stride + kv_head * k_head_stride + block_offset * k_row_stride + d_base;
        const Tdata *v_ptr = v_cache + cached_phys * v_batch_stride + kv_head * v_head_stride + block_offset * v_row_stride + d_base;

        float k_reg[kVec], v_reg[kVec];
        if constexpr (kVec == 2) {
            loadFloat2(k_ptr, k_reg[0], k_reg[1]);
            loadFloat2(v_ptr, v_reg[0], v_reg[1]);
        } else {
            loadFloat2(k_ptr, k_reg[0], k_reg[1]);
            loadFloat2(k_ptr + 2, k_reg[2], k_reg[3]);
            loadFloat2(v_ptr, v_reg[0], v_reg[1]);
            loadFloat2(v_ptr + 2, v_reg[2], v_reg[3]);
        }

        float dot = 0.0f;
        for (int i = 0; i < kVec; ++i) {
            dot += q_reg[i] * k_reg[i];
        }
        const float score = warpReduceSumNsa(dot) * scale;
        const float new_m = fmaxf(win_m, score);
        const float alpha = expf(win_m - new_m);
        const float beta = expf(score - new_m);
        for (int i = 0; i < kVec; ++i) {
            win_acc[i] = win_acc[i] * alpha + beta * v_reg[i];
        }
        win_l = win_l * alpha + beta;
        win_m = new_m;
    }

    float win_out[kVec];
    merge_warps(win_m, win_l, win_acc, win_out);

    if (warp == 0) {
        const float g_cmp = loadFloat(gates + seq * gates_seq_stride + 0 * gates_branch_stride + head * gates_head_stride);
        const float g_sel = loadFloat(gates + seq * gates_seq_stride + 1 * gates_branch_stride + head * gates_head_stride);
        const float g_swa = loadFloat(gates + seq * gates_seq_stride + 2 * gates_branch_stride + head * gates_head_stride);
        Tdata *out_ptr = out + seq * o_stride + head * o_head_stride + d_base;
        if constexpr (kVec == 2) {
            storeFloat2(out_ptr,
                        g_cmp * comp_out[0] + g_sel * sel_out[0] + g_swa * win_out[0],
                        g_cmp * comp_out[1] + g_sel * sel_out[1] + g_swa * win_out[1]);
        } else {
            storeFloat2(out_ptr,
                        g_cmp * comp_out[0] + g_sel * sel_out[0] + g_swa * win_out[0],
                        g_cmp * comp_out[1] + g_sel * sel_out[1] + g_swa * win_out[1]);
            storeFloat2(out_ptr + 2,
                        g_cmp * comp_out[2] + g_sel * sel_out[2] + g_swa * win_out[2],
                        g_cmp * comp_out[3] + g_sel * sel_out[3] + g_swa * win_out[3]);
        }
    }
}

} // namespace op::nsa_paged_attention::cuda

#endif // __NSA_PAGED_ATTENTION_CUDA_KERNEL_CUH__
