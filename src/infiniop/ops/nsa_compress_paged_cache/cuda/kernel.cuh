#ifndef __NSA_COMPRESS_PAGED_CACHE_CUDA_KERNEL_CUH__
#define __NSA_COMPRESS_PAGED_CACHE_CUDA_KERNEL_CUH__

#include <cstddef>
#include <cstdint>
// On MetaX these headers do not exist; the equivalents come from
// devices/metax/metax_kernel_common.h, which the .maca translation unit
// includes before this one.
#if !defined(ENABLE_METAX_API)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace op::nsa_compress_paged_cache::cuda {

template <typename T>
__device__ __forceinline__ float loadFloat(const T *ptr) { return static_cast<float>(*ptr); }
template <>
__device__ __forceinline__ float loadFloat<__half>(const __half *ptr) { return __half2float(*ptr); }
template <>
__device__ __forceinline__ float loadFloat<__nv_bfloat16>(const __nv_bfloat16 *ptr) { return __bfloat162float(*ptr); }

template <typename T>
__device__ __forceinline__ void loadFloat2(const T *ptr, float &v0, float &v1) {
    v0 = loadFloat(ptr);
    v1 = loadFloat(ptr + 1);
}
template <>
__device__ __forceinline__ void loadFloat2<__half>(const __half *ptr, float &v0, float &v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(ptr));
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
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(ptr));
        v0 = f2.x;
        v1 = f2.y;
    } else {
        v0 = __bfloat162float(ptr[0]);
        v1 = __bfloat162float(ptr[1]);
    }
}

template <typename T>
__device__ __forceinline__ void loadFloat8(const T *ptr, float out[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        loadFloat2(ptr + i * 2, out[i * 2], out[i * 2 + 1]);
    }
}

template <>
__device__ __forceinline__ void loadFloat8<__half>(const __half *ptr, float out[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
        const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f2 = __half22float2(h2[i]);
            out[i * 2] = f2.x;
            out[i * 2 + 1] = f2.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            loadFloat2(ptr + i * 2, out[i * 2], out[i * 2 + 1]);
        }
    }
}

template <>
__device__ __forceinline__ void loadFloat8<__nv_bfloat16>(const __nv_bfloat16 *ptr, float out[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f2 = __bfloat1622float2(b2[i]);
            out[i * 2] = f2.x;
            out[i * 2 + 1] = f2.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            loadFloat2(ptr + i * 2, out[i * 2], out[i * 2 + 1]);
        }
    }
}

template <typename T>
__device__ __forceinline__ void storeFloat(T *ptr, float value) { *ptr = static_cast<T>(value); }
template <>
__device__ __forceinline__ void storeFloat<__half>(__half *ptr, float value) { *ptr = __float2half(value); }
template <>
__device__ __forceinline__ void storeFloat<__nv_bfloat16>(__nv_bfloat16 *ptr, float value) { *ptr = __float2bfloat16(value); }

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

// Optimized 2D token x dim parallel mean-pool kernel for head_dim = 128.
// Expects blockDim.x == 256 (16 token-lanes x 16 dim-lanes; 8 elements/lane via 128-bit uint4),
// and also remains compatible if launched with blockDim.x == 64 (fallback path).
template <typename Tindex, typename Tdata>
__device__ void compressPagedCacheKernel(
    Tdata *k_cmp,
    Tdata *v_cmp,
    const Tdata *k_cache,
    const Tdata *v_cache,
    const Tindex *block_tables,
    const Tindex *cache_lens,
    size_t max_num_blocks_per_seq,
    size_t page_block_size,
    size_t subblocks_per_page,
    int nsa_block_size,
    int update_last_only,
    ptrdiff_t k_cmp_block_stride,
    ptrdiff_t k_cmp_head_stride,
    ptrdiff_t v_cmp_block_stride,
    ptrdiff_t v_cmp_head_stride,
    ptrdiff_t k_cache_batch_stride,
    ptrdiff_t k_cache_head_stride,
    ptrdiff_t k_cache_row_stride,
    ptrdiff_t v_cache_batch_stride,
    ptrdiff_t v_cache_head_stride,
    ptrdiff_t v_cache_row_stride,
    ptrdiff_t block_table_batch_stride,
    ptrdiff_t cache_lens_stride) {
    constexpr int kHeadDim = 128;
    const uint32_t seq = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_head = static_cast<uint32_t>(blockIdx.z);
    const uint32_t u_page_bs = static_cast<uint32_t>(page_block_size);
    const uint32_t u_nsa_bs = static_cast<uint32_t>(nsa_block_size);

    const int64_t seq_len_64 = static_cast<int64_t>(cache_lens[seq * cache_lens_stride]);
    if (seq_len_64 <= 0) {
        return;
    }
    const uint32_t seq_len = static_cast<uint32_t>(seq_len_64);
    uint32_t logical_nsa_block = static_cast<uint32_t>(blockIdx.y);
    if (update_last_only) {
        logical_nsa_block = (seq_len - 1u) / u_nsa_bs;
    }
    const uint32_t tok_begin = logical_nsa_block * u_nsa_bs;
    if (tok_begin >= seq_len) {
        return;
    }
    const uint32_t tok_end = (tok_begin + u_nsa_bs < seq_len) ? (tok_begin + u_nsa_bs) : seq_len;
    const uint32_t logical_page = tok_begin / u_page_bs;
    if (logical_page >= static_cast<uint32_t>(max_num_blocks_per_seq)) {
        return;
    }
    const uint32_t row_begin = tok_begin - logical_page * u_page_bs;
    const uint32_t subblock = row_begin / u_nsa_bs;
    const size_t physical = static_cast<size_t>(block_tables[seq * block_table_batch_stride + logical_page]);
    const size_t cmp_block = physical * subblocks_per_page + subblock;
    const uint32_t count = tok_end - tok_begin;

    const Tdata *k_page_base = k_cache + physical * k_cache_batch_stride + kv_head * k_cache_head_stride + row_begin * k_cache_row_stride;
    const Tdata *v_page_base = v_cache + physical * v_cache_batch_stride + kv_head * v_cache_head_stride + row_begin * v_cache_row_stride;
    Tdata *k_out_base = k_cmp + cmp_block * k_cmp_block_stride + kv_head * k_cmp_head_stride;
    Tdata *v_out_base = v_cmp + cmp_block * v_cmp_block_stride + kv_head * v_cmp_head_stride;

    const uint32_t tid = threadIdx.x;

    // Fast path: 256 threads = 16 token-lanes x 16 dim-lanes (8 dims/thread via 128-bit uint4)
    if (blockDim.x == 256) {
        __shared__ float s_k[16][kHeadDim];
        __shared__ float s_v[16][kHeadDim];

        const uint32_t d_lane = tid & 15u;
        const uint32_t t_lane = tid >> 4;
        const uint32_t d_off = d_lane * 8u;

        float k_sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float v_sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t i = t_lane; i < count; i += 16u) {
            float kv[8], vv[8];
            loadFloat8(k_page_base + i * k_cache_row_stride + d_off, kv);
            loadFloat8(v_page_base + i * v_cache_row_stride + d_off, vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                k_sum[j] += kv[j];
                v_sum[j] += vv[j];
            }
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_k[t_lane][d_off + j] = k_sum[j];
            s_v[t_lane][d_off + j] = v_sum[j];
        }
        __syncthreads();

        // First 64 threads (1 wavefront on BI-V150) reduce 2 dims each with zero bank conflicts.
        if (tid < 64u) {
            const uint32_t d0 = tid * 2u;
            const uint32_t active_lanes = (count < 16u) ? count : 16u;
            float ks0 = 0.f, ks1 = 0.f, vs0 = 0.f, vs1 = 0.f;
#pragma unroll
            for (uint32_t t = 0; t < active_lanes; ++t) {
                ks0 += s_k[t][d0];
                ks1 += s_k[t][d0 + 1u];
                vs0 += s_v[t][d0];
                vs1 += s_v[t][d0 + 1u];
            }
            const float inv = 1.0f / static_cast<float>(count);
            storeFloat2(k_out_base + d0, ks0 * inv, ks1 * inv);
            storeFloat2(v_out_base + d0, vs0 * inv, vs1 * inv);
        }
        return;
    }

    // Legacy 64-thread fallback (e.g. MetaX or other callers)
    const uint32_t d0 = tid * 2u;
    if (d0 >= kHeadDim) {
        return;
    }
    float k_sum0 = 0.0f, k_sum1 = 0.0f;
    float v_sum0 = 0.0f, v_sum1 = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        float k0, k1, v0, v1;
        loadFloat2(k_page_base + i * k_cache_row_stride + d0, k0, k1);
        loadFloat2(v_page_base + i * v_cache_row_stride + d0, v0, v1);
        k_sum0 += k0;
        k_sum1 += k1;
        v_sum0 += v0;
        v_sum1 += v1;
    }
    const float inv = 1.0f / static_cast<float>(count);
    storeFloat2(k_out_base + d0, k_sum0 * inv, k_sum1 * inv);
    storeFloat2(v_out_base + d0, v_sum0 * inv, v_sum1 * inv);
}

} // namespace op::nsa_compress_paged_cache::cuda

#endif // __NSA_COMPRESS_PAGED_CACHE_CUDA_KERNEL_CUH__
