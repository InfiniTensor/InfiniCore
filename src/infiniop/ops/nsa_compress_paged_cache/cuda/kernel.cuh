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
    const size_t seq = blockIdx.x;
    size_t logical_nsa_block = blockIdx.y;
    const size_t kv_head = blockIdx.z;
    const int d0 = threadIdx.x * 2;
    constexpr int kHeadDim = 128;
    if (d0 >= kHeadDim) {
        return;
    }

    const int64_t seq_len = static_cast<int64_t>(cache_lens[seq * cache_lens_stride]);
    if (seq_len <= 0) {
        return;
    }
    if (update_last_only) {
        logical_nsa_block = static_cast<size_t>((seq_len - 1) / nsa_block_size);
    }
    const int64_t tok_begin = static_cast<int64_t>(logical_nsa_block) * nsa_block_size;
    if (tok_begin >= seq_len) {
        return;
    }
    const int64_t tok_end = (tok_begin + nsa_block_size < seq_len) ? (tok_begin + nsa_block_size) : seq_len;
    const size_t logical_page = static_cast<size_t>(tok_begin / static_cast<int64_t>(page_block_size));
    if (logical_page >= max_num_blocks_per_seq) {
        return;
    }
    const size_t subblock = static_cast<size_t>((tok_begin % static_cast<int64_t>(page_block_size)) / nsa_block_size);
    const Tindex physical = block_tables[seq * block_table_batch_stride + logical_page];
    const size_t cmp_block = static_cast<size_t>(physical) * subblocks_per_page + subblock;
    const Tdata *k_page = k_cache + static_cast<size_t>(physical) * k_cache_batch_stride + kv_head * k_cache_head_stride + d0;
    const Tdata *v_page = v_cache + static_cast<size_t>(physical) * v_cache_batch_stride + kv_head * v_cache_head_stride + d0;
    const size_t row_begin = static_cast<size_t>(tok_begin % static_cast<int64_t>(page_block_size));
    const size_t count = static_cast<size_t>(tok_end - tok_begin);

    float k_sum0 = 0.0f, k_sum1 = 0.0f;
    float v_sum0 = 0.0f, v_sum1 = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        const size_t row = row_begin + i;
        float k0, k1, v0, v1;
        loadFloat2(k_page + row * k_cache_row_stride, k0, k1);
        loadFloat2(v_page + row * v_cache_row_stride, v0, v1);
        k_sum0 += k0;
        k_sum1 += k1;
        v_sum0 += v0;
        v_sum1 += v1;
    }
    const float inv = 1.0f / static_cast<float>(count);
    storeFloat2(k_cmp + cmp_block * k_cmp_block_stride + kv_head * k_cmp_head_stride + d0, k_sum0 * inv, k_sum1 * inv);
    storeFloat2(v_cmp + cmp_block * v_cmp_block_stride + kv_head * v_cmp_head_stride + d0, v_sum0 * inv, v_sum1 * inv);
}

} // namespace op::nsa_compress_paged_cache::cuda

#endif // __NSA_COMPRESS_PAGED_CACHE_CUDA_KERNEL_CUH__
