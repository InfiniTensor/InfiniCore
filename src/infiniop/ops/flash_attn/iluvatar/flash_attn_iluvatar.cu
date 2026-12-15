#include <infiniop/ops/flash_attn.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float load_float(const T *ptr);

template <>
__device__ __forceinline__ float load_float<__half>(const __half *ptr) {
    return __half2float(*ptr);
}

template <>
__device__ __forceinline__ float load_float<__nv_bfloat16>(const __nv_bfloat16 *ptr) {
    return __bfloat162float(*ptr);
}

template <typename T>
__device__ __forceinline__ T store_float(float value);

template <>
__device__ __forceinline__ __half store_float<__half>(float value) {
    return __float2half(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 store_float<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

__device__ float block_sum(float value, float *scratch) {
    const int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();
    for (int span = blockDim.x >> 1; span > 0; span >>= 1) {
        if (lane < span) {
            scratch[lane] += scratch[lane + span];
        }
        __syncthreads();
    }
    return scratch[0];
}

template <typename T>
__global__ void flash_attn_paged_kernel(T *out,
                                        const T *query,
                                        const T *key,
                                        const T *value,
                                        const int32_t *block_table,
                                        const int32_t *req_of,
                                        const int32_t *kv_limit,
                                        int num_heads,
                                        int num_kv_heads,
                                        int head_dim,
                                        int max_blocks,
                                        int block_size,
                                        int num_blocks,
                                        float scale) {
    const int token = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    const int group = num_heads / num_kv_heads;
    const int kv_head = head / group;

    __shared__ float q_s[256];
    __shared__ float acc[256];
    __shared__ float scratch[128];
    __shared__ float state_m;
    __shared__ float state_l;
    __shared__ float state_alpha;
    __shared__ float state_pv;

    const T *q = query + (static_cast<long long>(token) * num_heads + head) * head_dim;
    for (int dim = lane; dim < head_dim; dim += blockDim.x) {
        q_s[dim] = load_float(q + dim);
        acc[dim] = 0.0f;
    }
    if (lane == 0) {
        state_m = -INFINITY;
        state_l = 0.0f;
    }
    __syncthreads();

    const int limit = kv_limit[token];
    const int request = req_of[token];
    for (int pos = 0; pos < limit; ++pos) {
        const int block_in_seq = pos / block_size;
        const int offset = pos - block_in_seq * block_size;
        const int physical = block_table[request * max_blocks + block_in_seq];
        const bool valid = physical >= 0 && physical < num_blocks;
        const long long row = (static_cast<long long>(physical) * block_size + offset) * num_kv_heads + kv_head;
        const T *k_row = key + row * head_dim;
        const T *v_row = value + row * head_dim;

        float partial = 0.0f;
        if (valid) {
            for (int dim = lane; dim < head_dim; dim += blockDim.x) {
                partial += q_s[dim] * load_float(k_row + dim);
            }
        }
        const float dot = block_sum(partial, scratch);
        if (lane == 0) {
            if (!valid) {
                state_alpha = 1.0f;
                state_pv = 0.0f;
            } else {
                const float score = dot * scale;
                const float next_m = fmaxf(state_m, score);
                const float alpha = __expf(state_m - next_m);
                const float prob = __expf(score - next_m);
                state_m = next_m;
                state_l = state_l * alpha + prob;
                state_alpha = alpha;
                state_pv = prob;
            }
        }
        __syncthreads();
        if (valid) {
            for (int dim = lane; dim < head_dim; dim += blockDim.x) {
                acc[dim] = acc[dim] * state_alpha + state_pv * load_float(v_row + dim);
            }
        }
        __syncthreads();
    }

    T *dst = out + (static_cast<long long>(token) * num_heads + head) * head_dim;
    const float inv = state_l == 0.0f ? 0.0f : 1.0f / state_l;
    for (int dim = lane; dim < head_dim; dim += blockDim.x) {
        dst[dim] = store_float<T>(acc[dim] * inv);
    }
}

template <typename T>
infiniStatus_t launch_flash_attn(void *out,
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
                                 cudaStream_t stream) {
    int32_t *req_device = nullptr;
    int32_t *limit_device = nullptr;
    const size_t bytes = static_cast<size_t>(total_q) * sizeof(int32_t);
    if (cudaMallocAsync(reinterpret_cast<void **>(&req_device), bytes, stream) != cudaSuccess
        || cudaMallocAsync(reinterpret_cast<void **>(&limit_device), bytes, stream) != cudaSuccess) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }
    if (cudaMemcpyAsync(req_device, req_of, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess
        || cudaMemcpyAsync(limit_device, kv_limit, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }

    flash_attn_paged_kernel<T><<<dim3(total_q, num_heads), 128, 0, stream>>>(
        static_cast<T *>(out),
        static_cast<const T *>(query),
        static_cast<const T *>(key),
        static_cast<const T *>(value),
        block_table,
        req_device,
        limit_device,
        num_heads,
        num_kv_heads,
        head_dim,
        max_blocks,
        block_size,
        num_blocks,
        scale);
    if (cudaGetLastError() != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    if (cudaFreeAsync(req_device, stream) != cudaSuccess || cudaFreeAsync(limit_device, stream) != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    return INFINI_STATUS_SUCCESS;
}

} // namespace

extern "C" infiniStatus_t infiniopIluvatarFlashAttnPaged(void *out,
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
                                                         void *stream) {
    if (out == nullptr || query == nullptr || key == nullptr || value == nullptr
        || block_table == nullptr || req_of == nullptr || kv_limit == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (total_q <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256
        || max_blocks <= 0 || block_size <= 0 || num_blocks <= 0 || num_heads % num_kv_heads != 0) {
        return INFINI_STATUS_BAD_TENSOR_SHAPE;
    }
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (dtype_bf16) {
        return launch_flash_attn<__nv_bfloat16>(out, query, key, value, block_table, req_of, kv_limit,
                                                total_q, num_heads, num_kv_heads, head_dim, max_blocks,
                                                block_size, num_blocks, scale, cuda_stream);
    }
    return launch_flash_attn<__half>(out, query, key, value, block_table, req_of, kv_limit,
                                     total_q, num_heads, num_kv_heads, head_dim, max_blocks,
                                     block_size, num_blocks, scale, cuda_stream);
}
