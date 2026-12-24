// causal_conv1d_nvidia.cu

#include "../../../devices/nvidia/nvidia_common.cuh"
#include "../../../devices/nvidia/nvidia_handle.cuh"
#include "../../../devices/nvidia/nvidia_kernel_common.cuh"
#include "causal_conv1d_nvidia.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace op {
namespace causal_conv1d {
namespace nvidia {

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
};

Descriptor::~Descriptor() {
    delete _opaque;
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t out_desc,
    infiniopTensorDescriptor_t conv_state_desc,
    infiniopTensorDescriptor_t final_conv_state_desc,
    infiniopTensorDescriptor_t qkv_desc,
    infiniopTensorDescriptor_t weight_desc,
    infiniopTensorDescriptor_t bias_desc,
    infiniopTensorDescriptor_t cu_seqlens_desc,
    infiniopTensorDescriptor_t initial_state_indices_desc,
    infiniopTensorDescriptor_t final_state_indices_desc) {

    auto result = CausalConv1dInfo::create(
        out_desc, conv_state_desc, final_conv_state_desc, qkv_desc, weight_desc,
        bias_desc, cu_seqlens_desc, initial_state_indices_desc, final_state_indices_desc);
    CHECK_RESULT(result);

    *desc_ptr = new Descriptor(
        new Opaque{reinterpret_cast<device::nvidia::Handle *>(handle)->internal()},
        result.take(),
        0,
        handle->device,
        handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

namespace {

template <typename T>
__device__ __forceinline__ float load_as_float(const T *ptr, ptrdiff_t offset) {
    return static_cast<float>(ptr[offset]);
}

template <>
__device__ __forceinline__ float load_as_float<half>(const half *ptr, ptrdiff_t offset) {
    return __half2float(ptr[offset]);
}

template <>
__device__ __forceinline__ float load_as_float<__nv_bfloat16>(const __nv_bfloat16 *ptr, ptrdiff_t offset) {
    return __bfloat162float(ptr[offset]);
}

template <typename T>
__device__ __forceinline__ T cast_from_float(float x) {
    return static_cast<T>(x);
}

template <>
__device__ __forceinline__ half cast_from_float<half>(float x) {
    return __float2half(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 cast_from_float<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

__device__ __forceinline__ int64_t load_optional_index(
    const void *indices,
    bool is_i64,
    int idx,
    int fallback) {
    if (indices == nullptr) {
        return static_cast<int64_t>(fallback);
    }
    return is_i64
             ? static_cast<const int64_t *>(indices)[idx]
             : static_cast<int64_t>(static_cast<const int32_t *>(indices)[idx]);
}

template <typename T>
__device__ __forceinline__ float load_history_k4(
    const T *conv_state,
    const T *qkv,
    int64_t history_pos,
    int64_t token_begin,
    int token_batch,
    int channel,
    ptrdiff_t state_base,
    ptrdiff_t state_s2,
    ptrdiff_t qkv_s0,
    ptrdiff_t qkv_s1,
    ptrdiff_t qkv_s2) {
    constexpr int64_t STATE_LEN = 3;
    if (history_pos < STATE_LEN) {
        return load_as_float(conv_state, state_base + static_cast<ptrdiff_t>(history_pos) * state_s2);
    }

    const int64_t token_idx = token_begin + history_pos - STATE_LEN;
    const ptrdiff_t qkv_off = static_cast<ptrdiff_t>(token_batch) * qkv_s0 + static_cast<ptrdiff_t>(token_idx) * qkv_s1 + static_cast<ptrdiff_t>(channel) * qkv_s2;
    return load_as_float(qkv, qkv_off);
}

template <typename T>
__global__ void causal_conv1d_k4_kernel(
    T *out,
    T *conv_state,
    T *final_conv_state,
    const T *qkv,
    const T *weight,
    const T *bias,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    bool has_bias,
    bool has_cu_seqlens,
    bool cu_seqlens_i64,
    bool initial_state_indices_i64,
    bool final_state_indices_i64,
    bool indexed_state_pool,
    size_t T_tokens,
    size_t C,
    size_t total_tokens,
    size_t pool_size,
    ptrdiff_t out_s0,
    ptrdiff_t out_s1,
    ptrdiff_t out_s2,
    ptrdiff_t state_s0,
    ptrdiff_t state_s1,
    ptrdiff_t state_s2,
    ptrdiff_t final_s0,
    ptrdiff_t final_s1,
    ptrdiff_t final_s2,
    ptrdiff_t qkv_s0,
    ptrdiff_t qkv_s1,
    ptrdiff_t qkv_s2,
    ptrdiff_t weight_s0,
    ptrdiff_t weight_s1,
    ptrdiff_t weight_s2,
    ptrdiff_t bias_s0) {

    const int request = blockIdx.x;
    const int channel = blockIdx.y * blockDim.x + threadIdx.x;
    if (channel >= static_cast<int>(C)) {
        return;
    }

    int64_t token_begin = 0;
    int64_t token_end = static_cast<int64_t>(T_tokens);
    int token_batch = request;
    if (has_cu_seqlens) {
        token_begin = load_optional_index(cu_seqlens, cu_seqlens_i64, request, 0);
        token_end = load_optional_index(cu_seqlens, cu_seqlens_i64, request + 1, 0);
        token_batch = 0;
        if (token_begin < 0 || token_end < token_begin || token_end > static_cast<int64_t>(total_tokens)) {
            return;
        }
    }
    const int64_t request_len = token_end - token_begin;

    int64_t read_slot = indexed_state_pool
                          ? load_optional_index(initial_state_indices, initial_state_indices_i64, request, request)
                          : static_cast<int64_t>(request);
    int64_t write_slot = indexed_state_pool && final_state_indices != nullptr
                           ? load_optional_index(final_state_indices, final_state_indices_i64, request, request)
                           : static_cast<int64_t>(request);
    if (read_slot < 0 || write_slot < 0 || read_slot >= static_cast<int64_t>(pool_size) || (final_state_indices != nullptr && write_slot >= static_cast<int64_t>(pool_size))) {
        return;
    }

    const ptrdiff_t state_base = static_cast<ptrdiff_t>(read_slot) * state_s0 + static_cast<ptrdiff_t>(channel) * state_s1;
    const ptrdiff_t weight_base = static_cast<ptrdiff_t>(channel) * weight_s0;
    (void)weight_s1;

    // Cache 4 tap weights, optional bias, and 3-tap history window in registers.
    const float w0 = load_as_float(weight, weight_base);
    const float w1 = load_as_float(weight, weight_base + weight_s2);
    const float w2 = load_as_float(weight, weight_base + 2 * weight_s2);
    const float w3 = load_as_float(weight, weight_base + 3 * weight_s2);
    const float b_val = has_bias ? load_as_float(bias, static_cast<ptrdiff_t>(channel) * bias_s0) : 0.0f;

    float h0 = load_as_float(conv_state, state_base);
    float h1 = load_as_float(conv_state, state_base + state_s2);
    float h2 = load_as_float(conv_state, state_base + 2 * state_s2);

    const ptrdiff_t qkv_base = static_cast<ptrdiff_t>(token_batch) * qkv_s0 + static_cast<ptrdiff_t>(token_begin) * qkv_s1 + static_cast<ptrdiff_t>(channel) * qkv_s2;
    const ptrdiff_t out_base = static_cast<ptrdiff_t>(token_batch) * out_s0 + static_cast<ptrdiff_t>(token_begin) * out_s1 + static_cast<ptrdiff_t>(channel) * out_s2;

    for (int64_t t = 0; t < request_len; ++t) {
        const float x_t = load_as_float(qkv, qkv_base + static_cast<ptrdiff_t>(t) * qkv_s1);
        const float acc = fmaf(w3, x_t, fmaf(w2, h2, fmaf(w1, h1, fmaf(w0, h0, b_val))));
        out[out_base + static_cast<ptrdiff_t>(t) * out_s1] = cast_from_float<T>(acc);
        h0 = h1;
        h1 = h2;
        h2 = x_t;
    }

    T *final_target = final_state_indices != nullptr ? conv_state : final_conv_state;
    ptrdiff_t final_base;
    ptrdiff_t final_stride2;
    if (final_state_indices != nullptr) {
        final_base = static_cast<ptrdiff_t>(write_slot) * state_s0 + static_cast<ptrdiff_t>(channel) * state_s1;
        final_stride2 = state_s2;
    } else {
        final_base = static_cast<ptrdiff_t>(request) * final_s0 + static_cast<ptrdiff_t>(channel) * final_s1;
        final_stride2 = final_s2;
    }

    final_target[final_base] = cast_from_float<T>(h0);
    final_target[final_base + final_stride2] = cast_from_float<T>(h1);
    final_target[final_base + 2 * final_stride2] = cast_from_float<T>(h2);
}

template <typename T>
__device__ __forceinline__ void load_k4_weights(const T *weight, ptrdiff_t weight_base, ptrdiff_t weight_s2, bool aligned16, float &w0, float &w1, float &w2, float &w3) {
    (void)aligned16;
    w0 = load_as_float(weight, weight_base);
    w1 = load_as_float(weight, weight_base + weight_s2);
    w2 = load_as_float(weight, weight_base + 2 * weight_s2);
    w3 = load_as_float(weight, weight_base + 3 * weight_s2);
}

template <>
__device__ __forceinline__ void load_k4_weights<float>(const float *weight, ptrdiff_t weight_base, ptrdiff_t weight_s2, bool aligned16, float &w0, float &w1, float &w2, float &w3) {
    if (aligned16 && weight_s2 == 1) {
        const float4 w = __ldg(reinterpret_cast<const float4 *>(weight + weight_base));
        w0 = w.x; w1 = w.y; w2 = w.z; w3 = w.w;
    } else {
        w0 = __ldg(weight + weight_base);
        w1 = __ldg(weight + weight_base + weight_s2);
        w2 = __ldg(weight + weight_base + 2 * weight_s2);
        w3 = __ldg(weight + weight_base + 3 * weight_s2);
    }
}

// Fast decode multi-request kernel: shares 4-tap conv weights and bias across all
// active requests in a single CTA (64 threads = 1 BI-V150 wavefront).
template <typename T>
__global__ void causal_conv1d_k4_decode_multi_req_kernel(
    T *__restrict__ out,
    T *__restrict__ conv_state,
    T *__restrict__ final_conv_state,
    const T *__restrict__ qkv,
    const T *__restrict__ weight,
    const T *__restrict__ bias,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    bool has_bias,
    bool has_cu_seqlens,
    bool cu_seqlens_i64,
    bool initial_state_indices_i64,
    bool final_state_indices_i64,
    bool indexed_state_pool,
    bool weight_aligned16,
    int num_reqs,
    size_t T_tokens,
    size_t C,
    size_t total_tokens,
    size_t pool_size,
    ptrdiff_t out_s0, ptrdiff_t out_s1, ptrdiff_t out_s2,
    ptrdiff_t state_s0, ptrdiff_t state_s1, ptrdiff_t state_s2,
    ptrdiff_t final_s0, ptrdiff_t final_s1, ptrdiff_t final_s2,
    ptrdiff_t qkv_s0, ptrdiff_t qkv_s1, ptrdiff_t qkv_s2,
    ptrdiff_t weight_s0, ptrdiff_t weight_s2,
    ptrdiff_t bias_s0) {
    const int channel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (channel >= static_cast<int>(C)) {
        return;
    }

    const ptrdiff_t weight_base = static_cast<ptrdiff_t>(channel) * weight_s0;
    float w0, w1, w2, w3;
    load_k4_weights<T>(weight, weight_base, weight_s2, weight_aligned16, w0, w1, w2, w3);
    const float b_val = has_bias ? load_as_float(bias, static_cast<ptrdiff_t>(channel) * bias_s0) : 0.0f;

    T *final_target = final_state_indices != nullptr ? conv_state : final_conv_state;
    const ptrdiff_t ch_state_off = static_cast<ptrdiff_t>(channel) * state_s1;
    const ptrdiff_t ch_final_off = static_cast<ptrdiff_t>(channel) * final_s1;
    const ptrdiff_t ch_qkv_off = static_cast<ptrdiff_t>(channel) * qkv_s2;
    const ptrdiff_t ch_out_off = static_cast<ptrdiff_t>(channel) * out_s2;

    for (int request = 0; request < num_reqs; ++request) {
        int64_t token_begin = 0;
        int64_t token_end = static_cast<int64_t>(T_tokens);
        int token_batch = request;
        if (has_cu_seqlens) {
            token_begin = load_optional_index(cu_seqlens, cu_seqlens_i64, request, 0);
            token_end = load_optional_index(cu_seqlens, cu_seqlens_i64, request + 1, 0);
            token_batch = 0;
            if (token_begin < 0 || token_end < token_begin || token_end > static_cast<int64_t>(total_tokens)) {
                continue;
            }
        }
        const int64_t request_len = token_end - token_begin;

        const int64_t read_slot = indexed_state_pool
                                    ? load_optional_index(initial_state_indices, initial_state_indices_i64, request, request)
                                    : static_cast<int64_t>(request);
        const int64_t write_slot = indexed_state_pool && final_state_indices != nullptr
                                     ? load_optional_index(final_state_indices, final_state_indices_i64, request, request)
                                     : static_cast<int64_t>(request);
        if (read_slot < 0 || write_slot < 0 || read_slot >= static_cast<int64_t>(pool_size) || (final_state_indices != nullptr && write_slot >= static_cast<int64_t>(pool_size))) {
            continue;
        }

        const ptrdiff_t state_base = static_cast<ptrdiff_t>(read_slot) * state_s0 + ch_state_off;
        float h0 = load_as_float(conv_state, state_base);
        float h1 = load_as_float(conv_state, state_base + state_s2);
        float h2 = load_as_float(conv_state, state_base + 2 * state_s2);

        const ptrdiff_t qkv_base = static_cast<ptrdiff_t>(token_batch) * qkv_s0 + static_cast<ptrdiff_t>(token_begin) * qkv_s1 + ch_qkv_off;
        const ptrdiff_t out_base = static_cast<ptrdiff_t>(token_batch) * out_s0 + static_cast<ptrdiff_t>(token_begin) * out_s1 + ch_out_off;
        for (int64_t t = 0; t < request_len; ++t) {
            const float x_t = load_as_float(qkv, qkv_base + static_cast<ptrdiff_t>(t) * qkv_s1);
            const float acc = fmaf(w3, x_t, fmaf(w2, h2, fmaf(w1, h1, fmaf(w0, h0, b_val))));
            out[out_base + static_cast<ptrdiff_t>(t) * out_s1] = cast_from_float<T>(acc);
            h0 = h1;
            h1 = h2;
            h2 = x_t;
        }

        const ptrdiff_t final_base = final_state_indices != nullptr
                                       ? (static_cast<ptrdiff_t>(write_slot) * state_s0 + ch_state_off)
                                       : (static_cast<ptrdiff_t>(request) * final_s0 + ch_final_off);
        const ptrdiff_t final_stride2 = final_state_indices != nullptr ? state_s2 : final_s2;
        final_target[final_base] = cast_from_float<T>(h0);
        final_target[final_base + final_stride2] = cast_from_float<T>(h1);
        final_target[final_base + 2 * final_stride2] = cast_from_float<T>(h2);
    }
}

template <typename T>
infiniStatus_t launch_k4(
    const CausalConv1dInfo &info,
    void *out,
    void *conv_state,
    void *final_conv_state,
    const void *qkv,
    const void *weight,
    const void *bias,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    cudaStream_t stream) {

    const bool weight_aligned16 = ((reinterpret_cast<uintptr_t>(weight) & 15) == 0)
                                  && ((info.weight_strides[0] & 3) == 0)
                                  && (info.weight_strides[2] == 1);
    const bool is_decode_batch =
        ((!info.has_cu_seqlens && info.T == 1) || (info.has_cu_seqlens && info.total_tokens == info.request_count))
        && info.request_count >= 1 && info.request_count <= 32;

    if (is_decode_batch) {
        constexpr unsigned int kWaveThreads = 64;
        dim3 grid(static_cast<unsigned int>((info.C + kWaveThreads - 1) / kWaveThreads), 1, 1);
        causal_conv1d_k4_decode_multi_req_kernel<T><<<grid, kWaveThreads, 0, stream>>>(
            static_cast<T *>(out),
            static_cast<T *>(conv_state),
            static_cast<T *>(final_conv_state),
            static_cast<const T *>(qkv),
            static_cast<const T *>(weight),
            static_cast<const T *>(bias),
            cu_seqlens,
            initial_state_indices,
            final_state_indices,
            info.has_bias,
            info.has_cu_seqlens,
            info.cu_seqlens_dtype == INFINI_DTYPE_I64,
            info.initial_state_indices_dtype == INFINI_DTYPE_I64,
            info.final_state_indices_dtype == INFINI_DTYPE_I64,
            info.indexed_state_pool,
            weight_aligned16,
            static_cast<int>(info.request_count),
            info.T,
            info.C,
            info.total_tokens,
            info.pool_size,
            info.out_strides[0], info.out_strides[1], info.out_strides[2],
            info.conv_state_strides[0], info.conv_state_strides[1], info.conv_state_strides[2],
            info.final_conv_state_strides.empty() ? 0 : info.final_conv_state_strides[0],
            info.final_conv_state_strides.empty() ? 0 : info.final_conv_state_strides[1],
            info.final_conv_state_strides.empty() ? 0 : info.final_conv_state_strides[2],
            info.qkv_strides[0], info.qkv_strides[1], info.qkv_strides[2],
            info.weight_strides[0], info.weight_strides[2],
            info.bias_strides.empty() ? 0 : info.bias_strides[0]);
        CHECK_CUDA(cudaGetLastError());
        return INFINI_STATUS_SUCCESS;
    }

    constexpr unsigned int kThreads = 64;
    dim3 grid(
        static_cast<unsigned int>(info.request_count),
        static_cast<unsigned int>((info.C + kThreads - 1) / kThreads),
        1);
    causal_conv1d_k4_kernel<T><<<grid, kThreads, 0, stream>>>(
        static_cast<T *>(out),
        static_cast<T *>(conv_state),
        static_cast<T *>(final_conv_state),
        static_cast<const T *>(qkv),
        static_cast<const T *>(weight),
        static_cast<const T *>(bias),
        cu_seqlens,
        initial_state_indices,
        final_state_indices,
        info.has_bias,
        info.has_cu_seqlens,
        info.cu_seqlens_dtype == INFINI_DTYPE_I64,
        info.initial_state_indices_dtype == INFINI_DTYPE_I64,
        info.final_state_indices_dtype == INFINI_DTYPE_I64,
        info.indexed_state_pool,
        info.T,
        info.C,
        info.total_tokens,
        info.pool_size,
        info.out_strides[0],
        info.out_strides[1],
        info.out_strides[2],
        info.conv_state_strides[0],
        info.conv_state_strides[1],
        info.conv_state_strides[2],
        info.final_conv_state_strides.empty() ? 0 : info.final_conv_state_strides[0],
        info.final_conv_state_strides.empty() ? 0 : info.final_conv_state_strides[1],
        info.final_conv_state_strides.empty() ? 0 : info.final_conv_state_strides[2],
        info.qkv_strides[0],
        info.qkv_strides[1],
        info.qkv_strides[2],
        info.weight_strides[0],
        info.weight_strides[1],
        info.weight_strides[2],
        info.bias_strides.empty() ? 0 : info.bias_strides[0]);
    CHECK_CUDA(cudaGetLastError());
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t launch_by_kernel_size(
    const CausalConv1dInfo &info,
    void *out,
    void *conv_state,
    void *final_conv_state,
    const void *qkv,
    const void *weight,
    const void *bias,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    cudaStream_t stream) {

    if (info.kernel_size != 4) {
        return INFINI_STATUS_BAD_TENSOR_SHAPE;
    }

    switch (info.data_dtype) {
    case INFINI_DTYPE_F32:
        return launch_k4<float>(info, out, conv_state, final_conv_state, qkv, weight, bias, cu_seqlens, initial_state_indices, final_state_indices, stream);
    case INFINI_DTYPE_F16:
        return launch_k4<half>(info, out, conv_state, final_conv_state, qkv, weight, bias, cu_seqlens, initial_state_indices, final_state_indices, stream);
    case INFINI_DTYPE_BF16:
        return launch_k4<__nv_bfloat16>(info, out, conv_state, final_conv_state, qkv, weight, bias, cu_seqlens, initial_state_indices, final_state_indices, stream);
    default:
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }
}

} // namespace

infiniStatus_t Descriptor::calculate(
    void *workspace,
    size_t workspace_size,
    void *out,
    void *conv_state,
    void *final_conv_state,
    const void *qkv,
    const void *weight,
    const void *bias,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    void *stream) const {

    if (workspace_size < _workspace_size) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    return launch_by_kernel_size(_info, out, conv_state, final_conv_state, qkv, weight, bias, cu_seqlens, initial_state_indices, final_state_indices, cuda_stream);
}

} // namespace nvidia
} // namespace causal_conv1d
} // namespace op
