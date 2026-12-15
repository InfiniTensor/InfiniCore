#include "../../../devices/nvidia/nvidia_common.cuh"
#include "../../../devices/nvidia/nvidia_kernel_common.cuh"
#include "mamba_selective_scan_nvidia.cuh"
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace op::mamba_selective_scan::nvidia {

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
};
Descriptor::~Descriptor() { delete _opaque; }

namespace {
template <typename T>
__device__ float to_float(T v) { return static_cast<float>(v); }
template <>
__device__ float to_float<half>(half v) { return __half2float(v); }
template <>
__device__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T>
__device__ T from_float(float v) { return static_cast<T>(v); }
template <>
__device__ half from_float<half>(float v) { return __float2half_rn(v); }
template <>
__device__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
__device__ float softplusf_stable(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ float siluf(float x) { return x / (1.0f + expf(-x)); }

template <typename T>
__global__ void mamba_selective_scan_d16_kernel(
    T *__restrict__ out, const T *__restrict__ x, const T *__restrict__ dt,
    const T *__restrict__ b, const T *__restrict__ c, const T *__restrict__ a_log,
    const T *__restrict__ d, const T *__restrict__ gate, const T *__restrict__ dt_bias,
    float *__restrict__ state,
    size_t seq_len, size_t intermediate) {
    constexpr int DSTATE = 16;
    __shared__ float s_b[DSTATE];
    __shared__ float s_c[DSTATE];

    const size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t batch_idx = blockIdx.y;
    const bool valid = ch < intermediate;

    float a_reg[DSTATE];
    float s_reg[DSTATE];
    float dt_bias_v = 0.0f;
    float d_v = 0.0f;

    float4 *state_ptr4 = nullptr;
    if (valid) {
        dt_bias_v = to_float<T>(dt_bias[ch]);
        d_v = to_float<T>(d[ch]);
        const size_t a_base = ch * DSTATE;
        const size_t state_base = (batch_idx * intermediate + ch) * DSTATE;
        state_ptr4 = reinterpret_cast<float4 *>(state + state_base);
        const float4 s0 = state_ptr4[0];
        const float4 s1 = state_ptr4[1];
        const float4 s2 = state_ptr4[2];
        const float4 s3 = state_ptr4[3];
        s_reg[0] = s0.x; s_reg[1] = s0.y; s_reg[2] = s0.z; s_reg[3] = s0.w;
        s_reg[4] = s1.x; s_reg[5] = s1.y; s_reg[6] = s1.z; s_reg[7] = s1.w;
        s_reg[8] = s2.x; s_reg[9] = s2.y; s_reg[10] = s2.z; s_reg[11] = s2.w;
        s_reg[12] = s3.x; s_reg[13] = s3.y; s_reg[14] = s3.z; s_reg[15] = s3.w;
#pragma unroll
        for (int n = 0; n < DSTATE; ++n) {
            a_reg[n] = -__expf(to_float<T>(a_log[a_base + n]));
        }
    }

    const size_t seq_base = batch_idx * seq_len;
    for (size_t t = 0; t < seq_len; ++t) {
        if (threadIdx.x < DSTATE) {
            const size_t bc_idx = (seq_base + t) * DSTATE + threadIdx.x;
            s_b[threadIdx.x] = to_float<T>(b[bc_idx]);
            s_c[threadIdx.x] = to_float<T>(c[bc_idx]);
        }
        __syncthreads();

        if (valid) {
            const size_t x_idx = (seq_base + t) * intermediate + ch;
            const float xt = to_float<T>(x[x_idx]);
            const float dtv = softplusf_stable(to_float<T>(dt[x_idx]) + dt_bias_v);
            const float dt_xt = dtv * xt;
            float y = xt * d_v;
#pragma unroll
            for (int n = 0; n < DSTATE; ++n) {
                const float s = fmaf(__expf(a_reg[n] * dtv), s_reg[n], dt_xt * s_b[n]);
                s_reg[n] = s;
                y = fmaf(s, s_c[n], y);
            }
            y *= siluf(to_float<T>(gate[x_idx]));
            out[x_idx] = from_float<T>(y);
        }
        if (t + 1 < seq_len) {
            __syncthreads();
        }
    }

    if (valid) {
        state_ptr4[0] = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
        state_ptr4[1] = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
        state_ptr4[2] = make_float4(s_reg[8], s_reg[9], s_reg[10], s_reg[11]);
        state_ptr4[3] = make_float4(s_reg[12], s_reg[13], s_reg[14], s_reg[15]);
    }
}

template <typename T>
__global__ void mamba_selective_scan_kernel(
    T *out, const T *x, const T *dt, const T *b, const T *c, const T *a_log,
    const T *d, const T *gate, const T *dt_bias, float *state,
    size_t batch, size_t seq_len, size_t intermediate, size_t state_size) {
    size_t linear = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = batch * intermediate;
    if (linear >= total) {
        return;
    }
    size_t ch = linear % intermediate;
    size_t batch_idx = linear / intermediate;
    size_t state_base = (batch_idx * intermediate + ch) * state_size;
    const float dt_bias_v = to_float<T>(dt_bias[ch]);
    const float d_v = to_float<T>(d[ch]);
    for (size_t t = 0; t < seq_len; ++t) {
        size_t x_idx = (batch_idx * seq_len + t) * intermediate + ch;
        float xt = to_float<T>(x[x_idx]);
        float dtv = softplusf_stable(to_float<T>(dt[x_idx]) + dt_bias_v);
        float y = xt * d_v;
        for (size_t n = 0; n < state_size; ++n) {
            float a = -expf(to_float<T>(a_log[ch * state_size + n]));
            float discrete_a = expf(a * dtv);
            float bn = to_float<T>(b[(batch_idx * seq_len + t) * state_size + n]);
            float cn = to_float<T>(c[(batch_idx * seq_len + t) * state_size + n]);
            float s = discrete_a * state[state_base + n] + dtv * bn * xt;
            state[state_base + n] = s;
            y += s * cn;
        }
        y *= siluf(to_float<T>(gate[x_idx]));
        out[x_idx] = from_float<T>(y);
    }
}

template <typename T>
infiniStatus_t launch_typed(const MambaSelectiveScanInfo &info, void *out, const void *x,
                            const void *dt, const void *b, const void *c, const void *a_log,
                            const void *d, const void *gate, const void *dt_bias, void *state,
                            cudaStream_t stream) {
    constexpr int threads = 256;
    if (info.state_size == 16 && (reinterpret_cast<uintptr_t>(state) & 15) == 0) {
        dim3 blocks(static_cast<unsigned int>((info.intermediate + threads - 1) / threads),
                    static_cast<unsigned int>(info.batch), 1);
        mamba_selective_scan_d16_kernel<T><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<T *>(out), reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(dt),
            reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(c), reinterpret_cast<const T *>(a_log),
            reinterpret_cast<const T *>(d), reinterpret_cast<const T *>(gate), reinterpret_cast<const T *>(dt_bias),
            reinterpret_cast<float *>(state), info.seq_len, info.intermediate);
        CHECK_CUDA(cudaGetLastError());
        return INFINI_STATUS_SUCCESS;
    }
    size_t total = info.batch * info.intermediate;
    dim3 blocks((total + threads - 1) / threads);
    mamba_selective_scan_kernel<T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(dt),
        reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(c), reinterpret_cast<const T *>(a_log),
        reinterpret_cast<const T *>(d), reinterpret_cast<const T *>(gate), reinterpret_cast<const T *>(dt_bias),
        reinterpret_cast<float *>(state), info.batch, info.seq_len, info.intermediate, info.state_size);
    CHECK_CUDA(cudaGetLastError());
    return INFINI_STATUS_SUCCESS;
}
} // namespace

infiniStatus_t Descriptor::create(infiniopHandle_t handle, Descriptor **desc_ptr,
                                  infiniopTensorDescriptor_t out_desc, infiniopTensorDescriptor_t x_desc,
                                  infiniopTensorDescriptor_t dt_desc, infiniopTensorDescriptor_t b_desc,
                                  infiniopTensorDescriptor_t c_desc, infiniopTensorDescriptor_t a_log_desc,
                                  infiniopTensorDescriptor_t d_desc, infiniopTensorDescriptor_t gate_desc,
                                  infiniopTensorDescriptor_t dt_bias_desc, infiniopTensorDescriptor_t state_desc) {
    auto result = MambaSelectiveScanInfo::create(out_desc, x_desc, dt_desc, b_desc, c_desc, a_log_desc, d_desc, gate_desc, dt_bias_desc, state_desc);
    CHECK_RESULT(result);
    auto info = result.take();
    *desc_ptr = new Descriptor(new Opaque{reinterpret_cast<device::nvidia::Handle *>(handle)->internal()}, info, 0, handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(void *workspace, size_t workspace_size, void *out,
                                     const void *x, const void *dt, const void *b, const void *c,
                                     const void *a_log, const void *d, const void *gate,
                                     const void *dt_bias, void *state, void *stream_) const {
    (void)workspace;
    if (workspace_size < _workspace_size) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_);
    if (_info.dtype == INFINI_DTYPE_F16) {
        return launch_typed<half>(_info, out, x, dt, b, c, a_log, d, gate, dt_bias, state, stream);
    }
    if (_info.dtype == INFINI_DTYPE_BF16) {
        return launch_typed<__nv_bfloat16>(_info, out, x, dt, b, c, a_log, d, gate, dt_bias, state, stream);
    }
    if (_info.dtype == INFINI_DTYPE_F32) {
        return launch_typed<float>(_info, out, x, dt, b, c, a_log, d, gate, dt_bias, state, stream);
    }
    return INFINI_STATUS_BAD_TENSOR_DTYPE;
}

} // namespace op::mamba_selective_scan::nvidia
