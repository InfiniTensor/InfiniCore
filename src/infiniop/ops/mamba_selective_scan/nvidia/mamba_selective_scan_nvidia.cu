#include "../../../devices/nvidia/nvidia_common.cuh"
#include "../../../devices/nvidia/nvidia_kernel_common.cuh"
#include "mamba_selective_scan_nvidia.cuh"
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace op::mamba_selective_scan::nvidia {

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
};
Descriptor::~Descriptor() { delete _opaque; }

namespace {
constexpr float kLog2E = 1.4426950408889634f;

template <typename T>
__device__ __forceinline__ float to_float(T v) { return static_cast<float>(v); }
template <>
__device__ __forceinline__ float to_float<half>(half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v) { return static_cast<T>(v); }
template <>
__device__ __forceinline__ half from_float<half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float softplusf_stable(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ int64_t load_index_opt(
    const void *indices, bool is_i64, int idx, int fallback) {
    if (indices == nullptr) {
        return static_cast<int64_t>(fallback);
    }
    return is_i64
             ? static_cast<const int64_t *>(indices)[idx]
             : static_cast<int64_t>(static_cast<const int32_t *>(indices)[idx]);
}

template <typename T>
__device__ __forceinline__ void load_d16_vec(const T *ptr, bool aligned16, float out[16]) {
    (void)aligned16;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        out[n] = to_float<T>(ptr[n]);
    }
}

template <>
__device__ __forceinline__ void load_d16_vec<float>(const float *ptr, bool aligned16, float out[16]) {
    if (aligned16) {
        const float4 *p4 = reinterpret_cast<const float4 *>(ptr);
        const float4 v0 = __ldg(p4 + 0);
        const float4 v1 = __ldg(p4 + 1);
        const float4 v2 = __ldg(p4 + 2);
        const float4 v3 = __ldg(p4 + 3);
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
        out[8] = v2.x; out[9] = v2.y; out[10] = v2.z; out[11] = v2.w;
        out[12] = v3.x; out[13] = v3.y; out[14] = v3.z; out[15] = v3.w;
    } else {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            out[n] = __ldg(ptr + n);
        }
    }
}

// V2 low-register parallel decode kernel (BI-V150 ivcore11):
// grid = ((intermediate + 63)/64, request_count, 1), blockDim = 64 (1 wavefront).
// Streams A_log and state in 4x float4 chunks (peak ~24 VGPRs, zero spill) while
// keeping B/C in 128B shared memory and maximizing 4x request-level HBM parallelism.
template <typename T>
__global__ void mamba_selective_scan_d16_decode_v2_kernel(
    T *__restrict__ out,
    const T *__restrict__ x,
    const T *__restrict__ dt,
    const T *__restrict__ b,
    const T *__restrict__ c,
    const T *__restrict__ a_log,
    const T *__restrict__ d,
    const T *__restrict__ gate,
    const T *__restrict__ dt_bias,
    float *__restrict__ state,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    bool has_cu_seqlens,
    bool cu_seqlens_i64,
    bool init_idx_i64,
    bool final_idx_i64,
    bool indexed_state_pool,
    bool a_log_aligned16,
    size_t seq_len,
    size_t total_tokens,
    size_t intermediate,
    size_t pool_size,
    ptrdiff_t out_s0, ptrdiff_t out_s1,
    ptrdiff_t x_s0, ptrdiff_t x_s1,
    ptrdiff_t dt_s0, ptrdiff_t dt_s1,
    ptrdiff_t b_s0, ptrdiff_t b_s1,
    ptrdiff_t c_s0, ptrdiff_t c_s1,
    ptrdiff_t gate_s0, ptrdiff_t gate_s1,
    ptrdiff_t state_s0, ptrdiff_t state_s1) {
    constexpr int DSTATE = 16;
    __shared__ float s_b[DSTATE];
    __shared__ float s_c[DSTATE];

    const size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    const bool valid = ch < intermediate;

    int64_t t_beg = 0;
    int64_t t_end = static_cast<int64_t>(seq_len);
    int batch_dim = r;
    if (has_cu_seqlens) {
        t_beg = load_index_opt(cu_seqlens, cu_seqlens_i64, r, 0);
        t_end = load_index_opt(cu_seqlens, cu_seqlens_i64, r + 1, 0);
        batch_dim = 0;
        if (t_beg < 0 || t_end <= t_beg || t_end > static_cast<int64_t>(total_tokens)) {
            return;
        }
    }

    const int64_t read_slot = indexed_state_pool
                                ? load_index_opt(initial_state_indices, init_idx_i64, r, r)
                                : static_cast<int64_t>(r);
    const int64_t write_slot = indexed_state_pool
                                 ? load_index_opt(final_state_indices, final_idx_i64, r, static_cast<int>(read_slot))
                                 : static_cast<int64_t>(r);
    if (read_slot < 0 || write_slot < 0 || read_slot >= static_cast<int64_t>(pool_size) || write_slot >= static_cast<int64_t>(pool_size)) {
        return;
    }

    // Common case: single-token decode (t_end == t_beg + 1)
    if (t_end == t_beg + 1) {
        const int64_t t = t_beg;
        if (threadIdx.x < DSTATE) {
            const ptrdiff_t b_off = static_cast<ptrdiff_t>(batch_dim) * b_s0 + static_cast<ptrdiff_t>(t) * b_s1 + threadIdx.x;
            const ptrdiff_t c_off = static_cast<ptrdiff_t>(batch_dim) * c_s0 + static_cast<ptrdiff_t>(t) * c_s1 + threadIdx.x;
            s_b[threadIdx.x] = to_float<T>(b[b_off]);
            s_c[threadIdx.x] = to_float<T>(c[c_off]);
        }
        __syncthreads();

        if (!valid) {
            return;
        }

        const ptrdiff_t x_off = static_cast<ptrdiff_t>(batch_dim) * x_s0 + static_cast<ptrdiff_t>(t) * x_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t dt_off = static_cast<ptrdiff_t>(batch_dim) * dt_s0 + static_cast<ptrdiff_t>(t) * dt_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t g_off = static_cast<ptrdiff_t>(batch_dim) * gate_s0 + static_cast<ptrdiff_t>(t) * gate_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t o_off = static_cast<ptrdiff_t>(batch_dim) * out_s0 + static_cast<ptrdiff_t>(t) * out_s1 + static_cast<ptrdiff_t>(ch);

        const float xt = to_float<T>(x[x_off]);
        const float dtv = softplusf_stable(to_float<T>(dt[dt_off]) + to_float<T>(dt_bias[ch]));
        const float dt_xt = dtv * xt;
        float y = xt * to_float<T>(d[ch]);

        const ptrdiff_t r_state_off = static_cast<ptrdiff_t>(read_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
        const ptrdiff_t w_state_off = static_cast<ptrdiff_t>(write_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
        const float4 *r_state4 = reinterpret_cast<const float4 *>(state + r_state_off);
        float4 *w_state4 = reinterpret_cast<float4 *>(state + w_state_off);

        const T *a_ptr = a_log + ch * DSTATE;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 sv = r_state4[k];
            float a0, a1, a2, a3;
            if constexpr (std::is_same<T, float>::value) {
                if (a_log_aligned16) {
                    const float4 av = __ldg(reinterpret_cast<const float4 *>(a_ptr) + k);
                    a0 = -__expf(av.x); a1 = -__expf(av.y); a2 = -__expf(av.z); a3 = -__expf(av.w);
                } else {
                    a0 = -__expf(__ldg(a_ptr + 4 * k + 0));
                    a1 = -__expf(__ldg(a_ptr + 4 * k + 1));
                    a2 = -__expf(__ldg(a_ptr + 4 * k + 2));
                    a3 = -__expf(__ldg(a_ptr + 4 * k + 3));
                }
            } else {
                a0 = -__expf(to_float<T>(a_ptr[4 * k + 0]));
                a1 = -__expf(to_float<T>(a_ptr[4 * k + 1]));
                a2 = -__expf(to_float<T>(a_ptr[4 * k + 2]));
                a3 = -__expf(to_float<T>(a_ptr[4 * k + 3]));
            }
            const int base = 4 * k;
            sv.x = fmaf(__expf(a0 * dtv), sv.x, dt_xt * s_b[base + 0]);
            y = fmaf(sv.x, s_c[base + 0], y);
            sv.y = fmaf(__expf(a1 * dtv), sv.y, dt_xt * s_b[base + 1]);
            y = fmaf(sv.y, s_c[base + 1], y);
            sv.z = fmaf(__expf(a2 * dtv), sv.z, dt_xt * s_b[base + 2]);
            y = fmaf(sv.z, s_c[base + 2], y);
            sv.w = fmaf(__expf(a3 * dtv), sv.w, dt_xt * s_b[base + 3]);
            y = fmaf(sv.w, s_c[base + 3], y);
            w_state4[k] = sv;
        }
        y *= siluf(to_float<T>(gate[g_off]));
        out[o_off] = from_float<T>(y);
        return;
    }

    // Degenerate multi-token slice inside decode-sized batch: safe exact loop
    float a_reg[DSTATE];
    float s_reg[DSTATE];
    float dt_bias_v = 0.0f;
    float d_v = 0.0f;
    if (valid) {
        dt_bias_v = to_float<T>(dt_bias[ch]);
        d_v = to_float<T>(d[ch]);
        float a_raw[DSTATE];
        load_d16_vec<T>(a_log + ch * DSTATE, a_log_aligned16, a_raw);
#pragma unroll
        for (int n = 0; n < DSTATE; ++n) {
            a_reg[n] = -__expf(a_raw[n]);
        }
        const ptrdiff_t r_state_off = static_cast<ptrdiff_t>(read_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
        const float4 *r_state4 = reinterpret_cast<const float4 *>(state + r_state_off);
        const float4 s0 = r_state4[0], s1 = r_state4[1], s2 = r_state4[2], s3 = r_state4[3];
        s_reg[0] = s0.x; s_reg[1] = s0.y; s_reg[2] = s0.z; s_reg[3] = s0.w;
        s_reg[4] = s1.x; s_reg[5] = s1.y; s_reg[6] = s1.z; s_reg[7] = s1.w;
        s_reg[8] = s2.x; s_reg[9] = s2.y; s_reg[10] = s2.z; s_reg[11] = s2.w;
        s_reg[12] = s3.x; s_reg[13] = s3.y; s_reg[14] = s3.z; s_reg[15] = s3.w;
    }
    for (int64_t t = t_beg; t < t_end; ++t) {
        if (threadIdx.x < DSTATE) {
            s_b[threadIdx.x] = to_float<T>(b[static_cast<ptrdiff_t>(batch_dim) * b_s0 + static_cast<ptrdiff_t>(t) * b_s1 + threadIdx.x]);
            s_c[threadIdx.x] = to_float<T>(c[static_cast<ptrdiff_t>(batch_dim) * c_s0 + static_cast<ptrdiff_t>(t) * c_s1 + threadIdx.x]);
        }
        __syncthreads();
        if (valid) {
            const ptrdiff_t x_off = static_cast<ptrdiff_t>(batch_dim) * x_s0 + static_cast<ptrdiff_t>(t) * x_s1 + static_cast<ptrdiff_t>(ch);
            const ptrdiff_t dt_off = static_cast<ptrdiff_t>(batch_dim) * dt_s0 + static_cast<ptrdiff_t>(t) * dt_s1 + static_cast<ptrdiff_t>(ch);
            const ptrdiff_t g_off = static_cast<ptrdiff_t>(batch_dim) * gate_s0 + static_cast<ptrdiff_t>(t) * gate_s1 + static_cast<ptrdiff_t>(ch);
            const ptrdiff_t o_off = static_cast<ptrdiff_t>(batch_dim) * out_s0 + static_cast<ptrdiff_t>(t) * out_s1 + static_cast<ptrdiff_t>(ch);
            const float xt = to_float<T>(x[x_off]);
            const float dtv = softplusf_stable(to_float<T>(dt[dt_off]) + dt_bias_v);
            const float dt_xt = dtv * xt;
            float y = xt * d_v;
#pragma unroll
            for (int n = 0; n < DSTATE; ++n) {
                const float s = fmaf(__expf(a_reg[n] * dtv), s_reg[n], dt_xt * s_b[n]);
                s_reg[n] = s;
                y = fmaf(s, s_c[n], y);
            }
            y *= siluf(to_float<T>(gate[g_off]));
            out[o_off] = from_float<T>(y);
        }
        if (t + 1 < t_end) {
            __syncthreads();
        }
    }
    if (valid) {
        const ptrdiff_t w_state_off = static_cast<ptrdiff_t>(write_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
        float4 *w_state4 = reinterpret_cast<float4 *>(state + w_state_off);
        w_state4[0] = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
        w_state4[1] = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
        w_state4[2] = make_float4(s_reg[8], s_reg[9], s_reg[10], s_reg[11]);
        w_state4[3] = make_float4(s_reg[12], s_reg[13], s_reg[14], s_reg[15]);
    }
}

// Tiled prefill / multi-token varlen dstate=16 kernel:
// 64 threads/block (1 BI-V150 wavefront), 16-token B/C shared memory tile (16x fewer barriers),
// vectorized float4 A_log & state access, and __exp2f recurrence.
template <typename T>
__global__ void mamba_selective_scan_d16_varlen_kernel(
    T *__restrict__ out,
    const T *__restrict__ x,
    const T *__restrict__ dt,
    const T *__restrict__ b,
    const T *__restrict__ c,
    const T *__restrict__ a_log,
    const T *__restrict__ d,
    const T *__restrict__ gate,
    const T *__restrict__ dt_bias,
    float *__restrict__ state,
    const void *cu_seqlens,
    const void *initial_state_indices,
    const void *final_state_indices,
    bool has_cu_seqlens,
    bool cu_seqlens_i64,
    bool init_idx_i64,
    bool final_idx_i64,
    bool indexed_state_pool,
    bool a_log_aligned16,
    size_t seq_len,
    size_t total_tokens,
    size_t intermediate,
    size_t pool_size,
    ptrdiff_t out_s0, ptrdiff_t out_s1,
    ptrdiff_t x_s0, ptrdiff_t x_s1,
    ptrdiff_t dt_s0, ptrdiff_t dt_s1,
    ptrdiff_t b_s0, ptrdiff_t b_s1,
    ptrdiff_t c_s0, ptrdiff_t c_s1,
    ptrdiff_t gate_s0, ptrdiff_t gate_s1,
    ptrdiff_t state_s0, ptrdiff_t state_s1) {
    constexpr int DSTATE = 16;
    constexpr int T_TILE = 16;
    constexpr int BLOCK_THREADS = 64;

    __shared__ float s_b[T_TILE][DSTATE];
    __shared__ float s_c[T_TILE][DSTATE];

    const size_t ch = static_cast<size_t>(blockIdx.x) * BLOCK_THREADS + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    const bool valid = ch < intermediate;

    int64_t t_beg = 0;
    int64_t t_end = static_cast<int64_t>(seq_len);
    int batch_dim = r;
    if (has_cu_seqlens) {
        t_beg = load_index_opt(cu_seqlens, cu_seqlens_i64, r, 0);
        t_end = load_index_opt(cu_seqlens, cu_seqlens_i64, r + 1, 0);
        batch_dim = 0;
        if (t_beg < 0 || t_end < t_beg || t_end > static_cast<int64_t>(total_tokens)) {
            return;
        }
    }

    const int64_t read_slot = indexed_state_pool
                                ? load_index_opt(initial_state_indices, init_idx_i64, r, r)
                                : static_cast<int64_t>(r);
    const int64_t write_slot = indexed_state_pool
                                 ? load_index_opt(final_state_indices, final_idx_i64, r, static_cast<int>(read_slot))
                                 : static_cast<int64_t>(r);
    if (read_slot < 0 || write_slot < 0 || read_slot >= static_cast<int64_t>(pool_size) || write_slot >= static_cast<int64_t>(pool_size)) {
        return;
    }

    float a_reg[DSTATE];
    float s_reg[DSTATE];
    float dt_bias_v = 0.0f;
    float d_v = 0.0f;

    if (valid) {
        dt_bias_v = to_float<T>(dt_bias[ch]);
        d_v = to_float<T>(d[ch]);
        float a_raw[DSTATE];
        load_d16_vec<T>(a_log + ch * DSTATE, a_log_aligned16, a_raw);
#pragma unroll
        for (int n = 0; n < DSTATE; ++n) {
            a_reg[n] = -__expf(a_raw[n]);
        }
        const ptrdiff_t r_state_off = static_cast<ptrdiff_t>(read_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
        const float4 *r_state4 = reinterpret_cast<const float4 *>(state + r_state_off);
        const float4 s0 = r_state4[0];
        const float4 s1 = r_state4[1];
        const float4 s2 = r_state4[2];
        const float4 s3 = r_state4[3];
        s_reg[0] = s0.x; s_reg[1] = s0.y; s_reg[2] = s0.z; s_reg[3] = s0.w;
        s_reg[4] = s1.x; s_reg[5] = s1.y; s_reg[6] = s1.z; s_reg[7] = s1.w;
        s_reg[8] = s2.x; s_reg[9] = s2.y; s_reg[10] = s2.z; s_reg[11] = s2.w;
        s_reg[12] = s3.x; s_reg[13] = s3.y; s_reg[14] = s3.z; s_reg[15] = s3.w;
    }

    const ptrdiff_t x_b0 = static_cast<ptrdiff_t>(batch_dim) * x_s0 + static_cast<ptrdiff_t>(ch);
    const ptrdiff_t dt_b0 = static_cast<ptrdiff_t>(batch_dim) * dt_s0 + static_cast<ptrdiff_t>(ch);
    const ptrdiff_t g_b0 = static_cast<ptrdiff_t>(batch_dim) * gate_s0 + static_cast<ptrdiff_t>(ch);
    const ptrdiff_t o_b0 = static_cast<ptrdiff_t>(batch_dim) * out_s0 + static_cast<ptrdiff_t>(ch);
    const ptrdiff_t b_b0 = static_cast<ptrdiff_t>(batch_dim) * b_s0;
    const ptrdiff_t c_b0 = static_cast<ptrdiff_t>(batch_dim) * c_s0;

    for (int64_t t0 = t_beg; t0 < t_end; t0 += T_TILE) {
        const int tile_len = (t_end - t0 < T_TILE) ? static_cast<int>(t_end - t0) : T_TILE;
        const int total_bc = tile_len * DSTATE;
        for (int idx = threadIdx.x; idx < total_bc; idx += BLOCK_THREADS) {
            const int tt = idx >> 4;
            const int nn = idx & 15;
            const int64_t t = t0 + tt;
            s_b[tt][nn] = to_float<T>(b[b_b0 + static_cast<ptrdiff_t>(t) * b_s1 + nn]);
            s_c[tt][nn] = to_float<T>(c[c_b0 + static_cast<ptrdiff_t>(t) * c_s1 + nn]);
        }
        __syncthreads();

        if (valid) {
            for (int tt = 0; tt < tile_len; ++tt) {
                const int64_t t = t0 + tt;
                const float xt = to_float<T>(x[x_b0 + static_cast<ptrdiff_t>(t) * x_s1]);
                const float dtv = softplusf_stable(to_float<T>(dt[dt_b0 + static_cast<ptrdiff_t>(t) * dt_s1]) + dt_bias_v);
                const float dt_xt = dtv * xt;
                float y = xt * d_v;
#pragma unroll
                for (int n = 0; n < DSTATE; ++n) {
                    const float s = fmaf(__expf(a_reg[n] * dtv), s_reg[n], dt_xt * s_b[tt][n]);
                    s_reg[n] = s;
                    y = fmaf(s, s_c[tt][n], y);
                }
                y *= siluf(to_float<T>(gate[g_b0 + static_cast<ptrdiff_t>(t) * gate_s1]));
                out[o_b0 + static_cast<ptrdiff_t>(t) * out_s1] = from_float<T>(y);
            }
        }
        if (t0 + T_TILE < t_end) {
            __syncthreads();
        }
    }

    if (valid) {
        const ptrdiff_t w_state_off = static_cast<ptrdiff_t>(write_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
        float4 *w_state4 = reinterpret_cast<float4 *>(state + w_state_off);
        w_state4[0] = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
        w_state4[1] = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
        w_state4[2] = make_float4(s_reg[8], s_reg[9], s_reg[10], s_reg[11]);
        w_state4[3] = make_float4(s_reg[12], s_reg[13], s_reg[14], s_reg[15]);
    }
}

template <typename T>
__global__ void mamba_selective_scan_generic_kernel(
    T *out, const T *x, const T *dt, const T *b, const T *c, const T *a_log,
    const T *d, const T *gate, const T *dt_bias, float *state,
    const void *cu_seqlens, const void *initial_state_indices, const void *final_state_indices,
    bool has_cu_seqlens, bool cu_seqlens_i64, bool init_idx_i64, bool final_idx_i64, bool indexed_state_pool,
    size_t request_count, size_t seq_len, size_t total_tokens, size_t intermediate, size_t state_size, size_t pool_size,
    ptrdiff_t out_s0, ptrdiff_t out_s1,
    ptrdiff_t x_s0, ptrdiff_t x_s1,
    ptrdiff_t dt_s0, ptrdiff_t dt_s1,
    ptrdiff_t b_s0, ptrdiff_t b_s1,
    ptrdiff_t c_s0, ptrdiff_t c_s1,
    ptrdiff_t gate_s0, ptrdiff_t gate_s1,
    ptrdiff_t state_s0, ptrdiff_t state_s1) {
    const size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = request_count * intermediate;
    if (linear >= total) {
        return;
    }
    const size_t ch = linear % intermediate;
    const int r = static_cast<int>(linear / intermediate);

    int64_t t_beg = 0;
    int64_t t_end = static_cast<int64_t>(seq_len);
    int batch_dim = r;
    if (has_cu_seqlens) {
        t_beg = load_index_opt(cu_seqlens, cu_seqlens_i64, r, 0);
        t_end = load_index_opt(cu_seqlens, cu_seqlens_i64, r + 1, 0);
        batch_dim = 0;
        if (t_beg < 0 || t_end < t_beg || t_end > static_cast<int64_t>(total_tokens)) {
            return;
        }
    }

    const int64_t read_slot = indexed_state_pool
                                ? load_index_opt(initial_state_indices, init_idx_i64, r, r)
                                : static_cast<int64_t>(r);
    const int64_t write_slot = indexed_state_pool
                                 ? load_index_opt(final_state_indices, final_idx_i64, r, static_cast<int>(read_slot))
                                 : static_cast<int64_t>(r);
    if (read_slot < 0 || write_slot < 0 || read_slot >= static_cast<int64_t>(pool_size) || write_slot >= static_cast<int64_t>(pool_size)) {
        return;
    }

    const ptrdiff_t r_state_base = static_cast<ptrdiff_t>(read_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
    const ptrdiff_t w_state_base = static_cast<ptrdiff_t>(write_slot) * state_s0 + static_cast<ptrdiff_t>(ch) * state_s1;
    if (r_state_base != w_state_base) {
        for (size_t n = 0; n < state_size; ++n) {
            state[w_state_base + n] = state[r_state_base + n];
        }
    }

    const float dt_bias_v = to_float<T>(dt_bias[ch]);
    const float d_v = to_float<T>(d[ch]);
    for (int64_t t = t_beg; t < t_end; ++t) {
        const ptrdiff_t x_off = static_cast<ptrdiff_t>(batch_dim) * x_s0 + static_cast<ptrdiff_t>(t) * x_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t dt_off = static_cast<ptrdiff_t>(batch_dim) * dt_s0 + static_cast<ptrdiff_t>(t) * dt_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t g_off = static_cast<ptrdiff_t>(batch_dim) * gate_s0 + static_cast<ptrdiff_t>(t) * gate_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t o_off = static_cast<ptrdiff_t>(batch_dim) * out_s0 + static_cast<ptrdiff_t>(t) * out_s1 + static_cast<ptrdiff_t>(ch);
        const ptrdiff_t b_off = static_cast<ptrdiff_t>(batch_dim) * b_s0 + static_cast<ptrdiff_t>(t) * b_s1;
        const ptrdiff_t c_off = static_cast<ptrdiff_t>(batch_dim) * c_s0 + static_cast<ptrdiff_t>(t) * c_s1;

        const float xt = to_float<T>(x[x_off]);
        const float dtv = softplusf_stable(to_float<T>(dt[dt_off]) + dt_bias_v);
        float y = xt * d_v;
        for (size_t n = 0; n < state_size; ++n) {
            const float a = -expf(to_float<T>(a_log[ch * state_size + n]));
            const float discrete_a = expf(a * dtv);
            const float bn = to_float<T>(b[b_off + n]);
            const float cn = to_float<T>(c[c_off + n]);
            const float s = discrete_a * state[w_state_base + n] + dtv * bn * xt;
            state[w_state_base + n] = s;
            y += s * cn;
        }
        y *= siluf(to_float<T>(gate[g_off]));
        out[o_off] = from_float<T>(y);
    }
}

template <typename T>
infiniStatus_t launch_typed(const MambaSelectiveScanInfo &info, void *out, const void *x,
                            const void *dt, const void *b, const void *c, const void *a_log,
                            const void *d, const void *gate, const void *dt_bias, void *state,
                            const void *cu_seqlens, const void *initial_state_indices,
                            const void *final_state_indices, cudaStream_t stream) {
    const bool cu_i64 = info.cu_seqlens_dtype == INFINI_DTYPE_I64;
    const bool init_i64 = info.initial_state_indices_dtype == INFINI_DTYPE_I64;
    const bool final_i64 = info.final_state_indices_dtype == INFINI_DTYPE_I64;

    const bool state_vec4_ok = (info.state_size == 16)
                               && ((reinterpret_cast<uintptr_t>(state) & 15) == 0)
                               && ((info.state_s0 & 3) == 0)
                               && ((info.state_s1 & 3) == 0);
    const bool a_log_aligned16 = ((reinterpret_cast<uintptr_t>(a_log) & 15) == 0);
    const bool b_aligned16 = ((reinterpret_cast<uintptr_t>(b) & 15) == 0)
                             && ((info.b_s0 & 3) == 0) && ((info.b_s1 & 3) == 0);
    const bool c_aligned16 = ((reinterpret_cast<uintptr_t>(c) & 15) == 0)
                             && ((info.c_s0 & 3) == 0) && ((info.c_s1 & 3) == 0);

    if (state_vec4_ok) {
        const bool is_decode_batch =
            ((!info.has_cu_seqlens && info.seq_len == 1) || (info.has_cu_seqlens && info.total_tokens == info.request_count))
            && info.request_count >= 1;
        constexpr unsigned int kWaveThreads = 64;
        if (is_decode_batch) {
            dim3 blocks(static_cast<unsigned int>((info.intermediate + kWaveThreads - 1) / kWaveThreads),
                        static_cast<unsigned int>(info.request_count), 1);
            mamba_selective_scan_d16_decode_v2_kernel<T><<<blocks, kWaveThreads, 0, stream>>>(
                reinterpret_cast<T *>(out), reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(dt),
                reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(c), reinterpret_cast<const T *>(a_log),
                reinterpret_cast<const T *>(d), reinterpret_cast<const T *>(gate), reinterpret_cast<const T *>(dt_bias),
                reinterpret_cast<float *>(state),
                cu_seqlens, initial_state_indices, final_state_indices,
                info.has_cu_seqlens, cu_i64, init_i64, final_i64, info.indexed_state_pool,
                a_log_aligned16,
                info.seq_len, info.total_tokens, info.intermediate, info.pool_size,
                info.out_s0, info.out_s1, info.x_s0, info.x_s1, info.dt_s0, info.dt_s1,
                info.b_s0, info.b_s1, info.c_s0, info.c_s1, info.gate_s0, info.gate_s1,
                info.state_s0, info.state_s1);
            CHECK_CUDA(cudaGetLastError());
            return INFINI_STATUS_SUCCESS;
        }
        dim3 blocks(static_cast<unsigned int>((info.intermediate + kWaveThreads - 1) / kWaveThreads),
                    static_cast<unsigned int>(info.request_count), 1);
        mamba_selective_scan_d16_varlen_kernel<T><<<blocks, kWaveThreads, 0, stream>>>(
            reinterpret_cast<T *>(out), reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(dt),
            reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(c), reinterpret_cast<const T *>(a_log),
            reinterpret_cast<const T *>(d), reinterpret_cast<const T *>(gate), reinterpret_cast<const T *>(dt_bias),
            reinterpret_cast<float *>(state),
            cu_seqlens, initial_state_indices, final_state_indices,
            info.has_cu_seqlens, cu_i64, init_i64, final_i64, info.indexed_state_pool,
            a_log_aligned16,
            info.seq_len, info.total_tokens, info.intermediate, info.pool_size,
            info.out_s0, info.out_s1, info.x_s0, info.x_s1, info.dt_s0, info.dt_s1,
            info.b_s0, info.b_s1, info.c_s0, info.c_s1, info.gate_s0, info.gate_s1,
            info.state_s0, info.state_s1);
        CHECK_CUDA(cudaGetLastError());
        return INFINI_STATUS_SUCCESS;
    }

    constexpr int threads = 256;
    const size_t total = info.request_count * info.intermediate;
    dim3 blocks(static_cast<unsigned int>((total + threads - 1) / threads));
    mamba_selective_scan_generic_kernel<T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(dt),
        reinterpret_cast<const T *>(b), reinterpret_cast<const T *>(c), reinterpret_cast<const T *>(a_log),
        reinterpret_cast<const T *>(d), reinterpret_cast<const T *>(gate), reinterpret_cast<const T *>(dt_bias),
        reinterpret_cast<float *>(state),
        cu_seqlens, initial_state_indices, final_state_indices,
        info.has_cu_seqlens, cu_i64, init_i64, final_i64, info.indexed_state_pool,
        info.request_count, info.seq_len, info.total_tokens, info.intermediate, info.state_size, info.pool_size,
        info.out_s0, info.out_s1, info.x_s0, info.x_s1, info.dt_s0, info.dt_s1,
        info.b_s0, info.b_s1, info.c_s0, info.c_s1, info.gate_s0, info.gate_s1,
        info.state_s0, info.state_s1);
    CHECK_CUDA(cudaGetLastError());
    return INFINI_STATUS_SUCCESS;
}
} // namespace

infiniStatus_t Descriptor::create(infiniopHandle_t handle, Descriptor **desc_ptr,
                                  infiniopTensorDescriptor_t out_desc, infiniopTensorDescriptor_t x_desc,
                                  infiniopTensorDescriptor_t dt_desc, infiniopTensorDescriptor_t b_desc,
                                  infiniopTensorDescriptor_t c_desc, infiniopTensorDescriptor_t a_log_desc,
                                  infiniopTensorDescriptor_t d_desc, infiniopTensorDescriptor_t gate_desc,
                                  infiniopTensorDescriptor_t dt_bias_desc, infiniopTensorDescriptor_t state_desc,
                                  infiniopTensorDescriptor_t cu_seqlens_desc,
                                  infiniopTensorDescriptor_t initial_state_indices_desc,
                                  infiniopTensorDescriptor_t final_state_indices_desc) {
    auto result = MambaSelectiveScanInfo::create(
        out_desc, x_desc, dt_desc, b_desc, c_desc, a_log_desc, d_desc, gate_desc, dt_bias_desc, state_desc,
        cu_seqlens_desc, initial_state_indices_desc, final_state_indices_desc);
    CHECK_RESULT(result);
    auto info = result.take();
    *desc_ptr = new Descriptor(new Opaque{reinterpret_cast<device::nvidia::Handle *>(handle)->internal()}, info, 0, handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(void *workspace, size_t workspace_size, void *out,
                                     const void *x, const void *dt, const void *b, const void *c,
                                     const void *a_log, const void *d, const void *gate,
                                     const void *dt_bias, void *state,
                                     const void *cu_seqlens, const void *initial_state_indices,
                                     const void *final_state_indices, void *stream_) const {
    (void)workspace;
    if (workspace_size < _workspace_size) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_);
    if (_info.dtype == INFINI_DTYPE_F16) {
        return launch_typed<half>(_info, out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices, stream);
    }
    if (_info.dtype == INFINI_DTYPE_BF16) {
        return launch_typed<__nv_bfloat16>(_info, out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices, stream);
    }
    if (_info.dtype == INFINI_DTYPE_F32) {
        return launch_typed<float>(_info, out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices, stream);
    }
    return INFINI_STATUS_BAD_TENSOR_DTYPE;
}

} // namespace op::mamba_selective_scan::nvidia
