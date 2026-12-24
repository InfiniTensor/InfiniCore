#include "../../../../devices/nvidia/nvidia_common.cuh"
#include "per_channel_quant_int8_nvidia.cuh"

#include "../../../../devices/nvidia/nvidia_kernel_common.cuh"
#include "../../../../reduce/cuda/reduce.cuh"
#include "infinirt.h"
#include <cub/block/block_reduce.cuh>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../cuda/kernel.cuh"

#if defined(ENABLE_ILUVATAR_API)
namespace {

__device__ __forceinline__ int8_t iluvatar_quant_sym_i8(float v, float inv_scale) {
    // Branchless bit-exact round_half_away_from_zero matching blockPerChannelQuantI8 (zero floorf, zero branches)
    const float clamped = fminf(fmaxf(v * inv_scale, -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rz(clamped + copysignf(0.5f, clamped)));
}

template <typename Tdata>
__device__ __forceinline__ void iluvatar_unpack_4(const uint2 &u, float &f0, float &f1, float &f2, float &f3) {
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&u);
        const float2 a = __bfloat1622float2(p[0]);
        const float2 b = __bfloat1622float2(p[1]);
        f0 = a.x;
        f1 = a.y;
        f2 = b.x;
        f3 = b.y;
    } else {
        const half2 *p = reinterpret_cast<const half2 *>(&u);
        const float2 a = __half22float2(p[0]);
        const float2 b = __half22float2(p[1]);
        f0 = a.x;
        f1 = a.y;
        f2 = b.x;
        f3 = b.y;
    }
}

// BI-V150 Multi-Row-per-CTA Single-Warp (64-lane) Zero-Barrier uint4 Symmetric Per-Token INT8 Quantization.
// Each 64-lane warp owns 1 row (ZERO __syncthreads(), ZERO __shared__), packing ROWS_PER_CTA rows per CTA
// so M=16..24 fits in 1 single wave on 16 CUs! Requires K % 512 == 0 and 16B/8B alignment.
template <typename Tdata, int K, int ROWS_PER_CTA>
__global__ void iluvatar_quant_i8_warp64_u4_multirow_kernel(
    int8_t *__restrict__ x_packed,
    float *__restrict__ x_scale,
    const Tdata *__restrict__ x,
    int M) {
    constexpr int ITEMS_U4 = K / (64 * 8);
    const int wid = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + wid;
    if (row >= M) {
        return;
    }
    const uint4 *__restrict__ in4 = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(row) * K);
    uint2 *__restrict__ out8 = reinterpret_cast<uint2 *>(x_packed + static_cast<size_t>(row) * K);

    float vals[ITEMS_U4 * 8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS_U4; ++i) {
        const uint4 v = in4[lane + i * 64];
        float f0, f1, f2, f3, f4, f5, f6, f7;
        iluvatar_unpack_4<Tdata>(make_uint2(v.x, v.y), f0, f1, f2, f3);
        iluvatar_unpack_4<Tdata>(make_uint2(v.z, v.w), f4, f5, f6, f7);
        vals[i * 8 + 0] = f0;
        vals[i * 8 + 1] = f1;
        vals[i * 8 + 2] = f2;
        vals[i * 8 + 3] = f3;
        vals[i * 8 + 4] = f4;
        vals[i * 8 + 5] = f5;
        vals[i * 8 + 6] = f6;
        vals[i * 8 + 7] = f7;
        const float m0 = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1 = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 64));
    }

    const float scale = fmaxf(amax / 127.0f, 1e-8f);
    if (lane == 0) {
        x_scale[row] = scale;
    }
    const float inv_scale = 1.0f / scale;

#pragma unroll
    for (int i = 0; i < ITEMS_U4; ++i) {
        const uint32_t p0 = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 0], inv_scale)))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 1], inv_scale))) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 2], inv_scale))) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 3], inv_scale))) << 24);
        const uint32_t p1 = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 4], inv_scale)))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 5], inv_scale))) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 6], inv_scale))) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 7], inv_scale))) << 24);
        out8[lane + i * 64] = make_uint2(p0, p1);
    }
}

// BI-V150 Multi-Row-per-CTA Single-Warp (64-lane) Zero-Barrier uint2 Kernel for K = 256.
template <typename Tdata, int K, int ROWS_PER_CTA>
__global__ void iluvatar_quant_i8_warp64_u2_multirow_kernel(
    int8_t *__restrict__ x_packed,
    float *__restrict__ x_scale,
    const Tdata *__restrict__ x,
    int M) {
    constexpr int ITEMS_U2 = K / (64 * 4);
    const int wid = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + wid;
    if (row >= M) {
        return;
    }
    const uint2 *__restrict__ in2 = reinterpret_cast<const uint2 *>(x + static_cast<size_t>(row) * K);
    uint32_t *__restrict__ out4 = reinterpret_cast<uint32_t *>(x_packed + static_cast<size_t>(row) * K);

    float vals[ITEMS_U2 * 4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS_U2; ++i) {
        const uint2 v = in2[lane + i * 64];
        float f0, f1, f2, f3;
        iluvatar_unpack_4<Tdata>(v, f0, f1, f2, f3);
        vals[i * 4 + 0] = f0;
        vals[i * 4 + 1] = f1;
        vals[i * 4 + 2] = f2;
        vals[i * 4 + 3] = f3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 64));
    }

    const float scale = fmaxf(amax / 127.0f, 1e-8f);
    if (lane == 0) {
        x_scale[row] = scale;
    }
    const float inv_scale = 1.0f / scale;

#pragma unroll
    for (int i = 0; i < ITEMS_U2; ++i) {
        const uint32_t w = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 0], inv_scale)))
                         | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 1], inv_scale))) << 8)
                         | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 2], inv_scale))) << 16)
                         | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 3], inv_scale))) << 24);
        out4[lane + i * 64] = w;
    }
}

// BI-V150 Zero-Barrier Single-Warp (64-lane) Vectorized uint4 Symmetric Per-Token INT8 Quantization.
// For K <= 1024 (K % 8 == 0): ZERO __syncthreads(), ZERO __shared__ memory!
template <typename Tdata, int ITEMS_U4>
__global__ void iluvatar_quant_i8_warp64_u4_kernel(
    int8_t *__restrict__ x_packed,
    float *__restrict__ x_scale,
    const Tdata *__restrict__ x,
    int M, int K) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);
    const int K8 = K >> 3;
    const uint4 *__restrict__ x_u4 = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(row) * K);
    uint2 *__restrict__ q_u2 = reinterpret_cast<uint2 *>(x_packed + static_cast<size_t>(row) * K);

    float vals[ITEMS_U4 * 8];
    float local_max = 0.0f;

#pragma unroll
    for (int i = 0; i < ITEMS_U4; ++i) {
        const int idx = lane + i * 64;
        if (idx < K8) {
            const uint4 v = x_u4[idx];
            float f0, f1, f2, f3, f4, f5, f6, f7;
            iluvatar_unpack_4<Tdata>(make_uint2(v.x, v.y), f0, f1, f2, f3);
            iluvatar_unpack_4<Tdata>(make_uint2(v.z, v.w), f4, f5, f6, f7);
            vals[i * 8 + 0] = f0;
            vals[i * 8 + 1] = f1;
            vals[i * 8 + 2] = f2;
            vals[i * 8 + 3] = f3;
            vals[i * 8 + 4] = f4;
            vals[i * 8 + 5] = f5;
            vals[i * 8 + 6] = f6;
            vals[i * 8 + 7] = f7;
            const float m0 = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            const float m1 = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    }

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 64));
    }

    const float scale = fmaxf(local_max / 127.0f, 1e-8f);
    if (lane == 0) {
        x_scale[row] = scale;
    }
    const float inv_scale = 1.0f / scale;

#pragma unroll
    for (int i = 0; i < ITEMS_U4; ++i) {
        const int idx = lane + i * 64;
        if (idx < K8) {
            const uint32_t p0 = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 0], inv_scale)))
                              | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 1], inv_scale))) << 8)
                              | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 2], inv_scale))) << 16)
                              | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 3], inv_scale))) << 24);
            const uint32_t p1 = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 4], inv_scale)))
                              | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 5], inv_scale))) << 8)
                              | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 6], inv_scale))) << 16)
                              | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 8 + 7], inv_scale))) << 24);
            q_u2[idx] = make_uint2(p0, p1);
        }
    }
}

// BI-V150 Branchless Exact Single-Item uint4 Kernel for K = THREADS * 8 (K=2048 with T=256, K=4096 with T=512).
// Only 8 float registers/thread -> maximum occupancy + single 16B load + single 8B store!
template <typename Tdata, int THREADS>
__global__ void iluvatar_quant_i8_exact_u4_kernel(
    int8_t *__restrict__ x_packed,
    float *__restrict__ x_scale,
    const Tdata *__restrict__ x,
    int M) {
    constexpr int K = THREADS * 8;
    constexpr int NWARPS = THREADS / 64;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const uint4 v = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(row) * K)[tid];
    float f0, f1, f2, f3, f4, f5, f6, f7;
    iluvatar_unpack_4<Tdata>(make_uint2(v.x, v.y), f0, f1, f2, f3);
    iluvatar_unpack_4<Tdata>(make_uint2(v.z, v.w), f4, f5, f6, f7);

    float local_max = fmaxf(
        fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
        fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 64));
    }

    __shared__ float s_wmax[NWARPS];
    const int warp = tid >> 6;
    const int lane = tid & 63;
    if (lane == 0) {
        s_wmax[warp] = local_max;
    }
    __syncthreads();

    float gmax = (lane < NWARPS) ? s_wmax[lane] : 0.0f;
#pragma unroll
    for (int off = NWARPS / 2; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off, 64));
    }
    gmax = __shfl_sync(0xffffffffu, gmax, 0, 64);

    const float scale = fmaxf(gmax / 127.0f, 1e-8f);
    if (tid == 0) {
        x_scale[row] = scale;
    }
    const float inv_scale = 1.0f / scale;

    const uint32_t p0 = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f0, inv_scale)))
                      | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f1, inv_scale))) << 8)
                      | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f2, inv_scale))) << 16)
                      | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f3, inv_scale))) << 24);
    const uint32_t p1 = static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f4, inv_scale)))
                      | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f5, inv_scale))) << 8)
                      | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f6, inv_scale))) << 16)
                      | (static_cast<uint32_t>(static_cast<uint8_t>(iluvatar_quant_sym_i8(f7, inv_scale))) << 24);
    reinterpret_cast<uint2 *>(x_packed + static_cast<size_t>(row) * K)[tid] = make_uint2(p0, p1);
}

// BI-V150 Single-Pass Register-Cached Vectorized Symmetric Per-Token INT8 Quantization.
// 1x uint2 coalesced read + register-cached quant + 1x uint32_t coalesced 4-byte store.
template <typename Tdata, int THREADS, int MAX_VEC4>
__global__ void iluvatar_quant_i8_sym_reg_kernel(
    int8_t *__restrict__ x_packed,
    float *__restrict__ x_scale,
    const Tdata *__restrict__ x,
    int M, int K) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int K4 = K >> 2;
    const uint2 *__restrict__ x_row = reinterpret_cast<const uint2 *>(x + static_cast<size_t>(row) * K);
    uint32_t *__restrict__ q_row = reinterpret_cast<uint32_t *>(x_packed + static_cast<size_t>(row) * K);

    float vals[MAX_VEC4 * 4];
    int count = 0;
    float tmax = 0.0f;

#pragma unroll
    for (int i = 0; i < MAX_VEC4; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < K4) {
            float f0, f1, f2, f3;
            iluvatar_unpack_4<Tdata>(x_row[idx], f0, f1, f2, f3);
            vals[i * 4 + 0] = f0;
            vals[i * 4 + 1] = f1;
            vals[i * 4 + 2] = f2;
            vals[i * 4 + 3] = f3;
            tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
            count = i + 1;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off, 32));
    }

    constexpr int NSW = THREADS / 32;
    __shared__ float sm[NSW];
    if ((tid & 31) == 0) {
        sm[tid >> 5] = tmax;
    }
    __syncthreads();

    float gmax = sm[0];
#pragma unroll
    for (int s = 1; s < NSW; ++s) {
        gmax = fmaxf(gmax, sm[s]);
    }

    float scale = gmax / 127.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        x_scale[row] = scale;
    }

#pragma unroll
    for (int i = 0; i < MAX_VEC4; ++i) {
        if (i < count) {
            const int idx = tid + i * THREADS;
            const uint8_t b0 = static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 0], inv_scale));
            const uint8_t b1 = static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 1], inv_scale));
            const uint8_t b2 = static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 2], inv_scale));
            const uint8_t b3 = static_cast<uint8_t>(iluvatar_quant_sym_i8(vals[i * 4 + 3], inv_scale));
            q_row[idx] = static_cast<uint32_t>(b0)
                | (static_cast<uint32_t>(b1) << 8)
                | (static_cast<uint32_t>(b2) << 16)
                | (static_cast<uint32_t>(b3) << 24);
        }
    }
}

template <typename Tdata, int THREADS>
__global__ void iluvatar_quant_i8_sym_vec2pass_kernel(
    int8_t *__restrict__ x_packed,
    float *__restrict__ x_scale,
    const Tdata *__restrict__ x,
    int M, int K) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int K4 = K >> 2;
    const uint2 *__restrict__ x_row = reinterpret_cast<const uint2 *>(x + static_cast<size_t>(row) * K);
    uint32_t *__restrict__ q_row = reinterpret_cast<uint32_t *>(x_packed + static_cast<size_t>(row) * K);

    float tmax = 0.0f;
    for (int idx = tid; idx < K4; idx += THREADS) {
        float f0, f1, f2, f3;
        iluvatar_unpack_4<Tdata>(x_row[idx], f0, f1, f2, f3);
        tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off, 32));
    }

    constexpr int NSW = THREADS / 32;
    __shared__ float sm[NSW];
    if ((tid & 31) == 0) {
        sm[tid >> 5] = tmax;
    }
    __syncthreads();

    float gmax = sm[0];
#pragma unroll
    for (int s = 1; s < NSW; ++s) {
        gmax = fmaxf(gmax, sm[s]);
    }

    float scale = gmax / 127.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        x_scale[row] = scale;
    }

    for (int idx = tid; idx < K4; idx += THREADS) {
        float f0, f1, f2, f3;
        iluvatar_unpack_4<Tdata>(x_row[idx], f0, f1, f2, f3);
        const uint8_t b0 = static_cast<uint8_t>(iluvatar_quant_sym_i8(f0, inv_scale));
        const uint8_t b1 = static_cast<uint8_t>(iluvatar_quant_sym_i8(f1, inv_scale));
        const uint8_t b2 = static_cast<uint8_t>(iluvatar_quant_sym_i8(f2, inv_scale));
        const uint8_t b3 = static_cast<uint8_t>(iluvatar_quant_sym_i8(f3, inv_scale));
        q_row[idx] = static_cast<uint32_t>(b0)
            | (static_cast<uint32_t>(b1) << 8)
            | (static_cast<uint32_t>(b2) << 16)
            | (static_cast<uint32_t>(b3) << 24);
    }
}

template <typename Tdata>
inline bool try_launch_iluvatar_fast_quant_i8_sym(
    int8_t *x_packed, float *x_scale, const Tdata *x,
    int M, int K, cudaStream_t stream) {
    if (const char *env = std::getenv("INFINIOP_ILUVATAR_FAST_QUANT_I8")) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0) {
            return false;
        }
    }
    if constexpr (!std::is_same_v<Tdata, __nv_bfloat16> && !std::is_same_v<Tdata, half>) {
        return false;
    }
    if (M < 1 || K < 64 || (K % 4) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_packed) & 3) != 0) {
        return false;
    }
    // BI-V150 L2-hot single-wave zero-barrier multi-row & single-item u4 paths (100% bit-exact with baseline)
    if (K == 256) {
        iluvatar_quant_i8_warp64_u2_multirow_kernel<Tdata, 256, 4>
            <<<(M + 3) / 4, 256, 0, stream>>>(x_packed, x_scale, x, M);
        return true;
    }
    const bool aligned_u4 = ((K % 8) == 0)
        && ((reinterpret_cast<uintptr_t>(x) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(x_packed) & 7) == 0);
    if (aligned_u4) {
        if (K == 4096) {
            iluvatar_quant_i8_exact_u4_kernel<Tdata, 512><<<M, 512, 0, stream>>>(x_packed, x_scale, x, M);
            return true;
        }
        if (K == 2048) {
            iluvatar_quant_i8_exact_u4_kernel<Tdata, 256><<<M, 256, 0, stream>>>(x_packed, x_scale, x, M);
            return true;
        }
        if (K == 1024) {
            iluvatar_quant_i8_warp64_u4_multirow_kernel<Tdata, 1024, 2>
                <<<(M + 1) / 2, 128, 0, stream>>>(x_packed, x_scale, x, M);
            return true;
        }
        if (K == 512) {
            iluvatar_quant_i8_warp64_u4_multirow_kernel<Tdata, 512, 4>
                <<<(M + 3) / 4, 256, 0, stream>>>(x_packed, x_scale, x, M);
            return true;
        }
        if (K <= 512) {
            iluvatar_quant_i8_warp64_u4_kernel<Tdata, 1><<<M, 64, 0, stream>>>(x_packed, x_scale, x, M, K);
            return true;
        }
        if (K <= 1024) {
            iluvatar_quant_i8_warp64_u4_kernel<Tdata, 2><<<M, 64, 0, stream>>>(x_packed, x_scale, x, M, K);
            return true;
        }
    }
    if (K <= 1024) {
        iluvatar_quant_i8_sym_reg_kernel<Tdata, 128, 2><<<M, 128, 0, stream>>>(x_packed, x_scale, x, M, K);
    } else if (K <= 2048) {
        iluvatar_quant_i8_sym_reg_kernel<Tdata, 256, 2><<<M, 256, 0, stream>>>(x_packed, x_scale, x, M, K);
    } else if (K <= 4096) {
        iluvatar_quant_i8_sym_reg_kernel<Tdata, 256, 4><<<M, 256, 0, stream>>>(x_packed, x_scale, x, M, K);
    } else if (K <= 8192) {
        iluvatar_quant_i8_sym_reg_kernel<Tdata, 512, 4><<<M, 512, 0, stream>>>(x_packed, x_scale, x, M, K);
    } else {
        iluvatar_quant_i8_sym_vec2pass_kernel<Tdata, 512><<<M, 512, 0, stream>>>(x_packed, x_scale, x, M, K);
    }
    return true;
}

} // namespace
#endif

template <typename Tdata, unsigned int BLOCK_SIZE>
INFINIOP_CUDA_KERNEL blockPerChannelQuantI8(
    int8_t *x_packed, float *x_scale, float *x_zero, const Tdata *x, int M, int K) {
    blockPerChannelQuantI8Kernel<Tdata, BLOCK_SIZE>(x_packed, x_scale, x_zero, x, M, K);
}
template <typename Tdata, unsigned int BLOCK_SIZE>
INFINIOP_CUDA_KERNEL blockPerChannelQuantI8Sym(
    int8_t *x_packed, float *x_scale, const Tdata *x, int M, int K) {
    blockPerChannelQuantI8SymKernel<Tdata, BLOCK_SIZE>(x_packed, x_scale, x, M, K);
}

template <typename Tdata, unsigned int BLOCK_SIZE_x, unsigned int BLOCK_SIZE_y>
INFINIOP_CUDA_KERNEL warpPerChannelQuantI8(
    int8_t *x_packed, float *x_scale, float *x_zero, const Tdata *x, int M, int K) {
    warpPerChannelQuantI8Kernel<Tdata, BLOCK_SIZE_x, BLOCK_SIZE_y>(x_packed, x_scale, x_zero, x, M, K);
}
template <typename Tdata, unsigned int BLOCK_SIZE_x, unsigned int BLOCK_SIZE_y>
INFINIOP_CUDA_KERNEL warpPerChannelQuantI8Sym(
    int8_t *x_packed, float *x_scale, const Tdata *x, int M, int K) {
    warpPerChannelQuantI8SymKernel<Tdata, BLOCK_SIZE_x, BLOCK_SIZE_y>(x_packed, x_scale, x, M, K);
}

namespace op::per_channel_quant_int8::nvidia {

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
};

Descriptor::~Descriptor() {
    delete _opaque;
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle, Descriptor **desc_ptr,
    infiniopTensorDescriptor_t x_packed_desc,
    infiniopTensorDescriptor_t x_scale_desc,
    infiniopTensorDescriptor_t x_zero_desc,
    infiniopTensorDescriptor_t x_desc) {
    auto info = PerChannelQuantI8Info::createPerChannelQuantI8Info(x_packed_desc, x_scale_desc, x_zero_desc, x_desc);
    CHECK_RESULT(info);

    *desc_ptr = new Descriptor(
        new Opaque{reinterpret_cast<device::nvidia::Handle *>(handle)->internal()},
        info.take(), 0, handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

template <unsigned int BLOCK_SIZE, typename Tdata>
infiniStatus_t per_channel_quant_int8Kernel(const PerChannelQuantI8Info &info, int8_t *x_packed, float *x_scale, float *x_zero, const Tdata *x, cudaStream_t stream) {
    int M = (int)info.M;
    int K = (int)info.K;
    const bool prof_on = infinirt_prof::is_active();
    const uint64_t prof_t0 = prof_on ? infinirtSpecProfNowNs() : 0ULL;

#if defined(ENABLE_ILUVATAR_API)
    int gpu_slot = -1;
    if (prof_on) {
        int dev_id = 0;
        if (infinirtGetDevice(nullptr, &dev_id) == INFINI_STATUS_SUCCESS && dev_id == 0) {
            static thread_local uint32_t q_seq = 0;
            if ((q_seq++ & 7u) == 0u) {
                gpu_slot = infinirtSpecProfAsyncBegin(
                    0, static_cast<infinirtStream_t>(stream), INFINI_PROF_QUANT_DEQUANT,
                    INFINI_PROF_LAYER_DEVICE_TRACE, M, K, 1, "per_channel_quant_i8");
            }
        }
    }
    if (x_zero == nullptr && try_launch_iluvatar_fast_quant_i8_sym<Tdata>(x_packed, x_scale, x, M, K, stream)) {
        if (gpu_slot >= 0) {
            infinirtSpecProfAsyncEnd(gpu_slot, static_cast<infinirtStream_t>(stream));
        }
        if (prof_on) {
            const uint64_t t1 = infinirtSpecProfNowNs();
            const uint64_t dur = t1 >= prof_t0 ? (t1 - prof_t0) : 0ULL;
            infinirtSpecProfRecord(INFINI_PROF_QUANT_DEQUANT, INFINI_PROF_LAYER_OP_DISPATCH,
                                   INFINI_PROF_TS_STEADY_CLOCK, -1, prof_t0, dur,
                                   M, K, 1, 0u, "per_channel_quant_i8_fast");
            infinirtSpecProfRecord(INFINI_PROF_KERNEL_LAUNCH, INFINI_PROF_LAYER_OP_DISPATCH,
                                   INFINI_PROF_TS_STEADY_CLOCK, -1, prof_t0, dur,
                                   M, K, 0, 1u, "quant_i8_fast");
        }
        return INFINI_STATUS_SUCCESS;
    }
#endif

    if (K >= 1024) {
        if (x_zero == nullptr) {
            blockPerChannelQuantI8Sym<Tdata, BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(x_packed, x_scale, x, M, K);
        } else {
            blockPerChannelQuantI8<Tdata, BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(x_packed, x_scale, x_zero, x, M, K);
        }

    } else {
        constexpr unsigned int BLOCK_SIZE_x = 32;
        constexpr unsigned int BLOCK_SIZE_y = 32;
        int num_block_x = (M + BLOCK_SIZE_y - 1) / BLOCK_SIZE_y;
        dim3 block_dim(BLOCK_SIZE_x, BLOCK_SIZE_y, 1);
        dim3 grid_dim(num_block_x, 1, 1);
        if (x_zero == nullptr) {
            warpPerChannelQuantI8Sym<Tdata, BLOCK_SIZE_x, BLOCK_SIZE_y>
                <<<grid_dim, block_dim, 0, stream>>>(x_packed, x_scale, x, M, K);
        } else {
            warpPerChannelQuantI8<Tdata, BLOCK_SIZE_x, BLOCK_SIZE_y>
                <<<grid_dim, block_dim, 0, stream>>>(x_packed, x_scale, x_zero, x, M, K);
        }
    }

#if defined(ENABLE_ILUVATAR_API)
    if (gpu_slot >= 0) {
        infinirtSpecProfAsyncEnd(gpu_slot, static_cast<infinirtStream_t>(stream));
    }
#endif
    if (prof_on) {
        const uint64_t t1 = infinirtSpecProfNowNs();
        const uint64_t dur = t1 >= prof_t0 ? (t1 - prof_t0) : 0ULL;
        infinirtSpecProfRecord(INFINI_PROF_QUANT_DEQUANT, INFINI_PROF_LAYER_OP_DISPATCH,
                               INFINI_PROF_TS_STEADY_CLOCK, -1, prof_t0, dur,
                               M, K, 0, 0u, "per_channel_quant_i8_generic");
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(void *workspace, size_t workspace_size,
                                     void *x_packed, void *x_scale, void *x_zero, const void *x,
                                     void *stream_) const {
    cudaStream_t stream = (cudaStream_t)stream_;
#define QUANT(BLOCK_SIZE, TDATA) \
    per_channel_quant_int8Kernel<BLOCK_SIZE, TDATA>(_info, (int8_t *)x_packed, (float *)x_scale, (float *)x_zero, (const TDATA *)x, stream)
#define QUANT_WITH_BLOCK_SIZE(BLOCK_SIZE)            \
    {                                                \
        if (_info.dtype == INFINI_DTYPE_F16)         \
            return QUANT(BLOCK_SIZE, half);          \
        else if (_info.dtype == INFINI_DTYPE_F32)    \
            return QUANT(BLOCK_SIZE, float);         \
        else if (_info.dtype == INFINI_DTYPE_BF16)   \
            return QUANT(BLOCK_SIZE, __nv_bfloat16); \
        else                                         \
            return INFINI_STATUS_BAD_TENSOR_DTYPE;   \
    }
    if (_opaque->internal->maxThreadsPerBlock() == CUDA_BLOCK_SIZE_1024) {
        QUANT_WITH_BLOCK_SIZE(CUDA_BLOCK_SIZE_1024)
    } else if (_opaque->internal->maxThreadsPerBlock() == CUDA_BLOCK_SIZE_512) {
        QUANT_WITH_BLOCK_SIZE(CUDA_BLOCK_SIZE_512)
    } else if (_opaque->internal->maxThreadsPerBlock() == CUDA_BLOCK_SIZE_4096) {
        if (_info.K <= 2048) {
            QUANT_WITH_BLOCK_SIZE(256)
        } else {
            QUANT_WITH_BLOCK_SIZE(CUDA_BLOCK_SIZE_512)
        }
    } else {
        return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
    }
    return INFINI_STATUS_SUCCESS;
}

} // namespace op::per_channel_quant_int8::nvidia
