
#include "../../../devices/nvidia/nvidia_handle.cuh"
#include "../../../devices/nvidia/nvidia_kernel_common.cuh"
#ifdef ENABLE_CUTLASS_API
#include "int8_gemm_kernel.cuh"
#endif
#include "../cuda/per_channel_dequant_int8.cuh"
#include "infinirt_prof.h"
#include "int8_gemm_nvidia.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename Tdata>
INFINIOP_CUDA_KERNEL postSym(
    Tdata *y, int32_t *y_packed, const Tdata *bias, const int8_t *x_packed, const float *x_scale, const int8_t *w_packed, const float *w_scale, int M, int K, int N) {
    postSymKernel<Tdata>(y, y_packed, bias, x_packed, x_scale, w_packed, w_scale, M, K, N);
}
template <typename Tdata>
INFINIOP_CUDA_KERNEL postSym(
    Tdata *y, int32_t *y_packed, const int8_t *x_packed, const float *x_scale, const int8_t *w_packed, const float *w_scale, int M, int K, int N) {
    postSymKernel<Tdata>(y, y_packed, x_packed, x_scale, w_packed, w_scale, M, K, N);
}

#if defined(ENABLE_ILUVATAR_API)
namespace {

template <typename Tdata>
__device__ __forceinline__ float iluvatar_to_float(Tdata v) {
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        return __bfloat162float(v);
    } else if constexpr (std::is_same_v<Tdata, half>) {
        return __half2float(v);
    } else {
        return static_cast<float>(v);
    }
}

template <typename Tdata>
__device__ __forceinline__ Tdata iluvatar_from_float(float v) {
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        return __float2bfloat16_rn(v);
    } else if constexpr (std::is_same_v<Tdata, half>) {
        return __float2half_rn(v);
    } else {
        return static_cast<Tdata>(v);
    }
}

typedef int iluvatar_v4i32 __attribute__((ext_vector_type(4)));
typedef signed char iluvatar_v8i8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ iluvatar_v4i32 iluvatar_make_sme_desc(const void *ptr, int stride_bytes) {
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    iluvatar_v4i32 d;
    d[0] = static_cast<int>(addr & 0xFFFFFFFFULL);
    d[1] = static_cast<int>(addr >> 32);
    d[2] = 0;
    d[3] = stride_bytes;
    return d;
}

__device__ __forceinline__ iluvatar_v8i8 iluvatar_pack_v8i8(int32_t lo, int32_t hi) {
    const int2 pair = make_int2(lo, hi);
    return __builtin_bit_cast(iluvatar_v8i8, pair);
}

// BI-V150 Native Intra-CTA Split-K Hardware SME (rowxfb8) + 16x16x32 INT8 TCU Fused Dequant GEMM.
// Eliminates INT32 workspace round-trip and standalone postSym dequant kernel for medium batches (5 <= M <= 32).
// Requires: K % 64 == 0, N % (NWARPS_N * NT * 16) == 0, (W & 63) == 0, (X & 63) == 0.
template <int NWARPS_N, int NT, int NWARPS_K, int BM, int KOP_W, typename Tdata>
__global__ void iluvatar_w8a8_sme_tcu_fused_kernel(
    Tdata *__restrict__ Y,
    const int8_t *__restrict__ X,
    const float *__restrict__ x_scale,
    const int8_t *__restrict__ W,
    const float *__restrict__ w_scale,
    const Tdata *__restrict__ bias,
    int M, int N, int K) {
    constexpr int WN = NT * 16;
    constexpr int BN = NWARPS_N * WN;
    constexpr int MT = BM / 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_all = tid >> 6;
    const int lane = tid & 63;
    const int grp = lane >> 4;
    const int pos = lane & 15;

    const int wn = warp_all % NWARPS_N;
    const int wk = warp_all / NWARPS_N;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int raw_m0 = static_cast<int>(blockIdx.y) * BM;
    if (n0 >= N || raw_m0 >= M) {
        return;
    }
    const bool use_sme_x = (M >= 16);
    // Clamp 16-row SME tile starts so [m_t .. m_t + 15] is ALWAYS 100% in-bounds when M >= 16.
    // Eliminates scalar uint4 LSU fallback for non-multiple-of-16 batches (e.g., verify M = 24).
    const int m_t0 = use_sme_x ? ((raw_m0 + 16 <= M) ? raw_m0 : (M - 16)) : raw_m0;
    const int m_t1 = (MT == 2)
                       ? (use_sme_x ? ((raw_m0 + 32 <= M) ? (raw_m0 + 16) : (M - 16)) : (raw_m0 + 16))
                       : 0;

    // Bank-conflict-free SLB int32 indices for __ivcorex_sme_load_16x1b64_rowxfb8
    const int idx_k0 = grp * 16 + pos;
    const int idx_k1 = 64 + ((grp + 1) & 3) * 16 + pos;
    const int idx_k2 = 128 + ((grp + 2) & 3) * 16 + pos;
    const int idx_k3 = 192 + ((grp + 3) & 3) * 16 + pos;

    __shared__ __align__(64) int32_t sW[NWARPS_K][NWARPS_N][NT][256];
    __shared__ __align__(64) int32_t sX[NWARPS_K][BM][16];

    iluvatar_v4i32 descW[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        descW[nt] = iluvatar_make_sme_desc(W + static_cast<size_t>(n0 + wn * WN + nt * 16) * K, K);
    }
    iluvatar_v4i32 descX0 = iluvatar_make_sme_desc(X + static_cast<size_t>(m_t0) * K, K);
    iluvatar_v4i32 descX1;
    if constexpr (MT == 2) {
        descX1 = iluvatar_make_sme_desc(X + static_cast<size_t>(m_t1) * K, K);
    }

    iluvatar_v4i32 acc[NT][MT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc[nt][mt] = {0, 0, 0, 0};
        }
    }

    constexpr int K_STRIDE = NWARPS_K * 64;

    for (int k0 = wk * 64; k0 < K; k0 += K_STRIDE) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const unsigned soff = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&sW[wk][wn][nt][0]));
            __ivcorex_sme_load_16x1b64_rowxfb8(soff, descW[nt], k0, KOP_W);
        }
        if (wn == 0) {
            if (use_sme_x) {
                const unsigned xoff = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&sX[wk][0][0]));
                __ivcorex_sme_load_16x1b64(xoff, descX0, k0, 0);
                if constexpr (MT == 2 && NWARPS_N == 1) {
                    const unsigned xoff1 = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&sX[wk][16][0]));
                    __ivcorex_sme_load_16x1b64(xoff1, descX1, k0, 0);
                }
            } else {
                const int mr = lane >> 2;
                const int c16 = lane & 3;
                const int gm = raw_m0 + mr;
                if (gm < M) {
                    *reinterpret_cast<uint4 *>(&sX[wk][mr][c16 << 2]) = *reinterpret_cast<const uint4 *>(X + static_cast<size_t>(gm) * K + k0 + (c16 << 4));
                }
            }
        }
        if constexpr (MT == 2 && NWARPS_N >= 2) {
            if (wn == 1) {
                const unsigned xoff = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&sX[wk][16][0]));
                __ivcorex_sme_load_16x1b64(xoff, descX1, k0, 0);
            }
        }
        if constexpr (NWARPS_N == 1) {
            // Wait ONLY for this warp's own SME (G2S, bit 3) [+ SLB (LM, bit 2) when M < 16] — ZERO cross-warp __syncthreads()!
            if (use_sme_x) {
                __ivcorex_sl_waitcnt(1ULL << 3);
            } else {
                __ivcorex_sl_waitcnt((1ULL << 3) | (1ULL << 2));
            }
            asm volatile("" ::: "memory");
        } else {
            __syncthreads();
        }

        {
            iluvatar_v8i8 bf[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int mr = mt * 16 + pos;
                bf[mt] = iluvatar_pack_v8i8(sX[wk][mr][grp], sX[wk][mr][grp + 4]);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const iluvatar_v8i8 af = iluvatar_pack_v8i8(sW[wk][wn][nt][idx_k0], sW[wk][wn][nt][idx_k1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[nt][mt] = __ivcorex_matrix_mad_i32x4_i8x8(af, bf[mt], acc[nt][mt]);
                }
            }
        }
        {
            iluvatar_v8i8 bf[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int mr = mt * 16 + pos;
                bf[mt] = iluvatar_pack_v8i8(sX[wk][mr][grp + 8], sX[wk][mr][grp + 12]);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const iluvatar_v8i8 af = iluvatar_pack_v8i8(sW[wk][wn][nt][idx_k2], sW[wk][wn][nt][idx_k3]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[nt][mt] = __ivcorex_matrix_mad_i32x4_i8x8(af, bf[mt], acc[nt][mt]);
                }
            }
        }
        if constexpr (NWARPS_N > 1) {
            __syncthreads();
        } else {
            // Ensure all SLB reads complete before the next iteration's SME load overwrites this warp's sW/sX slice
            __ivcorex_sl_waitcnt(1ULL << 2);
            asm volatile("" ::: "memory");
        }
    }

    const int warp_n0 = n0 + wn * WN;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if constexpr (NWARPS_K > 1) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                sW[wk][wn][nt][lane * 4 + 0] = acc[nt][mt][0];
                sW[wk][wn][nt][lane * 4 + 1] = acc[nt][mt][1];
                sW[wk][wn][nt][lane * 4 + 2] = acc[nt][mt][2];
                sW[wk][wn][nt][lane * 4 + 3] = acc[nt][mt][3];
            }
            __syncthreads();
        }
        if (wk == 0) {
            const int gm = (mt == 0 ? m_t0 : m_t1) + pos;
            const int min_gm = raw_m0 + mt * 16;
            if (gm >= min_gm && gm < M) {
                const float xs = x_scale[gm];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int s0 = acc[nt][mt][0];
                    int s1 = acc[nt][mt][1];
                    int s2 = acc[nt][mt][2];
                    int s3 = acc[nt][mt][3];
                    if constexpr (NWARPS_K > 1) {
#pragma unroll
                        for (int k = 1; k < NWARPS_K; ++k) {
                            s0 += sW[k][wn][nt][lane * 4 + 0];
                            s1 += sW[k][wn][nt][lane * 4 + 1];
                            s2 += sW[k][wn][nt][lane * 4 + 2];
                            s3 += sW[k][wn][nt][lane * 4 + 3];
                        }
                    }
                    const int base_n = warp_n0 + nt * 16;
                    const int gn0 = base_n + 0 + grp;
                    const int gn1 = base_n + 4 + grp;
                    const int gn2 = base_n + 8 + grp;
                    const int gn3 = base_n + 12 + grp;
                    float v0 = static_cast<float>(s0) * (xs * w_scale[gn0]);
                    float v1 = static_cast<float>(s1) * (xs * w_scale[gn1]);
                    float v2 = static_cast<float>(s2) * (xs * w_scale[gn2]);
                    float v3 = static_cast<float>(s3) * (xs * w_scale[gn3]);
                    if (bias != nullptr) {
                        v0 += iluvatar_to_float(bias[gn0]);
                        v1 += iluvatar_to_float(bias[gn1]);
                        v2 += iluvatar_to_float(bias[gn2]);
                        v3 += iluvatar_to_float(bias[gn3]);
                    }
                    Y[static_cast<size_t>(gm) * N + gn0] = iluvatar_from_float<Tdata>(v0);
                    Y[static_cast<size_t>(gm) * N + gn1] = iluvatar_from_float<Tdata>(v1);
                    Y[static_cast<size_t>(gm) * N + gn2] = iluvatar_from_float<Tdata>(v2);
                    Y[static_cast<size_t>(gm) * N + gn3] = iluvatar_from_float<Tdata>(v3);
                }
            }
        }
        if constexpr (NWARPS_K > 1) {
            if (mt + 1 < MT) {
                __syncthreads();
            }
        }
    }
}

// BI-V150 Native Fused W8A8 INT8 __dp4a + u64 (uint2) + __ldkop<2> GEMV with Fused Epilogue Dequant.
// Eliminates INT32 intermediate workspace traffic and postSym kernel launch completely for decode M <= 16.
// x: [M, K] row-major int8, w: [N, K] row-major int8 (col-major [K, N]), y: [M, N] row-major Tdata.
template <int SUBWARP, int THREADS, int ROWS_PER_SW, int M_COLS, typename Tdata, int FixedK = 0, int FixedN = 0>
__global__ void iluvatar_fused_w8a8_dp4a_kernel(
    Tdata *__restrict__ y,
    const int8_t *__restrict__ x,
    const float *__restrict__ x_scale,
    const int8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const Tdata *__restrict__ bias,
    int M, int N, int K) {
    if constexpr (FixedK) {
        static_assert(M_COLS == 1 && FixedK % (SUBWARP * 8) == 0);
        M = 1;
        K = FixedK;
        N = FixedN;
        bias = nullptr;
    }
    constexpr int NSW = THREADS / SUBWARP;
    const int sw = static_cast<int>(threadIdx.x) / SUBWARP;
    const int lane = static_cast<int>(threadIdx.x) % SUBWARP;
    const int cta_n0 = static_cast<int>(blockIdx.x) * NSW * ROWS_PER_SW;
    const int n0 = cta_n0 + sw * ROWS_PER_SW;
    const int m0 = static_cast<int>(blockIdx.y) * M_COLS;
    if (n0 >= N || m0 >= M) {
        return;
    }

    const int K8 = K >> 3; // 8 int8 elements per uint2 (64-bit)
    // CTA-uniform base pointer for __ldkop<2> -> zero int32 overflow on large weights.
    const uint2 *__restrict__ w_cta_base = reinterpret_cast<const uint2 *>(w + static_cast<size_t>(cta_n0) * K);
    int w_off[ROWS_PER_SW];
#pragma unroll
    for (int r = 0; r < ROWS_PER_SW; ++r) {
        const int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
        w_off[r] = (nr - cta_n0) * K8;
    }

    const uint2 *__restrict__ x_ptrs[M_COLS];
#pragma unroll
    for (int c = 0; c < M_COLS; ++c) {
        const int mc = (m0 + c < M) ? (m0 + c) : (M - 1);
        x_ptrs[c] = reinterpret_cast<const uint2 *>(x + static_cast<size_t>(mc) * K);
    }

    int acc[ROWS_PER_SW][M_COLS];
#pragma unroll
    for (int r = 0; r < ROWS_PER_SW; ++r) {
#pragma unroll
        for (int c = 0; c < M_COLS; ++c) {
            acc[r][c] = 0;
        }
    }

    for (int k8 = lane; k8 < K8; k8 += SUBWARP) {
        uint2 vx[M_COLS];
        uint2 vw[ROWS_PER_SW];
#pragma unroll
        for (int c = 0; c < M_COLS; ++c) {
            vx[c] = x_ptrs[c][k8];
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SW; ++r) {
            vw[r] = __ldkop<2>(w_cta_base, w_off[r] + k8);
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SW; ++r) {
            const int wx0 = static_cast<int>(vw[r].x);
            const int wx1 = static_cast<int>(vw[r].y);
#pragma unroll
            for (int c = 0; c < M_COLS; ++c) {
                int s = acc[r][c];
                s = __dp4a(wx0, static_cast<int>(vx[c].x), s);
                s = __dp4a(wx1, static_cast<int>(vx[c].y), s);
                acc[r][c] = s;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_SW; ++r) {
        const int nr = n0 + r;
        const float ws = (nr < N) ? w_scale[nr] : 0.0f;
        const float bv = (bias != nullptr && nr < N) ? iluvatar_to_float<Tdata>(bias[nr]) : 0.0f;
#pragma unroll
        for (int c = 0; c < M_COLS; ++c) {
            const int mc = m0 + c;
            int v = acc[r][c];
#pragma unroll
            for (int off = SUBWARP / 2; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off, SUBWARP);
            }
            if (lane == 0 && nr < N && mc < M) {
                const float res = x_scale[mc] * ws * static_cast<float>(v) + bv;
                y[static_cast<size_t>(mc) * N + nr] = iluvatar_from_float<Tdata>(res);
            }
        }
    }
}

// Vectorized 4-element epilogue dequant for large-M Prefill (M > 16, N % 4 == 0).
template <typename Tdata>
__global__ void iluvatar_post_sym_vec4_kernel(
    Tdata *__restrict__ y,
    const int32_t *__restrict__ y_packed,
    const Tdata *__restrict__ bias,
    const float *__restrict__ x_scale,
    const float *__restrict__ w_scale,
    int M, int N) {
    const int N4 = N >> 2;
    const size_t total4 = static_cast<size_t>(M) * N4;
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx4 >= total4) {
        return;
    }
    const int row = static_cast<int>(idx4 / N4);
    const int col4 = static_cast<int>(idx4 % N4);
    const int4 yp = reinterpret_cast<const int4 *>(y_packed)[idx4];
    const float4 ws = reinterpret_cast<const float4 *>(w_scale)[col4];
    const float xs = x_scale[row];
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (bias != nullptr) {
        const int col = col4 << 2;
        b0 = iluvatar_to_float<Tdata>(bias[col + 0]);
        b1 = iluvatar_to_float<Tdata>(bias[col + 1]);
        b2 = iluvatar_to_float<Tdata>(bias[col + 2]);
        b3 = iluvatar_to_float<Tdata>(bias[col + 3]);
    }
    Tdata out4[4];
    out4[0] = iluvatar_from_float<Tdata>(xs * ws.x * static_cast<float>(yp.x) + b0);
    out4[1] = iluvatar_from_float<Tdata>(xs * ws.y * static_cast<float>(yp.y) + b1);
    out4[2] = iluvatar_from_float<Tdata>(xs * ws.z * static_cast<float>(yp.z) + b2);
    out4[3] = iluvatar_from_float<Tdata>(xs * ws.w * static_cast<float>(yp.w) + b3);
    reinterpret_cast<uint2 *>(y)[idx4] = *reinterpret_cast<const uint2 *>(out4);
}

template <int SUBWARP, int THREADS, int ROWS_PER_SW, typename Tdata>
inline void dispatch_w8a8_m_cols(
    Tdata *y, const int8_t *x, const float *x_scale,
    const int8_t *w, const float *w_scale, const Tdata *bias,
    int M, int N, int K, cudaStream_t stream) {
    constexpr int ROWS_PER_CTA = (THREADS / SUBWARP) * ROWS_PER_SW;
    const uint32_t gx = static_cast<uint32_t>((N + ROWS_PER_CTA - 1) / ROWS_PER_CTA);
    if (M == 1) {
        iluvatar_fused_w8a8_dp4a_kernel<SUBWARP, THREADS, ROWS_PER_SW, 1, Tdata>
            <<<dim3(gx, 1), THREADS, 0, stream>>>(y, x, x_scale, w, w_scale, bias, M, N, K);
    } else if (M == 2) {
        iluvatar_fused_w8a8_dp4a_kernel<SUBWARP, THREADS, ROWS_PER_SW, 2, Tdata>
            <<<dim3(gx, 1), THREADS, 0, stream>>>(y, x, x_scale, w, w_scale, bias, M, N, K);
    } else if (M == 3) {
        iluvatar_fused_w8a8_dp4a_kernel<SUBWARP, THREADS, ROWS_PER_SW, 3, Tdata>
            <<<dim3(gx, 1), THREADS, 0, stream>>>(y, x, x_scale, w, w_scale, bias, M, N, K);
    } else {
        const uint32_t gy = static_cast<uint32_t>((M + 3) / 4);
        iluvatar_fused_w8a8_dp4a_kernel<SUBWARP, THREADS, ROWS_PER_SW, 4, Tdata>
            <<<dim3(gx, gy), THREADS, 0, stream>>>(y, x, x_scale, w, w_scale, bias, M, N, K);
    }
}

template <typename Tdata>
inline bool try_launch_iluvatar_fast_i8gemm(
    Tdata *y, const Tdata *bias,
    const int8_t *x_packed, const float *x_scale,
    const int8_t *w_packed, const float *w_scale,
    int M, int N, int K, cudaStream_t stream) {
    if (const char *env = std::getenv("INFINIOP_ILUVATAR_FAST_I8GEMM")) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0) {
            return false;
        }
    }
    if constexpr (!std::is_same_v<Tdata, __nv_bfloat16> && !std::is_same_v<Tdata, half>) {
        return false;
    }
    if (M < 1 || M > 32 || N < 1 || K < 128 || (K % 8) != 0) {
        return false;
    }
    // Medium batch (5 <= M <= 32): BI-V150 Intra-CTA Split-K Hardware SME + 16x16x32 INT8 TCU Fused Dequant GEMM
    // NWARPS_N = 1 uses __syncwarp() only (ZERO __syncthreads() in K-loop) + compact SLB!
    if (M >= 5 && (K % 64) == 0 && (N % 16) == 0
        && (reinterpret_cast<uintptr_t>(x_packed) & 63) == 0
        && (reinterpret_cast<uintptr_t>(w_packed) & 63) == 0) {
        if (M <= 16) {
            if (N <= 384 && K >= 2048) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 1, 8, 16, 1, Tdata>
                    <<<dim3(N / 16, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N >= 2048 && K <= 512 && (N % 128) == 0) {
                iluvatar_w8a8_sme_tcu_fused_kernel<4, 2, 2, 16, 1, Tdata>
                    <<<dim3(N / 128, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N >= 2048 && (N % 64) == 0) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 4, 4, 16, 1, Tdata>
                    <<<dim3(N / 64, 1), 256, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N >= 1536 && (N % 48) == 0 && K >= 2048) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 3, 8, 16, 1, Tdata>
                    <<<dim3(N / 48, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if ((N % 32) == 0 && K >= 512) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 2, 8, 16, 1, Tdata>
                    <<<dim3(N / 32, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 1, 4, 16, 1, Tdata>
                    <<<dim3(N / 16, 1), 256, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            }
            return true;
        } else {
            // 17 <= M <= 32: Shifted 100%-in-bounds Hardware SME!
            // For small-N (N <= 512) & N=1536, BM=16 with gy=2 doubles CU occupancy & hits L2 weight cache (-35%..-45%).
            if (N <= 256 && K >= 2048) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 1, 8, 16, 1, Tdata>
                    <<<dim3(N / 16, 2), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N <= 512 && (N % 32) == 0 && K >= 2048) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 2, 8, 16, 1, Tdata>
                    <<<dim3(N / 32, 2), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N >= 2048 && K <= 512 && (N % 128) == 0) {
                iluvatar_w8a8_sme_tcu_fused_kernel<4, 2, 2, 32, 1, Tdata>
                    <<<dim3(N / 128, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N >= 2048 && (N % 64) == 0) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 4, 4, 32, 1, Tdata>
                    <<<dim3(N / 64, 1), 256, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if (N >= 1536 && (N % 64) == 0 && K >= 2048) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 4, 4, 16, 1, Tdata>
                    <<<dim3(N / 64, 2), 256, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else if ((N % 32) == 0 && K >= 512) {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 2, 8, 32, 1, Tdata>
                    <<<dim3(N / 32, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            } else {
                iluvatar_w8a8_sme_tcu_fused_kernel<1, 1, 8, 32, 1, Tdata>
                    <<<dim3(N / 16, 1), 512, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K);
            }
            return true;
        }
    }
    // Small decode batch (1 <= M <= 4, or SME alignment fallback for M <= 16): Native __dp4a + u64 + __ldkop<2>
    if (M > 16) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_packed) & 7) != 0
        || (reinterpret_cast<uintptr_t>(w_packed) & 7) != 0) {
        return false;
    }
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16>) {
        // Keep the fused scale order. More CTAs expose parallelism for narrow outputs.
        if (M == 1 && !bias && N == 768 && K == 4096) {
            iluvatar_fused_w8a8_dp4a_kernel<32, 128, 1, 1, Tdata, 4096, 768>
                <<<192, 128, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, nullptr, M, N, K);
            return true;
        }
        if (M == 1 && !bias && N == 4096 && K == 512) {
            iluvatar_fused_w8a8_dp4a_kernel<32, 256, 2, 1, Tdata, 512, 4096>
                <<<256, 256, 0, stream>>>(y, x_packed, x_scale, w_packed, w_scale, nullptr, M, N, K);
            return true;
        }
    }
    if (K <= 1024 && N >= 2048) {
        dispatch_w8a8_m_cols<16, 256, 2, Tdata>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K, stream);
    } else if (N <= 1024 && K < 2048) {
        dispatch_w8a8_m_cols<32, 256, 1, Tdata>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K, stream);
    } else {
        dispatch_w8a8_m_cols<32, 256, 2, Tdata>(y, x_packed, x_scale, w_packed, w_scale, bias, M, N, K, stream);
    }
    return true;
}

} // namespace
#endif

namespace op::i8gemm::nvidia {

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
};

Descriptor::~Descriptor() {
    delete _opaque;
}

#ifdef ENABLE_NVIDIA_API
inline int getSMVersion() {
    int device{-1};
    CHECK_CUDA(cudaGetDevice(&device));
    int sm_major = 0;
    int sm_minor = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device));
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device));
    return sm_major * 10 + sm_minor;
}
#endif

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle_,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t out_desc,
    infiniopTensorDescriptor_t bias_desc,
    infiniopTensorDescriptor_t a_desc,
    infiniopTensorDescriptor_t a_scale_desc,
    infiniopTensorDescriptor_t b_desc,
    infiniopTensorDescriptor_t b_scale_desc) {
    auto handle = reinterpret_cast<device::nvidia::Handle *>(handle_);
    auto dtype = out_desc->dtype();

    CHECK_DTYPE(dtype, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    auto result = I8GemmInfo::create(out_desc, a_desc, b_desc, MatrixLayout::COL_MAJOR);
    CHECK_RESULT(result);
    size_t workspace_size = out_desc->dim(0) * out_desc->dim(1) * sizeof(int32_t);
    *desc_ptr = new Descriptor(
        new Opaque{handle->internal()},
        result.take(), workspace_size, dtype,
        handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

#if defined(ENABLE_ILUVATAR_API) || defined(ENABLE_QY_API) || defined(ENABLE_HYGON_API)
template <unsigned int BLOCK_SIZE, typename Tdata>
infiniStatus_t Descriptor::launchKernel(const I8GemmInfo &info, Tdata *y, const Tdata *bias, const int8_t *x_packed, const float *x_scale, const int8_t *w_packed, const float *w_scale, void *stream_, void *workspace) const {
    cudaStream_t stream = (cudaStream_t)stream_;
    int M = (int)info.m;
    int K = (int)info.k;
    int N = (int)info.n;
    const bool prof_on = infinirt_prof::is_active();
    const uint64_t prof_t0 = prof_on ? infinirtSpecProfNowNs() : 0ULL;

#if defined(ENABLE_ILUVATAR_API)
    int gpu_slot = -1;
    if (prof_on && device_id == 0) {
        static thread_local uint32_t i8_seq = 0;
        if ((i8_seq++ & 7u) == 0u) {
            gpu_slot = infinirtSpecProfAsyncBegin(
                0, stream_, INFINI_PROF_LOWPREC_HIT, INFINI_PROF_LAYER_DEVICE_TRACE,
                M, N, K, "w8a8_int8_gemm");
        }
    }
    if (try_launch_iluvatar_fast_i8gemm<Tdata>(y, bias, x_packed, x_scale, w_packed, w_scale, M, N, K, stream)) {
        if (gpu_slot >= 0) {
            infinirtSpecProfAsyncEnd(gpu_slot, stream_);
        }
        if (prof_on) {
            const uint64_t t1 = infinirtSpecProfNowNs();
            const uint64_t dur = t1 >= prof_t0 ? (t1 - prof_t0) : 0ULL;
            const char *shape_tag = (M <= 4) ? "w8a8_dp4a" : (M <= 16 ? "w8a8_sme_bm16" : "w8a8_sme_bm32");
            infinirtSpecProfRecord(INFINI_PROF_KERNEL_LAUNCH, INFINI_PROF_LAYER_OP_DISPATCH,
                                   INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                   M, N, K, 1u, shape_tag);
            infinirtSpecProfRecord(INFINI_PROF_LOWPREC_HIT, INFINI_PROF_LAYER_OP_DISPATCH,
                                   INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                   M, N, 1, 1u, "w8a8_fastpath_hit");
            infinirtSpecProfRecord(INFINI_PROF_QUANT_DEQUANT, INFINI_PROF_LAYER_OP_DISPATCH,
                                   INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, 0u,
                                   M, N, K, 1u, "fused_epilogue_dequant");
            infinirtSpecProfRecord(INFINI_PROF_DYNAMIC_SHAPE, INFINI_PROF_LAYER_OP_DISPATCH,
                                   INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                   M, N, K, 1u, shape_tag);
        }
        return INFINI_STATUS_SUCCESS;
    }
#endif

    char *workspace_ptr = reinterpret_cast<char *>(workspace);
    int32_t *y_packed = reinterpret_cast<int32_t *>(workspace_ptr);
    const int32_t alpha_I = 1;
    const int32_t beta_I = 0;
    int lda = K; // w_packed is column-major [K, N]
    int ldb = K; // x_packed is row-major [M, K]
    int ldc = N; // y_packed is row-major [M, N]
    CHECK_STATUS(this->_opaque->internal->useCublas(
        stream,
        [&](cublasHandle_t handle) {
            CHECK_CUBLAS(cublasGemmEx(
                handle,
                CUBLAS_OP_T, // A = w_packed^T : [N, K]
                CUBLAS_OP_N, // B = x_packed^T viewed column-major : [K, M]
                N,           // m
                M,           // n
                K,           // k
                &alpha_I,
                w_packed, CUDA_R_8I, lda,
                x_packed, CUDA_R_8I, ldb,
                &beta_I,
                y_packed, CUDA_R_32I, ldc,
#if defined(ENABLE_ILUVATAR_API)
                CUDA_R_32I,
#else
                CUBLAS_COMPUTE_32I,
#endif
                CUBLAS_GEMM_DEFAULT));
            return INFINI_STATUS_SUCCESS;
        }));
#if defined(ENABLE_ILUVATAR_API)
    if constexpr (std::is_same_v<Tdata, __nv_bfloat16> || std::is_same_v<Tdata, half>) {
        if ((N % 4) == 0 && (reinterpret_cast<uintptr_t>(y) & 7) == 0
            && (reinterpret_cast<uintptr_t>(y_packed) & 15) == 0
            && (reinterpret_cast<uintptr_t>(w_scale) & 15) == 0) {
            const size_t total4 = static_cast<size_t>(M) * (N >> 2);
            const uint32_t threads = 256;
            const uint32_t blocks = static_cast<uint32_t>((total4 + threads - 1) / threads);
            iluvatar_post_sym_vec4_kernel<Tdata><<<blocks, threads, 0, stream>>>(
                y, y_packed, bias, x_scale, w_scale, M, N);
            if (gpu_slot >= 0) {
                infinirtSpecProfAsyncEnd(gpu_slot, stream_);
            }
            if (prof_on) {
                const uint64_t t1 = infinirtSpecProfNowNs();
                const uint32_t dur = static_cast<uint32_t>(t1 >= prof_t0 ? (t1 - prof_t0) : 0ULL);
                infinirtSpecProfRecord(INFINI_PROF_KERNEL_LAUNCH, INFINI_PROF_LAYER_OP_DISPATCH,
                                       INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                       M, N, K, 0u, "w8a8_cublas_post_sym");
                infinirtSpecProfRecord(INFINI_PROF_LOWPREC_HIT, INFINI_PROF_LAYER_OP_DISPATCH,
                                       INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                       M, N, 0, 0u, "w8a8_cublas_fallback");
                infinirtSpecProfRecord(INFINI_PROF_QUANT_DEQUANT, INFINI_PROF_LAYER_OP_DISPATCH,
                                       INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                       M, N, K, 2u, "post_sym_dequant");
                infinirtSpecProfRecord(INFINI_PROF_DYNAMIC_SHAPE, INFINI_PROF_LAYER_OP_DISPATCH,
                                       INFINI_PROF_TS_STEADY_CLOCK, device_id, prof_t0, dur,
                                       M, N, K, 0u, "w8a8_prefill_cublas");
            }
            return INFINI_STATUS_SUCCESS;
        }
    }
#endif
    constexpr unsigned int BLOCK_SIZE_x = 32;
    constexpr unsigned int BLOCK_SIZE_y = 32;

    int num_block_x = (N + BLOCK_SIZE_x - 1) / BLOCK_SIZE_x;
    int num_block_y = (M + BLOCK_SIZE_y - 1) / BLOCK_SIZE_y;
    dim3 block_dim(BLOCK_SIZE_x, BLOCK_SIZE_y, 1);
    dim3 grid_dim(num_block_x, num_block_y, 1);
    if (bias == nullptr) {
        postSym<Tdata><<<grid_dim, block_dim, 0, stream>>>(y, y_packed, x_packed, x_scale, w_packed, w_scale, M, K, N);
    } else {
        postSym<Tdata><<<grid_dim, block_dim, 0, stream>>>(y, y_packed, bias, x_packed, x_scale, w_packed, w_scale, M, K, N);
    }
#if defined(ENABLE_ILUVATAR_API)
    if (gpu_slot >= 0) {
        infinirtSpecProfAsyncEnd(gpu_slot, stream_);
    }
#endif

    return INFINI_STATUS_SUCCESS;
}
#endif

infiniStatus_t Descriptor::calculate(
    void *workspace,
    size_t workspace_size,
    void *out,
    const void *bias,
    const void *a,
    const void *a_scale,
    const void *b,
    const void *b_scale,
    void *stream) const {
#if defined(ENABLE_NVIDIA_API) && defined(ENABLE_CUTLASS_API)
    auto sm_version = getSMVersion();
    if (sm_version >= 75 && sm_version < 80) {
        CHECK_DTYPE(this->_out_dtype, INFINI_DTYPE_F16);
        sm75_dispatch_shape<cutlass::half_t, cutlass::arch::Sm75, cutlass::gemm::GemmShape<8, 8, 16>>(
            out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
    } else if (sm_version >= 80 && sm_version < 90) {
        // sm86/sm89 has a much smaller shared memory size (100K) than sm80 (160K)
        if (sm_version == 86 || sm_version == 89) {
            if (this->_out_dtype == INFINI_DTYPE_BF16) {
                sm89_dispatch_shape<cutlass::bfloat16_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
                    out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
            } else {
                sm89_dispatch_shape<cutlass::half_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
                    out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
            }
        } else {
            if (this->_out_dtype == INFINI_DTYPE_BF16) {
                sm80_dispatch_shape<cutlass::bfloat16_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
                    out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
            } else {
                sm80_dispatch_shape<cutlass::half_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
                    out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
            }
        }
    } else if (sm_version == 90) {
#if defined CUDA_VERSION && CUDA_VERSION >= 12000
        // cutlass 3.x
        if (this->_out_dtype == INFINI_DTYPE_BF16) {
            sm90_dispatch_shape<cutlass::bfloat16_t>(
                out, a, b, a_scale, b_scale, bias,
                _info.m, _info.n, _info.k,
                _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(),
                stream);
        } else {
            sm90_dispatch_shape<cutlass::half_t>(
                out, a, b, a_scale, b_scale, bias,
                _info.m, _info.n, _info.k,
                _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(),
                stream);
        }
#else
        // // fallback to cutlass 2.x
        if (this->_out_dtype == INFINI_DTYPE_BF16) {
            sm80_dispatch_shape<cutlass::bfloat16_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
                out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
        } else {
            sm80_dispatch_shape<cutlass::half_t, cutlass::arch::Sm80, cutlass::gemm::GemmShape<16, 8, 32>>(
                out, a, b, a_scale, b_scale, bias, _info.m, _info.n, _info.k, _info.a_matrix.ld(), _info.b_matrix.ld(), _info.out_matrix.ld(), stream);
        }
#endif
    } else {
        return INFINI_STATUS_NOT_IMPLEMENTED;
    }
#elif defined(ENABLE_ILUVATAR_API) || defined(ENABLE_QY_API) || defined(ENABLE_HYGON_API)
#define CALCULATE_LINEAR(BLOCK_SIZE, TDATA) \
    launchKernel<BLOCK_SIZE, TDATA>(_info, (TDATA *)out, (const TDATA *)bias, (const int8_t *)a, (const float *)a_scale, (const int8_t *)b, (const float *)b_scale, stream, workspace)
#define CALCULATE_LINEAR_WITH_BLOCK_SIZE(BLOCK_SIZE)            \
    {                                                           \
        if (this->_out_dtype == INFINI_DTYPE_F16)               \
            return CALCULATE_LINEAR(BLOCK_SIZE, half);          \
        else if (this->_out_dtype == INFINI_DTYPE_F32)          \
            return CALCULATE_LINEAR(BLOCK_SIZE, float);         \
        else if (this->_out_dtype == INFINI_DTYPE_BF16)         \
            return CALCULATE_LINEAR(BLOCK_SIZE, __nv_bfloat16); \
        else                                                    \
            return INFINI_STATUS_BAD_TENSOR_DTYPE;              \
    }
    if (_opaque->internal->maxThreadsPerBlock() == CUDA_BLOCK_SIZE_1024) {
        CALCULATE_LINEAR_WITH_BLOCK_SIZE(CUDA_BLOCK_SIZE_1024)
    } else if (_opaque->internal->maxThreadsPerBlock() == CUDA_BLOCK_SIZE_512) {
        CALCULATE_LINEAR_WITH_BLOCK_SIZE(CUDA_BLOCK_SIZE_512)
    } else if (_opaque->internal->maxThreadsPerBlock() == CUDA_BLOCK_SIZE_4096) {
        CALCULATE_LINEAR_WITH_BLOCK_SIZE(CUDA_BLOCK_SIZE_4096)
    } else {
        return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
    }
#endif
    return INFINI_STATUS_SUCCESS;
}
} // namespace op::i8gemm::nvidia
