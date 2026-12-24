#include "../../../devices/nvidia/nvidia_handle.cuh"
#include "gemm_nvidia.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(ENABLE_ILUVATAR_API)
#include <dlfcn.h>
#include "infinirt.h"
#endif
#if !defined(ENABLE_ILUVATAR_API) && !defined(ENABLE_HYGON_API)
#include <cublasLt.h>
#endif

namespace op::gemm::nvidia {

#if defined(ENABLE_ILUVATAR_API)
namespace {

inline bool env_disabled(const char *name) {
    if (const char *v = std::getenv(name)) {
        return (std::strcmp(v, "0") == 0) || (std::strcmp(v, "false") == 0);
    }
    return false;
}

// Dynamic C++ binding for CoreX libcuinfer.so cuinferCustomGemmEx (BF16/FP16 decode GEMV).
// Zero Python overhead, ws=0 for small-N 64-aligned shapes, 100% CUDA-Graph safe, supports beta != 0.
struct CuinferGemmApi {
    using CreateFn = int (*)(void **);
    using DestroyFn = int (*)(void *);
    using SetStreamFn = int (*)(void *, cudaStream_t);
    using GetWsFn = int (*)(int, int, int, int, int, int, int, int, int, int, size_t *);
    using CustomGemmExFn = int (*)(
        void *, cudaStream_t, int, int, int, int, int, int, const void *,
        const void *, int, int, long long,
        const void *, int, int, long long,
        const void *, void *, int, int, long long,
        int, int, int, const void *, const void *, int, void *);

    void *lib = nullptr;
    CreateFn create = nullptr;
    DestroyFn destroy = nullptr;
    SetStreamFn set_stream = nullptr;
    GetWsFn get_ws = nullptr;
    CustomGemmExFn custom_gemm_ex = nullptr;
    bool ready = false;

    CuinferGemmApi() {
        const char *paths[] = {
            "/usr/local/corex/lib64/libcuinfer.so",
            "libcuinfer.so",
            "libcuinfer.so.7",
        };
        for (const char *p : paths) {
            lib = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (lib) {
                break;
            }
        }
        if (!lib) {
            return;
        }
        create = reinterpret_cast<CreateFn>(dlsym(lib, "cuinferCreate"));
        destroy = reinterpret_cast<DestroyFn>(dlsym(lib, "cuinferDestroy"));
        set_stream = reinterpret_cast<SetStreamFn>(dlsym(lib, "cuinferSetStream"));
        get_ws = reinterpret_cast<GetWsFn>(dlsym(lib, "cuinferGetCustomGemmExWorkspace"));
        custom_gemm_ex = reinterpret_cast<CustomGemmExFn>(dlsym(lib, "cuinferCustomGemmEx"));
        ready = (create && destroy && set_stream && get_ws && custom_gemm_ex);
    }
};

inline const CuinferGemmApi &get_cuinfer_gemm_api() {
    static CuinferGemmApi api;
    return api;
}

struct ThreadCuinferHandle {
    static constexpr int kMaxDevs = 32;
    void *handles[kMaxDevs] = {nullptr};
    cudaStream_t streams[kMaxDevs] = {nullptr};

    ~ThreadCuinferHandle() {
        const auto &api = get_cuinfer_gemm_api();
        if (!api.ready) {
            return;
        }
        for (int i = 0; i < kMaxDevs; ++i) {
            if (handles[i]) {
                api.destroy(handles[i]);
                handles[i] = nullptr;
            }
        }
    }

    void *get(int dev, cudaStream_t stream) {
        if (dev < 0 || dev >= kMaxDevs) {
            return nullptr;
        }
        const auto &api = get_cuinfer_gemm_api();
        if (!api.ready) {
            return nullptr;
        }
        if (!handles[dev]) {
            if (api.create(&handles[dev]) != 0 || !handles[dev]) {
                handles[dev] = nullptr;
                return nullptr;
            }
            streams[dev] = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(~0ULL));
        }
        if (streams[dev] != stream) {
            if (api.set_stream(handles[dev], stream) != 0) {
                return nullptr;
            }
            streams[dev] = stream;
        }
        return handles[dev];
    }
};

inline bool launch_iluvatar_cuinfer_gemv(
    infiniDtype_t dtype,
    const MatmulInfo &info,
    void *c, float beta,
    const void *a, const void *b, float alpha,
    cublasOperation_t op_a, cublasOperation_t op_b,
    cudaStream_t stream) {
    if (env_disabled("INFINIOP_ILUVATAR_CUINFER_GEMV")) {
        return false;
    }
    if (info.batch != 1 || info.n < 1 || info.n > 16) {
        return false;
    }
    if (dtype != INFINI_DTYPE_BF16 && dtype != INFINI_DTYPE_F16) {
        return false;
    }
    if (op_a != CUBLAS_OP_T || op_b != CUBLAS_OP_N || info.c_matrix.row_stride != 1) {
        return false;
    }
    const ptrdiff_t lda = info.a_matrix.ld();
    const ptrdiff_t ldb = info.b_matrix.ld();
    const ptrdiff_t ldc = info.c_matrix.ld();
    // cuinferCustomGemmEx requires packed lda==k, ldb==k, ldc==m and k%64==0, m%4==0.
    // On BI-V150, ixblas is slightly faster for very tall vocab heads (m > 8192);
    // cuinfer wins decisively (+18%..+145%) across all hidden/FFN/QKV projections (m <= 8192).
    if (info.m > 8192 || (info.m % 4) != 0 || (info.k % 64) != 0) {
        return false;
    }
    if (lda != static_cast<ptrdiff_t>(info.k)
        || (info.n > 1 && ldb != static_cast<ptrdiff_t>(info.k))
        || ldc != static_cast<ptrdiff_t>(info.m)) {
        return false;
    }

    const auto &api = get_cuinfer_gemm_api();
    if (!api.ready) {
        return false;
    }
    const int M = static_cast<int>(info.m);
    const int N = static_cast<int>(info.n);
    const int K = static_cast<int>(info.k);
    const int cdt = (dtype == INFINI_DTYPE_BF16) ? 14 : 2; // CUDA_R_16BF=14, CUDA_R_16F=2
    constexpr int kCudaR32F = 0;
    constexpr int kOpT = 1;
    constexpr int kOpN = 0;

    size_t ws_size = 0;
    if (api.get_ws(M, N, K, kOpT, kOpN, cdt, cdt, cdt, kCudaR32F, kCudaR32F, &ws_size) != 0 || ws_size != 0) {
        return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    thread_local ThreadCuinferHandle tls_handles;
    void *handle = tls_handles.get(dev, stream);
    if (!handle) {
        return false;
    }

    const int rc = api.custom_gemm_ex(
        handle, stream, /*ptrMode=HOST*/ 0, kOpT, kOpN, M, N, K,
        &alpha,
        a, cdt, static_cast<int>(lda), 0LL,
        b, cdt, static_cast<int>(ldb), 0LL,
        &beta,
        c, cdt, static_cast<int>(ldc), 0LL,
        1, kCudaR32F, kCudaR32F, nullptr, nullptr, /*CUINFER_GEMM_CUSTOM_NONE*/ 0, nullptr);
    return rc == 0;
}

// BI-V150 Native u64 (uint2) + __ldkop<2> (L1-bypass streaming) bfdot2/fdot2 GEMV:
// On BI-V150 (ivcore11), 64-bit streaming loads (__ldkop<2>, uint2) reach 593 GB/s vs
// 355 GB/s for 128-bit uint4 loads (+67% HBM read bandwidth!), accelerating unaligned-K
// shapes like FM9G-70B down_proj (K=3696) by 3.45x over ixblas and 1.50x over uint4!
template <int ROWS_PER_SUBWARP, int N_COLS>
__global__ void gemv_bf16_bfdot2_tn_kernel(
    __nv_bfloat16 *__restrict__ c,
    const __nv_bfloat16 *__restrict__ a,
    const __nv_bfloat16 *__restrict__ b,
    int M, int N, int K, ptrdiff_t lda, ptrdiff_t ldb, ptrdiff_t ldc,
    float alpha, float beta) {
    constexpr int SUBWARP = 32;
    constexpr int SUBWARPS = 256 / SUBWARP;
    const int sw = threadIdx.x / SUBWARP;
    const int lane = threadIdx.x % SUBWARP;
    const int cta_row0 = blockIdx.x * SUBWARPS * ROWS_PER_SUBWARP;
    const int row0 = cta_row0 + sw * ROWS_PER_SUBWARP;
    const int col0 = static_cast<int>(blockIdx.y) * N_COLS;
    if (row0 >= M || col0 >= N) {
        return;
    }

    const int K4 = K >> 2;
    const int lda4 = static_cast<int>(lda >> 2);
    // Uniform base pointer across the entire CTA so __ldkop<2> has a uniform descriptor
    // and local int32 offset never overflows even for multi-GB weights.
    const uint2 *__restrict__ a_cta_base = reinterpret_cast<const uint2 *>(a + static_cast<size_t>(cta_row0) * lda);
    int a_row_off[ROWS_PER_SUBWARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
        const int rr = (row0 + r < M) ? (row0 + r) : (M - 1);
        a_row_off[r] = (rr - cta_row0) * lda4;
    }

    const uint2 *__restrict__ b_ptrs[N_COLS];
#pragma unroll
    for (int col = 0; col < N_COLS; ++col) {
        const int gcol = (col0 + col < N) ? (col0 + col) : (N - 1);
        b_ptrs[col] = reinterpret_cast<const uint2 *>(b + static_cast<size_t>(gcol) * ldb);
    }

    float acc[ROWS_PER_SUBWARP][N_COLS];
#pragma unroll
    for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
#pragma unroll
        for (int col = 0; col < N_COLS; ++col) {
            acc[r][col] = 0.0f;
        }
    }

    for (int k4 = lane; k4 < K4; k4 += SUBWARP) {
        uint2 vb[N_COLS];
        uint2 va[ROWS_PER_SUBWARP];
#pragma unroll
        for (int col = 0; col < N_COLS; ++col) {
            vb[col] = b_ptrs[col][k4];
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
            va[r] = __ldkop<2>(a_cta_base, a_row_off[r] + k4);
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
            const v2bf16 *pa = reinterpret_cast<const v2bf16 *>(&va[r]);
#pragma unroll
            for (int col = 0; col < N_COLS; ++col) {
                const v2bf16 *pb = reinterpret_cast<const v2bf16 *>(&vb[col]);
                float s = acc[r][col];
                s = __ivcorex_bfdot2(pa[0], pb[0], s);
                s = __ivcorex_bfdot2(pa[1], pb[1], s);
                acc[r][col] = s;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
        const int rr = row0 + r;
#pragma unroll
        for (int col = 0; col < N_COLS; ++col) {
            const int gcol = col0 + col;
            float v = acc[r][col];
#pragma unroll
            for (int off = SUBWARP / 2; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off, SUBWARP);
            }
            if (lane == 0 && rr < M && gcol < N) {
                const size_t c_idx = static_cast<size_t>(gcol) * ldc + rr;
                float res = alpha * v;
                if (beta != 0.0f) {
                    res += beta * __bfloat162float(c[c_idx]);
                }
                c[c_idx] = __float2bfloat16_rn(res);
            }
        }
    }
}

template <int ROWS_PER_SUBWARP, int N_COLS>
__global__ void gemv_fp16_fdot2_tn_kernel(
    half *__restrict__ c,
    const half *__restrict__ a,
    const half *__restrict__ b,
    int M, int N, int K, ptrdiff_t lda, ptrdiff_t ldb, ptrdiff_t ldc,
    float alpha, float beta) {
    constexpr int SUBWARP = 32;
    constexpr int SUBWARPS = 256 / SUBWARP;
    const int sw = threadIdx.x / SUBWARP;
    const int lane = threadIdx.x % SUBWARP;
    const int cta_row0 = blockIdx.x * SUBWARPS * ROWS_PER_SUBWARP;
    const int row0 = cta_row0 + sw * ROWS_PER_SUBWARP;
    const int col0 = static_cast<int>(blockIdx.y) * N_COLS;
    if (row0 >= M || col0 >= N) {
        return;
    }

    const int K4 = K >> 2;
    const int lda4 = static_cast<int>(lda >> 2);
    const uint2 *__restrict__ a_cta_base = reinterpret_cast<const uint2 *>(a + static_cast<size_t>(cta_row0) * lda);
    int a_row_off[ROWS_PER_SUBWARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
        const int rr = (row0 + r < M) ? (row0 + r) : (M - 1);
        a_row_off[r] = (rr - cta_row0) * lda4;
    }

    const uint2 *__restrict__ b_ptrs[N_COLS];
#pragma unroll
    for (int col = 0; col < N_COLS; ++col) {
        const int gcol = (col0 + col < N) ? (col0 + col) : (N - 1);
        b_ptrs[col] = reinterpret_cast<const uint2 *>(b + static_cast<size_t>(gcol) * ldb);
    }

    float acc[ROWS_PER_SUBWARP][N_COLS];
#pragma unroll
    for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
#pragma unroll
        for (int col = 0; col < N_COLS; ++col) {
            acc[r][col] = 0.0f;
        }
    }

    for (int k4 = lane; k4 < K4; k4 += SUBWARP) {
        uint2 vb[N_COLS];
        uint2 va[ROWS_PER_SUBWARP];
#pragma unroll
        for (int col = 0; col < N_COLS; ++col) {
            vb[col] = b_ptrs[col][k4];
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
            va[r] = __ldkop<2>(a_cta_base, a_row_off[r] + k4);
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
            const v2f16 *pa = reinterpret_cast<const v2f16 *>(&va[r]);
#pragma unroll
            for (int col = 0; col < N_COLS; ++col) {
                const v2f16 *pb = reinterpret_cast<const v2f16 *>(&vb[col]);
                float s = acc[r][col];
                s = __ivcorex_fdot2(pa[0], pb[0], s);
                s = __ivcorex_fdot2(pa[1], pb[1], s);
                acc[r][col] = s;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_SUBWARP; ++r) {
        const int rr = row0 + r;
#pragma unroll
        for (int col = 0; col < N_COLS; ++col) {
            const int gcol = col0 + col;
            float v = acc[r][col];
#pragma unroll
            for (int off = SUBWARP / 2; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off, SUBWARP);
            }
            if (lane == 0 && rr < M && gcol < N) {
                const size_t c_idx = static_cast<size_t>(gcol) * ldc + rr;
                float res = alpha * v;
                if (beta != 0.0f) {
                    res += beta * __half2float(c[c_idx]);
                }
                c[c_idx] = __float2half_rn(res);
            }
        }
    }
}

bool launch_iluvatar_fast_gemv(
    infiniDtype_t dtype,
    const MatmulInfo &info,
    void *c, float beta,
    const void *a, const void *b, float alpha,
    cublasOperation_t op_a, cublasOperation_t op_b,
    cudaStream_t stream) {
    // 1. Prefer cuinferCustomGemmEx for 64-aligned small-N (1..16) BF16/FP16 GEMV (~575-636 GB/s).
    if (launch_iluvatar_cuinfer_gemv(dtype, info, c, beta, a, b, alpha, op_a, op_b, stream)) {
        return true;
    }

    if (env_disabled("INFINIOP_ILUVATAR_FAST_GEMV")) {
        return false;
    }
    if (info.batch != 1 || info.n < 1 || info.n > 16) {
        return false;
    }
    if (dtype != INFINI_DTYPE_BF16 && dtype != INFINI_DTYPE_F16) {
        return false;
    }
    if (op_a != CUBLAS_OP_T || op_b != CUBLAS_OP_N || info.c_matrix.row_stride != 1) {
        return false;
    }
    const ptrdiff_t lda = info.a_matrix.ld();
    const ptrdiff_t ldb = info.b_matrix.ld();
    const ptrdiff_t ldc = info.c_matrix.ld();
    // For 64-aligned shapes that skipped cuinfer (e.g., vocab head m > 8192), ixblas hits ~635 GB/s;
    // for unaligned K (e.g. FM9G-70B down_proj K=3696), ixblas drops to ~141 GB/s while our
    // u64 + __ldkop<2> bfdot2/fdot2 GEMV hits ~486-532 GB/s (3.45x faster) with exact FP32 acc!
    if ((info.k % 64 == 0) && (lda % 64 == 0)) {
        return false;
    }
    if (info.k < 256 || (info.k % 4) != 0 || (lda % 4) != 0 || (info.n > 1 && (ldb % 4) != 0)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a) & 7) != 0 || (reinterpret_cast<uintptr_t>(b) & 7) != 0) {
        return false;
    }

    const int M = static_cast<int>(info.m);
    const int N = static_cast<int>(info.n);
    const int K = static_cast<int>(info.k);
    if (dtype == INFINI_DTYPE_BF16) {
        auto *cp = static_cast<__nv_bfloat16 *>(c);
        const auto *ap = static_cast<const __nv_bfloat16 *>(a);
        const auto *bp = static_cast<const __nv_bfloat16 *>(b);
        if (N == 1) {
            dim3 grid((M + 63) / 64, 1);
            gemv_bf16_bfdot2_tn_kernel<8, 1><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else if (N == 2) {
            dim3 grid((M + 31) / 32, 1);
            gemv_bf16_bfdot2_tn_kernel<4, 2><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else if (N == 3) {
            dim3 grid((M + 31) / 32, 1);
            gemv_bf16_bfdot2_tn_kernel<4, 3><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else if (N == 4) {
            dim3 grid((M + 31) / 32, 1);
            gemv_bf16_bfdot2_tn_kernel<4, 4><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else {
            dim3 grid((M + 31) / 32, (N + 3) / 4);
            gemv_bf16_bfdot2_tn_kernel<4, 4><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        }
        return true;
    } else {
        auto *cp = static_cast<half *>(c);
        const auto *ap = static_cast<const half *>(a);
        const auto *bp = static_cast<const half *>(b);
        if (N == 1) {
            dim3 grid((M + 63) / 64, 1);
            gemv_fp16_fdot2_tn_kernel<8, 1><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else if (N == 2) {
            dim3 grid((M + 31) / 32, 1);
            gemv_fp16_fdot2_tn_kernel<4, 2><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else if (N == 3) {
            dim3 grid((M + 31) / 32, 1);
            gemv_fp16_fdot2_tn_kernel<4, 3><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else if (N == 4) {
            dim3 grid((M + 31) / 32, 1);
            gemv_fp16_fdot2_tn_kernel<4, 4><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        } else {
            dim3 grid((M + 31) / 32, (N + 3) / 4);
            gemv_fp16_fdot2_tn_kernel<4, 4><<<grid, 256, 0, stream>>>(cp, ap, bp, M, N, K, lda, ldb, ldc, alpha, beta);
        }
        return true;
    }
}

} // namespace
#endif

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
#if !defined(ENABLE_ILUVATAR_API) && !defined(ENABLE_HYGON_API)
    cublasLtHandle_t lt_handle = nullptr;
    cublasLtMatmulDesc_t lt_desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;

    void destroyLtDescriptors();
    bool createBf16LtDescriptors(const MatmulInfo &info);
#endif
};

#if !defined(ENABLE_ILUVATAR_API) && !defined(ENABLE_HYGON_API)
static size_t ltLayoutRows(const BlasMatrix &matrix) {
    return matrix.row_stride == 1 ? matrix.rows : matrix.cols;
}

static size_t ltLayoutCols(const BlasMatrix &matrix) {
    return matrix.row_stride == 1 ? matrix.cols : matrix.rows;
}

static bool setLtLayoutBatch(cublasLtMatrixLayout_t layout, const BlasMatrix &matrix, size_t batch) {
    int32_t batch_count = static_cast<int32_t>(batch);
    int64_t stride = static_cast<int64_t>(matrix.stride);
    return cublasLtMatrixLayoutSetAttribute(
               layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
               &batch_count, sizeof(batch_count))
            == CUBLAS_STATUS_SUCCESS
        && cublasLtMatrixLayoutSetAttribute(
               layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
               &stride, sizeof(stride))
               == CUBLAS_STATUS_SUCCESS;
}

void Descriptor::Opaque::destroyLtDescriptors() {
    if (a_layout) {
        cublasLtMatrixLayoutDestroy(a_layout);
        a_layout = nullptr;
    }
    if (b_layout) {
        cublasLtMatrixLayoutDestroy(b_layout);
        b_layout = nullptr;
    }
    if (c_layout) {
        cublasLtMatrixLayoutDestroy(c_layout);
        c_layout = nullptr;
    }
    if (lt_desc) {
        cublasLtMatmulDescDestroy(lt_desc);
        lt_desc = nullptr;
    }
    if (lt_handle) {
        cublasLtDestroy(lt_handle);
        lt_handle = nullptr;
    }
}

bool Descriptor::Opaque::createBf16LtDescriptors(const MatmulInfo &info) {
    auto op_a = info.a_matrix.row_stride == 1 ? CUBLAS_OP_N : CUBLAS_OP_T;
    auto op_b = info.b_matrix.row_stride == 1 ? CUBLAS_OP_N : CUBLAS_OP_T;

    if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatmulDescCreate(&lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(
            lt_desc, CUBLASLT_MATMUL_DESC_TRANSA,
            &op_a, sizeof(op_a))
        != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(
            lt_desc, CUBLASLT_MATMUL_DESC_TRANSB,
            &op_b, sizeof(op_b))
        != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    if (cublasLtMatrixLayoutCreate(
            &a_layout, CUDA_R_16BF,
            ltLayoutRows(info.a_matrix), ltLayoutCols(info.a_matrix),
            info.a_matrix.ld())
        != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatrixLayoutCreate(
            &b_layout, CUDA_R_16BF,
            ltLayoutRows(info.b_matrix), ltLayoutCols(info.b_matrix),
            info.b_matrix.ld())
        != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (cublasLtMatrixLayoutCreate(
            &c_layout, CUDA_R_16BF,
            ltLayoutRows(info.c_matrix), ltLayoutCols(info.c_matrix),
            info.c_matrix.ld())
        != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    return setLtLayoutBatch(a_layout, info.a_matrix, info.batch)
        && setLtLayoutBatch(b_layout, info.b_matrix, info.batch)
        && setLtLayoutBatch(c_layout, info.c_matrix, info.batch);
}
#endif

Descriptor::~Descriptor() {
#if !defined(ENABLE_ILUVATAR_API) && !defined(ENABLE_HYGON_API)
    if (_opaque) {
        _opaque->destroyLtDescriptors();
    }
#endif
    delete _opaque;
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle_,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t c_desc,
    infiniopTensorDescriptor_t a_desc,
    infiniopTensorDescriptor_t b_desc) {
    auto handle = reinterpret_cast<device::nvidia::Handle *>(handle_);
    auto dtype = c_desc->dtype();

    CHECK_DTYPE(dtype, INFINI_DTYPE_F16, INFINI_DTYPE_F32, INFINI_DTYPE_BF16);

    auto result = MatmulInfo::create(c_desc, a_desc, b_desc, MatrixLayout::COL_MAJOR);
    CHECK_RESULT(result);

    auto info = result.take();
    auto opaque = new Opaque{handle->internal()};
#if !defined(ENABLE_ILUVATAR_API) && !defined(ENABLE_HYGON_API)
    if (dtype == INFINI_DTYPE_BF16 && !opaque->createBf16LtDescriptors(info)) {
        opaque->destroyLtDescriptors();
    }
#endif

    *desc_ptr = new Descriptor(
        dtype, info, 0,
        opaque,
        handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *workspace,
    size_t workspace_size,
    void *c,
    float beta,
    const void *a,
    const void *b,
    float alpha,
    void *stream) const {

    cudaDataType a_type, b_type, c_type;
#if defined(ENABLE_ILUVATAR_API) || defined(ENABLE_HYGON_API)
    cudaDataType compute_type;
#else
    cublasComputeType_t compute_type;
#endif

    switch (_dtype) {
    case INFINI_DTYPE_F16:
        a_type = b_type = c_type = CUDA_R_16F;
#if defined(ENABLE_ILUVATAR_API) || defined(ENABLE_HYGON_API)
        compute_type = CUDA_R_32F;
#else
        compute_type = CUBLAS_COMPUTE_32F;
#endif
        break;
    case INFINI_DTYPE_BF16:
        a_type = b_type = c_type = CUDA_R_16BF;
#if defined(ENABLE_ILUVATAR_API) || defined(ENABLE_HYGON_API)
        compute_type = CUDA_R_32F;
#else
        compute_type = CUBLAS_COMPUTE_32F;
#endif
        break;
    case INFINI_DTYPE_F32:
        a_type = b_type = c_type = CUDA_R_32F;
#if defined(ENABLE_ILUVATAR_API) || defined(ENABLE_HYGON_API)
        compute_type = CUDA_R_32F;
#else
        compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
#endif
        break;

    default:
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

    if (_info.is_transed) {
        std::swap(a, b);
    }

    auto op_a = _info.a_matrix.row_stride == 1 ? CUBLAS_OP_N : CUBLAS_OP_T;
    auto op_b = _info.b_matrix.row_stride == 1 ? CUBLAS_OP_N : CUBLAS_OP_T;

#if defined(ENABLE_ILUVATAR_API)
    {
        const bool prof_on = infinirt_prof::is_active();
        int gpu_slot = -1;
        auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
        if (prof_on && _info.n <= 16 && (_dtype == INFINI_DTYPE_BF16 || _dtype == INFINI_DTYPE_F16)) {
            int dev_id = 0;
            if (infinirtGetDevice(nullptr, &dev_id) == INFINI_STATUS_SUCCESS && dev_id == 0) {
                static thread_local uint32_t gemv_seq = 0;
                if ((gemv_seq++ & 7u) == 0u) {
                    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(cuda_stream, &cap_status) == cudaSuccess &&
                        cap_status == cudaStreamCaptureStatusNone) {
                        gpu_slot = infinirtSpecProfAsyncBegin(
                            0, static_cast<infinirtStream_t>(stream), INFINI_PROF_LOWPREC_HIT,
                            INFINI_PROF_LAYER_DEVICE_TRACE,
                            static_cast<int32_t>(_info.m), static_cast<int32_t>(_info.n),
                            static_cast<int32_t>(_info.k), "bf16_gemv_fast");
                    }
                }
            }
        }
        if (launch_iluvatar_fast_gemv(
                _dtype, _info, c, beta, a, b, alpha, op_a, op_b, cuda_stream)) {
            if (gpu_slot >= 0) {
                infinirtSpecProfAsyncEnd(gpu_slot, static_cast<infinirtStream_t>(stream));
            }
            if (cudaGetLastError() != cudaSuccess) {
                return INFINI_STATUS_INTERNAL_ERROR;
            }
            return INFINI_STATUS_SUCCESS;
        }
        if (gpu_slot >= 0) {
            infinirtSpecProfAsyncEnd(gpu_slot, static_cast<infinirtStream_t>(stream));
        }
    }
#endif

#if !defined(ENABLE_ILUVATAR_API) && !defined(ENABLE_HYGON_API)
    if (_dtype == INFINI_DTYPE_BF16 && _opaque->lt_handle && _opaque->lt_desc
        && _opaque->a_layout && _opaque->b_layout && _opaque->c_layout) {
        auto lt_status = cublasLtMatmul(
            _opaque->lt_handle,
            _opaque->lt_desc,
            &alpha,
            a,
            _opaque->a_layout,
            b,
            _opaque->b_layout,
            &beta,
            c,
            _opaque->c_layout,
            c,
            _opaque->c_layout,
            nullptr,
            workspace,
            workspace_size,
            (cudaStream_t)stream);
        if (lt_status == CUBLAS_STATUS_SUCCESS) {
            return INFINI_STATUS_SUCCESS;
        }
    }
#endif

    CHECK_STATUS(_opaque->internal->useCublas(
        (cudaStream_t)stream,
        [&](cublasHandle_t handle) {
#if defined(ENABLE_ILUVATAR_API)
            if (_info.batch == 1 && (_dtype == INFINI_DTYPE_BF16 || _dtype == INFINI_DTYPE_F16)) {
                CHECK_CUBLAS(
                    cublasGemmEx(
                        handle,
                        op_a,
                        op_b,
                        static_cast<int>(_info.m),
                        static_cast<int>(_info.n),
                        static_cast<int>(_info.k),
                        &alpha,
                        a,
                        a_type,
                        static_cast<int>(_info.a_matrix.ld()),
                        b,
                        b_type,
                        static_cast<int>(_info.b_matrix.ld()),
                        &beta,
                        c,
                        c_type,
                        static_cast<int>(_info.c_matrix.ld()),
                        compute_type,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                return INFINI_STATUS_SUCCESS;
            }
#endif
            CHECK_CUBLAS(
                cublasGemmStridedBatchedEx(
                    handle,
                    op_a,
                    op_b,
                    static_cast<int>(_info.m),
                    static_cast<int>(_info.n),
                    static_cast<int>(_info.k),
                    &alpha,
                    a,
                    a_type,
                    static_cast<int>(_info.a_matrix.ld()),
                    _info.a_matrix.stride,
                    b,
                    b_type,
                    static_cast<int>(_info.b_matrix.ld()),
                    _info.b_matrix.stride,
                    &beta,
                    c,
                    c_type,
                    static_cast<int>(_info.c_matrix.ld()),
                    _info.c_matrix.stride,
                    static_cast<int>(_info.batch),
                    compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            return INFINI_STATUS_SUCCESS;
        }));
    return INFINI_STATUS_SUCCESS;
}

} // namespace op::gemm::nvidia
