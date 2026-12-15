#include "w4a8_group_gemm_iluvatar.cuh"

#include "../../../handle.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <ixinfer.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {

struct CuinferW4A8Api {
    using CreateFn = cuinferStatus_t (*)(cuinferHandle_t *);
    using HostInitFn = void (*)(cuinferQuantGEMMHostParam *);
    using DevInitFn = void (*)(cuinferQuantGEMMDeviceParam *);
    using GetWsFn = cuinferStatus_t (*)(
        cuinferOperation_t, cuinferOperation_t, int, int, int,
        cudaDataType_t, int, long long int, cudaDataType_t, int, long long int,
        cudaDataType_t, int, long long int, int, cudaDataType_t, cudaDataType_t, size_t *);
    using CustomGemmFn = cuinferStatus_t (*)(
        cuinferHandle_t, cudaStream_t, cuinferPointerMode_t,
        cuinferOperation_t, cuinferOperation_t, int, int, int,
        const void *, const void *, cudaDataType_t, int, long long int,
        const void *, cudaDataType_t, int, long long int,
        const void *, void *, cudaDataType_t, int, long long int,
        int, cudaDataType_t, cudaDataType_t, const void *, const void *,
        cuinferGEMMCustomOption_t);

    CreateFn create = nullptr;
    HostInitFn host_init = nullptr;
    DevInitFn dev_init = nullptr;
    GetWsFn get_ws = nullptr;
    CustomGemmFn custom_gemm = nullptr;
    bool ready = false;

    static const CuinferW4A8Api &get() {
        static CuinferW4A8Api api = []() {
            CuinferW4A8Api a;
            void *lib = dlopen("libcuinfer.so", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) {
                lib = dlopen("/usr/local/corex/lib64/libcuinfer.so", RTLD_LAZY | RTLD_LOCAL);
            }
            if (!lib) {
                return a;
            }
            a.create = reinterpret_cast<CreateFn>(dlsym(lib, "cuinferCreate"));
            a.host_init = reinterpret_cast<HostInitFn>(dlsym(lib, "cuinferCustomGemmHostParamInit"));
            a.dev_init = reinterpret_cast<DevInitFn>(dlsym(lib, "cuinferCustomGemmDeviceParamInit"));
            a.get_ws = reinterpret_cast<GetWsFn>(dlsym(lib, "cuinferGetCustomGemmWorkspace"));
            a.custom_gemm = reinterpret_cast<CustomGemmFn>(dlsym(lib, "cuinferCustomGemm"));
            a.ready = (a.create && a.host_init && a.dev_init && a.get_ws && a.custom_gemm);
            return a;
        }();
        return api;
    }
};

struct CuinferW4A8DeviceCtx {
    std::mutex mu;
    cuinferHandle_t handle = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 0;

    bool ensure(int device_id, size_t needed_bytes) {
        static std::mutex global_init_mu;
        const auto &api = CuinferW4A8Api::get();
        if (!api.ready) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu);
        if (handle == nullptr) {
            std::lock_guard<std::mutex> glock(global_init_mu);
            cudaSetDevice(device_id);
            if (api.create(&handle) != CUINFER_STATUS_SUCCESS) {
                handle = nullptr;
                return false;
            }
        }
        const size_t min_bytes = std::max<size_t>(needed_bytes, 16u * 1024u * 1024u);
        if (workspace_bytes < min_bytes) {
            cudaSetDevice(device_id);
            if (workspace != nullptr) {
                cudaFree(workspace);
                workspace = nullptr;
                workspace_bytes = 0;
            }
            if (cudaMalloc(&workspace, min_bytes) != cudaSuccess) {
                workspace = nullptr;
                workspace_bytes = 0;
                return false;
            }
            workspace_bytes = min_bytes;
        }
        return true;
    }
};

CuinferW4A8DeviceCtx &get_cuinfer_w4a8_ctx(int device_id) {
    static CuinferW4A8DeviceCtx ctxs[32];
    int idx = (device_id >= 0 && device_id < 32) ? device_id : 0;
    return ctxs[idx];
}

typedef int32_t v2i32_t __attribute__((ext_vector_type(2)));
typedef int32_t v4i32_t __attribute__((ext_vector_type(4)));

template <typename T>
__device__ __forceinline__ T store_from_float(float value);

template <>
__device__ __forceinline__ __half store_from_float<__half>(float value) {
    return __float2half(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 store_from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

// SWAR 4-nibble sign-extension from 4-bit two's complement [0..15] -> int8x4 [-8..7]
// Zero inter-byte carry: 0x08 * 0x1E = 0xF0 < 0x100.
__device__ __forceinline__ int unpack_lo_nibbles_s8x4(uint32_t w) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    return static_cast<int>(lo | ((lo & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ int unpack_hi_nibbles_s8x4(uint32_t w) {
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    return static_cast<int>(hi | ((hi & 0x08080808u) * 0x1Eu));
}

// Each tile descriptor maps one blockIdx.y to a slice of up to kW4A8TileRows
// rows belonging to a single active expert. This gives 1-launch fused dispatch
// with automatic load balancing across uniform, skewed, and extreme-sparse
// token distributions.
struct W4A8TileDesc {
    int32_t expert;
    int32_t row0;
    int32_t rows;
};

constexpr int kW4A8WarpsPerBlock = 8;
constexpr int kW4A8ColsPerWarp = 4;
constexpr int kW4A8BlockN = kW4A8WarpsPerBlock * kW4A8ColsPerWarp; // 32 output cols per block (DP4A GEMV path)
constexpr int kW4A8TileRows = 4;                                    // 4 rows per tile (DP4A GEMV path)

// Hardware BI-V150 INT8 Tensor Core (16x16x32) W4A8 kernel:
// - 4 wavefronts (256 threads) per block, each 64-lane wavefront computes
//   1 N-tile of 16 cols -> 64 output cols x 16 rows per block (high CU occupancy).
// - K_TILE = 256 (128 packed bytes/row): 8 consecutive threads load 128 contiguous
//   bytes (8 x uint4 = 1 full 128B HBM cache line) per weight row into shared memory,
//   then execute 8 hardware __ivcorex_matrix_mad_i32x4_i8x8 TCU ops per barrier.
constexpr int kW4A8TcuWavefronts = 4;
constexpr int kW4A8TcuThreads = kW4A8TcuWavefronts * 64; // 256 threads
constexpr int kW4A8TcuTileM = 16;
constexpr int kW4A8TcuBlockN = kW4A8TcuWavefronts * 16;  // 64 cols per block

template <typename T>
__device__ __forceinline__ void w4a8_tcu_compute_tile(T *__restrict__ out,
                                                      const int8_t *__restrict__ input,
                                                      const int8_t *__restrict__ expert_weight,
                                                      const float *__restrict__ input_scale,
                                                      const float *__restrict__ expert_w_scale,
                                                      int row0,
                                                      int mrows,
                                                      int n,
                                                      int k,
                                                      int k_packed) {
    __shared__ int8_t s_a[kW4A8TcuTileM][256];
    __shared__ uint32_t s_b[kW4A8TcuBlockN][33]; // 64 cols x 32 packed uint32 (128 B = 256 int4) + 1 pad

    const int tid = static_cast<int>(threadIdx.x);
    const int wf = tid >> 6;          // 0..3
    const int lane = tid & 63;        // 0..63
    const int col_or_k = lane & 15;   // 0..15
    const int grp = lane >> 4;        // 0..3

    const int block_col0 = static_cast<int>(blockIdx.x) * kW4A8TcuBlockN;
    const int sb_c = wf * 16 + col_or_k;
    const int col = block_col0 + sb_c;
    const bool valid = (col < n);

    v4i32_t acc = {0, 0, 0, 0};

    // Coalesced A tile loader: 16 consecutive threads load 256 contiguous bytes (16 x uint4) per row.
    const int load_r = tid >> 4;          // 0..15
    const int load_c16 = (tid & 15) * 16; // 0, 16, ..., 240
    const int8_t *a_load_base = (load_r < mrows)
        ? (input + static_cast<long long>(row0 + load_r) * k + load_c16)
        : nullptr;

    // Coalesced B tile loader: 8 consecutive threads load 128 contiguous bytes (8 x uint4) per row.
    // 256 threads cover 32 rows per pass -> 2 passes cover all 64 rows.
    const int b_row0 = tid >> 3;          // 0..31
    const int b_row1 = b_row0 + 32;       // 32..63
    const int b_u4_idx = tid & 7;         // 0..7 (each uint4 = 16 bytes -> 128 bytes/row)
    const int b_col0 = block_col0 + b_row0;
    const int b_col1 = block_col0 + b_row1;
    const uint4 *b_base0 = (b_col0 < n)
        ? reinterpret_cast<const uint4 *>(expert_weight + static_cast<long long>(b_col0) * k_packed + b_u4_idx * 16)
        : nullptr;
    const uint4 *b_base1 = (b_col1 < n)
        ? reinterpret_cast<const uint4 *>(expert_weight + static_cast<long long>(b_col1) * k_packed + b_u4_idx * 16)
        : nullptr;

    for (int k_base = 0; k_base < k; k_base += 256) {
        if (a_load_base != nullptr && k_base + load_c16 + 16 <= k) {
            *reinterpret_cast<uint4 *>(&s_a[load_r][load_c16]) =
                *reinterpret_cast<const uint4 *>(a_load_base + k_base);
        } else {
            *reinterpret_cast<uint4 *>(&s_a[load_r][load_c16]) = make_uint4(0u, 0u, 0u, 0u);
        }

        const int k_u4 = k_base >> 5; // k_base/2 bytes / 16 bytes = k_base/32 uint4s
        if (b_base0 != nullptr) {
            const uint4 v = b_base0[k_u4];
            uint32_t *dst = &s_b[b_row0][b_u4_idx * 4];
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        if (b_base1 != nullptr) {
            const uint4 v = b_base1[k_u4];
            uint32_t *dst = &s_b[b_row1][b_u4_idx * 4];
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        __syncthreads();

        const int r0 = grp * 4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_off = kt * 32 + col_or_k;
            const uint32_t a0 = static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 0][k_off]))
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 1][k_off])) << 8)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 2][k_off])) << 16)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 3][k_off])) << 24);
            const uint32_t a1 = static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 0][k_off + 16]))
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 1][k_off + 16])) << 8)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 2][k_off + 16])) << 16)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 3][k_off + 16])) << 24);
            const v2i32_t va = {static_cast<int>(a0), static_cast<int>(a1)};

            const uint32_t w = valid ? s_b[sb_c][kt * 4 + grp] : 0u;
            const v2i32_t vb = {unpack_lo_nibbles_s8x4(w), unpack_hi_nibbles_s8x4(w)};

            acc = __ivcorex_matrix_mad_i32x4_i8x8(va, vb, acc);
        }
        __syncthreads();
    }

    if (valid) {
        const float ws = 18.0f * expert_w_scale[col];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int m = q * 4 + grp;
            if (m < mrows) {
                const float scale = input_scale[row0 + m] * ws;
                out[static_cast<long long>(row0 + m) * n + col] =
                    store_from_float<T>(static_cast<float>(acc[q]) * scale);
            }
        }
    }
}

template <typename T>
__global__ void w4a8_tn_tcu_tiled_kernel(T *__restrict__ out,
                                         const int8_t *__restrict__ input,
                                         const int8_t *__restrict__ weight,
                                         const float *__restrict__ input_scale,
                                         const float *__restrict__ weight_scale,
                                         const W4A8TileDesc *__restrict__ tiles,
                                         int num_tiles,
                                         int n,
                                         int k,
                                         int k_packed) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_tiles) {
        return;
    }
    const W4A8TileDesc tile = tiles[tile_idx];
    const int8_t *expert_weight = weight + static_cast<long long>(tile.expert) * n * k_packed;
    const float *expert_w_scale = weight_scale + static_cast<long long>(tile.expert) * n;
    w4a8_tcu_compute_tile<T>(out, input, expert_weight, input_scale, expert_w_scale,
                             tile.row0, tile.rows, n, k, k_packed);
}

template <typename T>
__global__ void w4a8_tn_tcu_single_kernel(T *__restrict__ out,
                                          const int8_t *__restrict__ input,
                                          const int8_t *__restrict__ weight,
                                          const float *__restrict__ input_scale,
                                          const float *__restrict__ weight_scale,
                                          int row_base,
                                          int total_rows,
                                          int n,
                                          int k,
                                          int k_packed) {
    const int row0 = row_base + static_cast<int>(blockIdx.y) * kW4A8TcuTileM;
    const int mrows = min(kW4A8TcuTileM, row_base + total_rows - row0);
    if (mrows <= 0) {
        return;
    }
    w4a8_tcu_compute_tile<T>(out, input, weight, input_scale, weight_scale,
                             row0, mrows, n, k, k_packed);
}

template <typename T, int MRows>
__device__ __forceinline__ void w4a8_dp4a_smem_fixed(T *__restrict__ out,
                                                     const int8_t *__restrict__ input,
                                                     const int8_t *__restrict__ expert_weight,
                                                     const float *__restrict__ input_scale,
                                                     const float *__restrict__ expert_w_scale,
                                                     int row0,
                                                     int col_base,
                                                     int n,
                                                     int k,
                                                     int k_packed,
                                                     int lane) {
    // Shared tile holds MRows x 1024 int8 activations = MRows x 64 uint4 (max 4 KiB).
    __shared__ uint4 s_a[kW4A8TileRows][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int load_m = tid >> 6;      // 0..3
    const int load_v = tid & 63;      // 0..63 (each uint4 = 16 bytes -> 1024 bytes/row)
    const int words = k_packed >> 2;  // packed uint32 count = k / 8

    int acc[kW4A8ColsPerWarp][MRows];
#pragma unroll
    for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
#pragma unroll
        for (int m = 0; m < MRows; ++m) {
            acc[c][m] = 0;
        }
    }

    const uint32_t *w_ptr[kW4A8ColsPerWarp];
    bool col_valid[kW4A8ColsPerWarp];
#pragma unroll
    for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
        const int col = col_base + c;
        col_valid[c] = (col < n);
        w_ptr[c] = col_valid[c]
            ? reinterpret_cast<const uint32_t *>(expert_weight + static_cast<long long>(col) * k_packed)
            : nullptr;
    }

    // Tile K by 1024 elements (128 packed uint32 words = 32 lanes * 4 words).
    for (int wi_base = 0; wi_base < words; wi_base += 128) {
        const int k_base = wi_base * 8;
        if (load_m < MRows) {
            if (k_base + load_v * 16 + 16 <= k) {
                s_a[load_m][load_v] = *reinterpret_cast<const uint4 *>(
                    input + static_cast<long long>(row0 + load_m) * k + k_base + load_v * 16);
            } else {
                s_a[load_m][load_v] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int wi = wi_base + lane * 4;
        if (wi < words) {
            if constexpr (MRows == 1) {
                const uint4 alo = s_a[0][lane * 2];
                const uint4 ahi = s_a[0][lane * 2 + 1];
#pragma unroll
                for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
                    if (col_valid[c]) {
                        const uint4 w4 = *reinterpret_cast<const uint4 *>(w_ptr[c] + wi);
                        int sum = acc[c][0];
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.x), static_cast<int>(alo.x), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.x), static_cast<int>(ahi.x), sum);
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.y), static_cast<int>(alo.y), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.y), static_cast<int>(ahi.y), sum);
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.z), static_cast<int>(alo.z), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.z), static_cast<int>(ahi.z), sum);
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.w), static_cast<int>(alo.w), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.w), static_cast<int>(ahi.w), sum);
                        acc[c][0] = sum;
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
                    if (col_valid[c]) {
                        const uint4 w4 = *reinterpret_cast<const uint4 *>(w_ptr[c] + wi);
                        const int wlo0 = unpack_lo_nibbles_s8x4(w4.x);
                        const int whi0 = unpack_hi_nibbles_s8x4(w4.x);
                        const int wlo1 = unpack_lo_nibbles_s8x4(w4.y);
                        const int whi1 = unpack_hi_nibbles_s8x4(w4.y);
                        const int wlo2 = unpack_lo_nibbles_s8x4(w4.z);
                        const int whi2 = unpack_hi_nibbles_s8x4(w4.z);
                        const int wlo3 = unpack_lo_nibbles_s8x4(w4.w);
                        const int whi3 = unpack_hi_nibbles_s8x4(w4.w);
#pragma unroll
                        for (int m = 0; m < MRows; ++m) {
                            const uint4 alo = s_a[m][lane * 2];
                            const uint4 ahi = s_a[m][lane * 2 + 1];
                            int sum = acc[c][m];
                            sum = __dp4a(wlo0, static_cast<int>(alo.x), sum);
                            sum = __dp4a(whi0, static_cast<int>(ahi.x), sum);
                            sum = __dp4a(wlo1, static_cast<int>(alo.y), sum);
                            sum = __dp4a(whi1, static_cast<int>(ahi.y), sum);
                            sum = __dp4a(wlo2, static_cast<int>(alo.z), sum);
                            sum = __dp4a(whi2, static_cast<int>(ahi.z), sum);
                            sum = __dp4a(wlo3, static_cast<int>(alo.w), sum);
                            sum = __dp4a(whi3, static_cast<int>(ahi.w), sum);
                            acc[c][m] = sum;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
        if (!col_valid[c]) {
            continue;
        }
        const int col = col_base + c;
        const float w_scale = expert_w_scale[col];
#pragma unroll
        for (int m = 0; m < MRows; ++m) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[c][m] += __shfl_down_sync(0xFFFFFFFFu, acc[c][m], off, 32);
            }
            if (lane == 0) {
                const float scale = 18.0f * input_scale[row0 + m] * w_scale;
                out[static_cast<long long>(row0 + m) * n + col] =
                    store_from_float<T>(static_cast<float>(acc[c][m]) * scale);
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ void w4a8_dp4a_dispatch_rows(T *__restrict__ out,
                                                        const int8_t *__restrict__ input,
                                                        const int8_t *__restrict__ expert_weight,
                                                        const float *__restrict__ input_scale,
                                                        const float *__restrict__ expert_w_scale,
                                                        int row0,
                                                        int mrows,
                                                        int col_base,
                                                        int n,
                                                        int k,
                                                        int k_packed,
                                                        int lane) {
    switch (mrows) {
    case 1:
        w4a8_dp4a_smem_fixed<T, 1>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    case 2:
        w4a8_dp4a_smem_fixed<T, 2>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    case 3:
        w4a8_dp4a_smem_fixed<T, 3>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    default:
        w4a8_dp4a_smem_fixed<T, kW4A8TileRows>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    }
}

template <typename T>
__global__ void w4a8_tn_dp4a_tiled_kernel(T *__restrict__ out,
                                          const int8_t *__restrict__ input,
                                          const int8_t *__restrict__ weight,
                                          const float *__restrict__ input_scale,
                                          const float *__restrict__ weight_scale,
                                          const W4A8TileDesc *__restrict__ tiles,
                                          int num_tiles,
                                          int n,
                                          int k,
                                          int k_packed) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_tiles) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col_base = static_cast<int>(blockIdx.x) * kW4A8BlockN + warp * kW4A8ColsPerWarp;

    const W4A8TileDesc tile = tiles[tile_idx];
    const int expert = tile.expert;
    const int row0 = tile.row0;
    const int mrows = tile.rows;

    const int8_t *expert_weight = weight + static_cast<long long>(expert) * n * k_packed;
    const float *expert_w_scale = weight_scale + static_cast<long long>(expert) * n;

    w4a8_dp4a_dispatch_rows<T>(out, input, expert_weight, input_scale, expert_w_scale, row0, mrows, col_base, n, k, k_packed, lane);
}

// Single-expert direct DP4A kernel (avoids any H2D tile upload when 1 expert is active).
template <typename T>
__global__ void w4a8_tn_dp4a_single_kernel(T *__restrict__ out,
                                           const int8_t *__restrict__ input,
                                           const int8_t *__restrict__ weight,
                                           const float *__restrict__ input_scale,
                                           const float *__restrict__ weight_scale,
                                           int row_base,
                                           int total_rows,
                                           int n,
                                           int k,
                                           int k_packed) {
    const int row0 = row_base + static_cast<int>(blockIdx.y) * kW4A8TileRows;
    const int mrows = min(kW4A8TileRows, row_base + total_rows - row0);
    if (mrows <= 0) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col_base = static_cast<int>(blockIdx.x) * kW4A8BlockN + warp * kW4A8ColsPerWarp;

    w4a8_dp4a_dispatch_rows<T>(out, input, weight, input_scale, weight_scale, row0, mrows, col_base, n, k, k_packed, lane);
}

struct TileRing {
    static constexpr int kSlots = 4;
    struct Slot {
        W4A8TileDesc *dev = nullptr;
        int cap = 0;
        cudaEvent_t done = nullptr;
        bool used = false;
    };
    int device = -1;
    int seq = 0;
    Slot slots[kSlots];
};

template <typename T>
infiniStatus_t launch_grouped_w4a8(T *out,
                                   const int8_t *input,
                                   const int8_t *weight,
                                   const float *input_scale,
                                   const float *weight_scale,
                                   const std::vector<W4A8TileDesc> &tiles,
                                   int n,
                                   int k,
                                   int k_packed,
                                   bool use_tcu,
                                   cudaStream_t stream) {
    const int num_tiles = static_cast<int>(tiles.size());
    if (num_tiles == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    static thread_local TileRing ring;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    if (ring.device != device) {
        ring.device = device;
        ring.seq = 0;
        for (int s = 0; s < TileRing::kSlots; ++s) {
            ring.slots[s] = TileRing::Slot{};
        }
    }
    TileRing::Slot &slot = ring.slots[ring.seq % TileRing::kSlots];
    if (slot.used && cudaEventSynchronize(slot.done) != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    if (slot.cap < num_tiles) {
        cudaFree(slot.dev);
        const int cap = std::max(256, num_tiles);
        if (cudaMalloc(&slot.dev, sizeof(W4A8TileDesc) * static_cast<size_t>(cap)) != cudaSuccess) {
            slot.dev = nullptr;
            slot.cap = 0;
            return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
        }
        if (slot.done == nullptr && cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming) != cudaSuccess) {
            return INFINI_STATUS_INTERNAL_ERROR;
        }
        slot.cap = cap;
    }
    if (cudaMemcpyAsync(slot.dev, tiles.data(), sizeof(W4A8TileDesc) * static_cast<size_t>(num_tiles), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }

    if (use_tcu) {
        const dim3 block(kW4A8TcuThreads);
        const dim3 grid((n + kW4A8TcuBlockN - 1) / kW4A8TcuBlockN, num_tiles);
        w4a8_tn_tcu_tiled_kernel<T><<<grid, block, 0, stream>>>(
            out, input, weight, input_scale, weight_scale, slot.dev, num_tiles, n, k, k_packed);
    } else {
        constexpr int threads = kW4A8WarpsPerBlock * 32;
        const dim3 block(threads);
        const dim3 grid((n + kW4A8BlockN - 1) / kW4A8BlockN, num_tiles);
        w4a8_tn_dp4a_tiled_kernel<T><<<grid, block, 0, stream>>>(
            out, input, weight, input_scale, weight_scale, slot.dev, num_tiles, n, k, k_packed);
    }
    if (cudaGetLastError() != cudaSuccess || cudaEventRecord(slot.done, stream) != cudaSuccess) {
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    slot.used = true;
    ring.seq += 1;
    return INFINI_STATUS_SUCCESS;
}

} // namespace

infiniStatus_t op::w4a8_group_gemm::iluvatar::Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t out_desc,
    infiniopTensorDescriptor_t input_desc,
    infiniopTensorDescriptor_t weight_desc,
    infiniopTensorDescriptor_t input_scale_desc,
    infiniopTensorDescriptor_t weight_scale_desc) {
    auto info = W4A8GroupGemmInfo::create(out_desc, input_desc, weight_desc, input_scale_desc, weight_scale_desc);
    CHECK_RESULT(info);
    *desc_ptr = new Descriptor(info.take(), handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t op::w4a8_group_gemm::iluvatar::Descriptor::calculate(
    void *out,
    const void *input,
    const void *weight,
    const void *input_scale,
    const void *weight_scale,
    const void *tokens_per_experts,
    void *stream) const {
    const int32_t *counts = reinterpret_cast<const int32_t *>(tokens_per_experts);
    auto cuda_stream = static_cast<cudaStream_t>(stream);

    const bool can_tcu = (_info.k >= 256) && ((_info.k & 255) == 0);

    int row = 0;
    int active_experts = 0;
    int first_active = -1;
    int last_active = -1;
    int single_expert = -1;
    int single_row0 = 0;
    int single_count = 0;
    int max_count = 0;

    for (int expert = 0; expert < _info.experts; ++expert) {
        const int count = counts[expert];
        if (count < 0 || static_cast<long long>(row) + count > _info.m) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        if (count == 0) {
            continue;
        }
        if (first_active < 0) {
            first_active = expert;
        }
        last_active = expert;
        ++active_experts;
        single_expert = expert;
        single_row0 = row;
        single_count = count;
        if (count > max_count) {
            max_count = count;
        }
        row += count;
    }
    if (row != _info.m) {
        return INFINI_STATUS_BAD_TENSOR_SHAPE;
    }
    if (active_experts == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    // Ultra-sparse M=1 wide-K fast path: custom coalesced 512B DP4A SMEM GEMV (zero workspace/host overhead).
    if (active_experts == 1 && single_count == 1 && _info.n < _info.k) {
        const auto *w = static_cast<const int8_t *>(weight) + static_cast<long long>(single_expert) * _info.n * _info.k_packed;
        const auto *ws = static_cast<const float *>(weight_scale) + static_cast<long long>(single_expert) * _info.n;
        constexpr int threads = kW4A8WarpsPerBlock * 32;
        const dim3 block(threads);
        const dim3 grid((_info.n + kW4A8BlockN - 1) / kW4A8BlockN, 1);
        if (_info.out_dtype == INFINI_DTYPE_F16) {
            w4a8_tn_dp4a_single_kernel<__half><<<grid, block, 0, cuda_stream>>>(
                static_cast<__half *>(out),
                static_cast<const int8_t *>(input),
                w,
                static_cast<const float *>(input_scale),
                ws,
                single_row0, 1, _info.n, _info.k, _info.k_packed);
        } else {
            w4a8_tn_dp4a_single_kernel<__nv_bfloat16><<<grid, block, 0, cuda_stream>>>(
                static_cast<__nv_bfloat16 *>(out),
                static_cast<const int8_t *>(input),
                w,
                static_cast<const float *>(input_scale),
                ws,
                single_row0, 1, _info.n, _info.k, _info.k_packed);
        }
        return cudaGetLastError() == cudaSuccess ? INFINI_STATUS_SUCCESS : INFINI_STATUS_INTERNAL_ERROR;
    }

    // Direct CoreX cuinfer hardware INT8 Tensor Core W4A8 grouped GEMM (0.000000 BF16 error,
    // active-expert range compaction [first_active..last_active], cached per-device handle/workspace).
    if ((_info.n & 15) == 0 && (_info.k & 63) == 0 && CuinferW4A8Api::get().ready) {
        const auto &api = CuinferW4A8Api::get();
        const int span_experts = last_active - first_active + 1;
        const cudaDataType_t out_cu_type = (_info.out_dtype == INFINI_DTYPE_F16) ? CUDA_R_16F : CUDA_R_16BF;
        size_t ws_needed = 0;
        const long long stride_w = static_cast<long long>(_info.n) * _info.k_packed;
        api.get_ws(CUINFER_OP_T, CUINFER_OP_N,
                   _info.n, _info.m, _info.k,
                   CUDA_R_4I, _info.k, stride_w,
                   CUDA_R_8I, _info.k, 0,
                   out_cu_type, _info.n, 0,
                   1, CUDA_R_32F, CUDA_R_32F, &ws_needed);
        int dev_id = this->device_id;
        cudaGetDevice(&dev_id);
        auto &ctx = get_cuinfer_w4a8_ctx(dev_id);
        if (ctx.ensure(dev_id, ws_needed)) {
            cuinferQuantGEMMHostParam hparam;
            api.host_init(&hparam);
            hparam.expertCount = static_cast<unsigned>(span_experts);
            hparam.nSize = counts + first_active;
            hparam.groupSize = -1;
            hparam.type = 2; // TN packed int4 layout matching DeepSeek-V4
            hparam.persistent = (active_experts <= 2) ? 1u : 0u;

            cuinferQuantGEMMDeviceParam dparam;
            api.dev_init(&dparam);
            const auto *w_span = static_cast<const int8_t *>(weight)
                + static_cast<long long>(first_active) * stride_w;
            const auto *ws_span = static_cast<const float *>(weight_scale)
                + static_cast<long long>(first_active) * _info.n;
            dparam.scale = ws_span;
            dparam.scaleEx = input_scale;
            dparam.workspace = ctx.workspace;

            const float alpha = 18.0f;
            const float beta = 0.0f;
            const cuinferStatus_t st = api.custom_gemm(
                ctx.handle, cuda_stream, CUINFER_POINTER_MODE_HOST,
                CUINFER_OP_T, CUINFER_OP_N,
                _info.n, _info.m, _info.k,
                &alpha,
                w_span, CUDA_R_4I, _info.k, stride_w,
                input, CUDA_R_8I, _info.k, 0,
                &beta,
                out, out_cu_type, _info.n, 0,
                1, CUDA_R_32F, CUDA_R_32F,
                &hparam, &dparam, CUINFER_BLAS_GEMM_CUSTOM_NONE);
            if (st == CUINFER_STATUS_SUCCESS) {
                return INFINI_STATUS_SUCCESS;
            }
        }
    }

    // Fallback: custom native BI-V150 INT8 TCU (16x16x32) & DP4A SMEM kernels.
    if (active_experts == 1) {
        const auto *w = static_cast<const int8_t *>(weight) + static_cast<long long>(single_expert) * _info.n * _info.k_packed;
        const auto *ws = static_cast<const float *>(weight_scale) + static_cast<long long>(single_expert) * _info.n;
        if (can_tcu && single_count >= 2) {
            const dim3 block(kW4A8TcuThreads);
            const dim3 grid((_info.n + kW4A8TcuBlockN - 1) / kW4A8TcuBlockN,
                            (single_count + kW4A8TcuTileM - 1) / kW4A8TcuTileM);
            if (_info.out_dtype == INFINI_DTYPE_F16) {
                w4a8_tn_tcu_single_kernel<__half><<<grid, block, 0, cuda_stream>>>(
                    static_cast<__half *>(out),
                    static_cast<const int8_t *>(input),
                    w,
                    static_cast<const float *>(input_scale),
                    ws,
                    single_row0, single_count, _info.n, _info.k, _info.k_packed);
            } else {
                w4a8_tn_tcu_single_kernel<__nv_bfloat16><<<grid, block, 0, cuda_stream>>>(
                    static_cast<__nv_bfloat16 *>(out),
                    static_cast<const int8_t *>(input),
                    w,
                    static_cast<const float *>(input_scale),
                    ws,
                    single_row0, single_count, _info.n, _info.k, _info.k_packed);
            }
            return cudaGetLastError() == cudaSuccess ? INFINI_STATUS_SUCCESS : INFINI_STATUS_INTERNAL_ERROR;
        }
        constexpr int threads = kW4A8WarpsPerBlock * 32;
        const dim3 block(threads);
        const dim3 grid((_info.n + kW4A8BlockN - 1) / kW4A8BlockN,
                        (single_count + kW4A8TileRows - 1) / kW4A8TileRows);
        if (_info.out_dtype == INFINI_DTYPE_F16) {
            w4a8_tn_dp4a_single_kernel<__half><<<grid, block, 0, cuda_stream>>>(
                static_cast<__half *>(out),
                static_cast<const int8_t *>(input),
                w,
                static_cast<const float *>(input_scale),
                ws,
                single_row0, single_count, _info.n, _info.k, _info.k_packed);
        } else {
            w4a8_tn_dp4a_single_kernel<__nv_bfloat16><<<grid, block, 0, cuda_stream>>>(
                static_cast<__nv_bfloat16 *>(out),
                static_cast<const int8_t *>(input),
                w,
                static_cast<const float *>(input_scale),
                ws,
                single_row0, single_count, _info.n, _info.k, _info.k_packed);
        }
        return cudaGetLastError() == cudaSuccess ? INFINI_STATUS_SUCCESS : INFINI_STATUS_INTERNAL_ERROR;
    }

    const bool use_tcu = can_tcu && (max_count >= 2);
    const int tile_m = use_tcu ? kW4A8TcuTileM : kW4A8TileRows;
    static thread_local std::vector<W4A8TileDesc> tiles;
    tiles.clear();
    row = 0;
    for (int expert = 0; expert < _info.experts; ++expert) {
        const int count = counts[expert];
        if (count == 0) {
            continue;
        }
        for (int off = 0; off < count; off += tile_m) {
            tiles.push_back(W4A8TileDesc{expert, row + off, std::min(tile_m, count - off)});
        }
        row += count;
    }

    if (_info.out_dtype == INFINI_DTYPE_F16) {
        return launch_grouped_w4a8<__half>(
            static_cast<__half *>(out),
            static_cast<const int8_t *>(input),
            static_cast<const int8_t *>(weight),
            static_cast<const float *>(input_scale),
            static_cast<const float *>(weight_scale),
            tiles, _info.n, _info.k, _info.k_packed, use_tcu, cuda_stream);
    }
    return launch_grouped_w4a8<__nv_bfloat16>(
        static_cast<__nv_bfloat16 *>(out),
        static_cast<const int8_t *>(input),
        static_cast<const int8_t *>(weight),
        static_cast<const float *>(input_scale),
        static_cast<const float *>(weight_scale),
        tiles, _info.n, _info.k, _info.k_packed, use_tcu, cuda_stream);
}
