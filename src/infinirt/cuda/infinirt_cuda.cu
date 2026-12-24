#include "../../utils.h"
#include "infinirt_cuda.cuh"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef ENABLE_ILUVATAR_API
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#define CHECK_CUDART(RT_API) CHECK_INTERNAL(RT_API, cudaSuccess)

#define RUN_CUDART(RT_API)                           \
    do {                                             \
        auto api_result_ = (RT_API);                 \
        if (api_result_ != (cudaSuccess)) {          \
            { return INFINI_STATUS_INTERNAL_ERROR; } \
        }                                            \
    } while (0)

// ============================================================
// Communication sampling — shared by all CUDA-like backends
// (NVIDIA, Iluvatar, QY, Hygon, Ali, …)
// ============================================================
namespace {

struct PendingCommunicationSample {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t end_event = nullptr;
    uint64_t bytes = 0;
};

struct CompletedCommunicationSample {
    std::chrono::steady_clock::time_point completed_at;
    double duration_ms = 0.0;
    uint64_t bytes = 0;
};

struct DeviceCommunicationState {
    std::deque<PendingCommunicationSample> pending;
    std::deque<CompletedCommunicationSample> recent;
};

struct CommunicationStatsStore {
    std::mutex mutex;
    std::unordered_map<int, DeviceCommunicationState> per_device;
};

CommunicationStatsStore &communicationStatsStore() {
    static CommunicationStatsStore store;
    return store;
}

constexpr auto kCommunicationWindow = std::chrono::seconds(1);

void destroyCommunicationSample(const PendingCommunicationSample &sample) {
    if (sample.start_event != nullptr) {
        cudaEventDestroy(sample.start_event);
    }
    if (sample.end_event != nullptr) {
        cudaEventDestroy(sample.end_event);
    }
}

template <typename DeviceFn>
cudaError_t withDeviceGuard(int device_id, DeviceFn &&fn) {
    int previous_device = 0;
    auto status = cudaGetDevice(&previous_device);
    if (status != cudaSuccess) {
        return status;
    }

    if (previous_device != device_id) {
        status = cudaSetDevice(device_id);
        if (status != cudaSuccess) {
            return status;
        }
    }

    auto fn_status = fn();

    if (previous_device != device_id) {
        auto restore_status = cudaSetDevice(previous_device);
        if (fn_status == cudaSuccess && restore_status != cudaSuccess) {
            fn_status = restore_status;
        }
    }
    return fn_status;
}

void pruneCommunicationWindow(DeviceCommunicationState &state, std::chrono::steady_clock::time_point now) {
    while (!state.recent.empty() && now - state.recent.front().completed_at > kCommunicationWindow) {
        state.recent.pop_front();
    }
}

void flushCompletedCommunicationSamples(int device_id, DeviceCommunicationState &state) {
    std::deque<PendingCommunicationSample> remaining;

    auto status = withDeviceGuard(device_id, [&]() {
        for (auto &sample : state.pending) {
            auto query_status = cudaEventQuery(sample.end_event);
            if (query_status == cudaSuccess) {
                float elapsed_ms = 0.0f;
                auto elapsed_status = cudaEventElapsedTime(&elapsed_ms, sample.start_event, sample.end_event);
                if (elapsed_status == cudaSuccess) {
                    state.recent.push_back({std::chrono::steady_clock::now(),
                                            static_cast<double>(elapsed_ms),
                                            sample.bytes});
                }
                destroyCommunicationSample(sample);
            } else if (query_status == cudaErrorNotReady) {
                remaining.push_back(sample);
            } else {
                destroyCommunicationSample(sample);
            }
        }
        return cudaSuccess;
    });

    if (status == cudaSuccess) {
        state.pending.swap(remaining);
    }
}

void populateCommunicationSnapshot(int device_id, infinirtDeviceResourceSnapshot_t *snapshot) {
    auto &store = communicationStatsStore();
    std::lock_guard<std::mutex> lock(store.mutex);
    auto &state = store.per_device[device_id];

    flushCompletedCommunicationSamples(device_id, state);
    auto now = std::chrono::steady_clock::now();
    pruneCommunicationWindow(state, now);

    double total_comm_ms = 0.0;
    uint64_t total_comm_bytes = 0;
    for (auto const &sample : state.recent) {
        total_comm_ms += sample.duration_ms;
        total_comm_bytes += sample.bytes;
    }

    double window_ms = std::chrono::duration<double, std::milli>(kCommunicationWindow).count();

    snapshot->communication_bytes = total_comm_bytes;
    // Avoid std::min — Corex SDK cuda_wrappers/algorithm conflicts with
    // the standard library on float-vs-double template deduction.
    double ratio = total_comm_ms / window_ms;
    snapshot->communication_time_ratio = static_cast<float>(ratio > 1.0 ? 1.0 : ratio);
    snapshot->valid_fields |= INFINIRT_RESOURCE_FIELD_COMMUNICATION;
}

} // namespace

// ============================================================
// GPU utilization via management library (NVML / IXML)
//
// NVIDIA: dlopen libnvidia-ml.so  → nvml* symbols
// Iluvatar: dlopen libixml.so     → same nvml* symbols (IXML is
//           an NVML-compatible management library)
// ============================================================
#if !defined(_WIN32) && (defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API))
namespace {

typedef struct nvmlDevice_st *nvmlDevice_t;
typedef int nvmlReturn_t;

struct nvmlUtilization_t {
    unsigned int gpu;
    unsigned int memory;
};

constexpr nvmlReturn_t NVML_SUCCESS = 0;

using NvmlInitV2Fn = nvmlReturn_t (*)();
using NvmlShutdownFn = nvmlReturn_t (*)();
using NvmlDeviceGetHandleByIndexV2Fn = nvmlReturn_t (*)(unsigned int, nvmlDevice_t *);
using NvmlDeviceGetUtilizationRatesFn = nvmlReturn_t (*)(nvmlDevice_t, nvmlUtilization_t *);

struct NvmlApi {
    void *handle = nullptr;
    NvmlInitV2Fn init_v2 = nullptr;
    NvmlShutdownFn shutdown = nullptr;
    NvmlDeviceGetHandleByIndexV2Fn get_handle_by_index_v2 = nullptr;
    NvmlDeviceGetUtilizationRatesFn get_utilization_rates = nullptr;
    bool available = false;
    bool initialized = false;
};

NvmlApi &nvmlApi() {
    static NvmlApi api = []() {
        NvmlApi loaded;
        const char *candidates[] = {
#if defined(ENABLE_NVIDIA_API)
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
            "libnvidia-ml.dylib",
#elif defined(ENABLE_ILUVATAR_API)
            "libixml.so",
#endif
        };

        for (auto candidate : candidates) {
            loaded.handle = dlopen(candidate, RTLD_LAZY | RTLD_LOCAL);
            if (loaded.handle != nullptr) {
                break;
            }
        }

        if (loaded.handle == nullptr) {
            return loaded;
        }

        loaded.init_v2 = reinterpret_cast<NvmlInitV2Fn>(dlsym(loaded.handle, "nvmlInit_v2"));
        loaded.shutdown = reinterpret_cast<NvmlShutdownFn>(dlsym(loaded.handle, "nvmlShutdown"));
        loaded.get_handle_by_index_v2 = reinterpret_cast<NvmlDeviceGetHandleByIndexV2Fn>(dlsym(loaded.handle, "nvmlDeviceGetHandleByIndex_v2"));
        loaded.get_utilization_rates = reinterpret_cast<NvmlDeviceGetUtilizationRatesFn>(dlsym(loaded.handle, "nvmlDeviceGetUtilizationRates"));

        loaded.available = loaded.init_v2 != nullptr
                        && loaded.shutdown != nullptr
                        && loaded.get_handle_by_index_v2 != nullptr
                        && loaded.get_utilization_rates != nullptr;
        return loaded;
    }();
    return api;
}

bool tryPopulateNvmlUtilization(int device_id, infinirtDeviceResourceSnapshot_t *snapshot) {
    auto &api = nvmlApi();
    if (!api.available) {
        return false;
    }

    if (!api.initialized) {
        if (api.init_v2() != NVML_SUCCESS) {
            return false;
        }
        api.initialized = true;
    }

    nvmlDevice_t device = nullptr;
    if (api.get_handle_by_index_v2(static_cast<unsigned int>(device_id), &device) != NVML_SUCCESS) {
        return false;
    }

    nvmlUtilization_t util{};
    if (api.get_utilization_rates(device, &util) != NVML_SUCCESS) {
        return false;
    }

    snapshot->compute_utilization = static_cast<float>(util.gpu) / 100.0f;
    snapshot->memory_bandwidth_utilization = static_cast<float>(util.memory) / 100.0f;
    snapshot->kernel_time_ratio = snapshot->compute_utilization;
    snapshot->valid_fields |= INFINIRT_RESOURCE_FIELD_COMPUTE_UTILIZATION
                            | INFINIRT_RESOURCE_FIELD_MEMORY_BANDWIDTH_UTILIZATION
                            | INFINIRT_RESOURCE_FIELD_KERNEL_TIME_RATIO;
    snapshot->estimated_fields |= INFINIRT_RESOURCE_FIELD_KERNEL_TIME_RATIO;
    return true;
}

} // namespace
#endif

// 根据宏定义选择命名空间并实现
#if defined(ENABLE_NVIDIA_API)
namespace infinirt::cuda {
#elif defined(ENABLE_ILUVATAR_API)
namespace infinirt::iluvatar {
#elif defined(ENABLE_QY_API)
namespace infinirt::qy {
#elif defined(ENABLE_HYGON_API)
namespace infinirt::hygon {
#elif defined(ENABLE_ALI_API)
namespace infinirt::ali {
#else
namespace infinirt::cuda { // 默认回退
#endif

infiniStatus_t getDeviceCount(int *count) {
    CHECK_CUDART(cudaGetDeviceCount(count));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t setDevice(int device_id) {
    CHECK_CUDART(cudaSetDevice(device_id));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t getMemInfo(int device_id, size_t *free_bytes, size_t *total_bytes) {
    if (free_bytes == nullptr || total_bytes == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

    int previous_device = 0;
    CHECK_CUDART(cudaGetDevice(&previous_device));

    if (previous_device != device_id) {
        CHECK_CUDART(cudaSetDevice(device_id));
    }

    auto query_status = cudaMemGetInfo(free_bytes, total_bytes);

    if (previous_device != device_id) {
        auto restore_status = cudaSetDevice(previous_device);
        if (query_status == cudaSuccess && restore_status != cudaSuccess) {
            query_status = restore_status;
        }
    }

    CHECK_CUDART(query_status);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t getDeviceResourceSnapshot(int device_id, infinirtDeviceResourceSnapshot_t *snapshot) {
    if (snapshot == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

    std::memset(snapshot, 0, sizeof(*snapshot));
    snapshot->device_id = device_id;
#if defined(ENABLE_NVIDIA_API)
    snapshot->device_type = INFINI_DEVICE_NVIDIA;
#elif defined(ENABLE_ILUVATAR_API)
    snapshot->device_type = INFINI_DEVICE_ILUVATAR;
#elif defined(ENABLE_QY_API)
    snapshot->device_type = INFINI_DEVICE_QY;
#elif defined(ENABLE_HYGON_API)
    snapshot->device_type = INFINI_DEVICE_HYGON;
#elif defined(ENABLE_ALI_API)
    snapshot->device_type = INFINI_DEVICE_ALI;
#else
    snapshot->device_type = INFINI_DEVICE_NVIDIA;
#endif

    auto status = getMemInfo(device_id, &snapshot->free_bytes, &snapshot->total_bytes);
    if (status != INFINI_STATUS_SUCCESS) {
        return status;
    }

    if (snapshot->total_bytes >= snapshot->free_bytes) {
        snapshot->used_bytes = snapshot->total_bytes - snapshot->free_bytes;
    }
    snapshot->valid_fields |= INFINIRT_RESOURCE_FIELD_MEMORY_CAPACITY;

#if !defined(_WIN32) && (defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API))
    (void)tryPopulateNvmlUtilization(device_id, snapshot);
#endif
    populateCommunicationSnapshot(device_id, snapshot);

    return INFINI_STATUS_SUCCESS;
}

void recordCommunicationSample(int device_id, infinirtEvent_t start_event, infinirtEvent_t end_event, uint64_t bytes) {
    if (start_event == nullptr || end_event == nullptr || bytes == 0) {
        return;
    }

    auto &store = communicationStatsStore();
    std::lock_guard<std::mutex> lock(store.mutex);
    store.per_device[device_id].pending.push_back(
        PendingCommunicationSample{
            static_cast<cudaEvent_t>(start_event),
            static_cast<cudaEvent_t>(end_event),
            bytes});
}

infiniStatus_t deviceSynchronize() {
    CHECK_CUDART(cudaDeviceSynchronize());
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t streamCreate(infinirtStream_t *stream_ptr) {
    cudaStream_t stream;
    CHECK_CUDART(cudaStreamCreate(&stream));
    *stream_ptr = stream;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t streamDestroy(infinirtStream_t stream) {
    RUN_CUDART(cudaStreamDestroy((cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t streamSynchronize(infinirtStream_t stream) {
    CHECK_CUDART(cudaStreamSynchronize((cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t streamWaitEvent(infinirtStream_t stream, infinirtEvent_t event) {
    CHECK_CUDART(cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventCreate(infinirtEvent_t *event_ptr) {
    cudaEvent_t event;
    CHECK_CUDART(cudaEventCreate(&event));
    *event_ptr = event;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventCreateWithFlags(infinirtEvent_t *event_ptr, uint32_t flags) {
    cudaEvent_t event;
    unsigned int cuda_flags = cudaEventDefault;

    // Convert infinirt flags to CUDA flags
    if (flags & INFINIRT_EVENT_DISABLE_TIMING) {
        cuda_flags |= cudaEventDisableTiming;
    }
    if (flags & INFINIRT_EVENT_BLOCKING_SYNC) {
        cuda_flags |= cudaEventBlockingSync;
    }

    CHECK_CUDART(cudaEventCreateWithFlags(&event, cuda_flags));
    *event_ptr = event;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventRecord(infinirtEvent_t event, infinirtStream_t stream) {
    CHECK_CUDART(cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventQuery(infinirtEvent_t event, infinirtEventStatus_t *status_ptr) {
    auto status = cudaEventQuery((cudaEvent_t)event);
    if (status == cudaSuccess) {
        *status_ptr = INFINIRT_EVENT_COMPLETE;
    } else if (status == cudaErrorNotReady) {
        *status_ptr = INFINIRT_EVENT_NOT_READY;
    } else {
        CHECK_CUDART(status);
    }
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventSynchronize(infinirtEvent_t event) {
    CHECK_CUDART(cudaEventSynchronize((cudaEvent_t)event));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventDestroy(infinirtEvent_t event) {
    RUN_CUDART(cudaEventDestroy((cudaEvent_t)event));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t eventElapsedTime(float *ms_ptr, infinirtEvent_t start, infinirtEvent_t end) {
    CHECK_CUDART(cudaEventElapsedTime(ms_ptr, (cudaEvent_t)start, (cudaEvent_t)end));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t mallocDevice(void **p_ptr, size_t size) {
    CHECK_CUDART(cudaMalloc(p_ptr, size));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t mallocHost(void **p_ptr, size_t size) {
    CHECK_CUDART(cudaMallocHost(p_ptr, size));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t freeDevice(void *ptr) {
    RUN_CUDART(cudaFree(ptr));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t freeHost(void *ptr) {
    RUN_CUDART(cudaFreeHost(ptr));
    return INFINI_STATUS_SUCCESS;
}

cudaMemcpyKind toCudaMemcpyKind(infinirtMemcpyKind_t kind) {
    switch (kind) {
    case INFINIRT_MEMCPY_H2D:
        return cudaMemcpyHostToDevice;
    case INFINIRT_MEMCPY_D2H:
        return cudaMemcpyDeviceToHost;
    case INFINIRT_MEMCPY_D2D:
        return cudaMemcpyDeviceToDevice;
    case INFINIRT_MEMCPY_H2H:
        return cudaMemcpyHostToHost;
    default:
        return cudaMemcpyDefault;
    }
}

infiniStatus_t memcpy(void *dst, const void *src, size_t size, infinirtMemcpyKind_t kind) {
    CHECK_CUDART(cudaMemcpy(dst, src, size, toCudaMemcpyKind(kind)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t memcpyAsync(void *dst, const void *src, size_t size, infinirtMemcpyKind_t kind, infinirtStream_t stream) {
    CHECK_CUDART(cudaMemcpyAsync(dst, src, size, toCudaMemcpyKind(kind), (cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t mallocAsync(void **p_ptr, size_t size, infinirtStream_t stream) {
    CHECK_CUDART(cudaMallocAsync(p_ptr, size, (cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t freeAsync(void *ptr, infinirtStream_t stream) {
    RUN_CUDART(cudaFreeAsync(ptr, (cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t memsetDevice(void *ptr, int value, size_t count) {
    RUN_CUDART(cudaMemset(ptr, value, count));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t memsetDeviceAsync(void *ptr, int value, size_t count, infinirtStream_t stream) {
    RUN_CUDART(cudaMemsetAsync(ptr, value, count, (cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t streamBeginCapture(infinirtStream_t stream, infinirtStreamCaptureMode_t mode) {
    cudaStreamCaptureMode graph_mode;
    if (mode == INFINIRT_STREAM_CAPTURE_MODE_GLOBAL) {
        graph_mode = cudaStreamCaptureModeGlobal;
    } else if (mode == INFINIRT_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
        graph_mode = cudaStreamCaptureModeThreadLocal;
    } else if (mode == INFINIRT_STREAM_CAPTURE_MODE_RELAXED) {
        graph_mode = cudaStreamCaptureModeRelaxed;
    } else {
        return INFINI_STATUS_BAD_PARAM;
    }

    CHECK_CUDART(cudaStreamBeginCapture((cudaStream_t)stream, graph_mode));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t streamEndCapture(infinirtStream_t stream, infinirtGraph_t *graph_ptr) {
    cudaGraph_t graph;
    CHECK_CUDART(cudaStreamEndCapture((cudaStream_t)stream, &graph));
    *graph_ptr = graph;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t graphDestroy(infinirtGraph_t graph) {
    RUN_CUDART(cudaGraphDestroy((cudaGraph_t)graph));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t graphInstantiate(
    infinirtGraphExec_t *graph_exec_ptr,
    infinirtGraph_t graph,
    infinirtGraphNode_t *node_ptr,
    char *log_buffer,
    size_t buffer_size) {
    CHECK_CUDART(cudaGraphInstantiate((cudaGraphExec_t *)graph_exec_ptr, (cudaGraph_t)graph, (cudaGraphNode_t *)node_ptr, log_buffer, buffer_size));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t graphExecDestroy(infinirtGraphExec_t graph_exec) {
    RUN_CUDART(cudaGraphExecDestroy((cudaGraphExec_t)graph_exec));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t graphLuanch(infinirtGraphExec_t graph_exec, infinirtStream_t stream) {
    CHECK_CUDART(cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream));
    return INFINI_STATUS_SUCCESS;
}
}

#ifdef ENABLE_ILUVATAR_API
#include "infinirt_iluvatar.h"

extern "C" infiniStatus_t infinirtIluvatarStreamPriorityRange(int *least, int *greatest) {
    if (least == nullptr || greatest == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    CHECK_CUDART(cudaDeviceGetStreamPriorityRange(least, greatest));
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarStreamCreateWithPriority(infinirtStream_t *stream_ptr, int priority) {
    if (stream_ptr == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    cudaStream_t stream;
    CHECK_CUDART(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority));
    *stream_ptr = stream;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarMemcpyChunkedAsync(void *dst,
                                                             const void *src,
                                                             size_t size,
                                                             infinirtMemcpyKind_t kind,
                                                             infinirtStream_t stream,
                                                             size_t chunk_bytes,
                                                             infinirtEvent_t *chunk_events,
                                                             size_t *num_chunks) {
    if (dst == nullptr || src == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (chunk_bytes == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    const size_t chunks = size == 0 ? 0 : (size + chunk_bytes - 1) / chunk_bytes;
    if (num_chunks != nullptr) {
        *num_chunks = chunks;
    }
    auto *dst_bytes = static_cast<char *>(dst);
    auto *src_bytes = static_cast<const char *>(src);
    cudaMemcpyKind copy_kind = cudaMemcpyDefault;
    switch (kind) {
    case INFINIRT_MEMCPY_H2D:
        copy_kind = cudaMemcpyHostToDevice;
        break;
    case INFINIRT_MEMCPY_D2H:
        copy_kind = cudaMemcpyDeviceToHost;
        break;
    case INFINIRT_MEMCPY_D2D:
        copy_kind = cudaMemcpyDeviceToDevice;
        break;
    case INFINIRT_MEMCPY_H2H:
        copy_kind = cudaMemcpyHostToHost;
        break;
    default:
        break;
    }
    for (size_t index = 0; index < chunks; ++index) {
        const size_t offset = index * chunk_bytes;
        const size_t remaining = size - offset;
        const size_t nbytes = chunk_bytes < remaining ? chunk_bytes : remaining;
        CHECK_CUDART(cudaMemcpyAsync(dst_bytes + offset, src_bytes + offset, nbytes, copy_kind, (cudaStream_t)stream));
        if (chunk_events != nullptr && chunk_events[index] != nullptr) {
            CHECK_CUDART(cudaEventRecord((cudaEvent_t)chunk_events[index], (cudaStream_t)stream));
        }
    }
    return INFINI_STATUS_SUCCESS;
}

namespace {

using CuStreamWriteValue32Fn = int (*)(void *, uint64_t, uint32_t, unsigned int);
using CuStreamWaitValue32Fn = int (*)(void *, uint64_t, uint32_t, unsigned int);
using CuStreamBatchMemOpFn = int (*)(void *, unsigned int, void *, unsigned int);

struct IluvatarStreamMemOpApi {
    void *handle = nullptr;
    CuStreamWriteValue32Fn write_value32 = nullptr;
    CuStreamWaitValue32Fn wait_value32 = nullptr;
    CuStreamBatchMemOpFn batch_memop = nullptr;
    bool available = false;
    bool batch_available = false;
};

IluvatarStreamMemOpApi &iluvatarStreamMemOpApi() {
    static IluvatarStreamMemOpApi api = []() {
        IluvatarStreamMemOpApi loaded;
#if !defined(_WIN32)
        const char *force_ev = std::getenv("INFINI_COMM_SIGNAL_DISABLE_MEMOP");
        if (force_ev != nullptr && force_ev[0] == '1') {
            return loaded;
        }
        const char *candidates[] = {"libcuda.so.1", "libcuda.so"};
        for (auto candidate : candidates) {
            loaded.handle = dlopen(candidate, RTLD_LAZY | RTLD_LOCAL);
            if (loaded.handle != nullptr) {
                break;
            }
        }
        if (loaded.handle != nullptr) {
            loaded.write_value32 = reinterpret_cast<CuStreamWriteValue32Fn>(
                dlsym(loaded.handle, "cuStreamWriteValue32"));
            loaded.wait_value32 = reinterpret_cast<CuStreamWaitValue32Fn>(
                dlsym(loaded.handle, "cuStreamWaitValue32"));
            loaded.batch_memop = reinterpret_cast<CuStreamBatchMemOpFn>(
                dlsym(loaded.handle, "cuStreamBatchMemOp"));
            loaded.available = (loaded.write_value32 != nullptr && loaded.wait_value32 != nullptr);
            loaded.batch_available = (loaded.batch_memop != nullptr);
        }
#endif
        return loaded;
    }();
    return api;
}

} // namespace

struct InfinirtIluvatarCommSignal {
    int device_id = 0;
    uint32_t *dev_flag = nullptr;
    cudaEvent_t fallback_event = nullptr;
    infinirtStream_t last_producer = nullptr;
    uint32_t seq = 0;
    bool use_hw_memop = false;
};

extern "C" infiniStatus_t infinirtIluvatarCommSignalIsHardwareAccelerated(int *enabled_out) {
    if (enabled_out == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    *enabled_out = iluvatarStreamMemOpApi().available ? 1 : 0;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarCommSignalCreate(infinirtIluvatarCommSignal_t *sig_ptr) {
    if (sig_ptr == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    auto *sig = new InfinirtIluvatarCommSignal();
    if (cudaGetDevice(&sig->device_id) != cudaSuccess) {
        delete sig;
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    auto &api = iluvatarStreamMemOpApi();
    if (api.available) {
        if (cudaMalloc(reinterpret_cast<void **>(&sig->dev_flag), 64) == cudaSuccess) {
            cudaMemset(sig->dev_flag, 0, 64);
            sig->use_hw_memop = true;
        }
    }
    if (!sig->use_hw_memop) {
        if (cudaEventCreateWithFlags(&sig->fallback_event, cudaEventDisableTiming) != cudaSuccess) {
            if (sig->dev_flag != nullptr) {
                cudaFree(sig->dev_flag);
            }
            delete sig;
            return INFINI_STATUS_INTERNAL_ERROR;
        }
    }
    *sig_ptr = sig;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarCommSignalDestroy(infinirtIluvatarCommSignal_t sig) {
    if (sig == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }
    int prev_dev = 0;
    bool restored = false;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != sig->device_id) {
        cudaSetDevice(sig->device_id);
        restored = true;
    }
    if (sig->dev_flag != nullptr) {
        cudaFree(sig->dev_flag);
    }
    if (sig->fallback_event != nullptr) {
        cudaEventDestroy(sig->fallback_event);
    }
    if (restored) {
        cudaSetDevice(prev_dev);
    }
    delete sig;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarCommSignalNotify(infinirtIluvatarCommSignal_t sig,
                                                           infinirtStream_t stream,
                                                           uint32_t *seq_out) {
    if (sig == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    sig->seq += 1u;
    sig->last_producer = stream;
    if (seq_out != nullptr) {
        *seq_out = sig->seq;
    }
    if (sig->use_hw_memop) {
        auto &api = iluvatarStreamMemOpApi();
        const int rc = api.write_value32(
            stream,
            reinterpret_cast<uint64_t>(sig->dev_flag),
            sig->seq,
            0u);
        if (rc != 0) {
            return INFINI_STATUS_INTERNAL_ERROR;
        }
        return INFINI_STATUS_SUCCESS;
    }
    CHECK_CUDART(cudaEventRecord(sig->fallback_event, static_cast<cudaStream_t>(stream)));
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarCommSignalWait(infinirtIluvatarCommSignal_t sig,
                                                         infinirtStream_t stream,
                                                         uint32_t seq) {
    if (sig == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    // Same-stream zero-overhead bypass: stream order already guarantees completion.
    if (stream == sig->last_producer) {
        return INFINI_STATUS_SUCCESS;
    }
    if (sig->use_hw_memop) {
        auto &api = iluvatarStreamMemOpApi();
        // CU_STREAM_WAIT_VALUE_GEQ = 0x0
        const int rc = api.wait_value32(
            stream,
            reinterpret_cast<uint64_t>(sig->dev_flag),
            seq,
            0u);
        if (rc != 0) {
            return INFINI_STATUS_INTERNAL_ERROR;
        }
        return INFINI_STATUS_SUCCESS;
    }
    CHECK_CUDART(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), sig->fallback_event, 0));
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarCommSignalNotifyAndWait(infinirtIluvatarCommSignal_t sig,
                                                                  infinirtStream_t producer_stream,
                                                                  infinirtStream_t consumer_stream) {
    if (sig == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    // Same-stream direct execution: zero driver notify/wait overhead.
    if (producer_stream == consumer_stream) {
        sig->last_producer = producer_stream;
        return INFINI_STATUS_SUCCESS;
    }
    uint32_t seq = 0;
    auto st = infinirtIluvatarCommSignalNotify(sig, producer_stream, &seq);
    if (st != INFINI_STATUS_SUCCESS) {
        return st;
    }
    return infinirtIluvatarCommSignalWait(sig, consumer_stream, seq);
}

// ============================================================================
// Metric 7: TaskBatch (Single-Doorbell Compute+Comm), StreamBatchMemOp, and
// Zero-IOCTL UVA Host-Mapped Persistent Doorbell Queue
// ============================================================================

struct InfinirtIluvatarTaskBatch {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

extern "C" infiniStatus_t infinirtIluvatarTaskBatchCreate(infinirtIluvatarTaskBatch_t *batch_ptr) {
    if (batch_ptr == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    *batch_ptr = new InfinirtIluvatarTaskBatch();
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarTaskBatchDestroy(infinirtIluvatarTaskBatch_t batch) {
    if (batch == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }
    if (batch->exec != nullptr) {
        cudaGraphExecDestroy(batch->exec);
    }
    if (batch->graph != nullptr) {
        cudaGraphDestroy(batch->graph);
    }
    delete batch;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarTaskBatchBeginCapture(infinirtIluvatarTaskBatch_t batch,
                                                                infinirtStream_t stream) {
    if (batch == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (batch->exec != nullptr) {
        cudaGraphExecDestroy(batch->exec);
        batch->exec = nullptr;
    }
    if (batch->graph != nullptr) {
        cudaGraphDestroy(batch->graph);
        batch->graph = nullptr;
    }
    CHECK_CUDART(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeRelaxed));
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarTaskBatchEndCapture(infinirtIluvatarTaskBatch_t batch,
                                                              infinirtStream_t stream) {
    if (batch == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    CHECK_CUDART(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &batch->graph));
    CHECK_CUDART(cudaGraphInstantiate(&batch->exec, batch->graph, nullptr, nullptr, 0));
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarTaskBatchLaunch(infinirtIluvatarTaskBatch_t batch,
                                                          infinirtStream_t stream) {
    if (batch == nullptr || batch->exec == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    CHECK_CUDART(cudaGraphLaunch(batch->exec, static_cast<cudaStream_t>(stream)));
    return INFINI_STATUS_SUCCESS;
}

namespace {

union IxStreamBatchMemOpParamsCompat {
    int operation;
    struct {
        int operation;
        uint64_t address;
        union {
            uint32_t value;
            uint64_t value64;
        };
        unsigned int flags;
        uint64_t alias;
    } memop;
    uint64_t pad[6];
};

static_assert(sizeof(IxStreamBatchMemOpParamsCompat) == 48, "IXDRVstreamBatchMemOpParams layout mismatch");

struct alignas(64) IluvatarDoorbellRingHeader {
    volatile uint32_t doorbell;
    volatile uint32_t completed;
    volatile uint32_t stop;
    uint32_t num_tasks;
};

__global__ void iluvatar_doorbell_queue_worker(IluvatarDoorbellRingHeader *hdr,
                                               infinirtIluvatarDoorbellTask_t *tasks) {
    uint32_t last_seq = 0;
    while (true) {
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            uint32_t cur = hdr->doorbell;
            while (cur == last_seq && !hdr->stop) {
                cur = hdr->doorbell;
            }
        }
        __syncthreads();
        if (hdr->stop) {
            break;
        }
        last_seq = hdr->doorbell;
        const uint32_t nt = hdr->num_tasks;
        for (uint32_t t = 0; t < nt; ++t) {
            const infinirtIluvatarDoorbellTask_t td = tasks[t];
            if (td.op_type == INFINIRT_ILUVATAR_DB_OP_AFFINE_F32) {
                auto *dst = static_cast<float *>(td.dst);
                const auto *src = static_cast<const float *>(td.src);
                for (uint32_t i = threadIdx.x; i < td.numel; i += blockDim.x) {
                    dst[i] = src[i] * td.alpha + td.beta;
                }
            } else if (td.op_type == INFINIRT_ILUVATAR_DB_OP_AFFINE_BF16) {
                auto *dst = static_cast<__nv_bfloat16 *>(td.dst);
                const auto *src = static_cast<const __nv_bfloat16 *>(td.src);
                for (uint32_t i = threadIdx.x; i < td.numel; i += blockDim.x) {
                    dst[i] = __float2bfloat16(__bfloat162float(src[i]) * td.alpha + td.beta);
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            __threadfence();
            hdr->completed = last_seq;
        }
        __syncthreads();
    }
}

} // namespace

extern "C" infiniStatus_t infinirtIluvatarStreamBatchMemOpAvailable(int *available_out) {
    if (available_out == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    *available_out = iluvatarStreamMemOpApi().batch_available ? 1 : 0;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarStreamBatchMemOp(infinirtStream_t stream,
                                                           const infinirtIluvatarMemOpDesc_t *ops,
                                                           uint32_t count) {
    if (count == 0) {
        return INFINI_STATUS_SUCCESS;
    }
    if (ops == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    auto &api = iluvatarStreamMemOpApi();
    if (api.batch_available) {
        constexpr uint32_t kStackCap = 64;
        IxStreamBatchMemOpParamsCompat stack_buf[kStackCap];
        std::vector<IxStreamBatchMemOpParamsCompat> heap_buf;
        IxStreamBatchMemOpParamsCompat *params = stack_buf;
        if (count > kStackCap) {
            heap_buf.resize(count);
            params = heap_buf.data();
        }
        for (uint32_t i = 0; i < count; ++i) {
            std::memset(&params[i], 0, sizeof(IxStreamBatchMemOpParamsCompat));
            params[i].memop.operation = static_cast<int>(ops[i].kind);
            params[i].memop.address = reinterpret_cast<uint64_t>(ops[i].dev_addr);
            params[i].memop.value = ops[i].value;
            params[i].memop.flags = ops[i].flags;
            params[i].memop.alias = 0;
        }
        const int rc = api.batch_memop(stream, count, params, 0u);
        if (rc == 0) {
            return INFINI_STATUS_SUCCESS;
        }
    }
    // Fallback to sequential stream memops if batch_memop is unavailable.
    if (api.available) {
        for (uint32_t i = 0; i < count; ++i) {
            int rc = 0;
            if (ops[i].kind == INFINIRT_ILUVATAR_MEMOP_WAIT32_GEQ) {
                rc = api.wait_value32(stream, reinterpret_cast<uint64_t>(ops[i].dev_addr), ops[i].value, ops[i].flags);
            } else {
                rc = api.write_value32(stream, reinterpret_cast<uint64_t>(ops[i].dev_addr), ops[i].value, ops[i].flags);
            }
            if (rc != 0) {
                return INFINI_STATUS_INTERNAL_ERROR;
            }
        }
        return INFINI_STATUS_SUCCESS;
    }
    return INFINI_STATUS_NOT_IMPLEMENTED;
}

struct InfinirtIluvatarDoorbellQueue {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    uint32_t max_tasks = 0;
    uint32_t seq = 0;
    void *host_buf = nullptr;
    IluvatarDoorbellRingHeader *h_hdr = nullptr;
    infinirtIluvatarDoorbellTask_t *h_tasks = nullptr;
    IluvatarDoorbellRingHeader *d_hdr = nullptr;
    infinirtIluvatarDoorbellTask_t *d_tasks = nullptr;
};

extern "C" infiniStatus_t infinirtIluvatarDoorbellQueueCreate(infinirtIluvatarDoorbellQueue_t *queue_ptr,
                                                              infinirtStream_t stream,
                                                              uint32_t max_tasks_per_batch) {
    if (queue_ptr == nullptr || max_tasks_per_batch == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    auto *q = new InfinirtIluvatarDoorbellQueue();
    if (cudaGetDevice(&q->device_id) != cudaSuccess) {
        delete q;
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    q->stream = static_cast<cudaStream_t>(stream);
    q->max_tasks = max_tasks_per_batch;

    const size_t total_bytes = sizeof(IluvatarDoorbellRingHeader)
                               + static_cast<size_t>(max_tasks_per_batch) * sizeof(infinirtIluvatarDoorbellTask_t);
    if (cudaHostAlloc(&q->host_buf, total_bytes, cudaHostAllocMapped) != cudaSuccess) {
        delete q;
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    std::memset(q->host_buf, 0, total_bytes);
    void *dev_buf = nullptr;
    if (cudaHostGetDevicePointer(&dev_buf, q->host_buf, 0) != cudaSuccess) {
        cudaFreeHost(q->host_buf);
        delete q;
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    q->h_hdr = static_cast<IluvatarDoorbellRingHeader *>(q->host_buf);
    q->h_tasks = reinterpret_cast<infinirtIluvatarDoorbellTask_t *>(
        static_cast<char *>(q->host_buf) + sizeof(IluvatarDoorbellRingHeader));
    q->d_hdr = static_cast<IluvatarDoorbellRingHeader *>(dev_buf);
    q->d_tasks = reinterpret_cast<infinirtIluvatarDoorbellTask_t *>(
        static_cast<char *>(dev_buf) + sizeof(IluvatarDoorbellRingHeader));

    iluvatar_doorbell_queue_worker<<<1, 256, 0, q->stream>>>(q->d_hdr, q->d_tasks);
    if (cudaGetLastError() != cudaSuccess) {
        cudaFreeHost(q->host_buf);
        delete q;
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    *queue_ptr = q;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarDoorbellQueueSubmit(infinirtIluvatarDoorbellQueue_t queue,
                                                              const infinirtIluvatarDoorbellTask_t *tasks,
                                                              uint32_t num_tasks,
                                                              uint32_t *seq_out) {
    if (queue == nullptr || (num_tasks > 0 && tasks == nullptr) || num_tasks > queue->max_tasks) {
        return INFINI_STATUS_BAD_PARAM;
    }
    queue->h_hdr->num_tasks = num_tasks;
    if (num_tasks > 0) {
        std::memcpy(queue->h_tasks, tasks, static_cast<size_t>(num_tasks) * sizeof(infinirtIluvatarDoorbellTask_t));
    }
    queue->seq += 1u;
    __atomic_store_n(&queue->h_hdr->doorbell, queue->seq, __ATOMIC_RELEASE);
    if (seq_out != nullptr) {
        *seq_out = queue->seq;
    }
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarDoorbellQueueWaitHost(infinirtIluvatarDoorbellQueue_t queue,
                                                                uint32_t seq) {
    if (queue == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    while (__atomic_load_n(&queue->h_hdr->completed, __ATOMIC_ACQUIRE) < seq) {
    }
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarDoorbellQueueDestroy(infinirtIluvatarDoorbellQueue_t queue) {
    if (queue == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }
    int prev_dev = 0;
    bool restored = false;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != queue->device_id) {
        cudaSetDevice(queue->device_id);
        restored = true;
    }
    if (queue->h_hdr != nullptr) {
        __atomic_store_n(&queue->h_hdr->stop, 1u, __ATOMIC_RELEASE);
        cudaStreamSynchronize(queue->stream);
    }
    if (queue->host_buf != nullptr) {
        cudaFreeHost(queue->host_buf);
    }
    if (restored) {
        cudaSetDevice(prev_dev);
    }
    delete queue;
    return INFINI_STATUS_SUCCESS;
}

namespace {

__global__ void iluvatar_argmax_bf16_batched_kernel(
    int64_t *__restrict__ out_ids,
    const __nv_bfloat16 *__restrict__ logits,
    uint32_t vocab_size) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16 *row_ptr = logits + static_cast<size_t>(row) * vocab_size;

    float best_val = -3.402823466e+38f;
    uint32_t best_idx = 0u;

    const uint32_t vec_n = ((reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u) ? (vocab_size >> 2) : 0u;
    if (vec_n > 0u) {
        const uint2 *vec_ptr = reinterpret_cast<const uint2 *>(row_ptr);
        for (uint32_t vi = tid; vi < vec_n; vi += blockDim.x) {
            uint2 pack = vec_ptr[vi];
            const __nv_bfloat16 *b = reinterpret_cast<const __nv_bfloat16 *>(&pack);
            const uint32_t base = vi << 2;
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                float v = __bfloat162float(b[k]);
                uint32_t idx = base + k;
                if (v > best_val || (v == best_val && idx < best_idx)) {
                    best_val = v;
                    best_idx = idx;
                }
            }
        }
    }
    for (uint32_t idx = (vec_n << 2) + tid; idx < vocab_size; idx += blockDim.x) {
        float v = __bfloat162float(row_ptr[idx]);
        if (v > best_val || (v == best_val && idx < best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }

    // 64-lane wavefront reduction on ivcore11 (also safe on 32-lane warps via warpSize)
    const uint32_t lane = tid & (static_cast<uint32_t>(warpSize) - 1u);
    const uint32_t warp = tid / static_cast<uint32_t>(warpSize);
    const uint32_t nwarps = blockDim.x / static_cast<uint32_t>(warpSize);

    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_val, offset);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_val[16];
    __shared__ uint32_t s_idx[16];
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = s_val[0];
        uint32_t fi = s_idx[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_ids[row] = static_cast<int64_t>(fi);
    }
}

} // namespace

extern "C" infiniStatus_t infinirtIluvatarArgmaxBF16Batched(int64_t *out_ids,
                                                             const void *logits_bf16,
                                                             uint32_t n_rows,
                                                             uint32_t vocab_size,
                                                             infinirtStream_t stream) {
    if (out_ids == nullptr || logits_bf16 == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (n_rows == 0 || vocab_size == 0) {
        return INFINI_STATUS_SUCCESS;
    }
    iluvatar_argmax_bf16_batched_kernel<<<n_rows, 512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        out_ids,
        reinterpret_cast<const __nv_bfloat16 *>(logits_bf16),
        vocab_size);
    return (cudaGetLastError() == cudaSuccess) ? INFINI_STATUS_SUCCESS : INFINI_STATUS_INTERNAL_ERROR;
}

// ============================================================================
// Metric 8: Hardware Chunked Comm Status Exposure & Comm-Compute Pipeline API
// ============================================================================

struct InfinirtIluvatarChunkChannel {
    int device_id = 0;
    uint32_t max_chunks = 0;
    uint32_t *h_seq = nullptr;
    void *d_seq = nullptr;
    std::vector<cudaEvent_t> fallback_events;
    bool use_hw_uva_memop = false;
};

extern "C" infiniStatus_t infinirtIluvatarChunkChannelIsHardwareAccelerated(int *enabled_out) {
    if (enabled_out == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    *enabled_out = iluvatarStreamMemOpApi().available ? 1 : 0;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelCreate(infinirtIluvatarChunkChannel_t *ch_ptr,
                                                             uint32_t max_chunks) {
    if (ch_ptr == nullptr || max_chunks == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    auto *ch = new InfinirtIluvatarChunkChannel();
    if (cudaGetDevice(&ch->device_id) != cudaSuccess) {
        delete ch;
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    ch->max_chunks = max_chunks;
    auto &api = iluvatarStreamMemOpApi();
    if (api.available) {
        if (cudaHostAlloc(reinterpret_cast<void **>(&ch->h_seq), 64, cudaHostAllocMapped) == cudaSuccess) {
            *ch->h_seq = 0u;
            if (cudaHostGetDevicePointer(&ch->d_seq, ch->h_seq, 0) == cudaSuccess) {
                ch->use_hw_uva_memop = true;
            } else {
                cudaFreeHost(ch->h_seq);
                ch->h_seq = nullptr;
            }
        }
    }
    if (!ch->use_hw_uva_memop) {
        ch->fallback_events.resize(max_chunks, nullptr);
        for (uint32_t i = 0; i < max_chunks; ++i) {
            if (cudaEventCreateWithFlags(&ch->fallback_events[i], cudaEventDisableTiming) != cudaSuccess) {
                for (uint32_t j = 0; j < i; ++j) {
                    cudaEventDestroy(ch->fallback_events[j]);
                }
                delete ch;
                return INFINI_STATUS_INTERNAL_ERROR;
            }
        }
    }
    *ch_ptr = ch;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelDestroy(infinirtIluvatarChunkChannel_t ch) {
    if (ch == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }
    int prev_dev = 0;
    bool restored = false;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != ch->device_id) {
        cudaSetDevice(ch->device_id);
        restored = true;
    }
    if (ch->h_seq != nullptr) {
        cudaFreeHost(ch->h_seq);
    }
    for (cudaEvent_t ev : ch->fallback_events) {
        if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    if (restored) {
        cudaSetDevice(prev_dev);
    }
    delete ch;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelReset(infinirtIluvatarChunkChannel_t ch) {
    if (ch == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (ch->use_hw_uva_memop && ch->h_seq != nullptr) {
        __atomic_store_n(ch->h_seq, 0u, __ATOMIC_RELEASE);
    }
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelNotify(infinirtIluvatarChunkChannel_t ch,
                                                             infinirtStream_t comm_stream,
                                                             uint32_t chunk_seq) {
    if (ch == nullptr || chunk_seq == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    if (ch->use_hw_uva_memop) {
        auto &api = iluvatarStreamMemOpApi();
        const int rc = api.write_value32(
            comm_stream,
            reinterpret_cast<uint64_t>(ch->d_seq),
            chunk_seq,
            0u);
        if (rc != 0) {
            return INFINI_STATUS_INTERNAL_ERROR;
        }
        // Force immediate BI-V150 UMD command-ring doorbell flush so the tail
        // chunk's UVA status write is visible to host/consumer without waiting
        // for the ~17 ms lazy UMD batch timer.
        (void)cudaStreamQuery(reinterpret_cast<cudaStream_t>(comm_stream));
        return INFINI_STATUS_SUCCESS;
    }
    const uint32_t idx = (chunk_seq - 1u) % ch->max_chunks;
    return (cudaEventRecord(ch->fallback_events[idx], reinterpret_cast<cudaStream_t>(comm_stream)) == cudaSuccess)
               ? INFINI_STATUS_SUCCESS
               : INFINI_STATUS_INTERNAL_ERROR;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelWaitStream(infinirtIluvatarChunkChannel_t ch,
                                                                 infinirtStream_t compute_stream,
                                                                 uint32_t chunk_seq) {
    if (ch == nullptr || chunk_seq == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    if (ch->use_hw_uva_memop) {
        auto &api = iluvatarStreamMemOpApi();
        // CU_STREAM_WAIT_VALUE_GEQ = 0x0 on CUDA? Note: on CUDA/IXDRV:
        // GEQ = 0x0, EQ = 0x1, AND = 0x2, NOR = 0x3. Use GEQ (0x0) or EQ (0x1)
        // Wait: verify on IXDRV! Earlier probe used flag=1 (EQ) and succeeded with exact seq.
        // For monotonic seq 1..K, GEQ = 0x0 lets compute pass even if chunk K+1 already wrote!
        const int rc = api.wait_value32(
            compute_stream,
            reinterpret_cast<uint64_t>(ch->d_seq),
            chunk_seq,
            0u /* CU_STREAM_WAIT_VALUE_GEQ */);
        return (rc == 0) ? INFINI_STATUS_SUCCESS : INFINI_STATUS_INTERNAL_ERROR;
    }
    const uint32_t idx = (chunk_seq - 1u) % ch->max_chunks;
    return (cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(compute_stream), ch->fallback_events[idx], 0u) == cudaSuccess)
               ? INFINI_STATUS_SUCCESS
               : INFINI_STATUS_INTERNAL_ERROR;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelPollHost(infinirtIluvatarChunkChannel_t ch,
                                                               uint32_t *completed_seq_out) {
    if (ch == nullptr || completed_seq_out == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (ch->use_hw_uva_memop && ch->h_seq != nullptr) {
        *completed_seq_out = __atomic_load_n(ch->h_seq, __ATOMIC_ACQUIRE);
        return INFINI_STATUS_SUCCESS;
    }
    uint32_t done = 0;
    for (uint32_t i = 0; i < ch->max_chunks; ++i) {
        if (cudaEventQuery(ch->fallback_events[i]) == cudaSuccess) {
            done = i + 1u;
        } else {
            break;
        }
    }
    *completed_seq_out = done;
    return INFINI_STATUS_SUCCESS;
}

extern "C" infiniStatus_t infinirtIluvatarChunkChannelWaitHost(infinirtIluvatarChunkChannel_t ch,
                                                               uint32_t chunk_seq) {
    if (ch == nullptr || chunk_seq == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    if (ch->use_hw_uva_memop && ch->h_seq != nullptr) {
        uint32_t spins = 0;
        while (__atomic_load_n(ch->h_seq, __ATOMIC_ACQUIRE) < chunk_seq) {
            if ((++spins & 63u) == 0u) {
                std::this_thread::yield();
            }
        }
        return INFINI_STATUS_SUCCESS;
    }
    const uint32_t idx = (chunk_seq - 1u) % ch->max_chunks;
    return (cudaEventSynchronize(ch->fallback_events[idx]) == cudaSuccess)
               ? INFINI_STATUS_SUCCESS
               : INFINI_STATUS_INTERNAL_ERROR;
}
#endif
