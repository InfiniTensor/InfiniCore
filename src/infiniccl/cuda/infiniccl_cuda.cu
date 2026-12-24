#include "infiniccl_cuda.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <nccl.h>
#include <string>
#include <vector>

#include "../../utils.h"
#include "infinirt_prof.h"
#ifdef ENABLE_ILUVATAR_API
#include "infinirt_iluvatar.h"
#endif

namespace {

inline size_t getInfiniDtypeBytes(infiniDtype_t datatype) {
    switch (datatype) {
    case INFINI_DTYPE_F16:
    case INFINI_DTYPE_BF16:
        return 2;
    case INFINI_DTYPE_F32:
    case INFINI_DTYPE_I32:
    case INFINI_DTYPE_U32:
        return 4;
    case INFINI_DTYPE_I64:
    case INFINI_DTYPE_U64:
        return 8;
    default:
        return 2;
    }
}

struct ChunkCommTracker {
    size_t chunk_bytes = 0;
    std::string stats_file;
    std::string reset_file;
    bool enabled = false;

    static constexpr size_t kRingSize = 4096;
    struct Slot {
        cudaEvent_t start_ev = nullptr;
        cudaEvent_t end_ev = nullptr;
        size_t total_bytes = 0;
        size_t chunk_idx = 0;
        size_t num_chunks = 0;
        bool active = false;
    };
    Slot ring[kRingSize];
    size_t head = 0;
    size_t tail = 0;
    bool events_init = false;
    std::string last_ctrl_token;
    std::vector<double> samples_ms;
    size_t calls_since_ctrl = 0;
    uint32_t uva_chunk_seq = 0;
    bool uva_hw_exposed = false;
#ifdef ENABLE_ILUVATAR_API
    infinirtIluvatarChunkChannel_t chunk_channel = nullptr;
#endif
    std::mutex mu;

    ChunkCommTracker() {
        const char *cb = std::getenv("INFINICCL_CHUNK_BYTES");
        if (cb != nullptr && cb[0] != '\0') {
            long long v = std::atoll(cb);
            if (v > 0) {
                chunk_bytes = static_cast<size_t>(v);
            }
        }
        const char *sf = std::getenv("INFINICCL_CHUNK_STATS_FILE");
        if (sf != nullptr && sf[0] != '\0') {
            stats_file = sf;
        }
        const char *rf = std::getenv("INFINICCL_CHUNK_STATS_RESET_FILE");
        if (rf != nullptr && rf[0] != '\0') {
            reset_file = rf;
        }
        enabled = !stats_file.empty();
    }

    void ensureEvents() {
        if (events_init) {
            return;
        }
        for (size_t i = 0; i < kRingSize; ++i) {
            cudaEventCreate(&ring[i].start_ev);
            cudaEventCreate(&ring[i].end_ev);
            ring[i].active = false;
        }
#ifdef ENABLE_ILUVATAR_API
        if (chunk_channel == nullptr) {
            int hw = 0;
            if (infinirtIluvatarChunkChannelIsHardwareAccelerated(&hw) == INFINI_STATUS_SUCCESS && hw != 0 &&
                infinirtIluvatarChunkChannelCreate(&chunk_channel, 64) == INFINI_STATUS_SUCCESS) {
                uva_hw_exposed = true;
            }
        }
#endif
        events_init = true;
    }

    void checkControlLocked() {
        if (reset_file.empty()) {
            return;
        }
        std::ifstream ifs(reset_file);
        if (!ifs.is_open()) {
            return;
        }
        std::string token;
        std::getline(ifs, token);
        if (token.empty() || token == last_ctrl_token) {
            return;
        }
        last_ctrl_token = token;
        if (token.rfind("FLUSH:", 0) == 0) {
            drainLocked(true);
            flushLocked();
        } else {
            samples_ms.clear();
            for (size_t i = 0; i < kRingSize; ++i) {
                ring[i].active = false;
            }
            head = tail = 0;
        }
    }

    void drainLocked(bool force_sync) {
        while (head != tail) {
            Slot &s = ring[head % kRingSize];
            if (!s.active) {
                ++head;
                continue;
            }
            cudaError_t q = force_sync ? cudaEventSynchronize(s.end_ev)
                                       : cudaEventQuery(s.end_ev);
            if (q == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, s.start_ev, s.end_ev) == cudaSuccess &&
                    ms >= 0.0f) {
                    samples_ms.push_back(static_cast<double>(ms));
                }
                s.active = false;
                ++head;
            } else {
                break;
            }
        }
    }

    void flushLocked() {
        if (stats_file.empty()) {
            return;
        }
        std::vector<double> sorted = samples_ms;
        std::sort(sorted.begin(), sorted.end());
        size_t n = sorted.size();
        double min_v = n ? sorted.front() : 0.0;
        double max_v = n ? sorted.back() : 0.0;
        double p50_v = n ? sorted[static_cast<size_t>(0.50 * (n - 1))] : 0.0;
        double p95_v = n ? sorted[std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1)] : 0.0;
        double p99_v = n ? sorted[static_cast<size_t>(0.99 * (n - 1))] : 0.0;
        double sum_v = 0.0;
        for (double x : sorted) {
            sum_v += x;
        }
        double avg_v = n ? (sum_v / static_cast<double>(n)) : 0.0;

        std::string tmp = stats_file + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (ofs.is_open()) {
            ofs << "{\n"
                << "  \"count\": " << n << ",\n"
                << "  \"chunk_bytes\": " << chunk_bytes << ",\n"
                << "  \"uva_hw_exposed\": " << (uva_hw_exposed ? "true" : "false") << ",\n"
                << "  \"uva_chunks_notified\": " << uva_chunk_seq << ",\n"
                << "  \"min_ms\": " << min_v << ",\n"
                << "  \"p50_ms\": " << p50_v << ",\n"
                << "  \"p95_ms\": " << p95_v << ",\n"
                << "  \"p99_ms\": " << p99_v << ",\n"
                << "  \"max_ms\": " << max_v << ",\n"
                << "  \"avg_ms\": " << avg_v << ",\n"
                << "  \"top5_ms\": [";
            size_t k = std::min<size_t>(5, n);
            for (size_t i = 0; i < k; ++i) {
                if (i > 0) ofs << ", ";
                ofs << sorted[n - 1 - i];
            }
            ofs << "]\n"
                << "}\n";
            ofs.close();
            std::rename(tmp.c_str(), stats_file.c_str());
        }
    }

    void pollControl() {
        std::lock_guard<std::mutex> lock(mu);
        if (++calls_since_ctrl >= 64) {
            calls_since_ctrl = 0;
            ensureEvents();
            checkControlLocked();
            drainLocked(false);
        }
    }

    bool beginChunk(cudaStream_t stream, size_t &slot_idx,
                    size_t total_bytes, size_t chunk_idx, size_t num_chunks) {
        std::lock_guard<std::mutex> lock(mu);
        ensureEvents();
        if (tail - head >= kRingSize - 1) {
            drainLocked(false);
            if (tail - head >= kRingSize - 1) {
                return false;
            }
        }
        slot_idx = tail % kRingSize;
        ++tail;
        ring[slot_idx].total_bytes = total_bytes;
        ring[slot_idx].chunk_idx = chunk_idx;
        ring[slot_idx].num_chunks = num_chunks;
        ring[slot_idx].active = true;
        cudaEventRecord(ring[slot_idx].start_ev, stream);
        return true;
    }

    void endChunk(cudaStream_t stream, size_t slot_idx) {
        std::lock_guard<std::mutex> lock(mu);
        if (!events_init || !ring[slot_idx].active) {
            return;
        }
#ifdef ENABLE_ILUVATAR_API
        if (chunk_channel != nullptr) {
            uva_chunk_seq += 1u;
            infinirtIluvatarChunkChannelNotify(chunk_channel, static_cast<infinirtStream_t>(stream), uva_chunk_seq);
        }
#endif
        cudaEventRecord(ring[slot_idx].end_ev, stream);
        // Flush BI-V150 UMD ring so end_ev isn't stranded in the next lazy batch after Notify's flush.
        (void)cudaStreamQuery(stream);
    }

    ~ChunkCommTracker() {
        if (enabled && events_init) {
            std::lock_guard<std::mutex> lock(mu);
            drainLocked(true);
            flushLocked();
#ifdef ENABLE_ILUVATAR_API
            if (chunk_channel != nullptr) {
                infinirtIluvatarChunkChannelDestroy(chunk_channel);
                chunk_channel = nullptr;
            }
#endif
        }
    }
};

ChunkCommTracker &getChunkTracker() {
    static ChunkCommTracker tracker;
    return tracker;
}

} // namespace

#define CHECK_NCCL(API__) CHECK_INTERNAL(API__, ncclSuccess)

inline cudaStream_t getCudaStream(infinirtStream_t stream) {
    if (stream == nullptr) {
        return 0;
    }
    return static_cast<cudaStream_t>(stream);
}

inline ncclDataType_t getNcclDtype(infiniDtype_t datatype) {
    switch (datatype) {
    case INFINI_DTYPE_I32:
        return ncclInt32;
    case INFINI_DTYPE_I64:
        return ncclInt64;
    case INFINI_DTYPE_U32:
        return ncclUint32;
    case INFINI_DTYPE_U64:
        return ncclUint64;
    case INFINI_DTYPE_F32:
        return ncclFloat;
    case INFINI_DTYPE_F16:
        return ncclHalf;
    case INFINI_DTYPE_BF16:
        return ncclBfloat16;
    default:
        std::abort();
        return ncclHalf;
    }
}

inline ncclRedOp_t getNcclRedOp(infinicclReduceOp_t op) {
    switch (op) {
    case INFINICCL_SUM:
        return ncclSum;
    case INFINICCL_PROD:
        return ncclProd;
    case INFINICCL_MAX:
        return ncclMax;
    case INFINICCL_MIN:
        return ncclMin;
    case INFINICCL_AVG:
        return ncclAvg;
    default:
        std::abort();
        return ncclSum;
    }
}

inline ncclComm_t getNcclComm(infinicclComm_t comm) {
    return static_cast<ncclComm_t>(comm->comm);
}

namespace infiniccl::cuda {

infiniStatus_t getCommName(
    infinicclComm_t comm,
    char *comm_name,
    size_t comm_name_size) {
    return getCommNameFromHandle(comm, comm_name, comm_name_size);
}

infiniStatus_t commInitAll(
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {

    std::vector<ncclComm_t> nccl_comms(ndevice);
    CHECK_NCCL(ncclCommInitAll(nccl_comms.data(), ndevice, (int const *)device_ids));

    for (int i = 0; i < ndevice; i++) {
        comms[i] = new InfinicclComm{INFINI_DEVICE_NVIDIA, device_ids[i], (void *)(nccl_comms[i]), i, ndevice};
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t getUniqueId(infinicclUniqueId_t *unique_id) {
    if (unique_id == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

    CHECK_NCCL(ncclGetUniqueId(reinterpret_cast<ncclUniqueId *>(unique_id)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitRank(
    infinicclComm_t *comm,
    int nranks,
    infinicclUniqueId_t comm_id,
    int rank) {
    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (nranks <= 0 || rank < 0 || rank >= nranks) {
        return INFINI_STATUS_BAD_PARAM;
    }

    infiniDevice_t device_type;
    int device_id;
    CHECK_STATUS(infinirtGetDevice(&device_type, &device_id));

    ncclUniqueId nccl_id;
    std::memcpy(&nccl_id, &comm_id, sizeof(nccl_id));
    ncclComm_t nccl_comm;
    CHECK_NCCL(ncclCommInitRank(&nccl_comm, nranks, nccl_id, rank));
    *comm = new InfinicclComm{device_type, device_id, (void *)nccl_comm, rank, nranks};
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commDestroy(infinicclComm_t comm) {
    CHECK_NCCL(ncclCommDestroy(getNcclComm(comm)));
    delete comm;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupStart(infinicclComm_t) {
    CHECK_NCCL(ncclGroupStart());
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupEnd(infinicclComm_t) {
    CHECK_NCCL(ncclGroupEnd());
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t allReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16,
                INFINI_DTYPE_BF16, INFINI_DTYPE_I32, INFINI_DTYPE_I64,
                INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    cudaStream_t cuda_stream = getCudaStream(stream);
    ncclDataType_t nccl_dtype = getNcclDtype(datatype);
    ncclRedOp_t nccl_op = getNcclRedOp(op);
    ncclComm_t nccl_comm = getNcclComm(comm);

    auto &tracker = getChunkTracker();
    const size_t elem_bytes = getInfiniDtypeBytes(datatype);
    const size_t total_bytes = count * elem_bytes;
    const size_t chunk_elems =
        (tracker.chunk_bytes > 0 && total_bytes > tracker.chunk_bytes)
            ? std::max<size_t>(1, tracker.chunk_bytes / elem_bytes)
            : count;

    bool record_stats = false;
    if (tracker.enabled && comm != nullptr && comm->rank == 0) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cuda_stream, &cap_status) == cudaSuccess &&
            cap_status == cudaStreamCaptureStatusNone) {
            record_stats = true;
        }
    }

    const bool prof_on = infinirt_prof::is_active();
    const uint64_t prof_t0 = prof_on ? infinirtSpecProfNowNs() : 0ULL;
    const int comm_rank = comm != nullptr ? comm->rank : 0;
    const int comm_ws = comm != nullptr ? comm->world_size : 1;

    if (chunk_elems >= count && !record_stats) {
        int async_slot = -1;
        if (prof_on && comm_rank == 0) {
            static thread_local uint32_t ar_seq = 0;
            if ((ar_seq++ & 3u) == 0u) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(cuda_stream, &cap_status) == cudaSuccess &&
                    cap_status == cudaStreamCaptureStatusNone) {
                    async_slot = infinirtSpecProfAsyncBegin(
                        0, stream, INFINI_PROF_COMM_WAIT, INFINI_PROF_LAYER_DEVICE_TRACE,
                        static_cast<int32_t>(total_bytes), 1, comm_ws, "infiniccl_allreduce");
                }
            }
        }
        CHECK_NCCL(ncclAllReduce(sendbuf, recvbuf, count, nccl_dtype,
                                 nccl_op, nccl_comm, cuda_stream));
        if (async_slot >= 0) {
            infinirtSpecProfAsyncEnd(async_slot, stream);
        }
        if (prof_on && comm_rank == 0) {
            static thread_local uint32_t ar_gap_seq = 0;
            if ((ar_gap_seq++ & 7u) == 0u) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(cuda_stream, &cap_status) == cudaSuccess &&
                    cap_status == cudaStreamCaptureStatusNone) {
                    infinirtSpecProfMarkCommDone(0, stream);
                }
            }
        }
        if (prof_on) {
            const uint64_t t1 = infinirtSpecProfNowNs();
            const uint32_t dur = static_cast<uint32_t>(t1 >= prof_t0 ? (t1 - prof_t0) : 0ULL);
            infinirtSpecProfRecord(INFINI_PROF_COMM_WAIT, INFINI_PROF_LAYER_COMM_LIB,
                                   INFINI_PROF_TS_STEADY_CLOCK, comm_rank, prof_t0, dur,
                                   static_cast<int32_t>(total_bytes), 1, comm_ws, 0u, "infiniccl_allreduce");
            infinirtSpecProfRecord(INFINI_PROF_CHUNK_COMM, INFINI_PROF_LAYER_COMM_LIB,
                                   INFINI_PROF_TS_STEADY_CLOCK, comm_rank, prof_t0, dur,
                                   0, 1, static_cast<int32_t>(total_bytes), 0u, "allreduce_chunk_1");
        }
        return INFINI_STATUS_SUCCESS;
    }

    if (record_stats) {
        tracker.pollControl();
    }

    auto *src = static_cast<char *>(sendbuf);
    auto *dst = static_cast<char *>(recvbuf);
    size_t offset = 0;
    const size_t num_chunks = (count + chunk_elems - 1) / chunk_elems;
    size_t chunk_idx = 0;
    while (offset < count) {
        const size_t this_cnt = std::min(chunk_elems, count - offset);
        size_t slot_idx = 0;
        bool slot_ok = false;
        // Measure pipelined chunk completion status delay (chunks >= 1) after
        // chunk 0 aligns all TP ranks into the collective, so upstream compute
        // arrival skew does not pollute per-chunk communication completion latency.
        const bool track_this_chunk = record_stats && num_chunks >= 2 && chunk_idx >= 1;
        if (track_this_chunk) {
            slot_ok = tracker.beginChunk(cuda_stream, slot_idx, total_bytes, chunk_idx, num_chunks);
        }
        CHECK_NCCL(ncclAllReduce(
            src + offset * elem_bytes,
            dst + offset * elem_bytes,
            this_cnt,
            nccl_dtype,
            nccl_op,
            nccl_comm,
            cuda_stream));
        if (slot_ok) {
            tracker.endChunk(cuda_stream, slot_idx);
        }
        if (prof_on) {
            const uint64_t ct1 = infinirtSpecProfNowNs();
            const uint32_t cdur = static_cast<uint32_t>(ct1 >= prof_t0 ? (ct1 - prof_t0) : 0ULL);
            infinirtSpecProfRecord(
                INFINI_PROF_CHUNK_COMM,
                tracker.uva_hw_exposed ? INFINI_PROF_LAYER_DRIVER_UVA : INFINI_PROF_LAYER_COMM_LIB,
                tracker.uva_hw_exposed ? INFINI_PROF_TS_UVA_MEMOP : INFINI_PROF_TS_STEADY_CLOCK,
                comm_rank, prof_t0, cdur,
                static_cast<int32_t>(chunk_idx), static_cast<int32_t>(num_chunks),
                static_cast<int32_t>(this_cnt * elem_bytes),
                tracker.uva_hw_exposed ? 1u : 0u,
                tracker.uva_hw_exposed ? "infiniccl_chunk_uva" : "infiniccl_chunk");
        }
        offset += this_cnt;
        ++chunk_idx;
    }

    if (prof_on) {
        const uint64_t t1 = infinirtSpecProfNowNs();
        const uint32_t dur = static_cast<uint32_t>(t1 >= prof_t0 ? (t1 - prof_t0) : 0ULL);
        infinirtSpecProfRecord(INFINI_PROF_COMM_WAIT, INFINI_PROF_LAYER_COMM_LIB,
                               INFINI_PROF_TS_STEADY_CLOCK, comm_rank, prof_t0, dur,
                               static_cast<int32_t>(total_bytes), static_cast<int32_t>(num_chunks),
                               comm_ws, 1u, "infiniccl_allreduce_chunked");
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t broadcast(
    const void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (sendbuf == nullptr || recvbuf == nullptr || comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (root < 0 || root >= comm->world_size || count == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    CHECK_NCCL(ncclBroadcast(sendbuf, recvbuf, count, getNcclDtype(datatype), root,
                             getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t send(
    const void *sendbuf,
    size_t count,
    infiniDtype_t datatype,
    int peer,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (sendbuf == nullptr || comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (peer < 0 || peer >= comm->world_size || count == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    CHECK_NCCL(ncclSend(sendbuf, count, getNcclDtype(datatype), peer,
                        getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t recv(
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    int peer,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (recvbuf == nullptr || comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (peer < 0 || peer >= comm->world_size || count == 0) {
        return INFINI_STATUS_BAD_PARAM;
    }
    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    CHECK_NCCL(ncclRecv(recvbuf, count, getNcclDtype(datatype), peer,
                        getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t allGather(
    void *sendbuf,
    void *recvbuf,
    size_t send_count,
    infiniDtype_t datatype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    CHECK_NCCL(ncclAllGather(sendbuf, recvbuf, send_count, getNcclDtype(datatype),
                             getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t allGatherV(
    void *sendbuf,
    void *recvbuf,
    const size_t *recv_counts,
    int nranks,
    infiniDtype_t datatype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);
    CHECK_OR_DO(nranks == comm->world_size, return INFINI_STATUS_BAD_PARAM);

    auto cuda_stream = getCudaStream(stream);
    ncclComm_t nccl_comm = getNcclComm(comm);
    ncclDataType_t nccl_dtype = getNcclDtype(datatype);
    size_t offset = 0;

    CHECK_NCCL(ncclGroupStart());
    for (int root = 0; root < nranks; ++root) {
        CHECK_NCCL(ncclBroadcast(
            sendbuf,
            static_cast<char *>(recvbuf) + offset,
            recv_counts[root],
            nccl_dtype,
            root,
            nccl_comm,
            cuda_stream));
        offset += recv_counts[root] * infiniSizeOf(datatype);
    }
    CHECK_NCCL(ncclGroupEnd());

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t reduceScatter(
    void *sendbuf,
    void *recvbuf,
    size_t recv_count,
    infiniDtype_t datatype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    CHECK_NCCL(ncclReduceScatter(sendbuf, recvbuf, recv_count, getNcclDtype(datatype),
                                 getNcclRedOp(op), getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t reduceScatterV(
    void *sendbuf,
    void *recvbuf,
    const size_t *send_counts,
    int nranks,
    infiniDtype_t datatype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);
    CHECK_OR_DO(nranks == comm->world_size, return INFINI_STATUS_BAD_PARAM);

    auto cuda_stream = getCudaStream(stream);
    ncclComm_t nccl_comm = getNcclComm(comm);
    ncclDataType_t nccl_dtype = getNcclDtype(datatype);
    ncclRedOp_t nccl_op = getNcclRedOp(op);
    size_t offset = 0;

    CHECK_NCCL(ncclGroupStart());
    for (int root = 0; root < nranks; ++root) {
        CHECK_NCCL(ncclReduce(
            static_cast<char *>(sendbuf) + offset,
            recvbuf,
            send_counts[root],
            nccl_dtype,
            nccl_op,
            root,
            nccl_comm,
            cuda_stream));
        offset += send_counts[root] * infiniSizeOf(datatype);
    }
    CHECK_NCCL(ncclGroupEnd());

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t allToAll(
    const void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (sendbuf == nullptr || recvbuf == nullptr || comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (count == 0) {
        return INFINI_STATUS_SUCCESS;
    }
    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16,
                INFINI_DTYPE_I32, INFINI_DTYPE_I64, INFINI_DTYPE_U32, INFINI_DTYPE_U64);

    auto cuda_stream = getCudaStream(stream);
    ncclComm_t nccl_comm = getNcclComm(comm);
    ncclDataType_t nccl_dtype = getNcclDtype(datatype);
    const size_t chunk_bytes = count * getInfiniDtypeBytes(datatype);
    const auto *src = static_cast<const char *>(sendbuf);
    auto *dst = static_cast<char *>(recvbuf);

    CHECK_NCCL(ncclGroupStart());
    for (int peer = 0; peer < comm->world_size; ++peer) {
        CHECK_NCCL(ncclSend(src + static_cast<size_t>(peer) * chunk_bytes,
                            count, nccl_dtype, peer, nccl_comm, cuda_stream));
        CHECK_NCCL(ncclRecv(dst + static_cast<size_t>(peer) * chunk_bytes,
                            count, nccl_dtype, peer, nccl_comm, cuda_stream));
    }
    CHECK_NCCL(ncclGroupEnd());

    return INFINI_STATUS_SUCCESS;
}
} // namespace infiniccl::cuda
