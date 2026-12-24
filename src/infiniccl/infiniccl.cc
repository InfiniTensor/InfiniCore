#include "infiniccl.h"

#include "../utils.h"
#include "./ascend/infiniccl_ascend.h"
#include "./cambricon/infiniccl_cambricon.h"
#include "./cuda/infiniccl_cuda.h"
#include "./kunlun/infiniccl_kunlun.h"
#include "./metax/infiniccl_metax.h"
#include "./moore/infiniccl_moore.h"

__INFINI_C infiniStatus_t infinicclGetCommName(
    infinicclComm_t comm,
    char *comm_name,
    size_t comm_name_size) {
    if (comm == nullptr || comm_name == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define GET_COMM_NAME(CASE_, NAMESPACE_)           \
    case CASE_:                                    \
        return infiniccl::NAMESPACE_::getCommName( \
            comm, comm_name, comm_name_size)

    switch (comm->device_type) {
        GET_COMM_NAME(INFINI_DEVICE_NVIDIA, cuda);
        GET_COMM_NAME(INFINI_DEVICE_ILUVATAR, cuda);
        GET_COMM_NAME(INFINI_DEVICE_QY, cuda);
        GET_COMM_NAME(INFINI_DEVICE_HYGON, cuda);
        GET_COMM_NAME(INFINI_DEVICE_ASCEND, ascend);
        GET_COMM_NAME(INFINI_DEVICE_CAMBRICON, cambricon);
        GET_COMM_NAME(INFINI_DEVICE_METAX, metax);
        GET_COMM_NAME(INFINI_DEVICE_MOORE, moore);
        GET_COMM_NAME(INFINI_DEVICE_KUNLUN, kunlun);
        GET_COMM_NAME(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef GET_COMM_NAME
}

__INFINI_C infiniStatus_t infinicclCommInitAll(
    infiniDevice_t device_type,
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {

#define COMM_INIT_ALL(CASE_, NAMESPACE_) \
    case CASE_:                          \
        return infiniccl::NAMESPACE_::commInitAll(comms, ndevice, device_ids)

    switch (device_type) {
        COMM_INIT_ALL(INFINI_DEVICE_NVIDIA, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_QY, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_HYGON, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_ASCEND, ascend);
        COMM_INIT_ALL(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_INIT_ALL(INFINI_DEVICE_METAX, metax);
        COMM_INIT_ALL(INFINI_DEVICE_MOORE, moore);
        COMM_INIT_ALL(INFINI_DEVICE_KUNLUN, kunlun);
        COMM_INIT_ALL(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef COMM_INIT_ALL
}

__INFINI_C infiniStatus_t infinicclGetUniqueId(
    infinicclUniqueId_t *unique_id) {
    if (unique_id == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

    infiniDevice_t device_type;
    CHECK_STATUS(infinirtGetDevice(&device_type, nullptr));

#define GET_UNIQUE_ID(CASE_, NAMESPACE_) \
    case CASE_:                          \
        return infiniccl::NAMESPACE_::getUniqueId(unique_id)

    switch (device_type) {
        GET_UNIQUE_ID(INFINI_DEVICE_NVIDIA, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_ILUVATAR, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_QY, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_HYGON, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef GET_UNIQUE_ID
}

__INFINI_C infiniStatus_t infinicclCommInitRank(
    infinicclComm_t *comm,
    int nranks,
    infinicclUniqueId_t comm_id,
    int rank) {
    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

    infiniDevice_t device_type;
    CHECK_STATUS(infinirtGetDevice(&device_type, nullptr));

#define COMM_INIT_RANK(CASE_, NAMESPACE_) \
    case CASE_:                           \
        return infiniccl::NAMESPACE_::commInitRank(comm, nranks, comm_id, rank)

    switch (device_type) {
        COMM_INIT_RANK(INFINI_DEVICE_NVIDIA, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_QY, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_HYGON, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef COMM_INIT_RANK
}

__INFINI_C infiniStatus_t infinicclCommDestroy(infinicclComm_t comm) {
    if (comm == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }

#define COMM_DESTROY(CASE_, NAMESPACE_) \
    case CASE_:                         \
        return infiniccl::NAMESPACE_::commDestroy(comm)

    switch (comm->device_type) {
        COMM_DESTROY(INFINI_DEVICE_NVIDIA, cuda);
        COMM_DESTROY(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_DESTROY(INFINI_DEVICE_QY, cuda);
        COMM_DESTROY(INFINI_DEVICE_HYGON, cuda);
        COMM_DESTROY(INFINI_DEVICE_ASCEND, ascend);
        COMM_DESTROY(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_DESTROY(INFINI_DEVICE_METAX, metax);
        COMM_DESTROY(INFINI_DEVICE_MOORE, moore);
        COMM_DESTROY(INFINI_DEVICE_KUNLUN, kunlun);
        COMM_DESTROY(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef COMM_DESTROY
}

__INFINI_C infiniStatus_t infinicclGroupStart(infinicclComm_t comm) {
    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define GROUP_START(CASE_, NAMESPACE_) \
    case CASE_:                        \
        return infiniccl::NAMESPACE_::groupStart(comm)

    switch (comm->device_type) {
        GROUP_START(INFINI_DEVICE_NVIDIA, cuda);
        GROUP_START(INFINI_DEVICE_ILUVATAR, cuda);
        GROUP_START(INFINI_DEVICE_QY, cuda);
        GROUP_START(INFINI_DEVICE_HYGON, cuda);
        GROUP_START(INFINI_DEVICE_ASCEND, ascend);
        GROUP_START(INFINI_DEVICE_CAMBRICON, cambricon);
        GROUP_START(INFINI_DEVICE_METAX, metax);
        GROUP_START(INFINI_DEVICE_MOORE, moore);
        GROUP_START(INFINI_DEVICE_KUNLUN, kunlun);
        GROUP_START(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef GROUP_START
}

__INFINI_C infiniStatus_t infinicclGroupEnd(infinicclComm_t comm) {
    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define GROUP_END(CASE_, NAMESPACE_) \
    case CASE_:                      \
        return infiniccl::NAMESPACE_::groupEnd(comm)

    switch (comm->device_type) {
        GROUP_END(INFINI_DEVICE_NVIDIA, cuda);
        GROUP_END(INFINI_DEVICE_ILUVATAR, cuda);
        GROUP_END(INFINI_DEVICE_QY, cuda);
        GROUP_END(INFINI_DEVICE_HYGON, cuda);
        GROUP_END(INFINI_DEVICE_ASCEND, ascend);
        GROUP_END(INFINI_DEVICE_CAMBRICON, cambricon);
        GROUP_END(INFINI_DEVICE_METAX, metax);
        GROUP_END(INFINI_DEVICE_MOORE, moore);
        GROUP_END(INFINI_DEVICE_KUNLUN, kunlun);
        GROUP_END(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef GROUP_END
}

__INFINI_C infiniStatus_t infinicclAllReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define ALL_REDUCE(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::allReduce(sendbuf, recvbuf, count, dataype, op, comm, stream)

    switch (comm->device_type) {
        ALL_REDUCE(INFINI_DEVICE_NVIDIA, cuda);
        ALL_REDUCE(INFINI_DEVICE_ILUVATAR, cuda);
        ALL_REDUCE(INFINI_DEVICE_QY, cuda);
        ALL_REDUCE(INFINI_DEVICE_HYGON, cuda);
        ALL_REDUCE(INFINI_DEVICE_ASCEND, ascend);
        ALL_REDUCE(INFINI_DEVICE_CAMBRICON, cambricon);
        ALL_REDUCE(INFINI_DEVICE_METAX, metax);
        ALL_REDUCE(INFINI_DEVICE_MOORE, moore);
        ALL_REDUCE(INFINI_DEVICE_KUNLUN, kunlun);
        ALL_REDUCE(INFINI_DEVICE_ALI, cuda);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef ALL_REDUCE
}

__INFINI_C infiniStatus_t infinicclBroadcast(
    const void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define BROADCAST(CASE_, NAMESPACE_) \
    case CASE_:                      \
        return infiniccl::NAMESPACE_::broadcast(sendbuf, recvbuf, count, datatype, root, comm, stream)

    switch (comm->device_type) {
        BROADCAST(INFINI_DEVICE_NVIDIA, cuda);
        BROADCAST(INFINI_DEVICE_ILUVATAR, cuda);
        BROADCAST(INFINI_DEVICE_QY, cuda);
        BROADCAST(INFINI_DEVICE_HYGON, cuda);
        BROADCAST(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef BROADCAST
}

__INFINI_C infiniStatus_t infinicclSend(
    const void *sendbuf,
    size_t count,
    infiniDtype_t datatype,
    int peer,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define SEND(CASE_, NAMESPACE_) \
    case CASE_:                 \
        return infiniccl::NAMESPACE_::send(sendbuf, count, datatype, peer, comm, stream)

    switch (comm->device_type) {
        SEND(INFINI_DEVICE_NVIDIA, cuda);
        SEND(INFINI_DEVICE_ILUVATAR, cuda);
        SEND(INFINI_DEVICE_QY, cuda);
        SEND(INFINI_DEVICE_HYGON, cuda);
        SEND(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef SEND
}

__INFINI_C infiniStatus_t infinicclRecv(
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    int peer,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define RECV(CASE_, NAMESPACE_) \
    case CASE_:                 \
        return infiniccl::NAMESPACE_::recv(recvbuf, count, datatype, peer, comm, stream)

    switch (comm->device_type) {
        RECV(INFINI_DEVICE_NVIDIA, cuda);
        RECV(INFINI_DEVICE_ILUVATAR, cuda);
        RECV(INFINI_DEVICE_QY, cuda);
        RECV(INFINI_DEVICE_HYGON, cuda);
        RECV(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef RECV
}

__INFINI_C infiniStatus_t infinicclAllGather(
    void *sendbuf,
    void *recvbuf,
    size_t send_count,
    infiniDtype_t dataype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define ALL_GATHER(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::allGather(sendbuf, recvbuf, send_count, dataype, comm, stream)

    switch (comm->device_type) {
        ALL_GATHER(INFINI_DEVICE_NVIDIA, cuda);
        ALL_GATHER(INFINI_DEVICE_ILUVATAR, cuda);
        ALL_GATHER(INFINI_DEVICE_QY, cuda);
        ALL_GATHER(INFINI_DEVICE_HYGON, cuda);
        ALL_GATHER(INFINI_DEVICE_ASCEND, ascend);
        ALL_GATHER(INFINI_DEVICE_CAMBRICON, cambricon);
        ALL_GATHER(INFINI_DEVICE_METAX, metax);
        ALL_GATHER(INFINI_DEVICE_MOORE, moore);
        ALL_GATHER(INFINI_DEVICE_KUNLUN, kunlun);
        ALL_GATHER(INFINI_DEVICE_ALI, cuda);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef ALL_GATHER
}

__INFINI_C infiniStatus_t infinicclAllGatherV(
    void *sendbuf,
    void *recvbuf,
    const size_t *recv_counts,
    int nranks,
    infiniDtype_t dataype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr || recv_counts == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define ALL_GATHER_V(CASE_, NAMESPACE_) \
    case CASE_:                         \
        return infiniccl::NAMESPACE_::allGatherV(sendbuf, recvbuf, recv_counts, nranks, dataype, comm, stream)

    switch (comm->device_type) {
        ALL_GATHER_V(INFINI_DEVICE_NVIDIA, cuda);
        ALL_GATHER_V(INFINI_DEVICE_ILUVATAR, cuda);
        ALL_GATHER_V(INFINI_DEVICE_QY, cuda);
        ALL_GATHER_V(INFINI_DEVICE_HYGON, cuda);
        ALL_GATHER_V(INFINI_DEVICE_ASCEND, ascend);
        ALL_GATHER_V(INFINI_DEVICE_CAMBRICON, cambricon);
        ALL_GATHER_V(INFINI_DEVICE_METAX, metax);
        ALL_GATHER_V(INFINI_DEVICE_MOORE, moore);
        ALL_GATHER_V(INFINI_DEVICE_KUNLUN, kunlun);
        ALL_GATHER_V(INFINI_DEVICE_ALI, cuda);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef ALL_GATHER_V
}

__INFINI_C infiniStatus_t infinicclReduceScatter(
    void *sendbuf,
    void *recvbuf,
    size_t recv_count,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define REDUCE_SCATTER(CASE_, NAMESPACE_) \
    case CASE_:                           \
        return infiniccl::NAMESPACE_::reduceScatter(sendbuf, recvbuf, recv_count, dataype, op, comm, stream)

    switch (comm->device_type) {
        REDUCE_SCATTER(INFINI_DEVICE_NVIDIA, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_ILUVATAR, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_QY, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_HYGON, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_ASCEND, ascend);
        REDUCE_SCATTER(INFINI_DEVICE_CAMBRICON, cambricon);
        REDUCE_SCATTER(INFINI_DEVICE_METAX, metax);
        REDUCE_SCATTER(INFINI_DEVICE_MOORE, moore);
        REDUCE_SCATTER(INFINI_DEVICE_KUNLUN, kunlun);
        REDUCE_SCATTER(INFINI_DEVICE_ALI, cuda);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef REDUCE_SCATTER
}

__INFINI_C infiniStatus_t infinicclReduceScatterV(
    void *sendbuf,
    void *recvbuf,
    const size_t *send_counts,
    int nranks,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr || send_counts == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define REDUCE_SCATTER_V(CASE_, NAMESPACE_) \
    case CASE_:                             \
        return infiniccl::NAMESPACE_::reduceScatterV(sendbuf, recvbuf, send_counts, nranks, dataype, op, comm, stream)

    switch (comm->device_type) {
        REDUCE_SCATTER_V(INFINI_DEVICE_NVIDIA, cuda);
        REDUCE_SCATTER_V(INFINI_DEVICE_ILUVATAR, cuda);
        REDUCE_SCATTER_V(INFINI_DEVICE_QY, cuda);
        REDUCE_SCATTER_V(INFINI_DEVICE_HYGON, cuda);
        REDUCE_SCATTER_V(INFINI_DEVICE_ASCEND, ascend);
        REDUCE_SCATTER_V(INFINI_DEVICE_CAMBRICON, cambricon);
        REDUCE_SCATTER_V(INFINI_DEVICE_METAX, metax);
        REDUCE_SCATTER_V(INFINI_DEVICE_MOORE, moore);
        REDUCE_SCATTER_V(INFINI_DEVICE_KUNLUN, kunlun);
        REDUCE_SCATTER_V(INFINI_DEVICE_ALI, cuda);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef REDUCE_SCATTER_V
}

__INFINI_C infiniStatus_t infinicclAllToAll(
    const void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define ALL_TO_ALL(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::allToAll(sendbuf, recvbuf, count, datatype, comm, stream)

    switch (comm->device_type) {
        ALL_TO_ALL(INFINI_DEVICE_NVIDIA, cuda);
        ALL_TO_ALL(INFINI_DEVICE_ILUVATAR, cuda);
        ALL_TO_ALL(INFINI_DEVICE_QY, cuda);
        ALL_TO_ALL(INFINI_DEVICE_HYGON, cuda);
        ALL_TO_ALL(INFINI_DEVICE_ALI, cuda);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef ALL_TO_ALL
}
