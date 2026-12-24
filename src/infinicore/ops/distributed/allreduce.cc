#include "infinicore/ops/distributed/allreduce.hpp"
#include "../../utils.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <infinirt.h>
#ifdef ENABLE_ILUVATAR_API
#include <infinirt_iluvatar.h>
#endif
#include <vector>

namespace infinicore::op::distributed {
namespace {

// Times the allreduce the model actually submits. No extra copies and no
// extra collectives. CPU submit time is every call. Kernel time and the
// side-stream release delay are sampled, then read after the run.
struct CommGenTimer {
    bool enabled = std::getenv("INFINI_MODEL_TIMER") != nullptr;
    bool inited = false;
    infiniDevice_t dev_kind{};
    int dev_id = 0;
    infinirtStream_t aux = nullptr;
#ifdef ENABLE_ILUVATAR_API
    infinirtIluvatarCommSignal_t comm_sig = nullptr;
    bool use_hw_signal = []() {
        const char *v = std::getenv("INFINI_COMM_SIGNAL_HW");
        return !(v != nullptr && v[0] == '0');
    }();
#endif
    static constexpr int kSamples = 8;
    struct Sample {
        int bucket = 0;
        size_t numel = 0;
        infinirtEvent_t k0 = nullptr;
        infinirtEvent_t k1 = nullptr;
        infinirtEvent_t rel = nullptr;
    };
    std::vector<Sample> samples;
    int taken[2] = {0, 0};
    double submit_us[2] = {0, 0};
    size_t calls[2] = {0, 0};
    size_t last_n[2] = {0, 0};

    void ensure_init() {
        if (inited) {
            return;
        }
        inited = true;
        infinirtGetDevice(&dev_kind, &dev_id);
#ifdef ENABLE_ILUVATAR_API
        int least = 0, greatest = 0;
        if (dev_kind == INFINI_DEVICE_ILUVATAR
            && infinirtIluvatarStreamPriorityRange(&least, &greatest) == INFINI_STATUS_SUCCESS
            && infinirtIluvatarStreamCreateWithPriority(&aux, greatest) == INFINI_STATUS_SUCCESS) {
            // Created high-priority side stream for low-latency completion trigger.
        } else {
            infinirtStreamCreate(&aux);
        }
        if (dev_kind == INFINI_DEVICE_ILUVATAR && use_hw_signal) {
            infinirtIluvatarCommSignalCreate(&comm_sig);
        }
#else
        infinirtStreamCreate(&aux);
#endif
    }

    ~CommGenTimer() {
#ifdef ENABLE_ILUVATAR_API
        if (comm_sig != nullptr) {
            infinirtIluvatarCommSignalDestroy(comm_sig);
            comm_sig = nullptr;
        }
#endif
        if (!enabled || calls[0] + calls[1] == 0) {
            return;
        }
        infinirtSetDevice(dev_kind, dev_id);
        const char *bnames[2] = {"prefill", "decode"};
        double krn_us[2] = {0, 0};
        double wait_us[2] = {0, 0};
        int krn_n[2] = {0, 0};
        int wait_n[2] = {0, 0};
        for (const auto &e : samples) {
            float km = 0.0f;
            float wm = 0.0f;
            const bool k_ok = infinirtEventSynchronize(e.k1) == INFINI_STATUS_SUCCESS
                              && infinirtEventElapsedTime(&km, e.k0, e.k1) == INFINI_STATUS_SUCCESS;
            const bool w_ok = infinirtEventSynchronize(e.rel) == INFINI_STATUS_SUCCESS
                              && infinirtEventElapsedTime(&wm, e.k1, e.rel) == INFINI_STATUS_SUCCESS;
            infinirtEventDestroy(e.k0);
            infinirtEventDestroy(e.k1);
            infinirtEventDestroy(e.rel);
            if (k_ok) {
                krn_us[e.bucket] += static_cast<double>(km) * 1000.0;
                krn_n[e.bucket] += 1;
            }
            if (w_ok) {
                wait_us[e.bucket] += static_cast<double>(wm) * 1000.0;
                wait_n[e.bucket] += 1;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (calls[b] == 0) {
                continue;
            }
            const double n = static_cast<double>(calls[b]);
            std::fprintf(stderr,
                         "METRIC_COMM_GEN %s calls %zu numel %zu submit_avg_us %.3f kernel_samples %d kernel_avg_us %.3f stream_wait_samples %d stream_wait_avg_us %.3f\n",
                         bnames[b],
                         calls[b],
                         last_n[b],
                         submit_us[b] / n,
                         krn_n[b],
                         krn_n[b] ? krn_us[b] / krn_n[b] : 0.0,
                         wait_n[b],
                         wait_n[b] ? wait_us[b] / wait_n[b] : 0.0);
        }
    }
};

CommGenTimer &comm_gen_timer() {
    thread_local CommGenTimer timer;
    return timer;
}

} // namespace

struct PlannedMeta {
    graph::GraphTensor output, input;
    infinicclReduceOp_t op;
    infinicclComm_t communicator;
};

AllReduce::AllReduce(Tensor output, const Tensor &input, infinicclReduceOp_t op, infinicclComm_t communicator) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(output, input);
    INFINICORE_ASSERT(output->is_contiguous() && input->is_contiguous());
    INFINICORE_ASSERT(output->numel() == input->numel());
    planned_meta_ = new PlannedMeta{graph::GraphTensor(output), graph::GraphTensor(input), op, communicator};
}
AllReduce::~AllReduce() {
    if (planned_meta_) {
        PlannedMeta *meta = reinterpret_cast<PlannedMeta *>(planned_meta_);
        delete meta;
    }
}

void AllReduce::run() const {
    PlannedMeta *meta = reinterpret_cast<PlannedMeta *>(planned_meta_);
    auto &ct = comm_gen_timer();
    infinirtStream_t stream = infinicore::context::getStream();
    const size_t numel = meta->input->numel();
    const infiniDtype_t dtype = static_cast<infiniDtype_t>(static_cast<int>(meta->input->dtype()));
    if (!ct.enabled) {
        INFINICORE_CHECK_ERROR(infinicclAllReduce(meta->input->data(),
                                                  meta->output->data(),
                                                  numel,
                                                  dtype,
                                                  meta->op,
                                                  meta->communicator,
                                                  stream));
        return;
    }
    ct.ensure_init();
    const int bucket = numel >= 65536 ? 0 : 1;
    const size_t seen = ct.calls[bucket];
    const bool sample = ct.taken[bucket] < CommGenTimer::kSamples
                        && (seen == 0 || seen == 80 || (seen >= 200 && seen % 200 == 0));
    CommGenTimer::Sample e{};
    if (sample) {
        e.bucket = bucket;
        e.numel = numel;
        infinirtEventCreate(&e.k0);
        infinirtEventCreate(&e.k1);
        infinirtEventCreate(&e.rel);
        infinirtEventRecord(e.k0, stream);
    }
    const auto s0 = std::chrono::steady_clock::now();
    INFINICORE_CHECK_ERROR(infinicclAllReduce(meta->input->data(),
                                              meta->output->data(),
                                              numel,
                                              dtype,
                                              meta->op,
                                              meta->communicator,
                                              stream));
    const auto s1 = std::chrono::steady_clock::now();
    ct.submit_us[bucket] += std::chrono::duration<double, std::micro>(s1 - s0).count();
    ct.calls[bucket] += 1;
    ct.last_n[bucket] = numel;
    if (sample) {
        infinirtEventRecord(e.k1, stream);
#ifdef ENABLE_ILUVATAR_API
        if (ct.comm_sig != nullptr) {
            infinirtIluvatarCommSignalNotifyAndWait(ct.comm_sig, stream, ct.aux);
        } else {
            infinirtStreamWaitEvent(ct.aux, e.k1);
        }
#else
        infinirtStreamWaitEvent(ct.aux, e.k1);
#endif
        infinirtEventRecord(e.rel, ct.aux);
        ct.samples.push_back(e);
        ct.taken[bucket] += 1;
    }
}

void AllReduce::execute(Tensor output, const Tensor &input, infinicclReduceOp_t op, infinicclComm_t communicator) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(AllReduce, output, input, op, communicator);
}

Tensor allreduce(const Tensor &input, infinicclReduceOp_t op, infinicclComm_t communicator) {
    auto output = Tensor::empty(input->shape(), input->dtype(), input->device());
    allreduce_(output, input, op, communicator);
    return output;
}

void allreduce_(Tensor output, const Tensor &input, infinicclReduceOp_t op, infinicclComm_t communicator) {
    AllReduce::execute(output, input, op, communicator);
}
} // namespace infinicore::op::distributed
