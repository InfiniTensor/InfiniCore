#include "../infiniop_impl.hpp"
#include "infinicore/ops/mamba_selective_scan.hpp"

namespace infinicore::op::mamba_selective_scan_impl::infiniop {
INFINIOP_CACHABLE_DESCRIPTOR(Descriptor, MambaSelectiveScan, 100);
struct PlannedMeta {
    std::shared_ptr<Descriptor> descriptor;
    graph::GraphTensor workspace, out, x, dt, b, c, a_log, d, gate, dt_bias, state;
    std::optional<graph::GraphTensor> cu_seqlens;
    std::optional<graph::GraphTensor> initial_state_indices;
    std::optional<graph::GraphTensor> final_state_indices;
};
void *plan(Tensor out, const Tensor &x, const Tensor &dt, const Tensor &b, const Tensor &c, const Tensor &a_log, const Tensor &d, const Tensor &gate, const Tensor &dt_bias, Tensor state,
           std::optional<Tensor> cu_seqlens,
           std::optional<Tensor> initial_state_indices,
           std::optional<Tensor> final_state_indices) {
    size_t seed = hash_combine(out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices);
    INFINIOP_CACHABLE_DESCRIPTOR_GET_OR_CREATE(
        Descriptor, descriptor, MambaSelectiveScan, seed,
        out->desc(), x->desc(), dt->desc(), b->desc(), c->desc(), a_log->desc(), d->desc(), gate->desc(), dt_bias->desc(), state->desc(),
        cu_seqlens.has_value() ? cu_seqlens.value()->desc() : nullptr,
        initial_state_indices.has_value() ? initial_state_indices.value()->desc() : nullptr,
        final_state_indices.has_value() ? final_state_indices.value()->desc() : nullptr);
    INFINIOP_WORKSPACE_TENSOR(workspace, MambaSelectiveScan, descriptor);
    return new PlannedMeta{
        descriptor,
        graph::GraphTensor(workspace), graph::GraphTensor(out), graph::GraphTensor(x), graph::GraphTensor(dt),
        graph::GraphTensor(b), graph::GraphTensor(c), graph::GraphTensor(a_log), graph::GraphTensor(d),
        graph::GraphTensor(gate), graph::GraphTensor(dt_bias), graph::GraphTensor(state),
        cu_seqlens.has_value() ? std::optional<graph::GraphTensor>(graph::GraphTensor(cu_seqlens.value())) : std::nullopt,
        initial_state_indices.has_value() ? std::optional<graph::GraphTensor>(graph::GraphTensor(initial_state_indices.value())) : std::nullopt,
        final_state_indices.has_value() ? std::optional<graph::GraphTensor>(graph::GraphTensor(final_state_indices.value())) : std::nullopt};
}
void run(void *planned_meta) {
    auto p = reinterpret_cast<PlannedMeta *>(planned_meta);
    INFINICORE_CHECK_ERROR(infiniopMambaSelectiveScan(
        p->descriptor->desc, p->workspace->data(), p->workspace->numel(),
        p->out->data(), p->x->data(), p->dt->data(), p->b->data(), p->c->data(),
        p->a_log->data(), p->d->data(), p->gate->data(), p->dt_bias->data(), p->state->data(),
        p->cu_seqlens.has_value() ? p->cu_seqlens.value()->data() : nullptr,
        p->initial_state_indices.has_value() ? p->initial_state_indices.value()->data() : nullptr,
        p->final_state_indices.has_value() ? p->final_state_indices.value()->data() : nullptr,
        context::getStream()));
}
void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}
INFINICORE_GRAPH_OP_REGISTER_ALLDEVICE(MambaSelectiveScan, &plan, &run, &cleanup);
} // namespace infinicore::op::mamba_selective_scan_impl::infiniop
