#include "infinicore/ops/mamba_selective_scan.hpp"
#include "../../utils.hpp"

namespace infinicore::op {
INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(MambaSelectiveScan);

MambaSelectiveScan::MambaSelectiveScan(Tensor out, const Tensor &x, const Tensor &dt,
                                       const Tensor &b, const Tensor &c, const Tensor &a_log,
                                       const Tensor &d, const Tensor &gate, const Tensor &dt_bias,
                                       Tensor state,
                                       std::optional<Tensor> cu_seqlens,
                                       std::optional<Tensor> initial_state_indices,
                                       std::optional<Tensor> final_state_indices) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, x, dt, b, c, a_log, d, gate, dt_bias, state);
    if (cu_seqlens.has_value()) {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, cu_seqlens.value());
    }
    if (initial_state_indices.has_value()) {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, initial_state_indices.value());
    }
    if (final_state_indices.has_value()) {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, final_state_indices.value());
    }
    INFINICORE_GRAPH_OP_DISPATCH(out->device().getType(), out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices);
}
void MambaSelectiveScan::execute(Tensor out, const Tensor &x, const Tensor &dt,
                                 const Tensor &b, const Tensor &c, const Tensor &a_log,
                                 const Tensor &d, const Tensor &gate, const Tensor &dt_bias,
                                 Tensor state,
                                 std::optional<Tensor> cu_seqlens,
                                 std::optional<Tensor> initial_state_indices,
                                 std::optional<Tensor> final_state_indices) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(MambaSelectiveScan, out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices);
}
Tensor mamba_selective_scan(const Tensor &x, const Tensor &dt, const Tensor &b, const Tensor &c, const Tensor &a_log, const Tensor &d, const Tensor &gate, const Tensor &dt_bias, Tensor state,
                            std::optional<Tensor> cu_seqlens,
                            std::optional<Tensor> initial_state_indices,
                            std::optional<Tensor> final_state_indices) {
    auto output = Tensor::empty(x->shape(), x->dtype(), x->device());
    mamba_selective_scan_(output, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices);
    return output;
}
void mamba_selective_scan_(Tensor out, const Tensor &x, const Tensor &dt, const Tensor &b, const Tensor &c, const Tensor &a_log, const Tensor &d, const Tensor &gate, const Tensor &dt_bias, Tensor state,
                           std::optional<Tensor> cu_seqlens,
                           std::optional<Tensor> initial_state_indices,
                           std::optional<Tensor> final_state_indices) {
    MambaSelectiveScan::execute(out, x, dt, b, c, a_log, d, gate, dt_bias, state, cu_seqlens, initial_state_indices, final_state_indices);
}
} // namespace infinicore::op
