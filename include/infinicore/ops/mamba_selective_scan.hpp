#pragma once

#include "../device.hpp"
#include "../graph/graph.hpp"
#include "common/op.hpp"
#include <optional>

namespace infinicore::op {

INFINICORE_GRAPH_OP_CLASS(
    MambaSelectiveScan,
    Tensor,
    const Tensor &,
    const Tensor &,
    const Tensor &,
    const Tensor &,
    const Tensor &,
    const Tensor &,
    const Tensor &,
    const Tensor &,
    Tensor,
    std::optional<Tensor>,
    std::optional<Tensor>,
    std::optional<Tensor>);

Tensor mamba_selective_scan(const Tensor &x,
                            const Tensor &dt,
                            const Tensor &b,
                            const Tensor &c,
                            const Tensor &a_log,
                            const Tensor &d,
                            const Tensor &gate,
                            const Tensor &dt_bias,
                            Tensor state,
                            std::optional<Tensor> cu_seqlens = std::nullopt,
                            std::optional<Tensor> initial_state_indices = std::nullopt,
                            std::optional<Tensor> final_state_indices = std::nullopt);

void mamba_selective_scan_(Tensor out,
                           const Tensor &x,
                           const Tensor &dt,
                           const Tensor &b,
                           const Tensor &c,
                           const Tensor &a_log,
                           const Tensor &d,
                           const Tensor &gate,
                           const Tensor &dt_bias,
                           Tensor state,
                           std::optional<Tensor> cu_seqlens = std::nullopt,
                           std::optional<Tensor> initial_state_indices = std::nullopt,
                           std::optional<Tensor> final_state_indices = std::nullopt);

} // namespace infinicore::op
