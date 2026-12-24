#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "infinicore/ops/mamba_selective_scan.hpp"

namespace py = pybind11;

namespace infinicore::ops {

inline void bind_mamba_selective_scan(py::module &m) {
    m.def("mamba_selective_scan",
          &op::mamba_selective_scan,
          py::arg("x"),
          py::arg("dt"),
          py::arg("b"),
          py::arg("c"),
          py::arg("a_log"),
          py::arg("d"),
          py::arg("gate"),
          py::arg("dt_bias"),
          py::arg("state"),
          py::arg("cu_seqlens") = std::nullopt,
          py::arg("initial_state_indices") = std::nullopt,
          py::arg("final_state_indices") = std::nullopt,
          R"doc(Mamba selective scan. Returns out and updates state in-place.

Shapes:
  x, dt, gate, out: [batch, seq_len, intermediate] (or [1, total_tokens, intermediate] with cu_seqlens)
  b, c: [batch, seq_len, state_size] (or [1, total_tokens, state_size] with cu_seqlens)
  a_log: [intermediate, state_size]
  d, dt_bias: [intermediate]
  state: [pool_size, intermediate, state_size], float32
  cu_seqlens: optional [num_requests + 1], int32/int64
  initial_state_indices, final_state_indices: optional [num_requests], int32/int64
)doc");
}

} // namespace infinicore::ops
