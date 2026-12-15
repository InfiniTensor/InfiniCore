#pragma once

#include "../tensor.hpp"

#include <cstdint>
#include <vector>

namespace infinicore::op {

// Online-softmax attention. `starts` and `lens` select packed key rows per token.
void flash_mla_(Tensor out,
                const Tensor &query,
                const Tensor &key,
                const Tensor &sink,
                float scale,
                const std::vector<int32_t> &starts,
                const std::vector<int32_t> &lens);

} // namespace infinicore::op
