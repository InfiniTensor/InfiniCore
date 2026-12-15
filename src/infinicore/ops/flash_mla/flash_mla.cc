#include "infinicore/ops/flash_mla.hpp"

#include "../../utils.hpp"

#include <stdexcept>
#include <string>

#ifdef ENABLE_ILUVATAR_API
#include "infinicore/context/context.hpp"
#include <infiniop/ops/flash_mla.h>
#endif

namespace infinicore::op {

void flash_mla_(Tensor out,
                const Tensor &query,
                const Tensor &key,
                const Tensor &sink,
                float scale,
                const std::vector<int32_t> &starts,
                const std::vector<int32_t> &lens) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, query, key, sink);
    if (out->ndim() != 3 || query->ndim() != 3 || key->ndim() != 2 || sink->ndim() != 1) {
        throw std::runtime_error("flash_mla expects query/out [tokens, heads, dim], key [rows, dim], sink [heads]");
    }
    if (starts.size() != query->size(0) || lens.size() != query->size(0)) {
        throw std::runtime_error("flash_mla starts and lens must have one entry per token");
    }
#ifdef ENABLE_ILUVATAR_API
    if (out->device().getType() == infinicore::Device::Type::ILUVATAR) {
        infiniopFlashMlaDescriptor_t desc = nullptr;
        INFINICORE_CHECK_ERROR(infiniopCreateFlashMlaDescriptor(
            infinicore::context::getInfiniopHandle(out->device()),
            &desc,
            out->desc(),
            query->desc(),
            key->desc(),
            sink->desc()));
        const infiniStatus_t status = infiniopFlashMla(
            desc,
            out->data(),
            query->data(),
            key->data(),
            sink->data(),
            scale,
            starts.data(),
            lens.data(),
            infinicore::context::getStream());
        infiniopDestroyFlashMlaDescriptor(desc);
        if (status != INFINI_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("infiniopFlashMla failed: ") + infini_status_string(status));
        }
        return;
    }
#endif
    throw std::runtime_error("flash_mla is implemented for Iluvatar");
}

} // namespace infinicore::op
