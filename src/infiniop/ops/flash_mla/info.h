#ifndef __FLASH_MLA_INFO_H__
#define __FLASH_MLA_INFO_H__

#include "../../../utils.h"
#include "../../../utils/check.h"
#include "../../../utils/result.hpp"
#include "../../tensor.h"

namespace op::flash_mla {

class FlashMlaInfo {
    FlashMlaInfo() = default;

public:
    int tokens{0};
    int heads{0};
    int dim{0};
    int key_rows{0};
    infiniDtype_t dtype{INFINI_DTYPE_BF16};

    static utils::Result<FlashMlaInfo> create(infiniopTensorDescriptor_t out_desc,
                                              infiniopTensorDescriptor_t query_desc,
                                              infiniopTensorDescriptor_t key_desc,
                                              infiniopTensorDescriptor_t sink_desc) {
        CHECK_OR_RETURN(out_desc->ndim() == 3 && query_desc->ndim() == 3 && key_desc->ndim() == 2 && sink_desc->ndim() == 1,
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_DTYPE(out_desc->dtype(), INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
        CHECK_DTYPE(query_desc->dtype(), INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
        CHECK_DTYPE(key_desc->dtype(), INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
        CHECK_DTYPE(sink_desc->dtype(), INFINI_DTYPE_F32);
        CHECK_OR_RETURN(out_desc->dtype() == query_desc->dtype() && out_desc->dtype() == key_desc->dtype(),
                        INFINI_STATUS_BAD_TENSOR_DTYPE);
        CHECK_OR_RETURN(out_desc->isContiguous() && query_desc->isContiguous() && key_desc->isContiguous() && sink_desc->isContiguous(),
                        INFINI_STATUS_BAD_TENSOR_STRIDES);

        FlashMlaInfo info;
        info.tokens = static_cast<int>(query_desc->dim(0));
        info.heads = static_cast<int>(query_desc->dim(1));
        info.dim = static_cast<int>(query_desc->dim(2));
        info.key_rows = static_cast<int>(key_desc->dim(0));
        info.dtype = query_desc->dtype();
        CHECK_OR_RETURN(out_desc->dim(0) == static_cast<size_t>(info.tokens) && out_desc->dim(1) == static_cast<size_t>(info.heads) && out_desc->dim(2) == static_cast<size_t>(info.dim),
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(key_desc->dim(1) == static_cast<size_t>(info.dim) && sink_desc->dim(0) == static_cast<size_t>(info.heads),
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(info.dim > 0 && info.dim <= 1024 && info.dim % 128 == 0,
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        return utils::Result<FlashMlaInfo>(info);
    }
};

} // namespace op::flash_mla

#endif // __FLASH_MLA_INFO_H__
