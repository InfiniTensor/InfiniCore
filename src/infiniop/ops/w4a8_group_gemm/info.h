#ifndef __W4A8_GROUP_GEMM_INFO_H__
#define __W4A8_GROUP_GEMM_INFO_H__

#include "../../../utils.h"
#include "../../../utils/check.h"
#include "../../../utils/result.hpp"
#include "../../tensor.h"

#include <climits>
#include <utility>

namespace op::w4a8_group_gemm {

class W4A8GroupGemmInfo {
    W4A8GroupGemmInfo() = default;

public:
    int m, n, k, k_packed, experts;
    infiniDtype_t out_dtype;

    static utils::Result<W4A8GroupGemmInfo> create(infiniopTensorDescriptor_t out_desc,
                                                   infiniopTensorDescriptor_t input_desc,
                                                   infiniopTensorDescriptor_t weight_desc,
                                                   infiniopTensorDescriptor_t input_scale_desc,
                                                   infiniopTensorDescriptor_t weight_scale_desc) {
        CHECK_OR_RETURN(out_desc->ndim() == 2 && input_desc->ndim() == 2 && weight_desc->ndim() == 3 && input_scale_desc->ndim() == 2 && weight_scale_desc->ndim() == 3,
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_DTYPE(out_desc->dtype(), INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
        CHECK_DTYPE(input_desc->dtype(), INFINI_DTYPE_I8);
        CHECK_DTYPE(weight_desc->dtype(), INFINI_DTYPE_I8);
        CHECK_DTYPE(input_scale_desc->dtype(), INFINI_DTYPE_F32);
        CHECK_DTYPE(weight_scale_desc->dtype(), INFINI_DTYPE_F32);
        CHECK_OR_RETURN(out_desc->isContiguous() && input_desc->isContiguous() && weight_desc->isContiguous() && input_scale_desc->isContiguous() && weight_scale_desc->isContiguous(),
                        INFINI_STATUS_BAD_TENSOR_STRIDES);

        const size_t m = out_desc->dim(0);
        const size_t n = weight_desc->dim(1);
        const size_t k_packed = weight_desc->dim(2);
        const size_t experts = weight_desc->dim(0);
        CHECK_OR_RETURN(m == input_desc->dim(0) && n == out_desc->dim(1) && input_desc->dim(1) == k_packed * 2,
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(k_packed % 16 == 0 && k_packed > 0, INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(input_scale_desc->dim(0) == m && input_scale_desc->dim(1) == 1, INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(weight_scale_desc->dim(0) == experts && weight_scale_desc->dim(1) == n && weight_scale_desc->dim(2) == 1,
                        INFINI_STATUS_BAD_TENSOR_SHAPE);
        CHECK_OR_RETURN(m <= static_cast<size_t>(INT_MAX) && n <= static_cast<size_t>(INT_MAX) && k_packed <= static_cast<size_t>(INT_MAX) && experts <= static_cast<size_t>(INT_MAX),
                        INFINI_STATUS_BAD_TENSOR_SHAPE);

        W4A8GroupGemmInfo info;
        info.m = static_cast<int>(m);
        info.n = static_cast<int>(n);
        info.k_packed = static_cast<int>(k_packed);
        info.k = static_cast<int>(k_packed * 2);
        info.experts = static_cast<int>(experts);
        info.out_dtype = out_desc->dtype();
        return utils::Result<W4A8GroupGemmInfo>(std::move(info));
    }
};

} // namespace op::w4a8_group_gemm

#endif // __W4A8_GROUP_GEMM_INFO_H__
