#ifndef __MAMBA_SELECTIVE_SCAN_INFO_H__
#define __MAMBA_SELECTIVE_SCAN_INFO_H__

#include "../../../utils.h"
#include "../../tensor.h"
#include <cstddef>

namespace op::mamba_selective_scan {

class MambaSelectiveScanInfo {
    MambaSelectiveScanInfo() = default;

public:
    infiniDtype_t dtype;
    infiniDtype_t cu_seqlens_dtype;
    infiniDtype_t initial_state_indices_dtype;
    infiniDtype_t final_state_indices_dtype;

    bool has_cu_seqlens;
    bool has_initial_state_indices;
    bool has_final_state_indices;
    bool indexed_state_pool;

    size_t batch;
    size_t seq_len;
    size_t intermediate;
    size_t state_size;
    size_t request_count;
    size_t total_tokens;
    size_t pool_size;

    ptrdiff_t out_s0, out_s1;
    ptrdiff_t x_s0, x_s1;
    ptrdiff_t dt_s0, dt_s1;
    ptrdiff_t b_s0, b_s1;
    ptrdiff_t c_s0, c_s1;
    ptrdiff_t gate_s0, gate_s1;
    ptrdiff_t state_s0, state_s1;

    static utils::Result<MambaSelectiveScanInfo> create(
        infiniopTensorDescriptor_t out_desc,
        infiniopTensorDescriptor_t x_desc,
        infiniopTensorDescriptor_t dt_desc,
        infiniopTensorDescriptor_t b_desc,
        infiniopTensorDescriptor_t c_desc,
        infiniopTensorDescriptor_t a_log_desc,
        infiniopTensorDescriptor_t d_desc,
        infiniopTensorDescriptor_t gate_desc,
        infiniopTensorDescriptor_t dt_bias_desc,
        infiniopTensorDescriptor_t state_desc,
        infiniopTensorDescriptor_t cu_seqlens_desc,
        infiniopTensorDescriptor_t initial_state_indices_desc,
        infiniopTensorDescriptor_t final_state_indices_desc) {
        if (out_desc == nullptr || x_desc == nullptr || dt_desc == nullptr || b_desc == nullptr || c_desc == nullptr || a_log_desc == nullptr || d_desc == nullptr || gate_desc == nullptr || dt_bias_desc == nullptr || state_desc == nullptr) {
            return INFINI_STATUS_NULL_POINTER;
        }
        auto dtype = x_desc->dtype();
        if (dtype != INFINI_DTYPE_F16 && dtype != INFINI_DTYPE_BF16 && dtype != INFINI_DTYPE_F32) {
            return INFINI_STATUS_BAD_TENSOR_DTYPE;
        }
        if (out_desc->dtype() != dtype || dt_desc->dtype() != dtype || b_desc->dtype() != dtype || c_desc->dtype() != dtype || gate_desc->dtype() != dtype) {
            return INFINI_STATUS_BAD_TENSOR_DTYPE;
        }
        if (a_log_desc->dtype() != dtype || d_desc->dtype() != dtype || dt_bias_desc->dtype() != dtype || state_desc->dtype() != INFINI_DTYPE_F32) {
            return INFINI_STATUS_BAD_TENSOR_DTYPE;
        }
        if (out_desc->ndim() != 3 || x_desc->ndim() != 3 || dt_desc->ndim() != 3 || b_desc->ndim() != 3 || c_desc->ndim() != 3 || a_log_desc->ndim() != 2 || d_desc->ndim() != 1 || gate_desc->ndim() != 3 || dt_bias_desc->ndim() != 1 || state_desc->ndim() != 3) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        auto xs = x_desc->shape();
        if (out_desc->shape() != xs || dt_desc->shape() != xs || gate_desc->shape() != xs) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        size_t batch = xs[0], seq_len = xs[1], intermediate = xs[2];
        auto bs = b_desc->shape();
        if (c_desc->shape() != bs || bs[0] != batch || bs[1] != seq_len) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        size_t state_size = bs[2];
        if (a_log_desc->shape()[0] != intermediate || a_log_desc->shape()[1] != state_size) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        if (d_desc->shape()[0] != intermediate || dt_bias_desc->shape()[0] != intermediate) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        const bool has_cu = cu_seqlens_desc != nullptr;
        const bool has_init_idx = initial_state_indices_desc != nullptr;
        const bool has_final_idx = final_state_indices_desc != nullptr;
        const bool indexed_pool = has_init_idx || has_final_idx;

        size_t request_count = batch;
        size_t total_tokens = batch * seq_len;
        infiniDtype_t cu_dtype = INFINI_DTYPE_INVALID;
        if (has_cu) {
            if (cu_seqlens_desc->ndim() != 1 || cu_seqlens_desc->shape()[0] < 2) {
                return INFINI_STATUS_BAD_TENSOR_SHAPE;
            }
            cu_dtype = cu_seqlens_desc->dtype();
            if (cu_dtype != INFINI_DTYPE_I32 && cu_dtype != INFINI_DTYPE_I64) {
                return INFINI_STATUS_BAD_TENSOR_DTYPE;
            }
            if (batch != 1) {
                return INFINI_STATUS_BAD_TENSOR_SHAPE;
            }
            request_count = cu_seqlens_desc->shape()[0] - 1;
            total_tokens = seq_len;
        }

        auto ss = state_desc->shape();
        if (ss[1] != intermediate || ss[2] != state_size) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        size_t pool_size = ss[0];
        if (!indexed_pool && pool_size < request_count) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }

        infiniDtype_t init_dtype = INFINI_DTYPE_INVALID;
        infiniDtype_t final_dtype = INFINI_DTYPE_INVALID;
        if (has_init_idx) {
            if (initial_state_indices_desc->ndim() != 1 || initial_state_indices_desc->shape()[0] != request_count) {
                return INFINI_STATUS_BAD_TENSOR_SHAPE;
            }
            init_dtype = initial_state_indices_desc->dtype();
            if (init_dtype != INFINI_DTYPE_I32 && init_dtype != INFINI_DTYPE_I64) {
                return INFINI_STATUS_BAD_TENSOR_DTYPE;
            }
        }
        if (has_final_idx) {
            if (final_state_indices_desc->ndim() != 1 || final_state_indices_desc->shape()[0] != request_count) {
                return INFINI_STATUS_BAD_TENSOR_SHAPE;
            }
            final_dtype = final_state_indices_desc->dtype();
            if (final_dtype != INFINI_DTYPE_I32 && final_dtype != INFINI_DTYPE_I64) {
                return INFINI_STATUS_BAD_TENSOR_DTYPE;
            }
        }

        if (out_desc->strides()[2] != 1 || x_desc->strides()[2] != 1 || dt_desc->strides()[2] != 1 || b_desc->strides()[2] != 1 || c_desc->strides()[2] != 1 || gate_desc->strides()[2] != 1 || a_log_desc->strides()[1] != 1 || state_desc->strides()[2] != 1) {
            return INFINI_STATUS_BAD_TENSOR_STRIDES;
        }

        MambaSelectiveScanInfo info;
        info.dtype = dtype;
        info.cu_seqlens_dtype = cu_dtype;
        info.initial_state_indices_dtype = init_dtype;
        info.final_state_indices_dtype = final_dtype;
        info.has_cu_seqlens = has_cu;
        info.has_initial_state_indices = has_init_idx;
        info.has_final_state_indices = has_final_idx;
        info.indexed_state_pool = indexed_pool;
        info.batch = batch;
        info.seq_len = seq_len;
        info.intermediate = intermediate;
        info.state_size = state_size;
        info.request_count = request_count;
        info.total_tokens = total_tokens;
        info.pool_size = pool_size;
        info.out_s0 = out_desc->strides()[0];
        info.out_s1 = out_desc->strides()[1];
        info.x_s0 = x_desc->strides()[0];
        info.x_s1 = x_desc->strides()[1];
        info.dt_s0 = dt_desc->strides()[0];
        info.dt_s1 = dt_desc->strides()[1];
        info.b_s0 = b_desc->strides()[0];
        info.b_s1 = b_desc->strides()[1];
        info.c_s0 = c_desc->strides()[0];
        info.c_s1 = c_desc->strides()[1];
        info.gate_s0 = gate_desc->strides()[0];
        info.gate_s1 = gate_desc->strides()[1];
        info.state_s0 = state_desc->strides()[0];
        info.state_s1 = state_desc->strides()[1];
        return utils::Result<MambaSelectiveScanInfo>(info);
    }
};

} // namespace op::mamba_selective_scan
#endif
