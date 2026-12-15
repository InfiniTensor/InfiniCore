#if defined(ENABLE_ILUVATAR_FLASH_ATTN)
#include "infinicore/ops/mha_varlen.hpp"

#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#include <ATen/ops/scaled_dot_product_attention.h>
#include <infiniop/ops/flash_attn.h>

#include <vector>

#include <stdexcept>

namespace infinicore::op::mha_varlen_impl::flashattn {

struct PlannedMeta {
    graph::GraphTensor out, q, k, v, cum_seqlens_q, cum_seqlens_k;
    std::optional<graph::GraphTensor> block_table;
    int max_seqlen_q, max_seqlen_k;
    std::optional<graph::GraphTensor> alibi_slopes;
    float scale;
};

void *plan(Tensor out,
           const Tensor &q,
           const Tensor &k,
           const Tensor &v,
           const Tensor &cum_seqlens_q,
           const Tensor &cum_seqlens_k,
           std::optional<Tensor> block_table,
           int max_seqlen_q,
           int max_seqlen_k,
           std::optional<Tensor> alibi_slopes,
           float scale) {

    return new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(q),
        graph::GraphTensor(k),
        graph::GraphTensor(v),
        graph::GraphTensor(cum_seqlens_q),
        graph::GraphTensor(cum_seqlens_k),
        block_table ? std::optional<graph::GraphTensor>(graph::GraphTensor(*block_table)) : std::nullopt,
        max_seqlen_q,
        max_seqlen_k,
        alibi_slopes ? std::optional<graph::GraphTensor>(graph::GraphTensor(*alibi_slopes)) : std::nullopt,
        scale};
}

void run(void *planned_meta) {
    infinicore::adaptor::set_aten_stream_to_infinicore();
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);

    auto q = infinicore::adaptor::to_aten_tensor(p->q);
    auto k = infinicore::adaptor::to_aten_tensor(p->k);
    auto v = infinicore::adaptor::to_aten_tensor(p->v);

    const bool out_need_copy_back = !p->out->is_contiguous();
    Tensor out_work_ic = out_need_copy_back ? p->out->contiguous() : Tensor(p->out);
    auto out_work = infinicore::adaptor::to_aten_tensor(out_work_ic);

    auto cu_seqlens_q = infinicore::adaptor::to_aten_tensor(p->cum_seqlens_q);
    auto cu_seqlens_kv = infinicore::adaptor::to_aten_tensor(p->cum_seqlens_k);

    const bool dense_sdpa = !p->block_table.has_value()
                         && !p->alibi_slopes.has_value()
                         && q.dim() == 3 && k.dim() == 3 && v.dim() == 3
                         && p->max_seqlen_q > 0 && p->max_seqlen_k > 0
                         && p->max_seqlen_q == p->max_seqlen_k
                         && cu_seqlens_q.dim() == 1
                         && cu_seqlens_q.size(0) == cu_seqlens_kv.size(0)
                         && q.size(0) == (cu_seqlens_q.size(0) - 1) * p->max_seqlen_q
                         && k.size(0) == (cu_seqlens_kv.size(0) - 1) * p->max_seqlen_k
                         && ((q.size(2) > 256) || (v.size(2) != q.size(2)));
    if (dense_sdpa) {
        const int64_t batch_size = cu_seqlens_q.size(0) - 1;
        const int64_t seqlen = p->max_seqlen_q;
        const int64_t num_heads = q.size(1);
        const int64_t num_kv_heads = k.size(1);
        const int64_t head_dim = q.size(2);
        const int64_t value_dim = v.size(2);
        auto q_4d = q.reshape({batch_size, seqlen, num_heads, head_dim}).permute({0, 2, 1, 3});
        auto k_4d = k.reshape({batch_size, seqlen, num_kv_heads, head_dim}).permute({0, 2, 1, 3});
        auto v_4d = v.reshape({batch_size, seqlen, num_kv_heads, value_dim}).permute({0, 2, 1, 3});
        if (num_heads != num_kv_heads) {
            if (num_heads % num_kv_heads != 0) {
                throw std::runtime_error("mha_varlen dense SDPA fallback requires num_heads to be divisible by num_kv_heads");
            }
            const int64_t groups = num_heads / num_kv_heads;
            k_4d = k_4d.unsqueeze(2).expand({batch_size, num_kv_heads, groups, seqlen, head_dim}).reshape({batch_size, num_heads, seqlen, head_dim});
            v_4d = v_4d.unsqueeze(2).expand({batch_size, num_kv_heads, groups, seqlen, value_dim}).reshape({batch_size, num_heads, seqlen, value_dim});
        }
        auto result = at::scaled_dot_product_attention(
            q_4d,
            k_4d,
            v_4d,
            std::nullopt,
            0.0,
            true,
            std::optional<double>(static_cast<double>(p->scale)));
        out_work.copy_(result.permute({0, 2, 1, 3}).reshape({q.size(0), num_heads, value_dim}));
        if (out_need_copy_back) {
            p->out->copy_from(out_work_ic);
        }
        return;
    }

    if (p->alibi_slopes.has_value()) {
        throw std::runtime_error("Iluvatar MHA VarLen does not support alibi_slopes");
    }
    if (!p->block_table.has_value() || k.dim() != 4 || v.dim() != 4 || q.dim() != 3) {
        throw std::runtime_error("Iluvatar native flash attention expects packed queries and a paged KV cache");
    }

    auto q_pages = q.contiguous();
    auto k_pages = k.contiguous();
    auto v_pages = v.contiguous();
    auto out_pages = out_work.contiguous();
    auto table = infinicore::adaptor::to_aten_tensor(*p->block_table).contiguous();
    auto cu_q_cpu = cu_seqlens_q.to(at::kCPU).contiguous();
    auto cu_k_cpu = cu_seqlens_kv.to(at::kCPU).contiguous();
    if (cu_q_cpu.scalar_type() != at::kInt || cu_k_cpu.scalar_type() != at::kInt || table.scalar_type() != at::kInt) {
        throw std::runtime_error("Iluvatar MHA VarLen expects int32 offsets and block_table");
    }
    const int batch = static_cast<int>(cu_q_cpu.size(0)) - 1;
    const int total_q = static_cast<int>(q_pages.size(0));
    const int32_t *cu_q = cu_q_cpu.data_ptr<int32_t>();
    const int32_t *cu_k = cu_k_cpu.data_ptr<int32_t>();
    std::vector<int32_t> req_of(static_cast<size_t>(total_q));
    std::vector<int32_t> kv_limit(static_cast<size_t>(total_q));
    for (int request = 0; request < batch; ++request) {
        const int q_begin = cu_q[request];
        const int q_end = cu_q[request + 1];
        const int q_len = q_end - q_begin;
        const int kv_len = cu_k[request + 1] - cu_k[request];
        for (int local = 0; local < q_len; ++local) {
            const int row = q_begin + local;
            if (row < 0 || row >= total_q) {
                throw std::runtime_error("Iluvatar MHA VarLen query offset is outside the packed queries");
            }
            req_of[static_cast<size_t>(row)] = request;
            kv_limit[static_cast<size_t>(row)] = kv_len - q_len + local + 1;
        }
    }
    const int dtype_bf16 = q_pages.scalar_type() == at::kBFloat16 ? 1 : 0;
    const infiniStatus_t status = infiniopIluvatarFlashAttnPaged(
        out_pages.data_ptr(),
        q_pages.data_ptr(),
        k_pages.data_ptr(),
        v_pages.data_ptr(),
        table.data_ptr<int32_t>(),
        req_of.data(),
        kv_limit.data(),
        total_q,
        static_cast<int>(q_pages.size(1)),
        static_cast<int>(k_pages.size(2)),
        static_cast<int>(q_pages.size(2)),
        static_cast<int>(table.size(1)),
        static_cast<int>(k_pages.size(1)),
        static_cast<int>(k_pages.size(0)),
        p->scale,
        dtype_bf16,
        infinicore::context::getStream());
    if (status != INFINI_STATUS_SUCCESS) {
        throw std::runtime_error("Iluvatar native flash attention failed");
    }
    if (!out_work.is_contiguous()) {
        out_work.copy_(out_pages);
    }

    if (out_need_copy_back) {
        p->out->copy_from(out_work_ic);
    }
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

INFINICORE_GRAPH_OP_REGISTER_ALLDEVICE(MultiheadAttentionVarlen, &plan, &run, &cleanup);

} // namespace infinicore::op::mha_varlen_impl::flashattn
#endif
