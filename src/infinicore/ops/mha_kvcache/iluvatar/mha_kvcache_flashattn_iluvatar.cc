#if defined(ENABLE_ILUVATAR_FLASH_ATTN)
#include "infinicore/ops/mha_kvcache.hpp"

#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/context/context.hpp"

#include <infiniop/ops/flash_attn.h>

#include <stdexcept>
#include <vector>

namespace infinicore::op::mha_kvcache_impl::flashattn {

struct PlannedMeta {
    graph::GraphTensor out, q, k_cache, v_cache, seqlens_k, block_table;
    std::optional<graph::GraphTensor> alibi_slopes;
    float scale;
};

void *plan(Tensor out,
           const Tensor &q,
           const Tensor &k_cache,
           const Tensor &v_cache,
           const Tensor &seqlens_k,
           const Tensor &block_table,
           std::optional<Tensor> alibi_slopes,
           float scale) {
    return new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(q),
        graph::GraphTensor(k_cache),
        graph::GraphTensor(v_cache),
        graph::GraphTensor(seqlens_k),
        graph::GraphTensor(block_table),
        alibi_slopes ? std::optional<graph::GraphTensor>(graph::GraphTensor(*alibi_slopes)) : std::nullopt,
        scale};
}

void run(void *planned_meta) {
    infinicore::adaptor::set_aten_stream_to_infinicore();
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);

    // Paged KV caches must be contiguous for flash-attn; avoid extra copies for q/metadata when already dense.
    const bool out_need_copy_back = !p->out->is_contiguous();
    Tensor out_work = out_need_copy_back ? p->out->contiguous() : Tensor(p->out);
    auto out_tensor = infinicore::adaptor::to_aten_tensor(out_work);
    auto q = infinicore::adaptor::to_aten_tensor(p->q);
    auto k_cache = infinicore::adaptor::to_aten_tensor(p->k_cache);
    auto v_cache = infinicore::adaptor::to_aten_tensor(p->v_cache);
    auto alibi_slopes = p->alibi_slopes
                          ? std::optional<at::Tensor>(infinicore::adaptor::to_aten_tensor(*p->alibi_slopes))
                          : std::nullopt;

    if (alibi_slopes.has_value()) {
        throw std::runtime_error("Iluvatar MHA KVCache does not support alibi_slopes");
    }

    auto seqused_k = infinicore::adaptor::to_aten_tensor(p->seqlens_k);
    auto block_table_const = infinicore::adaptor::to_aten_tensor(p->block_table);

    if (q.dim() != 4 || q.size(1) != 1 || k_cache.dim() != 4 || v_cache.dim() != 4) {
        throw std::runtime_error("Iluvatar MHA KVCache expects q [batch, 1, heads, head_size] and paged KV");
    }
    auto q_fwd = q.squeeze(1).contiguous();
    auto out_fwd = out_tensor.squeeze(1).contiguous();
    auto k_pages = k_cache.contiguous();
    auto v_pages = v_cache.contiguous();
    auto table = block_table_const.contiguous();
    auto seq_cpu = seqused_k.to(at::kCPU).contiguous();
    if (seq_cpu.scalar_type() != at::kInt || table.scalar_type() != at::kInt) {
        throw std::runtime_error("Iluvatar MHA KVCache expects int32 seqlens and block_table");
    }

    const int batch = static_cast<int>(q_fwd.size(0));
    const int num_heads = static_cast<int>(q_fwd.size(1));
    const int head_dim = static_cast<int>(q_fwd.size(2));
    const int num_kv_heads = static_cast<int>(k_pages.size(2));
    std::vector<int32_t> req_of(static_cast<size_t>(batch));
    std::vector<int32_t> kv_limit(static_cast<size_t>(batch));
    const int32_t *seq = seq_cpu.data_ptr<int32_t>();
    for (int row = 0; row < batch; ++row) {
        req_of[static_cast<size_t>(row)] = row;
        kv_limit[static_cast<size_t>(row)] = seq[row];
    }
    const int dtype_bf16 = q_fwd.scalar_type() == at::kBFloat16 ? 1 : 0;
    const infiniStatus_t status = infiniopIluvatarFlashAttnPaged(
        out_fwd.data_ptr(),
        q_fwd.data_ptr(),
        k_pages.data_ptr(),
        v_pages.data_ptr(),
        table.data_ptr<int32_t>(),
        req_of.data(),
        kv_limit.data(),
        batch,
        num_heads,
        num_kv_heads,
        head_dim,
        static_cast<int>(table.size(1)),
        static_cast<int>(k_pages.size(1)),
        static_cast<int>(k_pages.size(0)),
        p->scale,
        dtype_bf16,
        infinicore::context::getStream());
    if (status != INFINI_STATUS_SUCCESS) {
        throw std::runtime_error("Iluvatar native flash attention failed");
    }
    if (!out_tensor.squeeze(1).is_contiguous()) {
        out_tensor.squeeze(1).copy_(out_fwd);
    }
    if (out_need_copy_back) {
        p->out->copy_from(out_work);
    }
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

INFINICORE_GRAPH_OP_REGISTER_ALLDEVICE(MhaKVCache, &plan, &run, &cleanup);

} // namespace infinicore::op::mha_kvcache_impl::flashattn
#endif
