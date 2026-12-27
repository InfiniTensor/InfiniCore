"""Compare both W8A8 projections and routing against the installed ixformer API."""

import pytest
import torch

import infinicore as ic

ix = pytest.importorskip("ixformer.inference.functions")


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("hidden,width", [(256, 128), (4096, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_w8a8_experts(rows, hidden, width, dtype):
    torch.manual_seed(21)
    experts, topk = 4, 2
    size = rows * topk
    dev = "cuda"
    t = ic.from_torch
    x = torch.randn(rows, hidden, device=dev, dtype=dtype)
    ids = torch.rand(rows, experts, device=dev).topk(topk).indices.int()
    probs = torch.rand(rows, topk, device=dev).softmax(-1)
    inv, sorted_ids, counts, _ = ix.moe_compute_token_index(ids, experts)
    values, scales = ix.moe_expand_input_dynamic_scaled_int8(
        x, sorted_ids, size, topk, src_to_dst=inv
    )
    actual_inv, actual_order, actual_counts = map(
        torch.empty_like, (inv, sorted_ids, counts)
    )
    torch.cuda.synchronize()
    ic.moe_argsort_bincount_with_inv_pos_(
        t(actual_counts), t(actual_order), t(actual_inv), t(ids), experts
    )
    actual_x = torch.empty_like(values)
    actual_s = torch.empty_like(scales).view(-1, 1)
    ic.moe_expand_input_with_inv_pos_(
        t(actual_x), t(actual_s), t(x), t(actual_inv), topk, 128, 1
    )
    torch.cuda.synchronize()
    for a, b in [
        (actual_counts, counts),
        (actual_order, sorted_ids),
        (actual_inv, inv),
        (actual_x, values),
        (actual_s[:, 0], scales),
    ]:
        torch.testing.assert_close(a, b)

    for stage, (k, n) in enumerate([(hidden, 2 * width), (width, hidden)]):
        w = torch.randint(-8, 8, (experts, k, n), dtype=torch.int8, device=dev)
        ws = torch.rand(experts, n, device=dev) * 0.01
        order = sorted_ids if stage else None
        if rows == 1:
            ref = ix.moe_w8a8_group_gemv(
                values, w, scales, ws, dtype, counts, dst_to_src=order, format=0
            )
        else:
            ref = ix.moe_w8a8_group_gemm(
                values,
                w,
                scales,
                ws,
                dtype,
                counts.cpu(),
                dst_to_src=order,
                format="NN",
            )
        torch.cuda.synchronize()
        result = torch.empty_like(ref)
        ic.w8a8_group_gemm_(
            t(result),
            t(actual_x),
            t(w),
            t(actual_s),
            t(ws.unsqueeze(-1)),
            t(actual_counts),
            t(actual_order) if stage else None,
            trans_weight=False,
            is_decode=rows == 1,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(result, ref)

        if not stage:
            values, scales = ix.activation_dynamic_scaled_int8(ref, act_type="swiglu")
            actual_x = torch.empty_like(values)
            torch.cuda.synchronize()
            ic.moe_silu_and_mul_quant_(t(actual_x), t(actual_s), t(result), 1)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual_s[:, 0], scales)
            torch.testing.assert_close(actual_x, values)
    expected = ix.moe_output_reduce_sum(ref.view(rows, topk, hidden), probs)
    out = torch.empty_like(expected)
    torch.cuda.synchronize()
    ic.moe_sum_vendor_(t(out), t(result.view(rows, topk, hidden)), t(probs))
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected)
