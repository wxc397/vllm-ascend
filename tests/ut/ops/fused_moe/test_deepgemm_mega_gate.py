# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ops.fused_moe import deepgemm_routed_experts as adapter
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter


def gate_case():
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.mega_gate = MagicMock()
    backend.experts, backend.topk, backend.hidden, backend.capacity = 384, 6, 128, 8
    router = AscendFusedTopKRouter.__new__(AscendFusedTopKRouter)
    for name, value in dict(
        scoring_func="sqrtsoftplus",
        renormalize=True,
        use_grouped_topk=False,
        custom_routing_function=None,
        tid2eid=None,
        bias_vl=None,
        capture_fn=None,
        eplb_state=None,
    ).items():
        setattr(router, name, value)
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    gate = SimpleNamespace(
        weight=torch.zeros((384, 128), dtype=torch.bfloat16), e_score_correction_bias=torch.zeros(384)
    )
    return backend, SimpleNamespace(router=router), gate, x


@pytest.mark.parametrize(
    "field,value",
    [
        ("tid2eid", torch.zeros((3, 6), dtype=torch.int32)),
        ("bias_vl", torch.zeros(384)),
        ("scoring_func", "softmax"),
        ("renormalize", False),
        ("use_grouped_topk", True),
        ("custom_routing_function", object()),
        ("capture_fn", object()),
        ("eplb_state", object()),
    ],
)
def test_unsupported_routes_preserve_original_selection(field, value):
    backend, layer, gate, x = gate_case()

    with (
        patch("vllm_ascend.ascend_forward_context._EXTRA_CTX", SimpleNamespace(in_profile_run=False)),
        patch.object(adapter, "get_ascend_config", return_value=SimpleNamespace(enable_force_eplb=False)),
    ):
        assert backend.can_use_mega_gate(layer, gate, x)
        setattr(layer.router, field, value)
        assert not backend.can_use_mega_gate(layer, gate, x)


@pytest.mark.parametrize("profile,force", [(True, False), (False, True)])
def test_profile_balancing_preserves_existing_path(profile, force):
    backend, layer, gate, x = gate_case()

    with (
        patch("vllm_ascend.ascend_forward_context._EXTRA_CTX", SimpleNamespace(in_profile_run=profile)),
        patch.object(adapter, "get_ascend_config", return_value=SimpleNamespace(enable_force_eplb=force)),
    ):
        assert not backend.can_use_mega_gate(layer, gate, x)


def test_fused_runner_bypasses_linear_and_original_topk():
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    expected = x + 1
    gate = object()
    backend = SimpleNamespace(can_use_mega_gate=MagicMock(return_value=True), apply=MagicMock(return_value=expected))
    experts = SimpleNamespace(
        _deepgemm_routed=backend, forward_impl=MagicMock(side_effect=AssertionError("duplicate topk"))
    )
    runner = SimpleNamespace(
        _sequence_parallel_context=nullcontext,
        ascend_shared_experts=object(),
        _deepgemm_shared_requested=True,
        _megamoe_shared_expert_fused=True,
        is_internal_router=True,
        routed_experts=experts,
        gate=gate,
        _compute_router_logits=MagicMock(side_effect=AssertionError("duplicate gate")),
    )
    shared, actual = AscendMoERunner._forward_impl(runner, x, x, None)
    assert shared is None and actual is expected
    backend.apply.assert_called_once_with(experts, x, None, None, gate=gate)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("fold", [1.0, 2.5])
def test_gate_routes_fold_scale_once_and_mask_local_pcp_padding(rank, fold):
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.hidden, backend.capacity, backend.topk, backend.experts = 128, 2, 6, 384
    backend.pcp_size, backend.pcp_rank, backend.clamp, backend.num_shared_experts = 4, rank, 7.0, 1
    backend.buffer = SimpleNamespace(
        x=torch.empty((2, 128), dtype=torch.float8_e4m3fn),
        x_sf=torch.empty((2, 2), dtype=torch.int16),
        topk_idx=torch.empty((2, 6), dtype=torch.int64),
        topk_weights=torch.empty((2, 6)),
    )
    masks = torch.tensor([[False, True], [True, False], [False, False], [True, True]])
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    gate = SimpleNamespace(weight=object(), e_score_correction_bias=object())
    layer = SimpleNamespace(
        router=SimpleNamespace(routed_scaling_factor=1.5),
        ascend_megamoe_fold_scale=fold,
        w13_weight=1,
        w13_weight_scale=2,
        w2_weight=3,
        w2_weight_scale=4,
    )

    def mega_gate(hidden, weight, topk, shared_as_routed, shared_count, scale, ep_rank, **kwargs):
        assert hidden is x and weight is gate.weight
        assert torch.equal(kwargs["mask"], ~masks[rank])
        assert topk == 6 and not shared_as_routed and shared_count == 0 and scale == 1.5
        ids, weights = kwargs["out"]
        ids.fill_(17)
        weights.fill_(scale / 6)

    def experts(out, w1, w2, buffer, **kwargs):
        expected = torch.full((2, 6), 17).masked_fill(masks[rank].view(-1, 1), -1)
        assert torch.equal(buffer.topk_idx, expected)
        torch.testing.assert_close(buffer.topk_weights, torch.full((2, 6), 1.5 * fold / 6))
        out.zero_()

    backend.mega_gate, backend.kernel = mega_gate, experts
    with (
        patch.object(adapter, "get_forward_context", return_value=SimpleNamespace(is_padding=masks.flatten())),
        patch.object(
            adapter.torch_npu,
            "npu_dynamic_mx_quant",
            return_value=(x.to(torch.float8_e4m3fn), torch.zeros((2, 2, 2), dtype=torch.uint8)),
        ),
    ):
        result = backend.apply(layer, x, None, None, gate=gate)
    assert result.shape == x.shape


def test_vision_checkpoint_only_uses_text_gate_in_explicit_language_mode():
    backend, layer, gate, x = gate_case()
    layer.router.bias_vl = torch.zeros(384)
    with (
        patch("vllm_ascend.ascend_forward_context._EXTRA_CTX", SimpleNamespace(in_profile_run=False)),
        patch.object(adapter, "get_ascend_config", return_value=SimpleNamespace(enable_force_eplb=False)),
    ):
        backend.text_only = False
        assert not backend.can_use_mega_gate(layer, gate, x)
        backend.text_only = True
        assert backend.can_use_mega_gate(layer, gate, x)
