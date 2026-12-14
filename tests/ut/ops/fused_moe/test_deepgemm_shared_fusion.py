# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ops.fused_moe import deepgemm_routed_experts as adapter
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner


@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.uint8])
def test_shared_scale_expands_checkpoint_blocks_and_packs_k_pairs(scale_dtype):
    scale = (
        torch.tensor([[1.0], [8.0]])
        if scale_dtype == torch.float32
        else torch.tensor([[127], [130]], dtype=torch.uint8)
    )
    linear = SimpleNamespace(weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn), weight_scale=scale)
    weight, packed = adapter.shared_weight_pair(linear)
    expected = torch.tensor([127] * 32 + [130] * 32, dtype=torch.uint8).view(64, 1).expand(64, 4)
    assert weight.shape == (64, 128)
    assert packed.dtype == torch.int16 and packed.shape == (64, 2)
    assert torch.equal(packed.view(torch.uint8), expected)


@pytest.mark.parametrize("scale", [0.0, -1.0, 1.5, float("inf"), float("nan")])
def test_invalid_shared_scale_rejected(scale):
    linear = SimpleNamespace(
        weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn), weight_scale=torch.full((2, 1), scale)
    )
    with pytest.raises(ValueError, match="powers of two"):
        adapter.shared_weight_pair(linear)


def test_preserve_hook_only_bypasses_owning_shared_linear():
    original = MagicMock(return_value="processed")
    method = SimpleNamespace(process_weights_after_loading=original)
    linear, other = SimpleNamespace(quant_method=method), object()
    adapter.preserve_shared_checkpoint(linear)
    assert method.process_weights_after_loading(linear) is None
    original.assert_not_called()
    assert method.process_weights_after_loading(other) == "processed"
    original.assert_called_once_with(other)


def test_shared_fusion_requires_routed_backend():
    runner = SimpleNamespace()
    config = SimpleNamespace(enable_deepgemm_mega_moe_shared=True, enable_deepgemm_mega_moe=False)
    with patch.object(adapter, "get_ascend_config", return_value=config), pytest.raises(ValueError, match="requires"):
        adapter.configure_shared_experts(runner)


def test_fused_forward_skips_all_standalone_shared_preparation_and_computation():
    x, logits, ids = torch.randn(2, 64), torch.randn(2, 8), torch.arange(2)
    routed = torch.randn(2, 64)
    experts = SimpleNamespace(forward_impl=MagicMock(return_value=(routed, object())))
    shared = SimpleNamespace(
        prepare_input_before_routed=MagicMock(side_effect=AssertionError("double prepare")),
        forward=MagicMock(side_effect=AssertionError("double compute")),
    )
    runner = SimpleNamespace(
        _sequence_parallel_context=nullcontext,
        ascend_shared_experts=shared,
        _deepgemm_shared_requested=True,
        _megamoe_shared_expert_fused=True,
        is_internal_router=False,
        routed_experts=experts,
    )
    shared_out, actual = AscendMoERunner._forward_impl(runner, x, logits, None, ids)
    assert shared_out is None and actual is routed
    shared.prepare_input_before_routed.assert_not_called()
    shared.forward.assert_not_called()


def test_fused_ready_does_not_depend_on_old_cann_communication_choice():
    runner = SimpleNamespace(
        _deepgemm_shared_requested=True,
        ascend_shared_experts=SimpleNamespace(megamoe_shared_weights_ready=True),
        routed_experts=SimpleNamespace(_deepgemm_routed=SimpleNamespace(num_shared_experts=1)),
    )
    assert AscendMoERunner._megamoe_shared_expert_fused.fget(runner)
    runner.ascend_shared_experts.megamoe_shared_weights_ready = False
    assert not AscendMoERunner._megamoe_shared_expert_fused.fget(runner)


@pytest.mark.parametrize("fold_scale", [1.0, 2.5])
def test_shared_kernel_scales_only_routed_weights(fold_scale):
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.hidden, backend.capacity, backend.clamp = 64, 2, 7.0
    backend.pcp_size, backend.pcp_rank, backend.num_shared_experts = 1, 0, 1
    backend.shared_l1_weights, backend.shared_l2_weights = ("shared1", "scale1"), ("shared2", "scale2")
    backend.buffer = SimpleNamespace(
        x=torch.empty((2, 64), dtype=torch.float8_e4m3fn),
        x_sf=torch.empty((2, 1), dtype=torch.int16),
        topk_idx=torch.empty((2, 2), dtype=torch.int64),
        topk_weights=torch.empty((2, 2)),
    )
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    weights, ids = torch.ones((2, 2)), torch.zeros((2, 2), dtype=torch.int64)
    layer = SimpleNamespace(
        w13_weight=1, w13_weight_scale=2, w2_weight=3, w2_weight_scale=4, ascend_megamoe_fold_scale=fold_scale
    )

    def kernel(out, w1, w2, buffer, **kwargs):
        assert torch.equal(buffer.topk_weights, weights * fold_scale)
        assert kwargs["shared_l1_weights"] == backend.shared_l1_weights
        assert kwargs["shared_l2_weights"] == backend.shared_l2_weights
        out.zero_()

    backend.kernel = kernel
    with (
        patch.object(adapter, "get_forward_context", return_value=SimpleNamespace(is_padding=None)),
        patch.object(
            adapter.torch_npu,
            "npu_dynamic_mx_quant",
            return_value=(x.to(torch.float8_e4m3fn), torch.zeros((2, 1, 2), dtype=torch.uint8)),
        ),
    ):
        backend.apply(layer, x, weights, ids)
    assert torch.equal(weights, torch.ones_like(weights))
