# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.fused_moe import deepgemm_routed_experts as adapter


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("gathered", [False, True])
def test_rank_local_padding(rank, gathered):
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.pcp_size, backend.pcp_rank = 4, rank
    masks = torch.tensor([[True, False], [False, True], [False, False], [True, True]])
    mask = masks.flatten() if gathered else masks[rank]
    with patch.object(adapter, "get_forward_context", return_value=SimpleNamespace(is_padding=mask)):
        assert torch.equal(backend.local_padding(2), masks[rank])


def test_ambiguous_padding_extent_rejected():
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.pcp_size, backend.pcp_rank = 4, 0
    with (
        patch.object(adapter, "get_forward_context", return_value=SimpleNamespace(is_padding=torch.zeros(3))),
        pytest.raises(ValueError, match="rank-local"),
    ):
        backend.local_padding(2)


@pytest.mark.parametrize("low_latency", [None, True])
@pytest.mark.parametrize("count", [0, 2])
def test_apply_stages_inputs_masks_padding_and_launches_empty_ranks(count, low_latency):
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.di151_ll = low_latency
    backend.hidden, backend.capacity, backend.clamp = 64, 2, 7.0
    backend.pcp_size, backend.pcp_rank = 1, 0
    backend.buffer = SimpleNamespace(
        x=torch.empty((2, 64), dtype=torch.float8_e4m3fn),
        x_sf=torch.empty((2, 1), dtype=torch.int16),
        topk_idx=torch.empty((2, 2), dtype=torch.int64),
        topk_weights=torch.empty((2, 2)),
    )
    x = torch.randn((count, 64), dtype=torch.bfloat16)
    weights, ids = torch.ones((count, 2)), torch.zeros((count, 2), dtype=torch.int64)
    padding = torch.tensor([False, True])[:count]
    layer = SimpleNamespace(w13_weight=1, w13_weight_scale=2, w2_weight=3, w2_weight_scale=4)

    def kernel(out, w1, w2, buffer, **kwargs):
        assert kwargs["low_latency"] is low_latency
        assert w1 == (1, 2) and w2 == (3, 4)
        assert torch.equal(buffer.topk_weights[:count], weights)
        expected = ids.masked_fill(padding.view(-1, 1), -1)
        assert torch.equal(buffer.topk_idx[:count], expected)
        out.zero_()

    backend.kernel = kernel
    with (
        patch.object(adapter, "get_forward_context", return_value=SimpleNamespace(is_padding=padding)),
        patch.object(
            adapter.torch_npu,
            "npu_dynamic_mx_quant",
            return_value=(x.to(torch.float8_e4m3fn), torch.zeros((count, 1, 2), dtype=torch.uint8)),
        ) as quant,
    ):
        out = backend.apply(layer, x, weights, ids)
        assert out.shape == x.shape
        assert torch.count_nonzero(out) == 0
        assert quant.call_count == int(count > 0)


@pytest.mark.parametrize(
    "x,capacity", [(torch.zeros(3, 64, dtype=torch.bfloat16), 2), (torch.zeros(2, 64, dtype=torch.float32), 2)]
)
def test_invalid_activation_rejected_before_staging(x, capacity):
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.hidden, backend.capacity = 64, capacity
    with pytest.raises(ValueError):
        backend.apply(None, x, None, None)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("gathered", [False, True])
def test_hash_router_uses_local_ids_without_legacy_communication(rank, gathered):
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter

    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.pcp_size, backend.pcp_rank = 4, rank
    ids = torch.arange(12).view(4, 3)
    value = ids.flatten() if gathered else ids[rank]
    router = SimpleNamespace(_deepgemm_local_routing=backend)
    actual = AscendFusedTopKRouter._prepare_routing_input_ids(router, value, 3)
    assert torch.equal(actual, ids[rank])


def test_hash_router_rejects_ambiguous_id_extent():
    backend = adapter.DeepGemmRoutedExperts.__new__(adapter.DeepGemmRoutedExperts)
    backend.pcp_size, backend.pcp_rank = 4, 0
    with pytest.raises(ValueError, match="hash-routing"):
        backend.local_input_ids(torch.arange(5), 3)


@pytest.mark.parametrize(
    "field,value", [("enable_fused_mc2", 3), ("mix_placement", True), ("multistream_overlap_shared_expert", True)]
)
def test_unvalidated_execution_modes_fail_before_loading_native_backend(field, value):
    config = SimpleNamespace(enable_fused_mc2=0, mix_placement=False, multistream_overlap_shared_expert=False)
    setattr(config, field, value)
    with (
        patch.object(adapter, "get_current_vllm_config"),
        patch.object(adapter, "get_ascend_config", return_value=config),
        patch.object(adapter, "load_deepgemm") as load,
        pytest.raises(ValueError, match="enable_fused_mc2=0"),
    ):
        adapter.DeepGemmRoutedExperts(None)
    load.assert_not_called()
