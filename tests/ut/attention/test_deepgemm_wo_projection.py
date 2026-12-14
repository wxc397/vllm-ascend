# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.deepgemm_wo_projection import (
    _warmup_wo_kernels,
    pack_activation_scale,
    prepare_wo_weight,
    try_project_wo,
)
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl


def test_packed_scale_preserves_bytes_and_token_order():
    raw = torch.arange(6 * 8 * 64 * 2).to(torch.uint8).view(6, 8, 64, 2)
    packed = pack_activation_scale(raw)
    assert packed.dtype == torch.int16
    assert packed.stride() == (1, 64 * 6, 6)
    assert torch.equal(packed.contiguous().view(torch.uint8).reshape_as(raw), raw)


@pytest.mark.parametrize("rows", [0, 1, 64, 191, 193, 255, 257])
def test_ineligible_cpu_input_does_not_touch_output(rows):
    out = torch.full((rows, 4), 3.0)
    assert not try_project_wo(None, torch.empty(rows, 1), out)
    assert torch.all(out == 3.0)


def test_warmup_prepares_each_vendor_tile_once(monkeypatch, tmp_path):
    vendor = Mock()
    vendor._C.get_dry_run.return_value = False
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("vllm_ascend.ops.deepgemm.load_deepgemm", lambda: vendor)
    monkeypatch.setattr(torch.npu, "device", lambda _device: nullcontext())
    _warmup_wo_kernels.cache_clear()
    try:
        for _ in range(2):
            _warmup_wo_kernels(torch.device("cpu"))
        inputs = [call.args[0] for call in vendor.experimental.v41f_wv_o_proj.call_args_list]
        assert [data.shape[0] for data, _ in inputs] == list(range(16, 257, 16))
        for data, words in inputs:
            rows = data.shape[0]
            assert data.device.type == "meta" and data.dtype == torch.float8_e4m3fn
            assert words.shape == (rows, 8, 64) and words.stride() == (1, 64 * rows, rows)
        assert [call.args for call in vendor._C.set_dry_run.call_args_list] == [(True,), (False,)]
    finally:
        _warmup_wo_kernels.cache_clear()


@pytest.mark.parametrize("enabled,eligible", [(False, False), (True, False), (True, True)])
def test_project_output_consumes_padded_input_and_writes_destination(monkeypatch, enabled, eligible):
    calls = []

    def fused(projector, x, out):
        calls.append("fused")
        if eligible:
            out.copy_(x.flatten(1))
        return eligible

    def fallback(x, out):
        calls.append("fallback")
        out.copy_(x.flatten(1))

    monkeypatch.setattr("vllm_ascend.attention.deepgemm_wo_projection.try_project_wo", fused)
    projector = SimpleNamespace(_forward_o_proj=fallback)
    attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)))
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.enable_deepgemm_wo_projection = enabled
    in_rows = torch.arange(4).view(2, 1, 2)
    dest = torch.empty((3, 2), dtype=in_rows.dtype)
    assert impl._project_output(attn, in_rows, dest, projected=dest, decode_only=True) is dest
    assert calls == (["fused"] if eligible else ["fused", "fallback"] if enabled else ["fallback"])
    assert dest.tolist() == [[0, 1], [2, 3], [0, 0]]


@pytest.mark.parametrize("enabled", [False, True])
def test_prefill_does_not_dispatch_fused_projection(monkeypatch, enabled):
    fused = Mock()
    monkeypatch.setattr("vllm_ascend.attention.deepgemm_wo_projection.try_project_wo", fused)
    fallback = Mock()
    projector = SimpleNamespace(_forward_o_proj=fallback)
    attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)))
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.enable_deepgemm_wo_projection = enabled
    x = torch.empty(2, 1, 2)
    out = torch.empty(2, 2)
    assert impl._project_output(attn, x, out, projected=out, decode_only=False) is out
    fused.assert_not_called()
    fallback.assert_called_once_with(x, out)


@pytest.mark.parametrize(
    "pcp,sharded,blocked", [(1, True, False), (4, False, False), (4, True, True), (2, False, True), (8, False, True)]
)
def test_weight_preparation_only_allows_complete_pcp4_weights(pcp, sharded, blocked):
    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=1,
        use_sequence_parallel_moe=False,
    )
    config = SimpleNamespace(parallel_config=parallel, model_config=SimpleNamespace(hf_config={}))

    class WeightReached(Exception):
        pass

    class Layer:
        bias = None

        @property
        def weight(self):
            raise WeightReached

    with (
        patch("vllm_ascend.attention.deepgemm_wo_projection.get_current_vllm_config", return_value=config),
        patch("vllm_ascend.attention.deepgemm_wo_projection.is_950", return_value=True),
        patch("vllm_ascend.attention.deepgemm_wo_projection.is_deepseek_v41", return_value=True),
        patch("vllm_ascend.attention.deepgemm_wo_projection.oproj_tp_enable", return_value=False),
        patch("vllm_ascend.attention.deepgemm_wo_projection.enable_pcp_o_proj_weight_sharding", return_value=sharded),
    ):
        if blocked:
            prepare_wo_weight(Layer())
        else:
            with pytest.raises(WeightReached):
                prepare_wo_weight(Layer())
