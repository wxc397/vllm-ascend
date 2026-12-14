# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops import deepgemm_lmhead as adapter
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    LogitsProcessor,
    UnquantizedEmbeddingMethod,
)


@pytest.mark.parametrize("rows", [0, 1, 4, 16, 64, 128, 256])
@pytest.mark.parametrize("vocab", [32320, 129280])
def test_rank_local_projection_shapes(rows, vocab):
    x = torch.empty((rows, 5120), dtype=torch.bfloat16, device="meta")
    w = torch.empty((vocab, 5120), dtype=torch.bfloat16, device="meta")
    assert adapter.supports_projection(x, w)
    out = adapter.project(x, w)
    assert out.shape == (rows, vocab) and out.dtype == x.dtype


@pytest.mark.parametrize("case", ["rows", "vocab", "width", "dtype", "strided"])
def test_unsupported_inputs_retain_original_head(case):
    x = torch.empty((64, 5120), dtype=torch.bfloat16, device="meta")
    w = torch.empty((32320, 5120), dtype=torch.bfloat16, device="meta")
    if case == "rows":
        x = x.new_empty((257, 5120))
    elif case == "vocab":
        w = w.new_empty((32000, 5120))
    elif case == "width":
        x = x.new_empty((64, 4096))
    elif case == "dtype":
        x = x.float()
    else:
        x = x.new_empty((64, 10240))[:, ::2]
    assert not adapter.supports_projection(x, w)


def test_empty_projection_does_not_launch_native_kernel():
    with patch.object(adapter, "load_deepgemm") as load:
        out = adapter.project(torch.empty((0, 16)), torch.empty((32, 16)))
    assert out.shape == (0, 32)
    load.assert_not_called()


@pytest.mark.parametrize(
    "enabled,quantized,accepted",
    [(False, False, False), (True, True, False), (True, False, False), (True, False, True)],
)
def test_processor_uses_original_head_for_disabled_or_unsupported_cases(enabled, quantized, accepted):
    processor = AscendLogitsProcessor.__new__(AscendLogitsProcessor)
    processor.head_dtype = None
    head = SimpleNamespace(
        use_deepgemm_lmhead=enabled, quant_method=object() if quantized else UnquantizedEmbeddingMethod()
    )
    x = torch.zeros((2, 8))
    expected = torch.ones((2, 16))
    with (
        patch.object(adapter, "try_project", return_value=expected if accepted else None) as project,
        patch.object(LogitsProcessor, "_apply_head", return_value=expected) as original,
    ):
        out = processor._apply_head(head, x, None)
    assert out is expected
    if enabled and not quantized:
        project.assert_called_once_with(head, x, None, None)
    else:
        project.assert_not_called()
    assert original.call_count == (0 if enabled and not quantized and accepted else 1)
