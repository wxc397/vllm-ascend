# SPDX-License-Identifier: Apache-2.0
"""Optional rank-local BF16 vocabulary projection for DeepSeek V4.1."""

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.deepgemm import load_deepgemm

_MAX_ROWS = 256
_VOCAB_ROWS = (32320, 129280)


def supports_projection(hidden, weight):
    return (
        hidden.ndim == weight.ndim == 2
        and hidden.shape[1] == weight.shape[1] == 5120
        and 0 <= hidden.shape[0] <= _MAX_ROWS
        and weight.shape[0] in _VOCAB_ROWS
        and hidden.dtype == weight.dtype == torch.bfloat16
        and hidden.device == weight.device
        and hidden.is_contiguous()
        and weight.is_contiguous()
    )


@torch.library.custom_op("vllm_ascend::deepgemm_lmhead", mutates_args=())
def project(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = hidden.new_empty((hidden.shape[0], weight.shape[0]))
    if hidden.shape[0]:
        load_deepgemm().bf16_gemm_nt(hidden, weight, out)
    return out


@project.register_fake
def _fake_project(hidden, weight):
    return hidden.new_empty((hidden.shape[0], weight.shape[0]))


def try_project(head, hidden, embedding_bias, head_dtype):
    weight = head.weight
    if (
        not is_950()
        or embedding_bias is not None
        or head_dtype not in (None, torch.bfloat16)
        or not supports_projection(hidden, weight)
        or hidden.device.type != "npu"
        or torch_npu.get_npu_format(weight) not in (-1, 0, 2)
    ):
        return None
    backend = load_deepgemm()
    if backend.get_num_sms() not in (28, 32, 36):
        return None
    logger.info_once(
        "DeepGEMM LMHead active: local_vocab=%d width=%d cores=%d",
        weight.shape[0],
        weight.shape[1],
        backend.get_num_sms(),
        scope="process",
    )
    return project(hidden, weight)
