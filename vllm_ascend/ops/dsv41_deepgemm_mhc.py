# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MegaMHC for the DeepSeek V4.1 shifted-mix contract."""

from functools import cache

import torch
from vllm.logger import init_logger

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.deepgemm import load_deepgemm

logger = init_logger(__name__)


@torch.library.custom_op("vllm_ascend::dsv41_deepgemm_mhc", mutates_args=())
def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return mega_mhc_into(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations)


def mega_mhc_into(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write optional E4M3FN output and packed E8M0 scales into the caller's buffers.

    The scale buffer is contiguous int16, with one pair of E8M0 bytes per
    64 input channels. A caller using graph capture must declare both writes
    in its outer custom op.
    """
    if (out_fp8 is None) != (out_scale is None and out_gemm_scale is None):
        raise ValueError("MegaMHC FP8 output requires both activation and scale destinations")
    new_residual, y, new_post, new_comb, new_pre = _new_outputs(x, residual, pre, post, comb)
    logger.info_once("Using DeepGEMM MegaMHC for DeepSeek V4.1 FFN input fusion.")
    load_deepgemm().mega_mhc(
        x.contiguous(),
        residual.contiguous(),
        pre.contiguous().unsqueeze(-1),
        post.contiguous().unsqueeze(-1),
        comb.contiguous(),
        projection,
        scale,
        base,
        residual.shape[-2],
        norm_eps,
        hc_eps,
        2.0,
        hc_eps,
        iterations,
        gamma,
        norm_eps,
        1.0,
        new_residual,
        new_pre.unsqueeze(-1),
        new_post.unsqueeze(-1),
        new_comb,
        y_bf16=y,
        y_fp8=out_fp8,
        y_routed_sf=out_scale,
        y_gemm_sf=out_gemm_scale,
    )
    return new_residual, y, new_post, new_comb, new_pre


@mega_mhc.register_fake
def _fake_mega_mhc(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations):
    return _new_outputs(x, residual, pre, post, comb)


def _new_outputs(x, residual, pre, post, comb):
    return tuple(
        torch.empty_like(value, memory_format=torch.contiguous_format) for value in (residual, x, post, comb, pre)
    )


@cache
def supports_mega_mhc(device: torch.device) -> bool:
    """Query native capabilities once per worker device, outside repeated launches."""
    if not is_950():
        return False
    with torch.npu.device(device):
        backend = load_deepgemm()
        supported = getattr(backend._C, "_mega_mhc_supported_ai_cores", (32,))
        return backend.get_num_sms() in supported
