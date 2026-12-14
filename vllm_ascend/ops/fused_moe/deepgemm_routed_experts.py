# SPDX-License-Identifier: Apache-2.0
"""Opt-in DeepGEMM FP8 x FP4 experts with optional fused FP8 shared experts."""

import weakref
from functools import wraps

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_pcp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.deepgemm import load_deepgemm
from vllm_ascend.utils import is_deepseek_v41


class DeepGemmRoutedExperts:
    di151_ll: bool | None = None
    di151_gate = False

    def __init__(self, layer):
        config = get_current_vllm_config()
        ascend = get_ascend_config()
        if ascend.enable_fused_mc2 != 0 or ascend.mix_placement or ascend.multistream_overlap_shared_expert:
            raise ValueError(
                "DeepGEMM routed experts require enable_fused_mc2=0, mix_placement=false "
                "and multistream_overlap_shared_expert=false"
            )
        parallel = config.parallel_config
        if not is_deepseek_v41(config.model_config.hf_text_config):
            raise ValueError("DeepGEMM routed experts currently require DeepSeek V4.1")
        if get_tensor_model_parallel_world_size() != 1 or parallel.use_sequence_parallel_moe:
            raise ValueError("DeepGEMM routed experts require TP1 without sequence parallelism")
        if not parallel.enable_expert_parallel:
            raise ValueError("DeepGEMM routed experts require expert parallelism")
        if parallel.enable_eplb or parallel.use_ubatching or config.lora_config is not None:
            raise ValueError("DeepGEMM routed experts do not support EPLB, ubatching or LoRA")
        if getattr(parallel, "expert_placement_strategy", "linear") != "linear":
            raise ValueError("DeepGEMM routed experts require linear expert placement")
        if layer.apply_router_weight_on_input or getattr(layer.activation, "value", layer.activation) != "silu":
            raise ValueError("DeepGEMM routed experts require output routing weights and SwiGLU")
        moe = layer.moe_config
        if moe.num_experts != moe.num_logical_experts:
            raise ValueError("DeepGEMM routed experts do not support redundant experts")
        self.group = group = get_ep_group()
        self.hidden = layer.w2_weight.shape[1]
        self.intermediate = layer.w13_weight.shape[1] // 2
        self.capacity = config.scheduler_config.max_num_batched_tokens
        self.experts = moe.num_experts
        self.topk = moe.experts_per_token
        import os
        self.di151_gate = os.getenv("DI151_DRAFT_GATE") == "1"
        self.clamp = moe.swiglu_limit
        # Keep the decision identical across the EP group, even with uneven DP batches.
        # This model selects six distinct logical experts and uses linear placement.
        self.di151_ll = (
            True if os.getenv("DI151_MOE_LL", "0") == "1"
            and self.experts == 384 and self.topk == 6
            and self.hidden == 5120 and self.intermediate == 2304
            and group.world_size == 4 and parallel.data_parallel_size == 4
            and parallel.prefill_context_parallel_size == 1
            and 0 < self.capacity <= 2560
            else None
        )
        if self.di151_ll:
            logger.info_once("DI151 main MegaMoE low_latency=True, EP4 capacity=%d", self.capacity)
        self.pcp_size = parallel.prefill_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        backend = load_deepgemm()
        self.mega_gate = backend.bf16_mega_gate if getattr(ascend, "enable_deepgemm_mega_gate", False) else None
        multimodal = config.model_config.multimodal_config
        self.text_only = multimodal is not None and multimodal.language_model_only
        cores = backend.get_num_sms()
        if cores not in (28, 32, 36):
            raise ValueError("DeepGEMM MegaMoE requires 28, 32 or 36 AI cores")
        counts = [None] * group.world_size
        torch.distributed.all_gather_object(counts, cores, group=group.cpu_group)
        if any(c != cores for c in counts):
            raise ValueError("DeepGEMM MegaMoE requires identical core counts on all EP ranks")
        w13, w2 = backend.transform_weights_for_mega_moe(
            (
                layer.w13_weight.data.contiguous().view(torch.int8),
                layer.w13_weight_scale.data.contiguous().view(torch.int16),
            ),
            (
                layer.w2_weight.data.contiguous().view(torch.int8),
                layer.w2_weight_scale.data.contiguous().view(torch.int16),
            ),
        )
        self.num_shared_experts = (
            config.model_config.hf_text_config.n_shared_experts
            if getattr(ascend, "enable_deepgemm_mega_moe_shared", False)
            else 0
        ) or 0
        self.shared_l1_weights = self.shared_l2_weights = None
        shared = None
        if self.num_shared_experts:
            reference = getattr(layer, "_deepgemm_shared_ref", None)
            shared = reference() if reference is not None else None
            if shared is None:
                raise RuntimeError("DeepGEMM fused shared expert reference is missing or expired")
            self.shared_l1_weights, self.shared_l2_weights = backend.transform_weights_for_mega_moe(
                shared_weight_pair(shared.layer.gate_up_proj), shared_weight_pair(shared.layer.down_proj)
            )
        key = (self.experts, self.capacity, self.topk, self.hidden, self.intermediate, cores, self.num_shared_experts)
        buffers = getattr(group, "_deepgemm_routed_buffers", None)
        if buffers is None:
            buffers = {}
            group._deepgemm_routed_buffers = buffers
        if key not in buffers:
            probe = torch.ones(1, dtype=torch.float32, device=w2[0].device)
            torch.distributed.all_reduce(probe, group=group.device_group)
            torch.npu.synchronize()
            buffer = backend.SymmBuffer(
                group.device_group,
                self.experts,
                self.capacity,
                self.topk,
                self.hidden,
                self.intermediate,
                num_sms=cores,
                num_shared_experts=self.num_shared_experts,
            )
            old = backend._C.get_dry_run()
            try:
                backend._C.set_dry_run(True)
                out = torch.empty((0, self.hidden), dtype=torch.bfloat16, device=w2[0].device)
                backend.fp8_fp4_mega_moe(
                    out,
                    w13,
                    w2,
                    buffer,
                    activation_clamp=self.clamp,
                    shared_l1_weights=self.shared_l1_weights,
                    shared_l2_weights=self.shared_l2_weights,
                    low_latency=self.di151_ll,
                )
            finally:
                backend._C.set_dry_run(old)
            torch.distributed.barrier(group=group.cpu_group)
            buffers[key] = buffer
            logger.info(
                "DeepGEMM routed MegaMoE initialized: EP%d cores=%d H=%d I=%d capacity=%d bytes=%d",
                group.world_size,
                cores,
                self.hidden,
                self.intermediate,
                self.capacity,
                buffer.num_bytes,
            )
        self.buffer = buffers[key]
        if layer.router is not None:
            layer.router._deepgemm_local_routing = self
        self.kernel = backend.fp8_fp4_mega_moe
        layer.w13_weight.data, layer.w13_weight_scale.data = w13
        layer.w2_weight.data, layer.w2_weight_scale.data = w2
        if shared is not None:
            gate_up, down = shared.layer.gate_up_proj, shared.layer.down_proj
            gate_up.weight.data, gate_up.weight_scale.data = self.shared_l1_weights
            down.weight.data, down.weight_scale.data = self.shared_l2_weights
            self.shared_l1_weights = (gate_up.weight, gate_up.weight_scale)
            self.shared_l2_weights = (down.weight, down.weight_scale)
            shared.megamoe_shared_weights_ready = True
            logger.info_once("DeepGEMM MegaMoE shared expert fusion enabled: shared=%d", self.num_shared_experts)

    def local_input_ids(self, input_ids, count):
        if input_ids.numel() == count:
            return input_ids
        if input_ids.numel() == self.pcp_size * count:
            return input_ids.view(self.pcp_size, count)[self.pcp_rank]
        raise ValueError("DeepGEMM hash-routing input IDs do not match rank-local tokens")

    def local_padding(self, count):
        padding = getattr(get_forward_context(), "is_padding", None)
        if padding is None:
            return None
        if padding.numel() == count:
            return padding
        if padding.numel() == self.pcp_size * count:
            return padding.view(self.pcp_size, count)[self.pcp_rank]
        raise ValueError("DeepGEMM routed padding mask does not match rank-local tokens")

    def can_use_mega_gate(self, layer, gate, hidden):
        """Keep hash/custom/profile routes on the original selection path."""
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter

        router = layer.router
        if (
            getattr(self, "mega_gate", None) is None
            or gate is None
            or type(router) is not AscendFusedTopKRouter
            or _EXTRA_CTX.in_profile_run
            or get_ascend_config().enable_force_eplb
        ):
            return False
        weight, bias = gate.weight, gate.e_score_correction_bias
        return (
            ((self.experts, self.topk) == (384, 6) or (self.di151_gate and (self.experts, self.topk) == (128, 3)))
            and hidden.ndim == 2
            and hidden.shape[1] == self.hidden
            and 0 < hidden.shape[0] <= self.capacity
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.shape == (self.experts, self.hidden)
            and weight.device == hidden.device
            and (
                bias is None
                or (
                    bias.dtype == torch.float32
                    and bias.shape == (self.experts,)
                    and bias.is_contiguous()
                    and bias.device == hidden.device
                )
            )
            and router.scoring_func == "sqrtsoftplus"
            and router.renormalize
            and not router.use_grouped_topk
            and router.custom_routing_function is None
            and router.tid2eid is None
            and (router.bias_vl is None or getattr(self, "text_only", False))
            and router.capture_fn is None
            and router.eplb_state is None
        )

    def apply(self, layer, hidden, weights, ids, *, gate=None):
        count = hidden.shape[0]
        if hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or hidden.shape[1] != self.hidden:
            raise ValueError("DeepGEMM routed experts require BF16 [tokens, hidden] activations")
        if count > self.capacity:
            raise ValueError("DeepGEMM routed token count exceeds symmetric buffer capacity")
        # Quantize into ordinary NPU storage before copying to HCCL-owned views.
        # Avoid passing raw HCCL storage to ACLNN output bindings.
        if count:
            from vllm_ascend.ops.di151_handoff import take
            packed = take(hidden)
            if packed is None:
                quant, scale = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch.float8_e4m3fn)
            else:
                quant, scale = packed
                logger.info_once("DI151 MegaMHC FP8 handoff active")
            self.buffer.x[:count].copy_(quant)
            self.buffer.x_sf[:count].copy_(scale.contiguous().view(torch.int16).reshape(count, self.hidden // 64))
        padding = self.local_padding(count)
        if gate is not None:
            # Keep the validated ordinary-storage publication path below.
            # Fold the runner factor after the gate, exactly as for legacy routes.
            ids = torch.empty((count, self.topk), dtype=torch.int64, device=hidden.device)
            weights = torch.empty((count, self.topk), dtype=torch.float32, device=hidden.device)
            self.mega_gate(
                hidden,
                gate.weight,
                self.topk,
                False,
                0,
                layer.router.routed_scaling_factor,
                0,
                bias=gate.e_score_correction_bias,
                mask=None if padding is None else ~padding,
                out=(ids, weights),
            )
            logger.info_once(
                "DeepGEMM MegaGate active: experts=%d topk=%d PCP%d", self.experts, self.topk, self.pcp_size
            )
        if padding is not None:
            ids = ids.masked_fill(padding.view(-1, 1), -1)
        self.buffer.topk_idx[:count].copy_(ids)
        if getattr(self, "num_shared_experts", 0):
            # The runner skips its output scaling once shared is inside the kernel.
            # Scale routed routes only; shared weights retain unit contribution.
            weights = weights * getattr(layer, "ascend_megamoe_fold_scale", 1.0)
        self.buffer.topk_weights[:count].copy_(weights)
        out = torch.empty_like(hidden)
        self.kernel(
            out,
            (layer.w13_weight, layer.w13_weight_scale),
            (layer.w2_weight, layer.w2_weight_scale),
            self.buffer,
            activation_clamp=self.clamp,
            shared_l1_weights=getattr(self, "shared_l1_weights", None),
            shared_l2_weights=getattr(self, "shared_l2_weights", None),
            low_latency=self.di151_ll,
        )
        return out


def shared_weight_pair(linear):
    """Reference adapter contract: FP8 ND weight and per-output K32 E8M0 scales."""
    weight, scale = linear.weight.data, linear.weight_scale.data
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or scale.ndim != 2:
        raise ValueError("DeepGEMM shared experts require checkpoint FP8 [out, in] weights and 2D scales")
    rows, columns = weight.shape
    scale_rows, scale_columns = scale.shape
    if not scale_rows or not scale_columns:
        raise ValueError("DeepGEMM shared scales must be nonempty")
    row_repeat, row_tail = divmod(rows, scale_rows)
    block_k, col_tail = divmod(columns, scale_columns)
    if row_tail or col_tail or not block_k or block_k % 32:
        raise ValueError("Shared checkpoint scales must tile the weight in groups of 32 columns")
    if scale.dtype == torch.float32:
        if not torch.all(torch.isfinite(scale) & (scale > 0)):
            raise ValueError("Shared FP32 scales must be finite positive powers of two")
        bits = scale.contiguous().view(torch.int32)
        if torch.any((bits & 0x7FFFFF) != 0):
            raise ValueError("Shared FP32 scales must be exact powers of two")
        scale = ((bits >> 23) & 0xFF).to(torch.uint8)
    elif scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
        scale = scale.contiguous().view(torch.uint8)
    else:
        raise ValueError("Shared checkpoint scales must contain FP32 or UE8M0 bytes")
    scale = scale.repeat_interleave(row_repeat, dim=0).repeat_interleave(block_k // 32, dim=1)
    return weight.contiguous(), scale.contiguous().view(torch.int16)


def preserve_shared_checkpoint(linear):
    """Keep checkpoint tensors for the routed post-load hook, as in the reference."""
    method = getattr(linear, "quant_method", None)
    original = getattr(method, "process_weights_after_loading", None)
    if original is None:
        raise ValueError("Shared linear must expose a post-load weight hook")

    @wraps(original)
    def preserve(layer, *args, **kwargs):
        if layer is linear:
            return None
        return original(layer, *args, **kwargs)

    method.process_weights_after_loading = preserve


def configure_shared_experts(runner):
    """Attach shared modules before loading; retain original behavior by default."""
    config = get_ascend_config()
    runner._deepgemm_shared_requested = getattr(config, "enable_deepgemm_mega_moe_shared", False) is True
    if not runner._deepgemm_shared_requested:
        return
    if not config.enable_deepgemm_mega_moe:
        raise ValueError("enable_deepgemm_mega_moe_shared requires enable_deepgemm_mega_moe")
    shared = runner.ascend_shared_experts
    if shared is None or shared.parallel_mode().name != "TENSOR_PARALLEL":
        raise ValueError("DeepGEMM fused shared experts require a replicated shared module")
    if runner.routed_input_transform is not None or runner.routed_output_transform is not None:
        raise ValueError("DeepGEMM fused shared experts do not support routed input/output transforms")
    preserve_shared_checkpoint(shared.layer.gate_up_proj)
    preserve_shared_checkpoint(shared.layer.down_proj)
    runner.routed_experts._deepgemm_shared_ref = weakref.ref(shared)
