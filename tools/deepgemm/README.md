# DeepSeek V4.1 Flash on Ascend 950

This branch integrates optional DeepInfer operators with the vLLM-Ascend plugin.
The integration is based on vLLM-Ascend `366e3ea11` and vLLM `62d4bc3c7`.
It contains the model adapters, in-tree Triton index cache helpers, build
tools, tests and runtime switches. It does not ship external operator sources,
patches for external repositories, compiled binaries or model weights.

## Backend

Use a separate checkout of DeepGEMM-Ascend at
`2d75e60ac6e704846996e0d2a0d7a2621c0f6d83` with its deep-jit and magic_enum
submodules initialized. The revision supplies Wv/O. Use a prepared backend
with 28-core MegaMHC and MegaMoE support and UB_MEM layer discovery for
the four-device profile. The QKV LoRA experiment also requires the matching
28-core implementation. Those native changes must be supplied separately.

Use a dedicated build environment with access to the serving Torch and CANN
versions, GCC 14, elfutils development headers and the dependencies in
`tools/deepgemm/requirements-build.txt`. From the vLLM-Ascend checkout run

```sh
python tools/deepgemm/build_wvo_backend.py /path/to/DeepGEMM-Ascend /path/to/build --install
```

The script checks the base revision, adapts the SDK include path in the
dedicated deep-jit checkout and stages the generated extension and JIT headers
under `vllm_ascend/third_party/deep_gemm`. Rebuild for each Torch, CANN and
host ABI combination. Start new workers after staging. Avoid importing
a second DeepGEMM extension in the same process.

## Four-rank configuration

Use TP1, PP1, DP4, PCP1 and expert parallelism with linear placement.
For 256 requests in flight, direct up to 64 to each DP rank. The long-output
experiment uses a per-rank token budget of 2560, a maximum of 64 sequences,
DSpark with three draft tokens, prefix caching and chunked prefill.
Enable language-model-only mode for text routing. Set the same additional
configuration on every worker.

```json
{
  "enable_fused_mc2": 0,
  "multistream_overlap_shared_expert": false,
  "enable_pcp_o_proj_weight_sharding": false,
  "enable_deepgemm_wo_projection": true,
  "enable_deepgemm_mega_mhc": true,
  "enable_deepgemm_mega_moe": true,
  "enable_deepgemm_mega_moe_shared": true,
  "enable_deepgemm_mega_gate": true,
  "enable_deepgemm_lmhead": true
}
```

The six DeepGEMM flags default to false. Shared-expert fusion is part
of MegaMoE. MegaGate requires both MoE flags. The main model defaults to
the existing attention path. Leave the DI151 environment switches unset
for the five-operator configuration. Dispatch depends on the input shape,
weight format and parallel layout. Verify kernel use in a trace for each
workload.

## Experimental extensions

PCP4 C2 projection targets 64 local rows with packed BF16 weights. Additional
paths cover QKV LoRA, cross-layer mHC, FP8 handoff, draft projections, MQA
indexing and native KV cache operations. Some paths need matching FlashMLA,
DeepSelect and TileKernels builds. For `DI151_NATIVE=1`, point
`DI151_TILELANG_OPS_DIR` at the `deepinfer/model_executor/layers/tilelang_ops`
directory from DeepInfer revision `a679bb86ce36e883a98a97733492b686e5b9a08e`.
Keep the source hashes pinned. Mixed prefill and decode require separate
validation before using these extensions.

## Independent performance experiments

- `DI151_PREFILL_BMM=1` uses FP32 BMM for eligible 10240-row C2 prefill
  projections. This is distinct from the 64-row PCP4 BF16 projection.
- `DI151_PREFILL_PAD=1` uses a masked selection for BF16 PCP1 MegaMHC inputs.
  The mask still clears non-finite padding. This can also affect short batches.
- `DI151_MOE_LL=1` opts eligible EP4, DP4, PCP1 main-model experts into
  low-latency scheduling at a registered capacity up to 2560. Keep the setting
  identical across the expert group. Larger prefill budgets use automatic selection.

The final worker change backports the A5 FP32/ND policy from vLLM-Ascend
`21b20d7e5`. When no cube math type is set and HF32 is disabled, it selects
`KEEP_DTYPE` for the worker. It can affect FP32 projections beyond C2.
Leave BMM disabled when assessing this change. For a control with the original
worker policy use the parent of the worker commit.
