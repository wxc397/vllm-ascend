# SPDX-License-Identifier: Apache-2.0
"""Hardware regression for padded MegaGate inputs during full graph replay."""

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.deepgemm import load_deepgemm


def test_mega_gate_nan_padding_in_graph():
    torch.npu.set_device(0)
    backend = load_deepgemm()
    rows, valid_rows, hidden, experts, topk = 8, 3, 5120, 384, 6
    torch.manual_seed(23)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="npu")
    x[valid_rows:] = float("nan")
    weight = torch.randn((experts, hidden), dtype=torch.bfloat16, device="npu") * 0.01
    bias = torch.zeros(experts, device="npu")
    active = torch.arange(rows, device="npu") < valid_rows
    ids = torch.empty((rows, topk), dtype=torch.int64, device="npu")
    weights = torch.empty((rows, topk), device="npu")

    def run():
        backend.bf16_mega_gate(
            x,
            weight,
            topk,
            False,
            0,
            1.0,
            0,
            bias=bias,
            mask=active,
            out=(ids, weights),
        )

    run()
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()
    scores = torch.nn.functional.softplus(torch.nn.functional.linear(x[:valid_rows].float(), weight.float())).sqrt()
    for _ in range(10):
        ids.zero_()
        weights.fill_(1)
        graph.replay()
        torch.npu.synchronize()
        assert torch.all(ids[valid_rows:] == -1)
        assert torch.all(weights[valid_rows:] == 0)
        selected = scores.gather(1, ids[:valid_rows])
        torch.testing.assert_close(
            weights[:valid_rows], selected / selected.sum(dim=-1, keepdim=True), rtol=1e-4, atol=1e-5
        )
