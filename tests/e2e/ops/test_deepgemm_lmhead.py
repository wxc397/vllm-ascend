# SPDX-License-Identifier: Apache-2.0
"""PCP vocabulary shard projection with changing inputs during graph replay."""

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.deepgemm_lmhead import project


def test_sharded_lmhead_graph_uses_current_hidden_states():
    torch.npu.set_device(0)
    torch.manual_seed(61)
    x = torch.randn((64, 5120), device="npu", dtype=torch.bfloat16)
    weight = torch.randn((32320, 5120), device="npu", dtype=torch.bfloat16) * 0.02
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        project(x, weight)
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = project(x, weight)
    for _ in range(5):
        x.copy_(torch.randn_like(x))
        expected = torch.nn.functional.linear(x, weight)
        output.zero_()
        graph.replay()
        torch.npu.synchronize()
        error = (output.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.005
        assert torch.all(output.argmax(-1) == expected.argmax(-1))
