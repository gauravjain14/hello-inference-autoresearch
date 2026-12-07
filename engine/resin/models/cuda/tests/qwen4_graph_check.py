"""Captured CUDA-graph replay against eager for the Qwen4 fused-kernel benches (GPU)."""

from __future__ import annotations

from collections.abc import Callable

import torch


def graph_matches_eager(fn: Callable[..., torch.Tensor], inputs: tuple, fresh: tuple) -> bool:
    """Capture ``fn(*inputs)`` in a CUDA graph, copy ``fresh`` into ``inputs`` in place,
    replay, and compare with eager ``fn`` on the new values bit for bit.

    The eager output must also change with the new values, so a replay that kept the
    capture-time result (or read addresses other than its inputs) cannot pass.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        before = fn(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn(*inputs)
    for tensor, value in zip(inputs, fresh, strict=True):
        tensor.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    eager = fn(*inputs)
    return bool(torch.equal(captured, eager)) and not torch.equal(before, eager)
