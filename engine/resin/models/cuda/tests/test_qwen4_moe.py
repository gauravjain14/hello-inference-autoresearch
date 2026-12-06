"""Qwen4 routed experts: fused SwiGLU/quant epilogue and combine against the op chain.

CPU: the combine's torch fallback is the stand-in's expression. GPU: the checks of
``bench_qwen4_moe.py`` (FP8 activations and scales bit for bit, layer output within
one BF16 rounding) at decode (16-row tiles) and prompt (64-row tiles) route counts.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parent / "bench_qwen4_moe.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_moe_bench_for_test", _PATH)
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)


def test_combine_fallback_matches_reference_expression():
    generator = torch.Generator().manual_seed(0)
    tokens, top_k = 3, bench.TOP_K
    down = torch.randn(tokens * top_k, 256, generator=generator).bfloat16()
    shared = torch.randn(tokens, 256, generator=generator).bfloat16()
    gate = torch.randn(tokens, 1, generator=generator).bfloat16()
    routed = down.view(tokens, top_k, -1).float().sum(1).bfloat16()
    want = routed + torch.sigmoid(gate) * shared
    assert torch.equal(bench.moe.combine_routes(down, top_k, shared, gate), want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("tokens", [1, 16, 200])
def test_fused_matches_chain(tokens):
    result = bench.check(tokens)
    assert bench.passed(result), result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("tokens", [1, 16, 200])
def test_graph_replay_equals_eager(tokens):
    result = bench.graph_check(tokens)
    assert result["graph_equals_eager"], result
