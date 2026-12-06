"""Qwen4 fused per-head norms against the reference op chains (GPU).

The checks of ``bench_qwen4_norms.py``: the GDN gated RMSNorm and the q/k/indexer
one-centered RMSNorm + partial rotary, on the model's strided head views, against the
PyTorch chains: finite, and at most 1e-4 of elements differ (only the sum-of-squares
order and rsqrt differ; ``bench_qwen4_norms.passed``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parent / "bench_qwen4_norms.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_norms_bench_for_test", _PATH)
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
def test_fused_norms_match_reference_chains():
    results = bench.checks()
    assert len(results) == 4 * 2 + len(bench.LAYOUTS) * len(bench.ROPE_CASES)
    failed = [r for r in results if not bench.passed(r)]
    assert not failed, failed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_graph_replay_equals_eager():
    results = bench.graph_checks()
    assert len(results) == 2 * (1 + len(bench.ROPE_CASES))
    failed = [r for r in results if not r["graph_equals_eager"]]
    assert not failed, failed


def test_cpu_inputs_are_refused(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        bench.norms.gated_rms_norm(x, x, torch.ones(128), 1e-6)
