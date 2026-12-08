"""Varlen Triton Gated DeltaNet scan (``gdn_prefill._gdn_varlen_recurrent_kernel``).

Verifies ``gdn_varlen_recurrent`` against ``gdn_varlen_recurrent_reference`` on both
single-row and ragged multi-row packed inputs with non-zero initial state and GQA
(``HV > HK``) and multiple ``V`` tiles (``V > _BV``).

On a CPU-only host the Triton kernel runs via Triton's interpreter on FP32 tensors
(``TRITON_INTERPRET=1``, set before importing Triton). On CUDA it additionally runs
BF16 inputs at full Qwen4 head geometry (``HK=16, HV=32, K=128, V=128``) and verifies
against ``fla.ops.gated_delta_rule.chunk_gated_delta_rule`` when installed.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if CUDA and not INTERPRET else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET),
    reason="CUDA, or a CPU process where this module imports Triton first",
)


def _load():
    path = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "gdn_prefill.py"
    spec = importlib.util.spec_from_file_location("qwen4_gdn_prefill_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_inputs(
    lengths: tuple[int, ...],
    *,
    hk: int,
    hv: int,
    k_dim: int,
    v_dim: int,
    dtype: torch.dtype,
    device: str,
    seed: int,
):
    gen = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    q = torch.randn(1, total, hk, k_dim, generator=gen).to(dtype=dtype, device=device)
    k = torch.randn(1, total, hk, k_dim, generator=gen).to(dtype=dtype, device=device)
    v = torch.randn(1, total, hv, v_dim, generator=gen).to(dtype=dtype, device=device)
    g = (-torch.rand(1, total, hv, generator=gen) * 1.5 - 0.05).to(
        dtype=torch.float32, device=device
    )
    beta = torch.sigmoid(torch.randn(1, total, hv, generator=gen)).to(dtype=dtype, device=device)
    h0 = (torch.randn(len(lengths), hv, k_dim, v_dim, generator=gen) * 0.25).to(
        dtype=torch.float32, device=device
    )
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int64, device=device)
    return q, k, v, g, beta, h0, cu_seqlens


@pytest.mark.parametrize(
    "lengths",
    [(1,), (7,), (1, 6, 11)],
    ids=["single_tok", "single_row", "ragged_multi_row"],
)
def test_gdn_varlen_kernel_matches_reference(lengths: tuple[int, ...]):
    module = _load()
    q, k, v, g, beta, h0, cu = _make_inputs(
        lengths,
        hk=2,
        hv=4,
        k_dim=32,
        v_dim=64,  # 2 * _BV: exercises multi-tile V grid
        dtype=DTYPE,
        device=DEVICE,
        seed=41 + sum(lengths),
    )
    out, ht = module.gdn_varlen_recurrent(q, k, v, g, beta, h0, cu)
    ref_out, ref_ht = module.gdn_varlen_recurrent_reference(q, k, v, g, beta, h0, cu)

    assert out.shape == ref_out.shape and out.dtype == DTYPE
    assert ht.shape == ref_ht.shape and ht.dtype == torch.float32
    atol_out = 2e-2 if DTYPE == torch.bfloat16 else 1e-4
    atol_state = 2e-3 if DTYPE == torch.bfloat16 else 1e-4
    torch.testing.assert_close(out.float(), ref_out.float(), atol=atol_out, rtol=1e-2)
    torch.testing.assert_close(ht, ref_ht, atol=atol_state, rtol=1e-3)


@pytest.mark.skipif(DEVICE != "cuda", reason="Full Qwen4 BF16 geometry check requires CUDA")
def test_gdn_varlen_kernel_qwen4_geometry_cuda():
    module = _load()
    q, k, v, g, beta, h0, cu = _make_inputs(
        (1, 5, 10, 23),
        hk=16,
        hv=32,
        k_dim=128,
        v_dim=128,
        dtype=torch.bfloat16,
        device="cuda",
        seed=99,
    )
    out, ht = module.gdn_varlen_recurrent(q, k, v, g, beta, h0, cu)
    ref_out, ref_ht = module.gdn_varlen_recurrent_reference(q, k, v, g, beta, h0, cu)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(ht, ref_ht, atol=2e-3, rtol=1e-3)
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError:
        return
    fla_out, fla_ht = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(out.float(), fla_out.float(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(ht, fla_ht.float(), atol=5e-3, rtol=5e-3)
