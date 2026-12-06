"""The q/k/indexer RMSNorm + partial rotary kernel (``norms.rms_norm_rope``) in Triton's interpreter (CPU).

The kernel's key output is what the attention layer writes to the KV cache. This runs the kernel itself on a CPU-only
host against the reference chain (one-centered RMSNorm, then ``apply_partial_rotary`` in BF16 math) on the layouts the
model passes: decode rows [B, 1, H, D] as a column slice of a wider projection (token stride from dim 0) and a prompt
[1, T, H, D]. The interpreter must be on before Triton is imported, so this module turns it on when it is the first
to import Triton on a CPU-only host; with CUDA the same kernel is checked by test_qwen4_norms.py.

The interpreter's FP32 -> BF16 store truncates where the GPU rounds to nearest even, and its rsqrt is NumPy's, so the
bound is a few BF16 ulps of the row's magnitude. A wrong rotary partner, sign or rounding point moves elements by
the size of the normalized values (order 1). Negative control: plants/qwen4_rope_partner_index.patch.
"""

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
pytestmark = pytest.mark.skipif(
    CUDA or not INTERPRET, reason="CPU-only host where this module imports Triton first (GPU: test_qwen4_norms.py)"
)

EPS, ROTARY, DIM, HEADS = 1e-6, 16, 32, 2


def _load_bench():
    """Load bench_qwen4_norms.py (and through it norms.py) by path: no engine build needed."""
    path = Path(__file__).resolve().parent / "bench_qwen4_norms.py"
    spec = importlib.util.spec_from_file_location("qwen4_norms_bench_interp", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _problem(batch, tokens, seed):
    generator = torch.Generator().manual_seed(seed)
    # A column slice of a wider projection: rows are not contiguous.
    projected = torch.randn(batch, tokens, HEADS * DIM + 24, generator=generator).bfloat16()
    x = projected[..., : HEADS * DIM].unflatten(-1, (HEADS, DIM))
    weight = (0.1 * torch.randn(DIM, generator=generator)).bfloat16()
    positions = torch.randint(0, 40000, (batch, tokens), generator=generator)
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROTARY, 2, dtype=torch.float32) / ROTARY))
    freqs = positions.float().unsqueeze(-1) * inv_freq
    embedded = torch.cat((freqs, freqs), dim=-1)
    return x, weight, embedded.cos().bfloat16()[:, :, None], embedded.sin().bfloat16()[:, :, None]


@pytest.mark.parametrize("batch, tokens", [(3, 1), (1, 5)])
def test_rms_norm_rope_matches_reference(batch, tokens):
    bench = _load_bench()
    x, weight, cos, sin = _problem(batch, tokens, seed=batch * 10 + tokens)
    got = bench.norms.rms_norm_rope(x, weight, EPS, cos, sin, interpreted=True)
    want = bench.rope_reference(x, weight, EPS, cos, sin)
    assert got.shape == want.shape and got.is_contiguous()
    scale = want.float().abs().amax(-1, keepdim=True)
    diff = (got.float() - want.float()).abs()
    assert bool(torch.isfinite(got.float()).all())
    assert bool((diff <= scale * 2.0**-5).all()), float((diff / scale).max())
