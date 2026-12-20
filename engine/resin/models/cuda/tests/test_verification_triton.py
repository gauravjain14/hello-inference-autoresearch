"""Streaming Triton speculative rejection sampling (resin.backend.cuda.verification_triton).

Runs on CUDA (with CUDA graph capture/replay parity) or on a CPU-only host via Triton's
interpreter (TRITON_INTERPRET=1, set before Triton is imported). Covers:
- RESIN_SPEC_VERIFY_TRITON feature gate (default off -> decide_reference; invalid raises)
- Bit-exact parity with verification.decide_reference across greedy rows, stochastic accept/reject,
  p == q, wider target vocabulary, empty batch / zero width, and non-contiguous strides
- Residual CDF boundary where all positive residual mass lies strictly before vocab - 1 and
  u_residual approaches 1.0 (never falls back to zero-mass vocab - 1)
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
DEVICE = "cuda" if CUDA and not INTERPRET else "cpu"
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET), reason="CUDA, or a CPU process where this module imports Triton first"
)


def _load_modules():
    root = Path(__file__).resolve().parents[3] / "resin" / "backend" / "cuda"
    v_spec = importlib.util.spec_from_file_location("verification_under_test", root / "verification.py")
    v_mod = importlib.util.module_from_spec(v_spec)
    sys.modules[v_spec.name] = v_mod
    v_spec.loader.exec_module(v_mod)

    t_spec = importlib.util.spec_from_file_location(
        "verification_triton_under_test", root / "verification_triton.py"
    )
    t_mod = importlib.util.module_from_spec(t_spec)
    sys.modules[t_spec.name] = t_mod
    t_spec.loader.exec_module(t_mod)
    return v_mod, t_mod


def test_triton_switch_defaults_off_and_validates(monkeypatch):
    ver_mod, _ = _load_modules()
    monkeypatch.delenv(ver_mod.TRITON_ENV, raising=False)
    assert ver_mod.triton_enabled() is False
    monkeypatch.setenv(ver_mod.TRITON_ENV, "0")
    assert ver_mod.triton_enabled() is False
    monkeypatch.setenv(ver_mod.TRITON_ENV, "1")
    assert ver_mod.triton_enabled() is True
    monkeypatch.setenv(ver_mod.TRITON_ENV, "true")
    with pytest.raises(ValueError, match=ver_mod.TRITON_ENV):
        ver_mod.triton_enabled()


def test_decide_triton_parity_boundary_and_graph():
    ver_mod, tri_mod = _load_modules()
    device = DEVICE
    torch.manual_seed(42)

    # Mixed batch exercising: greedy exact match, stochastic accept, stochastic reject + residual,
    # p == q zero residual, u_accept == 0, wider target vocab, and non-multiple-of-tile vocab.
    rows, width, vocab = 7, 3, 2113
    draft_logits = torch.randn(rows, width, vocab, device=device, dtype=torch.bfloat16)
    target_logits = torch.randn(rows, width + 1, vocab + 31, device=device, dtype=torch.bfloat16)
    drafts = torch.randint(0, vocab, (rows, width), device=device, dtype=torch.long)
    targets = torch.randint(0, vocab, (rows, width + 1), device=device, dtype=torch.long)
    temperatures = torch.tensor([0.0, 1.0, 0.7, 1.0, 1.2, 1.0, 1.0], device=device, dtype=torch.float32)
    rejection_rows = torch.tensor([False, True, True, True, True, True, True], device=device, dtype=torch.bool)
    u_accept = torch.rand(rows, width, device=device, dtype=torch.float64)
    u_residual = torch.rand(rows, width, device=device, dtype=torch.float64)

    # Row 0 (greedy): exact match on draft 0, mismatch on draft 1.
    targets[0, 0] = drafts[0, 0]
    targets[0, 1] = (drafts[0, 1] + 1) % vocab
    # Row 3: p == q exactly.
    target_logits[3, :width, :vocab] = draft_logits[3]
    # Row 4: u_accept == 0.0 accepts all drafts regardless of p/q.
    u_accept[4].zero_()
    # Rows 5 & 6: F4 boundary — draft 0 is rejected (q(draft) >> p(draft)), all positive residual
    # mass sits strictly in tile 0 at tokens {5, 17} while tokens >= 18 (including vocab - 1) have
    # strictly zero residual mass (p << q). Row 5 tests u_residual = 1.0; Row 6 tests u_residual =
    # 1.0 + 1e-12 (simulating FP64 sum-vs-cumsum overshoot). Both MUST pick token 17, NEVER vocab - 1!
    for r, u_val in ((5, 1.0), (6, 1.0 + 1e-12)):
        draft_logits[r, 0].zero_()
        target_logits[r, 0, :vocab].fill_(-20.0)
        draft_logits[r, 0, 3] = 8.0
        target_logits[r, 0, 3] = -20.0
        target_logits[r, 0, 5] = 4.0
        target_logits[r, 0, 17] = 4.0
        drafts[r, 0] = 3
        targets[r, 0] = 99
        u_accept[r, 0] = 0.99
        u_residual[r, 0] = u_val

    ref_acc, ref_bonus = ver_mod.decide_reference(
        drafts, draft_logits, targets, target_logits, temperatures, rejection_rows, u_accept, u_residual
    )
    got_acc, got_bonus = tri_mod.decide_triton(
        drafts, draft_logits, targets, target_logits, temperatures, rejection_rows, u_accept, u_residual
    )
    torch.testing.assert_close(got_acc[:5], ref_acc[:5], atol=0, rtol=0)
    torch.testing.assert_close(got_bonus[:5], ref_bonus[:5], atol=0, rtol=0)
    for r in (5, 6):
        assert int(got_acc[r].item()) == 0
        assert int(got_bonus[r].item()) == 17, (
            f"row {r}: expected last positive-mass token 17, got {int(got_bonus[r].item())}"
        )

    # Boundary shapes: rows == 0 and width == 0.
    empty_acc, empty_bonus = tri_mod.decide_triton(
        drafts[:0], draft_logits[:0], targets[:0], target_logits[:0],
        temperatures[:0], rejection_rows[:0], u_accept[:0], u_residual[:0],
    )
    assert empty_acc.shape == (0,) and empty_bonus.shape == (0,)
    zero_acc, zero_bonus = tri_mod.decide_triton(
        drafts[:, :0], draft_logits[:, :0], targets[:, :1], target_logits[:, :1],
        temperatures, rejection_rows, u_accept[:, :0], u_residual[:, :0],
    )
    assert bool((zero_acc == 0).all().item())
    torch.testing.assert_close(zero_bonus, targets[:, 0], atol=0, rtol=0)

    # On CUDA, verify CUDA graph capture + replay matches eager bit-for-bit.
    if device == "cuda":
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            tri_mod.decide_triton(
                drafts, draft_logits, targets, target_logits, temperatures, rejection_rows, u_accept, u_residual
            )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_acc, g_bonus = tri_mod.decide_triton(
                drafts, draft_logits, targets, target_logits, temperatures, rejection_rows, u_accept, u_residual
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(g_acc, got_acc, atol=0, rtol=0)
        torch.testing.assert_close(g_bonus, got_bonus, atol=0, rtol=0)
