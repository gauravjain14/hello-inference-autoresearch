"""Qwen4's fused hyper-connection decode against a transcription of the reference.

CPU: a chain of two hyper-connections and the final mixer, run through
``hyper_decode`` with each block's gated residual carried as ``pending`` (as
``Qwen4TextModel._decode`` does), must equal the reference ``Qwen4GatedResidual``
+ ``inject`` chain (``modeling_qwen4_exp.py``). On a GPU the Triton kernels are
also compared with the PyTorch forms at the model's shapes (hidden 2048, 4 streams,
low rank 256).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

# Load the module by path: runs without the engine's native build.
_PATH = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "hyper.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_hyper_under_test", _PATH)
hyper_ops = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = hyper_ops
_SPEC.loader.exec_module(hyper_ops)

EPS = 1e-6


def _reference_hc(hyper, weights, streams):
    """Reference Qwen4GatedResidual.forward: (mixed, inject weights or None)."""
    norm_weight, down, up, inject = weights
    hidden = hyper.shape[-1] // streams
    grouped = hyper.float().unflatten(-1, (-1, hidden))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + EPS)
    normed = (normalized.flatten(-2) * (1.0 + norm_weight.float())).to(hyper.dtype)
    mix = F.silu(F.linear(normed, down) / streams)
    mix = torch.sigmoid(F.linear(mix, up))
    shape = (streams, hidden)
    mixed = (mix.unflatten(-1, shape) * normed.unflatten(-1, shape)).mean(-2)
    if inject is None:
        return mixed, None
    return mixed, 2 * torch.sigmoid(F.linear(normed, inject) / streams)


def _reference_inject(hyper, output, weights):
    return hyper + (output.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def _weights(generator, hidden, streams, lowrank, *, combine, device, dtype):
    width = hidden * streams

    def normal(*shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to(device=device, dtype=dtype)

    return (
        normal(width, scale=0.1),
        normal(lowrank, width, scale=width**-0.5),
        normal(width, lowrank, scale=lowrank**-0.5),
        normal(streams, width, scale=width**-0.5) if combine else None,
    )


def _fused(weights):
    norm_weight, down, up, inject = weights
    projection = down if inject is None else torch.cat((down, inject))
    return {"norm_weight": norm_weight, "eps": EPS, "projection": projection, "up_weight": up}


def _block(mixed, mixing):
    """A stand-in attention/MLP block: any function of its input."""
    return torch.tanh(mixed.float() @ mixing).to(mixed.dtype)


@pytest.mark.parametrize("rows", [1, 3])
def test_pending_chain_matches_reference(rows):
    hidden, streams, lowrank = 16, 4, 8
    generator = torch.Generator().manual_seed(rows)
    dtype = torch.float32
    first, second, mixer = (
        _weights(generator, hidden, streams, lowrank, combine=combine, device="cpu", dtype=dtype)
        for combine in (True, True, False)
    )
    mixing = torch.randn(hidden, hidden, generator=generator)
    hyper = torch.randn(rows, hidden, generator=generator).repeat(1, streams)

    # Reference: hc -> block -> inject, twice, then the mixer.
    reference = hyper
    expected_mixed = []
    for weights in (first, second):
        mixed, inject = _reference_hc(reference, weights, streams)
        expected_mixed.append(mixed)
        reference = _reference_inject(reference, _block(mixed, mixing), inject)
    expected_hidden, none = _reference_hc(reference, mixer, streams)
    assert none is None

    # Fused: each inject is applied by the next hyper-connection.
    state, pending = hyper, None
    for index, weights in enumerate((first, second)):
        state, mixed, logits = hyper_ops.hyper_decode(
            state, pending, streams=streams, **_fused(weights)
        )
        torch.testing.assert_close(mixed, expected_mixed[index])
        assert logits is not None and logits.shape == (rows, streams)
        pending = (_block(mixed, mixing), logits)
    state, hidden_out, logits = hyper_ops.hyper_decode(
        state, pending, streams=streams, **_fused(mixer)
    )
    assert logits is None
    torch.testing.assert_close(state, reference)
    torch.testing.assert_close(hidden_out, expected_hidden)
    # The PLE flush applies a pending inject on its own: the reference inject.
    output, raw = pending
    torch.testing.assert_close(
        hyper_ops.apply_pending(hyper, pending, streams),
        _reference_inject(hyper, output, 2 * torch.sigmoid(raw / streams)),
    )


def test_projection_rows_are_checked():
    hidden, streams, lowrank = 16, 4, 8
    generator = torch.Generator().manual_seed(0)
    weights = _weights(generator, hidden, streams, lowrank, combine=True, device="cpu", dtype=torch.float32)
    fused = _fused(weights)
    fused["projection"] = fused["projection"][: lowrank + 1]
    with pytest.raises(ValueError, match="projection"):
        hyper_ops.hyper_decode(torch.zeros(1, hidden * streams), None, streams=streams, **fused)


def test_pad_projection():
    projection = torch.randn(260, 64)
    padded = hyper_ops.pad_projection(projection)
    assert padded.shape == (272, 64)
    assert torch.equal(padded[:260], projection) and not padded[260:].any()
    mixer = torch.randn(256, 64)
    assert hyper_ops.pad_projection(mixer) is mixer


def test_prefill_mode_switch(monkeypatch):
    monkeypatch.delenv(hyper_ops.PREFILL_ENV, raising=False)
    assert hyper_ops.prefill_mode() == "reference"
    monkeypatch.setenv(hyper_ops.PREFILL_ENV, "fused")
    assert hyper_ops.prefill_mode() == "fused"
    monkeypatch.setenv(hyper_ops.PREFILL_ENV, "fast")
    with pytest.raises(ValueError, match="RESIN_QWEN4_HC_PREFILL"):
        hyper_ops.prefill_mode()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("rows", [1, 5, 16, 64, 65, 300, 8192])  # > DOWN_MAX_ROWS: cuBLAS up + _gate_mean_kernel
def test_triton_matches_torch_at_model_shapes(rows):
    hidden, streams, lowrank = 2048, 4, 256
    generator = torch.Generator().manual_seed(rows)
    weights = _weights(
        generator, hidden, streams, lowrank, combine=True, device="cuda", dtype=torch.bfloat16
    )
    fused = _fused(weights)
    hyper = torch.randn(rows, hidden * streams, generator=generator).to("cuda", torch.bfloat16)
    output = torch.randn(rows, hidden, generator=generator).to("cuda", torch.bfloat16)
    logits = torch.randn(rows, streams + 3, generator=generator).to("cuda", torch.bfloat16)
    pending = (output, logits[:, 3:])  # strided like the GEMM output slice
    for case in (None, pending):
        got_state, got_normed = hyper_ops.inject_norm(hyper, case, fused["norm_weight"], EPS, streams)
        want_state, want_normed = hyper_ops.inject_norm_reference(
            hyper, case, fused["norm_weight"], EPS, streams
        )
        torch.testing.assert_close(got_state, want_state, atol=2e-2, rtol=1.6e-2)
        torch.testing.assert_close(got_normed, want_normed, atol=2e-2, rtol=1.6e-2)
    _, normed = hyper_ops.inject_norm_reference(hyper, pending, fused["norm_weight"], EPS, streams)
    projected = F.linear(normed, fused["projection"])
    got = hyper_ops.mix_up(projected[:, :lowrank], fused["up_weight"], normed, streams)
    want = hyper_ops.mix_up_reference(projected[:, :lowrank], fused["up_weight"], normed, streams)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=1.6e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("rows", [65, 300, 2048])  # > DOWN_MAX_ROWS: padded cuBLAS down, cuBLAS up + gate_mean
@pytest.mark.parametrize("pdl", [False, True])
def test_prompt_hyper_decode_graph_replay_equals_eager(rows, pdl):
    hidden, streams, lowrank = 2048, 4, 256
    generator = torch.Generator().manual_seed(rows)
    weights = _weights(generator, hidden, streams, lowrank, combine=True, device="cuda", dtype=torch.bfloat16)
    fused = _fused(weights)
    fused["padded_projection"] = hyper_ops.pad_projection(fused["projection"])
    hyper = torch.randn(rows, hidden * streams, generator=generator).to("cuda", torch.bfloat16)
    output = torch.randn(rows, hidden, generator=generator).to("cuda", torch.bfloat16)
    logits = torch.randn(rows, streams, generator=generator).to("cuda", torch.bfloat16)

    def call():
        return hyper_ops.hyper_decode(hyper, (output, logits), streams=streams, pdl=pdl, **fused)

    eager = call()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()  # warm-up off the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    for tensor in captured:
        tensor.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(captured, eager):
        assert torch.equal(got, want)
    # And the eager result is the reference chain's (up to the BF16 rounding of the norm's FP32 math).
    state, normed = hyper_ops.inject_norm_reference(
        hyper, (output, logits), fused["norm_weight"], EPS, streams
    )
    projected = F.linear(normed, fused["projection"])
    mixed = hyper_ops.mix_up_reference(projected[:, :lowrank], fused["up_weight"], normed, streams)
    assert torch.equal(eager[0], state)
    torch.testing.assert_close(eager[1], mixed, atol=2e-2, rtol=1.6e-2)
    torch.testing.assert_close(eager[2], projected[:, lowrank:], atol=2e-2, rtol=1.6e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("rows", [1, 3, 16, 17, 64, 65, 4096])  # > DOWN_MAX_ROWS (the drafter's prompt): F.linear
@pytest.mark.parametrize("pdl", [False, True])
def test_down_projection_matches_linear_at_model_shapes(rows, pdl):
    width, generator = 4 * 2048, torch.Generator().manual_seed(rows)
    counters = hyper_ops.counters_for("cuda")
    for outputs in (256 + 4, 256):  # [down; inject] of a block, the final mixer's down
        normed = torch.randn(rows, width, generator=generator).to("cuda", torch.bfloat16)
        projection = (torch.randn(outputs, width, generator=generator) * width**-0.5).to("cuda", torch.bfloat16)
        got = hyper_ops.down_projection(normed, projection, counters, pdl)
        if rows > hyper_ops.DOWN_MAX_ROWS:
            padded = hyper_ops.down_projection(
                normed, projection, counters, pdl, padded=hyper_ops.pad_projection(projection)
            )
            # Another cuBLAS shape (N padded to a multiple of 16): FP32 accumulation, maybe another order.
            torch.testing.assert_close(padded.float(), got.float(), atol=1e-2, rtol=2.0**-7)
            # Prompt-sized blocks are F.linear itself (whose cuBLAS split-K may reduce in BF16 at these M:
            # 0.019 off FP32 at 4096 rows on H200, j-step-r18-1-11), so compare with that call.
            torch.testing.assert_close(got, F.linear(normed, projection), atol=0.0, rtol=0.0)
            continue
        want = F.linear(normed.float(), projection.float())
        # The BF16 rounding of an FP32 sum.
        torch.testing.assert_close(got.float(), want, atol=1e-3, rtol=2.0**-7)
        assert int(counters.abs().sum()) == 0
