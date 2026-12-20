"""Check and time Qwen4's fused hyper-connection decode on one GPU (no engine build).

For decode batches 1, 8 and 16 at the model's shapes (hidden 2048, 4 streams, low
rank 256) it compares the Triton path (``hyper_decode``) with the reference chain
(``Qwen4GatedResidual.forward`` + ``inject`` as PyTorch ops), then captures 81 HC
calls (one decode step: 40 layers x attn/mlp + the final mixer) of each path in a
CUDA graph and times the replays. Writes JSON to ``--out``.

    python tests/bench_qwen4_hyper.py --out results/hc.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_PATH = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "hyper.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_hyper_bench", _PATH)
hyper_ops = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = hyper_ops
_SPEC.loader.exec_module(hyper_ops)

HIDDEN, STREAMS, LOWRANK, EPS, CALLS = 2048, 4, 256, 1e-6, 81


def _weights(generator):
    width = HIDDEN * STREAMS

    def normal(*shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to("cuda", torch.bfloat16)

    norm = normal(width, scale=0.1)
    down = normal(LOWRANK, width, scale=width**-0.5)
    up = normal(width, LOWRANK, scale=LOWRANK**-0.5)
    inject = normal(STREAMS, width, scale=width**-0.5)
    return norm, down, up, inject, torch.cat((down, inject))


def _reference(hyper, output, weights):
    """One reference HC followed by its inject (the eager prompt path's ops)."""
    norm, down, up, inject, _ = weights
    grouped = hyper.float().unflatten(-1, (-1, HIDDEN))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + EPS)
    normed = (normalized.flatten(-2) * (1.0 + norm.float())).to(hyper.dtype)
    mix = F.silu(F.linear(normed, down) / STREAMS)
    mix = torch.sigmoid(F.linear(mix, up))
    shape = (STREAMS, HIDDEN)
    mixed = (mix.unflatten(-1, shape) * normed.unflatten(-1, shape)).mean(-2)
    gates = 2 * torch.sigmoid(F.linear(normed, inject) / STREAMS)
    return hyper + (output.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2), mixed


def _fused(hyper, pending, weights):
    norm, _, up, _, projection = weights
    return hyper_ops.hyper_decode(
        hyper, pending, norm_weight=norm, eps=EPS, streams=STREAMS,
        projection=projection, up_weight=up,
    )


def _time_graph(body, repeats=50):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()  # compile / warm up outside capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for _ in range(5):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def run(rows: int, calls: int) -> dict:
    generator = torch.Generator().manual_seed(rows)
    weights = _weights(generator)
    hyper = torch.randn(rows, HIDDEN * STREAMS, generator=generator).to("cuda", torch.bfloat16)
    output = torch.randn(rows, HIDDEN, generator=generator).to("cuda", torch.bfloat16)
    logits = F.linear(hyper_ops.inject_norm_reference(hyper, None, weights[0], EPS, STREAMS)[1], weights[3])

    # Correctness: the fused HC with a pending inject vs reference inject then HC.
    want_state = hyper_ops.apply_pending(hyper, (output, logits), STREAMS)
    _, want_mixed = _reference(want_state, output, weights)
    got_state, got_mixed, got_logits = _fused(hyper, (output, logits), weights)
    errors = {
        "state_max_abs": float((got_state.float() - want_state.float()).abs().max()),
        "mixed_max_abs": float((got_mixed.float() - want_mixed.float()).abs().max()),
        "mixed_ref_max": float(want_mixed.float().abs().max()),
        "mixed_mismatch_frac": float((got_mixed != want_mixed).float().mean()),
        "logits_shape": list(got_logits.shape),
    }

    def eager_step():
        state = hyper
        for _ in range(calls):
            state, _ = _reference(state, output, weights)

    def fused_step():
        state, pending = hyper, (output, logits)
        for _ in range(calls):
            state, _, new_logits = _fused(state, pending, weights)
            pending = (output, new_logits)

    return {
        "rows": rows,
        **errors,
        "eager_step_ms": _time_graph(eager_step),
        "fused_step_ms": _time_graph(fused_step),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", default="1,8,16", help="comma-separated row counts (prompt sizes: 2048,8192)")
    parser.add_argument("--calls", type=int, default=CALLS, help="HC calls per timed graph (81 = one forward)")
    args = parser.parse_args()
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "calls_per_step": args.calls,
        "cases": [run(int(rows), args.calls) for rows in args.rows.split(",")],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
