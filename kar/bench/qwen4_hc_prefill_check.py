"""Check and time the prompt-sized fused hyper-connection (RESIN_QWEN4_HC_PREFILL=fused) on one GPU.

For T prompt rows at the model's shapes (hidden 2048, 4 streams, low rank 256):
- correctness: ``hyper_decode`` with a pending inject vs the engine's prefill ops (``inject`` then
  ``Qwen4GatedResidual.forward``): the new hyper state must be bit-equal, mixed within BF16 rounding flips; the
  prompt mix_up kernel vs its PyTorch form on the same projections;
- graph == eager: one fused HC call replayed in a CUDA graph is bit-equal to the eager call;
- timing (CUDA graphs, ``--calls`` chained calls): the reference ops, the fused chain, and its parts (inject_norm,
  the F.linear down|inject GEMM, the prompt mix_up kernel, and the decode-tile mix_up it replaces at these rows).

    python qwen4_hc_prefill_check.py --out results/hc_prefill.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
QWEN4 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4"
_SPEC = importlib.util.spec_from_file_location("qwen4_hyper_prefill_check", QWEN4 / "hyper.py")
hyper_ops = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = hyper_ops
_SPEC.loader.exec_module(hyper_ops)

HIDDEN, STREAMS, LOWRANK, EPS = 2048, 4, 256, 1e-6
WIDTH = HIDDEN * STREAMS


def weights(generator):
    def normal(*shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to("cuda", torch.bfloat16)

    norm = normal(WIDTH, scale=0.1)
    down = normal(LOWRANK, WIDTH, scale=WIDTH**-0.5)
    up = normal(WIDTH, LOWRANK, scale=LOWRANK**-0.5)
    inject = normal(STREAMS, WIDTH, scale=WIDTH**-0.5)
    return norm, down, up, inject, torch.cat((down, inject))


def reference_step(hyper, output, gates, w):
    """The engine's prefill ops: inject (previous block) then Qwen4GatedResidual.forward."""
    norm, down, up, inject, _ = w
    hyper = hyper + (output.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2)
    grouped = hyper.float().unflatten(-1, (-1, HIDDEN))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + EPS)
    normed = (normalized.flatten(-2) * (1.0 + norm.float())).to(hyper.dtype)
    mix = F.silu(F.linear(normed, down) / STREAMS)
    mix = torch.sigmoid(F.linear(mix, up))
    shape = (STREAMS, HIDDEN)
    mixed = (mix.unflatten(-1, shape) * normed.unflatten(-1, shape)).mean(-2)
    new_gates = 2 * torch.sigmoid(F.linear(normed, inject) / STREAMS)
    return hyper, mixed, new_gates


def fused_step(hyper, pending, w):
    norm, _, up, _, projection = w
    padded = PADDED.setdefault(projection.data_ptr(), hyper_ops.pad_projection(projection))
    return hyper_ops.hyper_decode(
        hyper, pending, norm_weight=norm, eps=EPS, streams=STREAMS, projection=projection, up_weight=up,
        padded_projection=padded,
    )


PADDED = {}  # padded copy per projection (the engine keeps one storage; here built once per weight)


def time_graph(body, repeats=20):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for _ in range(3):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / repeats
    del graph
    torch.cuda.empty_cache()
    return ms


def run(rows, calls):
    generator = torch.Generator().manual_seed(rows)
    w = weights(generator)
    norm, down, up, inject, projection = w
    hyper = torch.randn(rows, WIDTH, generator=generator).to("cuda", torch.bfloat16)
    output = torch.randn(rows, HIDDEN, generator=generator).to("cuda", torch.bfloat16)
    logits = (torch.randn(rows, STREAMS, generator=generator) * 2).to("cuda", torch.bfloat16)
    gates = 2 * torch.sigmoid(logits / STREAMS)

    want_state, want_mixed, want_gates = reference_step(hyper, output, gates, w)
    got_state, got_mixed, got_logits = fused_step(hyper, (output, logits), w)
    got_gates = 2 * torch.sigmoid(got_logits / STREAMS)
    _, normed = hyper_ops.inject_norm_reference(want_state, None, norm, EPS, STREAMS)
    projected = F.linear(normed, projection)
    kernel_mix = hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS)
    torch_mix = hyper_ops.mix_up_reference(projected[:, :LOWRANK], up, normed, STREAMS)
    result = {
        "rows": rows,
        "state_bit_equal": bool(torch.equal(got_state, want_state)),
        "mixed_max_abs": float((got_mixed.float() - want_mixed.float()).abs().max()),
        "mixed_ref_max": float(want_mixed.float().abs().max()),
        "mixed_mismatch_frac": float((got_mixed != want_mixed).float().mean()),
        "gates_max_abs": float((got_gates.float() - want_gates.float()).abs().max()),
        "mix_kernel_max_abs": float((kernel_mix.float() - torch_mix.float()).abs().max()),
        "mix_kernel_mismatch_frac": float((kernel_mix != torch_mix).float().mean()),
    }

    # graph == eager, bit for bit, for one fused call.
    captured = {}

    def one():
        captured["out"] = fused_step(hyper, (output, logits), w)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        one()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        one()
    graph.replay()
    torch.cuda.synchronize()
    replay_state, replay_mixed, replay_logits = captured["out"]
    result["graph_equals_eager"] = bool(
        torch.equal(replay_state, got_state)
        and torch.equal(replay_mixed, got_mixed)
        and torch.equal(replay_logits, got_logits)
    )
    del graph, captured
    torch.cuda.empty_cache()

    def reference_chain():
        state = hyper
        for _ in range(calls):
            state, _, _ = reference_step(state, output, gates, w)

    def fused_chain():
        state, pending = hyper, (output, logits)
        for _ in range(calls):
            state, _, new_logits = fused_step(state, pending, w)
            pending = (output, new_logits)

    pending = (output, logits)
    result["reference_ms_per_call"] = time_graph(reference_chain) / calls
    result["fused_ms_per_call"] = time_graph(fused_chain) / calls
    result["inject_norm_ms"] = time_graph(lambda: hyper_ops.inject_norm(hyper, pending, norm, EPS, STREAMS))
    result["down_linear_ms"] = time_graph(lambda: F.linear(normed, projection))
    result["mix_up_prompt_ms"] = time_graph(lambda: hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS))
    saved = hyper_ops.DOWN_MAX_ROWS
    hyper_ops.DOWN_MAX_ROWS = 1 << 30  # route these rows to the decode tiles, for comparison only
    try:
        result["mix_up_decode_tiles_ms"] = time_graph(
            lambda: hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS)
        )
    finally:
        hyper_ops.DOWN_MAX_ROWS = saved
    # Rooflines (calculated): bytes at 4.36 TB/s, GEMM FLOPs at 777.7 TFLOP/s.
    result["floor_us_per_call"] = max(
        rows * 2 * (2 * WIDTH + 2 * HIDDEN) / 4.36e6, 2 * rows * WIDTH * (2 * LOWRANK + STREAMS) / 777.7e6
    )
    return result


# (rows, columns, k step, warps, stages) of the prompt mix_up kernel
# j-kernels-r18-1-19 swept 12 configs (best (128, 64, 64, 8, 2): 0.297 ms at 8192 rows); these are its neighbours.
SWEEP = [
    (128, 64, 64, 8, 2), (128, 64, 64, 8, 3), (128, 64, 32, 8, 3), (64, 64, 64, 4, 3), (256, 32, 64, 8, 2),
    (128, 64, 128, 8, 1),
]
SWEEP_NAMES = ("_PROMPT_ROWS", "_PROMPT_COLUMNS", "_PROMPT_K", "_PROMPT_WARPS", "_PROMPT_STAGES")


def sweep(rows):
    """Prompt mix_up configs (vs the torch form) and down|inject GEMM layouts at ``rows``."""
    generator = torch.Generator().manual_seed(rows + 1)
    norm, down, up, inject, projection = weights(generator)
    normed = torch.randn(rows, WIDTH, generator=generator).to("cuda", torch.bfloat16)
    projected = F.linear(normed, projection)
    want = hyper_ops.mix_up_reference(projected[:, :LOWRANK], up, normed, STREAMS)
    saved = tuple(getattr(hyper_ops, name) for name in SWEEP_NAMES)
    out = {"rows": rows, "mix": [], "down": {}}
    try:
        for config in SWEEP:
            for name, value in zip(SWEEP_NAMES, config):
                setattr(hyper_ops, name, value)
            entry = {"config": config}
            try:
                got = hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS)
                entry["mismatch_frac"] = float((got != want).float().mean())
                entry["max_abs"] = float((got.float() - want.float()).abs().max())
                entry["ms"] = time_graph(lambda: hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS))
                entry["tflops"] = 2 * rows * WIDTH * LOWRANK / entry["ms"] / 1e9
            except Exception as error:  # a config that does not compile (shared memory) is reported, not fatal
                entry["error"] = f"{type(error).__name__}: {str(error)[:200]}"
            out["mix"].append(entry)
            print(json.dumps(entry), flush=True)
    finally:
        for name, value in zip(SWEEP_NAMES, saved):
            setattr(hyper_ops, name, value)
    hyper_ops._PROMPT_MIX = "cublas"
    try:
        got = hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS)
        entry = {"config": "cublas+gate_mean", "mismatch_frac": float((got != want).float().mean()),
                 "max_abs": float((got.float() - want.float()).abs().max()),
                 "ms": time_graph(lambda: hyper_ops.mix_up(projected[:, :LOWRANK], up, normed, STREAMS))}
        activated = F.silu(projected[:, :LOWRANK] / STREAMS)
        entry["silu_ms"] = time_graph(lambda: F.silu(projected[:, :LOWRANK] / STREAMS))
        entry["up_linear_ms"] = time_graph(lambda: F.linear(activated, up))
        up_out = F.linear(activated, up)
        mixed = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        gate = {}
        for columns, warps in ((256, 4), (512, 4), (1024, 8), (2048, 8), (128, 1), (256, 2)):
            def launch(columns=columns, warps=warps):
                hyper_ops._gate_mean_kernel[(rows, HIDDEN // columns)](
                    up_out, normed, mixed, HIDDEN=HIDDEN, STREAMS=STREAMS, BLOCK_COLUMNS=columns, USE_PDL=False,
                    num_warps=warps,
                )
            gate[f"{columns}x{warps}"] = time_graph(launch)
        entry["gate_mean_ms"] = gate
        out["mix"].append(entry)
        print(json.dumps(entry), flush=True)
    finally:
        hyper_ops._PROMPT_MIX = "tiles"
    padded = {n: torch.cat((projection, projection.new_zeros(n - projection.shape[0], WIDTH))) for n in (272, 320, 384)}
    out["down"]["n260"] = time_graph(lambda: F.linear(normed, projection))
    out["down"]["n256"] = time_graph(lambda: F.linear(normed, down))
    out["down"]["n4"] = time_graph(lambda: F.linear(normed, inject))
    for n, weight in padded.items():
        out["down"][f"n{n}_padded"] = time_graph(lambda weight=weight: F.linear(normed, weight))
    print(json.dumps(out["down"]), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", default="65,300,2048,8192")
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--sweep-rows", default="", help="comma-separated rows for the mix_up / down sweep")
    args = parser.parse_args()
    cases = []
    for rows in filter(None, args.rows.split(",")):
        cases.append(run(int(rows), args.calls))
        print(json.dumps(cases[-1]), flush=True)
    sweeps = [sweep(int(rows)) for rows in filter(None, args.sweep_rows.split(","))]
    results = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "calls": args.calls,
               "cases": cases, "sweeps": sweeps}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
