"""GPU check and timing of Qwen4's decode chain with PDL (engine qwen4/hyper.py, qwen4/moe_decode.py).

Checks (bit for bit): the test file's GPU tests (fused MoE vs the engine reference; the HC -> MoE -> HC chain over
layers sharing one set of counters, eager vs PDL vs CUDA-graph replay); then the same chain check on a planted
copy of moe_decode.py whose router never resets its counter, which must fail (the check sees what it claims).

Timing: ``layers`` layers of the chain (distinct expert weights per layer, far beyond L2) in one CUDA graph, as the
engine's decode graph runs them: the engine's reference MoE (torch router + fused_experts_fp8) after the fused HC,
the fused MoE without PDL, the fused MoE with PDL on every chain kernel. Per-layer time = replay / layers, median
of ``reps`` replays; the variants are timed in interleaved rounds so clock drift hits all of them alike.

Usage (repo root as cwd): python kar/bench/qwen4_decode_pdl_check.py --out results/check.json
"""
import argparse
import importlib.util
import json
import statistics
import sys
import traceback
from pathlib import Path

import numpy  # noqa: F401  (numpy before torch: MKL threading layer vs libgomp)
import torch

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "engine/resin/models/cuda/tests/test_qwen4_moe_decode.py"
MOE_DECODE = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4/moe_decode.py"
COUNTER_RESET = "        tl.store(counter_ptr, 0)\n"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_planted(path: Path, name: str, source: str):
    """``source`` as a module; Triton reads kernel source through inspect, so it gets a file of its own."""
    planted = path.parent / f"{name}.py"
    planted.write_text(source)
    return load(planted, name)


try:
    import pytest  # noqa: F401
except ImportError:  # the job image has no pytest: the test module only needs its decorators at import
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    sys.modules["pytest"] = type(sys)("pytest")
    sys.modules["pytest"].mark = _Mark()

test = load(TEST, "qwen4_moe_decode_test_module")


def run(name, fn):
    try:
        return {"name": name, **fn()}
    except Exception as exc:  # report and continue: one failure must not hide the other results
        return {"name": name, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]}


def checks():
    rows_out = []
    for rows in (1, 3, 8, 16, 24, 32, 48, 64):
        def one(rows=rows):
            test.test_matches_engine_reference_on_gpu(rows)
            return {"rows": rows, "pass": True}
        rows_out.append(run(f"reference_match_{rows}", one))
    for rows in (24, 48, 64):
        def hot(rows=rows):
            test.test_hot_expert_collision_over_m_tile_on_gpu(rows)
            return {"rows": rows, "pass": True}
        rows_out.append(run(f"hot_expert_{rows}", hot))
    for rows in (1, 8, 16, 24, 32, 48, 64):
        def chain(rows=rows):
            problems = test.chain_mismatches(test.moe_decode_ops, rows)
            return {"rows": rows, "problems": problems, "pass": not problems}
        rows_out.append(run(f"chain_{rows}", chain))
    return rows_out


def plant_hot_expert_single_tile():
    """Break the M_TILE loop in _w13_kernel so only the first M_TILE routes run: hot_expert_24 must catch it."""
    target = "            for m0 in range(0, count, M_TILE):\n"
    source = MOE_DECODE.read_text()
    if source.count(target) != 2:
        return {"name": "plant_hot_expert_single_tile", "error": f"expected 2 sites, got {source.count(target)}", "caught": False}
    planted = load_planted(
        MOE_DECODE,
        "moe_decode_planted_single_tile",
        source.replace(target, "            for m0 in range(0, M_TILE, M_TILE):\n", 1),
    )
    saved = test.moe_decode_ops
    test.moe_decode_ops = planted
    try:
        test.test_hot_expert_collision_over_m_tile_on_gpu(24)
    except Exception as exc:  # noqa: BLE001
        return {"name": "plant_hot_expert_single_tile", "caught": True, "how": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        test.moe_decode_ops = saved
    return {"name": "plant_hot_expert_single_tile", "caught": False}


def plant_counter_reset():
    """The chain check on a copy of moe_decode.py whose router never resets its counter. Run last: the planted
    kernels read never-written routing tables and can fault, which ends the CUDA context (also a catch)."""
    source = MOE_DECODE.read_text()
    if source.count(COUNTER_RESET) != 1:
        return {"name": "plant_counter_reset", "error": "plant site not found exactly once", "caught": False}
    planted = load_planted(MOE_DECODE, "moe_decode_planted_no_reset", source.replace(COUNTER_RESET, ""))
    try:
        problems = test.chain_mismatches(planted, 8)
    except Exception as exc:  # noqa: BLE001
        return {"name": "plant_counter_reset", "caught": True, "how": f"{type(exc).__name__}: {exc}"[:300]}
    return {"name": "plant_counter_reset", "problems": problems, "caught": bool(problems)}


def make_layers(rows, layers):
    experts = [test._operands(rows, "cuda", seed=300 + i)[1:] for i in range(layers)]
    hc = test.hyper_weights(layers, "cuda")
    hyper_state = (torch.randn(rows, 4 * 2048, device="cuda") * 0.5).bfloat16()
    return experts, hc, hyper_state


def chain(experts, hc, hyper_state, counters, moe, pdl):
    pending = None
    for (norm_weight, projection, up_weight), operands in zip(hc, experts):
        hyper_state, mixed, logits = test.hyper_ops.hyper_decode(
            hyper_state, pending, norm_weight=norm_weight, eps=1e-6, streams=4, projection=projection,
            up_weight=up_weight, pdl=pdl,
        )
        pending = (moe(mixed, operands, counters, pdl), logits)
    return pending[0]


VARIANTS = {
    "reference_moe": (lambda x, ops, c, pdl: test._engine_reference(x, *ops), False),
    "fused": (lambda x, ops, c, pdl: test.moe_decode_ops.moe_decode(x, *ops, counters=c, pdl=pdl), False),
    "fused_pdl": (lambda x, ops, c, pdl: test.moe_decode_ops.moe_decode(x, *ops, counters=c, pdl=pdl), True),
}


def timing(rows, layers, reps, rounds):
    experts, hc, hyper_state = make_layers(rows, layers)
    graphs = {}
    for name, (moe, pdl) in VARIANTS.items():
        counters = test.moe_decode_ops.counters_for("cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            chain(experts, hc, hyper_state, counters, moe, pdl)
            with torch.cuda.graph(graph, stream=stream):
                chain(experts, hc, hyper_state, counters, moe, pdl)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graphs[name] = graph
    times = {name: [] for name in graphs}
    for _ in range(rounds):
        for name, graph in graphs.items():
            graph.replay()  # warm
            for _ in range(reps):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end) * 1000.0 / layers)
    out = {name: {"us_per_layer_median": statistics.median(t), "us_per_layer_min": min(t), "n": len(t)}
           for name, t in times.items()}
    # Kernel launches per layer in each graph (torch profiler over one replay).
    for name, graph in graphs.items():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            graph.replay()
            torch.cuda.synchronize()
        kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        out[name]["kernels_per_layer"] = len(kernels) / layers
    del graphs, experts
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    import triton

    result = {"torch": torch.__version__, "triton": triton.__version__, "device": torch.cuda.get_device_name()}
    result["checks"] = checks()
    print(json.dumps(result["checks"]), flush=True)
    result["timing"] = {}
    for rows in (1, 8, 16, 24, 32, 48, 64):
        result["timing"][str(rows)] = run(f"timing_{rows}", lambda rows=rows: timing(
            rows, args.layers, args.reps, args.rounds))
        print(rows, json.dumps(result["timing"][str(rows)]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))  # before the plant, which may end the process
    result["plant_hot_expert"] = plant_hot_expert_single_tile()
    print(json.dumps(result["plant_hot_expert"]), flush=True)
    result["plant"] = plant_counter_reset()
    print(json.dumps(result["plant"]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
