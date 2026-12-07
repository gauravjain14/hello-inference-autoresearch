"""GPU check and timing of Qwen4's hyper-connection (HC) decode with its own down-projection GEMV (qwen4/hyper.py).

Checks: the GPU tests of test_qwen4_hyper.py (inject_norm / mix_up vs PyTorch, down_projection vs F.linear with and
without PDL, two calls on one counter set); the PDL contract of hyper.py's kernels (test_qwen4_moe_decode's
``_pdl_violations``); the HC -> MoE chain bit for bit eager / eager+PDL / graph / graph+PDL at 1, 3, 8, 16 rows with
HC and MoE counters zero afterwards; and a planted copy of hyper.py whose down kernel never resets its counter, which
must fail (the check sees what it claims).

Timing (``layers`` layers of HC -> fused MoE, distinct weights per layer, PDL on, one CUDA graph; median of replays
in interleaved rounds): the HC as it was at 80610dd (inject_norm, cuBLAS F.linear, the 4-dot mix_up) against the new
HC at each down split. Then an 81-call HC-only chain (one decode step's HCs) for both, and per-kernel times from the
torch profiler over one replay of the layer chain.

Usage (repo root as cwd): python kar/bench/qwen4_hyper_prefetch_check.py --out results/check.json
"""
import argparse
import importlib.util
import json
import statistics
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy  # noqa: F401  (numpy before torch: MKL threading layer vs libgomp)
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "engine/resin/models/cuda/tests"
HYPER = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4/hyper.py"
COUNTER_RESET = "        tl.store(counter, 0)\n"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    import pytest  # noqa: F401
except ImportError:  # the job image has no pytest: the test modules only need its decorators at import
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    sys.modules["pytest"] = type(sys)("pytest")
    sys.modules["pytest"].mark = _Mark()

moe_test = load(TESTS / "test_qwen4_moe_decode.py", "qwen4_moe_decode_test_module")
hyper_test = load(TESTS / "test_qwen4_hyper.py", "qwen4_hyper_test_module")
hyper_ops = moe_test.hyper_ops
moe_ops = moe_test.moe_decode_ops


# The mix_up kernel as it was at 80610dd (one dot per stream, no weight prefetch), for the "old" HC.
@triton.jit
def _old_mix_up_kernel(projected, projected_stride, up_weight, normed, mixed, rows, HIDDEN: tl.constexpr,
                       LOWRANK: tl.constexpr, STREAMS: tl.constexpr, BLOCK_ROWS: tl.constexpr,
                       BLOCK_COLUMNS: tl.constexpr, USE_PDL: tl.constexpr):
    row_ids = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    inner = tl.arange(0, LOWRANK)
    live = row_ids < rows
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    raw = tl.load(projected + row_ids[:, None] * projected_stride + inner[None, :], mask=live[:, None],
                  other=0.0).to(tl.float32)
    scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
    activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
    total = tl.zeros([BLOCK_ROWS, BLOCK_COLUMNS], dtype=tl.float32)
    for stream in tl.static_range(STREAMS):
        features = stream * HIDDEN + columns
        weight = tl.load(up_weight + features[None, :] * LOWRANK + inner[:, None])
        up = tl.dot(activated, weight).to(tl.bfloat16).to(tl.float32)
        gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
        values = tl.load(normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :], mask=live[:, None],
                         other=0.0).to(tl.float32)
        total += (gate * values).to(tl.bfloat16).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(mixed + row_ids[:, None] * HIDDEN + columns[None, :], (total / STREAMS).to(tl.bfloat16),
             mask=live[:, None])


# The new single-dot mix_up with its weight load after the wait (isolates what the prefetch buys).
@triton.jit
def _mix_after_wait_kernel(projected, projected_stride, up_weight, normed, mixed, rows, HIDDEN: tl.constexpr,
                           LOWRANK: tl.constexpr, STREAMS: tl.constexpr, BLOCK_ROWS: tl.constexpr,
                           BLOCK_COLUMNS: tl.constexpr, USE_PDL: tl.constexpr):
    row_ids = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + tl.program_id(0) * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    inner = tl.arange(0, LOWRANK)
    live = row_ids < rows
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    weight = tl.load(up_weight + features[:, None] * LOWRANK + inner[None, :])
    raw = tl.load(projected + row_ids[:, None] * projected_stride + inner[None, :], mask=live[:, None],
                  other=0.0).to(tl.float32)
    scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
    activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
    up = tl.dot(activated, tl.trans(weight)).to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
    values = tl.load(normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :], mask=live[:, None],
                     other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    products = (gate * values).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(tl.reshape(products, [BLOCK_ROWS, STREAMS, BLOCK_COLUMNS]), axis=1)
    tl.store(mixed + row_ids[:, None] * HIDDEN + columns[None, :], (total / STREAMS).to(tl.bfloat16),
             mask=live[:, None])


def _bench_mix(kernel, projected, up_weight, normed, streams, pdl, warps=4):
    rows, width = normed.shape
    hidden, lowrank = width // streams, up_weight.shape[1]
    mixed = torch.empty((rows, hidden), dtype=normed.dtype, device=normed.device)
    kernel[(hidden // 16, triton.cdiv(rows, 16))](
        projected, projected.stride(0), up_weight, normed, mixed, rows, HIDDEN=hidden, LOWRANK=lowrank,
        STREAMS=streams, BLOCK_ROWS=16, BLOCK_COLUMNS=16, USE_PDL=pdl, num_warps=warps,
        **({"launch_pdl": True} if pdl else {}))
    return mixed


def composed(down, mix, warps=4):
    """An HC from parts: down in ("cublas", "ours"), mix in ("old", "new", "after_wait")."""
    def fn(hyper, pending, *, norm_weight, eps, streams, projection, up_weight, pdl=False, counters=None):
        hyper, normed = hyper_ops.inject_norm(hyper, pending, norm_weight, eps, streams, pdl)
        if down == "cublas":
            projected = torch.nn.functional.linear(normed, projection)
        else:
            projected = hyper_ops.down_projection(normed, projection, counters, pdl)
        lowrank = up_weight.shape[1]
        if mix == "new":
            hyper_ops._MIX_WARPS = warps
            mixed = hyper_ops.mix_up(projected[:, :lowrank], up_weight, normed, streams, pdl)
        else:
            kernel = _old_mix_up_kernel if mix == "old" else _mix_after_wait_kernel
            mixed = _bench_mix(kernel, projected[:, :lowrank], up_weight, normed, streams, pdl, warps)
        logits = projected[:, lowrank:] if projection.shape[0] > lowrank else None
        return hyper, mixed, logits
    return fn


old_hyper_decode = composed("cublas", "old")


def run(name, fn):
    try:
        return {"name": name, **(fn() or {}), "pass": True}
    except Exception as exc:  # report and continue: one failure must not hide the other results
        return {"name": name, "pass": False, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-3000:]}


def checks():
    out = []
    for rows in (1, 5, 16, 300):
        out.append(run(f"hyper_triton_vs_torch_{rows}", lambda r=rows: hyper_test.test_triton_matches_torch_at_model_shapes(r)))
    for rows in (1, 3, 16, 17, 64, 65, 4096):
        for pdl in (False, True):
            out.append(run(f"down_vs_linear_{rows}_pdl{int(pdl)}",
                           lambda r=rows, p=pdl: hyper_test.test_down_projection_matches_linear_at_model_shapes(r, p)))

    def contract():
        problems = moe_test._pdl_violations(hyper_ops)
        if problems:
            raise AssertionError(problems)
    out.append(run("pdl_contract_hyper", contract))
    def prompt_sized(rows=4096):
        """hyper_decode at a drafter-prompt row count (F.linear down) vs the PyTorch forms, graph == eager."""
        norm_weight, projection, up_weight = moe_test.hyper_weights(1, "cuda", seed=11)[0]
        g = torch.Generator(device="cuda").manual_seed(5)
        state = (torch.randn(rows, 4 * 2048, device="cuda", generator=g) * 0.5).bfloat16()
        pending = ((torch.randn(rows, 2048, device="cuda", generator=g) * 0.5).bfloat16(),
                   torch.randn(rows, 4, device="cuda", generator=g).bfloat16())
        kwargs = dict(norm_weight=norm_weight, eps=1e-6, streams=4, projection=projection, up_weight=up_weight,
                      pdl=True, counters=hyper_ops.counters_for("cuda"))
        got_state, got_mixed, got_logits = hyper_ops.hyper_decode(state, pending, **kwargs)
        want_state, normed = hyper_ops.inject_norm_reference(state, pending, norm_weight, 1e-6, 4)
        projected = torch.nn.functional.linear(normed, projection)
        want_mixed = hyper_ops.mix_up_reference(projected[:, :256], up_weight, normed, 4)
        torch.testing.assert_close(got_state, want_state, atol=2e-2, rtol=1.6e-2)
        torch.testing.assert_close(got_mixed, want_mixed, atol=2e-2, rtol=1.6e-2)
        torch.testing.assert_close(got_logits, projected[:, 256:], atol=2e-2, rtol=1.6e-2)
        captured = []
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured.extend(hyper_ops.hyper_decode(state, pending, **kwargs))
        graph.replay()
        torch.cuda.synchronize()
        if not all(torch.equal(a, b) for a, b in zip(captured, (got_state, got_mixed, got_logits))):
            raise AssertionError("graph replay differs from eager at prompt-sized rows")
    out.append(run("prompt_sized_4096", prompt_sized))
    for rows in (1, 3, 8, 16):
        def chain(r=rows):
            problems = moe_test.chain_mismatches(moe_ops, r)
            if problems:
                raise AssertionError(problems)
        out.append(run(f"chain_bitexact_{rows}", chain))
    return out


def plant_counter_reset():
    source = HYPER.read_text()
    if source.count(COUNTER_RESET) != 1:
        return {"name": "plant_counter_reset", "caught": False, "error": "plant site not found exactly once"}
    planted_path = HYPER.parent / "hyper_planted_no_reset.py"
    planted_path.write_text(source.replace(COUNTER_RESET, ""))
    planted = load(planted_path, "hyper_planted_no_reset")
    width, counters = 4 * 2048, planted.counters_for("cuda")
    g = torch.Generator(device="cuda").manual_seed(3)
    normed = torch.randn(3, width, device="cuda", generator=g).bfloat16()
    projection = (torch.randn(260, width, device="cuda", generator=g) * width**-0.5).bfloat16()
    want = torch.nn.functional.linear(normed.float(), projection.float())
    bad = []
    for call in range(2):
        got = planted.down_projection(normed, projection, counters).float()
        if not torch.allclose(got, want, atol=1e-3, rtol=2.0**-7):
            bad.append(f"call {call} output wrong")
    if int(counters.abs().sum()):
        bad.append("counters left non-zero")
    return {"name": "plant_counter_reset", "caught": bool(bad), "how": bad}


def capture(body):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        body()
        with torch.cuda.graph(graph, stream=stream):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return graph


def time_graphs(graphs, units, reps, rounds):
    times = {name: [] for name in graphs}
    for _ in range(rounds):
        for name, graph in graphs.items():
            graph.replay()
            for _ in range(reps):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end) * 1000.0 / units)
    return {name: {"us_median": round(statistics.median(t), 2), "us_min": round(min(t), 2), "n": len(t)}
            for name, t in times.items()}


def kernel_table(graph, units):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    per = defaultdict(lambda: [0.0, 0])
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            per[event.name][0] += event.device_time
            per[event.name][1] += 1
    rows = sorted(per.items(), key=lambda kv: -kv[1][0])
    return {"kernels_per_unit": sum(c for _, c in per.values()) / units,
            "by_kernel_us_per_unit": {name[:90]: [round(t / units, 2), c / units] for name, (t, c) in rows[:14]}}


VARIANTS = [
    ("old", composed("cublas", "old")),
    ("cublas_down+new_mix", composed("cublas", "new")),
    ("our_down+old_mix", composed("ours", "old")),
    ("our_down+mix_after_wait", composed("ours", "after_wait")),
    ("new_w4", composed("ours", "new", 4)),
    ("new_w8", composed("ours", "new", 8)),
]


def decode_fn(fn):
    return fn


def resources():
    """Registers and spills of every compiled variant of the HC kernels (best effort across Triton versions)."""
    out = {}
    for name, fn in (("mix_up", hyper_ops._mix_up_kernel), ("down", hyper_ops._down_kernel),
                     ("old_mix", _old_mix_up_kernel), ("mix_after_wait", _mix_after_wait_kernel)):
        try:
            for device_cache in fn.device_caches.values():
                for index, kernel in enumerate(device_cache[0].values()):
                    kernel._init_handles()
                    out[f"{name}_{index}"] = {"regs": kernel.n_regs, "spills": kernel.n_spills,
                                              "shared": kernel.metadata.shared,
                                              "warps": kernel.metadata.num_warps}
        except Exception as exc:  # noqa: BLE001
            out[name] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def layer_chain_timing(rows, layers, reps, rounds):
    experts = [moe_test._operands(rows, "cuda", seed=300 + i)[1:] for i in range(layers)]
    hc = moe_test.hyper_weights(layers, "cuda")
    state0 = (torch.randn(rows, 4 * 2048, device="cuda") * 0.5).bfloat16()
    graphs, tables = {}, {}
    for name, decode in VARIANTS:
        moe_counters, hc_counters = moe_ops.counters_for("cuda"), hyper_ops.counters_for("cuda")

        def body(decode=decode, moe_counters=moe_counters, hc_counters=hc_counters):
            pending, state = None, state0
            for (norm_weight, projection, up_weight), operands in zip(hc, experts):
                state, mixed, logits = decode(state, pending, norm_weight=norm_weight, eps=1e-6, streams=4,
                                              projection=projection, up_weight=up_weight, pdl=True,
                                              counters=hc_counters)
                pending = (moe_ops.moe_decode(mixed, *operands, counters=moe_counters, pdl=True), logits)
            return pending[0]
        graphs[name] = capture(body)
        tables[name] = kernel_table(graphs[name], layers)
    out = time_graphs(graphs, layers, reps, rounds)
    for name in out:
        out[name].update(tables[name])
    return out


def hc_only_timing(rows, calls, reps, rounds):
    g = torch.Generator(device="cuda").manual_seed(rows)
    weights = [moe_test.hyper_weights(1, "cuda", seed=50 + i)[0] for i in range(calls)]
    state0 = (torch.randn(rows, 4 * 2048, device="cuda", generator=g) * 0.5).bfloat16()
    output = (torch.randn(rows, 2048, device="cuda", generator=g) * 0.5).bfloat16()
    graphs, tables = {}, {}
    for name, decode in VARIANTS:
        hc_counters = hyper_ops.counters_for("cuda")

        def body(decode=decode, hc_counters=hc_counters):
            pending, state = None, state0
            for norm_weight, projection, up_weight in weights:
                state, mixed, logits = decode(state, pending, norm_weight=norm_weight, eps=1e-6, streams=4,
                                              projection=projection, up_weight=up_weight, pdl=True,
                                              counters=hc_counters)
                pending = (output, logits)
            return state
        graphs[name] = capture(body)
        tables[name] = kernel_table(graphs[name], calls)
    out = time_graphs(graphs, calls, reps, rounds)
    for name in out:
        out[name].update(tables[name])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"torch": torch.__version__, "triton": triton.__version__, "device": torch.cuda.get_device_name()}

    def save():
        out_path.write_text(json.dumps(result, indent=1))

    result["checks"] = checks()
    print(json.dumps([{k: c.get(k) for k in ("name", "pass", "error")} for c in result["checks"]]), flush=True)
    save()
    result["layer_chain_us_per_layer"] = {}
    for rows in (1, 3, 8, 16):
        result["layer_chain_us_per_layer"][str(rows)] = run(
            f"layer_chain_{rows}", lambda r=rows: layer_chain_timing(r, args.layers, args.reps, args.rounds))
        print(rows, json.dumps(result["layer_chain_us_per_layer"][str(rows)]), flush=True)
        save()
    result["hc_only_us_per_call"] = {}
    for rows in (1, 16):
        result["hc_only_us_per_call"][str(rows)] = run(
            f"hc_only_{rows}", lambda r=rows: hc_only_timing(r, 81, args.reps, args.rounds))
        print(rows, json.dumps(result["hc_only_us_per_call"][str(rows)]), flush=True)
        save()
    hyper_ops._MIX_WARPS = 4
    result["resources"] = resources()
    save()
    result["plant"] = run("plant", plant_counter_reset)  # last: the planted kernel may fault the context
    print(json.dumps(result["plant"]), flush=True)
    save()


if __name__ == "__main__":
    main()
