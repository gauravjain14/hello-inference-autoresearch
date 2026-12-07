"""Where the split-KV QSA decode time goes on an H200 (follow-up of qwen4_qsa_decode_bench.py, job j-kernels-r15-2-86:
15.9 us/layer at b1 and 43 us at b16 whatever the program count).

Per shape, ten layers per CUDA graph, L2 flushed before each replay, microseconds per layer (p50 of 30 replays) for:
  empty      two empty Triton launches (the graph's per-launch floor)
  split      the split kernel alone, per (ENTRIES, num_warps) variant
  merge      the merge kernel alone (on the default variant's partials)
  both       qsa_decode as the engine calls it
and the split kernel's registers / spills / shared memory from the compiled kernel. Writes results/qsa_parts.json."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy  # noqa: F401  (before torch: MKL threading layer vs libgomp)
import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kar" / "tasks" / "kernels-r15-2"))
import inputs as task_inputs  # noqa: E402
import reference as task_reference  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "qsa_decode_parts", ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4/qsa_decode.py"
)
qsa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qsa)

SHAPES = {
    "b1": dict(rows=1, base=2176, spread=1),
    "b8": dict(rows=8, base=2048, spread=256),
    "b16": dict(rows=16, base=2048, spread=256),
}
VARIANTS = [(e, w, s) for e in (4, 8, 16) for w in (4, 8) for s in (1, 2, 3)]  # (ENTRIES, num_warps, STAGES)
LAYERS, REPLAYS = 10, 30


@triton.jit
def _empty_kernel(x):
    pass


def timed(fn, flush):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(REPLAYS):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / LAYERS)
    return round(sorted(times)[REPLAYS // 2], 2)


def split_launch(args, entries, warps, stages, top=512):
    query, gate, keys, values, units, selected, positions = args
    rows, heads, dim = query.shape
    qsa.ENTRIES = entries
    split_entries, splits = qsa.split_plan(rows, 2, top)
    part_out = torch.empty((rows, heads, splits, dim), dtype=torch.float32, device="cuda")
    part_lse = torch.empty((rows, heads, splits), dtype=torch.float32, device="cuda")

    def launch():
        return qsa._qsa_split_kernel[(rows, 2, splits)](
            query, keys, values, units, units.stride(0), selected, selected.stride(0), positions, part_out,
            part_lse, 0, dim**-0.5, keys.stride(0), keys.stride(1), HEADS=heads, KV_HEADS=2, DIM=dim, BLOCK=4,
            PAGE=128, TOP=top, SPLITS=splits, SPLIT_ENTRIES=split_entries, ENTRIES=entries,
            QUERY_ROWS=qsa.QUERY_ROWS, STAGES=stages, USE_PDL=False, num_warps=warps)

    return launch, part_out, part_lse, splits


def main():
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
    dummy = torch.empty(1, device="cuda")
    results = {"gpu": torch.cuda.get_device_name(), "rows": []}

    def empty():
        for _ in range(LAYERS):
            _empty_kernel[(1,)](dummy)
            _empty_kernel[(1,)](dummy)

    results["empty_two_launches_us"] = timed(empty, flush)
    for name, shape in SHAPES.items():
        layers = [task_inputs.make(seed=i, **shape) for i in range(LAYERS)]
        for entries, warps, stages in VARIANTS:
            launches = [split_launch(args, entries, warps, stages) for args in layers]
            us = timed(lambda: [launch() for launch, *_ in launches], flush)
            compiled = launches[0][0]()
            row = {"shape": name, "part": "split", "entries": entries, "warps": warps, "stages": stages,
                   "splits": launches[0][3],
                   "us": us, "regs": getattr(compiled, "n_regs", None), "spills": getattr(compiled, "n_spills", None),
                   "shared": getattr(getattr(compiled, "metadata", None), "shared", None)}
            results["rows"].append(row)
            print(json.dumps(row), flush=True)
        qsa.ENTRIES = 8
        launches = [split_launch(args, 8, *qsa.launch_config(shape["rows"])) for args in layers]
        for launch, *_ in launches:
            launch()
        rows = shape["rows"]
        outs = [torch.empty((rows, 16 * 256), dtype=torch.bfloat16, device="cuda") for _ in layers]

        def merges():
            for (launch, part_out, part_lse, splits), args, out in zip(launches, layers, outs):
                gate = args[1]
                qsa._qsa_merge_kernel[(rows * 16, 256 // qsa.MERGE_SLICE)](
                    part_out, part_lse, gate, gate.stride(0), gate.stride(1), out, HEADS=16, DIM=256,
                    SPLITS=splits, SPLITS_POW2=triton.next_power_of_2(splits), SLICE=qsa.MERGE_SLICE,
                    USE_PDL=False, num_warps=2)

        row = {"shape": name, "part": "merge", "us": timed(merges, flush)}
        results["rows"].append(row)
        print(json.dumps(row), flush=True)

        def both():
            for args in layers:
                query, gate, keys, values, units, selected, positions = args
                qsa.qsa_decode(query, gate, keys, values, units, 0, selected, positions, scale=256**-0.5, block=4,
                               pdl=False)

        query, gate, keys, values, units, selected, positions = layers[0]
        got = qsa.qsa_decode(query, gate, keys, values, units, 0, selected, positions, scale=256**-0.5, block=4,
                             pdl=False).double()
        exact = task_reference.exact(*layers[0])
        row = {"shape": name, "part": "both", "us": timed(both, flush),
               "mean_err": (got - exact).abs().mean().item(),
               "ref_mean_err": (task_reference.reference(*layers[0]).double() - exact).abs().mean().item()}
        results["rows"].append(row)
        print(json.dumps(row), flush=True)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "qsa_parts.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
