"""H200 timing of the split-KV QSA decode kernels (engine qwen4/qsa_decode.py) per program target and batch.

Ten layers per CUDA graph (one decode step's full-attention layers, each on its own KV arena, so the KV is not
L2-resident across layers), L2 flushed before each replay; inputs and the precision check from the kar task
(kar/tasks/kernels-r15-2). Writes results/qsa_decode_bench.json: per (TARGET_PROGRAMS, shape) the microseconds per
layer (p50, min over 50 replays), the split plan, and the mean error against the unrounded fp64 value next to the
PyTorch reference's own."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy  # noqa: F401  (before torch: MKL threading layer vs libgomp)
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kar" / "tasks" / "kernels-r15-2"))
import inputs as task_inputs  # noqa: E402
import reference as task_reference  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "qsa_decode_bench", ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4/qsa_decode.py"
)
qsa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qsa)

SHAPES = {
    "b1": dict(rows=1, base=2176, spread=1),
    "b8": dict(rows=8, base=2048, spread=256),
    "b16": dict(rows=16, base=2048, spread=256),
}
TARGETS = (264, 528, 1056, 2112)
LAYERS, REPLAYS = 10, 50


def call(args):
    query, gate, keys, values, units, selected, positions = args
    return qsa.qsa_decode(
        query, gate, keys, values, units, 0, selected, positions, scale=256**-0.5, block=4, pdl=False
    )


def main():
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
    results = []
    for name, shape in SHAPES.items():
        layers = [task_inputs.make(seed=i, **shape) for i in range(LAYERS)]
        reference = task_reference.reference(*layers[0]).double()
        exact = task_reference.exact(*layers[0])
        reference_error = (reference - exact).abs().mean().item()
        for target in TARGETS:
            qsa.TARGET_PROGRAMS = target
            error = (call(layers[0]).double() - exact).abs().mean().item()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for args in layers:
                    call(args)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for args in layers:
                    call(args)
            times = []
            for _ in range(REPLAYS):
                flush.zero_()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000 / LAYERS)
            times.sort()
            row = {
                "shape": name,
                "target_programs": target,
                "split_plan": qsa.split_plan(shape["rows"], 2, 512),
                "us_per_layer_p50": round(times[REPLAYS // 2], 2),
                "us_per_layer_min": round(times[0], 2),
                "mean_err": error,
                "ref_mean_err": reference_error,
            }
            results.append(row)
            print(json.dumps(row), flush=True)
            del graph
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "qsa_decode_bench.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "rows": results}, indent=1))


if __name__ == "__main__":
    main()
