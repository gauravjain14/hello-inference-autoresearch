"""Container side (engine image venv): time and check a callable on a kar task's own inputs, references and shapes.

    python run_bench.py TASK_DIR MODULE:FUNC OUT.json [--shapes all|scored|NAME,NAME] [--seeds 3] [--reps 30]

Errors follow kar's compare: |out - exact| mean and max, and their ratios to the task reference's own error.
Timing: one CUDA graph per shape (eager when capture fails), L2 flushed before every replay, median of reps.
"""
import argparse
import importlib
import json
import os
import statistics
import sys
import time
import traceback

import torch


def tensors(out):
    return [out] if torch.is_tensor(out) else list(out)


def errors(outs, ref, exact):
    res = []
    for o, r, e in zip(tensors(outs), tensors(ref), tensors(exact)):
        e = e.double()
        d = (o.double() - e).abs()
        dr = (r.double() - e).abs()
        res.append({"mean_abs": float(d.mean()), "max_abs": float(d.max()), "ref_mean_abs": float(dr.mean()),
                    "ref_max_abs": float(dr.max()), "finite": bool(torch.isfinite(o.double()).all()),
                    "mean_ratio": float(d.mean() / dr.mean()) if float(dr.mean()) > 0 else None,
                    "max_ratio": float(d.max() / dr.max()) if float(dr.max()) > 0 else None,
                    "rel_l2_vs_ref": float((o.double() - r.double()).norm() / r.double().norm().clamp_min(1e-30)),
                    # relative errors against the fp64 exact evaluation (reported in the kar ledger records)
                    "rel_l2_vs_exact": float((o.double() - e).norm() / e.norm().clamp_min(1e-30)),
                    "mean_rel": float(d.mean() / e.abs().mean().clamp_min(1e-30)),
                    "max_rel": float(d.max() / e.abs().max().clamp_min(1e-30)),
                    "ref_rel_l2_vs_exact": float((r.double() - e).norm() / e.norm().clamp_min(1e-30))})
    return res


def time_fn(fn, args, reps, flush):
    graph = None
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn(*args)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn(*args)
        torch.cuda.synchronize()
        run = graph.replay
    except Exception as e:  # noqa: BLE001
        graph = None
        print(f"  capture failed ({type(e).__name__}: {str(e)[:200]}); timing eager", flush=True)
        torch.cuda.synchronize()

        def run():
            fn(*args)
    times = []
    for _ in range(reps):
        flush.add_(1)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        run()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1e3)
    return {"us_median": statistics.median(times), "us_min": min(times), "graph": graph is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("func")
    ap.add_argument("out")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.task)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import inputs
    import reference
    import shapes as S
    mod, _, name = a.func.partition(":")
    fn = getattr(importlib.import_module(mod), name)
    allshapes = [dict(s, kind="scored") for s in S.SCORED] + [dict(s, kind="nearby") for s in S.NEARBY]
    if a.shapes == "scored":
        allshapes = [s for s in allshapes if s["kind"] == "scored"]
    elif a.shapes != "all":
        want = set(a.shapes.split(","))
        allshapes = [s for s in allshapes if s["name"] in want]
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "func": a.func, "shapes": []}
    for s in allshapes:
        row = {"name": s["name"], "kind": s["kind"], "args": s["args"]}
        t = time.time()
        try:
            if not a.no_check:
                row["checks"] = []
                for seed in range(a.seeds):
                    args = inputs.make(1000 + seed, **s["args"])
                    out = fn(*args)
                    torch.cuda.synchronize()
                    row["checks"].append(errors(out, reference.reference(*args), reference.exact(*args)))
            args = inputs.make(7, **s["args"])
            row["time"] = time_fn(fn, args, a.reps, flush)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            row["trace"] = traceback.format_exc()[-3000:]
        row["wall_s"] = round(time.time() - t, 1)
        print(json.dumps({k: v for k, v in row.items() if k != "trace"})[:1500], flush=True)
        report["shapes"].append(row)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
