"""Lane K: time and check a callable on a kar task's inputs inside the ENGINE image (Modal app arc-lane-k-bench, 1x
H200, under the project GPU lease). Used for (a) the stand-in each kernel replaces (standin_us and its measured error,
which bounds the kar tolerance) and (b) the integrated winner against the stand-in on identical software.

    python kar/engine_bench.py K1_sparse_mla standins:k1_standin [--shapes all] [--seeds 3] [--reps 30] [--tag T]

The engine's live model package comes from this worktree (ARC_ENGINE_ROOT), so integrated kernels are importable as
resin_models_cuda.deepseek_v41.* .
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
os.environ.setdefault("ARC_ENGINE_ROOT", str(WT / "engine" / "resin"))
sys.path.insert(0, str(WT))
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude")

import modal  # noqa: E402

try:
    from infra.h200 import resin_app  # noqa: E402
except ImportError:  # inside the container: infra/h200 is mounted at /opt/arc/h200 (on PYTHONPATH)
    import resin_app  # noqa: E402

image = (resin_app.image
         .add_local_dir(HERE / "tasks", "/opt/lanek/tasks", ignore=["**/__pycache__"])
         .add_local_dir(HERE / "bench", "/opt/lanek/bench", ignore=["**/__pycache__"]))
app = modal.App("arc-lane-k-bench")


@app.function(image=image, gpu="H200", cpu=8, memory=65536, timeout=3600, volumes=resin_app.VOLUMES)
def bench(task: str, func: str, shapes: str, seeds: int, reps: int, extra: list) -> dict:
    import subprocess
    resin_app._prepare_runtime()
    out = f"/tmp/bench_{task}.json"
    env = {**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + ":/opt/lanek/bench"}
    argv = [resin_app.VENV_PY, "/opt/lanek/bench/run_bench.py", f"/opt/lanek/tasks/{task}", func, out,
            "--shapes", shapes, "--seeds", str(seeds), "--reps", str(reps), *extra]
    t = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd="/tmp")
    report = json.load(open(out)) if os.path.exists(out) else {}
    resin_app.kernel_volume.commit()
    return {"rc": proc.returncode, "seconds": round(time.time() - t, 1), "gpus": resin_app.gpu_names(),
            "report": report, "tail": proc.stdout[-4000:] + "\n--stderr--\n" + proc.stderr[-6000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("func")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--priority", default="lane", choices=("launch", "lane", "run", "low"))
    ap.add_argument("--max-s", type=int, default=3600, help="the job's time limit on Modal")
    a = ap.parse_args()
    from arc import ledger
    from arc.gpu_lease import gpu_lease
    tag = a.tag or time.strftime("%Y%m%d-%H%M%S")
    label = f"lane-k-bench-{a.task.split('_')[0]}-{tag}"
    from arc import remote_end
    with remote_end.guarded(gpu_lease(1, label, wait_s=8 * 3600, poll_s=2, priority=a.priority), app, label=label,
                            run="dsv41-h200"):
        with modal.enable_output():
            res = bench.with_options(timeout=a.max_s).remote(a.task, a.func, a.shapes, a.seeds, a.reps,
                                                             ["--no-check"] if a.no_check else [])
    out = HERE / "results" / f"bench_{a.task}_{a.func.replace(':', '.')}_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    ledger.append("dsv41-h200", "kar", {"kind": "lane_k_engine_bench", "task": a.task, "func": a.func, "tag": tag,
                                         "rc": res["rc"], "gpus": res["gpus"], "file": str(out)})
    print(res["tail"][-3000:])
    for row in res["report"].get("shapes", []):
        chk = row.get("checks") or []
        worst = {}
        for c in chk:
            for o in c:
                for k in ("mean_ratio", "max_ratio", "rel_l2_vs_ref", "rel_l2_vs_exact", "mean_rel", "max_rel"):
                    if o.get(k) is not None:
                        worst[k] = max(worst.get(k, 0), o[k])
        print(f"{row['name']:28s} {row.get('time', {}).get('us_median', float('nan')):10.1f} us  "
              f"{json.dumps({k: round(v, 4) for k, v in worst.items()})} {row.get('error', '')[:200]}")
    print("saved", out)


if __name__ == "__main__":
    main()
