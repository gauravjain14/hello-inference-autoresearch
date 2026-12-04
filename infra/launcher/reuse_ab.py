"""The prefix-reuse fix end to end (docs/inkling_prefix_reuse.md; the lead, 2026-12-03): the e2e load of the bench lane's
capture A/B (aiperf, 16 users, 4,096-token prompts and 512-token replies, 16 warm-up requests, 600 s, fast mode, capture
off) on 1x H200, our engine with the fix against vLLM nightly with the recipe's arguments, two jobs per engine one after
another (each a fresh server; the two jobs' spread is the noise), the engines side by side. The baseline is the capture
A/B's own off arms on the release engine (b49eb730): runs/capture-ab-e2e-1203-220335, jobs e2e-ours-0-off and
e2e-vllm-0-off. Fast mode is not the fixed benchmark: these numbers compare the arms only.

  /home/gaurav/anaconda3/bin/python -m infra.launcher.reuse_ab --engine-tree <a clean checkout of the fix> [--run RID]

Then the sched lane's diagnosis of the pair (arc.sched_loop pair) is recorded in the run's levers stream. Each job
waits for one GPU at a launcher run's priority and holds back while a 4-GPU job waits, as the capture A/B does.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import ledger, remote_end  # noqa: E402
from arc.fixed_bench_run import BAR_ARGS, CONTEXT, REF_IMAGES  # noqa: E402
from arc.gpu_lease import gpu_lease, wants  # noqa: E402
from arc.spec import app_job, app_name  # noqa: E402
from infra.launcher import job  # noqa: E402
from infra.launcher.capture_ab import E2E_SECONDS, E2E_WORKLOAD, MODEL, SPEC  # noqa: E402

BASELINE = {"run": "capture-ab-e2e-1203-220335", "ours": "e2e-ours-0-off", "vllm": "e2e-vllm-0-off"}
METRICS = ("tput_per_gpu", "p50_ttft", "p90_ttft", "p50_itl", "cache_hit_rate", "acceptance_length", "requests_finished")
PREDICTION = {  # docs/inkling_prefix_reuse.md, written before any GPU run
    "ours_hit_rate": "0.90-0.96 (baseline 0.0; vLLM 0.956); wrong if under 0.8",
    "ours_ttft_p50_s": "0.08-0.15 (baseline 0.306); wrong if over 0.2",
    "ours_tput_per_gpu": "up from 7,762 by the prompt reading saved; ITL p50 within 10% of 18.0 ms (the decode step "
                         "does not change)",
    "vllm": "within its own two jobs' spread of the baseline's 15,738 tok/s per GPU",
}


def params(arm: str, engine_tree: str) -> tuple[str, dict]:
    """<ours|vllm>-<i>: one job of an engine's chain, capture off."""
    engine, _ = arm.split("-")
    base = {"spec": {**SPEC, "workload": E2E_WORKLOAD}, "conc": [16], "duration_s": E2E_SECONDS, "timeout_s": 3600,
            "job_suffix": arm}
    if engine == "vllm":
        return "agentx", {**base, "ref_image": REF_IMAGES[MODEL], "context": CONTEXT[MODEL],
                          "ref_serve_args": list(BAR_ARGS[MODEL]), "ref_serve_env": {}}
    return "resin", {**base, "oracle_file": None, "skip_accuracy": True, "profile": False, "diagnostic": False,
                     "setting": "release", "resin_src": engine_tree, "capture": "off"}


def run_job(rid: str, arm: str, engine_tree: str) -> dict:
    name, p = params(arm, engine_tree)
    d = job.HOME / "runs" / rid / "jobs" / arm
    d.mkdir(parents=True, exist_ok=True)
    (d / "params.json").write_text(json.dumps(p, indent=1))
    label = f"run-reuse-ab-{arm}"  # a launcher run's priority: it never makes another job yield
    hold = lambda: any(int(w.get("gpus", 0)) >= 4 for w in wants())  # noqa: E731 - a 4-GPU job waiting goes first
    with gpu_lease(1, label, wait_s=8 * 3600, poll_s=20, hold=hold) as lease_id:
        remote_end.keep(lease_id, 1, label, app_name(rid, app_job(name, p)), remote_end.record_of(d / "result.json"),
                        rid)
        with open(d / "job.log", "a") as log:
            subprocess.run([sys.executable, "-m", "infra.launcher.job", name, "--run", rid, "--params",
                            str(d / "params.json"), "--out", str(d / "result.json")], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT)
    return json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {"error": "no result"}


def point(res: dict) -> dict:
    return {m: ((res.get("points") or [{}])[0]).get(m) for m in METRICS}


def summary(jobs: dict[str, dict]) -> dict:
    out = {}
    for m in METRICS:
        values = [p[m] for p in jobs.values() if isinstance(p.get(m), (int, float))]
        out[m] = {"median": round(statistics.median(values), 4) if values else None,
                  "spread": round(max(values) - min(values), 4) if len(values) > 1 else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-tree", required=True, help="a clean checkout whose engine/resin has the fix")
    ap.add_argument("--run", default=None)
    ap.add_argument("--jobs", type=int, default=2, help="jobs per engine, one after another")
    a = ap.parse_args()
    tree = Path(a.engine_tree).resolve()
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "-uno", "--", "engine"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        ap.error(f"{tree} has uncommitted engine changes: the jobs must run a commit")
    rid = a.run or f"reuse-ab-e2e-{time.strftime('%m%d-%H%M%S')}"
    run_dir = job.HOME / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    # not spec.json: that name makes a folder a product run in the app (arc/runs.py), and this is a diagnostic A/B
    (run_dir / "reuse_ab.spec.json").write_text(json.dumps({**SPEC, "workload": E2E_WORKLOAD}, indent=1))
    ledger.append(rid, "predictions", {"kind": "prediction", "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                       "before": "any job starts", "engine_tree": str(tree), "engine_commit": commit,
                                       "baseline": BASELINE, **PREDICTION})

    def chain(engine: str) -> dict:
        return {f"{engine}-{i}": point(run_job(rid, f"{engine}-{i}", str(tree))) for i in range(a.jobs)}

    with ThreadPoolExecutor(max_workers=2) as ex:
        chains = dict(zip(("ours", "vllm"), ex.map(chain, ("ours", "vllm"))))
    out = {"engine_commit": commit, "baseline": BASELINE,
           **{engine: {"jobs": jobs, "summary": summary(jobs)} for engine, jobs in chains.items()}}
    (run_dir / "reuse_ab.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    ok = all(not (json.loads((run_dir / "jobs" / j / "result.json").read_text()).get("error"))
             for j in ("ours-0", "vllm-0") if (run_dir / "jobs" / j / "result.json").exists())
    if ok:  # the sched lane's diagnosis of the pair, recorded in this run
        jobs_dir = run_dir / "jobs"
        subprocess.run([sys.executable, "-m", "arc.sched_loop", "pair", "--rid", rid,
                        "--ours", str(jobs_dir / "ours-0" / "result.json"), "--ref", str(jobs_dir / "vllm-0" / "result.json"),
                        "--label", f"fixed 4,096-in / 512-out at 16 users, fast mode, 600 s, capture off; engine {commit[:8]} "
                                   "(the prefix-reuse fix); not the fixed benchmark"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
