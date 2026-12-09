"""The cheapest real proof of the kernel loop's kar path (docs/v2_deepseek.md): the orchestrator's own run_kar on a
small task the loop's own code writes, kar's driver in its sandbox through arc/kar_spool/launch.py with --data-only, its
GPU work as 1-GPU box jobs through the run's spool, served and signed by the orchestrator, and kar's verdict.

    python -m infra.launcher.kar_smoke --home SCRATCH --cmd init                 kar's evaluator proof, 1x H200 boxes
    python -m infra.launcher.kar_smoke --home SCRATCH --cmd run --minutes 12     one kar agent: lint, judge, bench

SCRATCH becomes an ARC home of its own (a shared git clone of this checkout, its own runs/ and keys; the GPU lease file
and the operator's cap are the shared ones), so nothing here touches a real run. Writes SCRATCH/kar_smoke.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = Path(os.environ.get("ARC_HOME") or Path(__file__).resolve().parents[2]) / "state"  # the machine's GPU lease file and cap
AGENT = "kt-smoke"
REL = "arc_kernels/tasks/kt-smoke"


def setup(home: Path, gpu: str) -> tuple[str, Path]:
    """The scratch ARC home (a clone of this checkout at HEAD) and the task committed in a worktree of its own, as the
    kernel loop writes a task (never inside the ARC home's own tree, which kar's guard forbids); (commit, worktree)."""
    subprocess.run(["git", "clone", "-q", "--shared", str(ROOT), str(home)], check=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["git", "checkout", "-q", sha], cwd=home, check=True)
    (home / "state").mkdir()
    for f in ("gpu_leases.jsonl", "operator.json"):
        (home / "state" / f).symlink_to(SHARED / f)
    sys.path.insert(0, str(ROOT))
    from arc import kernel_tasks
    from arc.spec import GPUS
    from infra.launcher import kernel_smoke
    probe = kernel_tasks.spec_sheet(GPUS[gpu])
    files = kernel_tasks.write(kernel_smoke.SITE, task="kt-smoke", attempt_no=0, base_commit="0" * 40, profile="P0",
                               probe=probe, baseline="from reference import reference as kernel_fn  # noqa: F401\n",
                               base_kernel="engine", reference=kernel_smoke.REFERENCE,
                               arch="sm_" + GPUS[gpu]["cc"].replace(".", ""), measured={"decode b8": 50.0})
    wt = home.parent / f"{home.name}-task"
    subprocess.run(["git", "worktree", "add", "-q", "-b", "kt-smoke", str(wt), sha], cwd=home, check=True)
    d = wt / REL
    d.mkdir(parents=True)
    for k, v in files.items():
        (d / k).write_text(v) if isinstance(v, str) else (d / k).write_bytes(v)
    git = ["git", "-c", "user.name=kar smoke", "-c", "user.email=kar-smoke@arc.local", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(git + ["add", "-f", REL], cwd=wt, check=True)
    subprocess.run(git + ["commit", "-q", "-m", "kar smoke task (written by arc/kernel_tasks.py)"], cwd=wt, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=wt, capture_output=True, text=True, check=True).stdout.strip(), wt


DRIVE = r'''
import json, sys, time
from pathlib import Path
from arc import ledger, runs, signing
from arc.orchestrator import Orchestrator
from arc.spec import RunSpec
home, commit, cmd, minutes, gpu, limit, wt = (Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5],
                                               float(sys.argv[6]), Path(sys.argv[7]))
rid = runs.create(RunSpec.model_validate({"model": "openai/gpt-oss-20b", "hardware": {"gpu": gpu, "count": 1},
                                          "budget_usd": 25, "timeline_h": 2, "note": "kar smoke (infra/launcher/kar_smoke.py)"}))
signing.key(create=True)
o = Orchestrator(rid)
o.anchor.load()
o.rec("control", "orchestrator_start", pid=0, dry=False, anchor="kar smoke")
o.rec("agents", "agent_start", agent="kt-smoke", lane="kernels", pid=4_194_305, mode="kar (kar smoke)", worktree=str(wt),
      branch=None, base_commit=commit, lever="kar smoke", round=0)
task = str(wt / "arc_kernels" / "tasks" / "kt-smoke")
rq = f"k-kt-smoke-{cmd}"
o.rec("kar", "kar_requested", request=rq, agent="kt-smoke", task=task, cmd=cmd, minutes=minutes, commit=commit,
      via="kernel-loop", lanes=1)
t0 = time.time()
v = None
while time.time() - t0 < limit:
    o.serve_requests()
    v = next((r for r in o.read("kar") if r.get("kind") == "kar_verdict" and r["request"] == rq), None)
    if v is not None and not o.lane_jobs:
        break
    time.sleep(5)
jobs = [r for r in o.read("jobs") if r.get("kind") in ("job_requested", "job_verdict")]
print(json.dumps({"rid": rid, "verdict": v, "jobs": [{k: r.get(k) for k in ("kind", "request", "status", "reason", "seconds", "usd")}
                                                     for r in jobs]}, default=str))
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--cmd", choices=("init", "run"), default="init")
    ap.add_argument("--minutes", type=int, default=12)
    ap.add_argument("--gpu", default="H200")
    a = ap.parse_args()
    if a.home.exists():
        ap.error(f"{a.home} exists: name a new folder")
    commit, wt = setup(a.home.resolve(), a.gpu)
    env = {**os.environ, "ARC_HOME": str(a.home.resolve()), "ARC_WT_ROOT": str(a.home.resolve().parent / f"{a.home.name}-wt"),
           "ARC_ANCHOR_HOME": str(a.home.resolve().parent / f"{a.home.name}-anchors"), "PYTHONPATH": str(a.home.resolve()),
           "PYTHONUNBUFFERED": "1"}
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", DRIVE, str(a.home.resolve()), commit, a.cmd, str(a.minutes), a.gpu,
                        str(60 * a.minutes + 900), str(wt)], cwd=a.home, env=env, capture_output=True, text=True)
    out = {"cmd": a.cmd, "rc": p.returncode, "seconds": round(time.time() - t0, 1), "stderr_tail": p.stderr[-4000:]}
    try:
        out.update(json.loads(p.stdout.strip().splitlines()[-1]))
    except (ValueError, IndexError):
        out["stdout_tail"] = p.stdout[-2000:]
    (a.home / "kar_smoke.json").write_text(json.dumps(out, indent=1, default=str))
    v = out.get("verdict") or {}
    print(json.dumps({"cmd": a.cmd, "status": v.get("status"), "speedup": v.get("speedup"), "seconds": out["seconds"],
                      "jobs": len([j for j in out.get("jobs") or [] if j["kind"] == "job_verdict"]),
                      "log_tail": str(v.get("log_tail"))[-600:]}, indent=1))
    return 0 if v.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
