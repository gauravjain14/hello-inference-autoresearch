"""DeepSeek-V4.1-Flash on 4x H200: RESIN_M_PDL=0 against 1 on the frozen-1203 setting, in one 4-GPU lease (the owner's
question, 2026-12-04 02:44: is PDL on?). Two engine jobs (infra/launcher/job.py resin), one per arm, each with:

- decode steps at 1, 2, 4, 8 and 16 replies at 110k tokens of context (resin_worker step windows: median wall per
  engine.step() over 60 steps, CUDA-graph replay as served, GPU busy and host gap from the profiler);
- the fidelity rows (our log-probabilities on run 143750's oracle, saved per row) and GSM8K's 1,319 greedy answers
  (their token ids' sha256, resin_worker), to tell whether the two arms decode the same bits.

    python kar/bench/pdl_ab_job.py OUT_DIR [--label NAME] [--priority lane]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SOURCE_RUN = Path("/home/gaurav/Work/Compilers/autoresearch-claude-v2/runs/deepseek-v4-1-flash-h200x4-1203-143750")
RID = "pdl-ab-dsv41-1204"
WINDOWS = [[1, 110000], [2, 110000], [4, 110000], [8, 110000], [16, 110000]]


def setup() -> Path:
    """A run folder for the two jobs: run 143750's spec and fetch record (the same checkpoint and revision)."""
    run = ROOT / "runs" / RID
    (run / "artifacts" / "fetch").mkdir(parents=True, exist_ok=True)
    (run / "jobs").mkdir(exist_ok=True)
    for rel in ("spec.json", "artifacts/fetch/fetch.json"):
        if not (run / rel).exists():
            shutil.copy(SOURCE_RUN / rel, run / rel)
    return run


def params(pdl: str) -> dict:
    p = json.loads((SOURCE_RUN / "jobs" / "kt-r3-remeasure0" / "params.json").read_text())
    for k in ("resin_src", "step_prompt_tokens", "step_batches", "step_prefill_depths"):
        p.pop(k, None)
    p.update({"oracle_file": str(SOURCE_RUN / "artifacts" / "reference-limit16384" / "oracle.json"),
              "job_suffix": f"pdl{pdl}", "step_decode": WINDOWS, "engine_env": {"RESIN_M_PDL": pdl},
              "setting": "frozen-1203", "conc": []})
    return p


def run_arm(run: Path, pdl: str) -> dict:
    job = run / "jobs" / f"pdl{pdl}"
    job.mkdir(parents=True, exist_ok=True)
    (job / "params.json").write_text(json.dumps(params(pdl), indent=1))
    t = time.time()
    with open(job / "job.log", "a") as log:
        rc = subprocess.call([sys.executable, str(ROOT / "infra" / "launcher" / "job.py"), "resin", "--run", RID,
                              "--params", str(job / "params.json"), "--out", str(job / "result.json")],
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "ARC_HOME": str(ROOT)})
    print(f"[pdl] arm {pdl}: rc {rc} in {time.time() - t:.0f} s", flush=True)
    return json.loads((job / "result.json").read_text()) if (job / "result.json").exists() else {"error": f"rc {rc}"}


def fidelity_rows(run: Path, pdl: str) -> dict:
    d = run / "artifacts" / f"resin-pdl{pdl}" / "fidelity"
    return {f.name: np.load(f) for f in sorted(d.glob("row*.npz"))} if d.exists() else {}


def compare(run: Path, res: dict) -> dict:
    out = {"windows": [], "same_bits": {}}
    regs = {pdl: {(r["batch"], r["context_tokens"]): r for r in (res[pdl].get("step") or {}).get("regimes") or []}
            for pdl in ("0", "1")}
    for b, c in WINDOWS:
        a, z = regs["0"].get((b, c)), regs["1"].get((b, c))
        if not a or not z:
            out["windows"].append({"batch": b, "context": c, "missing": True})
            continue
        out["windows"].append({"batch": b, "context": c, **{f"{k}_pdl0": a.get(k) for k in ("wall_ms", "gpu_busy_ms",
                                                                                              "host_gap_ms")},
                               **{f"{k}_pdl1": z.get(k) for k in ("wall_ms", "gpu_busy_ms", "host_gap_ms")},
                               "wall_change_pct": round(100 * (z["wall_ms"] / a["wall_ms"] - 1), 2)})
    f0, f1 = fidelity_rows(run, "0"), fidelity_rows(run, "1")
    out["same_bits"]["fidelity_rows"] = bool(f0) and f0.keys() == f1.keys() and all(
        all(np.array_equal(f0[k][x], f1[k][x]) for x in f0[k].files) for k in f0)
    a0, a1 = res["0"].get("accuracy") or {}, res["1"].get("accuracy") or {}
    out["same_bits"]["gsm8k_outputs_sha256"] = bool(a0.get("outputs_sha256")) and a0.get("outputs_sha256") == a1.get(
        "outputs_sha256")
    out["accuracy"] = {"pdl0": a0, "pdl1": a1}
    out["fidelity"] = {pdl: {k: (res[pdl].get("fidelity") or {}).get(k) for k in ("mean_abs_dlogprob", "kl_k3_mean",
                                                                                   "top1_agree", "tokens")}
                       for pdl in ("0", "1")}
    out["errors"] = {pdl: res[pdl].get("error") for pdl in ("0", "1")}
    out["engine_env"] = {pdl: ((res[pdl].get("deployment") or {}).get("settings") or {}).get("env") for pdl in ("0", "1")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="lane-v2-dsv41-pdl-ab")
    ap.add_argument("--priority", default="lane")
    a = ap.parse_args()
    from arc.gpu_lease import gpu_lease

    run = setup()
    t0 = time.time()
    with gpu_lease(4, a.label, wait_s=8 * 3600, poll_s=15, priority=a.priority):
        print(f"[pdl] 4 GPUs after {time.time() - t0:.0f} s", flush=True)
        res = {pdl: run_arm(run, pdl) for pdl in ("0", "1")}
    cmp = compare(run, res)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pdl_ab.json").write_text(json.dumps(cmp, indent=1, default=str))
    print(f"[pdl] wrote {a.out / 'pdl_ab.json'}: {json.dumps(cmp)[:600]}", flush=True)


if __name__ == "__main__":
    main()
