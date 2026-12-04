"""Run one saved job of a run (infra/launcher/job.py: profile, resin, reference, ...) from its params file, under the
low-priority GPU lease (arc.lease_low.run_yielding: lanes and launch runs first, the lease kept until Modal lists the app
as stopped), outside an orchestrator. The params file is written and committed before the run, with its prediction;
the result is written beside it (<tag>.result.json), and the job's own records where the job puts them (ARC_HOME).

    /home/gaurav/anaconda3/bin/python -m infra.launcher.saved_job profile profile-dsv41-h200x4-1203 \
        runs/profile-dsv41-h200x4-1203/jobs/P-2.json --gpus 4

The lease log is the shared one (arc.gpu_lease: ARC_HOME's state/), so start it with ARC_HOME unset or set to the main
repository; --records-home sends the job's records (ledger lines and runs/<rid>/profile/<tag>/) to another checkout.
--priority (low, run, lane, launch) and --place set its class and place in the GPU queue (arc/gpu_lease.py), which
keeps the order by itself (FIFO within a class, higher classes first); --after is for "behind that particular job".
--after PREFIX (repeatable): an explicit order between jobs, which the lease alone did not keep before the queue
(low-priority callers post no want, and gpu_lease serves whoever polls first): no lease is asked for until every job
whose lease label starts with PREFIX has leased and released its GPUs after this command started, with none of its
leases or wants still open. --max-gap-min N: a job in that list that has not asked for a lease N minutes after the
one before it released its GPUs is passed; <params>.queue.json says what was waited for and what was passed, and why.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def queue_state(prefix: str, since: str) -> dict:
    """The jobs labelled `prefix*` in the lease log since `since` (lease-log time; a lease already held then counts):
    leased, held or wanting now, and when their last lease was released (epoch seconds)."""
    from datetime import datetime

    from arc import gpu_lease

    lines = gpu_lease.parse(gpu_lease.LOG.read_text())
    import fnmatch

    # a plain prefix, or a glob over the whole label (lane-bench-*hosttier*)
    mine = (lambda r: fnmatch.fnmatch(str(r.get("label", "")), prefix)) if any(c in prefix for c in "*?[") else \
        (lambda r: str(r.get("label", "")).startswith(prefix))  # noqa: E731
    rel_at = {r["id"]: str(r.get("t", "")) for r in lines if r.get("op") == "release"}
    # leased since `since`, or already holding at `since` (released after it, or not yet)
    acquired = {r["id"] for r in lines if r.get("op") == "acquire" and mine(r)
                and (str(r.get("t", "")) >= since or rel_at.get(r["id"], "9") >= since)}
    released = [rel_at[i] for i in acquired if i in rel_at]
    active = [v for v in gpu_lease._active(lines).values() if mine(v)]
    wanting = [w for w in gpu_lease.wants() if mine(w)]
    done = bool(acquired) and not active and not wanting
    last = max((datetime.strptime(x, "%Y-%m-%dT%H:%M:%S%z").timestamp() for x in released), default=None)
    what = (f"{len(active)} lease(s) held, {len(wanting)} want(s) open" if active or wanting else
            f"{len(acquired)} lease(s) taken and released" if acquired else "not run yet")
    return {"prefix": prefix, "done": done, "started": bool(acquired or active or wanting), "released_at": last,
            "text": f"{prefix}: {what}"}


def wait_behind(after: list[str], since: str, max_gap_min: float | None, log=print,
                max_wait_min: float | None = None) -> list[dict]:
    """Wait until every job in `after` (in the lead's order) has leased and released its GPUs. A job that has not even
    asked for a lease `max_gap_min` minutes after the one before it released its GPUs is passed, and the record says
    why. Returns what was waited for and what was passed."""
    import time

    last_note, out, t0 = 0.0, [], time.time()
    while True:
        states = [queue_state(p, since) for p in after]
        passed = []
        for i, s in enumerate(states[1:], 1):
            prev = states[i - 1]
            if max_gap_min is not None and not s["started"] and prev["done"] and prev["released_at"] \
                    and time.time() - prev["released_at"] > 60 * max_gap_min:
                passed.append({**s, "passed": f"no lease asked for {max_gap_min:.0f} min after {prev['prefix']} "
                                              f"released its GPUs"})
        if max_wait_min is not None and time.time() - t0 > 60 * max_wait_min:
            passed += [{**s, "passed": f"waited {max_wait_min:.0f} min behind it (--max-wait-min)"}
                       for s in states if not s["done"] and s["prefix"] not in {x["prefix"] for x in passed}]
        names = {x["prefix"] for x in passed}
        if all(s["done"] or s["prefix"] in names for s in states):
            out = [{**s, "passed": next((x["passed"] for x in passed if x["prefix"] == s["prefix"]), None)} for s in states]
            log(f"[saved_job] {time.strftime('%T')} going: " + "; ".join(
                s["text"] + (f" (passed: {s['passed']})" if s["passed"] else "") for s in out))
            return out
        if time.time() - last_note > 300:
            log(f"[saved_job] {time.strftime('%T')} waiting behind: " + "; ".join(s["text"] for s in states))
            last_note = time.time()
        time.sleep(30)


def prepare_prompts(job: str, run: str, params_path: Path, records_home: Path | None, log=print) -> tuple[Path, dict] | None:
    """A profile job with the benchmark's own requests: build them on CPU now, before any GPU lease (cached on the
    volume by their inputs), and return the params file the job runs from (<params>.run.json: the saved params plus
    the build); the saved params as they are otherwise. None when the build failed."""
    import subprocess

    params = json.loads(params_path.read_text())
    if job != "profile" or params.get("prompts") != "agentx" or params.get("prompt_build"):
        return params_path, params
    pre_out = params_path.with_name(params_path.stem + ".prompts.json")
    env = {**os.environ, **({"ARC_HOME": str(records_home.resolve())} if records_home else {})}
    rc = subprocess.run([sys.executable, "-m", "infra.launcher.job", "profile_prompts", "--run", run, "--params",
                         str(params_path.resolve()), "--out", str(pre_out.resolve())], cwd=str(ROOT), env=env).returncode
    pre = json.loads(pre_out.read_text()) if pre_out.exists() else {"error": f"no result (rc {rc})"}
    if pre.get("error") or not pre.get("prompt_build"):
        log(f"[saved_job] the benchmark-prompt step failed before the lease: {str(pre.get('error'))[:500]}")
        return None
    log(f"[saved_job] prompts {pre['prompt_build'].get('cache')}: {pre['prompt_build'].get('file')}")
    params = {**params, "prompt_build": pre["prompt_build"]}
    run_params = params_path.with_name(params_path.stem + ".run.json")
    run_params.write_text(json.dumps(params, indent=1) + "\n")
    return run_params, params


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("run")
    ap.add_argument("params", type=Path)
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--records-home", type=Path, default=None, help="ARC_HOME for the job itself (its records)")
    ap.add_argument("--after", action="append", default=[], help="lease-label prefix of a job that goes first")
    ap.add_argument("--max-gap-min", type=float, default=None,
                    help="pass a job in --after that has not asked for a lease this long after the one before it released")
    ap.add_argument("--max-wait-min", type=float, default=None,
                    help="stop waiting behind --after after this long, whatever has run, and record why")
    ap.add_argument("--priority", choices=("low", "run", "lane", "launch"), default="low",
                    help="its class in the GPU queue (arc/gpu_lease.py: launch > lane > run > low); lane and launch do not "
                         "yield once started")
    ap.add_argument("--place", default=None, help="its queue place (arc.gpu_lease.place_hold keeps it across jobs)")
    ap.add_argument("--max-s", type=float, default=None,
                    help="an upper bound on the job's lease in seconds (default: the params' timeout_s plus "
                         "arc.lease_low.LEASE_SLACK_S): lets it backfill behind a reserving want; 0: never backfill")
    ap.add_argument("--resin-src", type=Path, default=None,
                    help="the engine tree the job runs (resin_src), e.g. the checkout a benchmark run served from")
    a = ap.parse_args()
    import time
    since = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out = a.params.with_name(a.params.stem + ".result.json")
    label = f"saved-{a.run}-{a.params.stem}"
    log = lambda s: print(s, flush=True)  # noqa: E731
    ready = prepare_prompts(a.job, a.run, a.params, a.records_home, log)  # CPU work first: never inside the lease
    if ready is None:
        return 1
    run_params, params = ready
    if a.resin_src:  # the engine of another checkout: written into the params the job runs from, never the saved ones
        params = {**params, "resin_src": str(a.resin_src.resolve())}
        run_params = a.params.with_name(a.params.stem + ".run.json")
        run_params.write_text(json.dumps(params, indent=1) + "\n")
        log(f"[saved_job] engine tree: {params['resin_src']}")
    if a.after:
        queue = wait_behind(a.after, since, a.max_gap_min, log=log, max_wait_min=a.max_wait_min)
        a.params.with_name(a.params.stem + ".queue.json").write_text(json.dumps(
            {"since": since, "after": queue, "max_gap_min": a.max_gap_min}, indent=1) + "\n")
    from arc.lease_low import run_yielding
    from arc.remote_end import record_of
    from arc.spec import app_job, app_name

    argv = [sys.executable, "-m", "infra.launcher.job", a.job, "--run", a.run, "--params", str(run_params.resolve()),
            "--out", str(out.resolve())]
    if a.records_home:
        argv = ["env", f"ARC_HOME={a.records_home.resolve()}", *argv]
    job_app = app_job("resin" if a.job == "profile" else a.job, params)  # a profile job runs the engine's app
    log(f"[saved_job] {label}: {' '.join(argv)}")
    from arc.lease_low import LEASE_SLACK_S
    # its Modal function's timeout bounds the job: with the app's start and end check, an upper bound on its lease, so
    # a short job may backfill behind a reserving want (and is stopped and run again later if it overruns)
    max_s = (a.max_s or None) if a.max_s is not None else (float(params["timeout_s"]) + LEASE_SLACK_S
                                                 if params.get("timeout_s") else None)
    rc = run_yielding(argv, a.gpus, label, cwd=str(ROOT), app=app_name(a.run, job_app), record=record_of(out),
                      on_wait=lambda st: log(f"[saved_job] waiting for {a.gpus} GPU(s): {st}"),
                      priority=a.priority, place=a.place, max_s=max_s)
    res = json.loads(out.read_text()) if out.exists() else {"error": "no result written"}
    log(f"[saved_job] {label} rc={rc} error={res.get('error')} records={res.get('records')}")
    return 0 if rc == 0 and not res.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
