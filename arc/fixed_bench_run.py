"""Run a named benchmark (docs/benchmark_fixed.md) for one engine, from a run's saved spec: one job per load, in the
file's order, each a fresh server, each under its own GPU lease whose label says what it is for.

  python3 -m arc.fixed_bench_run <run id> --engine vllm --benchmark fixed --loads 16,1,64
  python3 -m arc.fixed_bench_run <run id> --engine resin --setting NAME --loads 16
  python3 -m arc.fixed_bench_run <run id> --quality --setting NAME --resin-src TREE

The run's spec (runs/<rid>/spec.json) is the saved job. Nothing here changes a setting: the loads must be the file's,
the time is the file's, and the job refuses again before it starts and checks the command after it ran. Every load's
result goes to the run's ledger (stream `benchmark`) and its files to runs/<rid>/artifacts/agentx-<benchmark>-c<load>/.
The orchestrator calls run() with its own job function (arc/orchestrator.py p_calibration).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from arc import fixed_benchmark as fb
from arc import ledger
# The code this runner lives in runs the jobs and keeps their files (as infra/launcher/job.py does with its own ROOT);
# the GPU queue and the ledger are the shared ones (arc.gpu_lease, arc.ledger: ARC_HOME).
CODE = Path(__file__).resolve().parents[1]

# The reference image of each model, pinned by digest: InferenceX's for DeepSeek (configs/nvidia-master.yaml:5990), and
# the vLLM nightly that serves Inkling (the run's knowledge-base reference, 2026-12-02).
REF_IMAGES = {
    "deepseek-ai/DeepSeek-V4.1-Flash":
        "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214":
        "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e",
    "thinkingmachines/Inkling-2-Mini":
        "vllm/vllm-openai:nightly@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a",
}
# Inkling has no InferenceX recipe: the published drafter of its vLLM recipe (recipes.vllm.ai, the run's bar arguments)
BAR_ARGS = {"thinkingmachines/Inkling-2-Mini":
            ["--speculative-config", '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']}
# The model's own context window, so the harness replays every trace uncapped (InferenceX passes no cap at 1M or more;
# loadgen.FULL_CONTEXT). DeepSeek: the recipe's max-model-len (line 35). Inkling: the Resin preset's context_length
# (engine/resin/deploy/models.py, inkling2-mini); vLLM served it at that length in run inkling-2-mini-h200x1-1202-184257.
CONTEXT = {
    "deepseek-ai/DeepSeek-V4.1-Flash": 1_048_576,
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": 1_048_576,
    "thinkingmachines/Inkling-2-Mini": 1_048_576,
}
# Each load's container time is worked out from measured parts (timeout_s): the server's start, the harness's warm-up
# (not bounded by the harness: docs/benchmark_fixed.md, Warm-up), the 3,600 s, and a drain. Seconds to ready, measured:
READY_S = {("deepseek-ai/DeepSeek-V4.1-Flash", "vllm"): 1006,  # run fixedbench-deepseek-v4-1-flash-h200x4-1203, c16
           ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "vllm"): 1006,
           ("thinkingmachines/Inkling-2-Mini", "vllm"): 175,  # run fixedbench-inkling-2-mini-h200x1-1203, c16
           ("deepseek-ai/DeepSeek-V4.1-Flash", "resin"): 707,  # frozen-1203 proof B (deepseek_v41.json, 706.6 s)
           ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "resin"): 707,
           ("thinkingmachines/Inkling-2-Mini", "resin"): 139}  # run inkling-2-mini-h200x1-1203-121212 (138.9 s)
# Seconds per returned warm-up request, measured at 16 users: vLLM DeepSeek 177 in 203 s; vLLM Inkling one about every
# 36.4 s (137 from 390.1 s to 5,373.5 s, prefix cache on); our Inkling one every 60.7 s with the cache off (90 in
# 5,461.7 s, run inkling-2-mini-h200x1-1203-121212), used for ours with the cache on too until that is measured. Our
# DeepSeek's has not been measured: vLLM Inkling's 36.4 s, the slowest rate seen with the cache on, stands in for it.
WARMUP_S_PER_REQUEST = {("deepseek-ai/DeepSeek-V4.1-Flash", "vllm"): 203 / 177,
                        ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "vllm"): 203 / 177,
                        ("thinkingmachines/Inkling-2-Mini", "vllm"): 36.4,
                        ("deepseek-ai/DeepSeek-V4.1-Flash", "resin"): 36.4,
                        ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "resin"): 36.4,
                        ("thinkingmachines/Inkling-2-Mini", "resin"): 60.7}
DRAIN_S = 1_800  # the in-flight requests after the window, and the files: the harness's own grace, as an allowance


def warmup_requests(users: int) -> int:
    """The harness's warm-up size: one snapshot primer per user plus one, and 10 more per user (177 at 16 users, counted
    in both runs' logs; other loads are this rule, not yet counted)."""
    return 11 * users + 1


def timeout_s(model: str, engine: str, users: int) -> int:
    """The container time for one load, 1.25 times its measured parts: the start (twice for our engine: the checks' start
    and the load's fresh one), the warm-up, 3,600 s and the drain. Never under 9,000 s; Modal allows 86,400."""
    ready = READY_S.get((model, engine), 1_800) * (2 if engine == "resin" else 1)
    warm = warmup_requests(users) * WARMUP_S_PER_REQUEST.get((model, engine), 60.7)
    return int(min(86_400, max(9_000, 1.25 * (ready + warm + 3_600 + DRAIN_S))))


def plan(spec: dict, engine: str, benchmark: str, loads: list[int], setting: str | None = None,
         capture: str = "off", gate_waiting_ok: bool = False) -> list[dict]:
    """The jobs, in order, or FixedBenchmarkError listing every difference from the file. Nothing runs here.
    engine "vllm": the reference, one job per load. engine "resin": our engine, one job per load too (the job also starts a
    fresh engine for its load), with `setting` (a named setting of the model's settings file, else the one in use)."""
    if engine not in ("vllm", "resin"):
        raise fb.FixedBenchmarkError(f"engine {engine!r}: vllm (the reference) or resin (ours)")
    if setting and engine != "resin":
        raise fb.FixedBenchmarkError("a named setting is our engine's (resin)")
    if benchmark not in fb.BENCHMARKS:
        raise fb.FixedBenchmarkError(f"benchmark {benchmark!r}: one of {fb.BENCHMARKS}")
    s = fb.require_run({**spec["workload"], "conc": loads})
    model = spec["model"]
    if capture not in ("off", "engine", "full"):
        raise fb.FixedBenchmarkError(f"capture {capture!r}: off, engine or full")
    if engine == "resin":
        jobs = [_ours(spec, s, benchmark, c, setting) for c in fb.order(loads)]
        for j in jobs:  # a setting whose gate is still running: measured, and labelled not counted until it passes
            j["params"]["gate_waiting_ok"] = bool(gate_waiting_ok)
        for j in jobs:  # a load with its records captured is a diagnostic: never the scored load of its setting
            if capture != "off":
                j["params"]["capture"] = capture
                j["params"]["job_suffix"] += f"-capture-{capture}"
                j["tag"] += f"-capture-{capture}"
                j["label"] += f"-capture-{capture}"
                j["diagnostic"] = (f"capture {capture}: the engine's records of this load (step_recorder) for diagnosis; "
                                   "their overhead is not measured within noise, so this is not a scored load")
        return jobs
    jobs = []
    for c in fb.order(loads):
        srv = fb.reference_server(model, c, benchmark, BAR_ARGS.get(model))
        jobs.append({"job": "agentx", "tag": f"{benchmark}-vllm-c{c}", "params": {
            "spec": spec, "conc": [c], "duration_s": s["seconds"], "benchmark": benchmark,
            "job_suffix": f"{benchmark}-c{c}", "timeout_s": timeout_s(model, "vllm", c),
            "ref_image": REF_IMAGES.get(model), "context": CONTEXT.get(model), "ref_serve_args": srv["serve_args"], "ref_serve_env": srv["serve_env"],
            "file_sha256": s["file_sha256"]},
            "server": srv, "gpus": spec["hardware"]["count"],
            "label": f"lane-bench-{benchmark}-{model.split('/')[-1].lower()}-vllm-c{c}-baseline"})
    return jobs


def _ours(spec: dict, s: dict, benchmark: str, c: int, setting: str | None) -> dict:
    """One load of our engine: the product's engine job under the lock (infra/launcher/job.py job_resin), forcing the
    file's acceptance length (None: real), speed only: the setting's quality is its gate's (the job's own checks are
    skipped; the worker still forces acceptance only before the load)."""
    model, name = spec["model"], setting or "in-use"
    return {"job": "resin", "tag": f"{benchmark}-resin-{name}-c{c}", "params": {
        "spec": spec, "conc": [c], "duration_s": s["seconds"], "benchmark": benchmark,
        "synthetic_al": fb.forced_al(model, benchmark), "setting": setting, "skip_accuracy": True, "oracle_file": None,
        "profile": False, "diagnostic": False, "job_suffix": f"{benchmark}-resin-{name}-c{c}",
        "timeout_s": timeout_s(model, "resin", c), "file_sha256": s["file_sha256"]},
        "server": {"engine": "resin", "setting": setting, "forced_al": fb.forced_al(model, benchmark)},
        "gpus": spec["hardware"]["count"],
        "label": f"lane-bench-{benchmark}-{model.split('/')[-1].lower()}-resin-{name}-c{c}"}


def run_revision(run_dir: Path, spec: dict) -> str | None:
    """The model revision a run served: its spec's, else the one its weights phase resolved (fetch.json, or the phase's
    own result), so a run that named none and one that named the same commit compare as the same."""
    if spec.get("revision"):
        return spec["revision"]
    try:
        return json.loads((run_dir / "artifacts" / "fetch" / "fetch.json").read_text()).get("revision")
    except (OSError, ValueError):
        pass
    for _, _, r in _rows(run_dir / "ledger" / "phases.jsonl"):
        if r.get("kind") == "phase_done" and r.get("phase") == "weights" and (r.get("result") or {}).get("revision"):
            return r["result"]["revision"]
    return None


def reuse_key(spec: dict, j: dict, revision: str | None = None) -> dict:
    """What makes two reference loads the same measurement: the model and its revision, the image by digest, the serving
    arguments and environment, the benchmark (its name, and its file's sha256: the file fixes the harness and its
    version, the seed, the trace, the warm-up and the 3,600 s window, and the lock refuses any other), the load, and the
    GPUs (type and count)."""
    p = j["params"]
    return {"model": spec["model"], "revision": revision or spec.get("revision"), "image": p.get("ref_image"),
            "server": j.get("server"), "benchmark": p.get("benchmark"), "file_sha256": p.get("file_sha256"),
            "conc": p["conc"][0], "gpu": spec["hardware"]["gpu"], "gpus": spec["hardware"]["count"]}


def _rows(path: Path) -> list[tuple[int, str, dict]]:
    out = []
    for i, line in enumerate(path.read_text().splitlines() if path.exists() else []):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        out.append((i, str(row.get("sha", "")), row.get("rec", row)))
    return out


def _checkouts(home: Path) -> list[Path]:
    """The checkouts a runner may have kept a load's files in (it keeps them in its own code tree, CODE): `home`, then
    every git worktree of its repository."""
    out = [Path(home)]
    try:
        text = subprocess.run(["git", "-C", str(home), "worktree", "list", "--porcelain"], capture_output=True, text=True,
                              timeout=30).stdout
        out += [Path(line[len("worktree "):]) for line in text.splitlines() if line.startswith("worktree ")]
    except (OSError, subprocess.SubprocessError):
        pass
    return list(dict.fromkeys(out))


def load_files(home: Path, r: dict, conc: int) -> Path | None:
    """The folder holding a load's harness records (c<load>/aiperf_artifacts: its per-request export and summary), or None
    when they are not on disk."""
    if r.get("artifacts_path"):
        cands = [Path(r["artifacts_path"])]
    else:
        cands = [c / str(r.get("artifacts_dir") or "-") for c in _checkouts(home)] if r.get("artifacts_dir") else []
    for a in cands:
        art = a / f"c{conc}" / "aiperf_artifacts"
        if all((art / n).is_file() for n in ("profile_export.jsonl", "profile_export_aiperf.json")):
            return a
    return None


def reusable(spec: dict, j: dict, homes: list[Path], revision: str | None = None) -> dict | None:
    """A reference load already measured with exactly this job's key (reuse_key) and complete: its load_done in a run's
    `benchmark` ledger under one of `homes`, valid (no error, measured, the harness's own mark), with its records on disk
    (the harness's per-request export and summary). Returns {"source", "key", "matched", "record"}, or None. The latest
    such load wins. A load that differs in any part of the key is not this measurement and is never reused."""
    want = reuse_key(spec, j, revision)
    best = None
    for home in dict.fromkeys(homes):
        for f in sorted((Path(home) / "runs").glob("*/ledger/benchmark.jsonl")):
            run_dir = f.parent.parent
            try:
                src = json.loads((run_dir / "spec.json").read_text())
            except (OSError, ValueError):
                continue
            src_revision = run_revision(run_dir, src)
            if (src.get("model"), src_revision) != (want["model"], want["revision"]):
                continue
            starts: dict[str, dict] = {}
            for i, sha, r in _rows(f):
                if r.get("kind") == "load_start":
                    starts[f"{r.get('engine')}:{r.get('conc')}"] = r
                    continue
                if r.get("kind") != "load_done" or r.get("engine") != "vllm":
                    continue
                start = starts.get(f"{r.get('engine')}:{r.get('conc')}") or {}
                pts = r.get("points") or []
                gpus = r.get("gpus") or []
                have = {"model": src.get("model"), "revision": src_revision, "image": r.get("image"),
                        "server": start.get("server"), "benchmark": r.get("benchmark"), "file_sha256": start.get("file_sha256"),
                        "conc": int(r.get("conc") or 0),
                        "gpu": want["gpu"] if gpus and all(want["gpu"] in str(g) for g in gpus) else str(gpus),
                        "gpus": len(gpus)}
                if have != want:
                    continue
                valid = (not r.get("error") and r.get("measured") == "measured" and pts and pts[0].get("valid")
                         and pts[0].get("harness_valid"))
                art = load_files(run_dir.parent.parent, r, want["conc"]) if valid else None
                if art is None:
                    continue
                if best is None or str(r.get("t", "")) > str(best["record"].get("t", "")):
                    best = {"source": {"run": run_dir.name, "home": str(home), "stream": "benchmark", "index": i, "sha": sha,
                                       "artifacts": str(art)},
                            "key": want, "matched": sorted(want), "record": r}
    return best


def _job_app(rid: str, j: dict) -> str:
    from arc.spec import app_job, app_name
    return app_name(rid, app_job(j["job"], j["params"]))


LIVE_POLL_S = 30
REATTACH = 3  # times a load's job process may die with its call open before the runner gives the load up


def left_behind(rid: str, j: dict, counted: set[str], log=print) -> tuple[str, dict] | None:
    """What a runner that died left of this load (its app runs detached: infra/launcher/detached.py): ("attach", call)
    when the call is still open, ("collected", call) when its result was written and the ledger has no load_done of its
    app; None when there is nothing to take up. A call whose driver still runs (the dead runner's job process goes on
    by itself) is waited for, then counted: a second driver would count it twice."""
    from arc.remote_end import record_of
    from infra.launcher import detached
    record = record_of(CODE / "runs" / rid / "jobs" / j["tag"] / "result.json")
    ev, how = detached.last_call(record, _job_app(rid, j))
    if how == "live":
        log(f"[fixed] {j['tag']}: call {ev.get('call_id')} still has a live driver; waiting for it to write the result")
        while how == "live":
            time.sleep(LIVE_POLL_S)
            ev, how = detached.last_call(record, _job_app(rid, j))
    if how == "open":
        return "attach", ev
    if how == "collected" and ev.get("app_id") not in counted and ev.get("out") and Path(ev["out"]).exists():
        return "collected", ev
    return None


@contextlib.contextmanager
def _lease(j: dict, attach: bool):
    """(lease id, adopted): an attach adopts the lease the dead runner's keeper still holds for this load (its own scope
    outlives the runner; it releases once Modal shows the app ended), else takes the load's lease anew and hands it to
    a keeper. Either way the app is leased while this runner waits for it."""
    from arc.gpu_lease import gpu_lease, held
    kept = held(j["label"]) if attach else []
    if kept:
        _leased(j)
        yield kept[0]["id"], True
        return
    # ARC_FIXED_PRIORITY (launch, lane, run): a load's queue class other than its label's (launch), e.g. a sweep's
    # high-user loads at lane class so they never take a GPU ahead of the low-user ones (the owner, 2026-12-04 05:20)
    priority = os.environ.get("ARC_FIXED_PRIORITY") or None
    with gpu_lease(j["gpus"], j["label"], wait_s=24 * 3600, poll_s=15, priority=priority,
                   lease_id=j.get("_start_id")) as lease_id:
        _leased(j)
        yield lease_id, False


def _leased(j: dict) -> None:
    """The load has its GPU: its load_start is written now (it was load_queued until then)."""
    if not j.get("_leased"):
        j["_leased"] = True
        if callable(j.get("_on_leased")):
            j["_on_leased"]()


def _subprocess_job(rid: str, j: dict, attach: bool = False) -> dict:
    """One job as the orchestrator runs it (infra/launcher/job.py), under a GPU lease that waits its turn. The lease
    goes to a keeper (arc/remote_end.keep), so a runner that is killed holds the GPUs until Modal shows the job's
    detached app ended. attach: collect the call a dead driver left (job.py --attach) instead of starting one."""
    from arc import remote_end
    d = CODE / "runs" / rid / "jobs" / j["tag"]
    d.mkdir(parents=True, exist_ok=True)
    if not attach:  # an attach reads its call's own params: what this load ran is what it started with
        (d / "params.json").write_text(json.dumps(j["params"], indent=1))
    record = remote_end.record_of(d / "result.json")
    with _lease(j, attach) as (lease_id, adopted):
        if not adopted:
            remote_end.keep(lease_id, j["gpus"], j["label"], _job_app(rid, j), record, rid)
        t0 = time.time()
        from infra.launcher import detached
        for _ in range(1 + REATTACH):  # a job process that died with its call open: another collects it
            with open(d / "job.log", "a") as log:
                subprocess.run([sys.executable, "-m", "infra.launcher.job", j["job"], "--run", rid, "--params",
                                str(d / "params.json"), "--out", str(d / "result.json"),
                                *(["--attach"] if attach else [])], cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
            if not detached.attachable(record, _job_app(rid, j)):
                break
            attach = True
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {"error": "no result"}
    res.setdefault("wall_minutes", round((time.time() - t0) / 60, 1))
    return res


KEEP = ("conc", "tput_per_gpu", "output_tput_per_gpu", "p50_ttft", "p90_ttft", "p50_itl", "p90_itl", "p50_intvty",
        "p90_intvty", "cache_hit_rate", "acceptance_length", "requests_finished", "requests_failed", "harness_rc",
        "harness_valid", "valid", "invalid_reason", "fixed_benchmark", "not_fixed_because", "server_metrics",
        "warmup_errors")


def _last_t(read) -> str | None:
    """The time the ledger stamped on the load_done just written (the diagnosis finds the load by it)."""
    rows = [r for r in read("benchmark") if r.get("kind") == "load_done"]
    return rows[-1].get("t") if rows else None


LIVE_BLOCK_COPIES = "resin:cache_live_block_copies_total"


def live_block_copies(artifacts: str | Path | None) -> float | None:
    """How many times the engine's cache replaced a page that held written positions during the load (its server
    metrics, the counter LIVE_BLOCK_COPIES): copy-on-write without a copy loses those keys (the decode bug of
    2026-12-04, docs/inkling_acceptance.md). None when the load left no server metrics or the engine has no such
    counter (an older engine)."""
    if not artifacts:
        return None
    from arc import agentx_metrics
    metrics, _ = agentx_metrics.export_metrics(artifacts)
    series = ((metrics or {}).get(LIVE_BLOCK_COPIES) or {}).get("series")
    if not series:
        return None
    values = [v for s in series for v in (s.get("stats") or {}).values() if isinstance(v, (int, float))]
    return max(values) if values else None


def live_block_alert(rec: dict, lost: float) -> dict:
    """The run's quality alert for a load whose engine replaced written pages (`live_block_copies`)."""
    setting = (rec.get("named_setting") or {}).get("name") or "the engine"
    return {"kind": "quality_alert", "scope": "quality", "level": "warning", "app": None,
            "title": "The engine's cache lost written keys during a load",
            "summary": (f"{setting} at {rec.get('conc')} users: {LIVE_BLOCK_COPIES} = {lost:g} "
                        f"(copy-on-write replaced a page holding written positions; nothing copies it, so the keys and "
                        f"values written there were lost). The load's numbers are not trustworthy, and the served text "
                        f"may be wrong: a path still freezes a page the request is writing "
                        f"(engine/resin/crates/resin-core/src/resources/paged_kv.rs, check_live_copies).")}


def run(rid: str, spec: dict, engine: str, benchmark: str, loads: list[int], job_fn=None, log=print,
        record=None, setting: str | None = None, fresh: bool = False, capture: str = "off", read=None,
        gate_waiting_ok: bool = False, job_dir=None) -> list[dict]:
    """Every load's result, recorded as it lands. job_fn(rid, job) -> result: the orchestrator's, else a subprocess.
    record(stream, rec): the orchestrator's own (its ledger is anchored, so nothing else may write to it), else
    arc.ledger.append; read(stream) with it. job_dir(job): the folder job_fn keeps the job in (its load_start names it,
    so its live snapshots are found: live()); the subprocess's own by default. After each scored load,
    arc.sched_loop.after_load records the levers' outcomes and the ranked levers in the run's levers stream (not when a
    caller's record comes without its read), and arc.invent.after_load computes the invention triggers on it and starts
    the fresh ones (ARC_INVENT=off: recorded only). A load that a killed runner left running is taken up, not started
    again (left_behind), unless
    `fresh`."""
    read = read or (None if record else (lambda stream: ledger.read(rid, stream)))  # a caller's own record, its read
    record = record or (lambda stream, rec: ledger.append(rid, stream, rec))
    jobs = plan(spec, engine, benchmark, loads, setting, capture, gate_waiting_ok)
    counted = {r.get("app_id") for r in ledger.read(rid, "benchmark")
               if r.get("kind") == "load_done"} if job_fn is None and not fresh else set()
    if job_dir is None and job_fn is None:
        job_dir = lambda j: CODE / "runs" / rid / "jobs" / j["tag"]  # noqa: E731 - _subprocess_job's folder
    out = []
    _stop_raises()
    for j in jobs:
        left = None if job_fn is not None or fresh else left_behind(rid, j, counted, log)
        start_id = uuid.uuid4().hex[:12]  # also the id of its GPU lease's want
        fields = {"benchmark": benchmark, "engine": engine, "start_id": start_id, "want_id": start_id,
                  "conc": j["params"]["conc"][0], "label": j["label"], "server": j["server"],
                  "file_sha256": j["params"]["file_sha256"],
                  **({"diagnostic": j["diagnostic"]} if j.get("diagnostic") else {}),
                  **({"taken_up": {"how": left[0], "app_id": left[1].get("app_id"),
                                   "call_id": left[1].get("call_id")}} if left else {})}
        # posted: load_queued; load_start only once its GPU lease is acquired (the app and the launch rule show queued
        # against measuring from these two)
        record("benchmark", {"kind": "load_queued", **fields})
        j["_start_id"] = start_id
        j["_on_leased"] = lambda fields=fields: record("benchmark", {"kind": "load_start", **fields})
        if job_fn is not None or (left and left[0] == "collected"):
            _leased(j)  # no lease of ours here: a caller's own job, or a result its dead driver already wrote
        try:
            if left and left[0] == "collected":  # its driver wrote the result and died before the ledger had it
                res = json.loads(Path(left[1]["out"]).read_text())
            elif left:
                res = _subprocess_job(rid, j, attach=True)
            else:
                res = (job_fn or _subprocess_job)(rid, j)
        except BaseException as e:  # a stop (SIGTERM, SIGINT) or a failure before the load's result: never "measuring"
            record("benchmark", {"kind": "load_stopped", "benchmark": benchmark, "engine": engine,
                                 "conc": j["params"]["conc"][0], "label": j["label"], "start_id": start_id,
                                 "stage": "running" if j.get("_leased") else "waiting for a GPU (never ran)",
                                 "why": "the runner was stopped" if isinstance(e, KeyboardInterrupt)
                                 else f"{type(e).__name__}: {e}"[:300], "counted": False})
            raise
        pts = [{k: p.get(k) for k in KEEP} for p in res.get("points") or []]
        rec = {"kind": "load_done", "benchmark": benchmark, "engine": engine, "conc": j["params"]["conc"][0],
               "label": j["label"], "start_id": start_id,
               "app_id": res.get("app_id"), "error": res.get("error"), "points": pts, "ready_s": res.get("ready_s"),
               "serve_args": res.get("serve_args"), "image": res.get("image"), "gpus": res.get("gpus"),
               "named_setting": res.get("named_setting"), "engine_config": res.get("engine_config"),
               "synthetic_al": res.get("synthetic_al"), "resin_src": res.get("resin_src"),
               "fresh_starts": res.get("fresh_starts"), "timeout_s": j["params"]["timeout_s"],
               "minutes": res.get("minutes"), "wall_minutes": res.get("wall_minutes"),
               "artifacts_dir": res.get("artifacts_dir"), "call_id": res.get("call_id"),
               "artifacts_path": str(CODE / res["artifacts_dir"]) if res.get("artifacts_dir") and not res.get("reused_from")
               else (res.get("reused_from") or {}).get("artifacts"),
               "collected": res.get("collected"),
               # complete: every file the container mirrored arrived whole (infra/launcher/detached.pull_work)
               "complete": res.get("files_complete") is True, "files_pulled": res.get("files_pulled"),
               "measured": "measured" if pts and not res.get("error") else "not measured",
               "counted": res.get("counted", True), "not_counted_because": res.get("not_counted_because"),
               **({"diagnostic": j["diagnostic"], "scored": False} if j.get("diagnostic") else {})}
        lost = live_block_copies(rec.get("artifacts_path")) if engine == "resin" else None
        if lost is not None:  # the cache's guard: written pages replaced without a copy must stay zero
            rec["live_block_copies"] = lost
        if lost:  # nonzero: the load's keys were corrupted, so its numbers are not a measurement (and a quality alert)
            why = f"{LIVE_BLOCK_COPIES} = {lost:g}: written cache pages were lost during the load"
            rec["points"] = [{**p, "valid": False, "invalid_reason": why} for p in rec["points"]]
            rec.update(measured="not measured", counted=False, not_counted_because=why)
        record("benchmark", rec)
        if lost:
            record("alerts", live_block_alert(rec, lost))
        if rec["measured"] == "measured" and not j.get("diagnostic") and read is not None:
            try:  # the two engines' latest loads diagnosed: outcomes of the levers tried, the ranked levers (sched_loop)
                from arc import sched_loop
                done = {**rec, "t": _last_t(read)}
                got = sched_loop.after_load(rid, spec["model"], rec["conc"], done, record, read)
                diagnosis = got.pop("diagnosis", None) if isinstance(got, dict) else None
                log(f"[fixed] levers: {json.dumps(got)[:800]}")
                try:  # then, once the rule loops ranked the load, the invention step (arc/invent.py): its triggers on
                    if isinstance(got, dict) and not got.get("why") and done.get("t"):  # this load (stamped on the
                        # ledger and diagnosed by the rule loops), invented levers' outcomes, the PDL check, the switch
                        # audit; not when the diagnosis did not find this load
                        from arc import invent
                        inv = invent.after_load(rid, spec["model"], rec["conc"], done, record, read, got, diagnosis)
                        log(f"[fixed] invention: {json.dumps(inv, default=str)[:600]}")
                except Exception as e:  # noqa: BLE001 - the load and its levers stay recorded
                    record("benchmark", {"kind": "invention_not_run", "conc": rec["conc"],
                                         "why": f"{type(e).__name__}: {e}"[:400]})
            except Exception as e:  # noqa: BLE001 - the load stays recorded; the diagnosis failing says so beside it
                record("benchmark", {"kind": "levers_not_diagnosed", "conc": rec["conc"],
                                     "why": f"{type(e).__name__}: {e}"[:400]})
            try:  # the exhaustive sweep after an improvement (arc/sweep.py): a gated setting's remaining loads, and the
                from arc import sweep  # reference's where it has no valid record, queued once at launch class
                sw = sweep.after_load(rid, spec, {**rec, "t": _last_t(read)}, record, read)
                log(f"[fixed] sweep: {json.dumps(sw, default=str)[:400]}")
            except Exception as e:  # noqa: BLE001 - the load stays recorded
                record("benchmark", {"kind": "sweep_not_run", "conc": rec["conc"], "why": f"{type(e).__name__}: {e}"[:400]})
        log(f"[fixed] {benchmark} {engine} c{rec['conc']}: " + json.dumps(pts[0] if pts else {"error": rec["error"]})[:900])
        out.append(rec)
        if res.get("refused"):
            break  # the lock said no: nothing after it would be the fixed benchmark either
    return out


LIVE_FILE = "result.live.json"  # a load's latest live snapshot, beside its job's record (infra/launcher/detached.live_of)


def _stop_raises() -> None:
    """SIGTERM (systemctl stop, a scope's end) raises KeyboardInterrupt in the main thread like SIGINT, so the load
    in hand records its load_stopped before the runner exits (the app and the launch rule otherwise read its load_start
    as measuring)."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return

    def stop(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, stop)


def _closed(r: dict, start: dict) -> bool:
    """Whether load_done or load_stopped `r` closes `start` (a load_queued or load_start of the same engine and load):
    the same label, and the same start when r names one (start_id, start_t). A record without a label (load_done before
    2026-12-04 06:2x, the older stops) matches by its named setting: our engine's load labels end
    `-<setting>-c<load>`, so one setting's result never closes another setting's load at the same users (fsl's 1-user
    load_done closed fsl-tier's running 1-user load under the older rule); without a setting, every start of its engine
    and load."""
    if (r.get("engine"), str(r.get("conc"))) != (start.get("engine"), str(start.get("conc"))):
        return False
    if r.get("label") is not None and r.get("label") != start.get("label"):
        return False
    name = (r.get("named_setting") or {}).get("name") if isinstance(r.get("named_setting"), dict) else None
    if r.get("label") is None and name and not str(start.get("label") or "").endswith(f"-{name}-c{r.get('conc')}"):
        return False
    if r.get("start_id") and start.get("start_id") != r.get("start_id"):
        return False
    return not (r.get("start_t") and start.get("t") != r.get("start_t"))


def _loads(rows: list[dict]) -> dict:
    """Per (engine, load, label): the latest posted load still open, as {"queued": rec} or {"start": rec}."""
    open_: dict = {}
    for r in rows:
        key = (r.get("engine"), str(r.get("conc")), r.get("label"))
        if r.get("kind") == "load_queued":
            open_[key] = {"queued": r}
        elif r.get("kind") == "load_start":
            q = (open_.get(key) or {}).get("queued")
            if q is None or q.get("start_id") == r.get("start_id") or not r.get("start_id"):
                open_[key] = {"start": r}
        elif r.get("kind") in ("load_done", "load_stopped"):
            for k in [k for k, v in open_.items() if _closed(r, v.get("start") or v.get("queued"))]:
                open_.pop(k, None)
    return open_


def open_loads(rows: list[dict]) -> list[dict]:
    """The loads measuring: load_start records (written when the load's GPU lease is acquired) with no load_done or
    load_stopped after them, per (engine, load, label): two settings of our engine at the same load are two loads. A
    load_stopped that names its start (start_id, or start_t: the start's time) closes that start only, so stopping a
    superseded start never closes the load re-posted after it; one without a label (older records) closes every start
    of its engine and load."""
    return [v["start"] for v in _loads(rows).values() if "start" in v]


def queued_loads(rows: list[dict]) -> list[dict]:
    """The loads posted and still waiting for their GPU lease: load_queued with no load_start, load_done or
    load_stopped of the same start after it."""
    return [v["queued"] for v in _loads(rows).values() if "queued" in v]


def live_of(start: dict) -> dict | None:
    """A started load's latest live snapshot (infra/launcher/live_load.py): live, not final; None when its job has
    written none (a load started before snapshots existed, or not 3 minutes in)."""
    if not start.get("job_dir"):
        return None
    try:
        return json.loads((Path(start["job_dir"]) / LIVE_FILE).read_text())
    except (OSError, ValueError):
        return None


def live(rid: str, rows: list[dict] | None = None) -> list[dict]:
    """Every load of the run that started and has not ended, with its latest live snapshot (or None)."""
    rows = ledger.read(rid, "benchmark") if rows is None else rows
    return [{"engine": r.get("engine"), "conc": r.get("conc"), "label": r.get("label"), "since": r.get("t"),
             "setting": (r.get("server") or {}).get("setting") if isinstance(r.get("server"), dict) else None,
             "job_dir": r.get("job_dir"), "live": live_of(r)} for r in open_loads(rows)]


def print_live(rid: str, now: float | None = None, out=print) -> int:
    from infra.launcher import live_load
    now = now or time.time()
    loads = live(rid)
    if not loads:
        out(f"{rid}: no load is running (every load_start has its load_done)")
    for x in loads:
        who = "ours" if x["engine"] == "resin" else x["engine"]
        head = f"{x['conc']} users, {who}{', setting ' + x['setting'] if x.get('setting') else ''} (started {x['since']})"
        doc = x["live"]
        if doc is None:
            why = "its load_start names no job folder (started before live snapshots)" if not x["job_dir"] else \
                f"no snapshot in {x['job_dir']}/{LIVE_FILE} yet"
            out(f"{head}: {why}")
            continue
        age = now - float(doc.get("t") or now)
        out(f"{head}: LIVE, NOT FINAL: snapshot {doc.get('seq')} at {doc.get('time')} ({age / 60:.0f} min ago), "
            f"{float(doc.get('load_elapsed_s') or 0) / 60:.0f} min into the load")
        for line in live_load.describe(doc):
            out(f"  {line}")
    return 0


def quality(rid: str, setting: str | None, resin_src: str, orch=None, log=print, ref_params: dict | None = None) -> dict:
    """Our engine's quality on the exact engine of a benchmark run (the lead, 2026-12-03 15:52: a launch number counts only
    with quality measured on the engine it served): the product's engine job with the gate's checks (the fidelity
    oracle and GSM8K) and no loads, setting `setting`, engine from `resin_src` (the benchmark run's own tree). The
    reference is never measured here: it is taken by exact-key reuse (the orchestrator's own reused(), arc/reuse.py,
    its source run's record verified); without an exact match nothing runs and the key is recorded."""
    from arc.orchestrator import ROOT as HOME
    from arc.orchestrator import Orchestrator
    o = orch or Orchestrator(rid)
    o.resolve_reference()  # CPU only: the image is part of the key
    # the reference's own settings (e.g. its GSM8K answer limit): part of its key; by default the run's own
    ref_params = dict(o.reference_params() if ref_params is None else ref_params)
    ref = o.reused("reference", ref_params)
    if not ref:
        k = o.reuse_key("reference", ref_params)
        why = "no recorded reference measurement with this exact key: nothing runs (vLLM is not measured again here)"
        o.rec("quality", "quality_refused", why=why, key=k, summary=why)
        log(f"[quality] refused: {why}; key {json.dumps(k)[:600]}")
        return {"error": why, "refused": True, "key": k}
    oracle = str(ref.get("oracle_file") or "")
    at = oracle.find(f"runs/{rid}/")  # reused() rewrote it to this run's copy, under this run's home
    if at < 0:
        return {"error": f"the reused reference names no oracle file of this run: {oracle!r}"}
    name = setting or "in-use"
    params = {"oracle_file": str(HOME / oracle[at:]), "ref_accuracy": ref.get("accuracy"), "conc": [],
              "resin_src": resin_src, "setting": setting, "profile": False, "diagnostic": False,
              "job_suffix": f"quality-{name}"}
    key = o.reuse_key("reference", ref_params)
    reference = {"reused_from": ref.get("reused_from"), "key_sha": ref.get("reuse_key_sha"), "settings": key.get("settings"),
                 "accuracy": ref.get("accuracy"), "gsm8k_file": ref.get("gsm8k_file"),
                 "like_for_like": "the candidate answers the reference's own GSM8K prompts (its gsm8k.json: the same "
                                  "questions, template and answer limit), so the two scores are the same eval"}
    res = o.job("resin", params, f"quality-{name}")
    acc, fid = res.get("accuracy") or {}, res.get("fidelity") or {}
    from arc.accuracy import _score
    verdict = _score("gsm8k", "accuracy", acc, ref.get("accuracy"), None, o.spec.fidelity.accuracy_tol) if acc else None
    rec = {"setting": setting, "resin_src": resin_src, "reused_from": ref.get("reused_from"), "app_id": res.get("app_id"),
           "error": res.get("error"), "accuracy": acc, "ref_accuracy": ref.get("accuracy"), "reference": reference,
           "verdict": verdict, "fidelity": fid, "named_setting": res.get("named_setting"),
           "engine_config": res.get("engine_config")}
    o.rec("quality", "quality_done", **rec, summary=f"{name}: {acc.get('eval')} {acc.get('acc')} (n={acc.get('n')}); "
                                                     f"{(verdict or {}).get('why')}; reference reused from run "
                                                     f"{ref.get('reused_from')} (key {str(ref.get('reuse_key_sha'))[:12]}, "
                                                     f"GSM8K limit {(key.get('settings') or {}).get('gsm_max_tokens')})")
    log(f"[quality] {name}: " + json.dumps({k: rec[k] for k in ("error", "accuracy", "ref_accuracy", "reference",
                                                                 "verdict")}, default=str)[:1500])
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rid")
    ap.add_argument("--engine", default="vllm")
    ap.add_argument("--benchmark", default="fixed")
    ap.add_argument("--loads", default=None, help="comma-separated users, each one of the file's loads (not with --quality)")
    ap.add_argument("--setting", default=None, help="our engine: a named setting of the model's settings file")
    ap.add_argument("--quality", action="store_true", help="our engine's gate checks, no loads (see quality())")
    ap.add_argument("--resin-src", default=None, help="--quality: the engine tree the benchmark run served")
    ap.add_argument("--ref-params", default=None, help="--quality: the reference's settings, JSON (e.g. "
                                                       '{"gsm_max_tokens": 16384}): part of its exact reuse key')
    ap.add_argument("--print-ref-key", action="store_true", help="--quality: print the reference's exact key and its "
                                                                 "sha (what the job will reuse), run nothing")
    ap.add_argument("--gate-waiting", action="store_true",
                    help="our engine: the setting's gate is still running; the point is labelled not counted until it passes")
    ap.add_argument("--capture", default="off", choices=("off", "engine", "full"),
                    help="our engine: capture the load's records for diagnosis (an unscored load)")
    ap.add_argument("--fresh", action="store_true",
                    help="start every load anew, even one a killed runner left running (default: take it up)")
    ap.add_argument("--live", action="store_true",
                    help="print the latest live snapshot of each load still running (live, not final), run nothing")
    a = ap.parse_args()
    if a.live:
        return print_live(a.rid)
    if a.quality:
        ref_params = json.loads(a.ref_params) if a.ref_params else None
        if a.print_ref_key:
            from arc import reuse
            from arc.orchestrator import Orchestrator
            k = Orchestrator(a.rid).reuse_key("reference", ref_params or {})
            print(json.dumps({"key_sha": reuse.key_sha(k), "key": k}, default=str))
            return 0
        res = quality(a.rid, a.setting, a.resin_src or str(CODE), ref_params=ref_params)
        return 0 if not res.get("error") else 1
    if not a.loads:
        ap.error("--loads is required (except with --quality)")
    spec = json.loads((CODE / "runs" / a.rid / "spec.json").read_text())
    loads = [int(x) for x in a.loads.split(",") if x]
    try:
        plan(spec, a.engine, a.benchmark, loads, a.setting, a.capture, a.gate_waiting)  # refuses before any lease
    except fb.FixedBenchmarkError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    recs = run(a.rid, spec, a.engine, a.benchmark, loads, setting=a.setting, fresh=a.fresh, capture=a.capture,
               gate_waiting_ok=a.gate_waiting)
    return 0 if all(not r["error"] for r in recs) else 1


if __name__ == "__main__":
    sys.exit(main())
