"""What the fixed-benchmark capture costs, measured (the lead, 2026-12-03: the overhead stated, never assumed; and the
step recorder must not change step time on the same shapes).

The default arm, `recorder` (the lead, 2026-12-03 21:52: cheap, one GPU, a few minutes): one engine job on 1x H200,
Inkling-2-Mini with the launch pair (engine b49eb730, setting release), no load. The runner's step recorder is attached
switched off, and the same step shapes are timed back to back with it off and on (off, on, on, off per round;
resin_worker.overhead_ab): steady decode at batch 1, 4, 8, 16 and 32, decode at batch 4 and 16 while a long prompt is
read (mixed steps, the scored loads' commonest), and one prompt chunk from an empty cache. Per shape: the median step
wall off and on, the difference, and the noise (the spread of the off passes); the recorder's own hot-path time.

The engine's own records (request log, every-step telemetry) are written by its HTTP session (resin-py http_session.rs,
telemetry.rs), which direct engine steps do not use, and vLLM's observation flags act in its server: those need an
end-to-end load (a short fixed-shape one, not AgentX) and stay off for scored loads until measured.

The arms `e2e-ours` and `e2e-vllm` (the lead, 2026-12-03 22:05) measure those end to end: a short fixed-shape load
(aiperf, 16 users, 4,096-token prompts and 512-token replies, 16 warm-up requests, 600 s) on 1x H200, four jobs one
after another per engine in the order off, on, on, off (each a fresh server; the two off jobs' spread is the noise).
Ours: capture off against "full" (the HTTP session's request log and every-step telemetry, and the step recorder: what
the scored loads would run). vLLM: the recipe's arguments against the same plus the observation flags
(arc/fixed_benchmark.observe_args). Compared per engine: total tok/s per GPU, ITL p50 and TTFT p50.

The AgentX arms below (each 1,200 s measured, but Inkling's AgentX warm-up at 16 users alone takes ~105-150 min; stopped
2026-12-03 21:52 for cost) run only when named in --arms. Each its own job (infra/launcher/job.py, detached):

  vllm-off     vLLM with the recipe's arguments only
  vllm-on      the same, plus the observation-only flags (arc/fixed_benchmark.observe_args: cached tokens per request
               and per-request spans to the in-container receiver)
  ours-off     our engine with no capture
  ours-engine  the engine's own request log and every-step telemetry
  ours-full    those and the runner's step recorder

Compared: total tok/s per GPU, p90 interactivity and TTFT (each arm against its off arm), and for the recorder the
engine's own step_ms (telemetry) per phase and rows between ours-engine and ours-full. Fast mode is not the fixed
benchmark: these numbers only compare the arms.

  /home/gaurav/anaconda3/bin/python -m infra.launcher.capture_ab [--arms recorder|e2e-ours,e2e-vllm]

Each arm waits for one GPU at a launcher run's priority (its want never makes another job yield), holding back while a
4-GPU job waits (it never takes GPUs a launch-critical job needs).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import fixed_benchmark as fb  # noqa: E402
from arc import remote_end  # noqa: E402
from arc.fixed_bench_run import BAR_ARGS, CONTEXT, REF_IMAGES  # noqa: E402
from arc import ledger  # noqa: E402
from arc.gpu_lease import gpu_lease, wants  # noqa: E402
from arc.spec import app_job, app_name  # noqa: E402
from infra.launcher import job  # noqa: E402

MODEL = "thinkingmachines/Inkling-2-Mini"
SPEC = {"model": MODEL, "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7", "hardware": {"gpu": "H200", "count": 1},
        "workload": {"kind": "agentx", "mode": "fast", "conc": [16]}}
SECONDS = 1200
ENGINE_TREE = "/home/gaurav/Work/Compilers/autoresearch-claude-release-b49eb730"  # the launch pair's engine (b49eb730)
TEXT = "runs/inkling-2-mini-h200x1-1202-184257/artifacts/reference/oracle.json"  # its gsm8k.json: the text shapes read
OVERHEAD_AB = {"rounds": 2, "batches": [1, 4, 8, 16, 32], "mixed": [4, 16], "steps": 60, "mixed_steps": 20}
RECORDER_PREDICTION = {
    "recorder_on_vs_off": "every shape's median step wall within 1% on vs off, and inside the off passes' own spread: "
                          "the recorder's hot path is ~20-60 us per step (a few small array copies, two CUDA event "
                          "records) against Inkling steps of ~9 ms (decode batch 1) to ~300 ms (mixed, an 8,192-token "
                          "chunk); the largest share at decode batch 1, at most ~0.7%",
    "hot_path_us_mean": "20-60",
    "wrong_if": "any shape's on median exceeds its off median by more than 1% and by more than the off passes' spread"}
E2E_WORKLOAD = {"kind": "fixed", "mode": "fast", "isl": 4096, "osl": 512, "conc": [16]}
E2E_SECONDS = 600
E2E_ORDER = ("off", "on", "on", "off")
E2E_METRICS = ("tput_per_gpu", "p50_itl", "p50_ttft")
E2E_PREDICTION = {
    "e2e_ours_full_vs_off": "total tok/s per GPU, ITL p50 and TTFT p50 within 2% and inside the two off jobs' spread: the "
                            "request log is two lines per request and the telemetry one record per step, both queued to "
                            "writer threads, and the recorder ~20-60 us per step against ITLs of tens of ms",
    "e2e_vllm_on_vs_off": "the same three within 2% and inside the off spread: the cached-token count is one field per "
                          "response; spans, when the frontend sends them, go out on a background exporter",
    "noise": "the two off jobs (fresh servers, possibly other GPUs) 1-3% apart",
    "wrong_if": "an engine's on median is more than 2% worse than its off median on any of the three and by more than "
                "the off spread"}
PREDICTION = {
    "vllm_on_vs_off": "total tok/s per GPU, p90 interactivity and p90 TTFT within 2% (one span per finished request on a "
                      "background exporter; the cached-token count is a field the frontend fills either way)",
    "ours_engine_vs_off": "within 2% (a writer thread per stream, the serving thread only queues)",
    "ours_full_vs_engine": "the engine's own step_ms per phase and rows within 1% at p50 (the recorder's hot path is a few "
                           "small array copies and two CUDA events, ~20-50 us against 10-100 ms steps), end to end within 2%",
    "wrong_if": "any arm differs from its baseline by more than 2% end to end, or the recorder moves p50 step_ms by more "
                "than 1% on any shape with at least 500 steps in both arms"}
TIMEOUT_S = 5400


def e2e_params(arm: str) -> tuple[str, dict]:
    """e2e-<engine>-<i>-<off|on>: one job of an end-to-end chain."""
    _, engine, i, state = arm.split("-")
    base = {"spec": {**SPEC, "workload": E2E_WORKLOAD}, "conc": [16], "duration_s": E2E_SECONDS, "timeout_s": 3600,
            "job_suffix": arm}
    if engine == "vllm":
        args, env = list(BAR_ARGS[MODEL]), {}
        if state == "on":
            obs, oenv = fb.observe_args({})
            args, env = args + obs, {**env, **oenv}
        return "agentx", {**base, "ref_image": REF_IMAGES[MODEL], "context": CONTEXT[MODEL], "ref_serve_args": args,
                          "ref_serve_env": env}
    return "resin", {**base, "oracle_file": None, "skip_accuracy": True, "profile": False, "diagnostic": False,
                     "setting": "release", "resin_src": ENGINE_TREE, "capture": "full" if state == "on" else "off"}


def e2e_summary(results: dict[str, dict]) -> dict:
    """Per metric: the off and on jobs' values, their medians, the difference and the off jobs' spread (the noise)."""
    out = {}
    for m in E2E_METRICS:
        vals: dict[str, list[float]] = {"off": [], "on": []}
        for arm, res in results.items():
            v = ((res.get("points") or [{}])[0]).get(m)
            if v is not None:
                vals[arm.rsplit("-", 1)[1]].append(float(v))
        if len(vals["off"]) < 2 or not vals["on"]:
            out[m] = {**vals, "error": "a job has no value"}
            continue
        off, on = statistics.median(vals["off"]), statistics.median(vals["on"])
        out[m] = {**vals, "off_median": round(off, 4), "on_median": round(on, 4),
                  "diff_pct": round(100 * (on - off) / off, 2) if off else None,
                  "noise_pct": round(100 * (max(vals["off"]) - min(vals["off"])) / off, 2) if off else None}
    return out


def kept_result(rid: str, arm: str) -> dict | None:
    """A job's result already there, valid and without an error (--resume); else None."""
    f = job.HOME / "runs" / rid / "jobs" / arm / "result.json"
    try:
        res = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    return res if not res.get("error") and ((res.get("points") or [{}])[0]).get("valid") else None


def arm_params(arm: str) -> tuple[str, dict]:
    if arm.startswith("e2e-"):
        return e2e_params(arm)
    if arm == "recorder":
        return "resin", {"spec": SPEC, "conc": [], "timeout_s": 2400, "job_suffix": "ab-recorder", "oracle_file": TEXT,
                         "profile": False, "setting": "release", "resin_src": ENGINE_TREE, "overhead_ab": OVERHEAD_AB}
    base = {"spec": SPEC, "conc": [16], "duration_s": SECONDS, "timeout_s": TIMEOUT_S, "job_suffix": f"ab-{arm}"}
    if arm.startswith("vllm"):
        args, env = list(BAR_ARGS[MODEL]), {}
        if arm == "vllm-on":
            obs, oenv = fb.observe_args({})
            args, env = args + obs, {**env, **oenv}
        return "agentx", {**base, "ref_image": REF_IMAGES[MODEL], "context": CONTEXT[MODEL], "ref_serve_args": args,
                          "ref_serve_env": env}
    mode = {"ours-off": "off", "ours-engine": "engine", "ours-full": "full"}[arm]
    return "resin", {**base, "oracle_file": None, "skip_accuracy": True, "profile": False, "diagnostic": False,
                     "capture": mode, "resin_src": str(ROOT)}


def run_arm(rid: str, arm: str) -> dict:
    name, params = arm_params(arm)
    d = job.HOME / "runs" / rid / "jobs" / arm
    d.mkdir(parents=True, exist_ok=True)
    (d / "params.json").write_text(json.dumps(params, indent=1))
    label = f"run-capture-ab-{arm}"  # a launcher run's priority (arc/lease_low.LOW): it never makes another job yield
    hold = lambda: any(int(w.get("gpus", 0)) >= 4 for w in wants())  # noqa: E731 - a 4-GPU job waiting goes first
    with gpu_lease(1, label, wait_s=8 * 3600, poll_s=20, hold=hold) as lease_id:
        remote_end.keep(lease_id, 1, label, app_name(rid, app_job(name, params)), remote_end.record_of(d / "result.json"),
                        rid)
        with open(d / "job.log", "a") as log:
            subprocess.run([sys.executable, "-m", "infra.launcher.job", name, "--run", rid, "--params",
                            str(d / "params.json"), "--out", str(d / "result.json")], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT)
    return json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {"error": "no result"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="recorder", help="recorder, or AgentX arms: vllm-off,vllm-on,ours-off,ours-engine,ours-full")
    ap.add_argument("--run", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="with --run: an e2e job whose valid result is already there is kept, not run again (a chain "
                         "stopped part way, e.g. to give its GPUs to another job, goes on where it stopped)")
    a = ap.parse_args()
    kind = "recorder" if a.arms == "recorder" else "e2e" if a.arms.startswith("e2e-") else "inkling"
    rid = a.run or f"capture-ab-{kind}-{time.strftime('%m%d-%H%M%S')}"
    if a.resume and not a.run:
        ap.error("--resume needs --run")
    if not a.resume:
        ledger.append(rid, "predictions", {"kind": "prediction", "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                           "before": "any arm starts", "arms": a.arms,
                                           **(RECORDER_PREDICTION if a.arms == "recorder" else E2E_PREDICTION
                                              if a.arms.startswith("e2e-") else PREDICTION)})
    from concurrent.futures import ThreadPoolExecutor
    arms = a.arms.split(",")
    if all(x in ("e2e-ours", "e2e-vllm") for x in arms):  # each engine's chain: its jobs one after another
        def chain(engine: str) -> dict:
            out: dict[str, dict] = {}
            for j in (f"{engine}-{i}-{state}" for i, state in enumerate(E2E_ORDER)):
                kept = kept_result(rid, j) if a.resume else None
                out[j] = kept if kept is not None else run_arm(rid, j)
            return out
        with ThreadPoolExecutor(max_workers=len(arms)) as ex:
            chains = dict(zip(arms, ex.map(chain, arms)))
        out = {engine: {"jobs": {j: {"error": r.get("error"), "app_id": r.get("app_id"),
                                     **{m: ((r.get("points") or [{}])[0]).get(m)
                                        for m in (*E2E_METRICS, "requests", "valid")}} for j, r in res.items()},
                        "summary": e2e_summary(res)} for engine, res in chains.items()}
        f = job.HOME / "runs" / rid / "capture_ab.json"
        f.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return 0
    with ThreadPoolExecutor(max_workers=len(arms)) as ex:  # each arm queues for its own GPU
        results = dict(zip(arms, ex.map(lambda arm: run_arm(rid, arm), arms)))
    out = {}
    for arm, res in results.items():
        if arm == "recorder":
            ab = res.get("overhead_ab") or {}
            out[arm] = {"error": res.get("error"), "app_id": res.get("app_id"), "files_complete": res.get("files_complete"),
                        "engine": {k: (res.get("read_back") or {}).get(k) for k in ("max_running_requests", "context_length",
                                                                                    "scheduler")},
                        "shapes": {k: {x: v.get(x) for x in ("off_median_ms", "on_median_ms", "diff_pct", "noise_pct")}
                                   for k, v in (ab.get("shapes") or {}).items()},
                        "recorder": ab.get("recorder"), "seconds": ab.get("seconds")}
            continue
        pt = (res.get("points") or [{}])[0]
        out[arm] = {"error": res.get("error"), "app_id": res.get("app_id"), "files_complete": res.get("files_complete"),
                    **{k: pt.get(k) for k in ("tput_per_gpu", "p90_intvty", "p90_ttft", "p50_itl", "requests", "valid")}}
    f = job.HOME / "runs" / rid / "capture_ab.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
