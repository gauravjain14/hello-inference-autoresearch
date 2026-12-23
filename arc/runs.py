"""Launcher runs on disk: create one, start or resume its orchestrator, and read its state back from the ledger.

runs/<id>/spec.json            the validated RunSpec (an uploaded trace is stored as runs/<id>/inputs/trace.jsonl,
                               uploaded eval rows as runs/<id>/inputs/evals/<name>.jsonl)
runs/<id>/ledger/*.jsonl       hash-chained records: control, phases, jobs, points, accounting, levers, agents, gate,
                               kar, loop, decisions
runs/<id>/orchestrator.log     the orchestrator's stdout
runs/<id>/report.md            the stopping rule's verdict, written by the last phase
Every status the launcher API reports is derived from those records; nothing else holds state.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from arc import agents, ledger, review, spend, steering
from arc.agents import alive as _alive_child
from arc.gpu_lease import ROOT
from arc.lease_low import wait_state
from arc.spec import PHASE_TITLES, PHASES, STAGE_PHASES, STOP_RULE, RunSpec, run_id
from arc.spend import _ts

from arc import env as arc_env

PY = arc_env.python_bin()
RUNS = ROOT / "runs"
HF_HUB = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
LIVE_RUN = "dsv41-h200"  # the lead's live run: listed read-only, never started or stopped from here


def is_launcher_run(rid: str) -> bool:
    return (RUNS / rid / "spec.json").exists()


def list_ids() -> list[str]:
    ids = [p.parent.name for p in RUNS.glob("*/spec.json")]
    return sorted(ids, key=lambda r: created(r), reverse=True)


def created(rid: str) -> float:
    for r in ledger.read(rid, "control"):
        if r.get("kind") == "run_created":
            return float(r.get("created") or 0)
    return 0.0


class Refused(ValueError):
    """The launcher does not create this run; the message says what it needs."""


BASIS_STAGES = ("v1",)  # stages that must name what they build on (docs/researcher_spec.md: v0 -> v0.5 -> v1 -> v2/v3)
SHA_REF = re.compile(r"^([a-z_]+):([0-9a-f]{8,64})$")


def _run_folder(rid: str) -> Path | None:
    """A run's folder in this checkout or in any other home the app reads (arc/stages_app.py homes())."""
    if (RUNS / rid).is_dir():
        return RUNS / rid
    from arc import stages_app
    return next((h / "runs" / rid for h in stages_app.homes() if (h / "runs" / rid).is_dir()), None)


def _resolve(rid: str, ref: str) -> dict:
    """One basis reference: a ledger record (`<stream>:<sha prefix>`) or a file of the run; what it is and where."""
    import hashlib

    d = _run_folder(rid)
    if d is None:
        return {"run": rid, "ref": ref, "ok": False, "why": f"no run {rid} in this app's homes"}
    m = SHA_REF.match(ref)
    if m:
        f = d / "ledger" / f"{m.group(1)}.jsonl"
        hits = [json.loads(ln) for ln in (f.read_text().splitlines() if f.exists() else []) if ln.strip()]
        hits = [h for h in hits if str(h.get("sha", "")).startswith(m.group(2))]
        if len(hits) != 1:
            return {"run": rid, "ref": ref, "ok": False, "why": f"{len(hits)} records of {rid}'s {m.group(1)} stream match"}
        rec = hits[0]["rec"]
        return {"run": rid, "ref": ref, "ok": True, "home": str(d.parent.parent), "kind": rec.get("kind"),
                "sha": hits[0]["sha"], "summary": str(rec.get("summary") or "")[:300]}
    f = (d / ref).resolve()
    if not str(f).startswith(str(d.resolve()) + os.sep) or not f.is_file():
        return {"run": rid, "ref": ref, "ok": False, "why": f"no file {ref} in run {rid}"}
    return {"run": rid, "ref": ref, "ok": True, "home": str(d.parent.parent), "file": str(f),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def basis(spec: RunSpec) -> dict:
    """What a stage run builds on, resolved: {refuse, gaps, v0, v05}. A v1 run without a v0.5 roofline that resolves is
    refused; one without a v0 result (v0_missing says why) is created with the blocking gap 'v0 baseline missing'."""
    b = spec.builds_on
    if spec.stage not in BASIS_STAGES and b is None:
        return {"refuse": None, "gaps": [], "v0": None, "v05": None}
    v05 = _resolve(b.v05_run, b.v05_file) if b and b.v05_run else None
    v0 = _resolve(b.v0_run, b.v0_record) if b and b.v0_run else None
    need = spec.stage in BASIS_STAGES
    refuse = None
    if need and not v05:
        refuse = (f"a stage-{spec.stage} run names the v0.5 roofline it builds on: builds_on.v05_run and v05_file "
                  "(e.g. the v0.5 run's analysis/roofline.json)")
    elif v05 and not v05["ok"]:
        refuse = f"builds_on: the v0.5 roofline does not resolve: {v05['why']}"
    elif v0 and not v0["ok"]:
        refuse = f"builds_on: the v0 result does not resolve: {v0['why']}"
    elif need and not v0 and not (b and b.v0_missing):
        refuse = (f"a stage-{spec.stage} run names the v0 result it builds on (builds_on.v0_run and v0_record: our engine "
                  "on the fixed benchmark), or says why there is none (builds_on.v0_missing), which the run then carries "
                  "as a blocking gap")
    from arc import gaps as G
    gaps = ([{"id": "v0-baseline", "gap": "v0 baseline missing", "why": b.v0_missing,
              "want": G.want_of({}, spec.model_dump())}]  # what closes it by itself (arc/gaps.py satisfies)
            if need and not v0 and b and b.v0_missing else [])
    return {"refuse": refuse, "gaps": gaps, "v0": v0, "v05": v05}


def record_basis(rid: str, b: dict, who: str, why: str | None = None, automatic: bool = False) -> None:
    """The run's basis and its blocking gaps on the record (stream control): `builds_on` (v0, v0.5 as resolved), a
    `blocking_gap` for each gap, and `blocking_gap_closed` for an open gap the new basis closes. `automatic`: the app
    did it by itself (arc/gaps.py), which no account of interventions counts."""
    auto = {"automatic": True} if automatic else {}
    ledger.append(rid, "control", {"kind": "builds_on", "v0": b["v0"], "v05": b["v05"], "who": who, **auto,
                                   **({"why": why} if why else {}),
                                   "summary": "builds on: v0 " + (f"{b['v0']['run']} {b['v0']['ref']}" if b["v0"] else "missing")
                                              + "; v0.5 " + (f"{b['v05']['run']} {b['v05']['ref']}" if b["v05"] else "missing")})
    open_ = open_gaps(rid)
    for g in b["gaps"]:
        if g["id"] not in open_:
            ledger.append(rid, "control", {"kind": "blocking_gap", **g, "summary": f"blocking gap: {g['gap']} ({g['why']})"})
    if b["v0"] and "v0-baseline" in open_:
        ledger.append(rid, "control", {"kind": "blocking_gap_closed", "id": "v0-baseline", "by": b["v0"], "who": who, **auto,
                                       "summary": f"v0 baseline: {b['v0']['run']} {b['v0']['ref']}"
                                                  + (" (closed by the app)" if automatic else "")})


def open_gaps(rid: str) -> dict[str, dict]:
    """The run's blocking gaps not closed since, by id."""
    return gaps_of(ledger.read(rid, "control"))


def gaps_of(control: list[dict]) -> dict[str, dict]:
    """The blocking gaps in these control records that no later record closed, by id."""
    out: dict[str, dict] = {}
    for r in control:
        if r.get("kind") == "blocking_gap":
            out[r["id"]] = r
        elif r.get("kind") == "blocking_gap_closed":
            out.pop(r.get("id"), None)
    return out


def create(spec: RunSpec) -> str:
    b = basis(spec)
    if b["refuse"]:
        raise Refused(b["refuse"])
    rid = run_id(spec)
    d = RUNS / rid
    n = 1
    while d.exists():
        n += 1
        d = RUNS / f"{rid}-{n}"
    rid = d.name
    d.mkdir(parents=True)
    data = spec.model_dump()
    if spec.workload.kind == "trace" and spec.workload.trace_jsonl:
        (d / "inputs").mkdir()
        (d / "inputs" / "trace.jsonl").write_text(spec.workload.trace_jsonl)
        data["workload"]["trace_jsonl"] = None
        data["workload"]["trace_file"] = f"runs/{rid}/inputs/trace.jsonl"
    for i, es in enumerate(spec.fidelity.evals):  # uploaded eval rows: stored as files, like a trace
        if es.jsonl:
            (d / "inputs" / "evals").mkdir(parents=True, exist_ok=True)
            (d / "inputs" / "evals" / f"{es.name}.jsonl").write_text(es.jsonl)
            data["fidelity"]["evals"][i].update(jsonl=None, file=f"runs/{rid}/inputs/evals/{es.name}.jsonl")
    (d / "spec.json").write_text(json.dumps(data, indent=1))
    ledger.append(rid, "control", {"kind": "run_created", "created": time.time(), "model": spec.model,
                                   "hardware": spec.hardware.model_dump(), "budget_usd": spec.budget_usd,
                                   "dry_run": spec.dry_run, "summary": f"launched: {spec.model} on "
                                   f"{spec.hardware.count}x {spec.hardware.gpu}, ${spec.budget_usd:g}, "
                                   f"{spec.timeline_h:g} h" + (" (dry run)" if spec.dry_run else "")})
    if b["v0"] or b["v05"] or b["gaps"]:  # what the stage builds on, and a missing v0 as a blocking gap
        record_basis(rid, b, "the run's spec, at launch")
    if spec.targets:  # the published numbers the run is measured against, as launched (arc/targets.py)
        ledger.append(rid, "control", {"kind": "targets_set", "who": "the run's spec, at launch",
                                       "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                       "targets": [t.model_dump() for t in spec.targets],
                                       "summary": f"{len(spec.targets)} target(s): " + "; ".join(
                                           f"{t.metric} {t.value:g} {t.unit} at {t.users} users ({t.source[:60]})"
                                           for t in spec.targets)[:700]})
    return rid


def orchestrator_pid(rid: str) -> int | None:
    starts = [r for r in ledger.read(rid, "control") if r.get("kind") == "orchestrator_start"]
    return int(starts[-1]["pid"]) if starts else None


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return _alive_child(pid)


SCOPE_ENV = "ARC_RUN_SCOPE"  # "0": never start an orchestrator in a systemd scope of its own (tests, hosts without one)


def systemd_scopes() -> bool:
    """Whether this host can put a process in a transient systemd user scope (one `systemd-run --user --scope` of
    `true`, asked once per process)."""
    global _SCOPES
    if os.environ.get(SCOPE_ENV) == "0":
        return False
    if _SCOPES is None:
        try:
            _SCOPES = subprocess.run(["systemd-run", "--user", "--scope", "--collect", "--quiet", "--", "true"],
                                     capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _SCOPES = False
    return _SCOPES


_SCOPES: bool | None = None


def scope_name(rid: str) -> str:
    """arc-run-<rid>-<n>: n counts this run's orchestrator starts, so a resume never meets a scope of the same name."""
    n = 1 + sum(1 for r in ledger.read(rid, "control") if r.get("kind") == "orchestrator_start")
    return f"arc-run-{re.sub(r'[^A-Za-z0-9_.-]', '-', rid)}-{n}"


def own_scope() -> str | None:
    """The systemd unit this process runs in (/proc/self/cgroup's last part), None off systemd."""
    try:
        path = Path("/proc/self/cgroup").read_text().strip().splitlines()[-1].split(":", 2)[-1]
    except (OSError, IndexError):
        return None
    unit = path.rstrip("/").rsplit("/", 1)[-1]
    return unit if unit.endswith((".scope", ".service")) else None


def start(rid: str, env: dict | None = None) -> int:
    """Start the run's orchestrator detached: its own session, and, where systemd is there, its own transient user
    scope (arc-run-<rid>-<n>). A new session leaves the launcher's process group but not its service's cgroup:
    restarting the launcher's service stopped every run it had started (2026-12-04 06:16, run
    deepseek-v4-1-flash-h200x4-1204-060603). In a scope of its own the orchestrator outlives the launcher's service.
    `systemd-run --scope` executes the command itself, so the pid returned is the orchestrator's (a reload hands its
    GPU lease to it). The orchestrator records the scope it runs in (orchestrator_start.scope). `env`: more variables
    for it (a reloading orchestrator hands its GPU lease over in ARC_RELOAD_LEASE)."""
    d = RUNS / rid
    log = open(d / "orchestrator.log", "ab")
    cmd = [PY, "-m", "arc.orchestrator", rid]
    if systemd_scopes():
        cmd = ["systemd-run", "--user", "--scope", "--collect", "--quiet", f"--unit={scope_name(rid)}", "--", *cmd]
    child_env = {**os.environ, "ARC_HOME": str(ROOT), "PYTHONUNBUFFERED": "1"}
    child_env.setdefault("ARC_AGENT_BACKEND", "agy")
    child_env.setdefault("ARC_WT_ROOT", str(ROOT.parent / f"{ROOT.name}-runs"))
    if not child_env.get("GEMINI_API_KEY"):
        gkey = agents.gemini_api_key()
        if gkey:
            child_env["GEMINI_API_KEY"] = gkey
    if not child_env.get("ANTHROPIC_API_KEY"):
        akey = agents.anthropic_api_key()
        if akey:
            child_env["ANTHROPIC_API_KEY"] = akey
    if not child_env.get("OPENROUTER_API_KEY"):
        orkey = agents.openrouter_api_key()
        if orkey:
            child_env["OPENROUTER_API_KEY"] = orkey
    child_env.update(env or {})
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         env=child_env)
    return p.pid


def set_priority(rid: str, priority: str, summary: str, default: bool = False) -> None:
    """A run's GPU priority (arc.lease_low): "lane" (its jobs wait as a lane's do and don't yield to lanes; only an
    open lane_a-* want holds them back), "launch" (the class of launch gates and scored loads: for a run on the launch
    path, e.g. the kernel loop on the site that decides the launch; the lead, 2026-12-04) or "low" (launcher runs yield
    to every lane). The running orchestrator reads the latest record at its next lease poll. `default`: set at launch,
    not by an operator."""
    if priority not in ("lane", "low", "launch"):
        raise ValueError('priority must be "lane", "launch" or "low"')
    _control(rid, {"kind": "priority_set", "priority": priority, "summary": summary[:300],
                                   **({"default": True} if default else {})})


def home_of(rid: str) -> Path:
    """The checkout whose runs/<rid> is the run (it holds spec.json): this one, else any home the app reads. An operator's
    control record goes there: run 1204-013634's lane class, set from the main checkout, went to a new ledger of the
    same name in that checkout (ledger.append makes the folder), and the run never read it."""
    from arc import stages_app
    for h in [ledger.ROOT, *stages_app.homes()]:
        if (Path(h) / "runs" / rid / "spec.json").is_file():
            return Path(h)
    raise ValueError(f"run {rid}: not in {ledger.ROOT} nor in any home the app reads (stages_app.homes); nothing recorded")


def _control(rid: str, rec: dict) -> str:
    """An operator's control record, in the run's own ledger wherever it lives (home_of)."""
    return ledger.append(rid, "control", rec, root=home_of(rid))


# control records an operator makes
OPERATOR_KINDS = ("priority_set", "stop_requested", "resume_requested", "hold_requested", "hold_released",
                  "reload_requested", "tamper_cleared", "timeline_extended", "job_requested_operator",
                  "job_cancelled_operator")

# what an operator may ask a running run to measure (POST /v1/runs/{id}/jobs), and the parameters each takes: the
# orchestrator fills in the run's own spec, engine tree and setting, so a request names only what differs
OPERATOR_JOBS = {"profile": frozenset({"job", "only", "batch", "layout", "steps", "limit_s", "engine_config", "setting",
                                       "roofline", "windows", "long_tokens", "prompts", "context", "max_batch", "about",
                                       "loads", "host_sampling", "engine_env", "engine"})}
# "engine": "run" (default, the run's own integration tree) or "main" (the checkout the orchestrator runs from, at its
# head: to measure an engine change that is on main and not in the run's tree); "engine_env": switches the settings
# file allows (named_settings.forbidden holds them, as every engine job's)


def request_job(rid: str, job: str, params: dict, by: str, why: str, prediction: dict | None = None) -> str:
    """Ask a running run to measure something with its own job (POST /v1/runs/{id}/jobs): queued in its control stream
    (an operator act, job_requested_operator) and run by its orchestrator at its next phase or kernel-loop round
    boundary, under the run's own GPU lease and budget (Orchestrator.serve_operator_jobs). `prediction`, written before
    the job: {id?, scenario, metric: "step_ms_p50", predicted, band: [lo, hi], decisive?}; the run records the measured
    value and whether the band held. Returns the job's tag."""
    if job not in OPERATOR_JOBS:
        raise ValueError(f"an operator job is one of {sorted(OPERATOR_JOBS)}")
    if params.get("engine", "run") not in ("run", "main") if isinstance(params, dict) else False:
        raise ValueError('"engine" is "run" (the run\'s own tree) or "main"')
    if not isinstance(params, dict) or set(params) - OPERATOR_JOBS[job]:
        raise ValueError(f"{job} takes only {sorted(OPERATOR_JOBS[job])}; not {sorted(set(params or {}) - OPERATOR_JOBS[job])}")
    if not str(by).strip() or not str(why).strip():
        raise ValueError("an operator job says who asks and why")
    if prediction is not None:
        lo, hi = (prediction.get("band") or [None, None])[:2]
        if not (prediction.get("scenario") and prediction.get("metric") == "step_ms_p50"
                and isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo <= hi):
            raise ValueError('a prediction is {scenario, metric: "step_ms_p50", predicted, band: [lo, hi]}')
    n = 1 + sum(1 for r in ledger.read(rid, "control") if r.get("kind") == "job_requested_operator")
    tag = f"op{n}-{job}"
    ledger.append(rid, "control", {"kind": "job_requested_operator", "tag": tag, "job": job, "params": params, "by": by,
                                   "why": why, "prediction": prediction,
                                   "summary": f"{job} job {tag} asked by {by}: {why}"[:600]})
    return tag


def cancel_job(rid: str, tag: str, by: str, why: str) -> str:
    """Withdraw an operator job the run has not started (POST /v1/runs/{id}/jobs/{tag}/cancel): recorded in its control
    stream (job_cancelled_operator); the orchestrator never runs it. One already done stays done."""
    if not str(by).strip() or not str(why).strip():
        raise ValueError("a cancel says who and why")
    if not any(r.get("kind") == "job_requested_operator" and r.get("tag") == tag for r in ledger.read(rid, "control")):
        raise ValueError(f"no operator job {tag!r} in this run")
    return ledger.append(rid, "control", {"kind": "job_cancelled_operator", "tag": tag, "by": by, "why": why,
                                          "summary": f"operator job {tag} withdrawn by {by}: {why}"[:600]})


def operator_measure(run_dir: Path, tag: str, scenario: str) -> float | None:
    """A profile job's decode step time for one scenario: the median of every recorded window's step times
    (runs/<rid>/profile/<tag>/<scenario>.json, the profile phase's record)."""
    try:
        rec = json.loads((run_dir / "profile" / tag / f"{scenario}.json").read_text())
    except (OSError, ValueError):
        return None
    steps = sorted(float(x) for w in rec.get("windows") or [] for x in w.get("step_ms") or [])
    if not steps:
        return None
    m = len(steps) // 2
    return round(steps[m] if len(steps) % 2 else (steps[m - 1] + steps[m]) / 2, 3)
MAX_TIMELINE_H = 168  # arc.spec.RunSpec.timeline_h's own limit, for the timeline with every extension


def extend_timeline(rid: str, hours: float, by: str, why: str) -> str:
    """Give a run `hours` more (the launcher's POST /runs/{id}/timeline): an operator act in the run's control stream,
    listed with its interventions. The orchestrator's deadline is the spec's timeline_h plus every extension
    (timeline_h()), read at each check, so a running one sees it at once and a job refused by the timeline fits after
    it. Refused without a reason, a name, a positive number of hours, or beyond MAX_TIMELINE_H in all."""
    hours = float(hours)
    if not (hours > 0):
        raise ValueError("an extension is a positive number of hours")
    if not str(by).strip() or not str(why).strip():
        raise ValueError("an extension says who and why")
    base = RunSpec.model_validate(json.loads((ledger.ROOT / "runs" / rid / "spec.json").read_text())).timeline_h
    if timeline_h(rid, base) + hours > MAX_TIMELINE_H:
        raise ValueError(f"a run's timeline is at most {MAX_TIMELINE_H} h in all")
    return _control(rid, {"kind": "timeline_extended", "hours": hours, "by": by, "why": why,
                                          "summary": f"timeline extended by {hours:g} h by {by}: {why}"[:600]})


def timeline_h(rid: str, base: float) -> float:
    """The run's timeline: its spec's `base` hours plus every operator extension (control/timeline_extended)."""
    return base + sum(float(r.get("hours") or 0) for r in ledger.read(rid, "control")
                      if r.get("kind") == "timeline_extended")


def interventions(ctl: list[dict], steer: list[dict] | None = None) -> list[str]:
    """The report's "Operator interventions": every `operator_intervention` record (the operator's own account,
    citing the control records it covers by index), then every operator control record after launch that no account
    cites, then every steering act (arc/steering.py; `steer`: the run's steering stream: who, when, what it changed
    and why; refused and pending requests too), so nothing an operator did is left out. Defaults recorded at launch
    are not interventions."""
    told = [r for r in ctl if r.get("kind") == "operator_intervention"]
    cited = {i for r in told for i in (r.get("records") or []) if isinstance(i, int)}
    out = []
    for n, r in enumerate(told, 1):
        refs = ", ".join(f"control#{i} {ctl[i].get('kind')} at {str(ctl[i].get('t', ''))[:19]}"
                         for i in (r.get("records") or []) if isinstance(i, int) and 0 <= i < len(ctl))
        out.append(f"{n}: {r.get('summary')}" + (f" (ledger: {refs})" if refs else ""))
    loose = [(i, r) for i, r in enumerate(ctl) if r.get("kind") in OPERATOR_KINDS and not r.get("default")
             and i not in cited]
    for i, r in loose:
        out.append(f"{len(out) + 1}: {r.get('kind')} at {str(r.get('t', ''))[:19]}: {r.get('summary') or ''} "
                   f"(ledger: control#{i}; no account recorded)")
    out += [f"{len(out) + n}: {line}" for n, line in enumerate(steering.intervention_lines(ctl, steer or []), 1)]
    return out or ["None: no operator action after launch."]


def limits(rid: str) -> list[str]:
    """What this run could not do or cannot be sure of, from its own records, never written by hand: a report must not
    claim a capability the run did not use (the lead, 2026-12-02), or a layout it did not save."""
    return _kar_limits(rid) + _kernel_loop_limits(rid) + _layout_limits(rid)


def _kernel_loop_limits(rid: str) -> list[str]:
    from arc import kernel_loop
    return kernel_loop.limits(rid)


def _layout_limits(rid: str) -> list[str]:
    doubt = steering.layout_doubt(rid)
    return [doubt] if doubt else []


def _kar_limits(rid: str) -> list[str]:
    """What kar did in the run, from the kar stream's requests, verdicts and signed task snapshots."""
    kar = ledger.read(rid, "kar")
    asked = [r for r in kar if r.get("kind") == "kar_requested"]
    judged = [r for r in kar if r.get("kind") == "kar_verdict"]
    signed = [r for r in kar if r.get("kind") == "kar_task"]
    ran = [r for r in judged if r.get("status") not in ("refused",)]
    gate = "all kernel work went through the normal gate (op tests, fidelity, measurement)"
    if not asked and not judged:
        return [f"kar ran no kernel tasks in this run (no lane asked for it); {gate}."]
    if not ran:
        absent = [r for r in judged if "not installed" in str(r.get("log_tail") or "")]
        if absent and len(absent) == len(judged):
            return [f"kar was not installed during this run; {gate} ({len(judged)} kar request"
                    f"{'s' if len(judged) != 1 else ''} refused)."]
        return [f"kar ran no kernel tasks: its {len(judged)} request{'s were' if len(judged) != 1 else ' was'} refused; "
                f"{gate}."]
    sim = any(r.get("mock") or r.get("simulated") for r in ran) or _dry(rid)
    how = ("with the data-only layer: kar's driver imported none of their code (arc/kar_guard.py)" if signed
           else "from kar's own read-only repository")
    return [f"kar ran {len(ran)} kernel task{'s' if len(ran) != 1 else ''}{' (simulated: a dry run)' if sim else ''}, "
            f"{how}; their floors and SOL% are task-declared, and the run's own floors come from its time accounting."]


def _dry(rid: str) -> bool:
    try:
        return bool(json.loads((RUNS / rid / "spec.json").read_text()).get("dry_run"))
    except (OSError, ValueError):
        return False


def coverage(fidelity) -> str | None:
    """What a fidelity result did not judge, from the result itself (its `practical` part); None when nothing is missing
    or the result has no such part. The records stay as they are: this is said next to them when they are shown."""
    f = fidelity if isinstance(fidelity, dict) else {}
    p = f.get("practical") if isinstance(f.get("practical"), dict) else f
    if "short" not in p and "long" not in p:
        return None
    gone = p.get("excluded") or []
    if not isinstance(gone, list):
        return "rows that could not be read from the record"
    if p.get("long") and not gone:
        return None
    return ("short rows only: no long row was judged" if not p.get("long") else "some rows were not judged") + (
        f" (left out: {'; '.join(map(_left_out, gone))})" if gone else "")


def _left_out(x) -> str:
    """One left-out row and the reason its record gives."""
    if not isinstance(x, dict):
        return "a row that could not be read"
    ref, ours = x.get("ref_prompt_acc"), x.get("ours_prompt_acc")
    why = x.get("why") or (f"accuracy on its prompt: reference {ref}, ours {ours}" if None not in (ref, ours)
                           else "reason not recorded")
    return f"{x.get('row', 'a row with no name')}, {why}"


def fidelity_limits(rid: str) -> list[str]:
    """What the run's accuracy checks did not cover, from its own records. A part that can't be read says so and the
    other parts are still shown."""
    out: list[str] = []
    for what, part in (("the starting engine's accuracy check", _start_coverage),
                       ("the gates' accuracy checks", _gate_coverage),
                       ("the prompts that were left out", _left_out_prompts), ("the longest prompt", _longest_prompt),
                       ("the reference's GSM8K scores", _reference_scores), ("the thinking effort", _thinking_level),
                       ("what is proven", _what_is_proven)):
        try:
            out += part(rid)
        except Exception as e:  # noqa: BLE001 - a bad record is shown as one, and never stops the report
            out.append(f"Could not be read from this run's records: {what} ({type(e).__name__}).")
    return out


def all_limits(rid: str) -> list[str]:
    """The report's limits: what the run could not do or be sure of (limits), and what its accuracy checks did not cover.
    A part that can't be read says so, and the other parts are still shown."""
    out: list[str] = []
    for what, part in (("its kernel tasks", _kar_limits), ("its kernel loop", _kernel_loop_limits), ("its layout", _layout_limits)):
        try:
            out += part(rid)
        except Exception as e:  # noqa: BLE001
            out.append(f"Could not be read from this run's records: {what} ({type(e).__name__}).")
    return out + fidelity_limits(rid)


def _start_coverage(rid: str) -> list[str]:
    return [f"The starting engine's accuracy was judged on {coverage(r['practical'])}." for r in ledger.read(rid, "loop")
            if r.get("kind") == "fidelity_accepted" and coverage(r.get("practical"))]


def _gate_coverage(rid: str) -> list[str]:
    return [f"{g.get('lever') or g.get('request')}: verdict {g.get('verdict')} on {coverage(g['fidelity'])}."
            for g in ledger.read(rid, "gate") if g.get("kind") == "gate_verdict" and coverage(g.get("fidelity"))]


def _reference(rid: str) -> dict:
    """The run's last reference result; {} when it has none. A result that is not a record raises."""
    got = next((r.get("result") for r in reversed(ledger.read(rid, "phases"))
                if r.get("kind") == "phase_done" and r.get("phase") == "reference"), None)
    if got is not None and not isinstance(got, dict):
        raise TypeError("the reference result is not a record")
    return got or {}


def _left_out_prompts(rid: str) -> list[str]:
    out = []
    for x in _reference(rid).get("skipped") or []:
        if not isinstance(x, dict):
            out.append("A prompt was left out; its record could not be read.")
            continue
        n = x.get("n_prompt")
        size = f"{n:,} tokens" if isinstance(n, int) else "size not recorded"
        out.append(f"Prompt {x.get('id', 'with no name')} ({size}) was left out: {x.get('why') or 'the record gives no reason'}.")
    return out


def _longest_prompt(rid: str) -> list[str]:
    name = _reference(rid).get("oracle_file")
    if not name:
        return []
    most = max(x["n_prompt"] for x in json.loads((ROOT / name).read_text())["rows"])
    return [f"The longest prompt checked was {most:,} tokens."]


def _reference_scores(rid: str) -> list[str]:
    """Every recorded reference GSM8K score for this run's model and machine, when there is more than one: they differ
    by the context the reference was served with, and between repeats. Another run that can't be read is skipped and
    counted: one broken run must not break this run's report."""
    spec = _spec(rid)
    if not spec or _dry(rid):
        return []
    seen, rows, bad = set(), [], 0
    for path in sorted(RUNS.glob("*/spec.json")):
        other = path.parent.name
        try:
            sp = json.loads(path.read_text())
            if sp.get("dry_run") or any(sp.get(k) != spec.get(k) for k in ("model", "hardware")):
                continue
            for r in ledger.read(other, "phases"):
                if r.get("kind") != "phase_done" or r.get("phase") != "reference":
                    continue
                res = r.get("result") or {}
                acc, args, job = res.get("accuracy") or {}, res.get("serve_args") or [], res.get("app_id")
                if acc.get("acc") is None or (job and job in seen):
                    continue
                ctx = args[args.index("--max-model-len") + 1] if "--max-model-len" in args[:-1] else None
                rows.append(f"{acc['acc']} ({acc.get('n', 'an unrecorded number of')} questions, " + (
                    f"{int(ctx):,}-token context, " if str(ctx).isdigit() else "") + f"run {other})")
                seen.add(job)
        except Exception:  # noqa: BLE001
            bad += 1
    note = [f"{bad} other run(s) could not be read, so their scores may be missing here."] if bad else []
    return ([f"The reference's GSM8K score is not one number: {'; '.join(rows)}."] if len(rows) > 1 else []) + note


def _thinking_level(rid: str) -> list[str]:
    """The thinking effort the model's own chat template uses when a request names none, read from the template."""
    m = re.search(r"models--([^/]+)/snapshots/([0-9a-f]{40})", str(_reference(rid).get("model_path")))
    f = HF_HUB / f"models--{m[1]}" / "snapshots" / m[2] / "chat_template.jinja" if m else None
    if not f or not f.exists():
        return []
    eff = re.search(r"reasoning_effort if reasoning_effort is defined[^%]*? else ([0-9.]+)", f.read_text())
    return [f"The model's chat template uses thinking effort {eff[1]} when a request sets none. What the requests set "
            "is not recorded."] if eff else []


def _what_is_proven(rid: str) -> list[str]:
    """What the run turned on from the registry, each re-checked now with the registry's proof rule (arc/kb/proof.py):
    a record that merely has a `proof` field proves nothing (lane S), and a proof withdrawn since the run planned no
    longer counts. A run that turned a feature on without a proof that holds keeps its warning."""
    recs = ledger.read(rid, "capabilities")
    plan = [r for r in recs if r.get("kind") == "capability_plan"]
    enabled = [str(x) for x in (plan[-1].get("enabled") if plan else None) or []]
    if plan and not enabled:
        return ["The registry turned nothing on for this run: no capability was proven for its model and GPU."]
    on = {str(r.get("capability")): r for r in recs if r.get("kind") == "capability_enabled"}
    now = _proofs_now(rid, [on.get(c) or {"capability": c} for c in enabled], plan)
    bare = [c for c in enabled if now[c] is None]
    gone = [f"This run turned on {c}; its proof does not hold now: {now[c]['why']}." for c in enabled
            if now[c] is not None and now[c]["state"] != "proven"]
    return ([f"This run turned on {', '.join(bare)} with no proof in its records."] if bare else []) + gone


def _proofs_now(rid: str, enabled: list[dict], plan: list[dict]) -> dict:
    """{capability: the registry's proof state now, for this run's model and GPU, or None when its record cites no
    proof}, for a run's capability_enabled records."""
    from arc.kb import proof
    spec = _spec(rid)
    hw = spec.get("hardware") if isinstance(spec.get("hardware"), dict) else {}
    family = (plan[-1].get("features") or {}).get("family") if plan else None
    corpus, out = proof.Corpus(), {}
    for r in enabled:
        c = str(r.get("capability"))
        cite = r.get("proof") if isinstance(r.get("proof"), dict) else {}
        if not proof.cited({"fidelity": {"proof": cite}}):
            out[c] = None
            continue
        s = {"capability": c, "switch": r.get("switch"), "ran": r.get("ran"),
             "fidelity": {"status": "passed", "proof": {k: cite.get(k) for k in proof.KEYS}}}
        out[c] = proof.check(s, family=family, model=spec.get("model"), gpu=hw.get("gpu"), gpus=hw.get("count"),
                             corpus=corpus)
    return out


def _spec(rid: str) -> dict:
    try:
        got = json.loads((RUNS / rid / "spec.json").read_text())
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def report_markdown(rid: str, md: str | None) -> str | None:
    """The report as the owner reads it: its "Limits of this run" section derived from the run's records at read
    time (limits()), whatever wording the orchestrator that wrote the file used."""
    if not md:
        return md
    if "## Limits of this run" not in md:  # an older report: its own text stays, what it did not cover is added
        more = fidelity_limits(rid)
        return md + ("\n## Limits of the accuracy checks\n\n" + "\n".join(f"- {x}" for x in more) + "\n" if more else "")
    head, rest = md.split("## Limits of this run", 1)
    body = rest.lstrip("\n").split("\n")
    n = 0
    while n < len(body) and body[n].startswith("- "):
        n += 1
    return head + "## Limits of this run\n\n" + "\n".join([f"- {x}" for x in all_limits(rid)] + body[n:])


def clear_tamper(rid: str, by: str, why: str) -> str:
    """An operator's account that a ledger_tampered halt was not tampering (e.g. the orchestrator's own race): refused
    unless every stream's hash chain verifies. The halted loop reopens on the next resume (Orchestrator.tamper_cleared);
    an operator act, listed with the interventions."""
    if not why.strip():
        raise ValueError("clearing a tamper halt says why")
    chains = ledger.verify(rid)
    bad = sorted(k for k, v in chains.items() if not v.get("ok"))
    if bad:
        raise ValueError(f"the ledger's chains do not verify: {', '.join(bad)}")
    from arc.anchor import FOREIGN, Anchor
    heads = {k: {"n": v["n"], "head": v["head"]} for k, v in Anchor(rid).current().items() if k not in FOREIGN}
    return _control(rid, {"kind": "tamper_cleared", "by": by, "why": why, "chains": len(chains),
                                          "heads": heads,  # what the operator vouches for: the resume re-anchors to it
                                          "summary": f"tamper halt cleared by {by} (all {len(chains)} chains verify): {why}"[:600]})


def request_stop(rid: str) -> None:
    _control(rid, {"kind": "stop_requested", "summary": "stop requested from the launcher"})


def request_hold(rid: str, why: str, by: str = "operator") -> str:
    """Hold the run (the launcher's POST /runs/{id}/hold): the job it is running finishes; then it starts no GPU job and posts
    no GPU want until released. Its phases and CPU work are untouched. Recorded in the run's control stream."""
    if not why.strip():
        raise ValueError("a hold says why")
    return _control(rid, {"kind": "hold_requested", "by": by, "why": why,
                                          "summary": f"hold requested by {by}: {why}"[:400]})


def request_reload(rid: str, why: str, by: str = "operator", commit: str | None = None) -> str:
    """Reload the run's code at its next GPU job (POST /runs/{id}/reload): the orchestrator takes that job's GPU lease as
    usual, then, instead of running the job, starts its successor from the checkout as it is now, hands the lease to it
    and exits; the successor runs the job under the same lease. No job is cut off and no other job can take the GPUs
    between the two (Orchestrator.reload_now). Recorded in the run's control stream; an intervention like every operator
    act."""
    if not why.strip():
        raise ValueError("a reload says why")
    return _control(rid, {"kind": "reload_requested", "by": by, "why": why, "commit": commit,
                                          "summary": f"reload requested by {by}" + (f" ({commit})" if commit else "")
                                                     + f": {why}"[:400]})


def reload_pending(ctl: list[dict]) -> dict | None:
    """The reload request not yet carried out (one after the last `reload_started`), or None."""
    last = None
    for r in ctl:
        if r.get("kind") == "reload_requested":
            last = r
        elif r.get("kind") == "reload_started":
            last = None
    return last


def release_hold(rid: str, why: str, by: str = "operator") -> str:
    """Release a hold (POST /runs/{id}/release): the run's next GPU job may wait for its lease again."""
    return _control(rid, {"kind": "hold_released", "by": by, "why": why,
                                          "summary": f"hold released by {by}: {why}"[:400]})


def hold_in_force(ctl: list[dict]) -> dict | None:
    """The hold in force from a run's control records (the latest of hold_requested / hold_released), or None."""
    last = None
    for r in ctl:
        if r.get("kind") == "hold_requested":
            last = r
        elif r.get("kind") == "hold_released":
            last = None
    return last


# ---- read state back ------------------------------------------------------------------------------------------
_CAUSE = re.compile(r"(Value error, |\b[A-Za-z_][\w.]*(?:Error|Exception): )(.+)")
_WRAPPERS = ("exited rc=", "validation error for", "a running job was stopped", "Traceback")


def phase_cause(rid: str, phase: str, rec: dict) -> str | None:
    """A failed phase's real error line (lane U's request): the most specific error message in its job's log and its
    record, skipping wrappers ("vllm exited rc=1", "1 validation error for ...") and cut to its first sentence."""
    texts = []
    log = RUNS / rid / "jobs" / phase / "job.log"
    try:
        with open(log, "rb") as fh:
            fh.seek(max(0, log.stat().st_size - 400_000))
            texts.append(fh.read().decode(errors="replace"))
    except OSError:
        pass
    texts += [str(rec.get("error") or ""), str(rec.get("summary") or "")]
    best: tuple[int, str] | None = None
    for text in texts:
        for line in text.splitlines():
            m = _CAUSE.search(line)
            if not m:
                continue
            msg = " ".join(m.group(2).split())
            if not msg or msg.endswith(":") or any(w in msg for w in _WRAPPERS):
                continue
            prio = 2 if m.group(1) == "Value error, " else 1
            if best is None or prio >= best[0]:
                best = (prio, msg)
    if not best:
        return None
    msg = best[1]
    cut = msg.find(". ")
    return (msg[:cut + 1] if cut > 0 else msg)[:400]


def stage_phases(rid: str) -> list[str]:
    """The phases this run's stage runs (arc.spec.STAGE_PHASES; a full run: all but the profile phase, which only stage v1
    runs so far), plus any other phase its ledger shows it started (stage v0's reference for a model Resin can't run)."""
    try:
        stage = json.loads((RUNS / rid / "spec.json").read_text()).get("stage") or "full"
    except (OSError, ValueError):
        stage = "full"
    allowed = set(STAGE_PHASES.get(stage) or [n for n in PHASES if n != "profile"])
    seen = {r.get("phase") for r in ledger.read(rid, "phases") if r.get("kind") != "phase_skipped"}
    return [n for n in PHASES if n in allowed or n in seen]


def _phases(rid: str, alive: bool) -> list[dict]:
    by: dict[str, dict] = {n: {"name": n, "title": PHASE_TITLES[n], "state": "pending", "started": None,
                               "ended": None, "summary": None} for n in stage_phases(rid)}
    # the report is rewritten whenever the run ends: one written before the latest orchestrator start (a stop, then a
    # resume) is not this run's report yet (lane U's data note)
    starts = [str(r.get("t") or "") for r in ledger.read(rid, "control") if r.get("kind") == "orchestrator_start"]
    last_start = max(starts) if starts else ""
    for r in ledger.read(rid, "phases"):
        ph = by.get(r.get("phase"))
        if not ph:
            continue
        k, t = r.get("kind"), _ts(r.get("t"))
        if k == "phase_start":
            ph.update(state="running", started=t, ended=None, summary=None)
        elif k == "phase_waiting":
            ph.update(state="waiting", summary=r.get("summary"))
        elif k == "phase_running":
            ph.update(state="running", summary=r.get("summary"))
        elif k == "phase_done" and ph["name"] == "report" and str(r.get("t") or "") < last_start:
            ph.update(state="pending", started=None, ended=None,
                      summary=f"rewritten when the run ends; an earlier report, before the resume: {r.get('summary')}")
        elif k == "phase_done":
            ph.update(state="done", ended=t, summary=r.get("summary"))
        elif k == "phase_failed":
            ph.update(state="failed", ended=t, summary=r.get("summary"), cause=phase_cause(rid, ph["name"], r))
        elif k == "phase_refused":
            ph.update(state="refused", ended=t, summary=r.get("summary"))
    if not alive:
        for ph in by.values():
            if ph["state"] in ("running", "waiting"):
                ph.update(state="failed", summary=f"interrupted: the orchestrator exited ({ph['summary'] or ''}); "
                                                  f"resume continues here")
    return list(by.values())


def _status(ctl: list[dict], phases: list[dict], alive: bool) -> str:
    kinds = [r.get("kind") for r in ctl]
    last_start = max([i for i, k in enumerate(kinds) if k == "orchestrator_start"] or [-1])
    after = kinds[last_start + 1:]
    for k, st in (("run_done", "done"), ("run_refused", "refused"), ("run_budget", "over_budget"),
                  ("run_timeline", "timeline"), ("run_stopped", "stopped"), ("run_failed", "failed")):
        if k in after:
            return st
    if alive:
        if hold_in_force(ctl) and not any(p["state"] == "running" and "job running" in str(p.get("summary") or "") for p in phases):
            return "held"  # the run's page shows it; the record is control/hold_requested (who, why)
        return "waiting" if any(p["state"] == "waiting" for p in phases) else "running"
    if last_start < 0:
        return "queued"
    return "stopped"


def _agents(rid: str) -> list[dict]:
    out: dict[str, dict] = {}
    for r in ledger.read(rid, "agents"):
        a = r.get("agent")
        if not a:
            continue
        e = out.setdefault(a, {"id": a, "lane": r.get("lane"), "state": "running", "turns": 0, "cost_usd": 0.0,
                               "summary": None, "started": None, "ended": None, "lever": None, "mode": None,
                               "round": None})
        k = r.get("kind")
        if k == "agent_start":
            e.update(started=_ts(r.get("t")), lever=r.get("lever"), mode=r.get("mode"), round=r.get("round"),
                     pid=r.get("pid"), worktree=r.get("worktree"), branch=r.get("branch"),
                     backend_model=r.get("backend_model"), roster_id=r.get("roster_id"))
        elif k == "agent_report":
            e["summary"] = r.get("summary")
        elif k == "agent_done":
            e.update(state="done" if r.get("subtype") == "success" else "failed", ended=_ts(r.get("t")),
                     turns=r.get("turns"), cost_usd=r.get("cost_usd"), denials=r.get("denials"))
            e["summary"] = e["summary"] or r.get("result")
    for e in out.values():
        if e["state"] == "running" and not pid_alive(e.get("pid")):
            e["state"] = "lost"
        e.pop("pid", None)
    return list(out.values())


def _loop(rid: str) -> dict:
    rounds: dict[int, dict] = {}
    stop = None
    for r in ledger.read(rid, "loop"):
        k = r.get("kind")
        if k == "stop":
            stop = {x: r.get(x) for x in ("verdict", "reason", "open_gaps", "open_levers", "round")}
            continue
        n = r.get("round")
        if n is None:
            continue
        e = rounds.setdefault(n, {"n": n, "started": None, "ended": None, "ranked": [], "staffed": [], "verdicts": [],
                                  "integration": None, "stop": None})
        if k == "round_start":
            e.update(started=_ts(r.get("t")), ranked=r.get("ranked") or [], staffed=r.get("staffed") or [])
        elif k == "round_done":
            e.update(ended=_ts(r.get("t")), verdicts=r.get("verdicts") or [], stop=r.get("stop"))
            e["integration"] = e["integration"] or r.get("integration")
        elif k == "integration":
            e["integration"] = {x: r.get(x) for x in ("branch", "merged", "reverted", "verdict", "reason", "commit")}
    for a in _agents(rid):  # staffed agents per round, with their ids
        if a.get("round") in rounds and a["lane"] not in ("winner",):
            rounds[a["round"]].setdefault("agents", []).append({"agent": a["id"], "lane": a["lane"], "lever": a["lever"]})
    for e in rounds.values():
        e["staffed"] = e.pop("agents", None) or e["staffed"]
    return {"rounds": [rounds[k] for k in sorted(rounds)], "stop": stop, "stop_rule": STOP_RULE}


def _spend(rid: str, spec: dict, refresh: bool) -> dict:
    if spec.get("dry_run"):
        from arc import mocks
        sim = sum(float(r.get("sim_minutes") or 0) for r in ledger.read(rid, "jobs") if r.get("kind") == "job_done")
        usd = mocks.sim_usd(RunSpec.model_validate(spec), sim)
        return {"budget_usd": spec["budget_usd"], "total_usd": usd, "billed_usd": 0.0, "estimated_usd": usd,
                "billed_through": None, "simulated": True,
                "rule": f"dry run: {sim:.0f} simulated GPU-minutes at list price; nothing was spent"}
    s = spend.run_spend(rid, spec["hardware"]["gpu"], spec["budget_usd"], refresh=refresh)
    return {k: s.get(k) for k in ("budget_usd", "total_usd", "billed_usd", "estimated_usd", "price_known",
                                  "billed_through", "rule", "by_app", "billing_age_s", "billing_error")}


def summary(rid: str, refresh_billing: bool = False) -> dict:
    spec = json.loads((RUNS / rid / "spec.json").read_text())
    ctl = ledger.read(rid, "control")
    pid = orchestrator_pid(rid)
    alive = pid_alive(pid)
    phases = _phases(rid, alive)
    status = _status(ctl, phases, alive)
    cur = next((p for p in phases if p["state"] in ("running", "waiting")), None) or \
        next((p for p in reversed(phases) if p["state"] != "pending"), phases[0])
    leases = spend.lease_rows(f"run-{rid}-")
    active = sum(v["gpus"] for v in leases if v["active"])
    now = time.time()
    gpu_h = sum(v["gpus"] * ((v["end"] or now) - v["start"]) / 3600 for v in leases if v["start"] and not v["lost"])
    waiting = None
    if any(p["state"] == "waiting" for p in phases):
        waiting = wait_state(spec["hardware"]["count"])
    ags = _agents(rid)
    lp = _loop(rid)
    rounds = lp["rounds"]
    headline = _headline(rid, status, phases, lp)
    return {"id": rid, "model": spec["model"], "hardware": spec["hardware"], "budget_usd": spec["budget_usd"],
            "timeline_h": timeline_h(rid, spec["timeline_h"]), "dry_run": spec.get("dry_run", False),
            "dismissed": (RUNS / rid / ".dismissed").exists(),
            "workload": {k: spec["workload"].get(k) for k in ("kind", "mode", "conc", "duration_s", "isl", "osl", "max_context")},
            "reference": spec.get("reference"), "created": created(rid), "status": status, "phase": cur["name"],
            "phases": phases, "spend": _spend(rid, spec, refresh_billing),
            "gpus": {"active": active, "gpu_hours": round(gpu_h, 3), "waiting": waiting},
            "agents": {"running": sum(1 for a in ags if a["state"] == "running"),
                       "done": sum(1 for a in ags if a["state"] != "running"),
                       "api_usd": round(sum(float(a.get("cost_usd") or 0) for a in ags), 2)},
            "pid_alive": alive, "headline": headline, "round": rounds[-1]["n"] if rounds else 0, "stop": lp["stop"],
            "result": result(rid)}


def _headline(rid: str, status: str, phases: list[dict], lp: dict) -> str:
    ref = [p for p in phases if p["state"] == "refused"]
    if ref:
        return f"Refused at {ref[0]['name']}: {ref[0]['summary']}"
    if lp["stop"]:
        return f"Stopping rule: {lp['stop']['verdict']} ({lp['stop']['reason']})"
    pts = ledger.read(rid, "points")
    bar = {p["conc"]: p for p in pts if p.get("role") == "bar"}
    ours = {}
    for p in pts:
        if p.get("role") == "ours":
            ours[p["conc"]] = p
    best = None
    for c, p in ours.items():
        b = bar.get(c)
        if b and b.get("p90_intvty") and p.get("p90_intvty"):
            r = p["p90_intvty"] / b["p90_intvty"]
            if best is None or r > best[0]:
                best = (r, c, p, b)
    if best:
        r, c, p, b = best
        return (f"c{c}: ours {p['p90_intvty']:.0f} tok/s/user at {p['tput_per_gpu']:.0f} tok/s/GPU vs "
                f"{b.get('engine')} {b['p90_intvty']:.0f} at {b['tput_per_gpu']:.0f} ({r:.2f}x interactivity)")
    cur = next((p for p in phases if p["state"] in ("running", "waiting", "failed")), None)
    return f"{cur['name']}: {cur['summary'] or cur['state']}" if cur else status


def detail(rid: str) -> dict:
    out = summary(rid)
    d = RUNS / rid
    out["spec"] = json.loads((d / "spec.json").read_text())
    from arc import roster as arc_roster
    _r = arc_roster.load_roster(rid)
    if _r is not None:
        out["roster"] = _r.summary_dict()
    ev = []
    for f in sorted((d / "ledger").glob("*.jsonl")):
        for r in ledger.read(rid, f.stem):
            t = _ts(r.get("t"))
            if t is None:
                continue
            err = bool(r.get("error")) or r.get("kind") in ("phase_failed", "run_failed") or \
                r.get("verdict") in ("failed",)
            ev.append({"t": t, "stream": f.stem, "kind": r.get("kind"),
                       "summary": str(r.get("summary") or r.get("reason") or r.get("lever") or "")[:200],
                       "error": err})
    out["events"] = sorted(ev, key=lambda e: e["t"])[-200:]
    out["agents"] = _agents(rid)
    out["points"] = ledger.read(rid, "points")
    done = {r["phase"]: r.get("result") for r in ledger.read(rid, "phases") if r.get("kind") == "phase_done"}
    feas = done.get("feasibility")
    if feas is None:
        refused = [r for r in ledger.read(rid, "phases") if r.get("kind") == "phase_refused"]
        feas = {"fits": False, "verdict": refused[-1]["summary"]} if refused else None
    out["feasibility"] = feas
    acc = [r for r in ledger.read(rid, "accounting") if r.get("kind") == "accounting"]
    out["accounting"] = acc[-1]["rows"] if acc else []
    sig = [r for r in ledger.read(rid, "accounting") if r.get("kind") == "signals"]
    out["signals"] = {"signals": sig[-1]["signals"], "notes": sig[-1].get("notes")} if sig else None
    out["loop"] = _loop(rid)
    lv: dict[str, dict] = {}
    for r in ledger.read(rid, "levers"):
        lv.setdefault(r["lever"], {}).update({k: v for k, v in r.items() if k not in ("t", "kind")})
    out["levers"] = list(lv.values())
    try:
        out["log_tail"] = (d / "orchestrator.log").read_text(errors="replace")[-4000:]
    except OSError:
        out["log_tail"] = ""
    out["report"] = (d / "report.md").read_text() if (d / "report.md").exists() else None
    out["ledger_ok"] = all(v["ok"] for v in ledger.verify(rid).values())
    return out


def api_spend(rid: str) -> dict:
    """The run's model-API spend against its caps: metered by the proxy (runs/<id>/proxy/spend.jsonl), or the agents'
    own reports where those are larger (runs from before the proxy metered)."""
    spec = RunSpec.model_validate_json((RUNS / rid / "spec.json").read_text())
    metered: dict[str, float] = {}
    f = RUNS / rid / "proxy" / "spend.jsonl"
    if f.exists():
        for ln in f.read_text(errors="replace").splitlines():
            try:
                r = json.loads(ln)
                metered[r["agent"]] = metered.get(r["agent"], 0.0) + float(r["usd"])
            except (ValueError, KeyError, TypeError):
                continue
    for a in _agents(rid):
        metered[a["id"]] = max(metered.get(a["id"], 0.0), float(a.get("cost_usd") or 0))
    base_cap = spec.api_cap()
    has_port = any(k.startswith("port-") for k in metered)
    port_cap = max(float(spec.lanes.max_agent_usd) * 2.5, 65.0)
    cap_usd = max(base_cap, base_cap + port_cap) if has_port else base_cap
    return {"spent_usd": round(sum(metered.values()), 4), "cap_usd": cap_usd,
            "cap_derived": spec.lanes.max_api_usd is None, "agent_cap_usd": spec.lanes.max_agent_usd,
            "job_cap_usd": spec.lanes.max_job_usd}


def alerts(rid: str) -> list[dict]:
    """The run's alerts. Every stored alert is returned, always: a resolution is another record, shown next to it.

    Each has `type` (spend, job or other) and `id`, unique among all alerts: its run, stream and line. They come from
    the kind and place of the stored record, never from its words or its own fields or hash, so nothing written in an alert
    can change how it is shown or take another one's place.
    Job alerts also have `job_id` and
      confirmation  true for "confirmed from this computer"; then `confirmation_id`, `confirmed_from`, `time`, `reason`,
                    `said_by` and `nothing_checks_who`
      resolutions   what was recorded later about this job: [{id, t, how, command, parent, trusted}]
      resolved      true only when the orchestrator recorded, after this alert, that Modal lists the job as stopped;
                    never true for an alert that a job could not be confirmed ended"""
    rows = _alert_rows(rid)
    out: list[dict] = []
    for at, (when, stream, n, r) in enumerate(rows):
        kind = r.get("kind")
        if kind not in ("spend_alert", "quality_alert", "job_alert", "job_confirmation", "job_not_confirmed", "unreadable",
                        "misplaced", *LIVE_ALERTS):
            continue
        a = {k: v for k, v in r.items() if k not in ("t", "kind", *WORKED_OUT)}
        a.update(t=when, id=f"{rid}/{stream}/{n + 1}",
                 type="spend" if kind == "spend_alert" else
                 "other" if kind in ("quality_alert", "unreadable", "misplaced", *LIVE_ALERTS) else "job")
        if kind in LIVE_ALERTS:  # ended by the loop's own later record that names it, in the same stream
            ends = [x for x in rows if x[3].get("kind") == ("rollback_serving" if kind == "rollback" else "alert_closed")
                    and x[3].get("alert") == r.get("alert_id") is not None and _after(x, rows[at])]
            a.update(about=kind, level=r.get("level") or "warning", resolved=bool(ends),
                     resolutions=[{"id": f"{rid}/{x[1]}/{x[2] + 1}", "t": x[0],
                                   "how": str(x[3].get("why") or "the restored release was seen serving")} for x in ends])
        if a["type"] == "job":
            mine = [x for x in rows if x[3].get("kind") in ENDINGS
                    and kind in ("job_alert", "job_not_confirmed") and _about(x[3], r) and _after(x, rows[at])]
            a.update(confirmation=kind == "job_confirmation", resolutions=[_resolution(rid, x) for x in mine],
                     resolved=kind == "job_alert" and any(_trusted(x) for x in mine))
            if kind == "job_confirmation":
                a.update(confirmation_id=a["id"], confirmed_from="this computer", time=r.get("at"),
                         reason=r.get("reason"), said_by=r.get("said_by"), nothing_checks_who=True)
        out.append(a)
    return out


ENDINGS = ("job_alert_resolved", "job_end_confirmed", "job_end_not_confirmed")
OWN_STREAMS = ("alerts", "jobs")  # only the orchestrator writes these (arc/anchor.py); anyone here can write `control`


WORKED_OUT = ("id", "type", "confirmation", "confirmation_id", "confirmed_from", "time", "reason", "said_by",
              "nothing_checks_who", "resolved", "resolutions")  # alerts() sets these; a record's own are dropped
ALERT_STREAMS = {"spend_alert": ("alerts",),                    # the orchestrator's
                 "quality_alert": ("alerts",),                  # the orchestrator's: reported, rejects nothing
                 "job_alert": ("alerts", "control"),            # the orchestrator's, or a keeper's
                 "job_confirmation": ("control",),              # arc.remote_end confirm
                 "job_alert_resolved": ("alerts", "control"),   # only the first resolves anything (_trusted)
                 "job_not_confirmed": ("alerts", "control"),    # the orchestrator's, or a keeper's; never resolved
                 "job_end_not_confirmed": ("jobs",),            # the orchestrator's: ended only on someone's word
                 "job_end_confirmed": ("jobs",),                # the orchestrator's
                 # the live loop's and the release step's (docs/live_loop.md, docs/deploy.md), and what ends them
                 **{k: ("alerts",) for k in ("drift", "regression", "telemetry_degraded", "live_unreadable", "deploy",
                                             "rollback", "alert_closed", "rollback_serving")}}
LIVE_ALERTS = ("drift", "regression", "telemetry_degraded", "live_unreadable", "deploy", "rollback")
ALERT_TEXT = ("title", "summary", "level", "scope", "app", "job_id", "reason", "said_by", "at", "command", "parent")


def _alert_rows(rid: str) -> list[tuple[float, str, int, dict]]:
    """(time, stream, line, record) of everything alerts() reads, oldest first. Each line stands alone: one that can't
    be read, has no readable time, can't be sent as JSON or is in a stream its kind may not come from becomes an alert
    of its own (it may have been one)."""
    out = []
    for stream in ("alerts", "jobs", "control"):
        try:
            lines = (ledger.ROOT / "runs" / rid / "ledger" / f"{stream}.jsonl").read_bytes().split(b"\n")
        except FileNotFoundError:
            continue
        except OSError:
            lines = [b"?"]
        last = 0.0  # a bad line has no time of its own: it is shown where it stands
        for n, ln in enumerate(lines):
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)["rec"]
                if not isinstance(rec, dict):
                    raise TypeError("not a record")
                if not isinstance(rec.get("kind"), str) or rec["kind"] not in ALERT_STREAMS:
                    continue
                json.dumps(rec, allow_nan=False, ensure_ascii=False).encode()
                when = _ts(rec["t"]) if isinstance(rec["t"], str) else None
                if when is None or not all(isinstance(rec.get(k), (str, type(None))) for k in ALERT_TEXT):
                    raise TypeError("a field is not what it should be")
                if stream not in ALERT_STREAMS[rec["kind"]]:  # shown, in fixed words: it can pass for no real one
                    rec = {"kind": "misplaced", "level": "critical", "title": "An alert record is in the wrong place",
                           "summary": f"line {n + 1} of this run's {stream} records says it is a {rec['kind']}; "
                                      "it counts as nothing"}
            except Exception:  # noqa: BLE001 - whatever is wrong with one line, the others are still shown
                when = last
                rec = {"kind": "unreadable", "level": "critical", "title": "An alert record could not be read",
                       "summary": f"line {n + 1} of this run's {stream} records"}
            last = when
            out.append((when, stream, n, rec))
    out.sort(key=lambda x: x[0])
    return out


def _about(x: dict, r: dict) -> bool:
    """Whether a later record is about the same job as an alert: its app, and its job when both name one."""
    both = x.get("job_id"), r.get("job_id")
    return bool(r.get("app")) and x.get("app") == r.get("app") and (None in both or both[0] == both[1])


def _after(x: tuple, a: tuple) -> bool:
    """Later in the same stream, or written in a later second in another one (a tie is not later)."""
    return x[2] > a[2] if x[1] == a[1] else x[0] > a[0]


def _trusted(x: tuple) -> bool:
    return x[1] in OWN_STREAMS and x[3].get("modal_gone") is True


def _resolution(rid: str, x: tuple) -> dict:
    when, stream, n, r = x
    return {"id": f"{rid}/{stream}/{n + 1}", "t": when, "trusted": _trusted(x),
            "how": "Modal lists the job as stopped" if _trusted(x) else "not confirmed: marked ended from this computer"
            if r.get("kind") == "job_end_not_confirmed" else "marked resolved from this computer",
            "confirmed_from_this_computer": r.get("confirmed_from_this_computer") is True,
            "command": r.get("command"), "parent": r.get("parent")}


# ---- structured views for the product API (arc/api_v1.py, docs/api.md) ----------------------------------------
def events(rid: str, since: float | None = None, limit: int = 500, streams: list[str] | None = None) -> dict:
    """Every ledger record of the run as an event, oldest first. `id` is "<stream>:<n>" (stable: records are
    append-only); `since` is inclusive (unix s), so clients dedupe by id."""
    out = []
    for f in sorted((RUNS / rid / "ledger").glob("*.jsonl")):
        if streams and f.stem not in streams:
            continue
        for i, (r, sha, prev, ok) in enumerate(chain(f)):
            t = _ts(r.get("t"))
            if t is None or (since is not None and t < since):
                continue
            err = bool(r.get("error")) or r.get("kind") in ("phase_failed", "run_failed") or r.get("verdict") == "failed"
            out.append({"id": f"{f.stem}:{i}", "t": t, "stream": f.stem, "kind": r.get("kind"),
                        "summary": str(r.get("summary") or r.get("reason") or r.get("lever") or "")[:300],
                        "error": err, "sha": sha, "prev": prev, "ok": ok})
    out.sort(key=lambda e: (e["t"], e["id"]))
    more = len(out) > limit
    out = out[:limit]
    return {"events": out, "more": more, "next_since": out[-1]["t"] if out else since}


def chain(path: Path):
    """(record, sha, prev, ok) for every line of one ledger stream; ok = this line's hash link verifies."""
    import hashlib
    prev_ok = ledger.GENESIS
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        expect = hashlib.sha256((prev_ok + ledger._canon(row["rec"])).encode()).hexdigest()
        ok = row["prev"] == prev_ok and row["sha"] == expect
        yield row["rec"], row["sha"], row["prev"], ok
        prev_ok = row["sha"]


def ledger_view(rid: str, stream: str | None = None) -> dict:
    """Every record with its hash link, per stream (the app's Audit tab)."""
    out = {}
    for f in sorted((RUNS / rid / "ledger").glob("*.jsonl")):
        if stream and f.stem != stream:
            continue
        recs = [{"n": i, "sha": sha, "prev": prev, "ok": ok, "rec": r} for i, (r, sha, prev, ok) in enumerate(chain(f))]
        out[f.stem] = {"ok": all(x["ok"] for x in recs), "records": recs}
    return {"streams": out, "ok": all(v["ok"] for v in out.values()) if out else None}


def result(rid: str) -> dict:
    """The run's result against the reference, compact (for list rows): per concurrency, ours vs the reference."""
    spec = json.loads((RUNS / rid / "spec.json").read_text())
    pts = ledger.read(rid, "points")
    ref = {p["conc"]: p for p in pts if p.get("role") == "bar"}
    ours: dict = {}
    first: dict = {}
    for p in pts:
        if p.get("role") == "ours":
            ours[p["conc"]] = p
            if p.get("round") == 0:
                first[p["conc"]] = p
    keep = lambda p: {k: p.get(k) for k in ("p90_intvty", "tput_per_gpu", "p90_ttft", "duration_s")} if p else None  # noqa: E731
    rows = []
    for c in sorted(set(ref) | set(ours)):
        o, r = ours.get(c), ref.get(c)
        ratio = lambda a, b, k: round(a[k] / b[k], 3) if a and b and a.get(k) and b.get(k) else None  # noqa: E731
        rows.append({"conc": c, "ours": keep(o), "ours_first": keep(first.get(c)), "reference": keep(r),
                     "intvty_ratio": ratio(o, r, "p90_intvty"), "tput_ratio": ratio(o, r, "tput_per_gpu")})
    w = spec.get("workload") or {}
    return {"workload": w.get("kind"), "mode": w.get("mode"), "reference_engine": spec.get("reference"),
            "points": rows, "sample": bool(spec.get("dry_run"))}


def pareto(rid: str) -> dict:
    spec = json.loads((RUNS / rid / "spec.json").read_text())
    pts = ledger.read(rid, "points")
    pick = lambda p: {k: p.get(k) for k in ("conc", "p90_intvty", "tput_per_gpu", "p90_ttft", "engine", "mode",  # noqa: E731
                                            "duration_s", "requests", "errors", "valid", "round", "tag")} | \
        {"t": _ts(p.get("t")), "sample": bool(spec.get("dry_run")) or p.get("status") == "sample"}
    ref = [pick(p) for p in pts if p.get("role") == "bar"]
    history = [pick(p) for p in pts if p.get("role") == "ours"]
    # a fixed-benchmark run records its loads in its benchmark stream (arc/fixed_bench_run.py, kind load_done): each valid
    # point is a standard result of its engine, with its setting and record
    for i, r in enumerate(ledger.read(rid, "benchmark")):
        if r.get("kind") != "load_done" or r.get("benchmark") != "fixed":
            continue
        for p in r.get("points") or []:
            if p.get("valid") is not True or not p.get("tput_per_gpu"):
                continue
            q = {"conc": p.get("conc"), "p90_intvty": p.get("p90_intvty"), "tput_per_gpu": p.get("tput_per_gpu"), "p90_ttft": p.get("p90_ttft"),
                 "engine": r.get("engine"), "mode": "official", "duration_s": 3600, "requests": p.get("requests_finished", p.get("requests")),
                 "errors": p.get("requests_failed", p.get("errors")), "valid": True, "round": None, "tag": f"{r.get('engine')}-c{p.get('conc')}",
                 "t": _ts(r.get("t")), "sample": False, "setting": (r.get("named_setting") or {}).get("name"),
                 "source": f"runs/{rid}/ledger/benchmark.jsonl (load_done, record {i + 1})"}
            (history if r.get("engine") == "resin" else ref).append(q)
    latest: dict = {}
    for p in history:
        latest[p["conc"]] = p
    first = [p for p in history if p.get("round") == 0]
    cands = [pick(p) for p in pts if p.get("role") == "candidate"]
    rb = {p["conc"]: p for p in ref}
    comp = []
    for c, p in sorted(latest.items()):
        b = rb.get(c)
        if b and b.get("p90_intvty") and p.get("p90_intvty") and b.get("tput_per_gpu") and p.get("tput_per_gpu"):
            comp.append({"conc": c, "ours": p, "reference": b,
                         "intvty_ratio": round(p["p90_intvty"] / b["p90_intvty"], 3),
                         "tput_ratio": round(p["tput_per_gpu"] / b["tput_per_gpu"], 3),
                         "ttft_ratio": round(p["p90_ttft"] / b["p90_ttft"], 3) if p.get("p90_ttft") and b.get("p90_ttft") else None})
    goal = spec.get("goal") or {}
    return {"axes": {"x": "p90_intvty (tok/s/user)", "y": "tput_per_gpu (tok/s/GPU)"},
            "reference": {"engine": spec.get("reference"), "points": ref},
            "ours": {"latest": sorted(latest.values(), key=lambda p: p["conc"]), "first": first, "history": history},
            "candidates": cands, "comparison": comp, "goal": goal}


def levers(rid: str) -> list[dict]:
    out: dict[str, dict] = {}
    for r in ledger.read(rid, "levers"):
        name = r.get("lever") or r.get("id")   # the older lever records name it "id" (lane I, Dec 2); a lever_note names none
        if not name:
            continue
        e = out.setdefault(name, {"lever": name, "history": []})
        for k in ("lane", "phase", "regime", "est_gain_pct", "source", "status", "owner", "evidence", "branch",
                  "commit", "merged_round", "merged_commit", "rank", "rule", "setting", "outcome"):
            if r.get(k) is not None:
                e[k] = r[k]
        e["history"].append({"t": _ts(r.get("t")), "status": r.get("status") or
                             ("rediagnosed" if r.get("kind") == "lever_diagnosed" else None), "evidence": r.get("evidence")})
    gates_by = {}
    for g in ledger.read(rid, "gate"):
        if g.get("kind") == "gate_verdict" and (g.get("request") or g.get("label")):
            gates_by.setdefault(g.get("lever"), []).append(g.get("request") or g.get("label"))
    for e in out.values():
        e["gates"] = gates_by.get(e["lever"], [])
        e["merged"] = e.get("status") == "merged"
    return list(out.values())


def gates(rid: str) -> list[dict]:
    reqs: dict[str, dict] = {}
    for r in ledger.read(rid, "gate"):
        key = r.get("request") or r.get("label")   # lane I's gates (Dec 2) name themselves by "label"; a plan or note names none
        if not key or not str(r.get("kind") or "").startswith("gate_"):   # a measurement, plan or erratum is not a gate
            continue
        e = reqs.setdefault(key, {"request": key})
        k = r.get("kind")
        if k == "gate_requested":
            e.update({x: r.get(x) for x in ("agent", "lane", "lever", "branch", "commit", "note")},
                     requested=_ts(r.get("t")), state="queued")
        elif k == "gate_started":
            e.update(started=_ts(r.get("t")), state="running")
        elif k == "gate_verdict":
            for x in ("agent", "lane", "lever", "branch", "commit"):  # integration gates have no request record
                e.setdefault(x, r.get(x))
            e["signature"] = _hmac_sig(r)
            e["coverage"] = coverage(r.get("fidelity"))  # shown next to the verdict; the record is untouched
            e.update({x: r.get(x) for x in ("verdict", "reason", "fidelity", "accuracy", "perf", "points",
                                            "step_c1_ms", "merged", "reverted", "review")}, judged=_ts(r.get("t")),
                     state="judged")
    nc = [r for r in ledger.read(rid, "negctl") if r.get("kind") == "negctl_verdict"]
    for e in reqs.values():
        mine = [r for r in nc if e.get("commit") and r.get("commit") == e.get("commit")]
        e["negative_control"] = ({"request": mine[-1].get("request"), "verdict": "passed" if mine[-1].get("passed")
                                  else "failed", "test": mine[-1].get("test"), "why": mine[-1].get("why"),
                                  "signature": _hmac_sig(mine[-1])} if mine else None)
        e["accepted"] = [{x: a.get(x) for x in ("finding", "by", "reason")}
                         for a in review.accepted(rid, e["request"]).values()]
        if e.get("verdict") == "confirmed" and e.get("review") is not None:
            st = review.status(rid, e)
            e["review_status"] = {k: st[k] for k in ("clear", "negative_control")} | {
                "blocking": [f["id"] for f in st["blocking"]]}
    return list(reqs.values())


def _hmac_sig(rec: dict) -> dict:
    from arc import signing
    return {"ok": signing.verify(rec), "scheme": "hmac-sha256", "by": "orchestrator"}


def plan_view(rid: str) -> dict | None:
    """The plan phase's pick and the deployments it weighed (artifacts/plan.json: candidates and their curves)."""
    done = {r["phase"]: r.get("result") for r in ledger.read(rid, "phases") if r.get("kind") == "phase_done"}
    p = done.get("plan")
    if not p:
        return None
    try:
        plan_json = json.loads((RUNS / rid / "artifacts" / "plan.json").read_text())
        cands = plan_json.get("candidates") or []
    except (OSError, ValueError, AttributeError):
        plan_json, cands = {}, []
    p = steering.keep_deployed(p, steering.deployed_plan(rid), [c for c in cands if isinstance(c, dict)])
    out = {k: p.get(k) for k in ("chosen", "chosen_by", "deployment", "at_slo", "extrapolated", "calibration",
                                 "searched", "picks", "kept_deployed", "on_new_list", "suggested")}
    out["candidates"] = [{k: c.get(k) for k in ("id", "label", "engine", "gpus", "pools", "at_slo", "meets_slo",
                                                 "binding", "why")} for c in cands if isinstance(c, dict)]
    out["curves"] = {str(c.get("id")): c.get("curve") for c in cands if isinstance(c, dict) and c.get("curve")}
    chosen = next((c for c in cands if isinstance(c, dict) and c.get("id") == p.get("chosen")), None) or {}
    for k in ("label", "gpus", "pools", "engine"):  # the chosen deployment at the top level (lane U)
        out[k] = p.get(k) if p.get(k) is not None else chosen.get(k)
    out["errata"] = plan_errata(rid, plan_json, done.get("feasibility"))
    return out


def plan_errata(rid: str, plan_json: dict, feas: dict | None) -> list[str]:
    """Known errors in how a run's plan was computed, derived from its own records (never written by hand): weights
    the planner assumed against the checkpoint's own size (feasibility reads it), and a layout that may not match."""
    out = []
    model = plan_json.get("model") or {}
    assumed, actual = model.get("weights_gb"), (feas or {}).get("weights_gb")
    if assumed and actual and abs(assumed / actual - 1) > 0.10:
        text = (f"Computed with a weight-size error ({assumed:.1f} GB assumed, {actual:.1f} GB actual); predictions "
                f"{'understate' if assumed > actual else 'overstate'} KV capacity.")
        if model.get("weights_source") != "checkpoint":  # planned before the planner read the checkpoint's dtypes
            text += " Fixed for later runs."
        out.append(text)
    doubt = steering.layout_doubt(rid)
    return out + ([doubt] if doubt else [])


def capabilities_view(rid: str) -> dict | None:
    """What the template engine already had for this run (arc/kb/registry.py), as the plan step recorded it. Each
    entry carries its proof as the registry judged it at plan time (`proof`: state proven, reverify or unproven, and
    why); an enabled one also carries `proof_now`, re-checked with the registry's rule (null: its record cites none)."""
    recs = ledger.read(rid, "capabilities")
    if not recs:
        return None
    plan = [r for r in recs if r.get("kind") == "capability_plan"]
    on = [r for r in recs if r.get("kind") == "capability_enabled"]
    now = _proofs_now(rid, on, plan)

    def claim(r: dict) -> str:  # records before 2026-12-02 16:00 carry the claim in their summary only
        return r.get("claim") or str(r.get("summary") or "").split("): ", 1)[-1]
    return {"enabled": [{"capability": r.get("capability"), "id": r.get("id"), "origin": r.get("origin"),
                         "claim": claim(r), "measured": r.get("measured"), "switch": r.get("switch"),
                         "proof": r.get("proof"), "proof_now": now.get(str(r.get("capability")))} for r in on],
            "skipped": [{k: r.get(k) for k in ("capability", "id", "origin", "why", "proof")}
                        for r in recs if r.get("kind") == "capability_skipped"],
            "reverify": plan[-1].get("reverify") or [] if plan else [],
            "engine_config": plan[-1].get("engine_config") if plan else None,
            "features": plan[-1].get("features") if plan else None}


def jobs_view(rid: str) -> list[dict]:
    """The lanes' GPU jobs (spool requests) and their verdicts, with both signatures checked here: Ed25519 with the
    run's published key (runs/<id>/keys/job_verdict.pub) and the orchestrator's HMAC."""
    from arc import gpu_jobs, signing
    try:
        pub = (RUNS / rid / "keys" / "job_verdict.pub").read_text().strip()
    except OSError:
        pub = ""
    out = []
    for r in ledger.read(rid, "jobs"):
        if r.get("kind") != "job_verdict":
            continue
        ed = bool(pub) and gpu_jobs.verify(r, pub)
        mac = signing.verify(r)
        out.append({**{k: r.get(k) for k in ("request", "agent", "status", "reason", "rc", "seconds", "usd",
                                            "simulated", "gpu", "outputs_count", "outputs_bytes", "results")},
                    "t": _ts(r.get("t")),
                    "signature": {"ok": ed and mac, "scheme": "ed25519", "by": "orchestrator", "hmac_ok": mac}})
    return out


def findings_view(rid: str) -> list[dict]:
    """Findings this run recorded for the knowledge base (stream kb); `stored` is false for a dry run's samples."""
    out = []
    for r in ledger.read(rid, "kb"):
        if r.get("kind") == "finding":
            f = r.get("finding") or {}
            out.append({**{k: f.get(k) for k in ("id", "claim", "kind", "confidence")}, "stored": bool(r.get("stored")),
                        "t": _ts(r.get("t"))})
    return out


def kernels(rid: str) -> list[dict]:
    out, ids = [], {}
    for r in ledger.read(rid, "kar"):
        key = Path(str(r.get("task") or r.get("request"))).name
        if r.get("kind") == "kar_requested":
            ids.setdefault(key, f"K{len(ids) + 1}")
        if r.get("kind") == "kar_verdict":
            kid = ids.setdefault(key, f"K{len(ids) + 1}")
            out = [x for x in out if x["id"] != kid]
            out.append({"id": kid, "task": key, "op": r.get("op"), "status": r.get("status"), "agent": r.get("agent"),
                        "request": r.get("request"), "ref_us": r.get("ref_us"), "floor_us": r.get("floor_us"),
                        "best_us": r.get("best_us"), "speedup": r.get("speedup"), "gate": r.get("gate"),
                        "t": _ts(r.get("t")), "sample": bool(r.get("mock")),
                        # kar's floor and SOL% come from the kernel task's own op model, written by the lane's agent:
                        # shown as task-declared; the run's floors and stop decisions use its own time accounting
                        "floor_basis": "task-declared"})
    return out


def leases_view(rid: str) -> dict:
    from arc.gpu_lease import cap
    mine = spend.lease_rows(f"run-{rid}-")
    allr = spend.lease_rows("")
    return {"run": mine, "project": {"cap": cap(), "operator_queue_limit": cap(), "in_use": sum(v["gpus"] for v in allr if v["active"]),
                                     "active": [v for v in allr if v["active"]]}}


def report(rid: str) -> dict:
    d = RUNS / rid
    stops = [r for r in ledger.read(rid, "loop") if r.get("kind") == "stop"]
    stop = stops[-1] if stops else None
    done = {r["phase"]: r.get("result") for r in ledger.read(rid, "phases") if r.get("kind") == "phase_done"}
    acc = [r for r in ledger.read(rid, "accounting") if r.get("kind") == "accounting"]
    s = summary(rid)
    return {"id": rid, "status": s["status"], "final": "report" in done,
            "verdict": (stop or {}).get("verdict"), "reason": (stop or {}).get("reason"),
            "stop_rule": STOP_RULE, "open_gaps": (stop or {}).get("open_gaps") or [],
            "pareto": pareto(rid)["comparison"], "accounting": acc[-1]["rows"] if acc else [],
            "levers": (done.get("report") or {}).get("levers"), "spend": s["spend"],
            "decisions": [r.get("summary") for r in ledger.read(rid, "decisions")],
            "limits": all_limits(rid), "interventions": interventions(ledger.read(rid, "control"),
                                                                        ledger.read(rid, steering.OUT)),
            "markdown": report_markdown(rid, (d / "report.md").read_text() if (d / "report.md").exists() else None)}


def children(rid: str) -> list[dict]:
    """The re-runs started from this run (their spec's `origin.parent`), oldest first: the link from a deployed run to
    the runs its live traffic asked for (docs/live_loop.md, section 6). A run whose spec can't be read is skipped."""
    out = []
    for f in sorted(RUNS.glob("*/spec.json")):
        try:
            spec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        o = spec.get("origin") if isinstance(spec, dict) else None
        if isinstance(o, dict) and o.get("parent") == rid:
            out.append({"run": f.parent.name, "created": created(f.parent.name), **o})
    return sorted(out, key=lambda c: (c["created"], c["run"]))
