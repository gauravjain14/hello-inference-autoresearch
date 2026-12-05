"""The product API, version 1: stable JSON for the product app (lane U). Mounted by arc/launcher.py at /v1.

Documented in docs/api.md; the OpenAPI schema is served at /openapi.json (interactive docs at /docs).
Every response is derived from the run's hash-chained ledger (runs/<id>/ledger/*.jsonl) and spec.json; nothing else
holds state. Additive changes only within v1: fields may be added, never renamed or removed.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel

from arc import api_steering, feasibility, ledger, runs, spend, steering
from arc.accuracy import eval_sizes
from arc.gpu_lease import ROOT, cap, in_use, over_cap
from arc.planner import api as plan_api
from arc.spec import GPUS, PHASE_TITLES, PHASES, PRICE_SOURCE, STOP_RULE, RunSpec

API_VERSION = "1.0"
router = APIRouter(prefix="/v1", tags=["v1"])


def _known(rid: str) -> None:
    if not runs.is_launcher_run(rid):
        raise HTTPException(404, f"no run {rid!r}")


def _feas(spec: RunSpec) -> dict:
    f = feasibility.assess(spec)
    f.setdefault("gated", False)
    f.setdefault("error", None)
    return f


def _links(rid: str) -> dict:
    b = f"/v1/runs/{rid}"
    return {"self": b, "events": f"{b}/events", "report": f"{b}/report", "stop": f"{b}/stop", "resume": f"{b}/resume",
            "board": f"http://127.0.0.1:18310/?plate=2&run={rid}"}


@router.get("/health")
def health() -> dict:
    return {"ok": True, "api_version": API_VERSION, **_operator(), "now": time.time()}


def _operator() -> dict:
    """The operator's workspace concurrency: jobs beyond it queue; it never limits what a run may ask for.
    `cap` is kept for v1 clients and means the same as operator_queue_limit."""
    return {"operator_queue_limit": cap(), "cap": cap(), "in_use": in_use()}


@router.get("/hardware")
def hardware() -> dict:
    return {**_operator(), "price_source": PRICE_SOURCE,
            "gpus": [{"type": k, **{f: v[f] for f in ("mem_gb", "hbm_tbs", "usd_per_h", "cc", "bf16_tflops",
                                                       "fp8_tflops", "launchable", "domain", "domain_size",
                                                       "max_gpus", "link_gbs", "price_source")}}
                     for k, v in GPUS.items()]}


@router.post("/plan")
def plan(req: plan_api.PlanRequest) -> dict:
    """The deployment plan: candidate layouts for this model on this GPU type, each with its predicted curve across
    load, pools, KV tiers, binding resources and reasons; the picks for latency, throughput, cost and the SLO; and
    the calibration rows (measured against predicted) for this hardware. CPU only; a few seconds."""
    try:
        return plan_api.plan(req)
    except KeyError as e:
        raise HTTPException(422, f"unknown GPU type {req.hardware.gpu!r}: {e}") from e
    except (ValueError, NotImplementedError) as e:
        raise HTTPException(422, str(e)) from e


@router.post("/preview")
def preview(spec: RunSpec) -> dict:
    """What launching this spec would do, without launching: the fit check, cost per hour, v0.5 SoL/parallelism plan, and M1..M10 roadmap."""
    feas = _feas(spec)
    refusal = None if spec.dry_run else over_cap(spec.hardware.count)
    v05_plan = None
    milestones = None
    try:
        from arc import forge_megakernel, roofline

        roofline.ensure_model_registered(spec.model)
        interconnect = "nvlink72" if spec.hardware.count >= 16 else "nvlink"
        v05_plan = roofline.plan_parallelism(
            spec.model, spec.hardware.gpu, max_gpus=spec.hardware.count, interconnect=interconnect
        )
        milestones = forge_megakernel.synthesize_milestones(
            model_id=spec.model, hw_name=spec.hardware.gpu, max_gpus=spec.hardware.count, interconnect=interconnect
        )
    except Exception:  # noqa: BLE001
        pass
    return {"spec": spec.model_dump(exclude={"workload": {"trace_jsonl"}}), "feasibility": feas,
            "would_refuse": not feas.get("fits") or refusal is not None, "refusal": refusal, "usd_per_h": spec.usd_per_hour(),
            "budget_hours": round(spec.budget_usd / spec.usd_per_hour(), 2),
            "phases": [{"name": n, "title": PHASE_TITLES[n]} for n in PHASES], "stop_rule": STOP_RULE,
            "queue": _queue(spec), "evals": eval_sizes(spec, ROOT),
            "v05_plan": v05_plan, "milestones": milestones}


def _queue(spec: RunSpec) -> dict:
    """Whether this run's GPU phases will wait, and why (never a refusal)."""
    n, g = spec.hardware.count, GPUS[spec.hardware.gpu]
    reasons = []
    if n > cap():
        reasons.append(f"this launcher's operator runs at most {cap()} GPUs at a time; the run's GPU phases queue until "
                       f"the operator raises ARC_OPERATOR_GPU_CAP")
    if not g["launchable"]:
        reasons.append(f"{spec.hardware.gpu} has no execution backend here yet; planning and the CPU phases run, the "
                       f"GPU phases wait for one")
    return {"queues": bool(reasons), "reasons": reasons, "operator_queue_limit": cap()}


@router.post("/runs", status_code=201)
def create(spec: RunSpec) -> dict:
    """Create and start a run. The fit check runs first and is returned; a spec that doesn't fit still becomes a
    run (refused at its feasibility phase, on the record). Use /v1/preview to check without creating. A real run on more
    GPUs than the operator runs at a time is not created (422)."""
    if not spec.dry_run and (why := over_cap(spec.hardware.count)):
        raise HTTPException(422, why)
    feas = _feas(spec)
    try:
        rid = runs.create(spec)
    except runs.Refused as e:  # a stage run that names no basis (builds_on): not created
        raise HTTPException(422, str(e)) from e
    # runs launched from the app wait for GPUs at lane priority (the lead, 2026-12-02) unless the spec asks for "low": a
    # launch setting, not an operator intervention; POST /v1/runs/{id}/priority changes it later
    runs.set_priority(rid, spec.priority, f"{spec.priority} priority: the run's own launch setting", default=True)
    runs.start(rid)
    return {"id": rid, "status": "running", "created": runs.created(rid), "feasibility": feas,
            "links": _links(rid)}


@router.get("/runs")
def list_runs(status: str | None = Query(None, description="filter: queued, running, waiting, done, failed, "
                                                             "refused, stopped, over_budget, timeline"),
              limit: int = Query(100, ge=1, le=1000)) -> dict:
    out = []
    for rid in runs.list_ids():
        try:
            s = runs.summary(rid)
        except Exception as e:  # noqa: BLE001
            s = {"id": rid, "status": "failed", "headline": f"unreadable: {e}"[:200]}
        if status and s.get("status") != status:
            continue
        s["links"] = _links(rid)
        out.append(s)
        if len(out) >= limit:
            break
    return {"api_version": API_VERSION, "runs": out, **_operator(), "now": time.time()}


@router.get("/runs/{rid}")
def detail(rid: str) -> dict:
    _known(rid)
    s = runs.summary(rid)
    spec = runs.json.loads((runs.RUNS / rid / "spec.json").read_text())
    done = {r["phase"]: r.get("result") for r in ledger.read(rid, "phases") if r.get("kind") == "phase_done"}
    acc = [r for r in ledger.read(rid, "accounting") if r.get("kind") == "accounting"]
    sig = [r for r in ledger.read(rid, "accounting") if r.get("kind") == "signals"]
    eng = done.get("engine") or {}
    ag = runs._agents(rid)
    return {
        "api_version": API_VERSION, **s, "spec": spec, "links": _links(rid),
        "feasibility": done.get("feasibility"),
        "reference": {k: (done.get("reference") or {}).get(k) for k in ("engine", "image", "gpus", "prompts", "accuracy",
                                                                       "ab_band")},
        "engine": {"runner": eng.get("runner"), "ready_s": eng.get("ready_s"), "fidelity": eng.get("fidelity"),
                   "accuracy": eng.get("accuracy"), "engine_config": eng.get("engine_config")},
        "pareto": runs.pareto(rid),
        "accounting": {"rows": acc[-1]["rows"] if acc else [], "summary": acc[-1].get("summary") if acc else None,
                       "round": acc[-1].get("round") if acc else None},
        "signals": {"signals": sig[-1]["signals"], "advisor_notes": sig[-1].get("notes")} if sig else None,
        "loop": runs._loop(rid),
        "levers": runs.levers(rid), "kernels": runs.kernels(rid), "gates": runs.gates(rid),
        "agents": ag, "agents_api_usd": round(sum(float(a.get("cost_usd") or 0) for a in ag), 2),
        "api": runs.api_spend(rid), "alerts": runs.alerts(rid),
        "leases": runs.leases_view(rid),
        "decisions": [{"t": runs._ts(r.get("t")), "summary": r.get("summary")} for r in ledger.read(rid, "decisions")],
        "plan": runs.plan_view(rid), "capabilities": runs.capabilities_view(rid), "jobs": runs.jobs_view(rid),
        "findings": runs.findings_view(rid),
        "report": {"limits": runs.all_limits(rid), "interventions": runs.interventions(ledger.read(rid, "control"),
                                                                                 ledger.read(rid, steering.OUT))},
        "ledger": {"ok": all(v["ok"] for v in ledger.verify(rid).values()),
                   "streams": ledger.verify(rid)},
    }


@router.get("/runs/{rid}/events")
def run_events(rid: str, since: float | None = Query(None, description="unix seconds, inclusive"),
               limit: int = Query(500, ge=1, le=5000),
               stream: list[str] | None = Query(None, description="only these ledger streams")) -> dict:
    _known(rid)
    return runs.events(rid, since=since, limit=limit, streams=stream)


@router.get("/runs/{rid}/alerts")
def run_alerts(rid: str) -> dict:
    """The owner's spend alerts: each cap (an agent's or the run's model-API spend, an agent's GPU jobs, the run's
    budget) at 80% ("approaching") and 100% ("reached"), oldest first."""
    _known(rid)
    return {"alerts": runs.alerts(rid)}


@router.get("/runs/{rid}/ledger")
def run_ledger(rid: str, stream: str | None = Query(None, description="one stream only")) -> dict:
    """Every ledger record with its hash link (sha, prev, ok), per stream: the audit view."""
    _known(rid)
    return runs.ledger_view(rid, stream)


@router.get("/runs/{rid}/report")
def run_report(rid: str) -> dict:
    _known(rid)
    return runs.report(rid)


@router.post("/runs/{rid}/stop")
def stop(rid: str) -> dict:
    _known(rid)
    runs.request_stop(rid)
    return {"ok": True, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


class Priority(BaseModel):
    priority: str  # "lane" or "low"
    why: str = ""


@router.post("/runs/{rid}/priority")
def set_priority(rid: str, body: Priority) -> dict:
    """The run's GPU priority: "lane" (the default for runs created here: its jobs post a plain lease want, wait as
    a lane's do, and don't yield to lanes; only an open lane_a-* want holds them back) or "low" (yield to every lane).
    The running orchestrator reads it at its next lease poll; the report lists it as an operator intervention."""
    _known(rid)
    try:
        runs.set_priority(rid, body.priority, body.why or f"GPU priority set to {body.priority} from the API")
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "priority": body.priority}


@router.post("/runs/{rid}/resume")
def resume(rid: str, body: api_steering.MaybeAct | None = None,
           x_arc_operator_token: str = Header("", description="with `by`: the operator token, to resume a pause")
           ) -> dict:
    """Restart a stopped run's orchestrator. With {by, why} and the operator token it also resumes a pause, signed
    like every steering act (arc/steering.py); without `by` (no body, or `{}`) a paused run stays paused."""
    _known(rid)
    out: dict = {"ok": True}
    if body is not None and body.by:
        out["steer"] = api_steering.signed(rid, "resume", x_arc_operator_token,
                                           api_steering.Act(by=body.by, why=body.why))
    elif steering.pause_state(rid):
        out["paused"] = True
        out["note"] = "the run is paused: resume it with {\"by\": <owner>} and the operator token"
    if runs.pid_alive(runs.orchestrator_pid(rid)):
        return {**out, "already_running": True}
    ledger.append(rid, "control", {"kind": "resume_requested", "summary": "resumed from the API"})
    return {**out, "pid": runs.start(rid)}


class Reload(BaseModel):
    why: str
    by: str = "operator"
    commit: str | None = None


@router.post("/runs/{rid}/reload")
def reload(rid: str, body: Reload) -> dict:
    """Load the checkout's code at the run's next GPU job without giving up its GPUs: the orchestrator takes that job's
    lease as usual, hands it to its successor (started from the checkout as it is now), which runs the job
    (Orchestrator.reload_now). An operator act, recorded in the control stream (reload_requested)."""
    _known(rid)
    try:
        runs.request_reload(rid, body.why, body.by, body.commit)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"ok": True, "reload_pending": True, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


class OperatorJob(BaseModel):
    job: str  # one of runs.OPERATOR_JOBS ("profile")
    params: dict  # what differs from the run's own job (runs.OPERATOR_JOBS[job]: layout, scenarios, ...)
    why: str
    by: str = "operator"
    prediction: dict | None = None  # {scenario, metric: "step_ms_p50", predicted, band: [lo, hi], decisive?}


@router.post("/runs/{rid}/jobs")
def operator_job(rid: str, body: OperatorJob) -> dict:
    """Ask the run to measure something with its own job (runs.request_job): queued in its control stream and run by
    its orchestrator at its next phase or kernel-loop round boundary, under its own lease and budget; the outcome is
    recorded against the prediction written before it (jobs/operator_job_done). An operator act."""
    _known(rid)
    try:
        tag = runs.request_job(rid, body.job, body.params, body.by, body.why, body.prediction)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"ok": True, "tag": tag, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


class CancelJob(BaseModel):
    why: str
    by: str = "operator"


@router.post("/runs/{rid}/jobs/{tag}/cancel")
def cancel_operator_job(rid: str, tag: str, body: CancelJob) -> dict:
    """Withdraw an operator job the run has not started (runs.cancel_job): it is never run. An operator act."""
    _known(rid)
    try:
        runs.cancel_job(rid, tag, body.by, body.why)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"ok": True, "tag": tag, "cancelled": True}


class Acceptance(BaseModel):
    finding: str  # a finding id from the gate's review, or "NC" to merge without the negative control
    by: str
    reason: str


@router.post("/runs/{rid}/reviews/{request}/accept")
def accept_review(rid: str, request: str, body: Acceptance,
                  x_arc_operator_token: str = Header("", description="the operator token (arc.review operator-secret)")
                  ) -> dict:
    """An operator asks to accept one blocking review finding of a gate. The request must carry the operator token
    and an owner's name; it is signed and queued, and only the orchestrator records it (when it next runs: resume a
    stopped run). The lever merges at the next integration once no blocking finding is left."""
    _known(rid)
    from arc import review
    try:
        sha = review.request_acceptance(rid, request, body.finding, body.by, body.reason, x_arc_operator_token)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    alive = runs.pid_alive(runs.orchestrator_pid(rid))
    return {"ok": True, "sha": sha, "pending": True, "orchestrator_alive": alive,
            "note": "recorded by the orchestrator at its next step" + ("" if alive else ": resume the run")}


@router.get("/leases")
def leases() -> dict:
    allr = spend.lease_rows("")
    act = [v for v in allr if v["active"]]
    return {"operator_queue_limit": cap(), "cap": cap(), "in_use": sum(v["gpus"] for v in act), "active": act,
            "recent": [v for v in allr if (v["end"] or time.time()) > time.time() - 24 * 3600]}


router.include_router(api_steering.router)  # the steering API: proposals, nudge, pause, redirect (docs/api.md)
