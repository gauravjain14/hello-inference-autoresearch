"""The launcher: start an inference-optimization run from a spec, list runs, follow one.

    python3 -m arc.launcher            # http://127.0.0.1:8431
    curl -s -X POST 127.0.0.1:8431/runs -H 'content-type: application/json' \
         -d '{"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}, "budget_usd": 20}'

The product API is versioned under /v1 (arc/api_v1.py, docs/api.md, OpenAPI at /openapi.json). The unversioned
routes below serve the board's internal engineering console (inference-observe Plate III: ?plate=3, key L).
  GET  /hardware              GPU types, list prices, the cap and what is leased now
  POST /feasibility           a spec's fit check (weights + KV against the hardware), without launching
  POST /runs                  validate, write runs/<id>/spec.json and its ledger, start the orchestrator detached
  GET  /runs                  every launcher run, newest first, with phase status, spend and leases
  GET  /runs/{id}             one run in full: phases, events, agents, points, time accounting, loop rounds, report
  GET  /runs/{id}/arc         the run as an arc.state for the board's Plate II
  POST /runs/{id}/stop        ask the orchestrator to stop (it stops its own jobs and agents, nothing else)
  POST /runs/{id}/resume      start a new orchestrator; it skips finished phases
"""
from __future__ import annotations

import math
import os
import threading
import time

import uvicorn
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from arc import env as _arc_env  # noqa: F401  (auto-load ~/.config/arc/env)
from arc import accounts, feasibility, ledger, local_guard, runs, spend
from arc.gpu_lease import cap, in_use, over_cap
from arc.spec import GPUS, PRICE_SOURCE, STOP_RULE, RunSpec

HOST, PORT = "127.0.0.1", int(os.environ.get("ARC_LAUNCHER_PORT", "8431"))  # a second launcher (a lane's) takes another port
app = FastAPI(title="arc launcher", version="1")


def _finite(v):
    """A validation error's echo of the input, safe for JSON: an infinite or NaN number becomes its text."""
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


@app.exception_handler(RequestValidationError)
async def _validation_error(request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's own 422, except that a rejected infinite or NaN value can't break the response (it would be a 500)."""
    return JSONResponse(status_code=422, content={"detail": _finite(jsonable_encoder(exc.errors()))})
from arc.api_v1 import router as v1_router  # noqa: E402  (the product API: docs/api.md)

app.include_router(v1_router)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(127\.0\.0\.1|localhost)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.add_middleware(accounts.Guard)  # members and roles, when accounts are on (arc/accounts.py, docs/accounts.md)
app.add_middleware(local_guard.LocalOnly)  # outermost: other websites can't drive this API through your browser


@app.get("/")
def index() -> dict:
    return {"service": "arc launcher", "runs": "/runs", "hardware": "/hardware",
            "board": "http://127.0.0.1:18310/?plate=3 (Launch panel)", "stop_rule": STOP_RULE}


@app.get("/hardware")
def hardware() -> dict:
    return {"cap": cap(), "in_use": in_use(), "price_source": PRICE_SOURCE,
            "gpus": [{"type": k, **{f: v[f] for f in ("mem_gb", "hbm_tbs", "usd_per_h", "cc")}, "launchable": bool(v.get("launchable", True))} for k, v in GPUS.items()]}


@app.post("/feasibility")
def check(spec: RunSpec) -> dict:
    return feasibility.assess(spec)


@app.post("/runs", status_code=201)
def launch(spec: RunSpec) -> dict:
    if not spec.dry_run and (why := over_cap(spec.hardware.count)):
        raise HTTPException(422, why)
    feas = None
    if not spec.dry_run:
        if spec.weights.path:
            try:
                cfg, meta = feasibility.local_checkpoint(spec.weights.path)
                feas = feasibility.assess(spec, cfg, meta)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(422, f"Invalid local checkpoint path: {e}") from e
        else:
            feas = feasibility.assess(spec)
        if not feas.get("fits"):
            raise HTTPException(422, {"message": feas.get("verdict") or "Hardware fit check failed", "feasibility": feas})
    try:
        rid = runs.create(spec)
    except runs.Refused as e:  # a stage run that names no basis (builds_on): not created
        raise HTTPException(422, str(e)) from e
    runs.set_priority(rid, spec.priority, f"{spec.priority} priority: the run's own launch setting (lane unless it asks "
                                          f"for low; the lead, 2026-12-03 14:46)", default=True)
    pid = runs.start(rid)
    return {"id": rid, "run_id": rid, "status": "running", "pid": pid, "feasibility": feas,
            "board": f"http://127.0.0.1:18310/?plate=2&run={rid}"}


@app.post("/runs/{rid}/dismiss")
def dismiss_run(rid: str) -> dict:
    """Hide a non-running (refused/stopped/failed) run from the active console list without deleting its ledger."""
    _known(rid)
    if runs.pid_alive(runs.orchestrator_pid(rid)):
        raise HTTPException(409, "Stop the run before dismissing it.")
    (runs.RUNS / rid / ".dismissed").write_text(f"{time.time()}\n", encoding="utf-8")
    return {"ok": True, "id": rid, "dismissed": True}


class ConsoleNudgeBody(BaseModel):
    text: str
    lane: str | None = None
    why: str = "console steering nudge"
    redirect: bool = False


@app.get("/runs/{rid}/steering")
def get_run_steering(rid: str) -> dict:
    """Local console read-only view of applied & pending steering nudges/proposals for a run."""
    _known(rid)
    from arc import api_steering, steering
    return {
        **steering.view(rid, api_steering._window_default(rid)),
        "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid)),
    }


@app.post("/runs/{rid}/nudge")
def console_nudge_run(rid: str, body: ConsoleNudgeBody) -> dict:
    """Local loopback console steering nudge: signs with the workstation operator secret when accounts are off
    and queues a verified steer_requested record for the orchestrator (never relaxes any gate)."""
    _known(rid)
    from arc import review, steering
    if accounts.enabled():
        raise HTTPException(403, "Use /v1/runs/{rid}/nudge with operator credentials when accounts are enabled.")
    secret = review.operator_secret()
    if not secret:
        raise HTTPException(403, "Operator secret not initialized on this workstation.")
    owners = review.owners()
    by = owners[0] if owners else "owner"
    target = {"lane": body.lane.strip()} if (body.lane and body.lane.strip() and body.lane.strip() != "all") else None
    action = "redirect" if body.redirect else "nudge"
    try:
        sha = steering.request(rid, action, by=by, why=body.why, token=secret, text=body.text, target=target)
    except steering.Invalid as e:
        raise HTTPException(422, str(e)) from e
    except steering.Conflict as e:
        raise HTTPException(409, str(e)) from e
    except steering.Forbidden as e:
        raise HTTPException(403, str(e)) from e
    alive = runs.pid_alive(runs.orchestrator_pid(rid))
    return {
        "ok": True,
        "sha": sha,
        "action": action,
        "by": by,
        "target": target,
        "orchestrator_alive": alive,
        "note": "Queued for orchestrator — delivered to agents at the next checkpoint." if alive
                else "Queued in ledger — will apply when this run resumes.",
    }


@app.get("/runs")
def list_runs() -> dict:
    out = []
    for rid in runs.list_ids():
        try:
            out.append(runs.summary(rid))
        except Exception as e:  # noqa: BLE001 (one broken run must not hide the others)
            out.append({"id": rid, "status": "failed", "headline": f"unreadable: {e}"[:200], "phases": []})
    return {"runs": out, "cap": cap(), "in_use": in_use(), "now": time.time()}


def _known(rid: str) -> None:
    if not runs.is_launcher_run(rid):
        raise HTTPException(404, f"no launcher run {rid!r}")


@app.get("/runs/{rid}")
def get_run(rid: str) -> dict:
    _known(rid)
    return runs.detail(rid)


@app.get("/runs/{rid}/arc")
def get_arc(rid: str) -> dict:
    _known(rid)
    from web import io_feed
    arc, _ = io_feed.state(rid)
    return {"type": "arc.state", "t_ns": time.time_ns(), **arc}


class HoldBody(BaseModel):
    why: str
    by: str = "operator"


class TimelineBody(BaseModel):
    hours: float
    why: str
    by: str = "operator"


@app.post("/runs/{rid}/timeline")
def extend_timeline(rid: str, body: TimelineBody) -> dict:
    """Give the run more hours (control/timeline_extended, an operator act listed with its interventions): its
    orchestrator's deadline moves at its next check, and a job the timeline refused fits again."""
    _known(rid)
    try:
        sha = runs.extend_timeline(rid, body.hours, body.by, body.why)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True, "record": sha, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


@app.post("/runs/{rid}/hold")
def hold(rid: str, body: HoldBody) -> dict:
    """The run finishes the job it is running, then starts no GPU job until released (control/hold_requested)."""
    _known(rid)
    try:
        runs.request_hold(rid, body.why, body.by)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True, "held": True, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


class ReloadBody(BaseModel):
    why: str
    by: str = "operator"
    commit: str | None = None


class OperatorJobBody(BaseModel):
    job: str
    params: dict
    why: str
    by: str = "operator"
    prediction: dict | None = None


@app.post("/runs/{rid}/jobs")
def operator_job(rid: str, body: OperatorJobBody) -> dict:
    """Ask the run to measure something with its own job (runs.request_job), run at its next phase or kernel-loop round
    boundary under its own lease; recorded against the prediction written before it (jobs/operator_job_done)."""
    _known(rid)
    try:
        tag = runs.request_job(rid, body.job, body.params, body.by, body.why, body.prediction)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True, "tag": tag, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


class CancelJobBody(BaseModel):
    why: str
    by: str = "operator"


@app.post("/runs/{rid}/jobs/{tag}/cancel")
def cancel_operator_job(rid: str, tag: str, body: CancelJobBody) -> dict:
    """Withdraw an operator job the run has not started (runs.cancel_job)."""
    _known(rid)
    try:
        runs.cancel_job(rid, tag, body.by, body.why)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True, "tag": tag, "cancelled": True}


@app.post("/runs/{rid}/reload")
def reload(rid: str, body: ReloadBody) -> dict:
    """Load the checkout's code at the run's next GPU job, keeping that job's GPUs (control/reload_requested): the
    orchestrator takes the job's lease, hands it to its successor, which runs the job (Orchestrator.reload_now)."""
    _known(rid)
    try:
        runs.request_reload(rid, body.why, body.by, body.commit)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True, "reload_pending": True, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


@app.post("/runs/{rid}/release")
def release(rid: str, body: HoldBody) -> dict:
    """Release a hold (control/hold_released): the run's next GPU job waits for its lease again."""
    _known(rid)
    runs.release_hold(rid, body.why, body.by)
    return {"ok": True, "held": False, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


@app.post("/runs/{rid}/stop")
def stop(rid: str) -> dict:
    _known(rid)
    runs.request_stop(rid)
    return {"ok": True, "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


@app.post("/runs/{rid}/priority")
def set_priority(rid: str, body: dict) -> dict:
    """The operator's GPU priority for a run: "lane" (its jobs wait as a lane's do and don't yield to lanes; only an
    open lane_a-* want holds them back) or "low" (the default: launcher runs yield to every lane). The running
    orchestrator reads it at its next lease poll."""
    _known(rid)
    pr = body.get("priority") if isinstance(body, dict) else None
    if pr not in ("lane", "low"):
        raise HTTPException(400, 'priority must be "lane" or "low"')
    why = str(body.get("why") or "")[:300]
    ledger.append(rid, "control", {"kind": "priority_set", "priority": pr,
                                   "summary": why or f"GPU priority set to {pr} from the launcher"})
    return {"ok": True, "priority": pr}


@app.post("/runs/{rid}/resume")
def resume(rid: str) -> dict:
    _known(rid)
    if runs.pid_alive(runs.orchestrator_pid(rid)):
        return {"ok": True, "already_running": True}
    ledger.append(rid, "control", {"kind": "resume_requested", "summary": "resumed from the launcher"})
    return {"ok": True, "pid": runs.start(rid)}


def _billing_refresher() -> None:
    while True:
        try:
            spend.billing()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(300)


def main() -> None:
    threading.Thread(target=_billing_refresher, daemon=True).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
