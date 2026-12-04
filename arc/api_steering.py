"""The steering API (docs/api.md, "Steering"): the owner edits, approves or vetoes what the run proposes, nudges it,
pauses, resumes and redirects it. Included in arc/api_v1.py's router (under /v1).

Every write needs the operator token (header X-Arc-Operator-Token) and an owner's name (`by`). It is checked and
validated here, then queued in the run's `control` stream, signed (arc/steering.py); the orchestrator applies it at
its next checkpoint and records what it changed. Nothing here acts on the run directly.
"""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from arc import runs, steering

router = APIRouter(tags=["steering"])  # included by arc/api_v1.py's router, which carries the /v1 prefix
TOKEN = Header("", description="the operator token (python -m arc.review operator-secret)")


class Act(BaseModel):
    by: str = Field(..., description="an owner's name (state/operator.json `owners`)")
    why: str = Field("", max_length=500)


class MaybeAct(BaseModel):
    """A body that is a steering act only when it names an owner (POST /v1/runs/{id}/resume: `{}` keeps meaning a
    plain restart)."""
    by: str | None = None
    why: str = Field("", max_length=500)


class Edit(Act):
    edit: dict[str, Any] = Field(..., description="the change, in the proposal's edit_schema")


class Nudge(Act):
    text: str = Field(..., max_length=steering.MAX_TEXT)
    target: dict[str, str] | None = Field(None, description='{"lane"|"agent"|"lever"|"proposal": ...}; absent: the '
                                                            'whole run')


class Window(Act):
    window_s: float = Field(..., description="seconds each later proposal waits for the owner (0..86400)")


def _known(rid: str) -> None:
    if not runs.is_launcher_run(rid):
        raise HTTPException(404, f"no run {rid!r}")


def signed(rid: str, action: str, token: str, body: Act, **kw) -> dict:
    """Queue one steering request; the HTTP error for anything the request can't be."""
    _known(rid)
    try:
        sha = steering.request(rid, action, by=body.by, why=body.why, token=token, **kw)
    except steering.Forbidden as e:
        raise HTTPException(403, str(e)) from e
    except steering.NotFound as e:
        raise HTTPException(404, str(e)) from e
    except steering.Conflict as e:
        raise HTTPException(409, str(e)) from e
    except steering.Invalid as e:
        raise HTTPException(422, str(e)) from e
    alive = runs.pid_alive(runs.orchestrator_pid(rid))
    return {"ok": True, "sha": sha, "pending": True, "orchestrator_alive": alive,
            "note": "applied by the orchestrator at its next checkpoint" + ("" if alive else ": resume the run")}


def _window_default(rid: str) -> float:
    spec = json.loads((runs.RUNS / rid / "spec.json").read_text())
    return float((spec.get("steering") or {}).get("window_s") or 0.0)


@router.get("/runs/{rid}/proposals")
def list_proposals(rid: str) -> dict:
    """Every proposal (plan, lever rankings, lane staffing, merges) with its status, content, options, edit schema and
    history; whether the run is paused; the review window; requests not yet applied; and the direction given."""
    _known(rid)
    return {**steering.view(rid, _window_default(rid)),
            "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}


@router.get("/runs/{rid}/proposals/{pid}")
def get_proposal(rid: str, pid: str) -> dict:
    _known(rid)
    for p in steering.view(rid, _window_default(rid))["proposals"]:
        if p["id"] == pid:
            return p
    raise HTTPException(404, f"no proposal {pid!r} in run {rid}")


@router.post("/runs/{rid}/proposals/{pid}/edit")
def edit(rid: str, pid: str, body: Edit, x_arc_operator_token: str = TOKEN) -> dict:
    """Change a proposal: plan {candidate, conc, slo}; levers {order, veto}; lane {brief_note, budget_usd};
    merge {veto}. 422 if it doesn't validate, 409 if the run can no longer honour it."""
    return signed(rid, "edit", x_arc_operator_token, body, proposal_id=pid, edit=body.edit)


@router.post("/runs/{rid}/proposals/{pid}/approve")
def approve(rid: str, pid: str, body: Act, x_arc_operator_token: str = TOKEN) -> dict:
    return signed(rid, "approve", x_arc_operator_token, body, proposal_id=pid)


@router.post("/runs/{rid}/proposals/{pid}/veto")
def veto(rid: str, pid: str, body: Act, x_arc_operator_token: str = TOKEN) -> dict:
    """Veto a ranking's picks, a lane (its agent stops gracefully, its work kept) or a merge. A plan is edited or
    redirected instead (422)."""
    return signed(rid, "veto", x_arc_operator_token, body, proposal_id=pid)


@router.post("/runs/{rid}/nudge")
def nudge(rid: str, body: Nudge, x_arc_operator_token: str = TOKEN) -> dict:
    """Free-text direction to the whole run, a lane, an agent, a lever or a proposal: running agents get it at their
    next lane-tool call (with proof of delivery), later agents in their brief."""
    return signed(rid, "nudge", x_arc_operator_token, body, text=body.text, target=body.target)


@router.post("/runs/{rid}/redirect")
def redirect(rid: str, body: Nudge, x_arc_operator_token: str = TOKEN) -> dict:
    """A nudge plus a forced re-plan: the next loop round recomputes the plan and runs a fresh winner pass with the
    direction before it ranks levers."""
    return signed(rid, "redirect", x_arc_operator_token, body, text=body.text, target=body.target)


@router.post("/runs/{rid}/pause")
def pause(rid: str, body: Act, x_arc_operator_token: str = TOKEN) -> dict:
    """Hold the run at its next checkpoint: nothing new starts, running GPU jobs finish, agents hold at their next
    lane-tool call. POST /v1/runs/{id}/resume with {by} and the token resumes it."""
    return signed(rid, "pause", x_arc_operator_token, body)


@router.post("/runs/{rid}/review-window")
def review_window(rid: str, body: Window, x_arc_operator_token: str = TOKEN) -> dict:
    return signed(rid, "window", x_arc_operator_token, body, window=body.window_s)
