"""Steering for a run in any home (the app's run list spans every worktree; the launcher serves only its own checkout).

The steering API (arc/api_steering.py, docs/api.md "Steering") reads and writes the run's own ledger, under the
home its orchestrator runs in. So the data service asks that home: a short Python process started in the home (its
own code when the home is a checkout, so a request is checked and signed exactly as that run's orchestrator expects,
with ARC_HOME set to it) runs the API's own functions and prints the answer. The operator token travels on the
process's stdin, never in its arguments or environment. Nothing here signs, checks or writes anything itself.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from arc import stages_app

HERE = Path(__file__).resolve().parents[1]   # this checkout: the code for a home that is not a checkout (a test's)
PY = sys.executable
TIMEOUT_S = 60

VIEW = """
import json, sys
from arc import api_steering, runs, steering
rid = sys.argv[1]
if not runs.is_launcher_run(rid):
    print(json.dumps({"status": 404, "body": {"detail": f"no run {rid!r} in this home"}})); raise SystemExit
print(json.dumps({"status": 200, "body": {**steering.view(rid, api_steering._window_default(rid)),
                                         "orchestrator_alive": runs.pid_alive(runs.orchestrator_pid(rid))}}, default=str))
"""

ACT = """
import json, sys
from fastapi import HTTPException
from arc import api_steering, ledger
p = json.loads(sys.stdin.read())
if p.get("actor") and hasattr(ledger, "ACTOR"):  # the member the app API signed in (arc/accounts.py)
    ledger.ACTOR.set(p["actor"])
b = p["body"]
try:
    model = api_steering.Edit if "edit" in b else api_steering.Nudge if "text" in b else api_steering.Window if "window_s" in b else api_steering.Act
    body = model(**{k: v for k, v in b.items() if k in model.model_fields})
    out = api_steering.signed(p["rid"], p["action"], p["token"], body, **p["kw"])
    print(json.dumps({"status": 200, "body": out}, default=str))
except HTTPException as e:
    print(json.dumps({"status": e.status_code, "body": {"detail": e.detail}}))
except Exception as e:  # noqa: BLE001 - a body that does not validate, or anything else: said, never hidden
    print(json.dumps({"status": 422 if type(e).__name__ == "ValidationError" else 500, "body": {"detail": f"{type(e).__name__}: {e}"[:500]}}))
"""

# the steering actions the app sends: path -> (action, the request's extra fields from the body)
ACTIONS = {"nudge": "nudge", "redirect": "redirect", "pause": "pause", "resume": "resume", "review-window": "window"}


def _home(rid: str) -> Path:
    d = stages_app.run_dir(rid)
    if d is None:
        raise FileNotFoundError(rid)
    return d.parent.parent


def _run(home: Path, script: str, args: list[str], stdin: str | None = None) -> dict:
    code = home if (home / "arc" / "api_steering.py").exists() else HERE
    env = {**os.environ, "ARC_HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(code)}
    p = subprocess.run([PY, "-c", script, *args], cwd=str(code), env=env, input=stdin, capture_output=True, text=True,
                       timeout=TIMEOUT_S)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"status": 502, "body": {"detail": f"the run's home did not answer: {(p.stderr or p.stdout)[-400:]}"}}


def view(rid: str) -> dict:
    """The run's steering state, as GET /v1/runs/{id}/proposals answers it, read in the run's own home."""
    return _run(_home(rid), VIEW, [rid])


def act(rid: str, path: str, token: str, body: dict) -> dict:
    """One steering request (path as the API's: nudge, redirect, pause, resume, review-window, proposals/<pid>/edit|
    approve|veto), checked and signed by the run's own home's steering code."""
    parts = path.strip("/").split("/")
    kw: dict = {}
    if len(parts) == 3 and parts[0] == "proposals" and parts[2] in ("edit", "approve", "veto"):
        action, kw["proposal_id"] = parts[2], parts[1]
        if action == "edit":
            kw["edit"] = body.get("edit")
    elif len(parts) == 1 and parts[0] in ACTIONS:
        action = ACTIONS[parts[0]]
        if action in ("nudge", "redirect"):
            kw.update(text=body.get("text"), target=body.get("target"))
        if action == "window":
            kw["window"] = body.get("window_s")
    else:
        return {"status": 404, "body": {"detail": f"no steering action {path!r}"}}
    from arc import ledger
    actor = ledger.ACTOR.get()
    payload = json.dumps({"rid": rid, "action": action, "token": token, "body": body, "kw": kw,
                          "actor": actor if actor and actor.get("member") else None})
    return _run(_home(rid), ACT, [], stdin=payload)


def run_state(rid: str) -> dict:
    """What the app's guards read before a write (src/controls.ts, src/flags.ts): the run's status, its phases' states and
    when it was made, from its own ledger."""
    d = stages_app.run_dir(rid)
    if d is None:
        raise FileNotFoundError(rid)
    st = stages_app.stages(rid)
    last: dict = {}
    if (d / "ledger" / "phases.jsonl").exists():
        for r in stages_app._read(d, "phases"):
            if r.get("phase"):
                last[r["phase"]] = r.get("kind")
    state = {"phase_done": "done", "phase_failed": "failed", "phase_skipped": "skipped", "phase_start": "running",
             "phase_running": "running", "phase_waiting": "waiting"}
    pid = None
    if (d / "ledger" / "control.jsonl").exists():
        starts = [r for r in stages_app._read(d, "control") if r.get("kind") == "orchestrator_start"]
        pid = int(starts[-1]["pid"]) if starts and starts[-1].get("pid") else None
    alive = False
    if pid:
        try:
            os.kill(pid, 0)
            alive = True
        except (ProcessLookupError, PermissionError):
            alive = False
    status = "running" if alive else ("done" if st.get("end") else "stopped")
    return {"id": rid, "status": status, "created": (st.get("meta") or {}).get("created"), "orchestrator_alive": alive,
            "phases": [{"name": k, "state": state.get(v, "pending")} for k, v in last.items()], "home": str(d.parent.parent)}
