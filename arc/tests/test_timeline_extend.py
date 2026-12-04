"""An operator gives a run more time through the product (runs.extend_timeline, POST /runs/{id}/timeline): a control
record, listed with the run's interventions, that the orchestrator's deadline reads, so a job the timeline refused fits
after it (the lead, 2026-12-03 23:50: DeepSeek's launch-engine quality job, queued behind GPU contention, outlived its
run's timeline). And a launcher run waiting for a lease on the queue code says what it waits for."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_job_end import _own_ledger, modal, orch  # noqa: E402,F401 - the job tests' stand-in orchestrator

from arc import gpu_lease, lease_low, ledger, runs  # noqa: E402
from arc import orchestrator as om  # noqa: E402
from arc.spec import RunSpec  # noqa: E402


def _spec(tmp_path, hours=1.0):
    d = tmp_path / "runs" / "r"
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(RunSpec(model="m/M", timeline_h=hours).model_dump_json())


def test_a_job_the_timeline_refuses_fits_once_an_operator_extends_it_and_the_act_is_an_intervention(orch, tmp_path):
    _spec(tmp_path)
    orch.__dict__.pop("_deadline")  # the stand-in's fixed deadline: here the run's own timeline
    orch.spec.timeline_h, orch.created = 1.0, time.time() - 30 * 60  # 30 minutes left
    need = orch.job_minutes("resin", {"conc": []})
    assert need > 30
    with pytest.raises(om.Halt, match="The timeline leaves 30 minutes"):
        orch.must_fit("resin", {"conc": []})
    sha = runs.extend_timeline("r", 2, "lead", "quality job on the launch engine queued behind GPU contention")
    assert orch.timeline_h() == 3.0 and abs(orch.deadline - (orch.created + 3 * 3600)) < 1
    orch.must_fit("resin", {"conc": []})  # fits now
    ctl = ledger.read("r", "control")
    assert [(r["kind"], r["hours"], r["by"]) for r in ctl] == [("timeline_extended", 2.0, "lead")] and sha
    lines = runs.interventions(ctl)
    assert any("timeline_extended" in x and "by lead" in x and "GPU contention" in x for x in lines), lines


@pytest.mark.parametrize("hours,by,why", [(0, "lead", "x"), (-1, "lead", "x"), (2, "", "x"), (2, "lead", " "),
                                          (200, "lead", "x")])
def test_an_extension_says_who_why_and_how_long_and_stays_within_a_week(tmp_path, monkeypatch, hours, by, why):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    _spec(tmp_path, hours=1.0)
    with pytest.raises(ValueError):
        runs.extend_timeline("r", hours, by, why)
    assert ledger.read("r", "control") == []


def test_the_launcher_route_records_it_and_refuses_a_bad_one(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from arc import launcher
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "is_launcher_run", lambda rid: rid == "r")
    _spec(tmp_path)
    c = TestClient(launcher.app)
    ok = c.post("/runs/r/timeline", json={"hours": 2, "by": "lead", "why": "queued behind GPU contention"})
    assert ok.status_code == 200 and ok.json()["ok"] is True
    assert c.post("/runs/r/timeline", json={"hours": 0, "by": "lead", "why": "x"}).status_code == 422
    assert c.post("/runs/nope/timeline", json={"hours": 1, "why": "x"}).status_code == 404
    assert runs.timeline_h("r", 1.0) == 3.0


def test_a_launcher_run_waiting_on_the_queue_is_told_what_it_waits_for(tmp_path, monkeypatch):
    """The queue's decision lacks the count asked and the GPUs leased; the orchestrator's note reads both (23:42: a
    KeyError on 'want' ended a queued quality job)."""
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "leases.jsonl")
    monkeypatch.setattr(gpu_lease, "OPERATOR", tmp_path / "operator.json")
    (tmp_path / "operator.json").write_text(json.dumps({"gpu_cap": 1}))
    gpu_lease.LOG.write_text(json.dumps({"op": "acquire", "id": "busy", "gpus": 1, "label": "lane-x", "pid": os.getpid(),
                                         "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
    monkeypatch.setattr(lease_low, "POLL_S", 0.1)
    got = []
    with pytest.raises(InterruptedError):
        with lease_low.low_priority_lease(1, "run-r-quality", on_wait=got.append, should_stop=lambda: bool(got)):
            pass
    st = got[0]
    assert st["want"] == 1 and st["in_use"] == 1 and st["cap"] == 1 and st["priority"] == "run" and "why" in st
    notes = []
    o = object.__new__(om.Orchestrator)
    o.current, o.rec = "quality", lambda stream, kind, **kw: notes.append(kw["summary"])
    o.waiting(st)
    assert notes == ["waiting for 1 GPU(s): 1/1 leased; the live lanes have priority"]
