"""Reloading a run's code at a job boundary without giving up its GPUs (arc/runs.py request_reload,
Orchestrator.reload_now and adopt_reload_lease).

2026-12-03: run deepseek-v4-1-flash-h200x4-1203-143750 had to load new code between two 4-GPU jobs. A watcher outside the
app held one GPU to keep the next job waiting; with only 4 GPUs used by others, one GPU did not stop it, the job started
on the old code and had to be stopped 30 s in. The app now does it itself: the next job's own lease is taken as usual,
handed to the successor orchestrator, which runs that job; nobody can take the GPUs in between.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from arc import gpu_lease, runs
from arc import orchestrator as O
from arc.spec import RunSpec


def bare(tmp_path: Path) -> O.Orchestrator:
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.spec = RunSpec(model="openai/gpt-oss-20b", hardware={"gpu": "H200", "count": 4})
    o.rid = "r1"
    o.dir = tmp_path / "runs" / "r1"
    o.dir.mkdir(parents=True)
    o.recs, o._lock = [], None
    o.rec = lambda stream, kind, **kw: o.recs.append({"stream": stream, "kind": kind, **kw}) or "sha"
    o.read = lambda stream: [r for r in o.recs if r["stream"] == stream]
    o.anchor = type("A", (), {"commit": lambda self: None})()
    return o


@pytest.fixture
def leases(tmp_path, monkeypatch):
    log = tmp_path / "state" / "gpu_leases.jsonl"
    log.parent.mkdir(parents=True)
    monkeypatch.setattr(gpu_lease, "LOG", log)
    monkeypatch.setattr(gpu_lease, "cap", lambda: 8)
    return log


def _lines(log: Path) -> list[dict]:
    return gpu_lease.parse(log.read_text())


def test_a_reload_request_is_pending_until_carried_out_and_is_an_operator_act():
    ctl = [{"kind": "reload_requested", "by": "lead", "why": "new code"}]
    assert runs.reload_pending(ctl)["why"] == "new code"
    assert runs.reload_pending(ctl + [{"kind": "reload_started"}]) is None
    assert runs.reload_pending(ctl + [{"kind": "reload_started"}, {"kind": "reload_requested", "why": "again"}])["why"] == "again"
    assert "reload_requested" in runs.OPERATOR_KINDS
    lines = runs.interventions([{"kind": "reload_requested", "t": "2026-12-03T21:00:00", "summary": "reload requested by lead: x"}])
    assert "reload_requested" in lines[0]
    with pytest.raises(ValueError):
        runs.request_reload("r1", "  ")


def test_the_job_lease_goes_to_the_successor_which_runs_the_job(tmp_path, leases, monkeypatch):
    o = bare(tmp_path)
    o.recs.append({"stream": "control", "kind": "reload_requested", "by": "lead", "why": "the reference at 16k",
                   "commit": "c43c6f7"})
    successor = os.getppid()  # a live process stands in for the new orchestrator
    started = []
    monkeypatch.setattr(O.runs, "start", lambda rid, env=None: started.append((rid, env)) or successor)
    monkeypatch.setattr(O.os, "_exit", lambda rc: (_ for _ in ()).throw(SystemExit(rc)))
    lease = "lease1"
    gpu_lease.hand_over(lease, 4, "run-r1-engine", os.getpid())  # this process holds the job's lease (the real os._exit
    with pytest.raises(SystemExit):                                # leaves the lease's context without its release)
        o.reload_now(lease, 4, "run-r1-engine", "resin", "engine")
    # the lease is the successor's: acquired again under its pid, and never released by this process
    lines = _lines(leases)
    assert [(r["op"], r.get("pid")) for r in lines] == [("acquire", os.getpid()), ("acquire", successor)]
    assert gpu_lease._active(lines)[lease]["pid"] == successor
    assert started == [("r1", {"ARC_RELOAD_LEASE": json.dumps({"id": lease, "gpus": 4, "label": "run-r1-engine"})})]
    done = [r for r in o.recs if r["kind"] == "job_done"]
    assert done[0]["never_started"] and done[0]["tag"] == "engine"  # the successor runs this job
    st = [r for r in o.recs if r["kind"] == "reload_started"][0]
    assert st["lease"] == lease and st["successor_pid"] == successor and st["commit"] == "c43c6f7"
    assert runs.reload_pending(o.read("control")) is None


def test_the_successor_runs_its_first_gpu_job_under_the_handed_lease(tmp_path, leases, monkeypatch):
    o = bare(tmp_path)
    gpu_lease.hand_over("abc123", 4, "run-r1-engine", os.getpid())  # as the predecessor wrote it
    monkeypatch.setenv("ARC_RELOAD_LEASE", json.dumps({"id": "abc123", "gpus": 4, "label": "run-r1-engine"}))
    assert o.adopt_reload_lease(4) == "abc123"
    assert o.adopt_reload_lease(4) is None  # once: later jobs ask for their own
    with gpu_lease.adopted_lease("abc123"):
        assert "abc123" in gpu_lease._active(_lines(leases))
    assert "abc123" not in gpu_lease._active(_lines(leases))  # released when the job ends
    assert [r["kind"] for r in o.recs] == ["reload_lease_adopted"]
    gpu_lease.hand_over("def456", 1, "run-r1-check", os.getpid())  # a lease of another size: given back
    monkeypatch.setenv("ARC_RELOAD_LEASE", json.dumps({"id": "def456", "gpus": 1, "label": "run-r1-check"}))
    assert o.adopt_reload_lease(4) is None and "def456" not in gpu_lease._active(_lines(leases))


def test_the_reload_is_decided_inside_the_jobs_lease_before_anything_runs():
    src = Path(O.__file__).read_text()
    body = src[src.index("    def _job_once("):]
    body = body[:body.index("\n    def ", 10)]
    lease, reload, running = (body.index("low_priority_lease("), body.index("self.reload_now("),
                              body.index('"phase_running"'))
    assert lease < reload < running
