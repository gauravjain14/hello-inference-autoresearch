"""An orchestrator through one real wait for a GPU on main's queue code (the lead, 2026-12-03 ~23:55): the real
low_priority_lease and gpu_lease on a lease log, the real Orchestrator.waiting, the job path of test_job_end. On main
2c6a1154 the queue's wait note lacked the count asked and the GPUs leased, and the first wait ended run 191704's
quality job in KeyError 'want'; the stand-in lease and waiting of the job tests never went through it."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_job_end import _fake_job, _job, _own_ledger, _until, _when, modal, orch  # noqa: E402,F401

from arc import gpu_lease, lease_low  # noqa: E402
from arc import orchestrator as om  # noqa: E402


def _lines(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def test_an_orchestrator_waits_for_a_gpu_on_the_real_queue_then_runs_and_releases(modal, orch, monkeypatch, tmp_path):
    log, op = tmp_path / "leases.jsonl", tmp_path / "operator.json"
    monkeypatch.setattr(gpu_lease, "LOG", log)
    monkeypatch.setattr(gpu_lease, "OPERATOR", op)
    op.write_text(json.dumps({"gpu_cap": 1}))
    log.write_text(json.dumps({"op": "acquire", "id": "busy", "gpus": 1, "label": "lane-x-busy", "pid": os.getpid(),
                               "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
    monkeypatch.setattr(lease_low, "POLL_S", 0.1)
    monkeypatch.setattr(om, "low_priority_lease", lease_low.low_priority_lease)  # the real queue, not the stand-in
    orch.waiting = om.Orchestrator.waiting.__get__(orch)  # the real note
    notes = orch.dir / "ledger" / "phases.jsonl"
    waited = lambda: notes.exists() and "phase_waiting" in notes.read_text()  # noqa: E731
    # the GPU frees once the orchestrator has said it waits for it
    freed = _when(waited, lambda: gpu_lease._write({"op": "release", "id": "busy"}))
    _job(orch, monkeypatch, _fake_job("", "ap-1", rc=1))
    freed.join(5)
    (w,) = [r["rec"] for r in _lines(notes) if r["rec"]["kind"] == "phase_waiting"][:1]
    assert w["summary"] == "waiting for 1 GPU(s): 1/1 leased; the live lanes have priority", w
    ours = [r for r in _lines(log) if str(r.get("label", "")).startswith("run-r-") or r.get("id") not in ("busy", None)]
    acq = [r for r in ours if r["op"] == "acquire"]
    assert acq and acq[0]["priority"] == "run" and acq[0].get("decision"), ours
    assert any(r["op"] == "release" and r["id"] == acq[0]["id"] for r in ours), "the lease was never released"
    assert _until(lambda: "job_start" in (orch.dir / "ledger" / "jobs.jsonl").read_text(), 5)
