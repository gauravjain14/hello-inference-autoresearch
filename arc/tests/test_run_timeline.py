"""A run's timeline in plain words (arc/run_timeline.py): waiting spells collapse to one line with their span,
plumbing is left out, an operator's measurement is tracked from asked to started or withdrawn, and the run's state and
next step read as sentences; hashes and paths never reach a line."""
from __future__ import annotations

import json

import pytest

from arc import ledger, run_timeline, stages_app

RID = "dsx-h200x4-1204-060603"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_index", None)
    (tmp_path / "runs" / RID).mkdir(parents=True)
    (tmp_path / "runs" / RID / "spec.json").write_text(json.dumps({"model": "d/X", "hardware": {"gpu": "H200", "count": 4}}))
    a = lambda s, r: ledger.append(RID, s, r)  # noqa: E731
    a("control", {"t": "2026-12-04T06:06:03-0800", "kind": "run_created", "summary": "launched: d/X on 4x H200, $800, 48 h"})
    a("control", {"t": "2026-12-04T06:06:03-0800", "kind": "orchestrator_start", "pid": 1})
    a("phases", {"t": "2026-12-04T06:06:34-0800", "kind": "phase_start", "phase": "reference"})
    for m in ("06:09:05", "06:14:06", "06:19:00"):
        a("phases", {"t": f"2026-12-04T{m}-0800", "kind": "phase_waiting", "phase": "reference", "summary": "waiting for 4 GPU(s): 8/8 leased"})
    a("phases", {"t": "2026-12-04T07:20:32-0800", "kind": "phase_done", "phase": "reference",
                 "summary": "vllm 0.33.0 [the launcher's pinned release; sha256:d825baf9ce4b]: oracle on 14 prompts; gsm8k 0.9689 (n=1319)"})
    a("jobs", {"t": "2026-12-04T07:20:32-0800", "kind": "job_done", "job": "reference", "tag": "reference", "rc": 0, "minutes": 36.9})
    a("jobs", {"t": "2026-12-04T07:37:48-0800", "kind": "job_done", "job": "resin", "tag": "v0-c16", "rc": None, "minutes": 0, "never_started": True})
    a("benchmark", {"t": "2026-12-04T09:10:27-0800", "kind": "v0_point", "conc": 16, "draft_tokens": 0,
                    "point": {"tput_per_gpu": 13257.2, "p50_ttft": 460.0, "p50_itl_ms": 19.5}})
    a("control", {"t": "2026-12-04T09:21:43-0800", "kind": "job_requested_operator", "tag": "op1-profile", "job": "profile", "by": "v2 lane (the lead, 2026-12-04)",
                  "params": {"about": "layout A/B dp4-ep4 at 16 users (operator job)"}, "why": "layout A/B",
                  "prediction": {"scenario": "D4", "metric": "step_ms_p50", "predicted": 26.547, "band": [21.24, 31.86]}})
    a("control", {"t": "2026-12-04T09:21:44-0800", "kind": "job_requested_operator", "tag": "op2-profile", "job": "profile", "by": "v2 lane (the lead, 2026-12-04)",
                  "params": {"about": "layout A/B cp4-ep4 at 16 users"}, "why": "layout A/B"})
    a("control", {"t": "2026-12-04T09:22:00-0800", "kind": "job_cancelled_operator", "tag": "op2-profile", "by": "v2 lane (the lead, 2026-12-04)",
                  "summary": "operator job op2-profile withdrawn by v2 lane (the lead): not needed"})
    a("phases", {"t": "2026-12-04T09:52:08-0800", "kind": "phase_waiting", "phase": "engine", "held": True,
                 "summary": "held by v2 lane (the lead) before profile job op1-profile: the owner's deadline; the GPUs go to the launch loads"})
    return tmp_path


def test_the_timeline_reads_in_words(run):
    d = run_timeline.timeline(RID)
    titles = [e["title"] for e in d["entries"]]
    assert titles[0] == "Started" and "orchestrator" not in " ".join(titles).lower()
    waits = [e for e in d["entries"] if e["title"] == "Waiting for 4 GPUs"]
    assert len(waits) == 1 and waits[0]["until"].startswith("2026-12-04T06:19")
    ref = next(e for e in d["entries"] if e["title"] == "Quality reference done")
    assert ref["detail"] == "vLLM 0.33.0, GSM8K 96.89 \u00b7 36.9 min on the GPUs" and sum(e["title"] == "Quality reference done" for e in d["entries"]) == 1
    base = next(e for e in d["entries"] if e["title"].startswith("Baseline"))
    assert base["title"] == "Baseline, 16 users, no drafting" and base["detail"] == "13,257 tok/s per GPU · TTFT p50 0.46 s · between tokens p50 19.5 ms"
    assert not any("v0-c16" in (e["detail"] or "") or e["title"].endswith("failed") for e in d["entries"])   # a job that never started is plumbing
    added = next(e for e in d["entries"] if e["title"] == "Measurement added by the lead")
    assert added["detail"] == "layout A/B dp4-ep4 at 16 users; prediction 26.547 ms per step (wrong if outside 21.24–31.86 ms)"
    for e in d["entries"]:
        assert not run_timeline.HEX.search(e["detail"] or "") and "runs/" not in (e["detail"] or "")


def test_state_next_and_operator_jobs(run):
    d = run_timeline.timeline(RID)
    assert d["state"] == "Held by the lead before its next measurement."
    assert d["why"] == "the owner's deadline; the GPUs go to the launch loads"
    assert d["next"] == "Next: layout A/B dp4-ep4 at 16 users."
    assert [(j["tag"], j["state"]) for j in d["operator_jobs"]] == [("op1-profile", "queued"), ("op2-profile", "withdrawn")]


def test_an_unknown_run_is_not_found(run):
    with pytest.raises(FileNotFoundError):
        run_timeline.timeline("no-such-run")


def test_a_report_with_a_count_of_open_gaps_and_a_results_folder(run, tmp_path):
    ledger.append(RID, "phases", {"t": "2026-12-04T10:00:00-0800", "kind": "phase_done", "phase": "report", "result": {"verdict": "stopped", "open_gaps": 3}})
    d = run_timeline.timeline(RID)
    assert next(e for e in d["entries"] if e["title"] == "Report done")["detail"] == "verdict: stopped; 3 open gaps"
    assert d["steerable"] is True
    (tmp_path / "runs" / "results-only" / "ledger").mkdir(parents=True)
    ledger.append("results-only", "points", {"t": "2026-12-03T10:00:00-0800", "kind": "point"})
    assert run_timeline.timeline("results-only")["steerable"] is False
