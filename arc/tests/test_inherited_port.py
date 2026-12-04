"""A re-run takes its parent run's passing port; a blocked review becomes the next port round's brief (no person accepts)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from arc import agents
from arc import orchestrator as om

VERDICT = {"kind": "gate_verdict", "lane": "port", "verdict": "neutral", "request": "g-port-r0-1-4", "commit": "b1a46ce0331",
           "branch": "run/parent/port-r0-1", "accuracy": {"why": "accuracy 0.9553 is 0.22 points below the reference's 0.9575"}}
F1 = {"id": "F1", "rule": 9, "file": "engine/resin/deploy/models.py", "issue": "the preset renders Qwen3.5's chat recipe",
      "fix": "add a native Qwen3-2507 recipe"}


def _orch(monkeypatch, status):
    calls = {"merged": [], "staffed": [], "recs": []}
    o = SimpleNamespace(spec=SimpleNamespace(model="Qwen/Qwen3-30B-A3B-Instruct-2507", origin=SimpleNamespace(parent="parent")),
                        rec=lambda *a, **k: calls["recs"].append((a, k)), round_no=7,
                        staff_and_gate=lambda picks, port_reason=None: calls["staffed"].append((picks, port_reason)) or ["v2"])
    o._blocked_text = om.Orchestrator._blocked_text
    monkeypatch.setattr(agents, "merge", lambda into, ref: calls["merged"].append(ref) or {"ok": True})
    monkeypatch.setattr(om.review, "status", lambda rid, v: status)
    return o, calls


def test_a_blocked_review_merges_the_port_and_staffs_a_round_whose_brief_is_the_findings(monkeypatch):
    o, calls = _orch(monkeypatch, {"clear": False, "blocking": [F1], "negative_control": "passed"})
    out = om.Orchestrator.take_inherited_port(o, Path("/integ"), {"parent": "parent", "verdict": VERDICT,
                                                                    "status": {"clear": False, "blocking": [F1], "negative_control": "passed"}})
    assert calls["merged"] == ["b1a46ce0331"] and out == ["v2"]
    (picks, why), = calls["staffed"]
    fix = picks[0]["port_fix"]
    assert picks[0]["lane"] == "port" and "F1" in fix and "native Qwen3-2507 recipe" in fix and "not a new port" in fix
    assert "0.22 points" in fix and "run parent" in fix
    assert any("blocked" in str(k.get("summary")) for _, k in calls["recs"])


def test_a_clear_review_merges_the_port_and_measures_it_as_it_is(monkeypatch):
    o, calls = _orch(monkeypatch, {"clear": True, "blocking": [], "negative_control": "passed"})
    out = om.Orchestrator.take_inherited_port(o, Path("/integ"), {"parent": "parent", "verdict": VERDICT,
                                                                    "status": {"clear": True, "blocking": [], "negative_control": "passed"}})
    assert out is None and calls["merged"] == ["b1a46ce0331"] and calls["staffed"] == []


def test_the_port_brief_carries_the_fix_note_only_when_there_is_one(monkeypatch):
    monkeypatch.setattr(agents, "BRIEFS", Path(__file__).resolve().parents[1] / "briefs")  # this checkout's briefs
    ctx = {"MODEL": "m", "HW": "1x H200", "PORT_REASON": "r", "PORT_FIX": "**This round fixes a review**"}
    assert "**This round fixes a review**" in agents.render("port", ctx, common=False).split("\n")[2]
    plain = agents.render("port", {**ctx, "PORT_FIX": ""}, common=False)
    assert "$PORT_FIX" not in plain and "This round fixes" not in plain
