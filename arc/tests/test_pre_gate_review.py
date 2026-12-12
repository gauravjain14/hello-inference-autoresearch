"""Unit tests for pre-gate CPU code review and test-only descendant gate reuse."""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from arc import review
from arc.orchestrator import Orchestrator


def _make_orch(tmp_path: Path, *, dry: bool = False, mock_agents: bool = False):
    o = Orchestrator.__new__(Orchestrator)
    o.rid = "test-pre-gate-review"
    o.dir = tmp_path
    o.dry = dry
    o.mock_agents = mock_agents
    o.sparse = False
    o.round_no = 28
    o._git_lock = threading.Lock()
    o._ledger_lock = threading.Lock()
    o.anchor = SimpleNamespace(commit=lambda: None)
    o._logs = []
    o.log = lambda msg: o._logs.append(msg)
    o.guard = lambda: None
    o.proof_fields = lambda: {"model": "test-model", "gpu": "H200"}
    o._records = {"gate": [], "levers": [], "negctl": [], "acceptance": []}
    o._levers = {}

    def _read(stream: str):
        return list(o._records.get(stream, []))

    def _rec(stream: str, kind: str, **kw):
        rec = {"kind": kind, **kw}
        o._records.setdefault(stream, []).append(rec)
        return rec

    def _signed_record(stream: str, kind: str, **kw):
        rec = {"kind": kind, **kw}
        o._records.setdefault(stream, []).append(rec)
        return "sha-fake", rec

    def _set_lever(lever: str, status: str, **kw):
        o._levers[lever] = {"status": status, **kw}

    o.read = _read
    o.rec = _rec
    o.signed_record = _signed_record
    o.set_lever = _set_lever
    o.lever_states = lambda: dict(o._levers)
    o.quality_alert = lambda *a, **k: None
    o.record_points = lambda *a, **k: None
    o.kb_from_gate = lambda *a, **k: None
    o.kloop = SimpleNamespace(judge=lambda req, res, v: v)
    o.judge = lambda res, phase, lane: {"verdict": "confirmed", "reason": "faster +10%", "perf": {"delta_pct": 10.0}}
    return o


def _req(request: str = "g-step-r28-1-5", commit: str = "a" * 40, lane: str = "step", lever: str = "decode fusion"):
    return {
        "request": request,
        "agent": "step-r28-1",
        "lane": lane,
        "lever": lever,
        "change": lever,
        "branch": "run/step-r28-1",
        "commit": commit,
    }


def test_pre_gate_review_blocks_before_launching_gpu_gate(tmp_path: Path):
    o = _make_orch(tmp_path, dry=False, mock_agents=False)
    o._operator_settings = lambda: {"review_before_gate": True}
    engine_calls = []
    o.engine_job = lambda *a, **k: engine_calls.append((a, k))
    o.review_candidate = lambda req: {
        "reviewer": f"review-{req['request']}",
        "ok": True,
        "findings": [{"id": "F1", "severity": "blocking", "rule": 9, "issue": "missing unit test"}],
        "touches_kv_or_graphs": False,
        "summary": "missing test",
    }

    with (
        patch("arc.orchestrator.agents.worktree", return_value=(tmp_path, None)),
        patch("arc.orchestrator.engine_settings", return_value={}),
        patch("arc.review.accepted", return_value={}),
    ):
        v = o.run_gate(_req())

    assert engine_calls == [], "GPU gate must NOT launch when pre-gate review blocks"
    assert v["verdict"] == "pre_review_blocked"
    assert "no GPU time was spent" in v["reason"]
    assert o._levers["decode fusion"]["status"] == "staffed"
    gv = [r for r in o._records["gate"] if r["kind"] == "gate_verdict"][-1]
    assert gv["pass"] is False
    assert gv["verdict"] == "pre_review_blocked"
    assert gv["review"]["findings"][0]["id"] == "F1"


def test_pre_gate_review_blocks_missing_negative_control_before_gpu_gate(tmp_path: Path):
    o = _make_orch(tmp_path, dry=False, mock_agents=False)
    o._operator_settings = lambda: {"review_before_gate": True}
    engine_calls = []
    o.engine_job = lambda *a, **k: engine_calls.append((a, k))
    o.review_candidate = lambda req: {
        "reviewer": f"review-{req['request']}",
        "ok": True,
        "findings": [],
        "touches_kv_or_graphs": True,
        "summary": "clean code, touches graphs",
    }

    with (
        patch("arc.orchestrator.agents.worktree", return_value=(tmp_path, None)),
        patch("arc.orchestrator.engine_settings", return_value={}),
        patch("arc.review.accepted", return_value={}),
        patch("arc.review.negative_control", return_value=None),
    ):
        v = o.run_gate(_req())

    assert engine_calls == [], "GPU gate must NOT launch when required negative control is missing"
    assert v["verdict"] == "pre_review_blocked"
    assert "negative control missing" in v["reason"]


def test_pre_gate_review_clear_launches_gpu_gate_and_reuses_review_once(tmp_path: Path):
    o = _make_orch(tmp_path, dry=False, mock_agents=False)
    o._operator_settings = lambda: {"review_before_gate": True}
    engine_calls = []
    review_calls = []

    def _eng(wt, tag, diagnostic=False):
        engine_calls.append(tag)
        return {"points": [{"conc": 16, "tput_per_gpu": 34000.0}], "attention_used": "qsa"}

    def _rev(req):
        review_calls.append(req["request"])
        return {
            "reviewer": f"review-{req['request']}",
            "ok": True,
            "findings": [],
            "touches_kv_or_graphs": False,
            "summary": "all clean",
        }

    o.engine_job = _eng
    o.review_candidate = _rev

    with (
        patch("arc.orchestrator.agents.worktree", return_value=(tmp_path, None)),
        patch("arc.orchestrator.engine_settings", return_value={}),
        patch("arc.review.accepted", return_value={}),
        patch("arc.review.signing.verify", return_value=True),
    ):
        v = o.run_gate(_req())

    assert engine_calls == ["g-step-r28-1-5"]
    assert review_calls == ["g-step-r28-1-5"], "Review must run ONCE and be reused after GPU gate"
    assert v["verdict"] == "confirmed"
    assert o._levers["decode fusion"]["status"] == "confirmed"


def test_test_only_descendant_reuses_confirmed_gpu_gate_without_rebench(tmp_path: Path):
    o = _make_orch(tmp_path, dry=False, mock_agents=False)
    o._operator_settings = lambda: {"review_before_gate": True}
    old_commit = "1" * 40
    new_commit = "2" * 40
    o._records["gate"].append({
        "kind": "gate_verdict",
        "request": "g-step-r28-1-1",
        "lane": "step",
        "lever": "decode fusion",
        "commit": old_commit,
        "verdict": "confirmed",
        "reason": "p90 +10.5%",
        "points": [{"conc": 16, "tput_per_gpu": 33480.3}],
        "accuracy": {"acc": 0.972},
        "ran": "qsa",
        "switch": {"fused": True},
    })
    engine_calls = []
    o.engine_job = lambda *a, **k: engine_calls.append((a, k))
    o.review_candidate = lambda req: {
        "reviewer": f"review-{req['request']}",
        "ok": True,
        "findings": [],
        "touches_kv_or_graphs": True,
        "summary": "tests and negctl added cleanly",
    }

    with (
        patch("arc.review._is_test_only_descendant", return_value=True),
        patch("arc.review.accepted", return_value={}),
        patch("arc.review.negative_control", return_value={"passed": True, "commit": new_commit}),
        patch("arc.review.signing.verify", return_value=True),
    ):
        v = o.run_gate(_req(request="g-step-r28-1-2", commit=new_commit))

    assert engine_calls == [], "Test-only descendant must NOT re-run GPU gate"
    assert v["verdict"] == "confirmed"
    assert v["reused_from"] == "g-step-r28-1-1"
    assert v["points"] == [{"conc": 16, "tput_per_gpu": 33480.3}]
    assert o._levers["decode fusion"]["status"] == "confirmed"


def test_should_review_before_gate_disabled_in_dry_mock_port_and_operator_flag(tmp_path: Path):
    o_dry = _make_orch(tmp_path, dry=True, mock_agents=False)
    assert o_dry._should_review_before_gate(_req()) is False

    o_mock = _make_orch(tmp_path, dry=False, mock_agents=True)
    assert o_mock._should_review_before_gate(_req()) is False

    o_real = _make_orch(tmp_path, dry=False, mock_agents=False)
    o_real._operator_settings = lambda: {"review_before_gate": True}
    assert o_real._should_review_before_gate(_req(lane="port")) is False
    assert o_real._should_review_before_gate(_req(lane="step")) is True

    o_real._operator_settings = lambda: {"review_before_gate": False}
    assert o_real._should_review_before_gate(_req(lane="step")) is False
