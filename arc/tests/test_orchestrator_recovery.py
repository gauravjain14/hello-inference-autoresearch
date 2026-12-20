"""Unit tests for TTFT noise floor in Orchestrator.judge and automatic review_blocked recovery."""
from __future__ import annotations

from types import SimpleNamespace

from arc.orchestrator import Orchestrator, TTFT_NOISE_FLOOR_S
from arc.spec import RunSpec


def _judge(cand_points: list[dict], base_points: list[dict]) -> dict:
    spec = RunSpec.model_validate({"model": "Qwen/Qwen4-35B-A3B-FP8"})
    fid = {"kl_k3_mean": 1e-7}
    score = {"accuracy": {"eval": "gsm8k", "acc": 0.972, "n": 1319}}
    o = SimpleNamespace(
        spec=spec,
        baseline=lambda: {"points": base_points, "fidelity": fid},
        result=lambda phase: score if phase == "reference" else None,
        accepted_practical=lambda: None,
        _phase_gain=lambda base, res, phase: None,
    )
    return Orchestrator.judge(o, {"points": cand_points, "fidelity": fid, **score})


def test_small_c1_ttft_jitter_does_not_reject_real_speedup():
    base = [
        {"conc": 1, "p90_intvty": 82.96, "p90_ttft": 0.238, "tput_per_gpu": 697.5, "valid": True},
        {"conc": 8, "p90_intvty": 59.84, "p90_ttft": 0.926, "tput_per_gpu": 4014.0, "valid": True},
        {"conc": 16, "p90_intvty": 47.19, "p90_ttft": 1.698, "tput_per_gpu": 6383.2, "valid": True},
    ]
    # Mirrors g-step-r10-2-10 (+28.7% interactivity, +26 ms c1 TTFT jitter, +135 ms c8, +74 ms c16)
    cand = [
        {"conc": 1, "p90_intvty": 118.85, "p90_ttft": 0.264, "tput_per_gpu": 959.3, "valid": True},
        {"conc": 8, "p90_intvty": 74.69, "p90_ttft": 1.061, "tput_per_gpu": 4903.1, "valid": True},
        {"conc": 16, "p90_intvty": 56.31, "p90_ttft": 1.772, "tput_per_gpu": 7517.2, "valid": True},
    ]
    v = _judge(cand, base)
    assert v["verdict"] == "confirmed", v
    assert v["perf"]["ttft_regression"] is False
    assert v["perf"]["ttft_noise_floor_s"] == TTFT_NOISE_FLOOR_S


def test_real_ttft_regression_still_rejects():
    base = [
        {"conc": 1, "p90_intvty": 82.96, "p90_ttft": 0.238, "tput_per_gpu": 697.5, "valid": True},
        {"conc": 8, "p90_intvty": 59.84, "p90_ttft": 0.926, "tput_per_gpu": 4014.0, "valid": True},
        {"conc": 16, "p90_intvty": 47.19, "p90_ttft": 1.698, "tput_per_gpu": 6383.2, "valid": True},
    ]
    # Real prefill slowdown (>10% and >150 ms at c8/c16)
    cand = [
        {"conc": 1, "p90_intvty": 110.0, "p90_ttft": 0.240, "tput_per_gpu": 900.0, "valid": True},
        {"conc": 8, "p90_intvty": 70.0, "p90_ttft": 1.450, "tput_per_gpu": 4500.0, "valid": True},
        {"conc": 16, "p90_intvty": 55.0, "p90_ttft": 2.400, "tput_per_gpu": 7000.0, "valid": True},
    ]
    v = _judge(cand, base)
    assert v["verdict"] == "rejected"
    assert v["perf"]["ttft_regression"] is True
    assert "p90 TTFT regressed >10%" in v["reason"]


def test_geomean_ttft_drop_over_15pct_still_rejects():
    base = [
        {"conc": 1, "p90_intvty": 80.0, "p90_ttft": 0.200, "tput_per_gpu": 700.0, "valid": True},
        {"conc": 8, "p90_intvty": 60.0, "p90_ttft": 0.300, "tput_per_gpu": 4000.0, "valid": True},
    ]
    # Each point <150 ms absolute delta, but systematic +30% slowdown across every point (-23% geomean)
    cand = [
        {"conc": 1, "p90_intvty": 95.0, "p90_ttft": 0.260, "tput_per_gpu": 800.0, "valid": True},
        {"conc": 8, "p90_intvty": 72.0, "p90_ttft": 0.390, "tput_per_gpu": 4500.0, "valid": True},
    ]
    v = _judge(cand, base)
    assert v["verdict"] == "rejected"
    assert v["perf"]["ttft_regression"] is True


def test_requeue_abandoned_review_blocked_respects_attempt_cap_and_ancestry():
    updates: list[tuple] = []
    hist: list[dict] = []
    states = {
        "on-integ-win": {"status": "review_blocked", "owner": "specdec-r9-2", "commit": "abc1234567", "evidence": "F1"},
        "stale-win": {"status": "review_blocked", "owner": "kernels-r7-2", "commit": "old9999999", "evidence": "F1"},
        "active-win": {"status": "review_blocked", "owner": "live-agent", "commit": "abc1234567", "evidence": "F1"},
    }
    o = SimpleNamespace(
        mock_agents=False,
        read=lambda stream: hist if stream == "levers" else [],
        lever_states=lambda: states,
        _on_integration=lambda c: c == "abc1234567",
        _review_findings_text=lambda lv: "F1 (cuda.py:10): add GPU test",
        set_lever=lambda lv, st, **kw: updates.append((lv, st, kw)),
        log=lambda msg: None,
    )
    Orchestrator._requeue_abandoned_review_blocked(o, live={"live-agent"}, pending=set())
    assert len(updates) == 1
    assert updates[0][0] == "on-integ-win"
    assert updates[0][1] == "proposed"
    assert updates[0][2]["base_commit"] == "abc1234567"
    assert updates[0][2]["review_fix"] is True
    assert "F1 (cuda.py:10)" in updates[0][2]["brief_note"]

    # After 2 prior attempts, stop requeuing so review_blocked can terminate cleanly
    updates.clear()
    hist.extend([
        {"lever": "on-integ-win", "evidence": "requeued: a ended while review-blocked; staffing fresh lane to fix review findings (attempt 1/2)"},
        {"lever": "on-integ-win", "evidence": "requeued: b ended while review-blocked; staffing fresh lane to fix review findings (attempt 2/2)"},
    ])
    Orchestrator._requeue_abandoned_review_blocked(o, live={"live-agent"}, pending=set())
    assert updates == []


def test_requeue_resolves_confirmed_merge_conflicts(monkeypatch):
    import subprocess
    updates: list[tuple] = []
    states = {
        "conflicted-win": {
            "status": "confirmed",
            "owner": "arith-r10-3",
            "commit": "6d17c2ca",
            "evidence": "confirmed alone; merge conflict on ['qwen4/model.py']: needs an integration agent",
        },
    }
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    o = SimpleNamespace(
        mock_agents=False,
        read=lambda stream: [],
        lever_states=lambda: states,
        _on_integration=lambda c: False,
        _review_findings_text=lambda lv: "",
        set_lever=lambda lv, st, **kw: updates.append((lv, st, kw)),
        log=lambda msg: None,
    )
    Orchestrator._requeue_abandoned_review_blocked(o, live=set(), pending=set())
    assert len(updates) == 1
    assert updates[0][0] == "conflicted-win"
    assert updates[0][1] == "proposed"
    assert updates[0][2]["base_commit"] is None
    assert "6d17c2ca" in updates[0][2]["brief_note"]
    assert updates[0][2]["review_fix"] is True
    assert "merge conflict" in updates[0][2]["brief_note"].lower()


def test_merge_json_3way_resolves_non_overlapping_arc_engine_configs(tmp_path):
    """Two lane branches adding distinct keys/env vars to arc_engine.json auto-merge cleanly;
    two branches setting the same key to different values still abort as a conflict."""
    import json
    import subprocess
    from arc import agents

    ok, merged = agents._merge_json_3way(
        {},
        {"env": {"RESIN_QWEN4_MOE_DECODE": "fused", "RESIN_QWEN4_DECODE_PDL": "1"}},
        {"draft_tokens": 2},
    )
    assert ok is True
    assert merged == {
        "draft_tokens": 2,
        "env": {"RESIN_QWEN4_MOE_DECODE": "fused", "RESIN_QWEN4_DECODE_PDL": "1"},
    }

    ok2, merged2 = agents._merge_json_3way(
        {"env": {"A": "1"}},
        {"env": {"A": "1", "B": "2"}},
        {"env": {"A": "1", "C": "3"}},
    )
    assert ok2 is True
    assert merged2 == {"env": {"A": "1", "B": "2", "C": "3"}}

    ok3, _ = agents._merge_json_3way(
        {"draft_tokens": 0},
        {"draft_tokens": 2},
        {"draft_tokens": 3},
    )
    assert ok3 is False

    # End-to-end git merge test on arc_engine.json
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", *a], cwd=str(repo), check=True, capture_output=True, text=True)
    git("init", "-b", "main")
    git("config", "user.email", "test@arc.local")
    git("config", "user.name", "Arc Test")
    (repo / "arc_engine.json").write_text("{}\n")
    git("add", "arc_engine.json")
    git("commit", "-m", "base")

    git("checkout", "-b", "branch_a")
    (repo / "arc_engine.json").write_text(json.dumps({"env": {"RESIN_QWEN4_MOE_DECODE": "fused"}}, indent=2) + "\n")
    git("add", "arc_engine.json")
    git("commit", "-m", "add fused moe")

    git("checkout", "main")
    git("checkout", "-b", "branch_b")
    (repo / "arc_engine.json").write_text(json.dumps({"draft_tokens": 2}) + "\n")
    git("add", "arc_engine.json")
    git("commit", "-m", "add draft_tokens=2")

    git("checkout", "main")
    m1 = agents.merge(repo, "branch_a")
    assert m1["ok"] is True
    m2 = agents.merge(repo, "branch_b")
    assert m2["ok"] is True
    assert m2.get("resolved") == ["arc_engine.json"]
    final_cfg = json.loads((repo / "arc_engine.json").read_text())
    assert final_cfg == {"draft_tokens": 2, "env": {"RESIN_QWEN4_MOE_DECODE": "fused"}}

    # Conflicting same-key value still aborts cleanly
    git("checkout", "-b", "branch_c", "branch_b")
    (repo / "arc_engine.json").write_text(json.dumps({"draft_tokens": 3}) + "\n")
    git("add", "arc_engine.json")
    git("commit", "-m", "conflict draft_tokens=3")
    git("checkout", "main")
    git("checkout", "-b", "branch_d", "branch_b")
    (repo / "arc_engine.json").write_text(json.dumps({"draft_tokens": 4}) + "\n")
    git("add", "arc_engine.json")
    git("commit", "-m", "conflict draft_tokens=4")
    git("checkout", "branch_c")
    m3 = agents.merge(repo, "branch_d")
    assert m3["ok"] is False
    assert "arc_engine.json" in m3["conflicts"]

