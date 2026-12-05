"""End-to-end closed-loop autonomy tests for Arc Neon (diagnose -> synthesize -> evaluate -> learn -> next setting)."""
from __future__ import annotations

import shutil
from pathlib import Path

from arc import neon_autoloop, neon_diag
from arc.kb import store


def test_full_closed_loop_v2_to_v3_regression_to_v4(tmp_path, monkeypatch):
    """Prove Arc Neon autonomously synthesizes v3 from v2, catches v3's regression, updates KB, and synthesizes v4."""
    repo = Path(__file__).resolve().parents[2]
    v2_run = repo / "runs" / "neon-dsv41" / "neon-tp4-v2-agentx-1204-153528.json"
    v3_run = repo / "runs" / "neon-dsv41" / "neon-tp4-v3-agentx-1204-175522.json"
    if not (v2_run.is_file() and v3_run.is_file()):
        return

    # 1. Pre-learning state (empty KB): planning from v2 produces the v3 hypothesis!
    monkeypatch.setattr(
        neon_diag,
        "_kb_lever_signals",
        lambda model, r: {"rejected_mixed_steps": None, "prefill_fixed_floor": None, "tp_blocks_host_tier": None},
    )
    p3 = neon_autoloop.plan_next_iteration("deepseek-ai/DeepSeek-V4.1-Flash", setting="neon-tp4-v2", root=repo)
    assert p3["changed"] is True
    assert p3["next_setting"] == "neon-tp4-v3"
    s3 = p3["setting_spec"]
    assert s3["engine"]["chunk"] == 2048
    assert s3["engine"]["gmu"] == 0.92
    assert s3["runner"]["mixed_steps"] is True
    assert s3["scheduler"]["prefill_budget_while_decoding"] == 896
    assert s3["decode_turns"] is None
    assert s3["env"]["RESIN_M_FUSED_MARKOV"] == "1"
    assert s3["env"]["RESIN_M_PDL"] == "1"

    # 2. Evaluate real v2 -> v3 run into an isolated temp KB: Arc rejects v3 and writes mixed_steps_rejected rule!
    tmp_kb = tmp_path / "state" / "kb.jsonl"
    monkeypatch.setattr(store, "store_path", lambda: tmp_kb)
    ev = neon_autoloop.evaluate_experiment(v2_run, v3_run, root=repo, record=True)
    assert ev["verdict"] == "rejected"
    assert ev["ready_for_quality_gate"] is False
    assert ev["comparisons"][16]["tput_delta_pct"] < -50.0
    assert len(ev["recorded_lessons"]) == 1
    assert store.chain(tmp_kb)["ok"] is True

    # 3. Restore real KB signal reader and plan from v3 -> Arc autonomously synthesizes v4!
    monkeypatch.undo()
    p4 = neon_autoloop.plan_next_iteration("deepseek-ai/DeepSeek-V4.1-Flash", setting="neon-tp4-v3", root=repo)
    assert p4["changed"] is True
    assert p4["next_setting"] == "neon-tp4-v4"
    s4 = p4["setting_spec"]
    assert s4["runner"]["mixed_steps"] is False
    assert "mixed_steps" not in s4["scheduler"]
    assert s4["engine"]["chunk"] == 4096
    assert s4["engine"]["gmu"] >= 0.93
    assert s4["scheduler"]["prefill_budget_while_decoding"] == 4096
    assert s4["decode_turns"][0] >= 10 and s4["decode_turns"][1] is True
    # Must preserve verified v3 decode kernel wins!
    assert s4["env"]["RESIN_M_FUSED_MARKOV"] == "1"
    assert s4["env"]["RESIN_M_PDL"] == "1"
    assert s4["env"]["RESIN_M_MOE_ORDERED"] == "1"

    # 4. If v4 AgentX run exists, planning from v4 must autonomously synthesize v5 (TP4 prefill indexer + decode_turns=6:1).
    v4_run = repo / "runs" / "neon-dsv41" / "neon-tp4-v4-agentx-1204-185520.json"
    if v4_run.is_file():
        p5 = neon_autoloop.plan_next_iteration("deepseek-ai/DeepSeek-V4.1-Flash", setting="neon-tp4-v4", root=repo)
        assert p5["changed"] is True
        assert p5["next_setting"] == "neon-tp4-v5"
        assert "tp_replicated_prefill_indexer" in p5["applied_codes"]
        assert "decode_turns_ttft_stretch" in p5["applied_codes"]
        assert p5["setting_spec"]["env"]["RESIN_M_TP_PREFILL_INDEXER"] == "1"
        assert p5["setting_spec"]["decode_turns"] == [6, True]


def test_record_official_run_to_ledger_guards_and_appends(tmp_path):
    """Official ledger recorder rejects short previews and appends valid 3,600 s --fresh gated loads."""
    import json
    import pytest
    from arc import ledger

    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "deepseek_v41.json").write_text(
        json.dumps({"settings": {"neon-tp4-v5": {"gate": "passed"}}})
    )
    run_file = tmp_path / "runs" / "neon-dsv41" / "official.json"
    run_file.parent.mkdir(parents=True)

    # Short 600 s preview MUST be refused.
    run_file.write_text(json.dumps({
        "setting": "neon-tp4-v5", "duration_s": 600, "fresh_per_load": True,
        "result": {"points": [{"conc": 1, "valid": True, "harness_valid": True, "tput_per_gpu": 7800.0}]},
    }))
    with pytest.raises(ValueError, match="duration_s"):
        neon_autoloop.record_official_run_to_ledger(run_file, benchmark_run="fb-test", root=tmp_path)

    # Valid 3,600 s --fresh gated run appends cleanly and hashes cleanly.
    run_file.write_text(json.dumps({
        "setting": "neon-tp4-v5", "duration_s": 3600, "fresh_per_load": True, "app_id": "ap-test",
        "overrides": {"synthetic_al": 3.51},
        "result": {"ready_s": 620.0, "minutes": 72.0, "points": [
            {"conc": 16, "valid": True, "harness_valid": True, "errors": 0, "tput_per_gpu": 31000.0, "p90_intvty": 130.0, "p90_ttft": 0.55},
        ]},
    }))
    out = neon_autoloop.record_official_run_to_ledger(run_file, benchmark_run="fb-test", root=tmp_path)
    assert len(out) == 1 and out[0]["conc"] == 16 and out[0]["tput_per_gpu"] == 31000.0
    recs = ledger.read("fb-test", "benchmark", root=tmp_path)
    assert len(recs) == 1 and recs[0]["named_setting"] == {"name": "neon-tp4-v5", "gate": "passed"}
