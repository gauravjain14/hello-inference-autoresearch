"""Tests for Arc Neon's autonomous multi-step systems diagnosis and self-learning KB loop."""
from __future__ import annotations

from pathlib import Path

from arc import neon_diag, sched_loop
from arc.kb import priors, store


def test_real_neon_tp4_v2_autonomous_diagnosis(monkeypatch):
    """Before learning v3's failures, Arc discovers all 5 v3 hypotheses on real neon-tp4-v2 telemetry + profile."""
    root = Path(__file__).resolve().parents[2]
    run_file = root / "runs" / "neon-dsv41" / "neon-tp4-v2-agentx-1204-153528.json"
    if not run_file.is_file():
        return
    # Simulate the pre-v3 KB (before v3 mixed_steps/chunk rejections were recorded).
    monkeypatch.setattr(
        neon_diag,
        "_kb_lever_signals",
        lambda model, r: {"rejected_mixed_steps": None, "prefill_fixed_floor": None, "tp_blocks_host_tier": None},
    )
    d = neon_diag.diagnose_model("deepseek-ai/DeepSeek-V4.1-Flash", setting="neon-tp4-v2", root=root)
    codes = {x.get("code") for x in d["diagnostics"]}
    assert "kv_window_slab_bloat" in codes
    assert "prefill_freeze_decode_starvation" in codes
    assert "tp_draft_vocab_allgather" in codes
    assert "built_but_off_pdl" in codes
    assert "profile_per_layer_mask_launches" in codes

    cache = next(x for x in d["diagnostics"] if x.get("code") == "kv_window_slab_bloat")
    assert cache["projection"]["recommended_chunk"] == 2048
    assert cache["projection"]["recommended_gmu"] == 0.92
    assert cache["projection"]["compressed_kv_headroom_x"] >= 3.0

    freeze = next(x for x in d["diagnostics"] if x.get("code") == "prefill_freeze_decode_starvation")
    assert freeze["decomposition"]["pure_decode_step_ms"] is not None
    assert freeze["decomposition"]["pure_decode_step_ms"] < 26.0
    assert freeze["decomposition"]["recommended_budget"]["prefill_budget_while_decoding"] == 896
    assert freeze["decomposition"]["recommended_budget"]["ffn_bucket"] == 1024

    # Ramp-up vs steady-state window split must catch the 300 s ramp skew on the 600 s preview.
    win = d["steady_state_window"]
    assert win is not None and win["has_ramp_skew"] is True
    assert win["steady_state"]["tput_per_gpu"] >= 23000.0
    assert win["steady_state"]["cache_hit_rate"] >= 0.90


def test_real_neon_tp4_v3_regression_and_post_learning_kb_guidance():
    """After recording v3's empirical lessons, Arc catches v3's mixed_steps collapse and skips failed levers on v2."""
    root = Path(__file__).resolve().parents[2]
    v3_file = root / "runs" / "neon-dsv41" / "neon-tp4-v3-agentx-1204-175522.json"
    if not v3_file.is_file():
        return
    # 1. Diagnosing v3 autonomously proposes the exact v4 recovery patch.
    d3 = neon_diag.diagnose_model("deepseek-ai/DeepSeek-V4.1-Flash", setting="neon-tp4-v3", root=root)
    assert d3["kb_guided"] is True
    codes3 = {x.get("code") for x in d3["diagnostics"]}
    assert "mixed_steps_eager_regression" in codes3
    assert "prefill_chunk_floor_penalty" in codes3
    reg = next(x for x in d3["diagnostics"] if x.get("code") == "mixed_steps_eager_regression")
    patch = reg["lever"]["config_patch"]
    assert patch["runner"]["mixed_steps"] is False
    assert patch["engine"]["chunk"] == 4096
    assert patch["engine"]["gmu"] >= 0.93
    assert patch["decode_turns"][0] >= 10 and patch["decode_turns"][1] is True

    # 2. Re-diagnosing v2 with the live KB skips failed mixed_steps & chunk=2048 and jumps straight to v4.
    d2 = neon_diag.diagnose_model("deepseek-ai/DeepSeek-V4.1-Flash", setting="neon-tp4-v2", root=root)
    assert d2["kb_guided"] is True
    cache2 = next(x for x in d2["diagnostics"] if x.get("code") == "kv_window_slab_bloat")
    assert cache2["projection"]["recommended_chunk"] == 4096
    assert cache2["projection"]["recommended_gmu"] == 0.93
    freeze2 = next(x for x in d2["diagnostics"] if x.get("code") == "prefill_freeze_decode_starvation")
    assert freeze2["decomposition"].get("kb_skipped_mixed_steps") == "neon-tp4-v3-mixed-steps-rejected"
    turns2 = freeze2["lever"]["config_patch"]["decode_turns"]
    assert 10 <= turns2[0] <= 12 and turns2[1] is True


def test_sched_loop_catches_above_90pct_evictions_and_prefill_freeze():
    """sched_loop.propose must fire on 90.5% hit rate with evictions + slab bloat, and suppress false decode blame."""
    diag = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "load": 16,
        "sides": {
            "ours": {
                "cache_hit_rate": 0.9053,
                "acceptance_length": 3.511,
                "p50_itl": 0.00864,
                "p90_itl": 0.0209,
                "p50_intvty": 115.74,
                "p90_intvty": 47.85,
                "pool": {"tokens": 7000000},
                "prefix": {"hits": 267, "misses": 15, "entries_mean": 108.8, "evictions": 133},
                "slabs": {
                    "capacity_slabs": 13382,
                    "swa_peak_slabs": 10312,
                    "kv_peak_slabs": 3416,
                    "swa_share_of_pool": 0.771,
                    "prefix_entries_peak": 183,
                    "evictions": 133,
                    "reclaimed_slabs": 6394,
                },
                "steps": {"mean_prefill_ms": 156.7, "mixed_passes": 0},
                "engine_config": {
                    "chunk": 4096,
                    "gmu": 0.85,
                    "draft_tokens": 5,
                    "runner_options": {"mixed_steps": False},
                    "scheduler": {"prefill_budget_while_decoding": 4096},
                    "topology": {"attn_dp": 1, "attn_tp": 4, "cp": 1, "ep": 4},
                },
            },
            "ref": {
                "cache_hit_rate": 0.9738,
                "acceptance_length": 3.51,
                "p50_itl": 0.0053,
                "p90_intvty": 114.3,
                "pool": {"tokens": 18000000},
            },
        },
    }
    levers = sched_loop.propose(diag)
    names = [x["lever"] for x in levers]
    assert "Shrink sliding-window cache rings (chunk size and GPU memory share)" in names
    assert "coordinated mixed steps with bucket-aligned prefill budget" in names
    assert "decode step time (ITL x acceptance)" not in names


def test_bucket_spillover_and_mnnvl_workspace_checks():
    """Mixed steps spilling past 1024 bucket and chunks > 48 MB MNNVL workspace are flagged."""
    freeze = neon_diag.audit_prefill_freeze(
        steps={"mixed_passes": 400},
        engine_cfg={
            "chunk": 2048,
            "draft_tokens": 5,
            "runner_options": {"mixed_steps": True},
            "scheduler": {"mixed_steps": True, "prefill_budget_while_decoding": 1024},
            "topology": {"attn_tp": 4, "cp": 1, "ep": 4},
        },
        point={"conc": 16, "acceptance_length": 3.51, "p50_intvty": 160.0, "p90_intvty": 105.0},
        ref_point={"p90_intvty": 114.3},
    )
    assert freeze is not None
    assert freeze["code"] == "mixed_ffn_bucket_spillover"
    assert freeze["decomposition"]["recommended_budget"]["prefill_budget_while_decoding"] == 896

    struct = neon_diag.audit_structural_levers(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        {"chunk": 8192, "draft_tokens": 5, "topology": {"attn_tp": 4, "ep": 4}},
        {"ARC_HOPPER_MOE": "vllm", "RESIN_M_FUSED_MARKOV": "1", "RESIN_M_PDL": "1", "RESIN_M_MOE_ORDERED": "1"},
        hidden_dim=4096,
    )
    assert any(x["code"] == "mnnvl_workspace_overflow" for x in struct)


def test_self_updating_kb_learning_and_prior_inheritance(tmp_path, monkeypatch):
    """Recording a verified learning writes a valid chained KB entry and boosts priors for future models."""
    ev_file = tmp_path / "runs" / "evidence.json"
    ev_file.parent.mkdir(parents=True, exist_ok=True)
    ev_file.write_text("{}")
    kb_file = tmp_path / "state" / "kb.jsonl"
    monkeypatch.setattr(store, "store_path", lambda: kb_file)

    res = neon_diag.record_learning(
        finding_id="neon-test-chunk-slab-compaction",
        claim="Shrinking chunk 4096->2048 and raising gmu 0.85->0.92 eliminated sliding-window slab starvation.",
        lever_name="Shrink sliding-window cache rings (chunk size and GPU memory share)",
        verdict="confirmed",
        metric="cache_hit_rate",
        baseline=0.9053,
        value=0.975,
        evidence_paths=["runs/evidence.json"],
        features=["multi_gpu", "moe", "sliding_window"],
        family="deepseek_v41",
        hardware="H200",
        root=tmp_path,
    )
    assert res["delta_pct"] == 7.7
    ch = store.chain(kb_file)
    assert ch["ok"] is True
    assert len(ch["records"]) == 1

    # A brand-new future model sharing multi_gpu + moe + sliding_window inherits the confirmed 1.5x prior!
    mult, why = priors.lever_prior(
        "Shrink sliding-window cache rings (chunk size and GPU memory share)",
        features={"multi_gpu", "moe", "sliding_window", "drafter"},
        hardware="H200",
    )
    assert mult == 1.5
    assert why and why[0]["id"] == "neon-test-chunk-slab-compaction"
