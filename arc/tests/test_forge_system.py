"""Tier-0 unit tests for Arc Neon's Autonomous ForgeMegakernel, v0->v4 Roofline, Rule Engine, and Verification Ladder."""
from __future__ import annotations

import json
from pathlib import Path

from arc import (
    autonomous_forge,
    forge_megakernel,
    midstate_oracle,
    roofline,
    rule_engine,
    verification_ladder,
)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def test_roofline_multi_hardware_and_parallelism_v05():
    """v0.5 roofline & multi-axis parallelism planner works across hardware backends and interconnects."""
    for hw in ("H200", "H100", "B200", "MI300X", "TPUv6e"):
        sol_b1 = roofline.estimate_decode_sol(MODEL, hw, batch=1, tp=4, ep=4)
        sol_b16 = roofline.estimate_decode_sol(MODEL, hw, batch=16, tp=4, ep=4)
        assert sol_b1["total_sol_ms"] > 0
        assert sol_b16["total_sol_ms"] > sol_b1["total_sol_ms"]
        assert set(sol_b1["subsystems"]) == {"dense", "moe", "attention", "collectives", "hc_norms", "indexer"}

    # B200 must have a strictly lower HBM-bound SoL floor than H200
    h200_b1 = roofline.estimate_decode_sol(MODEL, "H200", batch=1, tp=4, ep=4)["total_sol_ms"]
    b200_b1 = roofline.estimate_decode_sol(MODEL, "B200", batch=1, tp=4, ep=4)["total_sol_ms"]
    assert b200_b1 < h200_b1

    # On 4x H200 NVLink, TP4+EP4 must beat CP4+EP4 and DP4+EP4
    plan_nv = roofline.plan_parallelism(MODEL, "H200", max_gpus=4, interconnect="nvlink")
    assert plan_nv["recommended"]["label"] == "TP4+EP4"
    # On 72x B200 NVLink-72, WideEP / DeepEP must be enumerated
    plan_72 = roofline.plan_parallelism(MODEL, "B200", max_gpus=72, interconnect="nvlink72")
    assert any("WideEP72" in c["label"] or "DeepEP72" in c["label"] for c in plan_72["candidates"])


def test_version_lifecycle_v0_to_v4():
    """v0 -> v0.5 -> v1 -> v2 -> v3 -> v4 progression stages are tracked explicitly."""
    vs = roofline.version_stages_status("H200")
    versions = [s["version"] for s in vs["stages"]]
    assert versions == ["v0", "v0.5", "v1", "v2", "v3", "v4"]
    vnames = [v["version"] for v in vs["roofline"]["versions"]]
    assert "neon-tp4-v5" in vnames and vnames[-1].startswith("vllm")


def test_rule_engine_kb_replay_regression_gate():
    """Rule engine blocks rules that contradict verified KB entries without re-running full benchmarks."""
    rules = rule_engine.load_rules()
    assert len(rules["rules"]) >= 6
    assert rule_engine.get_rule("allow_invent_on_synthetic_al") is True

    # Proposing chunk_floor=2048 must be blocked by KB replay (known -18% TTFT regression)
    gate_chunk = rule_engine.replay_regression_gate("min_prefill_chunk_floor", 2048)
    assert gate_chunk["passed"] is False
    assert len(gate_chunk["conflicts"]) >= 1

    # Disabling mixed-step eager guard must be blocked by KB replay (known 60->140ms stall)
    gate_mixed = rule_engine.replay_regression_gate("forbid_eager_mixed_steps_without_captured_graphs", False)
    assert gate_mixed["passed"] is False
    assert len(gate_mixed["conflicts"]) >= 1


def test_verification_ladder_tractability():
    """Verification ladder enforces fast Tier 0/1/2 progression and reserves Tier 3 for milestones."""
    assert verification_ladder.recommend_tier(change_kind="rule_update", tier0_passed=False)["next_tier"] == 0
    assert verification_ladder.recommend_tier(change_kind="megakernel", tier0_passed=True)["next_tier"] == 1
    assert verification_ladder.recommend_tier(change_kind="megakernel", tier0_passed=True, tier1_speedup=1.00)["next_tier"] == -1
    assert verification_ladder.recommend_tier(change_kind="megakernel", tier0_passed=True, tier1_speedup=1.35)["next_tier"] == 2
    assert verification_ladder.recommend_tier(change_kind="megakernel", tier0_passed=True, tier1_speedup=1.35, tier2_b16_delta_pct=-2.0, beats_reference=False)["next_tier"] == 1
    assert verification_ladder.recommend_tier(change_kind="megakernel", tier0_passed=True, tier1_speedup=1.35, tier2_b16_delta_pct=-9.5, beats_reference=True)["next_tier"] == 3


def test_midstate_oracle_parser_and_verdict():
    """Independent Mid-State Oracle evaluates bit-exactness, graph determinism, speedup, and MBU%."""
    import tempfile

    log = "\n".join([
        "noise line",
        "[FORGE_ORACLE] " + json.dumps({
            "name": "m5_hc_fused_r96",
            "op_family": "hc_megakernel",
            "baseline_us": 24.0,
            "candidate_us": 10.0,
            "bytes_moved": 12_000_000,
            "max_abs_diff": 0.0,
            "rel_l2_diff": 0.0,
            "bit_exact": True,
            "graph_eq": True,
            "replay_self_eq": True,
        }),
    ])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mock_oracle.json"
        p.write_text(json.dumps({"rc": 0, "report": log}))
        verdict = midstate_oracle.parse_gpu_test_artifact(p, candidate_id="m5_test")
    assert verdict.passed is True
    assert verdict.geomean_speedup >= 2.39
    assert verdict.mean_mbu_pct > 20.0

    # Non-deterministic CUDA graph replay must fail the oracle immediately
    bad_checks = [
        midstate_oracle.MidStateCheck(
            name="bad_graph",
            op_family="dense_fp8",
            baseline_us=20.0,
            candidate_us=10.0,
            bytes_moved=4_000_000,
            max_abs_diff=0.0,
            rel_l2_diff=0.0,
            bit_exact=True,
            graph_eq=False,
            replay_self_eq=True,
        )
    ]
    bad_verdict = midstate_oracle.evaluate_midstates("bad_test", bad_checks)
    assert bad_verdict.passed is False


def test_forge_fusion_graph_and_dry_run_cycle():
    """CUPTI fusion graph discovers real b=16 bottlenecks and dry-run autonomous cycle builds a complete brief."""
    fg = forge_megakernel.build_fusion_graph(setting_name="neon-tp4-v5")
    assert fg["total_recoverable_ms_b16"] >= 2.0
    assert fg["total_calls_eliminable"] >= 200
    assert len(fg["proposals"]) >= 2

    top_id = fg["proposals"][0]["proposal_id"]
    rec = autonomous_forge.run_autonomous_cycle(top_id, dry_run=True)
    assert rec["status"] == "dry_run_ready"
    brief_path = Path(autonomous_forge.ROOT) / rec["brief_path"]
    assert brief_path.is_file()
    txt = brief_path.read_text()
    assert "Speed-of-Light Roofline" in txt
    assert "[FORGE_ORACLE]" in txt


def test_dynamic_hf_config_and_milestone_synthesizer():
    """Arc auto-synthesizes distinct M1..M10 progressive milestones and v0.5 rooflines for arbitrary new models & GPUs."""
    # Register an unseen model purely from an arbitrary HuggingFace config.json dict
    spec = roofline.register_model_from_hf(
        "test-org/TinyDense-8B-BF16",
        {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "torch_dtype": "bfloat16",
        },
    )
    assert spec.moe_routed_experts == 0
    assert spec.attention_kind == "gqa"
    assert spec.hc_mult == 1

    # Compare synthesized M1..M10 plans across 3 completely different architectures & hardware backends
    ms_ds = forge_megakernel.synthesize_milestones("deepseek-ai/DeepSeek-V4.1-Flash", "H200", max_gpus=4, env={"RESIN_M_PDL": "1", "RESIN_M_FUSED_ALIGN": "1", "RESIN_M_MASK_TO_LENGTH": "1"})
    ms_qwen = forge_megakernel.synthesize_milestones("Qwen/Qwen3-235B-A22B-FP8", "B200", max_gpus=8)
    ms_llama = forge_megakernel.synthesize_milestones("meta-llama/Llama-3.3-70B-Instruct", "MI300X", max_gpus=4)

    assert len(ms_ds) == len(ms_qwen) == len(ms_llama) == 10
    assert any("HC" in m["name"] and "Sinkhorn" in m["name"] for m in ms_ds)
    assert not any("Sinkhorn" in m["name"] for m in ms_qwen)
    assert any("GQA" in m["name"] for m in ms_qwen)
    assert any("ROCm" in m["name"] for m in ms_llama)
    assert any("Dense GEMM" in m["name"] for m in ms_llama)
    assert ms_ds[0]["done"] is True and ms_ds[3]["done"] is True


def test_cupti_anomaly_engine_and_oracle_feedback():
    """Generic CUPTI anomaly detectors discover overlap inflation, batch dispatch cliffs, dominant scaling, and collective skew without hardcoding."""
    fg = forge_megakernel.build_fusion_graph(setting_name="neon-tp4-v7")
    kinds = {a["kind"] for a in (fg.get("anomalies") or [])}
    assert "overlap_contention_inflation" in kinds
    assert "batch_dispatch_cliff" in kinds
    assert "dominant_superlinear_kernel" in kinds
    assert "collective_skew_vs_fabric" in kinds
    # Oracle feedback must load prior verdicts and expose falsified dead-ends on proposals
    ol = fg.get("oracle_lessons_summary") or {}
    assert ol.get("verdicts_scanned", 0) >= 2
    assert ol.get("falsified_dead_ends", 0) >= 5
    # Verify proposals do NOT hardcode disproven flags in config_patch
    for p in fg["proposals"]:
        assert p.get("config_patch") == {}


def test_model_registration_and_kernel_factory_flow():
    """Pre-registered and custom HF models resolve cleanly, and Kernel Factory contribution state is well-formed."""
    sp = roofline.ensure_model_registered("openai/gpt-oss-20b")
    assert sp.num_layers == 24 and sp.moe_routed_experts == 32
    sp2 = roofline.ensure_model_registered("Qwen/Qwen3-30B-A3B-Instruct")
    assert sp2.moe_routed_experts == 128 and sp2.attention_kind == "gqa"
    kf = autonomous_forge.list_kernel_factory()
    assert isinstance(kf, list)
    ol = forge_megakernel.extract_oracle_lessons()
    win_keys = [(w["op_family"], w["name"]) for w in ol["confirmed_winners"]]
    assert len(win_keys) == len(set(win_keys)), "Oracle confirmed winners must be deduplicated"


def test_autonomous_outer_loop_and_setting_synthesis():
    """Outer autonomous loop, env-flag extraction, per-check Oracle selection, and next-setting synthesis work end-to-end."""
    import tempfile

    diff_sample = """+++ b/k1_sparse_mla.py
+    prefetch = os.environ.get("RESIN_M_K1_PREFETCH", "0") == "1"
+    warps = int(os.environ.get("RESIN_M_K1_PREFETCH_WARPS", "8"))
"""
    flags = autonomous_forge.extract_env_flags_from_diff(diff_sample)
    assert flags == {"RESIN_M_K1_PREFETCH": "1"}

    verdict = {
        "checks": [
            {"name": "bad_w4", "accuracy_ok": True, "determinism_ok": True, "speedup": 0.53, "baseline_us": 53.5, "candidate_us": 101.0},
            {"name": "win_w8", "accuracy_ok": True, "determinism_ok": True, "speedup": 1.052, "baseline_us": 53.58, "candidate_us": 50.93},
        ]
    }
    wins = autonomous_forge.select_winning_oracle_checks(verdict)
    assert len(wins) == 1 and wins[0]["name"] == "win_w8"

    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "mock_model.json"
        cfg.write_text(json.dumps({"settings": {"neon-tp4-v8": {"env": {"RESIN_M_K1_VEC32": "1"}}}}))
        syn = autonomous_forge.synthesize_next_setting(
            "neon-tp4-v8",
            {"RESIN_M_K1_PREFETCH": "1"},
            cycle_id="cyc_test",
            summary="win_w8 1.052x",
            config_path=cfg,
            commit=False,
        )
        assert syn["next_setting"] == "neon-tp4-v9"
        saved = json.loads(cfg.read_text())
        assert saved["settings"]["neon-tp4-v9"]["env"]["RESIN_M_K1_PREFETCH"] == "1"

    loop_rec = autonomous_forge.run_autonomous_loop(setting_name="neon-tp4-v8", max_rounds=2, dry_run=True)
    assert loop_rec["status"] == "completed"
    assert len(loop_rec["rounds"]) == 2
    assert loop_rec["rounds"][0]["proposal_id"] != loop_rec["rounds"][1]["proposal_id"]
