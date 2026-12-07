"""Tests for Arc Neon's Tier 0.5 Formal Proof Gate (Z3 SMT + Lean 4 + GDN/KV Oracle)
and Autonomous Production Cache, Cost-Basis & Overload Governor.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from arc import app_api, cache_governor, formal_verify, neon_diag, verification_ladder


def test_formal_verify_z3_and_gdn_runtime_suite():
    """All 7 Z3 SMT theorems prove UNSAT, 2/2 PyTorch GDN/KV checks pass 0-ULP, and 6/6 corruption canaries catch bugs."""
    res = formal_verify.run_formal_verification_suite()
    assert res["passed"] is True
    assert res["verdict"] == "PROVEN"
    assert res["lean_spec"]["present"] is True
    assert res["lean_spec"]["theorems"] >= 6
    s = res["summary"]
    assert s["smt_theorems_proven"] == 7 and s["smt_theorems_total"] == 7
    assert s["runtime_checks_proven"] == 2 and s["runtime_checks_total"] == 2
    assert s["canaries_caught"] == 6 and s["canaries_total"] == 6


def test_verification_ladder_enforces_tier05_on_cache_and_gdn():
    """Cache, tiered memory, GDN recurrent checkpointing, and specdec changes MUST clear Tier 0.5 before GPU execution."""
    for kind, scope in [
        ("tiered_cache", "rank-sharded host_tier KV offload"),
        ("kernel", "GDN recurrent state checkpointing"),
        ("specdec", "MTP-2 verify rollback"),
    ]:
        rec = verification_ladder.recommend_tier(change_kind=kind, scope_text=scope, tier0_passed=True, tier05_passed=False)
        assert rec["next_tier"] == 0.5
        rec_after = verification_ladder.recommend_tier(change_kind=kind, scope_text=scope, tier0_passed=True, tier05_passed=True)
        assert rec_after["next_tier"] in (1, 2)


def test_cache_governor_all_production_regimes():
    """Governor accurately distinguishes hysteresis, GDN checkpointing, TP tiered cache, auto-tiering, skew rebalance & overload."""
    # 1. Hysteresis holds on single transient window
    r_hold = cache_governor.evaluate_window({"kv_slab_use": 0.99, "evictions": 500, "sustained_windows": 1}, min_hysteresis_windows=2)
    assert r_hold["decision"]["action"] == "OBSERVING_HYSTERESIS"

    # 2. Hybrid GDN model with 0% cache hit -> verified GDN checkpointing
    r_gdn = cache_governor.evaluate_window({
        "model": "Qwen/Qwen4-35B-A3B-FP8", "gpu": "H200", "gpus": 1, "arch_class": "hybrid_gdn_qsa",
        "cache_hit_rate": 0.0, "target_hit_rate": 0.466, "prefill_gpu_share": 0.231,
        "total_tput_per_gpu": 8654.0, "sustained_windows": 3,
    })
    assert r_gdn["decision"]["action"] == "ENABLE_VERIFIED_GDN_STATE_CHECKPOINTING"
    assert "GDNRecurrentAlignment" in r_gdn["decision"]["formal_gates_required"]
    assert r_gdn["cost_basis"]["projected_cost_reduction_pct"] > 5.0

    # 3. TP4 thrashing blocked by tp_blocks_host_tier -> Forge engineering brief instead of silent resignation
    r_tp = cache_governor.evaluate_window({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash", "gpu": "H200", "gpus": 4, "arch_class": "mla_swa",
        "topology": {"attn_tp": 4, "attn_dp": 1, "ep": 4},
        "kv_slab_use": 0.985, "evictions": 1708, "cache_hit_rate": 0.9505, "target_hit_rate": 0.9738,
        "prefill_gpu_share": 0.308, "total_tput_per_gpu": 24417.0, "host_tier_enabled": False,
        "runtime_blockers": ["tp_blocks_host_tier"], "sustained_windows": 4,
    })
    assert r_tp["decision"]["action"] == "BUILD_SHARDED_TP_TIERED_CACHE"
    assert r_tp["decision"]["forge_proposal_id"] == "forge_m11_tiered_kv_host_offload_tp4"
    assert "NoWriteDuringDMA" in r_tp["decision"]["formal_gates_required"]
    assert r_tp["cost_basis"]["wasted_gpu_usd_per_h"] > 1.0

    # 4. Single-rank/DP thrashing with free host DRAM -> auto-enable tiered cache
    r_auto = cache_governor.evaluate_window({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash", "gpu": "H200", "gpus": 4,
        "kv_slab_use": 0.96, "evictions": 800, "cache_hit_rate": 0.91, "target_hit_rate": 0.974,
        "prefill_gpu_share": 0.35, "total_tput_per_gpu": 20000.0, "host_tier_enabled": False,
        "host_dram_gb_avail": 256.0, "runtime_blockers": [], "sustained_windows": 3,
    })
    assert r_auto["decision"]["action"] == "AUTO_ENABLE_TIERED_CACHE"
    assert r_auto["decision"]["runtime_policy"]["prefix_cache_storage_gb"] >= 32

    # 5. Multi-replica prefix scatter -> prefix-affinity load balancing
    r_skew = cache_governor.evaluate_window({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash", "gpu": "H200", "gpus": 4,
        "kv_slab_use": 0.65, "evictions": 0, "cache_hit_rate": 0.72, "target_hit_rate": 0.96,
        "prefill_gpu_share": 0.30, "total_tput_per_gpu": 18000.0,
        "replica_count": 4, "replica_hit_skew": 0.22, "sustained_windows": 3,
    })
    assert r_skew["decision"]["action"] == "REBALANCE_PREFIX_AFFINITY"
    assert r_skew["decision"]["runtime_policy"]["routing_strategy"] == "consistent_hash_prefix_affinity"

    # 6. Sustained overload even with tiered caching saturated -> alert & scale-out + shedding
    r_ov = cache_governor.evaluate_window({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash", "gpu": "H200", "gpus": 4,
        "kv_slab_use": 0.99, "evictions": 3500, "host_tier_enabled": True, "host_tier_saturation": 0.96,
        "p90_ttft_s": 2.4, "ttft_slo_s": 0.8, "queue_depth": 7.0, "replica_count": 2, "sustained_windows": 3,
    })
    assert r_ov["decision"]["action"] == "ALERT_OVERLOAD_AND_SCALE_OUT"
    assert r_ov["decision"]["runtime_policy"]["recommended_replicas"] > 2
    assert r_ov["decision"]["runtime_policy"]["shed_http_status"] == 429


def test_neon_diag_refuses_passive_tp_host_tier_block():
    """audit_cache_slabs flags tp_host_tier_architecture_gap + formal_gate_required instead of passively shrugging."""
    res = neon_diag.audit_cache_slabs(
        slabs={"capacity_slabs": 16035, "swa_peak_slabs": 3000, "kv_peak_slabs": 12800, "swa_share_of_pool": 0.19, "evictions": 1708},
        engine_cfg={"chunk": 4096, "gmu": 0.93, "topology": {"attn_tp": 4}},
        point={"cache_hit_rate": 0.9505},
        ref_point={"cache_hit_rate": 0.9738},
        kb_signals={"tp_blocks_host_tier": {"id": "neon-tp4-host-tier-tp-constraint", "claim": "blocked"}},
    )
    assert res is not None
    assert res["code"] == "tp_host_tier_architecture_gap"
    assert res["formal_gate_required"] is True
    assert "NoWriteDuringDMA" in res["formal_theorems"]


def test_api_governor_and_formal_endpoints():
    """Live FastAPI /app/governor/status, /app/formal/status, and /app/formal/verify return valid PROVEN certificates."""
    client = TestClient(app_api.app)
    r1 = client.get("/app/governor/status")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["formal_verification"]["verdict"] == "PROVEN"
    assert len(d1["assessments"]) >= 1

    r2 = client.post("/app/formal/verify")
    assert r2.status_code == 200
    assert r2.json()["verdict"] == "PROVEN"

    r3 = client.get("/app/roadmap")
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["release"] == "v1.0"
    assert len(d3["shipped_v1"]) >= 5
    assert len(d3["todos"]) >= 6


def test_collective_smt_static_scanner_and_reordering_oracle():
    """All 5 collective/reordering Z3 proofs prove UNSAT, 0-ULP 32-schedule oracle passes, and 8/8 canaries catch bugs."""
    from arc import collective_verify

    res = collective_verify.run_collective_verification_suite()
    assert res["passed"] is True
    assert res["verdict"] == "PROVEN"
    assert res["lean_spec"]["present"] is True
    assert res["lean_spec"]["theorems"] >= 5
    s = res["summary"]
    assert s["smt_theorems_proven"] == 5 and s["smt_theorems_total"] == 5
    assert s["scanner_checks_proven"] == 1
    assert s["reordering_checks_proven"] == 1
    assert s["canaries_caught"] == 8 and s["canaries_total"] == 8
    assert res["tensorlean_hook"]["eligible"] is True
    assert res["tensorlean_hook"]["serving_overhead_pct"] == 0.0

    # Combined formal_verify suite reports 12/12 UNSAT and 14/14 canaries
    full = formal_verify.run_formal_verification_suite()
    assert full["passed"] is True
    cs = full["combined_summary"]
    assert cs["smt_theorems_proven"] == 12 and cs["smt_theorems_total"] == 12
    assert cs["canaries_caught"] == 14 and cs["canaries_total"] == 14

    # Verification ladder enforces Tier 0.5 on collective/reordering scopes & queues async Tier 2.5 TensorLean
    rec_coll = verification_ladder.recommend_tier(
        change_kind="collective", scope_text="tp4 nvlink allreduce", tier0_passed=True, tier05_passed=False
    )
    assert rec_coll["next_tier"] == 0.5
    rec_t2 = verification_ladder.recommend_tier(
        change_kind="collective", scope_text="tp4 nvlink allreduce", tier0_passed=True, tier05_passed=True, tier1_speedup=1.12
    )
    assert rec_t2["next_tier"] == 2
    assert rec_t2["async_tier25"]["eligible"] is True


def test_api_governor_controls_simulate_and_ptx_scanner():
    """Interactive /app/governor/policy, /app/governor/simulate, /app/formal/collective, and /app/formal/scan work live."""
    client = TestClient(app_api.app)

    r_coll = client.get("/app/formal/collective")
    assert r_coll.status_code == 200
    assert r_coll.json()["verdict"] == "PROVEN"

    r_bad = client.post("/app/formal/scan", json={
        "filename": "bad_kernel.cu",
        "source": "void nvlink_peer(float* peer_out, float x) { atomicAdd(peer_out, x); asm(\"st.release.gpu.u32\"); }",
    })
    assert r_bad.status_code == 200
    db = r_bad.json()
    assert db["passed"] is False
    rules = {f["rule"] for f in db["findings"]}
    assert "BAN_UNGUARDED_FP_ATOMIC" in rules
    assert "REQUIRE_SYS_SCOPE_ON_NVLINK" in rules

    r_clean = client.post("/app/formal/scan", json={
        "filename": "clean_sys.cu",
        "source": "void peer_ar(uint32_t* peer_ping_pong) { asm(\"st.release.sys.global.u32\"); __syncthreads(); }",
    })
    assert r_clean.status_code == 200
    assert r_clean.json()["passed"] is True

    r_pol = client.post("/app/governor/policy", json={
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "patch": {"mode": "auto_actuate", "hysteresis_windows": 2, "ttft_slo_ms": 750, "tiered_kv_offload": True},
    })
    assert r_pol.status_code == 200
    dp = r_pol.json()
    assert dp["formal_gate_verdict"] == "PROVEN"
    assert dp["policy"]["ttft_slo_ms"] == 750
    assert dp["policy"]["last_cert_sha256"]

    r_sim = client.post("/app/governor/simulate", json={"scenario": "multi_replica_skew"})
    assert r_sim.status_code == 200
    ds = r_sim.json()
    assert ds["simulated"] is True
    assert ds["decision"]["action"] == "REBALANCE_PREFIX_AFFINITY"
