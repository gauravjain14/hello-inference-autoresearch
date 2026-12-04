"""Unit tests for the deployment planner (arc/planner): model parsing, the hardware catalog, the cost model's physics,
the search, the explanations, calibration plumbing, POST /v1/plan's shape, and no GPU cap in the product.

CPU only and offline (bundled config fixtures, the saved calibration).

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_planner.py
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from arc.planner import calibrate, cost, explain, hardware, model, search, workload
from arc.planner.config import Config, Side

DSV41 = "DeepSeek-V4.1-Flash"


@pytest.fixture(scope="module")
def dsv41():
    return model.from_fixture(DSV41)


@pytest.fixture(scope="module")
def coeffs():
    return calibrate.load()


# ---- model ---------------------------------------------------------------------------------------------------------
def test_gpt_oss_parses_as_moe_with_mxfp4_experts():
    m = model.from_fixture("gpt-oss-20b")
    assert m.is_moe and m.moe.experts == 32 and m.moe.active == 4
    assert m.precision["experts"] == "mxfp4" and m.precision["dense"] == "bf16"
    assert 3.4e9 < m.active_params < 3.8e9
    assert m.attention.kv_bytes_per_token == 24_576
    assert m.max_context == 131_072 and m.dequant == "mature"


def test_qwen3_is_dense_gqa():
    m = model.from_fixture("Qwen3-8B")
    assert not m.is_moe and m.attention.kind == "gqa"
    assert m.attention.kv_bytes_per_token == 147_456  # 36 layers x 8 KV heads x 128 x 2 (K, V) x 2 bytes


def test_dsv41_single_kv_head_replicates_under_tp(dsv41):
    assert dsv41.is_moe and dsv41.moe.experts == 384
    assert dsv41.attention.replicated_under_tp
    assert dsv41.host_bytes > 1e11  # host-resident tables
    assert dsv41.drafter and dsv41.drafter.acceptance > 1


# ---- hardware ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["H100", "H200", "B200", "B300", "GB200-NVL72", "GB300-NVL72", "MI300X", "MI355X"])
def test_catalog_entry_is_complete(name):
    a = hardware.get(name)
    assert a.hbm_gb > 0 and a.hbm_tbs > 0 and a.tflops["bf16"] > 0 and a.tflops["fp8"] > 0
    assert a.domain >= 8 and a.scaleup_gbs > 0 and a.scaleout_gbs > 0 and a.host_gb > 0 and a.host_link_gbs > 0
    assert a.usd_per_h > 0 and a.price_source and a.max_gpus >= a.domain


def test_nvl72_domain_and_aliases():
    assert hardware.get("GB300").name == "GB300-NVL72" and hardware.get("gb200").domain == 72
    with pytest.raises(KeyError):
        hardware.get("TPU")


def test_fp4_is_native_only_where_tensor_cores_take_it():
    assert not cost.native("fp4", hardware.get("H200")) and cost.native("fp4", hardware.get("B300"))
    assert cost.native("fp8", hardware.get("MI300X")) and not cost.native("mxfp4", hardware.get("MI300X"))


# ---- cost model physics --------------------------------------------------------------------------------------------
def test_decode_step_grows_with_batch_and_shrinks_with_bandwidth(dsv41, coeffs):
    hw = hardware.get("B300")
    side = Side(tp=4, ep=4, dp_attention=True)
    cfg = Config(gpu="B300", decode=side)
    small = cost.decode_step(dsv41, hw, side, cfg, 4, 100_000, coeffs)
    big = cost.decode_step(dsv41, hw, side, cfg, 256, 100_000, coeffs)
    assert big.total_ms > small.total_ms
    fast = hardware.Accelerator(**{**vars(hw), "hbm_tbs": hw.hbm_tbs * 2})
    assert cost.decode_step(dsv41, fast, side, cfg, 4, 100_000, coeffs).weights_ms < small.weights_ms


def test_dp_attention_holds_more_sessions_than_tp_for_one_kv_head(dsv41, coeffs):
    hw = hardware.get("B300")
    tp = Side(tp=4, ep=4)
    dp = Side(tp=4, ep=4, dp_attention=True)
    m_tp = cost.memory(dsv41, hw, tp, Config(gpu="B300", decode=tp), 150_000, coeffs)
    m_dp = cost.memory(dsv41, hw, dp, Config(gpu="B300", decode=dp), 150_000, coeffs)
    assert m_dp.kv_seqs_at_ctx > 2 * m_tp.kv_seqs_at_ctx


def test_dequant_penalty_applies_only_without_a_mature_kernel(coeffs):
    h200 = hardware.get("H200")
    if coeffs.emulated_x.get("hopper", 1.0) <= 1.0:
        pytest.skip("fit has no dequant penalty")
    assert coeffs.weight_bw(h200, "fp4", "fallback") < coeffs.weight_bw(h200, "fp4", "mature")
    assert coeffs.weight_bw(h200, "fp8", "fallback") == coeffs.weight_bw(h200, "fp8", "mature")


def test_more_sessions_than_kv_holds_collapses_the_prefix_cache(dsv41, coeffs):
    cfg = Config(gpu="H200", decode=Side(tp=4), host_tables=True)
    hw = hardware.get("H200")
    healthy = cost.operating_point(dsv41, hw, cfg, workload.AGENTX, 16, coeffs, "vllm")
    thrash = cost.operating_point(dsv41, hw, cfg, workload.AGENTX, 512, coeffs, "vllm")
    assert healthy.kv_ok and not thrash.kv_ok and thrash.tput_per_gpu < healthy.tput_per_gpu


# ---- workload --------------------------------------------------------------------------------------------------------
def test_workload_is_clipped_to_the_context_window():
    w, clipped = workload.clip(workload.AGENTX, 131_072)
    assert clipped and all(s.isl + s.osl <= 131_072 for s in w.shapes.values())
    _, same = workload.clip(workload.AGENTX, 1_000_000)
    assert not same


# ---- search ----------------------------------------------------------------------------------------------------------
def test_search_reaches_a_full_rack_and_every_candidate_fits(dsv41, coeffs):
    hw = hardware.get("GB300-NVL72")
    cands = search.candidates(dsv41, hw, coeffs)
    assert max(c.gpus for c in cands) == 72  # no product cap: up to the rack
    assert any(c.prefill for c in cands) and any(c.afd for c in cands) and any(c.decode.dp_attention for c in cands)
    for c in cands[::25]:
        assert cost.memory(dsv41, hw, c.decode, c, 150_000, coeffs).fits


def test_exact_gpu_count_is_respected(dsv41, coeffs):
    assert {c.gpus for c in search.candidates(dsv41, hardware.get("B300"), coeffs, gpus=4)} == {4}


def test_recommendations_meet_the_slo_and_explain_themselves(dsv41, coeffs):
    slo = {"ttft_s": 3.0, "intvty": 50.0}
    p = search.recommend(dsv41, [hardware.get("B300")], workload.AGENTX, coeffs, slo, max_gpus=16)
    roles = {r["role"] for r in p.recommendations}
    assert roles == {"best latency", "best throughput", "best cost", "default for the SLO"}
    for r in p.recommendations:
        assert r["ttft_p90_s"] <= slo["ttft_s"] and r["intvty_p90"] >= slo["intvty"]
        text = " ".join(r["why"])
        assert "Decode is bound by" in text and "Memory:" in text
    assert p.frontier and p.frontier[0]["points"]


def test_no_layout_fits_says_what_would(dsv41, coeffs):
    p = search.recommend(dsv41, [hardware.get("H100")], workload.AGENTX, coeffs, gpus=1)
    assert not p.recommendations and "smallest H100 deployment" in p.notes[0]


def test_tradeoffs_name_the_host_link_for_a_host_kv_tier(dsv41, coeffs):
    hw = hardware.get("B300")
    cfg = Config(gpu="B300", decode=Side(tp=2, ep=2, dp_attention=True), host_kv=True)
    pt = cost.operating_point(dsv41, hw, cfg, workload.AGENTX, 64, coeffs)
    t = " ".join(explain.tradeoffs(dsv41, hw, cfg, pt, "vllm", None))
    assert "host link" in t and "Data-parallel attention" in t


# ---- calibration -----------------------------------------------------------------------------------------------------
def test_residuals_vanish_on_points_the_model_itself_generated(coeffs):
    """Synthetic check of the fitting plumbing: observations predicted by known coefficients fit with zero error."""
    x = np.array(calibrate.X0, dtype=float)
    c = calibrate.coeffs_from(x)
    if not calibrate.INFX.exists():
        pytest.skip("InferenceX data not present in this checkout (data/ is not in git)")
    base = [o for o in calibrate.infx_observations() if o.healthy][:6]
    if not base:
        pytest.skip("InferenceX data not present")
    synth = []
    for o in base:
        p = calibrate.predict(o, c)
        synth.append(calibrate.Obs(**{**vars(o), "intvty_p90": p.intvty_p90, "ttft_p90": p.ttft_p90_s,
                                      "tpot_ms": p.tpot_ms, "tput_per_gpu": p.tput_per_gpu, "kv_usage": None}))
    assert np.allclose(calibrate.residuals(x, synth), 0.0, atol=1e-9)
    x2 = x.copy()
    x2[calibrate.PARAMS.index("step_overhead_ms")] *= 2
    assert np.abs(calibrate.residuals(x2, synth)).max() > 0.01


def test_saved_fit_reports_every_point_with_errors():
    d = calibrate.saved()
    assert d and d["points"]
    r = d["points"][0]
    for k in ("tpot_ms", "intvty", "ttft", "tput_per_gpu"):
        assert len(r[k]) == 3  # measured, predicted, error %
    assert any(not r["healthy"] for r in d["points"])  # collapsed points are listed, not dropped


# ---- POST /v1/plan ---------------------------------------------------------------------------------------------------
CANDIDATE_KEYS = {"id", "label", "gpus", "pd_ratio", "af_ratio", "pools", "kv", "memory_per_gpu", "curve", "at_slo",
                  "meets_slo", "binding", "why", "tradeoffs", "extrapolated"}


def test_plan_endpoint_matches_the_app_contract():
    from fastapi.testclient import TestClient

    from arc.launcher import app
    cl = TestClient(app)
    assert "/v1/plan" in cl.get("/openapi.json").json()["paths"]
    r = cl.post("/v1/plan", json={"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "B300", "count": 8},
                                  "workload": {"kind": "agentx", "mode": "fast", "conc": [8]},
                                  "slo": {"p90_intvty": 50, "p90_ttft": 2.0}})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["plan_version"] == "1" and j["mock"] is False
    assert j["hardware"]["domain_size"] == 8 and j["slo"] == {"p90_intvty": 50, "p90_ttft": 2.0}
    ids = {c["id"] for c in j["candidates"]}
    assert set(j["picks"]) == {"latency", "throughput", "cost", "slo"}
    assert all(v in ids for v in j["picks"].values() if v)
    for c in j["candidates"]:
        assert CANDIDATE_KEYS <= set(c) and c["gpus"] == 8
        assert len(c["curve"]) > 3 and {"conc", "p90_intvty", "tput_per_gpu", "p90_ttft", "usd_per_mtok"} <= set(
            c["curve"][0])
        assert sum(p["gpus"] for p in c["pools"]) == c["gpus"]
        assert c["kv"]["tiers"][0]["tier"] == "hbm" and c["kv"]["tiers"][0]["gb"] > 0
        assert isinstance(c["why"], str) and c["binding"][0]["phase"] == "decode"
    cal = j["calibration"]
    assert cal["rows"] and cal["mape_tput_pct"] is not None
    row = cal["rows"][0]
    assert {"measured", "predicted", "err_tput_pct", "err_intvty_pct", "label", "conc"} <= set(row)


def test_every_pick_is_among_the_candidates_when_the_planner_chooses_the_count():
    from arc.planner import api
    j = api.plan(api.PlanRequest(model="deepseek-ai/DeepSeek-V4.1-Flash", hardware={"gpu": "H200"}))
    ids = {c["id"] for c in j["candidates"]}
    assert len(j["candidates"]) <= api.MAX_CANDIDATES
    assert all(v in ids for v in j["picks"].values() if v)


def test_plan_for_an_unknown_gpu_is_a_422():
    from fastapi.testclient import TestClient

    from arc.launcher import app
    r = TestClient(app).post("/v1/plan", json={"model": "openai/gpt-oss-20b", "hardware": {"gpu": "TPU"}})
    assert r.status_code == 422


# ---- no GPU cap in the product ---------------------------------------------------------------------------------------
def test_spec_allows_a_full_rack_and_refuses_only_beyond_the_hardware():
    from pydantic import ValidationError

    from arc.spec import RunSpec
    s = RunSpec.model_validate({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "GB300", "count": 72},
                                "slo": {"p90_intvty": 50},
                                "deployment": {"candidate": "x", "gpus": 72, "pools": [{"role": "decode", "gpus": 72}]}})
    assert s.hardware.gpu == "GB300-NVL72" and s.slo.p90_intvty == 50 and s.deployment.gpus == 72
    assert RunSpec.model_validate({"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 8}})
    with pytest.raises(ValidationError):
        RunSpec.model_validate({"model": "openai/gpt-oss-20b", "hardware": {"gpu": "GB300", "count": 73}})


def test_operator_limit_queues_instead_of_refusing(tmp_path, monkeypatch):
    from arc import gpu_lease, lease_low
    op = tmp_path / "operator.json"
    monkeypatch.setattr(gpu_lease, "OPERATOR", op)
    op.write_text(json.dumps({"gpu_cap": 3}))
    assert gpu_lease.cap() == 3
    assert lease_low.wait_state(8)["exceeds_operator"]
    op.write_text(json.dumps({"gpu_cap": 16}))
    assert not lease_low.wait_state(8)["exceeds_operator"]


def test_preview_says_it_will_queue_not_refuse():
    from fastapi.testclient import TestClient

    from arc.launcher import app
    r = TestClient(app).post("/v1/preview", json={"model": "openai/gpt-oss-20b", "dry_run": True,
                                                  "hardware": {"gpu": "H200", "count": 64}})
    assert r.status_code == 200
    q = r.json()["queue"]
    assert q["operator_queue_limit"] >= 1
    if 64 > q["operator_queue_limit"]:
        assert q["queues"] and "queue" in q["reasons"][0]
    assert "cap." not in r.json()["feasibility"].get("verdict", "")


def test_weights_come_from_the_checkpoint_not_the_configs_recipe():
    """Inkling-2-Mini (modelopt NVFP4: experts packed FP4 in U8 plus FP8): the plan sized it at 48.9 GB with BF16
    experts; the checkpoint holds 20.2 GB. The safetensors headers decide (arc/planner/model.checkpoint_groups)."""
    from arc.planner import model as M
    m = M.from_fixture("Inkling-2-Mini")
    assert m.weights_source == "checkpoint" and m.precision["experts"] == "fp4"
    assert abs(m.weight_bytes / 1e9 - 20.16) < 0.2
    import json
    f = json.loads((M.FIXTURES / "Inkling-2-Mini.json").read_text())
    alone = M.from_config(f["repo"], f["config"])  # no checkpoint at all: the config's NVFP4 recipe, not BF16
    assert alone.precision["experts"] == "nvfp4" and alone.weight_bytes < 25e9
    bad = dict(f["config"], quantization_config=None)  # a config that hides its quantization: the size guard holds
    g = M.from_config(f["repo"], bad, f["weights_bytes"])
    assert g.weight_bytes <= f["weights_bytes"] * 1.01 and g.weights_source == "checkpoint size"
    for name in ("gpt-oss-20b", "Qwen3-8B", "DeepSeek-V4.1-Flash"):  # unchanged where the recipe was right
        assert M.from_fixture(name).weights_source == "config"


def test_a_fixed_workload_with_no_think_time_plans():
    """Fixed ISL/OSL has no think time between requests: the operating point's first guess must not divide by it."""
    from arc.planner import api
    for name in ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Qwen/Qwen3-8B"):
        p = api.plan(api.PlanRequest(model=name, hardware={"gpu": "H100", "count": 1},
                                     workload={"kind": "fixed", "isl": 1024, "osl": 256, "conc": [1, 8]}, slo={}))
        assert p["candidates"], name
        assert all(pt["qps"] > 0 for c in p["candidates"] for pt in c.get("curve") or [] if "qps" in pt), name


def test_a_real_run_above_the_operators_gpus_is_refused_in_plain_words(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from arc import gpu_lease, runs
    from arc.launcher import app
    op = tmp_path / "operator.json"
    op.write_text(json.dumps({"gpu_cap": 6}))
    monkeypatch.setattr(gpu_lease, "OPERATOR", op)
    made = []
    monkeypatch.setattr(runs, "create", lambda spec: made.append(spec) or "never")
    c, words = TestClient(app), "It needs 12 GPUs, and the operator runs at most 6 at a time. Choose 6 or fewer."
    spec = {"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 12}}
    p = c.post("/v1/preview", json=spec)
    assert p.status_code == 200 and p.json()["would_refuse"] and p.json()["refusal"] == words
    for start in ("/v1/runs", "/runs"):
        r = c.post(start, json=spec)
        assert r.status_code == 422 and r.json()["detail"] == words and not made  # nothing was created
    dry = c.post("/v1/preview", json={**spec, "dry_run": True}).json()
    assert dry["refusal"] is None and dry["would_refuse"] == (not dry["feasibility"].get("fits"))
    small = c.post("/v1/preview", json={**spec, "hardware": {"gpu": "H200", "count": 6}}).json()
    assert small["refusal"] is None and small["would_refuse"] == (not small["feasibility"].get("fits"))


def test_inklings_cache_counts_only_its_global_layer_visits():
    """Inkling 2: 20 of 24 layers keep the last 1,024 tokens; layers 6-17 run three times and each visit keeps its own cache
    (resin/models/inkling2/config.py layer_order). 8 global visits x 8 KV heads x 128 x 2 (K, V) x 2 bytes per token."""
    from arc.planner import model as M
    a = M.from_fixture("Inkling-2-Mini").attention
    assert a.kv_bytes_per_token == 8 * 2 * 8 * 128 * 2 == 32768
    assert a.kv_fixed_per_seq == 40 * 1024 * 2 * 8 * 128 * 2
    assert "8 global-layer visits" in a.source
