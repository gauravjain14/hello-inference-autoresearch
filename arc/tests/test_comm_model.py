"""The comm-cost model (arc/planner/comm_model.py): per-collective latency + bytes / bandwidth calibrated against profile
B-1's measured comm accounting, skew from the measured routing imbalance, checks on steps it was not fitted to, and the
layouts ranked as predictions with kill conditions.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_comm_model.py
"""
from __future__ import annotations

import pytest

from arc.planner import comm_model as C
from arc.planner import parallelism as P


@pytest.fixture(scope="module")
def d():
    return C.report(measured={}, probe=C.probe_fixture())  # hermetic: no KB read (a test container has none)


def test_the_fit_reproduces_its_points_and_the_prior_says_how_far_off_it_was(d):
    rows = {r["scenario"]: r for r in d["calibration"]["rows"]}
    for k in ("D1", "D2", "D3", "D4"):  # D1 and D3 (512 tokens) were not used for the fit: same messages, other windows
        r = rows[k]
        assert r["calls_per_step"]["predicted"] == 43 and 41.5 <= r["calls_per_step"]["measured"] <= 43
        assert r["transfer_us_per_call"]["fitted"] == pytest.approx(r["transfer_us_per_call"]["measured"], rel=0.02)
        assert r["hidden_ms"]["measured"] < 0.001 and r["hidden_ms"]["assumed"] == 0.0  # no overlap: measured
    assert rows["D4"]["transfer_us_per_call"]["prior"] < 0.8 * rows["D4"]["transfer_us_per_call"]["measured"]
    fit = d["calibration"]["fitted"]
    assert 10 < fit["latency_us"] < 13 and 150 < fit["gbs"] < 330  # below the probe's 322 GB/s: RING_LL in the graph


def test_the_accountings_24_7_gb_s_assumed_one_row_per_user(d):
    """The engine verifies drafts + 1 rows per user: 6 x 32 x 5,120 x 4 bytes at 32 users, not 32 x 5,120 x 4."""
    r = next(r for r in d["calibration"]["rows"] if r["scenario"] == "D4")
    assert r["bytes_per_call"]["predicted_target"] == 6 * 32 * 5120 * 4
    assert r["bytes_per_call"]["accounting_assumed"] == 655_360
    assert r["bus_gbs"]["with_accounting_bytes"] == pytest.approx(24.7, abs=0.1)  # the number in the KB finding
    assert 140 < r["bus_gbs"]["with_engine_bytes"] < 155


def test_skew_is_sigma_times_the_experts_time_measured_at_both_loads(d):
    c = d["calibration"]
    fit = [r for r in c["rows"] if r["used_for_fit"]]
    assert all(0.3 < r["skew_ms"]["sigma"] < 0.4 for r in fit)
    for r in fit:
        assert r["skew_ms"]["predicted"] == pytest.approx(r["skew_ms"]["measured"], rel=0.05)


def test_steps_it_was_not_fitted_to_are_within_five_percent(d):
    steps = d["checks"]["steps"]
    assert {s["users"] for s in steps} == {1, 4, 16}
    assert all(abs(s["error_pct"]) <= 5 for s in steps), steps
    ab = d["checks"]["ab"]
    assert ab["predicted_ratio"]["4"] == pytest.approx(ab["ratio_dp4_over_cp4"]["4"], abs=0.05)  # same-commit A/B


def test_each_layout_has_its_engines_collectives():
    probe = C.probe_fixture()
    cal = C.calibrate(probe=probe)
    by = {lay.key: lay for lay in C.LAYOUTS}
    cp4 = C.collectives(by["cp4-ep4"], 32, cal, probe)
    assert sum(c["count"] for c in cp4 if c["kind"] == "all-reduce") == 43
    assert next(c for c in cp4 if c["site"].endswith("target layers"))["bytes"] == 32 * 6 * 5120 * 4
    dp4 = C.collectives(by["dp4-ep4"], 32, cal, probe)
    assert sum(c["count"] for c in dp4 if c["kind"] == "all-to-all") == 2 * 43  # dispatch + combine per MoE layer
    assert not [c for c in dp4 if c["kind"] == "all-reduce"]
    dp2 = C.collectives(by["dp2-cp2-ep4"], 32, cal, probe)
    assert sum(c["count"] for c in dp2 if c["site"].startswith("copy broadcast")) == 43
    for c in cp4 + dp4 + dp2:
        assert c["ms_per_step"] >= 0 and c["basis"]
    # the combine carries FP32 partials, the dispatch BF16 rows: the combine is the larger
    disp = next(c for c in dp4 if c["site"] == "MoE dispatch, target layers")
    comb = next(c for c in dp4 if c["site"] == "MoE combine, target layers")
    assert comb["bytes"] > disp["bytes"]


def test_a_collective_leaving_the_nvlink_domain_pays_the_network_card():
    r = C.Rate(10.0, 200.0, "x")
    inside, outside = C.call_us("all-to-all", 8, 8e6, r), C.call_us("all-to-all", 8, 8e6, r, across=0.5)
    assert outside["latency_us"] == 40.0 and outside["bandwidth_us"] > 2 * inside["bandwidth_us"]


def test_the_ranking_and_its_predictions(d):
    t32 = next(t for t in d["ranking"] if t["load"] == 32)
    assert t32["rows"][0]["layout"] == "dp4-ep4" and t32["rows"][-1]["layout"] == "cp4-ep4"
    t1 = next(t for t in d["ranking"] if t["load"] == 1)
    cur = next(r for r in t1["rows"] if r["layout"] == "cp4-ep4")
    assert cur["step_ms"] <= 1.1 * t1["rows"][0]["step_ms"]  # one user: within 10% of the best
    t128 = next(t for t in d["ranking"] if t["load"] == 128)
    assert next(r for r in t128["rows"] if r["layout"] == "dp4-ep4")["at_load"]["batch"] == 128
    ids = {p["id"] for p in d["predictions"]}
    assert "layout/dsv41-h200x4/dp4-ep4/decode-32u-100k" in ids and "comm/dsv41-h200x4/cp4-ep4/allreduce-32u" in ids
    for p in d["predictions"]:
        lo, hi = p["band"]
        assert lo < p["predicted"] < hi and p["kill_if"] and p["test"]
    dp = next(p for p in d["predictions"] if p["id"] == "layout/dsv41-h200x4/dp4-ep4/decode-32u-100k")
    assert "drop it" in dp["decisive"] and dp["engine"]["can"]
    assert not next(p for p in d["predictions"] if p["id"].startswith("layout/dsv41-h200x4/cp4-etp4"))["engine"]["can"]


def test_a_prediction_is_held_or_killed():
    p = {"id": "x", "predicted": 30.0, "band": [24.0, 36.0]}
    assert C.check_prediction(p, 31.0)["verdict"] == "held"
    assert C.check_prediction(p, 40.0)["verdict"] == "killed"


def test_a_new_accounting_is_checked_against_the_frozen_fit():
    acc = {"D9": {"scenario": {"kind": "decode", "batch": 32, "prompt_tokens": 100000},
                  "acc": {"collectives": {"ncclAllReduce": {"kind": "all_reduce", "calls_per_step": 43.0,
                                                            "transfer_ms": 1.70, "skew_ms": 3.1}}}}}
    out = C.check_accounting(acc)
    r = next(x for x in out if x["kind"] == "all_reduce")
    assert r["calls_per_step"] == {"predicted": 43, "measured": 43.0}
    assert r["transfer_ms"]["predicted"] == pytest.approx(1.70, rel=0.1)


def test_the_planners_messages_carry_the_comm_model():
    mach = P.MACHINES["h200x4"]
    hw = P.hardware(mach)
    w = P.work("deepseek-ai/DeepSeek-V4.1-Flash")
    r = P.step(w, P.Split(1, 4, 1, 4, 1, cp_copy=True), mach, hw, "decode", 32, 100_000)
    assert r["comm_model_ms"] and all(m["model"]["us"] == pytest.approx(m["model"]["latency_us"] + m["model"]["bandwidth_us"],
                                                                      abs=0.01) for m in r["messages"])
    # calibrated on B-1: 43 all-reduces at 32 users come to the measured 1.67 ms within 10%
    assert r["comm_model_ms"] == pytest.approx(1.669, rel=0.1)


def test_the_plan_phase_ranks_deepseeks_layouts_and_records_the_predictions():
    import inspect

    from arc import orchestrator, stages_app
    src = inspect.getsource(orchestrator.Orchestrator.parallelism)
    assert "comm_model" in src and '"layouts_ranked"' in src and "predictions=comm[\"predictions\"]" in src
    assert "except Exception" in src  # a failure is said in the table, never a reason to stop
    assert "layouts_ranked" in stages_app.KINDS["v0.5"]


def test_without_a_probe_the_model_says_prior_and_asks_for_the_probe(monkeypatch):
    """Production with no message tables for the machine: priors, marked as such, and the ask to run the probe; never
    the test fixture (another day's numbers of another machine)."""
    from arc import kb
    monkeypatch.setattr(kb, "load", lambda *a, **k: [])
    pt = C.probe_tables()
    assert pt["table"] == {} and pt["basis"] == "prior" and "probe" in pt["ask"]
    d = C.report(measured={})
    assert d["probe"]["basis"] == "prior" and d["probe"]["finding"] is None and "fixture" not in str(d["probe"])
    assert d["calibration"]["prior"]["gbs"] == C.PRIOR_GBS and "planner assumption" in d["calibration"]["prior"]["basis"]
    dp4 = C.collectives(next(x for x in C.LAYOUTS if x.key == "dp4-ep4"), 32, d["calibration"], pt)
    assert all("prior" in c["basis"] for c in dp4 if c["kind"] == "all-to-all")
