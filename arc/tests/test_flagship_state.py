"""The DeepSeek run's true state: running only while a GPU job of its own holds a lease; its spend says what it covers."""
from __future__ import annotations

import pytest

from arc import app_api


@pytest.mark.parametrize("label, own", [("ds-proofc", True), ("lane_a-agentx-1", True), ("lane-k-K2", True), ("lane-bench-dsv41-ours-1", True), ("vllm-ref", True), ("lane-m-mixed1", True),
                                        ("lane-bench-speed-inkling-ours-c16-1203", False), ("lane-bench-ispeed-ours-1", False), ("lane-i-b-moe", False), ("lane-inkling-longread", False),
                                        ("run-gpt-oss-20b", False), ("lane-bench-trace-ours", False), ("lane-p-calibdiag", False)])
def test_only_its_own_jobs_make_it_run(label, own):
    assert bool(app_api.FLAGSHIP_LEASE.match(label)) is own


def _detail(monkeypatch, leases):
    monkeypatch.setattr(app_api.spend, "lease_rows", lambda p: leases)
    return app_api.flagship_detail()


def _lease(label, active):
    return {"id": label, "label": label, "gpus": 4, "start": 1.0, "end": None if active else 2.0, "active": active, "lost": False}


def test_with_no_job_of_its_own_it_is_idle_however_new_its_records_are(monkeypatch):
    d = _detail(monkeypatch, [_lease("lane-bench-speed-inkling-ours-c16", True), _lease("ds-proofc", False)])
    assert d["status"] == "idle" and d["activity"] is None and d["gpus"]["active"] == 0
    assert all(p["state"] not in ("running", "waiting") for p in d["phases"])


def test_with_a_job_it_says_which(monkeypatch):
    d = _detail(monkeypatch, [_lease("ds-proofc", True)])
    assert d["status"] == "running" and d["activity"] == "ds-proofc on 4 GPUs"
    assert next(p for p in d["phases"] if p["name"] == "loop")["summary"] == "Running ds-proofc on 4 GPUs."


def test_the_spend_says_what_it_leaves_out(monkeypatch):
    rows = [{"description": "arc-resin-h200", "cost": "10", "interval_start": "2026-12-03T16:00:00"}, {"description": "lane-k3-engine", "cost": "3", "interval_start": "2026-12-03T16:00:00"}, {"description": "someone-else", "cost": "99", "interval_start": "2026-12-03T16:00:00"}, {"description": "arc-run-ds-proofb-resin", "cost": "4", "interval_start": "2026-12-03T16:00:00"}]
    monkeypatch.setattr(app_api.spend, "billing", lambda refresh=False: {"t": 0, "rows": rows})
    s = app_api._flag_spend([])
    assert s["billed_usd"] == 13 and s["left_out"] == {"usd": 4.0, "apps": 1, "largest": [["arc-run-ds-proofb-resin", 4.0]]} and s["all_usd"] == 17 and s["has_lane_apps"] is True
    assert "except the 1 apps of product runs" in s["rule"] and "arc- or lane-" in s["rule"]


def test_the_bill_keeps_both_names_of_ours(monkeypatch, tmp_path):
    import json
    import types
    monkeypatch.setattr(app_api.spend, "CACHE", tmp_path / "c.json")
    out = json.dumps([{"description": d, "cost": "1"} for d in ("arc-a", "lane-b", "other")])
    monkeypatch.setattr(app_api.spend.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=out))
    assert [r["description"] for r in app_api.spend.billing()["rows"]] == ["arc-a", "lane-b"]


# a lease is the run's own only by its exact run id (the lead, Dec 3): another agent's lane and a newer run whose id
# starts with this one's are not; a lane job named after the model is not either
@pytest.mark.parametrize("label, own", [("run-inkling-2-mini-h200x1-1203-engine", True), ("run-inkling-2-mini-h200x1-1203", True),
                                        ("lane-bench-fixed-inkling-2-mini-vllm-c16-baseline", False),
                                        ("run-inkling-2-mini-h200x1-1203-140817-engine", False), ("lane-bench-ispeed-ours-plan_acc2", False),
                                        ("run-live2-inkling-1203", False), ("ds-proofc", False), ("lane-bench-dsv41-ours-1", False), ("run-gpt-oss-20b", False)])
def test_inkling_runs_while_a_job_of_its_own_does(monkeypatch, label, own):
    from arc import inkling_app
    monkeypatch.setattr(inkling_app.spend, "lease_rows", lambda p: [_lease(label, True)])
    monkeypatch.setattr(inkling_app, "_known_runs", lambda: ["inkling-2-mini-h200x1-1203", "inkling-2-mini-h200x1-1203-140817", "live2-inkling-1203"])
    s = inkling_app.summary()
    assert s["status"] == ("running" if own else "idle") and bool(s["activity"]) is own


def test_the_deepseek_page_sets_only_fixed_benchmark_loads_beside_the_reference(monkeypatch):
    """The lead (2026-12-04 ~10:10): the run's own points stream holds pre-lock runs (fast 1,200 s, and two relabelled
    official by a correction) that showed as ours beside InferenceX's official rows. Ours and the reference come only
    from the fixed benchmark's loads that count (launch.scored_load) and, for the reference, published rows with its
    config; a v0 load shows as mode v0, never beside the reference; a partial vLLM load is not a reference."""
    from arc import stages_app
    stream = [{"kind": "agentx_point", "engine": "arc-resin", "conc": 1, "mode": "fast (1200 s, 1 warmup/lane)",
               "tput_per_gpu": 2923.8, "p90_intvty": 99.69, "p90_ttft": 0.3, "tag": "fast-c1", "t": "2026-12-02T23:26:18-0800"},
              {"kind": "agentx_point_correction", "tag": "fast-c1", "conc": 1, "mode": "official (3600 s, 10 warmup/lane)"},
              {"kind": "ref_point", "engine": "vllm", "conc": 16, "mode": "official (3600 s, 10 warmup/lane)",
               "tput_per_gpu": 26696.0, "p90_intvty": 116.3, "tag": "old-ref", "t": "2026-12-01T23:36:02-0800"}]
    monkeypatch.setattr(app_api, "_recs", lambda run, stream_: stream if stream_ == "points" else [])
    base = {"mode": "official", "valid": True, "t": 1.0, "p90_ttft": 1.0}
    fixed = [{**base, "role": "ours", "conc": 16, "tput_per_gpu": 18206.4, "p90_intvty": 42.0, "scored": True, "tag": "frozen"},
             {**base, "role": "ours", "conc": 8, "tput_per_gpu": 9000.0, "p90_intvty": 60.0, "scored": False, "tag": "diag"},
             {**base, "role": "reference", "conc": 16, "tput_per_gpu": 26702.1, "p90_intvty": 116.5, "scored": False, "tag": "partial"},
             {**base, "role": "reference", "conc": 16, "tput_per_gpu": 26463.2, "p90_intvty": 114.3, "published": True, "tag": "pub16"},
             {**base, "role": "reference", "conc": 1, "tput_per_gpu": 5635.4, "p90_intvty": 312.5, "published": True, "tag": "pub1"}]
    v0 = [{**base, "role": "ours", "conc": 16, "mode": "v0", "tput_per_gpu": 13256.6, "p90_intvty": 30.1, "tag": "v0-c16"}]
    monkeypatch.setattr(stages_app, "fixed_points", lambda run: fixed)
    monkeypatch.setattr(stages_app, "v0_points", lambda run: v0)
    p = app_api._flag_pareto()
    assert sorted(r["tag"] for r in p["reference"]["points"]) == ["pub1", "pub16"]
    assert sorted((o["conc"], o["mode"], o["tag"]) for o in p["ours"]["latest"]) == [(16, "official", "frozen"), (16, "v0", "v0-c16")]
    shown = [x["tput_per_gpu"] for k in ("latest", "first", "history") for x in p["ours"][k]]
    assert 2923.8 not in shown and 9000.0 not in shown  # 1 user: not measured on the fixed benchmark
