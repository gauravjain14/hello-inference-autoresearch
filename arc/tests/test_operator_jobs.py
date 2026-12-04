"""An operator asks a running run for a measurement with its own job (POST /v1/runs/{id}/jobs, 2026-12-04: the
DP4 x EP4 layout A/B on run deepseek-v4-1-flash-h200x4-1204-060603, which had no way to take one but a side lane)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arc import ledger, runs
from arc import orchestrator as om

PRED = {"id": "layout/dsv41-h200x4/dp4-ep4/decode-32u-100k", "scenario": "D4", "metric": "step_ms_p50",
        "predicted": 33.423, "band": [26.74, 40.11]}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r").mkdir(parents=True)
    return tmp_path / "runs" / "r"


def test_a_request_is_checked_and_queued_as_an_operator_act(run):
    with pytest.raises(ValueError, match="one of"):
        runs.request_job("r", "resin", {}, "lead", "why")
    with pytest.raises(ValueError, match="takes only"):
        runs.request_job("r", "profile", {"resin_src": "/elsewhere"}, "lead", "why")  # the run's own tree, never another
    with pytest.raises(ValueError, match="says who"):
        runs.request_job("r", "profile", {}, "lead", " ")
    with pytest.raises(ValueError, match="prediction"):
        runs.request_job("r", "profile", {}, "lead", "why", {"scenario": "D4", "band": [2, 1], "metric": "step_ms_p50"})
    tag = runs.request_job("r", "profile", {"layout": {"attn_dp": 4, "cp": 1, "ep": 4}, "only": ["D4"]}, "lead",
                           "the comm model's DP4 x EP4 prediction", PRED)
    assert tag == "op1-profile" and runs.request_job("r", "profile", {}, "lead", "again") == "op2-profile"
    rec = ledger.read("r", "control")[0]
    assert rec["kind"] == "job_requested_operator" and rec["kind"] in runs.OPERATOR_KINDS and rec["prediction"] == PRED


def _orch(run, jobs):
    o = object.__new__(om.Orchestrator)
    o.rid, o.dir, o.dry = "r", run, False
    o.spec = SimpleNamespace(setting="frozen-1203")
    o.read = lambda s: ledger.read("r", s)
    o.rec = lambda stream, kind, **kw: ledger.append("r", stream, {"kind": kind, **kw})
    o.log = lambda *_: None
    o.integration = lambda: (run.parent / "integration", "b")
    o.kb = []
    o.kb_write = lambda f: o.kb.append(f) or True

    def job(name, params, tag, gpu=True):
        jobs.append((name, params, tag))
        d = run / "profile" / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "D4.json").write_text(json.dumps({"windows": [{"step_ms": [35.0, 33.0, 34.0]}, {"step_ms": [36.0]}]}))
        return {"records": ["D4.json"]}
    o.job = job
    return o


def test_the_run_runs_it_once_as_its_own_job_and_judges_the_prediction(run):
    runs.request_job("r", "profile", {"layout": {"attn_dp": 4, "cp": 1, "ep": 4}, "only": ["D4"], "job": "A"}, "lead",
                     "the comm model's DP4 x EP4 prediction", PRED)
    jobs = []
    o = _orch(run, jobs)
    o.serve_operator_jobs()
    o.serve_operator_jobs()  # once
    (name, params, tag), = jobs
    assert name == "profile" and tag == "op1-profile" and params["setting"] == "frozen-1203"
    assert params["resin_src"].endswith("integration") and params["layout"] == {"attn_dp": 4, "cp": 1, "ep": 4}
    done, = [r for r in ledger.read("r", "jobs") if r["kind"] == "operator_job_done"]
    assert done["measured"] == 34.5 and done["verdict"] == "held" and "held" in done["summary"]


def test_a_measurement_outside_the_band_kills_the_prediction(run):
    runs.request_job("r", "profile", {"only": ["D4"]}, "lead", "why", {**PRED, "band": [26.74, 30.0]})
    o = _orch(run, [])
    o.serve_operator_jobs()
    done, = [r for r in ledger.read("r", "jobs") if r["kind"] == "operator_job_done"]
    assert done["verdict"] == "killed"


def test_the_run_serves_them_at_phase_and_round_boundaries():
    import inspect

    from arc import kernel_loop
    assert "self.serve_operator_jobs()" in inspect.getsource(om.Orchestrator.run)
    assert "serve_operator_jobs" in inspect.getsource(kernel_loop.KernelLoop.round)


def test_the_api_queues_it(run, monkeypatch):
    from fastapi.testclient import TestClient

    from arc import api_v1
    from arc.launcher import app
    monkeypatch.setattr(runs, "RUNS", run.parent)
    monkeypatch.setattr(api_v1, "_known", lambda rid: None, raising=False)
    import arc.launcher as la
    monkeypatch.setattr(la, "_known", lambda rid: None, raising=False)
    got = TestClient(app).post("/runs/r/jobs", json={"job": "profile", "params": {"only": ["D4"]}, "why": "w", "by": "lead",
                                                      "prediction": PRED})
    assert got.status_code == 200 and got.json()["tag"] == "op1-profile"
    bad = TestClient(app).post("/runs/r/jobs", json={"job": "profile", "params": {"x": 1}, "why": "w"})
    assert bad.status_code == 422


def test_a_withdrawn_job_is_never_run(run):
    runs.request_job("r", "profile", {"only": ["D4"]}, "lead", "the 32-user scenario", PRED)
    t2 = runs.request_job("r", "profile", {"only": ["D4"], "batch": {"D4": 16}}, "lead", "the 16-user scenario")
    with pytest.raises(ValueError, match="no operator job"):
        runs.cancel_job("r", "op9-profile", "lead", "why")
    with pytest.raises(ValueError, match="says who"):
        runs.cancel_job("r", "op1-profile", "lead", " ")
    runs.cancel_job("r", "op1-profile", "lead", "the owner: no 32- or 64-user loads")
    assert ledger.read("r", "control")[-1]["kind"] in runs.OPERATOR_KINDS
    jobs = []
    _orch(run, jobs).serve_operator_jobs()
    assert [tag for _, _, tag in jobs] == [t2]


def test_an_operator_job_can_measure_mains_engine_with_switches(run, monkeypatch):
    """An engine change on main that the run's tree lacks (RESIN_M_FP8_HUMMING, RESIN_M_HC_TF32 on 2026-12-04) is
    measured in the run's context with "engine": "main" and its switches in engine_env; the job records the tree and
    commit it ran."""
    with pytest.raises(ValueError, match='"engine"'):
        runs.request_job("r", "profile", {"engine": "lane-x"}, "lead", "why")
    runs.request_job("r", "profile", {"engine": "main", "engine_env": {"RESIN_M_HC_TF32": "1"}, "only": ["D4"]},
                     "lead", "the switches on main", PRED)
    jobs = []
    o = _orch(run, jobs)
    o.serve_operator_jobs()
    (_, params, _), = jobs
    assert params["resin_src"] == str(om.CODE) and params["engine_env"] == {"RESIN_M_HC_TF32": "1"}
    assert "engine" not in params
    done, = [r for r in ledger.read("r", "jobs") if r["kind"] == "operator_job_done"]
    assert done["engine_tree"] == str(om.CODE) and len(done["engine_commit"]) == 40


def test_layout_jobs_write_the_agreed_kb_findings_and_the_pair_ratio(run):
    """The DeepSeek lane's A/B (agreed ids): each measured step goes to the KB under its prediction's id with its
    setting; once the current layout is measured too, the candidate's finding is written again with the ratio, so the
    next plan ranks with it (comm_model.measured_steps) and no loop tests it again."""
    from arc.planner import comm_model as cm
    cur = {"id": "layout/dsv41-h200x4/cp4-ep4/decode-32u-100k", "scenario": "D4", "metric": "step_ms_p50",
           "predicted": 61.375, "band": [55.24, 67.51]}
    runs.request_job("r", "profile", {"only": ["D4"], "setting": "gated"}, "lead", "DP4 arm", PRED)
    runs.request_job("r", "profile", {"only": ["D4"], "setting": "gated"}, "lead", "CP4 arm", cur)
    o = _orch(run, [])
    o.serve_operator_jobs()
    by = {}
    for f in o.kb:
        by[f.id] = f  # a later finding of the same id replaces the earlier one
    assert set(by) == {PRED["id"], cur["id"]} and len(o.kb) == 3  # the candidate's again, with the ratio
    m = cm.measured_steps(list(by.values()))
    assert m[PRED["id"]]["step_ms"] == 34.5 and m[PRED["id"]]["setting"] == "gated"
    assert m[PRED["id"]]["ratio_to_current"] == 1.0  # both arms measured 34.5 in this stand-in
    assert by[PRED["id"]].evidence[0]["stream"] == "jobs" and by[PRED["id"]].structured["layout_step"]["role"] == "candidate"
