"""Stage v0.5's loop, closed (arc/planner/comm_model.py decisive/ab_jobs/ab_verdict, orchestrator.layout_ab): a layout
predicted to beat the best known step by more than its band is measured on the run's own engine, the candidate first,
then the current layout; the verdict is recorded, each measured step goes to the KB under its prediction's id, and the
next ranking uses the measured number. Plus the lease wiring that lets the common short jobs backfill.

Stand-ins only: no GPU, no Modal, no engine.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_layout_ab.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from arc import kb, lease_low, orchestrator
from arc import profile_phase as PP
from arc.planner import comm_model as C

ROOT = Path(__file__).resolve().parents[2]
DP4, CP4 = "layout/dsv41-h200x4/dp4-ep4/decode-32u-100k", "layout/dsv41-h200x4/cp4-ep4/decode-32u-100k"
PLAN = {"context": 1_048_576, "max_batch": 32, "loads": [], "setting": "frozen-1203", "job_scenarios": {}}
NS = None


def refusals(monkeypatch, rule):
    from infra.launcher import named_settings
    monkeypatch.setattr(named_settings, "refusal", rule)


@pytest.fixture(scope="module")
def comm():
    return C.report(measured={}, probe=C.probe_fixture())


def test_the_decisive_prediction_is_the_largest_win_beyond_its_band(comm):
    pick = C.decisive(comm)
    assert pick["prediction"]["id"] == DP4 and pick["current"]["id"] == CP4
    assert pick["prediction"]["band"][1] < pick["current"]["predicted"]
    assert C.decisive(comm, done={DP4}) is None or C.decisive(comm, done={DP4})["prediction"]["id"] != DP4
    # once both are measured, nothing predicted beats the measured best by more than its band
    tested = C.report(measured={DP4: {"step_ms": 40.5}, CP4: {"step_ms": 60.9}}, probe=C.probe_fixture())
    assert C.decisive(tested) is None
    t32 = next(t for t in tested["ranking"] if t["load"] == 32)
    assert t32["rows"][0]["layout"] == "dp4-ep4" and t32["rows"][0]["basis"] == "measured"


def test_the_ab_runs_the_candidate_first_then_the_current_layout(comm):
    pick = C.decisive(comm)
    jobs = C.ab_jobs(pick, PP.scenarios(1_048_576, 32))
    assert [j["role"] for j in jobs] == ["candidate", "current"] and all(j["only"] == ["D4"] for j in jobs)
    pool = jobs[0]["layout"]["pools"][0]
    assert (pool["dp_attention"], pool["cp"], pool["ep"], pool["gpus_per_engine"]) == (4, 1, 4, 4)
    from infra.launcher import layout
    topo = layout.topology(jobs[0]["layout"], {"world_size": 4, "attn_dp": 1, "attn_tp": 1, "ep": 4, "cp": 4}, 4)
    assert (topo["attn_dp"], topo["cp"], topo["ep"]) == (4, 1, 4)  # the engine job runs exactly this layout
    big = C.ab_jobs(pick, PP.scenarios(1_048_576, 64))  # a plan whose max batch is not the prediction's users
    assert big[0]["batch"] == {"D4": 32}


class Stand:
    """What layout_ab needs from the orchestrator."""

    def __init__(self, tmp: Path, comm: dict, steps: dict):
        self.dir, self.rid = tmp, "r-ab"
        (tmp / "artifacts").mkdir(parents=True)
        (tmp / "artifacts" / "parallelism.json").write_text(json.dumps({"comm_model": comm}))
        self.records, self.kb, self.jobs, self.steps = [], [], [], steps
        self.spec = types.SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash",
                                          hardware=types.SimpleNamespace(count=4, gpu="H200"))

    def read(self, stream):
        return [r for s, r in self.records if s == stream]

    def rec(self, stream, kind, **kw):
        self.records.append((stream, {"kind": kind, **kw}))
        return "a" * 64

    def _profile_job(self, plan, j):
        self.jobs.append(j)
        ms = self.steps.get(j["role"])
        if ms is None:
            return {"error": "the engine job can't run the run's layout", "records": []}
        d = self.dir / "profile" / j["tag"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{j['scenario_id']}.json").write_text(json.dumps({"windows": [{"step_ms": [ms - 1, ms, ms + 1]}]}))
        return {"error": None, "records": [f"{j['scenario_id']}.json"]}

    def kb_write(self, f):
        self.kb.append(f)
        return True


def test_the_run_measures_records_the_verdict_and_feeds_the_next_plan(tmp_path, comm):
    """frozen-1203 is gated on CP4 x EP4 and refuses DP4 (named_settings.refusal, the real file): both arms run under
    the default setting `gated`, and the ratio decides (DP4 / CP4 predicted 0.544, band 0.435..0.653)."""
    o = Stand(tmp_path, comm, {"candidate": 35.0, "current": 60.0})
    (v,) = orchestrator.Orchestrator.layout_ab(o, PLAN)
    assert [j["role"] for j in o.jobs] == ["candidate", "current"] and {j["setting"] for j in o.jobs} == {"gated"}
    assert v["id"] == DP4 and v["setting"] == "gated" and v["lever"] == "alive" and v["beats_current"]
    assert v["ratio"]["predicted"] == pytest.approx(0.5446, abs=0.001) and v["ratio"]["measured"] == pytest.approx(35 / 60, abs=1e-3)
    assert v["verdict"] == "held" and "absolute_verdict" in v  # the absolute band was fitted under frozen-1203
    kinds = [r["kind"] for _, r in o.records]
    assert kinds == ["layout_ab_setting", "layout_ab_planned", "layout_verdict"]
    assert {f.id for f in o.kb} == {DP4, CP4} and all(f.kind == "measurement" for f in o.kb)
    found = C.measured_steps(o.kb)
    assert found[DP4]["setting"] == "gated" and found[DP4]["ratio_to_current"] == pytest.approx(35 / 60, abs=1e-3)
    nxt = C.report(measured=found, probe=C.probe_fixture())  # the next plan: DP4 as its measured ratio times CP4's step under frozen-1203
    row = next(r for r in next(t for t in nxt["ranking"] if t["load"] == 32)["rows"] if r["layout"] == "dp4-ep4")
    assert row["step_ms"] == pytest.approx(35 / 60 * 61.375, abs=0.05) and row["basis"].startswith("measured ratio")
    assert next(p for p in nxt["predictions"] if p["id"] == DP4)["tested"]["step_ms"] == 35.0
    # a verdict on record: the same run does not test it again, and nothing else beats the measured best by its band
    assert orchestrator.Orchestrator.layout_ab(o, PLAN) == [] and len(o.jobs) == 2


def test_under_the_fit_setting_the_absolute_band_judges(tmp_path, comm, monkeypatch):
    refusals(monkeypatch, lambda *a, **k: None)  # a setting that runs both splits: no substitute
    o = Stand(tmp_path, comm, {"candidate": 35.0, "current": 60.0})
    (v,) = orchestrator.Orchestrator.layout_ab(o, PLAN)
    assert v["setting"] == "frozen-1203" and v["verdict"] == "held" and "absolute_verdict" not in v
    assert "setting" not in o.jobs[0] and C.measured_steps(o.kb)[DP4]["setting"] == "frozen-1203"


def test_a_candidate_that_measures_nothing_decides_nothing(tmp_path, comm):
    o = Stand(tmp_path, comm, {"current": 60.0})
    (v,) = orchestrator.Orchestrator.layout_ab(o, PLAN)
    assert v["verdict"] == "not measured" and [j["role"] for j in o.jobs] == ["candidate"] and not o.kb
    errs = next(r for s, r in o.records if r["kind"] == "layout_verdict")["errors"]
    assert "can't run" in errs["candidate_error"]


def test_a_killed_model_is_not_a_dead_lever(tmp_path, comm):
    o = Stand(tmp_path, comm, {"candidate": 58.0, "current": 60.0})
    (v,) = orchestrator.Orchestrator.layout_ab(o, PLAN)
    assert v["verdict"] == "killed" and v["lever"] == "alive"  # ratio 0.97: outside 0.435..0.653, still faster
    o2 = Stand(tmp_path / "b", comm, {"candidate": 62.0, "current": 60.0})
    (v2,) = orchestrator.Orchestrator.layout_ab(o2, PLAN)
    assert v2["lever"] == "dead" and not v2["beats_current"]


def test_no_setting_runs_it_never_a_silent_refusal(tmp_path, comm, monkeypatch):
    refusals(monkeypatch, lambda *a, **k: "a setting gated on one split runs on that split only")
    o = Stand(tmp_path, comm, {"candidate": 35.0, "current": 60.0})
    (v,) = orchestrator.Orchestrator.layout_ab(o, PLAN)
    assert v["verdict"] == "not measured" and "split only" in str(v["refusal"]) and not o.jobs
    prop = next(r for _, r in o.records if r["kind"] == "layout_setting_proposed")
    assert prop["gate"] == "waiting" and prop["layout"]["attn_dp"] == 4 and prop["name"].endswith("dp4-ep4")
    again = orchestrator.Orchestrator.layout_ab(o, PLAN)  # recorded: DP4 is not asked again in this run
    assert not again or again[0]["id"] != DP4


def test_an_operator_jobs_ab_in_the_run_is_never_repeated(tmp_path, comm):
    """The DeepSeek lane's hand-posted A/B (POST /v1/runs/{id}/jobs, tags op1 and op2, the agreed prediction ids)."""
    o = Stand(tmp_path, comm, {"candidate": 35.0, "current": 60.0})
    for tag, pid, ms in (("op1-profile", DP4, 36.1), ("op2-profile", CP4, 61.0)):
        o.records.append(("control", {"kind": "job_requested_operator", "tag": tag, "params": {"setting": "gated"}}))
        o.records.append(("jobs", {"kind": "operator_job_done", "tag": tag, "measured": ms,
                                   "prediction": {"id": pid, "scenario": "D4", "metric": "step_ms_p50"}}))
    assert orchestrator.Orchestrator.layout_ab(o, PLAN) == [] and not o.jobs
    m = C.from_operator_jobs(o.read("jobs"), o.read("control"))
    assert m[DP4]["ratio_to_current"] == pytest.approx(36.1 / 61.0, abs=1e-3) and m[DP4]["setting"] == "gated"


def test_the_shared_finding_is_what_the_next_plan_reads():
    pick = C.decisive(C.report(measured={}, probe=C.probe_fixture()))
    f = C.layout_finding(pick["prediction"], 36.1, "held", "deepseek-v4-1-flash-h200x4-1204-060603", "op1-profile",
                         "candidate", "b" * 64, "H200", 4, setting="gated", ratio=0.592, current_step_ms=61.0,
                         stream="jobs")
    assert f.id == DP4 and f.evidence[0]["stream"] == "jobs"
    assert C.measured_steps([f])[DP4] | {} == {**C.measured_steps([f])[DP4]} and \
        C.measured_steps([f])[DP4]["ratio_to_current"] == 0.592


def test_the_profile_phase_runs_the_ab_first_and_passes_the_layout():
    import inspect
    src = inspect.getsource(orchestrator.Orchestrator.p_profile)
    assert "self.layout_ab(plan)" in src and src.index("self.layout_ab(plan)") < src.index("for j in ([] if source")
    assert '"layout": j["layout"]' in inspect.getsource(orchestrator.Orchestrator._profile_job)


# ---- the lease wiring ------------------------------------------------------------------------------------------------
def test_a_launcher_lease_declares_max_s_and_how_to_stop(monkeypatch):
    got = {}

    @contextlib.contextmanager
    def fake(gpus, label, **kw):
        got.update(kw)
        yield "id"
    monkeypatch.setattr(lease_low.gpu_lease, "gpu_lease", fake)
    monkeypatch.setattr(lease_low, "wait_state", lambda *a, **k: {"exceeds_operator": False})
    stop = lambda: None  # noqa: E731
    with lease_low.low_priority_lease(1, "run-x-a", max_s=1200.0, on_overrun=stop):
        pass
    assert got["max_s"] == 1200.0 and got["on_overrun"] is stop
    src = Path(orchestrator.__file__).read_text()
    assert "max_s=timeout + LEASE_SLACK_S, on_overrun=self._overrun" in src  # the run's own jobs
    assert 'killed in ("yield", "overrun")' in src  # stopped at max_s, it reruns like a yield


def test_a_saved_job_declares_its_timeout_plus_slack(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("saved_job_ab", ROOT / "infra/launcher/saved_job.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    params = tmp_path / "T-2.json"
    params.write_text(json.dumps({"job": "A", "tag": "T-2", "context": 1_048_576, "max_batch": 32, "timeout_s": 1800,
                                  "spec": {"model": "m/M"}}))
    seen = {}
    monkeypatch.setattr(lease_low, "run_yielding", lambda argv, gpus, label, **kw: seen.update(kw) or 0)
    monkeypatch.setattr(sys, "argv", ["saved_job", "check", "r", str(params), "--gpus", "1"])
    S.main()
    assert seen["max_s"] == 1800 + lease_low.LEASE_SLACK_S
    monkeypatch.setattr(sys, "argv", ["saved_job", "check", "r", str(params), "--gpus", "1", "--max-s", "0"])
    S.main()
    assert seen["max_s"] is None  # 0: never backfill
