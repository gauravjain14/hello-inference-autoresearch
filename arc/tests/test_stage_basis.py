"""A stage run names what it builds on (docs/researcher_spec.md: v0, then v0.5, then v1, then v2/v3): the launcher refuses
a v1 run without a v0.5 roofline that resolves, records a missing v0 result as a blocking gap until a basis names one,
and the v1 report and page set each measured step beside its bound (speed of light) with sources."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import ledger, runs, stages_app
from arc import orchestrator as O
from arc.spec import RunSpec

INKLING = "thinkingmachines/Inkling-2-Mini"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setenv("ARC_APP_HOMES", str(tmp_path))
    v05 = tmp_path / "runs" / "inkling-v05" / "analysis"
    v05.mkdir(parents=True)
    (v05 / "roofline.json").write_text(json.dumps({"model": {"name": INKLING}}))
    ledger.append("inkling-fixedbench", "benchmark", {"kind": "load_done", "engine": "resin", "conc": 16,
                                                      "summary": "release c16: 312 tok/s/GPU"})
    return tmp_path


def spec(**b) -> RunSpec:
    return RunSpec(model=INKLING, hardware={"gpu": "H200", "count": 1}, stage="v1", dry_run=True,
                   **({"builds_on": b} if b else {}))


def test_a_v1_run_without_a_v05_roofline_is_refused(home):
    with pytest.raises(runs.Refused, match="v0.5 roofline"):
        runs.create(spec())
    with pytest.raises(runs.Refused, match="no file analysis/nope.json"):
        runs.create(spec(v05_run="inkling-v05", v05_file="analysis/nope.json", v0_missing="never completed"))
    with pytest.raises(runs.Refused, match="or says why there is none"):
        runs.create(spec(v05_run="inkling-v05", v05_file="analysis/roofline.json"))
    with pytest.raises(ValueError, match="both v0_run and v0_record"):
        spec(v0_run="x", v05_run="inkling-v05", v05_file="analysis/roofline.json")
    assert not list((home / "runs").glob("inkling*h200x1*"))  # nothing created


def test_a_missing_v0_is_a_blocking_gap_until_a_basis_names_it(home):
    rid = runs.create(spec(v05_run="inkling-v05", v05_file="analysis/roofline.json",
                           v0_missing="the app's v0 baseline never completed (warm-up, OOM)"))
    ctl = ledger.read(rid, "control")
    basis = next(r for r in ctl if r["kind"] == "builds_on")
    assert basis["v05"]["ok"] and basis["v05"]["ref"] == "analysis/roofline.json" and len(basis["v05"]["sha256"]) == 64
    assert basis["v0"] is None and list(runs.open_gaps(rid)) == ["v0-baseline"]
    sha = json.loads((home / "runs" / "inkling-fixedbench" / "ledger" / "benchmark.jsonl").read_text().splitlines()[0])["sha"]
    later = runs.basis(spec(v0_run="inkling-fixedbench", v0_record=f"benchmark:{sha[:16]}", v05_run="inkling-v05",
                            v05_file="analysis/roofline.json"))
    assert later["v0"]["ok"] and later["v0"]["kind"] == "load_done" and not later["refuse"]
    runs.record_basis(rid, later, "the lead (intervention)", "the benchmark lane's release c16 point landed")
    assert runs.open_gaps(rid) == {}
    assert [r["kind"] for r in ledger.read(rid, "control")][-2:] == ["builds_on", "blocking_gap_closed"]
    bad = runs.basis(spec(v0_run="inkling-fixedbench", v0_record="benchmark:deadbeefdeadbeef", v05_run="inkling-v05",
                          v05_file="analysis/roofline.json"))
    assert "0 records" in bad["refuse"]


def test_other_stages_are_not_asked_and_a_named_basis_is_still_checked(home):
    assert runs.basis(RunSpec(model=INKLING, stage="v0"))["refuse"] is None
    full = RunSpec(model=INKLING, builds_on={"v05_run": "missing-run", "v05_file": "analysis/roofline.json"})
    assert "no run missing-run" in runs.basis(full)["refuse"]


def summary(d: Path) -> None:
    (d / "artifacts").mkdir(parents=True, exist_ok=True)
    (d / "artifacts" / "profile_summary.json").write_text(json.dumps({
        "setting": "release", "topology": {"attn_dp": 1, "attn_tp": 1, "ep": 1, "cp": 1},
        "scenarios": [{"scenario": "D4", "job": "A", "file": "runs/r1/profile/A/D4.json", "kind": "decode", "batch_run": 19,
                       "prompt_tokens": 100000,
                       "windows": [{"what": "decode", "k": 8, "driver_step_ms_median": 68.47, "gpu_busy_ms": 48.58,
                                    "gap_ms": 19.56, "kernel_sum_ms": 48.0, "coverage": 0.99,
                                    "bound": {"bound_ms": 22.7578, "binds": "memory",
                                              "hardware": {"hbm_read_tbs": {"label": "measured (KB)"}}}}]},
                      {"scenario": "D1", "job": "A", "file": "runs/r1/profile/A/D1.json", "kind": "decode", "batch_run": 1,
                       "prompt_tokens": 512,
                       "windows": [{"what": "decode", "k": 0, "driver_step_ms_median": 8.827, "gpu_busy_ms": 8.28,
                                    "gap_ms": 0.5, "kernel_sum_ms": 8.2, "coverage": 0.99,
                                    "bound": {"bound_ms": 3.7038, "binds": "memory"}}]}]}))


def test_the_v1_report_sets_each_step_beside_its_bound_with_sources_and_the_basis(home):
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.spec, o.rid = spec(v05_run="inkling-v05", v05_file="analysis/roofline.json", v0_missing="x"), "r1"
    o.dir = home / "runs" / "r1"
    summary(o.dir)
    o.read = lambda stream: ledger.read("r1", stream)
    runs.record_basis("r1", runs.basis(o.spec), "the run's spec, at launch")
    text = "\n".join(o._report_v1())
    assert "Builds on, v0.5 roofline: run inkling-v05, analysis/roofline.json" in text
    assert "Builds on, v0 result: none named" in text and "**Blocking gap: v0 baseline missing** (x)" in text
    row = next(ln for ln in text.splitlines() if ln.startswith("| D4 |"))
    assert "22.7578 ms (memory) | 33% |" in row and row.count("|") == 15
    assert "- D4 (window k 8): measured runs/r1/profile/A/D4.json" in text and "scenario_bounds.json row D4" in text


def test_the_page_shows_a_v1_runs_steps_against_their_bounds_and_its_open_gaps(home):
    d = home / "runs" / "r2"
    summary(d)
    ledger.append("r2", "control", {"kind": "blocking_gap", "id": "v0-baseline", "gap": "v0 baseline missing", "why": "x"})
    v1 = stages_app.v1_scenarios(d)
    assert [(r["scenario"], r["speed_of_light_pct"]) for r in v1["scenarios"]] == [("D4", 33), ("D1", 42)]
    assert v1["blocking_gaps"][0]["gap"] == "v0 baseline missing" and v1["layout"] == "1 GPU"
    assert v1["scenarios"][0]["hardware"] == "measured" and v1["scenarios"][1]["hardware"] is None
    step = stages_app._v1_step(v1)
    assert step["label"] == "Decode step, 1 user" and (step["measured"], step["bound"]) == (8.827, 3.7038)
    assert step["source"]["file"] == "runs/r1/profile/A/D1.json" and step["bound_source"]["row"] == "D1 window 0"
    assert stages_app.v1_scenarios(home / "runs" / "inkling-v05") is None  # no summary, no basis, no gap
