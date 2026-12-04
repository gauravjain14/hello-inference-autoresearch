"""Blocking gaps close themselves (arc/gaps.py): a record that satisfies the gap closes it, as the app and not as an
intervention; a record that does not (another setting, another engine, an invalid point, a forced acceptance length,
other GPUs, a failed setting) leaves it open."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import gaps, ledger, runs
from arc.spec import RunSpec

INKLING = "thinkingmachines/Inkling-2-Mini"
WANT = {"benchmark": "fixed", "engine": "resin", "model": INKLING, "gpu": "H200", "count": 1, "setting": "release",
        "loads": [16]}
BENCH_SPEC = {"model": INKLING, "hardware": {"gpu": "H200", "count": 1}}


def load_done(**over) -> dict:
    rec = {"kind": "load_done", "benchmark": "fixed", "engine": "resin", "named_setting": {"name": "release", "gate": "passed"},
           "synthetic_al": None, "app_id": "ap-x",
           "points": [{"conc": 16, "valid": True, "fixed_benchmark": True, "tput_per_gpu": 2400.0, "p90_ttft": 1.2}]}
    return {**rec, **over}


def test_the_matching_rule():
    assert gaps.satisfies(WANT, BENCH_SPEC, load_done())["tput_per_gpu"] == 2400.0
    bad_point = {"conc": 16, "valid": False, "fixed_benchmark": True, "tput_per_gpu": 2400.0}
    for why, spec, rec in [
        ("another setting", BENCH_SPEC, load_done(named_setting={"name": "release-combined", "gate": "waiting"})),
        ("the reference engine", BENCH_SPEC, load_done(engine="vllm")),
        ("an invalid point", BENCH_SPEC, load_done(points=[bad_point])),
        ("no point at all (a load that ended early)", BENCH_SPEC, load_done(points=[])),
        ("a forced acceptance length", BENCH_SPEC, load_done(synthetic_al=4.0)),
        ("another load", BENCH_SPEC, load_done(points=[{**bad_point, "valid": True, "conc": 64}])),
        ("other GPUs", {**BENCH_SPEC, "hardware": {"gpu": "H200", "count": 4}}, load_done()),
        ("a setting whose gate failed", BENCH_SPEC, load_done(named_setting={"name": "release", "gate": "failed"})),
        ("not a finished load", BENCH_SPEC, load_done(kind="load_stopped")),
    ]:
        assert gaps.satisfies(WANT, spec, rec) is None, why


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """Two homes: the v1 run's (where the app runs) and the benchmark lane's (another worktree)."""
    run_home, bench_home = tmp_path / "run-home", tmp_path / "bench-home"
    for h in (run_home, bench_home):
        (h / "runs").mkdir(parents=True)
    monkeypatch.setattr(ledger, "ROOT", run_home)
    monkeypatch.setattr(runs, "RUNS", run_home / "runs")
    monkeypatch.setenv("ARC_APP_HOMES", str(bench_home))
    (run_home / "runs" / "inkling-v05" / "analysis").mkdir(parents=True)
    (run_home / "runs" / "inkling-v05" / "analysis" / "roofline.json").write_text("{}")
    (bench_home / "runs" / "fixedbench-inkling").mkdir()
    (bench_home / "runs" / "fixedbench-inkling" / "spec.json").write_text(json.dumps(BENCH_SPEC))
    return run_home, bench_home


def bench(bench_home: Path, rec: dict) -> str:
    with gaps._home(bench_home):
        return ledger.append("fixedbench-inkling", "benchmark", rec)


def v1_run() -> str:
    return runs.create(RunSpec(model=INKLING, hardware={"gpu": "H200", "count": 1}, stage="v1", setting="release",
                               workload={"kind": "agentx", "mode": "official", "conc": [16]},
                               builds_on={"v05_run": "inkling-v05", "v05_file": "analysis/roofline.json",
                                          "v0_missing": "the app's v0 baseline never completed"}))


def test_a_matching_record_closes_the_gap_as_the_app_and_a_non_matching_one_does_not(homes):
    run_home, bench_home = homes
    rid = v1_run()
    gap = runs.open_gaps(rid)["v0-baseline"]
    assert gap["want"] == WANT  # what closes it is on the record from launch
    bench(bench_home, load_done(named_setting={"name": "release-combined", "gate": "waiting"}))
    bench(bench_home, load_done(engine="vllm"))
    assert gaps.close(run_home / "runs" / rid) == [] and "v0-baseline" in runs.open_gaps(rid)
    sha = bench(bench_home, load_done())
    done = gaps.close(run_home / "runs" / rid)
    assert [(d["gap"], d["by"]["run"], d["by"]["ref"]) for d in done] == [("v0-baseline", "fixedbench-inkling", f"benchmark:{sha[:16]}")]
    assert runs.open_gaps(rid) == {}
    ctl = ledger.read(rid, "control")
    b, c = ctl[-2], ctl[-1]
    assert (b["kind"], c["kind"]) == ("builds_on", "blocking_gap_closed") and b["automatic"] and c["automatic"]
    assert b["v0"]["ref"] == f"benchmark:{sha[:16]}" and b["v05"]["ref"] == "analysis/roofline.json"
    assert b["who"].startswith("the app") and "not an intervention" in b["who"]
    assert runs.interventions(ctl) == ["None: no operator action after launch."]  # nobody stepped in
    assert gaps.close(run_home / "runs" / rid) == []  # once


def test_a_gap_recorded_before_it_carried_its_want_is_matched_from_the_runs_spec(homes):
    run_home, bench_home = homes
    rid = "older-v1"
    d = run_home / "runs" / rid
    d.mkdir()
    (d / "spec.json").write_text(json.dumps({"model": INKLING, "hardware": {"gpu": "H200", "count": 1}, "stage": "v1",
                                             "setting": "release", "workload": {"conc": [16]}}))
    ledger.append(rid, "control", {"kind": "blocking_gap", "id": "v0-baseline", "gap": "v0 baseline missing", "why": "x"})
    assert gaps.want_of({}, json.loads((d / "spec.json").read_text())) == WANT
    bench(bench_home, load_done())
    assert gaps.close_all([run_home, bench_home], dry=True)[0]["run"] == rid and "v0-baseline" in runs.open_gaps(rid)
    assert [x["run"] for x in gaps.close_all([run_home, bench_home])] == [rid] and runs.open_gaps(rid) == {}


def test_a_run_in_another_home_is_written_in_its_own_home(homes, tmp_path):
    run_home, bench_home = homes
    other = tmp_path / "other-home"
    d = other / "runs" / "v1-elsewhere"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"model": INKLING, "hardware": {"gpu": "H200", "count": 1}, "setting": "release",
                                             "workload": {"conc": [16]}}))
    with gaps._home(other):
        ledger.append("v1-elsewhere", "control", {"kind": "blocking_gap", "id": "v0-baseline", "gap": "v0 baseline missing"})
    bench(bench_home, load_done())
    assert gaps.close(d, [bench_home])[0]["by"]["run"] == "fixedbench-inkling"
    assert '"blocking_gap_closed"' in (d / "ledger" / "control.jsonl").read_text()
    assert not (run_home / "runs" / "v1-elsewhere").exists() and ledger.ROOT == run_home  # restored


def test_the_orchestrator_closes_gaps_at_its_checkpoints_and_never_stops_on_an_error(homes, monkeypatch):
    from arc import orchestrator as O

    run_home, bench_home = homes
    rid = v1_run()
    bench(bench_home, load_done())
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.dry, o.dir = False, run_home / "runs" / rid
    o.read = lambda stream: ledger.read(rid, stream)
    o.rec = lambda stream, kind, **kw: ledger.append(rid, stream, {"kind": kind, **kw})
    assert o.close_gaps()[0]["gap"] == "v0-baseline" and runs.open_gaps(rid) == {}
    monkeypatch.setattr(gaps, "close", lambda d: (_ for _ in ()).throw(OSError("disk")))
    assert o.close_gaps() == [] and o.close_gaps() == []
    assert [r["kind"] for r in ledger.read(rid, "control")].count("gap_close_error") == 1


def test_the_audit_says_which_gaps_the_app_closed():
    from arc import audit
    rep = {"t": "now", "runs_read": 1, "base": "x", "service": {}, "homes": ["h"], "counts": {}, "findings": [],
           "gaps_closed": [{"run": "r1", "gap": "v0-baseline", "by": {"run": "fixedbench-inkling", "ref": "benchmark:abc"}}]}
    assert "blocking gaps closed by the app: r1 v0-baseline by fixedbench-inkling benchmark:abc" in audit.summary(rep, None)
