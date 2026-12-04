"""Config search in a dry run (arc/orchestrator.py tune, mock engine): the planted best is found and becomes the
baseline, a numerics setting needs the fidelity gate, the budget holds, and a lever is credited only over the tuned
baseline. The mock engine's settings response is arc/mocks.py SETTING_EFFECT.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_config_search_dry.py
"""
from __future__ import annotations

import pytest

from arc.tests.test_acceptance_dsv41 import _script, home  # noqa: F401  (the fixture)

SPEC = {"model": "openai/gpt-oss-20b", "dry_run": True, "workload": {"conc": [8]}, "budget_usd": 800,
        "timeline_h": 168}

SCENARIO = r'''
import json, subprocess
from pathlib import Path
from arc import agents, ledger
for name in ("feasibility", "reference", "engine", "accounting"):
    o.current = name
    res, summary = getattr(o, f"p_{name}")()
    o.rec("phases", "phase_done", phase=name, result=res, summary=summary[:600])
if MODE == "no_gate":  # a run without the reference oracle has no fidelity gate
    _result = o.result
    o.result = lambda ph: ({k: v for k, v in _result(ph).items() if k != "oracle_file"} if ph == "reference"
                           else _result(ph))
if MODE == "tiny_budget":  # the operator's setting, as state/operator.json would give it
    from arc import config_search
    _settings = config_search.settings
    config_search.settings = lambda: {**_settings(), "budget_frac": 0.002}
integ, _ = o.integration()


def lane(name, files):
    """A lane's change on the integration head: files written in its own checkout, measured and judged."""
    wt, _ = agents.worktree(o.rid, name, agents.head(integ), sparse=o.sparse)
    for rel, body in files.items():
        (Path(wt) / rel).parent.mkdir(parents=True, exist_ok=True)
        (Path(wt) / rel).write_text(json.dumps(body))
    v = o.judge(o.engine_job(wt, tag=name, diagnostic=False))
    return {"verdict": v["verdict"], "delta": v["perf"]["delta_pct"]}


def batch_only():  # an agent's "lever" that only raises the batch limit: a setting in disguise
    cfg = json.loads((integ / "arc_engine.json").read_text()) if (integ / "arc_engine.json").is_file() else {}
    return {"arc_engine.json": {**cfg, "max_batch": 128}}


REAL = {"arc_levers/host.json": {"slug": "host", "phase": "host gap", "gap_cut": 0.6}}
before = {"batch": lane("lane-batch-0", batch_only()), "real": lane("lane-real-0", REAL)}
spent0 = o.spent()
t = o.tune("initial")
again = o.tune("initial")  # once per key
after = {"batch": lane("lane-batch-1", batch_only()), "real": lane("lane-real-1", REAL)}
tune = ledger.read(o.rid, "tune")
points = [r for r in tune if r["kind"] == "config_point"]
cfg = json.loads((integ / "arc_engine.json").read_text()) if (integ / "arc_engine.json").is_file() else {}
base = [r for r in ledger.read(o.rid, "loop") if r["kind"] == "config_baseline"]
print(json.dumps({
    "adopted": (t.get("adopted") or {}).get("settings"), "stop": t["stop"], "refused": t["refused"],
    "knobs": t["knobs"], "spent": t["spent_usd"], "budget": t["budget_usd"], "run_spent": o.spent() - spent0,
    "same_record": again["t"] == t["t"], "changed": [p["changed"] for p in points],
    "rejected": [r for r in tune if r["kind"] == "config_rejected"], "engine_cfg": cfg,
    "baseline_is_tuned": bool(base) and o.baseline() == base[-1]["result"],
    "kb": [r["finding"]["kind"] for r in ledger.read(o.rid, "kb") if r["kind"] == "finding"
           and "/config_search/" in r["finding"]["id"]],
    "before": before, "after": after}))
'''


def _run(home, mode, spec=None):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {**SPEC, **(spec or {})})
    return _script(home, rid, f"MODE = {mode!r}\n" + SCENARIO)


@pytest.fixture(scope="module")
def gate_run(home):  # noqa: F811  (one gate-mode run, read by the two tests below)
    return _run(home, "gate")


def test_finds_the_planted_best_and_makes_it_the_baseline(gate_run):
    r = gate_run
    assert r["adopted"] == {"max_batch": 128, "chunk": 4096}, r["stop"]
    assert r["engine_cfg"]["max_batch"] == 128 and r["engine_cfg"]["chunk"] == 4096  # lanes branch from it
    assert r["baseline_is_tuned"]
    assert r["same_record"]
    assert r["kb"] == ["measurement"]
    assert r["spent"] <= r["budget"] + 1e-6 and r["run_spent"] >= r["spent"] - 1e-6


def test_a_lever_is_credited_only_over_the_tuned_baseline(gate_run):
    r = gate_run
    assert r["before"]["batch"]["verdict"] == "confirmed"  # the mis-credit: a setting judged against defaults
    assert r["after"]["batch"]["verdict"] == "neutral" and abs(r["after"]["batch"]["delta"]) < 3
    assert r["after"]["real"]["verdict"] == "confirmed"  # a real lever still counts, for its own gain


def test_a_numerics_setting_is_refused_without_the_fidelity_gate(home):  # noqa: F811
    r = _run(home, "no_gate")
    why = {x["knob"]: x["why"] for x in r["refused"]}
    assert "no fidelity gate" in why["chunk"] and "no fidelity gate" in why["prefix_cache"]
    assert "chunk" not in r["knobs"] and not any("chunk" in c for c in r["changed"])  # never even measured
    assert r["adopted"] == {"max_batch": 128}


def test_a_numerics_setting_that_fails_the_gate_is_not_adopted(home):  # noqa: F811
    r = _run(home, "gate", {"lanes": {"specdec": True}})  # draft tokens: the fastest setting, and it loses 2 points
    assert any("draft_tokens" in c for c in r["changed"])
    bad = [x for x in r["rejected"] if "draft_tokens" in x["settings"]]
    assert bad and "points below the reference's" in bad[0]["reason"]  # the score rejects it (it was the KL gate)
    assert r["engine_cfg"].get("draft_tokens", 0) == 0  # its commit was reverted
    assert r["adopted"] == {"max_batch": 128}  # the winner's speed-only part, confirmed in the same search


def test_the_search_respects_its_budget(home):  # noqa: F811
    r = _run(home, "tiny_budget")
    assert r["stop"].startswith("budget") and r["changed"] == [] and r["spent"] == 0
    assert r["adopted"] is None and r["engine_cfg"].get("max_batch", 64) == 64


def test_a_sparse_lane_checkout_has_the_tuned_settings_file(home):  # noqa: F811
    """A dry run's sparse checkout keeps every top-level file, arc_engine.json among them. Before git 2.35,
    `sparse-checkout set --cone` took "--cone" for a folder and dropped them all: lanes then ran the default settings
    and were judged against the tuned baseline."""
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, SPEC)
    r = _script(home, rid, r'''
import json, subprocess
from pathlib import Path
from arc import agents
integ, _ = o.integration()
(integ / "arc_engine.json").write_text(json.dumps({"max_batch": 128}))
subprocess.run(["git", "add", "--sparse", "arc_engine.json"], cwd=str(integ), check=True)
subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "settings"], cwd=str(integ), check=True)
got = {}
for name, make in (("wt", agents.worktree), ("clone", agents.lane_clone)):
    p, _ = make(o.rid, f"sparse-{name}", agents.head(integ), sparse=True)
    f = Path(p) / "arc_engine.json"
    got[name] = {"settings": json.loads(f.read_text()) if f.is_file() else None, "sparse": not (Path(p) / "web").exists()}
print(json.dumps(got))
''')
    for name in ("wt", "clone"):
        assert r[name]["settings"] and r[name]["settings"]["max_batch"] == 128, (name, r)
        assert r[name]["sparse"], "still a sparse checkout"


# ---- what a setting must pass to be adopted, and what a search point must be to count ----------------------------------
GUARDED = r'''
import json
from arc import ledger
for name in ("feasibility", "reference", "engine", "accounting"):
    o.current = name
    res, summary = getattr(o, f"p_{name}")()
    o.rec("phases", "phase_done", phase=name, result=res, summary=summary[:600])
FAIL = [{"class": "engine_exited", "at": "t", "t": 1.0, "conc": 8, "restarted": True}]
seen, real_job, real_engine = [], o.job, o.engine_job
def job(name, params, tag, gpu=True):
    res = real_job(name, params, tag, gpu)
    if params.get("search"):
        seen.append(params)
        mb = params["engine_config"]["max_batch"]
        if MODE == "point_crashes" and mb == 128:
            res["server_failures"] = FAIL
        if MODE == "point_invalid" and mb == 128:
            res["points"] = [{**p, "valid": False, "invalid_reason": "20% of requests failed"} for p in res["points"]]
    return res
def engine_job(src, tag, diagnostic):
    res = real_engine(src, tag, diagnostic)
    if MODE == "adoption_crashes":
        res["server_failures"] = FAIL
    return res
o.job, o.engine_job = job, engine_job
if MODE == "preset":  # what the engine recorded it runs: the preset's 128, where the search's own default says 64
    base = o.baseline()
    o.baseline = lambda: {**base, "engine_config": {"max_batch": 128, "chunk": 8192, "gmu": 0.95}}
t = o.tune("initial")
tune = ledger.read(o.rid, "tune")
print(json.dumps({"adopted": (t.get("adopted") or {}).get("settings"), "incumbent": t["incumbent"],
                  "rejected": [r for r in tune if r["kind"] == "config_rejected"], "layouts": ["layout" in p for p in seen],
                  "errors": [p["error"] for p in tune if p["kind"] == "config_point" and p.get("error")]}))
'''


def _guarded(home, mode):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    return _script(home, _create(home, SPEC), f"MODE = {mode!r}\n" + GUARDED)


def test_a_setting_whose_engine_failed_under_its_full_measurement_is_not_adopted(home):  # noqa: F811
    r = _guarded(home, "adoption_crashes")
    assert r["adopted"] is None and r["rejected"] and all("reliability FAIL" in x["reason"] for x in r["rejected"])


@pytest.mark.parametrize("mode, said", [("point_crashes", "reliability FAIL: engine_exited"),
                                        ("point_invalid", "20% of requests failed")])
def test_a_search_point_that_crashed_or_is_not_valid_is_an_error_not_a_score(home, mode, said):  # noqa: F811
    r = _guarded(home, mode)  # max_batch 128 is the fastest setting, and its points fail
    assert r["errors"] and all(said in e for e in r["errors"])
    assert "max_batch" not in (r["adopted"] or {}) or r["adopted"]["max_batch"] != 128


def test_the_search_starts_from_what_the_engine_runs_and_uses_the_runs_layout(home):  # noqa: F811
    r = _guarded(home, "preset")
    assert (r["incumbent"]["max_batch"], r["incumbent"]["gmu"]) == (128, 0.95) and r["layouts"] and all(r["layouts"])
