"""The decision step inside the real orchestrator (dry run, no GPU): what it chose, what it left out and why is in the
ledger and in the turning-points view, and the planted layouts are really 'tried' on the mock engine.

    bash logs/suite_slot.sh timeout 900 /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_decider_dry.py
"""
from __future__ import annotations

import json

import pytest

from arc.tests.test_launcher_dry import _launch, _stream, home  # noqa: F401 (home: the clone fixture)

DSV41 = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "H200", "count": 4}, "dry_run": True,
         "workload": {"kind": "agentx", "mode": "fast", "conc": [16]}, "budget_usd": 300, "timeline_h": 168, "max_rounds": 2}


def _plan(tmp, **kw):
    f = tmp / "decide.json"
    f.write_text(json.dumps({"runner": True, **kw}))  # runner: keeps these tests independent of the registry
    return {"ARC_DECIDE_PLAN": str(f)}


def _decide(home, rid, *kinds):  # noqa: F811
    return [r for r in _stream(home, rid, "decide") if r["kind"] in kinds]


@pytest.fixture(scope="module")
def decided(home, tmp_path_factory):  # noqa: F811
    # planted: splitting a prompt costs time the model knows nothing about, so its first guess is wrong
    rid = _launch(home, {**DSV41, "decide": {"enabled": True, "layout_tries": 5, "k": 2}},
                  env=_plan(tmp_path_factory.mktemp("plan"), true={"split_ms": 250.0}))
    return home, rid


def test_every_round_writes_what_it_chose_and_what_it_left_out(decided):
    home, rid = decided
    rounds = _decide(home, rid, "round")
    assert rounds
    for r in rounds:
        assert r["n_candidates"] == len(r["try"]) + len(r["skip"]) + len(r["watch"]) and r["n_candidates"] > 20
        assert all(c["reason"] and c["why"] for c in r["try"] + r["skip"] + r["watch"])
    assert {c["type"] for c in rounds[0]["try"] + rounds[0]["skip"] + rounds[0]["watch"]} >= {"layout", "kernel", "fusion"}


def test_the_layouts_were_tried_the_first_guess_was_wrong_and_the_loop_recovered(decided):
    home, rid = decided
    miss, stop = _decide(home, rid, "loop_miss"), _decide(home, rid, "loop_stop")[0]
    assert len(miss) >= 3 and any(not r["inside_band"] for r in miss)
    assert stop["best"].startswith("ADP4-chunk8192") and stop["best_tok_s_gpu"] > 1.1 * stop["now_tok_s_gpu"]
    assert stop["skipped"] and all("skipped:" in v for v in stop["skipped"].values())


def test_a_tried_layout_is_an_ordinary_gated_result(decided):
    home, rid = decided
    gates = {r["lever"]: r for r in _stream(home, rid, "gate") if r.get("lane") == "layout"}
    tried = [r for r in _decide(home, rid, "layout_result") if r["verdict"] != "neutral" or not r["layout"].startswith("ADP4-chunk2048")]
    assert gates and {r["title"] for r in tried} == set(gates)
    for g in gates.values():
        assert g["verdict"] in ("confirmed", "neutral", "rejected") and g["reason"] and g["points"] and g["accuracy"]["acc"]
    cands = [r for r in _stream(home, rid, "points") if r.get("role") == "candidate" and str(r["tag"]).startswith("layout-")]
    assert len(cands) >= len(gates)


def test_the_run_switches_to_the_winner_and_measures_it_again_in_force(decided):
    home, rid = decided
    kinds = [r["kind"] for r in _decide(home, rid, "layout_adopted", "layout_confirmed", "layout_rolled_back")]
    assert kinds == ["layout_adopted", "layout_confirmed"]
    base = [r for r in _stream(home, rid, "loop") if r["kind"] == "layout_baseline"]
    assert len(base) == 1 and base[0]["verdict"] == "confirmed" and base[0]["result"]["points"]
    import os
    import subprocess
    import sys
    from arc.tests.test_launcher_dry import _env
    out = subprocess.run([sys.executable, "-c", f"import json; from arc import steering; print(json.dumps(steering.deployed_plan('{rid}')))"],
                         cwd=home, env={**os.environ, **_env(home)}, capture_output=True, text=True, check=True).stdout
    dep = json.loads(out)
    assert dep["chosen"].startswith("decide:ADP4-chunk8192") and dep["pools"][0]["chunk"] == 8192


def test_a_layout_that_crashes_is_recorded_and_never_tried_again(home, tmp_path):  # noqa: F811
    rid = _launch(home, {**DSV41, "max_rounds": 1, "decide": {"enabled": True, "layout_tries": 4}}, env=_plan(tmp_path, bad={"DP2CP2": "crash"}))
    failed = _decide(home, rid, "loop_failed")
    assert failed and all("planted: the engine crashed" in r["reason"] for r in failed)
    assert len({r["layout"] for r in failed}) == len(failed)
    assert not _decide(home, rid, "loop_stop")[0]["best"].startswith("DP2CP2")


def test_a_fast_layout_with_wrong_answers_can_never_win(home, tmp_path):  # noqa: F811
    rid = _launch(home, {**DSV41, "max_rounds": 1, "decide": {"enabled": True, "layout_tries": 4}}, env=_plan(tmp_path, bad={"DP2CP2": "wrong", "CP4": "wrong"}))
    bad = [r for r in _decide(home, rid, "layout_result") if not r["layout"].startswith("ADP4")]
    assert bad and all(r["verdict"] == "rejected" and r["measured"]["eligible"] is False for r in bad)
    fastest = max(_decide(home, rid, "layout_result"), key=lambda r: r["measured"]["tok_s_gpu"])
    assert fastest["layout"] == bad[0]["layout"]  # it really was the fastest
    assert _decide(home, rid, "loop_stop")[0]["best"].startswith("ADP4")


@pytest.mark.parametrize("how", ["crash", "slow"])
def test_a_switch_that_fails_in_force_is_rolled_back(home, tmp_path, how):  # noqa: F811
    rid = _launch(home, {**DSV41, "max_rounds": 1, "decide": {"enabled": True, "layout_tries": 4}}, env=_plan(tmp_path, bad_confirm=how))
    assert [r["kind"] for r in _decide(home, rid, "layout_adopted", "layout_confirmed", "layout_rolled_back")] == ["layout_adopted", "layout_rolled_back"]
    back = _decide(home, rid, "layout_rolled_back")[0]
    assert ("crashed" if how == "crash" else "interactivity") in back["reason"]
    assert not [r for r in _stream(home, rid, "loop") if r["kind"] == "layout_baseline"]
    lv = [r for r in _stream(home, rid, "levers") if r["kind"] == "lever_status" and r["lever"] == back["lever"]]
    assert lv[-1]["status"] == "failed"


def test_a_layout_the_engine_job_cannot_run_is_refused_on_record_and_never_tried(home):  # noqa: F811
    """No plan is planted here: the real registry, the real settings file and the real layout rules decide."""
    rid = _launch(home, {**DSV41, "max_rounds": 1, "decide": {"enabled": True, "layout_tries": 2}})
    r = _decide(home, rid, "round")[0]
    ref = _decide(home, rid, "layouts_refused")
    assert r["layouts_blocked"] or (ref and all("no setting for it" in v for v in ref[0]["refused"].values()))
    tried = {str(j.get("tag")) for j in _stream(home, rid, "jobs") if str(j.get("tag") or "").startswith("layout-")}
    assert not any(t.endswith("8192-8192") for t in tried)


def test_the_levers_it_wants_come_first(decided):
    home, rid = decided
    start = next(r for r in _stream(home, rid, "loop") if r["kind"] == "round_start")
    first = next(r for r in _stream(home, rid, "decide") if r["kind"] == "round")
    wanted = {c["lever"] for c in first["try"] if c["lever"]}
    if wanted:
        assert start["ranked"][0]["lever"] in wanted


def test_the_turning_points_view_shows_the_decisions(decided, monkeypatch):
    home, rid = decided
    from arc import inflections, ledger
    monkeypatch.setattr(ledger, "ROOT", home)
    d = inflections.inflections(rid)
    assert d["decisions"] and d["decisions"][0]["skip"] and d["decisions"][0]["skip"][0]["reason"]
    assert d["layouts_tried"] and all(x["predicted"] for x in d["layouts_tried"])
    sw = [e for e in d["events"] if e["approach"] == "layout" and e["kind"] == "merged"]
    assert len(sw) == 1 and sw[0]["turning"] and sw[0]["points"]


def test_it_is_off_by_default_and_then_writes_nothing(home):  # noqa: F811
    rid = _launch(home, {**DSV41, "max_rounds": 1})
    assert not _stream(home, rid, "decide")


def test_a_model_the_step_model_never_saw_gets_no_layout_predictions(home):  # noqa: F811
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 100, "timeline_h": 168, "dry_run": True, "max_rounds": 1,
                         "workload": {"conc": [1, 8]}, "decide": {"enabled": True, "layout_tries": 5}})
    r = [x for x in _stream(home, rid, "decide") if x["kind"] == "round"]
    assert r and "one GPU" in r[0]["layouts_blocked"]
    assert not [x for x in _stream(home, rid, "decide") if x["kind"].startswith("loop_")]


def test_a_layout_that_was_measured_is_not_proposed_again(decided):
    home, rid = decided
    s = _stream(home, rid, "decide")
    measured = {"layout:" + r["layout"] for r in s if r["kind"] == "layout_result"}
    assert measured
    for r in (x for x in s if x["kind"] == "round"):
        assert not measured & {c["id"] for c in r["try"]}
        assert all("already tried: measured" in c["reason"] for c in r["skip"] if c["id"] in measured)


def test_the_kernel_loop_takes_its_tasks_from_the_decision(home):  # noqa: F811
    """The real kernel loop in a dry run, with the decision step on: each round's picks are the first of its order."""
    from arc.tests.test_kernel_loop_dry import MOE, NONE, _create as create, _k, _run, _spec
    rid = create(home, {**_spec(max_rounds=3), "decide": {"enabled": True}})
    p = _run(home, rid, {MOE: [{"kind": "good", "cut": 0.4}, *NONE]})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    orders = {r["round"]: r for r in _stream(home, rid, "decide") if r["kind"] == "kernel_order"}
    starts = _k(home, rid, "round_start")
    assert starts and orders
    for s in starts:
        first = orders[s["round"]]["order"][0]
        assert first["site"] in s["picks"] and s["arms"][first["site"]]["approach"] == first["approach"]
    assert any(r["verdict"] == "merged" and r["site"] == MOE for r in _k(home, rid, "task_done"))
    spots = orders[1]["hot_spots"]
    assert spots and all(x["asked"] and x["pick"] for x in spots)
