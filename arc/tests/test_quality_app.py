"""Benchmark scores on the Correctness tab: the owner's rule, worked out from counts; every fail stays."""
from __future__ import annotations


import pytest

from arc import ledger, quality_app as q


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r" / "ledger").mkdir(parents=True)
    return "r"


def _score(run, tag, bench, right, n, of=None, engine=None, root=None, **kw):
    ledger.append(run, "quality", {"kind": "benchmark_score", "tag": tag, "bench": bench, "engine": "resin" if engine else "vllm",
                                   "engine_commit": engine, "right": right, "n": n, "of": of or n, "measured_at": "2026-12-03 01:00:00", **kw})


@pytest.mark.parametrize("ours, ref, n, want, close", [  # one point (the owner, 2026-12-04 01:54; half a point before)
    (1271, 1270, 1319, "pass", False), (152, 153, 164, "pass", False), (192, 196, 204, "fail", False),
    (1262, 1275, 1319, "pass", True), (990, 1000, 1000, "pass", True), (989, 1000, 1000, "fail", True),
    (994, 1000, 1000, "pass", False)])
def test_at_most_one_point_below_passes(run, ours, ref, n, want, close):
    _score(run, "v", "gsm8k", ref, n)
    _score(run, "o", "gsm8k", ours, n, engine="e1")
    r = q.scores(run)["rows"][0]
    assert (r["result"], r["close"]) == (want, close) and r["diff"] == pytest.approx(100 * (ours - ref) / n)


def test_a_result_the_earlier_half_point_line_judged_otherwise_keeps_that_verdict_as_history(run):
    _score(run, "v", "gsm8k", 1000, 1000)
    _score(run, "o", "gsm8k", 994, 1000, engine="e1")  # 0.6 below: a pass now, a fail under the half-point line
    out = q.scores(run)
    r = out["rows"][0]
    assert r["result"] == "pass" and r["results_before"] == [{"points": 0.5, "from": "2026-12-03",
                                                              "until": "2026-12-04T01:54-0800", "result": "fail"}]
    assert out["limit_points"] == 1.0 and out["rules"][-1]["until"] is None


def test_without_a_finished_vllm_score_it_is_a_score_only(run):
    _score(run, "o", "humaneval", 160, 164, engine="e1")
    _score(run, "v", "humaneval", 12, 12, of=164)
    rows = q.scores(run)["rows"]
    assert [(r["result"], r["diff"]) for r in rows if r["ours"]] == [("score_only", None)]
    assert [r["result"] for r in rows if not r["ours"]] == ["not_finished"]


def test_every_engines_result_stays_the_worse_ones_too(run):
    _score(run, "v", "trace32k", 61, 68)
    for tag, right in (("a", 64), ("b", 59), ("c", 58)):
        _score(run, tag, "trace32k", right, 68, engine="e1")
    rows = q.scores(run)["rows"]
    assert sorted(r["ours"]["right"] for r in rows) == [58, 59, 64] and all(r["second_of"] == "long" for r in rows)


def test_luck_is_counted_question_by_question_and_needs_the_same_questions():
    a, b = {f"q{i}": int(i < 8) for i in range(10)}, {f"q{i}": int(i < 7) for i in range(10)}
    assert q.noise_points(a, b) == pytest.approx(196 * (0.1 / 10) ** 0.5, rel=1e-6)
    assert q.noise_points(a, {"q0": 1}) is None


def test_luck_is_left_out_when_the_graded_file_is_not_there(run):
    _score(run, "v", "gsm8k", 9, 10, source={"file": "runs/x/gone.json"})
    _score(run, "o", "gsm8k", 9, 10, engine="e1", source={"file": "runs/x/gone.json"})
    assert q.scores(run)["rows"][0]["noise"] is None


def test_a_run_stopped_at_the_clock_counts_neither_way(run):
    _score(run, "v", "trace32k", 61, 68)
    _score(run, "o", "trace32k", 59, 68, engine="e1")
    ledger.append(run, "quality", {"kind": "benchmark_stopped", "tag": "o", "bench": "trace32k", "unfinished": 5})
    r = q.scores(run)["rows"][0]
    assert (r["result"], r["unfinished"], r["diff"]) == ("stopped", 5, None) and r["ours"]["right"] == 59


def test_a_mark_changes_no_result(run):
    _score(run, "v", "trace32k", 61, 68)
    _score(run, "o", "trace32k", 58, 68, engine="e1")
    ledger.append(run, "quality", {"kind": "benchmark_mark", "tag": "o", "bench": "trace32k", "mark": "diagnostic", "by": "the lead", "why": "x"})
    r = q.scores(run)["rows"][0]
    assert r["result"] == "fail" and r["mark"]["mark"] == "diagnostic"

