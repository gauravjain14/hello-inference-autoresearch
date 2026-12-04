"""Benchmark files become ledger records: counted, named by engine, with corrections next to them and nothing edited."""
from __future__ import annotations

import json

import pytest

from arc import bench_records as br
from arc import ledger


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / br.BENCH).mkdir(parents=True)
    trees = {"aaaaaaa": "T1", "bbbbbbb": "T1", "ccccccc": "T2"}
    monkeypatch.setattr(br, "engine_tree", lambda c: trees.get(str(c or "")[:7], ""))
    monkeypatch.setattr(br, "_git", lambda *a: "")  # no scorecard and no commit messages here
    monkeypatch.setattr(br, "ENGINES", {br.INKLING: ("aaaaaaa",), br.DEEPSEEK: ()})
    return tmp_path


def _write(home, name, d):
    (home / "runs" / br.BENCH / f"{name}.json").write_text(json.dumps(d))


def _speed(commit="bbbbbbb", **p):
    return {"tag": "speed-inkling-ours-c16-x", "commit": commit, "app_id": "ap-1", "ended_at": "2026-12-03 05:13:26",
            "result": {"points": [{"conc": 16, "mode": "fast", "duration_s": 600, "tput_per_gpu": 10.0, "p90_intvty": 1.0, "requests": 45,
                                   "errors": 1, "valid": False, "invalid_reason": "1/46 requests failed",
                                   "note": "short smoke duration 600 s; not a comparable fast-mode point", **p}]}}


def _points(home):
    return ledger.read(br.INKLING, "points")


def test_a_point_keeps_its_own_label_and_the_corrections_stand_next_to_it(home):
    _write(home, "speed-inkling-ours-c16-x", _speed())
    assert br.append(home) == 3
    point, mode, engine = _points(home)
    assert point["mode"] == "fast" and point["commit"] == "bbbbbbb" and point["valid"] is False and point["requests"] == 45
    assert point["source"]["file"].endswith("speed-inkling-ours-c16-x.json") and len(point["source"]["sha256"]) == 64
    assert mode["kind"] == "agentx_point_correction" and mode["mode"] == "short (600 s)"
    assert engine["commit"] == "aaaaaaa" and "bbbbbbb" in engine["why"]


def test_a_second_run_adds_nothing_and_a_changed_file_adds_records(home):
    _write(home, "speed-inkling-ours-c16-x", _speed())
    first = br.append(home)
    assert br.append(home) == 0
    _write(home, "speed-inkling-ours-c16-x", _speed(tput_per_gpu=11.0))
    assert br.append(home) == first
    pts = [r for r in _points(home) if r["kind"] == "agentx_point"]
    assert [p["tput_per_gpu"] for p in pts] == [10.0, 11.0]  # the old record is still there


def test_an_engine_with_other_code_keeps_its_own_name(home):
    _write(home, "speed-inkling-ours-c16-x", _speed(commit="ccccccc"))
    br.append(home)
    assert [r for r in _points(home) if r.get("commit") == "aaaaaaa"] == []


def test_a_start_that_crashed_is_a_record_too(home):
    _write(home, "speed-inkling-ours-c16-y", {"tag": "speed-inkling-ours-c16-y", "commit": "aaaaaaa", "conc": [16], "error": "TypeError", "ended_at": "2026-12-03 04:28:21", "result": {}})
    br.append(home)
    assert _points(home)[0]["kind"] == "agentx_failed" and _points(home)[0]["reason"] == "TypeError"


def _graded(rows, acc, n=None, of=None):
    return {"inkling-ours-1|gsm8k|1": {"rows": rows, "n": n or len(rows), "of": of or len(rows), "errors": 0, "cut_off": 1, "acc": acc}}


def test_scores_are_counted_from_the_answers_and_must_agree_with_the_files_own_score(home):
    _write(home, "inkling-ours-1", {"tag": "inkling-ours-1", "engine_commit": "bbbbbbb", "result": {"worker": {"session": [{"bench": "gsm8k", "max_tokens": 8192}]}}})
    rows = [["q/0", 1, "stop", 9, 1], ["q/1", 0, "stop", 9, 1], ["q/2", 0, "length", 9, 0]]  # two finished, one is right
    _write(home, "graded-inkling-1", _graded(rows, 1 / 3))
    br.append(home)
    r = ledger.read(br.INKLING, "quality")[0]
    assert (r["right"], r["n"], r["of"], r["limit"], r["engine_commit"]) == (1, 3, 3, 8192, "aaaaaaa")
    _write(home, "graded-inkling-2", _graded(rows, 2 / 3))
    with pytest.raises(ValueError, match="own score"):
        br.append(home)


def test_the_fullest_grading_of_a_run_counts(home):
    _write(home, "graded-inkling-1", _graded([["q/0", 1, "stop", 9, 1]], 1.0, n=1, of=2))
    _write(home, "graded-inkling-2", _graded([["q/0", 1, "stop", 9, 1], ["q/1", 1, "stop", 9, 1]], 1.0))
    assert [(r["right"], r["n"], r["of"]) for _, s, r in br.pending(home) if s == "quality"] == [(2, 2, 2)]


def test_the_limit_is_read_from_the_answers_that_were_cut_off(home):
    _write(home, "inkling-ours-1", {"tag": "inkling-ours-1", "engine_commit": "bbbbbbb", "result": {"worker": {"session": [{"bench": "gsm8k"}]}}})
    _write(home, "graded-inkling-1", _graded([["q/0", 1, "stop", 9, 1], ["q/1", 0, "length", 8192, 0]], 0.5))
    recs = [r for _, s, r in br.pending(home) if s == "quality"]
    assert [r["limit"] for r in recs if r["kind"] == "benchmark_limit"] == [8192]


def test_what_the_scorecard_says_changed_is_kept_in_its_own_words(home, monkeypatch):
    doc = "## The pass rule changed during the work\n\n1. first\n\n## Next\n\n**HumanEval: the test changed after a first result** (x)\n- why\n\n- Before the runs\n"
    monkeypatch.setattr(br, "_git", lambda *a: doc if a[0] == "show" else "abc1234")
    recs = {(run, r["bench"]): r for run, s, r in br.pending(home) if r["kind"] == "benchmark_note"}
    assert recs[(br.INKLING, "humaneval")]["text"].endswith("- why") and (br.DEEPSEEK, "rule") in recs
    assert "Next" not in recs[(br.INKLING, "rule")]["text"] and "abc1234" in recs[(br.INKLING, "rule")]["source"]["file"]


def test_a_test_that_is_still_running_is_not_a_crash(home):
    _write(home, "speed-inkling-ours-c16-z", {"tag": "speed-inkling-ours-c16-z", "commit": "aaaaaaa", "conc": [16], "started_at": "2026-12-03 10:08:44"})
    assert br.append(home) == 0


def test_the_one_user_test_is_counted_from_its_runs_and_a_failed_half_is_kept(home, monkeypatch):
    monkeypatch.setattr(br, "EXTERNAL", home / "ext.json")
    (home / "ext.json").write_text(json.dumps({"name": "x/y", "url": "https://x", "file": "README.md", "read_at": "t", "sha256": "s", "lines": [
        "| | 4 x GB300 (TP4) | 8 x B300 (TP8) |", "| **Decode** (coding) | **1,740 tokens/s** | **2,060 tokens/s** |", "| **Step time** | **3.30 ms** | **2.71 ms** |"]}))
    d = home / "runs" / br.DEEPSEEK / "artifacts" / "oneuser"
    d.mkdir(parents=True)
    run = lambda v: {"decode_tok_s": v, "step_ms_gpu": 13.8, "tokens_per_step": 5.3, "first_s": 0.16, "tokens": 9, "same_text_as_first": True}  # noqa: E731
    (d / "t-oneuser.json").write_text(json.dumps({"tag": "t", "commit": "aaaaaaa", "overlap_on": {"tetris": [run(380.0), run(390.0), run(384.0)], "long": [{"prompt_tokens": 1000319, "first_s": 46.1}]},
                                                  "overlap_off": {"ok": False, "errors": {"1": "x"}}}))
    br.append(home)
    ours, ext = ledger.read(br.DEEPSEEK, "oneuser")
    assert ours["runs"] == 3 and ours["decode_tok_s"] == {"min": 380.0, "median": 384.0, "max": 390.0} and ours["overlap_off"]["ok"] is False
    assert ext["rows"]["decode (coding)"] == "1,740 tokens/s" and ext["words"] == "their own number, not run by us, on 4x GB300"
    assert br.append(home) == 0
