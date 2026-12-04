"""The settings re-run: what it tries, its gate, and that nothing passes for lack of a measurement (arc/live)."""
from __future__ import annotations

import json

import pytest

from arc import ledger
from arc.live import gate as G
from arc.live import retune
from arc.spec import RunSpec

SPEC = RunSpec.model_validate({"model": "openai/gpt-oss-20b", "slo": {"p90_ttft": 1.5, "p90_intvty": 30.0},
                               "workload": {"kind": "fixed", "isl": 100, "osl": 100, "conc": [16]}})


def res(intvty=50.0, ttft=1.0, acc=0.90, n=200, **kw):
    return {"accuracy": {"eval": "gsm8k", "acc": acc, "n": n},
            "points": [{"conc": 16, "p90_intvty": intvty, "p90_ttft": ttft, "tput_per_gpu": 1000.0, "valid": True}], **kw}


def drill(cand, base, spec=SPEC):
    return G.gate(cand, base, spec, mode="deployed_only")


def test_the_owners_rule_is_the_default_and_the_other_mode_says_what_it_is():
    fast, full = res(intvty=55.0, acc=0.945), [1] * 189 + [0] * 11
    assert G.gate(fast, res(acc=0.945), SPEC, ref_correct=full)["pass"]
    v = G.gate(fast, res(acc=0.945), SPEC, ref_correct=[1] * 193 + [0] * 7)  # 96.5 against 94.5: the live proof's case
    assert not v["pass"] and "FAILS the owner's 1-point rule" in v["reason"] and "too few to tell" in v["reason"]
    assert G.gate(fast, res(acc=0.955), SPEC, ref_correct=full)["pass"]  # one point below the deployed engine: allowed
    assert not G.gate(fast, res(acc=0.96), SPEC, ref_correct=full)["pass"]
    assert not G.gate(fast, res(acc=0.945), SPEC)["pass"]  # no reference score: nothing passes for lack of one
    d = drill(fast, res(acc=0.945))
    assert d["pass"] and "NOT the owner's rule" in d["rule"] and d["owner_rule"]["pass"] is None
    assert G.resolves(1319) and not G.resolves(200)
    assert RunSpec(model="m/m").live.gate == "owner_rule"


SCORES = {"eval": "gsm8k", "n": 1319, "candidate_commit": "5a9873d", "candidate_right": 1272, "reference_right": 1270,
          "source": "scorecard"}


def test_scores_of_the_full_set_decide_and_only_for_the_engine_they_are_of():
    cand, base, c = res(intvty=55.0, acc=0.94), res(acc=0.945), "5a9873d" + "0" * 33
    v = G.gate(cand, base, SPEC, scores={**SCORES, "deployed_right": 1272}, commit=c)
    assert v["pass"] and v["owner_rule"]["pass"] and v["owner_rule"]["n"] == 1319 and v["score"]["n"] == 1319
    assert G.gate(cand, base, SPEC, scores={**SCORES, "deployed_right": 1285}, commit=c)["pass"]  # 0.99 points lower
    assert not G.gate(cand, base, SPEC, scores={**SCORES, "deployed_right": 1286}, commit=c)["pass"]  # 1.06 points
    assert not G.gate(cand, base, SPEC, scores={**SCORES, "candidate_right": 1256}, commit=c)["pass"]  # 1.06 points
    assert G.gate(cand, res(acc=0.94), SPEC, scores=SCORES, commit=c)["pass"]  # the deployed engine: the job's questions
    assert not G.gate(cand, res(acc=0.955), SPEC, scores=SCORES, commit=c)["pass"]
    for wrong, why in (({"candidate_commit": "1234567"}, "of engine 1234567"), ({"candidate_commit": ""}, "not 5a9873d"),
                       ({"candidate_commit": "5"}, "not 5a9873d"), ({"candidate_right": 1320}, "impossible"),
                       ({"reference_right": None}, "missing"), ({"n": True}, "missing or impossible"),
                       ({"deployed_right": -1}, "impossible")):
        v = G.gate(cand, res(acc=0.94), SPEC, scores={**SCORES, **wrong}, commit=c)
        assert not v["pass"] and why in v["reason"], (wrong, v["reason"])


def test_a_candidate_whose_deployed_score_is_given_only_times_both_engines(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(retune.runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(retune.release, "_git", lambda *a, **k: "5a9873d" + "0" * 33)
    monkeypatch.setattr("arc.agents.worktree", lambda rid, name, base, **k: (tmp_path / name, name))
    d = tmp_path / "runs" / "r1"
    (d / "artifacts" / "reference").mkdir(parents=True)
    (d / "artifacts" / "reference" / "oracle.json").write_text("{}")
    (d / "spec.json").write_text(SPEC.model_dump_json())
    ledger.append("r1", "releases", {"kind": "release_built", "version": "rel-1", "engine_commit": "c0", "line": "r1",
                                     "measured_config": {"prefix_cache": False}})
    ledger.append("r1", "releases", {"kind": "current", "version": "rel-1"})
    f = tmp_path / "t.jsonl"
    f.write_text("".join(json.dumps({"session_id": f"s{i}", "timestamp": i, "input_length": 600, "output_length": 90})
                         + "\n" for i in range(5)))
    for given, oracle in ((None, True), (1270, False)):
        monkeypatch.setattr(retune.runs, "run_id", lambda s, g=given: f"child-{g}")
        child = retune.engine("r1", "5a9873d", {**SCORES, "deployed_right": given}, f, None, conc=[4], run=False)
        job = json.loads((tmp_path / "runs" / child / "retune_job.json").read_text())
        assert bool(job["oracle_file"]) is oracle and job["gate"] == "owner_rule" and job["candidate"]["commit"].startswith("5a9873d")


def test_scores_claimed_for_another_commit_say_so():
    c = "5f60105" + "0" * 33
    claim = {"commit": "5f60105", "why": "only adds traffic recording"}
    v = G.gate(res(intvty=55.0), res(), SPEC, scores={**SCORES, "also_for": [claim]}, commit=c)
    assert v["pass"] and "scored on 5a9873d, and claimed to hold for 5f60105" in v["owner_rule"]["why"]
    for bad in ([{"commit": "5f60105", "why": " "}], [{"commit": "1234567", "why": "x"}], ["5f60105"], []):
        assert not G.gate(res(intvty=55.0), res(), SPEC, scores={**SCORES, "also_for": bad}, commit=c)["pass"]


def test_the_deployed_engines_score_is_the_one_this_run_measured_on_the_same_set():
    got = retune.with_deployed(SCORES, {"accuracy": {"acc": 0.9629, "n": 1319}})
    assert got["deployed_right"] == 1270 and got["deployed_source"]
    for base in ({"accuracy": {"acc": 0.945, "n": 200}}, {}, {"accuracy": None}):  # another set, or none: not checked
        assert "deployed_right" not in retune.with_deployed(SCORES, base)
    assert retune.with_deployed({**SCORES, "deployed_right": 5}, {"accuracy": {"acc": 1.0, "n": 1319}})["deployed_right"] == 5
    c = "5a9873d" + "0" * 33
    timed = {k: v for k, v in res(intvty=55.0).items() if k != "accuracy"}  # the candidate's job asked no question
    base = {**res(), "accuracy": {"eval": "gsm8k", "acc": 0.9629, "n": 1319}}
    assert G.gate(timed, base, SPEC, scores=retune.with_deployed(SCORES, base), commit=c)["pass"]
    assert not G.gate(timed, res(), SPEC, scores=retune.with_deployed(SCORES, res()), commit=c)["pass"]


def test_every_required_benchmark_must_pass_and_a_missing_one_is_never_passed(tmp_path):
    c = "5a9873d" + "0" * 33
    recs = []

    class O:
        def rec(self, stream, kind, **kw):
            recs.append((kind, kw))

        def check(self):
            pass
    child = retune.Child.__new__(retune.Child)
    child.o = O()
    f = tmp_path / "humaneval.json"
    he = {"eval": "humaneval", "n": 164, "candidate_commit": "5a9873d", "candidate_right": 153, "reference_right": 153}
    child.job = {"require": [str(f)], "require_until": 0}
    assert "could not be read" in child.required(c)  # not there in time: not passed
    f.write_text(json.dumps(he))
    assert child.required(c) is None  # a tie passes
    f.write_text(json.dumps({**he, "candidate_right": 152}))  # one of 164 is 0.6 points: inside the one-point rule
    assert child.required(c) is None
    f.write_text(json.dumps({**he, "candidate_right": 151}))  # two of 164 are 1.2 points
    assert "FAILS" in child.required(c)
    f.write_text(json.dumps({**he, "candidate_commit": "1234567"}))
    assert "of engine 1234567" in child.required(c)
    f.write_text("[1, 2]")
    assert "could not be read" in child.required(c)
    g, naps = tmp_path / "late.json", []

    def nap(s):
        naps.append(s)
        if len(naps) == 3:
            g.write_text(json.dumps(he))
    child.job = {"require": [str(g)], "require_until": retune.time.time() + 100}
    assert child.required(c, sleep=nap) is None and len(naps) == 3
    assert [k for k, _ in recs].count("phase_waiting") == 1 and recs[-1][1]["verdict"]["pass"]


def test_an_engine_candidate_is_measured_twice_beside_the_deployed_engine():
    calls = []

    def run(answers):
        def measure(which, tag):
            calls.append((which, tag))
            return answers[tag]
        return retune.try_engine(measure, lambda c, b: drill(c, b))
    out = run({"deployed": res(), "candidate-1": res(intvty=70.0), "candidate-2": res(intvty=70.0)})
    assert out["winner"] and [c[1] for c in calls] == ["deployed", "candidate-1", "candidate-2"]
    assert run({"deployed": res(), "candidate-1": res(intvty=70.0), "candidate-2": res()})["winner"] is None
    assert run({"deployed": {"error": "x"}})["winner"] is None


def test_the_fullest_reference_set_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    assert retune.oracle("r1") is None
    for name, n in (("reference", 200), ("reference-full", 1319)):
        d = tmp_path / "runs" / "r1" / "artifacts" / name
        d.mkdir(parents=True)
        (d / "oracle.json").write_text("{}")
        (d / "gsm8k.json").write_text(json.dumps({"ref_correct": [1] * n}))
    assert "reference-full" in retune.oracle("r1")


def test_the_gate_holds_score_slo_reliability_and_speed():
    base = res()
    ok = drill(res(intvty=55.0), base)
    assert ok["pass"] and "90.0 against the deployed engine's 90.0" in ok["reason"]
    for cand, why in ((res(intvty=55.0, acc=0.889), "at most 1 lower"), (res(intvty=29.0), "breaks the SLO"),
                      (res(intvty=55.0, ttft=1.6), "breaks the SLO"), (res(), "no gain"),
                      (res(intvty=48.0), "interactivity -4.0%"), (res(intvty=60.0, ttft=1.2), "TTFT x1.20"),
                      ({"error": "boom"}, "failed: boom"), (res(intvty=55.0, n=100), "different numbers"),
                      ({**res(intvty=55.0), "accuracy": None}, "not measured on both"),
                      ({**res(), "points": []}, "SLO"),
                      (res(intvty=55.0, server_failures=[{"class": "engine_exited", "at": 1, "conc": 16}]), "reliability FAIL")):
        v = drill(cand, base)
        assert not v["pass"] and why in v["reason"], (cand, v["reason"])
    assert drill(res(intvty=55.0, acc=0.89), base)["pass"]  # exactly one point lower is allowed
    assert drill(res(ttft=0.8), base)["pass"]  # TTFT alone can win
    assert not drill(res(intvty=55.0), {"error": "x"})["pass"]


def test_the_owners_rule_against_the_reference_engine_is_a_separate_answer():
    cand = res(intvty=55.0)
    assert drill(cand, res())["pass"]
    v = G.against_reference(cand, [1] * 190 + [0] * 10)
    assert v["pass"] is False and "FAILS" in v["why"] and v["drop_points"] == 5.0
    assert G.against_reference(cand, [1] * 180 + [0] * 20)["pass"] is True
    assert G.against_reference(cand, None)["pass"] is None and G.against_reference(cand, [1])["pass"] is None


def test_what_changed_in_the_traffic_says_what_is_tried_first():
    cur = {"prefix_cache": False, "max_batch": 64, "chunk": 8192, "gmu": 0.9, "enable_overlap": True}
    first = [c["settings"] for c in retune.candidates(cur, ["reuse_share", "prompt_tokens"])]
    assert first[0] == {"prefix_cache": True} and {"chunk": 4096} in first[:3]
    assert retune.candidates(cur, ["inflight"])[0]["settings"] == {"max_batch": 128}
    allc = [c["settings"] for c in retune.candidates(cur, [])]
    assert len(allc) == len({json.dumps(c) for c in allc}) and {} not in allc
    assert not any("draft_tokens" in c or "ARC_ROUTER_MODE" in c for c in allc)  # a lane off, and not a speed setting


def _search(results, max_jobs=5, moved=("reuse_share",)):
    calls = []

    def measure(settings, tag):
        calls.append((tag, settings))
        return results(settings, tag)
    cur = {"prefix_cache": False, "max_batch": 64, "chunk": 8192, "gmu": 0.9, "enable_overlap": True}
    out = retune.search(cur, list(moved), measure, lambda c, b: drill(c, b), max_jobs=max_jobs)
    return out, calls


def test_the_winner_is_measured_twice_and_the_jobs_are_bounded():
    out, calls = _search(lambda s, t: res(intvty=70.0) if s.get("prefix_cache") else res())
    assert out["winner"] == {"prefix_cache": True} and len(calls) == 5
    assert [c[0] for c in calls][0] == "deployed" and calls[-1] == ("again-4", {"prefix_cache": True})


def test_a_setting_that_wins_once_and_not_twice_is_not_released():
    out, calls = _search(lambda s, t: res(intvty=70.0) if s.get("prefix_cache") and t.startswith("try") else res())
    assert out["winner"] is None and "not twice" in out["why"]


def test_nothing_is_released_when_the_deployed_engine_could_not_be_measured():
    out, calls = _search(lambda s, t: {"error": "no GPU"})
    assert out["winner"] is None and len(calls) == 1


# ---- static mode -----------------------------------------------------------------------------------------------------
def test_captured_traffic_becomes_a_child_run_of_the_deployed_one(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(retune.runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(retune.runs, "run_id", lambda s: "child")
    d = tmp_path / "runs" / "r1"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(SPEC.model_dump_json())
    ledger.append("r1", "releases", {"kind": "release_built", "version": "rel-1", "engine_commit": "c0", "line": "r1",
                                     "measured_config": {"prefix_cache": False, "topology": {}, "context": 1}})
    ledger.append("r1", "releases", {"kind": "current", "version": "rel-1"})
    rows = [{"session_id": f"s{i}", "timestamp": i, "input_length": 600, "output_length": 100, "hash_ids": [i, 1000 + i]}
            for i in range(50)]
    f = tmp_path / "mine.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert retune.static("r1", f, None, conc=[4], run=False, src=tmp_path) == "child"
    child = RunSpec.model_validate_json((tmp_path / "runs/child/spec.json").read_text())
    job = json.loads((tmp_path / "runs/child/retune_job.json").read_text())
    assert child.origin.parent == "r1" and child.workload.kind == "trace" and child.workload.conc == [4]
    assert (tmp_path / "runs/child/inputs/trace.jsonl").read_text() == f.read_text()
    assert job["deployed"] == {"prefix_cache": False, "context": 1} and child.release.deploy is False
    from arc.tests.test_live import simulate, window_lines
    tele = tmp_path / "tele" / "requests"
    tele.mkdir(parents=True)
    recs = simulate("chat", 1, 1000.0, 900.0)
    (tele / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    retune.runs.run_id = lambda s: "child2"
    assert retune.static("r1", None, tmp_path / "tele", run=False, src=tmp_path) == "child2"
    assert len((tmp_path / "runs/child2/inputs/trace.jsonl").read_text().splitlines()) == len(recs)
    (tele / "b.jsonl").write_text("not json\n" * len(recs))
    with pytest.raises(SystemExit, match="can't be used"):
        retune.static("r1", None, tmp_path / "tele", run=False, src=tmp_path)

