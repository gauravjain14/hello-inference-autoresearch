"""The app completeness audit (arc/audit.py): each gap class found on a made-up service over made-up records, and none
where the page shows what the records hold."""
from __future__ import annotations

import json
from pathlib import Path

from arc import audit as A

INK = {"model": "thinkingmachines/Inkling-2-Mini", "hardware": {"gpu": "H200", "count": 1}}


def _run(home: Path, rid: str, spec: dict | None = None, streams: dict | None = None) -> Path:
    d = home / "runs" / rid
    (d / "ledger").mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps(spec or INK))
    for stream, recs in (streams or {}).items():
        (d / "ledger" / f"{stream}.jsonl").write_text("".join(json.dumps({"rec": r}) + "\n" for r in recs))
    return d


def _service(pages: dict):
    runs = [{"id": rid, "model": INK["model"], "hardware": INK["hardware"], "home": None} for rid in pages]

    def get(base, path):
        if path == "/app/stage-runs":
            return {"runs": runs}
        if path == "/app/runs":
            return {"runs": []}
        if path == "/openapi.json":
            return {"paths": {"/app/health": {"get": {}}, "/app/runs/{rid}/stages": {"get": {}},
                              "/app/runs/{rid}/v2": {"get": {}}, "/app/runs/{rid}/steer": {"post": {}},
                              "/app/runs/{rid}/events": {"get": {}}, "/app/x/{tag}": {"get": {}}}}
        return pages[path.split("/")[3]]
    return get


def _stage(sid, key=None, findings=(), state="done", **kw):
    return {"id": sid, "state": state, "label": state, "key": key, "findings": list(findings), **kw}


def _audit(home, pages, codes=None):
    return A.audit("http://x", home_list=[home], get=_service(pages),
                   status=lambda base, path: (codes or {}).get(path, 200))["findings"]


def _kinds(fs):
    return sorted((f["kind"], f["run"], f["stage"]) for f in fs)


def test_a_field_shown_empty_while_the_runs_own_record_holds_it(tmp_path):
    _run(tmp_path, "r1", streams={"points": [{"t": "2026-12-03T12:00:00-0800", "kind": "point", "conc": 16,
                                              "p50_ttft": 2.0, "p90_ttft": 3.0, "p50_itl_ms": 9.0}]})
    page = {"stages": [_stage("v0", findings=[{"title": "TTFT and ITL", "value": None, "note": "not measured yet"}])]}
    (f,) = _audit(tmp_path, {"r1": page})
    assert (f["kind"], f["stage"], f["own_run"]) == ("empty", "v0", True) and "points.jsonl:1" in f["evidence"][0]["file"]


def test_predictions_dry_runs_and_goals_are_not_evidence(tmp_path):
    _run(tmp_path, "r1", streams={"predictions": [{"kind": "prediction", "p50_ttft": 1.0}],
                                  "phases": [{"kind": "phase_done", "result": {"slo": {"p90_ttft": 5.0}}}]})
    _run(tmp_path, "r2-dry", spec={**INK, "dry_run": True}, streams={"points": [{"kind": "point", "p50_ttft": 1.0}]})
    page = {"stages": [_stage("v0", findings=[{"title": "TTFT and ITL", "value": None, "note": "not measured yet"}])]}
    assert _audit(tmp_path, {"r1": page}) == []


def test_an_older_runs_value_shown_while_the_run_has_its_own_newer_one(tmp_path):
    """The lead's case 1: D1 8.83 ms shown from an earlier run while this run's own D1 record (8.27 ms) is newer."""
    old = _run(tmp_path, "r-old")
    new = _run(tmp_path, "r-new")
    for d, ms in ((old, 8.83), (new, 8.27)):
        (d / "profile" / "A").mkdir(parents=True)
        (d / "profile" / "A" / "D1.json").write_text(json.dumps({"windows": [{"driver_step_ms_median": ms, "gpu_busy_ms": 8}]}))
    t_old = (old / "profile" / "A" / "D1.json").stat().st_mtime - 3600
    key = {"label": "Decode step, 1 user, 512 tokens", "value": 8.83, "unit": "ms",
           "from": {"run": "r-old", "t": t_old}, "source": {"file": "runs/r-old/profile/A/D1.json"}}
    fs = _audit(tmp_path, {"r-new": {"stages": [_stage("v1", key=key, findings=[{**key, "title": key["label"]}])]}})
    older = [f for f in fs if f["kind"] == "older_shown"]
    assert older and older[0]["own_run"] and older[0]["evidence"][0]["run"] == "r-new"


def test_a_rate_of_ours_without_the_reference_number_from_the_same_test(tmp_path):
    """The lead's case 2: 5,055 tok/s/GPU of ours (16 users) shown without vLLM's 11,534 from the same run."""
    _run(tmp_path, "r1", streams={"points": [
        {"kind": "point", "role": "ours", "conc": 16, "tput_per_gpu": 5055},
        {"kind": "point", "role": "reference", "engine": "vllm", "conc": 16, "tput_per_gpu": 11534}]})
    key = {"label": "Development run, 16 users", "value": 5055, "unit": "tok/s/GPU", "from": {"run": "r1", "t": 1}}
    fs = _audit(tmp_path, {"r1": {"stages": [_stage("v4", key=key)]}})
    (f,) = [f for f in fs if f["kind"] == "no_reference"]
    assert f["evidence"][0]["value"] == 11534
    key["ref"] = {"value": 11534}
    assert not [f for f in _audit(tmp_path, {"r1": {"stages": [_stage("v4", key=key)]}}) if f["kind"] == "no_reference"]


def test_a_per_step_time_without_its_users_or_context(tmp_path):
    _run(tmp_path, "r1")
    bare = {"title": "Host time per decode step", "value": 0.72, "unit": "ms", "note": "GPU idle between kernels",
            "source": {"file": "x"}}
    full = {"title": "Decode step", "value": 8.3, "unit": "ms", "note": "1 user, 512 tokens each", "source": {"file": "y"}}
    fs = [f for f in _audit(tmp_path, {"r1": {"stages": [_stage("v3", findings=[bare, full])]}})
          if f["kind"] == "no_scenario"]
    assert [(f["field"], f["missing"]) for f in fs] == [("Host time per decode step", ["users", "context"])]


def test_a_stage_with_nothing_shown_while_kernel_measurements_or_gated_variants_exist(tmp_path, monkeypatch):
    d = _run(tmp_path, "r1")
    (d / "profile" / "D-ncu").mkdir(parents=True)
    (d / "profile" / "D-ncu" / "kernels.json").write_text(json.dumps({"kernels": [{"name": "k", "us": 3.0}]}))
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "ink.json").write_text(json.dumps(
        {"model": INK["model"], "gpu": "H200", "count": 1, "settings": {"release": {"gate": "passed"}}}))
    monkeypatch.setattr(A, "MAIN", tmp_path)
    page = {"stages": [_stage("v2", key={"label": None, "value": None}, state="skipped"),
                       _stage("v4", key={"label": None, "value": None}, state="skipped")]}
    fs = [f for f in _audit(tmp_path, {"r1": page}) if f["kind"] == "not_measured_but_exists"]
    assert sorted(f["stage"] for f in fs) == ["v2", "v4"]


def test_a_stage_that_shows_another_runs_evidence_with_its_source_is_met(tmp_path):
    """Lane U's schema: key.from names the run the box comes from, own_key keeps the run's own; that is not a gap."""
    _run(tmp_path, "r1")
    other = _run(tmp_path, "r2", streams={"profile": [{"kind": "profile_scenario", "t": 1}]})
    assert other.exists()
    shown = _stage("v1", state="skipped", key={"label": "Decode step, 1 user", "value": 8.8, "unit": "ms",
                                               "from": {"run": "r2", "t": 1}, "source": {"file": "f"}},
                   own_key={"label": "Decode step", "value": None})
    hidden = _stage("v1", state="skipped", key={"label": None, "value": None})
    assert not [f for f in _audit(tmp_path, {"r1": {"stages": [shown]}}) if f["kind"] == "stage_elsewhere"]
    assert [f["kind"] for f in _audit(tmp_path, {"r1": {"stages": [hidden]}})] == ["stage_elsewhere"]


def test_a_newer_score_is_stale_evidence_only_for_the_same_benchmark_and_engine_and_when_not_shown(tmp_path):
    """Lane U's two cases: a newer score of another benchmark (ours, the long prompts) does not make vLLM's HumanEval
    stale; a newer score shown on the page beside the older one, labelled, is met."""
    _run(tmp_path, "r1")
    old = tmp_path / "runs" / "r1" / "old.json"
    old.write_text(json.dumps({"x": 1}))
    import os
    os.utime(old, (1, 1))
    other = _run(tmp_path, "r2", streams={"quality": [{"t": 2_000_000_000, "kind": "quality_done",
                                                         "trace-ours|trace32k|1": {"acc": 0.9}}]})
    he = {"title": "HumanEval, vllm nightly", "value": 93.3, "unit": "%", "source": {"file": str(old)}}
    assert not [f for f in _audit(tmp_path, {"r3": {"stages": [_stage("v4", findings=[he])]}}) if f["kind"] == "stale"]
    newer = other / "ledger" / "quality.jsonl"
    newer.write_text(json.dumps({"rec": {"t": 2_000_000_000, "kind": "quality_done", "gsm8k vllm": {"acc": 0.95}}}) + "\n")
    gsm = {"title": "GSM8K, vllm 0.33.0", "value": 96.7, "unit": "%", "source": {"file": str(old)}}
    assert [f["kind"] for f in _audit(tmp_path, {"r3": {"stages": [_stage("v4", findings=[gsm])]}})] == ["stale"]
    beside = {"title": "GSM8K, vllm, reference phase", "value": 95.9, "unit": "%", "source": {"file": str(newer)}}
    assert not [f for f in _audit(tmp_path, {"r3": {"stages": [_stage("v4", findings=[gsm, beside])]}})
                if f["kind"] == "stale"]


def test_a_newer_file_that_regrades_the_same_session_is_not_stale_evidence(tmp_path):
    _run(tmp_path, "r1")
    old = tmp_path / "runs" / "r1" / "graded-old.json"
    old.write_text(json.dumps({"he32-vllm-1203-044452|humaneval32k|1": {"acc": 0.933}}))
    import os
    os.utime(old, (1, 1))
    _run(tmp_path, "r2", streams={"quality": [{"t": 2_000_000_000, "kind": "graded",
                                                "he32-vllm-1203-044452|humaneval32k|1": {"acc": 0.933}}]})
    he = {"title": "HumanEval, vllm nightly", "value": 93.3, "unit": "%", "source": {"file": str(old)}}
    assert not [f for f in _audit(tmp_path, {"r3": {"stages": [_stage("v4", findings=[he])]}}) if f["kind"] == "stale"]


def test_a_newer_reference_latency_does_not_make_ours_older_or_stale(tmp_path):
    """Lane U's case: vLLM's newer standard c16 point is not a newer measurement of our TTFT (ours against ours)."""
    _run(tmp_path, "dev", streams={"points": [{"t": "2026-12-03T09:00:00-0800", "kind": "point", "role": "ours",
                                               "conc": 16, "p90_ttft": 167.6}]})
    _run(tmp_path, "fixedbench-x", streams={"benchmark": [{"t": "2026-12-03T20:20:00-0800", "kind": "load_done",
                                                           "benchmark": "fixed", "engine": "vllm",
                                                           "points": [{"conc": 16, "p90_ttft": 203.7}]}]})
    ours = {"title": "TTFT and ITL", "value": 167.6, "unit": "s", "note": "TTFT p90; 16 users, a development run",
            "from": {"run": "dev", "t": 1}, "source": {"file": "runs/dev/ledger/points.jsonl"}}
    fs = _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[ours])]}})
    assert not [f for f in fs if f["kind"] in ("older_shown", "stale")]
    _run(tmp_path, "dev2", streams={"points": [{"t": "2026-12-03T21:00:00-0800", "kind": "point", "role": "ours",
                                                "conc": 16, "p90_ttft": 150.0}]})
    assert [f["kind"] for f in _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[ours])]}})
            if f["kind"] in ("older_shown", "stale")] == ["older_shown"]


def test_a_route_that_answers_5xx_for_a_run_is_a_finding_and_a_4xx_is_not(tmp_path):
    """Lane U's case: /app/runs/<id>/v2 answered 500 on main while its module was not there yet."""
    _run(tmp_path, "r1")
    page = {"stages": []}
    assert _audit(tmp_path, {"r1": page}, {"/app/runs/r1/v2": 404}) == []
    (f,) = _audit(tmp_path, {"r1": page}, {"/app/runs/r1/v2": 500})
    assert (f["kind"], f["run"], f["field"], f["shown"]["status"]) == ("route_error", "r1", "/app/runs/{rid}/v2", 500)


def test_a_field_that_names_the_reference_beside_ours_still_shows_ours(tmp_path):
    """Lane U's v0 box: our TTFT with the reference's number in the note and in `reference`; vLLM's newer point is not
    a newer measurement of it."""
    _run(tmp_path, "dev", streams={"points": [{"t": "2026-12-03T09:00:00-0800", "kind": "point", "role": "ours",
                                               "conc": 16, "p90_ttft": 167.6}]})
    _run(tmp_path, "fixedbench-x", streams={"benchmark": [{"t": "2026-12-03T20:20:00-0800", "kind": "load_done",
                                                           "benchmark": "fixed", "engine": "vllm",
                                                           "points": [{"conc": 16, "p90_ttft": 203.7}]}]})
    ours = {"title": "TTFT and ITL", "value": 167.6, "unit": "s",
            "note": "TTFT p90; 16 users, a development run; the reference (vllm, run dev): TTFT p90 28.2 s",
            "from": {"run": "dev", "t": 1}, "reference": {"engine": "vllm", "ttft_p90_s": 28.2},
            "source": {"file": "runs/dev/ledger/points.jsonl"}}
    assert not [f for f in _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[ours])]}})
                if f["kind"] in ("older_shown", "stale")]


def test_a_newer_latency_of_another_test_is_not_newer(tmp_path):
    """Slot 48's case: stage v0's metrics (speculative decoding off) at 20:51 are not a newer fixed-benchmark TTFT."""
    _run(tmp_path, "fixedbench-ds", streams={"benchmark": [{"t": "2026-12-03T18:52:00-0800", "kind": "load_done",
                                                             "benchmark": "fixed", "engine": "resin",
                                                             "points": [{"conc": 16, "p90_ttft": 1.926}]}]})
    _run(tmp_path, "v2run", streams={"benchmark": [{"t": "2026-12-03T20:51:00-0800", "kind": "v0_point", "conc": 16,
                                                    "point": {"engine": "resin", "p90_ttft": 1.542}}]})
    shown = {"title": "TTFT and ITL", "value": 1.926, "unit": "s", "note": "TTFT p90, 16 users",
             "from": {"run": "fixedbench-ds", "t": 1}, "source": {"file": "runs/fixedbench-ds/ledger/benchmark.jsonl"}}
    assert not [f for f in _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[shown])]}})
                if f["kind"] in ("older_shown", "stale")]


def test_a_summary_of_the_same_records_or_another_scenario_is_not_newer(tmp_path):
    """Slot 53's case: D1 8.27 ms from the run's profile/A/D1.json; the run's artifacts/profile_summary.json (written
    later from the same records) and a D4 drill-down are not newer measurements of it."""
    import os
    d = _run(tmp_path, "r1")
    (d / "profile" / "A").mkdir(parents=True)
    (d / "profile" / "A" / "D1.json").write_text(json.dumps({"windows": [{"driver_step_ms_median": 8.27}]}))
    os.utime(d / "profile" / "A" / "D1.json", (1, 1))
    (d / "artifacts").mkdir()
    (d / "artifacts" / "profile_summary.json").write_text(json.dumps({"scenarios": [{"windows": [{"driver_step_ms_median": 8.27}]}]}))
    (d / "profile" / "D4-drill").mkdir(parents=True)
    (d / "profile" / "D4-drill" / "D4@b19.json").write_text(json.dumps({"windows": [{"driver_step_ms_median": 70.0}]}))
    shown = {"title": "Decode step, 1 user, 512 tokens", "value": 8.27, "unit": "ms",
             "source": {"file": str(d / "profile" / "A" / "D1.json")}}
    assert not [f for f in _audit(tmp_path, {"r2": {"stages": [_stage("v1", findings=[shown])]}}) if f["kind"] == "stale"]


def test_ours_beside_the_reference_of_another_test_is_a_finding_unless_said(tmp_path):
    _run(tmp_path, "r1")
    f = {"title": "TTFT and ITL", "value": 1.5, "unit": "s", "note": "v0 metrics, 16 users", "test": "v0",
         "reference": {"engine": "vllm", "test": "fixed", "ttft_p90_s": 0.7}, "source": {"file": "x"}}
    fs = [x for x in _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[f])]}}) if x["kind"] == "reference_other_test"]
    assert len(fs) == 1
    said = {**f, "note": "v0 metrics, 16 users; A different test, the fixed benchmark, both engines: ..."}
    assert not [x for x in _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[said])]}})
                if x["kind"] == "reference_other_test"]
    same = {**f, "reference": {"engine": "vllm", "test": "v0", "ttft_p90_s": 0.9}}
    assert not [x for x in _audit(tmp_path, {"r1": {"stages": [_stage("v0", findings=[same])]}})
                if x["kind"] == "reference_other_test"]


def test_the_audit_closes_gaps_only_when_asked(tmp_path, monkeypatch):
    """Run 183522's gap was closed by an audit run by hand (21:12:58): gap closing is now opt-in (--close-gaps, the
    30-min loop's), and --read-only wins over it."""
    from arc import gaps
    calls = []
    monkeypatch.setattr(gaps, "close_all", lambda homes=None, dry=False: calls.append(1) or [])
    monkeypatch.setattr(A, "homes", lambda: [tmp_path])
    monkeypatch.setattr(A, "audit", lambda base, **kw: {"t": "now", "runs_read": 0, "base": base, "service": {}, "homes": [],
                                                  "counts": {}, "findings": []})
    for argv, want in (([], 0), (["--read-only"], 0), (["--close-gaps", "--read-only"], 0), (["--close-gaps"], 1)):
        calls.clear()
        A.main(["--base", "http://x", "--out", str(tmp_path / "out"), *argv])
        assert len(calls) == want, argv


HW = (INK["model"], "H200", 1)
D1 = "runs/r1/profile/A/D1.json"
# every false positive of 2026-12-03 evening, and the like-for-like case beside them: (case, field, record, engine
# asked for, shown_text, why it is not comparable or "" when it is)
CASES = [
    ("19:58 a score of another benchmark (the long prompts) for vLLM's HumanEval",
     {"title": "HumanEval, vllm nightly"},
     {"q": "quality", "engine": "reference", "where": ["trace-vllm-1203-000000|trace32k|1.acc"]}, None, "",
     "another benchmark"),
    ("19:58 the same session graded again in a newer file",
     {"title": "HumanEval, vllm nightly"},
     {"q": "quality", "engine": "reference", "where": ["he32-vllm-1203-044452|humaneval32k|1.acc"]}, None,
     "he32-vllm-1203-044452|humaneval32k|1", "the same session graded again"),
    ("20:55 vLLM's newer fixed-benchmark point for our development TTFT",
     {"title": "TTFT and ITL", "note": "TTFT p90; 16 users, a development run"},
     {"q": "latency", "engine": "reference", "test": "fixed", "conc": [16]}, None, "", "another engine"),
    ("20:55 a field of ours that names the reference beside it",
     {"title": "TTFT and ITL", "note": "TTFT p90; 16 users; the reference (vllm): 28.2 s", "reference": {"engine": "vllm"}},
     {"q": "latency", "engine": "reference", "test": "dev", "conc": [16]}, None, "", "another engine"),
    ("slot 48 stage v0's metrics (speculative decoding off) for a fixed-benchmark TTFT",
     {"title": "TTFT and ITL", "note": "TTFT p90, 16 users", "from": {"run": "fixedbench-ds", "t": 1}},
     {"q": "latency", "engine": "ours", "test": "v0", "conc": [16]}, None, "", "another test"),
    ("slot 53 the run's profile_summary.json for its D1.json",
     {"title": "Decode step, 1 user, 512 tokens", "source": {"file": D1}},
     {"q": "profile", "engine": "ours", "file": "runs/r2/artifacts/profile_summary.json"}, None, "",
     "a summary of records"),
    ("slot 53 a D4 drill-down for D1.json",
     {"title": "Decode step, 1 user, 512 tokens", "source": {"file": D1}},
     {"q": "profile", "engine": "ours", "file": "runs/r2/profile/D4-drill/D4@b19.json"}, None, "", "another scenario"),
    ("slot 66 the levers stream restating the load's TTFT under baseline",
     {"title": "TTFT and ITL", "note": "TTFT p90, 16 users", "from": {"run": "fixedbench-x", "t": 1}},
     {"q": "latency", "engine": "ours", "test": "fixed", "conc": [16], "where": ["baseline.p50_ttft", "baseline.p90_ttft"],
      "file": "runs/fixedbench-x/ledger/levers.jsonl:1"}, None, "", "a baseline a later record restates"),
    ("95479071 a grade of ours (release-farloop) for the reference engine's GSM8K",
     {"title": "GSM8K, reference engine, the app's reference phase"},
     {"q": "quality", "engine": "ours", "where": ["inkling-ours-release-farloop-1203-212142|gsm8k|1.acc"]}, None, "",
     "another engine"),
    ("another model or hardware", {"title": "TTFT and ITL"},
     {"q": "latency", "engine": "ours", "hw": ("deepseek-ai/DeepSeek-V4.1-Flash", "H200", 4)}, None, "",
     "another model or hardware"),
    ("another load", {"title": "TTFT and ITL", "note": "16 users"},
     {"q": "latency", "engine": "ours", "conc": [64]}, None, "", "another load"),
    ("another named setting", {"title": "GSM8K", "from": {"run": "x", "t": 1, "setting": "release"}},
     {"q": "quality", "engine": "ours", "where": ["inkling-ours-release-farloop-1203-212142|gsm8k|1.acc"]}, None, "",
     "another setting"),
    ("another answer limit", {"title": "HumanEval 32k, ours"},
     {"q": "quality", "engine": "ours", "where": ["he16-ours-1203-000000|humaneval|1.acc limit16384"]}, None, "",
     "another answer limit"),
    ("a score of another engine commit", {"title": "GSM8K, engine b49eb730"},
     {"q": "quality", "engine": "ours", "where": ["gsm8k|1.acc"], "file": "/nonexistent/graded.json"}, None, "",
     "another engine commit"),
    ("no_reference: the reference of another test", {"title": "Fixed benchmark, 16 users", "unit": "tok/s/GPU",
                                                     "note": "the fixed benchmark"},
     {"q": "reference", "engine": "reference", "test": "dev", "conc": 16}, "reference", "", "another test"),
    ("22:15 the suite's HumanEval (inkling-vllm) for vLLM's HumanEval 32k (he32-vllm)",
     {"title": "HumanEval, vllm nightly"},
     {"q": "quality", "engine": "reference", "where": ["inkling-vllm-1203-004737|humaneval|1.acc"]}, None,
     "he32-vllm-1203-044452|humaneval32k|1 he32-ours-1203-043811|humaneval32k|1", "another variant of the benchmark"),
    ("23:45 the nsys job's kernel sum (D-nsys/D1.json) for the step time shown from A/D1.json",
     {"title": "Decode step, 1 user, 512 tokens", "source": {"file": D1}},
     {"q": "profile", "engine": "ours", "file": "runs/r1/profile/D-nsys/D1.json",
      "where": ["windows[0].recorded.ranks[0].kernel_sum_ms"]}, None, "", "another metric"),
    ("like for like: our fixed-benchmark TTFT at 16 users",
     {"title": "TTFT and ITL", "note": "TTFT p90, 16 users", "from": {"run": "fixedbench-x", "t": 1}},
     {"q": "latency", "engine": "ours", "test": "fixed", "conc": [16, 64]}, None, "", ""),
    ("like for like: vLLM's GSM8K for the reference engine's GSM8K",
     {"title": "GSM8K, reference engine, the app's reference phase"},
     {"q": "quality", "engine": "reference", "where": ["inkling-vllm-1203-212142|gsm8k|1.acc"]}, None, "", ""),
    ("like for like: the reference's rate from the same test and load",
     {"title": "Development run, 16 users", "unit": "tok/s/GPU"},
     {"q": "reference", "engine": "reference", "test": "dev", "conc": 16}, "reference", "", ""),
]


def test_comparable_is_one_definition_and_every_false_positive_of_the_evening_is_a_case_of_it():
    """The lead (2026-12-03 ~22:10): every class compares through comparable(); each false positive of the evening (and
    the like-for-like case) is a case of it, so the classes cannot drift apart."""
    for case, field, rec, engine, shown_text, why in CASES:
        keys = {"driver_step_ms_median"} if field.get("source") else None  # the shown value's own key (A/D1.json)
        ok, got = A.comparable(field, {"hw": HW, **rec}, HW, engine=engine, shown_text=shown_text, shown_keys=keys)
        assert (ok, got) == (not why, why), case
    assert A.comparable(None, {"hw": HW}, HW) == (True, "")  # a stage: the model and hardware only
    assert A.comparable(None, {"hw": ("m", "H100", 8)}, HW)[0] is False
    assert not A._restated({"where": ["baseline.p90_ttft", "points[0].p90_ttft"]}) and not A._restated({})
    assert A._limit("HumanEval 32k") == 32768 and A._limit("limit16384") == 16384 and A._limit("GSM8K") is None


def test_a_graded_file_is_read_as_one_record_per_engine(tmp_path):
    """A graded file holds sessions of ours and of vLLM: each engine's grades are their own record."""
    d = _run(tmp_path, "bench-inkling")
    (d / "graded-inkling-1203-215514.json").write_text(json.dumps({
        "inkling-ours-release-farloop-1203-212142|gsm8k|1": {"acc": 0.967},
        "inkling-vllm-1203-212142|gsm8k|1": {"acc": 0.9629}}))
    idx = A.Index()
    idx.scan(tmp_path)
    engines = sorted(e["engine"] for e in idx.evidence[HW]["quality"])
    assert engines == ["ours", "reference"]


def test_a_record_is_as_new_as_the_session_it_grades_and_each_session_is_its_own_record(tmp_path):
    """22:15: graded-inkling-1203-210514.json (written 21:05) grades sessions from 00:47 and 04:44; each is its own
    record, measured when its session ran, not when the file was written."""
    d = _run(tmp_path, "bench-1203")
    (d / "graded-inkling-1203-210514.json").write_text(json.dumps({
        "inkling-vllm-1203-004737|humaneval|1": {"acc": 0.9}, "he32-vllm-1203-044452|humaneval32k|1": {"acc": 0.933}}))
    idx = A.Index()
    idx.scan(tmp_path)
    recs = sorted(idx.evidence[HW]["quality"], key=lambda e: e["where"][0])
    assert [e["where"][0].split("|")[0] for e in recs] == ["he32-vllm-1203-044452", "inkling-vllm-1203-004737"]
    from datetime import datetime
    w = datetime.fromtimestamp(A._when(recs[1]), A._zone())  # the session's stamp, in the records' zone
    assert (w.month, w.day, w.hour, w.minute, w.second) == (12, 3, 0, 47, 37)


def test_the_older_inkling_results_page_is_audited_like_a_stage_box(tmp_path, monkeypatch):
    """The lead (2026-12-03 ~23:00): /runs/inkling-2-mini-h200x1-1203 showed "No standard result yet", "Released engine
    0638c97" and quality verdicts from 06:09 while release's c16 fixed-benchmark point (21:10), the registry's engine
    b49eb730 and release's own-config gate sessions (20:09) all existed. Each is now a finding; a page that shows them
    is not."""
    monkeypatch.setattr(A, "MAIN", tmp_path)
    _run(tmp_path, "fixedbench-inkling", streams={"benchmark": [{"t": "2026-12-03T21:10:32-0800", "kind": "load_done",
                                                                 "benchmark": "fixed", "engine": "resin", "setting": "release",
                                                                 "points": [{"conc": 16, "p90_ttft": 387.4, "tput_per_gpu": 4889.6}]}]})
    bench = _run(tmp_path, "bench-1203")
    (bench / "graded-inkling-1203-210514.json").write_text(json.dumps({
        "inkling-ours-release-1203-200948|gsm8k|1": {"acc": 0.9674}, "inkling-vllm-1203-004737|gsm8k|1": {"acc": 0.9629}}))
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "inkling2_mini.json").write_text(json.dumps(
        {"model": INK["model"], "gpu": "H200", "count": 1,
         "settings": {"release": {"from": "engine b49eb730 (the launch candidate)", "gate": "passed"}}}))
    t_rel = A._t("2026-12-03 04:44:15")
    old = {"model": INK["model"], "hardware": {"gpu": "H200", "count": 1}, "source": "app_api",
           "pareto": {"ours": {"latest": [{"conc": 16, "mode": "short (600 s)", "tput_per_gpu": 5054.8,
                                           "tag": "speed-inkling-ours-c16-1203-042018"}], "history": [], "first": []}},
           "extras": {"release": {"commit": "0638c97", "t": t_rel},
                      "quality": {"rows": [{"bench": "gsm8k", "engine_commit": "4360786",
                                            "ours": {"tag": "inkling-ours-1203-055916", "right": 1274, "n": 1319,
                                                     "measured_at": "2026-12-03 06:09:02"},
                                            "ref": {"tag": "inkling-vllm-1203-004737", "right": 1270, "n": 1319,
                                                    "measured_at": "2026-12-03 01:12:48"}}]}}}
    page = {"stages": [], "fixed_points": [{"conc": 16}], **old}
    fs = sorted((f["kind"], f["stage"], f["field"]) for f in _audit(tmp_path, {"inkling-2-mini-h200x1-1203": page}))
    assert fs == [("empty", "page results", "Standard result (fixed benchmark), ours"),
                  ("older_shown", "page correctness", "gsm8k, ours"),
                  ("older_shown", "page overview", "Released engine")]
    shown = {**page, "pareto": {"ours": {"latest": [{"conc": 16, "mode": "official", "tput_per_gpu": 4889.6,
                                                     "tag": "fixed-resin-release-c16-1203-211032"}]}},
             "extras": {"release": {"commit": "b49eb730", "t": A._t("2026-12-03 21:12:00")},
                        "quality": {"rows": [{"bench": "gsm8k", "engine_commit": "b49eb730",
                                              "ours": {"tag": "inkling-ours-release-1203-200948", "right": 1276, "n": 1319,
                                                       "measured_at": "2026-12-03 20:20:00"},
                                              "ref": {"tag": "inkling-vllm-1203-004737", "right": 1270, "n": 1319,
                                                      "measured_at": "2026-12-03 01:12:48"}}]}}}
    import os
    os.utime(tmp_path / "infra" / "launcher" / "inkling2_mini.json", (t_rel + 60, t_rel + 60))
    assert _audit(tmp_path, {"inkling-2-mini-h200x1-1203": shown}) == []


def test_a_launcher_runs_page_answers_for_its_own_records(tmp_path):
    """A launcher run's page saying "No standard result yet" is about that run: a fixed-benchmark result elsewhere is
    not its gap; the fixed-benchmark run's own page showing none is."""
    _run(tmp_path, "fixedbench-inkling", streams={"benchmark": [{"t": "2026-12-03T21:10:32-0800", "kind": "load_done",
                                                                 "benchmark": "fixed", "engine": "resin",
                                                                 "points": [{"conc": 16, "p90_ttft": 387.4}]}]})
    bare = {"stages": [], "fixed_points": [{"conc": 16}], "model": INK["model"], "hardware": {"gpu": "H200", "count": 1},
            "pareto": {"ours": {"latest": [], "history": [], "first": []}}, "extras": {"operator": "x"}}
    assert _audit(tmp_path, {"dev-run": bare}) == []
    (f,) = _audit(tmp_path, {"fixedbench-inkling": bare})
    assert (f["kind"], f["stage"], f["run"]) == ("empty", "page results", "fixedbench-inkling")


def test_the_shown_values_own_key_is_its_metric():
    text = json.dumps({"windows": [{"driver_step_ms_median": 8.2713, "gpu_busy_ms": 7.9, "kernel_sum_ms": 7.6}]})
    assert A._shown_keys(text, 8.27) == {"driver_step_ms_median"} and A._shown_keys("not json", 8.27) == set()


def test_an_overview_tile_of_ours_needs_the_references_number_from_the_same_test_and_load(tmp_path):
    """The lead (2026-12-04 ~00:15): the Inkling page's result tiles showed ours without vLLM's same-test number. Each
    tile (best tok/s/GPU, interactivity, TTFT) is a field: with no reference beside it while the reference's
    fixed-benchmark point at that load exists, it is no_reference; with it, nothing."""
    _run(tmp_path, "fixedbench-x", streams={"benchmark": [
        {"t": "2026-12-03T21:10:32-0800", "kind": "load_done", "benchmark": "fixed", "engine": "resin",
         "points": [{"conc": 16, "p90_ttft": 387.4, "tput_per_gpu": 4889.6, "p90_intvty": 1.95}]},
        {"t": "2026-12-03T22:10:32-0800", "kind": "load_done", "benchmark": "fixed", "engine": "vllm",
         "points": [{"conc": 16, "p90_ttft": 300.0, "tput_per_gpu": 10585.0, "p90_intvty": 2.5}]}]})
    ours = {"conc": 16, "mode": "official", "tput_per_gpu": 4889.6, "p90_intvty": 1.95, "p90_ttft": 387.4,
            "tag": "fixed-resin-release-c16-1203-211032"}
    page = {"stages": [], "fixed_points": [{"conc": 16}], "model": INK["model"], "source": "app_api",
            "hardware": {"gpu": "H200", "count": 1}, "pareto": {"ours": {"latest": [ours]}, "reference": {"points": []}},
            "extras": {}}
    fs = sorted(f["field"] for f in _audit(tmp_path, {"m": page}) if f["kind"] == "no_reference")
    assert fs == ["Best TTFT, ours, 16 users", "Best interactivity, ours, 16 users", "Best total tok/s/GPU, ours, 16 users"]
    ref = {"conc": 16, "mode": "official", "tput_per_gpu": 10585.0, "p90_intvty": 2.5, "p90_ttft": 300.0,
           "tag": "fixed-vllm-c16-1203-221032"}
    page["pareto"]["reference"] = {"points": [ref]}
    assert not [f for f in _audit(tmp_path, {"m": page}) if f["kind"] == "no_reference"]


def test_a_records_time_reads_iso_8601_with_its_offset():
    """Lane U (00:37): "2026-12-04T00:08:45-08:00" read as None, so a newer graded row ranked as the oldest."""
    a = A._t("2026-12-04T00:08:45-08:00")
    assert a is not None and a == A._t("2026-12-04T00:08:45-0800") == A._t("2026-12-04T08:08:45Z")
    assert A._t("2026-12-03 04:44:52") < a and A._t("") is None and A._t("soon") is None and A._t(5) == 5.0


def test_session_stamps_and_naive_times_read_in_the_records_zone_wherever_the_audit_runs(monkeypatch):
    """A suite's container runs in UTC: a session stamp (1203-211032) and a naive time must read as the workstation's
    (America/Los_Angeles), the same instant as the record's own "-0800" time."""
    import time as T
    monkeypatch.setenv("TZ", "UTC")
    T.tzset()
    try:
        stamp = A._when({"where": ["fixed-resin-release-c16-1203-211032"], "t": "2026-12-03T21:10:32-0800"})
        assert stamp == A._t("2026-12-03T21:10:32-0800") == A._t("2026-12-03 21:10:32")
    finally:
        monkeypatch.delenv("TZ")
        T.tzset()


def test_an_order_judged_rows_paired_sessions_count_as_shown(tmp_path):
    """Lane U (02:50): an order-judged row (HumanEval at 32k, the long prompts) shows its paired verdict's newest session
    and lists every paired session (rows[].ours.sessions); none of them is a newer measurement the page lacks."""
    d = {"source": "app_api", "model": INK["model"], "hardware": {"gpu": "H200", "count": 1},
         "extras": {"quality": {"rows": [{"bench": "trace32k", "order_gate": {"verdict": "pass"},
                                          "ours": {"tag": "trace-ours-release-launch-o3-1204-011550", "right": 62,
                                                   "measured_at": "2026-12-04 01:15:50",
                                                   "sessions": ["trace-ours-release-launch-o1-1204-003616",
                                                                "trace-ours-release-launch-o3-1204-011550"]}}]}}}
    (f,) = [f for f in A.page_fields(d) if f["q"] == "quality"]
    assert "trace-ours-release-launch-o1-1204-003616|trace32k|" in f["shown_text"]


def test_a_published_reference_is_not_the_same_tests_number_for_a_tile(tmp_path):
    """The live auditor (09:4x): DeepSeek's 1-user interactivity tile was no_reference because the DS lane's
    InferenceX published records (kind reference_published) were counted as the fixed benchmark's own reference. They
    are another test, compared on their own basis: a tile with no same-test reference is not an omission for them."""
    _run(tmp_path, "fixedbench-x", streams={"benchmark": [
        {"t": "2026-12-04T09:00:00-0800", "kind": "load_done", "benchmark": "fixed", "engine": "resin",
         "points": [{"conc": 1, "p90_ttft": 0.3, "tput_per_gpu": 4000.0, "p90_intvty": 99.69}]},
        {"t": "2026-12-04T09:16:44-0800", "kind": "reference_published", "engine": "vllm", "users": 1, "conc": 1,
         "tput_per_gpu": 5635.4, "per_user_tok_s": 353.4, "median_ttft": 0.1, "p90_ttft": 0.2, "p90_intvty": 300.0,
         "source": "https://inferencex.example/x"}]})
    ours = {"conc": 1, "mode": "official", "tput_per_gpu": 4000.0, "p90_intvty": 99.69, "p90_ttft": 0.3,
            "tag": "fixed-resin-frozen-c1-1204-090000"}
    page = {"stages": [], "fixed_points": [{"conc": 1}], "model": INK["model"], "source": "app_api",
            "hardware": {"gpu": "H200", "count": 1}, "pareto": {"ours": {"latest": [ours]}, "reference": {"points": []}},
            "extras": {}}
    assert not [f for f in _audit(tmp_path, {"m": page}) if f["kind"] == "no_reference"]


def test_a_published_row_with_the_fixed_benchmarks_config_is_the_same_tests_reference_for_a_tile(tmp_path, monkeypatch):
    """The lead (2026-12-04 09:5x): a published row recorded with the fixed benchmark's own config (image, harness,
    trace, GPUs, precision, spec decode) is the same test's reference: a tile without it beside ours is no_reference,
    and with it, nothing. (A row without that config is another test: the test above.)"""
    from arc.fixed_bench_run import REF_IMAGES
    ds = "deepseek-ai/DeepSeek-V4.1-Flash"
    monkeypatch.setitem(INK, "model", ds)
    monkeypatch.setitem(INK, "hardware", {"gpu": "H200", "count": 4})
    _run(tmp_path, "fixedbench-x", spec={"model": ds, "hardware": {"gpu": "H200", "count": 4}}, streams={"benchmark": [
        {"t": "2026-12-04T09:00:00-0800", "kind": "load_done", "benchmark": "fixed", "engine": "resin",
         "points": [{"conc": 1, "p90_ttft": 0.3, "tput_per_gpu": 4000.0, "p90_intvty": 99.69}]},
        {"t": "2026-12-04T09:16:44-0800", "kind": "reference_published", "engine": "vllm", "users": 1,
         "tput_per_gpu": 5635.4, "p90_intvty": 312.5, "median_ttft": 0.36, "p90_ttft": 0.56,
         "image": REF_IMAGES[ds], "harness": "agentx-harness 1.0.14", "trace": "semianalysis_cc_traces_weka_062126",
         "gpus": 4, "hardware": "h200", "precision": "fp4", "spec_method": "dspark", "draft_tokens": 5,
         "source": "https://inferencex.example/x (row id 1)"}]})
    ours = {"conc": 1, "mode": "official", "tput_per_gpu": 4000.0, "p90_intvty": 99.69, "p90_ttft": 0.3,
            "tag": "fixed-resin-frozen-c1-1204-090000"}
    page = {"stages": [], "fixed_points": [{"conc": 1}], "model": ds, "source": "app_api",
            "hardware": {"gpu": "H200", "count": 4}, "pareto": {"ours": {"latest": [ours]}, "reference": {"points": []}},
            "extras": {}}
    fs = sorted(f["field"] for f in _audit(tmp_path, {"m": page}) if f["kind"] == "no_reference")
    assert fs == ["Best TTFT, ours, 1 users", "Best interactivity, ours, 1 users", "Best total tok/s/GPU, ours, 1 users"]
    page["pareto"]["reference"] = {"points": [{"conc": 1, "mode": "official", "tput_per_gpu": 5635.4, "p90_intvty": 312.5,
                                               "p90_ttft": 0.56, "tag": "fixedbench-x, vllm 1 users, published by InferenceX, record 2"}]}
    assert not [f for f in _audit(tmp_path, {"m": page}) if f["kind"] == "no_reference"]


def test_a_one_off_test_records_no_same_test_reference_with_its_reason_and_the_auditor_accepts_only_that(tmp_path):
    """The live audit (10:28): DeepSeek's 'Tetris prompt test, 1 user: interactivity' was no_reference against
    InferenceX's fixed-benchmark row at 1 user, because its note "not the fixed benchmark" read as the fixed benchmark.
    A one-off scenario has no same-test reference: the field records reference none with the reason, and is its own
    test. A bare reference of None is still a finding."""
    _run(tmp_path, "fixedbench-x", streams={"benchmark": [
        {"t": "2026-12-04T09:46:45-0800", "kind": "load_done", "benchmark": "fixed", "engine": "vllm",
         "points": [{"conc": 1, "tput_per_gpu": 5635.4, "p90_intvty": 312.5}]}]})
    _run(tmp_path, "r1")
    note = "a separate, named test, not the fixed benchmark; no same-test reference"
    f = {"title": "Tetris prompt test, 1 user: interactivity", "value": 383.6, "unit": "tok/s/user", "note": note}
    assert A._test_shown(f) is None  # "not the fixed benchmark" is not the fixed benchmark
    assert A._test_shown({**f, "note": "the fixed benchmark, 1 user"}) == "fixed"
    bare = {**f, "note": "the fixed benchmark", "reference": {"engine": "vllm", "value": None}}
    fs = _audit(tmp_path, {"r1": {"stages": [_stage("v4", findings=[bare])]}})
    assert [x["field"] for x in fs if x["kind"] == "no_reference"] == [f["title"]]
    stated = {**bare, "test": "tetris-1-user",
              "reference": {"engine": "vllm", "value": None, "none_because": "a one-off scenario test nobody else ran"}}
    assert A._reference_stated(stated) and not A._reference_stated(bare)
    fs = _audit(tmp_path, {"r1": {"stages": [_stage("v4", findings=[stated])]}})
    assert not [x for x in fs if x["kind"] in ("no_reference", "reference_other_test")]
