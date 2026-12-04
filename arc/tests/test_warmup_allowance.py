"""An official-mode load's warm-up allowance is measured: the harness's warm-up count times its rate, x1.5, capped."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arc import ledger
from arc import orchestrator as om
from arc.spec import RunSpec

CUT = ("21:50:11.191 INFO     Phase warmup progress | returned=81/177 | sent=95 | in_flight=14 | errors=0 | "
       "elapsed=4951.5s (runner.py:1300)\n")


def _orch(tmp_path, monkeypatch, points: list[dict], model="thinkingmachines/Inkling-2-Mini"):
    monkeypatch.setattr(om, "ROOT", tmp_path)
    monkeypatch.setattr(om, "CANONICAL", tmp_path / "main")  # the main checkout's runs: none unless a test writes them
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    spec = RunSpec.model_validate({"model": model, "workload": {"kind": "agentx", "mode": "official", "conc": [16]}})
    d = tmp_path / "runs" / "earlier"
    (d / "ledger").mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(spec.model_dump()))
    for p in points:
        ledger.append("earlier", "points", {"kind": "agentx_point", "role": "ours", "mode": "official", **p})
    o = SimpleNamespace(spec=spec)
    o.run_dirs = lambda: om.Orchestrator.run_dirs(o)
    o.reference_warmup = lambda conc: om.Orchestrator.reference_warmup(o, conc)
    return o


def test_a_warmup_cut_off_is_measured_from_the_harness_progress_line(tmp_path, monkeypatch):
    o = _orch(tmp_path, monkeypatch, [{"harness_tail": CUT, "warmup_records": 90}])
    minutes, why = om.Orchestrator.warmup_minutes(o)
    assert minutes == om.WARMUP_CAP_MIN  # 177 x 61 s = 180 min, x1.5 = 270, capped at 180
    assert "81 of 177" in why and "measured" in why


def test_a_finished_warmup_is_measured_from_its_own_span(tmp_path, monkeypatch):
    o = _orch(tmp_path, monkeypatch, [{"warmup_s": 1200.0, "warmup_records": 177}])
    minutes, why = om.Orchestrator.warmup_minutes(o)
    assert minutes == 30.0 and "177 warm-ups took 20 minutes" in why


def test_with_nothing_measured_it_says_it_is_an_assumption(tmp_path, monkeypatch):
    o = _orch(tmp_path, monkeypatch, [], model="openai/gpt-oss-20b")
    minutes, why = om.Orchestrator.warmup_minutes(o)
    assert minutes == om.OFFICIAL_WARMUP_MIN and "assumption" in why


def test_the_points_record_how_long_the_warmup_took(tmp_path):
    from infra.launcher import points
    rows = [{"metadata": {"benchmark_phase": "warmup", "request_start_ns": 1_000_000_000_000, "request_end_ns": 1_100_000_000_000}},
            {"metadata": {"benchmark_phase": "warmup", "request_start_ns": 1_050_000_000_000, "request_end_ns": 1_600_000_000_000}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": 1_700_000_000_000, "request_end_ns": 1_800_000_000_000},
             "metrics": {}}]
    (tmp_path / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = points.point(tmp_path, engine="resin", conc=16, gpus=1, mode="official", duration_s=3600)
    assert p["warmup_s"] == 600.0 and p["warmup_records"] == 2


def test_a_warmup_with_the_prefix_cache_off_is_not_used_for_a_load_with_it_on(tmp_path, monkeypatch):
    # 2026-12-03: run inkling-2-mini-h200x1-1203-140817 (cache on) was refused on budget because its allowance came from
    # run 121212's warm-up with the cache off (81 of 177 back after 83 minutes)
    o = _orch(tmp_path, monkeypatch, [{"harness_tail": CUT, "warmup_records": 90, "prefix_cache": False}])
    on, why_on = om.Orchestrator.warmup_minutes(o, True)
    off, why_off = om.Orchestrator.warmup_minutes(o, False)
    assert on == om.OFFICIAL_WARMUP_MIN and "assumption" in why_on
    assert off == om.WARMUP_CAP_MIN and "81 of 177" in why_off


def test_a_point_without_the_setting_takes_it_from_the_job_that_measured_it(tmp_path, monkeypatch):
    o = _orch(tmp_path, monkeypatch, [{"harness_tail": CUT, "warmup_records": 90, "tag": "engine-c16"}])
    job = tmp_path / "runs" / "earlier" / "jobs" / "engine"
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"engine_config": {"prefix_cache": False, "draft_tokens": 0}}))
    assert om.Orchestrator.warmup_minutes(o, True)[0] == om.OFFICIAL_WARMUP_MIN
    assert om.Orchestrator.warmup_minutes(o, False)[0] == om.WARMUP_CAP_MIN
    (job / "params.json").write_text(json.dumps({"engine_config": {}}))  # unknown: still used, as before
    assert om.Orchestrator.warmup_minutes(o, True)[0] == om.WARMUP_CAP_MIN


def test_a_jobs_prefix_cache_is_its_engine_configs_else_on():
    assert om.cache_of({"engine_config": {"prefix_cache": False}}) is False
    assert om.cache_of({"engine_config": {"draft_tokens": 0}}) is True and om.cache_of(None) is True


def _reference_load(tmp_path, model="thinkingmachines/Inkling-2-Mini", conc=16, minutes=172.97, ready_s=180):
    """The fixed benchmark's run in the main checkout, with the reference's load as its runner records it."""
    d = tmp_path / "main" / "runs" / "fixedbench-x"
    (d / "ledger").mkdir(parents=True)
    spec = RunSpec.model_validate({"model": model, "workload": {"kind": "agentx", "mode": "official", "conc": [conc]}})
    (d / "spec.json").write_text(json.dumps(spec.model_dump()))
    rec = {"t": "2026-12-03T20:20:20-0800", "kind": "load_done", "benchmark": "fixed", "engine": "vllm", "conc": conc,
           "error": None, "minutes": minutes, "ready_s": ready_s, "points": [{"conc": conc, "valid": True}]}
    (d / "ledger" / "benchmark.jsonl").write_text(json.dumps({"rec": rec, "prev": "0", "sha": "1"}) + "\n")


def test_with_no_warmup_of_its_own_the_reference_engines_on_the_same_load_sizes_it_not_a_default(tmp_path, monkeypatch):
    # 2026-12-03: run inkling-2-mini-h200x1-1203-175945 was cut at a 15-minute assumption while vLLM's fixed-benchmark
    # load of the same model at 16 users had taken 173 minutes (about 110 of them warm-up)
    o = _orch(tmp_path, monkeypatch, [])
    _reference_load(tmp_path)
    minutes, why = om.Orchestrator.warmup_minutes(o, True, [16])
    warm = 172.97 - 60 - 3
    assert minutes == pytest.approx(min(om.WARMUP_CAP_MIN, 1.5 * warm)) and "reference (vllm) at 16 users" in why
    assert om.Orchestrator.warmup_minutes(o, True, [64])[0] == om.OFFICIAL_WARMUP_MIN  # another load: not evidence


def test_the_engines_own_warmup_comes_before_the_references(tmp_path, monkeypatch):
    o = _orch(tmp_path, monkeypatch, [{"warmup_s": 1200.0, "warmup_records": 177, "prefix_cache": True}])
    _reference_load(tmp_path)
    minutes, why = om.Orchestrator.warmup_minutes(o, True, [16])
    assert minutes == 30.0 and "177 warm-ups took 20 minutes" in why


def test_a_spec_ceiling_is_what_the_job_reserves_for_a_load(tmp_path, monkeypatch):
    o = _orch(tmp_path, monkeypatch, [])
    o.load_allowance = lambda job, secs, cache=True, conc=None: (45.0, "measured")
    assert om.Orchestrator.load_limit_min(o, "resin", 3600) == 45.0  # no ceiling: the allowance, as before
    o.spec = o.spec.model_copy(update={"reliability": o.spec.reliability.model_copy(update={"load_ceiling_s": 4 * 3600})})
    assert om.Orchestrator.load_limit_min(o, "resin", 3600) == 240.0
