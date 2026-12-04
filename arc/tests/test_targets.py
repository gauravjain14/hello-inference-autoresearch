"""Targets: published numbers a run is measured against (RunSpec.targets, arc/targets.py)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from arc import targets
from arc.spec import RunSpec, Target

T = {"metric": "total_tok_s_gpu", "value": 10000.0, "unit": "tok/s/GPU", "better": "higher", "users": 8,
     "benchmark": {"name": "AgentX standard", "settings": {"engine": "sglang v0.5.22", "acceptance_length": 2.32}},
     "hardware": {"gpu": "H200", "count": 4}, "model": "Qwen/Qwen3.8-Flash-Next-FP8",
     "source": "inferencex.semianalysis.com", "date": "2026-12-03"}
WL = {"kind": "agentx", "mode": "official", "conc": [8]}


def test_a_target_must_say_its_metric_the_right_way_round():
    Target.model_validate(T)
    with pytest.raises(ValidationError, match="higher is better"):
        Target.model_validate({**T, "better": "lower"})
    with pytest.raises(ValidationError, match="tok/s/GPU"):
        Target.model_validate({**T, "unit": "tok/s"})
    with pytest.raises(ValidationError):
        Target.model_validate({**T, "value": 0})
    assert RunSpec.model_validate({"model": T["model"], "targets": [T]}).targets[0].users == 8


def test_percent_of_target_both_ways():
    assert targets.percent(T, 9600.0) == 96.0
    ttft = {**T, "metric": "ttft_p90_s", "unit": "s", "better": "lower", "value": 2.0}
    assert targets.percent(ttft, 4.0) == 50.0 and targets.percent(ttft, 1.0) == 200.0
    assert targets.percent(T, None) is None


def test_each_target_finds_its_point_or_says_why_not():
    pts = [{"conc": 8, "tput_per_gpu": 9600.0, "tag": "engine-c8"}, {"conc": 1, "tput_per_gpu": 500.0}]
    ttft = {**T, "metric": "ttft_p90_s", "unit": "s", "better": "lower", "value": 2.0}
    rows = targets.evaluate([T, {**T, "users": 16}, {**T, "hardware": {"gpu": "H200", "count": 2}}, ttft], pts,
                            model=T["model"], gpu="H200", count=4, workload=WL)
    assert rows[0]["percent"] == 96.0 and rows[0]["met"] and rows[0]["point_tag"] == "engine-c8"
    assert rows[1]["no_match"] == "no point at 16 users with tput_per_gpu measured" and not rows[1]["met"]
    assert "2x H200" in rows[2]["no_match"]
    assert "p90_ttft" in rows[3]["no_match"]  # the point has no TTFT: said, not guessed
    fast = targets.evaluate([T], pts, model=T["model"], gpu="H200", count=4, workload={**WL, "mode": "fast"})
    assert "AgentX fast" in fast[0]["no_match"]


def test_the_launch_records_the_targets(tmp_path, monkeypatch):
    from arc import ledger, runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    rid = runs.create(RunSpec.model_validate({"model": T["model"], "hardware": {"gpu": "H200", "count": 4}, "dry_run": True,
                                              "targets": [T]}))
    rec = [r for r in ledger.read(rid, "control") if r["kind"] == "targets_set"]
    assert len(rec) == 1 and rec[0]["targets"][0]["value"] == 10000.0 and rec[0]["who"] and rec[0]["at"]
