"""Compare two settings (arc/compare.py): per load each side against the reference, never interpolated; the
configuration difference from the registry; an unknown setting refused."""
from __future__ import annotations

import pytest

from arc import compare, model_results


def _results():
    pt = lambda conc, tp: {"conc": conc, "tput_per_gpu": tp, "p90_intvty": 50.0, "source": {"file": "f", "line": conc}}  # noqa: E731
    return {"model": "m/x", "reference_engine": "vllm", "settings": [{"name": "a", "label": "A"}, {"name": "b", "label": "B"}],
            "candidates": [{"setting": "a", "conc": 16, "launch_rule": {"launchable": False}, "cost": None},
                           {"setting": "b", "conc": 16, "launch_rule": {"launchable": True}, "cost": None}],
            "quality": {"groups": [{"setting": "b", "title": "Quality", "value": "5 of 5 pass", "config": ["own"]}]},
            "sweep": {"loads": [1, 16, 32], "benchmark": "InferenceX AgentX", "reference": [pt(1, 100.0), pt(16, 1000.0)],
                      "ours": {"a": [pt(16, 1100.0)], "b": [pt(1, 90.0), pt(16, 1300.0)]}}}


def test_loads_side_by_side_and_the_config_difference(monkeypatch):
    monkeypatch.setattr(model_results, "results", lambda slug: _results())
    monkeypatch.setattr(compare, "_registry", lambda model: {"a": {"label": "A", "gate": "passed", "engine": {"chunk": 8192}, "env": {"X": "1"}},
                                                             "b": {"label": "B", "gate": "passed", "engine": {"chunk": 8192, "tier_gb": 100}, "env": {"X": "1", "Y": "1"}}})
    d = compare.compare("x", "a", "b")
    by = {l["users"]: l for l in d["loads"]}
    assert by[16]["ratio_a"] == 1.1 and by[16]["ratio_b"] == 1.3 and by[16]["b_over_a"] == 1.182
    assert by[1]["a"] is None and by[1]["ratio_b"] == 0.9 and by[1]["b_over_a"] is None   # one side not measured: said, not guessed
    assert by[32] == {"users": 32, "a": None, "b": None, "reference": None, "ratio_a": None, "ratio_b": None, "b_over_a": None}
    assert d["config_diff"] == [{"key": "engine.tier_gb", "a": None, "b": 100}, {"key": "env.Y", "a": None, "b": "1"}] and d["config_same"] == 2
    assert d["b"]["quality"][0]["value"] == "5 of 5 pass" and d["a"]["quality"] == []
    with pytest.raises(KeyError):
        compare.compare("x", "a", "nope")
