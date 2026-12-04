"""release-hosttier (docs/inkling_hosttier.md): the setting names a host-DRAM prefix tier, the worker builds it, and the
fixed benchmark's captured load is a diagnostic, never the scored one."""
from __future__ import annotations

import sys
import types

import pytest

from arc import fixed_bench_run as fbr
from arc.spec import RunSpec
from infra.launcher import named_settings

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_the_setting_is_release_plus_a_write_through_tier_and_waits_for_its_gate():
    s = named_settings.launch(MODEL, "H200", 1, show=True, name="release-hosttier")
    rel = named_settings.launch(MODEL, "H200", 1, show=True, name="release")
    assert s["gate"] == "waiting"
    assert {k: v for k, v in s["engine"].items() if not k.startswith("prefix_cache_storage")} == rel["engine"]
    assert s["engine"]["prefix_cache_storage_gb"] == 100 and s["engine"]["prefix_cache_storage_policy"] == "write_through"


def test_the_worker_builds_the_tier_the_setting_names(monkeypatch):
    sys.path.insert(0, "infra/launcher")
    from infra.launcher import resin_worker
    made = []

    class Store:
        def __init__(self, max_bytes):
            made.append(max_bytes)
    monkeypatch.setitem(sys.modules, "resin", types.SimpleNamespace(MemoryCacheStorage=Store))
    assert resin_worker.host_tier({"prefix_cache": True}) == {}
    opts = resin_worker.host_tier({"prefix_cache_storage_gb": 100, "prefix_cache_storage_policy": "write_through"})
    assert made == [100 * 2**30] and opts["prefix_cache_storage_policy"] == "write_through"
    assert resin_worker.host_tier({"prefix_cache_storage_gb": 2})["prefix_cache_storage_policy"] == "write_through"


def _spec():
    return RunSpec.model_validate({"model": MODEL, "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7",
                                   "hardware": {"gpu": "H200", "count": 1},
                                   "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}).model_dump()


def test_a_captured_load_is_a_diagnostic_and_the_scored_one_is_not():
    scored = fbr.plan(_spec(), "resin", "fixed", [16], "release-hosttier")[0]
    diag = fbr.plan(_spec(), "resin", "fixed", [16], "release-hosttier", capture="full")[0]
    assert "capture" not in scored["params"] and "diagnostic" not in scored
    assert diag["params"]["capture"] == "full" and "not a scored load" in diag["diagnostic"]
    assert diag["params"]["job_suffix"] != scored["params"]["job_suffix"] and diag["label"] != scored["label"]
    with pytest.raises(Exception):
        fbr.plan(_spec(), "resin", "fixed", [16], "release-hosttier", capture="sometimes")
