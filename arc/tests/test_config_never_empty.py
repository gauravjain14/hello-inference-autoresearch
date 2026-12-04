"""A model config that can't be read never becomes an empty one in silence."""
from __future__ import annotations

import json
import types

import pytest

from arc import feasibility
from arc import orchestrator as orch


def _o(tmp_path, dry=False):
    o = types.SimpleNamespace(dry=dry, dir=tmp_path, result=lambda ph: None,
                              spec=types.SimpleNamespace(model="org/m", revision=None))
    return lambda: orch.Orchestrator._cfg(o)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(orch, "CONFIG_RETRY_S", (0, 0, 0))


def test_a_rate_limited_download_is_retried_and_then_saved(tmp_path, monkeypatch):
    calls = []

    def fetch(model, rev):
        calls.append(1)
        if len(calls) < 3:
            raise OSError("429 Too Many Requests")
        return {"hidden_size": 8}, {}
    monkeypatch.setattr(feasibility, "_fetch", fetch)
    assert _o(tmp_path)() == {"hidden_size": 8} and len(calls) == 3
    assert json.loads((tmp_path / "artifacts" / "model_config.json").read_text()) == {"hidden_size": 8}


def test_a_failed_download_uses_the_runs_own_saved_copy(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model_config.json").write_text('{"hidden_size": 9}')
    monkeypatch.setattr(feasibility, "_fetch", lambda m, r: (_ for _ in ()).throw(OSError("429")))
    assert _o(tmp_path)() == {"hidden_size": 9}


def test_a_real_run_with_no_config_stops_instead_of_using_an_empty_one(tmp_path, monkeypatch):
    monkeypatch.setattr(feasibility, "_fetch", lambda m, r: (_ for _ in ()).throw(OSError("429 Too Many Requests")))
    with pytest.raises(RuntimeError, match="429"):
        _o(tmp_path)()
    monkeypatch.setattr(feasibility, "_fetch", lambda m, r: ({}, {"gated": True}))
    with pytest.raises(RuntimeError, match="gated or private"):
        _o(tmp_path)()


def test_a_dry_run_still_works_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(feasibility, "_fetch", lambda m, r: (_ for _ in ()).throw(OSError("offline")))
    assert _o(tmp_path, dry=True)() == {}
