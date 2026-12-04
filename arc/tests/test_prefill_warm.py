"""The time of one prompt chunk is measured warm. Its first run compiles kernels: on 2026-12-03 the first chunk took 1,806 ms
and later ones about 350 ms. CPU only, with a fake engine.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_prefill_warm.py
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "infra" / "launcher" / "resin_worker.py"
COLD, WARM = 0.20, 0.02  # seconds the fake engine takes for the first prompt of a size, and later ones


@pytest.fixture
def worker(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    spec = importlib.util.spec_from_file_location("rw_warm", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Engine:
    """Compiles on the first prompt of a size; a prompt it has already seen would come from its cache (and cost nothing)."""

    def __init__(self):
        self.prompts, self.cleared, self.cache, self.compiled = [], 0, set(), False

    def submit(self, tokens, sampling_params=None):
        self.prompts.append(list(tokens))
        hit = tuple(tokens) in self.cache
        self.wait = 0.0 if hit else (COLD if not self.compiled else WARM)
        self.compiled = True
        self.cache.add(tuple(tokens))
        return self

    def take_result(self):
        return []

    def has_work(self):
        return self.wait is not None

    def step(self):
        time.sleep(self.wait)
        self.wait = None

    def clear_prefix_cache(self):
        self.cleared += 1
        self.cache.clear()


def _params(**kw):
    return kw


def test_the_timed_chunk_is_not_the_first_one(worker):
    e = Engine()
    out = worker.prefill_regime(e, _params, list(range(2048)), profile=False, lead=True)
    assert len(e.prompts) == 2 and e.prompts[0] != e.prompts[1]  # a different prompt: the cache can't answer the timed one
    assert out["wall_ms"] < 1000 * COLD * 0.5  # warm, not the compile


def test_a_rank_that_does_not_lead_submits_nothing_and_still_takes_the_steps(worker):
    e = Engine()
    e.wait = None
    assert worker.prefill_regime(e, _params, list(range(2048)), profile=False, lead=False)["tokens"] == 2048
    assert e.prompts == []
