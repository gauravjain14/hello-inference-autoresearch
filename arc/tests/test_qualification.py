"""The scores in the engine's qualification table are the saved ones: no count is typed in by hand and left to drift."""
import importlib
import json
import sys

import pytest

from arc import ledger
from infra.launcher.registry import RESIN


def _models():
    sys.path.insert(0, str(RESIN))
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "deploy" or k.startswith("deploy.")}
    try:
        return importlib.import_module("deploy.models")
    finally:
        sys.path.remove(str(RESIN))
        for k in [k for k in sys.modules if k == "deploy" or k.startswith("deploy.")]:
            sys.modules.pop(k)
        sys.modules.update(saved)


def test_every_count_is_in_the_saved_record():
    for (preset, gpu), q in _models().QUALIFICATIONS.items():
        path = ledger.ROOT / q.record
        if not path.exists():
            pytest.skip(f"{q.record} is not on this machine")
        recs = [r.get("rec", r) for r in map(json.loads, path.read_text().splitlines())]
        ours = {(r["bench"], r["right"], r["n"]) for r in recs if r.get("engine") == "resin" and r.get("engine_commit") == q.engine_commit}
        ref = {(r["bench"], r["right"], r["n"]) for r in recs if str(r.get("engine", "")).startswith("vllm")}
        for s in (*q.deciding, *q.shown):
            assert (s.bench, s.ours, s.n) in ours, (preset, gpu, s.bench, "ours")
            assert (s.bench, s.reference, s.n) in ref, (preset, gpu, s.bench, "reference")
