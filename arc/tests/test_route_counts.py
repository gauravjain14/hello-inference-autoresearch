"""Routed-expert counts per measured regime in the engine job (infra/launcher/route_counts.py): the gate hook counts the
routed ids of live rows only, and each snapshot is what was counted since the last one."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import route_counts as rc  # noqa: E402


class Gate(torch.nn.Module):
    def __init__(self, experts, ids):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(experts, 4))
        self.topk = ids.shape[1]
        self.ids = ids

    def forward(self, x):
        return torch.ones_like(self.ids, dtype=torch.float32), self.ids


def _runner(monkeypatch, ids, valid=None):
    gates = [Gate(8, ids), Gate(8, ids + 1)]
    moes = [(0, SimpleNamespace(gate=gates[0], routed=SimpleNamespace(_valid_rows=valid))),
            (1, SimpleNamespace(gate=gates[1], routed=SimpleNamespace(dispatch=SimpleNamespace(_valid_rows=valid))))]
    monkeypatch.setattr(rc, "_main_moes", lambda runner: moes)
    monkeypatch.setattr(rc, "COUNTS", None)
    monkeypatch.setattr(rc, "_LAST", None)
    monkeypatch.setattr(rc, "DISTINCT", None)
    monkeypatch.setattr(rc, "_LAST_DISTINCT", None)
    return gates


def test_counts_live_rows_per_layer_and_snapshots_are_deltas(monkeypatch):
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [5, 7]])
    gates = _runner(monkeypatch, ids, valid=torch.tensor(3))  # the 4th row is graph padding
    info = rc.attach(None)
    assert info["attached"] and info["layers"] == 2 and info["experts"] == 8 and info["top_k"] == 2
    assert rc.snapshot("before") is not None
    for g in gates:
        g(torch.zeros(1))
    s = rc.snapshot("decode b3")
    assert s["counts"][0] == [1, 2, 2, 1, 0, 0, 0, 0] and s["counts"][1] == [0, 1, 2, 2, 1, 0, 0, 0]
    assert s["routes"] == 12 and s["max_over_mean_by_layer"] == [pytest.approx(2 / 0.75, rel=1e-3)] * 2
    # one visit per layer: rows 0-2 touch experts {0, 1, 2, 3} in layer 0 and {1, 2, 3, 4} in layer 1
    assert s["distinct_experts_per_visit_by_layer"] == [4.0, 4.0] and s["visits_by_layer"] == [1, 1]
    assert s["distinct_experts_per_visit"] == 4.0
    gates[0](torch.zeros(1))
    assert rc.snapshot("again")["counts"][1] == [0] * 8  # only what came after the last snapshot


def test_another_model_family_is_not_counted(monkeypatch):
    monkeypatch.setattr(rc, "_main_moes", lambda runner: [])
    monkeypatch.setattr(rc, "COUNTS", None)
    assert rc.attach(None) == {"attached": False, "why": "no DeepSeek-V4.1 MoE modules in this runner"}
    assert rc.snapshot("x") is None


def test_the_engine_job_asks_for_route_counts_on_stage_v2():
    import inspect

    from arc.orchestrator import Orchestrator
    src = inspect.getsource(Orchestrator)
    assert '"route_counts": True} if v2 else {}' in src
    worker = (Path(__file__).resolve().parents[2] / "infra" / "launcher" / "resin_worker.py").read_text()
    assert "route_counts.attach(runner)" in worker and '"route_counts": {"by_regime": routes' in worker
