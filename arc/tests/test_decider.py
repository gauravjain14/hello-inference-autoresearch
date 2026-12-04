"""The decision step's parts that need an orchestrator around them, with a stand-in one. CPU only, fast.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_decider.py
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from arc import decide, decider, kernel_groups
from arc.spec import RunSpec


class Orch:
    def __init__(self, streams=None, **spec):
        self.spec = RunSpec.model_validate({"model": "openai/gpt-oss-20b", "budget_usd": 100, "timeline_h": 24, "dry_run": True,
                                            "workload": {"conc": [1, 8]}, **spec})
        self.rid, self.dry, self.streams, self.wrote = "r", True, streams or {}, []

    def read(self, s):
        return self.streams.get(s, [])

    def rec(self, stream, kind, **kw):
        self.wrote.append({"stream": stream, "kind": kind, **kw})

    def kb_scope(self):
        return {"family": "gpt_oss"}


def _arm(site, approach, lost, **kw):
    return {"site": site, "approach": approach, "lost_s_per_h": lost, "odds": kernel_groups.track([])[approach], "value": 0.0, **kw}


@pytest.fixture
def no_kb(monkeypatch):
    monkeypatch.setattr(decider.kb, "query", lambda **kw: [])


ARMS = [_arm("op_small", "kernel", 5.0), _arm("moe", "kernel", 400.0, inside=["layer"]), _arm("attn", "kernel", 300.0, inside=["layer"]),
        _arm("layer", "megakernel", 700.0, family="region", members=["moe", "attn"])]


def test_off_the_kernel_loop_keeps_its_own_order(no_kb):
    o = Orch()
    assert decider.Decider(o).kernel_order(1, {"id": "P0", "floor_probed": True}, ARMS) is ARMS and o.wrote == []


def test_on_the_best_value_comes_first_and_what_is_too_small_is_left_out_with_a_reason(no_kb):
    o = Orch(decide={"enabled": True})
    got = decider.Decider(o).kernel_order(1, {"id": "P0", "floor_probed": True}, ARMS)
    assert [a["site"] for a in got][0] == "moe"  # 400 s x 1/2 beats 700 s x 1/4 and 300 s x 1/2
    assert "op_small" not in [a["site"] for a in got]
    r = o.wrote[-1]
    assert r["kind"] == "kernel_order" and any("at best" in c["reason"] for c in r["skip"])
    spot = next(s for s in r["hot_spots"] if s["spot"] == "layer")
    assert {x["type"] for x in spot["asked"]} == {"kernel", "megakernel"} and len(spot["asked"]) == 3


def test_results_move_the_order(no_kb):
    worked = [{"kind": "task_done", "approach": "megakernel", "verdict": "merged"}] * 4
    failed = [{"kind": "task_done", "approach": "kernel", "verdict": "rejected"}] * 4
    o = Orch(decide={"enabled": True}, streams={"kloop": worked + failed})
    assert decider.Decider(o).kernel_order(1, {"id": "P0", "floor_probed": True}, ARMS)[0]["approach"] == "megakernel"


def test_a_kernel_loop_result_counts_once(no_kb):
    o = Orch(decide={"enabled": True}, streams={
        "kloop": [{"kind": "task_done", "approach": "kernel", "verdict": "merged"}],
        "levers": [{"kind": "lever_status", "lever": "kernel loop round 1: moe (kernel) from the engine op", "status": "merged",
                    "approach": "kernel"}]})
    assert len(decider.Decider(o).history()) == 1


def test_when_everything_is_small_the_loop_still_gets_its_choices(no_kb):
    o = Orch(decide={"enabled": True})
    small = [_arm("a", "kernel", 5.0), _arm("b", "kernel", 4.0)]
    assert [a["site"] for a in decider.Decider(o).kernel_order(1, {"id": "P0", "floor_probed": True}, small)] == ["a", "b"]
