"""Unit tests and negative control for dynamic D/queue turn scheduling."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

try:
    from resin.backend import decode_turns as turns_module
except ImportError:  # CPU sandbox without compiled extension
    _PATH = Path(__file__).resolve().parents[1] / "resin" / "backend" / "decode_turns.py"
    _SPEC = importlib.util.spec_from_file_location("_decode_turns_regime_test", _PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    turns_module = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = turns_module
    _SPEC.loader.exec_module(turns_module)

DecodeTurns = turns_module.DecodeTurns
EngineTurns = turns_module.EngineTurns
TurnSchedule = turns_module.TurnSchedule
pack_phase_load = turns_module.pack_phase_load
unpack_phase_load = turns_module.unpack_phase_load


def test_parse_and_steps_for_regimes():
    sched = TurnSchedule.parse("2:6,4:9,*:12,queue>=3:6")
    assert sched.canonical() == "2:6,4:9,*:12,queue>=3:6"
    # Low-D prefill burst
    assert sched.steps_for(1, 1) == 6
    assert sched.steps_for(2, 1) == 6
    # Mid-D
    assert sched.steps_for(3, 1) == 9
    assert sched.steps_for(4, 2) == 9
    # High-D decode protection
    assert sched.steps_for(5, 1) == 12
    assert sched.steps_for(8, 2) == 12
    assert sched.steps_for(16, 1) == 12
    # Queue-pressure clamp when waiting prefills reach threshold
    assert sched.steps_for(8, 3) == 6
    assert sched.steps_for(4, 5) == 6
    assert sched.steps_for(1, 5) == 6


def test_from_env_is_opt_in_and_strict():
    assert TurnSchedule.from_env({}) is None
    assert TurnSchedule.from_env({"RESIN_SCHED_DYNAMIC_TURNS": ""}) is None
    assert TurnSchedule.from_env({"RESIN_SCHED_DYNAMIC_TURNS": "0"}) is None
    assert TurnSchedule.from_env({"RESIN_SCHED_DYNAMIC_TURNS": "off"}) is None
    assert TurnSchedule.from_env({"RESIN_SCHED_DYNAMIC_TURNS": "false"}) is None
    parsed = TurnSchedule.from_env({"RESIN_SCHED_DYNAMIC_TURNS": "2:6,*:12"})
    assert parsed == TurnSchedule(((2, 6),), 12)
    for bad in ("1", "true", "bad", "2:6", "*:0"):
        with pytest.raises(ValueError):
            TurnSchedule.from_env({"RESIN_SCHED_DYNAMIC_TURNS": bad})


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "2:6",  # missing '*' high-batch clause
        "*:0",  # non-positive k
        "0:4,*:8",  # non-positive max_decoders
        "4:9,2:6,*:12",  # non-increasing tiers
        "2:6,2:8,*:12",  # duplicate tier boundary
        "*:8,*:10",  # duplicate '*'
        "2:6,*:12,queue>=0:4",  # non-positive queue threshold
        "2:6,*:12,queue>=3:0",  # non-positive queue cap
        "2:6,*:12,queue>=3:4,queue>=5:6",  # duplicate queue clause
        "bogus:5,*:8",  # unknown key
        "not_a_clause",
    ],
)
def test_invalid_schedule_raises_value_error(bad):
    with pytest.raises(ValueError):
        TurnSchedule.parse(bad)


def test_phase_load_packing_is_backward_compatible_and_lossless():
    for dec_flag in (False, True):
        for wait_flag in (False, True):
            packed = pack_phase_load(dec_flag, wait_flag)
            assert packed == (int(dec_flag) | (int(wait_flag) << 1))
            assert unpack_phase_load(packed) == (dec_flag, wait_flag, 0, 0)
    packed = pack_phase_load(True, True, decoders=14, waiting_prefills=5)
    assert unpack_phase_load(packed) == (True, True, 14, 5)
    clamped = pack_phase_load(True, False, decoders=100_000, waiting_prefills=-3)
    assert unpack_phase_load(clamped) == (True, False, 0xFFFF, 0)


def test_agreed_turns_with_dynamic_schedule_is_rank_invariant():
    sched_a = TurnSchedule.parse("2:6,4:9,*:12,queue>=3:6")
    sched_b = TurnSchedule.parse("2:5,*:10")
    base = DecodeTurns(8, True, True)

    # All drivers agree on the same schedule -> uses domain (D, W).
    votes = [base.vote(sched_a), base.vote(sched_a)]
    assert DecodeTurns.agreed(votes, schedule=sched_a, decoders=1, waiting_prefills=1) == DecodeTurns(6, True, True)
    assert DecodeTurns.agreed(votes, schedule=sched_a, decoders=8, waiting_prefills=1) == DecodeTurns(12, True, True)
    assert DecodeTurns.agreed(votes, schedule=sched_a, decoders=8, waiting_prefills=3) == DecodeTurns(6, True, True)

    # Drivers disagree on schedule (or one is static) -> falls back to default DecodeTurns().
    assert DecodeTurns.agreed([base.vote(sched_a), base.vote(sched_b)], schedule=sched_a, decoders=8) == DecodeTurns()
    assert DecodeTurns.agreed([base.vote(sched_a), base.vote()], schedule=sched_a, decoders=8) == DecodeTurns()
    assert DecodeTurns.agreed(votes, schedule=None, decoders=8) == DecodeTurns()


class _DynamicEngineStub:
    def __init__(self, *, decoders: int, waiting_prefills: int):
        self.decoders = decoders
        self.waiting_prefills = waiting_prefills
        self.overlap = True
        self.overlap_pending = False
        self.overlap_ready = True
        self.steps: list[str] = []

    def set_decode_on_prefill(self, _enabled: bool) -> None:
        pass

    def set_continue_beside_prefill(self, _enabled: bool) -> None:
        pass

    @property
    def has_running_decoders(self) -> bool:
        return self.decoders > 0

    @property
    def running_decode_count(self) -> int:
        return self.decoders

    @property
    def active_request_count(self) -> int:
        return self.decoders + self.waiting_prefills

    @property
    def prefill_waiting(self) -> bool:
        return self.waiting_prefills > 0

    def next_phase(self):
        if self.waiting_prefills > 0:
            return "P"
        return "D" if self.decoders > 0 else None

    def step(self, *, phase=None, allow_overlap=True):
        self.steps.append(phase or self.next_phase())
        return []


def test_engine_turns_switches_regimes_with_live_batch_and_queue():
    sched = TurnSchedule.parse("2:3,4:5,*:7,queue>=3:2")
    base = DecodeTurns(8, True, True)

    # Low-D (D=2, W=1) -> P + 3 D's per cycle
    e_low = _DynamicEngineStub(decoders=2, waiting_prefills=1)
    t_low = EngineTurns(e_low, base, prefill="P", decode="D", schedule=sched)
    for _ in range(9):
        t_low.step()
    assert "".join(e_low.steps) == "PDDDPDDDP"

    # High-D (D=8, W=1) -> P + 7 D's per cycle
    e_high = _DynamicEngineStub(decoders=8, waiting_prefills=1)
    t_high = EngineTurns(e_high, base, prefill="P", decode="D", schedule=sched)
    for _ in range(9):
        t_high.step()
    assert "".join(e_high.steps) == "PDDDDDDDP"

    # High-D with queue pressure (D=8, W=3) -> clamped to P + 2 D's per cycle
    e_queue = _DynamicEngineStub(decoders=8, waiting_prefills=3)
    t_queue = EngineTurns(e_queue, base, prefill="P", decode="D", schedule=sched)
    for _ in range(7):
        t_queue.step()
    assert "".join(e_queue.steps) == "PDDPDDP"

    with pytest.raises(TypeError):
        EngineTurns(e_low, base, prefill="P", decode="D", schedule="2:3,*:7")  # type: ignore[arg-type]
