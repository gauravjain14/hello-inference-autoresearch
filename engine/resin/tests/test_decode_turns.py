"""The decode-turns phase rule (CPU; runs without the compiled extension too).

``resin.backend.decode_turns`` imports nothing from ``resin``. Where the Rust
extension is not built, this module loads it from its file in the source tree.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import pytest

try:
    from resin.backend import decode_turns as turns_module
except ImportError:  # no compiled extension: the module's own file
    _PATH = Path(__file__).resolve().parents[1] / "resin" / "backend" / "decode_turns.py"
    _SPEC = importlib.util.spec_from_file_location("_decode_turns_under_test", _PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    turns_module = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = turns_module  # dataclasses resolve the module by name
    _SPEC.loader.exec_module(turns_module)
DecodeTurns, choose_phase = turns_module.DecodeTurns, turns_module.choose_phase

P, D = "prefill", "decode"


def _before(available, last_phase):
    """The rule before decode turns (distributed.py at 29e7fa5)."""
    return D if D in available and (last_phase == P or P not in available) else P


def _choose(available, decoders_present, last_phase, decode_run, turns):
    return choose_phase(
        available, decoders_present, last_phase, decode_run, turns, prefill=P, decode=D
    )


def _run(turns, steps, *, available=frozenset({P, D}), decoders_present=True):
    """Phases of `steps` coordinated steps under constant proposals."""
    last, run, out = None, 0, []
    for _ in range(steps):
        phase = _choose(available, decoders_present, last, run, turns)
        run = run + 1 if phase == D else 0
        last = phase
        out.append(phase)
    return "".join(phase[0].upper() for phase in out)


def test_the_defaults_reproduce_the_previous_rule_for_every_input():
    availables = [frozenset(s) for s in ({P}, {D}, {P, D})]
    for available, present, last, run in itertools.product(
        availables, (False, True), (None, P, D), range(6)
    ):
        if (last == D) != (run > 0):
            continue  # decode_run counts the DECODE steps since the last PREFILL
        assert _choose(available, present, last, run, DecodeTurns()) == _before(
            available, last
        ), (available, present, last, run)


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, "PDPDPDPDPDPD"),
        (2, "PDDPDDPDDPDD"),
        (4, "PDDDDPDDDDPD"),
    ],
)
def test_k_decode_steps_follow_each_prefill_step(k, expected):
    assert _run(DecodeTurns(decode_steps_per_prefill=k), 12) == expected
    # The new rank behaviour does not change the order while some replica
    # proposes DECODE.
    assert (
        _run(DecodeTurns(decode_steps_per_prefill=k, decode_on_prefilling_ranks=True), 12)
        == expected
    )


def test_prefill_arriving_after_a_long_decode_run_goes_next():
    for k in (1, 2, 4):
        turns = DecodeTurns(decode_steps_per_prefill=k)
        # Twenty decode-only steps, then prefill work appears.
        assert _choose({P, D}, True, D, 20, turns) == P
        assert _choose({D}, True, D, 20, turns) == D


def test_decoders_only_on_prefilling_replicas():
    only_prefill = frozenset({P})
    # Before: every replica with decoders also has prefill work, so their
    # decoders wait for all of it.
    assert _run(DecodeTurns(), 8, available=only_prefill) == "PPPPPPPP"
    assert (
        _run(DecodeTurns(decode_steps_per_prefill=4), 8, available=only_prefill)
        == "PPPPPPPP"
    )
    on = DecodeTurns(decode_on_prefilling_ranks=True)
    assert _run(on, 8, available=only_prefill) == "PDPDPDPD"
    on4 = DecodeTurns(decode_steps_per_prefill=4, decode_on_prefilling_ranks=True)
    assert _run(on4, 8, available=only_prefill) == "PDDDDPDD"
    # No running decoder anywhere: prefill only, whatever the turns.
    assert _run(on4, 4, available=only_prefill, decoders_present=False) == "PPPP"


def test_turns_apply_only_when_every_driver_agrees():
    assert DecodeTurns.agreed([(2, 1), (2, 1)]) == DecodeTurns(2, True)
    assert DecodeTurns.agreed([(2, 1), (1, 0)]) == DecodeTurns()
    assert DecodeTurns.agreed([(4, 0), (4, 1)]) == DecodeTurns()
    assert DecodeTurns.agreed([]) == DecodeTurns()
    assert DecodeTurns(3, True).vote() == (3, 1)
    assert DecodeTurns().vote() == (1, 0)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "2"])
def test_invalid_decode_steps_per_prefill(k):
    with pytest.raises(ValueError):
        DecodeTurns(decode_steps_per_prefill=k)


def test_invalid_decode_on_prefilling_ranks():
    with pytest.raises(ValueError):
        DecodeTurns(decode_on_prefilling_ranks=1)


# --- overlap_while_prefilling -------------------------------------------------

OVERLAP = DecodeTurns(8, True, True)


def _allowed(proposals, chosen, turns):
    return turns_module.overlap_allowed(proposals, chosen, turns, prefill=P, decode=D)


def test_overlap_is_off_by_default_and_needs_decoders_beside_prompts():
    assert DecodeTurns().overlap_while_prefilling is False
    assert OVERLAP.vote() == (8, 3)
    assert DecodeTurns.agreed([(8, 3), (8, 3)]) == OVERLAP
    assert DecodeTurns.agreed([(8, 3), (8, 1)]) == DecodeTurns()  # drivers differ: the defaults
    with pytest.raises(ValueError):
        DecodeTurns(8, False, True)
    with pytest.raises(ValueError):
        DecodeTurns(8, True, 1)


def test_without_the_switch_overlap_is_exactly_the_old_rule():
    for proposals in itertools.product(
        itertools.product((None, P, D), (False, True), (False, True)), repeat=2
    ):
        old = all(p in (None, D) and r for p, _, r in proposals) and (
            len({pending for p, pending, _ in proposals if p is not None}) == 1
        )
        # The old rule was evaluated whatever the phase; a PREFILL step needs a PREFILL proposal, which it refuses.
        for turns in (DecodeTurns(), DecodeTurns(4, True)):
            assert _allowed(proposals, D, turns) == old
            assert not _allowed(proposals, P, turns)


def test_a_waiting_prompt_no_longer_stops_overlap_in_a_decode_step():
    prompt_waits = [(P, False, True)]
    assert not _allowed(prompt_waits, D, DecodeTurns(8, True))
    assert _allowed(prompt_waits, D, OVERLAP)
    assert not _allowed(prompt_waits, P, OVERLAP)  # never in the prompt's own step
    # Still refused: a driver that is not ready, or one step in flight on one driver only.
    assert not _allowed([(P, False, True), (D, False, False)], D, OVERLAP)
    assert not _allowed([(P, False, True), (D, True, True)], D, OVERLAP)


def test_waiting_prompts_are_seen_past_the_step_in_flight():
    # A driver with a step in flight proposes that step's phase (DECODE).
    in_flight = [(D, True, True)]
    phases = lambda waiting: turns_module.available_phases(in_flight, waiting, prefill=P)  # noqa: E731
    assert phases([0]) == {D}
    assert phases([2]) == {P, D}
    assert turns_module.available_phases([(None, False, True)], [0], prefill=P) == set()


def _serve(turns, *, prompts, decode_steps, steps=200):
    """A toy driver: one decoder that is always running, `prompts` prompt steps to run, and the engine's rules for the
    step in flight. Returns the launches in order ("d" a decode launch made ahead of its predecessor's commit, "D" one
    that was not, "P" a prompt launch) and how many decode steps ran between prompts."""
    last, run, pending, launches = None, 0, False, []
    for _ in range(steps):
        if not prompts and launches.count("D") + launches.count("d") >= decode_steps:
            break
        waiting = int(turns.overlap_while_prefilling and pending and prompts > 0) * 2
        # With a step in flight a driver proposes that step's phase, else prefill first.
        proposal = D if pending else (P if prompts else D)
        proposals = [(proposal, pending, True)]
        available = turns_module.available_phases(proposals, [waiting], prefill=P)
        phase = _choose(available, True, last, run, turns)
        overlap = _allowed(proposals, phase, turns)
        # the engine: a continuation is possible beside waiting prompts only with the switch
        can_continue = turns.overlap_while_prefilling or prompts == 0
        if phase == P:
            pending = False  # with the switch the prompt step commits the decode step in flight first
            launches.append("P")
            prompts -= 1
        else:
            if pending and not (overlap and can_continue):
                pending = False  # the old drain: a step call that only commits
                launches.append("-")
            elif overlap and can_continue:
                launches.append("d" if pending else "D")
                pending = True
            else:
                launches.append("D")
        run = run + 1 if phase == D else 0
        last = phase
    return "".join(launches)


def test_toy_driver_overlaps_between_prompts_and_never_starves_them():
    off = _serve(DecodeTurns(8, True), prompts=3, decode_steps=0)
    on = _serve(OVERLAP, prompts=3, decode_steps=0)
    assert off.startswith("PDDDDDDDDPDDDDDDDDP")  # one at a time
    assert on.startswith("PDdddddddPDdddddddP")  # only the first decode of a run is not prepared ahead
    assert "-" not in on  # no step call is spent on a commit alone
    # The same order of decode and prompt launches with and without the switch.
    assert off.upper() == on.upper()


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_prompts_run_after_at_most_k_decode_steps_with_overlap(k):
    launches = _serve(DecodeTurns(k, True, True), prompts=5, decode_steps=0)
    runs = [len(run) for run in launches.split("P")]
    assert launches.count("P") == 5
    assert max(runs[1:-1]) == k


class _OneEngine:
    """A stand-in single engine: `prompts` prefill steps of work and `decoders` running replies; records each step's phase."""

    def __init__(self, prompts, decoders):
        self.prompts, self.decoders, self.steps = prompts, decoders, []
        self.decode_on_prefill = None
        self.overlap, self.overlap_pending, self.overlap_ready, self.prefill_waiting = True, False, True, False

    def set_decode_on_prefill(self, on):
        self.decode_on_prefill = on

    def set_continue_beside_prefill(self, on):
        self.continue_beside = on

    @property
    def has_running_decoders(self):
        return self.decoders > 0

    def next_phase(self):  # prefill-first, as the engine's scheduler selects
        return "P" if self.prompts else ("D" if self.decoders else None)

    def step(self, *, phase=None, allow_overlap=True):
        phase = phase or self.next_phase()
        self.steps.append((phase, allow_overlap))
        if phase == "P":
            self.prompts -= 1
        return []

    def submit(self, *a):
        return "lease"


def test_one_engine_gets_k_decode_steps_per_prompt_step_and_prompts_are_never_starved():
    EngineTurns = turns_module.EngineTurns

    e = _OneEngine(prompts=3, decoders=2)
    t = EngineTurns(e, DecodeTurns(4, True), prefill="P", decode="D")
    assert e.decode_on_prefill is True and t.decode_turns.decode_steps_per_prefill == 4
    for _ in range(13):
        t.step()
    phases = "".join(p for p, _ in e.steps)
    assert phases == "PDDDDPDDDDPDD"  # 4 decode steps per prompt step while both wait, then decode only
    assert all(not o for p, o in e.steps if p == "P") and e.steps[-1] == ("D", True)  # only decode steps overlap
    assert t.submit() == "lease" and t.local is e  # everything else is the engine's


def test_one_engine_with_turns_off_or_no_decoders_runs_prompt_first():
    EngineTurns = turns_module.EngineTurns

    e = _OneEngine(prompts=2, decoders=0)
    t = EngineTurns(e, DecodeTurns(4, True), prefill="P", decode="D")
    t.step(); t.step()
    assert [p for p, _ in e.steps] == ["P", "P"]
    e2 = _OneEngine(prompts=2, decoders=1)
    t2 = EngineTurns(e2, DecodeTurns(1, False), prefill="P", decode="D")  # decoders don't run beside prompts
    t2.step(); t2.step(); t2.step()
    assert [p for p, _ in e2.steps] == ["P", "P", "D"]


def test_one_engine_turns_honors_env_turn_overlap_flag(monkeypatch):
    EngineTurns = turns_module.EngineTurns

    monkeypatch.delenv("RESIN_STACK_TURN_OVERLAP", raising=False)
    e_off = _OneEngine(prompts=2, decoders=1)
    e_off.continue_beside = False
    t_off = EngineTurns(e_off, DecodeTurns(2, True), prefill="P", decode="D")
    assert t_off.decode_turns.overlap_while_prefilling is False
    assert e_off.continue_beside is False
    t_off.step(); t_off.step()
    assert e_off.steps == [("P", False), ("D", False)]

    monkeypatch.setenv("RESIN_STACK_TURN_OVERLAP", "1")
    e_on = _OneEngine(prompts=2, decoders=1)
    e_on.continue_beside = False
    t_on = EngineTurns(e_on, DecodeTurns(2, True), prefill="P", decode="D")
    assert t_on.decode_turns.overlap_while_prefilling is True
    assert e_on.continue_beside is True
    t_on.step(); t_on.step(); t_on.step(); t_on.step()
    assert e_on.steps == [("P", False), ("D", True), ("D", True), ("P", False)]

    e_no_dop = _OneEngine(prompts=1, decoders=1)
    e_no_dop.continue_beside = False
    t_no_dop = EngineTurns(e_no_dop, DecodeTurns(2, False), prefill="P", decode="D")
    assert t_no_dop.decode_turns.overlap_while_prefilling is False
    assert e_no_dop.continue_beside is False
