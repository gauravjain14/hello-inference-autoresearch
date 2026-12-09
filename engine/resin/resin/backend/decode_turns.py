"""Decode turns: which phase a coordinated step runs when mixed steps are off.

Without mixed steps every attention-DP replica runs the same phase in a step,
and a replica with no work of that phase runs an empty step. While prefill and
decode work both exist in the domain, the default alternates one PREFILL step
with one DECODE step, and a replica that has prefill work sits out the DECODE
steps (its engine is prefill-first), so its decoders wait for its whole prefill
backlog.

``DecodeTurns`` changes only that order, never what a step computes:

* ``decode_steps_per_prefill`` (k): up to k DECODE steps follow each PREFILL
  step while both kinds of work exist; a PREFILL step still follows every k
  DECODE steps, so prefill is never starved.
* ``decode_on_prefilling_ranks``: a replica with prefill work runs its admitted
  decoders in DECODE steps (``Engine.set_decode_on_prefill``), and running
  decoders anywhere in the domain make DECODE steps available.

* ``overlap_while_prefilling``: a DECODE step may still be prepared ahead
  (overlapped) while a prompt waits. Off, such steps run one at a time, so the
  GPU idles while the host prepares the next one. The decode order, the steps
  and what they compute do not change; only when the host prepares them.

The defaults (k = 1, off) give exactly the alternation above. The module has no
imports from ``resin`` so the rule is testable without the compiled extension.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class DecodeTurns:
    decode_steps_per_prefill: int = 1
    decode_on_prefilling_ranks: bool = False
    overlap_while_prefilling: bool = False

    def __post_init__(self):
        k = self.decode_steps_per_prefill
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("decode_steps_per_prefill must be an integer >= 1")
        if not isinstance(self.decode_on_prefilling_ranks, bool):
            raise ValueError("decode_on_prefilling_ranks must be a bool")
        if not isinstance(self.overlap_while_prefilling, bool):
            raise ValueError("overlap_while_prefilling must be a bool")
        if self.overlap_while_prefilling and not self.decode_on_prefilling_ranks:
            # Without it no replica with prefill work runs decoders in a DECODE step.
            raise ValueError(
                "overlap_while_prefilling needs decode_on_prefilling_ranks"
            )

    def vote(self) -> tuple[int, int]:
        """The values every driver adds to its phase vote, so all agree: the
        steps per prefill, and the two flags in one number (off, the number is
        0 or 1 as before)."""
        return self.decode_steps_per_prefill, (
            int(self.decode_on_prefilling_ranks)
            | int(self.overlap_while_prefilling) << 1
        )

    @classmethod
    def agreed(cls, votes) -> DecodeTurns:
        """The turns every driver voted, or the defaults if they differ.

        Every driver holds the same vote table, so each derives the same turns
        for the step; a driver that has not yet applied a change (they are
        applied between workloads) can therefore never split the phase.
        """
        votes = list(votes)
        if not votes or any(vote != votes[0] for vote in votes):
            return cls()
        k, flags = votes[0]
        return cls(int(k), bool(int(flags) & 1), bool(int(flags) & 2))


def overlap_allowed(proposals, chosen, turns: DecodeTurns, *, prefill, decode) -> bool:
    """Whether the step's plan may be launched before the previous one is committed.

    ``proposals`` holds each driver's (phase, pending, ready), ``chosen`` the
    step's phase. Off, every driver must propose DECODE (or nothing). With
    ``overlap_while_prefilling`` a DECODE step also overlaps beside replicas
    whose next work is a prompt, since they run their decoders in it. Pending
    and ready must agree as before: one step in flight everywhere, or none.
    """
    if chosen != decode:
        return False
    acceptable = (None, decode) + ((prefill,) if turns.overlap_while_prefilling else ())
    return (
        all(phase in acceptable and ready for phase, _, ready in proposals)
        and len({pending for phase, pending, _ in proposals if phase is not None}) == 1
    )


def available_phases(proposals, waiting_prefill, *, prefill):
    """The phases a coordinated step may run: what the drivers propose, plus
    PREFILL when a driver with a step in flight (which proposes that step's
    phase) reports waiting prefill work in ``waiting_prefill``."""
    phases = {phase for phase, _, _ in proposals} - {None}
    return phases | ({prefill} if any(waiting_prefill) else set())


def choose_phase(
    available,
    decoders_present: bool,
    last_phase,
    decode_run: int,
    turns: DecodeTurns,
    *,
    prefill,
    decode,
):
    """The phase of a coordinated step without mixed steps.

    ``available`` holds the phases the drivers proposed (no ``None``; not
    empty), ``decoders_present`` whether any driver has running decoders,
    ``last_phase`` the previous step's phase (``None`` before the first) and
    ``decode_run`` the number of DECODE steps since the last PREFILL step.
    ``prefill`` and ``decode`` are the two phase values.
    """
    decode_ready = decode in available or (
        turns.decode_on_prefilling_ranks and decoders_present
    )
    if not decode_ready:
        return prefill
    if prefill not in available or last_phase == prefill:
        return decode
    if last_phase == decode and decode_run < turns.decode_steps_per_prefill:
        return decode
    return prefill


def turns_from_environment(turns: DecodeTurns) -> DecodeTurns:
    """``RESIN_STACK_TURN_OVERLAP=1`` adds ``overlap_while_prefilling`` to turns
    that run decoders beside prompts (default off)."""
    if os.environ.get("RESIN_STACK_TURN_OVERLAP") != "1":
        return turns
    return replace(turns, overlap_while_prefilling=turns.decode_on_prefilling_ranks)


class EngineTurns:
    """Decode turns on ONE engine (one GPU: no other replica to vote with).

    The same rule a ``DistributedEngine`` applies to its domain (``available_phases``,
    ``choose_phase``, ``overlap_allowed``), with this engine's own proposal as the only
    one: while prompts and admitted decoders both wait, up to k DECODE steps follow each
    PREFILL step, and a PREFILL step still follows every k DECODE steps. It changes only
    which phase each step runs, never what a step computes. Everything else is the
    wrapped engine's (attribute access falls through to it).

    ``prefill`` and ``decode`` are the engine's two phase values (``BatchPhase``), passed
    in so this module keeps no import of the compiled extension.
    """

    def __init__(self, engine, turns: DecodeTurns, *, prefill, decode):
        if not isinstance(turns, DecodeTurns):
            raise TypeError("decode turns must be a DecodeTurns")
        turns = turns_from_environment(turns)
        self.local, self._turns = engine, turns
        self._prefill, self._decode = prefill, decode
        self._last_phase, self._decode_run = None, 0
        engine.set_decode_on_prefill(turns.decode_on_prefilling_ranks)
        if turns.overlap_while_prefilling:
            engine.set_continue_beside_prefill(True)

    def __getattr__(self, name):
        return getattr(self.local, name)

    @property
    def decode_turns(self) -> DecodeTurns:
        return self._turns

    def step(self, *, allow_overlap=True):
        engine, turns = self.local, self._turns
        proposal = (engine.next_phase(), engine.overlap_pending,
                    bool(allow_overlap and engine.overlap and engine.overlap_ready))
        waiting = bool(engine.prefill_waiting) if turns.overlap_while_prefilling else False
        available = available_phases([proposal], [waiting], prefill=self._prefill)
        if not available:  # nothing selectable: the engine's own step (it returns its finished events, if any)
            return engine.step(allow_overlap=allow_overlap)
        phase = choose_phase(available, bool(engine.has_running_decoders), self._last_phase, self._decode_run, turns,
                             prefill=self._prefill, decode=self._decode)
        overlap = overlap_allowed([proposal], phase, turns, prefill=self._prefill, decode=self._decode)
        self._decode_run = self._decode_run + 1 if phase == self._decode else 0
        self._last_phase = phase
        return engine.step(phase=phase, allow_overlap=overlap)
