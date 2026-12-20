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
from hashlib import blake2b

DYNAMIC_TURNS_ENV = "RESIN_SCHED_DYNAMIC_TURNS"
_LOAD_MASK = 0xFFFF
_SIG_MASK = (1 << 31) - 1


def pack_phase_load(
    decoding: bool, waiting: bool, decoders: int = 0, waiting_prefills: int = 0
) -> int:
    """Pack per-driver phase flags and optional load counts into one int64 field."""
    dec = min(max(int(decoders), 0), _LOAD_MASK)
    wait = min(max(int(waiting_prefills), 0), _LOAD_MASK)
    return (int(bool(decoding)) | (int(bool(waiting)) << 1) | (dec << 2) | (wait << 18))


def unpack_phase_load(field: int) -> tuple[bool, bool, int, int]:
    """Inverse of ``pack_phase_load`` -> (decoding, waiting, decoders, waiting_prefills)."""
    value = int(field)
    return (
        bool(value & 1),
        bool(value & 2),
        (value >> 2) & _LOAD_MASK,
        (value >> 18) & _LOAD_MASK,
    )


@dataclass(frozen=True)
class TurnSchedule:
    """Batch-size and prefill-queue-aware decode_steps_per_prefill schedule.

    Each tier ``(max_decoders, k)`` selects ``k`` decode steps per prefill step
    when active decoders ``<= max_decoders``; above the highest tier ``high_steps``
    applies. An optional ``queue_threshold`` clamps ``k`` to ``queue_cap_steps``
    when waiting prefill requests reach ``queue_threshold`` so prefill queues
    drain without stalling into long multi-request TTFT tails.
    """

    tiers: tuple[tuple[int, int], ...]
    high_steps: int
    queue_threshold: int | None = None
    queue_cap_steps: int | None = None

    def __post_init__(self):
        prev_d = 0
        for max_d, k in self.tiers:
            if isinstance(max_d, bool) or not isinstance(max_d, int) or max_d < 1:
                raise ValueError("tier max_decoders must be an integer >= 1")
            if max_d <= prev_d:
                raise ValueError("tier max_decoders must be strictly increasing")
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError("tier decode steps must be an integer >= 1")
            prev_d = max_d
        if (
            isinstance(self.high_steps, bool)
            or not isinstance(self.high_steps, int)
            or self.high_steps < 1
        ):
            raise ValueError("high_steps must be an integer >= 1")
        if (self.queue_threshold is None) != (self.queue_cap_steps is None):
            raise ValueError("queue_threshold and queue_cap_steps must be set together")
        if self.queue_threshold is not None:
            if (
                isinstance(self.queue_threshold, bool)
                or not isinstance(self.queue_threshold, int)
                or self.queue_threshold < 1
            ):
                raise ValueError("queue_threshold must be an integer >= 1")
            if (
                isinstance(self.queue_cap_steps, bool)
                or not isinstance(self.queue_cap_steps, int)
                or self.queue_cap_steps < 1
            ):
                raise ValueError("queue_cap_steps must be an integer >= 1")

    @classmethod
    def parse(cls, spec: str) -> TurnSchedule:
        """Parse ``D_max:k,...,*:k_high[,queue>=W:k_q]`` strictly (errors on invalid syntax)."""
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError("dynamic turns spec must be a non-empty string")
        tiers: list[tuple[int, int]] = []
        high_steps: int | None = None
        queue_threshold: int | None = None
        queue_cap_steps: int | None = None
        for raw_part in spec.split(","):
            part = raw_part.strip()
            if not part or ":" not in part:
                raise ValueError(f"invalid dynamic turns clause {raw_part!r}")
            lhs, rhs = (item.strip() for item in part.split(":", 1))
            try:
                k = int(rhs)
            except ValueError as exc:
                raise ValueError(f"invalid decode step count in {raw_part!r}") from exc
            if lhs == "*":
                if high_steps is not None:
                    raise ValueError("duplicate '*' clause in dynamic turns spec")
                high_steps = k
            elif lhs.startswith("queue>="):
                if queue_threshold is not None:
                    raise ValueError("duplicate 'queue>=' clause in dynamic turns spec")
                try:
                    queue_threshold = int(lhs[len("queue>=") :].strip())
                except ValueError as exc:
                    raise ValueError(f"invalid queue threshold in {raw_part!r}") from exc
                queue_cap_steps = k
            else:
                try:
                    max_d = int(lhs)
                except ValueError as exc:
                    raise ValueError(f"unknown dynamic turns clause {raw_part!r}") from exc
                tiers.append((max_d, k))
        if high_steps is None:
            raise ValueError("dynamic turns spec requires a '*:<k>' high-batch clause")
        return cls(
            tiers=tuple(tiers),
            high_steps=high_steps,
            queue_threshold=queue_threshold,
            queue_cap_steps=queue_cap_steps,
        )

    @classmethod
    def from_env(cls, env=None) -> TurnSchedule | None:
        source = os.environ if env is None else env
        raw = source.get(DYNAMIC_TURNS_ENV)
        if raw is None:
            return None
        trimmed = raw.strip()
        if not trimmed or trimmed.lower() in ("0", "false", "off"):
            return None
        return cls.parse(trimmed)

    def steps_for(self, decoders: int, waiting_prefills: int = 0) -> int:
        k = self.high_steps
        for max_d, tier_k in self.tiers:
            if decoders <= max_d:
                k = tier_k
                break
        if (
            self.queue_threshold is not None
            and self.queue_cap_steps is not None
            and waiting_prefills >= self.queue_threshold
        ):
            k = min(k, self.queue_cap_steps)
        return k

    def canonical(self) -> str:
        parts = [f"{max_d}:{k}" for max_d, k in self.tiers]
        parts.append(f"*:{self.high_steps}")
        if self.queue_threshold is not None and self.queue_cap_steps is not None:
            parts.append(f"queue>={self.queue_threshold}:{self.queue_cap_steps}")
        return ",".join(parts)

    def signature(self) -> int:
        digest = int.from_bytes(
            blake2b(self.canonical().encode(), digest_size=4).digest(), "big"
        )
        return (digest & _SIG_MASK) or 1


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

    def vote(self, schedule: TurnSchedule | None = None) -> tuple[int, int]:
        """The values every driver adds to its phase vote, so all agree: the
        steps per prefill, and the flags (plus optional dynamic schedule
        signature in upper bits; off, the number is 0..3 as before)."""
        flags = int(self.decode_on_prefilling_ranks) | (
            int(self.overlap_while_prefilling) << 1
        )
        if schedule is not None:
            flags |= schedule.signature() << 2
        return self.decode_steps_per_prefill, flags

    @classmethod
    def agreed(
        cls,
        votes,
        *,
        schedule: TurnSchedule | None = None,
        decoders: int = 0,
        waiting_prefills: int = 0,
    ) -> DecodeTurns:
        """The turns every driver voted, or the defaults if they differ.

        Every driver holds the same vote table, so each derives the same turns
        for the step; a driver that has not yet applied a change (they are
        applied between workloads) can therefore never split the phase.
        """
        votes = list(votes)
        if not votes or any(vote != votes[0] for vote in votes):
            return cls()
        k, flags = votes[0]
        sig = int(flags) >> 2
        if sig != 0:
            if schedule is None or schedule.signature() != sig:
                return cls()
            k = schedule.steps_for(decoders, waiting_prefills)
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

    def __init__(
        self,
        engine,
        turns: DecodeTurns,
        *,
        prefill,
        decode,
        schedule: TurnSchedule | None = None,
    ):
        if not isinstance(turns, DecodeTurns):
            raise TypeError("decode turns must be a DecodeTurns")
        if schedule is not None and not isinstance(schedule, TurnSchedule):
            raise TypeError("schedule must be a TurnSchedule or None")
        turns = turns_from_environment(turns)
        self.local, self._turns = engine, turns
        self._schedule = TurnSchedule.from_env() if schedule is None else schedule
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

    @property
    def dynamic_turns(self) -> TurnSchedule | None:
        return self._schedule

    def step(self, *, allow_overlap=True):
        engine, turns = self.local, self._turns
        proposal = (engine.next_phase(), engine.overlap_pending,
                    bool(allow_overlap and engine.overlap and engine.overlap_ready))
        waiting = bool(engine.prefill_waiting) if turns.overlap_while_prefilling else False
        available = available_phases([proposal], [waiting], prefill=self._prefill)
        if not available:  # nothing selectable: the engine's own step (it returns its finished events, if any)
            return engine.step(allow_overlap=allow_overlap)
        active_turns = turns
        if self._schedule is not None:
            decoders = int(engine.running_decode_count)
            waiting_prefills = (
                max(0, int(engine.active_request_count) - decoders)
                if self._prefill in available
                else 0
            )
            active_turns = DecodeTurns(
                self._schedule.steps_for(decoders, waiting_prefills),
                turns.decode_on_prefilling_ranks,
                turns.overlap_while_prefilling,
            )
        phase = choose_phase(available, bool(engine.has_running_decoders), self._last_phase, self._decode_run, active_turns,
                             prefill=self._prefill, decode=self._decode)
        overlap = overlap_allowed([proposal], phase, active_turns, prefill=self._prefill, decode=self._decode)
        self._decode_run = self._decode_run + 1 if phase == self._decode else 0
        self._last_phase = phase
        return engine.step(phase=phase, allow_overlap=overlap)
