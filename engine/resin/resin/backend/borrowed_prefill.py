"""Borrowed prefill: which idle replicas take a share of another replica's long prefill row.

Without mixed steps every attention-DP replica runs the same PREFILL step, and
the step lasts as long as its slowest replica. A replica with a long prompt
runs it chunk by chunk while replicas without prefill work wait for it. In
borrowed prefill, replicas that have no prefill work in a step run contiguous
segments of such a chunk (in rank order) with the context-parallel row split.
A helper holds a copy of the row's history while it helps. The executor
lives elsewhere; this module only chooses who helps whom.

``assign_helpers`` is a pure function of the step's vote table (one
``PrefillRecord`` per replica, in replica order). Every driver holds the same
table, so every driver derives the same assignment without another collective.
The default ``BorrowedPrefill()`` is off. The module has no imports from
``resin``, so the rule is testable without the compiled extension.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def _check_positive(name: str, value: object, *, optional: bool) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer" + (" or None" if optional else ""))


@dataclass(frozen=True)
class BorrowedPrefill:
    """Settings for borrowed prefill (``threshold_tokens=None``: off).

    * ``threshold_tokens``: a replica's oldest prefill row can be borrowed when
      its uncached remainder (this step's chunk included) is at least this
      many tokens.
    * ``min_rows_per_rank``: every segment of a borrowed chunk keeps at least
      this many rows, so a short chunk gets fewer helpers or none.
    * ``max_owners``: at most this many replicas lend out a chunk per step.
    * ``max_helpers``: at most this many helpers per owner (``None``: as many
      as ``min_rows_per_rank`` allows).
    """

    threshold_tokens: int | None = None
    min_rows_per_rank: int = 256
    max_owners: int = 1
    max_helpers: int | None = None

    def __post_init__(self) -> None:
        _check_positive("threshold_tokens", self.threshold_tokens, optional=True)
        _check_positive("min_rows_per_rank", self.min_rows_per_rank, optional=False)
        _check_positive("max_owners", self.max_owners, optional=False)
        _check_positive("max_helpers", self.max_helpers, optional=True)

    @property
    def enabled(self) -> bool:
        return self.threshold_tokens is not None


@dataclass(frozen=True)
class PrefillRecord:
    """One replica's entry in a PREFILL step's vote table (six integers).

    * ``planned_tokens``: prefill tokens the replica plans in this step,
      including its borrowable chunk (0: the replica has no prefill work).
    * ``long_chunk``: tokens of the chunk of its oldest row whose uncached
      remainder is at least the threshold (0: no such row).
    * ``long_context``: that chunk's first position, the history it reads.
    * ``long_uncached``: that row's uncached tokens, this chunk included.
    * ``long_key``: a nonzero key of that row (lane C: a 31-bit hash of its
      request id); 0 when there is no such row.
    * ``copy_key``: the key of the row whose history this replica already
      holds as a helper (0: none).
    """

    planned_tokens: int
    long_chunk: int = 0
    long_context: int = 0
    long_uncached: int = 0
    long_key: int = 0
    copy_key: int = 0

    def __post_init__(self) -> None:
        for name in ("planned_tokens", "long_chunk", "long_context", "long_uncached", "long_key", "copy_key"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.long_chunk > min(self.planned_tokens, self.long_uncached):
            raise ValueError("long_chunk exceeds the planned tokens or the row's remainder")
        if bool(self.long_chunk) != bool(self.long_key):
            raise ValueError("a long row needs a nonzero key, and only a long row has one")


def assign_helpers(
    records: Sequence[PrefillRecord], settings: BorrowedPrefill
) -> dict[int, tuple[int, ...]]:
    """Map each owner replica to the replicas that run segments of its chunk.

    Owners are replicas whose long row has at least
    ``settings.threshold_tokens`` uncached tokens left. They are ranked by
    planned tokens (most first), then by deeper history, then by lower replica
    index; only the first ``settings.max_owners`` lend out a chunk. Helpers
    plan no prefill tokens and hold no copy, or a copy of that owner's row.
    Owners take helpers one at a time in turn, each preferring a helper that
    already holds its row's copy, then the lowest index. An owner stops when
    one more helper would leave a segment shorter than
    ``settings.min_rows_per_rank`` or exceed ``settings.max_helpers``. Owners
    without helpers are omitted; helpers are listed in replica order.
    """
    if not settings.enabled:
        return {}
    assert settings.threshold_tokens is not None
    owners = sorted(
        (
            index
            for index, record in enumerate(records)
            if record.long_chunk and record.long_uncached >= settings.threshold_tokens
        ),
        key=lambda index: (-records[index].planned_tokens, -records[index].long_context, index),
    )[: settings.max_owners]
    idle = [index for index, record in enumerate(records) if record.planned_tokens == 0]

    def limit(record: PrefillRecord) -> int:
        helpers = max(0, record.long_chunk // settings.min_rows_per_rank - 1)
        return helpers if settings.max_helpers is None else min(helpers, settings.max_helpers)

    assigned: dict[int, list[int]] = {owner: [] for owner in owners}
    progress = True
    while idle and progress:
        progress = False
        for owner in owners:
            key = records[owner].long_key
            if len(assigned[owner]) >= limit(records[owner]):
                continue
            eligible = [index for index in idle if records[index].copy_key in (0, key)]
            if not eligible:
                continue
            helper = min(eligible, key=lambda index: (records[index].copy_key != key, index))
            idle.remove(helper)
            assigned[owner].append(helper)
            progress = True
    return {owner: tuple(sorted(helpers)) for owner, helpers in assigned.items() if helpers}


__all__ = ["BorrowedPrefill", "PrefillRecord", "assign_helpers"]
