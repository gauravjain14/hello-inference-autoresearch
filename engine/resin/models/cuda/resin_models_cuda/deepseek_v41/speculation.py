"""DeepSeek-V4.1 DSpark settings and bookkeeping: draft widths per batch
bucket, and the confidence head's predicted against observed acceptance."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class DraftSchedule:
    """How many tokens a captured decode graph drafts and verifies.

    ``by_batch`` holds ``(min_rows, draft_tokens)`` steps: a graph whose
    batch bucket holds at least ``min_rows`` rows uses the ``draft_tokens`` of
    the last step it reaches; smaller buckets use the runner's full width.
    ``min_rows`` increase and ``draft_tokens`` never grow, from at most
    ``width`` down to 1, so larger batches verify fewer drafts. Without
    steps every graph uses ``width``. Each width is fixed per graph, so every
    rank of an agreed graph verifies the same number of drafts.
    """

    width: int
    by_batch: tuple[tuple[int, int], ...] = ()

    @classmethod
    def parse(cls, width: int, by_batch: Iterable[Iterable[int]]) -> DraftSchedule:
        """Validate ``by_batch`` (any iterable of pairs, e.g. from JSON)."""
        steps = tuple(tuple(step) for step in by_batch)
        if steps and not width:
            raise ValueError("draft_tokens_by_batch requires DSpark speculation")
        previous_rows, previous_tokens = 0, width
        for step in steps:
            if len(step) != 2 or any(type(value) is not int for value in step):
                raise ValueError("draft_tokens_by_batch holds (min_rows, tokens) pairs")
            rows, tokens = step
            if rows <= previous_rows:
                raise ValueError("draft_tokens_by_batch rows must increase from 1")
            if not 0 < tokens <= previous_tokens:
                raise ValueError(
                    "draft_tokens_by_batch tokens must lie in [1, "
                    "speculative_draft_tokens] and never grow with the batch"
                )
            previous_rows, previous_tokens = rows, tokens
        return cls(width, steps)

    def for_rows(self, rows: int) -> int:
        """Draft tokens of a graph whose batch bucket holds ``rows`` rows."""
        tokens = self.width
        for min_rows, step_tokens in self.by_batch:
            if rows < min_rows:
                break
            tokens = step_tokens
        return tokens

    @property
    def narrowest(self) -> int:
        return self.by_batch[-1][1] if self.by_batch else self.width


class DraftConfidenceStats:
    """Per draft position: the acceptance DSpark's confidence head predicts
    and the acceptance verification observed, summed over verified rows.

    A row's predicted chance of accepting position ``i`` is its survival, the
    product of its confidences at positions ``0..i``; it is observed accepted
    there when it accepted more than ``i`` drafts. Counters stay on the device,
    so recording never synchronizes; ``snapshot`` reads them.
    """

    def __init__(self, positions: int, device: torch.device | str) -> None:
        if type(positions) is not int or positions <= 0:
            raise ValueError("positions must be a positive integer")
        self.positions = positions
        self.rows = torch.zeros(positions, dtype=torch.int64, device=device)
        self.predicted = torch.zeros(positions, dtype=torch.float64, device=device)
        self.accepted = torch.zeros(positions, dtype=torch.int64, device=device)

    def record(self, confidence: torch.Tensor, accepted_drafts: torch.Tensor) -> None:
        """``confidence`` ``[rows, width]`` probabilities of verified rows and
        ``accepted_drafts`` ``[rows]``, each row's accepted draft count."""
        rows, width = confidence.shape
        if width > self.positions or accepted_drafts.shape != (rows,):
            raise ValueError("confidence and acceptance must describe the same rows")
        if not rows:
            return
        columns = torch.arange(width, device=confidence.device)
        survival = confidence.double().cumprod(dim=1)
        self.rows[:width] += rows
        self.predicted[:width] += survival.sum(dim=0)
        self.accepted[:width] += (accepted_drafts[:, None] > columns).sum(dim=0)

    def snapshot(self) -> dict[str, list[int] | list[float]]:
        return {
            "rows": self.rows.tolist(),
            "predicted_accepted": self.predicted.tolist(),
            "observed_accepted": self.accepted.tolist(),
        }
