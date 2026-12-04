"""Row-partitioned context parallelism for V4.1 prefill (``cp_partition="rows"``).

Each rank of the CP group owns one contiguous segment of a prefill call's rows and
keeps it through every layer: projections, indexer scoring, sparse attention, HC
and FFN. Only values that are written to the cache cross ranks. Every rank gathers
them and stores the complete chunk with the ordinary store kernels, so all ranks
keep byte-identical pages, including the compressor's ordered state.

Segment bounds are host integers derived from the row count alone, so every rank
computes the same plan and enters the same collectives, including ranks that own
no rows.

Decode is not partitioned: CP ranks run identical decode rows, and the routed
experts deduplicate them across the replica. Prefill FFN rows differ per rank, so
the experts use their distinct-row dispatch inside ``distinct_rows()``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
from torch import Tensor

_DISTINCT_ROWS: ContextVar[bool] = ContextVar("v41_cp_distinct_rows", default=False)


@contextmanager
def distinct_rows() -> Iterator[None]:
    """Mark FFN rows as distinct per CP rank (row-partitioned prefill and its capture)."""
    token = _DISTINCT_ROWS.set(True)
    try:
        yield
    finally:
        _DISTINCT_ROWS.reset(token)


def rows_are_distinct() -> bool:
    return _DISTINCT_ROWS.get()


def row_bounds(
    total: int, size: int, *, min_rows: int = 1
) -> tuple[tuple[int, int], ...]:
    """Contiguous [start, stop) per rank, Resin's balanced CP split.

    A chunk shorter than ``size * min_rows`` rows runs on the last rank alone: below
    that the per-rank fixed costs of a split outweigh its work.
    """
    if type(total) is not int or total < 0:
        raise ValueError("the row count must be a nonnegative integer")
    if type(size) is not int or size <= 0:
        raise ValueError("the context-parallel size must be a positive integer")
    if type(min_rows) is not int or min_rows <= 0:
        raise ValueError("the minimum rows per rank must be a positive integer")
    if total < size * min_rows:
        return ((0, 0),) * (size - 1) + ((0, total),)
    return tuple((total * r // size, total * (r + 1) // size) for r in range(size))


def retained_bounds(
    bounds: tuple[tuple[int, int], ...], first: int
) -> tuple[tuple[int, int], ...]:
    """Each rank's share of the rows [first, total) in the retained row space."""
    return tuple(
        (max(start, first) - first, max(stop, first) - first) for start, stop in bounds
    )


@dataclass(frozen=True)
class ChunkRows:
    """One prefill call's row segments over a CP group, and their exchange.

    ``bounds[r]`` is rank r's [start, stop) in this call's row space. Tensors that
    cross ranks are batch-1 row tensors [1, rows, ...]: ``select`` takes this
    rank's segment of a full tensor, ``gather`` rebuilds the full tensor from every
    rank's segment with one padded all-gather.
    """

    bounds: tuple[tuple[int, int], ...]
    rank: int
    group: object = field(repr=False)
    distributed: object = field(repr=False)

    @classmethod
    def split(cls, total: int, group, *, distributed, min_rows: int = 1) -> ChunkRows:
        bounds = row_bounds(total, group.size, min_rows=min_rows)
        return cls(bounds, group.local_rank, group, distributed)

    @property
    def start(self) -> int:
        return self.bounds[self.rank][0]

    @property
    def stop(self) -> int:
        return self.bounds[self.rank][1]

    @property
    def local_rows(self) -> int:
        return self.stop - self.start

    @property
    def total(self) -> int:
        return self.bounds[-1][1]

    @property
    def capacity(self) -> int:
        """Rows each rank contributes to the padded all-gather."""
        return max(stop - start for start, stop in self.bounds)

    def retain(self, first: int) -> ChunkRows:
        """The segments of the retained rows [first, total), e.g. after replay compaction.

        A rank keeps only the retained rows inside its own segment; rows never move
        between ranks.
        """
        if type(first) is not int or not 0 <= first <= self.total:
            raise ValueError("the first retained row is outside this chunk")
        return ChunkRows(
            retained_bounds(self.bounds, first), self.rank, self.group, self.distributed
        )

    def retained_local(self, first: int) -> range:
        """This rank's retained rows [first, total), as offsets into its own segment."""
        start, stop = self.start, self.stop
        return range(max(first, start) - start, max(stop, first) - start)

    def select(self, tensor: Tensor) -> Tensor:
        """This rank's segment of a full [1, total, ...] tensor."""
        if tensor.shape[1] != self.total:
            raise ValueError("tensor rows do not match this chunk's row plan")
        return tensor[:, self.start : self.stop]

    def gather(self, local: Tensor) -> Tensor:
        """The full [1, total, ...] tensor from every rank's [1, local_rows, ...] segment.

        Every rank contributes ``capacity`` rows (zero-padded); the segments are
        then cut from the gathered block with views, without host-to-device
        index copies, so the prefill stream never waits on the host here.
        """
        if local.ndim < 2 or local.shape[0] != 1 or local.shape[1] != self.local_rows:
            raise ValueError("local tensor rows do not match this rank's segment")
        if self.group.size == 1:
            return local
        rest, capacity, size = local.shape[2:], self.capacity, self.group.size
        if not capacity:
            return local.new_empty((1, 0, *rest))
        if self.local_rows == capacity:
            padded = local[0].contiguous()
        else:
            padded = local.new_zeros((capacity, *rest))
            padded[: self.local_rows].copy_(local[0])
        gathered = local.new_empty((size * capacity, *rest))
        self.distributed.all_gather_into_tensor(gathered, padded, group=self.group.handle)
        blocks = gathered.view(size, capacity, *rest)
        if all(stop - start == capacity for start, stop in self.bounds):
            return gathered[None]
        return torch.cat(
            [blocks[rank, : stop - start] for rank, (start, stop) in enumerate(self.bounds)]
        )[None]


__all__ = [
    "ChunkRows",
    "distinct_rows",
    "retained_bounds",
    "row_bounds",
    "rows_are_distinct",
]
