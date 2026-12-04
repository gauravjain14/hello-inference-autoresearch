"""Host helpers for MIXED plans on the CUDA runner.

A MIXED plan (Rust engine, ``SchedulerConfig(mixed_steps=True)`` with a runner
that declares ``RunnerConfig.mixed_steps``) lists its decode rows first (one token each,
leased like decode-plan rows) and then its prefill rows. The runner executes it
as one step; these helpers derive the equivalent pure DECODE and PREFILL plans
(same rows, same cache leases, same sampling parameters) and merge per-part
outputs back into one ForwardOutput in plan row order.

The runner's ``mixed_forward`` option selects how a MIXED plan runs:

* ``fused`` (default): draft for the decode rows, then ONE target forward in
  which every layer runs attention per row group (decode-style for the K+1
  verify rows of each decoder, prefill-style for the first prefill row) and one
  FFN/MoE call over the concatenated rows, so expert and shared-expert weights
  stream once per layer; then DSpark commit, acceptance and sampling as usual.
* ``lockstep``: the same lockstep forward with separate FFN calls per group
  (diagnostic: isolates the merged FFN from the rest of the plumbing).
* ``split``: the decode sub-plan through the pure decode path (captured graph),
  then the prefill sub-plan through the pure prefill path (reference).

Under attention DP with expert parallelism (a ``DistributedEngine`` whose
drivers all set ``SchedulerConfig(mixed_steps=True)``), each rank's plan in a coordinated MIXED step may be MIXED, DECODE,
PREFILL or absent, and every rank makes the same expert exchanges: the DSpark
draft stages, then round 0 (one merged MoE call per layer over that rank's
verify rows and first prefill row, possibly none), then one round per further
prefill row of the busiest rank. ``MixedRankDemand`` is one rank's record in
the single capacity vote that fixes those exchanges' token capacities;
``MixedDemands`` is what every rank derives from all records.

What a rank's mixed forward runs comes from ``runner.local_rows(plan)``, a
``LocalRows``: the decode rows whose draft, verify rows, DSpark commit and
sampling run on this rank, and the prefill rows (as token segments of their
scheduled chunks) whose forward and DSpark commit run here. A rank of an
attention-DP replica runs its whole plan (``LocalRows.whole``). A
context-parallel mesh, where several ranks share one driver's plan, would give
each rank a share of the decode rows and a contiguous segment of each prefill
row's chunk; ``local_parts`` accepts only whole prefill rows until such a mesh
adds the gathers a segment needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from resin import BatchPhase, BatchPlan, CacheGroupPlan, ForwardOutput

MIXED_FORWARD_MODES = ("fused", "lockstep", "split")


def _u32(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.uint32)


def _segments(indptr, rows: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(gather indices, new CSR offsets) of the selected rows of one CSR array."""
    indptr = np.asarray(indptr, dtype=np.int64)
    spans = [np.arange(indptr[row], indptr[row + 1]) for row in rows]
    lengths = [len(span) for span in spans]
    gather = np.concatenate(spans) if spans else np.zeros(0, np.int64)
    return gather.astype(np.int64), _u32(np.concatenate(([0], np.cumsum(lengths))))


def select_rows(
    plan: BatchPlan,
    rows: Sequence[int],
    phase: BatchPhase,
    row_phases: Sequence[BatchPhase] | None = None,
) -> BatchPlan:
    """The given rows of a plan, in order, as a new plan of ``phase``.

    Cache leases, sampling parameters, media and prompt-score requests are the
    selected rows' own, so each row executes exactly as it would in ``plan``.
    """
    rows = [int(row) for row in rows]
    tokens, token_indptr = _segments(plan.token_indptr, rows)
    # Each plan token's index in the new plan (prompt-score indices are flat).
    remap = np.full(len(plan.token_ids), -1, np.int64)
    remap[tokens] = np.arange(len(tokens))
    groups = []
    for group in plan.cache_groups:
        if group.state is not None:
            raise ValueError(
                "mixed plans with recurrent STATE cache groups are not supported"
            )
        blocks, block_indptr = _segments(group.block_indptr, rows)
        groups.append(
            CacheGroupPlan(
                group_index=group.group_index,
                blocks_per_slab=group.blocks_per_slab,
                block_indptr=block_indptr,
                block_slab_ids=_u32(group.block_slab_ids[blocks]),
                block_slotnums=_u32(group.block_slotnums[blocks]),
                block_table_start_indices=_u32(group.block_table_start_indices[rows]),
                append_slab_ids=_u32(group.append_slab_ids[tokens]),
                append_slotnums=_u32(group.append_slotnums[tokens]),
                append_block_offsets=_u32(group.append_block_offsets[tokens]),
            )
        )
    scores, score_indptr = _segments(plan.prompt_score_indptr, rows)
    score_rows = {}
    if len(scores):
        targets, target_indptr = _segments(plan.prompt_target_indptr, scores)
        score_rows = dict(
            prompt_score_indices=_u32(
                remap[np.asarray(plan.prompt_score_indices)[scores]]
            ),
            prompt_score_token_ids=_u32(
                np.asarray(plan.prompt_score_token_ids)[scores]
            ),
            prompt_score_top_counts=_u32(
                np.asarray(plan.prompt_score_top_counts)[scores]
            ),
            prompt_target_indptr=target_indptr,
            prompt_target_token_ids=_u32(
                np.asarray(plan.prompt_target_token_ids)[targets]
            ),
        )
    params, media = plan.sampling_params, plan.media
    return BatchPlan(
        sequence_ids=np.ascontiguousarray(
            np.asarray(plan.sequence_ids)[rows], dtype=np.uint64
        ),
        context_lengths=_u32(np.asarray(plan.context_lengths)[rows]),
        token_ids=_u32(np.asarray(plan.token_ids)[tokens]),
        token_indptr=token_indptr,
        prefill_lengths=_u32(np.asarray(plan.prefill_lengths)[rows]),
        phase=phase,
        batch_id=plan.batch_id,
        batch_key=plan.batch_key,
        cache_groups=groups,
        sampling_mask=np.ascontiguousarray(
            np.asarray(plan.sampling_mask)[rows], dtype=np.bool_
        ),
        sampling_params=[params[row] for row in rows],
        media=[media[row] for row in rows],
        prompt_score_indptr=score_indptr,
        row_phases=None if row_phases is None else list(row_phases),
        **score_rows,
    )


def split_mixed_plan(plan: BatchPlan) -> tuple[BatchPlan | None, BatchPlan | None]:
    """(decode rows, prefill rows) of a MIXED plan as pure plans; None for an empty part."""
    if plan.phase != BatchPhase.MIXED:
        raise ValueError("split_mixed_plan requires a MIXED plan")
    rows, decode = plan.num_sequences, plan.num_decode_rows
    return (
        select_rows(plan, range(decode), BatchPhase.DECODE) if decode else None,
        select_rows(plan, range(decode, rows), BatchPhase.PREFILL)
        if decode < rows
        else None,
    )


@dataclass(frozen=True, slots=True)
class PrefillSegment:
    """Tokens ``[start, stop)`` of prefill row ``row``'s scheduled chunk.

    ``row`` indexes the plan's rows; ``start`` and ``stop`` are offsets into
    that row's scheduled tokens (``token_indptr``), not absolute positions.
    An empty segment (``start == stop``) runs no tokens of the row but joins
    its collectives (e.g. under context parallelism, where every rank takes
    part in every row's per-layer exchanges) with zero rows.
    """

    row: int
    start: int
    stop: int

    def __post_init__(self):
        if not 0 <= self.start <= self.stop:
            raise ValueError(f"{self} needs 0 <= start <= stop")

    @property
    def empty(self) -> bool:
        return self.start == self.stop


@dataclass(frozen=True, slots=True)
class LocalRows:
    """The rows of one plan that this rank's mixed forward runs.

    ``decode``: decode rows (plan row indices, increasing) whose DSpark draft,
    verify rows, DSpark commit and sampling run on this rank. ``prefill``: the
    token segments of prefill rows whose forward and DSpark commit run here,
    in plan row order; non-empty segments must not overlap (an empty segment
    holds no tokens, so it overlaps nothing). A rank need not run every row.
    """

    decode: tuple[int, ...]
    prefill: tuple[PrefillSegment, ...]

    def __post_init__(self):
        if any(b <= a for a, b in zip(self.decode, self.decode[1:])):
            raise ValueError("local decode rows must be distinct and increasing")
        if any(b.row < a.row for a, b in zip(self.prefill, self.prefill[1:])):
            raise ValueError("local prefill segments must be in plan row order")
        tokens = [segment for segment in self.prefill if not segment.empty]
        for a, b in zip(tokens, tokens[1:]):
            if (b.row, b.start) < (a.row, a.stop):
                raise ValueError(f"{a} and {b} overlap or are out of plan order")

    @classmethod
    def whole(cls, plan: BatchPlan) -> LocalRows:
        """Every row of ``plan``, each prefill row's whole chunk."""
        decode = plan.num_decode_rows
        lengths = np.diff(np.asarray(plan.token_indptr, dtype=np.int64))
        return cls(
            tuple(range(decode)),
            tuple(
                PrefillSegment(row, 0, int(lengths[row]))
                for row in range(decode, plan.num_sequences)
            ),
        )

    def check(self, plan: BatchPlan) -> None:
        """ValueError unless every row is one of ``plan``'s rows of its kind and
        every segment lies inside its row's scheduled chunk."""
        decode, rows = plan.num_decode_rows, plan.num_sequences
        if self.decode and not 0 <= self.decode[0] <= self.decode[-1] < decode:
            raise ValueError(
                f"local decode rows {self.decode} are outside the plan's decode "
                f"rows [0, {decode})"
            )
        lengths = np.diff(np.asarray(plan.token_indptr, dtype=np.int64))
        for segment in self.prefill:
            if not decode <= segment.row < rows:
                raise ValueError(
                    f"{segment} is outside the plan's prefill rows [{decode}, {rows})"
                )
            if segment.stop > lengths[segment.row]:
                raise ValueError(
                    f"{segment} ends past row {segment.row}'s "
                    f"{int(lengths[segment.row])} scheduled tokens"
                )


def local_parts(
    plan: BatchPlan, local: LocalRows
) -> tuple[BatchPlan | None, BatchPlan | None]:
    """(decode rows, prefill rows) of ``plan`` that ``local`` assigns to this
    rank, as pure plans; None for an empty part. ``plan`` may be MIXED, DECODE
    or PREFILL; a part that is the whole of a pure plan is that plan itself.

    A prefill segment must be its row's whole chunk: running part of a chunk,
    or joining a row with an empty segment, needs that part's own sub-plan rows
    and the other segments' KV gathered in attention, neither of which exists
    in this path (NotImplementedError).
    """
    local.check(plan)
    lengths = np.diff(np.asarray(plan.token_indptr, dtype=np.int64))
    for segment in local.prefill:
        if segment.start or segment.stop != lengths[segment.row]:
            kind = "an empty (join-only) segment of" if segment.empty else "part of"
            raise NotImplementedError(
                f"{segment} is {kind} row {segment.row}'s "
                f"{int(lengths[segment.row])}-token chunk: it needs context-parallel "
                "KV gathers, which this runner does not have"
            )

    def part(rows, phase):
        if not rows:
            return None
        if plan.phase == phase and len(rows) == plan.num_sequences:
            return plan
        return select_rows(plan, rows, phase)

    return (
        part(list(local.decode), BatchPhase.DECODE),
        part([segment.row for segment in local.prefill], BatchPhase.PREFILL),
    )


def _indptr(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate CSR offsets of consecutive row groups."""
    out, base = [np.zeros(1, np.uint32)], 0
    for part in parts:
        part = np.asarray(part, dtype=np.int64)
        out.append(_u32(part[1:] - part[0] + base))
        base += int(part[-1] - part[0])
    return np.concatenate(out).astype(np.uint32)


def _empty_rows(rows: int) -> np.ndarray:
    return np.zeros(rows + 1, np.uint32)


def _column(parts, name, dtype):
    values = [getattr(part, name) for part in parts]
    present = [value for value in values if value is not None]
    if not present:
        return None
    return np.ascontiguousarray(np.concatenate(present), dtype=dtype)


def concat_outputs(
    parts: Sequence[ForwardOutput], rows: Sequence[int]
) -> ForwardOutput:
    """Merge outputs of consecutive row groups into one ForwardOutput.

    Groups without scores contribute empty score rows (they opted out); top and
    prompt columns follow the same rule. Recurrent-state checkpoints are not
    supported in mixed steps.
    """
    if len(parts) != len(rows):
        raise ValueError("one row count per output part is required")
    if len(parts) == 1:
        return parts[0]
    if any(part.state_checkpoints for part in parts):
        raise ValueError("mixed steps do not support recurrent-state checkpoints")
    columns = {
        "token_ids": np.ascontiguousarray(
            np.concatenate([p.token_ids for p in parts]), dtype=np.uint32
        ),
        "token_indptr": _indptr([p.token_indptr for p in parts]),
    }
    if any(p.logprobs is not None for p in parts):
        score_ptrs, top_ptrs = [], []
        has_top = any(p.top_indptr is not None for p in parts)
        for part, count in zip(parts, rows, strict=True):
            if part.logprobs is None:
                score_ptrs.append(_empty_rows(count))
                continue
            ptr = (
                part.logprob_indptr
                if part.logprob_indptr is not None
                else part.token_indptr
            )
            score_ptrs.append(ptr)
            if has_top:
                top_ptrs.append(
                    part.top_indptr
                    if part.top_indptr is not None
                    else _empty_rows(len(part.logprobs))
                )
        columns["logprobs"] = _column(parts, "logprobs", np.float32)
        columns["logprob_indptr"] = _indptr(score_ptrs)
        if has_top:
            columns["top_indptr"] = _indptr(top_ptrs)
            columns["top_token_ids"] = _column(parts, "top_token_ids", np.uint32)
            columns["top_logprobs"] = _column(parts, "top_logprobs", np.float32)
    if any(p.prompt_logprobs is not None for p in parts):
        prompt_ptrs, top_ptrs, target_ptrs = [], [], []
        has_top = any(p.prompt_top_indptr is not None for p in parts)
        has_target = any(p.prompt_target_indptr is not None for p in parts)
        for part, count in zip(parts, rows, strict=True):
            if part.prompt_logprobs is None:
                prompt_ptrs.append(_empty_rows(count))
                continue
            prompt_ptrs.append(part.prompt_logprob_indptr)
            scored = len(part.prompt_logprobs)
            if has_top:
                top_ptrs.append(
                    part.prompt_top_indptr
                    if part.prompt_top_indptr is not None
                    else _empty_rows(scored)
                )
            if has_target:
                target_ptrs.append(
                    part.prompt_target_indptr
                    if part.prompt_target_indptr is not None
                    else _empty_rows(scored)
                )
        columns["prompt_logprobs"] = _column(parts, "prompt_logprobs", np.float32)
        columns["prompt_logprob_indptr"] = _indptr(prompt_ptrs)
        if has_top:
            columns["prompt_top_indptr"] = _indptr(top_ptrs)
            columns["prompt_top_token_ids"] = _column(
                parts, "prompt_top_token_ids", np.uint32
            )
            columns["prompt_top_logprobs"] = _column(
                parts, "prompt_top_logprobs", np.float32
            )
        if has_target:
            columns["prompt_target_indptr"] = _indptr(target_ptrs)
            columns["prompt_target_token_ids"] = _column(
                parts, "prompt_target_token_ids", np.uint32
            )
            columns["prompt_target_logprobs"] = _column(
                parts, "prompt_target_logprobs", np.float32
            )
    return ForwardOutput(**columns)


@dataclass(frozen=True, slots=True)
class MixedRankDemand:
    """One rank's record in a coordinated MIXED step's capacity vote.

    ``draft_shape`` is the smallest captured draft graph (batch, width) that
    holds this rank's decode rows ((0, 0) without any); ``draft_graph`` says
    whether such a graph exists or none is needed, ``ffn_graphs`` whether this
    rank replays coordinated FFN regions at all. The token counts are the rows
    this rank brings to the expert exchanges that its own plan cannot tell
    other ranks: round 0's rows after the replay boundary (verify rows plus the
    first prefill row's compacted rows), and the largest later prefill row
    before and after that boundary. Round 0's rows before the boundary come
    from the step's ``mixed_rows``.
    """

    ffn_graphs: bool
    draft_graph: bool
    draft_shape: tuple[int, int]
    first_consumer_rows: int
    later_tokens: int
    later_consumer_rows: int

    @classmethod
    def idle(cls) -> MixedRankDemand:
        """The record of a rank whose part failed validation (its error fails the vote)."""
        return cls(False, False, (0, 0), 0, 0, 0)

    def record(self) -> tuple[int, ...]:
        """Six integers: one control-plane vote record."""
        return (
            int(self.ffn_graphs) | int(self.draft_graph) << 1,
            *self.draft_shape,
            self.first_consumer_rows,
            self.later_tokens,
            self.later_consumer_rows,
        )

    @classmethod
    def from_record(cls, record: Sequence[int]) -> MixedRankDemand:
        flags, batch, width, first, later, later_consumer = record
        return cls(
            bool(flags & 1),
            bool(flags & 2),
            (batch, width),
            first,
            later,
            later_consumer,
        )


@dataclass(frozen=True, slots=True)
class MixedDemands:
    """The largest demand of every expert exchange of one coordinated MIXED step.

    Every rank derives the same values from the same vote, so capacities
    chosen from them are rank-invariant.
    """

    ffn_graphs: bool
    draft_graph: bool
    draft_shape: tuple[int, int]
    first_tokens: int
    first_consumer_rows: int
    later_tokens: int
    later_consumer_rows: int

    @classmethod
    def agree(
        cls,
        demands: Sequence[MixedRankDemand],
        mixed_rows: Sequence[tuple[int, int, int]],
        verify_width: int,
    ) -> MixedDemands:
        """``demands`` are the vote's records; ``mixed_rows`` holds (decode
        rows, prefill rows, first prefill tokens) per attention replica of the
        step; each decode row verifies ``verify_width`` tokens."""
        if not demands or not mixed_rows:
            raise ValueError("a coordinated mixed step needs every rank's demand")
        return cls(
            ffn_graphs=all(demand.ffn_graphs for demand in demands),
            draft_graph=all(demand.draft_graph for demand in demands),
            draft_shape=(
                max(demand.draft_shape[0] for demand in demands),
                max(demand.draft_shape[1] for demand in demands),
            ),
            first_tokens=max(
                decode * verify_width + first for decode, _, first in mixed_rows
            ),
            first_consumer_rows=max(demand.first_consumer_rows for demand in demands),
            later_tokens=max(demand.later_tokens for demand in demands),
            later_consumer_rows=max(demand.later_consumer_rows for demand in demands),
        )


__all__ = [
    "MIXED_FORWARD_MODES",
    "LocalRows",
    "MixedDemands",
    "MixedRankDemand",
    "PrefillSegment",
    "concat_outputs",
    "local_parts",
    "select_rows",
    "split_mixed_plan",
]
