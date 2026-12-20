"""Prompt rows laid end to end for one Qwen4 prefill forward (torch only).

A prompt step reads every waiting row in one forward over ``[1, T]`` tokens instead
of one forward per row. Token-wise work (projections, hyper-connections, MoE, norms)
needs nothing; the three places where a row's tokens see each other or its saved
state need the row boundaries:

* causal convolutions (GDN short conv, PLE dilated conv) and the n-gram shifts read
  the ``S`` state entries before a row's first token. ``StateLayout`` places each
  row's state in front of its tokens in one extended sequence of ``T + N * S``
  entries, so one valid convolution over it gives every row's outputs exactly (an
  output whose window crosses into another row is never gathered), and each row's
  new state is the last ``S`` entries of its extended segment;
* the GDN chunked scan takes ``cu_seqlens`` and one initial state per row;
* KV and index-key writes resolve each token through its own row's page table
  (``token_rows``).

Kept free of ``resin`` imports so ``tests/test_qwen4_packing.py`` runs on CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


class StateLayout:
    """Index maps of the extended sequence for one state length ``S``.

    Row ``r`` (tokens ``starts[r]:ends[r]``) occupies extended entries
    ``starts[r] + r*S`` .. ``ends[r] + (r+1)*S``: its ``S`` state entries, then its
    tokens.
    """

    def __init__(self, starts: Sequence[int], ends: Sequence[int], state: int, device) -> None:
        if state <= 0:
            raise ValueError("a state layout needs a positive state length")
        self.state = state
        self.rows = len(starts)
        self.tokens = ends[-1]
        self.length = self.tokens + self.rows * state
        token_dest, state_dest, tails = [], [], []
        for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
            base = start + row * state
            state_dest.extend(range(base, base + state))
            token_dest.extend(range(base + state, end + (row + 1) * state))
            tails.extend(range(end + row * state, end + (row + 1) * state))
        self.token_dest = torch.tensor(token_dest, dtype=torch.long, device=device)
        self.state_dest = torch.tensor(state_dest, dtype=torch.long, device=device)
        self.tail_index = torch.tensor(tails, dtype=torch.long, device=device)
        # A valid convolution of receptive field S + 1 writes extended entry p's
        # output at p - S.
        self.output_index = self.token_dest - state

    def extend(self, tokens: Tensor, states: Tensor) -> Tensor:
        """tokens [T, *F], states [N, S, *F] -> extended [T + N*S, *F]."""
        if tokens.shape[0] != self.tokens or states.shape[:2] != (self.rows, self.state):
            raise ValueError("packed tokens or states disagree with the row layout")
        if tokens.shape[1:] != states.shape[2:]:
            raise ValueError("packed tokens and states differ in feature shape")
        extended = tokens.new_empty((self.length, *tokens.shape[1:]))
        extended[self.token_dest] = tokens
        extended[self.state_dest] = states.reshape(-1, *states.shape[2:]).to(tokens.dtype)
        return extended

    def tails(self, extended: Tensor) -> Tensor:
        """[N, S, *F]: the last S entries of each row (its state after this chunk)."""
        return extended[self.tail_index].view(self.rows, self.state, *extended.shape[1:])

    def causal_conv(self, tokens: Tensor, states: Tensor, conv) -> tuple[Tensor, Tensor]:
        """Per-row causal conv: tokens [1, T, C], states [N, C, S], ``conv`` a valid
        conv over [1, C, L] with receptive field S + 1. Returns the raw outputs
        [1, T, C] and the new states [N, C, S]."""
        extended = self.extend(tokens[0], states.transpose(1, 2))
        convolved = conv(extended.t()[None])
        if convolved.shape[-1] != self.length - self.state:
            raise ValueError("convolution receptive field disagrees with the state length")
        outputs = convolved[0].index_select(1, self.output_index).t()[None]
        return outputs, self.tails(extended).transpose(1, 2).contiguous()


def packed_slab_locations(
    group: Any, token_rows: Tensor, positions: Tensor, block_tokens: int
) -> tuple[Tensor, Tensor, Tensor]:
    """``slab_locations`` for packed tokens: token ``t`` (position ``positions[t]``)
    resolves through table row ``token_rows[t]`` of ``group`` (slab_ids, slotnums
    [rows, width], first_blocks [rows], live_state). Returns (slab, slot, offset)
    shaped like ``positions``; out-of-lease entries map to 0 as in one-row lookups."""
    if positions.numel() != token_rows.numel():
        raise ValueError("packed cache positions must cover the packed tokens")
    flat = positions.reshape(-1)
    width = group.slab_ids.shape[1]
    if group.live_state:
        columns = torch.zeros_like(flat)
        offsets = torch.zeros_like(flat)
    else:
        columns = flat.div(block_tokens, rounding_mode="floor") - group.first_blocks[token_rows]
        offsets = flat.remainder(block_tokens)
    gather = columns.clamp(0, width - 1)
    slabs = group.slab_ids[token_rows, gather]
    slots = group.slotnums[token_rows, gather]
    valid = (columns >= 0) & (columns < width) & (flat >= 0)
    return (
        torch.where(valid, slabs, 0).view_as(positions),
        torch.where(valid, slots, 0).view_as(positions),
        torch.where(valid, offsets, 0).view_as(positions),
    )


class PackedRows:
    """Row boundaries of one packed prompt forward."""

    def __init__(self, rows: Sequence[tuple[int, int]], device) -> None:
        if not rows:
            raise ValueError("a packed forward needs at least one row")
        starts = [int(start) for start, _ in rows]
        ends = [int(end) for _, end in rows]
        if starts[0] != 0 or any(
            end <= start for start, end in zip(starts, ends, strict=True)
        ) or any(start != end for start, end in zip(starts[1:], ends[:-1], strict=True)):
            raise ValueError("packed rows must be non-empty and laid end to end from 0")
        self.device = device
        self.starts, self.ends = tuple(starts), tuple(ends)
        self.count, self.tokens = len(rows), ends[-1]
        # FLA's varlen chunk_gated_delta_rule documents a LongTensor.
        self.cu_seqlens = torch.tensor([0, *ends], dtype=torch.long, device=device)
        lengths = torch.tensor(
            [end - start for start, end in rows], dtype=torch.long, device=device
        )
        self.token_rows = torch.repeat_interleave(
            torch.arange(self.count, device=device), lengths
        )
        self.last_tokens = torch.tensor(
            [end - 1 for end in ends], dtype=torch.long, device=device
        )
        self._layouts: dict[int, StateLayout] = {}

    def layout(self, state: int) -> StateLayout:
        layout = self._layouts.get(state)
        if layout is None:
            layout = StateLayout(self.starts, self.ends, state, self.device)
            self._layouts[state] = layout
        return layout

    def ngram_shifts(
        self, token_ids: Tensor, context: Tensor, eos: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Packed ``ngram_token_shifts`` (ngram_size 3): token_ids [1, T], context
        [N, 2] (the two tokens before each row). Returns current, previous, second
        [1, T] and each row's new context [N, 2]."""
        layout = self.layout(context.shape[1])
        if layout.state != 2:
            raise ValueError("Qwen4 PLE n-gram context holds two tokens")
        history = layout.extend(token_ids[0], context)
        dest = layout.token_dest
        current = history[dest]
        previous = history[dest - 1]
        second = torch.where(previous == eos, eos, history[dest - 2])
        return current[None], previous[None], second[None], layout.tails(history)


@dataclass(frozen=True, slots=True)
class DraftPrefillPlan:
    """The MTP drafter's passes after one packed prompt forward (host lists).

    The drafter at logical position p reads the target's multi stream at p and the
    token at p + 1, writing shifted ``MTP_GROUP`` physical slot p + 1. Row r (packed
    tokens ``starts[r]:ends[r]`` at positions ``contexts[r]`` on) gets one pass per
    logical position from ``context - 1`` (or 0 when ``context == 0``) through
    ``context + len - 2``, so every write lands in physical slots
    ``context .. context + len - 1`` (inside the row's writable prefill lease and
    never inside shared read-only prefix pages ``< context``). A 1-token fresh row
    (``context == 0, len == 1``) has no prefill pass and is omitted from ``rows``;
    the anchor pass at ``end - 1`` runs on the first decode step (``_initialize_drafts``)
    at physical slot ``end`` inside the decode lease.

    ``ids`` index ``token_ids [T]``; ``streams`` index ``cat(previous [N], multi [T])``
    (row r's stream before its chunk is ``r``, packed token i's is ``N + i``);
    ``positions`` are the passes' logical positions, laid end to end over ``rows``
    (``spans``), starting at ``firsts``.
    """

    ids: tuple[int, ...]
    streams: tuple[int, ...]
    positions: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    firsts: tuple[int, ...]
    rows: tuple[int, ...]


def draft_prefill_plan(
    starts: Sequence[int], ends: Sequence[int], contexts: Sequence[int]
) -> DraftPrefillPlan:
    """:class:`DraftPrefillPlan` of packed rows ``starts[r]:ends[r]`` whose first
    tokens sit at positions ``contexts[r]``."""
    count = len(starts)
    if not (len(ends) == len(contexts) == count) or not count:
        raise ValueError("draft prefill plan needs one start, end and context per row")
    ids, streams, positions, spans, firsts, rows = [], [], [], [], [], []
    for row, (start, end, context) in enumerate(zip(starts, ends, contexts, strict=True)):
        # Pass at the logical position before token i reads token i and the stream before it.
        first = start if context > 0 else start + 1
        if first >= end:
            continue
        span_start = len(ids)
        for token in range(first, end):
            ids.append(token)
            streams.append(row if token == start else count + token - 1)
        first_position = context + first - start - 1
        positions.extend(range(first_position, first_position + len(ids) - span_start))
        spans.append((span_start, len(ids)))
        firsts.append(first_position)
        rows.append(row)
    return DraftPrefillPlan(
        tuple(ids), tuple(streams), tuple(positions), tuple(spans), tuple(firsts), tuple(rows)
    )


@dataclass(frozen=True, slots=True)
class PrefillCheckpoints:
    """Interior prefill boundary checkpoints materialized inside one packed forward.

    Each entry targets one packed row ``row`` at ``local_offset`` tokens into that
    row (``0 < local_offset < ends[row] - starts[row]``), i.e. packed token boundary
    ``packed_end = starts[row] + local_offset`` (the state after token ``packed_end - 1``).
    """

    rows: tuple[int, ...]
    local_offsets: tuple[int, ...]
    packed_ends: tuple[int, ...]
    last_tokens: Tensor
    split_row_indices: Tensor
    single_row_cu_prefix: Tensor | None
    single_row_cu_tail: Tensor | None
    phase1_indices: Tensor | None
    phase1_cu_seqlens: Tensor | None
    phase2_indices: Tensor | None
    phase2_cu_seqlens: Tensor | None

    @classmethod
    def from_rows(
        cls, packing: PackedRows, entries: Sequence[tuple[int, int]]
    ) -> PrefillCheckpoints:
        if not entries:
            raise ValueError("PrefillCheckpoints requires at least one entry")
        ordered = sorted(entries, key=lambda item: item[0])
        rows: list[int] = []
        offsets: list[int] = []
        packed_ends: list[int] = []
        seen: set[int] = set()
        for row, local_offset in ordered:
            if not 0 <= row < packing.count:
                raise ValueError(f"checkpoint row {row} is outside packed batch of {packing.count}")
            if row in seen:
                raise ValueError(f"multiple interior checkpoints for packed row {row}")
            row_len = packing.ends[row] - packing.starts[row]
            if not 0 < local_offset < row_len:
                raise ValueError(
                    f"interior checkpoint offset {local_offset} must lie strictly inside (0, {row_len})"
                )
            seen.add(row)
            rows.append(row)
            offsets.append(local_offset)
            packed_ends.append(packing.starts[row] + local_offset)

        device = packing.device
        last_tokens = torch.tensor([pe - 1 for pe in packed_ends], dtype=torch.long, device=device)
        split_row_indices = torch.tensor(rows, dtype=torch.long, device=device)
        if packing.count == 1:
            p_end = packed_ends[0]
            return cls(
                rows=tuple(rows),
                local_offsets=tuple(offsets),
                packed_ends=tuple(packed_ends),
                last_tokens=last_tokens,
                split_row_indices=split_row_indices,
                single_row_cu_prefix=torch.tensor([0, p_end], dtype=torch.long, device=device),
                single_row_cu_tail=torch.tensor(
                    [0, packing.tokens - p_end], dtype=torch.long, device=device
                ),
                phase1_indices=None,
                phase1_cu_seqlens=None,
                phase2_indices=None,
                phase2_cu_seqlens=None,
            )

        split_map = dict(zip(rows, packed_ends, strict=True))
        p1_idx: list[int] = []
        p1_cu = [0]
        p2_idx: list[int] = []
        p2_cu = [0]
        for r in range(packing.count):
            start, end = packing.starts[r], packing.ends[r]
            mid = split_map.get(r, end)
            p1_idx.extend(range(start, mid))
            p1_cu.append(len(p1_idx))
            if r in split_map:
                p2_idx.extend(range(mid, end))
                p2_cu.append(len(p2_idx))
        return cls(
            rows=tuple(rows),
            local_offsets=tuple(offsets),
            packed_ends=tuple(packed_ends),
            last_tokens=last_tokens,
            split_row_indices=split_row_indices,
            single_row_cu_prefix=None,
            single_row_cu_tail=None,
            phase1_indices=torch.tensor(p1_idx, dtype=torch.long, device=device),
            phase1_cu_seqlens=torch.tensor(p1_cu, dtype=torch.long, device=device),
            phase2_indices=torch.tensor(p2_idx, dtype=torch.long, device=device),
            phase2_cu_seqlens=torch.tensor(p2_cu, dtype=torch.long, device=device),
        )


@dataclass(slots=True)
class PrefillCheckpointCapture:
    """Mutable collector filled by ``Qwen4TextModel.forward`` for interior checkpoints."""

    plan: PrefillCheckpoints
    recurrent_layers: list[Tensor]
    conv_layers: list[Tensor]
    ple: tuple[Tensor, Tensor] | None = None
    multi: Tensor | None = None

    @classmethod
    def for_plan(cls, plan: PrefillCheckpoints) -> PrefillCheckpointCapture:
        return cls(plan=plan, recurrent_layers=[], conv_layers=[])


def extract_conv_tails(
    tokens: Tensor,
    init_states: Tensor,
    packing: PackedRows,
    checkpoints: PrefillCheckpoints,
) -> Tensor:
    """Extract causal conv1d tail ``[M, C, S]`` at each interior checkpoint boundary.

    ``tokens`` is ``[T, C]``; ``init_states`` is ``[N, C, S]``.
    """
    state_len = init_states.shape[-1]
    parts = []
    for row, off, p_end in zip(
        checkpoints.rows, checkpoints.local_offsets, checkpoints.packed_ends, strict=True
    ):
        if off >= state_len:
            parts.append(tokens[p_end - state_len : p_end].transpose(0, 1))
        else:
            start = packing.starts[row]
            parts.append(
                torch.cat(
                    (init_states[row, :, off:], tokens[start:p_end].transpose(0, 1)),
                    dim=-1,
                )
            )
    return torch.stack(parts, dim=0).contiguous()


def extract_ngram_tails(
    token_ids: Tensor,
    init_context: Tensor,
    packing: PackedRows,
    checkpoints: PrefillCheckpoints,
) -> Tensor:
    """Extract n-gram token history ``[M, S]`` (int64) at each interior checkpoint boundary.

    ``token_ids`` is ``[1, T]``; ``init_context`` is ``[N, S]``.
    """
    state_len = init_context.shape[-1]
    parts = []
    for row, off, p_end in zip(
        checkpoints.rows, checkpoints.local_offsets, checkpoints.packed_ends, strict=True
    ):
        if off >= state_len:
            parts.append(token_ids[0, p_end - state_len : p_end].long())
        else:
            start = packing.starts[row]
            parts.append(
                torch.cat((init_context[row, off:], token_ids[0, start:p_end].long()), dim=0)
            )
    return torch.stack(parts, dim=0).contiguous()


__all__ = [
    "DraftPrefillPlan",
    "PackedRows",
    "PrefillCheckpointCapture",
    "PrefillCheckpoints",
    "StateLayout",
    "draft_prefill_plan",
    "extract_conv_tails",
    "extract_ngram_tails",
    "packed_slab_locations",
]
