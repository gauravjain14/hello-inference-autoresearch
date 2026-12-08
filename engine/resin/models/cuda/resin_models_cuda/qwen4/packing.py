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
        self.starts = tuple(int(s) for s in starts)
        self.ends = tuple(int(e) for e in ends)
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

    def state_indices_at(self, rows: Sequence[int], offsets: Sequence[int]) -> Tensor:
        """Flat index tensor gathering the S state entries after ``offsets[i]`` tokens of ``rows[i]``."""
        indices = []
        for row, offset in zip(rows, offsets, strict=True):
            length = self.ends[row] - self.starts[row]
            if not 1 <= offset <= length:
                raise ValueError(
                    f"interior checkpoint offset {offset} outside row {row} length {length}"
                )
            base = self.starts[row] + row * self.state + offset
            indices.extend(range(base, base + self.state))
        return torch.tensor(indices, dtype=torch.long, device=self.tail_index.device)

    def states_at(self, extended: Tensor, index: Tensor, count: int) -> Tensor:
        """[count, S, *F]: the S state entries at the checkpoints indexed by ``index``."""
        return extended[index].view(count, self.state, *extended.shape[1:])

    def causal_conv(
        self,
        tokens: Tensor,
        states: Tensor,
        conv,
        *,
        checkpoint_index: Tensor | None = None,
        checkpoint_count: int = 0,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Per-row causal conv: tokens [1, T, C], states [N, C, S], ``conv`` a valid
        conv over [1, C, L] with receptive field S + 1. Returns the raw outputs
        [1, T, C] and the new states [N, C, S] (and when ``checkpoint_index`` is
        given, also the interior checkpoint states [K, C, S])."""
        extended = self.extend(tokens[0], states.transpose(1, 2))
        convolved = conv(extended.t()[None])
        if convolved.shape[-1] != self.length - self.state:
            raise ValueError("convolution receptive field disagrees with the state length")
        outputs = convolved[0].index_select(1, self.output_index).t()[None]
        tails = self.tails(extended).transpose(1, 2).contiguous()
        if checkpoint_index is not None:
            checkpoints = (
                self.states_at(extended, checkpoint_index, checkpoint_count)
                .transpose(1, 2)
                .contiguous()
            )
            return outputs, tails, checkpoints
        return outputs, tails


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
        self.row_lengths = tuple(end - start for start, end in rows)
        self.count, self.tokens = len(rows), ends[-1]
        self.max_row_len = max(self.row_lengths)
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
        self,
        token_ids: Tensor,
        context: Tensor,
        eos: int,
        *,
        checkpoint_index: Tensor | None = None,
        checkpoint_count: int = 0,
    ):
        """Packed ``ngram_token_shifts`` (ngram_size 3): token_ids [1, T], context
        [N, 2] (the two tokens before each row). Returns current, previous, second
        [1, T] and each row's new context [N, 2] (plus interior checkpoint contexts
        [K, 2] when ``checkpoint_index`` is given)."""
        layout = self.layout(context.shape[1])
        if layout.state != 2:
            raise ValueError("Qwen4 PLE n-gram context holds two tokens")
        history = layout.extend(token_ids[0], context)
        dest = layout.token_dest
        current = history[dest]
        previous = history[dest - 1]
        second = torch.where(previous == eos, eos, history[dest - 2])
        if checkpoint_index is not None:
            checkpoints = layout.states_at(history, checkpoint_index, checkpoint_count)
            return current[None], previous[None], second[None], layout.tails(history), checkpoints
        return current[None], previous[None], second[None], layout.tails(history)


class InteriorCheckpoints:
    """Precomputed index maps for in-chunk state checkpointing over a packed prompt forward.

    Each entry ``(row, local_offset, dest_slab, dest_slot)`` requests the complete state
    atom of packed ``row`` after its first ``local_offset`` tokens (``1 <= local_offset <
    row_len``), written directly to ``(dest_slab, dest_slot)`` in the cache arena while
    the prompt runs in one forward pass (no tail split).
    """

    def __init__(
        self,
        packing: PackedRows,
        entries: Sequence[tuple[int, int, int, int]],
    ) -> None:
        if not entries:
            raise ValueError("InteriorCheckpoints requires at least one entry")
        device = packing.device
        seen: set[int] = set()
        rows, offsets, slabs, slots, last_tokens = [], [], [], [], []
        split_by_row: dict[int, int] = {}
        for row, offset, slab, slot in entries:
            if not 0 <= row < packing.count:
                raise ValueError(f"checkpoint row {row} outside packed batch of {packing.count}")
            if row in seen:
                raise ValueError(f"duplicate interior checkpoint for row {row}")
            length = packing.ends[row] - packing.starts[row]
            if not 1 <= offset < length:
                raise ValueError(
                    f"interior checkpoint offset {offset} must be in 1..{length - 1}"
                )
            seen.add(row)
            rows.append(int(row))
            offsets.append(int(offset))
            slabs.append(int(slab))
            slots.append(int(slot))
            last_tokens.append(packing.starts[row] + int(offset) - 1)
            split_by_row[int(row)] = int(offset)
        self.packing = packing
        self.rows = tuple(rows)
        self.offsets = tuple(offsets)
        self.row_offset_entries = tuple(zip(rows, offsets, strict=True))
        self.count = len(rows)
        row_offs_host = [-1] * packing.count
        row_map_host = [0] * packing.count
        for idx, (r, off) in enumerate(self.row_offset_entries):
            row_offs_host[r] = off
            row_map_host[r] = idx
        self.row_ckpt_offsets = torch.tensor(row_offs_host, dtype=torch.long, device=device)
        self.row_ckpt_map = torch.tensor(row_map_host, dtype=torch.long, device=device)
        self.row_indices = torch.tensor(rows, dtype=torch.long, device=device)
        self.dest_slabs = torch.tensor(slabs, dtype=torch.long, device=device)
        self.dest_slots = torch.tensor(slots, dtype=torch.long, device=device)
        self.last_tokens = torch.tensor(last_tokens, dtype=torch.long, device=device)
        self.contiguous_single = packing.count == 1
        self.single_offset = offsets[0] if self.contiguous_single else 0
        # Pass 1 covers every row up to its checkpoint (or full row if unsplit);
        # Pass 2 covers only the split rows' tails after their checkpoints.
        seg1_idx, seg1_cu = [], [0]
        seg1_max = 0
        for row in range(packing.count):
            start = packing.starts[row]
            end = start + split_by_row[row] if row in split_by_row else packing.ends[row]
            seg1_max = max(seg1_max, end - start)
            seg1_idx.extend(range(start, end))
            seg1_cu.append(len(seg1_idx))
        seg2_idx, seg2_cu = [], [0]
        seg2_max = 0
        for row, offset in zip(rows, offsets, strict=True):
            start = packing.starts[row] + offset
            end = packing.ends[row]
            seg2_max = max(seg2_max, end - start)
            seg2_idx.extend(range(start, end))
            seg2_cu.append(len(seg2_idx))
        self.seg1_max_len = seg1_max
        self.seg2_max_len = seg2_max
        self.seg1_indices = torch.tensor(seg1_idx, dtype=torch.long, device=device)
        self.seg1_cu_seqlens = torch.tensor(seg1_cu, dtype=torch.long, device=device)
        self.seg2_indices = torch.tensor(seg2_idx, dtype=torch.long, device=device)
        self.seg2_cu_seqlens = torch.tensor(seg2_cu, dtype=torch.long, device=device)
        self._state_indices: dict[int, Tensor] = {}

    def state_index(self, state_length: int) -> Tensor:
        index = self._state_indices.get(state_length)
        if index is None:
            index = self.packing.layout(state_length).state_indices_at(self.rows, self.offsets)
            self._state_indices[state_length] = index
        return index

    @property
    def dest(self) -> tuple[Tensor, Tensor]:
        return self.dest_slabs, self.dest_slots


@dataclass(frozen=True, slots=True)
class DraftPrefillPlan:
    """The MTP drafter's passes after one packed prompt forward (host lists).

    The drafter at position p reads the target's multi stream at p and the token at
    p + 1. Row r (packed tokens ``starts[r]:ends[r]`` at positions ``contexts[r]``
    on) gets one pass per position from ``firsts[r]`` (its chunk's first position
    minus one when ``contexts[r] > 0``, or position 0 for a fresh prompt) through
    its last token's position; the last pass reads the token sampled after the
    chunk (its anchor) and its output seeds the row's next draft. Passes are laid
    end to end by row (``spans``).

    ``ids`` index ``cat(token_ids [T], anchors [N])``; ``streams`` index
    ``cat(previous [N], multi [T])`` (row r's stream before its chunk is ``r``,
    packed token i's is ``N + i``); ``positions`` are the passes' positions and
    ``seeds`` each row's anchor pass.
    """

    ids: tuple[int, ...]
    streams: tuple[int, ...]
    positions: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    firsts: tuple[int, ...]
    seeds: tuple[int, ...]


def draft_prefill_plan(
    starts: Sequence[int],
    ends: Sequence[int],
    contexts: Sequence[int],
) -> DraftPrefillPlan:
    """:class:`DraftPrefillPlan` of packed rows ``starts[r]:ends[r]`` whose first
    tokens sit at positions ``contexts[r]``.

    Every row with ``contexts[r] > 0`` (whether continuing its own prompt chunks
    or resuming from a prefix-cache hit) gets a pass at ``contexts[r] - 1``
    pairing ``previous_multi[r]`` with its own first suffix token: the KV cache
    isolates the boundary block via ``private_boundary_block`` so that write
    never mutates a shared prefix page."""
    count = len(starts)
    if not (len(ends) == len(contexts) == count) or not count:
        raise ValueError("draft prefill plan needs one start, end and context per row")
    tokens = ends[-1]
    ids, streams, positions, spans, firsts, seeds = [], [], [], [], [], []
    for row, (start, end, context) in enumerate(zip(starts, ends, contexts, strict=True)):
        # Pass at the position before token i reads token i and the stream before it.
        first = start if context > 0 else start + 1
        span_start = len(ids)
        for token in range(first, end):
            ids.append(token)
            streams.append(row if token == start else count + token - 1)
        # The anchor pass: the sampled token after the chunk, the last token's stream.
        seeds.append(len(ids))
        ids.append(tokens + row)
        streams.append(count + end - 1)
        first_position = context + first - start - 1
        positions.extend(range(first_position, first_position + len(ids) - span_start))
        spans.append((span_start, len(ids)))
        firsts.append(first_position)
    return DraftPrefillPlan(
        tuple(ids), tuple(streams), tuple(positions), tuple(spans), tuple(firsts), tuple(seeds)
    )


__all__ = [
    "DraftPrefillPlan",
    "InteriorCheckpoints",
    "PackedRows",
    "StateLayout",
    "draft_prefill_plan",
    "packed_slab_locations",
]
