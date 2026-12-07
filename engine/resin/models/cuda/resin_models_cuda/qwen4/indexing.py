"""Qwen4 index math with no engine dependencies (torch only).

QSA block selection and the per-query 4-token page lists the sparse attention reads,
and the PLE n-gram context shifts. Kept free of ``resin`` imports so the reference
checks in ``tests/test_qwen4_qsa.py`` run anywhere torch does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

PAGE_TOKENS = 128


@dataclass(frozen=True, slots=True)
class QsaGeometry:
    block: int  # tokens per compressed block (indexer_compress_ratio)
    top_blocks: int  # indexer_budget // block
    index_dim: int
    softmax_scale: float
    num_heads: int
    num_kv_heads: int
    head_dim: int
    pages_per_unit: int  # 4-token page strides per KV unit (128 keys + 128 values: 64)

    def dense_limit(self) -> int:
        """Largest position whose query keeps every visible token."""
        return (self.top_blocks + 1) * self.block - 2


def select_blocks(
    queries: Tensor,
    keys: Tensor,
    positions: Tensor,
    geometry: QsaGeometry,
    *,
    query_chunk: int = 1024,
) -> tuple[Tensor, Tensor]:
    """Top-scoring complete blocks per query.

    queries [N, H_idx, d] BF16 (normalized, rotated); keys [R, NB, d] with R == 1
    (one prompt row) or R == N (one decode query per row); positions [N].
    Returns (block ids [N, k] best first, number of valid ids [N]).
    """
    rows, num_blocks, dim = keys.shape
    count = queries.shape[0]
    if rows not in (1, count):
        raise ValueError("QSA selection takes one cache row or one query per row")
    complete = torch.div(positions + 1, geometry.block, rounding_mode="floor")
    top = min(geometry.top_blocks, num_blocks)
    valid_columns = torch.arange(num_blocks, device=keys.device)
    scale = 1.0 / math.sqrt(dim)
    step = query_chunk if rows == 1 else count
    chunks = []
    for start in range(0, count, step):
        end = min(count, start + step)
        q = queries[start:end].float()
        if rows == 1:
            scores = torch.matmul(q, keys[0].float().t())
        else:
            scores = torch.bmm(q, keys.float().transpose(1, 2))
        scores = torch.relu(scores).sum(1) * scale
        valid = valid_columns < complete[start:end, None]
        scores = torch.where(valid, scores, float("-inf"))
        chunks.append(torch.topk(scores, top, dim=-1).indices)
    selected = torch.cat(chunks)
    return selected, torch.clamp(complete, max=top)


def sparse_pages(
    cache: Any,
    selected: Tensor,
    counts: Tensor,
    positions: Tensor,
    geometry: QsaGeometry,
    *,
    out_indptr: Tensor | None = None,
    out_indices: Tensor | None = None,
    out_last: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """CSR of 4-token pages (layer 0) for each query: selected blocks, then the tail.

    The 4-token page of block j is its 128-token page's unit times
    ``pages_per_unit`` plus ``j % (128 / 4)``. Rows of the cache map to queries as in
    :func:`select_blocks`. Writes into the ``out_*`` buffers when given (graphs);
    ``out_indices`` needs ``N * (k + 1) + 1`` entries (the last is a dump slot).
    """
    count, top = selected.shape
    block = geometry.block
    per_page = PAGE_TOKENS // block
    rows = cache.groups[0].slab_ids.shape[0]
    tail = torch.remainder(positions + 1, block)
    tail_block = torch.div(positions + 1, block, rounding_mode="floor")
    blocks = torch.cat((selected, tail_block[:, None]), dim=1)  # [N, k + 1]
    units = cache.kv_unit_pages((blocks * block).reshape(rows, -1), 0).view(count, top + 1)
    pages = units * geometry.pages_per_unit + torch.remainder(blocks, per_page)
    has_tail = tail > 0
    lengths = counts + has_tail.long()
    indptr = torch.zeros(count + 1, dtype=torch.long, device=selected.device)
    indptr[1:] = lengths.cumsum(0)
    columns = torch.arange(top + 1, device=selected.device)
    valid = torch.cat((columns[None, :top] < counts[:, None], has_tail[:, None]), dim=1)
    destination = indptr[:-1, None] + torch.cat(
        (columns[None, :top].expand(count, -1), counts[:, None]), dim=1
    )
    capacity = count * (top + 1) + 1
    if out_indices is None:
        out_indices = torch.empty(capacity, dtype=torch.int32, device=selected.device)
    elif out_indices.numel() < capacity:
        raise ValueError("QSA page buffer is smaller than its query capacity")
    destination = torch.where(valid, destination, out_indices.numel() - 1)
    out_indices.index_put_((destination.reshape(-1),), pages.reshape(-1).to(torch.int32))
    last = torch.where(has_tail, tail, block).to(torch.int32)
    if out_indptr is None:
        out_indptr = indptr.to(torch.int32)
    else:
        out_indptr.copy_(indptr)
    if out_last is None:
        out_last = last
    else:
        out_last.copy_(last)
    return out_indptr, out_indices, out_last


def dense_head_length(context: int, length: int, dense_limit: int) -> int:
    """Leading queries of a prompt chunk (positions ``context .. context + length - 1``)
    that keep every visible block (position <= ``dense_limit``): plain causal attention."""
    return max(0, min(length, dense_limit + 1 - context))


def host_page_lengths(positions: Sequence[int], block: int, top: int) -> tuple[Tensor, Tensor]:
    """:func:`sparse_pages`' CSR offsets and last-page lengths, from host positions.

    ``top`` is the selection width (``min(top_blocks, num_blocks)`` of the run that
    selects these queries). The CSR depends only on positions, so a prompt forward
    can plan its sparse attention once, with no device-to-host copy. Returns CPU int32
    (indptr [N + 1], last [N]).
    """
    reach = torch.as_tensor(positions, dtype=torch.long) + 1
    if reach.ndim != 1 or reach.numel() == 0 or bool((reach <= 0).any()):
        raise ValueError("QSA page lengths need one non-negative position per query")
    complete = torch.div(reach, block, rounding_mode="floor")
    tail = torch.remainder(reach, block)
    lengths = complete.clamp(max=top) + (tail > 0).long()
    indptr = torch.zeros(reach.numel() + 1, dtype=torch.int32)
    indptr[1:] = lengths.cumsum(0)
    return indptr, torch.where(tail > 0, tail, block).to(torch.int32)


@dataclass(frozen=True, slots=True)
class StackedPageLists:
    """One CSR over several selectors' queries laid end to end (part order).

    ``indptr`` [N + 1] and ``last`` [N] are CPU int32 over every query; part ``p``'s
    page entries occupy ``spans[p]`` of the shared page-id buffer and its queries
    ``query_spans[p]`` of the stacked queries.
    """

    indptr: Tensor
    last: Tensor
    spans: tuple[tuple[int, int], ...]
    query_spans: tuple[tuple[int, int], ...]

    @property
    def entries(self) -> int:
        return int(self.indptr[-1])

    @property
    def queries(self) -> int:
        return self.last.numel()


def stack_page_lists(
    parts: Sequence[tuple[Sequence[int], int]], block: int
) -> StackedPageLists:
    """Stack :func:`host_page_lengths` of ``parts`` = (host positions, selection
    width) per selector into one CSR."""
    if not parts:
        raise ValueError("stacked QSA page lists need at least one part")
    indptrs, lasts, spans, query_spans = [], [], [], []
    entries = queries = 0
    for positions, top in parts:
        indptr, last = host_page_lengths(positions, block, top)
        count = int(indptr[-1])
        indptrs.append(indptr[1:] + entries)
        lasts.append(last)
        spans.append((entries, entries + count))
        query_spans.append((queries, queries + last.numel()))
        entries += count
        queries += last.numel()
    return StackedPageLists(
        torch.cat([torch.zeros(1, dtype=torch.int32), *indptrs]),
        torch.cat(lasts),
        tuple(spans),
        tuple(query_spans),
    )


def place_part_pages(pages: Tensor, base: Tensor, span: tuple[int, int], layer_pages: int) -> None:
    """Write one part's :func:`sparse_pages` page ids (layer 0, compact prefix of
    ``base``) for a layer ``layer_pages`` pages in, at its span of ``pages``."""
    start, end = span
    torch.add(base[: end - start], layer_pages, out=pages[start:end])


def verify_rows(table: Tensor, queries_per_row: int) -> Tensor:
    """[rows, ...] per-cache-row table -> [rows * T, ...], one row per verify query.

    A verify block lists each cache row's T queries consecutively (query r * T + t is
    row r's token t), so every query must read its own row's pages."""
    return table.repeat_interleave(queries_per_row, dim=0)


def state_after(window: Tensor, accepted: Tensor, length: int) -> Tensor:
    """Each row's sliding state after its last accepted verified token.

    ``window`` [B, ..., S + T] is the stored state (S = ``length`` columns) followed by
    one column per verified token; row b keeps ``accepted[b]`` drafts, so its last
    accepted token is verify column ``accepted[b]`` and the state after it is
    ``window[b, ..., accepted[b] + 1 : accepted[b] + 1 + length]``."""
    shape = (-1,) + (1,) * (window.ndim - 1)
    offsets = torch.arange(length, device=window.device)
    index = (accepted.long() + 1).view(shape) + offsets
    return window.gather(-1, index.expand(*window.shape[:-1], length))


def ngram_token_shifts(
    token_ids: Tensor, context: Tensor, eos: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Current, previous and second-previous token per position (ngram_size 3).

    ``context`` holds the two tokens before this chunk (EOS for a fresh sequence).
    The reference shifts within EOS-delimited segments: a position whose previous
    token is EOS sees EOS two back as well.
    """
    history = torch.cat((context, token_ids), dim=1)
    current = history[:, 2:]
    previous = history[:, 1:-1]
    second = torch.where(previous == eos, eos, history[:, :-2])
    return current, previous, second


__all__ = [
    "PAGE_TOKENS",
    "QsaGeometry",
    "StackedPageLists",
    "dense_head_length",
    "host_page_lengths",
    "ngram_token_shifts",
    "place_part_pages",
    "stack_page_lists",
    "select_blocks",
    "sparse_pages",
    "state_after",
    "verify_rows",
]
