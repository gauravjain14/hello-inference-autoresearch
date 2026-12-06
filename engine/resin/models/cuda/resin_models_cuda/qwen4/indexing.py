"""Qwen4 index math with no engine dependencies (torch only).

QSA block selection and the per-query 4-token page lists the sparse attention reads,
and the PLE n-gram context shifts. Kept free of ``resin`` imports so the reference
checks in ``tests/test_qwen4_qsa.py`` run anywhere torch does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

PAGE_TOKENS = 128

# A decode graph pools, normalizes, rotates and scores every block of its width
# each layer (block_keys, select_blocks), so that work follows the graph's width,
# not the live context. Each batch bucket is captured at the context length and at
# its successive halvings (whole 128-token pages), so the narrowest graph that fits
# is at most twice the live history once it is past the smallest width.
DECODE_GRAPH_WIDTH_HALVINGS = 4


def decode_graph_widths(max_seq_len: int) -> tuple[int, ...]:
    """Ascending decode graph widths: ``max_seq_len`` and its page-rounded halvings."""
    if type(max_seq_len) is not int or max_seq_len <= 0:
        raise ValueError("max_seq_len must be a positive integer")
    widths = {max_seq_len}
    for halving in range(1, DECODE_GRAPH_WIDTH_HALVINGS + 1):
        pages = -(-max_seq_len // (PAGE_TOKENS << halving))
        widths.add(min(max_seq_len, pages * PAGE_TOKENS))
    return tuple(sorted(widths))


def decode_graph_shapes(
    batch_sizes: tuple[int, ...], max_seq_len: int
) -> tuple[tuple[int, int], ...]:
    """Every batch bucket at every decode graph width, in first-match order."""
    return tuple(
        (batch, width)
        for batch in sorted(set(batch_sizes))
        for width in decode_graph_widths(max_seq_len)
    )


def decode_graph_fits(
    shape: tuple[int, int], rows: int, live_tokens: int, history_pages: int
) -> bool:
    """Whether a (batch, width) decode graph holds a step's rows and leased pages."""
    batch, width = shape
    return (
        batch >= rows
        and width >= live_tokens
        and -(-width // PAGE_TOKENS) >= history_pages
    )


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
    "DECODE_GRAPH_WIDTH_HALVINGS",
    "PAGE_TOKENS",
    "QsaGeometry",
    "decode_graph_fits",
    "decode_graph_shapes",
    "decode_graph_widths",
    "ngram_token_shifts",
    "select_blocks",
    "sparse_pages",
]
