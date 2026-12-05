"""Qwen4 QSA (query-selected block-sparse) attention over Resin's paged KV.

Reference semantics (``Qwen4ExpTextQSAIndexer``): for a query at position p the
visible tokens 0..p form ``nb = (p + 1) // 4`` complete 4-token blocks and a tail of
``(p + 1) % 4`` tokens. Each block's key is the FP32 mean of its four raw index keys
(rounded to BF16), RMS-normalized, then rotated at the block's first position. The
block score is ``sum_h relu(q_h . k_block) / sqrt(d)``; the top ``budget / 4`` blocks
plus the tail are attended. With ``nb <= budget / 4`` every visible token is kept, so
the result is ordinary causal attention.

Stand-in: the selected blocks become 4-token pages of the same KV arena (a 128-token
page is 64 consecutive 4-token pages, keys and values at their usual offsets), and
FlashInfer's FA2 paged decode kernel (tensor-core GQA path, no split-KV) attends one
query per "request" over its own page list. Block scoring and top-k are torch.
Prompt chunks whose queries all keep every block use FlashInfer's dense causal
paged prefill instead (identical math).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from resin_models_cuda.qwen4.cache import PAGE_TOKENS, Qwen4DeviceCache


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_partial_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the leading ``cos.shape[-1]`` features (NeoX halves), keep the rest.

    ``cos``/``sin`` broadcast against ``x[..., :rotary]`` (BF16 math, as the reference).
    """
    rotary = cos.shape[-1]
    head, rest = x[..., :rotary], x[..., rotary:]
    return torch.cat((head * cos + rotate_half(head) * sin, rest), dim=-1)


def rms_norm_one_centered(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


@dataclass(frozen=True, slots=True)
class QsaGeometry:
    block: int  # tokens per compressed block (indexer_compress_ratio)
    top_blocks: int  # indexer_budget // block
    index_dim: int
    softmax_scale: float
    num_heads: int
    num_kv_heads: int
    head_dim: int
    pages_per_unit: int  # 4-token pages per 128-token KV unit

    def dense_limit(self) -> int:
        """Largest position whose query keeps every visible token."""
        return (self.top_blocks + 1) * self.block - 2


def block_keys(
    cache: Qwen4DeviceCache,
    layer: int,
    num_blocks: int,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
) -> Tensor:
    """[R, num_blocks, d] BF16 pooled, normalized, rotated block keys per cache row.

    ``cos``/``sin`` are [num_blocks, rotary] at the blocks' first positions. Blocks a
    row has not completed read whatever its page table points at; callers mask them.
    """
    rows = cache.groups[0].slab_ids.shape[0]
    positions = torch.arange(num_blocks * block, device=cos.device).expand(rows, -1)
    raw = cache.index_rows[cache.index_key_rows(layer, positions)]
    pooled = raw.view(rows, num_blocks, block, -1).float().mean(2).to(raw.dtype)
    normed = rms_norm_one_centered(pooled, norm_weight, eps)
    return apply_partial_rotary(normed, cos, sin)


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
    chunks = []
    for start in range(0, count, query_chunk if rows == 1 else count):
        end = min(count, start + (query_chunk if rows == 1 else count))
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
    cache: Qwen4DeviceCache,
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
    valid = torch.cat(
        (columns[None, :top] < counts[:, None], has_tail[:, None]), dim=1
    )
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


def kv_page_views(cache: Qwen4DeviceCache, block: int) -> tuple[Tensor, Tensor]:
    """The arena's keys/values as 4-token pages with the same element addresses."""
    keys, values = cache.keys, cache.values
    _, page, heads, dim = keys.shape
    unit_stride = keys.stride(0)
    if unit_stride % (block * heads * dim):
        raise ValueError("KV unit stride is not a whole number of QSA pages")
    total = keys.shape[0] * unit_stride // (block * heads * dim)
    shape = (total, block, heads, dim)
    stride = (block * heads * dim, heads * dim, dim, 1)
    return (
        torch.as_strided(keys, shape, stride, storage_offset=keys.storage_offset()),
        torch.as_strided(values, shape, stride, storage_offset=values.storage_offset()),
    )


def eager_decode_wrapper(workspace: Tensor):
    return _decode_wrapper(workspace, None)


def _decode_wrapper(workspace: Tensor, buffers: tuple[Tensor, Tensor, Tensor] | None):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    if buffers is None:
        return BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", use_tensor_cores=True, backend="fa2"
        )
    indptr, indices, last = buffers
    return BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=True,
        paged_kv_indptr_buffer=indptr,
        paged_kv_indices_buffer=indices,
        paged_kv_last_page_len_buffer=last,
        backend="fa2",
    )


def _plan(wrapper, indptr, indices, last, geometry: QsaGeometry, **extra) -> None:
    wrapper.plan(
        indptr,
        indices,
        last,
        geometry.num_heads,
        geometry.num_kv_heads,
        geometry.head_dim,
        geometry.block,
        pos_encoding_mode="NONE",
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
        sm_scale=geometry.softmax_scale,
        disable_split_kv=True,
        **extra,
    )


class QsaSparseRun:
    """One forward's sparse attention: per layer, select, lay out pages, attend."""

    def __init__(
        self,
        cache: Qwen4DeviceCache,
        geometry: QsaGeometry,
        positions: Tensor,
        num_blocks: int,
        *,
        eager_wrapper: Any = None,
        graph: _GraphBuffers | None = None,
    ) -> None:
        if (eager_wrapper is None) == (graph is None):
            raise ValueError("QSA attention runs either eagerly or from graph buffers")
        self.cache = cache
        self.geometry = geometry
        self.positions = positions
        self.num_blocks = num_blocks
        self.eager_wrapper = eager_wrapper
        self.graph = graph
        self.keys4, self.values4 = kv_page_views(cache, geometry.block)

    def run(
        self,
        layer: int,
        query: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
    ) -> Tensor:
        """query [N, H, D]; index_query [N, H_idx, d]. Returns [N, H, D]."""
        geometry = self.geometry
        keys = block_keys(
            self.cache, layer, self.num_blocks, norm_weight, eps,
            block_cos, block_sin, geometry.block,
        )
        selected, counts = select_blocks(index_query, keys, self.positions, geometry)
        layer_pages = layer * geometry.pages_per_unit
        if self.graph is None:
            indptr, base, last = sparse_pages(
                self.cache, selected, counts, self.positions, geometry
            )
            pages = base + layer_pages
            wrapper = self.eager_wrapper
            _plan(wrapper, indptr, pages, last, geometry)
        else:
            buffers = self.graph
            sparse_pages(
                self.cache, selected, counts, self.positions, geometry,
                out_indptr=buffers.indptr,
                out_indices=buffers.base,
                out_last=buffers.last,
            )
            torch.add(buffers.base, layer_pages, out=buffers.pages)
            wrapper = buffers.wrapper
        return wrapper.run(query, (self.keys4, self.values4))


@dataclass(slots=True)
class _GraphBuffers:
    wrapper: Any
    indptr: Tensor
    base: Tensor
    pages: Tensor
    last: Tensor


def graph_buffers(
    batch: int, num_blocks: int, geometry: QsaGeometry, workspace: Tensor
) -> _GraphBuffers:
    """Fixed CSR buffers and a once-planned no-split FA2 decode wrapper."""
    device = workspace.device
    top = min(geometry.top_blocks, num_blocks)
    capacity = batch * (top + 1) + 1
    indptr = torch.arange(batch + 1, dtype=torch.int32, device=device)
    base = torch.zeros(capacity, dtype=torch.int32, device=device)
    pages = torch.zeros_like(base)
    last = torch.ones(batch, dtype=torch.int32, device=device)
    wrapper = _decode_wrapper(workspace, (indptr, pages, last))
    _plan(wrapper, indptr, pages, last, geometry, non_blocking=False)
    return _GraphBuffers(wrapper, indptr, base, pages, last)


__all__ = [
    "QsaGeometry",
    "QsaSparseRun",
    "apply_partial_rotary",
    "block_keys",
    "graph_buffers",
    "kv_page_views",
    "rms_norm_one_centered",
    "select_blocks",
    "sparse_pages",
]
