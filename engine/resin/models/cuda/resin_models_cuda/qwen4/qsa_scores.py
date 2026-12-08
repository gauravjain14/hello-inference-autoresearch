"""Fused QSA block scores for decode (one query per cache row).

``attention.block_keys`` + ``indexing.select_blocks`` build every block key of the
whole graph width with ~25 PyTorch ops over [rows, width / 4, 128] tensors: gather
the four index keys of each block, FP32 mean, one-centered RMSNorm, partial rotary,
then a batched matmul with the index queries. Decode graphs are captured at the
context limit (40,960 tokens), so each full-attention layer reads and rewrites
10,240 blocks per row whatever the row's real length.

``block_scores`` does the same math in one kernel per (block tile, row): it reads
the four raw keys of each *complete* block (tiles past the row's complete blocks
only write -inf), rounds to BF16 where the reference rounds (pooled key, normed key,
both rotary products and their sum), and scores ``sum_h relu(q_h . k) / sqrt(d)``
in FP32. ``torch.topk`` then picks the blocks exactly as ``select_blocks`` does.

Index keys of one 128-token page sit in consecutive rows of ``index_rows``:
``index_key_rows(layer, t) == page_rows[t // 128] + layer * 128 + t % 128``, where
``page_rows`` holds ``index_key_rows(0, page start)`` (``index_page_rows``).

On CPU tensors the same math runs as PyTorch ops (``block_scores_reference``); the
CUDA runner always takes the Triton kernel.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

PAGE_TOKENS = 128
_TILE = 16  # blocks per program


@triton.jit(do_not_specialize=("page_rows_stride", "layer_rows", "num_blocks"))
def _block_scores_kernel(
    index_rows,
    page_rows,
    page_rows_stride,
    layer_rows,
    queries,
    positions,
    norm_weight,
    cos,
    sin,
    scores,
    num_blocks,
    eps,
    scale,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    SHIFT: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    blocks = tile * TILE + tl.arange(0, TILE)
    complete = (tl.load(positions + row) + 1) // BLOCK
    live = blocks < complete
    result = tl.full([TILE], float("-inf"), dtype=tl.float32)
    if tile * TILE < complete:
        dims = tl.arange(0, DIM)
        half = ROTARY // 2
        partner = tl.where(dims < half, dims + half, tl.where(dims < ROTARY, dims - half, dims))
        sign = tl.where(dims < half, -1.0, 1.0)
        pooled = tl.zeros([TILE, DIM], dtype=tl.float32)
        pooled_partner = tl.zeros([TILE, DIM], dtype=tl.float32)
        for offset in tl.static_range(BLOCK):
            token = blocks * BLOCK + offset + SHIFT
            base = tl.load(page_rows + row * page_rows_stride + token // PAGE, mask=live, other=0)
            address = index_rows + (base + layer_rows + token % PAGE)[:, None] * DIM
            pooled += tl.load(address + dims[None, :], mask=live[:, None], other=0.0).to(
                tl.float32
            )
            pooled_partner += tl.load(
                address + partner[None, :], mask=live[:, None], other=0.0
            ).to(tl.float32)
        pooled = (pooled / BLOCK).to(tl.bfloat16).to(tl.float32)
        pooled_partner = (pooled_partner / BLOCK).to(tl.bfloat16).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(pooled * pooled, axis=1) / DIM + eps)
        weight = 1.0 + tl.load(norm_weight + dims).to(tl.float32)
        weight_partner = 1.0 + tl.load(norm_weight + partner).to(tl.float32)
        normed = (pooled * inverse[:, None] * weight[None, :]).to(tl.bfloat16).to(tl.float32)
        normed_partner = (
            (pooled_partner * inverse[:, None] * weight_partner[None, :])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        rotated_dims = dims < ROTARY
        angle_mask = live[:, None] & rotated_dims[None, :]
        angle = blocks[:, None] * ROTARY + dims[None, :]
        c = tl.load(cos + angle, mask=angle_mask, other=0.0).to(tl.float32)
        s = tl.load(sin + angle, mask=angle_mask, other=0.0).to(tl.float32)
        first = (normed * c).to(tl.bfloat16).to(tl.float32)
        second = (sign[None, :] * normed_partner * s).to(tl.bfloat16).to(tl.float32)
        rotated = (first + second).to(tl.bfloat16).to(tl.float32)
        key = tl.where(rotated_dims[None, :], rotated, normed)
        total = tl.zeros([TILE], dtype=tl.float32)
        for head in tl.static_range(HEADS):
            query = tl.load(queries + (row * HEADS + head) * DIM + dims).to(tl.float32)
            total += tl.maximum(tl.sum(key * query[None, :], axis=1), 0.0)
        result = tl.where(live, total * scale, float("-inf"))
    tl.store(scores + row * num_blocks + blocks, result, mask=blocks < num_blocks)


def index_page_rows(
    cache: Any, rows: int, num_blocks: int, block: int, *, group: int = 0, shift: int = 0
) -> Tensor:
    """[rows, pages] first ``index_rows`` row of layer 0's keys in each 128-token page."""
    if shift < 0:
        raise ValueError(f"index_page_rows shift must be non-negative, got {shift}")
    pages = -(-(num_blocks * block + shift) // PAGE_TOKENS)
    device = cache.index_rows.device
    starts = torch.arange(pages, device=device) * PAGE_TOKENS
    if group == 0:
        return cache.index_key_rows(0, starts.expand(rows, -1)).contiguous()
    return cache.index_key_rows(0, starts.expand(rows, -1), group=group).contiguous()


def block_scores_reference(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    queries: Tensor,
    positions: Tensor,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
    *,
    shift: int = 0,
) -> Tensor:
    """PyTorch form of ``block_scores`` (``block_keys`` + ``select_blocks`` math)."""
    rows = queries.shape[0]
    num_blocks, rotary = cos.shape
    tokens = torch.arange(num_blocks * block, device=queries.device) + shift
    address = page_rows[:, tokens // PAGE_TOKENS] + layer * PAGE_TOKENS + tokens % PAGE_TOKENS
    raw = index_rows[address]
    pooled = raw.view(rows, num_blocks, block, -1).float().mean(2).to(raw.dtype)
    normalized = pooled.float() * torch.rsqrt(pooled.float().square().mean(-1, keepdim=True) + eps)
    normed = (normalized * (1.0 + norm_weight.float())).to(pooled.dtype)
    head, rest = normed[..., :rotary], normed[..., rotary:]
    first, second = head.chunk(2, dim=-1)
    turned = torch.cat((-second, first), dim=-1)
    keys = torch.cat((head * cos + turned * sin, rest), dim=-1)
    scores = torch.bmm(queries.float(), keys.float().transpose(1, 2))
    scores = torch.relu(scores).sum(1) * (1.0 / math.sqrt(keys.shape[-1]))
    complete = torch.div(positions + 1, block, rounding_mode="floor")
    valid = torch.arange(num_blocks, device=queries.device) < complete[:, None]
    return torch.where(valid, scores, float("-inf"))


def block_scores(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    queries: Tensor,
    positions: Tensor,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
    *,
    shift: int = 0,
) -> Tensor:
    """[rows, num_blocks] FP32 block scores, -inf past each row's complete blocks.

    ``queries`` [rows, heads, dim] normalized, rotated index queries (one per cache
    row); ``positions`` [rows]; ``cos``/``sin`` [num_blocks, rotary] at block starts;
    ``shift`` is the physical token-offset shift in the cache (1 for MTP_GROUP).
    """
    if shift < 0:
        raise ValueError(f"block_scores shift must be non-negative, got {shift}")
    if not queries.is_cuda:
        return block_scores_reference(
            index_rows, page_rows, layer, queries, positions, norm_weight, eps, cos, sin, block,
            shift=shift,
        )
    rows, heads, dim = queries.shape
    num_blocks, rotary = cos.shape
    if PAGE_TOKENS % block or dim & (dim - 1) or rotary % 2 or rotary > dim:
        raise ValueError(f"unsupported QSA geometry block={block} dim={dim} rotary={rotary}")
    if index_rows.shape[-1] != dim or norm_weight.numel() != dim:
        raise ValueError("index rows, queries and norm weight disagree on the index dim")
    for name, tensor in (("queries", queries), ("cos", cos), ("sin", sin)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous BF16")
    if page_rows.shape[0] != rows or page_rows.stride(-1) != 1:
        raise ValueError("page_rows must be [rows, pages] with unit column stride")
    if page_rows.shape[1] * PAGE_TOKENS < num_blocks * block + shift:
        raise ValueError("page_rows does not cover the block range")
    if positions.shape != (rows,):
        raise ValueError("one position per query row")
    scores = torch.empty((rows, num_blocks), dtype=torch.float32, device=queries.device)
    grid = (triton.cdiv(num_blocks, _TILE), rows)
    _block_scores_kernel[grid](
        index_rows,
        page_rows,
        page_rows.stride(0),
        layer * PAGE_TOKENS,
        queries,
        positions,
        norm_weight,
        cos,
        sin,
        scores,
        num_blocks,
        eps,
        1.0 / math.sqrt(dim),
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        DIM=dim,
        ROTARY=rotary,
        HEADS=heads,
        TILE=_TILE,
        SHIFT=shift,
        num_warps=4,
    )
    return scores


def select_from_scores(
    scores: Tensor, positions: Tensor, block: int, top_blocks: int
) -> tuple[Tensor, Tensor]:
    """``select_blocks``'s top-k on precomputed scores: (block ids [N, k], counts [N])."""
    top = min(top_blocks, scores.shape[1])
    complete = torch.div(positions + 1, block, rounding_mode="floor")
    return torch.topk(scores, top, dim=-1).indices, torch.clamp(complete, max=top)


__all__ = [
    "PAGE_TOKENS",
    "block_scores",
    "block_scores_reference",
    "index_page_rows",
    "select_from_scores",
]
