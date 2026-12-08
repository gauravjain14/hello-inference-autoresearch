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

import math
import os
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

PAGE_TOKENS = 128
_TILE = 16  # blocks per program
_TOPK_CHUNK = 1024  # single-tile fast path width for _select_topk_kernel


@triton.jit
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
    SKIP_TAIL: tl.constexpr,
    TOP_SKIP: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    blocks = tile * TILE + tl.arange(0, TILE)
    complete = (tl.load(positions + row) + 1) // BLOCK
    if SKIP_TAIL:
        if complete <= TOP_SKIP or tile * TILE >= complete:
            return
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
            token = blocks * BLOCK + offset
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


def index_page_rows(cache: Any, rows: int, num_blocks: int, block: int) -> Tensor:
    """[rows, pages] first ``index_rows`` row of layer 0's keys in each 128-token page."""
    pages = -(-num_blocks * block // PAGE_TOKENS)
    device = cache.index_rows.device
    starts = torch.arange(pages, device=device) * PAGE_TOKENS
    return cache.index_key_rows(0, starts.expand(rows, -1)).contiguous()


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
) -> Tensor:
    """PyTorch form of ``block_scores`` (``block_keys`` + ``select_blocks`` math)."""
    rows = queries.shape[0]
    num_blocks, rotary = cos.shape
    tokens = torch.arange(num_blocks * block, device=queries.device)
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


def fast_topk_supported(device: torch.device, num_blocks: int, top_blocks: int) -> bool:
    """Whether ``select_from_scores`` will run ``_select_topk_kernel`` (only reading ``0..complete``)."""
    if num_blocks <= top_blocks:
        return True
    top = min(top_blocks, num_blocks)
    return (
        (device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1")
        and top > 0
        and (top & (top - 1)) == 0
        and top <= _TOPK_CHUNK
    )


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
    skip_tail: bool = False,
    top_blocks: int = 0,
) -> Tensor:
    """[rows, num_blocks] FP32 block scores, -inf past each row's complete blocks.

    ``queries`` [rows, heads, dim] normalized, rotated index queries (one per cache
    row); ``positions`` [rows]; ``cos``/``sin`` [num_blocks, rotary] at block starts.
    When ``skip_tail=True``, inactive tiles past ``complete`` (and all tiles when
    ``complete <= top_blocks``) return without writing ``-inf``; only safe when the
    consumer masks reads to ``0..complete`` (``_select_topk_kernel``).
    """
    if not queries.is_cuda:
        return block_scores_reference(
            index_rows, page_rows, layer, queries, positions, norm_weight, eps, cos, sin, block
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
    if page_rows.shape[1] * PAGE_TOKENS < num_blocks * block:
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
        SKIP_TAIL=skip_tail,
        TOP_SKIP=top_blocks if skip_tail else 0,
        num_warps=4,
    )
    return scores


@triton.jit
def _select_topk_kernel(
    scores_ptr,
    positions_ptr,
    out_ptr,
    counts_ptr,
    num_blocks,
    BLOCK: tl.constexpr,
    TOP: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Exact top-TOP block-index selection per query row without host sync.

    - ``complete <= TOP``: emits ``0..TOP-1`` directly (zero score reads).
    - ``TOP < complete <= CHUNK``: loads all complete scores once into registers,
      finds the exact uint32 order-mapped threshold via 32-step binary search,
      and scatters the exact top-TOP indices (deterministic lowest-index tie-break).
    - ``complete > CHUNK``: streams over ``0..complete`` in ``CHUNK``-wide tiles
      for both the threshold search and exact scatter.
    """
    row = tl.program_id(0)
    pos = tl.load(positions_ptr + row)
    complete = tl.minimum(tl.maximum((pos + 1) // BLOCK, 0), num_blocks)
    tl.store(counts_ptr + row, tl.minimum(complete, TOP))
    if complete <= TOP:
        offs = tl.arange(0, TOP)
        tl.store(out_ptr + row * TOP + offs, offs.to(tl.int64))
        return

    row_scores = scores_ptr + row.to(tl.int64) * num_blocks
    sign_mask = tl.full((), 0x80000000, dtype=tl.uint32)
    all_ones = tl.full((), 0xFFFFFFFF, dtype=tl.uint32)

    if complete <= CHUNK:
        offs = tl.arange(0, CHUNK)
        valid = offs < complete
        vals = tl.load(row_scores + offs, mask=valid, other=float("-inf"))
        bits = vals.to(tl.uint32, bitcast=True)
        key = tl.where((bits & sign_mask) != 0, bits ^ all_ones, bits ^ sign_mask)
        thresh = tl.full((), 0, dtype=tl.uint32)
        for i in tl.static_range(32):
            cand = thresh | tl.full((), 1 << (31 - i), dtype=tl.uint32)
            cnt = tl.sum((valid & (key >= cand)).to(tl.int32), axis=0)
            thresh = tl.where(cnt >= TOP, cand, thresh)
        strict = valid & (key > thresh)
        n_strict = tl.sum(strict.to(tl.int32), axis=0)
        need_eq = TOP - n_strict
        eq = valid & (key == thresh)
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0)
        keep = strict | (eq & (eq_rank <= need_eq))
        dst = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(out_ptr + row * TOP + dst, offs.to(tl.int64), mask=keep)
        return

    thresh = tl.full((), 0, dtype=tl.uint32)
    lanes = tl.arange(0, CHUNK)
    for i in tl.static_range(32):
        cand = thresh | tl.full((), 1 << (31 - i), dtype=tl.uint32)
        cnt = tl.full((), 0, dtype=tl.int32)
        for base in range(0, complete, CHUNK):
            offs = base + lanes
            valid = offs < complete
            vals = tl.load(row_scores + offs, mask=valid, other=float("-inf"))
            bits = vals.to(tl.uint32, bitcast=True)
            key = tl.where((bits & sign_mask) != 0, bits ^ all_ones, bits ^ sign_mask)
            cnt += tl.sum((valid & (key >= cand)).to(tl.int32), axis=0)
        thresh = tl.where(cnt >= TOP, cand, thresh)

    n_strict = tl.full((), 0, dtype=tl.int32)
    for base in range(0, complete, CHUNK):
        offs = base + lanes
        valid = offs < complete
        vals = tl.load(row_scores + offs, mask=valid, other=float("-inf"))
        bits = vals.to(tl.uint32, bitcast=True)
        key = tl.where((bits & sign_mask) != 0, bits ^ all_ones, bits ^ sign_mask)
        n_strict += tl.sum((valid & (key > thresh)).to(tl.int32), axis=0)

    need_eq = TOP - n_strict
    out_cursor = tl.full((), 0, dtype=tl.int32)
    eq_seen = tl.full((), 0, dtype=tl.int32)
    for base in range(0, complete, CHUNK):
        offs = base + lanes
        valid = offs < complete
        vals = tl.load(row_scores + offs, mask=valid, other=float("-inf"))
        bits = vals.to(tl.uint32, bitcast=True)
        key = tl.where((bits & sign_mask) != 0, bits ^ all_ones, bits ^ sign_mask)
        strict = valid & (key > thresh)
        eq = valid & (key == thresh)
        eq_rank = eq_seen + tl.cumsum(eq.to(tl.int32), axis=0)
        eq_seen += tl.sum(eq.to(tl.int32), axis=0)
        keep = strict | (eq & (eq_rank <= need_eq))
        dst = out_cursor + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        out_cursor += tl.sum(keep.to(tl.int32), axis=0)
        tl.store(out_ptr + row * TOP + dst, offs.to(tl.int64), mask=keep)


def select_from_scores(
    scores: Tensor, positions: Tensor, block: int, top_blocks: int
) -> tuple[Tensor, Tensor]:
    """``select_blocks``'s top-k on precomputed scores: (block ids [N, k], counts [N])."""
    rows, num_blocks = scores.shape
    top = min(top_blocks, num_blocks)
    if num_blocks <= top_blocks:
        complete = torch.div(positions + 1, block, rounding_mode="floor").clamp(0, top)
        indices = (
            torch.arange(top, dtype=torch.long, device=scores.device)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        return indices, complete
    use_triton = (
        (scores.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
        and scores.dtype == torch.float32
        and scores.is_contiguous()
        and top > 0
        and (top & (top - 1)) == 0
        and top <= _TOPK_CHUNK
    )
    if use_triton:
        out = torch.empty((rows, top), dtype=torch.long, device=scores.device)
        counts = torch.empty((rows,), dtype=positions.dtype, device=scores.device)
        cast(Any, _select_topk_kernel)[(rows,)](
            scores,
            positions.contiguous(),
            out,
            counts,
            num_blocks,
            BLOCK=block,
            TOP=top,
            CHUNK=_TOPK_CHUNK,
            num_warps=4,
        )
        return out, counts
    complete = torch.div(positions + 1, block, rounding_mode="floor")
    return torch.topk(scores, top, dim=-1).indices, torch.clamp(complete, min=0, max=top)


__all__ = [
    "PAGE_TOKENS",
    "block_scores",
    "block_scores_reference",
    "fast_topk_supported",
    "index_page_rows",
    "select_from_scores",
]
