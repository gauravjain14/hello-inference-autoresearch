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

# No `from __future__ import annotations`: Triton 3.2's interpreter finds constexpr parameters only by evaluated annotation.
import importlib.util
import math
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    HAS_GDC = True
except ImportError:
    HAS_GDC = False

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass

PAGE_TOKENS = 128
_TILE = 16  # blocks per program
PDL_KERNELS = {"_block_scores_kernel": ("norm_weight",)}
_TOPK_FN = None


def _get_topk_radix_sorted():
    global _TOPK_FN
    if _TOPK_FN is not None:
        return _TOPK_FN
    try:
        from resin_models_cuda.qwen4.qsa_prefill import qsa_topk_radix_sorted
    except ImportError:
        path = Path(__file__).resolve().with_name("qsa_prefill.py")
        spec = importlib.util.spec_from_file_location("resin_models_cuda_qsa_prefill_sibling", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        qsa_topk_radix_sorted = mod.qsa_topk_radix_sorted
    _TOPK_FN = qsa_topk_radix_sorted
    return _TOPK_FN


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit(do_not_specialize=("page_rows_stride", "layer_rows", "scores_stride", "num_blocks"))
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
    scores_stride,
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
    FILL_INVALID: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tile0 = tl.program_id(0)
    num_tiles_grid = tl.num_programs(0)
    row = tl.program_id(1)
    HALF: tl.constexpr = ROTARY // 2
    REST: tl.constexpr = DIM - ROTARY
    d0 = tl.arange(0, HALF)
    d1 = HALF + tl.arange(0, HALF)
    dr = ROTARY + tl.arange(0, REST)
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    w0 = 1.0 + tl.load(norm_weight + d0).to(tl.float32)
    w1 = 1.0 + tl.load(norm_weight + d1).to(tl.float32)
    wr = 1.0 + tl.load(norm_weight + dr).to(tl.float32)
    if USE_PDL:
        gdc_wait()
    complete = (tl.load(positions + row) + 1) // BLOCK
    if USE_PDL:
        gdc_launch_dependents()
    live_blocks = tl.minimum(complete, num_blocks)
    total_tiles = tl.cdiv(num_blocks, TILE) if FILL_INVALID else tl.cdiv(live_blocks, TILE)
    if tile0 >= total_tiles:
        return
    tile_offs = tl.arange(0, TILE)
    row_score_base = scores + row.to(tl.int64) * scores_stride
    row_page_base = page_rows + row.to(tl.int64) * page_rows_stride

    tile = tile0
    while tile < total_tiles:
        blocks = tile * TILE + tile_offs
        live = blocks < live_blocks
        if tile * TILE < live_blocks:
            p0 = tl.zeros([TILE, HALF], dtype=tl.float32)
            p1 = tl.zeros([TILE, HALF], dtype=tl.float32)
            pr = tl.zeros([TILE, REST], dtype=tl.float32)
            for offset in tl.static_range(BLOCK):
                token = blocks * BLOCK + offset + SHIFT
                base = tl.load(row_page_base + token // PAGE, mask=live, other=0)
                addr = (base + layer_rows + token % PAGE).to(tl.int64)[:, None] * DIM
                p0 += tl.load(index_rows + addr + d0[None, :], mask=live[:, None], other=0.0).to(tl.float32)
                p1 += tl.load(index_rows + addr + d1[None, :], mask=live[:, None], other=0.0).to(tl.float32)
                pr += tl.load(index_rows + addr + dr[None, :], mask=live[:, None], other=0.0).to(tl.float32)
            p0 = _round_bf16(p0 * (1.0 / BLOCK))
            p1 = _round_bf16(p1 * (1.0 / BLOCK))
            pr = _round_bf16(pr * (1.0 / BLOCK))
            sq = tl.sum(p0 * p0, axis=1) + tl.sum(p1 * p1, axis=1) + tl.sum(pr * pr, axis=1)
            inv = tl.rsqrt(sq * (1.0 / DIM) + eps)
            n0 = _round_bf16(p0 * inv[:, None] * w0[None, :])
            n1 = _round_bf16(p1 * inv[:, None] * w1[None, :])
            nr = _round_bf16(pr * inv[:, None] * wr[None, :])
            a0 = blocks.to(tl.int64)[:, None] * ROTARY + d0[None, :]
            a1 = blocks.to(tl.int64)[:, None] * ROTARY + d1[None, :]
            c0 = tl.load(cos + a0, mask=live[:, None], other=0.0).to(tl.float32)
            s0 = tl.load(sin + a0, mask=live[:, None], other=0.0).to(tl.float32)
            c1 = tl.load(cos + a1, mask=live[:, None], other=0.0).to(tl.float32)
            s1 = tl.load(sin + a1, mask=live[:, None], other=0.0).to(tl.float32)
            k0 = _round_bf16(_round_bf16(n0 * c0) + _round_bf16(-n1 * s0))
            k1 = _round_bf16(_round_bf16(n1 * c1) + _round_bf16(n0 * s1))
            total = tl.zeros([TILE], dtype=tl.float32)
            for head in tl.static_range(HEADS):
                qbase = queries + (row * HEADS + head).to(tl.int64) * DIM
                q0 = tl.load(qbase + d0).to(tl.float32)
                q1 = tl.load(qbase + d1).to(tl.float32)
                qr = tl.load(qbase + dr).to(tl.float32)
                dot = (
                    tl.sum(k0 * q0[None, :], axis=1)
                    + tl.sum(k1 * q1[None, :], axis=1)
                    + tl.sum(nr * qr[None, :], axis=1)
                )
                total += tl.maximum(dot, 0.0)
            result = tl.where(live, total * scale, float("-inf"))
            store_mask = blocks < num_blocks if FILL_INVALID else live
            tl.store(row_score_base + blocks, result, mask=store_mask)
        elif FILL_INVALID:
            result = tl.full([TILE], float("-inf"), dtype=tl.float32)
            tl.store(row_score_base + blocks, result, mask=blocks < num_blocks)
        tile += num_tiles_grid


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
    fill_invalid: bool = True,
    pdl: bool = False,
    align_stride: int = 1,
    interpreted: bool = False,
) -> Tensor:
    """[rows, num_blocks] FP32 block scores, -inf past each row's complete blocks (when ``fill_invalid``).

    ``queries`` [rows, heads, dim] normalized, rotated index queries (one per cache
    row); ``positions`` [rows]; ``cos``/``sin`` [num_blocks, rotary] at block starts;
    ``shift`` is the physical token-offset shift in the cache (1 for MTP_GROUP).
    With ``fill_invalid=False``, only complete blocks ``[0, complete)`` are written
    (for complete-bounded radix top-k), and ``align_stride`` pads row stride for float4 loads.
    """
    if shift < 0:
        raise ValueError(f"block_scores shift must be non-negative, got {shift}")
    if not queries.is_cuda and not interpreted:
        return block_scores_reference(
            index_rows, page_rows, layer, queries, positions, norm_weight, eps, cos, sin, block,
            shift=shift,
        )
    rows, heads, dim = queries.shape
    num_blocks, rotary = cos.shape
    half = rotary // 2
    rest = dim - rotary
    if (
        PAGE_TOKENS % block
        or dim & (dim - 1)
        or rotary % 2
        or rotary >= dim
        or half & (half - 1)
        or rest & (rest - 1)
    ):
        raise ValueError(f"unsupported QSA geometry block={block} dim={dim} rotary={rotary}")
    if index_rows.shape[-1] != dim or norm_weight.numel() != dim:
        raise ValueError("index rows, queries and norm weight disagree on the index dim")
    fp32_interp = interpreted and queries.dtype == cos.dtype == sin.dtype == torch.float32
    for name, tensor in (("queries", queries), ("cos", cos), ("sin", sin)):
        if (not fp32_interp and tensor.dtype != torch.bfloat16) or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous BF16")
    if page_rows.shape[0] != rows or page_rows.stride(-1) != 1:
        raise ValueError("page_rows must be [rows, pages] with unit column stride")
    if page_rows.shape[1] * PAGE_TOKENS < num_blocks * block + shift:
        raise ValueError("page_rows does not cover the block range")
    if positions.shape != (rows,):
        raise ValueError("one position per query row")
    if align_stride > 1 and num_blocks % align_stride != 0:
        pad_nb = triton.cdiv(num_blocks, align_stride) * align_stride
        scores_buf = torch.empty((rows, pad_nb), dtype=torch.float32, device=queries.device)
        scores = scores_buf[:, :num_blocks]
    else:
        scores = torch.empty((rows, num_blocks), dtype=torch.float32, device=queries.device)
    if rows == 0 or num_blocks == 0:
        return scores
    total_tiles = triton.cdiv(num_blocks, _TILE)
    if fill_invalid:
        grid_tiles = total_tiles
    else:
        max_tiles = max(32, 256 // max(rows, 1))
        grid_tiles = min(total_tiles, max_tiles)
    use_pdl = bool(pdl and not interpreted)
    if use_pdl and not HAS_GDC:
        raise RuntimeError("block_scores pdl=True requires Triton gdc_wait")
    launch = {"launch_pdl": True} if use_pdl else {}
    grid = (grid_tiles, rows)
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
        scores.stride(0),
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
        FILL_INVALID=fill_invalid,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    return scores


def select_from_scores(
    scores: Tensor,
    positions: Tensor,
    block: int,
    top_blocks: int,
    *,
    pdl: bool = False,
    return_counts: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """``select_blocks``'s top-k on precomputed scores: (block ids [N, k], counts [N] or None).

    On CUDA, dispatches to complete-bounded NVRTC ``qsa_topk512_radix_sorted`` (scanning only
    ``complete = (pos + 1) // block`` blocks per row, CUDA-graph safe, PDL-enabled).
    """
    top = min(top_blocks, scores.shape[1])
    if (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.stride(-1) == 1
        and (scores.shape[0] <= 1 or scores.stride(0) % 4 == 0)
        and positions.is_cuda
        and positions.dtype == torch.int64
        and positions.is_contiguous()
        and top >= 1
    ):
        selected = _get_topk_radix_sorted()(scores, positions, block, top, pdl=pdl)
        if not return_counts:
            return selected, None
        complete = torch.div(positions + 1, block, rounding_mode="floor")
        return selected, torch.clamp(complete, max=top)
    complete = torch.div(positions + 1, block, rounding_mode="floor")
    return torch.topk(scores, top, dim=-1).indices, (torch.clamp(complete, max=top) if return_counts else None)


__all__ = [
    "PAGE_TOKENS",
    "PDL_KERNELS",
    "block_scores",
    "block_scores_reference",
    "index_page_rows",
    "select_from_scores",
]
