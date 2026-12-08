"""Fused tensor-core QSA prefill scoring and block-coalesced sparse attention (RESIN_QWEN4_QSA_PREFILL=fused).

Replaces QsaPromptRun's eager block_keys, FP32 query_chunk=1024 select_blocks, 17.86M int32 sparse_pages scatter,
unshared BatchDecodeWithPagedKVCacheWrapper(disable_split_kv=True), and separate sigmoid_gate with a pure-Triton
pipeline reading directly from Resin's 128-token KV units:

1. ``_block_keys_kernel``: pools 4 raw index keys -> FP32 mean -> BF16 -> one-centered RMSNorm -> partial NeoX RoPE.
2. ``_qsa_prefill_scores_kernel`` + ``_qsa_radix_topk_kernel``: 1D LPT-scheduled BF16 tensor-core causal scoring
   (FP32 accumulation, skipping the upper causal triangle) followed by an exact 4-pass IEEE-754 float-bit 256-bin
   radix top-K selector preserving exact ``sum_h relu(q_h . k_b) / sqrt(d)`` ranking across all dynamic ranges.
3. ``_scatter_union_bitmap_kernel`` + ``_compact_resolved_kernel`` + ``_qsa_tiled_attn_kernel``: groups up to G
   consecutive queries of the same row, compacts their union of selected blocks in ascending page order while
   pre-resolving each block's KV arena row, and runs query-tiled block-sparse attention (G=16 x 8 GQA heads = 128
   Q rows per CTA on H200) with kv_head-major L2 residency and a fused BF16 sigmoid output gate.

PDL: every kernel executes ``gdc_wait`` before reading step data and ``gdc_launch_dependents`` before its final store,
matching ``qwen4/pdl.py`` and ``tests/test_qwen4_moe_decode.py``. No postponed annotations so Triton's CPU interpreter
can read constexpr parameters from evaluated annotations.
"""

import math
import os
from collections.abc import Sequence
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from resin_models_cuda.qwen4.indexing import PAGE_TOKENS, QsaGeometry
from resin_models_cuda.qwen4.qsa_decode import unit_rows
from resin_models_cuda.qwen4.qsa_scores import index_page_rows

MODE_ENV = "RESIN_QWEN4_QSA_PREFILL"
MODES = ("reference", "fused")
SCORE_Q_CHUNK = 8192

PDL_KERNELS = {
    "_block_keys_kernel": ("norm_weight_ptr",),
    "_qsa_prefill_scores_kernel": (),
    "_qsa_radix_topk_kernel": (),
    "_scatter_union_bitmap_kernel": (),
    "_compact_resolved_kernel": (),
    "_qsa_tiled_attn_kernel": (),
}


def prefill_mode() -> str:
    """QSA prompt attention backend chosen by RESIN_QWEN4_QSA_PREFILL (unset: 'reference'); unknown values raise."""
    mode = os.environ.get(MODE_ENV, "reference")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit
def _block_keys_kernel(
    index_rows_ptr,
    page_rows_ptr,
    page_rows_stride,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    out_row_stride,
    row_blocks_ptr,
    start_block,
    max_blocks,
    layer_rows,
    eps,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    HALF: tl.constexpr,
    HAS_REST: tl.constexpr,
    REST_POW2: tl.constexpr,
    TILE_B: tl.constexpr,
    HAS_ROW_BLOCKS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    h_offs = tl.arange(0, HALF)
    w0 = 1.0 + tl.load(norm_weight_ptr + h_offs).to(tl.float32)
    w1 = 1.0 + tl.load(norm_weight_ptr + HALF + h_offs).to(tl.float32)
    if HAS_REST:
        r_offs = tl.arange(0, REST_POW2)
        r_ok = (ROTARY + r_offs) < DIM
        wr = 1.0 + tl.load(norm_weight_ptr + ROTARY + r_offs, mask=r_ok, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    row_limit = tl.load(row_blocks_ptr + row) if HAS_ROW_BLOCKS else max_blocks
    blk = start_block + tile * TILE_B + tl.arange(0, TILE_B)
    live = blk < row_limit
    blocks_per_page: tl.constexpr = PAGE // BLOCK
    page = blk // blocks_per_page
    in_page = (blk % blocks_per_page) * BLOCK
    base = tl.load(page_rows_ptr + row.to(tl.int64) * page_rows_stride + page, mask=live, other=0) + layer_rows + in_page

    p0 = tl.zeros([TILE_B, HALF], dtype=tl.float32)
    p1 = tl.zeros([TILE_B, HALF], dtype=tl.float32)
    for off in tl.static_range(BLOCK):
        row_addr = (base + off).to(tl.int64)[:, None] * DIM
        p0 += tl.load(index_rows_ptr + row_addr + h_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        p1 += tl.load(index_rows_ptr + row_addr + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(
            tl.float32
        )
    p0 = _round_bf16(p0 * (1.0 / BLOCK))
    p1 = _round_bf16(p1 * (1.0 / BLOCK))
    sum_sq = tl.sum(p0 * p0, axis=1) + tl.sum(p1 * p1, axis=1)

    if HAS_REST:
        pr = tl.zeros([TILE_B, REST_POW2], dtype=tl.float32)
        for off in tl.static_range(BLOCK):
            row_addr = (base + off).to(tl.int64)[:, None] * DIM
            pr += tl.load(
                index_rows_ptr + row_addr + (ROTARY + r_offs)[None, :],
                mask=live[:, None] & r_ok[None, :],
                other=0.0,
            ).to(tl.float32)
        pr = _round_bf16(pr * (1.0 / BLOCK))
        sum_sq += tl.sum(pr * pr, axis=1)

    inv = tl.rsqrt(sum_sq * (1.0 / DIM) + eps)
    n0 = _round_bf16(p0 * inv[:, None] * w0[None, :])
    n1 = _round_bf16(p1 * inv[:, None] * w1[None, :])

    rope_base = blk.to(tl.int64)[:, None] * ROTARY
    c0 = tl.load(cos_ptr + rope_base + h_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + rope_base + h_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + rope_base + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + rope_base + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(tl.float32)

    r0 = _round_bf16(_round_bf16(n0 * c0) + _round_bf16(-n1 * s0))
    r1 = _round_bf16(_round_bf16(n1 * c1) + _round_bf16(n0 * s1))

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    out_base = row.to(tl.int64) * out_row_stride + blk.to(tl.int64)[:, None] * DIM
    tl.store(out_ptr + out_base + h_offs[None, :], r0.to(out_ptr.dtype.element_ty), mask=live[:, None])
    tl.store(out_ptr + out_base + (HALF + h_offs)[None, :], r1.to(out_ptr.dtype.element_ty), mask=live[:, None])
    if HAS_REST:
        nr = _round_bf16(pr * inv[:, None] * wr[None, :])
        tl.store(
            out_ptr + out_base + (ROTARY + r_offs)[None, :],
            nr.to(out_ptr.dtype.element_ty),
            mask=live[:, None] & r_ok[None, :],
        )


def block_keys_fused(
    index_rows: Tensor,
    page_rows: Tensor,
    layer: int,
    num_blocks: int,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int = 4,
    *,
    start_block: int = 0,
    row_blocks: Tensor | None = None,
    out: Tensor | None = None,
    pdl: bool = False,
) -> Tensor:
    """[R, num_blocks, D] pooled, one-centered RMS-normed, partially rotated block keys in one Triton kernel."""
    rows = page_rows.shape[0]
    dim = index_rows.shape[-1]
    rotary = cos.shape[-1]
    if PAGE_TOKENS % block or dim & (dim - 1) or rotary % 2 or rotary > dim or rotary == 0:
        raise ValueError(f"unsupported QSA block_keys geometry block={block} dim={dim} rotary={rotary}")
    if out is None:
        out = torch.empty((rows, num_blocks, dim), dtype=index_rows.dtype, device=index_rows.device)
    count = num_blocks - start_block
    if count <= 0:
        return out
    has_rest = rotary < dim
    rest_pow2 = triton.next_power_of_2(dim - rotary) if has_rest else 1
    tile_b = 32
    has_row_blocks = row_blocks is not None
    launch = {"launch_pdl": True} if pdl else {}
    cast(Any, _block_keys_kernel)[(triton.cdiv(count, tile_b), rows)](
        index_rows,
        page_rows,
        page_rows.stride(0),
        norm_weight,
        cos,
        sin,
        out,
        out.stride(0),
        row_blocks if has_row_blocks else page_rows,
        start_block,
        num_blocks,
        layer * PAGE_TOKENS,
        eps,
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        DIM=dim,
        ROTARY=rotary,
        HALF=rotary // 2,
        HAS_REST=has_rest,
        REST_POW2=rest_pow2,
        TILE_B=tile_b,
        HAS_ROW_BLOCKS=has_row_blocks,
        USE_PDL=pdl,
        num_warps=4,
        **launch,
    )
    return out


@triton.jit
def _qsa_prefill_scores_kernel(
    q_ptr,
    k_ptr,
    pos_ptr,
    scores_ptr,
    n_queries,
    num_blocks,
    scale,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """1D LPT-scheduled BF16 tensor-core causal QSA block scoring (FP32 accumulation)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_tiles = tl.num_programs(0)
    tile = num_tiles - 1 - tl.program_id(0)
    q_offs = tile * BM + tl.arange(0, BM)
    q_ok = q_offs < n_queries
    complete = tl.where(q_ok, (tl.load(pos_ptr + q_offs, mask=q_ok, other=0) + 1) // BLOCK, 0)
    max_complete = tl.minimum(tl.max(complete, axis=0), num_blocks)
    min_complete = tl.min(tl.where(q_ok, complete, num_blocks), axis=0)

    dims = tl.arange(0, DIM)
    q_base = q_offs.to(tl.int64)[:, None] * (HEADS * DIM) + dims[None, :]
    k_local = tl.arange(0, BN)

    if HEADS == 4:
        q0 = tl.load(q_ptr + q_base + 0 * DIM, mask=q_ok[:, None], other=0.0)
        q1 = tl.load(q_ptr + q_base + 1 * DIM, mask=q_ok[:, None], other=0.0)
        q2 = tl.load(q_ptr + q_base + 2 * DIM, mask=q_ok[:, None], other=0.0)
        q3 = tl.load(q_ptr + q_base + 3 * DIM, mask=q_ok[:, None], other=0.0)
        for k_start in tl.range(0, max_complete, BN, num_stages=STAGES):
            k_offs = k_start + k_local
            k_ok = k_offs < num_blocks
            k_t = tl.trans(
                tl.load(k_ptr + k_offs.to(tl.int64)[:, None] * DIM + dims[None, :], mask=k_ok[:, None], other=0.0)
            )
            acc = tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0)
            acc += tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0)
            acc += tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0)
            acc += tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0)
            acc = acc * scale
            if k_start + BN > min_complete:
                valid = k_offs[None, :] < complete[:, None]
                acc = tl.where(valid, acc, float("-inf"))
            out_off = q_offs.to(tl.int64)[:, None] * num_blocks + k_offs[None, :]
            tl.store(scores_ptr + out_off, acc, mask=q_ok[:, None] & k_ok[None, :])
    else:
        for k_start in tl.range(0, max_complete, BN, num_stages=STAGES):
            k_offs = k_start + k_local
            k_ok = k_offs < num_blocks
            k_t = tl.trans(
                tl.load(k_ptr + k_offs.to(tl.int64)[:, None] * DIM + dims[None, :], mask=k_ok[:, None], other=0.0)
            )
            acc = tl.zeros([BM, BN], dtype=tl.float32)
            for h in tl.static_range(HEADS):
                qh = tl.load(q_ptr + q_base + h * DIM, mask=q_ok[:, None], other=0.0)
                acc += tl.maximum(tl.dot(qh, k_t, out_dtype=tl.float32), 0.0)
            acc = acc * scale
            if k_start + BN > min_complete:
                valid = k_offs[None, :] < complete[:, None]
                acc = tl.where(valid, acc, float("-inf"))
            out_off = q_offs.to(tl.int64)[:, None] * num_blocks + k_offs[None, :]
            tl.store(scores_ptr + out_off, acc, mask=q_ok[:, None] & k_ok[None, :])

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_radix_topk_kernel(
    scores_ptr,
    pos_ptr,
    out_idx_ptr,
    out_stride,
    num_blocks,
    TOP_WIDTH: tl.constexpr,
    TOP_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Exact 4-pass IEEE-754 float-bit 256-bin radix top-K over non-negative FP32 scores in [0, complete[q])."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    q = tl.program_id(0)
    complete = tl.minimum((tl.load(pos_ptr + q) + 1) // BLOCK, num_blocks)
    out_base = q.to(tl.int64) * out_stride
    if complete <= TOP_WIDTH:
        offs = tl.arange(0, TOP_POW2)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(
            out_idx_ptr + out_base + offs,
            tl.where(offs < complete, offs, 0).to(tl.int32),
            mask=offs < TOP_WIDTH,
        )
        return

    row_base = q.to(tl.int64) * num_blocks
    c_offs = tl.arange(0, CHUNK)
    bins = tl.arange(0, 256)

    # Pass 0: bits [30:23] (8-bit IEEE-754 exponent)
    hist0 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        hist0 += tl.histogram(d0, 256, mask=live)

    total0 = tl.sum(hist0, axis=0)
    ge0 = total0 - tl.cumsum(hist0, axis=0) + hist0
    gt0 = ge0 - hist0
    is_th0 = (gt0 < TOP_WIDTH) & (ge0 >= TOP_WIDTH)
    th0 = tl.sum(tl.where(is_th0, bins, 0), axis=0)
    above0 = tl.sum(tl.where(is_th0, gt0, 0), axis=0)
    rem0 = TOP_WIDTH - above0
    th0_cnt = tl.sum(tl.where(is_th0, hist0, 0), axis=0)

    out_pos = 0
    if rem0 == th0_cnt:
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
            d0 = ((bits >> 23) & 0xFF).to(tl.int32)
            take = live & (d0 >= th0)
            pos = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=take)
            out_pos += tl.sum(take.to(tl.int32), axis=0)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    # Pass 1: emit d0 > th0 and histogram bits [22:15] (top 8 mantissa bits) for d0 == th0
    hist1 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        is_gt0 = live & (d0 > th0)
        pos = tl.cumsum(is_gt0.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt0)
        out_pos += tl.sum(is_gt0.to(tl.int32), axis=0)
        in_th0 = live & (d0 == th0)
        d1 = ((bits >> 15) & 0xFF).to(tl.int32)
        hist1 += tl.histogram(d1, 256, mask=in_th0)

    total1 = tl.sum(hist1, axis=0)
    ge1 = total1 - tl.cumsum(hist1, axis=0) + hist1
    gt1 = ge1 - hist1
    is_th1 = (gt1 < rem0) & (ge1 >= rem0)
    th1 = tl.sum(tl.where(is_th1, bins, 0), axis=0)
    above1 = tl.sum(tl.where(is_th1, gt1, 0), axis=0)
    rem1 = rem0 - above1
    th1_cnt = tl.sum(tl.where(is_th1, hist1, 0), axis=0)

    if rem1 == th1_cnt:
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
            d0 = ((bits >> 23) & 0xFF).to(tl.int32)
            d1 = ((bits >> 15) & 0xFF).to(tl.int32)
            take = live & (d0 == th0) & (d1 >= th1)
            pos = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=take)
            out_pos += tl.sum(take.to(tl.int32), axis=0)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    # Pass 2: emit d1 > th1 (within d0 == th0) and histogram bits [14:7] (next 8 mantissa bits)
    hist2 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        in_th0 = live & (d0 == th0)
        d1 = ((bits >> 15) & 0xFF).to(tl.int32)
        is_gt1 = in_th0 & (d1 > th1)
        pos = tl.cumsum(is_gt1.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt1)
        out_pos += tl.sum(is_gt1.to(tl.int32), axis=0)
        in_th1 = in_th0 & (d1 == th1)
        d2 = ((bits >> 7) & 0xFF).to(tl.int32)
        hist2 += tl.histogram(d2, 256, mask=in_th1)

    total2 = tl.sum(hist2, axis=0)
    ge2 = total2 - tl.cumsum(hist2, axis=0) + hist2
    gt2 = ge2 - hist2
    is_th2 = (gt2 < rem1) & (ge2 >= rem1)
    th2 = tl.sum(tl.where(is_th2, bins, 0), axis=0)
    above2 = tl.sum(tl.where(is_th2, gt2, 0), axis=0)
    rem2 = rem1 - above2
    th2_cnt = tl.sum(tl.where(is_th2, hist2, 0), axis=0)

    # Pass 3: emit d2 > th2 (or >= th2 if exact) and histogram final 7 LSBs [6:0] if ties remain
    hist3 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        d1 = ((bits >> 15) & 0xFF).to(tl.int32)
        in_th1 = live & (d0 == th0) & (d1 == th1)
        d2 = ((bits >> 7) & 0xFF).to(tl.int32)
        is_gt2 = in_th1 & ((d2 > th2) if rem2 < th2_cnt else (d2 >= th2))
        pos = tl.cumsum(is_gt2.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt2)
        out_pos += tl.sum(is_gt2.to(tl.int32), axis=0)
        if rem2 < th2_cnt:
            in_th2 = in_th1 & (d2 == th2)
            d3 = (bits & 0x7F).to(tl.int32)
            hist3 += tl.histogram(d3, 256, mask=in_th2)

    if rem2 < th2_cnt and rem2 > 0:
        total3 = tl.sum(hist3, axis=0)
        ge3 = total3 - tl.cumsum(hist3, axis=0) + hist3
        gt3 = ge3 - hist3
        is_th3 = (gt3 < rem2) & (ge3 >= rem2)
        th3 = tl.sum(tl.where(is_th3, bins, 0), axis=0)
        above3 = tl.sum(tl.where(is_th3, gt3, 0), axis=0)
        need = rem2 - above3
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
            d0 = ((bits >> 23) & 0xFF).to(tl.int32)
            d1 = ((bits >> 15) & 0xFF).to(tl.int32)
            d2 = ((bits >> 7) & 0xFF).to(tl.int32)
            in_th2 = live & (d0 == th0) & (d1 == th1) & (d2 == th2)
            d3 = (bits & 0x7F).to(tl.int32)
            is_gt3 = in_th2 & (d3 > th3)
            pos = tl.cumsum(is_gt3.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt3)
            out_pos += tl.sum(is_gt3.to(tl.int32), axis=0)
            if need > 0:
                is_eq3 = in_th2 & (d3 == th3)
                peq = tl.cumsum(is_eq3.to(tl.int32), axis=0) - 1
                take = is_eq3 & (peq < need)
                tl.store(out_idx_ptr + out_base + out_pos + peq, b.to(tl.int32), mask=take)
                taken = tl.sum(take.to(tl.int32), axis=0)
                out_pos += taken
                need -= taken

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def select_blocks_fused(
    index_query: Tensor,
    bkeys: Tensor,
    positions: Tensor,
    top: int,
    block: int = 4,
    *,
    scores_buf: Tensor | None = None,
    out: Tensor | None = None,
    pdl: bool = False,
) -> Tensor:
    """[N, top] int32 top-scoring complete block ids for one row's sparse queries."""
    n_queries, heads, dim = index_query.shape
    num_blocks = bkeys.shape[0]
    device = index_query.device
    if dim & (dim - 1):
        raise ValueError(f"select_blocks_fused requires power-of-2 index_dim, got {dim}")
    if out is None:
        out = torch.empty((n_queries, top), dtype=torch.int32, device=device)
    if n_queries == 0:
        return out
    iq = index_query.contiguous()
    bk = bkeys.contiguous()
    pos_i32 = positions if positions.dtype == torch.int32 and positions.is_contiguous() else positions.to(dtype=torch.int32).contiguous()
    if not iq.is_cuda or dim < 16:
        # CPU interpreter / tiny-dim test fallback with exact math.
        complete = torch.div(pos_i32 + 1, block, rounding_mode="floor").clamp(max=num_blocks)
        valid_cols = torch.arange(num_blocks, device=device)
        sc = torch.relu(torch.matmul(iq.float(), bk.float().t())).sum(1) * (1.0 / math.sqrt(dim))
        sc = torch.where(valid_cols < complete[:, None], sc, float("-inf"))
        out.copy_(torch.topk(sc, top, dim=-1).indices.to(torch.int32))
        return out

    q_chunk = min(n_queries, SCORE_Q_CHUNK)
    if scores_buf is None or scores_buf.shape[0] < q_chunk or scores_buf.shape[1] < num_blocks:
        scores_buf = torch.empty((q_chunk, num_blocks), dtype=torch.float32, device=device)

    idx_scale = 1.0 / math.sqrt(dim)
    bm = 64
    bn = 128 if num_blocks >= 128 else triton.next_power_of_2(max(16, num_blocks))
    top_pow2 = triton.next_power_of_2(max(1, top))
    launch = {"launch_pdl": True} if pdl else {}

    for start in range(0, n_queries, q_chunk):
        end = min(n_queries, start + q_chunk)
        m = end - start
        sc = scores_buf[:m, :num_blocks]
        if not sc.is_contiguous():
            sc = torch.empty((m, num_blocks), dtype=torch.float32, device=device)
        cast(Any, _qsa_prefill_scores_kernel)[(triton.cdiv(m, bm),)](
            iq[start:end],
            bk,
            pos_i32[start:end],
            sc,
            m,
            num_blocks,
            idx_scale,
            HEADS=heads,
            BLOCK=block,
            DIM=dim,
            BM=bm,
            BN=bn,
            STAGES=3 if bn == 128 else 2,
            USE_PDL=pdl,
            num_warps=8 if heads == 4 else 4,
            **launch,
        )
        cast(Any, _qsa_radix_topk_kernel)[(m,)](
            sc,
            pos_i32[start:end],
            out[start:end],
            out.stride(0),
            num_blocks,
            TOP_WIDTH=top,
            TOP_POW2=top_pow2,
            BLOCK=block,
            CHUNK=512,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )
    return out


@triton.jit
def _scatter_union_bitmap_kernel(
    selected_ptr,
    selected_stride,
    pos_ptr,
    q_group_ptr,
    q_local_ptr,
    bitmap_ptr,
    num_blocks,
    TOP_WIDTH: tl.constexpr,
    TOP_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
    GPW: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    q = tl.program_id(0)
    g = tl.load(q_group_ptr + q)
    ql = tl.load(q_local_ptr + q)
    complete = (tl.load(pos_ptr + q) + 1) // BLOCK
    count = tl.minimum(complete, TOP_WIDTH)
    offs = tl.arange(0, TOP_POW2)
    valid = offs < count
    blk = tl.load(selected_ptr + q.to(tl.int64) * selected_stride + offs, mask=valid, other=0)
    bit = (1 << ((g % GPW) * G + ql)).to(tl.int32)
    super_g = g // GPW
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.atomic_or(bitmap_ptr + super_g.to(tl.int64) * num_blocks + blk, bit, mask=valid)


@triton.jit
def _compact_resolved_kernel(
    bitmap_ptr,
    pos_ptr,
    units_ptr,
    units_stride,
    group_row_ptr,
    group_q_last_ptr,
    union_row_ptr,
    union_msk_ptr,
    union_cnt_ptr,
    num_blocks,
    max_union,
    layer,
    rows_per_unit,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    G: tl.constexpr,
    GPW: tl.constexpr,
    CHUNK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Compact each group's active blocks in ascending order and pre-resolve each block's KV arena row."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    g = tl.program_id(0)
    row = tl.load(group_row_ptr + g)
    qlast = tl.load(group_q_last_ptr + g)
    mc = tl.minimum((tl.load(pos_ptr + qlast) + 1) // BLOCK, num_blocks)
    super_g = g // GPW
    shift = (g % GPW) * G
    mask_bits: tl.constexpr = (1 << G) - 1
    b_per_page: tl.constexpr = PAGE // BLOCK

    out_off = 0
    out_base = g.to(tl.int64) * max_union
    bmp_base = super_g.to(tl.int64) * num_blocks
    u_row_base = units_ptr + row.to(tl.int64) * units_stride
    c_offs = tl.arange(0, CHUNK)
    for b0 in range(0, mc, CHUNK):
        b = b0 + c_offs
        live = b < mc
        word = tl.load(bitmap_ptr + bmp_base + b, mask=live, other=0)
        msk = (word >> shift) & mask_bits
        nz = live & (msk != 0)
        pos = tl.cumsum(nz.to(tl.int32), axis=0) - 1
        unit = tl.load(u_row_base + b // b_per_page, mask=nz, other=0) + layer
        kv_row = (unit * rows_per_unit + (b % b_per_page) * BLOCK).to(tl.int32)
        tl.store(union_row_ptr + out_base + out_off + pos, kv_row, mask=nz)
        tl.store(union_msk_ptr + out_base + out_off + pos, msk.to(union_msk_ptr.dtype.element_ty), mask=nz)
        out_off += tl.sum(nz.to(tl.int32), axis=0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(union_cnt_ptr + g, out_off)


@triton.jit
def _qsa_tiled_attn_kernel(
    query_ptr,
    gate_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    units_stride,
    group_row_ptr,
    group_q_start_ptr,
    group_q_len_ptr,
    union_row_ptr,
    union_msk_ptr,
    union_cnt_ptr,
    pos_ptr,
    out_ptr,
    n_queries,
    max_union,
    layer,
    scale,
    unit_stride,
    token_stride,
    gate_row_stride,
    gate_head_stride,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    TAIL_N: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Query-tiled block-coalesced sparse attention with kv_head-major L2 residency and fused BF16 sigmoid gate."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_groups = tl.num_programs(0)
    g = num_groups - 1 - tl.program_id(0)
    kv_head = tl.program_id(1)

    row = tl.load(group_row_ptr + g)
    q_start = tl.load(group_q_start_ptr + g)
    q_len = tl.load(group_q_len_ptr + g)
    u_count = tl.load(union_cnt_ptr + g)

    group: tl.constexpr = HEADS // KV_HEADS
    r = tl.arange(0, BM)
    q_local = r // group
    h_local = r % group
    q_ok = q_local < q_len
    q_idx = tl.minimum(q_start + q_local, n_queries - 1)
    q_bit = (1 << q_local).to(tl.int32)
    q_head = kv_head * group + h_local
    dims = tl.arange(0, DIM)

    q_ptr_off = (q_idx.to(tl.int64) * HEADS + q_head) * DIM
    q = tl.load(query_ptr + q_ptr_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)

    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, DIM], dtype=tl.float32)
    qk_scale = scale * 1.4426950408889634

    BN: tl.constexpr = BN_BLOCKS * BLOCK
    lanes = tl.arange(0, BN)
    u_row_base = union_row_ptr + g.to(tl.int64) * max_union
    u_msk_base = union_msk_ptr + g.to(tl.int64) * max_union
    kv_head_off = kv_head * DIM

    for u_base in tl.range(0, u_count, BN_BLOCKS, num_stages=STAGES):
        u_lane = u_base + lanes // BLOCK
        tok_off = lanes % BLOCK
        lane_valid = u_lane < u_count
        kv_row = tl.load(u_row_base + u_lane, mask=lane_valid, other=0)
        msk_l = tl.load(u_msk_base + u_lane, mask=lane_valid, other=0).to(tl.int32)
        kv_addr = (kv_row + tok_off).to(tl.int64) * token_stride + kv_head_off
        k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :], mask=lane_valid[:, None], other=0.0)
        v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :], mask=lane_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
        keep = (q_bit[:, None] & msk_l[None, :]) != 0
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    # Tail tokens for queries in this group: [complete_0 * BLOCK, pos_last].
    pos_0 = tl.load(pos_ptr + q_start)
    pos_last = tl.load(pos_ptr + q_start + q_len - 1)
    tail_start = ((pos_0 + 1) // BLOCK) * BLOCK
    tail_end = pos_last + 1
    if tail_start < tail_end:
        pos_q = tl.load(pos_ptr + q_idx, mask=q_ok, other=0)
        complete_q = (pos_q + 1) // BLOCK
        t_lanes = tl.arange(0, TAIL_N)
        for t_base in range(tail_start, tail_end, TAIL_N):
            t_tok = t_base + t_lanes
            t_valid = t_tok < tail_end
            t_unit = tl.load(units_ptr + row.to(tl.int64) * units_stride + t_tok // PAGE, mask=t_valid, other=0) + layer
            t_addr = t_unit.to(tl.int64) * unit_stride + (t_tok % PAGE).to(tl.int64) * token_stride + kv_head_off
            k_t = tl.load(keys_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
            v_t = tl.load(values_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
            s_t = tl.dot(q, tl.trans(k_t), out_dtype=tl.float32) * qk_scale
            keep_t = (
                t_valid[None, :]
                & (t_tok[None, :] >= (complete_q * BLOCK)[:, None])
                & (t_tok[None, :] <= pos_q[:, None])
                & q_ok[:, None]
            )
            s_t = tl.where(keep_t, s_t, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s_t, axis=1))
            m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.exp2(m_i - m_safe)
            p_t = tl.exp2(s_t - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p_t, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_t.to(v_t.dtype), v_t, out_dtype=tl.float32)
            m_i = m_new

    l_safe = tl.where(q_ok, l_i, 1.0)
    gate_off = q_idx.to(tl.int64) * gate_row_stride + q_head.to(tl.int64) * gate_head_stride
    g_raw = tl.load(gate_ptr + gate_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    attended = (acc / l_safe[:, None]).to(g_raw.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-g_raw.to(tl.float32)))).to(g_raw.dtype).to(tl.float32)
    tl.store(out_ptr + q_ptr_off[:, None] + dims[None, :], (attended * sig).to(g_raw.dtype), mask=q_ok[:, None])


class QsaTiledPromptRun:
    """Fused tensor-core QSA scoring and block-coalesced sparse attention over packed prompt rows.

    Builds page-table and query-group metadata once per prompt forward, then runs per layer with
    zero sparse_pages scatter, zero FlashInfer decode plans, and a fused sigmoid output gate.
    """

    def __init__(
        self,
        cache: Any,
        geometry: QsaGeometry,
        row_spans: Sequence[tuple[int, int, int, int]],
        positions: Tensor,
        rotary: tuple[Tensor, Tensor],
        *,
        pdl: bool = False,
    ) -> None:
        """``row_spans`` lists ``(cache_row, q_first, q_stop, row_num_blocks)`` in packed sparse query order,
        where each span holds consecutive positions of ``cache_row``. ``rotary`` covers ``max(row_num_blocks)``."""
        if not row_spans:
            raise ValueError("QsaTiledPromptRun needs at least one row span")
        self.cache = cache
        self.geometry = geometry
        self.row_spans = tuple(row_spans)
        self.positions = positions.to(dtype=torch.int32).contiguous()
        self.rotary = rotary
        self.pdl = pdl
        device = positions.device
        self.n_queries = int(positions.numel())
        self.num_blocks = max(nb for _, _, _, nb in self.row_spans)
        self.top = min(geometry.top_blocks, self.num_blocks)

        group_size = geometry.num_heads // geometry.num_kv_heads
        # Use G=16 when GQA=8 (BM=128 = 2 Hopper warpgroups); scale cleanly for smaller test GQA widths.
        self.group_q = 16 if group_size >= 8 else max(8, triton.next_power_of_2(16 // max(group_size, 1)))
        if self.group_q > 16:
            self.group_q = 16
        self.bm = self.group_q * group_size
        if self.bm < 16:
            raise ValueError(f"QsaTiledPromptRun requires group_q * gqa >= 16, got {self.bm}")

        rows = cache.groups[0].slab_ids.shape[0]
        if geometry.head_dim & (geometry.head_dim - 1) or geometry.index_dim & (geometry.index_dim - 1):
            raise ValueError(f"QsaTiledPromptRun requires power-of-2 head_dim/index_dim, got {geometry.head_dim}/{geometry.index_dim}")
        if cache.values.shape != cache.keys.shape or cache.values.stride() != cache.keys.stride():
            raise ValueError("KV keys and values views must share shape and strides")
        if cache.keys.stride(3) != 1 or cache.keys.stride(2) != geometry.head_dim:
            raise ValueError("KV heads must be contiguous rows of head_dim")
        self.page_rows = index_page_rows(cache, rows, self.num_blocks, geometry.block).to(dtype=torch.int32).contiguous()
        self.units = unit_rows(cache, rows, self.num_blocks, geometry.block).to(dtype=torch.int32).contiguous()
        if cache.keys.stride(0) % cache.keys.stride(1):
            raise ValueError("KV unit stride must be a multiple of token stride")
        self.rows_per_unit = cache.keys.stride(0) // cache.keys.stride(1)

        # Partition each row's contiguous sparse queries into groups of up to self.group_q.
        g_row, g_start, g_len, g_last = [], [], [], []
        q_group = [0] * self.n_queries
        q_local = [0] * self.n_queries
        for cache_row, first, stop, _ in self.row_spans:
            for pos_start in range(first, stop, self.group_q):
                gid = len(g_row)
                pos_end = min(stop, pos_start + self.group_q)
                g_row.append(cache_row)
                g_start.append(pos_start)
                g_len.append(pos_end - pos_start)
                g_last.append(pos_end - 1)
                for offset, qi in enumerate(range(pos_start, pos_end)):
                    q_group[qi] = gid
                    q_local[qi] = offset

        self.num_groups = len(g_row)
        self.group_row = torch.tensor(g_row, dtype=torch.int32, device=device)
        self.group_q_start = torch.tensor(g_start, dtype=torch.int32, device=device)
        self.group_q_len = torch.tensor(g_len, dtype=torch.int32, device=device)
        self.group_q_last = torch.tensor(g_last, dtype=torch.int32, device=device)
        self.q_group = torch.tensor(q_group, dtype=torch.int32, device=device)
        self.q_local = torch.tensor(q_local, dtype=torch.int32, device=device)

        # Distinct active cache rows and compact mapping for block_keys_fused.
        row_max_nb: dict[int, int] = {}
        for r, _, _, nb in self.row_spans:
            row_max_nb[r] = max(row_max_nb.get(r, 0), nb)
        unique_rows = sorted(row_max_nb)
        self.active_rows = torch.tensor(unique_rows, dtype=torch.long, device=device)
        self.active_row_blocks = torch.tensor([row_max_nb[r] for r in unique_rows], dtype=torch.int32, device=device)
        self.row_to_compact = {r: idx for idx, r in enumerate(unique_rows)}
        self.active_page_rows = self.page_rows.index_select(0, self.active_rows).contiguous()

    def run_gated(
        self,
        layer: int,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
    ) -> Tensor:
        """query/gate [N, H, D]; index_query [N, H_idx, d] -> gated [N, H * D]."""
        geometry = self.geometry
        q_in = query.contiguous()
        g_in = gate if gate.stride(2) == 1 else gate.contiguous()
        iq_in = index_query.contiguous()
        device = q_in.device
        pdl = self.pdl and q_in.is_cuda

        # 1. Fused block_keys for every active cache row in one kernel launch.
        bkeys = block_keys_fused(
            self.cache.index_rows,
            self.active_page_rows,
            layer,
            self.num_blocks,
            norm_weight,
            eps,
            *self.rotary,
            geometry.block,
            row_blocks=self.active_row_blocks,
            pdl=pdl,
        )

        # 2. BF16 tensor-core causal scoring + exact IEEE-754 float-bit radix top-K per row span.
        selected = torch.empty((self.n_queries, self.top), dtype=torch.int32, device=device)
        max_span = max(stop - first for _, first, stop, _ in self.row_spans)
        q_chunk = min(max_span, SCORE_Q_CHUNK)
        scores_buf = (
            torch.empty((q_chunk, self.num_blocks), dtype=torch.float32, device=device)
            if q_in.is_cuda
            else None
        )

        for cache_row, first, stop, row_nb in self.row_spans:
            compact_r = self.row_to_compact[cache_row]
            row_top = min(self.top, row_nb)
            select_blocks_fused(
                iq_in[first:stop],
                bkeys[compact_r, :row_nb],
                self.positions[first:stop],
                row_top,
                geometry.block,
                scores_buf=scores_buf,
                out=selected[first:stop, :row_top],
                pdl=pdl,
            )

        # 3. Union bitmap builder + query-tiled block-coalesced sparse attention with fused sigmoid_gate.
        G = self.group_q
        gpw = 32 // G
        num_super = triton.cdiv(self.num_groups, gpw)
        bitmap = torch.zeros((num_super, self.num_blocks), dtype=torch.int32, device=device)
        launch = {"launch_pdl": True} if pdl else {}

        cast(Any, _scatter_union_bitmap_kernel)[(self.n_queries,)](
            selected,
            selected.stride(0),
            self.positions,
            self.q_group,
            self.q_local,
            bitmap,
            self.num_blocks,
            TOP_WIDTH=self.top,
            TOP_POW2=triton.next_power_of_2(max(1, self.top)),
            BLOCK=geometry.block,
            G=G,
            GPW=gpw,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )

        max_union = min(self.num_blocks, G * self.top)
        union_row = torch.empty((self.num_groups, max_union), dtype=torch.int32, device=device)
        union_msk = torch.empty(
            (self.num_groups, max_union),
            dtype=torch.uint8 if G <= 8 else torch.int32,
            device=device,
        )
        union_cnt = torch.empty((self.num_groups,), dtype=torch.int32, device=device)

        cast(Any, _compact_resolved_kernel)[(self.num_groups,)](
            bitmap,
            self.positions,
            self.units,
            self.units.stride(0),
            self.group_row,
            self.group_q_last,
            union_row,
            union_msk,
            union_cnt,
            self.num_blocks,
            max_union,
            layer,
            self.rows_per_unit,
            BLOCK=geometry.block,
            PAGE=PAGE_TOKENS,
            G=G,
            GPW=gpw,
            CHUNK=1024 if self.num_blocks >= 1024 else triton.next_power_of_2(max(64, self.num_blocks)),
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )

        out = torch.empty(
            (self.n_queries, geometry.num_heads * geometry.head_dim), dtype=q_in.dtype, device=device
        )
        tail_n = triton.next_power_of_2(max(16, G + geometry.block - 1))
        bn_blocks = 16 if geometry.head_dim >= 128 else 8
        stages = 3 if (q_in.is_cuda and self.bm >= 128 and bn_blocks == 16) else 2
        warps = 8 if self.bm >= 128 else 4

        cast(Any, _qsa_tiled_attn_kernel)[(self.num_groups, geometry.num_kv_heads)](
            q_in,
            g_in,
            self.cache.keys,
            self.cache.values,
            self.units,
            self.units.stride(0),
            self.group_row,
            self.group_q_start,
            self.group_q_len,
            union_row,
            union_msk,
            union_cnt,
            self.positions,
            out,
            self.n_queries,
            max_union,
            layer,
            geometry.softmax_scale,
            self.cache.keys.stride(0),
            self.cache.keys.stride(1),
            g_in.stride(0),
            g_in.stride(1),
            HEADS=geometry.num_heads,
            KV_HEADS=geometry.num_kv_heads,
            DIM=geometry.head_dim,
            BLOCK=geometry.block,
            PAGE=PAGE_TOKENS,
            G=G,
            BM=self.bm,
            BN_BLOCKS=bn_blocks,
            TAIL_N=tail_n,
            STAGES=stages,
            USE_PDL=pdl,
            num_warps=warps,
            **launch,
        )
        return out


__all__ = [
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "QsaTiledPromptRun",
    "block_keys_fused",
    "prefill_mode",
    "select_blocks_fused",
]
