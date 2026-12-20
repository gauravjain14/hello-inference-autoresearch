# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM v0.33.0 (https://github.com/vllm-project/vllm/tree/v0.33.0, commit
# 4ba787ec9959e566d3b587a796dff07673324da5), files:
#   csrc/cache_kernels.cu                                      cp_gather_indexer_k_quant_cache_kernel (as Triton)
#   vllm/model_executor/layers/sparse_attn_indexer.py        sparse_attn_indexer: prefill chunks, decode, candidates
#   vllm/v1/attention/backends/mla/indexer.py                 flattened decode rows, prefill logits budget split
#   vllm/models/deepseek_v41/common/ops/indexer_k_store.py    _indexer_k_norm_rope_quant_store_kernel (FP8 branch)
#   vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py   IndexerQFp8Kernel (FP8 index Q, weight fold)
#   vllm/model_executor/kernels/attention/dsa/candidate_blocks.py   select_candidate_blocks, apply_candidate_mask
"""vLLM's Hopper (sm_90) DeepSeek-V4.1 sparse indexer on Resin's pages: an FP8 index-K format lever.

This is a format lever that departs from the checkpoint's FP4 index; selections differ from the FP4 path. It is the
indexer vLLM v0.33.0 runs on H200: `dsa_indexer_uses_fp4` allows the MXFP4 index cache only on sm_10x, so vLLM's
DeepSeek-V4.1 indexer stores FP8 keys there. The runner selects it with index_format="fp8" (default from
ARC_HOPPER_INDEXER=vllm; cuda.py), which also sets the cache geometry (cache.py); the default is the FP4 path of
hopper.py. Pieces:

  index K   k_norm(wk(latent)) in fp32 -> BF16, RoPE in fp32 -> BF16, then one FP8 e4m3 row per key with a single
            power-of-two fp32 scale over its 128 values (132 B rows), in 64-key blocks [64 x 128 B][64 x 4 B]
            (cache.fp8_index_blocks): one block per 128-token C2 page, two per C1 page.
  index Q   per (token, head): checkpoint-form RoPE (see `rope_tail(checkpoint_rounding=True)`), BF16 round, one
            power-of-two scale ceil_pow2(max(amax, 1e-4) / 448) over the head's 128 values, FP8 e4m3; the scale is
            folded into fp32 head weights w * (head_dim * n_heads)^-0.5 * scale (vLLM's cutedsl IndexerQFp8Kernel
            arithmetic; that kernel writes the RoPE as two products and a sum).
  logits    DeepGEMM `fp8_fp4_paged_mqa_logits` (decode/verify: rows flattened to next_n = 1, as vLLM does for
            next_n = 6 on sm_90) and `fp8_fp4_mqa_logits` (prefill: keys gathered into contiguous rows, compressed
            logits [rows, keys], row-split under vLLM's 512 MB logits budget). FP32 weights and FP32 logits.
  CED       the candidate source scores 8-key blocks (row max, newest block pinned to +inf) and keeps the top 2048
            with torch.topk; consumers mask logits outside those blocks to -inf before their own top-k (vLLM's
            Triton kernels; on sm_90 vLLM does not use DeepSelect for candidates). With
            ARC_INDEXER_CANDIDATE_SCORING=1 (default off) consumers score only the candidate keys and select the
            same set (candidate_index.py).
  top-k     vLLM's own CUDA top-k kernels (cooperative/persistent top-k for decode, top_k_per_row_prefill) are not
            in the engine image. DeepSelect sm_90 (`hopper.topk_indices`) selects from the same FP32 logits; indices
            come back ascending with a -1 tail, as the engine expects.

Engine adaptation: the decode logits width follows the graph's causal capacity (as hopper_paged_index does) instead
of vLLM's max_model_len // ratio; columns past a row's length are masked either way.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from resin_models_cuda.deepseek_v41 import candidate_index
from resin_models_cuda.deepseek_v41.cache import (
    FP8_INDEX_BLOCK,
    FP8_INDEX_BLOCK_BYTES,
    INDEX_FORMATS,
)

ENV = "ARC_HOPPER_INDEXER"


def logits_budget_mb() -> int:
    """ARC_VLLM_INDEXER_MAX_LOGITS_MB (default 512, vllm/envs.py VLLM_SPARSE_INDEXER_MAX_LOGITS_MB's default), or -1
    when it is not a positive integer. The runner agrees it across ranks at load when the index format is FP8
    (cuda.rank_invariant_settings), so a bad value fails there on every rank; it is never read at import."""
    try:
        value = int(os.environ.get("ARC_VLLM_INDEXER_MAX_LOGITS_MB", "512"))
    except ValueError:
        return -1
    return value if value > 0 else -1


# Set by the runner from its rank agreement (cuda.rank_invariant_settings); None until then (op tests read the env).
_logits_budget_agreed: int | None = None


def set_logits_budget_agreed(value_mb: int) -> None:
    global _logits_budget_agreed
    _logits_budget_agreed = int(value_mb)


def logits_budget_bytes() -> int:
    """The prefill FP32 logits budget per call, in bytes: the runner's agreed value (every rank the same), else this
    process's ARC_VLLM_INDEXER_MAX_LOGITS_MB."""
    value = _logits_budget_agreed if _logits_budget_agreed is not None else logits_budget_mb()
    if value < 0:
        raise ValueError("ARC_VLLM_INDEXER_MAX_LOGITS_MB must be a positive integer")
    return value << 20


def selected() -> bool:
    """True when the environment asks for this indexer (the runner's default index_format)."""
    return os.environ.get(ENV, "") == "vllm"


def check_index_format(index_format: str, device) -> str:
    """Validate a runner's index-K format when the runner is built: "fp8" runs DeepGEMM's sm_90 FP8 kernels only."""
    if index_format not in INDEX_FORMATS:
        raise ValueError(f"index_format must be one of {INDEX_FORMATS}")
    if index_format == "fp8" and torch.cuda.get_device_capability(device)[0] != 9:
        raise RuntimeError("index_format 'fp8' (ARC_HOPPER_INDEXER=vllm) runs DeepGEMM's sm_90 kernels: Hopper only")
    return index_format


def uses_fp8_index(cache) -> bool:
    geometry = getattr(cache, "geometry", None)
    return getattr(geometry, "index_format", "fp4") == "fp8"


def _check_indexer(indexer):
    """The shapes these kernels are written for (DeepSeek-V4.1's indexer)."""
    if indexer.ratio not in (1, 2) or indexer.head_dim != 128 or indexer.rope_dim != 64:
        raise ValueError("the FP8 indexer takes compress ratio 1 or 2, head_dim 128 and rope_dim 64")
    if indexer.local_heads & (indexer.local_heads - 1):
        raise ValueError("the FP8 indexer needs a power-of-two head count")


def fp8_block_table(table: torch.Tensor, ratio: int, per_page: int) -> torch.Tensor:
    """Engine page table [rows, pages] -> 64-key block table [rows, pages * blocks_per_page] (-1 stays -1)."""
    halves = 128 // ratio // FP8_INDEX_BLOCK
    pages = table.long()
    blocks = pages[..., None] * per_page + torch.arange(halves, device=table.device)
    return torch.where(pages[..., None] >= 0, blocks, -1).flatten(-2).int()


# ------------------------------------------------------------------------------------------ index K store


@triton.jit
def _fp8_index_store_kernel(
    k_pre_ptr, k_pre_stride, positions_ptr, rms_norm_weight_ptr, rms_norm_eps, cos_sin_cache_ptr, cos_sin_stride,
    k_cache_ptr, kv_slot_mapping_ptr,
    HEAD_SIZE: tl.constexpr, ROPE_HEAD_DIM: tl.constexpr, COMPRESS_RATIO: tl.constexpr,
    TOKENS_PER_PAGE: tl.constexpr, BLOCKS_PER_PAGE: tl.constexpr, KEYS_PER_BLOCK: tl.constexpr,
    BLOCK_BYTES: tl.constexpr, FP8_MAX: tl.constexpr,
):
    """vLLM's `_indexer_k_norm_rope_quant_store_kernel`, USE_FP4=False, MX_SCALE=False, SHUFFLE=False; only the
    slot -> (block, row) address differs (engine page slots onto 64-key blocks)."""
    token_idx = tl.program_id(0)
    kv_slot_idx = tl.load(kv_slot_mapping_ptr + token_idx)
    if kv_slot_idx < 0:
        return
    position = tl.load(positions_ptr + token_idx)
    # Only the last token of a group publishes that group's index key.
    if (position + 1) % COMPRESS_RATIO != 0:
        return

    block = tl.arange(0, HEAD_SIZE)
    # k_norm (fp32 throughout, bf16 roundtrip like the reference)
    k = tl.load(k_pre_ptr + token_idx * k_pre_stride + block).to(tl.float32)
    rms_w = tl.load(rms_norm_weight_ptr + block).to(tl.float32)
    variance = tl.sum(k * k, axis=0) / HEAD_SIZE
    k = (k * tl.rsqrt(variance + rms_norm_eps) * rms_w).to(tl.bfloat16)
    k = k.to(tl.float32)

    # GPT-J forward RoPE in fp32 at the group's first position
    NUM_PAIRS: tl.constexpr = HEAD_SIZE // 2
    NOPE_HEAD_DIM: tl.constexpr = HEAD_SIZE - ROPE_HEAD_DIM
    NOPE_PAIRS: tl.constexpr = NOPE_HEAD_DIM // 2
    HALF_ROPE: tl.constexpr = ROPE_HEAD_DIM // 2
    even, odd = tl.split(tl.reshape(k, (NUM_PAIRS, 2)))
    pair_idx = tl.arange(0, NUM_PAIRS)
    rope_pair_local = pair_idx - NOPE_PAIRS
    is_rope_pair = rope_pair_local >= 0
    cs_idx = tl.maximum(rope_pair_local, 0)
    compressed_pos = (position // COMPRESS_RATIO) * COMPRESS_RATIO
    cache_base = cos_sin_cache_ptr + compressed_pos * cos_sin_stride
    cos_v = tl.load(cache_base + cs_idx, mask=is_rope_pair, other=1.0)
    sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope_pair, other=0.0)
    new_even = even * cos_v - odd * sin_v
    new_odd = odd * cos_v + even * sin_v
    new_even = new_even.to(tl.bfloat16).to(tl.float32)
    new_odd = new_odd.to(tl.bfloat16).to(tl.float32)

    # engine slot (page * TOKENS_PER_PAGE + entry) -> 64-key block and row
    page = kv_slot_idx // TOKENS_PER_PAGE
    entry = kv_slot_idx % TOKENS_PER_PAGE
    kv_block_idx = page.to(tl.int64) * BLOCKS_PER_PAGE + entry // KEYS_PER_BLOCK
    kv_pos_in_block = entry % KEYS_PER_BLOCK
    cache_block_ptr = k_cache_ptr + kv_block_idx * BLOCK_BYTES
    val_ptr = cache_block_ptr + kv_pos_in_block * HEAD_SIZE
    scale_ptr = cache_block_ptr + KEYS_PER_BLOCK * HEAD_SIZE + kv_pos_in_block * 4

    # per-token FP8 (single 128-wide block) with one float32 scale
    result = tl.interleave(new_even, new_odd)
    result_bf16 = result.to(tl.bfloat16).to(tl.float32)
    INV_FP8_MAX: tl.constexpr = 1.0 / FP8_MAX
    absmax = tl.maximum(tl.max(tl.abs(result_bf16), axis=0), 1e-4)
    exponent = tl.ceil(tl.log2(absmax * INV_FP8_MAX))
    inv_scale = tl.exp2(-exponent)
    x_clamped = tl.clamp(result_bf16 * inv_scale, -FP8_MAX, FP8_MAX)
    x_uint8 = x_clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(val_ptr + block, x_uint8)
    tl.store(scale_ptr.to(tl.pointer_type(tl.float32)), tl.exp2(exponent))


# ------------------------------------------------------------------------------------------ index Q quant


@triton.jit
def _fp8_index_q_kernel(
    q_ptr, q_stride0, q_stride1, positions_ptr, cos_sin_ptr, cos_sin_stride, weights_ptr, weights_stride,
    scale, q_fp8_ptr, weights_out_ptr, HEADS: tl.constexpr,
):
    """IndexerQFp8Kernel's arithmetic for one token (all heads); RoPE in the checkpoint's fused form."""
    row = tl.program_id(0)
    heads = tl.arange(0, HEADS)[:, None]
    pair = tl.arange(0, 64)[None, :]
    base = q_ptr + row * q_stride0 + heads * q_stride1
    x0 = tl.load(base + 2 * pair).to(tl.float32)
    x1 = tl.load(base + 2 * pair + 1).to(tl.float32)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    rope = pair >= 32
    cos = tl.load(cos_sin_ptr + pos * cos_sin_stride + (pair - 32), mask=rope, other=1.0)
    sin = tl.load(cos_sin_ptr + pos * cos_sin_stride + pair, mask=rope, other=0.0)
    # checkpoint apply_rotary_emb (complex64 multiply on CUDA): re = fmaf(x0, c, -(x1 s)), im = fmaf(x0, s, x1 c)
    re = tl.fma(x0, cos, -(x1 * sin))
    im = tl.fma(x0, sin, x1 * cos)
    y0 = tl.where(rope, re, x0).to(tl.bfloat16).to(tl.float32)
    y1 = tl.where(rope, im, x1).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.maximum(tl.abs(y0), tl.abs(y1)), axis=1)
    # scale = max(amax, eps) / fp8_max rounded up to a power of two (exponent bump on a nonzero mantissa)
    fp32_scale = tl.maximum(amax, 1e-4) * (1.0 / 448.0)
    bits = fp32_scale.to(tl.uint32, bitcast=True)
    scale_exp = ((bits + 0x7FFFFF) >> 23) & 0xFF
    fp8_scale = (scale_exp << 23).to(tl.float32, bitcast=True)
    inv_scale = ((254 - scale_exp) << 23).to(tl.float32, bitcast=True)
    out = q_fp8_ptr + row * HEADS * 128 + heads * 128
    tl.store(out + 2 * pair, (y0 * inv_scale[:, None]).to(tl.float8e4nv))
    tl.store(out + 2 * pair + 1, (y1 * inv_scale[:, None]).to(tl.float8e4nv))
    h = tl.arange(0, HEADS)
    w = tl.load(weights_ptr + row * weights_stride + h).to(tl.float32)
    tl.store(weights_out_ptr + row * HEADS + h, w * scale * fp8_scale)


# ------------------------------------------------------------------------------------------ prefill K gather


@triton.jit
def _gather_fp8_index_kernel(
    cache_ptr, table_ptr, table_stride, rows_per_request, lengths_ptr, k_ptr, k_scale_ptr, keys,
    TOKENS_PER_PAGE: tl.constexpr, BLOCKS_PER_PAGE: tl.constexpr, KEYS_PER_BLOCK: tl.constexpr,
    BLOCK_BYTES: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """vLLM's cp_gather_indexer_k_quant_cache_kernel (csrc/cache_kernels.cu at v0.33.0, commit 4ba787ec9959) in
    Triton: request b's first `lengths[b]` keys into rows [b * keys, b * keys + lengths[b]) of the contiguous
    values/scales workspace; a key's 128 values at its block + row * 128, its scale at block + KEYS_PER_BLOCK * 128
    + row * 4."""
    request = tl.program_id(0)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    n = tl.load(lengths_ptr + request)
    valid = t < n
    page = tl.load(table_ptr + request.to(tl.int64) * rows_per_request * table_stride + t // TOKENS_PER_PAGE,
                   mask=valid, other=0)
    entry = t % TOKENS_PER_PAGE
    block = page.to(tl.int64) * BLOCKS_PER_PAGE + entry // KEYS_PER_BLOCK
    row = entry % KEYS_PER_BLOCK
    base = cache_ptr + block * BLOCK_BYTES
    cols = tl.arange(0, 128)
    values = tl.load(base[:, None] + row[:, None] * 128 + cols[None, :], mask=valid[:, None])
    dst = request.to(tl.int64) * keys + t
    tl.store(k_ptr + dst[:, None] * 128 + cols[None, :], values, mask=valid[:, None])
    scales = tl.load((base + KEYS_PER_BLOCK * 128 + row * 4).to(tl.pointer_type(tl.float32)), mask=valid)
    tl.store(k_scale_ptr + dst, scales, mask=valid)


# ------------------------------------------------------------------------------------------ CED candidates
# vllm/model_executor/kernels/attention/dsa/candidate_blocks.py, unchanged except SKIP_EMPTY_ROWS (an engine
# addition for candidate_index's fallback; off, the kernels behave as vLLM's).


@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["width", "nblocks"])
def _block_scores_kernel(
    logits, starts, ends, scores, valid_blocks, stride_row, stride_col, stride_start, stride_end, stride_scores,
    width, nblocks,
    BLOCK_SIZE: tl.constexpr, HAS_STARTS: tl.constexpr, ROW_REPEAT: tl.constexpr, TILE: tl.constexpr,
    FULL_WIDTH: tl.constexpr,
):
    # Writes each row's valid block count; FULL_WIDTH also scores the -inf tail.
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    col_end = tl.minimum(end, width)
    num_valid = tl.cdiv(tl.maximum(col_end - start, 0), BLOCK_SIZE)
    if tl.program_id(1) == 0:
        tl.store(valid_blocks + row, num_valid)
    num_blocks = nblocks if FULL_WIDTH else num_valid
    offsets = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    num_tiles = tl.cdiv(num_blocks, TILE)
    for tile_id in range(tl.program_id(1), num_tiles, tl.num_programs(1)):
        blocks = tile_id * TILE + tl.arange(0, TILE)
        cols = start + blocks[:, None] * BLOCK_SIZE + offsets[None, :]
        values = tl.load(
            logits + row * stride_row + cols * stride_col,
            (offsets[None, :] < BLOCK_SIZE) & (cols < col_end),
            other=-float("inf"),
        ).to(tl.float32)
        reduced = tl.reduce(values, 1, _max_with_nan)
        # Pin the newest block. DeepSelect leaves NaN rows partially written,
        # so also pin NaN blocks (torch.topk ranks NaN first too).
        pinned = (end > start) & (blocks == (end - start - 1) // BLOCK_SIZE)
        if not FULL_WIDTH:
            pinned |= reduced != reduced
        reduced = tl.where(pinned, float("inf"), reduced)
        tl.store(scores + row * stride_scores + blocks, reduced, blocks < num_blocks)


@triton.jit(do_not_specialize=["k"])
def _store_candidates_kernel(values, indices, output, out_stride_row, out_stride_col, k, OUT_K: tl.constexpr,
                             TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    value = tl.load(values + row * k + cols, cols < k, other=-float("inf"))
    index = tl.load(indices + row * k + cols, cols < k, other=-1)
    # NaN scores can occur during warmup; only -inf denotes padding.
    tl.store(output + row * out_stride_row + cols * out_stride_col, tl.where(value != -float("inf"), index, -1),
             cols < OUT_K)


@triton.jit(do_not_specialize=["width", "nblocks"])
def _candidate_flags_kernel(
    candidates, starts, flags, stride_row, stride_col, stride_start, width, nblocks,
    BLOCK_SIZE: tl.constexpr, K: tl.constexpr, HAS_STARTS: tl.constexpr, ROW_REPEAT: tl.constexpr,
    ends, stride_end, SKIP_EMPTY_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    tiles = tl.cdiv(nblocks + 1, 1024)
    cols = tl.arange(0, triton.next_power_of_2(K))
    live = cols < K
    if SKIP_EMPTY_ROWS:  # engine addition: the mask kernel writes nothing for an empty row, so its flags go unread
        nonempty = tl.load(ends + row // ROW_REPEAT * stride_end) > start
        tiles = tiles * nonempty.to(tl.int32)
        live = live & nonempty
    offsets = tl.arange(0, 1024)
    for tile in range(tiles):
        slots = tile * 1024 + offsets
        tl.store(flags + row * (nblocks + 1) + slots, 0, slots <= nblocks)
    block = tl.load(candidates + row * stride_row + cols * stride_col, live, other=-1).to(tl.int64)
    # Preserve the packed-column clamp for candidates beyond the logits width.
    block = tl.where(start + block * BLOCK_SIZE >= width, nblocks, block)
    tl.debug_barrier()
    tl.store(flags + row * (nblocks + 1) + block, 1, live & (block >= 0))


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_kernel(
    logits, starts, ends, flags, stride_row, stride_col, stride_start, stride_end, width, nblocks,
    BLOCK_SIZE: tl.constexpr, HAS_STARTS: tl.constexpr, ROW_REPEAT: tl.constexpr, TILE: tl.constexpr,
    SKIP_EMPTY_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    valid = (cols >= start) & (cols < end) & (cols < width)
    block = (cols - start) // BLOCK_SIZE
    keep = tl.load(flags + row * (nblocks + 1) + block, valid, other=0)
    edge = tl.load(flags + row * (nblocks + 1) + nblocks)
    keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
    write = cols < width
    if SKIP_EMPTY_ROWS:  # engine addition (candidate_index's fallback): a row with no visible column stays unwritten
        write = write & (end > start)
    tl.store(logits + row * stride_row + cols * stride_col, -float("inf"), write & ~(valid & keep))


# RESIN_M_MASK_TO_LENGTH (engine addition): the same flags and mask, computed only below each row's causal end. The
# top-k after the mask (hopper.topk_indices) reads columns < end only, and those keep exactly the values the
# full-width kernels give them, so the selections are bit-identical; the columns past the end, which nothing reads,
# are left as the logits kernel left them instead of being written -inf. A decode graph's logits width is its causal
# capacity, so the full-width kernels cost rows x width whatever the context (B-1: 446 us per call at 192 rows).
MASK_PROGRAMS = 16  # programs per row of the bounded mask (scheduling only)


@triton.jit(do_not_specialize=["width", "nblocks"])
def _candidate_flags_to_length_kernel(
    candidates, starts, ends, flags, stride_row, stride_col, stride_start, stride_end, width, nblocks,
    BLOCK_SIZE: tl.constexpr, K: tl.constexpr, HAS_STARTS: tl.constexpr, ROW_REPEAT: tl.constexpr,
):
    """_candidate_flags_kernel, zeroing only the flags of the blocks below the row's end (and the edge slot)."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.minimum(tl.load(ends + row // ROW_REPEAT * stride_end), width)
    used = tl.minimum(tl.cdiv(tl.maximum(end - start, 0), BLOCK_SIZE), nblocks)
    offsets = tl.arange(0, 1024)
    for tile in range(tl.cdiv(used, 1024)):
        slots = tile * 1024 + offsets
        tl.store(flags + row * (nblocks + 1) + slots, 0, slots < used)
    tl.store(flags + row * (nblocks + 1) + nblocks, 0)
    cols = tl.arange(0, triton.next_power_of_2(K))
    live = cols < K
    block = tl.load(candidates + row * stride_row + cols * stride_col, live, other=-1).to(tl.int64)
    block = tl.where(start + block * BLOCK_SIZE >= width, nblocks, block)
    tl.debug_barrier()
    # a candidate block at or past `used` is never read by the bounded mask (only the edge slot is)
    tl.store(flags + row * (nblocks + 1) + block, 1, live & (block >= 0) & ((block < used) | (block == nblocks)))


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_to_length_kernel(
    logits, starts, ends, flags, stride_row, stride_col, stride_start, stride_end, width, nblocks,
    BLOCK_SIZE: tl.constexpr, HAS_STARTS: tl.constexpr, ROW_REPEAT: tl.constexpr, TILE: tl.constexpr,
):
    """_mask_candidates_kernel over the columns [start, min(end, width)) only: each of the row's programs takes every
    MASK_PROGRAMS-th tile."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.minimum(tl.load(ends + row // ROW_REPEAT * stride_end), width)
    first = start // TILE
    edge = tl.load(flags + row * (nblocks + 1) + nblocks)
    for tile in range(first + tl.program_id(1), tl.cdiv(end, TILE), tl.num_programs(1)):
        cols = tile * TILE + tl.arange(0, TILE)
        valid = (cols >= start) & (cols < end)
        block = (cols - start) // BLOCK_SIZE
        keep = tl.load(flags + row * (nblocks + 1) + block, valid, other=0)
        keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
        tl.store(logits + row * stride_row + cols * stride_col, -float("inf"), valid & ~keep)


def apply_candidate_mask_to_length(logits, row_ks, row_ke, candidate_blocks, block_size, row_repeat=1):
    """apply_candidate_mask below each row's end only (RESIN_M_MASK_TO_LENGTH): every column the top-k reads gets the
    same value; columns at or past the row's end are not written."""
    rows, width = logits.shape
    if not rows or not width:
        return
    nblocks = triton.cdiv(width, block_size)
    flags = torch.empty((rows, nblocks + 1), device=logits.device, dtype=torch.uint8)
    start_stride = row_ks.stride(0) if row_ks is not None else 0
    _candidate_flags_to_length_kernel[(rows,)](
        candidate_blocks, row_ks, row_ke, flags, *candidate_blocks.stride(), start_stride, row_ke.stride(0), width,
        nblocks, block_size, candidate_blocks.shape[1], row_ks is not None, row_repeat)
    _mask_candidates_to_length_kernel[(rows, min(MASK_PROGRAMS, triton.cdiv(width, 1024)))](
        logits, row_ks, row_ke, flags, *logits.stride(), start_stride, row_ke.stride(0), width, nblocks, block_size,
        row_ks is not None, row_repeat, 1024)


def store_fp8_index_kv(k_pre, positions, cos_sin, norm_weight, norm_eps, blocks, per_page, slots, ratio):
    """Write index keys: k_pre [tokens, 128] BF16 (wk(latent)), positions [tokens] (raw token positions), slots
    [tokens] engine slots page * (128 // ratio) + entry, -1 = no key."""
    if k_pre.dtype != torch.bfloat16 or k_pre.shape[-1] != 128 or k_pre.stride(-1) != 1:
        raise ValueError("index keys must be BF16 [tokens, 128] with unit inner stride")
    if ratio not in (1, 2):
        raise ValueError("FP8 index keys take compress ratio 1 or 2")
    tokens = slots.numel()
    if not tokens:
        return
    _fp8_index_store_kernel[(tokens,)](
        k_pre, k_pre.stride(0), positions, norm_weight, norm_eps, cos_sin, cos_sin.stride(0), blocks, slots,
        HEAD_SIZE=128, ROPE_HEAD_DIM=64, COMPRESS_RATIO=ratio, TOKENS_PER_PAGE=128 // ratio,
        BLOCKS_PER_PAGE=per_page, KEYS_PER_BLOCK=FP8_INDEX_BLOCK, BLOCK_BYTES=FP8_INDEX_BLOCK_BYTES, FP8_MAX=448.0,
        num_warps=1)


def quantize_index_q(q, positions, cos_sin, weights, scale):
    """q [rows, heads, 128] BF16 (pre-RoPE), weights [rows, heads] (weights_proj output) -> FP8 q [rows, heads, 128]
    and fp32 weights * scale * q_scale [rows, heads]."""
    if q.dtype != torch.bfloat16 or q.shape[-1] != 128 or q.stride(-1) != 1:
        raise ValueError("index queries must be BF16 [rows, heads, 128] with unit inner stride")
    rows, heads, _ = q.shape
    if heads & (heads - 1):
        raise ValueError("index queries need a power-of-two head count")
    q_fp8 = torch.empty(rows, heads, 128, dtype=torch.float8_e4m3fn, device=q.device)
    weights_out = torch.empty(rows, heads, dtype=torch.float32, device=q.device)
    if rows:
        _fp8_index_q_kernel[(rows,)](q, q.stride(0), q.stride(1), positions, cos_sin, cos_sin.stride(0), weights,
                                     weights.stride(0), float(scale), q_fp8, weights_out, HEADS=heads, num_warps=4)
    return q_fp8, weights_out


def gather_fp8_index(blocks, per_page, table, rows_per_request, lengths, ratio, keys):
    """Contiguous FP8 keys [requests * keys, 128] and fp32 scales of each request's first lengths[b] keys."""
    requests = lengths.shape[0]
    k = torch.empty(requests * keys, 128, dtype=torch.float8_e4m3fn, device=table.device)
    # DeepGEMM's sm_90 TMA reads the scales in 16 B units: keep the padded tail inside the allocation.
    k_scale = torch.empty(-(-requests * keys // 4) * 4, dtype=torch.float32, device=table.device)[: requests * keys]
    tile = 64  # keys per program
    _gather_fp8_index_kernel[(requests, triton.cdiv(keys, tile))](
        blocks, table, table.stride(0), rows_per_request, lengths, k.view(torch.uint8), k_scale, keys,
        TOKENS_PER_PAGE=128 // ratio, BLOCKS_PER_PAGE=per_page, KEYS_PER_BLOCK=FP8_INDEX_BLOCK,
        BLOCK_BYTES=FP8_INDEX_BLOCK_BYTES, BLOCK_T=tile, num_warps=4)
    return k, k_scale


def select_candidate_blocks(logits, row_ks, row_ke, topk_blocks, block_size, out, row_repeat=1):
    """vLLM's select_candidate_blocks on sm_90 (no DeepSelect: full-width block scores, torch.topk). With
    RESIN_M_SOURCE_TO_LENGTH, select_candidate_blocks_to_length."""
    rows, width = logits.shape
    if not rows:
        return
    if not width:
        out.fill_(-1)
        return
    from resin_models_cuda.deepseek_v41.lane_m import flag

    if flag("source_to_length") and row_ks is None and row_repeat == 1:
        select_candidate_blocks_to_length(logits, row_ke, topk_blocks, block_size, out)
        return
    nblocks = triton.cdiv(width, block_size)
    scores = logits.new_empty((rows, nblocks))
    valid_blocks = torch.empty(rows, dtype=torch.int32, device=logits.device)
    _block_scores_kernel[(rows, 32)](
        logits, row_ks, row_ke, scores, valid_blocks, *logits.stride(),
        row_ks.stride(0) if row_ks is not None else 0, row_ke.stride(0), scores.stride(0), width, nblocks,
        block_size, row_ks is not None, row_repeat, TILE=128, FULL_WIDTH=True)
    # Keep the existing top-k tie behavior.
    top = scores.topk(min(topk_blocks, nblocks), dim=-1)
    _store_candidates_kernel[(rows, triton.cdiv(topk_blocks, 256))](
        top.values, top.indices, out, *out.stride(), top.values.shape[1], topk_blocks, 256)


def select_candidate_blocks_to_length(logits, row_ke, topk_blocks, block_size, out):
    """RESIN_M_SOURCE_TO_LENGTH (engine addition): select_candidate_blocks over each row's visible blocks only. The block
    scores are written for the blocks below the row's end (_block_scores_kernel without FULL_WIDTH: the newest block and
    NaN blocks pinned to +inf, as before), and DeepSelect (hopper.topk_indices) takes the top min(topk_blocks, blocks)
    with end = the row's valid block count: ascending block ids, -1 after them. The same set as the full-width path's
    except where block maxima tie at the k-th place (torch.topk and DeepSelect break such ties differently); the order
    within a row differs, which no consumer reads (they take the set: _candidate_flags_kernel)."""
    from resin_models_cuda.deepseek_v41.hopper import topk_indices

    rows, width = logits.shape
    nblocks = triton.cdiv(width, block_size)
    # DeepSelect requires score row stride to be a multiple of 1024 B (256 fp32 elements);
    # valid_blocks <= nblocks bounds DeepSelect so padded tail columns are never read.
    padded_blocks = triton.cdiv(max(1, nblocks), 256) * 256
    scores = logits.new_empty((rows, padded_blocks))
    valid_blocks = torch.empty(rows, dtype=torch.int32, device=logits.device)
    _block_scores_kernel[(rows, 32)](
        logits, None, row_ke, scores, valid_blocks, *logits.stride(), 0, row_ke.stride(0), scores.stride(0), width,
        nblocks, block_size, False, 1, TILE=128, FULL_WIDTH=False)
    k = min(topk_blocks, nblocks)
    out[:, :k] = topk_indices(scores, k, valid_blocks)
    if k < out.shape[1]:
        out[:, k:] = -1


def apply_candidate_mask(logits, row_ks, row_ke, candidate_blocks, block_size, row_repeat=1, *,
                         skip_empty_rows=False):
    """vLLM's apply_candidate_mask: -inf outside the causal bounds and outside the row's candidate blocks.
    skip_empty_rows (engine addition, for candidate_index's fallback): rows with no visible column are left unwritten
    instead of all -inf; a top-k bounded by the same ends reads none of their columns either way."""
    rows, width = logits.shape
    if not rows or not width:
        return
    nblocks = triton.cdiv(width, block_size)
    flags = torch.empty((rows, nblocks + 1), device=logits.device, dtype=torch.uint8)
    start_stride = row_ks.stride(0) if row_ks is not None else 0
    _candidate_flags_kernel[(rows,)](
        candidate_blocks, row_ks, flags, *candidate_blocks.stride(), start_stride, width, nblocks, block_size,
        candidate_blocks.shape[1], row_ks is not None, row_repeat, row_ke, row_ke.stride(0), skip_empty_rows)
    _mask_candidates_kernel[(rows, triton.cdiv(width, 1024))](
        logits, row_ks, row_ke, flags, *logits.stride(), start_stride, row_ke.stride(0), width, nblocks, block_size,
        row_ks is not None, row_repeat, 1024, skip_empty_rows)


# ---------------------------------------------------------------------------------------------- scoring


def _select_rows(logits, lengths, topk, candidates, candidate_out, block_size):
    """Candidate mask (consumer) or candidate selection (source), then the row top-k, as sparse_attn_indexer orders
    them."""
    from resin_models_cuda.deepseek_v41.hopper import topk_indices

    if candidates is not None:
        from resin_models_cuda.deepseek_v41.lane_m import flag

        if flag("mask_to_length"):
            apply_candidate_mask_to_length(logits, None, lengths, candidates, block_size)
        else:
            apply_candidate_mask(logits, None, lengths, candidates, block_size)
    if candidate_out is not None:
        select_candidate_blocks(logits, None, lengths, candidate_out.shape[1], block_size, candidate_out)
    return topk_indices(logits, topk, lengths)


def decode_scores(q_fp8, weights, blocks, table, lengths, schedule, width):
    """FP32 logits [rows, width] of the flattened decode/verify rows (next_n = 1); columns >= lengths[row] are not
    written."""
    import deep_gemm

    return deep_gemm.fp8_fp4_paged_mqa_logits((q_fp8[:, None], None), blocks, weights, lengths[:, None], table,
                                              schedule, width)


def decode_select(q_fp8, weights, blocks, table, lengths, schedule, width, topk, *, candidates=None,
                  candidate_out=None, block_size=8, next_n=1):
    """next_n: verify rows a sequence (consecutive rows sharing a block table). With RESIN_M_SHARED_K_LOGITS and
    next_n > 1 the logits come from shared_k_logits (each sequence's index K read once)."""
    from resin_models_cuda.deepseek_v41.lane_m import flag

    if next_n > 1 and flag("shared_k_logits"):
        from resin_models_cuda.deepseek_v41.shared_k_logits import shared_k_scores

        logits = shared_k_scores(q_fp8, weights, blocks, table, lengths, width, next_n)
    else:
        logits = decode_scores(q_fp8, weights, blocks, table, lengths, schedule, width)
    return _select_rows(logits, lengths, topk, candidates, candidate_out, block_size)


def prefill_select(q_fp8, weights, k, k_scale, starts, lengths, keys, topk, *, candidates=None, candidate_out=None,
                   block_size=8, budget_bytes=None):
    """Prefill rows against gathered keys: compressed FP32 logits [rows, width] (column j = key starts[row] + j) in
    row chunks that fit vLLM's logits budget, candidate mask/selection and the top-k per chunk. Width is padded to a
    256-column multiple so DeepSelect's 1024-byte row stride alignment always holds."""
    import deep_gemm

    rows = q_fp8.shape[0]
    width = max(256, triton.cdiv(keys, 256) * 256)
    budget = logits_budget_bytes() if budget_bytes is None else budget_bytes
    step = max(1, budget // 4 // max(1, width))
    ends = starts + lengths
    selected = []
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        logits = deep_gemm.fp8_fp4_mqa_logits((q_fp8[r0:r1], None), (k, k_scale), weights[r0:r1], starts[r0:r1],
                                              ends[r0:r1], width)
        selected.append(_select_rows(
            logits, lengths[r0:r1], topk, None if candidates is None else candidates[r0:r1],
            None if candidate_out is None else candidate_out[r0:r1], block_size))
    return selected[0] if len(selected) == 1 else torch.cat(selected)


def _tp_prefill_select(
    tp_group,
    q_fp8,
    weights,
    k,
    k_scale,
    starts,
    lengths,
    keys,
    topk,
    *,
    candidates=None,
    candidate_topk: int = 0,
    block_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shard replicated TP prefill indexer rows evenly across attn_tp ranks and all-gather compact int32 indices.
    Bit-for-bit identical to running prefill_select on all rows on every rank; ~4x faster on TP4."""
    rows = q_fp8.shape[0]
    tp_size = tp_group.size
    rank = tp_group.local_rank
    chunk_rows = (rows + tp_size - 1) // tp_size
    r_lo = min(rank * chunk_rows, rows)
    r_hi = min((rank + 1) * chunk_rows, rows)
    local_sel = torch.empty((chunk_rows, topk), dtype=torch.int32, device=q_fp8.device)
    local_cand = (
        torch.empty((chunk_rows, candidate_topk), dtype=torch.int32, device=q_fp8.device)
        if candidate_topk > 0
        else None
    )
    if r_hi > r_lo:
        n = r_hi - r_lo
        local_cand_slice = local_cand[:n] if local_cand is not None else None
        sel = prefill_select(
            q_fp8[r_lo:r_hi],
            weights[r_lo:r_hi],
            k,
            k_scale,
            starts[r_lo:r_hi],
            lengths[r_lo:r_hi],
            keys,
            topk,
            candidates=None if candidates is None else candidates[r_lo:r_hi],
            candidate_out=local_cand_slice,
            block_size=block_size,
        )
        local_sel[:n].copy_(sel)
    gathered_sel = torch.empty((chunk_rows * tp_size, topk), dtype=torch.int32, device=q_fp8.device)
    torch.distributed.all_gather_into_tensor(gathered_sel, local_sel, group=tp_group.handle)
    gathered_cand = None
    if local_cand is not None:
        full_cand = torch.empty((chunk_rows * tp_size, candidate_topk), dtype=torch.int32, device=q_fp8.device)
        torch.distributed.all_gather_into_tensor(full_cand, local_cand, group=tp_group.handle)
        gathered_cand = full_cand[:rows]
    return gathered_sel[:rows], gathered_cand


def _tp_decode_select(
    tp_group,
    q_fp8,
    weights,
    blocks,
    table,
    lengths,
    width,
    topk,
    *,
    candidates=None,
    candidate_topk: int = 0,
    block_size: int = 8,
    next_n: int = 1,
    runtime: dict,
    ratio: int,
    use_cand_idx: bool = False,
    layer: int = -1,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shard replicated TP decode sparse indexer evenly by sequence across attn_tp ranks and all-gather compact int32
    indices. Bit-for-bit identical (0 ULP) to running decode_select on all rows on every rank; ~3.5x faster on TP4
    at b=4..16 (CUDA-graph capturable)."""
    import deep_gemm

    rows = q_fp8.shape[0]
    tp_size = tp_group.size
    rank = tp_group.local_rank
    local_rows = rows // tp_size
    r_lo = rank * local_rows
    r_hi = r_lo + local_rows

    q_loc = q_fp8[r_lo:r_hi].contiguous()
    w_loc = weights[r_lo:r_hi].contiguous()
    t_loc = table[r_lo:r_hi].contiguous()
    l_loc = lengths[r_lo:r_hi].contiguous()

    # Reuse the local candidate slice tied to exact `candidates` identity so YOCO compaction never sees stale rows.
    c_loc = None
    if candidates is not None:
        cached = runtime.get("candidate_blocks_local")
        if cached is not None and cached[0] is candidates and cached[1].shape[0] == local_rows:
            c_loc = cached[1]
        else:
            c_loc = candidates[r_lo:r_hi].contiguous()
            runtime["candidate_blocks_local"] = (candidates, c_loc)

    local_cand = (
        torch.empty((local_rows, candidate_topk), dtype=torch.int32, device=q_fp8.device)
        if candidate_topk > 0
        else None
    )
    if use_cand_idx:
        local_sel = candidate_index.decode_select(
            q_loc, w_loc, blocks, t_loc, l_loc, width, topk, c_loc, block_size, runtime, layer=layer
        )
    else:
        shared = runtime.setdefault("index_metadata", {})
        sched_key = ("vllm_tp_sched", ratio, r_lo, r_hi)
        sched_loc = shared.get(sched_key)
        if sched_loc is None:
            sched_loc = deep_gemm.get_paged_mqa_logits_metadata(
                l_loc[:, None], FP8_INDEX_BLOCK, deep_gemm.get_num_sms()
            )
            shared[sched_key] = sched_loc
        local_sel = decode_select(
            q_loc, w_loc, blocks, t_loc, l_loc, sched_loc, width, topk,
            candidates=c_loc, candidate_out=local_cand, block_size=block_size, next_n=next_n,
        )

    gathered_sel = torch.empty((rows, topk), dtype=torch.int32, device=q_fp8.device)
    torch.distributed.all_gather_into_tensor(gathered_sel, local_sel.contiguous(), group=tp_group.handle)
    gathered_cand = None
    if local_cand is not None:
        gathered_cand = torch.empty((rows, candidate_topk), dtype=torch.int32, device=q_fp8.device)
        torch.distributed.all_gather_into_tensor(gathered_cand, local_cand.contiguous(), group=tp_group.handle)
        runtime["candidate_blocks_local"] = (gathered_cand, local_cand)
    return gathered_sel, gathered_cand


# ---------------------------------------------------------------------------------------------- engine entry points


def store_index_kv(indexer, latent, cache, freqs, metadata, *, prefill=False):
    """FP8 counterpart of indexer.store_index_kv (same rows, same slot mapping)."""
    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.indexer import _projection

    _check_indexer(indexer)
    blocks, per_page = cache.index_blocks(indexer.layer)
    store_fp8_index_kv(
        _projection(indexer, "wk", latent, prefill).reshape(-1, indexer.head_dim),
        metadata.positions.flatten(), _cos_sin(freqs), indexer.k_norm.weight, indexer.k_norm.eps, blocks, per_page,
        metadata.slot_mapping_store_ca[indexer.ratio].flatten(), indexer.ratio)


def _decode_metadata(cache, metadata, ratio, runtime):
    """Per-forward, per-ratio decode inputs shared by every index layer of that ratio: causal lengths, the 64-key
    block table and DeepGEMM's schedule. Kept in runtime["index_metadata"], which YOCO compaction discards."""
    import deep_gemm

    shared = runtime.setdefault("index_metadata", {})
    key = ("vllm", ratio)
    if key not in shared:
        lengths = metadata.klen[ratio].flatten().int().contiguous()
        table = fp8_block_table(metadata.block_tables, ratio, cache.geometry.index_blocks_per_page)
        schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], FP8_INDEX_BLOCK, deep_gemm.get_num_sms())
        shared[key] = lengths, table, schedule
    return shared[key]


def vllm_paged_index(indexer, hidden, query, latent, positions, capacity, cache, freqs, runtime, *, prefill=False,
                     weights=None):
    """sm_90 indexer on the FP8 index cache: same inputs and the same [*, topk] int32 output as paged_index."""
    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.indexer import _projection

    _check_indexer(indexer)
    shape = positions.shape
    metadata = runtime.get("metadata")
    if metadata is None:
        metadata = runtime["metadata"] = cache.prepare_metadata(positions)
    positions = metadata.positions
    if indexer.owns_k and indexer.layer not in runtime.get("full_index_kv_stored", ()):
        store_index_kv(indexer, latent, cache, freqs, metadata, prefill=prefill)
    raw_weights = weights if weights is not None else _projection(indexer, "weights_proj", hidden, prefill)
    q_fp8, weights = quantize_index_q(
        query.reshape(-1, indexer.local_heads, indexer.head_dim), positions.flatten(), _cos_sin(freqs),
        raw_weights.reshape(-1, indexer.local_heads),
        indexer.head_dim ** -0.5 * indexer.n_heads ** -0.5)
    source = indexer.layer == indexer.candidate_source
    consumer = indexer.candidate_source >= 0 and indexer.layer > indexer.candidate_source
    candidates = runtime.get("candidate_blocks") if consumer else None
    if consumer and candidates is None:
        raise RuntimeError("CED consumer executed before its candidate source")
    rows = q_fp8.shape[0]
    candidate_out = (torch.empty(rows, indexer.candidate_topk, dtype=torch.int32, device=q_fp8.device)
                     if source else None)
    blocks, per_page = cache.index_blocks(indexer.layer)
    if prefill:
        batch, queries = shape
        keys = capacity // indexer.ratio  # every row's causal length is <= capacity // ratio
        lengths = metadata.klen[indexer.ratio].flatten().int().contiguous()
        if keys == 0:
            selected = torch.full((rows, indexer.topk), -1, dtype=torch.int32, device=q_fp8.device)
            if candidate_out is not None:
                candidate_out.fill_(-1)
        else:
            request_lengths = lengths.view(batch, queries).amax(1).contiguous()
            k, k_scale = gather_fp8_index(blocks, per_page, metadata.block_tables, queries, request_lengths,
                                          indexer.ratio, keys)
            starts = (torch.arange(rows, device=q_fp8.device, dtype=torch.int32) // queries) * keys
            tp_group = getattr(indexer, "_tp_group", None)
            use_tp_shard = (
                tp_group is not None
                and tp_group.size > 1
                and os.environ.get("RESIN_M_TP_PREFILL_INDEXER", "0") == "1"
                and not torch.cuda.is_current_stream_capturing()
                and rows >= tp_group.size * 32
                and keys >= 4096
            )
            if consumer and candidate_index.applies(keys):
                selected = candidate_index.prefill_select(
                    q_fp8, weights, k, k_scale, starts, lengths, keys, indexer.topk, candidates, indexer.block_size,
                    blocks, metadata.block_tables, tokens_per_page=128 // indexer.ratio, blocks_per_page=per_page,
                    layer=indexer.layer)
            elif use_tp_shard:
                selected, gathered_cand = _tp_prefill_select(
                    tp_group,
                    q_fp8,
                    weights,
                    k,
                    k_scale,
                    starts,
                    lengths,
                    keys,
                    indexer.topk,
                    candidates=candidates,
                    candidate_topk=indexer.candidate_topk if source else 0,
                    block_size=indexer.block_size,
                )
                if source:
                    candidate_out = gathered_cand
            else:
                selected = prefill_select(q_fp8, weights, k, k_scale, starts, lengths, keys, indexer.topk,
                                          candidates=candidates, candidate_out=candidate_out,
                                          block_size=indexer.block_size)
    else:
        lengths, table, schedule = _decode_metadata(cache, metadata, indexer.ratio, runtime)
        # Static per graph shape; every valid length is <= capacity // ratio and later columns are masked.
        width = max(min(-(-(capacity // indexer.ratio) // 1024) * 1024, indexer.max_kv_len), indexer.topk)
        next_n = shape[-1] if len(shape) == 2 else 1
        batch_sz = shape[0] if len(shape) == 2 else rows
        tp_group = getattr(indexer, "_tp_group", None)
        use_cand_idx = bool(consumer and candidate_index.applies(capacity // indexer.ratio))
        use_tp_decode = (
            tp_group is not None
            and tp_group.size > 1
            and os.environ.get("RESIN_M_TP_DECODE_INDEXER", "0") == "1"
            and batch_sz >= tp_group.size
            and batch_sz % tp_group.size == 0
            and rows % tp_group.size == 0
        )
        if use_tp_decode:
            selected, gathered_cand = _tp_decode_select(
                tp_group,
                q_fp8,
                weights,
                blocks,
                table,
                lengths,
                width,
                indexer.topk,
                candidates=candidates,
                candidate_topk=indexer.candidate_topk if source else 0,
                block_size=indexer.block_size,
                next_n=next_n,
                runtime=runtime,
                ratio=indexer.ratio,
                use_cand_idx=use_cand_idx,
                layer=indexer.layer,
            )
            if source:
                candidate_out = gathered_cand
        elif use_cand_idx:
            selected = candidate_index.decode_select(q_fp8, weights, blocks, table, lengths, width, indexer.topk,
                                                     candidates, indexer.block_size, runtime, layer=indexer.layer)
        else:
            selected = decode_select(q_fp8, weights, blocks, table, lengths, schedule, width, indexer.topk,
                                     candidates=candidates, candidate_out=candidate_out,
                                     block_size=indexer.block_size, next_n=next_n)
    if source:
        runtime["candidate_blocks"] = candidate_out
    return selected.reshape(*shape, indexer.topk)
