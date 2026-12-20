# Adapted from vLLM v0.33.0, https://github.com/vllm-project/vllm revision
# 4ba787ec9959e566d3b587a796dff07673324da5 (tag v0.33.0; vllm/vllm-openai:v0.33.0 reports g4ba787ec9 in
# vllm/_version.py).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Sources (vllm@4ba787ec):
#   vllm/models/deepseek_v41/nvidia/flashmla.py: DeepseekV4FlashMLAAttention._forward_prefill, _get_prefill_num_heads
#   vllm/models/deepseek_v41/common/ops/cache_utils.py: _dequantize_and_gather_k_mxfp8_kernel,
#       _dequantize_and_gather_k_nvfp4_kernel, dequantize_and_gather_k_cache_triton (V4.1 record branches),
#       CombineTopkSwaIndicesKernel.kernel, combine_topk_swa_indices
#   vllm/v1/attention/backends/mla/sparse_swa.py: ComputePrefillMetadataKernel (gather_len)
# The attention kernel is FlashMLA's sm90 sparse prefill (MIT, deepseek-ai/FlashMLA). vLLM v0.33.0 compiles it from
# vllm-project/FlashMLA@e2afa5fd8c220fbd05fe03fc24c9d5e64c24641b, csrc/cuda_kernels/legacy/sm90/prefill/sparse/
# phase1.cuh. For 64 and 128 heads that file differs from deepseek-ai/FlashMLA@15f13e5 csrc/sm90/prefill/sparse/
# phase1.cuh (the image's `flash_mla_sm90` build) only in namespaces and include paths, so this port calls
# `flash_mla_sm90`. The fork's small-head kernel (8/16/32 heads, which vLLM selects under tensor parallelism) is not
# in 15f13e5; other head counts are zero-padded to 64 or 128, vLLM's own rule for every count outside (8, 16, 32).
"""vLLM's Hopper sparse-attention prefill for DeepSeek-V4.1: the default Hopper prefill path since gate batch 3
(ARC_HOPPER_ATTN_PREFILL=native selects K1's native-row prefill instead; resolved through
hopper.vllm_prefill_attention).

Per layer and prefill chunk, as vLLM v0.33.0 runs it on sm90:
  1. dequantize the layer's whole compressed history, rows [0, seq_len // ratio), to a BF16 workspace (compressed
     layers only; every layer gathers again, nothing is shared between layers or chunks);
  2. dequantize the window rows [seq_len - gather_len, seq_len) after it, gather_len = chunk length
     + min(visible prefix, window - 1);
  3. combine each query row's top-k (compressed positions) and its window positions into workspace indices, top-k
     first, -1-padded to a multiple of 128, with the per-row valid length;
  4. FlashMLA sm90 sparse prefill with attention sink and those lengths (BF16 Q and KV tiles, FP32 scores, softmax
     and accumulation, P rounded to BF16, BF16 output).

Where Resin differs from vLLM's H200 deployment:
  * KV records. On sm90 vLLM stores both caches in the V4 record (584 B: 448 FP8 + 64 BF16 RoPE dims, UE8M0 scale
    per 64) and gathers them with a CuteDSL kernel. Resin keeps the checkpoint's V4.1 records (528 B MXFP8 window,
    288 B NVFP4 compressed); vLLM reads those with the two Triton kernels ported below (its path for NVFP4, and for
    MXFP8 when CuteDSL is absent).
  * RoPE. vLLM rotates Q inside its fused KV-insert CUDA op (which also writes a fresh, head-padded Q) and applies
    the inverse RoPE inside the O-A input quantization. Here `rope_rows` does both as separate Triton kernels, with
    the same fp32 arithmetic as hopper.rope_tail.
  * Block tables. vLLM specializes the gather kernels on the block-table width (fixed per server); here it is a
    runtime argument, so a chunk's context length never enters a JIT key.
  * Window lower bound. Resin's bounded replay hides window keys below `swa_start` (attention._prefill_window_layout:
    `windows >= lower`), and swa_start can fall inside a chunk (swa_replay_mode mask) or after it (the compact mode's
    placeholder row). vLLM's combine only clamps the window to the gathered range, so the port passes swa_start to
    the combine kernel as an extra lower bound.
  * Padding rows (metadata.valid_token_mask false) get length 0, so their output is exactly zero.
"""

from __future__ import annotations

from functools import cache
import weakref

import torch
import triton
import triton.language as tl

PAGE_TOKENS = 128  # Resin's page: 128 token positions (128 // ratio compressed rows)
TOPK_ALIGNMENT = 128  # vllm cache_utils._SPARSE_PREFILL_TOPK_ALIGNMENT; the sm90 kernel needs topk % 128 == 0
V41_BYTES_PER_TOKEN = 528  # 512 e4m3 + 16 UE8M0 scales (block 32), each token's scales after its data
V41_NVFP4_BYTES_PER_TOKEN = 288  # 256 B of e2m1 pairs (even element in the low nibble) + 32 e4m3 scales (block 16)


@cache
def _flash_mla_sm90():
    """FlashMLA 15f13e5 (`flash_mla_sm90`). hopper.vllm_prefill_attention calls this when the model is prepared, so a
    missing build is reported (and the default prefill path kept) before any forward."""
    import flash_mla_sm90

    return flash_mla_sm90


# ---------------------------------------------------------------------------------------------- gather (vLLM)


@triton.jit
def _dequantize_and_gather_k_mxfp8_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    offset,
    gather_lens_ptr,
    max_blocks_per_seq,  # vLLM: tl.constexpr
    head_dim: tl.constexpr,  # 512
    scale_dim: tl.constexpr,  # 16
    quant_block: tl.constexpr,  # 32
    cache_block_size: tl.constexpr,
    block_stride: tl.constexpr,
):
    """Gather V4.1 MXFP8 rows into a bf16 workspace, dequantizing in place."""
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    if gather_lens_ptr is not None:  # noqa: SIM108
        gather_len = tl.load(gather_lens_ptr + batch_idx)
    else:
        gather_len = seq_len
    start_pos = seq_len - gather_len

    d = tl.arange(0, head_dim)
    s = tl.arange(0, scale_dim)
    for i in range(worker_id, gather_len, num_workers):
        pos = start_pos + i
        block_in_seq = pos // cache_block_size
        pos_in_block = pos % cache_block_size

        block_table_row_ptr = block_table_ptr + batch_idx * max_blocks_per_seq
        physical_block_idx = tl.load(block_table_row_ptr + block_in_seq)  # int32

        # int64: physical_block_idx * block_stride can exceed 2^31.
        cache_block_ptr = k_cache_ptr + physical_block_idx.to(tl.int64) * block_stride
        token_data_ptr = cache_block_ptr + pos_in_block * (head_dim + scale_dim)
        token_scale_ptr = token_data_ptr + head_dim

        x_uint8 = tl.load(token_data_ptr + d)
        x_fp8 = x_uint8.to(tl.float8e4nv, bitcast=True)
        tiles = tl.reshape(x_fp8.to(tl.float32), (scale_dim, quant_block))

        # UE8M0: scale = 2^(stored_value - 127).
        encoded = tl.load(token_scale_ptr + s)
        scale = tl.exp2(encoded.to(tl.float32) - 127.0)
        dequant = tl.reshape(tiles * tl.reshape(scale, (scale_dim, 1)), (head_dim,))

        output_row_ptr = out_ptr + batch_idx * out_stride0 + (offset + i) * out_stride1
        tl.store(output_row_ptr + d, dequant.to(tl.bfloat16))


@triton.jit
def _dequantize_and_gather_k_nvfp4_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    offset,
    gather_lens_ptr,
    max_blocks_per_seq,  # vLLM: tl.constexpr
    head_dim: tl.constexpr,  # 512
    scale_dim: tl.constexpr,  # 32
    quant_block: tl.constexpr,  # 16
    cache_block_size: tl.constexpr,
    block_stride: tl.constexpr,
):
    """Gather and dequantize V4.1 NVFP4 rows into a bf16 workspace."""
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    if gather_lens_ptr is not None:  # noqa: SIM108
        gather_len = tl.load(gather_lens_ptr + batch_idx)
    else:
        gather_len = seq_len
    start_pos = seq_len - gather_len

    packed_bytes: tl.constexpr = head_dim // 2
    d = tl.arange(0, head_dim)
    for i in range(worker_id, gather_len, num_workers):
        pos = start_pos + i
        block_in_seq = pos // cache_block_size
        pos_in_block = pos % cache_block_size

        physical_block_idx = tl.load(
            block_table_ptr + batch_idx * max_blocks_per_seq + block_in_seq
        )
        page = k_cache_ptr + physical_block_idx.to(tl.int64) * block_stride
        token_ptr = page + pos_in_block * (packed_bytes + scale_dim)

        packed = tl.load(token_ptr + tl.arange(0, packed_bytes))
        # Even element in the low nibble, odd in the high nibble.
        codes = tl.interleave((packed & 0xF).to(tl.int32), (packed >> 4).to(tl.int32))
        # e2m1 magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
        mag_code = codes & 7
        e = (mag_code >> 1).to(tl.float32)
        m = (mag_code & 1).to(tl.float32)
        mag = tl.where(mag_code < 2, m * 0.5, (1.0 + m * 0.5) * tl.exp2(e - 1.0))
        vals = tl.where(codes >= 8, -mag, mag)

        sf = tl.load(token_ptr + packed_bytes + tl.arange(0, scale_dim))
        scale = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        tiles = tl.reshape(vals, (scale_dim, quant_block))
        dequant = tl.reshape(tiles * tl.reshape(scale, (scale_dim, 1)), (head_dim,))

        output_row_ptr = out_ptr + batch_idx * out_stride0 + (offset + i) * out_stride1
        tl.store(output_row_ptr + d, dequant.to(tl.bfloat16))


def dequantize_and_gather_k_cache(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset):
    """vLLM's dequantize_and_gather_k_cache_triton for the V4.1 records, read off k_cache.shape[-1].

    out [num_reqs, M, 512] bf16; k_cache [pages, block_size, 1, record] uint8 (any page stride); seq_lens [num_reqs]
    and gather_lens [num_reqs] | None int32 on the device; block_table [num_reqs, width] int32. Request r's rows
    [seq_len - gather_len, seq_len) land at out[r, offset:offset + gather_len] (gather_len = seq_len when None)."""
    num_reqs = seq_lens.shape[0]
    args = (out, out.stride(0), out.stride(1), k_cache, seq_lens, block_table, offset, gather_lens,
            block_table.shape[-1])
    if k_cache.shape[-1] == V41_NVFP4_BYTES_PER_TOKEN:
        # Keep short gathers unchanged; cap total workers for multi-request chunks.
        num_workers = min(max(128, 2048 // max(1, num_reqs)), max(128, out.shape[1] - offset))
        _dequantize_and_gather_k_nvfp4_kernel[(num_reqs, num_workers)](
            *args, head_dim=512, scale_dim=32, quant_block=16, cache_block_size=block_size,
            block_stride=k_cache.stride(0))
    elif k_cache.shape[-1] == V41_BYTES_PER_TOKEN:
        _dequantize_and_gather_k_mxfp8_kernel[(num_reqs, 128)](
            *args, head_dim=512, scale_dim=16, quant_block=32, cache_block_size=block_size,
            block_stride=k_cache.stride(0))
    else:
        raise ValueError(f"unsupported KV record width {k_cache.shape[-1]}")


# ---------------------------------------------------------------------------------------------- indices (vLLM)


@triton.jit(do_not_specialize=["combined_indices_stride", "topk_indices_stride", "M", "N", "swa_lower"])
def _combine_topk_swa_indices_kernel(
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    valid_rows_ptr,
    M,
    N,
    swa_lower,  # Resin: no window key below this position (swa_start); not in vLLM
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    COMBINED_TOPK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    # query_start_loc is a global tensor; rebase to chunk-local offsets
    # by subtracting the chunk's starting value.
    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + batch_idx) - base
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1) - base
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    gather_len = tl.load(gather_lens_ptr + batch_idx)
    start_pos = seq_len - query_len
    # The SWA portion of the gathered buffer starts from position
    # (seq_len - gather_len), not position 0.
    gather_start = seq_len - gather_len

    for token_idx in range(query_start + worker_id, query_end, num_workers):
        # topk_len is fully determined by the query token's absolute position:
        # the indexer emits min((pos + 1) // compress_ratio, topk_tokens)
        # valid entries. Caller passes TOP_K=0 for SWA-only layers.
        token_idx_in_query = token_idx - query_start
        pos = start_pos + token_idx_in_query
        if COMPRESS_RATIO > 0:
            topk_len = tl.maximum(tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K), 0)
        else:
            topk_len = 0
        swa_start = tl.maximum(pos - (WINDOW_SIZE - 1), 0)
        # gather_len already excludes context below the request's replay
        # start (SWA bounded replay), so the window cannot start before
        # the gathered buffer does.
        swa_start = tl.maximum(swa_start, gather_start)
        swa_start = tl.maximum(swa_start, swa_lower)
        swa_len = tl.maximum(pos - swa_start + 1, 0)

        offset = tl.arange(0, PADDED_TOP_K)
        mask = offset < topk_len
        topk_indices = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + offset,
            mask=mask,
        )
        # A failed (-1) or out-of-pool candidate stays -1.
        valid = (topk_indices >= 0) & (topk_indices < N)
        tl.store(
            combined_indices_ptr + token_idx * combined_indices_stride + offset,
            tl.where(valid, topk_indices + M * batch_idx, -1),
            mask=mask,
        )
        # Window positions [swa_start, pos] sit at N + (position - gather_start).
        swa_offset = tl.arange(0, WINDOW_SIZE)
        tl.store(
            combined_indices_ptr + token_idx * combined_indices_stride + topk_len + swa_offset,
            M * batch_idx + N + swa_start + swa_offset - gather_start,
            mask=swa_offset < swa_len,
        )

        combined_len = topk_len + swa_len
        # Fill the unused tail [combined_len, COMBINED_TOPK) with -1 in-kernel (avoids a separate torch.full launch).
        fill_offs = tl.arange(0, 128)
        for base_c in range(0, COMBINED_TOPK, 128):
            c = base_c + fill_offs
            tl.store(
                combined_indices_ptr + token_idx * combined_indices_stride + c,
                -1,
                mask=(c >= combined_len) & (c < COMBINED_TOPK),
            )
        if HAS_VALID:
            is_valid = tl.load(valid_rows_ptr + token_idx) != 0
            combined_len = tl.where(is_valid, combined_len, 0)
        tl.store(combined_lens_ptr + token_idx, combined_len)


def combine_topk_swa_indices(topk_indices, query_start_loc, seq_lens, gather_lens, window_size, compress_ratio, topk,
                             M, N, swa_lower=0, valid_rows=None):
    """vLLM's combine_topk_swa_indices: -> (indices [rows, round_up(topk + window, 128)] int32, lengths [rows]).
    swa_lower (Resin's swa_start) drops window positions below it; valid_rows (optional bool [rows]) zeroes length."""
    num_tokens = topk_indices.shape[0]
    combined_topk = (topk + window_size + TOPK_ALIGNMENT - 1) // TOPK_ALIGNMENT * TOPK_ALIGNMENT
    combined_indices = torch.empty((num_tokens, combined_topk), dtype=torch.int32, device=topk_indices.device)
    combined_lens = torch.empty(num_tokens, dtype=torch.int32, device=topk_indices.device)
    has_valid = valid_rows is not None
    valid_ptr = valid_rows.contiguous().view(torch.uint8) if has_valid else combined_lens
    _combine_topk_swa_indices_kernel[(seq_lens.shape[0], 256)](
        combined_indices, combined_indices.stride(0), combined_lens, topk_indices, topk_indices.stride(0),
        query_start_loc, seq_lens, gather_lens, valid_ptr, M, N, swa_lower, TOP_K=topk, COMPRESS_RATIO=compress_ratio,
        WINDOW_SIZE=window_size, PADDED_TOP_K=triton.next_power_of_2(topk_indices.shape[-1]),
        COMBINED_TOPK=combined_topk, HAS_VALID=has_valid)
    return combined_indices, combined_lens


# ---------------------------------------------------------------------------------------------- RoPE (Resin)


@triton.jit
def _rope_rows_kernel(x_ptr, x_s0, x_s1, out_ptr, o_s0, o_s1, pos_ptr, cs_ptr, cs_s0, heads,
                      DIM: tl.constexpr, ROPE: tl.constexpr, BLOCK_H: tl.constexpr, COPY_NOPE: tl.constexpr,
                      INVERSE: tl.constexpr):
    """Non-NeoX RoPE on the last ROPE dims (pairs 2j, 2j + 1), fp32 math rounded to the output dtype. One program
    per (row, BLOCK_H heads); COPY_NOPE also copies the first DIM - ROPE dims (out-of-place use)."""
    row = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = h[:, None] < heads
    pos = tl.load(pos_ptr + row).to(tl.int64)
    j = tl.arange(0, ROPE // 2)
    cos = tl.load(cs_ptr + pos * cs_s0 + j)[None, :]
    sin = tl.load(cs_ptr + pos * cs_s0 + ROPE // 2 + j)[None, :]
    if INVERSE:
        sin = -sin
    src = x_ptr + row.to(tl.int64) * x_s0 + h[:, None].to(tl.int64) * x_s1
    dst = out_ptr + row.to(tl.int64) * o_s0 + h[:, None].to(tl.int64) * o_s1
    even = DIM - ROPE + 2 * j[None, :]
    x0 = tl.load(src + even, mask=hmask).to(tl.float32)
    x1 = tl.load(src + even + 1, mask=hmask).to(tl.float32)
    tl.store(dst + even, (x0 * cos - x1 * sin).to(out_ptr.dtype.element_ty), mask=hmask)
    tl.store(dst + even + 1, (x0 * sin + x1 * cos).to(out_ptr.dtype.element_ty), mask=hmask)
    if COPY_NOPE:
        c = tl.arange(0, DIM)[None, :]
        keep = hmask & (c < DIM - ROPE)
        tl.store(dst + c, tl.load(src + c, mask=keep), mask=keep)


def rope_rows(x, positions, cos_sin, *, out=None, inverse=False):
    """x [rows, heads, dim]: RoPE (or its inverse) on x[..., -64:] at positions [rows]; cos_sin [P, 64] fp32 holds
    (cos | sin) halves (attention._cos_sin). out=None rotates in place; otherwise out receives the whole rotated x."""
    rows, heads, dim = x.shape
    target = x if out is None else out
    if not rows:
        return target
    block_h = 16
    _rope_rows_kernel[(rows, triton.cdiv(heads, block_h))](
        x, x.stride(0), x.stride(1), target, target.stride(0), target.stride(1), positions, cos_sin,
        cos_sin.stride(0), heads, DIM=dim, ROPE=cos_sin.shape[-1], BLOCK_H=block_h, COPY_NOPE=out is not None,
        INVERSE=inverse, num_warps=4)
    return target


# ---------------------------------------------------------------------------------------------- attention


def prefill_num_heads(heads: int) -> int:
    """Heads per FlashMLA call: vLLM pads to 64 / 128 outside sm90's small-head counts (8, 16, 32); 15f13e5 has no
    small-head kernel, so those are padded too."""
    if heads > 128:
        raise ValueError(f"FlashMLA sparse prefill supports at most 128 heads, got {heads}")
    return 64 if heads <= 64 else 128


def sparse_prefill_attention(query, positions, cos_sin, attn_sink, softmax_scale, *, window_cache, window_table,
                             seq_len, gather_len, window_size, compressed_cache=None, compressed_table=None,
                             compressed_len=0, ratio=0, topk_indices=None, valid_rows=None, swa_lower=0,
                             step=None):
    """One layer of one sequence's prefill chunk, vLLM's way (module docstring). query [rows, heads, 512] BF16 before
    RoPE for the positions [seq_len - rows, seq_len); window_table [1, w] / compressed_table [1, c] int32 page ids
    (logical page b holds positions [b * 128, (b + 1) * 128), i.e. compressed rows [b * 128 // ratio, ...));
    topk_indices [rows, topk] int32 compressed positions (-1 = none); window keys below swa_lower are hidden
    (Resin's swa_start). seq_lens etc. are host ints; their device
    copies come from `step` (built once per chunk by chunk_tensors). Returns BF16 [rows, heads, 512] after the
    inverse RoPE."""
    rows = query.shape[0]
    step = step or chunk_tensors(query.device, rows, seq_len, gather_len, {ratio: compressed_len} if ratio else {})
    kv = gather_workspace(window_cache, window_table, gather_len, compressed_cache, compressed_table, compressed_len,
                          ratio, step)
    return attend(query, positions, cos_sin, attn_sink, softmax_scale, kv, window_size=window_size,
                  compressed_len=compressed_len, ratio=ratio, topk_indices=topk_indices, valid_rows=valid_rows,
                  swa_lower=swa_lower, step=step)


def gather_workspace(window_cache, window_table, gather_len, compressed_cache, compressed_table, compressed_len,
                     ratio, step):
    """Steps 1-2: the BF16 workspace [1, compressed_len + gather_len, 512] (compressed history, then the window)."""
    kv = torch.empty(1, compressed_len + gather_len, 512, dtype=torch.bfloat16, device=window_table.device)
    if ratio:
        dequantize_and_gather_k_cache(kv, compressed_cache, step["compressed_lens"][ratio], None, compressed_table,
                                      PAGE_TOKENS // ratio, 0)
    dequantize_and_gather_k_cache(kv, window_cache, step["seq_lens"], step["gather_lens"], window_table,
                                  PAGE_TOKENS, compressed_len)
    return kv


_PADDED_Q_CACHE: dict[tuple[torch.device, torch.dtype, int, int, int], torch.Tensor] = {}
_PADDED_SINK_CACHE: dict[tuple[int, int], tuple[weakref.ref[torch.Tensor], int, torch.Tensor]] = {}
_CHUNK_DEV_CACHE: dict[torch.device, torch.Tensor] = {}
_CHUNK_HOST_POOL: dict[torch.device, tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.cuda.Event]]]] = {}
_NO_TOPK_CACHE: dict[torch.device, torch.Tensor] = {}
_PAGE_STARTS_CACHE: dict[torch.device, torch.Tensor] = {}
_PAGE_TABLE_CACHE: dict[tuple[torch.device, object], torch.Tensor] = {}


def clear_prefill_caches() -> None:
    """Release reusable prefill attention workspaces and cached metadata buffers."""
    _PADDED_Q_CACHE.clear()
    _PADDED_SINK_CACHE.clear()
    _CHUNK_DEV_CACHE.clear()
    _CHUNK_HOST_POOL.clear()
    _NO_TOPK_CACHE.clear()
    _PAGE_STARTS_CACHE.clear()
    _PAGE_TABLE_CACHE.clear()


def _padded_q_buffer(rows: int, padded: int, heads: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Reusable [cap, padded, dim] buffer whose tail [:, heads:] stays zeroed permanently."""
    key = (device, dtype, padded, heads, dim)
    buf = _PADDED_Q_CACHE.get(key)
    if buf is None or buf.shape[0] < rows:
        with torch.inference_mode(False):
            buf = torch.zeros(rows, padded, dim, dtype=dtype, device=device)
        _PADDED_Q_CACHE[key] = buf
    return buf[:rows]


def _padded_sink(attn_sink: torch.Tensor, padded: int) -> torch.Tensor:
    """Cache the FP32 contiguous head-padded sink tensor per live parameter version."""
    if attn_sink.is_inference():
        sink = attn_sink.float()
        if padded != attn_sink.shape[0]:
            sink = torch.nn.functional.pad(sink, (0, padded - attn_sink.shape[0]))
        return sink.contiguous()
    key = (attn_sink.data_ptr(), padded)
    entry = _PADDED_SINK_CACHE.get(key)
    if entry is not None:
        ref, version, cached = entry
        if ref() is attn_sink and version == attn_sink._version:
            return cached
    sink = attn_sink.float()
    if padded != attn_sink.shape[0]:
        sink = torch.nn.functional.pad(sink, (0, padded - attn_sink.shape[0]))
    sink = sink.contiguous()
    for dead in [k for k, v in _PADDED_SINK_CACHE.items() if v[0]() is None]:
        del _PADDED_SINK_CACHE[dead]
    _PADDED_SINK_CACHE[key] = (weakref.ref(attn_sink), attn_sink._version, sink)
    return sink


def attend(query, positions, cos_sin, attn_sink, softmax_scale, kv, *, window_size, compressed_len, ratio,
           topk_indices, valid_rows, step, swa_lower=0, out_buf=None):
    """Steps 3-4 on a gathered workspace, with Q-RoPE before and the inverse RoPE after."""
    rows, heads, dim = query.shape
    m = kv.shape[1]
    topk = topk_indices.shape[-1] if ratio else 0
    if not ratio:  # vLLM passes the indexer's buffer with TOP_K = 0; it is never read
        topk_indices = step["no_topk"]
    indices, lengths = combine_topk_swa_indices(topk_indices, step["query_start_loc"], step["seq_lens"],
                                                step["gather_lens"], window_size, ratio, topk, m, compressed_len,
                                                swa_lower, valid_rows=valid_rows)
    padded = prefill_num_heads(heads)
    sink = _padded_sink(attn_sink, padded)
    if padded != heads:
        q = _padded_q_buffer(rows, padded, heads, dim, query.device, query.dtype)
        rope_rows(query, positions, cos_sin, out=q[:, :heads])
    else:
        q = query.new_empty(rows, padded, dim)
        rope_rows(query, positions, cos_sin, out=q)
    out, _, _ = _flash_mla_sm90().flash_mla_sparse_fwd(q, kv.view(-1, 1, dim), indices.unsqueeze(1), softmax_scale,
                                                       512, sink, lengths)
    out = out[:, :heads]
    if out_buf is not None:
        target = out_buf[:rows].view(rows, heads, dim)
        return rope_rows(out, positions, cos_sin, out=target, inverse=True)
    if not out.is_contiguous():
        target = out.new_empty(rows, heads, dim)
        return rope_rows(out, positions, cos_sin, out=target, inverse=True)
    return rope_rows(out, positions, cos_sin, inverse=True)


def chunk_tensors(device, rows, seq_len, gather_len, compressed_lens):
    """The small per-chunk device tensors vLLM keeps in its prefill metadata, shared by every layer of the chunk."""
    def full(value):
        return torch.full((1,), value, dtype=torch.int32, device=device)

    return {"seq_lens": full(seq_len), "gather_lens": full(gather_len),
            "query_start_loc": torch.arange(2, dtype=torch.int32, device=device) * rows,
            "compressed_lens": {r: full(n) for r, n in compressed_lens.items()},
            "no_topk": torch.full((rows, 1), -1, dtype=torch.int32, device=device)}


def _cached_chunk_tensors(device, rows, seq_len, gather_len, compressed_lens):
    """Pre-allocated per-device chunk metadata updated in a single H2D copy (zero per-chunk allocations).

    Pinned host staging buffers are recycled only after their H2D copy event completes, preventing
    CPU overwrite races across YOCO compaction or back-to-back prefill chunks.
    """
    ratios = tuple(sorted(compressed_lens.items()))
    needed = 4 + len(ratios)
    dev = _CHUNK_DEV_CACHE.get(device)
    if dev is None or dev.numel() < needed:
        with torch.inference_mode(False):
            dev = torch.zeros(max(16, needed), dtype=torch.int32, device=device)
        _CHUNK_DEV_CACHE[device] = dev

    if device.type == "cuda":
        available, pending = _CHUNK_HOST_POOL.setdefault(device, ([], []))
        still_pending = []
        for buf, ev in pending:
            if ev.query():
                available.append(buf)
            else:
                still_pending.append((buf, ev))
        pending[:] = still_pending
        host = next((b for b in available if b.numel() >= needed), None)
        if host is not None:
            available.remove(host)
        else:
            with torch.inference_mode(False):
                host = torch.zeros(max(16, needed), dtype=torch.int32, device="cpu", pin_memory=True)
    else:
        with torch.inference_mode(False):
            host = torch.zeros(max(16, needed), dtype=torch.int32, device="cpu")

    host[0] = seq_len
    host[1] = gather_len
    host[2] = 0
    host[3] = rows
    for idx, (_, count) in enumerate(ratios):
        host[4 + idx] = count
    dev[:needed].copy_(host[:needed], non_blocking=(device.type == "cuda"))
    if device.type == "cuda":
        ev = torch.cuda.Event()
        ev.record()
        _CHUNK_HOST_POOL[device][1].append((host, ev))

    no_topk = _NO_TOPK_CACHE.get(device)
    if no_topk is None or no_topk.shape[0] < rows:
        cap = max(rows, 8192)
        with torch.inference_mode(False):
            no_topk = torch.full((cap, 1), -1, dtype=torch.int32, device=device)
        _NO_TOPK_CACHE[device] = no_topk

    return {
        "seq_lens": dev[0:1],
        "gather_lens": dev[1:2],
        "query_start_loc": dev[2:4],
        "compressed_lens": {r: dev[4 + idx : 5 + idx] for idx, (r, _) in enumerate(ratios)},
        "no_topk": no_topk[:rows],
    }


def _page_starts(device: torch.device, end: int) -> torch.Tensor:
    buf = _PAGE_STARTS_CACHE.get(device)
    if buf is None or buf.shape[0] < end:
        cap = max(end, 1024)
        with torch.inference_mode(False):
            buf = torch.arange(cap, dtype=torch.int64, device=device) * PAGE_TOKENS
        _PAGE_STARTS_CACHE[device] = buf
    return buf


def _page_table(rows_of, first, end, tokens_per_page, device, *, cache_key=None):
    """vLLM-style block table [1, end] int32 for logical pages [first, end): rows_of(token positions [1, n]) gives
    Resin's cache rows; a page's first row divided by its row count is the page id. Pages below `first` stay 0
    (never read)."""
    width = max(end, 1)
    if cache_key is not None:
        key = (device, cache_key)
        buf = _PAGE_TABLE_CACHE.get(key)
        if buf is None or buf.shape[1] < width:
            cap = max(width, 1024)
            with torch.inference_mode(False):
                buf = torch.zeros(1, cap, dtype=torch.int32, device=device)
            _PAGE_TABLE_CACHE[key] = buf
        table = buf[:, :width]
        if first > 0:
            table[0, :first].zero_()
        if end > first:
            starts = _page_starts(device, end)[first:end][None]
            table[0, first:end] = torch.div(rows_of(starts).flatten(), tokens_per_page, rounding_mode="floor").int()
        elif width == 1:
            table[0, 0] = 0
        return table
    table = torch.zeros(1, width, dtype=torch.int32, device=device)
    if end > first:
        starts = torch.arange(first, end, device=device)[None] * PAGE_TOKENS
        table[0, first:end] = torch.div(rows_of(starts).flatten(), tokens_per_page, rounding_mode="floor").int()
    return table


def _chunk_layout(attention, cache, metadata, capacity, runtime):
    """Per-chunk state shared by every layer: lengths, the window page table and one compressed page table per ratio
    (vLLM's block tables), built from Resin's cache-row maps."""
    layout = runtime.setdefault("prefill_layout", {})
    if "vllm" not in layout:
        positions = metadata.positions
        if positions.shape[0] != 1:
            raise ValueError("vLLM-style prefill expects one sequence per chunk")
        device = positions.device
        rows, seq_len = positions.shape[1], capacity
        # vLLM's ComputePrefillMetadataKernel; Resin's swa_start plays vLLM's replay_start.
        swa_lower = runtime.get("swa_start", 0)
        visible_prefix = max(seq_len - rows - swa_lower, 0)
        gather_len = rows + min(visible_prefix, attention.window_size - 1)
        window_table = _page_table(cache.window_rows, (seq_len - gather_len) // PAGE_TOKENS,
                                   -(-seq_len // PAGE_TOKENS), PAGE_TOKENS, device, cache_key="window")
        # The row map depends only on the ratio; any layer that reads compressed KV at that ratio can supply it.
        owners = {}
        for layer, (offset, ratio) in enumerate(zip(cache.geometry.compressed_offsets, cache.geometry.ratios)):
            if ratio and offset is not None:
                owners.setdefault(ratio, layer)
        compressed = {}
        for ratio, layer in owners.items():
            n = seq_len // ratio
            per_page = PAGE_TOKENS // ratio
            rows_of = lambda starts, layer=layer, ratio=ratio: cache.compressed_rows(layer, ratio, starts)  # noqa: E731
            compressed[ratio] = (
                n,
                _page_table(rows_of, 0, -(-n // per_page), per_page, device, cache_key=("compressed", ratio)),
            )
        layout["vllm"] = {
            "seq_len": seq_len, "gather_len": gather_len, "swa_lower": swa_lower, "window_table": window_table,
            "compressed": compressed,
            "valid": metadata.valid_token_mask.reshape(-1),
            "step": _cached_chunk_tensors(positions.device, rows, seq_len, gather_len,
                                          {r: n for r, (n, _) in compressed.items()}),
        }
    return layout["vllm"]


def prefill_attention(attention, query, cache, metadata, capacity, runtime):
    """Resin's Attention.forward prefill on vLLM's path; returns the 1-tuple hopper_fused_attention returns
    (BF16 [rows, groups, heads // groups * 512])."""
    import os

    lay = _chunk_layout(attention, cache, metadata, capacity, runtime)
    heads, dim = attention.n_local_heads, attention.head_dim
    q = query.reshape(-1, heads, dim)
    rows = q.shape[0]
    ratio = attention.ratio
    compressed_len, compressed_table, compressed_cache, topk = 0, None, None, None
    if ratio:
        compressed_len, compressed_table = lay["compressed"][ratio]
        compressed_cache = cache.compressed_cache(attention.layer_id)
        topk = runtime["indices"].reshape(rows, -1).int()
    raw_out_buf = runtime.get("prefill_attn_out_buf")
    out_buf = (
        raw_out_buf
        if raw_out_buf is not None
        and raw_out_buf.shape[0] >= rows
        and raw_out_buf.dtype == q.dtype
        and raw_out_buf.device == q.device
        else None
    )
    # RESIN_M_PREFILL_KV_CACHE=1: layers sharing a YOCO compressed KV source (`owner`) reuse one
    # dequantized compressed prefix buffer and only overwrite the trailing window slice per layer.
    if ratio and os.environ.get("RESIN_M_PREFILL_KV_CACHE", "0") == "1":
        owner = cache.geometry.compressed_offsets[attention.layer_id]
        shared_bufs = runtime.setdefault("vllm_prefill_kv_bufs", {})
        kv = shared_bufs.get(owner)
        step = lay["step"]
        if kv is None:
            kv = torch.empty(1, compressed_len + lay["gather_len"], 512, dtype=torch.bfloat16, device=q.device)
            dequantize_and_gather_k_cache(kv, compressed_cache, step["compressed_lens"][ratio], None,
                                          compressed_table, PAGE_TOKENS // ratio, 0)
            shared_bufs[owner] = kv
        dequantize_and_gather_k_cache(kv, cache.window_cache(attention.layer_id), step["seq_lens"],
                                      step["gather_lens"], lay["window_table"], PAGE_TOKENS, compressed_len)
        out = attend(q, metadata.positions.reshape(-1), attention.cos_sin, attention.attn_sink,
                     attention.softmax_scale, kv, window_size=attention.window_size, compressed_len=compressed_len,
                     ratio=ratio, topk_indices=topk, valid_rows=lay["valid"], swa_lower=lay["swa_lower"], step=step,
                     out_buf=out_buf)
    else:
        kv = gather_workspace(cache.window_cache(attention.layer_id), lay["window_table"], lay["gather_len"],
                              compressed_cache, compressed_table, compressed_len, ratio, lay["step"])
        out = attend(q, metadata.positions.reshape(-1), attention.cos_sin, attention.attn_sink,
                     attention.softmax_scale, kv, window_size=attention.window_size, compressed_len=compressed_len,
                     ratio=ratio, topk_indices=topk, valid_rows=lay["valid"], swa_lower=lay["swa_lower"],
                     step=lay["step"], out_buf=out_buf)
    groups = attention.n_local_groups
    return (out.reshape(rows, groups, heads // groups * dim),)
