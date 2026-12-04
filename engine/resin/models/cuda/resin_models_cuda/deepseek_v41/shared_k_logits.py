"""RESIN_M_SHARED_K_LOGITS: the FP8 indexer's decode logits with each sequence's index K read once for all its verify
rows.

DeepGEMM's sm_90 paged MQA logits kernel takes next_n = 1 here (vllm_indexer.decode_scores flattens a sequence's
next_n verify rows into rows of their own, as vLLM does for next_n = 6 on sm_90), so each of the next_n rows reads the
sequence's whole index K: B-1 rank 0 measured 500 us per call at 192 rows at 100k context. This kernel runs one program
per (sequence, key split): it keeps the sequence's FP8 queries [next_n x 64 heads, 128] and head weights resident,
loads each 64-key block of the sequence once (its 64 x 128 FP8 values and 64 FP32 scales, cache.fp8_index_blocks),
and for each row group (at most 4 rows, a power of two: 6 = 4 + 2) computes

    logits[row, key] = sum over heads of weights[row, head] * relu(q[row, head] . k[key]) * scale[key]

the same quantity as DeepGEMM's kernel (FP8 products, FP32 accumulation), in a different order of the head sum, so
the logits are not bit-identical to it (selections can differ at near ties; a setting using it has its own gate).
Columns at or past a row's length are not written, as with DeepGEMM. The rows of a sequence are consecutive and share
its block table (the decode metadata's flattened rows); the table row of the sequence's first row is read.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from resin_models_cuda.deepseek_v41.cache import FP8_INDEX_BLOCK, FP8_INDEX_BLOCK_BYTES

HEADS, DIM = 64, 128
MAX_NEXT_N = 8


def row_groups(next_n: int) -> tuple[int, int, int]:
    """Row groups of at most 4 rows, each a power of two, covering next_n rows: 6 -> (4, 2, 0), 7 -> (4, 2, 1)."""
    if not 1 <= next_n <= MAX_NEXT_N:
        raise ValueError(f"next_n must be in [1, {MAX_NEXT_N}], got {next_n}")
    groups, left = [], next_n
    while left:
        g = min(4, 1 << (left.bit_length() - 1))
        groups.append(g)
        left -= g
    if len(groups) > 3:
        raise ValueError(f"next_n {next_n} needs more than three row groups")
    return tuple(groups + [0] * (3 - len(groups)))


@triton.jit
def _group(q, w, k, scale, lens, out_ptr, out_stride, row0, cols, ROWS: tl.constexpr, HEADS: tl.constexpr,
           BLOCK: tl.constexpr):
    s = tl.dot(q, tl.trans(k))  # [ROWS * HEADS, BLOCK]: FP8 products, FP32 accumulation
    s = tl.maximum(s, 0.0) * scale[None, :]
    s = tl.reshape(s, (ROWS, HEADS, BLOCK)) * tl.reshape(w, (ROWS, HEADS, 1))
    logits = tl.sum(s, axis=1)
    rows = row0 + tl.arange(0, ROWS)
    tl.store(out_ptr + rows.to(tl.int64)[:, None] * out_stride + cols[None, :], logits,
             mask=cols[None, :] < lens[:, None])


@triton.jit
def _shared_k_logits_kernel(q_ptr, w_ptr, kv8_ptr, kvs_ptr, table_ptr, table_stride, lengths_ptr, out_ptr, out_stride,
                            NEXT_N: tl.constexpr, NEXT_P2: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
                            BLOCK: tl.constexpr, BLOCK_BYTES: tl.constexpr, G0: tl.constexpr, G1: tl.constexpr,
                            G2: tl.constexpr):
    seq = tl.program_id(0)
    part = tl.program_id(1)
    parts = tl.num_programs(1)
    r0 = seq * NEXT_N
    lane = tl.arange(0, NEXT_P2)
    lens = tl.load(lengths_ptr + r0 + lane, mask=lane < NEXT_N, other=0)
    tiles = tl.cdiv(tl.max(lens, 0), BLOCK)
    d = tl.arange(0, DIM)
    m0 = tl.arange(0, G0 * HEADS)
    q0 = tl.load(q_ptr + (r0 * HEADS + m0).to(tl.int64)[:, None] * DIM + d[None, :])
    w0 = tl.load(w_ptr + r0 * HEADS + m0)
    lens0 = tl.load(lengths_ptr + r0 + tl.arange(0, G0))
    if G1 > 0:
        m1 = tl.arange(0, G1 * HEADS)
        q1 = tl.load(q_ptr + ((r0 + G0) * HEADS + m1).to(tl.int64)[:, None] * DIM + d[None, :])
        w1 = tl.load(w_ptr + (r0 + G0) * HEADS + m1)
        lens1 = tl.load(lengths_ptr + r0 + G0 + tl.arange(0, G1))
    if G2 > 0:
        m2 = tl.arange(0, G2 * HEADS)
        q2 = tl.load(q_ptr + ((r0 + G0 + G1) * HEADS + m2).to(tl.int64)[:, None] * DIM + d[None, :])
        w2 = tl.load(w_ptr + (r0 + G0 + G1) * HEADS + m2)
        lens2 = tl.load(lengths_ptr + r0 + G0 + G1 + tl.arange(0, G2))
    key = tl.arange(0, BLOCK)
    table_row = table_ptr + r0.to(tl.int64) * table_stride
    for t in range(part, tiles, parts):
        block = tl.load(table_row + t).to(tl.int64)
        k = tl.load(kv8_ptr + block * BLOCK_BYTES + key[:, None] * DIM + d[None, :])
        scale = tl.load(kvs_ptr + block * (BLOCK_BYTES // 4) + BLOCK * DIM // 4 + key)
        cols = t * BLOCK + key
        _group(q0, w0, k, scale, lens0, out_ptr, out_stride, r0, cols, G0, HEADS, BLOCK)
        if G1 > 0:
            _group(q1, w1, k, scale, lens1, out_ptr, out_stride, r0 + G0, cols, G1, HEADS, BLOCK)
        if G2 > 0:
            _group(q2, w2, k, scale, lens2, out_ptr, out_stride, r0 + G0 + G1, cols, G2, HEADS, BLOCK)


def splits(sequences: int, num_sms: int) -> int:
    """Key splits per sequence: pack clean full-SM waves (zero tiny tail wave)."""
    seq = max(1, sequences)
    if seq == 1:
        return min(128, num_sms)
    # Aim for 1 clean wave (<= num_sms CTAs) for high occupancy without tail wave quantization.
    per_wave = num_sms // seq
    if per_wave >= 4:
        return min(64, per_wave)
    return max(1, min(64, (2 * num_sms) // seq))


def shared_k_scores(q_fp8: torch.Tensor, weights: torch.Tensor, blocks: torch.Tensor, table: torch.Tensor,
                    lengths: torch.Tensor, width: int, next_n: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 logits [rows, width] of decode/verify rows, `next_n` consecutive rows a sequence (same table row);
    columns >= lengths[row] are not written. q_fp8 [rows, 64, 128] FP8 e4m3, weights [rows, 64] FP32 (the folded
    head weights of vllm_indexer.quantize_index_q), blocks: cache.fp8_index_blocks's view, table [rows, blocks] int32
    64-key block ids, lengths [rows] int32."""
    rows = q_fp8.shape[0]
    heads = int(q_fp8.shape[1]) if q_fp8.dim() == 3 else 0
    if q_fp8.dim() != 3 or heads not in (16, 32, 64) or q_fp8.shape[2] != DIM or q_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"queries must be FP8 e4m3 [rows, 16|32|64, 128], got {q_fp8.dtype} {tuple(q_fp8.shape)}")
    if not q_fp8.is_contiguous():
        q_fp8 = q_fp8.contiguous()
    if rows % next_n:
        raise ValueError(f"{rows} rows are not whole sequences of {next_n}")
    g0, g1, g2 = row_groups(next_n)
    out = torch.empty(rows, width, dtype=torch.float32, device=q_fp8.device) if out is None else out
    if not rows:
        return out
    flat = torch.as_strided(blocks, (blocks.shape[0] * FP8_INDEX_BLOCK_BYTES,), (1,), blocks.storage_offset())
    sequences = rows // next_n
    sms = torch.cuda.get_device_properties(q_fp8.device).multi_processor_count
    _shared_k_logits_kernel[(sequences, splits(sequences, sms))](
        q_fp8, weights.contiguous(), flat.view(torch.float8_e4m3fn), flat.view(torch.float32), table, table.stride(0),
        lengths, out, out.stride(0), NEXT_N=next_n, NEXT_P2=triton.next_power_of_2(next_n), HEADS=heads, DIM=DIM,
        BLOCK=FP8_INDEX_BLOCK, BLOCK_BYTES=FP8_INDEX_BLOCK_BYTES, G0=g0, G1=g1, G2=g2, num_warps=8, num_stages=3)
    return out
