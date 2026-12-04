# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 0.35.0rc1.dev16+g1b7ddf0ef as shipped in the image
# vllm/vllm-openai:nightly@sha256:
#   206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a
# vllm/models/inkling2/nvidia/ops/attention_sm90.py (_rel_attention_kernel,
# rel_attention) and ops/attention.py (plan_decode_attention,
# _rel_decode_combine_kernel, _gate_sink_kernel).
"""Inkling 2 relative-bias paged attention where FA4's SM100 launches do not run.

This is the Triton kernel vLLM runs on Hopper (compute capability 9). It keeps
the attention output in FP32 until the sink and channel gate, and splits KV
for small decode and verification batches.

A program owns BLOCK_M rows (query tokens x the GQA group of one KV head) of
one request, and one KV split. Split `s` of `S` takes key blocks `s, s + S,
...` of the rows' visible range. The split count depends only on the batch
(`decode_splits`), so it holds for every replay of a CUDA graph.

Changes from vLLM, all layout or interface:
- Resin's relative logits are unsheared, `(tokens, heads, extent)`, indexed by
  query-key distance. vLLM reads a sheared layout written by its prologue. The
  bias values and the mask (`0 <= distance < extent`) are the same.
- Draft blocks keep Resin's DSpark window, anchored at the block's first query
  (`attention.relative_attention_score_mod`, `window_at_start`).
- Resin's Inkling KV cache is BF16, so vLLM's FP8 KV decode is not carried.
"""

from __future__ import annotations

import os
from functools import cache

import torch
import triton
import triton.language as tl
from torch import Tensor
from resin_models_cuda.inkling2.pdl import _gdc_launch_dependents, _gdc_wait, pdl_launch  # noqa: E402

MODE_OUT_LSE = 0  # FP32 output (T, H, D) and natural-log LSE (H, T)
MODE_GATED = 1  # BF16 output (T, H * D), gated unless drafting; one split
MODE_PARTIAL = 2  # FP32 split partials (S, T, H, D) and log2 LSEs (S, T, H)

# RESIN_INKLING_FAR_LOOP=1 runs history beyond the bias extent through the plain loop. Unset or any other value: every
# key block takes the loop with the bias and the mask, as before.
FAR_LOOP = "RESIN_INKLING_FAR_LOOP"

# RESIN_INKLING_FAR_FA=1: in prompt reading on full-history target layers, the keys at least the bias extent behind a
# query (no bias there, no mask but causality) go through FlashAttention-4's SM90 kernel, the band within the extent
# through this kernel with its bias, and the two are merged by their LSEs with the gate and sink (_combine). Exact: the
# two parts are disjoint and cover every visible key. Unset or any other value: as before.
FAR_FA = "RESIN_INKLING_FAR_FA"
# RESIN_INKLING_SHEAR_BIAS=1: the relative bias is read in vLLM's sheared layout ((T, H, E + 256), each row's keys from a
# 128-aligned base), written from the unsheared one by shear_bias before every target launch. Unset: by distance.
SHEAR_BIAS = "RESIN_INKLING_SHEAR_BIAS"
SHEAR_TILE = tl.constexpr(128)  # queries sharing one sheared base (vLLM's _SHEAR_TILE)
FAR_FA_PACK = "RESIN_INKLING_FAR_FA_PACK"  # =1: FA4's far part packs each KV head's query heads (group 3)
FAR_FA_MIN_QUERY = 64  # the longest query piece of the call must be at least this (decode and verification keep theirs)
# FlashAttention-4's SM90 forward (4.0.0b40, flash_fwd_sm90.py load(): `n_block = n_block_max - 1`, then
# `mPageTable[batch_idx, n_block]`) reads the page table before its first K load even for a query tile that sees no key
# (causal, n_block_max <= 0): up to max_query_len / tile_n + 2 entries before the request's row, before the table
# itself for request 0. Where the table starts a mapped region (a CUDA-graph pool segment, say), that read faults: the
# Warp MMU Fault in FlashAttentionForwardSm90 behind the far-check's and the repro's crashes (2026-12-04, GPU core
# dump). far_flash hands FA4 the table behind a guard of page-0 entries, sized for key tiles of at least this many.
FAR_FA_GUARD_TILE = 32
LOG2E = 1.4426950408889634

VERIFY_BLOCK_M = 64  # decode and verification rows per KV head that split KV
_SPLIT_BLOCK_N = 128  # local-layer key block that sizes the window splits


@triton.jit
def _sigmoid_ieee(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _ex2(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _lg2(x):
    return tl.inline_asm_elementwise(
        "lg2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sigmoid_approx(x):
    exp = tl.inline_asm_elementwise(
        "ex2.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[-x * 1.4426950408889634],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return tl.inline_asm_elementwise(
        "rcp.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[exp + 1.0],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])
def _rel_attention_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_rel_h,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FAR: tl.constexpr,
    SHEAR: tl.constexpr = False,
):
    _gdc_wait()  # PDL: before any read of the previous kernel's output
    TOKENS: tl.constexpr = BLOCK_M // G
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        # Every query of a draft block sees the block's keys up to its last
        # one. The window starts WINDOW - 1 keys before the block's first
        # query (Resin's anchor), so it reaches WINDOW + q_len - 1 keys back
        # from the last one.
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
        reach = WINDOW + q_len - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
        reach = WINDOW
    # Visible key blocks of the tile, split `split` taking every
    # `num_splits`-th of them.
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (reach - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if SHEAR:
        # vLLM's sheared layout (shear_bias): each row's column c holds key c + rel_base, a base shared by the row's
        # 128-query tile and rounded to 128 keys, so the bias of key k is at rel_row + k. The aligned base keeps the
        # loop at 229 registers without spills (Triton 3.9, sm_90a), where indexing by distance (rel_row + dist, the
        # unsheared layout) takes 255 and spills (test_shipped_configs_do_not_spill).
        E_PAD: tl.constexpr = E + 256
        tile_end = tl.minimum((tok // SHEAR_TILE + 1) * SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base
    else:
        rel_row = Rel + token * stride_rel_t + head * stride_rel_h

    qk_scale = softmax_scale * LOG2E
    zero = softmax_scale - softmax_scale
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h
    far_iters = 0
    if FAR:
        # Key blocks at least E keys before the tile's first query: every row sees
        # all of their keys and the bias is zero there, so the loop needs neither.
        # A block lies in one page (PAGE % BLOCK_N == 0), so one page lookup serves it.
        far_end = tl.maximum(pos_lo - E + 1, 0) // BLOCK_N
        far_iters = tl.maximum(far_end - split + num_splits - 1, 0) // num_splits
        far_iters = tl.minimum(far_iters, num_iters)
        slots = tl.arange(0, BLOCK_N)
        for i in range(far_iters):
            first_key = (split + i * num_splits) * BLOCK_N
            page = tl.load(block_table + first_key // PAGE).to(tl.int64)
            kv_base = (
                page * stride_kv_blk + (first_key % PAGE) * stride_kv_slot + kv_off
            )
            kv_ptrs = kv_base + slots * stride_kv_slot
            k = tl.load(K + kv_ptrs[None, :] + offs_d[:, None]).to(q.dtype)
            # The bias is zero here. Adding it as a runtime zero was meant to make this
            # loop round like the other; measured on H200 it changes nothing, and the
            # two loops are not bit-equal (docs/inkling_longread.md).
            s = tl.dot(q, k) * qk_scale + zero * LOG2E
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
    for i in range(far_iters, num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[None, :] + offs_d[:, None],
            mask=key_valid[None, :],
            other=0.0,
        ).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < reach
        if not DRAFT:
            in_extent = visible & (dist < E) & row_valid[:, None]
            if SHEAR:
                bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
            else:
                bias = tl.load(rel_row[:, None] + dist, mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid_ieee(gate.to(tl.float32))
            o = (
                o
                * _sigmoid_ieee(lse2 * 0.6931471805599453 - sink.to(tl.float32))[
                    :, None
                ]
            )
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])
    _gdc_launch_dependents()  # PDL: the next kernel may launch


@triton.jit
def _shear_bias_kernel(
    Rel,
    Out,
    CuSeqlensQ,
    SeqLens,
    stride_rel_t,
    stride_rel_h,
    stride_out_t,
    E: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """vLLM's sheared layout from the unsheared one: row (token, head) column c holds the bias of key c + rel_base, i.e.
    of distance pos - c - rel_base (zero where that is outside [0, E): the attention kernel never reads those)."""
    _gdc_wait()  # PDL: before any read of the previous kernel's output
    E_PAD: tl.constexpr = E + 256
    req = tl.program_id(1)
    head = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    past = tl.load(SeqLens + req) - q_len
    for i in range(BLOCK_T):
        tok = tl.program_id(0) * BLOCK_T + i
        if tok < q_len:
            token = (q_start + tok).to(tl.int64)
            pos = past + tok
            tile_end = tl.minimum((tok // SHEAR_TILE + 1) * SHEAR_TILE, q_len)
            rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
            src = Rel + token * stride_rel_t + head * stride_rel_h
            dst = Out + token * stride_out_t + head * E_PAD
            for c0 in tl.static_range(0, E_PAD, BLOCK_C):
                c = c0 + tl.arange(0, BLOCK_C)
                dist = pos - rel_base - c
                inside = (dist >= 0) & (dist < E)
                tl.store(dst + c, tl.load(src + dist, mask=inside, other=0.0), mask=c < E_PAD)
    _gdc_launch_dependents()  # PDL: the next kernel may launch


@triton.jit
def _shear_project_kernel(
    R,
    RelProj,
    Out,
    CuSeqlensQ,
    SeqLens,
    stride_r_t,
    stride_r_h,
    stride_p0,
    stride_p1,
    stride_out_t,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    E: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """The relative logits r @ rel_proj written straight into vLLM's sheared layout, one token per program: every head
    of a token shares its column -> distance map (d = pos - rel_base - c), so each 256-column block is one tensor-core
    product of the token's (H, d_rel) queries with rel_proj's columns at those distances (zero outside [0, E), never
    read), K = d_rel in one step as the BF16 matmul it replaces."""
    _gdc_wait()  # PDL: before any read of the previous kernel's output
    E_PAD: tl.constexpr = E + 256
    tok = tl.program_id(0)
    req = tl.program_id(1)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    if tok >= q_len:
        return
    past = tl.load(SeqLens + req) - q_len
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    tile_end = tl.minimum((tok // SHEAR_TILE + 1) * SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    heads = tl.arange(0, H_PAD)
    k = tl.arange(0, D_REL)
    r = tl.load(R + token * stride_r_t + heads[:, None] * stride_r_h + k[None, :], mask=(heads < H)[:, None], other=0.0)
    for c0 in tl.static_range(0, E_PAD, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        dist = pos - rel_base - c
        inside = (dist >= 0) & (dist < E)
        proj = tl.load(RelProj + k[:, None] * stride_p0 + dist[None, :] * stride_p1, mask=inside[None, :], other=0.0)
        acc = tl.dot(r, proj)
        tl.store(Out + token * stride_out_t + heads[:, None] * E_PAD + c[None, :], acc.to(Out.dtype.element_ty),
                 mask=(heads < H)[:, None] & (c < E_PAD)[None, :])
    _gdc_launch_dependents()  # PDL: the next kernel may launch


def shear_project(relative: Tensor, rel_proj: Tensor, cu_seqlens_q: Tensor, seqused_k: Tensor,
                  max_query_len: int) -> Tensor:
    """`relative` `(T, H, d_rel)` (the clipped rel queries) times `rel_proj` `(d_rel, E)`, in vLLM's sheared layout
    `(T, H, E + 256)`: the BF16 matmul and shear_bias in one pass, for target attention with SHEAR on Hopper."""
    tokens, heads, d_rel = relative.shape
    extent = rel_proj.shape[1]
    out = relative.new_empty((tokens, heads, extent + 256))
    _shear_project_kernel[(max_query_len, seqused_k.shape[0])](
        relative,
        rel_proj,
        out,
        cu_seqlens_q,
        seqused_k,
        relative.stride(0),
        relative.stride(1),
        rel_proj.stride(0),
        rel_proj.stride(1),
        out.stride(0),
        H=heads,
        H_PAD=max(16, triton.next_power_of_2(heads)),
        E=extent,
        D_REL=d_rel,
        BLOCK_C=256,
        num_warps=4,
    **pdl_launch())
    return out


SHEAR_PROJECT = "RESIN_INKLING_SHEAR_PROJECT"  # the model writes the logits sheared with shear_project (off: slower)


def shear_project_on() -> bool:
    """Whether the model writes the relative logits straight into the sheared layout (``SHEAR_PROJECT``): with
    SHEAR_BIAS also on, as it only makes sense with it."""
    return os.environ.get(SHEAR_PROJECT) == "1" and shear_on()


def shear_on() -> bool:
    """Whether target attention reads the sheared bias (``SHEAR_BIAS``)."""
    return os.environ.get(SHEAR_BIAS) == "1"


def shear_bias(relative_logits: Tensor, cu_seqlens_q: Tensor, seqused_k: Tensor, max_query_len: int) -> Tensor:
    """The unsheared relative logits `(T, H, E)` (bias by distance) in vLLM's sheared layout `(T, H, E + 256)`, which
    the attention kernel reads with SHEAR. Rows of no request are left unwritten (never read)."""
    tokens, heads, extent = relative_logits.shape
    out = relative_logits.new_empty((tokens, heads, extent + 256))
    block_t = 16
    _shear_bias_kernel[(triton.cdiv(max_query_len, block_t), seqused_k.shape[0], heads)](
        relative_logits,
        out,
        cu_seqlens_q,
        seqused_k,
        relative_logits.stride(0),
        relative_logits.stride(1),
        out.stride(0),
        E=extent,
        BLOCK_T=block_t,
        BLOCK_C=256,
    **pdl_launch())
    return out


@triton.jit
def _rel_decode_combine_kernel(
    OPart,
    LsePart,
    Gate,
    Sink,
    Y,
    num_tokens,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GATED: tl.constexpr,
):
    """Merge the split partials, then apply the channel gate and attention
    sink if GATED."""
    _gdc_wait()  # PDL: before any read of the previous kernel's output
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    splits = tl.arange(0, BLOCK_S)
    part = (splits * num_tokens + row) * H + head
    lse_s = tl.load(LsePart + part, mask=splits < NUM_SPLITS, other=float("-inf"))
    lse_max = tl.max(lse_s)
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    w = _ex2(lse_s - lse_max)
    w_sum = tl.sum(w)
    o_s = tl.load(
        OPart + part[:, None] * D + offs_d[None, :],
        mask=(w > 0.0)[:, None],
        other=0.0,
    )
    # Requests without keys (padding) come out zero.
    o = tl.sum(o_s * (w / tl.where(w_sum == 0.0, 1.0, w_sum))[:, None], 0)
    if GATED:
        gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
        sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
        lse = (_lg2(w_sum) + lse_max) * 0.6931471805599453
        o = o * _sigmoid_approx(gate)
        o = o * _sigmoid_approx(lse - sink)
    tl.store(Y + row * H * D + head * D + offs_d, o.to(Y.dtype.element_ty))
    _gdc_launch_dependents()  # PDL: the next kernel may launch


@triton.jit
def _gate_sink_kernel(
    X,
    Gate,
    LSE,
    Sink,
    Y,
    stride_x,
    stride_gate,
    stride_lse_t,
    stride_lse_h,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _gdc_wait()  # PDL: before any read of the previous kernel's output
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    head = col // D
    x = tl.load(X + row * stride_x + col, mask, other=0)
    gate = tl.load(Gate + row * stride_gate + col, mask, other=0).to(tl.float32)
    lse = tl.load(LSE + row * stride_lse_t + head * stride_lse_h, mask, other=0)
    sink = tl.load(Sink + row * stride_sink + head, mask, other=0).to(tl.float32)
    result = x.to(tl.float32) * _sigmoid_approx(gate)
    result = result * _sigmoid_approx(lse.to(tl.float32) - sink)
    tl.store(Y + row * H * D + col, result, mask)
    _gdc_launch_dependents()  # PDL: the next kernel may launch


def far_loop() -> bool:
    """Whether history beyond the bias extent runs the plain loop (``FAR_LOOP``)."""
    return os.environ.get(FAR_LOOP) == "1"


def far_fa() -> bool:
    """Whether far history goes through FlashAttention-4 (``FAR_FA``)."""
    return os.environ.get(FAR_FA) == "1"


# Calls of far_flash in this process (a captured graph calls it once at capture): what a session reads back to show the
# far history really went through FlashAttention under FAR_FA, beside the switch it was given.
FAR_FA_CALLS = [0]


def guarded_page_table(page_table: Tensor, max_query_len: int) -> Tensor:
    """The same int32 table, contiguous, behind enough page-0 entries (FAR_FA_GUARD_TILE) that FlashAttention-4's reads
    before a request's row stay inside this allocation and name a real page; those keys are masked."""
    rows, pages = page_table.shape
    guard = -(-(-(-max_query_len // FAR_FA_GUARD_TILE) + 2) // 4) * 4  # whole 16 bytes, so the table stays aligned
    flat = page_table.new_empty(guard + rows * pages, dtype=torch.int32)
    flat[:guard].zero_()
    table = flat[guard:].view(rows, pages)
    table.copy_(page_table)
    return table


def far_flash(
    q: Tensor,
    keys: Tensor,
    values: Tensor,
    *,
    page_table: Tensor,
    seqused_k: Tensor,
    cu_seqlens_q: Tensor,
    max_query_len: int,
    softmax_scale: float,
    extent: int,
) -> tuple[Tensor, Tensor]:
    """Each query's attention to the keys at least `extent` behind it, where the relative bias is zero:
    FlashAttention-4's varlen kernel (SM90 on Hopper), causal, each request's history shortened by `extent`. Causal
    attention aligns the last query with the last key, so the query at position p then sees exactly the keys up to
    p - extent. BF16 output `(T, H, D)` and natural-log LSE `(T, H)`; -inf for a query with no such key."""
    from flash_attn.cute import flash_attn_varlen_func

    FAR_FA_CALLS[0] += 1
    tokens, heads, dim = q.shape
    kv_heads = keys.shape[2]
    used = (seqused_k - extent).clamp_min(0).to(torch.int32)
    out, lse = flash_attn_varlen_func(
        q,
        keys,
        values,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_query_len,
        max_seqlen_k=page_table.shape[1] * keys.shape[1],
        seqused_k=used,
        page_table=guarded_page_table(page_table, max_query_len),
        softmax_scale=softmax_scale,
        causal=True,
        num_splits=1,
        pack_gqa=128 % (heads // kv_heads) == 0 or os.environ.get(FAR_FA_PACK) == "1",
        return_lse=True,
    )[:2]
    lse = lse.float()
    if lse.shape == (heads, tokens) and (heads, tokens) != (tokens, heads):
        lse = lse.t()
    # A query with no far key: whatever the kernel writes for it, it weighs nothing in the merge.
    return out, torch.where(torch.isfinite(lse), lse, float("-inf"))


def split_far_attention(
    q: Tensor,
    keys: Tensor,
    values: Tensor,
    relative_logits: Tensor,
    *,
    page_table: Tensor,
    seqused_k: Tensor,
    cu_seqlens_q: Tensor,
    max_query_len: int,
    softmax_scale: float,
    far=far_flash,
    relative_sheared: bool = False,
) -> tuple[Tensor, Tensor]:
    """The two parts of target attention under ``FAR_FA``, as split partials for _combine: FP32 `(2, T, H, D)` and
    log2 LSEs `(2, T, H)`. Split 0: the band within the bias extent (this kernel, windowed to the extent, with the bias).
    Split 1: the keys beyond it (`far`). Rows of no request (padding) weigh nothing."""
    tokens, heads, dim = q.shape
    extent = relative_logits.shape[-1] - (256 if relative_sheared else 0)
    partials = q.new_empty((2, tokens, heads, dim), dtype=torch.float32)
    lse = q.new_full((2, tokens, heads), float("-inf"), dtype=torch.float32)
    _launch(
        q,
        keys,
        values,
        partials,
        lse,
        relative_logits,
        None,
        None,
        page_table=page_table,
        seqused_k=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        window=extent,
        num_splits=1,
        mode=MODE_PARTIAL,
        relative_sheared=relative_sheared,
    )
    out_far, lse_far = far(
        q,
        keys,
        values,
        page_table=page_table,
        seqused_k=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        extent=extent,
    )
    # A row takes the far part only when it has a far key (position >= extent): FlashAttention-4's SM90 kernel gives a
    # tile with no key at all (n_block_max == 0) one pass over block -1, read as zeros through TMA, and its causal
    # mask lets rows within a tile of the limit see some of those columns, so a row at position 896-1,023 came back with
    # a finite LSE (zero scores) and zero output, and the merge gave it weight (the serving check, 2026-12-04 01:5x:
    # logprobs moved at shallow positions). Rows past the last request (padding) weigh nothing either. No host sync.
    row = torch.arange(tokens, device=q.device)
    req = torch.searchsorted(cu_seqlens_q[1:].contiguous(), row, right=True).clamp(max=seqused_k.shape[0] - 1)
    q_len = (cu_seqlens_q[1:] - cu_seqlens_q[:-1])[req]
    pos = seqused_k[req] - q_len + (row - cu_seqlens_q[:-1][req])
    has_far = ((row < cu_seqlens_q[-1]) & (pos >= extent))[:, None]
    partials[1] = torch.where(has_far[..., None], out_far.float(), 0.0)
    lse[1] = torch.where(has_far, lse_far * LOG2E, float("-inf"))
    return partials, lse


@cache
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def decode_splits(
    *,
    local: bool,
    num_reqs: int,
    max_query_len: int,
    heads: int,
    kv_heads: int,
    extent: int,
    num_sms: int,
) -> int:
    """vLLM's plan_decode_attention: the KV split count for decode and
    verification batches, or 0 for prefill (one split, FP32 output).

    Each program holds all queries of one request for one KV head. Local layers
    (`extent`: the window) give each split one key block of the window, or a
    few blocks for larger batches. Full layers give each request and KV head
    `num_sms / 8` splits, fewer once that exceeds 6 programs per SM, but never
    less than one program per SM.
    """
    if max_query_len > VERIFY_BLOCK_M // (heads // kv_heads):
        return 0
    work = num_reqs * kv_heads
    if local:
        if work <= (16 if max_query_len <= 2 else 8):
            return triton.cdiv(extent - 1, _SPLIT_BLOCK_N) + 1
        return 5 if work <= 16 else 3 if work <= 32 else 2 if work <= 64 else 1
    return max(num_sms // work, min(num_sms // 8, 6 * num_sms // work))


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def _launch(
    q: Tensor,
    keys: Tensor,
    values: Tensor,
    out: Tensor,
    lse: Tensor | None,
    relative_logits: Tensor | None,
    gate: Tensor | None,
    sinks: Tensor | None,
    *,
    page_table: Tensor,
    seqused_k: Tensor,
    cu_seqlens_q: Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
    relative_sheared: bool = False,
) -> None:
    tokens, heads, dim = q.shape
    page, kv_heads = keys.shape[1:3]
    group = heads // kv_heads
    if keys.dtype != torch.bfloat16 or values.dtype != torch.bfloat16:
        # An FP8 cache would be read without its scale.
        raise ValueError(
            f"Inkling 2 SM90 attention reads a BF16 KV cache, not {keys.dtype}"
        )
    if keys.stride() != values.stride() or keys.stride(3) != 1 or q.stride(2) != 1:
        raise ValueError("Inkling 2 SM90 attention expects paged K/V and query rows")
    if mode == MODE_GATED and num_splits != 1:
        raise ValueError("gated Inkling 2 SM90 attention writes a single split")
    draft = relative_logits is None
    extent = 0 if draft else relative_logits.shape[-1] - (256 if relative_sheared else 0)
    if not draft and relative_logits.stride(2) != 1:
        raise ValueError("Inkling 2 relative logits must be contiguous per head")
    # Unused pointers keep the launches typed alike.
    rel = q if relative_logits is None else relative_logits
    shear = not draft and (relative_sheared or shear_on())
    if shear and not relative_sheared:
        rel = shear_bias(relative_logits, cu_seqlens_q, seqused_k, max_query_len)
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    lse = out if lse is None else lse
    block_m = _block_m(max_query_len, group)
    block_n = 64 if block_m >= 128 else 128 if block_m <= 32 else 64
    # Full-history target layers only: a window never reaches past the bias, and a
    # draft block has no bias. Each key block must lie in one page.
    far = not draft and window == 0 and page % block_n == 0 and far_loop()
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        out_strides = (0, 0, 0, 0)
    grid = (
        triton.cdiv(max_query_len, block_m // group),
        kv_heads * num_splits,
        seqused_k.shape[0],
    )
    _rel_attention_kernel[grid](
        q,
        keys,
        values,
        rel,
        page_table,
        seqused_k,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        keys.stride(0),
        keys.stride(1),
        keys.stride(2),
        rel.stride(0),
        rel.stride(1),
        page_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=heads,
        G=group,
        D=dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        FAR=far,
        SHEAR=shear,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=2,
    **pdl_launch())


def _combine(partials: Tensor, lse: Tensor, gate, sinks, out: Tensor) -> None:
    splits, tokens, heads, dim = partials.shape
    gated = gate is not None
    if tokens * heads >= 512:
        block_d, num_warps = dim, 2 if splits > 32 else 1
    else:
        block_d, num_warps = 32, 4
    _rel_decode_combine_kernel[(tokens, heads, dim // block_d)](
        partials,
        lse,
        gate if gated else partials,
        sinks if gated else partials,
        out,
        tokens,
        gate.stride(0) if gated else 0,
        sinks.stride(0) if gated else 0,
        H=heads,
        D=dim,
        NUM_SPLITS=splits,
        BLOCK_S=triton.next_power_of_2(splits),
        BLOCK_D=block_d,
        GATED=gated,
        num_warps=num_warps,
    **pdl_launch())


def relative_attention(
    q: Tensor,
    keys: Tensor,
    values: Tensor,
    relative_logits: Tensor | None,
    gate: Tensor | None,
    sinks: Tensor | None,
    *,
    page_table: Tensor,
    seqused_k: Tensor,
    cu_seqlens_q: Tensor,
    max_query_len: int,
    softmax_scale: float,
    window_left: int | None,
    relative_sheared: bool = False,
) -> Tensor:
    """BF16 `(T, H, D)` attention of paged K/V. `relative_sheared`: the relative logits come already in vLLM's sheared
    layout (`(T, H, E + 256)`, shear_project), read as SHEAR without a shear pass.

    Target attention (`relative_logits` `(T, H, extent)`, `gate` `(T, H * D)`,
    `sinks` `(T, H)`) is causal with the relative bias, then gated with the
    sink in FP32. Without them it is a DSpark draft block: every query sees its
    request's keys up to the last one, from `window_left` keys before the
    block's first query when windowed.
    """
    tokens, heads, dim = q.shape
    kv_heads = keys.shape[2]
    draft = relative_logits is None
    if draft != (gate is None) or draft != (sinks is None):
        raise ValueError(
            "Inkling 2 target attention needs relative logits, gate and sinks"
        )
    window = 0 if window_left is None else window_left + 1
    if not draft and window_left is None and max_query_len >= FAR_FA_MIN_QUERY and far_fa():
        partials, lse = split_far_attention(
            q,
            keys,
            values,
            relative_logits,
            page_table=page_table,
            seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max_query_len,
            softmax_scale=softmax_scale,
            relative_sheared=relative_sheared,
        )
        output = q.new_empty((tokens, heads * dim))
        _combine(partials, lse, gate, sinks, output)
        return output.view(tokens, heads, dim)
    splits = decode_splits(
        local=window_left is not None,
        num_reqs=seqused_k.shape[0],
        max_query_len=max_query_len,
        heads=heads,
        kv_heads=kv_heads,
        extent=window if window_left is not None else 0,
        num_sms=_num_sms(q.device.index if q.device.index is not None else 0),
    )
    common = dict(
        page_table=page_table,
        seqused_k=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        window=window,
        relative_sheared=relative_sheared,
    )
    output = q.new_empty((tokens, heads * dim))
    if splits == 1:
        _launch(
            q,
            keys,
            values,
            output,
            None,
            relative_logits,
            gate,
            sinks,
            num_splits=1,
            mode=MODE_GATED,
            **common,
        )
    elif splits:
        partials = q.new_empty((splits, tokens, heads, dim), dtype=torch.float32)
        lse = q.new_empty((splits, tokens, heads), dtype=torch.float32)
        _launch(
            q,
            keys,
            values,
            partials,
            lse,
            relative_logits,
            gate,
            sinks,
            num_splits=splits,
            mode=MODE_PARTIAL,
            **common,
        )
        _combine(partials, lse, gate, sinks, output)
    else:
        unsplit = q.new_empty((tokens, heads, dim), dtype=torch.float32)
        lse = q.new_empty((heads, tokens), dtype=torch.float32)
        _launch(
            q,
            keys,
            values,
            unsplit,
            lse,
            relative_logits,
            None,
            None,
            num_splits=1,
            mode=MODE_OUT_LSE,
            **common,
        )
        if draft:
            return unsplit.to(q.dtype)
        _gate_sink_kernel[(tokens, triton.cdiv(heads * dim, 512))](
            unsplit,
            gate,
            lse,
            sinks,
            output,
            unsplit.stride(0),
            gate.stride(0),
            lse.stride(1),
            lse.stride(0),
            sinks.stride(0),
            heads,
            dim,
            512,
            enable_fp_fusion=False,
        **pdl_launch())
    return output.view(tokens, heads, dim)


__all__ = ["decode_splits", "far_fa", "far_flash", "relative_attention", "shear_bias", "shear_on", "shear_project", "shear_project_on",
           "split_far_attention"]
