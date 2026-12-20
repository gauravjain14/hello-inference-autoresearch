"""Qwen4 MoE block at decode and batched-verify sizes (1 <= T <= 64) in PDL-ready Triton kernels.

Replaces ``Qwen4SparseMoeBlock.forward`` (cuBLAS router and shared expert, torch softmax/top-k, argsort route
alignment, per-token-group FP8 quant, grouped GEMMs, SwiGLU and combine) for 1..MAX_DECODE_ROWS rows:

1. Router + input FP8 group-128 quantization + route bucketing (no argsort, no host sync, fixed launch shapes):
   - Single-row (T == 1): ``_router_t1_nosplit_kernel`` runs a single-wave zero-split-K GEMV over the 256 router
     rows plus the shared-expert gate row, quantizes x to E4M3 with FP32 scales, and runs top-8 + bucket write
     in the last program.
   - Multi-row (2 <= T <= 64): ``_router_gemm_kernel`` runs a split-K BF16 tensor-core GEMM (loading weights once
     and reusing them across row tiles) + input FP8 quantization, followed by ``_router_topk_bucket_kernel``
     (single-warp per-row softmax, top-8, atomic bucket scatter, and single-vector compaction in the last program).
2. W13 + SwiGLU + single-pass epilogue FP8 quantization (W13_BN = 128 = GROUP, eliminating redundant activation
   quantization inside W2's K-loop):
   - Single-row (T == 1): ``_w13_gemv_t1_splitk_kernel`` runs a zero-SMEM split-K pure GEMV for both the shared
     expert (BF16) and routed experts (block-128 FP8), quantizing the SwiGLU output once in the reduction epilogue.
   - Multi-row (2 <= T <= 64): ``_w13_splitk_dot_kernel`` (2 <= T <= 4, split-K=2) and ``_w13_dot_kernel``
     (5 <= T <= 64, KSPLIT=1) run pipelined FP8/BF16 ``tl.dot`` with 16-row tiles and epilogue FP8 quantization.
3. Pre-quantized W2 + deterministic slot-ordered combine (no float atomics):
   - Single-row (T == 1): ``_w2_gemv_t1_kernel`` runs a zero-SMEM pure GEMV with deterministic in-kernel combine.
   - Multi-row (2 <= T <= 64): ``_w2_nocombine_dot_kernel`` runs zero-atomic pipelined FP8/BF16 ``tl.dot``,
     followed by ``_combine_routes_pdl_kernel`` (one warp per 128-column tile summing the 8 routes in slot order
     and adding the gated shared expert).

Numerics match the engine reference's rounding points: BF16 router logits into FP32 softmax, BF16 w13 outputs,
BF16 SwiGLU activation, E4M3 activations with FP32 scales (amax / 448, clamped 1e-10), BF16 per-route w2 outputs
summed in FP32 in slot order, and the shared expert's BF16 roundings.

PDL (``pdl=True``, see qwen4/pdl.py): every kernel waits on its predecessor (``gdc_wait``) before its first read
of step data and triggers its dependents (``gdc_launch_dependents``) after its main loop; the router kernels
preload their weight tile before ``gdc_wait``.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra import libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice

HIDDEN, EXPERTS, INTER, TOPK, GROUP = 2048, 256, 512, 8, 128
FP8_MAX = 448.0
MAX_DECODE_ROWS = 64

# Router launch geometry.
ROUTER_T1_BN = 2
ROUTER_T1_TILES = EXPERTS // ROUTER_T1_BN + 1
ROUTER_T1_WARPS = 2
ROUTER_BN = 16
ROUTER_BK = 256
ROUTER_KSPLIT = 8
ROUTER_TILES = EXPERTS // ROUTER_BN + 1
ROUTER_WARPS = 4

# W13 launch geometry (BN == GROUP == 128 so SwiGLU epilogue quantizes each 128-column group once).
W13_BN = GROUP
W13_NT_ROUTED = INTER // W13_BN
W13_SHARED_BN = 64
W13_NT_SHARED = INTER // W13_SHARED_BN
W13_T1_KSPLIT = 8
W13_T1_WARPS = 8
W13_SMALL_T_MAX = 4
W13_SMALL_KSPLIT = 2
W13_SPLIT_MAX_SLOTS = W13_SMALL_T_MAX * TOPK

# W2 launch geometry.
W2_BN_T1 = 64
W2_T1_WARPS = 8
W2_BN_SMALL = 64
W2_BN_LARGE = 128
W2_COMBINE_BLOCK = 128

# Device counter buffer layout (shared across layers on one stream; every call resets every touched counter to 0).
_OFF_ROUTER_DONE = 0
_OFF_ROUTER_TILE = _OFF_ROUTER_DONE + 1
_OFF_EXP_CNT = _OFF_ROUTER_TILE + ROUTER_TILES
_OFF_W13_SPLIT = _OFF_EXP_CNT + EXPERTS
_OFF_SH_W13_SPLIT = _OFF_W13_SPLIT + W13_SPLIT_MAX_SLOTS * W13_NT_ROUTED
_OFF_W2_COMBINE = _OFF_SH_W13_SPLIT + W13_NT_SHARED
_TOTAL_COUNTERS = _OFF_W2_COMBINE + HIDDEN // W2_BN_T1

MODE_ENV = "RESIN_QWEN4_MOE_DECODE"
MODES = ("reference", "fused")

# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {
    "_router_t1_nosplit_kernel": ("w_rows",),
    "_router_gemm_kernel": ("w_rows",),
    "_router_topk_bucket_kernel": (),
    "_w13_gemv_t1_splitk_kernel": (),
    "_w13_splitk_dot_kernel": (),
    "_w13_dot_kernel": (),
    "_w2_gemv_t1_kernel": (),
    "_w2_nocombine_dot_kernel": (),
    "_combine_routes_pdl_kernel": (),
}


def decode_mode() -> str:
    """The MoE decode path chosen by RESIN_QWEN4_MOE_DECODE (unset: "reference"); an unknown value is an error."""
    mode = os.environ.get(MODE_ENV, "reference")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


def block_operands(block: Any) -> tuple[Tensor, ...]:
    """A Qwen4SparseMoeBlock's weights in moe_decode's argument order."""
    shared, experts = block.shared_expert, block.experts
    return (
        block.gate.weight,
        block.shared_expert_gate.weight,
        shared.gate_proj.weight,
        shared.up_proj.weight,
        shared.down_proj.weight,
        experts.w13,
        experts.w13_scale,
        experts.w2,
        experts.w2_scale,
    )


@triton.jit
def _round_bf16(x):
    """FP32 -> nearest-even BF16 value kept in FP32; NaN stays NaN (bit form prevents compiler fold-away)."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


# ---------------------------------------------------------------------------
# Stage 1: Router + input FP8 group quantization + route bucketing
# ---------------------------------------------------------------------------

@triton.jit
def _router_t1_nosplit_kernel(
    x_ptr, gate_w_ptr, shared_gate_w_ptr, logits_ptr, xq_ptr, xs_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, exp_routes_ptr, num_live_ptr, router_done_ptr,
    H: tl.constexpr, E: tl.constexpr, K_TOP: tl.constexpr, BN: tl.constexpr,
    NUM_TILES: tl.constexpr, G: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Single-token (T == 1) single-wave router GEMV + FP8 quant + top-8 + bucket write."""
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    if pid == NUM_TILES - 1:
        w_rows = shared_gate_w_ptr
        valid_rows = 1
    else:
        w_rows = gate_w_ptr + pid * BN * H
        valid_rows = BN
    row_ok = tl.arange(0, BN) < valid_rows
    offs_k = tl.arange(0, H)
    # Weights only: loaded before the grid-dependency wait.
    w = tl.load(w_rows + tl.arange(0, BN)[:, None] * H + offs_k[None, :], mask=row_ok[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + offs_k).to(tl.float32)
    acc = tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(logits_ptr + offs_n, _round_bf16(acc), mask=row_ok)

    if pid < H // G:
        cols = pid * G + tl.arange(0, G)
        xg = tl.load(x_ptr + cols).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(xg), 0), 1e-10) / 448.0
        xq = tl.clamp(xg / scale, -448.0, 448.0)
        tl.store(xq_ptr + cols, xq.to(xq_ptr.dtype.element_ty))
        tl.store(xs_ptr + pid, scale)

    tl.debug_barrier()
    if tl.atomic_add(router_done_ptr, 1, sem="acq_rel", scope="gpu") == NUM_TILES - 1:
        experts = tl.arange(0, E)
        lg = tl.load(logits_ptr + experts, cache_modifier=".cg")
        peak = tl.max(lg, 0)
        p = tl.exp(lg - peak)
        p = p / tl.sum(p, 0)
        slots = tl.arange(0, K_TOP)
        top_w = tl.zeros((K_TOP,), dtype=tl.float32)
        for i in tl.static_range(K_TOP):
            best = tl.max(p, 0)
            pick = tl.min(tl.where(p == best, experts, E), 0)
            top_w = tl.where(slots == i, best, top_w)
            p = tl.where(experts == pick, -1.0, p)
            tl.store(slot_expert_ptr + i, pick)
            tl.store(slot_count_ptr + i, 1)
            tl.store(exp_routes_ptr + pick, i)
        top_w = top_w / tl.sum(top_w, 0)
        tl.store(topk_w_ptr + slots, top_w)
        tl.store(num_live_ptr, K_TOP)
        tl.store(router_done_ptr, 0)


@triton.jit(do_not_specialize=("T",))
def _router_gemm_kernel(
    x_ptr, gate_w_ptr, shared_gate_w_ptr, partial_ptr, logits_ptr, xq_ptr, xs_ptr, tile_done_ptr, T,
    H: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KSPLIT: tl.constexpr, NUM_TILES: tl.constexpr,
    G: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Split-K BF16 tensor-core router GEMM (loads weights once per K-slice across all row tiles) + input FP8 quant."""
    pid = tl.program_id(0)
    split = tl.program_id(1)
    offs_n = pid * BN + tl.arange(0, BN)
    if pid == NUM_TILES - 1:
        w_rows = shared_gate_w_ptr
        valid_rows = 1
    else:
        w_rows = gate_w_ptr + pid * BN * H
        valid_rows = BN
    row_ok = tl.arange(0, BN) < valid_rows
    offs_k = split * BK + tl.arange(0, BK)
    # Weights only: loaded before the grid-dependency wait.
    w = tl.load(w_rows + tl.arange(0, BN)[:, None] * H + offs_k[None, :], mask=row_ok[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    wt = tl.trans(w)
    LOGW: tl.constexpr = NUM_TILES * BN
    rows16 = tl.arange(0, 16)
    for t0 in range(0, T, 16):
        r = t0 + rows16
        rm = r < T
        xt = tl.load(x_ptr + r[:, None] * H + offs_k[None, :], mask=rm[:, None], other=0.0)
        acc = tl.dot(xt, wt)
        tl.store(
            partial_ptr + (split * T + r[:, None]) * LOGW + offs_n[None, :],
            acc,
            mask=rm[:, None] & row_ok[None, :],
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if split == 0 and pid < H // G:
        cols = pid * G + tl.arange(0, G)
        for t0 in range(0, T, 16):
            r = t0 + rows16
            rm = r < T
            xg = tl.load(x_ptr + r[:, None] * H + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
            scale = tl.maximum(tl.max(tl.abs(xg), 1), 1e-10) / 448.0
            xq = tl.clamp(xg / scale[:, None], -448.0, 448.0)
            tl.store(xq_ptr + r[:, None] * H + cols[None, :], xq.to(xq_ptr.dtype.element_ty), mask=rm[:, None])
            tl.store(xs_ptr + r * (H // G) + pid, scale, mask=rm)

    tl.debug_barrier()
    if tl.atomic_add(tile_done_ptr + pid, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
        for t0 in range(0, T, 16):
            r = t0 + rows16
            rm = r < T
            total = tl.zeros((16, BN), dtype=tl.float32)
            for s in tl.static_range(KSPLIT):
                total += tl.load(
                    partial_ptr + (s * T + r[:, None]) * LOGW + offs_n[None, :],
                    mask=rm[:, None] & row_ok[None, :],
                    other=0.0,
                    cache_modifier=".cg",
                )
            tl.store(
                logits_ptr + r[:, None] * LOGW + offs_n[None, :],
                _round_bf16(total),
                mask=rm[:, None] & row_ok[None, :],
            )
        tl.store(tile_done_ptr + pid, 0)


@triton.jit(do_not_specialize=("T", "ROUTE_STRIDE"))
def _router_topk_bucket_kernel(
    logits_ptr, topk_w_ptr, slot_expert_ptr, slot_count_ptr, exp_routes_ptr, num_live_ptr,
    exp_cnt_ptr, router_done_ptr, T, ROUTE_STRIDE,
    E: tl.constexpr, K_TOP: tl.constexpr, LOGW: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Single-warp parallel per-row softmax + top-8 + atomic bucket scatter; last row compacts live experts."""
    t = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    experts = tl.arange(0, E)
    lg = tl.load(logits_ptr + t * LOGW + experts)
    peak = tl.max(lg, 0)
    p = tl.exp(lg - peak)
    p = p / tl.sum(p, 0)
    slots = tl.arange(0, K_TOP)
    top_w = tl.zeros((K_TOP,), dtype=tl.float32)
    for i in tl.static_range(K_TOP):
        best = tl.max(p, 0)
        pick = tl.min(tl.where(p == best, experts, E), 0)
        top_w = tl.where(slots == i, best, top_w)
        p = tl.where(experts == pick, -1.0, p)
        rank = tl.atomic_add(exp_cnt_ptr + pick, 1, sem="relaxed", scope="gpu")
        tl.store(exp_routes_ptr + pick * ROUTE_STRIDE + rank, t * K_TOP + i)
    top_w = top_w / tl.sum(top_w, 0)
    tl.store(topk_w_ptr + t * K_TOP + slots, top_w)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    tl.debug_barrier()
    if tl.atomic_add(router_done_ptr, 1, sem="acq_rel", scope="gpu") == T - 1:
        count = tl.load(exp_cnt_ptr + experts, cache_modifier=".cg")
        tl.store(exp_cnt_ptr + experts, 0)
        live = count > 0
        pos = tl.cumsum(live.to(tl.int32), 0) - 1
        tl.store(slot_expert_ptr + pos, experts, mask=live)
        tl.store(slot_count_ptr + pos, count, mask=live)
        tl.store(num_live_ptr, tl.sum(live.to(tl.int32), 0))
        tl.store(router_done_ptr, 0)


# ---------------------------------------------------------------------------
# Stage 2: W13 + SwiGLU + single-pass epilogue FP8 quantization (BN == 128)
# ---------------------------------------------------------------------------

@triton.jit
def _w13_gemv_t1_splitk_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, sh_gate_ptr, sh_up_ptr,
    slot_expert_ptr, exp_routes_ptr, w13_part_ptr, sh_part_ptr, w13_done_ptr, sh_done_ptr,
    aq_ptr, as_ptr, sh_a_ptr,
    H: tl.constexpr, I: tl.constexpr, K_TOP: tl.constexpr,
    KSPLIT: tl.constexpr, SBN: tl.constexpr, NT_SHARED: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Single-token (T == 1) zero-SMEM split-K pure GEMV W13 with epilogue SwiGLU and group-128 FP8 quant."""
    pid = tl.program_id(0)
    k_split = tl.program_id(1)
    KB_TOTAL: tl.constexpr = H // 128
    KB_PER_SPLIT: tl.constexpr = KB_TOTAL // KSPLIT
    k_start = k_split * KB_PER_SPLIT
    k_end = k_start + KB_PER_SPLIT
    offs_k_base = tl.arange(0, 128)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if pid < NT_SHARED:
        sh_offs_n = pid * SBN + tl.arange(0, SBN)
        sh_ag = tl.zeros((SBN,), dtype=tl.float32)
        sh_au = tl.zeros((SBN,), dtype=tl.float32)
        for kb in range(k_start, k_end):
            sh_offs_k = kb * 128 + offs_k_base
            sh_xf = tl.load(x_ptr + sh_offs_k).to(tl.float32)
            sh_wg = tl.load(sh_gate_ptr + sh_offs_n[:, None] * H + sh_offs_k[None, :]).to(tl.float32)
            sh_wu = tl.load(sh_up_ptr + sh_offs_n[:, None] * H + sh_offs_k[None, :]).to(tl.float32)
            sh_ag += tl.sum(sh_wg * sh_xf[None, :], axis=1)
            sh_au += tl.sum(sh_wu * sh_xf[None, :], axis=1)
        sh_pb = sh_part_ptr + k_split * (2 * I) + sh_offs_n
        tl.store(sh_pb, sh_ag)
        tl.store(sh_pb + I, sh_au)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.debug_barrier()
        if tl.atomic_add(sh_done_ptr + pid, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
            sh_tg = tl.zeros((SBN,), dtype=tl.float32)
            sh_tu = tl.zeros((SBN,), dtype=tl.float32)
            for s in tl.static_range(KSPLIT):
                sh_p = sh_part_ptr + s * (2 * I) + sh_offs_n
                sh_tg += tl.load(sh_p, cache_modifier=".cg")
                sh_tu += tl.load(sh_p + I, cache_modifier=".cg")
            sh_g = _round_bf16(sh_tg)
            sh_u = _round_bf16(sh_tu)
            sh_act = _round_bf16(libdevice.div_rn(sh_g, 1.0 + libdevice.exp(-sh_g)))
            tl.store(sh_a_ptr + sh_offs_n, (sh_act * sh_u).to(tl.bfloat16))
            tl.store(sh_done_ptr + pid, 0)
    else:
        NT_ROUTED: tl.constexpr = I // 128
        q = pid - NT_SHARED
        slot = q // NT_ROUTED
        n_blk = q % NT_ROUTED
        e = tl.load(slot_expert_ptr + slot).to(tl.int64)
        r0 = tl.load(exp_routes_ptr + e)
        w_base = w13_ptr + e * (2 * I * H)
        s_base = w13_scale_ptr + e * ((2 * I // 128) * KB_TOTAL)
        n0 = n_blk * 128 + tl.arange(0, 64)
        n1 = n0 + 64
        ag0 = tl.zeros((64,), dtype=tl.float32)
        ag1 = tl.zeros((64,), dtype=tl.float32)
        au0 = tl.zeros((64,), dtype=tl.float32)
        au1 = tl.zeros((64,), dtype=tl.float32)
        for kb in range(k_start, k_end):
            offs_k = kb * 128 + offs_k_base
            x0 = tl.load(xq_ptr + offs_k).to(tl.float32)
            xs0 = tl.load(xs_ptr + kb)
            sg = tl.load(s_base + n_blk * KB_TOTAL + kb) * xs0
            su = tl.load(s_base + (NT_ROUTED + n_blk) * KB_TOTAL + kb) * xs0
            ag0 += tl.sum(tl.load(w_base + n0[:, None] * H + offs_k[None, :]).to(tl.float32) * x0[None, :], axis=1) * sg
            ag1 += tl.sum(tl.load(w_base + n1[:, None] * H + offs_k[None, :]).to(tl.float32) * x0[None, :], axis=1) * sg
            au0 += tl.sum(tl.load(w_base + (I + n0)[:, None] * H + offs_k[None, :]).to(tl.float32) * x0[None, :], axis=1) * su
            au1 += tl.sum(tl.load(w_base + (I + n1)[:, None] * H + offs_k[None, :]).to(tl.float32) * x0[None, :], axis=1) * su
        p_stride = K_TOP * 2 * I
        pb = w13_part_ptr + k_split * p_stride + r0 * (2 * I) + n0
        tl.store(pb, ag0)
        tl.store(pb + 64, ag1)
        tl.store(pb + I, au0)
        tl.store(pb + I + 64, au1)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.debug_barrier()
        if tl.atomic_add(w13_done_ptr + q, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
            offs_128 = n_blk * 128 + tl.arange(0, 128)
            tg = tl.zeros((128,), dtype=tl.float32)
            tu = tl.zeros((128,), dtype=tl.float32)
            for s in tl.static_range(KSPLIT):
                p = w13_part_ptr + s * p_stride + r0 * (2 * I) + offs_128
                tg += tl.load(p, cache_modifier=".cg")
                tu += tl.load(p + I, cache_modifier=".cg")
            g = _round_bf16(tg)
            u = _round_bf16(tu)
            act = _round_bf16(libdevice.div_rn(g, 1.0 + libdevice.exp(-g)) * u)
            scale = tl.maximum(tl.max(tl.abs(act), 0), 1e-10) / 448.0
            aq = tl.clamp(act / scale, -448.0, 448.0).to(aq_ptr.dtype.element_ty)
            tl.store(aq_ptr + r0 * I + offs_128, aq)
            tl.store(as_ptr + r0 * NT_ROUTED + n_blk, scale)
            tl.store(w13_done_ptr + q, 0)


@triton.jit(do_not_specialize=("T", "ROUTE_STRIDE"))
def _w13_splitk_dot_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, sh_gate_ptr, sh_up_ptr,
    slot_expert_ptr, slot_count_ptr, exp_routes_ptr, num_live_ptr,
    w13_part_ptr, sh_part_ptr, w13_done_ptr, sh_done_ptr,
    aq_ptr, as_ptr, sh_a_ptr, T, ROUTE_STRIDE,
    H: tl.constexpr, I: tl.constexpr, K_TOP: tl.constexpr,
    KSPLIT: tl.constexpr, SBN: tl.constexpr, NT_SHARED: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Split-K pipelined FP8/BF16 tl.dot W13 (BM=16, BN=128) + epilogue FP8 quant for 2 <= T <= 4."""
    pid = tl.program_id(0)
    k_split = tl.program_id(1)
    KB_TOTAL: tl.constexpr = H // 128
    KB_PER_SPLIT: tl.constexpr = KB_TOTAL // KSPLIT
    k_start = k_split * KB_PER_SPLIT
    k_end = k_start + KB_PER_SPLIT
    offs_k_base = tl.arange(0, 128)
    rows16 = tl.arange(0, 16)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if pid < NT_SHARED:
        offs_n = pid * SBN + tl.arange(0, SBN)
        for t0 in range(0, T, 16):
            r = t0 + rows16
            rm = r < T
            acc_g = tl.zeros((16, SBN), dtype=tl.float32)
            acc_u = tl.zeros((16, SBN), dtype=tl.float32)
            for kb in range(k_start, k_end):
                offs_k = kb * 128 + offs_k_base
                xt = tl.load(x_ptr + r[:, None] * H + offs_k[None, :], mask=rm[:, None], other=0.0)
                wg = tl.load(sh_gate_ptr + offs_n[None, :] * H + offs_k[:, None])
                wu = tl.load(sh_up_ptr + offs_n[None, :] * H + offs_k[:, None])
                acc_g += tl.dot(xt, wg)
                acc_u += tl.dot(xt, wu)
            p_base = sh_part_ptr + (k_split * T + r[:, None]) * (2 * I) + offs_n[None, :]
            tl.store(p_base, acc_g, mask=rm[:, None])
            tl.store(p_base + I, acc_u, mask=rm[:, None])
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.debug_barrier()
        if tl.atomic_add(sh_done_ptr + pid, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
            for t0 in range(0, T, 16):
                r = t0 + rows16
                rm = r < T
                tg = tl.zeros((16, SBN), dtype=tl.float32)
                tu = tl.zeros((16, SBN), dtype=tl.float32)
                for s in tl.static_range(KSPLIT):
                    pb = sh_part_ptr + (s * T + r[:, None]) * (2 * I) + offs_n[None, :]
                    tg += tl.load(pb, mask=rm[:, None], other=0.0, cache_modifier=".cg")
                    tu += tl.load(pb + I, mask=rm[:, None], other=0.0, cache_modifier=".cg")
                g = _round_bf16(tg)
                u = _round_bf16(tu)
                act = _round_bf16(libdevice.div_rn(g, 1.0 + libdevice.exp(-g)))
                tl.store(sh_a_ptr + r[:, None] * I + offs_n[None, :], (act * u).to(tl.bfloat16), mask=rm[:, None])
            tl.store(sh_done_ptr + pid, 0)
    else:
        NT_ROUTED: tl.constexpr = I // 128
        q = pid - NT_SHARED
        slot = q // NT_ROUTED
        n_blk = q % NT_ROUTED
        if slot < tl.load(num_live_ptr):
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            cnt = tl.load(slot_count_ptr + slot)
            w_base = w13_ptr + e * (2 * I * H)
            s_base = w13_scale_ptr + e * ((2 * I // 128) * KB_TOTAL)
            offs_n = n_blk * 128 + tl.arange(0, 128)
            p_stride = T * K_TOP * 2 * I
            for m0 in range(0, cnt, 16):
                r_idx = m0 + rows16
                rmask = r_idx < cnt
                route = tl.load(exp_routes_ptr + e * ROUTE_STRIDE + r_idx, mask=rmask, other=0)
                token = route // K_TOP
                acc_g = tl.zeros((16, 128), dtype=tl.float32)
                acc_u = tl.zeros((16, 128), dtype=tl.float32)
                for kb in range(k_start, k_end):
                    offs_k = kb * 128 + offs_k_base
                    xt = tl.load(xq_ptr + token[:, None] * H + offs_k[None, :], mask=rmask[:, None], other=0.0)
                    xs = tl.load(xs_ptr + token * KB_TOTAL + kb, mask=rmask, other=0.0)
                    wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None])
                    wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None])
                    sg = tl.load(s_base + n_blk * KB_TOTAL + kb)
                    su = tl.load(s_base + (NT_ROUTED + n_blk) * KB_TOTAL + kb)
                    acc_g += tl.dot(xt, wg) * xs[:, None] * sg
                    acc_u += tl.dot(xt, wu) * xs[:, None] * su
                pb = w13_part_ptr + k_split * p_stride + route[:, None] * (2 * I) + offs_n[None, :]
                tl.store(pb, acc_g, mask=rmask[:, None])
                tl.store(pb + I, acc_u, mask=rmask[:, None])
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            tl.debug_barrier()
            if tl.atomic_add(w13_done_ptr + q, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
                for m0 in range(0, cnt, 16):
                    r_idx = m0 + rows16
                    rmask = r_idx < cnt
                    route = tl.load(exp_routes_ptr + e * ROUTE_STRIDE + r_idx, mask=rmask, other=0)
                    tg = tl.zeros((16, 128), dtype=tl.float32)
                    tu = tl.zeros((16, 128), dtype=tl.float32)
                    for s in tl.static_range(KSPLIT):
                        pb = w13_part_ptr + s * p_stride + route[:, None] * (2 * I) + offs_n[None, :]
                        tg += tl.load(pb, mask=rmask[:, None], other=0.0, cache_modifier=".cg")
                        tu += tl.load(pb + I, mask=rmask[:, None], other=0.0, cache_modifier=".cg")
                    g = _round_bf16(tg)
                    u = _round_bf16(tu)
                    act = _round_bf16(libdevice.div_rn(g, 1.0 + libdevice.exp(-g)) * u)
                    scale = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-10) / 448.0
                    aq = tl.clamp(act / scale[:, None], -448.0, 448.0).to(aq_ptr.dtype.element_ty)
                    tl.store(aq_ptr + route[:, None] * I + offs_n[None, :], aq, mask=rmask[:, None])
                    tl.store(as_ptr + route * NT_ROUTED + n_blk, scale, mask=rmask)
                tl.store(w13_done_ptr + q, 0)


@triton.jit(do_not_specialize=("T", "ROUTE_STRIDE"))
def _w13_dot_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, sh_gate_ptr, sh_up_ptr,
    slot_expert_ptr, slot_count_ptr, exp_routes_ptr, num_live_ptr,
    aq_ptr, as_ptr, sh_a_ptr, T, ROUTE_STRIDE,
    H: tl.constexpr, I: tl.constexpr, K_TOP: tl.constexpr,
    SBN: tl.constexpr, NT_SHARED: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Pipelined FP8/BF16 tl.dot W13 (BM=16, BN=128, KSPLIT=1) + epilogue FP8 quant for 5 <= T <= 64."""
    pid = tl.program_id(0)
    KB_TOTAL: tl.constexpr = H // 128
    offs_k_base = tl.arange(0, 128)
    rows16 = tl.arange(0, 16)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if pid < NT_SHARED:
        offs_n = pid * SBN + tl.arange(0, SBN)
        for t0 in range(0, T, 16):
            r = t0 + rows16
            rm = r < T
            acc_g = tl.zeros((16, SBN), dtype=tl.float32)
            acc_u = tl.zeros((16, SBN), dtype=tl.float32)
            for kb in range(0, KB_TOTAL):
                offs_k = kb * 128 + offs_k_base
                xt = tl.load(x_ptr + r[:, None] * H + offs_k[None, :], mask=rm[:, None], other=0.0)
                wg = tl.load(sh_gate_ptr + offs_n[None, :] * H + offs_k[:, None])
                wu = tl.load(sh_up_ptr + offs_n[None, :] * H + offs_k[:, None])
                acc_g += tl.dot(xt, wg)
                acc_u += tl.dot(xt, wu)
            g = _round_bf16(acc_g)
            u = _round_bf16(acc_u)
            act = _round_bf16(libdevice.div_rn(g, 1.0 + libdevice.exp(-g)))
            tl.store(sh_a_ptr + r[:, None] * I + offs_n[None, :], (act * u).to(tl.bfloat16), mask=rm[:, None])
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
    else:
        NT_ROUTED: tl.constexpr = I // 128
        q = pid - NT_SHARED
        slot = q // NT_ROUTED
        n_blk = q % NT_ROUTED
        if slot < tl.load(num_live_ptr):
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            cnt = tl.load(slot_count_ptr + slot)
            w_base = w13_ptr + e * (2 * I * H)
            s_base = w13_scale_ptr + e * ((2 * I // 128) * KB_TOTAL)
            offs_n = n_blk * 128 + tl.arange(0, 128)
            for m0 in range(0, cnt, 16):
                r_idx = m0 + rows16
                rmask = r_idx < cnt
                route = tl.load(exp_routes_ptr + e * ROUTE_STRIDE + r_idx, mask=rmask, other=0)
                token = route // K_TOP
                acc_g = tl.zeros((16, 128), dtype=tl.float32)
                acc_u = tl.zeros((16, 128), dtype=tl.float32)
                for kb in range(0, KB_TOTAL):
                    offs_k = kb * 128 + offs_k_base
                    xt = tl.load(xq_ptr + token[:, None] * H + offs_k[None, :], mask=rmask[:, None], other=0.0)
                    xs = tl.load(xs_ptr + token * KB_TOTAL + kb, mask=rmask, other=0.0)
                    wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None])
                    wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None])
                    sg = tl.load(s_base + n_blk * KB_TOTAL + kb)
                    su = tl.load(s_base + (NT_ROUTED + n_blk) * KB_TOTAL + kb)
                    acc_g += tl.dot(xt, wg) * xs[:, None] * sg
                    acc_u += tl.dot(xt, wu) * xs[:, None] * su
                g = _round_bf16(acc_g)
                u = _round_bf16(acc_u)
                act = _round_bf16(libdevice.div_rn(g, 1.0 + libdevice.exp(-g)) * u)
                scale = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-10) / 448.0
                aq = tl.clamp(act / scale[:, None], -448.0, 448.0).to(aq_ptr.dtype.element_ty)
                tl.store(aq_ptr + route[:, None] * I + offs_n[None, :], aq, mask=rmask[:, None])
                tl.store(as_ptr + route * NT_ROUTED + n_blk, scale, mask=rmask)
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()


# ---------------------------------------------------------------------------
# Stage 3: Pre-quantized W2 + deterministic slot-ordered combine
# ---------------------------------------------------------------------------

@triton.jit
def _w2_gemv_t1_kernel(
    aq_ptr, as_ptr, sh_a_ptr, w2_ptr, w2_scale_ptr, sh_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, exp_routes_ptr,
    partial_ptr, sh_out_ptr, out_ptr, combine_done_ptr,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, K_TOP: tl.constexpr,
    BN: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Single-token (T == 1) zero-SMEM pre-quantized GEMV W2 + deterministic in-kernel combine."""
    pid = tl.program_id(0)
    NT: tl.constexpr = H // BN
    n = pid % NT
    slot = pid // NT - 1
    offs_n = n * BN + tl.arange(0, BN)
    offs_k_base = tl.arange(0, 128)
    KB_TOTAL: tl.constexpr = I // 128
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if slot < 0:
        acc = tl.zeros((BN,), dtype=tl.float32)
        for kb in tl.static_range(KB_TOTAL):
            offs_k = kb * 128 + offs_k_base
            af = tl.load(sh_a_ptr + offs_k).to(tl.float32)
            wd = tl.load(sh_down_ptr + offs_n[:, None] * I + offs_k[None, :]).to(tl.float32)
            acc += tl.sum(wd * af[None, :], axis=1)
        down = _round_bf16(acc)
        gl = tl.load(logits_ptr + E)
        gate = _round_bf16(libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gl)))
        tl.store(sh_out_ptr + offs_n, (gate * down).to(tl.bfloat16))
    else:
        e = tl.load(slot_expert_ptr + slot).to(tl.int64)
        r0 = tl.load(exp_routes_ptr + e)
        w_base = w2_ptr + e * (H * I)
        s_ptr = w2_scale_ptr + e * ((H // 128) * KB_TOTAL) + ((n * BN) // 128) * KB_TOTAL
        acc = tl.zeros((BN,), dtype=tl.float32)
        for kb in tl.static_range(KB_TOTAL):
            offs_k = kb * 128 + offs_k_base
            a0 = tl.load(aq_ptr + r0 * I + offs_k).to(tl.float32)
            s0 = tl.load(as_ptr + r0 * KB_TOTAL + kb) * tl.load(s_ptr + kb)
            wd = tl.load(w_base + offs_n[:, None] * I + offs_k[None, :]).to(tl.float32)
            acc += tl.sum(wd * a0[None, :], axis=1) * s0
        tl.store(partial_ptr + r0 * H + offs_n, (acc * tl.load(topk_w_ptr + r0)).to(tl.bfloat16))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    if tl.atomic_add(combine_done_ptr + n, 1, sem="acq_rel", scope="gpu") == K_TOP:
        routed = tl.zeros((BN,), dtype=tl.float32)
        for k in tl.static_range(K_TOP):
            routed += tl.load(partial_ptr + k * H + offs_n, cache_modifier=".cg").to(tl.float32)
        routed = _round_bf16(routed)
        sh = tl.load(sh_out_ptr + offs_n, cache_modifier=".cg").to(tl.float32)
        tl.store(out_ptr + offs_n, (routed + sh).to(tl.bfloat16))
        tl.store(combine_done_ptr + n, 0)


@triton.jit(do_not_specialize=("T", "ROUTE_STRIDE"))
def _w2_nocombine_dot_kernel(
    aq_ptr, as_ptr, sh_a_ptr, w2_ptr, w2_scale_ptr, sh_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, exp_routes_ptr, num_live_ptr,
    partial_ptr, sh_out_ptr, T, ROUTE_STRIDE,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    BN: tl.constexpr, LOGW: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Zero-atomic pipelined pre-quantized FP8/BF16 tl.dot W2 (followed by _combine_routes_pdl_kernel)."""
    pid = tl.program_id(0)
    NT: tl.constexpr = H // BN
    n = pid % NT
    slot = pid // NT - 1
    offs_n = n * BN + tl.arange(0, BN)
    offs_k_base = tl.arange(0, 128)
    KB_TOTAL: tl.constexpr = I // 128
    rows16 = tl.arange(0, 16)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_live = tl.load(num_live_ptr)
    if slot < num_live:
        if slot < 0:
            for t0 in range(0, T, 16):
                r = t0 + rows16
                rm = r < T
                acc = tl.zeros((16, BN), dtype=tl.float32)
                for kb in range(0, KB_TOTAL):
                    offs_k = kb * 128 + offs_k_base
                    at = tl.load(sh_a_ptr + r[:, None] * I + offs_k[None, :], mask=rm[:, None], other=0.0)
                    wd = tl.load(sh_down_ptr + offs_n[None, :] * I + offs_k[:, None])
                    acc += tl.dot(at, wd)
                down = _round_bf16(acc)
                gl = tl.load(logits_ptr + r * LOGW + E, mask=rm, other=0.0)
                gate = _round_bf16(libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gl)))
                tl.store(
                    sh_out_ptr + r[:, None] * H + offs_n[None, :],
                    (gate[:, None] * down).to(tl.bfloat16),
                    mask=rm[:, None],
                )
        else:
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            cnt = tl.load(slot_count_ptr + slot)
            w_base = w2_ptr + e * (H * I)
            s_ptr = w2_scale_ptr + e * ((H // 128) * KB_TOTAL) + ((n * BN) // 128) * KB_TOTAL
            for m0 in range(0, cnt, 16):
                r_idx = m0 + rows16
                rmask = r_idx < cnt
                route = tl.load(exp_routes_ptr + e * ROUTE_STRIDE + r_idx, mask=rmask, other=0)
                acc = tl.zeros((16, BN), dtype=tl.float32)
                for kb in range(0, KB_TOTAL):
                    offs_k = kb * 128 + offs_k_base
                    aq = tl.load(aq_ptr + route[:, None] * I + offs_k[None, :], mask=rmask[:, None], other=0.0)
                    as_v = tl.load(as_ptr + route * KB_TOTAL + kb, mask=rmask, other=0.0)
                    wd = tl.load(w_base + offs_n[None, :] * I + offs_k[:, None])
                    ws = tl.load(s_ptr + kb)
                    acc += tl.dot(aq, wd) * as_v[:, None] * ws
                weight = tl.load(topk_w_ptr + route, mask=rmask, other=0.0)
                tl.store(
                    partial_ptr + route[:, None] * H + offs_n[None, :],
                    (acc * weight[:, None]).to(tl.bfloat16),
                    mask=rmask[:, None],
                )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _combine_routes_pdl_kernel(
    partial_ptr, sh_out_ptr, out_ptr,
    H: tl.constexpr, K_TOP: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Single-warp PDL deterministic slot-ordered combine: bf16(sum_k partial[t, k]) + sh_out[t]."""
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K_TOP):
        total += tl.load(partial_ptr + (token * K_TOP + k) * H + cols).to(tl.float32)
    routed = _round_bf16(total)
    sh = tl.load(sh_out_ptr + token * H + cols).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + token * H + cols, (routed + sh).to(tl.bfloat16))


def _check(name: str, tensor: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(
            f"moe_decode: {name} must be contiguous {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
        )


def _counter_count() -> int:
    return _TOTAL_COUNTERS


def counters_for(device: torch.device | str) -> Tensor:
    """Zeroed device counters for one stream of moe_decode calls (each call leaves every counter zero again)."""
    return torch.zeros(_counter_count(), dtype=torch.int32, device=device)


def moe_decode(
    hidden: Tensor,
    gate_w: Tensor,
    shared_gate_w: Tensor,
    sh_gate_w: Tensor,
    sh_up_w: Tensor,
    sh_down_w: Tensor,
    w13: Tensor,
    w13_scale: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    *,
    counters: Tensor | None = None,
    pdl: bool = False,
) -> Tensor:
    """Qwen4 MoE block output (routed top-8 experts + gated shared expert), BF16 [T, 2048], for 1 <= T <= MAX_DECODE_ROWS.

    ``counters`` (from ``counters_for``) may be reused across sequential calls on one stream; without it each call
    allocates and zeroes its own (safe across concurrent streams). ``pdl`` launches the kernels with programmatic
    dependent launch (qwen4/pdl.py). Kernel dispatch depends only on ``T`` so eager warmup and CUDA-graph replays
    always execute the same kernel sequence.
    """
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
        raise ValueError(f"moe_decode: hidden must be [T, {HIDDEN}], got {tuple(hidden.shape)}")
    rows = hidden.shape[0]
    if not 1 <= rows <= MAX_DECODE_ROWS:
        raise ValueError(f"moe_decode takes 1..{MAX_DECODE_ROWS} rows, got {rows}")
    bf16, fp8, f32, i32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.int32
    _check("hidden", hidden, (rows, HIDDEN), bf16)
    _check("gate_w", gate_w, (EXPERTS, HIDDEN), bf16)
    _check("shared_gate_w", shared_gate_w, (1, HIDDEN), bf16)
    _check("sh_gate_w", sh_gate_w, (INTER, HIDDEN), bf16)
    _check("sh_up_w", sh_up_w, (INTER, HIDDEN), bf16)
    _check("sh_down_w", sh_down_w, (HIDDEN, INTER), bf16)
    _check("w13", w13, (EXPERTS, 2 * INTER, HIDDEN), fp8)
    _check("w13_scale", w13_scale, (EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), f32)
    _check("w2", w2, (EXPERTS, HIDDEN, INTER), fp8)
    _check("w2_scale", w2_scale, (EXPERTS, HIDDEN // GROUP, INTER // GROUP), f32)
    device = hidden.device
    if counters is None:
        counters = counters_for(device)
    _check("counters", counters, (_counter_count(),), i32)
    if ROUTER_TILES < HIDDEN // GROUP or ROUTER_T1_TILES < HIDDEN // GROUP:
        raise ValueError("moe_decode: router grid must cover every 128-column group of x for its quantization")
    if HIDDEN != ROUTER_KSPLIT * ROUTER_BK:
        raise ValueError("moe_decode: each router program takes exactly one ROUTER_BK-wide K slice")
    if GROUP % W2_BN_T1 or GROUP % W2_BN_SMALL or GROUP % W2_BN_LARGE:
        raise ValueError("moe_decode: each w2 tile must sit inside one 128-row weight-scale block")

    routes = rows * TOPK
    max_live = min(routes, EXPERTS)
    route_stride = 1 if rows == 1 else rows
    pdl_launch_opts: dict[str, Any] = {"launch_pdl": True} if pdl else {}

    xq = torch.empty((rows, HIDDEN), dtype=fp8, device=device)
    xs = torch.empty((rows, HIDDEN // GROUP), dtype=f32, device=device)
    topk_w = torch.empty((routes,), dtype=f32, device=device)
    slot_expert = torch.empty((max_live,), dtype=i32, device=device)
    slot_count = torch.empty((max_live,), dtype=i32, device=device)
    exp_routes = torch.empty((EXPERTS, route_stride), dtype=i32, device=device)
    num_live = torch.empty((1,), dtype=i32, device=device)

    # --- Stage 1: Router + input FP8 quant + bucketing ---
    if rows == 1:
        logw = ROUTER_T1_TILES * ROUTER_T1_BN
        logits = torch.empty((logw,), dtype=f32, device=device)
        cast(Any, _router_t1_nosplit_kernel)[(ROUTER_T1_TILES,)](
            hidden, gate_w, shared_gate_w, logits, xq, xs, topk_w,
            slot_expert, slot_count, exp_routes, num_live,
            counters[_OFF_ROUTER_DONE:_OFF_ROUTER_DONE + 1],
            H=HIDDEN, E=EXPERTS, K_TOP=TOPK, BN=ROUTER_T1_BN, NUM_TILES=ROUTER_T1_TILES, G=GROUP,
            USE_PDL=pdl, num_warps=ROUTER_T1_WARPS, **pdl_launch_opts,
        )
    else:
        logw = ROUTER_TILES * ROUTER_BN
        router_partial = torch.empty((ROUTER_KSPLIT, rows, logw), dtype=f32, device=device)
        logits = torch.empty((rows, logw), dtype=f32, device=device)
        cast(Any, _router_gemm_kernel)[(ROUTER_TILES, ROUTER_KSPLIT)](
            hidden, gate_w, shared_gate_w, router_partial, logits, xq, xs,
            counters[_OFF_ROUTER_TILE:_OFF_ROUTER_TILE + ROUTER_TILES], rows,
            H=HIDDEN, BN=ROUTER_BN, BK=ROUTER_BK, KSPLIT=ROUTER_KSPLIT, NUM_TILES=ROUTER_TILES,
            G=GROUP, USE_PDL=pdl, num_warps=ROUTER_WARPS, num_stages=3, **pdl_launch_opts,
        )
        cast(Any, _router_topk_bucket_kernel)[(rows,)](
            logits, topk_w, slot_expert, slot_count, exp_routes, num_live,
            counters[_OFF_EXP_CNT:_OFF_EXP_CNT + EXPERTS],
            counters[_OFF_ROUTER_DONE:_OFF_ROUTER_DONE + 1],
            rows, route_stride, E=EXPERTS, K_TOP=TOPK, LOGW=logw, USE_PDL=pdl, num_warps=1, **pdl_launch_opts,
        )

    # --- Stage 2: W13 + SwiGLU + epilogue FP8 quantization ---
    aq = torch.empty((routes, INTER), dtype=fp8, device=device)
    a_scale = torch.empty((routes, W13_NT_ROUTED), dtype=f32, device=device)
    sh_a = torch.empty((rows, INTER), dtype=bf16, device=device)

    if rows == 1:
        w13_part = torch.empty((W13_T1_KSPLIT, routes, 2, INTER), dtype=f32, device=device)
        sh_part = torch.empty((W13_T1_KSPLIT, 2, INTER), dtype=f32, device=device)
        cast(Any, _w13_gemv_t1_splitk_kernel)[(W13_NT_SHARED + max_live * W13_NT_ROUTED, W13_T1_KSPLIT)](
            hidden, xq, xs, w13, w13_scale, sh_gate_w, sh_up_w,
            slot_expert, exp_routes, w13_part, sh_part,
            counters[_OFF_W13_SPLIT:_OFF_W13_SPLIT + max_live * W13_NT_ROUTED],
            counters[_OFF_SH_W13_SPLIT:_OFF_SH_W13_SPLIT + W13_NT_SHARED],
            aq, a_scale, sh_a,
            H=HIDDEN, I=INTER, K_TOP=TOPK, KSPLIT=W13_T1_KSPLIT, SBN=W13_SHARED_BN, NT_SHARED=W13_NT_SHARED,
            USE_PDL=pdl, num_warps=W13_T1_WARPS, **pdl_launch_opts,
        )
    elif rows <= W13_SMALL_T_MAX:
        w13_part = torch.empty((W13_SMALL_KSPLIT, routes, 2, INTER), dtype=f32, device=device)
        sh_part = torch.empty((W13_SMALL_KSPLIT, rows, 2, INTER), dtype=f32, device=device)
        cast(Any, _w13_splitk_dot_kernel)[(W13_NT_SHARED + max_live * W13_NT_ROUTED, W13_SMALL_KSPLIT)](
            hidden, xq, xs, w13, w13_scale, sh_gate_w, sh_up_w,
            slot_expert, slot_count, exp_routes, num_live,
            w13_part, sh_part,
            counters[_OFF_W13_SPLIT:_OFF_W13_SPLIT + max_live * W13_NT_ROUTED],
            counters[_OFF_SH_W13_SPLIT:_OFF_SH_W13_SPLIT + W13_NT_SHARED],
            aq, a_scale, sh_a, rows, route_stride,
            H=HIDDEN, I=INTER, K_TOP=TOPK, KSPLIT=W13_SMALL_KSPLIT, SBN=W13_SHARED_BN, NT_SHARED=W13_NT_SHARED,
            USE_PDL=pdl, num_warps=4, num_stages=3, **pdl_launch_opts,
        )
    else:
        w13_stages = 4 if rows <= 16 else 3
        cast(Any, _w13_dot_kernel)[(W13_NT_SHARED + max_live * W13_NT_ROUTED,)](
            hidden, xq, xs, w13, w13_scale, sh_gate_w, sh_up_w,
            slot_expert, slot_count, exp_routes, num_live,
            aq, a_scale, sh_a, rows, route_stride,
            H=HIDDEN, I=INTER, K_TOP=TOPK, SBN=W13_SHARED_BN, NT_SHARED=W13_NT_SHARED,
            USE_PDL=pdl, num_warps=4, num_stages=w13_stages, **pdl_launch_opts,
        )

    # --- Stage 3: Pre-quantized W2 + deterministic combine ---
    partial = torch.empty((routes, HIDDEN), dtype=bf16, device=device)
    sh_out = torch.empty((rows, HIDDEN), dtype=bf16, device=device)
    out = torch.empty((rows, HIDDEN), dtype=bf16, device=device)

    if rows == 1:
        combine_cnt = counters[_OFF_W2_COMBINE:_OFF_W2_COMBINE + (HIDDEN // W2_BN_T1)]
        cast(Any, _w2_gemv_t1_kernel)[((max_live + 1) * (HIDDEN // W2_BN_T1),)](
            aq, a_scale, sh_a, w2, w2_scale, sh_down_w, logits, topk_w,
            slot_expert, exp_routes, partial, sh_out, out, combine_cnt,
            H=HIDDEN, I=INTER, E=EXPERTS, K_TOP=TOPK, BN=W2_BN_T1,
            USE_PDL=pdl, num_warps=W2_T1_WARPS, **pdl_launch_opts,
        )
    else:
        w2_bn = W2_BN_SMALL if rows <= W13_SMALL_T_MAX else W2_BN_LARGE
        cast(Any, _w2_nocombine_dot_kernel)[((max_live + 1) * (HIDDEN // w2_bn),)](
            aq, a_scale, sh_a, w2, w2_scale, sh_down_w, logits, topk_w,
            slot_expert, slot_count, exp_routes, num_live,
            partial, sh_out, rows, route_stride,
            H=HIDDEN, I=INTER, E=EXPERTS, BN=w2_bn, LOGW=logw,
            USE_PDL=pdl, num_warps=4, num_stages=3, **pdl_launch_opts,
        )
        cast(Any, _combine_routes_pdl_kernel)[(rows, HIDDEN // W2_COMBINE_BLOCK)](
            partial, sh_out, out, H=HIDDEN, K_TOP=TOPK, BLOCK=W2_COMBINE_BLOCK,
            USE_PDL=pdl, num_warps=1, **pdl_launch_opts,
        )
    return out


__all__ = [
    "MAX_DECODE_ROWS",
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "block_operands",
    "counters_for",
    "decode_mode",
    "moe_decode",
]
