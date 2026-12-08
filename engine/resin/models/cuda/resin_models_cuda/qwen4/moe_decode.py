"""Qwen4 MoE block at decode sizes in three Triton launches (origin: ours, lane kernels-r7-2).

Replaces ~30 launches of ``Qwen4SparseMoeBlock.forward`` (cuBLAS router and shared expert, torch softmax / top-k,
argsort route alignment, per-token-group quant, vLLM-port fused_moe twice, torch SwiGLU and combine) for few rows:

1. ``_router_kernel``: router GEMV (+ the shared-expert gate row) over all 256 experts with FP32 accumulation,
   per-token-group(128) FP8 quantization of x; the last program to finish (device counter) runs softmax, top-8,
   renormalization and the route bucketing: live experts compacted in id order, each with its route list. No argsort,
   no host sync, shapes depend only on the row count.
2. ``_w13_kernel``: one program per live (expert, 32-row tile) pair (dead slots exit at once) plus the shared
   expert's gate/up tiles; FP8 x FP8 MMA promoted into FP32 per 128-K block with both block scales; SwiGLU and the
   BF16 rounding of ``a`` in the epilogue.
3. ``_w2_kernel``: one program per live (expert, 32/64-row tile) pair plus the shared expert's down tiles. The
   prologue quantizes ``a`` per 128 columns to FP8 (amax / 448, as ``per_token_group_quant_fp8``), the epilogue
   applies the routing weight in FP32 and rounds each route to BF16; the last program of each output tile sums the
   token's 8 routes in a fixed order and adds the gated shared expert (deterministic, no float atomics).

Numerics are the engine reference's, rounding for rounding: BF16 router logits into an FP32 softmax, BF16 h, BF16 a,
FP8 activations with FP32 scales, BF16 per-route outputs summed in FP32, the shared expert's BF16 roundings.

PDL (``pdl=True``, see qwen4/pdl.py): each kernel waits on its predecessor (``gdc_wait``) before its first read of
step data and triggers its dependents after its main loop; the router loads its weight tile before the wait, so the
load overlaps the previous kernel's tail.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

HIDDEN, EXPERTS, INTER, TOPK, GROUP = 2048, 256, 512, 8, 128
# Launch shapes (chosen by H200 measurement: kar/bench/qwen4_moe_decode_check.py, lane kernels-r7-2).
ROUTER_BN = 16          # router rows per program; one extra tile carries the shared-expert gate row
ROUTER_KSPLIT = 8       # K slices per router tile: 17 x 8 programs of one 256-wide step each
ROUTER_BK = 256
ROUTER_WARPS = 8
ROUTER_TILES = EXPERTS // ROUTER_BN + 1
W13_BN = 32             # gate rows (and as many up rows) per w13 program for <= M_BLOCK rows
W13_BN_LARGE = 128      # full quantization-group tile for > M_BLOCK rows (fuses FP8 epilogue quant)
W13_WARPS = 4
W13_STAGES = 4
W13_STAGES_LARGE = 3
SHARED_BN = 16          # shared-expert gate/up rows per program
W2_BN_FEW = 32          # output rows per w2 program (= one combine tile) for up to W2_FEW_ROWS rows
W2_BN = 128             # ... for >= 3 rows (row-major load + separate parallel combine, zero atomics)
W2_FEW_ROWS = 2
W2_WARPS = 4
W2_STAGES = 3
W2_COMBINE_BN = 256     # output columns per combine CTA (8 CTAs per row -> full SM occupancy)
# Tile height for tl.dot and per-expert route tiling; 1..16 rows run one block (same layout as before),
# 17..32 run two, 33..48 run three (covering B=16, k=2 speculative verification's 48 rows).
M_BLOCK = 16
MAX_DECODE_ROWS = 48
MODE_ENV = "RESIN_QWEN4_MOE_DECODE"
MODES = ("reference", "fused")
# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {"_router_kernel": ("w_rows",), "_w13_kernel": (), "_w2_kernel": (), "_combine_kernel": ()}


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
def _router_kernel(
    x_ptr, gate_w_ptr, shared_gate_w_ptr, partial_ptr, logits_ptr, xq_ptr, xs_ptr, topk_w_ptr, top_id_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, scratch_ptr, counter_ptr, tile_counter_ptr, T,
    BM: tl.constexpr, NUM_MB: tl.constexpr, PADDED_T: tl.constexpr, R_POW2: tl.constexpr,
    ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, E: tl.constexpr, K_TOP: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, KSPLIT: tl.constexpr, LOGW: tl.constexpr, NUM_TILES: tl.constexpr, G: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # Program (tile, split): BN router rows over one BK-wide K slice (H == KSPLIT * BK). The weight tile is loaded
    # once and reused across all NUM_MB 16-row blocks. The last split of a tile to finish sums the tile's KSPLIT
    # partials in split order (deterministic) into BF16-rounded logits; the last tile to finish routes.
    pid = tl.program_id(0)
    split = tl.program_id(1)
    offs_n = pid * BN + tl.arange(0, BN)
    # Tiles 0 .. NUM_TILES-2 are router rows; the last tile's first row is the shared-expert gate (logit column E).
    if pid == NUM_TILES - 1:
        w_rows = shared_gate_w_ptr
        valid_rows = 1
    else:
        w_rows = gate_w_ptr + pid * BN * H
        valid_rows = BN
    row_ok = tl.arange(0, BN) < valid_rows
    offs_k = split * BK + tl.arange(0, BK)
    # Weights only: loaded before the grid-dependency wait.
    w = tl.load(w_rows + tl.arange(0, BN)[None, :] * H + offs_k[:, None], mask=row_ok[None, :], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for mb in tl.static_range(NUM_MB):
        rows = mb * BM + tl.arange(0, BM)
        tmask = rows < T
        xt = tl.load(x_ptr + rows[:, None] * H + offs_k[None, :], mask=tmask[:, None], other=0.0)
        acc = tl.dot(xt, w)
        tile = rows[:, None] * LOGW + offs_n[None, :]
        tl.store(partial_ptr + split * (PADDED_T * LOGW) + tile, acc)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if split == 0 and pid < H // G:
        cols = pid * G + tl.arange(0, G)
        for mb in tl.static_range(NUM_MB):
            rows = mb * BM + tl.arange(0, BM)
            tmask = rows < T
            xg = tl.load(x_ptr + rows[:, None] * H + cols[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
            scale = tl.maximum(tl.max(tl.abs(xg), 1), 1e-10) / 448.0
            xq = tl.clamp(xg / scale[:, None], -448.0, 448.0)
            tl.store(xq_ptr + rows[:, None] * H + cols[None, :], xq.to(xq_ptr.dtype.element_ty), mask=tmask[:, None])
            tl.store(xs_ptr + rows * (H // G) + pid, scale, mask=tmask)

    tl.debug_barrier()
    done = tl.full([], -1, tl.int32)
    if tl.atomic_add(tile_counter_ptr + pid, 1, sem="acq_rel", scope="gpu") == KSPLIT - 1:
        for mb in tl.static_range(NUM_MB):
            rows = mb * BM + tl.arange(0, BM)
            tile = rows[:, None] * LOGW + offs_n[None, :]
            total = tl.zeros((BM, BN), dtype=tl.float32)
            for s in tl.static_range(KSPLIT):
                total += tl.load(partial_ptr + s * (PADDED_T * LOGW) + tile, cache_modifier=".cg")
            # The engine's router is a BF16 linear: FP32 accumulation, BF16 logits.
            tl.store(logits_ptr + tile, total.to(tl.bfloat16).to(tl.float32))
        tl.store(tile_counter_ptr + pid, 0)
        tl.debug_barrier()
        done = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    if done == NUM_TILES - 1:
        experts = tl.arange(0, E)
        slots = tl.arange(0, K_TOP)
        for mb in tl.static_range(NUM_MB):
            rows = mb * BM + tl.arange(0, BM)
            tmask = rows < T
            lg = tl.load(logits_ptr + rows[:, None] * LOGW + experts[None, :], cache_modifier=".cg")
            peak = tl.max(lg, 1)
            p = tl.exp(lg - peak[:, None])
            p = p / tl.sum(p, 1)[:, None]
            top_w = tl.zeros((BM, K_TOP), dtype=tl.float32)
            top_id = tl.zeros((BM, K_TOP), dtype=tl.int32)
            for i in tl.static_range(K_TOP):
                best = tl.max(p, 1)
                pick = tl.min(tl.where(p == best[:, None], experts[None, :], E), 1)
                top_w = tl.where(slots[None, :] == i, best[:, None], top_w)
                top_id = tl.where(slots[None, :] == i, pick[:, None], top_id)
                p = tl.where(experts[None, :] == pick[:, None], -1.0, p)
            top_w = top_w / tl.sum(top_w, 1)[:, None]
            tl.store(topk_w_ptr + rows[:, None] * K_TOP + slots[None, :], top_w, mask=tmask[:, None])
            tl.store(top_id_ptr + rows[:, None] * K_TOP + slots[None, :], top_id, mask=tmask[:, None])

        # Route bucketing: a histogram over the experts gives each live expert its slot (live experts in id order);
        # sorting the (expert, route) keys puts each expert's routes together in route order, so a route's rank in
        # its expert is its sorted position minus the expert's first position. Two per-expert tables go through
        # scratch memory to be gathered by expert id.
        tl.debug_barrier()
        R: tl.constexpr = R_POW2
        route = tl.arange(0, R)
        route_ok = route < T * K_TOP
        route_e = tl.load(top_id_ptr + route, mask=route_ok, other=0)
        count = tl.histogram(route_e, E) - tl.where(experts == 0, R - T * K_TOP, 0)
        live = count > 0
        position = tl.cumsum(live.to(tl.int32), 0) - 1
        first = tl.cumsum(count, 0) - count
        tl.store(slot_expert_ptr + position, experts, mask=live)
        tl.store(slot_count_ptr + position, count, mask=live)
        tl.store(num_live_ptr, tl.sum(live.to(tl.int32), 0))
        tl.store(scratch_ptr + experts, position)
        tl.store(scratch_ptr + E + experts, first)
        tl.debug_barrier()
        keys = tl.sort(tl.where(route_ok, route_e * R + route, E * R + route))
        key_e = keys // R
        key_route = keys % R
        key_ok = key_e < E
        slot = tl.load(scratch_ptr + key_e, mask=key_ok, other=0)
        rank = route - tl.load(scratch_ptr + E + key_e, mask=key_ok, other=0)
        tl.store(slot_routes_ptr + slot * ROUTE_STRIDE + rank, key_route, mask=key_ok)
        tl.store(counter_ptr, 0)


@triton.jit
def _w13_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, shared_gate_ptr, shared_up_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, a_ptr, as_ptr, shared_a_ptr, T,
    BM: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr, K_TOP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, SBN: tl.constexpr, NT_SHARED: tl.constexpr,
    QUANT_OUT: tl.constexpr, USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if pid < NT_SHARED:
        offs_n = pid * SBN + tl.arange(0, SBN)
        for m0 in range(0, T, BM):
            rows = m0 + tl.arange(0, BM)
            tmask = rows < T
            acc_g = tl.zeros((BM, SBN), dtype=tl.float32)
            acc_u = tl.zeros((BM, SBN), dtype=tl.float32)
            for k0 in range(0, H, BK):
                offs_k = k0 + tl.arange(0, BK)
                xt = tl.load(x_ptr + rows[:, None] * H + offs_k[None, :], mask=tmask[:, None], other=0.0)
                wg = tl.load(shared_gate_ptr + offs_n[None, :] * H + offs_k[:, None])
                wu = tl.load(shared_up_ptr + offs_n[None, :] * H + offs_k[:, None])
                acc_g += tl.dot(xt, wg)
                acc_u += tl.dot(xt, wu)
            if USE_PDL and m0 + BM >= T:
                tl.extra.cuda.gdc_launch_dependents()
            g = acc_g.to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            act = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
            tl.store(shared_a_ptr + rows[:, None] * I + offs_n[None, :], (act * u).to(tl.bfloat16),
                     mask=tmask[:, None])
    else:
        NT: tl.constexpr = I // BN
        q = pid - NT_SHARED
        slot = q // NT
        n = q % NT
        if slot < tl.load(num_live_ptr):
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            count = tl.load(slot_count_ptr + slot)
            offs_n = n * BN + tl.arange(0, BN)
            w_base = w13_ptr + e * (2 * I * H)
            s_base = w13_scale_ptr + e * ((2 * I // BK) * (H // BK))
            gate_scale_row = (n * BN) // BK
            up_scale_row = (I + n * BN) // BK
            for m0 in range(0, count, BM):
                rows = m0 + tl.arange(0, BM)
                rmask = rows < count
                route = tl.load(slot_routes_ptr + slot * ROUTE_STRIDE + rows, mask=rmask, other=0)
                token = route // K_TOP
                acc_g = tl.zeros((BM, BN), dtype=tl.float32)
                acc_u = tl.zeros((BM, BN), dtype=tl.float32)
                for kb in range(0, H // BK):
                    offs_k = kb * BK + tl.arange(0, BK)
                    xt = tl.load(xq_ptr + token[:, None] * H + offs_k[None, :], mask=rmask[:, None], other=0.0)
                    xs = tl.load(xs_ptr + token * (H // BK) + kb, mask=rmask, other=0.0)
                    wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None], eviction_policy="evict_first")
                    wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None], eviction_policy="evict_first")
                    sg = tl.load(s_base + gate_scale_row * (H // BK) + kb)
                    su = tl.load(s_base + up_scale_row * (H // BK) + kb)
                    acc_g += tl.dot(xt, wg) * xs[:, None] * sg
                    acc_u += tl.dot(xt, wu) * xs[:, None] * su
                if USE_PDL and m0 + BM >= count:
                    tl.extra.cuda.gdc_launch_dependents()
                g = acc_g.to(tl.bfloat16).to(tl.float32)
                u = acc_u.to(tl.bfloat16).to(tl.float32)
                act = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
                if QUANT_OUT:
                    act_f = act.to(tl.float32)
                    a_scale = tl.maximum(tl.max(tl.abs(act_f), 1), 1e-10) / 448.0
                    a_q = tl.clamp(act_f / a_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
                    tl.store(a_ptr + route[:, None] * I + offs_n[None, :], a_q, mask=rmask[:, None])
                    tl.store(as_ptr + route * (I // BK) + n, a_scale, mask=rmask)
                else:
                    tl.store(a_ptr + route[:, None] * I + offs_n[None, :], act, mask=rmask[:, None])


@triton.jit
def _quant_dot(a, w, w_scale):
    """FP8 per-row quantization of one 128-column group of a (amax / 448) times an FP8 weight block, in FP32."""
    a = a.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 1), 1e-10) / 448.0
    q = tl.clamp(a / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return tl.dot(q, w) * scale[:, None] * w_scale


@triton.jit
def _w2_kernel(
    a_ptr, as_ptr, shared_a_ptr, w2_ptr, w2_scale_ptr, shared_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, partial_ptr, shared_out_ptr, out_ptr,
    counter_ptr, T,
    BM: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    K_TOP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LOGW: tl.constexpr,
    PREQUANT: tl.constexpr, FUSE_COMBINE: tl.constexpr, USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    NT: tl.constexpr = H // BN
    n = pid % NT
    slot = pid // NT - 1                      # -1: the shared expert's down projection
    offs_n = n * BN + tl.arange(0, BN)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_live = tl.load(num_live_ptr)
    if slot < num_live:
        if slot < 0:
            for m0 in range(0, T, BM):
                rows = m0 + tl.arange(0, BM)
                tmask = rows < T
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for k0 in range(0, I, BK):
                    offs_k = k0 + tl.arange(0, BK)
                    at = tl.load(shared_a_ptr + rows[:, None] * I + offs_k[None, :], mask=tmask[:, None], other=0.0)
                    wd = tl.trans(tl.load(shared_down_ptr + offs_n[:, None] * I + offs_k[None, :]))
                    acc += tl.dot(at, wd)
                if USE_PDL and m0 + BM >= T:
                    tl.extra.cuda.gdc_launch_dependents()
                down = acc.to(tl.bfloat16).to(tl.float32)
                gate_logit = tl.load(logits_ptr + rows * LOGW + E, mask=tmask, other=0.0)
                gate = (1.0 / (1.0 + tl.exp(-gate_logit))).to(tl.bfloat16).to(tl.float32)
                tl.store(shared_out_ptr + rows[:, None] * H + offs_n[None, :], (gate[:, None] * down).to(tl.bfloat16),
                         mask=tmask[:, None])
        else:
            e = tl.load(slot_expert_ptr + slot).to(tl.int64)
            count = tl.load(slot_count_ptr + slot)
            w_ptrs = w2_ptr + e * (H * I) + offs_n[:, None] * I + tl.arange(0, BK)[None, :]
            s_ptr = w2_scale_ptr + e * ((H // BK) * (I // BK)) + ((n * BN) // BK) * (I // BK)
            for m0 in range(0, count, BM):
                rows = m0 + tl.arange(0, BM)
                rmask = rows < count
                route = tl.load(slot_routes_ptr + slot * ROUTE_STRIDE + rows, mask=rmask, other=0)
                a_ptrs = a_ptr + route[:, None] * I + tl.arange(0, BK)[None, :]
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for kb in range(0, I // BK):
                    at = tl.load(a_ptrs + kb * BK, mask=rmask[:, None], other=0.0)
                    wt = tl.trans(tl.load(w_ptrs + kb * BK, eviction_policy="evict_first"))
                    if PREQUANT:
                        as_ = tl.load(as_ptr + route * (I // BK) + kb, mask=rmask, other=0.0)
                        acc += tl.dot(at, wt) * as_[:, None] * tl.load(s_ptr + kb)
                    else:
                        acc += _quant_dot(at, wt, tl.load(s_ptr + kb))
                if USE_PDL and m0 + BM >= count:
                    tl.extra.cuda.gdc_launch_dependents()
                weight = tl.load(topk_w_ptr + route, mask=rmask, other=0.0)
                tl.store(partial_ptr + route[:, None] * H + offs_n[None, :], (acc * weight[:, None]).to(tl.bfloat16),
                         mask=rmask[:, None])
        if FUSE_COMBINE:
            tl.debug_barrier()
            done = tl.atomic_add(counter_ptr + n, 1, sem="acq_rel", scope="gpu")
            if done == num_live:              # num_live expert programs + 1 shared program per tile
                for m0 in range(0, T, BM):
                    rows = m0 + tl.arange(0, BM)
                    tmask = rows < T
                    route_all = m0 * K_TOP + tl.arange(0, BM * K_TOP)
                    part = tl.load(partial_ptr + route_all[:, None] * H + offs_n[None, :],
                                   mask=(route_all < T * K_TOP)[:, None], other=0.0, cache_modifier=".cg")
                    routed = tl.sum(tl.reshape(part.to(tl.float32), (BM, K_TOP, BN)), 1)
                    routed = routed.to(tl.bfloat16).to(tl.float32)
                    shared = tl.load(shared_out_ptr + rows[:, None] * H + offs_n[None, :], mask=tmask[:, None],
                                     other=0.0, cache_modifier=".cg").to(tl.float32)
                    tl.store(out_ptr + rows[:, None] * H + offs_n[None, :], (routed + shared).to(tl.bfloat16),
                             mask=tmask[:, None])
                tl.store(counter_ptr + n, 0)


@triton.jit
def _combine_kernel(
    partial_ptr, shared_out_ptr, out_ptr,
    H: tl.constexpr, K_TOP: tl.constexpr, BN: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Parallel deterministic reduction over each token's K_TOP expert outputs plus the shared expert."""
    row = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1)
    offs_n = n * BN + tl.arange(0, BN)
    ks = tl.arange(0, K_TOP)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    part = tl.load(partial_ptr + (row * K_TOP + ks)[:, None] * H + offs_n[None, :]).to(tl.float32)
    routed = tl.sum(part, 0).to(tl.bfloat16).to(tl.float32)
    shared = tl.load(shared_out_ptr + row * H + offs_n).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * H + offs_n, (routed + shared).to(tl.bfloat16))


def _check(name: str, tensor: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(
            f"moe_decode: {name} must be contiguous {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
        )


def counters_for(device: torch.device | str) -> Tensor:
    """Zeroed device counters for one stream of moe_decode calls (each call leaves them zero again): the router's,
    one per router tile, and one per w2 output tile at the narrowest tile."""
    return torch.zeros(_counter_count(), dtype=torch.int32, device=device)


def _counter_count() -> int:
    return 1 + ROUTER_TILES + HIDDEN // min(W2_BN_FEW, W2_BN)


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
    """Qwen4 MoE block output (routed top-8 experts + gated shared expert), BF16 [T, 2048], for 1 <= T <= MAX_DECODE_ROWS rows.

    ``counters`` (from ``counters_for``) may be reused by calls on one stream; without it each call allocates and
    zeroes its own (safe across concurrent streams). ``pdl`` launches the three kernels with programmatic dependent
    launch (qwen4/pdl.py).
    """
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
        raise ValueError(f"moe_decode: hidden must be [T, {HIDDEN}], got {tuple(hidden.shape)}")
    rows = hidden.shape[0]
    if not 1 <= rows <= MAX_DECODE_ROWS:
        raise ValueError(f"moe_decode takes 1..{MAX_DECODE_ROWS} rows, got {rows}")
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    _check("hidden", hidden, (rows, HIDDEN), bf16)
    _check("gate_w", gate_w, (EXPERTS, HIDDEN), bf16)
    _check("shared_gate_w", shared_gate_w, (1, HIDDEN), bf16)
    _check("sh_gate_w", sh_gate_w, (INTER, HIDDEN), bf16)
    _check("sh_up_w", sh_up_w, (INTER, HIDDEN), bf16)
    _check("sh_down_w", sh_down_w, (HIDDEN, INTER), bf16)
    _check("w13", w13, (EXPERTS, 2 * INTER, HIDDEN), fp8)
    _check("w13_scale", w13_scale, (EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), torch.float32)
    _check("w2", w2, (EXPERTS, HIDDEN, INTER), fp8)
    _check("w2_scale", w2_scale, (EXPERTS, HIDDEN // GROUP, INTER // GROUP), torch.float32)
    device = hidden.device
    if counters is None:
        counters = counters_for(device)
    _check("counters", counters, (_counter_count(),), torch.int32)

    num_mb = triton.cdiv(rows, M_BLOCK)
    padded_t = num_mb * M_BLOCK
    routes = padded_t * TOPK
    r_pow2 = max(M_BLOCK * TOPK, triton.next_power_of_2(rows * TOPK))
    max_live = min(rows * TOPK, EXPERTS)
    large = rows > M_BLOCK
    few = rows <= W2_FEW_ROWS
    w13_bn = W13_BN_LARGE if large else W13_BN
    w13_stages = W13_STAGES_LARGE if large else W13_STAGES
    w2_bn = W2_BN_FEW if few else W2_BN
    w2_stages = W2_STAGES
    fuse_combine = few
    router_tiles = ROUTER_TILES
    if router_tiles < HIDDEN // GROUP:
        raise ValueError("moe_decode: the router grid must cover every 128-column group of x for its quantization")
    if HIDDEN != ROUTER_KSPLIT * ROUTER_BK:
        raise ValueError("moe_decode: each router program takes exactly one ROUTER_BK-wide K slice")
    if GROUP % w13_bn or GROUP % w2_bn:
        raise ValueError("moe_decode: an expert tile must sit inside one 128-row weight-scale block")
    logw = router_tiles * ROUTER_BN
    f32, i32 = torch.float32, torch.int32
    router_partial = torch.empty((ROUTER_KSPLIT, padded_t, logw), dtype=f32, device=device)
    logits = torch.empty((padded_t, logw), dtype=f32, device=device)
    xq = torch.empty((padded_t, HIDDEN), dtype=fp8, device=device)
    xs = torch.empty((padded_t, HIDDEN // GROUP), dtype=f32, device=device)
    topk_w = torch.empty((routes,), dtype=f32, device=device)
    top_id = torch.empty((routes,), dtype=i32, device=device)
    slot_expert = torch.empty((max_live,), dtype=i32, device=device)
    slot_count = torch.empty((max_live,), dtype=i32, device=device)
    slot_routes = torch.empty((max_live, padded_t), dtype=i32, device=device)
    num_live = torch.empty((1,), dtype=i32, device=device)
    scratch = torch.empty((2 * EXPERTS,), dtype=i32, device=device)
    act = torch.empty((routes, INTER), dtype=fp8 if large else bf16, device=device)
    act_scale = torch.empty((routes, INTER // GROUP), dtype=f32, device=device) if large else xs
    shared_act = torch.empty((padded_t, INTER), dtype=bf16, device=device)
    partial = torch.empty((routes, HIDDEN), dtype=bf16, device=device)
    shared_out = torch.empty((padded_t, HIDDEN), dtype=bf16, device=device)
    out = torch.empty((rows, HIDDEN), dtype=bf16, device=device)
    extra: dict[str, Any] = {"launch_pdl": True} if pdl else {}

    cast(Any, _router_kernel)[(router_tiles, ROUTER_KSPLIT)](
        hidden, gate_w, shared_gate_w, router_partial, logits, xq, xs, topk_w, top_id,
        slot_expert, slot_count, slot_routes, num_live, scratch, counters[:1], counters[1:1 + router_tiles], rows,
        BM=M_BLOCK, NUM_MB=num_mb, PADDED_T=padded_t, R_POW2=r_pow2, ROUTE_STRIDE=padded_t,
        H=HIDDEN, E=EXPERTS, K_TOP=TOPK, BN=ROUTER_BN, BK=ROUTER_BK, KSPLIT=ROUTER_KSPLIT,
        LOGW=logw, NUM_TILES=router_tiles, G=GROUP, USE_PDL=pdl, num_warps=ROUTER_WARPS,
        num_stages=3, **extra,
    )
    nt_shared = INTER // SHARED_BN
    cast(Any, _w13_kernel)[(nt_shared + max_live * (INTER // w13_bn),)](
        hidden, xq, xs, w13, w13_scale, sh_gate_w, sh_up_w,
        slot_expert, slot_count, slot_routes, num_live, act, act_scale, shared_act, rows,
        BM=M_BLOCK, ROUTE_STRIDE=padded_t, H=HIDDEN, I=INTER, K_TOP=TOPK, BN=w13_bn, BK=GROUP, SBN=SHARED_BN,
        NT_SHARED=nt_shared, QUANT_OUT=large, USE_PDL=pdl, num_warps=W13_WARPS, num_stages=w13_stages, **extra,
    )
    cast(Any, _w2_kernel)[((max_live + 1) * (HIDDEN // w2_bn),)](
        act, act_scale, shared_act, w2, w2_scale, sh_down_w, logits, topk_w,
        slot_expert, slot_count, slot_routes, num_live, partial, shared_out, out, counters[1 + router_tiles:], rows,
        BM=M_BLOCK, ROUTE_STRIDE=padded_t, H=HIDDEN, I=INTER, E=EXPERTS, K_TOP=TOPK, BN=w2_bn, BK=GROUP, LOGW=logw,
        PREQUANT=large, FUSE_COMBINE=fuse_combine, USE_PDL=pdl, num_warps=W2_WARPS, num_stages=w2_stages, **extra,
    )
    if not fuse_combine:
        cast(Any, _combine_kernel)[(rows, HIDDEN // W2_COMBINE_BN)](
            partial, shared_out, out,
            H=HIDDEN, K_TOP=TOPK, BN=W2_COMBINE_BN, USE_PDL=pdl, num_warps=W2_WARPS, **extra,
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
