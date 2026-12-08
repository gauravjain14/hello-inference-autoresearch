"""H200 micro-profile & prototype benchmark for step-r802-1 SpecDec verify step (B=1/8/16, rows=3/24/48).

Measures exact CUDA-graph per-component timings on H200 (cold weights beyond L2):
1. MoE decode breakdown (_router, _w13, _w2) + prototype optimizations (row-major trans loads,
   persistent/strided _w13 and _w2, shared-expert weight reuse, no-atomic combine).
2. Hyper-connection breakdown (_inject_norm, _down, _mix_up) + prototype NUM_MB weight-reusing
   _down and _mix_up (1x weight read instead of 2x/3x at rows=24/48).
3. GDN verify breakdown (in_proj, _conv, _recurrence, _gated_norm, out_proj, commit) with PDL=0 vs PDL=1.
4. Attention QKVI (4 GEMMs vs 1 fused GEMM) + 3x rms_norm_rope + scatter vs 1-kernel Triton prototype.
5. LM head + sampling at B=1, 8, 16.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import traceback
import types
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
QWEN4 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4"
BACKEND_CUDA = ROOT / "engine/resin/resin/backend/cuda"
TEST_MOE = ROOT / "engine/resin/models/cuda/tests/test_qwen4_moe_decode.py"


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    import pytest  # noqa: F401
except ImportError:
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    sys.modules["pytest"] = type(sys)("pytest")
    sys.modules["pytest"].mark = _Mark()


moe_test = load_mod(TEST_MOE, "qwen4_moe_decode_test_mod")
moe_mod = moe_test.moe_decode_ops
hyper_mod = moe_test.hyper_ops
gdn_fused = load_mod(QWEN4 / "gdn_fused.py", "qwen4_gdn_fused_mod")
norms_mod = load_mod(QWEN4 / "norms.py", "qwen4_norms_mod")
_round_bf16 = norms_mod._round_bf16
logits_sampling = load_mod(BACKEND_CUDA / "logits_sampling.py", "resin_logits_sampling_mod")


@dataclass(frozen=True)
class _RecurrentStatePool:
    states: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    layer_stride: int
    convolution_states: torch.Tensor | None = None
    convolution_source: torch.Tensor | None = None
    convolution_destination: torch.Tensor | None = None
    convolution_layer_stride: int = 0
    pending: torch.Tensor | None = None

    def for_layer(self, linear_layer: int):
        return self.source, self.destination, linear_layer * self.layer_stride


def run_safe(name, fn):
    try:
        return {"name": name, **fn()}
    except Exception as exc:
        return {"name": name, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2500:]}


def time_graph(fn, *, reps: int = 25, rounds: int = 3):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        fn()
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        graph.replay()
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))
    del graph
    return {"median_ms": round(statistics.median(times), 4), "min_ms": round(min(times), 4)}


# ---------------------------------------------------------------------------
# Prototype kernels for HC weight reuse (1x weight read across NUM_MB blocks)
# ---------------------------------------------------------------------------
@triton.jit
def _down_reuse_kernel(
    normed,
    projection,
    partials,
    counters,
    projected,
    rows,
    outputs,
    WIDTH: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    NUM_MB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    block_n = tl.program_id(0)
    split = tl.program_id(1)
    BLOCK_K: tl.constexpr = WIDTH // SPLIT
    cols = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = split * BLOCK_K + tl.arange(0, BLOCK_K)
    col_live = cols < outputs
    # Load projection weight ONCE and reuse across all NUM_MB 16-row blocks!
    weight_t = tl.trans(
        tl.load(projection + cols[:, None] * WIDTH + ks[None, :], mask=col_live[:, None], other=0.0)
    )
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    stride = rows * outputs
    for mb in tl.static_range(NUM_MB):
        row_ids = mb * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        live = row_ids < rows
        x = tl.load(normed + row_ids[:, None] * WIDTH + ks[None, :], mask=live[:, None], other=0.0)
        partial = tl.dot(x, weight_t)
        mask = live[:, None] & col_live[None, :]
        offsets = row_ids[:, None] * outputs + cols[None, :]
        tl.store(partials + split * stride + offsets, partial, mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    counter = counters + block_n
    if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:
        for mb in tl.static_range(NUM_MB):
            row_ids = mb * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
            live = row_ids < rows
            mask = live[:, None] & col_live[None, :]
            offsets = row_ids[:, None] * outputs + cols[None, :]
            total = tl.zeros([BLOCK_ROWS, BLOCK_N], dtype=tl.float32)
            for part in tl.static_range(SPLIT):
                total += tl.load(partials + part * stride + offsets, mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(projected + offsets, total.to(tl.bfloat16), mask=mask)
        tl.store(counter, 0)


@triton.jit
def _mix_up_reuse_kernel(
    projected,
    projected_stride,
    up_weight,
    normed,
    mixed,
    rows,
    HIDDEN: tl.constexpr,
    LOWRANK: tl.constexpr,
    STREAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    NUM_MB: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + tl.program_id(0) * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    inner = tl.arange(0, LOWRANK)
    # Load up_weight ONCE and reuse across all NUM_MB 16-row blocks!
    weight_t = tl.trans(tl.load(up_weight + features[:, None] * LOWRANK + inner[None, :]))
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for mb in tl.static_range(NUM_MB):
        row_ids = mb * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        live = row_ids < rows
        raw = tl.load(
            projected + row_ids[:, None] * projected_stride + inner[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
        activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
        up = tl.dot(activated, weight_t).to(tl.bfloat16).to(tl.float32)
        gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
        values = tl.load(
            normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        if USE_PDL and mb == NUM_MB - 1:
            tl.extra.cuda.gdc_launch_dependents()
        products = (gate * values).to(tl.bfloat16).to(tl.float32)
        total = tl.sum(tl.reshape(products, [BLOCK_ROWS, STREAMS, BLOCK_COLUMNS]), axis=1)
        tl.store(
            mixed + row_ids[:, None] * HIDDEN + columns[None, :],
            (total / STREAMS).to(tl.bfloat16),
            mask=live[:, None],
        )


# ---------------------------------------------------------------------------
# Prototype MoE kernels: row-major load + persistent/strided _w13 & _w2 + separate combine
# ---------------------------------------------------------------------------
@triton.jit
def _w13_proto_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, shared_gate_ptr, shared_up_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, a_ptr, as_ptr, shared_a_ptr, T,
    BM: tl.constexpr, NUM_MB: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
    K_TOP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SBN: tl.constexpr, NT_SHARED: tl.constexpr,
    ROW_MAJOR_W: tl.constexpr, PERSIST_WORKERS: tl.constexpr, QUANT_OUT: tl.constexpr, USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if pid < NT_SHARED:
        offs_n = pid * SBN + tl.arange(0, SBN)
        # Reuse shared weights across NUM_MB blocks!
        for m0 in range(0, T, BM):
            rows = m0 + tl.arange(0, BM)
            tmask = rows < T
            acc_g = tl.zeros((BM, SBN), dtype=tl.float32)
            acc_u = tl.zeros((BM, SBN), dtype=tl.float32)
            for k0 in range(0, H, BK):
                offs_k = k0 + tl.arange(0, BK)
                xt = tl.load(x_ptr + rows[:, None] * H + offs_k[None, :], mask=tmask[:, None], other=0.0)
                if ROW_MAJOR_W:
                    wg = tl.trans(tl.load(shared_gate_ptr + offs_n[:, None] * H + offs_k[None, :]))
                    wu = tl.trans(tl.load(shared_up_ptr + offs_n[:, None] * H + offs_k[None, :]))
                else:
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
        num_live = tl.load(num_live_ptr)
        total_tasks = num_live * NT
        worker = pid - NT_SHARED
        stride = PERSIST_WORKERS if PERSIST_WORKERS > 0 else total_tasks + 1
        task = worker
        while task < total_tasks:
            slot = task // NT
            n = task % NT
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
                    if ROW_MAJOR_W:
                        wg = tl.trans(tl.load(w_base + offs_n[:, None] * H + offs_k[None, :]))
                        wu = tl.trans(tl.load(w_base + (I + offs_n)[:, None] * H + offs_k[None, :]))
                    else:
                        wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None])
                        wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None])
                    sg = tl.load(s_base + gate_scale_row * (H // BK) + kb)
                    su = tl.load(s_base + up_scale_row * (H // BK) + kb)
                    acc_g += tl.dot(xt, wg) * xs[:, None] * sg
                    acc_u += tl.dot(xt, wu) * xs[:, None] * su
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
            task += stride
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _w2_persist_kernel(
    a_ptr, as_ptr, shared_a_ptr, w2_ptr, w2_scale_ptr, shared_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, partial_ptr, shared_out_ptr, out_ptr,
    counter_ptr, T,
    BM: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    K_TOP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LOGW: tl.constexpr,
    WORKERS_PER_N: tl.constexpr, ROW_MAJOR_W: tl.constexpr, FUSE_COMBINE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    n = tl.program_id(0)
    worker = tl.program_id(1)
    offs_n = n * BN + tl.arange(0, BN)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_live = tl.load(num_live_ptr)
    # Worker 0 handles shared expert (-1) plus its strided slots
    if worker == 0:
        for m0 in range(0, T, BM):
            rows = m0 + tl.arange(0, BM)
            tmask = rows < T
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, I, BK):
                offs_k = k0 + tl.arange(0, BK)
                at = tl.load(shared_a_ptr + rows[:, None] * I + offs_k[None, :], mask=tmask[:, None], other=0.0)
                if ROW_MAJOR_W:
                    wd = tl.trans(tl.load(shared_down_ptr + offs_n[:, None] * I + offs_k[None, :]))
                else:
                    wd = tl.load(shared_down_ptr + offs_n[None, :] * I + offs_k[:, None])
                acc += tl.dot(at, wd)
            down = acc.to(tl.bfloat16).to(tl.float32)
            gate_logit = tl.load(logits_ptr + rows * LOGW + E, mask=tmask, other=0.0)
            gate = (1.0 / (1.0 + tl.exp(-gate_logit))).to(tl.bfloat16).to(tl.float32)
            tl.store(shared_out_ptr + rows[:, None] * H + offs_n[None, :], (gate[:, None] * down).to(tl.bfloat16),
                     mask=tmask[:, None])
    slot = worker
    while slot < num_live:
        e = tl.load(slot_expert_ptr + slot).to(tl.int64)
        count = tl.load(slot_count_ptr + slot)
        s_ptr = w2_scale_ptr + e * ((H // BK) * (I // BK)) + ((n * BN) // BK) * (I // BK)
        if ROW_MAJOR_W:
            w_ptrs = w2_ptr + e * (H * I) + offs_n[:, None] * I + tl.arange(0, BK)[None, :]
        else:
            w_ptrs = w2_ptr + e * (H * I) + offs_n[None, :] * I + tl.arange(0, BK)[:, None]
        for m0 in range(0, count, BM):
            rows = m0 + tl.arange(0, BM)
            rmask = rows < count
            route = tl.load(slot_routes_ptr + slot * ROUTE_STRIDE + rows, mask=rmask, other=0)
            a_ptrs = a_ptr + route[:, None] * I + tl.arange(0, BK)[None, :]
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for kb in range(0, I // BK):
                at = tl.load(a_ptrs + kb * BK, mask=rmask[:, None], other=0.0)
                as_ = tl.load(as_ptr + route * (I // BK) + kb, mask=rmask, other=0.0)
                if ROW_MAJOR_W:
                    wt = tl.trans(tl.load(w_ptrs + kb * BK))
                else:
                    wt = tl.load(w_ptrs + kb * BK)
                acc += tl.dot(at, wt) * as_[:, None] * tl.load(s_ptr + kb)
            weight = tl.load(topk_w_ptr + route, mask=rmask, other=0.0)
            tl.store(partial_ptr + route[:, None] * H + offs_n[None, :], (acc * weight[:, None]).to(tl.bfloat16),
                     mask=rmask[:, None])
        slot += WORKERS_PER_N
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if FUSE_COMBINE:
        tl.debug_barrier()
        done = tl.atomic_add(counter_ptr + n, 1, sem="acq_rel", scope="gpu")
        if done == WORKERS_PER_N - 1:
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
def _combine_only_kernel(
    partial_ptr, shared_out_ptr, out_ptr, T,
    H: tl.constexpr, K_TOP: tl.constexpr, BN: tl.constexpr, USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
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


# ---------------------------------------------------------------------------
# Prototype QKVI fused norm + RoPE + KV/index store kernel
# ---------------------------------------------------------------------------
@triton.jit
def _qkvi_norm_rope_kv_store_kernel(
    qkvi_ptr,
    q_w_ptr, k_w_ptr, iq_w_ptr,
    cos_ptr, sin_ptr,
    pages_ptr, offsets_ptr, idx_rows_ptr,
    q_out_ptr, gate_out_ptr, iq_out_ptr,
    k_cache_ptr, v_cache_ptr, ik_cache_ptr,
    eps,
    TOTAL_WIDTH: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, IDX_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, IDX_DIM: tl.constexpr, ROTARY: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr, K_OFF_STRIDE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # grid = (T, Q_HEADS + KV_HEADS + KV_HEADS + IDX_HEADS + 1)
    # head_id:
    #   0 .. Q_HEADS-1: Q norm+rope + gate copy
    #   Q_HEADS .. Q_HEADS+KV_HEADS-1: K norm+rope -> k_cache[page, off, h]
    #   Q_HEADS+KV_HEADS .. Q_HEADS+2*KV_HEADS-1: V copy -> v_cache[page, off, h]
    #   Q_HEADS+2*KV_HEADS .. Q_HEADS+2*KV_HEADS+IDX_HEADS-1: IQ norm+rope -> iq_out
    #   last: IK copy -> ik_cache[idx_row]
    token = tl.program_id(0).to(tl.int64)
    hid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    base = qkvi_ptr + token * TOTAL_WIDTH
    if hid < Q_HEADS:
        h = hid
        cols = tl.arange(0, HEAD_DIM)
        half = ROTARY // 2
        rotated = cols < ROTARY
        partner = tl.where(rotated, tl.where(cols < half, cols + half, cols - half), cols)
        q_row = base + h * (2 * HEAD_DIM)
        x = tl.load(q_row + cols).to(tl.float32)
        gate = tl.load(q_row + HEAD_DIM + cols)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
        scale = 1.0 + tl.load(q_w_ptr + cols).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(q_row + partner).to(tl.float32)
        sp = 1.0 + tl.load(q_w_ptr + partner).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols < half, -np_, np_)
        rope = token * ROTARY + tl.where(rotated, cols, 0)
        c = tl.load(cos_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rotated, turned, normed).to(tl.bfloat16)
        tl.store(q_out_ptr + (token * Q_HEADS + h) * HEAD_DIM + cols, res)
        tl.store(gate_out_ptr + (token * Q_HEADS + h) * HEAD_DIM + cols, gate)
    elif hid < Q_HEADS + KV_HEADS:
        h = hid - Q_HEADS
        cols = tl.arange(0, HEAD_DIM)
        half = ROTARY // 2
        rotated = cols < ROTARY
        partner = tl.where(rotated, tl.where(cols < half, cols + half, cols - half), cols)
        k_row = base + Q_HEADS * 2 * HEAD_DIM + h * HEAD_DIM
        x = tl.load(k_row + cols).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
        scale = 1.0 + tl.load(k_w_ptr + cols).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(k_row + partner).to(tl.float32)
        sp = 1.0 + tl.load(k_w_ptr + partner).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols < half, -np_, np_)
        rope = token * ROTARY + tl.where(rotated, cols, 0)
        c = tl.load(cos_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rotated, turned, normed).to(tl.bfloat16)
        page = tl.load(pages_ptr + token).to(tl.int64)
        off = tl.load(offsets_ptr + token).to(tl.int64)
        tl.store(k_cache_ptr + page * K_PAGE_STRIDE + off * K_OFF_STRIDE + h * HEAD_DIM + cols, res)
    elif hid < Q_HEADS + 2 * KV_HEADS:
        h = hid - (Q_HEADS + KV_HEADS)
        cols = tl.arange(0, HEAD_DIM)
        v_row = base + Q_HEADS * 2 * HEAD_DIM + KV_HEADS * HEAD_DIM + h * HEAD_DIM
        v = tl.load(v_row + cols)
        page = tl.load(pages_ptr + token).to(tl.int64)
        off = tl.load(offsets_ptr + token).to(tl.int64)
        tl.store(v_cache_ptr + page * K_PAGE_STRIDE + off * K_OFF_STRIDE + h * HEAD_DIM + cols, v)
    elif hid < Q_HEADS + 2 * KV_HEADS + IDX_HEADS:
        h = hid - (Q_HEADS + 2 * KV_HEADS)
        cols = tl.arange(0, IDX_DIM)
        half = ROTARY // 2
        rotated = cols < ROTARY
        partner = tl.where(rotated, tl.where(cols < half, cols + half, cols - half), cols)
        iq_row = base + Q_HEADS * 2 * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + h * IDX_DIM
        x = tl.load(iq_row + cols).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / IDX_DIM + eps)
        scale = 1.0 + tl.load(iq_w_ptr + cols).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(iq_row + partner).to(tl.float32)
        sp = 1.0 + tl.load(iq_w_ptr + partner).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols < half, -np_, np_)
        rope = token * ROTARY + tl.where(rotated, cols, 0)
        c = tl.load(cos_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rotated, turned, normed).to(tl.bfloat16)
        tl.store(iq_out_ptr + (token * IDX_HEADS + h) * IDX_DIM + cols, res)
    else:
        cols = tl.arange(0, IDX_DIM)
        ik_row = base + Q_HEADS * 2 * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + IDX_HEADS * IDX_DIM
        ik = tl.load(ik_row + cols)
        idx_row = tl.load(idx_rows_ptr + token).to(tl.int64)
        tl.store(ik_cache_ptr + idx_row * IDX_DIM + cols, ik)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def bench_moe():
    out = {}
    layers = 8
    counters = moe_mod.counters_for("cuda")
    for rows in (3, 16, 24, 48):
        def _one(r=rows):
            # Build 8 cold layers
            experts = [moe_test._operands(r, "cuda", seed=500 + i) for i in range(layers)]
            # Also build correlated inputs: 3 rows per request share base hidden + small noise
            x_corr = []
            for i in range(layers):
                b = max(1, r // 3)
                base = torch.randn(b, 2048, device="cuda", dtype=torch.bfloat16) * 0.4
                rep = base[:, None, :].expand(b, 3, 2048).reshape(-1, 2048)[:r]
                noise = torch.randn(r, 2048, device="cuda", dtype=torch.bfloat16) * 0.08
                x_corr.append((rep + noise).contiguous())

            # Measure baseline full moe_decode (pdl=True / pdl=False, uniform & correlated)
            def run_base(pdl, corr=False):
                def body():
                    for i, ops in enumerate(experts):
                        inp = x_corr[i] if corr else ops[0]
                        moe_mod.moe_decode(inp, *ops[1:], counters=counters, pdl=pdl)
                return body

            res = {}
            for tag, pdl, corr in (
                ("base_pdl1_unif", True, False),
                ("base_pdl0_unif", False, False),
                ("base_pdl1_corr", True, True),
            ):
                t = time_graph(run_base(pdl, corr))
                res[tag] = {
                    "us_per_L": round(t["median_ms"] * 1000.0 / layers, 2),
                    "ms_40L": round(t["median_ms"] * 40.0 / layers, 3),
                }

            # Per-kernel breakdown + prototype experiments for r in (24, 48)
            if r in (24, 48):
                H, E, I, K_TOP, G = 2048, 256, 512, 8, 128
                BM = 16
                num_mb = triton.cdiv(r, BM)
                padded_t = num_mb * BM
                routes = padded_t * K_TOP
                r_pow2 = max(BM * K_TOP, triton.next_power_of_2(r * K_TOP))
                max_live = min(r * K_TOP, E)
                logw = moe_mod.ROUTER_TILES * moe_mod.ROUTER_BN
                f32, i32, bf16, fp8 = torch.float32, torch.int32, torch.bfloat16, torch.float8_e4m3fn

                # Pre-allocate per-layer intermediate buffers so each kernel can be timed in isolation
                bufs = []
                live_counts = []
                for i, ops in enumerate(experts):
                    inp = ops[0]
                    gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13s, w2, w2s = ops[1:]
                    bdict = dict(
                        inp=inp, gate_w=gate_w, sh_gate_w=sh_gate_w, sh_g=sh_g, sh_u=sh_u, sh_d=sh_d,
                        w13=w13, w13s=w13s, w2=w2, w2s=w2s,
                        router_partial=torch.empty((8, padded_t, logw), dtype=f32, device="cuda"),
                        logits=torch.empty((padded_t, logw), dtype=f32, device="cuda"),
                        xq=torch.empty((padded_t, H), dtype=fp8, device="cuda"),
                        xs=torch.empty((padded_t, H // G), dtype=f32, device="cuda"),
                        topk_w=torch.empty((routes,), dtype=f32, device="cuda"),
                        top_id=torch.empty((routes,), dtype=i32, device="cuda"),
                        slot_expert=torch.empty((max_live,), dtype=i32, device="cuda"),
                        slot_count=torch.empty((max_live,), dtype=i32, device="cuda"),
                        slot_routes=torch.empty((max_live, padded_t), dtype=i32, device="cuda"),
                        num_live=torch.empty((1,), dtype=i32, device="cuda"),
                        scratch=torch.empty((2 * E,), dtype=i32, device="cuda"),
                        act=torch.empty((routes, I), dtype=fp8, device="cuda"),
                        act_scale=torch.empty((routes, I // G), dtype=f32, device="cuda"),
                        shared_act=torch.empty((padded_t, I), dtype=bf16, device="cuda"),
                        partial=torch.empty((routes, H), dtype=bf16, device="cuda"),
                        shared_out=torch.empty((padded_t, H), dtype=bf16, device="cuda"),
                        out=torch.empty((r, H), dtype=bf16, device="cuda"),
                    )
                    # Populate router & w13 once
                    moe_mod._router_kernel[(moe_mod.ROUTER_TILES, 8)](
                        inp, gate_w, sh_gate_w, bdict["router_partial"], bdict["logits"],
                        bdict["xq"], bdict["xs"], bdict["topk_w"], bdict["top_id"],
                        bdict["slot_expert"], bdict["slot_count"], bdict["slot_routes"],
                        bdict["num_live"], bdict["scratch"], counters[:1], counters[1:1 + moe_mod.ROUTER_TILES], r,
                        BM=BM, NUM_MB=num_mb, PADDED_T=padded_t, R_POW2=r_pow2, ROUTE_STRIDE=padded_t,
                        H=H, E=E, K_TOP=K_TOP, BN=16, BK=256, KSPLIT=8, LOGW=logw,
                        NUM_TILES=moe_mod.ROUTER_TILES, G=G, USE_PDL=False, num_warps=8, num_stages=3,
                    )
                    live_counts.append(int(bdict["num_live"].item()))
                    moe_mod._w13_kernel[(32 + max_live * 4,)](
                        inp, bdict["xq"], bdict["xs"], w13, w13s, sh_g, sh_u,
                        bdict["slot_expert"], bdict["slot_count"], bdict["slot_routes"], bdict["num_live"],
                        bdict["act"], bdict["act_scale"], bdict["shared_act"], r,
                        BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, K_TOP=K_TOP, BN=128, BK=G, SBN=16,
                        NT_SHARED=32, QUANT_OUT=True, USE_PDL=False, num_warps=4, num_stages=3,
                    )
                    bufs.append(bdict)
                torch.cuda.synchronize()
                res["avg_num_live_unif"] = round(sum(live_counts) / len(live_counts), 1)

                # Time router alone
                def run_router():
                    for b in bufs:
                        moe_mod._router_kernel[(moe_mod.ROUTER_TILES, 8)](
                            b["inp"], b["gate_w"], b["sh_gate_w"], b["router_partial"], b["logits"],
                            b["xq"], b["xs"], b["topk_w"], b["top_id"],
                            b["slot_expert"], b["slot_count"], b["slot_routes"],
                            b["num_live"], b["scratch"], counters[:1], counters[1:1 + moe_mod.ROUTER_TILES], r,
                            BM=BM, NUM_MB=num_mb, PADDED_T=padded_t, R_POW2=r_pow2, ROUTE_STRIDE=padded_t,
                            H=H, E=E, K_TOP=K_TOP, BN=16, BK=256, KSPLIT=8, LOGW=logw,
                            NUM_TILES=moe_mod.ROUTER_TILES, G=G, USE_PDL=False, num_warps=8, num_stages=3,
                        )
                t_r = time_graph(run_router)
                res["only_router_us"] = round(t_r["median_ms"] * 1000.0 / layers, 2)

                # Time baseline w13 alone
                def run_w13_base():
                    for b in bufs:
                        moe_mod._w13_kernel[(32 + max_live * 4,)](
                            b["inp"], b["xq"], b["xs"], b["w13"], b["w13s"], b["sh_g"], b["sh_u"],
                            b["slot_expert"], b["slot_count"], b["slot_routes"], b["num_live"],
                            b["act"], b["act_scale"], b["shared_act"], r,
                            BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, K_TOP=K_TOP, BN=128, BK=G, SBN=16,
                            NT_SHARED=32, QUANT_OUT=True, USE_PDL=False, num_warps=4, num_stages=3,
                        )
                res["only_w13_base_us"] = round(time_graph(run_w13_base)["median_ms"] * 1000.0 / layers, 2)
                ref_act0 = bufs[0]["act"].clone()
                ref_as0 = bufs[0]["act_scale"].clone()

                # Sweep prototype w13 configs
                w13_variants = {}
                for tag, rm, pw, nw, ns in (
                    ("rm_w4_s3", True, 0, 4, 3),
                    ("rm_w4_s4", True, 0, 4, 4),
                    ("rm_w8_s3", True, 0, 8, 3),
                    ("rm_p264_w4_s3", True, 264, 4, 3),
                    ("rm_p528_w4_s3", True, 528, 4, 3),
                    ("col_p264_w4_s3", False, 264, 4, 3),
                ):
                    grid_sz = (32 + pw) if pw > 0 else (32 + max_live * 4)
                    def _w13v(rm=rm, pw=pw, nw=nw, ns=ns, gs=grid_sz):
                        for b in bufs:
                            _w13_proto_kernel[(gs,)](
                                b["inp"], b["xq"], b["xs"], b["w13"], b["w13s"], b["sh_g"], b["sh_u"],
                                b["slot_expert"], b["slot_count"], b["slot_routes"], b["num_live"],
                                b["act"], b["act_scale"], b["shared_act"], r,
                                BM=BM, NUM_MB=num_mb, ROUTE_STRIDE=padded_t, H=H, I=I, K_TOP=K_TOP,
                                BN=128, BK=G, SBN=16, NT_SHARED=32, ROW_MAJOR_W=rm, PERSIST_WORKERS=pw,
                                QUANT_OUT=True, USE_PDL=False, num_warps=nw, num_stages=ns,
                            )
                    _w13v()
                    torch.cuda.synchronize()
                    a_diff = (bufs[0]["act"].float() - ref_act0.float()).abs().max().item()
                    w13_variants[tag] = {
                        "us_per_L": round(time_graph(_w13v)["median_ms"] * 1000.0 / layers, 2),
                        "max_diff": round(a_diff, 6),
                    }
                res["w13_proto_us"] = w13_variants
                # Restore base w13 outputs before w2 benchmark
                run_w13_base()
                torch.cuda.synchronize()

                # Time baseline w2 alone
                def run_w2_base():
                    for b in bufs:
                        moe_mod._w2_kernel[((max_live + 1) * (H // 64),)](
                            b["act"], b["act_scale"], b["shared_act"], b["w2"], b["w2s"], b["sh_d"],
                            b["logits"], b["topk_w"], b["slot_expert"], b["slot_count"], b["slot_routes"],
                            b["num_live"], b["partial"], b["shared_out"], b["out"],
                            counters[1 + moe_mod.ROUTER_TILES:], r,
                            BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, E=E, K_TOP=K_TOP, BN=64, BK=G,
                            LOGW=logw, PREQUANT=True, USE_PDL=False, num_warps=4, num_stages=4,
                        )
                res["only_w2_base_us"] = round(time_graph(run_w2_base)["median_ms"] * 1000.0 / layers, 2)

                # Verify proto w2 parity on layer 0 & sweep variants
                ref_out0 = bufs[0]["out"].clone()
                w2_variants = {}
                for tag, bn, wpn, rm, fc, nw, ns in (
                    ("bn64_w8_rm_fc", 64, 8, True, True, 4, 4),
                    ("bn64_w16_rm_fc", 64, 16, True, True, 4, 4),
                    ("bn64_w16_col_fc", 64, 16, False, True, 4, 4),
                    ("bn64_w8_rm_sepcomb", 64, 8, True, False, 4, 4),
                    ("bn64_w16_rm_sepcomb", 64, 16, True, False, 4, 4),
                    ("bn128_w16_rm_fc", 128, 16, True, True, 4, 4),
                    ("bn128_w16_rm_sepcomb", 128, 16, True, False, 4, 4),
                    ("bn128_w32_rm_sepcomb", 128, 32, True, False, 4, 4),
                ):
                    nt = H // bn
                    def _w2v(bn=bn, nt=nt, wpn=wpn, rm=rm, fc=fc, nw=nw, ns=ns):
                        for b in bufs:
                            _w2_persist_kernel[(nt, wpn)](
                                b["act"], b["act_scale"], b["shared_act"], b["w2"], b["w2s"], b["sh_d"],
                                b["logits"], b["topk_w"], b["slot_expert"], b["slot_count"], b["slot_routes"],
                                b["num_live"], b["partial"], b["shared_out"], b["out"],
                                counters[1 + moe_mod.ROUTER_TILES:], r,
                                BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, E=E, K_TOP=K_TOP, BN=bn, BK=G,
                                LOGW=logw, WORKERS_PER_N=wpn, ROW_MAJOR_W=rm, FUSE_COMBINE=fc,
                                USE_PDL=False, num_warps=nw, num_stages=ns,
                            )
                            if not fc:
                                _combine_only_kernel[(r, H // 256)](
                                    b["partial"], b["shared_out"], b["out"], r,
                                    H=H, K_TOP=K_TOP, BN=256, USE_PDL=False, num_warps=4,
                                )
                    _w2v()
                    torch.cuda.synchronize()
                    max_diff = (bufs[0]["out"].float() - ref_out0.float()).abs().max().item()
                    t_v = time_graph(_w2v)
                    w2_variants[tag] = {
                        "us_per_L": round(t_v["median_ms"] * 1000.0 / layers, 2),
                        "max_diff_vs_base": round(max_diff, 6),
                    }
                res["w2_proto"] = w2_variants
                del bufs

            del experts, x_corr
            torch.cuda.empty_cache()
            return res

        out[str(rows)] = run_safe(f"moe_{rows}", _one)
    return out


def bench_hyper():
    out = {}
    layers = 16
    scale_calls = 87.0 / layers  # 40*2 + 1 target + 6 MTP = 87 HC calls per spec step
    hc_counters = hyper_mod.counters_for("cuda")
    for rows in (3, 24, 48):
        def _one(r=rows):
            hc = moe_test.hyper_weights(layers, "cuda")
            hs_init = (torch.randn(r, 4 * 2048, device="cuda") * 0.5).bfloat16()
            block_out = (torch.randn(r, 2048, device="cuda") * 0.5).bfloat16()
            logits_init = (torch.randn(r, 4, device="cuda") * 0.5).bfloat16()

            def run_base(pdl):
                def body():
                    hs = hs_init
                    pending = (block_out, logits_init)
                    for nw, proj, up in hc:
                        hs, mixed, logits = hyper_mod.hyper_decode(
                            hs, pending, norm_weight=nw, eps=1e-6, streams=4,
                            projection=proj, up_weight=up, pdl=pdl, counters=hc_counters,
                        )
                        pending = (mixed, logits)
                    return pending[0]
                return body

            res = {}
            for tag, pdl in (("base_pdl1", True), ("base_pdl0", False)):
                t = time_graph(run_base(pdl))
                res[tag] = {
                    "us_per_call": round(t["median_ms"] * 1000.0 / layers, 2),
                    "ms_87calls": round(t["median_ms"] * scale_calls, 3),
                }

            # Individual kernel breakdown
            normed_buf = torch.empty_like(hs_init)
            proj_buf = torch.empty((r, 260), dtype=torch.bfloat16, device="cuda")
            partials_buf = torch.empty((16, r, 260), dtype=torch.float32, device="cuda")
            mixed_buf = torch.empty((r, 2048), dtype=torch.bfloat16, device="cuda")
            num_mb = triton.cdiv(r, 16)

            def only_inject():
                for nw, _, _ in hc:
                    hyper_mod.inject_norm(hs_init, (block_out, logits_init), nw, 1e-6, 4, pdl=False)
            def only_down_base():
                for _, proj, _ in hc:
                    hyper_mod.down_projection(normed_buf, proj, counters=hc_counters, pdl=False)
            def only_mix_base():
                for _, _, up in hc:
                    hyper_mod.mix_up(proj_buf[:, :256], up, normed_buf, 4, pdl=False)

            res["breakdown_us"] = {
                "inject_norm": round(time_graph(only_inject)["median_ms"] * 1000.0 / layers, 2),
                "down_base": round(time_graph(only_down_base)["median_ms"] * 1000.0 / layers, 2),
                "mix_up_base": round(time_graph(only_mix_base)["median_ms"] * 1000.0 / layers, 2),
            }

            # Prototype NUM_MB weight-reusing _down_reuse_kernel + _mix_up_reuse_kernel
            def run_reuse(pdl):
                extra = {"launch_pdl": True} if pdl else {}
                def body():
                    hs = hs_init
                    pending = (block_out, logits_init)
                    for nw, proj, up in hc:
                        hs, normed = hyper_mod.inject_norm(hs, pending, nw, 1e-6, 4, pdl=pdl)
                        outputs = proj.shape[0]
                        projected = torch.empty((r, outputs), dtype=torch.bfloat16, device="cuda")
                        partials = torch.empty((16, r, outputs), dtype=torch.float32, device="cuda")
                        _down_reuse_kernel[(triton.cdiv(outputs, 16), 16)](
                            normed, proj, partials, hc_counters, projected, r, outputs,
                            WIDTH=8192, SPLIT=16, BLOCK_ROWS=16, NUM_MB=num_mb, BLOCK_N=16,
                            USE_PDL=pdl, num_warps=4, **extra,
                        )
                        mixed = torch.empty((r, 2048), dtype=torch.bfloat16, device="cuda")
                        _mix_up_reuse_kernel[(2048 // 16,)](
                            projected, projected.stride(0), up, normed, mixed, r,
                            HIDDEN=2048, LOWRANK=256, STREAMS=4, BLOCK_ROWS=16, NUM_MB=num_mb,
                            BLOCK_COLUMNS=16, USE_PDL=pdl, num_warps=4, **extra,
                        )
                        pending = (mixed, projected[:, 256:])
                    return pending[0]
                return body

            # Parity check of reuse vs base
            ref_m = run_base(True)()
            new_m = run_reuse(True)()
            torch.cuda.synchronize()
            max_diff = (ref_m.float() - new_m.float()).abs().max().item()
            t_reuse = time_graph(run_reuse(True))
            res["reuse_pdl1"] = {
                "us_per_call": round(t_reuse["median_ms"] * 1000.0 / layers, 2),
                "ms_87calls": round(t_reuse["median_ms"] * scale_calls, 3),
                "max_diff_vs_base": round(max_diff, 6),
            }
            del hc
            torch.cuda.empty_cache()
            return res

        out[str(rows)] = run_safe(f"hyper_{rows}", _one)
    return out


def bench_gdn():
    H, HV, K, V, W, L, T = 16, 32, 128, 128, 4, 30, 3
    C = 2 * H * K + HV * V  # 8192
    PROJ = C + HV * V + 2 * HV  # 12352
    EPS = 1e-6
    out = {}
    torch.manual_seed(42)
    conv_w = [(torch.randn(C, 1, W, device="cuda") * 0.2).bfloat16() for _ in range(L)]
    A_log = [(torch.rand(HV, device="cuda") * 2.0 - 1.0).bfloat16() for _ in range(L)]
    dt_bias = [(torch.randn(HV, device="cuda") * 0.5).bfloat16() for _ in range(L)]
    norm_w = [(1.0 + torch.randn(V, device="cuda") * 0.1).bfloat16() for _ in range(L)]
    # 8 distinct in_proj/out_proj layers (beyond L2) to estimate 30L GEMM cost accurately
    in_w = [(torch.randn(PROJ, 2048, device="cuda") * 0.02).bfloat16() for _ in range(8)]
    out_w = [(torch.randn(2048, HV * V, device="cuda") * 0.02).bfloat16() for _ in range(8)]

    for B in (1, 8, 16):
        def _one(batch=B):
            slots = batch + 4
            state_elems = L * HV * K * V
            conv_elems = L * C * (W - 1)
            st = (torch.randn(slots, state_elems, device="cuda") * 0.05).float()
            cv = (torch.randn(slots, conv_elems, device="cuda") * 0.1).bfloat16()
            src = torch.arange(batch, device="cuda", dtype=torch.long)
            dst = src.clone()
            committed = src.clone()
            accepted = torch.tensor([i % T for i in range(batch)], device="cuda", dtype=torch.long)
            projs = [torch.randn(batch * T, PROJ, device="cuda", dtype=torch.bfloat16) * 0.2 for _ in range(L)]
            pend = torch.empty((L, batch, T - 1, HV, K + V + 2), dtype=torch.float32, device="cuda")
            cp = torch.empty((L, batch, T, C), dtype=torch.bfloat16, device="cuda")
            pool = _RecurrentStatePool(
                st, src * state_elems, dst * state_elems, HV * K * V,
                convolution_states=cv, convolution_source=src * conv_elems,
                convolution_destination=dst * conv_elems, convolution_layer_stride=C * (W - 1),
                pending=pend,
            )

            res = {}
            for pdl_val in ("0", "1"):
                os.environ["RESIN_QWEN4_GDN_PDL"] = pdl_val
                def run_verify():
                    for layer in range(L):
                        gdn_fused.gdn_fused_verify(
                            projs[layer], conv_w[layer], A_log[layer], dt_bias[layer],
                            norm_w[layer], EPS, pool, layer, cp[layer],
                            batch=batch, tokens=T, num_key_heads=H, num_value_heads=HV,
                            key_dim=K, value_dim=V, block_v=32,
                        )
                def run_commit():
                    gdn_fused.gdn_verify_commit(
                        pool, cp, L, pool.destination, committed * state_elems, committed * conv_elems,
                        accepted, num_value_heads=HV, key_dim=K, value_dim=V, conv_dim=C, conv_width=W, block_v=32,
                    )
                res[f"verify_30L_pdl{pdl_val}_ms"] = time_graph(run_verify)["median_ms"]
                res[f"commit_30L_pdl{pdl_val}_ms"] = time_graph(run_commit)["median_ms"]

            x_in = torch.randn(batch * T, 2048, device="cuda", dtype=torch.bfloat16)
            x_mid = torch.randn(batch * T, HV * V, device="cuda", dtype=torch.bfloat16)
            t_in = time_graph(lambda: [F.linear(x_in, w) for w in in_w])["median_ms"]
            t_out = time_graph(lambda: [F.linear(x_mid, w) for w in out_w])["median_ms"]
            res["in_proj_30L_ms"] = round(t_in * 30.0 / 8.0, 4)
            res["out_proj_30L_ms"] = round(t_out * 30.0 / 8.0, 4)
            del st, cv, projs, pend, cp
            torch.cuda.empty_cache()
            return res

        out[str(B)] = run_safe(f"gdn_b{B}", _one)
    return out


def bench_attn_qkvi():
    out = {}
    layers = 4
    scale = 12.0 / layers  # 10 target + 2 MTP
    H = 2048
    QH, KVH, HD = 16, 2, 256
    IH, ID, ROT = 4, 128, 64
    W_Q, W_K, W_V, W_I = QH * 2 * HD, KVH * HD, KVH * HD, (IH + 1) * ID  # 8192, 512, 512, 640
    W_TOT = W_Q + W_K + W_V + W_I  # 9856
    w_all = [torch.randn(W_TOT, H, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(layers)]
    w_q = [w[:W_Q].contiguous() for w in w_all]
    w_k = [w[W_Q:W_Q + W_K].contiguous() for w in w_all]
    w_v = [w[W_Q + W_K:W_Q + W_K + W_V].contiguous() for w in w_all]
    w_i = [w[W_Q + W_K + W_V:].contiguous() for w in w_all]
    w_o = [torch.randn(H, QH * HD, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(layers)]
    q_nw = [torch.randn(HD, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(layers)]
    k_nw = [torch.randn(HD, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(layers)]
    iq_nw = [torch.randn(ID, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(layers)]

    k_cache = torch.empty((128, 32, KVH, HD), device="cuda", dtype=torch.bfloat16)
    v_cache = torch.empty((128, 32, KVH, HD), device="cuda", dtype=torch.bfloat16)
    ik_cache = torch.empty((4096, ID), device="cuda", dtype=torch.bfloat16)

    for rows in (3, 24, 48):
        def _one(r=rows):
            x = torch.randn(r, H, device="cuda", dtype=torch.bfloat16) * 0.2
            cos = torch.randn(r, 1, 1, ROT, device="cuda", dtype=torch.bfloat16)
            sin = torch.randn(r, 1, 1, ROT, device="cuda", dtype=torch.bfloat16)
            pages = torch.arange(r, device="cuda", dtype=torch.long) % 128
            offs = torch.arange(r, device="cuda", dtype=torch.long) % 32
            idx_rows = torch.arange(r, device="cuda", dtype=torch.long)

            def unfused_qkvi():
                for i in range(layers):
                    q, g = F.linear(x, w_q[i]).view(r, 1, QH, 2 * HD).chunk(2, dim=-1)
                    k = F.linear(x, w_k[i]).view(r, 1, KVH, HD)
                    v = F.linear(x, w_v[i]).view(r, 1, KVH, HD)
                    q = norms_mod.rms_norm_rope(q, q_nw[i], 1e-6, cos, sin)
                    k = norms_mod.rms_norm_rope(k, k_nw[i], 1e-6, cos, sin)
                    proj = F.linear(x, w_i[i])
                    iq = proj[..., :IH * ID].reshape(r, 1, IH, ID)
                    iq = norms_mod.rms_norm_rope(iq, iq_nw[i], 1e-6, cos, sin)
                    ik = proj[..., IH * ID:]
                    k_cache[pages, offs] = k[:, 0]
                    v_cache[pages, offs] = v[:, 0]
                    ik_cache[idx_rows] = ik

            def fused_qkvi():
                cos2 = cos.reshape(r, ROT)
                sin2 = sin.reshape(r, ROT)
                for i in range(layers):
                    proj = F.linear(x, w_all[i])
                    q_out = torch.empty((r, QH, HD), device="cuda", dtype=torch.bfloat16)
                    g_out = torch.empty((r, QH, HD), device="cuda", dtype=torch.bfloat16)
                    iq_out = torch.empty((r, IH, ID), device="cuda", dtype=torch.bfloat16)
                    _qkvi_norm_rope_kv_store_kernel[(r, QH + 2 * KVH + IH + 1)](
                        proj, q_nw[i], k_nw[i], iq_nw[i], cos2, sin2,
                        pages, offs, idx_rows, q_out, g_out, iq_out,
                        k_cache, v_cache, ik_cache, 1e-6,
                        TOTAL_WIDTH=W_TOT, Q_HEADS=QH, KV_HEADS=KVH, IDX_HEADS=IH,
                        HEAD_DIM=HD, IDX_DIM=ID, ROTARY=ROT,
                        K_PAGE_STRIDE=k_cache.stride(0), K_OFF_STRIDE=k_cache.stride(1),
                        USE_PDL=True, num_warps=4, launch_pdl=True,
                    )

            x_o = torch.randn(r, QH * HD, device="cuda", dtype=torch.bfloat16)
            t_u = time_graph(unfused_qkvi)["median_ms"]
            t_f = time_graph(fused_qkvi)["median_ms"]
            t_o = time_graph(lambda: [F.linear(x_o, w) for w in w_o])["median_ms"]
            return {
                "unfused_12L_ms": round(t_u * scale, 4),
                "fused_12L_ms": round(t_f * scale, 4),
                "saved_12L_ms": round((t_u - t_f) * scale, 4),
                "o_proj_12L_ms": round(t_o * scale, 4),
            }

        out[str(rows)] = run_safe(f"attn_{rows}", _one)
    return out


def bench_lm_head_and_sampling():
    V, H = 248320, 2048
    lm_w = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.01
    out = {}
    for B in (1, 8, 16):
        def _one(batch=B):
            h0 = torch.randn(batch, H, device="cuda", dtype=torch.bfloat16)
            h1 = torch.randn(batch, H, device="cuda", dtype=torch.bfloat16)
            hv = torch.randn(batch * 3, H, device="cuda", dtype=torch.bfloat16)
            t_lm = time_graph(lambda: (F.linear(h0, lm_w), F.linear(h1, lm_w), F.linear(hv, lm_w)))["median_ms"]

            l0 = torch.randn(batch, V, dtype=torch.bfloat16, device="cuda")
            l1 = torch.randn(batch, V, dtype=torch.bfloat16, device="cuda")
            lv = torch.randn(batch * 3, V, dtype=torch.bfloat16, device="cuda")
            temps = torch.ones(batch, dtype=torch.float32, device="cuda")
            seeds = torch.arange(batch, dtype=torch.int64, device="cuda")
            offs = torch.zeros(batch, dtype=torch.int64, device="cuda")
            mask = torch.zeros(batch, dtype=torch.bool, device="cuda")
            temps3 = torch.ones(batch * 3, dtype=torch.float32, device="cuda")
            seeds3 = torch.arange(batch * 3, dtype=torch.int64, device="cuda")
            offs3 = torch.zeros(batch * 3, dtype=torch.int64, device="cuda")
            mask3 = torch.zeros(batch * 3, dtype=torch.bool, device="cuda")
            t_s = time_graph(lambda: (
                logits_sampling.sample_logits(l0, temps, seeds, offs, mask, filter_state=None),
                logits_sampling.sample_logits(l1, temps, seeds, offs + 32, mask, filter_state=None),
                logits_sampling.sample_logits(lv, temps3, seeds3, offs3, mask3, filter_state=None),
            ))["median_ms"]
            return {"lm_head_3calls_ms": t_lm, "sample_3calls_ms": t_s}

        out[str(B)] = run_safe(f"lm_b{B}", _one)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "device": torch.cuda.get_device_name(),
        "moe": bench_moe(),
        "hyper": bench_hyper(),
        "gdn": bench_gdn(),
        "attn_qkvi": bench_attn_qkvi(),
        "lm_head_sampling": bench_lm_head_and_sampling(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
