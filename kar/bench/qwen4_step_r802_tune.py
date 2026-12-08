"""H200 focused kernel tuning & parity benchmark for step-r802-1:
1. MoE _w2 (non-persistent BN=128 vs persistent w32/w64 vs BN=256 + evict_first + sepcomb PDL)
   and _w13 (evict_first + shared-expert NUM_MB reuse) at rows=3, 16, 24, 48.
2. Hyper-connections: cuBLAS F.linear + _gate_mean vs pipelined single-dot Triton (BLOCK_ROWS=16/32/64)
   at rows=3, 16, 24, 48.
3. GDN verify: 2-kernel fused recurrence+gated_norm (BV=128, num_warps=4/8, evict_first) vs 3-kernel BV=32
   at B=1, 8, 16.
4. Attention QKVI: 1 fused GEMM + 1 Triton qkvi_norm_rope_kv_store vs 4 GEMMs + 3x rms_norm_rope + scatter
   at rows=3, 24, 48.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
QWEN4 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4"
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


# ===========================================================================
# 1. MoE _w13 & _w2 tuned kernels
# ===========================================================================
@triton.jit
def _w13_tuned_kernel(
    x_ptr, xq_ptr, xs_ptr, w13_ptr, w13_scale_ptr, shared_gate_ptr, shared_up_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, a_ptr, as_ptr, shared_a_ptr, T,
    BM: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr, K_TOP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, SBN: tl.constexpr, NT_SHARED: tl.constexpr,
    EVICT_W: tl.constexpr, QUANT_OUT: tl.constexpr, USE_PDL: tl.constexpr,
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
                    if EVICT_W:
                        wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None], eviction_policy="evict_first")
                        wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None], eviction_policy="evict_first")
                    else:
                        wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None])
                        wu = tl.load(w_base + (I + offs_n)[None, :] * H + offs_k[:, None])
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
def _w2_sep_direct_kernel(
    a_ptr, as_ptr, shared_a_ptr, w2_ptr, w2_scale_ptr, shared_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, partial_ptr, shared_out_ptr, T,
    BM: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    K_TOP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LOGW: tl.constexpr,
    PREQUANT: tl.constexpr, EVICT_W: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Direct (non-persistent) W2 with BN=128, ZERO atomics, ZERO barriers."""
    pid = tl.program_id(0)
    NT: tl.constexpr = H // BN
    n = pid % NT
    slot = pid // NT - 1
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
                    if EVICT_W:
                        wt = tl.trans(tl.load(w_ptrs + kb * BK, eviction_policy="evict_first"))
                    else:
                        wt = tl.trans(tl.load(w_ptrs + kb * BK))
                    if PREQUANT:
                        as_ = tl.load(as_ptr + route * (I // BK) + kb, mask=rmask, other=0.0)
                        acc += tl.dot(at, wt) * as_[:, None] * tl.load(s_ptr + kb)
                    else:
                        af = at.to(tl.float32)
                        sc = tl.maximum(tl.max(tl.abs(af), 1), 1e-10) / 448.0
                        aq = tl.clamp(af / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
                        acc += tl.dot(aq, wt) * sc[:, None] * tl.load(s_ptr + kb)
                if USE_PDL and m0 + BM >= count:
                    tl.extra.cuda.gdc_launch_dependents()
                weight = tl.load(topk_w_ptr + route, mask=rmask, other=0.0)
                tl.store(partial_ptr + route[:, None] * H + offs_n[None, :], (acc * weight[:, None]).to(tl.bfloat16),
                         mask=rmask[:, None])


@triton.jit
def _w2_sep_persist_kernel(
    a_ptr, as_ptr, shared_a_ptr, w2_ptr, w2_scale_ptr, shared_down_ptr, logits_ptr, topk_w_ptr,
    slot_expert_ptr, slot_count_ptr, slot_routes_ptr, num_live_ptr, partial_ptr, shared_out_ptr, T,
    BM: tl.constexpr, ROUTE_STRIDE: tl.constexpr, H: tl.constexpr, I: tl.constexpr, E: tl.constexpr,
    K_TOP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LOGW: tl.constexpr,
    WORKERS_PER_N: tl.constexpr, EVICT_W: tl.constexpr, USE_PDL: tl.constexpr,
):
    n = tl.program_id(0)
    worker = tl.program_id(1)
    offs_n = n * BN + tl.arange(0, BN)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    num_live = tl.load(num_live_ptr)
    if worker == 0:
        for m0 in range(0, T, BM):
            rows = m0 + tl.arange(0, BM)
            tmask = rows < T
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, I, BK):
                offs_k = k0 + tl.arange(0, BK)
                at = tl.load(shared_a_ptr + rows[:, None] * I + offs_k[None, :], mask=tmask[:, None], other=0.0)
                wd = tl.trans(tl.load(shared_down_ptr + offs_n[:, None] * I + offs_k[None, :]))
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
        w_ptrs = w2_ptr + e * (H * I) + offs_n[:, None] * I + tl.arange(0, BK)[None, :]
        for m0 in range(0, count, BM):
            rows = m0 + tl.arange(0, BM)
            rmask = rows < count
            route = tl.load(slot_routes_ptr + slot * ROUTE_STRIDE + rows, mask=rmask, other=0)
            a_ptrs = a_ptr + route[:, None] * I + tl.arange(0, BK)[None, :]
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for kb in range(0, I // BK):
                at = tl.load(a_ptrs + kb * BK, mask=rmask[:, None], other=0.0)
                as_ = tl.load(as_ptr + route * (I // BK) + kb, mask=rmask, other=0.0)
                if EVICT_W:
                    wt = tl.trans(tl.load(w_ptrs + kb * BK, eviction_policy="evict_first"))
                else:
                    wt = tl.trans(tl.load(w_ptrs + kb * BK))
                acc += tl.dot(at, wt) * as_[:, None] * tl.load(s_ptr + kb)
            weight = tl.load(topk_w_ptr + route, mask=rmask, other=0.0)
            tl.store(partial_ptr + route[:, None] * H + offs_n[None, :], (acc * weight[:, None]).to(tl.bfloat16),
                     mask=rmask[:, None])
        slot += WORKERS_PER_N
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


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


# ===========================================================================
# 2. Hyper-connection pipelined single-dot Triton kernels (BM = 16 / 32 / 64)
# ===========================================================================
@triton.jit
def _down_pipe_kernel(
    normed, projection, partials, counters, projected, rows, outputs,
    WIDTH: tl.constexpr, SPLIT: tl.constexpr, BK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, BLOCK_N: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Pipelined single-dot down projection: each CTA handles ALL rows (BLOCK_ROWS >= rows),
    looping over K slice in BK chunks with num_stages pipelining -> 1x weight read, 0 reg spill."""
    block_n = tl.program_id(0)
    split = tl.program_id(1)
    SLICE_K: tl.constexpr = WIDTH // SPLIT
    cols = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_live = cols < outputs
    row_ids = tl.arange(0, BLOCK_ROWS)
    live = row_ids < rows
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros([BLOCK_ROWS, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, SLICE_K, BK):
        ks = split * SLICE_K + k0 + tl.arange(0, BK)
        w = tl.load(
            projection + cols[:, None] * WIDTH + ks[None, :],
            mask=col_live[:, None], other=0.0, eviction_policy="evict_first",
        )
        x = tl.load(normed + row_ids[:, None] * WIDTH + ks[None, :], mask=live[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    mask = live[:, None] & col_live[None, :]
    offsets = row_ids[:, None] * outputs + cols[None, :]
    if SPLIT == 1:
        tl.store(projected + offsets, acc.to(tl.bfloat16), mask=mask)
    else:
        stride = rows * outputs
        tl.store(partials + split * stride + offsets, acc, mask=mask)
        tl.debug_barrier()
        counter = counters + block_n
        if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:
            total = tl.zeros([BLOCK_ROWS, BLOCK_N], dtype=tl.float32)
            for part in tl.static_range(SPLIT):
                total += tl.load(partials + part * stride + offsets, mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(projected + offsets, total.to(tl.bfloat16), mask=mask)
            tl.store(counter, 0)


@triton.jit
def _mix_up_pipe_kernel(
    projected, projected_stride, up_weight, normed, mixed, rows,
    HIDDEN: tl.constexpr, LOWRANK: tl.constexpr, BK: tl.constexpr, STREAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Pipelined single-dot mix_up: 1 wave of CTAs, loads up_weight ONCE in BK chunks!"""
    row_ids = tl.arange(0, BLOCK_ROWS)
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + tl.program_id(0) * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    live = row_ids < rows
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros([BLOCK_ROWS, STREAMS * BLOCK_COLUMNS], dtype=tl.float32)
    for k0 in range(0, LOWRANK, BK):
        ks = k0 + tl.arange(0, BK)
        raw = tl.load(
            projected + row_ids[:, None] * projected_stride + ks[None, :],
            mask=live[:, None], other=0.0,
        ).to(tl.float32)
        scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
        activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
        w = tl.load(up_weight + features[:, None] * LOWRANK + ks[None, :], eviction_policy="evict_first")
        acc += tl.dot(activated, tl.trans(w))
    up = acc.to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
    values = tl.load(
        normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :],
        mask=live[:, None], other=0.0,
    ).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    products = (gate * values).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(tl.reshape(products, [BLOCK_ROWS, STREAMS, BLOCK_COLUMNS]), axis=1)
    tl.store(
        mixed + row_ids[:, None] * HIDDEN + columns[None, :],
        (total / STREAMS).to(tl.bfloat16),
        mask=live[:, None],
    )


# ===========================================================================
# 3. GDN 2-kernel fused verify (BV=128 recurrence + gated_rms_norm in ONE kernel!)
# ===========================================================================
@triton.jit
def _recurrence_verify_fused_norm_kernel(
    mixed, proj, proj_stride, A_log, dt_bias, norm_weight,
    states, source, destination, layer_offset,
    pending, pending_batch_stride, out, scale, eps,
    Z_OFF: tl.constexpr, A_OFF: tl.constexpr, B_OFF: tl.constexpr,
    T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    EVICT_S: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Fused full-V (BV=128) T-token GDN verify recurrence + gated RMSNorm (eliminates
    separate _gated_rms_norm_proj_kernel and 4x redundant q/k/beta/g loads at B>=4)."""
    i_nh = tl.program_id(0)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    nw = tl.load(norm_weight + o_v).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    head = i_hv * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    src = tl.load(source + i_n) + layer_offset + head
    dst = tl.load(destination + i_n) + layer_offset + head
    if EVICT_S:
        b_h = tl.load(states + src + tile, eviction_policy="evict_first")
    else:
        b_h = tl.load(states + src + tile)
    conv_dim: tl.constexpr = 2 * H * K + HV * V
    for t in tl.static_range(T):
        row_idx = i_n.to(tl.int64) * T + t
        row = mixed + row_idx * conv_dim
        b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(row + H * K + i_h * K + o_k).to(tl.float32)
        b_v = tl.load(row + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        prow = proj + row_idx * proj_stride
        b_beta = (
            tl.sigmoid(tl.load(prow + B_OFF + i_hv).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + bias
        b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        if t > 0:
            slot = (
                pending
                + i_n.to(tl.int64) * pending_batch_stride
                + ((t - 1) * HV + i_hv).to(tl.int64) * (K + V + 2)
            )
            tl.store(slot + o_k, b_k)
            tl.store(slot + K + o_v, b_v)
            tl.store(slot + K + V, b_g)
            tl.store(slot + K + V + 1, b_beta)
        b_h *= tl.exp(b_g)
        b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
        b_h += b_k[:, None] * b_v[None, :]
        if t == 0:
            if EVICT_S:
                tl.store(states + dst + tile, b_h, eviction_policy="evict_first")
            else:
                tl.store(states + dst + tile, b_h)
        b_o = tl.sum(b_h * b_q[:, None], 0).to(tl.bfloat16).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
        normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
        normed = (nw * normed).to(tl.bfloat16).to(tl.float32)
        gate = tl.load(prow + Z_OFF + i_hv * V + o_v).to(tl.float32)
        tl.store(
            out + (row_idx * HV + i_hv) * V + o_v,
            (normed * tl.sigmoid(gate)).to(out.dtype.element_ty),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


# ===========================================================================
# 4. Fixed QKVI fused norm + RoPE + KV/index store kernel
# ===========================================================================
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
    token = tl.program_id(0).to(tl.int64)
    hid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    base = qkvi_ptr + token * TOTAL_WIDTH
    half: tl.constexpr = ROTARY // 2
    if hid < Q_HEADS:
        h = hid
        cols_h = tl.arange(0, HEAD_DIM)
        rot_h = cols_h < ROTARY
        part_h = tl.where(rot_h, tl.where(cols_h < half, cols_h + half, cols_h - half), cols_h)
        q_row = base + h * (2 * HEAD_DIM)
        x = tl.load(q_row + cols_h).to(tl.float32)
        gate = tl.load(q_row + HEAD_DIM + cols_h)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
        scale = 1.0 + tl.load(q_w_ptr + cols_h).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(q_row + part_h).to(tl.float32)
        sp = 1.0 + tl.load(q_w_ptr + part_h).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols_h < half, -np_, np_)
        rope = token * ROTARY + tl.where(rot_h, cols_h, 0)
        c = tl.load(cos_ptr + rope, mask=rot_h, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rot_h, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rot_h, turned, normed).to(tl.bfloat16)
        tl.store(q_out_ptr + (token * Q_HEADS + h) * HEAD_DIM + cols_h, res)
        tl.store(gate_out_ptr + (token * Q_HEADS + h) * HEAD_DIM + cols_h, gate)
    elif hid < Q_HEADS + KV_HEADS:
        h = hid - Q_HEADS
        cols_k = tl.arange(0, HEAD_DIM)
        rot_k = cols_k < ROTARY
        part_k = tl.where(rot_k, tl.where(cols_k < half, cols_k + half, cols_k - half), cols_k)
        k_row = base + Q_HEADS * 2 * HEAD_DIM + h * HEAD_DIM
        x = tl.load(k_row + cols_k).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
        scale = 1.0 + tl.load(k_w_ptr + cols_k).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(k_row + part_k).to(tl.float32)
        sp = 1.0 + tl.load(k_w_ptr + part_k).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols_k < half, -np_, np_)
        rope = token * ROTARY + tl.where(rot_k, cols_k, 0)
        c = tl.load(cos_ptr + rope, mask=rot_k, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rot_k, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rot_k, turned, normed).to(tl.bfloat16)
        page = tl.load(pages_ptr + token).to(tl.int64)
        off = tl.load(offsets_ptr + token).to(tl.int64)
        tl.store(k_cache_ptr + page * K_PAGE_STRIDE + off * K_OFF_STRIDE + h * HEAD_DIM + cols_k, res)
    elif hid < Q_HEADS + 2 * KV_HEADS:
        h = hid - (Q_HEADS + KV_HEADS)
        cols_v = tl.arange(0, HEAD_DIM)
        v_row = base + Q_HEADS * 2 * HEAD_DIM + KV_HEADS * HEAD_DIM + h * HEAD_DIM
        v = tl.load(v_row + cols_v)
        page = tl.load(pages_ptr + token).to(tl.int64)
        off = tl.load(offsets_ptr + token).to(tl.int64)
        tl.store(v_cache_ptr + page * K_PAGE_STRIDE + off * K_OFF_STRIDE + h * HEAD_DIM + cols_v, v)
    elif hid < Q_HEADS + 2 * KV_HEADS + IDX_HEADS:
        h = hid - (Q_HEADS + 2 * KV_HEADS)
        cols_iq = tl.arange(0, IDX_DIM)
        rot_iq = cols_iq < ROTARY
        part_iq = tl.where(rot_iq, tl.where(cols_iq < half, cols_iq + half, cols_iq - half), cols_iq)
        iq_row = base + Q_HEADS * 2 * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + h * IDX_DIM
        x = tl.load(iq_row + cols_iq).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / IDX_DIM + eps)
        scale = 1.0 + tl.load(iq_w_ptr + cols_iq).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(iq_row + part_iq).to(tl.float32)
        sp = 1.0 + tl.load(iq_w_ptr + part_iq).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols_iq < half, -np_, np_)
        rope = token * ROTARY + tl.where(rot_iq, cols_iq, 0)
        c = tl.load(cos_ptr + rope, mask=rot_iq, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rot_iq, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rot_iq, turned, normed).to(tl.bfloat16)
        tl.store(iq_out_ptr + (token * IDX_HEADS + h) * IDX_DIM + cols_iq, res)
    else:
        cols_ik = tl.arange(0, IDX_DIM)
        ik_row = base + Q_HEADS * 2 * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + IDX_HEADS * IDX_DIM
        ik = tl.load(ik_row + cols_ik)
        idx_row = tl.load(idx_rows_ptr + token).to(tl.int64)
        tl.store(ik_cache_ptr + idx_row * IDX_DIM + cols_ik, ik)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def tune_moe():
    out = {}
    layers = 8
    counters = moe_mod.counters_for("cuda")
    H, E, I, K_TOP, G = 2048, 256, 512, 8, 128
    BM = 16
    for rows in (3, 16, 24, 48):
        def _one(r=rows):
            experts = [moe_test._operands(r, "cuda", seed=600 + i) for i in range(layers)]
            num_mb = triton.cdiv(r, BM)
            padded_t = num_mb * BM
            routes = padded_t * K_TOP
            r_pow2 = max(BM * K_TOP, triton.next_power_of_2(r * K_TOP))
            max_live = min(r * K_TOP, E)
            large = r > BM
            logw = moe_mod.ROUTER_TILES * moe_mod.ROUTER_BN
            f32, i32, bf16, fp8 = torch.float32, torch.int32, torch.bfloat16, torch.float8_e4m3fn

            bufs = []
            for ops in experts:
                inp = ops[0]
                gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13s, w2, w2s = ops[1:]
                bufs.append(dict(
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
                    act=torch.empty((routes, I), dtype=fp8 if large else bf16, device="cuda"),
                    act_scale=torch.empty((routes, I // G), dtype=f32, device="cuda"),
                    shared_act=torch.empty((padded_t, I), dtype=bf16, device="cuda"),
                    partial=torch.empty((routes, H), dtype=bf16, device="cuda"),
                    shared_out=torch.empty((padded_t, H), dtype=bf16, device="cuda"),
                    out=torch.empty((r, H), dtype=bf16, device="cuda"),
                ))

            res = {}
            # Baseline full moe_decode
            def run_base():
                o = None
                for ops in experts:
                    o = moe_mod.moe_decode(*ops, counters=counters, pdl=True)
                return o
            ref0 = moe_mod.moe_decode(*experts[0], counters=counters, pdl=True)
            t_base = time_graph(run_base)["median_ms"]
            res["base_full_us"] = round(t_base * 1000.0 / layers, 2)
            res["base_40L_ms"] = round(t_base * 40.0 / layers, 3)

            # Test full pipelines with new _w13 (evict_first) + new _w2 (direct vs persist + sepcomb + PDL)
            w13_bn = 128 if large else 32
            w13_st = 3 if large else 4
            configs = []
            if large:
                configs = [
                    ("direct_bn128_ev0_pdl1", "direct", 128, 0, False, True, 4, 4),
                    ("direct_bn128_ev1_pdl1", "direct", 128, 0, True, True, 4, 4),
                    ("direct_bn128_ev1_s3_pdl1", "direct", 128, 0, True, True, 4, 3),
                    ("direct_bn128_ev1_w8_pdl1", "direct", 128, 0, True, True, 8, 3),
                    ("persist_bn128_w32_ev1_pdl1", "persist", 128, 32, True, True, 4, 4),
                    ("persist_bn128_w64_ev1_pdl1", "persist", 128, 64, True, True, 4, 4),
                    ("persist_bn128_w32_ev1_pdl0", "persist", 128, 32, True, False, 4, 4),
                    ("direct_bn128_ev1_pdl0", "direct", 128, 0, True, False, 4, 4),
                ]
            else:
                configs = [
                    ("direct_bn64_ev1_pdl1", "direct", 64, 0, True, True, 4, 3),
                    ("direct_bn128_ev1_pdl1", "direct", 128, 0, True, True, 4, 3),
                    ("direct_bn128_ev1_s4_pdl1", "direct", 128, 0, True, True, 4, 4),
                ]

            for tag, kind, w2_bn, wpn, ev, pdl, nw, ns in configs:
                extra = {"launch_pdl": True} if pdl else {}
                def _run(kind=kind, w2_bn=w2_bn, wpn=wpn, ev=ev, pdl=pdl, nw=nw, ns=ns, extra=extra):
                    for b in bufs:
                        moe_mod._router_kernel[(moe_mod.ROUTER_TILES, 8)](
                            b["inp"], b["gate_w"], b["sh_gate_w"], b["router_partial"], b["logits"],
                            b["xq"], b["xs"], b["topk_w"], b["top_id"],
                            b["slot_expert"], b["slot_count"], b["slot_routes"],
                            b["num_live"], b["scratch"], counters[:1], counters[1:1 + moe_mod.ROUTER_TILES], r,
                            BM=BM, NUM_MB=num_mb, PADDED_T=padded_t, R_POW2=r_pow2, ROUTE_STRIDE=padded_t,
                            H=H, E=E, K_TOP=K_TOP, BN=16, BK=256, KSPLIT=8, LOGW=logw,
                            NUM_TILES=moe_mod.ROUTER_TILES, G=G, USE_PDL=pdl, num_warps=8, num_stages=3, **extra,
                        )
                        _w13_tuned_kernel[(32 + max_live * (I // w13_bn),)](
                            b["inp"], b["xq"], b["xs"], b["w13"], b["w13s"], b["sh_g"], b["sh_u"],
                            b["slot_expert"], b["slot_count"], b["slot_routes"], b["num_live"],
                            b["act"], b["act_scale"], b["shared_act"], r,
                            BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, K_TOP=K_TOP, BN=w13_bn, BK=G, SBN=16,
                            NT_SHARED=32, EVICT_W=ev, QUANT_OUT=large, USE_PDL=pdl,
                            num_warps=4, num_stages=w13_st, **extra,
                        )
                        if kind == "direct":
                            _w2_sep_direct_kernel[((max_live + 1) * (H // w2_bn),)](
                                b["act"], b["act_scale"], b["shared_act"], b["w2"], b["w2s"], b["sh_d"],
                                b["logits"], b["topk_w"], b["slot_expert"], b["slot_count"], b["slot_routes"],
                                b["num_live"], b["partial"], b["shared_out"], r,
                                BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, E=E, K_TOP=K_TOP, BN=w2_bn, BK=G,
                                LOGW=logw, PREQUANT=large, EVICT_W=ev, USE_PDL=pdl,
                                num_warps=nw, num_stages=ns, **extra,
                            )
                        else:
                            _w2_sep_persist_kernel[(H // w2_bn, wpn)](
                                b["act"], b["act_scale"], b["shared_act"], b["w2"], b["w2s"], b["sh_d"],
                                b["logits"], b["topk_w"], b["slot_expert"], b["slot_count"], b["slot_routes"],
                                b["num_live"], b["partial"], b["shared_out"], r,
                                BM=BM, ROUTE_STRIDE=padded_t, H=H, I=I, E=E, K_TOP=K_TOP, BN=w2_bn, BK=G,
                                LOGW=logw, WORKERS_PER_N=wpn, EVICT_W=ev, USE_PDL=pdl,
                                num_warps=nw, num_stages=ns, **extra,
                            )
                        _combine_only_kernel[(r, H // 256)](
                            b["partial"], b["shared_out"], b["out"], r,
                            H=H, K_TOP=K_TOP, BN=256, USE_PDL=pdl, num_warps=4, **extra,
                        )
                _run()
                torch.cuda.synchronize()
                diff = (bufs[0]["out"].float() - ref0.float()).abs().max().item()
                t = time_graph(_run)["median_ms"]
                res[tag] = {
                    "us_per_L": round(t * 1000.0 / layers, 2),
                    "ms_40L": round(t * 40.0 / layers, 3),
                    "max_diff": round(diff, 6),
                }
            del bufs, experts
            torch.cuda.empty_cache()
            return res
        out[str(rows)] = run_safe(f"moe_{rows}", _one)
    return out


def tune_hyper():
    out = {}
    layers = 16
    scale = 87.0 / layers
    hc_counters = hyper_mod.counters_for("cuda")
    for rows in (3, 16, 24, 48):
        def _one(r=rows):
            hc = moe_test.hyper_weights(layers, "cuda")
            hc_padded = [(nw, hyper_mod.pad_projection(proj), proj, up) for nw, proj, up in hc]
            hs_init = (torch.randn(r, 4 * 2048, device="cuda") * 0.5).bfloat16()
            block_out = (torch.randn(r, 2048, device="cuda") * 0.5).bfloat16()
            logits_init = (torch.randn(r, 4, device="cuda") * 0.5).bfloat16()

            def run_base():
                hs = hs_init
                pending = (block_out, logits_init)
                for nw, _, proj, up in hc_padded:
                    hs, mixed, logits = hyper_mod.hyper_decode(
                        hs, pending, norm_weight=nw, eps=1e-6, streams=4,
                        projection=proj, up_weight=up, pdl=True, counters=hc_counters,
                    )
                    pending = (mixed, logits)
                return pending[0]
            ref = run_base()
            t_base = time_graph(run_base)["median_ms"]
            res = {
                "base_pdl1": {"us": round(t_base * 1000.0 / layers, 2), "ms_87": round(t_base * scale, 3)}
            }

            # Variant A: cuBLAS F.linear (padded 272) + silu + cuBLAS up + _gate_mean_kernel
            def run_cublas():
                hs = hs_init
                pending = (block_out, logits_init)
                for nw, pad_proj, proj, up in hc_padded:
                    hs, normed = hyper_mod.inject_norm(hs, pending, nw, 1e-6, 4, pdl=False)
                    proj_out = F.linear(normed, pad_proj)[:, :proj.shape[0]]
                    up_out = F.linear(F.silu(proj_out[:, :256] / 4), up)
                    mixed = torch.empty((r, 2048), dtype=torch.bfloat16, device="cuda")
                    hyper_mod._gate_mean_kernel[(r, 1)](
                        up_out, normed, mixed, HIDDEN=2048, STREAMS=4, BLOCK_COLUMNS=2048,
                        USE_PDL=False, num_warps=8,
                    )
                    pending = (mixed, proj_out[:, 256:])
                return pending[0]
            out_cb = run_cublas()
            torch.cuda.synchronize()
            t_cb = time_graph(run_cublas)["median_ms"]
            res["cublas_gate"] = {
                "us": round(t_cb * 1000.0 / layers, 2),
                "ms_87": round(t_cb * scale, 3),
                "max_diff": round((out_cb.float() - ref.float()).abs().max().item(), 6),
            }

            # Variant B: Pipelined single-dot Triton (_down_pipe_kernel + _mix_up_pipe_kernel)
            bm = max(16, triton.next_power_of_2(r))
            for tag, split, dn, d_bk, m_bk, m_bc, pdl, nw, ns in (
                ("pipe_s8_n32_bk128_mbk64_pdl1", 8, 32, 128, 64, 16, True, 4, 3),
                ("pipe_s16_n32_bk128_mbk64_pdl1", 16, 32, 128, 64, 16, True, 4, 3),
                ("pipe_s8_n32_bk256_mbk128_pdl1", 8, 32, 256, 128, 16, True, 4, 3),
                ("pipe_s16_n16_bk256_mbk128_pdl1", 16, 16, 256, 128, 16, True, 4, 3),
                ("pipe_s8_n32_bk128_mbk64_pdl0", 8, 32, 128, 64, 16, False, 4, 3),
            ):
                extra = {"launch_pdl": True} if pdl else {}
                def _run(split=split, dn=dn, d_bk=d_bk, m_bk=m_bk, m_bc=m_bc, pdl=pdl, nw=nw, ns=ns, extra=extra):
                    hs = hs_init
                    pending = (block_out, logits_init)
                    for nw_, _, proj, up in hc_padded:
                        hs, normed = hyper_mod.inject_norm(hs, pending, nw_, 1e-6, 4, pdl=pdl)
                        outputs = proj.shape[0]
                        projected = torch.empty((r, outputs), dtype=torch.bfloat16, device="cuda")
                        partials = torch.empty((split, r, outputs), dtype=torch.float32, device="cuda")
                        _down_pipe_kernel[(triton.cdiv(outputs, dn), split)](
                            normed, proj, partials, hc_counters, projected, r, outputs,
                            WIDTH=8192, SPLIT=split, BK=d_bk, BLOCK_ROWS=bm, BLOCK_N=dn,
                            USE_PDL=pdl, num_warps=nw, num_stages=ns, **extra,
                        )
                        mixed = torch.empty((r, 2048), dtype=torch.bfloat16, device="cuda")
                        _mix_up_pipe_kernel[(2048 // m_bc,)](
                            projected, projected.stride(0), up, normed, mixed, r,
                            HIDDEN=2048, LOWRANK=256, BK=m_bk, STREAMS=4, BLOCK_ROWS=bm,
                            BLOCK_COLUMNS=m_bc, USE_PDL=pdl, num_warps=nw, num_stages=ns, **extra,
                        )
                        pending = (mixed, projected[:, 256:])
                    return pending[0]
                out_p = _run()
                torch.cuda.synchronize()
                t_p = time_graph(_run)["median_ms"]
                res[tag] = {
                    "us": round(t_p * 1000.0 / layers, 2),
                    "ms_87": round(t_p * scale, 3),
                    "max_diff": round((out_p.float() - ref.float()).abs().max().item(), 6),
                }

            # Variant C: Hybrid cuBLAS down + pipelined Triton mix_up (1 kernel instead of silu+cuBLAS+gate_mean!)
            def run_hybrid():
                hs = hs_init
                pending = (block_out, logits_init)
                for nw_, pad_proj, proj, up in hc_padded:
                    hs, normed = hyper_mod.inject_norm(hs, pending, nw_, 1e-6, 4, pdl=False)
                    proj_out = F.linear(normed, pad_proj)[:, :proj.shape[0]]
                    mixed = torch.empty((r, 2048), dtype=torch.bfloat16, device="cuda")
                    _mix_up_pipe_kernel[(2048 // 16,)](
                        proj_out, proj_out.stride(0), up, normed, mixed, r,
                        HIDDEN=2048, LOWRANK=256, BK=64, STREAMS=4, BLOCK_ROWS=bm,
                        BLOCK_COLUMNS=16, USE_PDL=False, num_warps=4, num_stages=3,
                    )
                    pending = (mixed, proj_out[:, 256:])
                return pending[0]
            out_hy = run_hybrid()
            torch.cuda.synchronize()
            t_hy = time_graph(run_hybrid)["median_ms"]
            res["hybrid_cbdown_trimix"] = {
                "us": round(t_hy * 1000.0 / layers, 2),
                "ms_87": round(t_hy * scale, 3),
                "max_diff": round((out_hy.float() - ref.float()).abs().max().item(), 6),
            }

            del hc, hc_padded
            torch.cuda.empty_cache()
            return res
        out[str(rows)] = run_safe(f"hyper_{rows}", _one)
    return out


def tune_gdn():
    H, HV, K, V, W, L, T = 16, 32, 128, 128, 4, 30, 3
    C = 2 * H * K + HV * V
    PROJ = C + HV * V + 2 * HV
    EPS = 1e-6
    out = {}
    torch.manual_seed(42)
    conv_w = [(torch.randn(C, 1, W, device="cuda") * 0.2).bfloat16() for _ in range(L)]
    A_log = [(torch.rand(HV, device="cuda") * 2.0 - 1.0).bfloat16() for _ in range(L)]
    dt_bias = [(torch.randn(HV, device="cuda") * 0.5).bfloat16() for _ in range(L)]
    norm_w = [(1.0 + torch.randn(V, device="cuda") * 0.1).bfloat16() for _ in range(L)]

    for B in (1, 8, 16):
        def _one(batch=B):
            slots = batch + 4
            state_elems = L * HV * K * V
            conv_elems = L * C * (W - 1)
            st0 = (torch.randn(slots, state_elems, device="cuda") * 0.05).float()
            cv0 = (torch.randn(slots, conv_elems, device="cuda") * 0.1).bfloat16()
            src = torch.arange(batch, device="cuda", dtype=torch.long)
            dst = src.clone()
            projs = [torch.randn(batch * T, PROJ, device="cuda", dtype=torch.bfloat16) * 0.2 for _ in range(L)]
            pend = torch.empty((L, batch, T - 1, HV, K + V + 2), dtype=torch.float32, device="cuda")
            cp = torch.empty((L, batch, T, C), dtype=torch.bfloat16, device="cuda")

            os.environ["RESIN_QWEN4_GDN_PDL"] = "1"
            st = st0.clone()
            pool = _RecurrentStatePool(
                st, src * state_elems, dst * state_elems, HV * K * V,
                convolution_states=cv0, convolution_source=src * conv_elems,
                convolution_destination=dst * conv_elems, convolution_layer_stride=C * (W - 1),
                pending=pend,
            )
            def run_base():
                outs = []
                for layer in range(L):
                    outs.append(gdn_fused.gdn_fused_verify(
                        projs[layer], conv_w[layer], A_log[layer], dt_bias[layer],
                        norm_w[layer], EPS, pool, layer, cp[layer],
                        batch=batch, tokens=T, num_key_heads=H, num_value_heads=HV,
                        key_dim=K, value_dim=V, block_v=32,
                    ))
                return outs[-1]
            ref_last = run_base()
            ref_st = st.clone()
            res = {"base_bv32_pdl1_ms": time_graph(run_base)["median_ms"]}

            for tag, nw, ev, pdl in (
                ("fused_bv128_w4_ev0_pdl1", 4, False, True),
                ("fused_bv128_w8_ev0_pdl1", 8, False, True),
                ("fused_bv128_w4_ev1_pdl1", 4, True, True),
                ("fused_bv128_w8_ev1_pdl1", 8, True, True),
                ("fused_bv128_w4_ev1_pdl0", 4, True, False),
            ):
                extra = {"launch_pdl": True} if pdl else {}
                st_t = st0.clone()
                def _run(nw=nw, ev=ev, pdl=pdl, extra=extra, st_t=st_t):
                    out_l = None
                    for layer in range(L):
                        mixed = torch.empty((batch, T, C), dtype=torch.bfloat16, device="cuda")
                        gdn_fused._conv_verify_kernel[(triton.cdiv(C, 1024), batch)](
                            projs[layer], projs[layer].stride(0), conv_w[layer],
                            cv0, src * conv_elems, layer * C * (W - 1), cp[layer], mixed,
                            T=T, C=C, W=W, BC=1024, USE_PDL=pdl, num_warps=4, **extra,
                        )
                        out_l = torch.empty((batch, T, HV * V), dtype=torch.bfloat16, device="cuda")
                        _recurrence_verify_fused_norm_kernel[(batch * HV,)](
                            mixed, projs[layer], projs[layer].stride(0),
                            A_log[layer], dt_bias[layer], norm_w[layer],
                            st_t, src * state_elems, dst * state_elems, layer * HV * K * V,
                            pend[layer], pend[layer].stride(0), out_l, K**-0.5, EPS,
                            Z_OFF=C, A_OFF=C + HV * V, B_OFF=C + HV * V + HV,
                            T=T, H=H, HV=HV, K=K, V=V, EVICT_S=ev, USE_PDL=pdl,
                            num_warps=nw, **extra,
                        )
                    return out_l
                st_t.copy_(st0)
                got_last = _run()
                torch.cuda.synchronize()
                out_diff = (got_last.float() - ref_last.float()).abs().max().item()
                st_diff = (st_t - ref_st).abs().max().item()
                res[tag] = {
                    "ms": time_graph(_run)["median_ms"],
                    "out_diff": round(out_diff, 6),
                    "st_diff": round(st_diff, 6),
                }
            del st0, cv0, st, projs, pend, cp
            torch.cuda.empty_cache()
            return res
        out[str(B)] = run_safe(f"gdn_b{B}", _one)
    return out


def tune_attn_qkvi():
    out = {}
    layers = 4
    scale = 12.0 / layers
    H, QH, KVH, HD, IH, ID, ROT = 2048, 16, 2, 256, 4, 128, 64
    W_Q, W_K, W_V, W_I = QH * 2 * HD, KVH * HD, KVH * HD, (IH + 1) * ID
    W_TOT = W_Q + W_K + W_V + W_I
    w_all = [torch.randn(W_TOT, H, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(layers)]
    w_q = [w[:W_Q].contiguous() for w in w_all]
    w_k = [w[W_Q:W_Q + W_K].contiguous() for w in w_all]
    w_v = [w[W_Q + W_K:W_Q + W_K + W_V].contiguous() for w in w_all]
    w_i = [w[W_Q + W_K + W_V:].contiguous() for w in w_all]
    q_nw = [torch.randn(HD, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(layers)]
    k_nw = [torch.randn(HD, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(layers)]
    iq_nw = [torch.randn(ID, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(layers)]

    k_cache_u = torch.zeros((128, 32, KVH, HD), device="cuda", dtype=torch.bfloat16)
    v_cache_u = torch.zeros((128, 32, KVH, HD), device="cuda", dtype=torch.bfloat16)
    ik_cache_u = torch.zeros((4096, ID), device="cuda", dtype=torch.bfloat16)
    k_cache_f = torch.zeros_like(k_cache_u)
    v_cache_f = torch.zeros_like(v_cache_u)
    ik_cache_f = torch.zeros_like(ik_cache_u)

    for rows in (3, 24, 48):
        def _one(r=rows):
            x = torch.randn(r, H, device="cuda", dtype=torch.bfloat16) * 0.2
            cos = torch.randn(r, 1, 1, ROT, device="cuda", dtype=torch.bfloat16)
            sin = torch.randn(r, 1, 1, ROT, device="cuda", dtype=torch.bfloat16)
            pages = torch.arange(r, device="cuda", dtype=torch.long) % 128
            offs = torch.arange(r, device="cuda", dtype=torch.long) % 32
            idx_rows = torch.arange(r, device="cuda", dtype=torch.long)

            def unfused():
                q_last = g_last = iq_last = None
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
                    k_cache_u[pages, offs] = k[:, 0]
                    v_cache_u[pages, offs] = v[:, 0]
                    ik_cache_u[idx_rows] = ik
                    q_last, g_last, iq_last = q[:, 0], g[:, 0], iq[:, 0]
                return q_last, g_last, iq_last

            def fused():
                cos2 = cos.reshape(r, ROT)
                sin2 = sin.reshape(r, ROT)
                q_out = g_out = iq_out = None
                for i in range(layers):
                    proj = F.linear(x, w_all[i])
                    q_out = torch.empty((r, QH, HD), device="cuda", dtype=torch.bfloat16)
                    g_out = torch.empty((r, QH, HD), device="cuda", dtype=torch.bfloat16)
                    iq_out = torch.empty((r, IH, ID), device="cuda", dtype=torch.bfloat16)
                    _qkvi_norm_rope_kv_store_kernel[(r, QH + 2 * KVH + IH + 1)](
                        proj, q_nw[i], k_nw[i], iq_nw[i], cos2, sin2,
                        pages, offs, idx_rows, q_out, g_out, iq_out,
                        k_cache_f, v_cache_f, ik_cache_f, 1e-6,
                        TOTAL_WIDTH=W_TOT, Q_HEADS=QH, KV_HEADS=KVH, IDX_HEADS=IH,
                        HEAD_DIM=HD, IDX_DIM=ID, ROTARY=ROT,
                        K_PAGE_STRIDE=k_cache_f.stride(0), K_OFF_STRIDE=k_cache_f.stride(1),
                        USE_PDL=True, num_warps=4, launch_pdl=True,
                    )
                return q_out, g_out, iq_out

            qu, gu, iqu = unfused()
            qf, gf, iqf = fused()
            torch.cuda.synchronize()
            t_u = time_graph(unfused)["median_ms"]
            t_f = time_graph(fused)["median_ms"]
            return {
                "unfused_12L_ms": round(t_u * scale, 4),
                "fused_12L_ms": round(t_f * scale, 4),
                "saved_12L_ms": round((t_u - t_f) * scale, 4),
                "q_diff": round((qu.float() - qf.float()).abs().max().item(), 6),
                "g_diff": round((gu.float() - gf.float()).abs().max().item(), 6),
                "iq_diff": round((iqu.float() - iqf.float()).abs().max().item(), 6),
                "k_diff": round((k_cache_u[pages, offs].float() - k_cache_f[pages, offs].float()).abs().max().item(), 6),
                "v_diff": round((v_cache_u[pages, offs].float() - v_cache_f[pages, offs].float()).abs().max().item(), 6),
                "ik_diff": round((ik_cache_u[idx_rows].float() - ik_cache_f[idx_rows].float()).abs().max().item(), 6),
            }
        out[str(rows)] = run_safe(f"attn_{rows}", _one)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = {
        "device": torch.cuda.get_device_name(),
        "moe": tune_moe(),
        "hyper": tune_hyper(),
        "gdn": tune_gdn(),
        "attn_qkvi": tune_attn_qkvi(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
