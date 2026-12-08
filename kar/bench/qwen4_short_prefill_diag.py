"""H200 diagnostic for Qwen4 short cache-hit prefill (T=10, context=2048) and decode-step bottlenecks.

Measures on real H200 hardware at Qwen4-35B-A3B-FP8 exact geometry:
1. Full 40-layer short-prefill (T=10, context=2048) wall time vs GPU time breakdown:
   - 30x GDN (in_proj, StateLayout.causal_conv, gdn_varlen_recurrent, output)
   - 10x QSA (proj+norm+rope, kv/index write, block_scores, select_from_scores, qsa_decode, o_proj)
   - 40x breakable prefill layer graph regions (bucket=16: copy+zero + graph.replay)
   - 1x full-step CUDA-graphed T=16 short prefill (floor if all 40 layers are graphed!)
2. HC weight-reuse prototype (_down_kernel & _mix_up_kernel at rows=16, 24, 48).
3. QSA select_from_scores (torch.topk over 10240 cols vs fast complete-bounded top-512 at complete=512..576).
4. MoE decode at rows=16, 24, 32, 48 (for k=1 vs k=2 comparison at b=8 and b=16).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
import traceback
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
QWEN4 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4"


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Stub package hierarchy so qwen4 modules import cleanly without native resin build.
for pkg in ("resin_models_cuda", "resin_models_cuda.qwen4", "resin_models_cuda.qwen3_5"):
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [str(QWEN4)] if pkg.endswith("qwen4") else []
        sys.modules[pkg] = m

pdl_mod = load_mod(QWEN4 / "pdl.py", "resin_models_cuda.qwen4.pdl")
norms_mod = load_mod(QWEN4 / "norms.py", "resin_models_cuda.qwen4.norms")
hyper_mod = load_mod(QWEN4 / "hyper.py", "resin_models_cuda.qwen4.hyper")
moe_mod = load_mod(QWEN4 / "moe.py", "resin_models_cuda.qwen4.moe")
moe_decode_mod = load_mod(QWEN4 / "moe_decode.py", "resin_models_cuda.qwen4.moe_decode")
gdn_prefill_mod = load_mod(QWEN4 / "gdn_prefill.py", "resin_models_cuda.qwen4.gdn_prefill")
qsa_scores_mod = load_mod(QWEN4 / "qsa_scores.py", "resin_models_cuda.qwen4.qsa_scores")
qsa_decode_mod = load_mod(QWEN4 / "qsa_decode.py", "resin_models_cuda.qwen4.qsa_decode")
packing_mod = load_mod(QWEN4 / "packing.py", "resin_models_cuda.qwen4.packing")


def run_safe(name, fn):
    try:
        return {"name": name, **fn()}
    except Exception as exc:
        return {"name": name, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2500:]}


def time_cuda(fn, *, warmup: int = 5, reps: int = 20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    gpu_ms = []
    wall_ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gpu_ms.append(s.elapsed_time(e))
        wall_ms.append((t1 - t0) * 1000.0)
    return {
        "gpu_median_ms": round(statistics.median(gpu_ms), 4),
        "wall_median_ms": round(statistics.median(wall_ms), 4),
    }


def time_graph(fn, *, reps: int = 20, rounds: int = 3):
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
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    return round(statistics.median(times), 4)


# ---------------------------------------------------------------------------
# 1. Full 40-layer short-prefill (T=10, context=2048) breakdown
# ---------------------------------------------------------------------------
def bench_short_prefill():
    device = torch.device("cuda")
    torch.manual_seed(0)

    # Exact Qwen4-35B-A3B-FP8 geometry
    T = 10
    bucket = 16
    context = 2048
    H = 2048
    HC = 4
    HC_H = HC * H
    LOWRANK = 256
    L_TOTAL = 40
    L_GDN = 30
    L_QSA = 10

    # GDN geometry
    HK, HV, K_DIM, V_DIM = 16, 32, 128, 128
    CONV_DIM = 2 * HK * K_DIM + HV * V_DIM  # 8192
    CONV_K = 4

    # QSA geometry
    N_HEADS, N_KV_HEADS, HEAD_DIM = 16, 2, 256
    IDX_HEADS, IDX_DIM, ROTARY = 4, 128, 64
    BLOCK, TOP_BLOCKS = 4, 512
    NUM_BLOCKS = (context + T) // BLOCK  # 514
    PAGES = (NUM_BLOCKS * BLOCK + 127) // 128  # 17

    # MoE geometry (use 4 distinct layer weight sets cycling to exceed L2 while keeping memory fast)
    N_SETS = 4
    E, INTER, SHARED_INTER = 256, 512, 512
    moe_sets = []
    for _ in range(N_SETS):
        gate_w = torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.02
        w13 = (torch.randn((E, 2 * INTER, H), dtype=torch.float32, device=device) * 0.05).to(torch.float8_e4m3fn)
        w13_s = torch.ones((E, 2 * INTER // 128, H // 128), dtype=torch.float32, device=device)
        w2 = (torch.randn((E, H, INTER), dtype=torch.float32, device=device) * 0.05).to(torch.float8_e4m3fn)
        w2_s = torch.ones((E, H // 128, INTER // 128), dtype=torch.float32, device=device)
        sg = torch.randn((SHARED_INTER, H), dtype=torch.bfloat16, device=device) * 0.02
        su = torch.randn((SHARED_INTER, H), dtype=torch.bfloat16, device=device) * 0.02
        sd = torch.randn((H, SHARED_INTER), dtype=torch.bfloat16, device=device) * 0.02
        sgate = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.02
        moe_sets.append((gate_w, sgate, sg, su, sd, w13, w13_s, w2, w2_s))
    moe_counters = moe_decode_mod.counters_for(device)

    # HC weights (4 sets)
    hc_sets = []
    for _ in range(N_SETS):
        nw = torch.randn(HC_H, dtype=torch.bfloat16, device=device) * 0.02
        down_proj = torch.randn((LOWRANK + HC, HC_H), dtype=torch.bfloat16, device=device) * 0.02
        up_w = torch.randn((HC_H, LOWRANK), dtype=torch.bfloat16, device=device) * 0.02
        hc_sets.append((nw, down_proj, up_w))
    hc_counters = hyper_mod.counters_for(device)

    # GDN weights (4 sets)
    gdn_sets = []
    for _ in range(N_SETS):
        in_qkv = torch.randn((CONV_DIM, H), dtype=torch.bfloat16, device=device) * 0.02
        in_z = torch.randn((HV * V_DIM, H), dtype=torch.bfloat16, device=device) * 0.02
        in_a = torch.randn((HV, H), dtype=torch.bfloat16, device=device) * 0.02
        in_b = torch.randn((HV, H), dtype=torch.bfloat16, device=device) * 0.02
        conv1d = nn.Conv1d(CONV_DIM, CONV_DIM, CONV_K, groups=CONV_DIM, bias=False, device=device, dtype=torch.bfloat16)
        a_log = torch.zeros(HV, dtype=torch.float32, device=device)
        dt_bias = torch.ones(HV, dtype=torch.float32, device=device)
        norm_w = torch.ones(V_DIM, dtype=torch.bfloat16, device=device)
        out_w = torch.randn((H, HV * V_DIM), dtype=torch.bfloat16, device=device) * 0.02
        gdn_sets.append((in_qkv, in_z, in_a, in_b, conv1d, a_log, dt_bias, norm_w, out_w))

    # QSA weights + fake paged KV/index cache
    q_proj = torch.randn((N_HEADS * HEAD_DIM * 2, H), dtype=torch.bfloat16, device=device) * 0.02
    k_proj = torch.randn((N_KV_HEADS * HEAD_DIM, H), dtype=torch.bfloat16, device=device) * 0.02
    v_proj = torch.randn((N_KV_HEADS * HEAD_DIM, H), dtype=torch.bfloat16, device=device) * 0.02
    o_proj = torch.randn((H, N_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.02
    idx_proj = torch.randn(((IDX_HEADS + 1) * IDX_DIM, H), dtype=torch.bfloat16, device=device) * 0.02
    q_nw = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device=device)
    k_nw = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device=device)
    iq_nw = torch.ones(IDX_DIM, dtype=torch.bfloat16, device=device)
    ik_nw = torch.ones(IDX_DIM, dtype=torch.bfloat16, device=device)

    total_pages = PAGES * 12
    kv_keys = torch.randn((total_pages, 128, N_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.02
    kv_vals = torch.randn((total_pages, 128, N_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.02
    index_rows = torch.randn((total_pages * 128, IDX_DIM), dtype=torch.bfloat16, device=device) * 0.02
    page_rows = (torch.arange(PAGES, dtype=torch.long, device=device) * 128).unsqueeze(0).expand(T, -1).contiguous()
    units = torch.arange(PAGES, dtype=torch.int32, device=device).unsqueeze(0).expand(T, -1).contiguous()

    positions = torch.arange(context, context + T, dtype=torch.long, device=device)
    cos = torch.ones((1, T, ROTARY), dtype=torch.bfloat16, device=device)
    sin = torch.zeros((1, T, ROTARY), dtype=torch.bfloat16, device=device)
    b_cos = torch.ones((NUM_BLOCKS, ROTARY), dtype=torch.bfloat16, device=device)
    b_sin = torch.zeros((NUM_BLOCKS, ROTARY), dtype=torch.bfloat16, device=device)

    packing = packing_mod.PackedRows([(0, T)], device)
    rec_init = torch.zeros((1, HV, K_DIM, V_DIM), dtype=torch.float32, device=device)
    conv_init = torch.zeros((1, CONV_DIM, CONV_K - 1), dtype=torch.bfloat16, device=device)

    # Capture 40 breakable prefill layer regions at bucket=16 (matching PrefillLayerGraphs!)
    buf_hyper = (
        torch.zeros((bucket, HC_H), dtype=torch.bfloat16, device=device),
        torch.zeros((bucket, HC_H), dtype=torch.bfloat16, device=device),
    )
    buf_attn_out = torch.zeros((bucket, H), dtype=torch.bfloat16, device=device)
    buf_attn_log = torch.zeros((bucket, HC), dtype=torch.bfloat16, device=device)
    buf_block = torch.zeros((bucket, H), dtype=torch.bfloat16, device=device)
    buf_log = torch.zeros((bucket, HC), dtype=torch.bfloat16, device=device)

    def hc_step(hyp_in, pending_out, pending_log, nw, dp, up, hyp_out=None):
        pending = None if pending_out is None else (pending_out, pending_log)
        h, nrm = hyper_mod.inject_norm(hyp_in, pending, nw, 1e-6, HC, pdl=True, hyper_out=hyp_out)
        proj = hyper_mod.down_projection(nrm, dp, counters=hc_counters, pdl=True)
        mixed = hyper_mod.mix_up(proj[:, :LOWRANK], up, nrm, HC, pdl=True)
        return h, mixed, proj[:, LOWRANK:]

    def region_fn(layer_idx, hyp_in, attn_out, attn_log, hyp_out):
        s = layer_idx % N_SETS
        nw, dp, up = hc_sets[s]
        h1, mixed, m_log = hc_step(hyp_in, attn_out, attn_log, nw, dp, up)
        moe_out = moe_decode_mod.moe_decode(mixed, *moe_sets[s], counters=moe_counters, pdl=True)
        h2, next_mixed, next_log = hc_step(h1, moe_out, m_log, nw, dp, up, hyp_out=hyp_out)
        return h2, next_mixed, next_log

    region_graphs = []
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream), torch.inference_mode():
        for layer_idx in range(L_TOTAL):
            hi = buf_hyper[layer_idx % 2]
            ho = buf_hyper[(layer_idx + 1) % 2]
            for _ in range(2):
                _, b, l = region_fn(layer_idx, hi, buf_attn_out, buf_attn_log, ho)
                buf_block.copy_(b)
                buf_log.copy_(l)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream):
                _, b, l = region_fn(layer_idx, hi, buf_attn_out, buf_attn_log, ho)
                buf_block.copy_(b)
                buf_log.copy_(l)
            region_graphs.append(g)
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    # Exact helpers for GDN eager prefill and QSA eager prefill
    def run_gdn_layer(layer_idx, mixed_2d):
        in_qkv, in_z, in_a, in_b, conv1d, a_log, dt_bias, norm_w, out_w = gdn_sets[layer_idx % N_SETS]
        hidden = mixed_2d[None]  # [1, T, H]
        qkv = F.linear(hidden, in_qkv)
        raw, tail = packing.layout(CONV_K - 1).causal_conv(qkv, conv_init, conv1d)
        m = F.silu(raw)
        q, k, v = torch.split(m, [HK * K_DIM, HK * K_DIM, HV * V_DIM], dim=-1)
        q = q.reshape(1, T, HK, K_DIM)
        k = k.reshape(1, T, HK, K_DIM)
        v = v.reshape(1, T, HV, V_DIM)
        beta = F.linear(hidden, in_b).sigmoid()
        decay = -a_log.exp() * F.softplus(F.linear(hidden, in_a).float() + dt_bias)
        core, rec = gdn_prefill_mod.gdn_varlen_recurrent(q, k, v, decay, beta, rec_init, packing.cu_seqlens)
        gate = F.linear(hidden, in_z).reshape(-1, V_DIM)
        out = norms_mod.gated_rms_norm(core.reshape(-1, V_DIM), gate, norm_w, 1e-6).reshape(1, T, -1)
        return F.linear(out, out_w).reshape(T, H), rec, tail

    def run_qsa_layer(layer_idx, mixed_2d):
        hidden = mixed_2d[None]
        q, g = F.linear(hidden, q_proj).view(1, T, N_HEADS, 2 * HEAD_DIM).chunk(2, dim=-1)
        k = F.linear(hidden, k_proj).view(1, T, N_KV_HEADS, HEAD_DIM)
        v = F.linear(hidden, v_proj).view_as(k)
        rot = (cos[:, :, None], sin[:, :, None])
        q = norms_mod.rms_norm_rope(q, q_nw, 1e-6, *rot)
        k = norms_mod.rms_norm_rope(k, k_nw, 1e-6, *rot)
        proj = F.linear(hidden, idx_proj)
        iq = proj[..., : IDX_HEADS * IDX_DIM].reshape(1, T, IDX_HEADS, IDX_DIM)
        iq = norms_mod.rms_norm_rope(iq, iq_nw, 1e-6, *rot)
        scores = qsa_scores_mod.block_scores(
            index_rows, page_rows, 0, iq[0].contiguous(), positions, ik_nw, 1e-6, b_cos, b_sin, BLOCK
        )
        selected, _ = qsa_scores_mod.select_from_scores(scores, positions, BLOCK, TOP_BLOCKS)
        out = qsa_decode_mod.qsa_decode(
            q[0].contiguous(), g[0].contiguous(), kv_keys, kv_vals, units, 0, selected, positions,
            scale=HEAD_DIM**-0.5, block=BLOCK, pdl=True,
        )
        return F.linear(out, o_proj)

    hyp_init = torch.randn((T, HC_H), dtype=torch.bfloat16, device=device) * 0.02

    def full_short_prefill_breakable():
        nw, dp, up = hc_sets[0]
        hyper, mixed, logits = hc_step(hyp_init, None, None, nw, dp, up)
        buf_hyper[0][:T].copy_(hyper)
        buf_hyper[0][T:].zero_()
        for i in range(L_TOTAL):
            if i % 4 != 3:
                out, _, _ = run_gdn_layer(i, mixed)
            else:
                out = run_qsa_layer(i, mixed)
            buf_attn_out[:T].copy_(out)
            buf_attn_out[T:].zero_()
            buf_attn_log[:T].copy_(logits)
            buf_attn_log[T:].zero_()
            region_graphs[i].replay()
            mixed = buf_block[:T]
            logits = buf_log[:T]
        return mixed

    # Warmup & measure full breakable short prefill
    res_full = time_cuda(full_short_prefill_breakable, warmup=5, reps=15)

    # Measure individual pieces (30x GDN, 10x QSA, 40x region_graph replay)
    mixed_sample = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.02
    res_gdn_30 = time_cuda(lambda: [run_gdn_layer(i, mixed_sample) for i in range(L_GDN)], warmup=5, reps=15)
    res_qsa_10 = time_cuda(lambda: [run_qsa_layer(i, mixed_sample) for i in range(L_QSA)], warmup=5, reps=15)
    res_regions_40 = time_cuda(lambda: [g.replay() for g in region_graphs], warmup=5, reps=15)

    def copy_zero_40():
        for i in range(L_TOTAL):
            buf_attn_out[:T].copy_(mixed_sample)
            buf_attn_out[T:].zero_()
            buf_attn_log[:T].zero_()
            buf_attn_log[T:].zero_()
            region_graphs[i].replay()

    res_regions_cz_40 = time_cuda(copy_zero_40, warmup=5, reps=15)

    # Profile full_short_prefill_breakable with torch.profiler for GPU busy vs wall
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        full_short_prefill_breakable()
        torch.cuda.synchronize()
    top_kernels = []
    total_cuda_us = 0.0
    for evt in sorted(prof.key_averages(), key=lambda x: x.self_device_time_total, reverse=True):
        if evt.self_device_time_total > 0:
            total_cuda_us += evt.self_device_time_total
            if len(top_kernels) < 20:
                top_kernels.append({
                    "name": evt.key[:90],
                    "cuda_ms": round(evt.self_device_time_total / 1000.0, 3),
                    "calls": evt.count,
                })

    # Also measure: what if ALL 40 layers of T=10 short prefill are captured in ONE CUDA graph?
    def full_short_prefill_one_graph():
        nw, dp, up = hc_sets[0]
        hyper, mixed, logits = hc_step(hyp_init, None, None, nw, dp, up)
        for i in range(L_TOTAL):
            if i % 4 != 3:
                out, _, _ = run_gdn_layer(i, mixed)
            else:
                out = run_qsa_layer(i, mixed)
            hyper, mixed, logits = region_fn(i, hyper, out, logits, None)
        return mixed

    one_graph_ms = time_graph(full_short_prefill_one_graph, reps=15, rounds=3)

    return {
        "T": T,
        "context": context,
        "full_breakable": res_full,
        "gdn_30L": res_gdn_30,
        "qsa_10L": res_qsa_10,
        "regions_replay_only_40L": res_regions_40,
        "regions_copy_zero_replay_40L": res_regions_cz_40,
        "profiler_cuda_busy_ms": round(total_cuda_us / 1000.0, 3),
        "one_graph_all_40L_ms": one_graph_ms,
        "top_kernels": top_kernels,
    }


# ---------------------------------------------------------------------------
# 2. HC weight-reuse prototype (_down_kernel + _mix_up_kernel) at rows=16, 24, 48
# ---------------------------------------------------------------------------
@triton.jit
def _down_kernel_reuse(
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
    NUM_RBLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    block_n = tl.program_id(0)
    split = tl.program_id(1)
    BLOCK_K: tl.constexpr = WIDTH // SPLIT
    cols = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = split * BLOCK_K + tl.arange(0, BLOCK_K)
    col_live = cols < outputs
    weight = tl.load(projection + cols[:, None] * WIDTH + ks[None, :], mask=col_live[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    w_t = tl.trans(weight)
    stride = rows * outputs
    for block_r in tl.static_range(NUM_RBLOCKS):
        row_ids = block_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        live = row_ids < rows
        x = tl.load(normed + row_ids[:, None] * WIDTH + ks[None, :], mask=live[:, None], other=0.0)
        partial = tl.dot(x, w_t)
        mask = live[:, None] & col_live[None, :]
        offsets = row_ids[:, None] * outputs + cols[None, :]
        tl.store(partials + split * stride + offsets, partial, mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    counter = counters + block_n
    if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:
        for block_r in tl.static_range(NUM_RBLOCKS):
            row_ids = block_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
            live = row_ids < rows
            mask = live[:, None] & col_live[None, :]
            offsets = row_ids[:, None] * outputs + cols[None, :]
            total = tl.zeros([BLOCK_ROWS, BLOCK_N], dtype=tl.float32)
            for part in tl.static_range(SPLIT):
                total += tl.load(partials + part * stride + offsets, mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(projected + offsets, total.to(tl.bfloat16), mask=mask)
        tl.store(counter, 0)


@triton.jit
def _mix_up_kernel_reuse(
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
    NUM_RBLOCKS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + tl.program_id(0) * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    inner = tl.arange(0, LOWRANK)
    weight = tl.load(up_weight + features[:, None] * LOWRANK + inner[None, :])
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    w_t = tl.trans(weight)
    for block_r in tl.static_range(NUM_RBLOCKS):
        row_ids = block_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        live = row_ids < rows
        raw = tl.load(
            projected + row_ids[:, None] * projected_stride + inner[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
        activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
        up = tl.dot(activated, w_t).to(tl.bfloat16).to(tl.float32)
        gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
        values = tl.load(
            normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        products = (gate * values).to(tl.bfloat16).to(tl.float32)
        total = tl.sum(tl.reshape(products, [BLOCK_ROWS, STREAMS, BLOCK_COLUMNS]), axis=1)
        tl.store(
            mixed + row_ids[:, None] * HIDDEN + columns[None, :],
            (total / STREAMS).to(tl.bfloat16),
            mask=live[:, None],
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def bench_hc_reuse():
    device = torch.device("cuda")
    torch.manual_seed(1)
    H, HC, LOWRANK = 2048, 4, 256
    HC_H = HC * H
    N_LAYERS = 16  # > L2 cache (16 * 8.5 MB = 136 MB)
    weights = [
        (
            torch.randn(HC_H, dtype=torch.bfloat16, device=device) * 0.02,
            torch.randn((LOWRANK + HC, HC_H), dtype=torch.bfloat16, device=device) * 0.02,
            torch.randn((HC_H, LOWRANK), dtype=torch.bfloat16, device=device) * 0.02,
        )
        for _ in range(N_LAYERS)
    ]
    counters = hyper_mod.counters_for(device)
    out = {}
    for rows in (16, 24, 48):
        hyp = torch.randn((rows, HC_H), dtype=torch.bfloat16, device=device) * 0.02
        block = torch.randn((rows, H), dtype=torch.bfloat16, device=device) * 0.02
        logits = torch.randn((rows, HC), dtype=torch.bfloat16, device=device) * 0.02
        normed = torch.randn((rows, HC_H), dtype=torch.bfloat16, device=device) * 0.02
        num_rblocks = triton.cdiv(rows, 16)
        partials = torch.empty((16, rows, LOWRANK + HC), dtype=torch.float32, device=device)
        projected = torch.empty((rows, LOWRANK + HC), dtype=torch.bfloat16, device=device)
        mixed_ref = torch.empty((rows, H), dtype=torch.bfloat16, device=device)
        mixed_new = torch.empty((rows, H), dtype=torch.bfloat16, device=device)

        # Parity check on layer 0
        nw, dp, up = weights[0]
        proj_ref = hyper_mod.down_projection(normed, dp, counters=counters, pdl=True)
        _down_kernel_reuse[(triton.cdiv(LOWRANK + HC, 16), 16)](
            normed, dp, partials, counters, projected, rows, LOWRANK + HC,
            WIDTH=HC_H, SPLIT=16, BLOCK_ROWS=16, NUM_RBLOCKS=num_rblocks, BLOCK_N=16,
            USE_PDL=True, num_warps=4, launch_pdl=True,
        )
        down_err = float((proj_ref.float() - projected.float()).abs().max().item())

        mixed_ref = hyper_mod.mix_up(proj_ref[:, :LOWRANK], up, normed, HC, pdl=True)
        _mix_up_kernel_reuse[(H // 16,)](
            projected, projected.stride(0), up, normed, mixed_new, rows,
            HIDDEN=H, LOWRANK=LOWRANK, STREAMS=HC, BLOCK_ROWS=16, NUM_RBLOCKS=num_rblocks,
            BLOCK_COLUMNS=16, USE_PDL=True, num_warps=4, launch_pdl=True,
        )
        mix_err = float((mixed_ref.float() - mixed_new.float()).abs().max().item())

        def run_old():
            h, b, l = hyp, block, logits
            for nw, dp, up in weights:
                h, nrm = hyper_mod.inject_norm(h, (b, l), nw, 1e-6, HC, pdl=True)
                p = hyper_mod.down_projection(nrm, dp, counters=counters, pdl=True)
                b = hyper_mod.mix_up(p[:, :LOWRANK], up, nrm, HC, pdl=True)
                l = p[:, LOWRANK:]
            return b

        def run_new():
            h, b, l = hyp, block, logits
            for nw, dp, up in weights:
                h, nrm = hyper_mod.inject_norm(h, (b, l), nw, 1e-6, HC, pdl=True)
                _down_kernel_reuse[(triton.cdiv(LOWRANK + HC, 16), 16)](
                    nrm, dp, partials, counters, projected, rows, LOWRANK + HC,
                    WIDTH=HC_H, SPLIT=16, BLOCK_ROWS=16, NUM_RBLOCKS=num_rblocks, BLOCK_N=16,
                    USE_PDL=True, num_warps=4, launch_pdl=True,
                )
                _mix_up_kernel_reuse[(H // 16,)](
                    projected, projected.stride(0), up, nrm, mixed_new, rows,
                    HIDDEN=H, LOWRANK=LOWRANK, STREAMS=HC, BLOCK_ROWS=16, NUM_RBLOCKS=num_rblocks,
                    BLOCK_COLUMNS=16, USE_PDL=True, num_warps=4, launch_pdl=True,
                )
                b = mixed_new
                l = projected[:, LOWRANK:]
            return b

        old_ms = time_graph(run_old)
        new_ms = time_graph(run_new)
        out[f"rows_{rows}"] = {
            "down_max_err": down_err,
            "mix_max_err": mix_err,
            "old_87L_ms": round(old_ms * 87.0 / N_LAYERS, 3),
            "new_87L_ms": round(new_ms * 87.0 / N_LAYERS, 3),
            "saved_87L_ms": round((old_ms - new_ms) * 87.0 / N_LAYERS, 3),
        }
    return out


# ---------------------------------------------------------------------------
# 3. QSA select_from_scores fast-path prototype
# ---------------------------------------------------------------------------
@triton.jit
def _fast_topk_le1024_kernel(
    scores_ptr,
    positions_ptr,
    out_ptr,
    scores_stride,
    BLOCK: tl.constexpr,
    TOP: tl.constexpr,
    MAX_K: tl.constexpr,
):
    """Exact top-512 when complete <= 1024 via single-block radix threshold + exact scatter."""
    row = tl.program_id(0)
    complete = (tl.load(positions_ptr + row) + 1) // BLOCK
    # Fast path: complete <= TOP -> emit 0..TOP-1 directly (qsa_decode masks >= complete)
    if complete <= TOP:
        idx = tl.arange(0, TOP)
        tl.store(out_ptr + row * TOP + idx, idx.to(tl.int64))
        return
    # General fast path for TOP < complete <= MAX_K (e.g. 512 < complete <= 1024):
    # Load all MAX_K scores into registers, bitonic/radix sort or exact binary-search threshold.
    # Binary search on sortable uint32 key in 32 iterations over 1024 regs: 100% exact, 0 shared mem!
    offs = tl.arange(0, MAX_K)
    live = offs < complete
    vals = tl.load(scores_ptr + row * scores_stride + offs, mask=live, other=float("-inf"))
    # IEEE-754 float -> order-preserving uint32 (valid for finite & -inf, non-NaN)
    bits = vals.to(tl.uint32, bitcast=True)
    sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    keys = bits ^ sign_mask
    # Binary search for the TOP-th largest key (32 steps, exact!)
    lo = tl.full([], 0, dtype=tl.uint64)
    hi = tl.full([], 0xFFFFFFFF, dtype=tl.uint64)
    for _ in tl.static_range(32):
        mid = (lo + hi + 1) >> 1
        cnt = tl.sum((keys.to(tl.uint64) >= mid).to(tl.int32), axis=0)
        lo = tl.where(cnt >= TOP, mid, lo)
        hi = tl.where(cnt >= TOP, hi, mid - 1)
    thresh = lo.to(tl.uint32)
    gt = keys > thresh
    eq = keys == thresh
    gt_cnt = tl.sum(gt.to(tl.int32), axis=0)
    # Prefix sum over gt and eq to assign exact output slots 0..TOP-1
    gt_pos = tl.cumsum(gt.to(tl.int32), axis=0) - 1
    eq_pos = gt_cnt + tl.cumsum(eq.to(tl.int32), axis=0) - 1
    keep_eq = eq & (eq_pos < TOP)
    slot = tl.where(gt, gt_pos, eq_pos)
    keep = gt | keep_eq
    tl.store(out_ptr + row * TOP + slot, offs.to(tl.int64), mask=keep)


def bench_qsa_topk():
    device = torch.device("cuda")
    torch.manual_seed(2)
    NUM_BLOCKS = 10240
    TOP = 512
    BLOCK = 4
    out = {}
    for rows in (3, 24, 48):
        for pos_val in (2047, 2300):
            positions = torch.full((rows,), pos_val, dtype=torch.long, device=device)
            complete = (pos_val + 1) // BLOCK
            scores = torch.full((rows, NUM_BLOCKS), float("-inf"), dtype=torch.float32, device=device)
            scores[:, :complete] = torch.randn((rows, complete), dtype=torch.float32, device=device)
            ref_idx = torch.topk(scores, TOP, dim=-1).indices
            fast_idx = torch.empty((rows, TOP), dtype=torch.int64, device=device)
            _fast_topk_le1024_kernel[(rows,)](
                scores, positions, fast_idx, scores.stride(0), BLOCK=BLOCK, TOP=TOP, MAX_K=1024, num_warps=8
            )
            # Check set equality of selected blocks (attention is permutation-invariant over selected blocks!)
            ref_sorted = torch.sort(ref_idx[:, : min(complete, TOP)], dim=-1).values
            fast_sorted = torch.sort(fast_idx[:, : min(complete, TOP)], dim=-1).values
            exact_set = bool(torch.equal(ref_sorted, fast_sorted))

            def run_ref():
                for _ in range(12):
                    torch.topk(scores, TOP, dim=-1)

            def run_fast():
                for _ in range(12):
                    _fast_topk_le1024_kernel[(rows,)](
                        scores, positions, fast_idx, scores.stride(0), BLOCK=BLOCK, TOP=TOP, MAX_K=1024, num_warps=8
                    )

            ref_ms = time_graph(run_ref)
            fast_ms = time_graph(run_fast)
            out[f"rows_{rows}_pos_{pos_val}"] = {
                "exact_set_match": exact_set,
                "torch_topk_12L_ms": ref_ms,
                "fast_topk_12L_ms": fast_ms,
                "saved_12L_ms": round(ref_ms - fast_ms, 3),
            }
    return out


# ---------------------------------------------------------------------------
# 4. MoE decode timing at rows=16, 24, 32, 48
# ---------------------------------------------------------------------------
def bench_moe_rows():
    device = torch.device("cuda")
    torch.manual_seed(3)
    H, E, INTER, SHARED_INTER = 2048, 256, 512, 512
    N_SETS = 6
    sets = []
    for _ in range(N_SETS):
        gate_w = torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.02
        w13 = (torch.randn((E, 2 * INTER, H), dtype=torch.float32, device=device) * 0.05).to(torch.float8_e4m3fn)
        w13_s = torch.ones((E, 2 * INTER // 128, H // 128), dtype=torch.float32, device=device)
        w2 = (torch.randn((E, H, INTER), dtype=torch.float32, device=device) * 0.05).to(torch.float8_e4m3fn)
        w2_s = torch.ones((E, H // 128, INTER // 128), dtype=torch.float32, device=device)
        sg = torch.randn((SHARED_INTER, H), dtype=torch.bfloat16, device=device) * 0.02
        su = torch.randn((SHARED_INTER, H), dtype=torch.bfloat16, device=device) * 0.02
        sd = torch.randn((H, SHARED_INTER), dtype=torch.bfloat16, device=device) * 0.02
        sgate = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.02
        sets.append((gate_w, sgate, sg, su, sd, w13, w13_s, w2, w2_s))
    counters = moe_decode_mod.counters_for(device)
    out = {}
    for rows in (16, 24, 32, 48):
        x = torch.randn((rows, H), dtype=torch.bfloat16, device=device) * 0.02

        def run():
            y = x
            for s in sets:
                y = moe_decode_mod.moe_decode(y, *s, counters=counters, pdl=True)
            return y

        ms = time_graph(run)
        out[f"rows_{rows}"] = {
            "us_per_layer": round(ms * 1000.0 / N_SETS, 2),
            "ms_41L": round(ms * 41.0 / N_SETS, 3),
            "ms_42L": round(ms * 42.0 / N_SETS, 3),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = {
        "device": torch.cuda.get_device_name(0),
        "short_prefill": run_safe("short_prefill", bench_short_prefill),
        "hc_reuse": run_safe("hc_reuse", bench_hc_reuse),
        "qsa_topk": run_safe("qsa_topk", bench_qsa_topk),
        "moe_rows": run_safe("moe_rows", bench_moe_rows),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
