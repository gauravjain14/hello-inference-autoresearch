"""H200 verification & tuning benchmark for:
1. Exact Triton top-512 (select_from_scores) across all complete regimes, ties, negatives, graph parity, and 12L latency.
2. Short-prefill full-model CUDA graph components (GDN T=16 verify+commit parity for T=1,4,10,16; QSA padded -1 zero-NaN parity; 40L+MTP single-graph latency at B=1 and B=2).
3. MoE decode (>16 rows) per-kernel breakdown (router / w13 / w2) and (warps, stages, bn) sweep at 24 and 48 rows.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("RESIN_QWEN4_GDN_FUSED", "1")
os.environ.setdefault("RESIN_QWEN4_DECODE_PDL", "1")
os.environ.setdefault("RESIN_QWEN4_GDN_PDL", "1")
os.environ.setdefault("RESIN_QWEN4_MOE_DECODE", "fused")
os.environ.setdefault("RESIN_QWEN4_QSA_DECODE", "split")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine" / "resin"))
sys.path.insert(0, str(REPO / "engine" / "resin" / "models" / "cuda"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from resin_models_cuda.qwen4.gdn_fused import gdn_fused_verify, gdn_verify_commit
from resin_models_cuda.qwen4.gdn_prefill import gdn_varlen_recurrent
from resin_models_cuda.qwen4.hyper import hyper_decode, counters_for as hyper_counters_for, pad_projection
from resin_models_cuda.qwen4.moe_decode import (
    EXPERTS,
    GROUP,
    HIDDEN,
    INTER,
    M_BLOCK,
    ROUTER_BK,
    ROUTER_BN,
    ROUTER_KSPLIT,
    ROUTER_TILES,
    ROUTER_WARPS,
    SHARED_BN,
    TOPK,
    _router_kernel,
    _w13_kernel,
    _w2_kernel,
    counters_for as moe_counters_for,
    moe_decode,
)
from resin_models_cuda.qwen4.packing import PackedRows
from resin_models_cuda.qwen4.qsa_decode import qsa_decode
from resin_models_cuda.qwen4.qsa_scores import block_scores, select_from_scores


def bench_ms(fn, warmup=10, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def verify_and_bench_topk(device: torch.device) -> dict:
    """Verify select_from_scores across all regimes, ties, negatives, graph parity, and 12L timing."""
    results: dict = {"parity": [], "graph_parity_0ulp": False, "timing_12L_ms": {}}
    num_blocks = 10240
    top_blocks = 512
    block = 4

    # 1. Exact parity across complete regimes (0, 1, 16, 512, 513, 576, 1024, 1025, 1500, 2500, 4096) + pos=-1
    test_completes = [0, 1, 16, 512, 513, 576, 1024, 1025, 1500, 2500, 4096]
    positions_list = [-1] + [c * block - 1 if c > 0 else 2 for c in test_completes]
    rows = len(positions_list)
    positions = torch.tensor(positions_list, dtype=torch.long, device=device)

    # Normal positive scores (with -inf past complete)
    torch.manual_seed(42)
    scores = torch.rand((rows, num_blocks), dtype=torch.float32, device=device) * 20.0
    comp = torch.div(positions + 1, block, rounding_mode="floor").clamp_min(0)
    valid_mask = torch.arange(num_blocks, device=device)[None, :] < comp[:, None]
    scores = torch.where(valid_mask, scores, float("-inf"))

    # Add negative scores on one sparse row and exact ties at threshold on others BEFORE masking past complete
    scores[6, :576] -= 10.0  # negative & positive mix at complete=576
    scores[7, :1024] = torch.randint(0, 16, (1024,), device=device, dtype=torch.float32)  # heavy ties at complete=1024
    scores[10, :2500] = torch.randint(-5, 5, (2500,), device=device, dtype=torch.float32)  # heavy ties + negatives at complete=2500
    scores = torch.where(valid_mask, scores, float("-inf"))

    got_idx, got_cnt = select_from_scores(scores, positions, block, top_blocks)
    ref_vals, ref_idx = torch.topk(scores, top_blocks, dim=-1)
    ref_cnt = comp.clamp(0, top_blocks)
    assert torch.equal(got_cnt, ref_cnt), f"counts mismatch: {got_cnt} vs {ref_cnt}"

    for r in range(rows):
        c = int(ref_cnt[r].item())
        g_list = got_idx[r, :c].tolist()
        r_list = ref_idx[r, :c].tolist()
        # Check uniqueness and valid range
        assert len(set(g_list)) == c, f"row {r} duplicate indices!"
        if c > 0:
            assert min(g_list) >= 0 and max(g_list) < int(comp[r].item()), f"row {r} out of range!"
        # Check exact multiset of selected scores (accounts for ties cleanly!)
        g_scores = sorted(scores[r, got_idx[r, :c]].tolist(), reverse=True)
        r_scores = sorted(scores[r, ref_idx[r, :c]].tolist(), reverse=True)
        exact_scores = g_scores == r_scores
        exact_set = set(g_list) == set(r_list)
        results["parity"].append({
            "row": r,
            "pos": int(positions_list[r]),
            "complete": int(comp[r].item()),
            "exact_scores": exact_scores,
            "exact_set": exact_set,
        })
        assert exact_scores, f"row {r} score multiset mismatch!"

    # 2. CUDA graph 0-ULP parity
    eager_idx, eager_cnt = select_from_scores(scores, positions, block, top_blocks)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_idx, g_cnt = select_from_scores(scores, positions, block, top_blocks)
    g_idx.fill_(-99)
    g_cnt.fill_(-99)
    g.replay()
    torch.cuda.synchronize()
    results["graph_parity_0ulp"] = bool(torch.equal(g_idx, eager_idx) and torch.equal(g_cnt, eager_cnt))
    assert results["graph_parity_0ulp"], "select_from_scores graph parity failed!"

    # 3. 12L latency vs torch.topk
    for r_cnt in (3, 16, 24, 48):
        for pos_val in (2047, 2300, 4096, 8192):
            pos_t = torch.full((r_cnt,), pos_val, dtype=torch.long, device=device)
            sc = torch.rand((r_cnt, num_blocks), dtype=torch.float32, device=device)
            c_val = (pos_val + 1) // block
            sc[:, c_val:] = float("-inf")
            t_ref = bench_ms(lambda: torch.topk(sc, top_blocks, dim=-1), warmup=5, iters=30) * 12
            t_fast = bench_ms(lambda: select_from_scores(sc, pos_t, block, top_blocks), warmup=5, iters=30) * 12
            results["timing_12L_ms"][f"r{r_cnt}_p{pos_val}"] = {
                "torch_topk_ms": round(t_ref, 4),
                "fast_topk_ms": round(t_fast, 4),
                "saved_ms": round(t_ref - t_fast, 4),
            }
    return results


def verify_short_prefill_components(device: torch.device) -> dict:
    """Verify GDN T=16 verify+commit parity (T=1,4,10,16), QSA -1 padding parity, and 40L+MTP single-graph latency."""
    results: dict = {"gdn_commit_parity": [], "qsa_pad_parity": {}, "short_prefill_40L_ms": {}}
    hk, hv, kd, vd = 16, 32, 128, 128
    conv_dim = 2 * hk * kd + hv * vd  # 8192
    proj_dim = conv_dim + hv * vd + 2 * hv  # 12352
    t_cap = 16
    num_layers = 30

    # 1. Verify GDN T=16 verify + commit(accepted=T-1) vs gdn_varlen_recurrent + StateLayout.causal_conv
    torch.manual_seed(7)
    conv_w = torch.randn((conv_dim, 1, 4), dtype=torch.bfloat16, device=device) * 0.1
    conv1d = nn.Conv1d(conv_dim, conv_dim, 4, groups=conv_dim, bias=False).to(device=device, dtype=torch.bfloat16)
    conv1d.weight.data.copy_(conv_w)
    A_log = torch.randn((hv,), dtype=torch.bfloat16, device=device) * 0.1
    dt_bias = torch.randn((hv,), dtype=torch.bfloat16, device=device) * 0.1
    norm_w = torch.randn((vd,), dtype=torch.bfloat16, device=device) * 0.1

    for T in (1, 4, 10, 16):
        B = 1
        proj_full = torch.randn((B, t_cap, proj_dim), dtype=torch.bfloat16, device=device) * 0.2
        h0 = torch.randn((B, hv, kd, vd), dtype=torch.float32, device=device) * 0.1
        c0 = torch.randn((B, conv_dim, 3), dtype=torch.bfloat16, device=device) * 0.1

        # Reference on real tokens 0..T-1
        packing = PackedRows([(0, T)], device)
        qkv_ref, z_ref, a_ref, b_ref = proj_full[:, :T].split((conv_dim, hv * vd, hv, hv), dim=-1)
        raw_ref, c_ref = packing.layout(3).causal_conv(qkv_ref, c0, conv1d)
        mixed_ref = F.silu(raw_ref)
        q_r, k_r, v_r = mixed_ref.split([hk * kd, hk * kd, hv * vd], dim=-1)
        q_r = q_r.reshape(1, T, hk, kd)
        k_r = k_r.reshape(1, T, hk, kd)
        v_r = v_r.reshape(1, T, hv, vd)
        beta_r = b_ref.sigmoid()
        decay_r = -A_log.float().exp() * F.softplus(a_ref.float() + dt_bias)
        core_ref, h_ref = gdn_varlen_recurrent(q_r, k_r, v_r, decay_r, beta_r, h0, packing.cu_seqlens)

        # Fused verify (T_cap=16) + commit (accepted=T-1)
        states_arena = torch.zeros((2, 1, 1, hv, kd, vd), dtype=torch.float32, device=device)
        states_arena[1, 0, 0].copy_(h0[0])
        conv_arena = torch.zeros((2, 1, 1, conv_dim, 3), dtype=torch.bfloat16, device=device)
        conv_arena[1, 0, 0].copy_(c0[0])
        rec_stride = states_arena.stride()
        conv_stride = conv_arena.stride()
        slot_off = torch.tensor([rec_stride[0]], dtype=torch.long, device=device)
        c_slot_off = torch.tensor([conv_stride[0]], dtype=torch.long, device=device)
        pending = torch.empty((1, B, t_cap - 1, hv, kd + vd + 2), dtype=torch.float32, device=device)
        conv_pending = torch.empty((1, B, t_cap, conv_dim), dtype=torch.bfloat16, device=device)
        pool = SimpleNamespace(
            states=states_arena,
            source=slot_off,
            destination=slot_off,
            layer_stride=rec_stride[2],
            pending=pending,
            convolution_states=conv_arena,
            convolution_source=c_slot_off,
            convolution_destination=c_slot_off,
            convolution_layer_stride=conv_stride[2],
            for_layer=lambda layer: (slot_off, slot_off, layer * rec_stride[2]),
        )
        out_fused = gdn_fused_verify(
            proj_full.reshape(B * t_cap, proj_dim),
            conv_w,
            A_log,
            dt_bias,
            norm_w,
            1e-6,
            pool,
            0,
            conv_pending[0],
            batch=B,
            tokens=t_cap,
            num_key_heads=hk,
            num_value_heads=hv,
            key_dim=kd,
            value_dim=vd,
        )
        accepted = torch.tensor([T - 1], dtype=torch.long, device=device)
        gdn_verify_commit(
            pool,
            conv_pending,
            1,
            slot_off,
            slot_off,
            c_slot_off,
            accepted,
            num_value_heads=hv,
            key_dim=kd,
            value_dim=vd,
            conv_dim=conv_dim,
            conv_width=4,
        )
        h_got = states_arena[1, 0, 0]
        c_got = conv_arena[1, 0, 0]
        h_err = (h_got - h_ref[0]).abs().max().item()
        c_err = (c_got - c_ref[0]).abs().max().item()
        # Compare gated RMSNorm output on valid tokens 0..T-1
        core_ref_f = core_ref[0].float()
        rstd = torch.rsqrt(core_ref_f.square().mean(-1, keepdim=True) + 1e-6)
        normed_ref = (norm_w * (core_ref_f * rstd).to(torch.bfloat16)).float()
        out_ref = (normed_ref * torch.sigmoid(z_ref[0].reshape(T, hv, vd).float())).to(torch.bfloat16).reshape(T, hv * vd)
        o_err = (out_fused[0, :T].float() - out_ref.float()).abs().max().item()
        results["gdn_commit_parity"].append({
            "T": T,
            "h_max_err": h_err,
            "conv_max_err": c_err,
            "out_max_err": o_err,
        })
        assert h_err < 1e-4, f"T={T} GDN recurrent state err {h_err}"
        assert c_err == 0.0, f"T={T} GDN conv state err {c_err}"
        assert o_err < 1e-2, f"T={T} GDN out err {o_err}"

    # 2. Verify QSA decode with padded positions = -1 (0 NaN, exact match on valid tokens)
    pages = 32
    keys = torch.randn((pages + 2, 128, 2, 256), dtype=torch.bfloat16, device=device) * 0.1
    vals = torch.randn((pages + 2, 128, 2, 256), dtype=torch.bfloat16, device=device) * 0.1
    units_16 = torch.arange(1, pages + 1, dtype=torch.long, device=device).unsqueeze(0).expand(16, -1).contiguous()
    pos_pad = torch.tensor(list(range(2048, 2058)) + [-1] * 6, dtype=torch.long, device=device)
    q16 = torch.randn((16, 16, 256), dtype=torch.bfloat16, device=device) * 0.2
    g16 = torch.randn((16, 16, 256), dtype=torch.bfloat16, device=device) * 0.2
    sel16 = torch.arange(512, dtype=torch.long, device=device).unsqueeze(0).expand(16, -1).contiguous()
    out_pad = qsa_decode(q16, g16, keys, vals, units_16, 0, sel16, pos_pad, scale=256**-0.5, block=4, pdl=True)
    out_valid = qsa_decode(
        q16[:10].contiguous(),
        g16[:10].contiguous(),
        keys,
        vals,
        units_16[:10].contiguous(),
        0,
        sel16[:10].contiguous(),
        pos_pad[:10].contiguous(),
        scale=256**-0.5,
        block=4,
        pdl=True,
    )
    results["qsa_pad_parity"] = {
        "pad_all_finite": bool(torch.isfinite(out_pad).all().item()),
        "pad_rows_zero": bool((out_pad[10:] == 0).all().item()),
        "valid_max_err": (out_pad[:10].float() - out_valid.float()).abs().max().item(),
    }
    assert results["qsa_pad_parity"]["pad_all_finite"]
    assert results["qsa_pad_parity"]["pad_rows_zero"]
    assert results["qsa_pad_parity"]["valid_max_err"] < 1e-2

    # 3. Full 40-layer + 1-MTP-layer short_prefill single-graph timing at B=1 (16+17 rows) and B=2 (32+34 rows)
    hc_counters = hyper_counters_for(device)
    m_counters = moe_counters_for(device)
    # 4 weight sets rotating to avoid trivial L1 aliasing
    n_sets = 4
    w_sets = []
    for _ in range(n_sets):
        hc_proj = pad_projection(torch.randn((260, 8192), dtype=torch.bfloat16, device=device) * 0.02)
        hc_up = torch.randn((8192, 256), dtype=torch.bfloat16, device=device) * 0.02
        hc_nw = torch.randn((8192,), dtype=torch.bfloat16, device=device) * 0.02
        gdn_in = torch.randn((proj_dim, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        gdn_out = torch.randn((HIDDEN, hv * vd), dtype=torch.bfloat16, device=device) * 0.02
        qkv_w = torch.randn((16 * 256 * 2 + 2 * 256 * 2, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        o_w = torch.randn((HIDDEN, 16 * 256), dtype=torch.bfloat16, device=device) * 0.02
        gate_w = torch.randn((EXPERTS, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        sh_gate_w = torch.randn((1, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        sh_g = torch.randn((INTER, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        sh_u = torch.randn((INTER, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        sh_d = torch.randn((HIDDEN, INTER), dtype=torch.bfloat16, device=device) * 0.02
        w13 = torch.randn((EXPERTS, 2 * INTER, HIDDEN), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
        w13_s = torch.ones((EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), dtype=torch.float32, device=device)
        w2 = torch.randn((EXPERTS, HIDDEN, INTER), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
        w2_s = torch.ones((EXPERTS, HIDDEN // GROUP, INTER // GROUP), dtype=torch.float32, device=device)
        w_sets.append((hc_proj, hc_up, hc_nw, gdn_in, gdn_out, qkv_w, o_w, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s))

    idx_rows = torch.randn(((pages + 2) * 1024, 128), dtype=torch.bfloat16, device=device) * 0.1
    idx_nw = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.02
    cos_b = torch.ones((10240, 64), dtype=torch.bfloat16, device=device)
    sin_b = torch.zeros((10240, 64), dtype=torch.bfloat16, device=device)

    for B in (1, 2):
        rows_t = B * t_cap
        rows_d = B * (t_cap + 1)
        hyper_in = torch.randn((rows_t, 8192), dtype=torch.bfloat16, device=device) * 0.1
        hyper_d = torch.randn((rows_d, 8192), dtype=torch.bfloat16, device=device) * 0.1
        pos_t = torch.tensor(list(range(2048, 2058)) + [-1] * 6, dtype=torch.long, device=device).repeat(B)
        pos_d = torch.tensor(list(range(2047, 2058)) + [-1] * 6, dtype=torch.long, device=device).repeat(B)
        units_t = torch.arange(1, pages + 1, dtype=torch.long, device=device).unsqueeze(0).expand(rows_t, -1).contiguous()
        units_d = torch.arange(1, pages + 1, dtype=torch.long, device=device).unsqueeze(0).expand(rows_d, -1).contiguous()
        prows_t = (torch.arange(1, pages + 1, dtype=torch.long, device=device) * 1024).unsqueeze(0).expand(rows_t, -1).contiguous()
        prows_d = (torch.arange(1, pages + 1, dtype=torch.long, device=device) * 1024).unsqueeze(0).expand(rows_d, -1).contiguous()
        iq_t = torch.randn((rows_t, 4, 128), dtype=torch.bfloat16, device=device) * 0.1
        iq_d = torch.randn((rows_d, 4, 128), dtype=torch.bfloat16, device=device) * 0.1
        s_arena = torch.zeros((B + 1, 1, num_layers, hv, kd, vd), dtype=torch.float32, device=device)
        c_arena = torch.zeros((B + 1, 1, num_layers, conv_dim, 3), dtype=torch.bfloat16, device=device)
        rs = s_arena.stride()
        cs = c_arena.stride()
        soff = torch.arange(1, B + 1, dtype=torch.long, device=device) * rs[0]
        coff = torch.arange(1, B + 1, dtype=torch.long, device=device) * cs[0]
        pend = torch.empty((num_layers, B, t_cap - 1, hv, kd + vd + 2), dtype=torch.float32, device=device)
        cpend = torch.empty((num_layers, B, t_cap, conv_dim), dtype=torch.bfloat16, device=device)
        pool = SimpleNamespace(
            states=s_arena, source=soff, destination=soff, layer_stride=rs[2], pending=pend,
            convolution_states=c_arena, convolution_source=coff, convolution_destination=coff,
            convolution_layer_stride=cs[2], for_layer=lambda l: (soff, soff, l * rs[2]),
        )
        acc_t = torch.full((B,), 9, dtype=torch.long, device=device)

        def run_full_short_prefill():
            h = hyper_in
            pending_hc = None
            lin_idx = 0
            for layer_i in range(40):
                hc_proj, hc_up, hc_nw, gdn_in, gdn_out, qkv_w, o_w, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s = w_sets[layer_i % n_sets]
                h, mixed, lg = hyper_decode(
                    h, pending_hc, norm_weight=hc_nw, eps=1e-6, streams=4,
                    projection=hc_proj[:260], up_weight=hc_up, pdl=True,
                    counters=hc_counters, padded_projection=hc_proj,
                )
                if layer_i % 4 != 3:
                    proj = F.linear(mixed, gdn_in)
                    core = gdn_fused_verify(
                        proj, conv_w, A_log, dt_bias, norm_w, 1e-6, pool, lin_idx, cpend[lin_idx],
                        batch=B, tokens=t_cap, num_key_heads=hk, num_value_heads=hv, key_dim=kd, value_dim=vd,
                    )
                    attn_out = F.linear(core.reshape(rows_t, hv * vd), gdn_out)
                    lin_idx += 1
                else:
                    qkv = F.linear(mixed, qkv_w)
                    q = qkv[:, :4096].reshape(rows_t, 16, 256).contiguous()
                    gt = qkv[:, 4096:8192].reshape(rows_t, 16, 256).contiguous()
                    sc = block_scores(idx_rows, prows_t, 0, iq_t, pos_t, idx_nw, 1e-6, cos_b, sin_b, 4)
                    sel, _ = select_from_scores(sc, pos_t, 4, 512)
                    att = qsa_decode(q, gt, keys, vals, units_t, 0, sel, pos_t, scale=256**-0.5, block=4, pdl=True)
                    attn_out = F.linear(att, o_w)
                h, mixed, lg = hyper_decode(
                    h, (attn_out, lg), norm_weight=hc_nw, eps=1e-6, streams=4,
                    projection=hc_proj[:260], up_weight=hc_up, pdl=True,
                    counters=hc_counters, padded_projection=hc_proj,
                )
                mlp_out = moe_decode(
                    mixed, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s,
                    counters=m_counters, pdl=True,
                )
                pending_hc = (mlp_out, lg)
            gdn_verify_commit(
                pool, cpend, num_layers, soff, soff, coff, acc_t,
                num_value_heads=hv, key_dim=kd, value_dim=vd, conv_dim=conv_dim, conv_width=4,
            )
            # 1 MTP layer (rows_d = B * 17)
            hc_proj, hc_up, hc_nw, _, _, qkv_w, o_w, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s = w_sets[0]
            hd, mixed_d, lg_d = hyper_decode(
                hyper_d, None, norm_weight=hc_nw, eps=1e-6, streams=4,
                projection=hc_proj[:260], up_weight=hc_up, pdl=True,
                counters=hc_counters, padded_projection=hc_proj,
            )
            qkv_d = F.linear(mixed_d, qkv_w)
            qd = qkv_d[:, :4096].reshape(rows_d, 16, 256).contiguous()
            gtd = qkv_d[:, 4096:8192].reshape(rows_d, 16, 256).contiguous()
            sc_d = block_scores(idx_rows, prows_d, 0, iq_d, pos_d, idx_nw, 1e-6, cos_b, sin_b, 4)
            sel_d, _ = select_from_scores(sc_d, pos_d, 4, 512)
            att_d = qsa_decode(qd, gtd, keys, vals, units_d, 0, sel_d, pos_d, scale=256**-0.5, block=4, pdl=True)
            attn_out_d = F.linear(att_d, o_w)
            hd, mixed_d, lg_d = hyper_decode(
                hd, (attn_out_d, lg_d), norm_weight=hc_nw, eps=1e-6, streams=4,
                projection=hc_proj[:260], up_weight=hc_up, pdl=True,
                counters=hc_counters, padded_projection=hc_proj,
            )
            _ = moe_decode(
                mixed_d, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s,
                counters=m_counters, pdl=True,
            )

        # Warmup and capture single CUDA graph
        for _ in range(3):
            run_full_short_prefill()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_full_short_prefill()
        t_graph = bench_ms(lambda: graph.replay(), warmup=5, iters=25)
        results["short_prefill_40L_ms"][f"B{B}_T16_plus_MTP"] = round(t_graph, 3)
    return results


def bench_moe_breakdown_and_sweep(device: torch.device) -> dict:
    """Break down moe_decode into router/w13/w2 and sweep (warps, stages, bn) at rows=24 and 48."""
    results: dict = {}
    torch.manual_seed(11)
    gate_w = torch.randn((EXPERTS, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
    sh_gate_w = torch.randn((1, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
    sh_g = torch.randn((INTER, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
    sh_u = torch.randn((INTER, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
    sh_d = torch.randn((HIDDEN, INTER), dtype=torch.bfloat16, device=device) * 0.02
    w13 = torch.randn((EXPERTS, 2 * INTER, HIDDEN), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    w13_s = torch.ones((EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), dtype=torch.float32, device=device)
    w2 = torch.randn((EXPERTS, HIDDEN, INTER), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    w2_s = torch.ones((EXPERTS, HIDDEN // GROUP, INTER // GROUP), dtype=torch.float32, device=device)
    counters = moe_counters_for(device)

    for rows in (16, 24, 48):
        x = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device=device) * 0.1
        # Current moe_decode (captured in graph for clean GPU time)
        for _ in range(3):
            moe_decode(x, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s, counters=counters, pdl=True)
        torch.cuda.synchronize()
        g_cur = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cur):
            moe_decode(x, gate_w, sh_gate_w, sh_g, sh_u, sh_d, w13, w13_s, w2, w2_s, counters=counters, pdl=True)
        t_cur_us = bench_ms(lambda: g_cur.replay(), warmup=10, iters=100) * 1000.0

        num_mb = triton.cdiv(rows, M_BLOCK)
        padded_t = num_mb * M_BLOCK
        routes = padded_t * TOPK
        r_pow2 = max(M_BLOCK * TOPK, triton.next_power_of_2(rows * TOPK))
        max_live = min(rows * TOPK, EXPERTS)
        large = rows > M_BLOCK
        logw = ROUTER_TILES * ROUTER_BN
        router_partial = torch.empty((ROUTER_KSPLIT, padded_t, logw), dtype=torch.float32, device=device)
        logits = torch.empty((padded_t, logw), dtype=torch.float32, device=device)
        xq = torch.empty((padded_t, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
        xs = torch.empty((padded_t, HIDDEN // GROUP), dtype=torch.float32, device=device)
        topk_w = torch.empty((routes,), dtype=torch.float32, device=device)
        top_id = torch.empty((routes,), dtype=torch.int32, device=device)
        slot_expert = torch.empty((max_live,), dtype=torch.int32, device=device)
        slot_count = torch.empty((max_live,), dtype=torch.int32, device=device)
        slot_routes = torch.empty((max_live, padded_t), dtype=torch.int32, device=device)
        num_live = torch.empty((1,), dtype=torch.int32, device=device)
        scratch = torch.empty((2 * EXPERTS,), dtype=torch.int32, device=device)
        act_fp8 = torch.empty((routes, INTER), dtype=torch.float8_e4m3fn, device=device)
        act_bf16 = torch.empty((routes, INTER), dtype=torch.bfloat16, device=device)
        act_scale = torch.empty((routes, INTER // GROUP), dtype=torch.float32, device=device)
        shared_act = torch.empty((padded_t, INTER), dtype=torch.bfloat16, device=device)
        partial = torch.empty((routes, HIDDEN), dtype=torch.bfloat16, device=device)
        shared_out = torch.empty((padded_t, HIDDEN), dtype=torch.bfloat16, device=device)
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)

        def run_router():
            _router_kernel[(ROUTER_TILES, ROUTER_KSPLIT)](
                x, gate_w, sh_gate_w, router_partial, logits, xq, xs, topk_w, top_id,
                slot_expert, slot_count, slot_routes, num_live, scratch, counters[:1], counters[1:1 + ROUTER_TILES], rows,
                BM=M_BLOCK, NUM_MB=num_mb, PADDED_T=padded_t, R_POW2=r_pow2, ROUTE_STRIDE=padded_t,
                H=HIDDEN, E=EXPERTS, K_TOP=TOPK, BN=ROUTER_BN, BK=ROUTER_BK, KSPLIT=ROUTER_KSPLIT,
                LOGW=logw, NUM_TILES=ROUTER_TILES, G=GROUP, USE_PDL=False, num_warps=ROUTER_WARPS, num_stages=3,
            )

        run_router()
        torch.cuda.synchronize()
        live_val = int(num_live.item())
        t_router_us = bench_ms(run_router, warmup=10, iters=100) * 1000.0

        row_res: dict = {
            "current_graph_us": round(t_cur_us, 2),
            "num_live_experts": live_val,
            "router_us": round(t_router_us, 2),
            "w13_sweep_us": {},
            "w2_sweep_us": {},
        }
        if large:
            nt_shared = INTER // SHARED_BN
            for w13_bn, quant_out, warps, stages in [
                (128, True, 4, 2),
                (128, True, 4, 3),
                (128, True, 8, 2),
                (128, True, 8, 3),
                (128, True, 8, 4),
                (64, False, 4, 3),
                (64, False, 4, 4),
            ]:
                a_buf = act_fp8 if quant_out else act_bf16
                def run_w13(bn=w13_bn, qo=quant_out, nw=warps, ns=stages, ab=a_buf):
                    _w13_kernel[(nt_shared + max_live * (INTER // bn),)](
                        x, xq, xs, w13, w13_s, sh_g, sh_u,
                        slot_expert, slot_count, slot_routes, num_live, ab, act_scale, shared_act, rows,
                        BM=M_BLOCK, ROUTE_STRIDE=padded_t, H=HIDDEN, I=INTER, K_TOP=TOPK, BN=bn, BK=GROUP,
                        SBN=SHARED_BN, NT_SHARED=nt_shared, QUANT_OUT=qo, USE_PDL=False, num_warps=nw, num_stages=ns,
                    )
                t_us = bench_ms(run_w13, warmup=10, iters=80) * 1000.0
                row_res["w13_sweep_us"][f"bn{w13_bn}_q{int(quant_out)}_w{warps}_s{stages}"] = round(t_us, 2)

            # Populate act_fp8 with bn=128
            _w13_kernel[(nt_shared + max_live * (INTER // 128),)](
                x, xq, xs, w13, w13_s, sh_g, sh_u,
                slot_expert, slot_count, slot_routes, num_live, act_fp8, act_scale, shared_act, rows,
                BM=M_BLOCK, ROUTE_STRIDE=padded_t, H=HIDDEN, I=INTER, K_TOP=TOPK, BN=128, BK=GROUP,
                SBN=SHARED_BN, NT_SHARED=nt_shared, QUANT_OUT=True, USE_PDL=False, num_warps=4, num_stages=3,
            )
            torch.cuda.synchronize()
            for w2_bn, warps, stages in [
                (64, 4, 3),
                (64, 4, 4),
                (128, 4, 2),
                (128, 4, 3),
                (128, 4, 4),
                (128, 8, 2),
                (128, 8, 3),
                (128, 8, 4),
            ]:
                def run_w2(bn=w2_bn, nw=warps, ns=stages):
                    _w2_kernel[((max_live + 1) * (HIDDEN // bn),)](
                        act_fp8, act_scale, shared_act, w2, w2_s, sh_d, logits, topk_w,
                        slot_expert, slot_count, slot_routes, num_live, partial, shared_out, out,
                        counters[1 + ROUTER_TILES:], rows,
                        BM=M_BLOCK, ROUTE_STRIDE=padded_t, H=HIDDEN, I=INTER, E=EXPERTS, K_TOP=TOPK,
                        BN=bn, BK=GROUP, LOGW=logw, PREQUANT=True, USE_PDL=False, num_warps=nw, num_stages=ns,
                    )
                t_us = bench_ms(run_w2, warmup=10, iters=80) * 1000.0
                row_res["w2_sweep_us"][f"bn{w2_bn}_w{warps}_s{stages}"] = round(t_us, 2)
        results[f"rows_{rows}"] = row_res
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    device = torch.device("cuda")
    t0 = time.perf_counter()
    report = {
        "gpu": torch.cuda.get_device_name(device),
        "select_topk": verify_and_bench_topk(device),
        "short_prefill": verify_short_prefill_components(device),
        "moe_sweep": bench_moe_breakdown_and_sweep(device),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
