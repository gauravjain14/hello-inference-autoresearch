"""Neon v8 ForgeMegakernel Tier-1 CUDA-Graph Mid-State Oracle (1x H200, ~60s).

Measures pure CUDA-graph replay latency (_bench_graph_us — enforced by active rule
`require_cuda_graph_timing_in_tier1_oracle`), exact accuracy, and 0-ULP replay determinism
for ALL v8 candidate optimizations targeting b=16 < 20.0 ms (beating vLLM 20.96 ms across b=1..16):

  1. M2 Dense FP8 (actual DeepSeek-V4.1-Flash TP4 shapes at M=96):
     - qkv_projection (1792 x 5120 = 9.18M): baseline _dequant_path vs Humming (MIN_NK=9M) vs cached BF16
     - shared.w13 (1152 x 5120): baseline _dequant_path vs cached BF16 (+ skip_fake_quant, cuBLAS mm)
     - shared.w2 (5120 x 576): baseline _dequant_path vs cached BF16 (+ skip_fake_quant, cuBLAS mm)
     - wo_a grouped (G=2, 1024 x 4096): baseline _dequant_path vs cached BF16 vs torch.bmm
  2. M4/M5 HC Transition (rows=6, 48, 96):
     - baseline HC_A (BD=64, W=4) + HC_B (BB=512, W=2) with PDL=1 vs PDL=0
     - wave-aligned BD=128 (40 chunks = 120 CTAs = 1 wave on 132 SMs!), BB=1024, W=4/8
     - DeepGEMM Hopper TMA+WGMMA tf32_hc_prenorm_gemm (RESIN_M_HC_LARGE_MIN_ROWS=48)
  3. M7 Sparse MLA Decode K1 (H=16, rows=6 and 96):
     - baseline (w8, st1, bk32, vec32=0) vs VEC32=1 (128-bit LDG.E.128), w4/st1/sp2 (192 CTAs = 1 wave @2 CTA/SM),
       BK=64, UNCHAIN=1
"""
from __future__ import annotations

import json
import os

import pytest
import torch


def _emit_oracle(payload: dict) -> None:
    line = json.dumps(payload)
    print(f"[FORGE_ORACLE] {line}", flush=True)
    rep = os.environ.get("ARC_OPTEST_REPORT")
    if rep:
        with open(rep, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _bench_graph_us(fn, *, warmup: int = 8, replays: int = 80):
    """Capture `fn` inside a CUDA graph, verify replay determinism, and return (us_per_replay, out_eager, r1, r2)."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(warmup):
            out_eager = fn()
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=s):
        g_out = fn()
    torch.cuda.synchronize()
    cg.replay()
    torch.cuda.synchronize()
    r1 = tuple(t.clone() for t in g_out) if isinstance(g_out, tuple) else g_out.clone()
    cg.replay()
    torch.cuda.synchronize()
    r2 = tuple(t.clone() for t in g_out) if isinstance(g_out, tuple) else g_out.clone()
    for _ in range(6):
        cg.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(replays):
        cg.replay()
    ev1.record()
    torch.cuda.synchronize()
    us = (ev0.elapsed_time(ev1) * 1000.0) / replays
    return us, out_eager, r1, r2


def _all_equal(a, b) -> bool:
    if isinstance(a, tuple):
        return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(torch.equal(a, b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
def test_1_v8_m2_small_dense_fp8_graph(monkeypatch):
    """M2: Exact DeepSeek-V4.1-Flash TP4 shapes at M=96 (qkv 1792x5120, shared.w13, shared.w2, wo_a G=2)."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(123)
    m = 96

    # 1. Single-group shapes
    single_shapes = [
        ("qkv_1792x5120", 1792, 5120),
        ("shared_w13_1152x5120", 1152, 5120),
        ("shared_w2_5120x576", 5120, 576),
    ]
    for label, n, k in single_shapes:
        x = (torch.randn(m, k, device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
        w = (torch.randn(n, k, device=device, dtype=torch.float32, generator=g) * 0.25).to(torch.float8_e4m3fn)
        ws = torch.full(((n + 31) // 32, k // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        bytes_moved = m * k * 2 + n * k + m * n * 2

        # Baseline (neon-tp4-v7): MIN_NK=10M, cache_small_bf16=0 -> _dequant_path
        monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_INVARIANT", "0")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_ORDERED", "1")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_MAX_ROWS", "512")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "10000000")
        monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "0")
        monkeypatch.setenv("RESIN_M_FP8_CACHE_SMALL_BF16", "0")
        monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "0")
        monkeypatch.setenv("RESIN_M_FP8_CUBLAS_MM", "0")
        lane_m.flag.cache_clear()
        gemm_base = Fp8Block32Gemm(w.clone(), ws.clone())
        base_us, ref, _, _ = _bench_graph_us(lambda: gemm_base(x))

        # Exact BF16 matmul reference (same precision class as Humming W8A16)
        w_exact = (w.float() * 1.0).bfloat16()
        ref_bf16 = torch.mm(x, w_exact.t())

        # Candidate A: Humming W8A16 with MIN_NK=9M (applicable to qkv 1792x5120)
        if n * k >= 9_000_000 and k % 128 == 0:
            monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "9000000")
            lane_m.flag.cache_clear()
            gemm_hum = Fp8Block32Gemm(w.clone(), ws.clone())
            hum_us, out_h, r1, r2 = _bench_graph_us(lambda: gemm_hum(x))
            diff = (out_h.float() - ref_bf16.float()).abs()
            _emit_oracle({
                "name": f"v8_m2_humming9m_{label}",
                "op_family": "dense_fp8",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(hum_us, 2),
                "bytes_moved": bytes_moved,
                "max_abs_diff": round(float(diff.max().item()), 6),
                "rel_l2_diff": round(float(diff.norm().item() / max(ref_bf16.float().norm().item(), 1e-6)), 6),
                "bit_exact": False,
                "graph_eq": _all_equal(r1, out_h),
                "replay_self_eq": _all_equal(r1, r2),
                "tol_abs": 0.25,
                "tol_rel": 0.02,
                "notes": f"GRAPH_US MIN_NK=9M Humming W8A16 ({m},{n},{k})",
            })

        # Candidate B: Cached BF16 weight + keep fake quant (0-ULP vs baseline!)
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "10000000")
        monkeypatch.setenv("RESIN_M_FP8_CACHE_SMALL_BF16", "1")
        monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "0")
        monkeypatch.setenv("RESIN_M_FP8_CUBLAS_MM", "0")
        lane_m.flag.cache_clear()
        gemm_cb = Fp8Block32Gemm(w.clone(), ws.clone())
        cb_us, out_cb, r1, r2 = _bench_graph_us(lambda: gemm_cb(x))
        diff = (out_cb.float() - ref.float()).abs()
        _emit_oracle({
            "name": f"v8_m2_cachebf16_exact_{label}",
            "op_family": "dense_fp8",
            "baseline_us": round(base_us, 2),
            "candidate_us": round(cb_us, 2),
            "bytes_moved": bytes_moved + n * k,
            "max_abs_diff": round(float(diff.max().item()), 6),
            "rel_l2_diff": round(float(diff.norm().item() / max(ref.float().norm().item(), 1e-6)), 6),
            "bit_exact": bool(float(diff.max().item()) == 0.0),
            "graph_eq": _all_equal(r1, out_cb),
            "replay_self_eq": _all_equal(r1, r2),
            "tol_abs": 0.05,
            "tol_rel": 0.005,
            "notes": f"GRAPH_US cache_small_bf16=1 skip_fq=0 ({m},{n},{k})",
        })

        # Candidate C: Cached BF16 weight + skip fake quant (BF16 activations, matches Humming W8A16)
        monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "1")
        for use_mm in ("0", "1"):
            monkeypatch.setenv("RESIN_M_FP8_CUBLAS_MM", use_mm)
            lane_m.flag.cache_clear()
            gemm_cf = Fp8Block32Gemm(w.clone(), ws.clone())
            cf_us, out_cf, r1, r2 = _bench_graph_us(lambda: gemm_cf(x))
            diff = (out_cf.float() - ref_bf16.float()).abs()
            _emit_oracle({
                "name": f"v8_m2_cachebf16_skipfq_mm{use_mm}_{label}",
                "op_family": "dense_fp8",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(cf_us, 2),
                "bytes_moved": bytes_moved + n * k,
                "max_abs_diff": round(float(diff.max().item()), 6),
                "rel_l2_diff": round(float(diff.norm().item() / max(ref_bf16.float().norm().item(), 1e-6)), 6),
                "bit_exact": bool(float(diff.max().item()) == 0.0),
                "graph_eq": _all_equal(r1, out_cf),
                "replay_self_eq": _all_equal(r1, r2),
                "tol_abs": 0.25,
                "tol_rel": 0.02,
                "notes": f"GRAPH_US cache_small_bf16=1 skip_fq=1 mm={use_mm} ({m},{n},{k})",
            })

    # 2. Grouped wo_a shape: G=2, N=1024, K=4096
    groups, n, k = 2, 1024, 4096
    xg = (torch.randn(m, groups, k, device=device, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
    wg = (torch.randn(groups, n, k, device=device, dtype=torch.float32, generator=g) * 0.25).to(torch.float8_e4m3fn)
    wsg = torch.full((groups, (n + 31) // 32, k // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    bytes_g = groups * (m * k * 2 + n * k + m * n * 2)

    monkeypatch.setenv("RESIN_M_FP8_CACHE_SMALL_BF16", "0")
    monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "0")
    monkeypatch.setenv("RESIN_M_FP8_GROUPED_BMM", "0")
    lane_m.flag.cache_clear()
    gemm_gbase = Fp8Block32Gemm(wg.clone(), wsg.clone())
    gbase_us, gref, _, _ = _bench_graph_us(lambda: gemm_gbase(xg))
    gref_bf16 = torch.bmm(xg.transpose(0, 1), wg.float().bfloat16().transpose(1, 2)).transpose(0, 1).contiguous()

    for skip_fq, bmm_flag, tag in (
        ("0", "0", "cachebf16_exact"),
        ("1", "0", "cachebf16_skipfq_dg"),
        ("1", "1", "cachebf16_skipfq_bmm"),
    ):
        monkeypatch.setenv("RESIN_M_FP8_CACHE_SMALL_BF16", "1")
        monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", skip_fq)
        monkeypatch.setenv("RESIN_M_FP8_GROUPED_BMM", bmm_flag)
        lane_m.flag.cache_clear()
        gemm_gc = Fp8Block32Gemm(wg.clone(), wsg.clone())
        gc_us, out_gc, r1, r2 = _bench_graph_us(lambda: gemm_gc(xg))
        cmp_ref = gref if skip_fq == "0" else gref_bf16
        diff = (out_gc.float() - cmp_ref.float()).abs()
        _emit_oracle({
            "name": f"v8_m2_woa_{tag}",
            "op_family": "dense_fp8",
            "baseline_us": round(gbase_us, 2),
            "candidate_us": round(gc_us, 2),
            "bytes_moved": bytes_g,
            "max_abs_diff": round(float(diff.max().item()), 6),
            "rel_l2_diff": round(float(diff.norm().item() / max(cmp_ref.float().norm().item(), 1e-6)), 6),
            "bit_exact": bool(float(diff.max().item()) == 0.0),
            "graph_eq": _all_equal(r1, out_gc),
            "replay_self_eq": _all_equal(r1, r2),
            "tol_abs": 0.25,
            "tol_rel": 0.02,
            "notes": f"GRAPH_US wo_a G=2 ({m},2,{n},{k}) {tag}",
        })


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
def test_2_v8_m5_hc_tiling_and_deepgemm_graph(monkeypatch):
    """M4/M5: Wave-aligned HC_A/HC_B tiling, PDL on/off, and DeepGEMM tf32_hc_prenorm_gemm at r=6, 48, 96."""
    from resin_models_cuda.deepseek_v41 import lane_m

    device = torch.device("cuda:0")
    dim, hc, nmix = 5120, 4, 24
    g = torch.Generator(device=device).manual_seed(88)
    fn = torch.randn(nmix, hc * dim, dtype=torch.float32, device=device, generator=g) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.randn(nmix, dtype=torch.float32, device=device, generator=g) * 0.05
    nw = torch.ones(dim, dtype=torch.bfloat16, device=device)

    for rows in (6, 48, 96):
        out = (torch.randn(rows, dim, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
        res = (torch.randn(rows, hc, dim, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
        post = torch.full((rows, hc), 0.5, dtype=torch.float32, device=device)
        comb = torch.eye(hc, dtype=torch.float32, device=device).expand(rows, hc, hc).contiguous()
        pre_s = torch.full((rows, hc), 0.25, dtype=torch.float32, device=device)
        bytes_moved = rows * (4 * dim * 2 * 2 + dim * 2 * 2) + nmix * 4 * dim * 4

        def _set_env(pdl, bd, bb, wa, wb, lmin, lazy):
            monkeypatch.setenv("RESIN_M_HC_TF32", "1")
            monkeypatch.setenv("RESIN_M_HC_FUSED", "0")
            monkeypatch.setenv("RESIN_M_PDL", pdl)
            monkeypatch.setenv("RESIN_M_HC_PDL", pdl)
            monkeypatch.setenv("RESIN_M_HC_BLOCK_D", str(bd))
            monkeypatch.setenv("RESIN_M_HC_BLOCK_B", str(bb))
            monkeypatch.setenv("RESIN_M_HC_A_WARPS", str(wa))
            monkeypatch.setenv("RESIN_M_HC_B_WARPS", str(wb))
            monkeypatch.setenv("RESIN_M_HC_LARGE_MIN_ROWS", str(lmin))
            monkeypatch.setenv("RESIN_M_HC_LAZY_FN", lazy)
            lane_m.flag.cache_clear()

        # Baseline (neon-tp4-v7): PDL=1, BD=64, BB=512, wa=4, wb=2, lmin=512
        _set_env("1", 64, 512, 4, 2, 512, "0")
        base_us, ref, _, _ = _bench_graph_us(
            lambda: lane_m.hc_transition(out, res, post, comb, pre_s, fn, scale, base, nw,
                                         norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False)
        )

        configs = [
            ("pdl0_bd64_bb512", "0", 64, 512, 4, 2, 512, "0"),
            ("pdl1_bd64_bb1024_wb4", "1", 64, 1024, 4, 4, 512, "0"),
            ("pdl0_bd64_bb1024_wb4", "0", 64, 1024, 4, 4, 512, "0"),
            ("pdl1_bd128_bb1024_w4_w4", "1", 128, 1024, 4, 4, 512, "1"),
            ("pdl1_bd128_bb1024_w8_w4", "1", 128, 1024, 8, 4, 512, "1"),
            ("pdl0_bd128_bb1024_w8_w4", "0", 128, 1024, 8, 4, 512, "1"),
            ("deepgemm_large_bb1024", "0", 64, 1024, 4, 4, 1, "0"),
        ]
        for tag, pdl, bd, bb, wa, wb, lmin, lazy in configs:
            _set_env(pdl, bd, bb, wa, wb, lmin, lazy)
            cand_us, got, r1, r2 = _bench_graph_us(
                lambda: lane_m.hc_transition(out, res, post, comb, pre_s, fn, scale, base, nw,
                                             norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False)
            )
            v_diff = float((got[0].float() - ref[0].float()).abs().max().item())
            c_diff = float((got[4].float() - ref[4].float()).abs().max().item())
            _emit_oracle({
                "name": f"v8_hc_r{rows}_{tag}",
                "op_family": "hc_megakernel",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(cand_us, 2),
                "bytes_moved": bytes_moved,
                "max_abs_diff": round(max(v_diff, c_diff), 6),
                "rel_l2_diff": round(float((got[0].float() - ref[0].float()).norm().item() / max(ref[0].float().norm().item(), 1e-6)), 6),
                "bit_exact": bool(max(v_diff, c_diff) == 0.0),
                "graph_eq": _all_equal(r1, got),
                "replay_self_eq": _all_equal(r1, r2),
                "tol_abs": 0.05,
                "tol_rel": 0.01,
                "notes": f"GRAPH_US r={rows} v_diff={v_diff:.2e} comb_diff={c_diff:.2e}",
            })


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
def test_3_v8_m7_k1_vec32_and_occupancy_graph(monkeypatch):
    """M7: K1 H=16 vectorized 128-bit loads (VEC32=1), w4/st1/sp2 (192 CTAs = 1 wave), BK=64, UNCHAIN=1."""
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(99)
    heads, pages, tok = 16, 64, 128
    win_cache = torch.randint(0, 120, (pages, tok, 1, 528), dtype=torch.uint8, device=device, generator=g)
    win_cache[..., 512:] = 127
    ext_cache = torch.randint(0, 120, (pages, tok, 1, 288), dtype=torch.uint8, device=device, generator=g)
    ext_cache[..., 256:] = 56
    cos_sin = torch.zeros((4096, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0
    sink = torch.zeros(heads, dtype=torch.float32, device=device)

    for rows in (6, 96):
        q = (torch.randn(rows, heads, 512, dtype=torch.float32, device=device, generator=g) * 0.25).to(torch.bfloat16)
        pos = torch.arange(rows, dtype=torch.int32, device=device) + 200
        # Realistic verify pattern: consecutive rows share overlapping window & extra indices
        w_base = torch.arange(128, dtype=torch.int32, device=device)
        win_idx = ((torch.arange(rows, dtype=torch.int32, device=device)[:, None] // 6) * 200 + w_base[None, :]) % (pages * tok)
        e_base = torch.arange(512, dtype=torch.int32, device=device) * 3
        ext_idx = ((torch.arange(rows, dtype=torch.int32, device=device)[:, None] // 6) * 700 + e_base[None, :]) % (pages * tok)
        bytes_moved = rows * (128 * 528 + 512 * 288 + heads * 512 * 4)

        def _set_k1(w, st, bk, sp, v32, unc):
            monkeypatch.setenv("RESIN_M_K1_WARPS", str(w))
            monkeypatch.setenv("RESIN_M_K1_STAGES", str(st))
            monkeypatch.setenv("RESIN_M_K1_BK", str(bk))
            monkeypatch.setenv("RESIN_M_K1_SPLIT", str(sp))
            monkeypatch.setenv("RESIN_M_K1_VEC32", str(v32))
            monkeypatch.setenv("RESIN_M_K1_UNCHAIN", str(unc))
            monkeypatch.setenv("RESIN_M_K1_MAXNREG", "0")

        # Baseline (neon-tp4-v7): w=8, st=1, bk=32, sp=0(auto), vec32=0, unchain=0
        _set_k1(8, 1, 32, 0, 0, 0)
        base_us, ref, _, _ = _bench_graph_us(
            lambda: k1.kernel_fn(q, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, 512 ** -0.5)
        )

        configs = [
            ("vec32_w8_st1_bk32", 8, 1, 32, 0, 1, 0),
            ("vec32_w4_st1_bk32_sp1", 4, 1, 32, 1, 1, 0),
            ("vec32_w4_st1_bk32_sp2", 4, 1, 32, 2, 1, 0),
            ("w4_st1_bk32_sp2", 4, 1, 32, 2, 0, 0),
            ("vec32_w8_st1_bk64_sp1", 8, 1, 64, 1, 1, 0),
            ("w8_st1_bk64_sp1", 8, 1, 64, 1, 0, 0),
            ("vec32_w8_st1_bk32_unc1", 8, 1, 32, 0, 1, 1),
            ("w8_st1_bk32_unc1", 8, 1, 32, 0, 0, 1),
        ]
        for tag, w, st, bk, sp, v32, unc in configs:
            _set_k1(w, st, bk, sp, v32, unc)
            try:
                cand_us, got, r1, r2 = _bench_graph_us(
                    lambda: k1.kernel_fn(q, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, 512 ** -0.5)
                )
            except Exception as exc:
                print(f"[v8_k1_skip] r={rows} {tag}: {exc}", flush=True)
                continue
            diff = (got.float() - ref.float()).abs()
            _emit_oracle({
                "name": f"v8_k1_r{rows}_{tag}",
                "op_family": "sparse_mla_decode",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(cand_us, 2),
                "bytes_moved": bytes_moved,
                "max_abs_diff": round(float(diff.max().item()), 6),
                "rel_l2_diff": round(float(diff.norm().item() / max(ref.float().norm().item(), 1e-6)), 6),
                "bit_exact": bool(float(diff.max().item()) == 0.0),
                "graph_eq": _all_equal(r1, got),
                "replay_self_eq": _all_equal(r1, r2),
                "tol_abs": 0.15,
                "tol_rel": 0.01,
                "notes": f"GRAPH_US H=16 rows={rows} {tag}",
            })
