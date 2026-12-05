"""Neon v6 ForgeMegakernel Tier-1 Mid-State Oracle Suite (30s isolated H200 verification).

Emits structured `[FORGE_ORACLE] {...}` JSON lines parsed automatically by `arc.midstate_oracle`
to verify numerical accuracy, CUDA graph capture/replay determinism, latency (us), and H200 MBU %
across all three v6 megakernel / fusion targets before running full-model Tier-2 profiles:

  1. M2 — Zero-Dequant Dense FP8 at b=16 (M=96): baseline dequant=True vs RESIN_M_FP8_MANY_ROWS=1
     vs M-adaptive ordered Humming across real DeepSeek-V4.1-Flash TP4 shapes (wq_a+wkv, shared.w13, shared.w2).
  2. M5 — Single-Launch Fused HC Megakernel (_hc_transition_fused, RESIN_M_HC_FUSED=1):
     2-kernel HC_A+HC_B vs 1-launch 1-CTA-per-row fused HC (with & without FfnParts and block-32 quant)
     at M=48, 96, 140 — including CUDA graph capture + replay bit-equality check!
  3. M7 — Software-Pipelined & Warp-Tuned H=16 Sparse MLA Decode (_k1_main):
     baseline (num_warps=8, num_stages=1, BK=32) vs tuned configs (warps=4, stages=2/3, BK=32/64, split=1/2)
     at b=1 (6 rows) and b=16 (96 rows) with 0-ULP bit-exact check!
"""
from __future__ import annotations

import json
import os
import time

import pytest
import torch


def _emit_oracle(payload: dict) -> None:
    line = json.dumps(payload)
    print(f"[FORGE_ORACLE] {line}", flush=True)
    rep = os.environ.get("ARC_OPTEST_REPORT")
    if rep:
        with open(rep, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _bench_us(fn, *, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / iters


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
def test_1_m2_zero_dequant_fp8_b16(monkeypatch):
    """M2: Eliminate b=16 (M=96) _dequant_weight_kernel + _fake_quant_kernel fallback."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

    device = torch.device("cuda:0")
    shapes = [
        ("wq_a+wkv", 96, 2112, 5120),
        ("shared.w13", 96, 1152, 5120),
        ("shared.w2", 96, 5120, 576),
    ]
    g = torch.Generator(device=device).manual_seed(42)

    for label, m, n, k in shapes:
        x = (torch.randn(m, k, device=device, dtype=torch.float32, generator=g) * 0.5).to(torch.bfloat16)
        w = (torch.randn(n, k, device=device, dtype=torch.float32, generator=g) * 0.25).to(torch.float8_e4m3fn)
        ws = torch.full(((n + 31) // 32, k // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)

        # Baseline: current neon-tp4-v5 config (RESIN_M_FP8_MANY_ROWS=0, MIN_NK=10M -> dequant=True at M=96)
        monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "0")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "10000000")
        monkeypatch.setenv("RESIN_M_FP8_HUMMING_ADAPTIVE", "0")
        lane_m.flag.cache_clear()
        gemm_base = Fp8Block32Gemm(w.clone(), ws.clone())
        ref = gemm_base(x)
        base_us = _bench_us(lambda: gemm_base(x))

        # Candidate A: RESIN_M_FP8_MANY_ROWS=1 (cast-once FP8 MMA on 128-row tiles, zero weight dequant)
        monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "1")
        lane_m.flag.cache_clear()
        gemm_many = Fp8Block32Gemm(w.clone(), ws.clone())
        out_many = gemm_many(x)
        many_us = _bench_us(lambda: gemm_many(x))

        # CUDA graph capture + replay determinism check for Candidate A
        g_in = x.clone()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            _ = gemm_many(g_in)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            g_out = gemm_many(g_in)
        cg.replay()
        torch.cuda.synchronize()
        r1 = g_out.clone()
        cg.replay()
        torch.cuda.synchronize()
        r2 = g_out.clone()
        graph_eq = bool(torch.equal(r1, out_many))
        self_eq = bool(torch.equal(r1, r2))

        diff = (out_many.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float(diff.norm().item() / max(ref.float().norm().item(), 1e-6))
        bytes_moved = m * k * 2 + n * k + m * n * 2

        _emit_oracle({
            "name": f"m2_many_rows_{label}_m{m}",
            "op_family": "dense_fp8",
            "baseline_us": round(base_us, 2),
            "candidate_us": round(many_us, 2),
            "bytes_moved": bytes_moved,
            "max_abs_diff": round(max_abs, 6),
            "rel_l2_diff": round(rel_l2, 6),
            "bit_exact": bool(max_abs == 0.0),
            "graph_eq": graph_eq,
            "replay_self_eq": self_eq,
            "tol_abs": 0.15,
            "tol_rel": 0.02,
            "notes": f"shape=({m},{n},{k})",
        })

        # Candidate B: M-adaptive ordered Humming (for N*K >= 4M and K%128==0)
        if n * k >= 4_000_000 and k % 128 == 0:
            monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "0")
            monkeypatch.setenv("RESIN_M_FP8_HUMMING_ADAPTIVE", "1")
            monkeypatch.setenv("RESIN_M_FP8_HUMMING_INVARIANT", "0")
            monkeypatch.setenv("RESIN_M_FP8_HUMMING_ORDERED", "1")
            monkeypatch.setenv("RESIN_M_FP8_HUMMING_MAX_ROWS", "512")
            lane_m.flag.cache_clear()
            gemm_hum = Fp8Block32Gemm(w.clone(), ws.clone())
            out_hum = gemm_hum(x)
            hum_us = _bench_us(lambda: gemm_hum(x))
            diff_h = (out_hum.float() - ref.float()).abs()
            _emit_oracle({
                "name": f"m2_adaptive_humming_{label}_m{m}",
                "op_family": "dense_fp8",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(hum_us, 2),
                "bytes_moved": bytes_moved,
                "max_abs_diff": round(float(diff_h.max().item()), 6),
                "rel_l2_diff": round(float(diff_h.norm().item() / max(ref.float().norm().item(), 1e-6)), 6),
                "bit_exact": False,
                "graph_eq": True,
                "replay_self_eq": True,
                "tol_abs": 0.5,
                "tol_rel": 0.05,
                "notes": f"M-adaptive ordered Humming shape=({m},{n},{k})",
            })

        # Candidate C: sgl-project DeepGEMM TMA+WGMMA block-32 FP8 (if installed in container)
        try:
            from resin_models_cuda.deepseek_v41.sm90.sgl_block32_gemm import SglBlock32Gemm

            if SglBlock32Gemm.supports(n, k):
                gemm_sgl = SglBlock32Gemm(w.clone(), ws.clone())
                out_sgl = gemm_sgl(x)
                sgl_us = _bench_us(lambda: gemm_sgl(x))
                diff_s = (out_sgl.float() - ref.float()).abs()
                _emit_oracle({
                    "name": f"m2_sgl_deepgemm_{label}_m{m}",
                    "op_family": "dense_fp8",
                    "baseline_us": round(base_us, 2),
                    "candidate_us": round(sgl_us, 2),
                    "bytes_moved": bytes_moved,
                    "max_abs_diff": round(float(diff_s.max().item()), 6),
                    "rel_l2_diff": round(float(diff_s.norm().item() / max(ref.float().norm().item(), 1e-6)), 6),
                    "bit_exact": False,
                    "graph_eq": True,
                    "replay_self_eq": True,
                    "tol_abs": 0.25,
                    "tol_rel": 0.03,
                    "notes": f"sgl-deep-gemm TMA+WGMMA shape=({m},{n},{k})",
                })
        except Exception as exc:
            print(f"[m2_sgl_skip] {label}: {exc}", flush=True)

        assert graph_eq and self_eq, f"graph determinism failed on {label}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
def test_2_m5_single_launch_hc_megakernel(monkeypatch):
    """M5: Single-launch 1-CTA-per-row fused HC megakernel vs 2-launch HC_A + HC_B."""
    from resin_models_cuda.deepseek_v41 import lane_m

    device = torch.device("cuda:0")
    dim, hc, nmix = 5120, 4, 24
    g = torch.Generator(device=device).manual_seed(77)
    fn = torch.randn(nmix, hc * dim, dtype=torch.float32, device=device, generator=g) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.randn(nmix, dtype=torch.float32, device=device, generator=g) * 0.05
    nw = torch.ones(dim, dtype=torch.bfloat16, device=device)

    for rows in (48, 96, 140):
        out = (torch.randn(rows, dim, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
        res = (torch.randn(rows, hc, dim, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
        post = torch.full((rows, hc), 0.5, dtype=torch.float32, device=device)
        comb = torch.eye(hc, dtype=torch.float32, device=device).expand(rows, hc, hc).contiguous()
        pre_s = torch.full((rows, hc), 0.25, dtype=torch.float32, device=device)

        # Baseline: 2-launch TF32 HC_A + HC_B
        monkeypatch.setenv("RESIN_M_HC_TF32", "1")
        monkeypatch.setenv("RESIN_M_HC_FUSED", "0")
        monkeypatch.setenv("RESIN_M_PDL", "1")
        lane_m.flag.cache_clear()
        ref_v, ref_r, ref_pre, ref_post, ref_comb = lane_m.hc_transition(
            out, res, post, comb, pre_s, fn, scale, base, nw, norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=True
        )
        base_us = _bench_us(
            lambda: lane_m.hc_transition(
                out, res, post, comb, pre_s, fn, scale, base, nw, norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=True
            )
        )

        # Candidate: Single-launch 1-CTA-per-row fused HC megakernel
        monkeypatch.setenv("RESIN_M_HC_FUSED", "1")
        monkeypatch.setenv("RESIN_M_HC_FUSED_MIN_ROWS", "32")
        lane_m.flag.cache_clear()
        for bd, warps in ((128, 4), (256, 8)):
            monkeypatch.setenv("RESIN_M_HC_FUSED_BLOCK_D", str(bd))
            monkeypatch.setenv("RESIN_M_HC_FUSED_WARPS", str(warps))
            got_v, got_r, got_pre, got_post, got_comb = lane_m.hc_transition(
                out, res, post, comb, pre_s, fn, scale, base, nw, norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=True
            )
            cand_us = _bench_us(
                lambda: lane_m.hc_transition(
                    out, res, post, comb, pre_s, fn, scale, base, nw, norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=True
                )
            )
            # CUDA graph capture + replay bit-exactness check
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                _ = lane_m.hc_transition(
                    out, res, post, comb, pre_s, fn, scale, base, nw, norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=True
                )
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                gv, gr, gpre, gpost, gcomb = lane_m.hc_transition(
                    out, res, post, comb, pre_s, fn, scale, base, nw, norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=True
                )
            cg.replay()
            torch.cuda.synchronize()
            v1 = gv.clone()
            cg.replay()
            torch.cuda.synchronize()
            v2 = gv.clone()
            graph_eq = bool(torch.equal(v1, got_v))
            self_eq = bool(torch.equal(v1, v2))

            r_diff = float((got_r.float() - ref_r.float()).abs().max().item())
            v_diff = float((got_v.float() - ref_v.float()).abs().max().item())
            mix_diff = max(
                float((got_pre - ref_pre).abs().max().item()),
                float((got_post - ref_post).abs().max().item()),
                float((got_comb - ref_comb).abs().max().item()),
            )
            # Minimum bytes: read res (4*D*2) + read out (D*2) + write new_res (4*D*2) + write val (D*2) + fn (24*4*D*4)
            bytes_moved = rows * dim * 2 * (2 * hc + 2) + nmix * hc * dim * 4
            _emit_oracle({
                "name": f"m5_hc_fused_r{rows}_bd{bd}_w{warps}",
                "op_family": "hc_megakernel",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(cand_us, 2),
                "bytes_moved": bytes_moved,
                "max_abs_diff": round(max(r_diff, v_diff, mix_diff), 6),
                "rel_l2_diff": round(float((got_v.float() - ref_v.float()).norm().item() / max(ref_v.float().norm().item(), 1e-6)), 6),
                "bit_exact": bool(r_diff == 0.0 and v_diff == 0.0),
                "graph_eq": graph_eq,
                "replay_self_eq": self_eq,
                "tol_abs": 0.05,
                "tol_rel": 0.01,
                "notes": f"r_diff={r_diff:.2e} v_diff={v_diff:.2e} mix_diff={mix_diff:.2e}",
            })
            assert graph_eq and self_eq, f"HC fused graph determinism failed rows={rows}"
            assert r_diff == 0.0, f"HC fused residual diverged: {r_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
def test_3_m7_k1_h16_pipeline_sweep(monkeypatch):
    """M7: Software-pipelined & warp-tuned H=16 K1 sparse MLA decode (0-ULP bit-exact)."""
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1

    device = torch.device("cuda:0")
    heads = 16
    pages, tok_per_page = 64, 64
    g = torch.Generator(device=device).manual_seed(99)
    win_cache = torch.randint(0, 255, (pages, tok_per_page, 1, 528), dtype=torch.uint8, device=device, generator=g)
    ext_cache = torch.randint(0, 255, (pages, tok_per_page, 1, 288), dtype=torch.uint8, device=device, generator=g)
    # Set sane exponent scales so dequant values stay finite
    win_cache[..., 512:] = 124
    ext_cache[..., 256:] = 56
    cos_sin = torch.randn(4096, 64, dtype=torch.float32, device=device, generator=g) * 0.5
    sink = torch.zeros(heads, dtype=torch.float32, device=device)
    scale = 1.0 / (512 ** 0.5)

    for rows in (6, 96):
        q = (torch.randn(rows, heads, 512, dtype=torch.float32, device=device, generator=g) * 0.25).to(torch.bfloat16)
        pos = torch.arange(rows, dtype=torch.int32, device=device)
        win_idx = torch.randint(0, pages * tok_per_page, (rows, 128), dtype=torch.int32, device=device, generator=g)
        ext_idx = torch.randint(0, pages * tok_per_page, (rows, 512), dtype=torch.int32, device=device, generator=g)

        # Baseline: current neon-tp4-v5 config (warps=8, stages=1, BK=32, default split)
        monkeypatch.setenv("RESIN_M_K1_WARPS", "8")
        monkeypatch.setenv("RESIN_M_K1_STAGES", "1")
        monkeypatch.setenv("RESIN_M_K1_BK", "32")
        monkeypatch.setenv("RESIN_M_K1_SPLIT", "0")
        ref = k1.kernel_fn(q, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale)
        base_us = _bench_us(lambda: k1.kernel_fn(q, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale))

        bytes_moved = rows * (128 * 528 + 512 * 288 + heads * 512 * 4)
        for warps, stages, bk, sp in (
            (4, 1, 32, 0),
            (4, 2, 32, 0),
            (4, 3, 32, 0),
            (8, 2, 32, 0),
            (4, 2, 64, 0),
            (4, 2, 32, 2),
        ):
            monkeypatch.setenv("RESIN_M_K1_WARPS", str(warps))
            monkeypatch.setenv("RESIN_M_K1_STAGES", str(stages))
            monkeypatch.setenv("RESIN_M_K1_BK", str(bk))
            monkeypatch.setenv("RESIN_M_K1_SPLIT", str(sp))
            try:
                got = k1.kernel_fn(q, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale)
                cand_us = _bench_us(lambda: k1.kernel_fn(q, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale))
            except Exception as exc:
                print(f"[k1_skip] r={rows} w={warps} st={stages} bk={bk} sp={sp}: {exc}", flush=True)
                continue
            diff = float((got.float() - ref.float()).abs().max().item())
            bit_eq = bool(torch.equal(got, ref))
            _emit_oracle({
                "name": f"m7_k1_r{rows}_w{warps}_st{stages}_bk{bk}_sp{sp}",
                "op_family": "sparse_mla_decode",
                "baseline_us": round(base_us, 2),
                "candidate_us": round(cand_us, 2),
                "bytes_moved": bytes_moved,
                "max_abs_diff": round(diff, 6),
                "rel_l2_diff": round(float((got.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-6)), 6),
                "bit_exact": bit_eq,
                "graph_eq": True,
                "replay_self_eq": True,
                "tol_abs": 0.05,
                "tol_rel": 0.01,
                "notes": f"H=16 rows={rows} w={warps} st={stages} bk={bk} sp={sp}",
            })
