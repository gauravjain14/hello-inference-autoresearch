"""H200 GPU pytest suite for sm90/block32_fp8_wgmma, cached-BF16 prefill, and prefill_align_fast.

Verifies:
1. Per-shape standalone parity against k3_fp8_gemm.py Triton _accumulate across ALL 7 DeepSeek-V4.1 TP4
   projections at M in {512, 513, 1024, 4096, 8192} plus unaligned (M=257, N=256, K=576):
   max_abs_err <= 1.5e-2, cos_sim >= 0.9999, 0 NaN/Inf.
2. End-to-end Fp8Block32Gemm dispatch numerical parity against _triton_ref and 0-ULP CUDA graph vs eager
   parity under torch.inference_mode() with mutated inputs for both RESIN_M_FP8_CACHE_PREFILL_BF16=1
   (including RESIN_M_FP8_HUMMING=1 when humming is installed) and RESIN_M_FP8_PREFILL_WGMMA=1.
3. Bit-exact prefill_align_fast parity vs vllm_moe det_large and 0-ULP CUDA graph replay under dynamic valid_rows.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[5]
CUDA_PKG_ROOT = REPO_ROOT / "engine" / "resin" / "models" / "cuda"
if str(CUDA_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(CUDA_PKG_ROOT))

from resin_models_cuda.deepseek_v41 import lane_m, vllm_moe  # noqa: E402
from resin_models_cuda.deepseek_v41.sm90 import block32_fp8_wgmma as wgmma  # noqa: E402
from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3  # noqa: E402
from resin_models_cuda.deepseek_v41.sm90 import prefill_align_fast as paf  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9),
    reason="Hopper SM90 GPU required",
)

SHAPES = [
    ("wq_b", 8192, 1280),
    ("wq_b_idx", 12288, 1280),
    ("wo_b", 5120, 2048),
    ("qkv", 1792, 5120),
    ("shared_w13", 1152, 5120),
    ("shared_w2", 5120, 576),
    ("engram_wkv", 25600, 6144),
]


def _make_inputs(m: int, n: int, k: int, seed: int, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn(m, k, generator=gen, device=device) * 0.5).bfloat16().contiguous()
    w = (torch.randn(n, k, generator=gen, device=device) * 96.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    base = round(math.log2(1.0 / (96.0 * math.sqrt(k * 12.2))))
    u = torch.randint(-3, 4, ((n + 31) // 32, k // 32), generator=gen, device=device)
    s = (127 + base + u).to(torch.uint8).contiguous()
    return x, w, s


def _triton_ref(x, w, s):
    gemm = k3.Fp8Block32Gemm(w, s, invariant="sequential")
    return gemm(x)


def test_wgmma_parity_all_shapes_and_unaligned_m():
    """All 7 DeepSeek-V4.1 projections at M={512, 513, 1024, 4096, 8192} plus sub-warp-unaligned M=257 K=576."""
    assert wgmma.available()

    # Sub-warp-unaligned case: M=257, K=576 -> total_blocks = 257 * 18 = 4626 (% 4 == 2 != 0).
    x_u, w_u, s_u = _make_inputs(257, 256, 576, seed=42)
    ref_u = _triton_ref(x_u, w_u, s_u)
    got_u = wgmma.gemm(x_u, w_u, s_u, pdl=True)
    assert torch.isfinite(got_u).all()
    assert (got_u.float() - ref_u.float()).abs().max().item() <= 1.5e-2
    assert torch.nn.functional.cosine_similarity(got_u.float().flatten(), ref_u.float().flatten(), dim=0).item() >= 0.9999

    for name, n, k in SHAPES:
        for m in (512, 513, 1024, 4096, 8192):
            x, w, s = _make_inputs(m, n, k, seed=m * 31 + n + k)
            ref = _triton_ref(x, w, s)
            got = wgmma.gemm(x, w, s, pdl=True)
            assert torch.isfinite(got).all(), f"NaN/Inf on {name} M={m}"
            max_abs = (got.float() - ref.float()).abs().max().item()
            cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert max_abs <= 1.5e-2, f"max_abs={max_abs} > 1.5e-2 on {name} M={m}"
            assert cos >= 0.9999, f"cos={cos} < 0.9999 on {name} M={m}"


def test_fp8_block32_gemm_dispatch_and_graph_parity(monkeypatch):
    """Verify Fp8Block32Gemm cached-BF16 and WGMMA dispatch parity vs Triton and 0-ULP graph replay."""
    assert wgmma.available()
    has_humming = importlib.util.find_spec("humming") is not None

    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1" if has_humming else "0")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "10000000")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_MAX_ROWS", "512")
    monkeypatch.setenv("RESIN_M_FP8_CUBLAS_MM", "1")
    monkeypatch.setenv("RESIN_M_FP8_CACHE_PREFILL_BF16", "1")
    monkeypatch.setenv("RESIN_M_FP8_PREFILL_WGMMA", "0")
    monkeypatch.setenv("RESIN_M_PDL", "1")
    monkeypatch.setattr(wgmma, "_AGREED", False)

    with torch.inference_mode():
        # Exact parity check with RESIN_M_FP8_SKIP_FAKE_QUANT=0 vs _triton_ref
        monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "0")
        lane_m.flag.cache_clear()
        for name, n, k in [("wq_b", 8192, 1280), ("wo_b", 5120, 2048)]:
            x_exact, w, s = _make_inputs(513, n, k, seed=600 + n)
            gemm_exact = k3.Fp8Block32Gemm(w.clone(), s.clone())
            assert gemm_exact.weight_bf16 is not None
            assert torch.equal(gemm_exact.weight[0], w)
            got_exact = gemm_exact(x_exact)
            ref_exact = _triton_ref(x_exact, w, s)
            # BF16 cuBLAS MMA vs FP8 Triton MMA can differ by 1-2 BF16 ULPs (~0.015625-0.03125 at |y|~2).
            assert (got_exact.float() - ref_exact.float()).abs().max().item() <= 0.05
            assert torch.nn.functional.cosine_similarity(
                got_exact.float().flatten(), ref_exact.float().flatten(), dim=0
            ).item() >= 0.9999

        # Production cached-BF16 path (skip_fq=1) + 0-ULP CUDA graph vs eager with mutated inputs
        monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "1")
        lane_m.flag.cache_clear()
        for name, n, k in [("wq_b", 8192, 1280), ("wo_b", 5120, 2048)]:
            x1, w, s = _make_inputs(1024, n, k, seed=700 + n)
            x2, _, _ = _make_inputs(1024, n, k, seed=800 + n)
            gemm_cached = k3.Fp8Block32Gemm(w.clone(), s.clone())
            assert gemm_cached.weight_bf16 is not None
            assert torch.equal(gemm_cached.weight[0], w)
            if has_humming:
                assert gemm_cached.humming is not None and gemm_cached.humming_max_rows == 512

            x_buf = x1.clone()
            out_buf = torch.empty((1024, n), dtype=torch.bfloat16, device="cuda")
            for _ in range(3):
                out_buf.copy_(gemm_cached(x_buf))
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_buf.copy_(gemm_cached(x_buf))
            x_buf.copy_(x1)
            g.replay()
            torch.cuda.synchronize()
            eager1 = gemm_cached(x1)
            ref1 = _triton_ref(x1, w, s)
            assert torch.equal(out_buf, eager1)
            assert torch.nn.functional.cosine_similarity(
                eager1.float().flatten(), ref1.float().flatten(), dim=0
            ).item() >= 0.9995
            x_buf.copy_(x2)
            g.replay()
            torch.cuda.synchronize()
            eager2 = gemm_cached(x2)
            assert torch.equal(out_buf, eager2)
            assert not torch.equal(eager1, eager2)

        # Opt-in FP8 WGMMA path under CUDA graph + mutated inputs
        monkeypatch.setenv("RESIN_M_FP8_PREFILL_WGMMA", "1")
        monkeypatch.setattr(wgmma, "_AGREED", True)
        lane_m.flag.cache_clear()
        x1, w, s = _make_inputs(513, 5120, 2048, seed=901)
        x2, _, _ = _make_inputs(513, 5120, 2048, seed=902)
        gemm_wgmma = k3.Fp8Block32Gemm(w.clone(), s.clone())
        assert gemm_wgmma.weight_bf16 is None
        assert torch.equal(gemm_wgmma.weight[0], w)
        x_buf = x1.clone()
        out_buf = torch.empty((513, 5120), dtype=torch.bfloat16, device="cuda")
        for _ in range(3):
            out_buf.copy_(gemm_wgmma(x_buf))
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(gemm_wgmma(x_buf))
        x_buf.copy_(x1)
        g.replay()
        torch.cuda.synchronize()
        eager1 = gemm_wgmma(x1)
        ref1 = _triton_ref(x1, w, s)
        assert torch.equal(out_buf, eager1)
        assert (eager1.float() - ref1.float()).abs().max().item() <= 1.5e-2
        x_buf.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        eager2 = gemm_wgmma(x2)
        assert torch.equal(out_buf, eager2)
        assert not torch.equal(eager1, eager2)
    lane_m.flag.cache_clear()


def test_prefill_align_fast_parity_and_graph_replay(monkeypatch):
    """Bit-exact parity vs vllm_moe det_large and 0-ULP CUDA graph replay with dynamic valid_rows."""
    assert paf.available()
    monkeypatch.setenv("RESIN_M_PREFILL_ALIGN_FAST", "1")
    monkeypatch.setenv("RESIN_M_PDL", "1")
    monkeypatch.setattr(paf, "_AGREED", True)
    lane_m.flag.cache_clear()

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(123)
    num_experts, num_local, top_k = 384, 96, 6
    emap = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    emap[96:192] = torch.arange(num_local, dtype=torch.int32, device=device)

    with torch.inference_mode():
        for rows, bs, vr_val, sc in [
            (512, 64, None, True),
            (513, 64, 333, True),
            (2048, 64, 1537, True),
            (8192, 64, None, True),
            (8192, 64, 5123, True),
            (8192, 64, 0, True),
            (8192, 32, 8192, False),
        ]:
            topk_ids = torch.randint(0, num_experts, (rows, top_k), generator=gen, dtype=torch.int32, device=device)
            vr_t = torch.tensor(vr_val, dtype=torch.int32, device=device) if vr_val is not None else None
            ref = vllm_moe.moe_align_block_size(
                topk_ids, bs, num_experts, emap, num_local, return_scatter_idx=sc, fused=False, valid_rows=vr_t
            )
            got = vllm_moe.moe_align_block_size(
                topk_ids, bs, num_experts, emap, num_local, return_scatter_idx=sc, fused=True, valid_rows=vr_t
            )
            for idx, (r, g_out) in enumerate(zip(ref, got)):
                assert torch.equal(r, g_out), f"align mismatch rows={rows} bs={bs} vr={vr_val} sc={sc} out={idx}"

        topk_buf = torch.randint(0, num_experts, (8192, top_k), generator=gen, dtype=torch.int32, device=device)
        vr_buf = torch.tensor(5123, dtype=torch.int32, device=device)
        for _ in range(3):
            vllm_moe.moe_align_block_size(
                topk_buf, 64, num_experts, emap, num_local, return_scatter_idx=True, fused=True, valid_rows=vr_buf
            )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_outs = vllm_moe.moe_align_block_size(
                topk_buf, 64, num_experts, emap, num_local, return_scatter_idx=True, fused=True, valid_rows=vr_buf
            )
        for test_vr, seed_i in [(5123, 1), (1024, 2), (0, 3), (8192, 4)]:
            topk_new = torch.randint(
                0, num_experts, (8192, top_k),
                generator=torch.Generator(device=device).manual_seed(seed_i),
                dtype=torch.int32, device=device,
            )
            topk_buf.copy_(topk_new)
            vr_buf.fill_(test_vr)
            g.replay()
            torch.cuda.synchronize()
            ref_e = vllm_moe.moe_align_block_size(
                topk_new, 64, num_experts, emap, num_local, return_scatter_idx=True, fused=False, valid_rows=vr_buf
            )
            for idx, (r, g_out) in enumerate(zip(ref_e, g_outs)):
                assert torch.equal(r, g_out), f"graph align mismatch vr={test_vr} out={idx}"
    lane_m.flag.cache_clear()
