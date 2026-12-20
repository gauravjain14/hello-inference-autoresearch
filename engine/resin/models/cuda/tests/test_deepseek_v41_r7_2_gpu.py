"""H200 GPU parity and CUDA-graph 0-ULP verification suite for r7-2 kernels.

Verifies:
1. block32_fp8_wgmma vs exact FP32 reference across all 7 DeepSeek-V4.1 TP4 projections
   (M=513, 1024, 4096; non-128-divisible M and non-192-divisible N).
2. RESIN_M_FP8_PREFILL_OTF_BF16=1 (2D vectorized CUDA FP8->BF16 weight dequant + cuBLAS):
   0-ULP bit-exact match vs RESIN_M_FP8_CACHE_PREFILL_BF16=1, weight_bf16 is None (zero
   persistent BF16 weight bloat), and 0-ULP CUDA graph capture + replay under
   torch.inference_mode() with mutated inputs.
3. RESIN_M_FP8_CACHED_BF16_ALL_ROWS=1 (using already-resident small cached BF16 weights
   for M<=64 decode): parity vs exact FP32 ref and 0-ULP CUDA graph capture + replay
   under torch.inference_mode() for G=1 (qkv, shared_w13, shared_w2) and G=2 (wo_a).
4. RESIN_M_HC_QUANT128=1 + RESIN_M_HC_QUANT128_MAX_ROWS=16384: bit-exact (torch.equal)
   match vs vllm_moe.per_token_group_quant_fp8 across decode (6, 48, 96) and prefill
   (513, 1024, 4096, 8192) under torch.inference_mode(), plus 0-ULP CUDA graph replay.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]
import torch

CUDA_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(CUDA_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(CUDA_PKG_ROOT))

from resin_models_cuda.deepseek_v41 import lane_m, vllm_moe  # noqa: E402
from resin_models_cuda.deepseek_v41.sm90 import block32_fp8_wgmma as wgmma  # noqa: E402
from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3  # noqa: E402

if pytest is not None:
    pytestmark = pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9),
        reason="Hopper SM90 GPU required",
    )

PREFILL_SHAPES = [
    ("wq_b", 8192, 1280),
    ("wq_b_idx", 12288, 1280),
    ("wo_b", 5120, 2048),
    ("qkv", 1792, 5120),
    ("shared_w13", 1152, 5120),
    ("shared_w2", 5120, 576),
    ("engram_wkv", 25600, 6144),
]


def _make_gemm_inputs(m: int, n: int, k: int, seed: int, g: int = 1, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x_shape = (m, k) if g == 1 else (m, g, k)
    w_shape = (n, k) if g == 1 else (g, n, k)
    s_shape = ((n + 31) // 32, k // 32) if g == 1 else (g, (n + 31) // 32, k // 32)
    x = (torch.randn(x_shape, generator=gen, device=device) * 0.5).bfloat16().contiguous()
    w = (torch.randn(w_shape, generator=gen, device=device) * 96.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    base = round(math.log2(1.0 / (96.0 * math.sqrt(k * 12.2))))
    u = torch.randint(-3, 4, s_shape, generator=gen, device=device)
    s = (127 + base + u).to(torch.uint8).contiguous()
    return x, w, s


def _fp32_exact_ref(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Exact FP32 reference matching block-32 act_quant + dequant_weight + torch.mm."""
    n, k = w.shape
    b = x.float().unflatten(-1, (-1, 32))
    amax = b.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scale = (e << 23).view(torch.float32)
    inv_scale = ((254 - e) << 23).view(torch.float32)
    q = (b * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    x_dq = (q * scale).flatten(-2)
    sw = (s.to(torch.int32) << 23).view(torch.float32)
    sw_full = sw.repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)
    w_dq = w.float() * sw_full
    return torch.mm(x_dq, w_dq.t()).bfloat16().contiguous()


def _make_hc_inputs(rows: int, dim: int = 5120, seed: int = 7, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    out = (torch.randn(rows, dim, generator=gen, device=device) * 0.5).bfloat16().contiguous()
    res = (torch.randn(rows, 4, dim, generator=gen, device=device) * 0.5).bfloat16().contiguous()
    post = torch.rand(rows, 4, generator=gen, device=device, dtype=torch.float32)
    comb = torch.softmax(torch.randn(rows, 4, 4, generator=gen, device=device, dtype=torch.float32), dim=-1)
    pre = torch.rand(rows, 4, generator=gen, device=device, dtype=torch.float32)
    fn = (torch.randn(24, 4 * dim, generator=gen, device=device, dtype=torch.float32) * 0.02).contiguous()
    scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
    base = torch.zeros(24, device=device, dtype=torch.float32)
    nw = (torch.ones(dim, device=device, dtype=torch.bfloat16) + 0.1 * torch.randn(dim, generator=gen, device=device).bfloat16()).contiguous()
    return out, res, post, comb, pre, fn, scale, base, nw


class _EnvGuard:
    """Minimal env/attr context manager so tests run both under pytest and standalone python."""

    def __init__(self, env: dict[str, str], attrs: list[tuple[object, str, object]] | None = None):
        self.env = env
        self.attrs = attrs or []
        self._old_env: dict[str, str | None] = {}
        self._old_attrs: list[tuple[object, str, object]] = []

    def __enter__(self):
        for k, v in self.env.items():
            self._old_env[k] = os.environ.get(k)
            os.environ[k] = v
        for obj, name, val in self.attrs:
            self._old_attrs.append((obj, name, getattr(obj, name)))
            setattr(obj, name, val)
        lane_m.flag.cache_clear()
        lane_m._cached_hc_knobs.cache_clear()
        return self

    def __exit__(self, *exc):
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for obj, name, val in reversed(self._old_attrs):
            setattr(obj, name, val)
        lane_m.flag.cache_clear()
        lane_m._cached_hc_knobs.cache_clear()


def test_block32_wgmma_vs_fp32_exact_all_shapes():
    """Verify block32_fp8_wgmma against exact FP32 reference across all DSV4.1 prefill shapes."""
    assert wgmma.available()
    with torch.inference_mode():
        for name, n, k in PREFILL_SHAPES:
            for m in (513, 1024, 4096):
                if name == "engram_wkv" and m > 1024:
                    continue
                x, w, s = _make_gemm_inputs(m, n, k, seed=m * 17 + n + k)
                ref = _fp32_exact_ref(x, w, s)
                got = wgmma.gemm(x, w, s, pdl=True)
                assert torch.isfinite(got).all(), f"NaN/Inf on {name} M={m}"
                max_abs = (got.float() - ref.float()).abs().max().item()
                cos = torch.nn.functional.cosine_similarity(
                    got.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                assert max_abs <= 2.0e-2, f"{name} M={m}: max_abs={max_abs}"
                assert cos >= 0.9999, f"{name} M={m}: cos={cos}"


def test_prefill_otf_bf16_bit_exact_and_graph_replay():
    """Verify RESIN_M_FP8_PREFILL_OTF_BF16=1 is 0-ULP identical to cached BF16 with 0-ULP CUDA graph replay."""
    assert wgmma.available()
    # F5: empty-weight guard returns cleanly without CUDA error.
    empty_w = torch.empty((0, 128), dtype=torch.float8_e4m3fn, device="cuda")
    empty_s = torch.empty((0, 4), dtype=torch.uint8, device="cuda")
    assert wgmma.dequant_weight_bf16(empty_w, empty_s).shape == (0, 128)

    base_env = {
        "RESIN_M_FP8_HUMMING": "0",
        "RESIN_M_FP8_CUBLAS_MM": "1",
        "RESIN_M_FP8_SKIP_FAKE_QUANT": "1",
        "RESIN_M_FP8_PREFILL_WGMMA": "0",
        "RESIN_M_PDL": "1",
    }
    # Cover exact DSV4.1 shapes + non-128-divisible M=513 + non-32-divisible N=5136 (N%16==0, N%32!=0).
    cases = [
        ("wq_b", 513, 8192, 1280),
        ("wq_b_idx", 1024, 12288, 1280),
        ("wo_b", 1024, 5120, 2048),
        ("non32_n", 513, 5136, 2048),
    ]
    with torch.inference_mode():
        for name, m_rows, n, k in cases:
            x1, w, s = _make_gemm_inputs(m_rows, n, k, seed=500 + m_rows + n + k)
            x2, _, _ = _make_gemm_inputs(m_rows, n, k, seed=600 + m_rows + n + k)

            with _EnvGuard(
                {**base_env, "RESIN_M_FP8_CACHE_PREFILL_BF16": "1", "RESIN_M_FP8_PREFILL_OTF_BF16": "0"},
                [(wgmma, "_AGREED", False), (wgmma, "_OTF_AGREED", False)],
            ):
                gemm_cached = k3.Fp8Block32Gemm(w.clone(), s.clone())
                assert gemm_cached.weight_bf16 is not None
                ref_cached_1 = gemm_cached(x1)
                ref_cached_2 = gemm_cached(x2)

            otf_calls = [0]
            orig_dq = wgmma.dequant_weight_bf16

            def _spy_dq(*args, **kwargs):
                otf_calls[0] += 1
                return orig_dq(*args, **kwargs)

            with _EnvGuard(
                {**base_env, "RESIN_M_FP8_CACHE_PREFILL_BF16": "0", "RESIN_M_FP8_PREFILL_OTF_BF16": "1"},
                [(wgmma, "_AGREED", False), (wgmma, "_OTF_AGREED", True), (wgmma, "dequant_weight_bf16", _spy_dq)],
            ):
                gemm_otf = k3.Fp8Block32Gemm(w.clone(), s.clone())
                assert gemm_otf.weight_bf16 is None, f"{name}: OTF path must not cache persistent weight_bf16"
                assert gemm_otf.prefill_otf_bf16 is True
                eager1 = gemm_otf(x1)
                eager2 = gemm_otf(x2)
                assert otf_calls[0] == 2, f"{name}: OTF dequant_weight_bf16 was bypassed (calls={otf_calls[0]})"
                assert torch.equal(eager1, ref_cached_1), f"{name}: OTF not 0-ULP bit-exact vs cached BF16"
                assert torch.equal(eager2, ref_cached_2), f"{name}: OTF not 0-ULP bit-exact on x2"

                x_buf = x1.clone()
                out_buf = torch.empty((m_rows, n), dtype=torch.bfloat16, device="cuda")
                for _ in range(3):
                    out_buf.copy_(gemm_otf(x_buf))
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_buf.copy_(gemm_otf(x_buf))
                for x_in, expected in [(x1, eager1), (x2, eager2)]:
                    x_buf.copy_(x_in)
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(out_buf, expected), f"{name}: OTF graph vs eager mismatch"
                assert not torch.equal(eager1, eager2)


def test_cached_bf16_all_rows_decode_parity_and_graph_replay():
    """Verify RESIN_M_FP8_CACHED_BF16_ALL_ROWS=1 retains exact block-32 act quant + cuBLAS with 0-ULP graph replay."""
    env = {
        "RESIN_M_FP8_HUMMING": "0",
        "RESIN_M_FP8_CACHE_SMALL_BF16": "1",
        "RESIN_M_FP8_CACHED_BF16_ALL_ROWS": "1",
        "RESIN_M_FP8_SKIP_FAKE_QUANT": "1",
        "RESIN_M_FP8_CUBLAS_MM": "1",
        "RESIN_M_FP8_GROUPED_BMM": "1",
        "RESIN_M_BMM_STRIDED_OUT": "1",
        "RESIN_M_FP8_PREFILL_WGMMA": "0",
        "RESIN_M_FP8_PREFILL_OTF_BF16": "0",
        "RESIN_M_PDL": "1",
    }
    fq_calls = [0]
    orig_fq = k3._fake_quant_kernel

    class _SpyFq:
        def __getitem__(self, grid):
            inner = orig_fq[grid]

            def _run(*args, **kwargs):
                fq_calls[0] += 1
                return inner(*args, **kwargs)

            return _run

    with _EnvGuard(
        env,
        [(wgmma, "_AGREED", False), (wgmma, "_OTF_AGREED", False), (k3, "_fake_quant_kernel", _SpyFq())],
    ), torch.inference_mode():
        for name, g_dim, n, k in [
            ("qkv", 1, 1792, 5120),
            ("shared_w13", 1, 1152, 5120),
            ("shared_w2", 1, 5120, 576),
            ("wo_a_tp4", 2, 1024, 4096),
        ]:
            _, w, s = _make_gemm_inputs(6, n, k, seed=700 + g_dim * 13 + n, g=g_dim)
            gemm = k3.Fp8Block32Gemm(w.clone(), s.clone())
            assert gemm.weight_bf16 is not None
            for m in (6, 24, 48, 64):
                x1, _, _ = _make_gemm_inputs(m, n, k, seed=800 + m + n, g=g_dim)
                x2, _, _ = _make_gemm_inputs(m, n, k, seed=900 + m + n, g=g_dim)
                before = fq_calls[0]
                eager1 = gemm(x1)
                eager2 = gemm(x2)
                expect_fq = m > 16 or k < 1024
                if expect_fq:
                    assert fq_calls[0] == before + 2, f"{name} M={m}: cached BF16 fake-quant cuBLAS path bypassed"
                assert torch.isfinite(eager1).all()
                if g_dim == 1:
                    ref1 = _fp32_exact_ref(x1, w, s)
                else:
                    ref1 = torch.stack(
                        [_fp32_exact_ref(x1[:, gi, :].contiguous(), w[gi], s[gi]) for gi in range(g_dim)],
                        dim=1,
                    )
                max_abs = (eager1.float() - ref1.float()).abs().max().item()
                cos = torch.nn.functional.cosine_similarity(
                    eager1.float().flatten(), ref1.float().flatten(), dim=0
                ).item()
                assert max_abs <= 2.0e-2, f"{name} M={m}: max_abs={max_abs}"
                assert cos >= 0.9999, f"{name} M={m}: cos={cos}"

                x_buf = x1.clone()
                out_shape = (m, n) if g_dim == 1 else (m, g_dim, n)
                out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
                for _ in range(3):
                    out_buf.copy_(gemm(x_buf))
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_buf.copy_(gemm(x_buf))
                for x_in, expected in [(x1, eager1), (x2, eager2)]:
                    x_buf.copy_(x_in)
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(out_buf, expected), f"{name} M={m}: graph vs eager mismatch"
                assert not torch.equal(eager1, eager2)


def test_hc_quant128_bit_exact_decode_and_prefill():
    """Verify hc_transition(..., quant128=True) is bit-exact vs per_token_group_quant_fp8 (two-kernel, fused, out_val)."""
    env = {
        "RESIN_M_HC_TF32": "1",
        "RESIN_M_HC_LARGE": "0",
        "RESIN_M_HC_FUSED": "0",
        "RESIN_M_HC_BLOCK_B": "1024",
        "RESIN_M_HC_B_WARPS": "4",
        "RESIN_M_HC_QUANT128": "1",
        "RESIN_M_HC_QUANT128_MAX_ROWS": "16384",
        "RESIN_M_PDL": "1",
    }
    with _EnvGuard(env), torch.inference_mode():
        for rows in (6, 48, 96, 513, 1024, 4096, 8192):
            out, res, post, comb, pre, fn, scale, base, nw = _make_hc_inputs(rows, seed=rows + 11)
            val_q, res_q, pre_q, post_q, comb_q = lane_m.hc_transition(
                out, res, post, comb, pre, fn, scale, base, nw,
                norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False, quant128=True,
            )
            att = lane_m.attached_group128(val_q)
            assert att is not None, f"attached_group128 missed for rows={rows}"
            # Single-consumer pop: second lookup must return None (F3).
            assert lane_m.attached_group128(val_q) is None
            xq_fused, xs_fused = att

            val_ref, res_ref, pre_ref, post_ref, comb_ref = lane_m.hc_transition(
                out, res, post, comb, pre, fn, scale, base, nw,
                norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False, quant128=False,
            )
            assert lane_m.attached_group128(val_ref) is None
            xq_ref, xs_ref = vllm_moe.per_token_group_quant_fp8(val_ref)

            assert torch.equal(val_q, val_ref), f"val mismatch rows={rows}"
            assert torch.equal(res_q, res_ref), f"res mismatch rows={rows}"
            assert torch.equal(pre_q, pre_ref), f"pre mismatch rows={rows}"
            assert torch.equal(post_q, post_ref), f"post mismatch rows={rows}"
            assert torch.equal(comb_q, comb_ref), f"comb mismatch rows={rows}"
            assert torch.equal(xq_fused.view(torch.uint8), xq_ref.view(torch.uint8)), f"xq mismatch rows={rows}"
            assert torch.equal(xs_fused, xs_ref), f"xs mismatch rows={rows}"

        # F3/F6: Caller-owned out_val under torch.inference_mode() must NOT attach stale codes.
        out_reuse = torch.empty((48, 5120), dtype=torch.bfloat16, device="cuda")
        out_r, res_r, post_r, comb_r, pre_r, fn_r, scale_r, base_r, nw_r = _make_hc_inputs(48, seed=411)
        val_ov, *_ = lane_m.hc_transition(
            out_r, res_r, post_r, comb_r, pre_r, fn_r, scale_r, base_r, nw_r,
            norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False, quant128=True, out_val=out_reuse,
        )
        assert lane_m.attached_group128(val_ov) is None

        # CUDA graph capture + replay 0-ULP parity at prefill M=1024
        rows = 1024
        out1, res1, post1, comb1, pre1, fn, scale, base, nw = _make_hc_inputs(rows, seed=301)
        out2, res2, post2, comb2, pre2, _, _, _, _ = _make_hc_inputs(rows, seed=302)
        out_b, res_b, post_b, comb_b, pre_b = (t.clone() for t in (out1, res1, post1, comb1, pre1))

        def run_step():
            v, _, _, _, _ = lane_m.hc_transition(
                out_b, res_b, post_b, comb_b, pre_b, fn, scale, base, nw,
                norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False, quant128=True,
            )
            return vllm_moe.per_token_group_quant_fp8(v)

        for _ in range(3):
            run_step()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gx_q, gx_s = run_step()
        for o, r, po, co, pr in [(out1, res1, post1, comb1, pre1), (out2, res2, post2, comb2, pre2)]:
            out_b.copy_(o)
            res_b.copy_(r)
            post_b.copy_(po)
            comb_b.copy_(co)
            pre_b.copy_(pr)
            g.replay()
            torch.cuda.synchronize()
            ex_q, ex_s = run_step()
            assert torch.equal(gx_q.view(torch.uint8), ex_q.view(torch.uint8))
            assert torch.equal(gx_s, ex_s)

    # F6: Also cover _hc_transition_fused (RESIN_M_HC_FUSED=1) with quant128=True under torch.inference_mode().
    with _EnvGuard({**env, "RESIN_M_HC_FUSED": "1"}), torch.inference_mode():
        for rows in (6, 48):
            out, res, post, comb, pre, fn, scale, base, nw = _make_hc_inputs(rows, seed=rows + 99)
            val_q, *_ = lane_m.hc_transition(
                out, res, post, comb, pre, fn, scale, base, nw,
                norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False, quant128=True,
            )
            att = lane_m.attached_group128(val_q)
            assert att is not None, f"fused attached_group128 missed for rows={rows}"
            assert lane_m.attached_group128(val_q) is None
            xq_f, xs_f = att
            xq_ref, xs_ref = vllm_moe.per_token_group_quant_fp8(val_q)
            assert torch.equal(xq_f.view(torch.uint8), xq_ref.view(torch.uint8))
            assert torch.equal(xs_f, xs_ref)


def _run_verify():
    for fn in (
        test_block32_wgmma_vs_fp32_exact_all_shapes,
        test_prefill_otf_bf16_bit_exact_and_graph_replay,
        test_cached_bf16_all_rows_decode_parity_and_graph_replay,
        test_hc_quant128_bit_exact_decode_and_prefill,
    ):
        print(f"RUN {fn.__name__} ...", flush=True)
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL R7-2 GPU VERIFICATION TESTS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify or pytest is None:
        _run_verify()
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
