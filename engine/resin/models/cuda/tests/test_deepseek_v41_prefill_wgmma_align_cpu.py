"""CPU contract and negative-control tests for Hopper block-32 WGMMA, cached BF16 prefill, and prefill_align_fast."""
from __future__ import annotations

import ast
import os
import re
import sys
import types
from pathlib import Path

import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
CUDA_PKG_ROOT = TESTS_DIR.parent
if str(CUDA_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(CUDA_PKG_ROOT))

ROOT = CUDA_PKG_ROOT / "resin_models_cuda" / "deepseek_v41"
WGMMA_CU = ROOT / "sm90" / "block32_fp8_wgmma.cu"
WGMMA_PY = ROOT / "sm90" / "block32_fp8_wgmma.py"
ALIGN_CU = ROOT / "sm90" / "prefill_align_fast.cu"
ALIGN_PY = ROOT / "sm90" / "prefill_align_fast.py"
K3_PY = ROOT / "sm90" / "k3_fp8_gemm.py"
CUDA_PY = ROOT / "cuda.py"


def test_wgmma_cu_scale_strides_and_precision_invariants():
    """Verify exact scale strides, sub-warp shuffle mask, scale_d=0 on every 32-K WGMMA, cluster fence, and PDL waits."""
    src = WGMMA_CU.read_text()
    assert "sx_col[static_cast<int64_t>(kb) * M + gm]" in src
    assert "sx_col[static_cast<int64_t>(kb) * M + row]" in src
    assert "sw_row[static_cast<int64_t>(nb) * num_kb + kb]" in src
    # 8-lane sub-warp shuffle mask prevents CUDA full-mask shfl.sync UB when (M * (K / 32)) % 4 != 0.
    assert "0xffu << (threadIdx.x & 24)" in src
    assert "__shfl_xor_sync(0xffffffffu" not in src
    # Explicit scale_d=0 predicate (setp.ne.b32 p, 0, 0) on every 32-K WGMMA instruction.
    assert "setp.ne.b32 p, 0, 0;" in src
    assert "wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3" in src
    # Required cluster mbarrier init fence before __syncthreads() and PDL waits in all 3 kernels.
    assert "fence.mbarrier_init.release.cluster;" in src
    assert "fence_mbarrier_init_cluster();" in src
    assert src.count("gdc_wait();") >= 3
    assert "griddepcontrol.wait;" in src
    assert "dequant_weight_fp8_to_bf16_kernel" in src
    dq_src = src[src.index("dequant_weight_fp8_to_bf16_kernel"):]
    assert "gdc_wait();" in dq_src
    assert "const int nb = n >> 5;" in dq_src
    assert "const int kb = kv >> 1;" in dq_src
    assert "sw_row[static_cast<int64_t>(nb) * num_kb + kb]" in dq_src
    assert "gdc_launch_dependents();" in dq_src


def test_align_cu_pdl_and_deterministic_scatter_invariants():
    """Verify 2-pass deterministic MoE align has PDL waits, __syncwarp around match_any, and zero global atomics."""
    src = ALIGN_CU.read_text()
    assert src.count("gdc_wait();") >= 2
    assert "griddepcontrol.wait;" in src
    assert "__match_any_sync" in src
    assert "__syncwarp();" in src
    pass2 = src[src.index("prefill_align_pass2_prefix_scatter_kernel"):]
    assert "atomicAdd(" not in pass2
    atomics = re.findall(r"atomicAdd\(([^)]+)\)", src)
    assert atomics and all("&s_hist[" in a for a in atomics)


def test_capture_guard_raises_loudly_in_available_and_compile(monkeypatch):
    """Both wrappers must refuse uncompiled CUDA graph capture loudly in available() and never cache False."""
    from resin_models_cuda.deepseek_v41.sm90 import block32_fp8_wgmma, prefill_align_fast

    for mod in (block32_fp8_wgmma, prefill_align_fast):
        monkeypatch.setattr(mod, "_AVAILABLE", None)
        monkeypatch.setattr(mod, "_LIB", None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            mod.available()
        assert mod._AVAILABLE is None

    for path in (WGMMA_PY, ALIGN_PY):
        src = path.read_text()
        tree = ast.parse(src)
        funcs = {n.name: ast.get_source_segment(src, n) or "" for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert "is_current_stream_capturing" in funcs["_compile_and_load"]
        assert "is_current_stream_capturing" in funcs["available"]
        assert "is_current_stream_capturing" not in funcs["is_enabled"]
        if "otf_dequant_enabled" in funcs:
            assert "is_current_stream_capturing" not in funcs["otf_dequant_enabled"]


def test_k3_cache_prefill_bf16_preserves_weight_under_humming_and_respects_agreed(monkeypatch):
    """Execute Fp8Block32Gemm.__init__ with a destructive mock _HummingDense to prove weight_bf16 & self.weight safety."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import block32_fp8_wgmma, k3_fp8_gemm

    humming_calls = []

    class _DestructiveHumming:
        def __init__(self, weight, scale, keep_source=False):
            humming_calls.append({"keep_source": keep_source, "shape": tuple(weight.shape)})
            if not keep_source:
                # Simulate reuse_storage overwriting the checkpoint weight bytes in place!
                weight.view(torch.uint8).fill_(0x5A)
            self.weight = weight

    def _fake_dequant_launch(grid):
        def _run(w, s, out, n, k, **kwargs):
            # Record the exact e4m3 byte pattern seen at dequant time into out.
            out.copy_(w.view(torch.uint8).to(torch.bfloat16))
        return _run

    class _FakeKernel:
        def __getitem__(self, grid):
            return _fake_dequant_launch(grid)

    monkeypatch.setattr(k3_fp8_gemm, "_HummingDense", _DestructiveHumming)
    monkeypatch.setattr(k3_fp8_gemm, "_dequant_weight_kernel", _FakeKernel())
    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "10000000")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_MAX_ROWS", "512")
    monkeypatch.setenv("RESIN_M_FP8_CACHE_PREFILL_BF16", "1")
    monkeypatch.setenv("RESIN_M_FP8_PREFILL_WGMMA", "1")
    lane_m.flag.cache_clear()
    # Rank agreement fell back prefill_wgmma -> False even though env var is 1!
    monkeypatch.setattr(block32_fp8_wgmma, "_AGREED", False)

    # wo_b shape: N=5120, K=2048 (K == HUMMING_CAP_K, NK = 10,485,760)
    raw = (torch.arange(5120 * 2048, dtype=torch.int32).reshape(5120, 2048) % 120).to(torch.uint8)
    w = raw.view(torch.float8_e4m3fn).clone()
    s = torch.full((5120 // 32, 2048 // 32), 127, dtype=torch.uint8)

    gemm = k3_fp8_gemm.Fp8Block32Gemm(w, s, num_sms=132)
    # 1. Agreed prefill_wgmma=False did NOT suppress cache_prefill_bf16.
    assert gemm.weight_bf16 is not None
    # 2. weight_bf16 saw the original uncorrupted checkpoint bytes (not 0x5A Humming garbage).
    assert torch.equal(gemm.weight_bf16[0], raw.to(torch.bfloat16))
    # 3. _HummingDense received keep_source=True and self.weight remained untouched.
    assert len(humming_calls) == 1 and humming_calls[0]["keep_source"] is True
    assert torch.equal(gemm.weight[0].view(torch.uint8), raw)
    # 4. wo_b (K=2048) is capped at M<=512 so M>512 routes to cached BF16 cuBLAS.
    assert gemm.humming_max_rows == 512

    # 5. RESIN_M_FP8_PREFILL_OTF_BF16=1: requires skip_fake_quant + cublas_mm (F4), zero persistent weight_bf16 bloat,
    #    keep_source=True, aligned humming_max_rows == prefill_otf_min_rows, and dispatches dequant_weight_bf16 + mm.
    humming_calls.clear()
    monkeypatch.setenv("RESIN_M_FP8_CACHE_PREFILL_BF16", "0")
    monkeypatch.setenv("RESIN_M_FP8_PREFILL_WGMMA", "0")
    monkeypatch.setenv("RESIN_M_FP8_PREFILL_OTF_BF16", "1")
    monkeypatch.setenv("RESIN_M_FP8_SKIP_FAKE_QUANT", "1")
    monkeypatch.setenv("RESIN_M_FP8_CUBLAS_MM", "0")
    monkeypatch.setattr(block32_fp8_wgmma, "_OTF_AGREED", True)
    lane_m.flag.cache_clear()
    gemm_otf_off = k3_fp8_gemm.Fp8Block32Gemm(w.clone(), s.clone(), num_sms=132)
    assert gemm_otf_off.prefill_otf_bf16 is False

    humming_calls.clear()
    monkeypatch.setenv("RESIN_M_FP8_CUBLAS_MM", "1")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_MAX_ROWS", "256")
    lane_m.flag.cache_clear()
    gemm_otf = k3_fp8_gemm.Fp8Block32Gemm(w.clone(), s.clone(), num_sms=132)
    assert gemm_otf.weight_bf16 is None
    assert gemm_otf.prefill_otf_bf16 is True
    assert gemm_otf.prefill_otf_min_rows == 256
    assert len(humming_calls) == 1 and humming_calls[0]["keep_source"] is True
    assert torch.equal(gemm_otf.weight[0].view(torch.uint8), raw)
    assert gemm_otf.humming_max_rows == 256

    # Verify OTF dispatch invokes dequant_weight_bf16 at M = 257 (> prefill_otf_min_rows = 256).
    otf_calls = []

    def _fake_otf_dq(weight, scale, *, out=None, pdl=False):
        otf_calls.append((tuple(weight.shape), tuple(scale.shape), pdl))
        return torch.ones_like(weight, dtype=torch.bfloat16)

    monkeypatch.setattr(block32_fp8_wgmma, "dequant_weight_bf16", _fake_otf_dq)
    out_otf = gemm_otf(torch.ones((257, 2048), dtype=torch.bfloat16))
    assert len(otf_calls) == 1 and otf_calls[0][:2] == ((5120, 2048), (160, 64))
    assert out_otf.shape == (257, 5120)

    # 6. RESIN_M_FP8_CACHED_BF16_ALL_ROWS=1 retains _fake_quant_kernel + cuBLAS mm/bmm at M<=64 (M>16 or K<1024).
    fq_calls = []

    class _FakeFqKernel:
        def __getitem__(self, grid):
            def _run(x_ptr, xs_ptr, y_ptr, m_, k_, *args, **kwargs):
                fq_calls.append((grid, m_, k_))
                y_ptr.copy_(x_ptr.transpose(0, 1))
            return _run

    monkeypatch.setattr(k3_fp8_gemm, "_fake_quant_kernel", _FakeFqKernel())
    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "0")
    monkeypatch.setenv("RESIN_M_FP8_CACHE_SMALL_BF16", "1")
    monkeypatch.setenv("RESIN_M_FP8_CACHED_BF16_ALL_ROWS", "1")
    monkeypatch.setenv("RESIN_M_FP8_GROUPED_BMM", "1")
    monkeypatch.setenv("RESIN_M_BMM_STRIDED_OUT", "1")
    lane_m.flag.cache_clear()
    ws_sm = torch.ones((64, 576), dtype=torch.float8_e4m3fn)
    ss_sm = torch.full((2, 18), 127, dtype=torch.uint8)
    gemm_sm = k3_fp8_gemm.Fp8Block32Gemm(ws_sm, ss_sm, num_sms=132)
    assert gemm_sm.weight_bf16 is not None
    _ = gemm_sm(torch.ones((6, 576), dtype=torch.bfloat16))
    assert len(fq_calls) == 1 and fq_calls[0][1:] == (6, 576)

    wg_sm = torch.ones((2, 64, 128), dtype=torch.float8_e4m3fn)
    sg_sm = torch.full((2, 2, 4), 127, dtype=torch.uint8)
    gemm_grp = k3_fp8_gemm.Fp8Block32Gemm(wg_sm, sg_sm, num_sms=132)
    out_grp = gemm_grp(torch.ones((48, 2, 128), dtype=torch.bfloat16))
    assert len(fq_calls) == 2 and fq_calls[1][1:] == (48, 128)
    assert out_grp.shape == (48, 2, 64)

    monkeypatch.setattr(block32_fp8_wgmma, "_OTF_AGREED", None)
    lane_m.flag.cache_clear()


def test_dequant_weight_bf16_validates_device():
    """Verify dequant_weight_bf16 rejects non-CUDA tensors loudly (F5)."""
    from resin_models_cuda.deepseek_v41.sm90 import block32_fp8_wgmma

    w_cpu = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)
    s_cpu = torch.full((2, 4), 127, dtype=torch.uint8)
    with pytest.raises(ValueError, match="CUDA device"):
        block32_fp8_wgmma.dequant_weight_bf16(w_cpu, s_cpu)


def test_lane_m_attach_group128_and_block32_inference_mode_safe():
    """Verify attach_group128/attach_block32 inference_mode safety, single-consumer pop, and out_val non-attach (F3)."""
    from resin_models_cuda.deepseek_v41 import lane_m

    with torch.inference_mode():
        val = torch.randn(16, 128, dtype=torch.bfloat16)
        assert val.is_inference()
        codes = torch.zeros(16, 128, dtype=torch.float8_e4m3fn)
        scales = torch.ones(16, 1, dtype=torch.float32)
        lane_m.attach_group128(val, codes, scales)
        # Contiguous view shares data_ptr and numel (as MoE.forward x.view(-1, dim) does).
        got_view = lane_m.attached_group128(val.view(1, 16, 128))
        assert got_view is not None and got_view[0] is codes and got_view[1] is scales
        # Single-consumer pop: second lookup (e.g. after external mutation) must return None!
        assert lane_m.attached_group128(val) is None

        codes32 = torch.zeros(16, 128, dtype=torch.uint8)
        scales32 = torch.full((16, 4), 127, dtype=torch.uint8)
        lane_m.attach_block32(val, codes32, scales32)
        got32 = lane_m.attached_block32(val)
        assert got32 is not None and got32[0] is codes32 and got32[1] is scales32

    # Normal (non-inference) tensor still invalidates on in-place mutation via _version before lookup.
    normal = torch.randn(8, 128, dtype=torch.bfloat16)
    c_n = torch.zeros(8, 128, dtype=torch.float8_e4m3fn)
    s_n = torch.ones(8, 1, dtype=torch.float32)
    lane_m.attach_group128(normal, c_n, s_n)
    normal.zero_()
    assert lane_m.attached_group128(normal) is None

    # hc_transition refuses to attach caller-owned out_val under torch.inference_mode().
    src_lane_m = (ROOT / "lane_m.py").read_text()
    assert "allow_attach = not (out_val is not None and value.is_inference())" in src_lane_m
    assert "_GROUP128.pop(ptr, None)" in src_lane_m


def test_vllm_moe_align_routes_to_prefill_align_fast(monkeypatch):
    """Verify moe_align_block_size dispatches numel > 2048 to prefill_align_fast and honors fused=False."""
    from resin_models_cuda.deepseek_v41 import lane_m, vllm_moe
    from resin_models_cuda.deepseek_v41.sm90 import prefill_align_fast

    calls = []

    def _fake_align_large(topk_ids, block_size, num_experts, expert_map, num_local, *,
                          return_scatter_idx=False, valid_rows=None, pdl=False):
        calls.append({
            "numel": topk_ids.numel(),
            "block_size": block_size,
            "num_local": num_local,
            "return_scatter_idx": return_scatter_idx,
            "valid_rows": valid_rows,
            "pdl": pdl,
        })
        return ("sorted", "experts", "padded", "scatter") if return_scatter_idx else ("sorted", "experts", "padded")

    monkeypatch.setattr(prefill_align_fast, "align_large", _fake_align_large)
    monkeypatch.setattr(prefill_align_fast, "_AGREED", True)
    monkeypatch.setenv("RESIN_M_PREFILL_ALIGN_FAST", "1")
    monkeypatch.setenv("RESIN_M_PDL", "1")
    lane_m.flag.cache_clear()

    topk_ids = torch.zeros((512, 6), dtype=torch.int32)  # 3072 > FUSED_ALIGN_ROUTES (2048)
    emap = torch.arange(96, dtype=torch.int32)
    vr = torch.tensor(400, dtype=torch.int32)
    res = vllm_moe.moe_align_block_size(
        topk_ids, 64, 384, emap, 96, return_scatter_idx=True, fused=None, valid_rows=vr
    )
    assert res == ("sorted", "experts", "padded", "scatter")
    assert len(calls) == 1
    assert calls[0]["numel"] == 3072 and calls[0]["pdl"] is True and calls[0]["valid_rows"] is vr
    lane_m.flag.cache_clear()


def test_rank_invariant_settings_agrees_prefill_wgmma_and_align():
    """Verify rank_invariant_settings raises on selection mismatch and falls back uniformly on rank-local failure."""
    src = CUDA_PY.read_text()
    tree = ast.parse(src)
    wanted = {"agree_across_ranks", "AgreedSettings", "rank_invariant_settings"}
    snippets = [
        ast.get_source_segment(src, node) or ""
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    assert len(snippets) == 3
    ns = {"torch": torch, "INDEX_FORMATS": ("fp4", "fp8")}
    fake_hopper = types.ModuleType("resin_models_cuda.deepseek_v41.hopper")
    fake_hopper.FP8_GEMM_BACKENDS = ("tilelang", "k3", "sgl")
    saved = {
        k: sys.modules.get(k)
        for k in ("resin_models_cuda.deepseek_v41.hopper",)
    }
    try:
        sys.modules["resin_models_cuda.deepseek_v41.hopper"] = fake_hopper
        exec("\n\n".join(snippets), ns)
        rank_invariant_settings = ns["rank_invariant_settings"]

        def _run_two_ranks(r0_kw, r1_kw):
            vecs = []
            for kw in (r0_kw, r1_kw):
                def grab(t, _v=vecs):
                    _v.append(t.clone())
                try:
                    rank_invariant_settings("fp8", grab, **kw)
                except Exception:
                    pass
            reduced = torch.minimum(vecs[0], vecs[1])

            def apply_min(t):
                t.copy_(reduced)

            return (
                rank_invariant_settings("fp8", apply_min, **r0_kw),
                rank_invariant_settings("fp8", apply_min, **r1_kw),
            )

        with pytest.raises(RuntimeError, match="RESIN_M_FP8_PREFILL_WGMMA"):
            _run_two_ranks(
                {"prefill_wgmma_selected": True, "prefill_wgmma_available": True},
                {"prefill_wgmma_selected": False, "prefill_wgmma_available": False},
            )

        with pytest.raises(RuntimeError, match="RESIN_M_PREFILL_ALIGN_FAST"):
            _run_two_ranks(
                {"prefill_align_selected": True, "prefill_align_available": True},
                {"prefill_align_selected": False, "prefill_align_available": False},
            )

        with pytest.warns(RuntimeWarning, match="prefill_align_fast"):
            a0, a1 = _run_two_ranks(
                {"prefill_align_selected": True, "prefill_align_available": True},
                {"prefill_align_selected": True, "prefill_align_available": False},
            )
        assert a0.prefill_align is False and a1.prefill_align is False

        with pytest.raises(RuntimeError, match="RESIN_M_FP8_PREFILL_OTF_BF16"):
            _run_two_ranks(
                {"prefill_otf_selected": True, "prefill_otf_available": True},
                {"prefill_otf_selected": False, "prefill_otf_available": False},
            )

        with pytest.warns(RuntimeWarning, match="prefill_otf_bf16"):
            o0, o1 = _run_two_ranks(
                {"prefill_otf_selected": True, "prefill_otf_available": True},
                {"prefill_otf_selected": True, "prefill_otf_available": False},
            )
        assert o0.prefill_otf_bf16 is False and o1.prefill_otf_bf16 is False

        a0, a1 = _run_two_ranks(
            {"prefill_wgmma_selected": True, "prefill_wgmma_available": True,
             "prefill_align_selected": True, "prefill_align_available": True,
             "prefill_otf_selected": True, "prefill_otf_available": True},
            {"prefill_wgmma_selected": True, "prefill_wgmma_available": True,
             "prefill_align_selected": True, "prefill_align_available": True,
             "prefill_otf_selected": True, "prefill_otf_available": True},
        )
        assert a0.prefill_wgmma is True and a1.prefill_wgmma is True
        assert a0.prefill_align is True and a1.prefill_align is True
        assert a0.prefill_otf_bf16 is True and a1.prefill_otf_bf16 is True
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
