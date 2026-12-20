"""Tests for Qwen4 Hopper SM90 TMA+WGMMA prefill FP8 MoE (qwen4/moe_prefill.py) and merged shared-expert MLP.

CPU:
- RESIN_QWEN4_MOE_PREFILL switch (defaults to "reference", "fused" opt-in, unknown values raise ValueError).
- Qwen4SparseMoeBlock geometry validation when fused prefill is enabled.
- Qwen4MLP.fuse_projections() merges gate_proj and up_proj into one contiguous view without changing state_dict()
  keys (so checkpoint loading is unaffected) and preserves numerical parity.
- Qwen4TextModel.fuse_hyper_projections() and Qwen4MTP.fuse_hyper_projections() fuse every Qwen4MLP.
- block_operands_prefill() argument ordering and identity, input/device validation, and TMA alignment/stride guards.
- Static PDL, SM90 generic-to-async proxy fence, and padded-row sentinel contracts across moe_prefill._CUDA_SRC.

GPU:
- Accuracy against the reference prefill MoE path across uniform, skewed, and zero-padded-tail shapes.
- 0-ULP CUDA graph vs eager parity (with and without PDL) across decode/prefill buckets 1..8192+.
- Breakable prefill layer region (hyper-connection -> Qwen4SparseMoeBlock -> next hyper-connection) graph capture
  and replay parity.

Negative controls:
- plants/qwen4_moe_prefill_missing_pdl_wait.patch
- plants/qwen4_mlp_fuse_state_dict_leak.patch
"""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"


def _load_moe_prefill():
    spec = importlib.util.spec_from_file_location("qwen4_moe_prefill_under_test", _QWEN4 / "moe_prefill.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_model_module():
    """Load model.py without requiring compiled native extensions (attention/moe stubbed)."""
    names = ("resin_models_cuda", "resin_models_cuda.qwen4")
    saved = {name: mod for name, mod in sys.modules.items() if name.startswith("resin_models_cuda")}
    package = types.ModuleType(names[0])
    package.__path__ = [str(_MODELS / "resin_models_cuda")]
    qwen4 = types.ModuleType(names[1])
    qwen4.__path__ = [str(_QWEN4)]
    attention = types.ModuleType("resin_models_cuda.qwen4.attention")
    attention.apply_partial_rotary = None
    attention.rms_norm_one_centered = None
    moe = types.ModuleType("resin_models_cuda.qwen4.moe")
    moe.fused_experts_fp8 = None
    for name in list(saved):
        del sys.modules[name]
    sys.modules.update({names[0]: package, names[1]: qwen4, attention.__name__: attention, moe.__name__: moe})
    try:
        spec = importlib.util.spec_from_file_location("qwen4_model_moe_prefill_test", _QWEN4 / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in [name for name in sys.modules if name.startswith("resin_models_cuda")]:
            del sys.modules[name]
        sys.modules.update(saved)
    return module


moe_prefill_ops = _load_moe_prefill()


def test_prefill_mode_switch(monkeypatch):
    monkeypatch.delenv(moe_prefill_ops.MODE_ENV, raising=False)
    assert moe_prefill_ops.prefill_mode() == "reference"
    monkeypatch.setenv(moe_prefill_ops.MODE_ENV, "fused")
    assert moe_prefill_ops.prefill_mode() == "fused"
    monkeypatch.setenv(moe_prefill_ops.MODE_ENV, "reference")
    assert moe_prefill_ops.prefill_mode() == "reference"
    for bad in ("Fused", "triton", "auto", ""):
        monkeypatch.setenv(moe_prefill_ops.MODE_ENV, bad)
        with pytest.raises(ValueError, match="RESIN_QWEN4_MOE_PREFILL"):
            moe_prefill_ops.prefill_mode()


def test_sparse_moe_block_prefill_geometry_check(monkeypatch):
    pytest.importorskip("triton.language")
    model_mod = _load_model_module()
    monkeypatch.setenv(moe_prefill_ops.MODE_ENV, "fused")
    bad_cfg = SimpleNamespace(
        hidden_size=1024,
        num_experts=256,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts_per_tok=8,
        norm_topk_prob=True,
    )
    with pytest.raises(ValueError, match="fused MoE prefill requires"):
        model_mod.Qwen4SparseMoeBlock(bad_cfg)


def test_select_block_m_deterministic_and_bounds():
    assert moe_prefill_ops.select_block_m(0) == moe_prefill_ops.BM_SMALL
    assert moe_prefill_ops.select_block_m(1) == moe_prefill_ops.BM_SMALL
    assert moe_prefill_ops.select_block_m(moe_prefill_ops.BM_LARGE_THRESHOLD) == moe_prefill_ops.BM_SMALL
    assert moe_prefill_ops.select_block_m(moe_prefill_ops.BM_LARGE_THRESHOLD + 1) == moe_prefill_ops.BM_LARGE
    assert moe_prefill_ops.select_block_m(36864) == moe_prefill_ops.BM_LARGE
    with pytest.raises(ValueError, match="non-negative"):
        moe_prefill_ops.select_block_m(-1)


def test_mlp_fuse_projections_preserves_state_dict_and_views():
    pytest.importorskip("triton.language")
    model_mod = _load_model_module()
    torch.manual_seed(0)
    mlp = model_mod.Qwen4MLP(hidden=64, intermediate=32).to(torch.float32)
    keys_before = list(mlp.state_dict().keys())
    gate_before = mlp.gate_proj.weight.detach().clone()
    up_before = mlp.up_proj.weight.detach().clone()
    x = torch.randn(17, 64, dtype=torch.float32)
    expected = mlp(x)

    assert mlp.gate_up_weight is None
    mlp.fuse_projections()

    assert mlp.gate_up_weight is not None
    assert tuple(mlp.gate_up_weight.shape) == (64, 64)
    # Checkpoint state_dict keys must be strictly unchanged so load_model() never sees extra keys.
    assert list(mlp.state_dict().keys()) == keys_before
    assert "gate_up_weight" not in mlp.state_dict()
    assert "fused_proj_w" not in mlp.state_dict()
    # Both Linear weights must be contiguous row views of gate_up_weight (no extra memory).
    assert mlp.gate_proj.weight.data.untyped_storage().data_ptr() == mlp.gate_up_weight.untyped_storage().data_ptr()
    assert mlp.up_proj.weight.data.untyped_storage().data_ptr() == mlp.gate_up_weight.untyped_storage().data_ptr()
    assert mlp.gate_proj.weight.is_contiguous() and mlp.up_proj.weight.is_contiguous()
    assert torch.equal(mlp.gate_proj.weight.data, gate_before)
    assert torch.equal(mlp.up_proj.weight.data, up_before)
    assert torch.allclose(mlp(x), expected, atol=1e-5, rtol=1e-5)


def test_model_and_mtp_fuse_hyper_projections_fuse_shared_expert_mlp():
    pytest.importorskip("triton.language")
    model_mod = _load_model_module()
    mlp = model_mod.Qwen4MLP(hidden=32, intermediate=16)

    # Verify Qwen4TextModel.fuse_hyper_projections visits Qwen4MLP.
    text_shell = model_mod.Qwen4TextModel.__new__(model_mod.Qwen4TextModel)
    nn.Module.__init__(text_shell)
    text_shell.shared_expert = mlp
    assert mlp.gate_up_weight is None
    text_shell.fuse_hyper_projections()
    assert mlp.gate_up_weight is not None

    # Verify Qwen4MTP.fuse_hyper_projections also visits Qwen4MLP.
    mlp_mtp = model_mod.Qwen4MLP(hidden=32, intermediate=16)
    mtp_shell = model_mod.Qwen4MTP.__new__(model_mod.Qwen4MTP)
    nn.Module.__init__(mtp_shell)
    mtp_shell.shared_expert = mlp_mtp
    assert mlp_mtp.gate_up_weight is None
    mtp_shell.fuse_hyper_projections()
    assert mlp_mtp.gate_up_weight is not None


def test_block_operands_prefill_order_and_identity():
    def _t(val: float, *shape: int) -> torch.Tensor:
        return torch.full(shape, val)

    fused = _t(3.5, 1024, 2048)
    block = SimpleNamespace(
        gate=SimpleNamespace(weight=_t(1.0, 256, 2048)),
        shared_expert_gate=SimpleNamespace(weight=_t(2.0, 1, 2048)),
        shared_expert=SimpleNamespace(
            gate_proj=SimpleNamespace(weight=fused[:512]),
            up_proj=SimpleNamespace(weight=fused[512:]),
            down_proj=SimpleNamespace(weight=_t(5.0, 2048, 512)),
            gate_up_weight=fused,
        ),
        experts=SimpleNamespace(
            w13=_t(6.0, 256, 1024, 2048),
            w13_scale=_t(7.0, 256, 8, 16),
            w2=_t(8.0, 256, 2048, 512),
            w2_scale=_t(9.0, 256, 16, 4),
        ),
    )
    operands = moe_prefill_ops.block_operands_prefill(block)
    expected = (
        block.gate.weight,
        block.shared_expert_gate.weight,
        fused,
        block.shared_expert.down_proj.weight,
        block.experts.w13,
        block.experts.w13_scale,
        block.experts.w2,
        block.experts.w2_scale,
    )
    assert len(operands) == 8
    for idx, (got, want) in enumerate(zip(operands, expected)):
        assert got is want, f"operand {idx} mismatch"

    # Unfused fallback concatenates [gate_proj; up_proj] in order.
    block.shared_expert.gate_up_weight = None
    operands_unfused = moe_prefill_ops.block_operands_prefill(block)
    assert torch.equal(
        operands_unfused[2],
        torch.cat((block.shared_expert.gate_proj.weight, block.shared_expert.up_proj.weight), dim=0),
    )


def test_tma_descriptor_and_input_validation():
    rt = moe_prefill_ops._Sm90MoeRuntime()
    with pytest.raises(ValueError, match="16-byte aligned"):
        rt.make_tma_desc(0x1004, (2048, 1024, 256), (2048, 2048 * 1024), (128, 128, 1))
    with pytest.raises(ValueError, match="multiple of 16 bytes"):
        rt.make_tma_desc(0x1000, (2048, 1024, 256), (2044, 2048 * 1024), (128, 128, 1))
    with pytest.raises(ValueError, match="SWIZZLE_128B"):
        rt.make_tma_desc(0x1000, (2048, 1024, 256), (2048, 2048 * 1024), (256, 128, 1))

    # Input shape/device/contiguity validation catches invalid tensors before touching CUDA driver.
    bad_hidden = torch.zeros((4, 1024), dtype=torch.bfloat16)
    dummy = torch.zeros((1,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="hidden must be"):
        moe_prefill_ops.moe_prefill(bad_hidden, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy)

    cpu_hidden = torch.zeros((8, 2048), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA tensors"):
        moe_prefill_ops.moe_prefill(cpu_hidden, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy)


def _extract_cuda_kernels(source: str) -> dict[str, str]:
    """Split moe_prefill._CUDA_SRC into {kernel_name: kernel_body}."""
    pattern = re.compile(
        r'extern "C" __global__ void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\('
    )
    matches = list(pattern.finditer(source))
    kernels: dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(source)
        kernels[name] = source[start:end]
    return kernels


def test_cuda_kernels_pdl_and_sentinel_contract():
    kernels = _extract_cuda_kernels(moe_prefill_ops._CUDA_SRC)
    expected_kernels = {
        "qwen4_router_topk_kernel",
        "qwen4_quant_shswiglu_kernel",
        "align_hist_kernel",
        "align_scan_kernel",
        "align_scatter_kernel",
        "w13_tma_wgmma_bm64",
        "w13_tma_wgmma_bm128",
        "w2_tma_wgmma_bm64",
        "w2_tma_wgmma_bm128",
        "combine_routes_shared_kernel",
    }
    assert set(kernels.keys()) == expected_kernels

    # Immutable weight pointers that a kernel may preload before pdl_wait (qwen4/pdl.py contract).
    allowed_pre_wait = {"qwen4_quant_shswiglu_kernel": {"p.shared_gate_w"}}
    cast_re = re.compile(r"reinterpret_cast<[^>]+>\(\s*(p\.\w+)")

    # Every kernel launched with PDL must call pdl_wait(p.pdl) before any global step-data read/write
    # and call pdl_trigger(p.pdl) after pdl_wait (and after cp.async.bulk.wait_group 0 for TMA stores).
    for name, body in kernels.items():
        wait_pos = body.find("pdl_wait(p.pdl)")
        assert wait_pos >= 0, f"{name} is missing pdl_wait(p.pdl)"
        trigger_pos = body.find("pdl_trigger(p.pdl)")
        assert trigger_pos > wait_pos, f"{name} must call pdl_trigger(p.pdl) after pdl_wait(p.pdl)"
        before_wait = body[:wait_pos]
        allowed = allowed_pre_wait.get(name, set())
        for match in cast_re.finditer(before_wait):
            field = match.group(1)
            assert field in allowed, f"{name} accesses step data {field} before pdl_wait(p.pdl)"
        if "tma_store_2d" in body:
            last_wait_group = body.rfind("cp.async.bulk.wait_group 0;")
            last_trigger = body.rfind("pdl_trigger(p.pdl)")
            assert 0 <= last_wait_group < last_trigger, (
                f"{name} must wait for cp.async.bulk.wait_group 0 before final pdl_trigger"
            )

    # Padded-row sentinel bounds: align_scan fills padded tail slots with p.routes and 0.0f topk_w_sorted;
    # W13 kernels guard route accesses with `route < p.routes`; W2 kernels use contiguous topk_w_sorted + TMA store.
    assert "sorted_ids[s] = p.routes;" in kernels["align_scan_kernel"]
    assert "tw_sorted[s] = 0.0f;" in kernels["align_scan_kernel"]
    for name in ("w13_tma_wgmma_bm64", "w13_tma_wgmma_bm128"):
        assert "route < p.routes" in kernels[name], f"{name} missing padded-row sentinel guard"
    for name in ("w2_tma_wgmma_bm64", "w2_tma_wgmma_bm128"):
        assert "p.topk_w_sorted" in kernels[name], f"{name} missing preloaded topk_w_sorted"
        assert "tma_store_2d" in kernels[name], f"{name} missing contiguous 2D TMA store"

    # SM90 generic-to-async proxy fence between cp.async (s_A) and wgmma in both W13 kernels.
    for name in ("w13_tma_wgmma_bm64", "w13_tma_wgmma_bm128"):
        body = kernels[name]
        wait_a = body.find("mbar_wait(mbar_a_base + s * 8u, phase);")
        fence = body.find("fence.proxy.async.shared::cta;", wait_a)
        assert wait_a >= 0 and fence > wait_a, f"{name} missing fence.proxy.async.shared::cta after mbar_wait(mbar_a)"

    # Hopper SM90 dynamic shared-memory limits (max 232,448 bytes per CTA).
    for smem_attr in ("_W13_BM64_SMEM_BYTES", "_W13_BM128_SMEM_BYTES", "_W2_BM64_SMEM_BYTES", "_W2_BM128_SMEM_BYTES"):
        val = getattr(moe_prefill_ops, smem_attr)
        assert 0 < val <= 232448, f"{smem_attr}={val} exceeds SM90 shared memory limit"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Hopper SM90+ CUDA GPU required",
)
def test_moe_prefill_gpu_accuracy_and_graph_parity():
    from resin_models_cuda.qwen4.moe import fused_experts_fp8

    device = torch.device("cuda")
    torch.manual_seed(42)
    hidden_sz, experts, inter, group = 2048, 256, 512, 128
    # Orthonormal router rows + unit-variance FP8 scales (matching test_qwen4_moe_decode.py).
    q_mat, _ = torch.linalg.qr(torch.randn(hidden_sz, experts, device=device, dtype=torch.float64))
    gate_w = q_mat.T.contiguous().to(torch.bfloat16)
    sh_gate_w = (torch.randn(1, hidden_sz, device=device) * (hidden_sz**-0.5)).to(torch.bfloat16)
    sh_g_w = (torch.randn(inter, hidden_sz, device=device) * (hidden_sz**-0.5)).to(torch.bfloat16)
    sh_u_w = (torch.randn(inter, hidden_sz, device=device) * (hidden_sz**-0.5)).to(torch.bfloat16)
    sh_gu_w = torch.cat((sh_g_w, sh_u_w), dim=0).contiguous()
    sh_d_w = (torch.randn(hidden_sz, inter, device=device) * (inter**-0.5)).to(torch.bfloat16)
    w13 = (torch.randn(experts, 2 * inter, hidden_sz, device=device) * 64.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w13_s = torch.rand(experts, 2 * inter // group, hidden_sz // group, device=device, dtype=torch.float32) * 1.5e-4 + 2.5e-4
    w2 = (torch.randn(experts, hidden_sz, inter, device=device) * 64.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w2_s = torch.rand(experts, hidden_sz // group, inter // group, device=device, dtype=torch.float32) * 1.5e-4 + 2.5e-4

    def _make_x(rows: int, skew: str = "uniform", zero_tail: int = 0) -> torch.Tensor:
        if skew == "hot":
            hot = torch.arange(4, device=device)[None, :].expand(rows, 4)
            other = 4 + torch.rand(rows, experts - 4, device=device).argsort(-1)[:, :4]
            chosen = torch.cat((hot, other), dim=-1)
        else:
            chosen = torch.rand(rows, experts, device=device).argsort(-1)[:, :8]
        logits = (torch.randn(rows, experts, device=device) * 0.3 - 1.0).clamp(max=-0.5).double()
        logits.scatter_(1, chosen, 1.0 + torch.rand(rows, 8, device=device).double())
        noise = torch.randn(rows, hidden_sz, device=device, dtype=torch.float64)
        x = (logits @ q_mat.T + noise - (noise @ q_mat) @ q_mat.T).to(torch.bfloat16).contiguous()
        if zero_tail:
            x[-zero_tail:].zero_()
        return x

    def _ref(x: torch.Tensor) -> torch.Tensor:
        g, u = torch.nn.functional.linear(x, sh_gu_w).chunk(2, dim=-1)
        shared = torch.sigmoid(torch.nn.functional.linear(x, sh_gate_w)) * torch.nn.functional.linear(
            torch.nn.functional.silu(g) * u, sh_d_w
        )
        probs = torch.softmax(torch.nn.functional.linear(x, gate_w), dim=-1, dtype=torch.float32)
        tw, tid = torch.topk(probs, 8, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        return fused_experts_fp8(x, w13, w13_s, w2, w2_s, tw, tid, shared)

    # Accuracy across BM=64, BM=128, uniform & hot skewed routing, zero-padded tail rows, and pdl=False/True.
    for rows, skew, zero_tail in (
        (65, "uniform", 0),
        (256, "uniform", 0),
        (2048, "hot", 0),
        (2176, "uniform", 113),
        (4096, "hot", 0),
    ):
        x = _make_x(rows, skew=skew, zero_tail=zero_tail)
        ref = _ref(x)
        for pdl_flag in (False, True):
            got = moe_prefill_ops.moe_prefill(
                x, gate_w, sh_gate_w, sh_gu_w, sh_d_w, w13, w13_s, w2, w2_s, pdl=pdl_flag
            )
            assert torch.isfinite(got).all()
            diff = (got.float() - ref.float()).abs()
            assert diff.max().item() <= 0.03125, f"rows={rows} skew={skew} pdl={pdl_flag} max={diff.max().item()}"
            assert diff.mean().item() <= 0.0025, f"rows={rows} skew={skew} pdl={pdl_flag} mean={diff.mean().item()}"
            if zero_tail:
                assert (got[-zero_tail:] == 0).all()

            # 0-ULP CUDA graph capture + replay with poisoned output and fresh inputs.
            static_x = x.clone()
            _ = moe_prefill_ops.moe_prefill(
                static_x, gate_w, sh_gate_w, sh_gu_w, sh_d_w, w13, w13_s, w2, w2_s, pdl=pdl_flag
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = moe_prefill_ops.moe_prefill(
                    static_x, gate_w, sh_gate_w, sh_gu_w, sh_d_w, w13, w13_s, w2, w2_s, pdl=pdl_flag
                )
            new_x = _make_x(rows, skew=skew, zero_tail=zero_tail)
            static_x.copy_(new_x)
            static_out.zero_()
            graph.replay()
            eager_out = moe_prefill_ops.moe_prefill(
                new_x, gate_w, sh_gate_w, sh_gu_w, sh_d_w, w13, w13_s, w2, w2_s, pdl=pdl_flag
            )
            torch.cuda.synchronize()
            assert torch.equal(static_out, eager_out), f"graph vs eager mismatch at rows={rows} pdl={pdl_flag}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Hopper SM90+ CUDA GPU required",
)
def test_breakable_prefill_layer_graph_with_real_moe_gpu():
    """Verify 0-ULP breakable PrefillLayerGraphs parity with a real Qwen4SparseMoeBlock + fused Qwen4MLP."""
    pytest.importorskip("triton.language")
    model_mod = _load_model_module()

    # Load prefill_graphs.py with minimal resin.backend.cuda.graphs stand-in (same pattern as test_qwen4_prefill_hc.py).
    pg_names = ("resin", "resin.backend", "resin.backend.cuda", "resin.backend.cuda.graphs")
    saved_pg = {name: sys.modules[name] for name in pg_names if name in sys.modules}
    graphs_mod = types.ModuleType(pg_names[-1])
    graphs_mod.CudaGraphMode = lambda shapes, build, capture_inputs: SimpleNamespace(
        shapes=tuple(shapes), build=build, capture_inputs=capture_inputs
    )
    graphs_mod.CudaGraphStep = lambda inputs, output, launch: SimpleNamespace(
        inputs=inputs, output=output, launch=launch
    )
    graphs_mod.GraphShape = tuple
    sys.modules.update({**{name: types.ModuleType(name) for name in pg_names[:-1]}, pg_names[-1]: graphs_mod})
    try:
        spec = importlib.util.spec_from_file_location("qwen4_pg_moe_test", _QWEN4 / "prefill_graphs.py")
        pg_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pg_mod)
    finally:
        for name in pg_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved_pg)

    device = torch.device("cuda")
    torch.manual_seed(7)
    config = SimpleNamespace(
        hidden_size=2048,
        hc_count=4,
        hc_hidden_size=8192,
        hc_lowrank=256,
        rms_norm_eps=1e-6,
        num_experts=256,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
    )
    model = model_mod.Qwen4TextModel.__new__(model_mod.Qwen4TextModel)
    nn.Module.__init__(model)
    model.config = config
    model.hc_prefill = "fused"
    layer = nn.Module()
    layer.ple = None
    layer.mlp = model_mod.Qwen4SparseMoeBlock(config)
    layer.mlp.fused_decode = True
    layer.mlp.fused_prefill = True
    layer.mlp.pdl = True
    layer.attn_hyper_connection = model_mod.Qwen4GatedResidual(config)
    layer.mlp_hyper_connection = model_mod.Qwen4GatedResidual(config)
    model.layers = nn.ModuleList([layer])
    model.hyper_connection_mixer = model_mod.Qwen4GatedResidual(config, use_combine=False)

    with torch.no_grad():
        layer.mlp.gate.weight.normal_(0.0, 2048**-0.5)
        layer.mlp.shared_expert_gate.weight.normal_(0.0, 2048**-0.5)
        layer.mlp.shared_expert.gate_proj.weight.normal_(0.0, 2048**-0.5)
        layer.mlp.shared_expert.up_proj.weight.normal_(0.0, 2048**-0.5)
        layer.mlp.shared_expert.down_proj.weight.normal_(0.0, 512**-0.5)
    model.to(device=device, dtype=torch.bfloat16)
    layer.mlp.experts.w13 = (
        (torch.randn(256, 1024, 2048, device=device) * 64.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    layer.mlp.experts.w13_scale = torch.rand(256, 8, 16, device=device, dtype=torch.float32) * 1.5e-4 + 2.5e-4
    layer.mlp.experts.w2 = (
        (torch.randn(256, 2048, 512, device=device) * 64.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    layer.mlp.experts.w2_scale = torch.rand(256, 16, 4, device=device, dtype=torch.float32) * 1.5e-4 + 2.5e-4

    model.fuse_hyper_projections()
    assert layer.mlp.shared_expert.gate_up_weight is not None
    layer.mlp.decode_counters = model_mod.counters_for(device)
    hc_counters = model_mod.hyper_counters_for(device)
    for mod in model.modules():
        if isinstance(mod, model_mod.Qwen4GatedResidual):
            mod.decode_counters = hc_counters

    class _Runner:
        def __init__(self):
            self.device = device
            self.cuda_graph_prefill = "breakable"
            self._prefill_graph_active = True
            self.modes, self.steps, self.graphs = {}, {}, {}
            self.pool = None

        def _require_cuda_graph_executor(self):
            return self

        def add_mode(self, name, mode):
            self.modes[name] = mode

        def _cuda_graph_fallback(self, mode, reason):
            raise AssertionError(f"unexpected fallback: {mode} {reason}")

        def _run_cuda_graph(self, mode, shape, inputs):
            step = self.steps.get(shape)
            if step is None:
                step = self.steps[shape] = self.modes[mode].build(shape)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    step.launch()
                torch.cuda.current_stream().wait_stream(stream)
                g = torch.cuda.CUDAGraph()
                self.pool = torch.cuda.graph_pool_handle() if self.pool is None else self.pool
                with torch.cuda.graph(g, pool=self.pool):
                    step.launch()
                self.graphs[shape] = g
            self.graphs[shape].replay()
            return step.output

    max_tokens = 8192
    # Capture largest first (engine order) across decode (<=64), BM=64 (128..2048), BM=128 (>2048),
    # for both pdl=False and pdl=True, replaying every captured bucket twice with distinct fresh inputs.
    with torch.inference_mode():
        for pdl_flag in (False, True):
            layer.mlp.pdl = pdl_flag
            runner = _Runner()
            pg = pg_mod.PrefillLayerGraphs(runner, model, max_tokens=max_tokens, dtype=torch.bfloat16)
            for tokens in (8192, 4352, 4096, 2063, 1024, 256, 65, 64, 1):
                bucket = next(b for b in pg.buckets if b >= tokens)
                prev_first: torch.Tensor | None = None
                for pass_idx in range(2):
                    hyper = (torch.randn(tokens, 8192, device=device) * 0.25).to(torch.bfloat16)
                    attn_out = (torch.randn(tokens, 2048, device=device) * 0.25).to(torch.bfloat16)
                    logits = (torch.randn(tokens, 4, device=device) * 0.25).to(torch.bfloat16)
                    if (bucket, 1) in runner.steps:
                        for out_t in runner.steps[(bucket, 1)].output:
                            out_t.zero_()
                    got = pg.run(0, hyper, attn_out, logits)
                    got_clones = tuple(t.clone() for t in got)
                    if pass_idx == 1 and prev_first is not None:
                        assert not torch.equal(got_clones[0], prev_first), (
                            f"stale graph output on replay at tokens={tokens} pdl={pdl_flag}"
                        )
                    prev_first = got_clones[0]

                    def _pad(x: torch.Tensor) -> torch.Tensor:
                        return torch.cat((x, x.new_zeros(bucket - tokens, x.shape[1])), dim=0)

                    eager = model.prefill_layer_region(0, _pad(hyper), _pad(attn_out), _pad(logits))
                    torch.cuda.synchronize()
                    for idx, (g_t, e_t) in enumerate(zip(got_clones, eager)):
                        assert torch.equal(g_t, e_t[:tokens]), (
                            f"0-ULP breakable graph mismatch at tokens={tokens} pass={pass_idx} pdl={pdl_flag} out={idx}"
                        )

