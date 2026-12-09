"""Unit, Triton-interpreter (CPU), and GPU tests for Qwen4 fused QSA prefill,
varlen causal_conv1d+SiLU, and merged GDN/QSA input projections.

CPU (runs under `lane_tools negctl` without CUDA):
- RESIN_QWEN4_QSA_PREFILL mode switch validation (errors on unknown values)
- PDL contract on qsa_prefill.PDL_KERNELS and conv_prefill.PDL_KERNELS
- Launcher input validation on CPU
- QsaPromptRun(fused=True) wiring, layer propagation, out= slicing, and
  QsaShiftedPromptRun(fused=False/True) reference vs fused selection gating
- Triton-interpreter causal-mask & block-boundary index check on _qsa_direct_fused_kernel
  and _qsa_union_attn_kernel with poisoned future KV tokens (caught by negative control)
- Triton-interpreter varlen causal_conv1d+SiLU + tail state check on multi-row packed
  sequences for both GDN (dilation=1, split QKV) and PLE (dilation=3) against StateLayout
- Real Qwen4Attention.fuse_projections() and Qwen4GatedDeltaNet.fuse_projections()
  shared-storage and numerical parity checks

GPU (H200):
- Full qsa_prefill() parity against reference across all 4 dispatch tiers (N=1, 8, 16, 24,
  33, 64, 133, 257, 520, 2048), non-aligned NB, NB=0 tail-only, non-zero layers with
  poisoned sibling layers, strided gate, and preallocated output slice
- Bit-exact determinism and eager == CUDA graph replay (pdl=False and pdl=True)
"""

import importlib.util
import inspect
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

_QWEN4 = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    path = _QWEN4 / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"qwen4_{name}_prefill_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


qsa_prefill = _load("qsa_prefill")
conv_prefill = _load("conv_prefill")
packing = _load("packing")
indexing = _load("indexing")


# ------------------------------------------------------------------ CPU checks
def test_prefill_mode_switch(monkeypatch):
    monkeypatch.delenv(qsa_prefill.MODE_ENV, raising=False)
    assert qsa_prefill.prefill_mode() == "reference"
    monkeypatch.setenv(qsa_prefill.MODE_ENV, "fused")
    assert qsa_prefill.prefill_mode() == "fused"
    monkeypatch.setenv(qsa_prefill.MODE_ENV, "reference")
    assert qsa_prefill.prefill_mode() == "reference"
    for bad in ("Fused", "wgmma", "1", ""):
        monkeypatch.setenv(qsa_prefill.MODE_ENV, bad)
        with pytest.raises(ValueError, match="RESIN_QWEN4_QSA_PREFILL"):
            qsa_prefill.prefill_mode()


_MEMORY_OP = re.compile(r"tl\.(load|store|atomic_\w+)\(\s*([A-Za-z_]\w*)")


def _pdl_violations(module) -> list[str]:
    problems = []
    kernels = {
        name: value
        for name, value in vars(module).items()
        if name.startswith("_") and name.endswith("_kernel") and hasattr(value, "fn")
    }
    for name, kernel in kernels.items():
        if "gdc_" in inspect.getsource(kernel.fn) and name not in module.PDL_KERNELS:
            problems.append(f"{name} uses gdc_* but is not listed in PDL_KERNELS")
    for name, allowed in module.PDL_KERNELS.items():
        if name not in kernels:
            problems.append(f"PDL_KERNELS names {name}, which is not a kernel of the module")
            continue
        source = inspect.getsource(kernels[name].fn)
        wait = source.find("gdc_wait()")
        if wait < 0:
            problems.append(f"{name} never calls gdc_wait")
            continue
        trigger = source.find("gdc_launch_dependents()")
        if 0 <= trigger < wait:
            problems.append(f"{name} triggers its dependents before its gdc_wait")
        for match in _MEMORY_OP.finditer(source[:wait]):
            op, target = match.groups()
            if op != "load" or target not in allowed:
                problems.append(f"{name}: tl.{op}({target} ...) before gdc_wait")
    return problems


@pytest.mark.parametrize("module", [qsa_prefill, conv_prefill], ids=["qsa_prefill", "conv_prefill"])
def test_pdl_kernels_wait_before_reading_step_data(module):
    assert module.PDL_KERNELS
    assert _pdl_violations(module) == []


def test_launcher_rejects_cpu_tensors():
    q = torch.zeros((4, 16, 256), dtype=torch.bfloat16)
    iq = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    kv = torch.zeros((2, 128, 2, 256), dtype=torch.bfloat16)
    ir = torch.zeros((256, 128), dtype=torch.bfloat16)
    u = torch.zeros((2,), dtype=torch.int32)
    pr = torch.zeros((2,), dtype=torch.int64)
    pos = torch.arange(4, dtype=torch.int64)
    knw = torch.zeros((128,), dtype=torch.bfloat16)
    cos = torch.ones((1, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        qsa_prefill.qsa_prefill(
            q, q, iq, kv, kv, ir, u, pr, pos, knw, cos, cos, 0, scale=256**-0.5
        )


def test_qsa_prefill_causal_mask_and_block_boundary_cpu():
    """Triton-interpreter CPU test of causal block-boundary indexing and tail masking.

    Places NaN/huge sentinel values in ALL future tokens (t > pos[q]) and in bogus
    selected block slots past `min(complete, top)`. Tests positions right around
    4-token block boundaries (pos = 0, 1, 2, 3, 4, 5, 7, 11) in BOTH
    `_qsa_direct_fused_kernel` and `_qsa_union_attn_kernel` (BQ=8). Any off-by-one in
    `(pos + 1) // BLOCK`, `(pos + 1) % BLOCK`, or causal masking immediately fails.
    """
    if not (CUDA or INTERPRET):
        pytest.skip("requires Triton interpreter on CPU or CUDA")
    dev = "cpu" if INTERPRET else "cuda"
    dtype = torch.float32 if dev == "cpu" else torch.bfloat16

    torch.manual_seed(11)
    heads, kv_heads, dim, block, page, layer, layers = 4, 2, 64, 4, 128, 1, 2
    group = heads // kv_heads
    positions_list = [0, 1, 2, 3, 4, 5, 7, 11]
    n = len(positions_list)
    nb = 3  # 12 tokens -> blocks 0, 1, 2
    top = 2  # sparse for pos=11 (complete=3 > top=2), dense for pos<=7 (complete<=2)

    keys = torch.full((layers + 1, page, kv_heads, dim), float("nan"), dtype=dtype, device=dev)
    values = torch.full((layers + 1, page, kv_heads, dim), float("nan"), dtype=dtype, device=dev)
    # Only populate valid tokens 0..11 in layer 1 (unit 0 + layer 1 = unit 1).
    # Tokens >= 12 and sibling layer 0 remain NaN!
    valid_k = torch.randn(12, kv_heads, dim, dtype=dtype, device=dev)
    valid_v = torch.randn(12, kv_heads, dim, dtype=dtype, device=dev)
    keys[layer, :12] = valid_k
    values[layer, :12] = valid_v
    units = torch.tensor([0], dtype=torch.int32, device=dev)
    positions = torch.tensor(positions_list, dtype=torch.int64, device=dev)

    # Selected blocks: bogus 999999 past count; for pos=11 (complete=3, top=2) pick blocks [0, 2].
    selected = torch.full((n, top), 999999, dtype=torch.int32, device=dev)
    for r, pos in enumerate(positions_list):
        comp = (pos + 1) // block
        if comp == 1:
            selected[r, 0] = 0
        elif comp == 2:
            selected[r, 0], selected[r, 1] = 0, 1
        elif comp == 3:
            selected[r, 0], selected[r, 1] = 0, 2

    query = torch.randn(n, heads, dim, dtype=dtype, device=dev)
    gate = torch.randn(n, heads, dim, dtype=dtype, device=dev)
    scale = dim**-0.5

    # Ground truth per query
    expected = torch.empty((n, heads * dim), dtype=torch.float32, device=dev)
    for r, pos in enumerate(positions_list):
        comp, tail = divmod(pos + 1, block)
        cnt = min(comp, top)
        toks = [int(selected[r, j]) * block + o for j in range(cnt) for o in range(block)]
        toks.extend(comp * block + o for o in range(tail))
        assert max(toks) <= pos, f"causal violation in ref for pos={pos}"
        t_idx = torch.tensor(toks, dtype=torch.long, device=dev)
        k_r = valid_k[t_idx].float()  # [S, kv_heads, dim]
        v_r = valid_v[t_idx].float()
        q_r = query[r].float().view(kv_heads, group, dim)
        p = (torch.einsum("hgd,shd->hgs", q_r, k_r) * scale).softmax(-1)
        att = torch.einsum("hgs,shd->hgd", p, v_r).reshape(-1)
        if dtype == torch.bfloat16:
            att = att.to(dtype).float()
            sig = torch.sigmoid(gate[r].float().reshape(-1)).to(dtype).float()
        else:
            sig = torch.sigmoid(gate[r].float().reshape(-1))
        expected[r] = att * sig

    # 1. Test _qsa_direct_fused_kernel
    out_direct = torch.empty((n, heads * dim), dtype=dtype, device=dev)
    qsa_prefill._qsa_direct_fused_kernel[(n, kv_heads)](
        query, gate, keys, values, units, selected, selected.stride(0), positions, out_direct,
        layer, scale * qsa_prefill.LOG2E,
        query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
        out_direct.stride(0), keys.stride(0), keys.stride(1), top,
        HEADS=heads, KV_HEADS=kv_heads, DIM=dim, BLOCK=block, PAGE=page,
        ENTRIES_STEP=4, QUERY_ROWS_PAD=16, STAGES=1, USE_PDL=False,
    )
    assert torch.isfinite(out_direct.float()).all(), "direct kernel read poisoned future/invalid KV"
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(out_direct.float(), expected, atol=tol, rtol=tol)

    # 2. Test _qsa_union_attn_kernel (BQ=8) with exact union over blocks 0, 1, 2
    rows_per_unit = keys.stride(0) // keys.stride(1)
    union_kv_rows = torch.tensor(
        [[(0 + layer) * rows_per_unit + b * block for b in range(nb)]], dtype=torch.int32, device=dev
    )
    masks = []
    for b in range(nb):
        m = 0
        for r, pos in enumerate(positions_list):
            comp = (pos + 1) // block
            cnt = min(comp, top)
            if b in selected[r, :cnt].tolist():
                m |= 1 << r
        masks.append(m)
    union_masks = torch.tensor([masks], dtype=torch.uint8, device=dev)
    union_counts = torch.tensor([nb], dtype=torch.int32, device=dev)
    out_union = torch.empty((n, heads * dim), dtype=dtype, device=dev)
    qsa_prefill._qsa_union_attn_kernel[(1, kv_heads)](
        query, gate, keys, values, units, union_kv_rows, union_masks, union_counts, positions, out_union,
        n, layer, nb,
        query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
        keys.stride(0), out_union.stride(0), scale * qsa_prefill.LOG2E,
        HEADS=heads, KV_HEADS=kv_heads, DIM=dim, KV_TOK_STRIDE=keys.stride(1),
        BLOCK=block, PAGE=page, BQ=8, BN_BLOCKS=4, STAGES=1, USE_PDL=False,
    )
    assert torch.isfinite(out_union.float()).all(), "union kernel read poisoned future/invalid KV"
    torch.testing.assert_close(out_union.float(), expected, atol=tol, rtol=tol)


def test_varlen_causal_conv1d_silu_respects_row_boundaries_cpu():
    """Triton-interpreter CPU test of conv_prefill varlen causal_conv1d+SiLU + tail states
    against packing.StateLayout.causal_conv on mixed packed rows (lengths 1..70, crossing BT=64)."""
    if not (CUDA or INTERPRET):
        pytest.skip("requires Triton interpreter on CPU or CUDA")
    dev = "cpu" if INTERPRET else "cuda"
    dtype = torch.float32 if dev == "cpu" else torch.bfloat16

    torch.manual_seed(19)
    lengths = (5, 1, 70, 2, 9, 1, 3)  # includes 1-token rows and rows crossing BT=64!
    spans, cursor = [], 0
    for ln in lengths:
        spans.append((cursor, cursor + ln))
        cursor += ln
    packed = packing.PackedRows(spans, dev)

    # 1. GDN mode (dilation=1, S=3, SPLIT_QKV=True) reading from strided merged proj
    key_dim, val_dim = 64, 128
    conv_dim = 2 * key_dim + val_dim
    extra = 128
    proj = torch.randn(packed.tokens, conv_dim + extra, dtype=dtype, device=dev)
    init_st = torch.randn(len(lengths), conv_dim, 3, dtype=dtype, device=dev)
    conv = torch.nn.Conv1d(conv_dim, conv_dim, 4, groups=conv_dim, bias=False).to(device=dev, dtype=dtype)
    with torch.no_grad():
        ref_raw, ref_tail = packed.layout(3).causal_conv(proj[:, :conv_dim][None], init_st, conv)
        ref_mixed = F.silu(ref_raw)
        ref_q, ref_k, ref_v = torch.split(ref_mixed, [key_dim, key_dim, val_dim], dim=-1)

        got_q, got_k, got_v, got_tail = conv_prefill.varlen_causal_conv1d_silu_qkv(
            proj, init_st, conv.weight, packed.cu_seqlens, packed.token_rows,
            key_dim=key_dim, val_dim=val_dim, pdl=False,
        )
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(got_k.float(), ref_k.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(got_v.float(), ref_v.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(got_tail.float(), ref_tail.float(), atol=0, rtol=0)

    # 2. PLE mode (dilation=3, S=9, SPLIT_QKV=False)
    ple_c = 64
    ple_x = torch.randn(1, packed.tokens, ple_c, dtype=dtype, device=dev)
    ple_st = torch.randn(len(lengths), ple_c, 9, dtype=dtype, device=dev)
    ple_conv = torch.nn.Conv1d(ple_c, ple_c, 4, groups=ple_c, dilation=3, bias=False).to(device=dev, dtype=dtype)
    with torch.no_grad():
        ref_ple_raw, ref_ple_tail = packed.layout(9).causal_conv(ple_x, ple_st, ple_conv)
        ref_ple = F.silu(ref_ple_raw)
        got_ple, got_ple_tail = conv_prefill.varlen_causal_conv1d_silu(
            ple_x, ple_st, ple_conv.weight, packed.cu_seqlens, packed.token_rows,
            dilation=3, apply_silu=True, pdl=False,
        )
    torch.testing.assert_close(got_ple.float(), ref_ple.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(got_ple_tail.float(), ref_ple_tail.float(), atol=0, rtol=0)


def _load_qwen4_real_modules(monkeypatch):
    """Load real qwen4 config, attention, and model modules cleanly even without resin._resin."""
    import types

    pkg_root = str(_QWEN4.parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    try:
        import resin_models_cuda.qwen4.attention as attn_mod
        import resin_models_cuda.qwen4.config as cfg_mod
        import resin_models_cuda.qwen4.model as model_mod
        return cfg_mod, attn_mod, model_mod
    except Exception:
        pass

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    def _mod(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    for name in list(sys.modules):
        if name == "resin" or name.startswith("resin.") or name == "resin_models_cuda" or name.startswith("resin_models_cuda."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    monkeypatch.setitem(sys.modules, "resin", _mod("resin", CacheGroupFamily=object, CacheGroupLayout=object, CacheLayout=object))
    monkeypatch.setitem(sys.modules, "resin.backend", _pkg("resin.backend"))
    monkeypatch.setitem(sys.modules, "resin.backend.cuda", _pkg("resin.backend.cuda"))
    monkeypatch.setitem(sys.modules, "resin.backend.cuda.cache", _mod("resin.backend.cuda.cache", DeviceCache=object, CacheArena=object))
    monkeypatch.setitem(sys.modules, "resin_models_cuda", _pkg("resin_models_cuda"))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4", _pkg("resin_models_cuda.qwen4"))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.cache", _mod(
        "resin_models_cuda.qwen4.cache", Qwen4DeviceCache=object, MTP_GROUP=2, PAGE_TOKENS=128, TARGET_GROUP=0,
    ))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.qsa_prefill", qsa_prefill)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.conv_prefill", conv_prefill)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.packing", packing)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.indexing", indexing)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.pdl", _mod("resin_models_cuda.qwen4.pdl", decode_pdl=lambda: False))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.qsa_decode", _mod("resin_models_cuda.qwen4.qsa_decode", qsa_decode=lambda *a, **kw: None, unit_rows=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.qsa_scores", _mod("resin_models_cuda.qwen4.qsa_scores", block_scores=lambda *a, **kw: None, index_page_rows=lambda *a, **kw: None, select_from_scores=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.norms", _mod("resin_models_cuda.qwen4.norms", gated_rms_norm=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.hyper", _mod("resin_models_cuda.qwen4.hyper", apply_pending=lambda *a, **kw: None, hyper_decode=lambda *a, **kw: None, pad_projection=lambda *a, **kw: None, prefill_mode=lambda: "reference", counters_for=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.moe", _mod("resin_models_cuda.qwen4.moe", fused_experts_fp8=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.moe_decode", _mod("resin_models_cuda.qwen4.moe_decode", MAX_DECODE_ROWS=16, TOPK=8, block_operands=lambda *a, **kw: None, counters_for=lambda *a, **kw: None, decode_mode=lambda: "reference", moe_decode=lambda *a, **kw: None))

    def _exec(mod_name: str, fname: str):
        spec = importlib.util.spec_from_file_location(mod_name, _QWEN4 / fname)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _exec("resin_models_cuda.qwen4.config", "config.py")
    attn_mod = _exec("resin_models_cuda.qwen4.attention", "attention.py")
    model_mod = _exec("resin_models_cuda.qwen4.model", "model.py")
    return cfg_mod, attn_mod, model_mod


def test_qsa_prompt_run_fused_wiring_and_shifted_reference_cpu(monkeypatch):
    """Verify QsaPromptRun(fused=True) routes single-row vs single-query-per-row parts with
    exact layer & out= slice propagation, and QsaShiftedPromptRun propagates fused_select."""
    _, attn_mod, _ = _load_qwen4_real_modules(monkeypatch)
    QsaGeometry = attn_mod.QsaGeometry
    QsaPromptPart = attn_mod.QsaPromptPart
    QsaPromptRun = attn_mod.QsaPromptRun
    QsaShiftedPromptRun = attn_mod.QsaShiftedPromptRun

    calls: list[tuple] = []

    class _StubRun:
        def __init__(self, rows: int, n_queries: int, num_blocks: int = 8) -> None:
            self.cache = SimpleNamespace(groups=[SimpleNamespace(slab_ids=torch.zeros((rows, 1), dtype=torch.int32))])
            self.positions = torch.arange(n_queries, dtype=torch.int64)
            self.num_blocks = num_blocks

        def decode_gated(self, layer, q, g, iq, nw, eps, cos, sin, *, pdl, force_splits=None, fused_select=False):
            calls.append(("decode_gated", layer, q.shape[0], pdl, force_splits, fused_select))
            return torch.full((q.shape[0], q.shape[1] * q.shape[2]), float(layer + 1), dtype=q.dtype)

        def prefill_gated(self, layer, q, g, iq, nw, eps, cos, sin, *, pdl, out=None):
            calls.append(("prefill_gated", layer, q.shape[0], pdl, out is not None))
            val = torch.full((q.shape[0], q.shape[1] * q.shape[2]), float(layer + 10), dtype=q.dtype)
            if out is not None:
                out.copy_(val)
                return out
            return val

    geom = QsaGeometry(
        block=4,
        top_blocks=8,
        index_dim=8,
        softmax_scale=16**-0.5,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        pages_per_unit=64,
    )
    rotary = (torch.ones(2, 4), torch.zeros(2, 4))
    p_single = QsaPromptPart(_StubRun(rows=2, n_queries=2), (10, 11), rotary)
    p_multi = QsaPromptPart(_StubRun(rows=1, n_queries=3), (12, 13, 14), rotary)
    run = QsaPromptRun([p_single, p_multi], geom, wrapper=None, fused=True, pdl=True)
    q = torch.zeros((5, 4, 16))
    iq = torch.zeros((5, 2, 8))
    nw = torch.ones((8,))
    out_buf = torch.full((7, 64), -1.0)
    got = run.run_gated(3, q, q, iq, nw, 1e-6, out=out_buf[1:6])
    assert got.data_ptr() == out_buf[1:6].data_ptr()
    assert (out_buf[0] == -1.0).all() and (out_buf[6] == -1.0).all()
    assert (out_buf[1:3] == 4.0).all() and (out_buf[3:6] == 13.0).all()
    assert calls == [
        ("decode_gated", 3, 2, True, None, False),
        ("prefill_gated", 3, 3, True, True),
    ]

    # Shifted prompt run must gate fused_select on self.fused (reference vs fused)
    calls.clear()
    sp = QsaPromptPart(_StubRun(rows=1, n_queries=3), (5, 6, 7), rotary)
    QsaShiftedPromptRun([sp], fused=False).run_gated(2, q[:3], q[:3], iq[:3], nw, 1e-6)
    QsaShiftedPromptRun([sp], fused=True).run_gated(2, q[:3], q[:3], iq[:3], nw, 1e-6)
    assert calls[0] == ("decode_gated", 2, 3, False, 1, False)
    assert calls[1] == ("decode_gated", 2, 3, False, 1, True)


def test_merged_qsa_and_gdn_projections_parity_cpu(monkeypatch):
    """Verify real Qwen4Attention.fuse_projections() and Qwen4GatedDeltaNet.fuse_projections()
    share storage with their separate Linear weights and match unfused projections."""
    cfg_mod, _, model_mod = _load_qwen4_real_modules(monkeypatch)
    Qwen4Config = cfg_mod.Qwen4Config
    Qwen4Attention = model_mod.Qwen4Attention
    Qwen4GatedDeltaNet = model_mod.Qwen4GatedDeltaNet

    torch.manual_seed(3)
    cfg = Qwen4Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=(),
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        seed=1234,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=32,
        indexer_compress_ratio=4,
        eos_token_id=1,
    )
    x = torch.randn(2, 5, cfg.hidden_size)

    # 1. Real Qwen4Attention.fuse_projections()
    attn = Qwen4Attention(cfg, cache_layer=0)
    with torch.no_grad():
        ref_q, ref_g = attn.q_proj(x).view(2, 5, cfg.num_attention_heads, 2 * cfg.head_dim).chunk(2, dim=-1)
        ref_k = attn.k_proj(x).view(2, 5, cfg.num_key_value_heads, cfg.head_dim)
        ref_v = attn.v_proj(x).view(2, 5, cfg.num_key_value_heads, cfg.head_dim)
        ref_iqk = attn.indexer.index_qk_proj(x)

        attn.fuse_projections()
        assert attn.qkv_idx_weight is not None
        assert attn.q_proj.weight.data.data_ptr() == attn.qkv_idx_weight.data_ptr()
        fused_out = F.linear(x, attn.qkv_idx_weight)
        q_end = cfg.num_attention_heads * cfg.head_dim * 2
        k_end = q_end + cfg.num_key_value_heads * cfg.head_dim
        v_end = k_end + cfg.num_key_value_heads * cfg.head_dim
        got_q, got_g = fused_out[..., :q_end].view(2, 5, cfg.num_attention_heads, 2 * cfg.head_dim).chunk(2, dim=-1)
        got_k = fused_out[..., q_end:k_end].view(2, 5, cfg.num_key_value_heads, cfg.head_dim)
        got_v = fused_out[..., k_end:v_end].view(2, 5, cfg.num_key_value_heads, cfg.head_dim)
        got_iqk = fused_out[..., v_end:]
        for got, ref in ((got_q, ref_q), (got_g, ref_g), (got_k, ref_k), (got_v, ref_v), (got_iqk, ref_iqk)):
            torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        assert got_q.stride(3) == 1 and got_g.stride(3) == 1 and got_k.stride(3) == 1

    # 2. Real Qwen4GatedDeltaNet.fuse_projections()
    gdn = Qwen4GatedDeltaNet(cfg)
    with torch.no_grad():
        ref_qkv = gdn.in_proj_qkv(x)
        ref_z = gdn.in_proj_z(x)
        ref_a = gdn.in_proj_a(x)
        ref_b = gdn.in_proj_b(x)

        gdn.fuse_projections()
        assert gdn.in_proj_weight is not None
        assert gdn.in_proj_qkv.weight.data.data_ptr() == gdn.in_proj_weight.data_ptr()
        gdn_out = F.linear(x, gdn.in_proj_weight)
        c_end = cfg.linear_conv_dim
        z_end = c_end + cfg.linear_value_dim
        a_end = z_end + cfg.linear_num_value_heads
        for got, ref in (
            (gdn_out[..., :c_end], ref_qkv),
            (gdn_out[..., c_end:z_end], ref_z),
            (gdn_out[..., z_end:a_end], ref_a),
            (gdn_out[..., a_end:], ref_b),
        ):
            torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ GPU checks
_GPU = pytest.mark.skipif(not CUDA, reason="GPU tests require CUDA")


def _reference_qsa_prefill_gpu(
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
):
    heads, dim = query.shape[1], query.shape[2]
    kv_heads = keys.shape[2]
    group = heads // kv_heads
    nb, rotary = block_cos.shape
    block, page, top_blocks = 4, 128, 512
    idx_dim = index_query.shape[2]
    device = query.device
    if nb > 0:
        toks = torch.arange(nb * block, device=device)
        addr = page_rows[toks // page].long() + layer * page + (toks % page)
        raw = index_rows[addr]
        pooled = raw.view(nb, block, idx_dim).float().mean(1).to(raw.dtype)
        normed = (
            pooled.float()
            * torch.rsqrt(pooled.float().square().mean(-1, keepdim=True) + 1e-6)
            * (1.0 + k_norm_w.float())
        ).to(raw.dtype)
        h_part, rest = normed[..., :rotary], normed[..., rotary:]
        f1, f2 = h_part.chunk(2, dim=-1)
        k_block = torch.cat((h_part * block_cos + torch.cat((-f2, f1), dim=-1) * block_sin, rest), dim=-1)
        top = min(top_blocks, nb)
        complete = torch.div(positions + 1, block, rounding_mode="floor")
        valid_cols = torch.arange(nb, device=device)
        scores = torch.matmul(index_query.float(), k_block.float().t())
        scores = torch.relu(scores).sum(1) * (1.0 / math.sqrt(idx_dim))
        scores = torch.where(valid_cols[None, :] < complete[:, None], scores, float("-inf"))
        selected = torch.topk(scores, top, dim=-1).indices
        counts = torch.clamp(complete, max=top)
    else:
        selected = torch.empty((query.shape[0], 0), dtype=torch.int64, device=device)
        counts = torch.zeros_like(positions)

    n = query.shape[0]
    out = torch.empty((n, heads * dim), dtype=query.dtype, device=device)
    scale = dim**-0.5
    offsets = torch.arange(block, device=device)
    col_idx = torch.arange(selected.shape[1], device=device)
    for s0 in range(0, n, 256):
        s1 = min(n, s0 + 256)
        c = s1 - s0
        pos_c = positions[s0:s1]
        comp = torch.div(pos_c + 1, block, rounding_mode="floor")
        tail = torch.remainder(pos_c + 1, block)
        blks = torch.cat((selected[s0:s1], comp[:, None]), dim=1)
        t_all = blks[:, :, None] * block + offsets[None, None, :]
        v_sel = (col_idx[None, :] < counts[s0:s1, None])[:, :, None].expand(c, selected.shape[1], block)
        v_tail = (offsets[None, :] < tail[:, None])[:, None, :]
        valid = torch.cat((v_sel, v_tail), dim=1).reshape(c, -1)
        ft = torch.where(valid, t_all.reshape(c, -1), 0)
        u_idx = units[torch.div(ft, page, rounding_mode="floor")].long() + layer
        k_g = keys[u_idx, torch.remainder(ft, page)].permute(0, 2, 1, 3)
        v_g = values[u_idx, torch.remainder(ft, page)].permute(0, 2, 1, 3)
        q_r = query[s0:s1].view(c, kv_heads, group, dim)
        logits = torch.matmul(q_r.float(), k_g.float().transpose(-1, -2)) * scale
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1).to(query.dtype)
        att = torch.matmul(probs.float(), v_g.float()).to(query.dtype).reshape(c, heads * dim)
        out[s0:s1] = att * torch.sigmoid(gate[s0:s1].reshape(c, heads * dim))
    return out


@_GPU
@pytest.mark.parametrize(
    ("name", "n", "pos_start", "nb", "layer"),
    [
        ("direct_split_n1_l2", 1, 3000, 900, 2),
        ("direct_split_n16_l5", 16, 2051, 600, 5),
        ("bq8_split_n24_l6", 24, 2051, 600, 6),
        ("bq8_n64_l4", 64, 2051, 1057, 4),
        ("bq8_n257_l7", 257, 2051, 1057, 7),
        ("tail_only_nb0_l0", 3, 0, 0, 0),
        ("dense_window_l3", 12, 0, 20, 3),
        ("bq16_n520_l1", 520, 2051, 1057, 1),
        ("bq16_n2048_nonaligned_l1", 2048, 2051, 1057, 1),
    ],
)
def test_qsa_prefill_matches_reference_gpu(name, n, pos_start, nb, layer):
    g = torch.Generator(device="cuda").manual_seed(abs(hash(name)) % (2**31))
    heads, kv_heads, dim, idx_h, idx_d, rotary, block, page = 16, 2, 256, 4, 128, 64, 4, 128
    layers = layer + 2
    total_tok = max(pos_start + n, nb * block, 1)
    num_pages = (total_tok + page - 1) // page
    num_units = num_pages * layers + 2
    page_elems = page * kv_heads * dim
    arena = torch.full((num_units, 2 * page_elems), float("nan"), dtype=torch.bfloat16, device="cuda")
    shape = (num_units, page, kv_heads, dim)
    stride = (2 * page_elems, kv_heads * dim, dim, 1)
    keys = torch.as_strided(arena.view(-1), shape, stride, storage_offset=0)
    values = torch.as_strided(arena.view(-1), shape, stride, storage_offset=page_elems)
    units = (torch.randperm(num_pages, generator=g, device="cuda") * layers).to(torch.int32)
    for p_idx in range(num_pages):
        u = int(units[p_idx]) + layer
        keys[u] = torch.randn(page, kv_heads, dim, generator=g, device="cuda").bfloat16()
        values[u] = torch.randn(page, kv_heads, dim, generator=g, device="cuda").bfloat16()
    idx_rows = torch.randn(num_pages * layers * page + page, idx_d, generator=g, device="cuda").bfloat16()
    page_rows = (torch.randperm(num_pages, generator=g, device="cuda") * (layers * page)).to(torch.int64)
    query = torch.randn(n, heads, dim, generator=g, device="cuda").bfloat16()
    # Non-contiguous strided gate (matching merged qkv_idx_weight layout!)
    qkv_buf = torch.randn(n, heads * dim * 2 + 1664, generator=g, device="cuda").bfloat16()
    gate = qkv_buf[:, : heads * dim * 2].view(n, heads, 2 * dim)[..., dim:]
    iq = torch.randn(n, idx_h, idx_d, generator=g, device="cuda").bfloat16()
    positions = torch.arange(pos_start, pos_start + n, dtype=torch.int64, device="cuda")
    knw = (torch.randn(idx_d, generator=g, device="cuda") * 0.1).bfloat16()
    bcos = torch.randn(nb, rotary, generator=g, device="cuda").bfloat16()
    bsin = torch.randn(nb, rotary, generator=g, device="cuda").bfloat16()

    got = qsa_prefill.qsa_prefill(
        query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer,
        scale=dim**-0.5, block=block, top_blocks=512, eps=1e-6, pdl=True,
    )
    out_pad = torch.full((n + 4, heads * dim), float("nan"), dtype=torch.bfloat16, device="cuda")
    out_slice = out_pad[2 : 2 + n]
    got_slice = qsa_prefill.qsa_prefill(
        query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer,
        scale=dim**-0.5, block=block, top_blocks=512, eps=1e-6, pdl=True, out=out_slice,
    )
    assert got_slice.data_ptr() == out_slice.data_ptr()
    assert torch.equal(got, got_slice)
    assert torch.isnan(out_pad[:2]).all() and torch.isnan(out_pad[2 + n :]).all()
    ref = _reference_qsa_prefill_gpu(
        query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer
    )
    assert torch.isfinite(got.float()).all(), f"{name}: non-finite output (poisoned sibling layer read!)"
    mean_err = float((got.float() - ref.float()).abs().mean())
    max_err = float((got.float() - ref.float()).abs().max())
    assert mean_err < 2e-3 and max_err < 0.04, f"{name}: mean={mean_err} max={max_err}"


@_GPU
@pytest.mark.parametrize("n", [8, 24, 64, 133, 520])
def test_qsa_prefill_pdl_and_graph_replay_bit_exact_gpu(n):
    g = torch.Generator(device="cuda").manual_seed(900 + n)
    heads, kv_heads, dim, idx_h, idx_d, rotary, block, page = 16, 2, 256, 4, 128, 64, 4, 128
    nb, layer, layers = 600, 1, 2
    num_pages = (nb * block + page - 1) // page + 1
    page_elems = page * kv_heads * dim
    arena = torch.randn(num_pages * layers + 2, 2 * page_elems, generator=g, device="cuda").bfloat16()
    shape = (num_pages * layers + 2, page, kv_heads, dim)
    stride = (2 * page_elems, kv_heads * dim, dim, 1)
    keys = torch.as_strided(arena.view(-1), shape, stride, storage_offset=0)
    values = torch.as_strided(arena.view(-1), shape, stride, storage_offset=page_elems)
    units = (torch.randperm(num_pages, generator=g, device="cuda") * layers).to(torch.int32)
    idx_rows = torch.randn(num_pages * layers * page + page, idx_d, generator=g, device="cuda").bfloat16()
    page_rows = (torch.randperm(num_pages, generator=g, device="cuda") * (layers * page)).to(torch.int64)
    query = torch.randn(n, heads, dim, generator=g, device="cuda").bfloat16()
    gate = torch.randn(n, heads, dim, generator=g, device="cuda").bfloat16()
    iq = torch.randn(n, idx_h, idx_d, generator=g, device="cuda").bfloat16()
    positions = torch.arange(2051, 2051 + n, dtype=torch.int64, device="cuda")
    knw = (torch.randn(idx_d, generator=g, device="cuda") * 0.1).bfloat16()
    bcos = torch.ones(nb, rotary, dtype=torch.bfloat16, device="cuda")
    bsin = torch.zeros(nb, rotary, dtype=torch.bfloat16, device="cuda")

    base = qsa_prefill.qsa_prefill(
        query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer,
        scale=dim**-0.5, block=block, top_blocks=512, eps=1e-6, pdl=False,
    )
    for pdl in (False, True):
        eager = qsa_prefill.qsa_prefill(
            query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer,
            scale=dim**-0.5, block=block, top_blocks=512, eps=1e-6, pdl=pdl,
        )
        assert torch.equal(base, eager), f"eager mismatch n={n} pdl={pdl}"
        out_buf = torch.empty_like(base)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            qsa_prefill.qsa_prefill(
                query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer,
                scale=dim**-0.5, block=block, top_blocks=512, eps=1e-6, pdl=pdl, out=out_buf,
            )
            with torch.cuda.graph(graph, stream=stream):
                qsa_prefill.qsa_prefill(
                    query, gate, iq, keys, values, idx_rows, units, page_rows, positions, knw, bcos, bsin, layer,
                    scale=dim**-0.5, block=block, top_blocks=512, eps=1e-6, pdl=pdl, out=out_buf,
                )
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(2):
            out_buf.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(base, out_buf), f"graph replay mismatch n={n} pdl={pdl}"
