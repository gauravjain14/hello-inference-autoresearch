"""Tests for fused QKVI norm+RoPE+KV-store (``qwen4/norms.py``) and PDL contracts.

Runs on CPU via Triton's interpreter (``TRITON_INTERPRET=1``, FP32) and on CUDA (BF16).
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import re
import sys
from pathlib import Path

import pytest
import torch

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if CUDA and not INTERPRET else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET),
    reason="CUDA, or a CPU process where this module imports Triton first",
)

_QWEN4 = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"
_MEMORY_OP = re.compile(r"tl\.(load|store|atomic_\w+)\(\s*([A-Za-z_]\w*)")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"qwen4_{name}_qkvi_test", _QWEN4 / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


norms_ops = _load("norms")
moe_decode_ops = _load("moe_decode")
hyper_ops = _load("hyper")


def _ref_rms_norm_rope(x: torch.Tensor, w: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor):
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    normed = (xf * inv * (1.0 + w.float())).to(torch.bfloat16).float()
    r = cos.shape[-1]
    half = r // 2
    head = normed[..., :r]
    rotated = torch.cat((-head[..., half:], head[..., :half]), dim=-1)
    c = cos[:, :, None, :].float()
    s = sin[:, :, None, :].float()
    turned = (head * c).to(torch.bfloat16).float() + (rotated * s).to(torch.bfloat16).float()
    out = torch.cat((turned, normed[..., r:]), dim=-1)
    return out.to(x.dtype)


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_qkvi_norm_rope_kv_store_matches_reference(layer: int):
    batch, tokens = 2, 3
    q_heads, kv_heads, idx_heads = 4, 2, 2
    head_dim, idx_dim, rotary = 32, 16, 8
    full_layers = 3
    page_tokens = 16
    eps = 1e-6

    g = torch.Generator(device="cpu").manual_seed(100 + layer)
    total_w = q_heads * 2 * head_dim + 2 * kv_heads * head_dim + (idx_heads + 1) * idx_dim
    proj = (torch.randn((batch, tokens, total_w), generator=g) * 0.3).to(device=DEVICE, dtype=DTYPE)
    q_w = (torch.randn((head_dim,), generator=g) * 0.1).to(device=DEVICE, dtype=DTYPE)
    k_w = (torch.randn((head_dim,), generator=g) * 0.1).to(device=DEVICE, dtype=DTYPE)
    iq_w = (torch.randn((idx_dim,), generator=g) * 0.1).to(device=DEVICE, dtype=DTYPE)
    angles = torch.randn((batch, tokens, rotary // 2), generator=g)
    angles = torch.cat((angles, angles), dim=-1)
    cos = angles.cos().to(device=DEVICE, dtype=DTYPE)
    sin = angles.sin().to(device=DEVICE, dtype=DTYPE)

    # Interleaved K/V page layout matching Qwen4CacheArena.
    block_units = full_layers + 1
    num_blocks = 4
    page_elems = page_tokens * kv_heads * head_dim
    unit_elems = 2 * page_elems
    rows_per_unit = unit_elems // idx_dim
    arena_got = torch.zeros((num_blocks * block_units * unit_elems,), device=DEVICE, dtype=DTYPE)
    arena_ref = torch.zeros_like(arena_got)

    def make_views(arena):
        shape = (num_blocks * block_units, page_tokens, kv_heads, head_dim)
        stride = (unit_elems, kv_heads * head_dim, head_dim, 1)
        keys = torch.as_strided(arena, shape, stride)
        values = torch.as_strided(arena, shape, stride, storage_offset=page_elems)
        index_rows = arena.view(-1, idx_dim)
        return keys, values, index_rows

    k_got, v_got, ik_got = make_views(arena_got)
    k_ref, v_ref, ik_ref = make_views(arena_ref)

    base_pages = torch.tensor([[0, 0, block_units], [2 * block_units, 2 * block_units, 3 * block_units]],
                              dtype=torch.long, device=DEVICE)
    offsets = torch.tensor([[1, 2, 0], [5, 6, 3]], dtype=torch.long, device=DEVICE)

    # Reference computation.
    q_end = q_heads * 2 * head_dim
    k_end = q_end + kv_heads * head_dim
    v_end = k_end + kv_heads * head_dim
    iq_end = v_end + idx_heads * idx_dim
    q_raw, gate_ref = proj[..., :q_end].view(batch, tokens, q_heads, 2 * head_dim).chunk(2, dim=-1)
    k_raw = proj[..., q_end:k_end].view(batch, tokens, kv_heads, head_dim)
    v_raw = proj[..., k_end:v_end].view(batch, tokens, kv_heads, head_dim)
    iq_raw = proj[..., v_end:iq_end].view(batch, tokens, idx_heads, idx_dim)
    ik_raw = proj[..., iq_end:]

    q_ref = _ref_rms_norm_rope(q_raw, q_w, eps, cos, sin)
    k_norm = _ref_rms_norm_rope(k_raw, k_w, eps, cos, sin)
    iq_ref = _ref_rms_norm_rope(iq_raw, iq_w, eps, cos, sin)
    kv_pages = base_pages + layer
    idx_rows = (base_pages + full_layers) * rows_per_unit + layer * page_tokens + offsets
    k_ref[kv_pages, offsets] = k_norm
    v_ref[kv_pages, offsets] = v_raw
    ik_ref[idx_rows] = ik_raw

    q_got, gate_got, iq_got = norms_ops.qkvi_norm_rope_kv_store(
        proj,
        q_w,
        k_w,
        iq_w,
        cos,
        sin,
        base_pages,
        offsets,
        k_got,
        v_got,
        ik_got,
        layer=layer,
        full_layers=full_layers,
        rows_per_unit=rows_per_unit,
        page_tokens=page_tokens,
        q_heads=q_heads,
        kv_heads=kv_heads,
        idx_heads=idx_heads,
        head_dim=head_dim,
        idx_dim=idx_dim,
        eps=eps,
        pdl=False,
        interpreted=INTERPRET,
    )

    atol = 2e-2 if DTYPE == torch.bfloat16 else 2e-2
    torch.testing.assert_close(q_got.float(), q_ref.float(), atol=atol, rtol=2e-2)
    torch.testing.assert_close(gate_got.float(), gate_ref.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(iq_got.float(), iq_ref.float(), atol=atol, rtol=2e-2)
    # Full arena equality verifies BOTH target writes AND zero out-of-layer / out-of-slot mutation!
    torch.testing.assert_close(arena_got.float(), arena_ref.float(), atol=atol, rtol=2e-2)


@pytest.mark.parametrize("module", [norms_ops, moe_decode_ops, hyper_ops])
def test_pdl_contract_on_updated_modules(module):
    kernels = {
        name: val
        for name, val in vars(module).items()
        if name.startswith("_") and name.endswith("_kernel") and hasattr(val, "fn")
    }
    for name, kernel in kernels.items():
        if "gdc_" in inspect.getsource(kernel.fn):
            assert name in module.PDL_KERNELS, f"{name} missing from PDL_KERNELS"
    for name, allowed in module.PDL_KERNELS.items():
        src = inspect.getsource(kernels[name].fn)
        wait = src.find("gdc_wait()")
        assert wait >= 0, f"{name} missing gdc_wait"
        trig = src.find("gdc_launch_dependents()")
        assert trig < 0 or trig > wait, f"{name} launches dependents before gdc_wait"
        for m in _MEMORY_OP.finditer(src[:wait]):
            op, target = m.groups()
            assert op == "load" and target in allowed, f"{name}: tl.{op}({target}) before gdc_wait"
