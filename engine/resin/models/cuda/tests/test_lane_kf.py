"""Lane KF fusions on the sm90 decode step, against the unfused path they replace.

Runs on an H200 (sm90) or on the CPU under the Triton interpreter (TRITON_INTERPRET=1). The CPU run covers the
kernels' arithmetic and the plumbing; the comparisons against TileLang's act_quant and the full projection are the
GPU-only tests at the end. Every fusion here must be bit-exact: the fused path computes the same roundings as the
unfused one, so each check is equality, not a tolerance.

  RESIN_KF_HC_QUANT      HC transition kernel B writes the block-32 E4M3/UE8M0 cast that the next TileLang
                         projection would otherwise compute with act_quant.
  RESIN_KF_MOE_EPILOGUE  a decode MoE block returns routed and shared-expert rows unsummed (hc.FfnParts); the next
                         HC transition's kernel A adds them instead of MoE.forward's `y += shared`.
"""

import os
import sys
import types

import pytest
import torch
import triton
import triton.language as tl

from resin_models_cuda.deepseek_v41.lane_m import _e4m3_bits, _moe_sum

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
pytestmark = pytest.mark.skipif(not (INTERPRET or SM90), reason="sm90 GPU or TRITON_INTERPRET=1 (CPU) required")
DEVICE = torch.device("cpu") if INTERPRET else torch.device("cuda", 0)
gpu_only = pytest.mark.skipif(INTERPRET or not SM90, reason="compares against TileLang kernels on an sm90 GPU")

DIM, HC, NMIX = 1024 if INTERPRET else 5120, 4, 24
NORM_EPS, HC_EPS, ITERS = 1e-20, 1e-6, 20


@pytest.fixture
def lane_m(monkeypatch):
    from resin_models_cuda.deepseek_v41 import lane_m as module

    if INTERPRET:
        # Older Triton interpreters read `x: tl.constexpr` only from evaluated annotations, and lane_m.py has
        # `from __future__ import annotations`; resolve them. Their interpreter also cannot run the per-row HC
        # kernel A (a runtime `range` yields Python ints), so every row count takes the tiled kernel A on the CPU.
        for obj in vars(module).values():
            annotations = getattr(getattr(obj, "fn", None), "__annotations__", None) or {}
            for name, annotation in list(annotations.items()):
                if annotation in ("tl.constexpr", "constexpr"):
                    annotations[name] = tl.constexpr
        monkeypatch.setattr(module, "HC_ROWS", 0)
    return module


# ----------------------------------------------------------------------------------------------------------------
# Reference: the checkpoint's act_quant(x, 32, "ue8m0") (kernels.act_quant_kernel with round_scale) in torch, written
# from its definition rather than from the kernel's bit tricks.


def act_quant_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [rows, K] BF16 -> (E4M3 bytes [rows, K] uint8, UE8M0 bytes [rows, K / 32] uint8)."""
    blocks = x.float().reshape(x.shape[0], -1, 32)
    amax = blocks.abs().amax(-1).clamp_min(1e-4)
    ratio = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)  # FP32 multiply, as the kernel does
    mantissa, exponent = torch.frexp(ratio)  # ratio = mantissa * 2^exponent, mantissa in [0.5, 1)
    log2_ceil = torch.where(mantissa == 0.5, exponent - 1, exponent)  # ceil(log2(ratio))
    scale = torch.ldexp(torch.ones_like(ratio), log2_ceil)
    codes = (blocks / scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).reshape(x.shape), (log2_ceil + 127).to(torch.uint8)


def e4m3_edge_values() -> torch.Tensor:
    """Every finite E4M3 value, both signs, every midpoint between neighbours (round-half-even ties) and the FP32
    values just either side of each midpoint."""
    finite = torch.arange(0, 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mids = (finite[:-1] + finite[1:]) / 2
    below = torch.nextafter(mids, torch.zeros_like(mids))
    above = torch.nextafter(mids, torch.full_like(mids, 1e9))
    values = torch.cat((finite, mids, below, above, torch.tensor([448.0, 2.0**-9, 2.0**-10, 1.5 * 2.0**-10])))
    return torch.cat((values, -values)).float()


@triton.jit
def _e4m3_probe(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, _e4m3_bits(tl.load(x_ptr + offs, mask=mask, other=0.0)), mask=mask)


def hc_inputs(rows, seed=0):
    g = torch.Generator().manual_seed(seed)

    def n(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(DEVICE)

    residual = (n(rows, HC, DIM) * torch.tensor([1.0, 0.5, 2.0, 0.8], device=DEVICE)[:, None]).bfloat16()
    output = n(rows, DIM, scale=0.7).bfloat16()
    post = 2 * torch.sigmoid(n(rows, HC))
    comb = torch.softmax(n(rows, HC, HC), -1)
    pre = torch.sigmoid(n(rows, HC)) + HC_EPS
    fn = n(NMIX, HC * DIM, scale=0.02)
    scale = torch.tensor([0.9, 1.1, 0.7], device=DEVICE)
    base = n(NMIX, scale=0.5)
    # Spread the norm weight over many binades so the 32-value blocks see varied amax and subnormal quotients.
    weight = (n(DIM).sign() * torch.exp2(n(DIM, scale=4.0).round())).bfloat16()
    return output, residual, post, comb, pre, fn, scale, base, weight


def transition(lane_m, inputs, *, quant=False, fresh=False, output=None):
    default, residual, post, comb, pre, fn, scale, base, weight = inputs
    output = default if output is None else output
    if fresh:
        output = post = comb = None
    return lane_m.hc_transition(output, residual, post, comb, pre, fn, scale, base, weight, norm_eps=NORM_EPS,
                                hc_eps=HC_EPS, iters=ITERS, quant=quant)


# ----------------------------------------------------------------------------------------------------------------
# RESIN_KF_HC_QUANT


def test_e4m3_bits_round_like_the_cast(lane_m):
    """_e4m3_bits gives torch's E4M3 cast (round to nearest even) on every value class in [-448, 448]."""
    values = e4m3_edge_values()
    out = torch.empty(values.shape, dtype=torch.uint8, device=DEVICE)
    _e4m3_probe[(triton.cdiv(values.numel(), 256),)](values.to(DEVICE), out, values.numel(), BLOCK=256)
    expected = values.to(torch.float8_e4m3fn).view(torch.uint8)
    mismatch = (out.cpu() != expected).nonzero().flatten()
    assert mismatch.numel() == 0, [(values[i].item(), out[i].item(), expected[i].item()) for i in mismatch[:8]]


@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.parametrize("fresh", [False, True])
def test_hc_quant_leaves_the_transition_bit_identical(lane_m, rows, fresh):
    inputs = hc_inputs(rows, seed=rows)
    plain = transition(lane_m, inputs, quant=False, fresh=fresh)
    fused = transition(lane_m, inputs, quant=True, fresh=fresh)
    for name, a, b in zip(("value", "residual", "pre", "post", "comb"), plain, fused, strict=True):
        assert torch.equal(a, b), name
    assert lane_m.attached_block32(plain[0]) is None


@pytest.mark.parametrize("rows", [1, 3, 17])
def test_hc_quant_writes_act_quant_bytes(lane_m, rows):
    value = transition(lane_m, hc_inputs(rows, seed=10 + rows), quant=True)[0]
    attached = lane_m.attached_block32(value)
    assert attached is not None
    codes, scales = act_quant_reference(value.reshape(-1, DIM).cpu())
    assert torch.equal(attached[0].cpu(), codes)
    assert torch.equal(attached[1].cpu(), scales)


def test_attached_cast_is_found_only_for_the_same_live_rows(lane_m):
    value = torch.zeros(4, 64, dtype=torch.bfloat16, device=DEVICE)
    codes = torch.zeros(4, 64, dtype=torch.uint8, device=DEVICE)
    scales = torch.zeros(4, 2, dtype=torch.uint8, device=DEVICE)
    lane_m.attach_block32(value, codes, scales)
    found = lane_m.attached_block32(value.view(-1, 64))  # a view of the same rows, as MoE.forward passes it
    assert found is not None and found[0] is codes and found[1] is scales
    assert lane_m.attached_block32(value[:2]) is None  # fewer rows
    assert lane_m.attached_block32(value.clone()) is None  # same contents, other storage
    value.add_(1)  # an in-place update after the cast was written
    assert lane_m.attached_block32(value) is None
    other = torch.zeros(4, 64, dtype=torch.bfloat16, device=DEVICE)
    lane_m.attach_block32(other, codes, scales)
    address = other.data_ptr()
    del other  # the producer's tensor is gone: a later tensor at a reused address must not match
    reused = torch.zeros(4, 64, dtype=torch.bfloat16, device=DEVICE)
    assert reused.data_ptr() != address or lane_m.attached_block32(reused) is None


def test_fp8_block32_linear_takes_the_attached_cast(lane_m, monkeypatch):
    """With a cast attached, the TileLang projection skips act_quant and hands the attached bytes to fp8_gemm."""
    from resin_models_cuda.deepseek_v41 import hopper

    calls = []

    def act_quant(x, block_size, scale_fmt, scale_dtype):
        calls.append("act_quant")
        codes, scales = act_quant_reference(x.cpu())
        return codes.view(torch.float8_e4m3fn), scales

    def fp8_gemm(quantized, scales, weight, scale, scale_dtype, block_size):
        calls.append(("fp8_gemm", quantized.view(torch.uint8).clone(), scales.view(torch.uint8).clone()))
        return torch.zeros(quantized.shape[0], weight.shape[0], dtype=torch.bfloat16)

    fake = types.ModuleType("resin_models_cuda.deepseek_v41.kernels")
    fake.act_quant, fake.fp8_gemm = act_quant, fp8_gemm
    monkeypatch.setitem(sys.modules, "resin_models_cuda.deepseek_v41.kernels", fake)
    if not hasattr(torch, "float8_e8m0fnu"):  # torch < 2.7 on a CPU dev box: the bytes are what is checked
        monkeypatch.setattr(torch, "float8_e8m0fnu", torch.uint8, raising=False)
    weight = torch.zeros(96, DIM)

    value = transition(lane_m, hc_inputs(3, seed=7), quant=True)[0]
    hopper.fp8_block32_linear(value, weight, None)
    assert [c if isinstance(c, str) else c[0] for c in calls] == ["fp8_gemm"]
    codes, scales = act_quant_reference(value.cpu())
    assert torch.equal(calls[0][1].cpu(), codes) and torch.equal(calls[0][2].cpu(), scales)

    calls.clear()
    plain = transition(lane_m, hc_inputs(3, seed=7), quant=False)[0]
    hopper.fp8_block32_linear(plain, weight, None)
    assert [c if isinstance(c, str) else c[0] for c in calls] == ["act_quant", "fp8_gemm"]


def test_hc_quant_is_off_by_default(lane_m, monkeypatch):
    monkeypatch.delenv("RESIN_KF_HC_QUANT", raising=False)
    lane_m.flag.cache_clear()
    try:
        assert lane_m.flags()["hc_quant"] is False
    finally:
        lane_m.flag.cache_clear()


# ----------------------------------------------------------------------------------------------------------------
# GPU: against the TileLang kernels the fusions replace.


@gpu_only
@pytest.mark.parametrize("rows", [1, 2, 4, 6, 12, 16, 17, 24, 64, 130])
def test_hc_quant_bytes_equal_tilelang_act_quant(lane_m, rows):
    from resin_models_cuda.deepseek_v41.kernels import act_quant

    value = transition(lane_m, hc_inputs(rows, seed=rows), quant=True)[0]
    codes, scales = lane_m.attached_block32(value)
    quantized, expected = act_quant(value.reshape(-1, DIM), 32, "ue8m0", torch.float8_e8m0fnu)
    assert torch.equal(codes, quantized.view(torch.uint8))
    assert torch.equal(scales, expected.view(torch.uint8))


@gpu_only
@pytest.mark.parametrize("rows", [1, 6, 16, 17, 64])
@pytest.mark.parametrize("width", [1792, 4608])  # Q-A+KV (N=1,792 on the checkpoint, lane_m_notes) and the shared W1|W3
def test_projection_output_bit_identical_with_hc_quant(lane_m, rows, width):
    from resin_models_cuda.deepseek_v41 import hopper

    g = torch.Generator(device=DEVICE).manual_seed(width + rows)
    weight = (torch.randn(width, DIM, generator=g, device=DEVICE) * 0.05).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 130, (width // 32, DIM // 32), generator=g, device=DEVICE, dtype=torch.uint8)
    scale = scale.view(torch.float8_e8m0fnu)
    inputs = hc_inputs(rows, seed=3 * rows)
    plain = hopper.fp8_block32_linear(transition(lane_m, inputs, quant=False)[0], weight, scale)
    fused = hopper.fp8_block32_linear(transition(lane_m, inputs, quant=True)[0], weight, scale)
    assert torch.equal(plain, fused)



# ----------------------------------------------------------------------------------------------------------------
# RESIN_KF_MOE_EPILOGUE


def moe_parts(rows, routed_dtype, seed=0):
    """Routed rows as the expert exchange returns them (FP32 partial sums, or already BF16) and BF16 shared rows."""
    from resin_models_cuda.deepseek_v41.hc import FfnParts

    g = torch.Generator().manual_seed(seed)
    routed = (torch.randn(rows, DIM, generator=g) * torch.exp2(torch.randn(rows, DIM, generator=g).round()))
    shared = (torch.randn(rows, DIM, generator=g) * 0.3).bfloat16()
    return FfnParts(routed.to(routed_dtype).to(DEVICE), shared.to(DEVICE))


def moe_forward_sum(parts):
    """MoE.forward's own epilogue: the exchange's cast to the hidden dtype, then `y += shared`."""
    y = parts.routed.to(torch.bfloat16)
    y += parts.shared
    return y


@triton.jit
def _moe_sum_probe(routed_ptr, shared_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    total = _moe_sum(tl.load(routed_ptr + offs, mask=mask, other=0.0), tl.load(shared_ptr + offs, mask=mask, other=0.0))
    tl.store(out_ptr + offs, total.to(tl.bfloat16), mask=mask)


def kernel_sum(parts):
    """_moe_sum alone over the parts. On the GPU this is torch's `y += shared` bit for bit (checked below); the
    Triton 3.1 interpreter rounds FP32 -> BF16 toward zero instead of to nearest even, so the CPU tests compare kernel
    A's summing against this, which isolates kernel A's addressing from the interpreter's rounding."""
    out = torch.empty(parts.shared.shape, dtype=torch.bfloat16, device=DEVICE)
    n = out.numel()
    _moe_sum_probe[(triton.cdiv(n, 1024),)](parts.routed.contiguous(), parts.shared.contiguous(), out, n, BLOCK=1024)
    return out


def reference_sum(parts):
    return kernel_sum(parts) if INTERPRET else moe_forward_sum(parts)


@pytest.mark.parametrize("routed_dtype", [torch.float32, torch.bfloat16])
def test_ffn_parts_total_is_moe_forward_sum(routed_dtype):
    parts = moe_parts(5, routed_dtype, seed=1)
    assert torch.equal(parts.total(), moe_forward_sum(parts))


@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.parametrize("routed_dtype", [torch.float32, torch.bfloat16])
def test_moe_epilogue_transition_bit_identical(lane_m, rows, routed_dtype):
    """Kernel A summing the parts gives exactly the transition of the summed output, every returned tensor."""
    inputs = hc_inputs(rows, seed=20 + rows)
    parts = moe_parts(rows, routed_dtype, seed=rows)
    plain = transition(lane_m, inputs, output=reference_sum(parts))
    fused = transition(lane_m, inputs, output=parts)
    for name, a, b in zip(("value", "residual", "pre", "post", "comb"), plain, fused, strict=True):
        assert torch.equal(a, b), name


def test_moe_epilogue_feeds_hc_quant_unchanged(lane_m):
    """Both lane KF flags at once: the attached cast is the one of the same value."""
    inputs = hc_inputs(3, seed=31)
    parts = moe_parts(3, torch.float32, seed=31)
    plain = transition(lane_m, inputs, output=reference_sum(parts), quant=True)[0]
    fused = transition(lane_m, inputs, output=parts, quant=True)[0]
    assert torch.equal(plain, fused)
    assert all(torch.equal(a, b) for a, b in zip(lane_m.attached_block32(plain), lane_m.attached_block32(fused)))


def test_materialize_sums_ffn_parts():
    from resin_models_cuda.deepseek_v41.hc import HCLazyPost, materialize

    parts = moe_parts(3, torch.float32, seed=4)
    residual, post, comb, pre, *_ = hc_inputs(3, seed=4)[1:]
    state = HCLazyPost(residual, pre, post, comb)
    assert torch.equal(materialize(parts, state), materialize(moe_forward_sum(parts), state))


def test_moe_forward_parts_total_equals_forward():
    """MoE.forward and MoE.forward_parts share routing, shared expert and stream handling; only the add moves."""
    try:
        from resin_models_cuda.deepseek_v41 import experts
    except ImportError as error:  # its kernels module needs TileLang, absent on a CPU dev box
        pytest.skip(f"experts needs the GPU stack: {error}")
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 64, generator=g).bfloat16().to(DEVICE)
    up = torch.randn(64, 64, generator=g).to(DEVICE)
    source = types.SimpleNamespace(
        dim=64,
        gate=lambda h, ids: (torch.ones(h.shape[0], 2, device=h.device), torch.zeros(h.shape[0], 2, device=h.device)),
        shared_experts=lambda h: (h.float() @ up).bfloat16(),
        decode_overlap_stream=None,
    )
    routed = lambda h, indices, weights: (h.float() * 3.3).bfloat16()  # noqa: E731
    moe = experts.MoE(source, routed)
    assert torch.equal(moe.forward_parts(x).total(), moe(x, None))


def test_moe_epilogue_is_off_by_default(lane_m, monkeypatch):
    monkeypatch.delenv("RESIN_KF_MOE_EPILOGUE", raising=False)
    lane_m.flag.cache_clear()
    try:
        assert lane_m.flags()["moe_epilogue"] is False
    finally:
        lane_m.flag.cache_clear()


@gpu_only
@pytest.mark.parametrize("rows", [1, 2, 6, 12, 16, 17, 64])
@pytest.mark.parametrize("routed_dtype", [torch.float32, torch.bfloat16])
def test_moe_epilogue_per_row_and_tiled_kernels(lane_m, rows, routed_dtype):
    """On the GPU rows <= HC_ROWS take the per-row kernel A, more rows the tiled one; both must sum like torch."""
    inputs = hc_inputs(rows, seed=40 + rows)
    parts = moe_parts(rows, routed_dtype, seed=rows)
    plain = transition(lane_m, inputs, output=moe_forward_sum(parts))
    fused = transition(lane_m, inputs, output=parts)
    for name, a, b in zip(("value", "residual", "pre", "post", "comb"), plain, fused, strict=True):
        assert torch.equal(a, b), name


@gpu_only
@pytest.mark.parametrize("routed_dtype", [torch.float32, torch.bfloat16])
def test_moe_sum_is_torch_add(routed_dtype):
    """_moe_sum rounds like MoE.forward's cast and `y += shared` on the GPU, over a wide range of magnitudes."""
    parts = moe_parts(4096, routed_dtype, seed=9)
    assert torch.equal(kernel_sum(parts), moe_forward_sum(parts))
