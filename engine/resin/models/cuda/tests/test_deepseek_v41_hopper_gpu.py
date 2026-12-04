"""sm90 (H200) numerical tests for the DeepSeek-V4.1 Hopper stand-ins, each against an independent torch reference
written from the checkpoint's inference/model.py + inference/kernel.py semantics.

Every test appends one JSON record (name, measured errors, tolerances, GPU) to $ARC_OPTEST_REPORT.
Tolerances are set from the arithmetic, never loosened to pass: BF16 outputs are compared with relative L2 error,
exact-integer paths (indices, packed bytes) are compared exactly.
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="sm90 stand-in tests run on Hopper",
)
DEVICE = torch.device("cuda", 0)
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def rel_l2(actual, expected):
    actual, expected = actual.float(), expected.float()
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-30))


def max_abs(actual, expected):
    return float((actual.float() - expected.float()).abs().max())


# ---------------------------------------------------------------- torch references for the cache/quant formats


def ref_act_quant(x, block=32):
    """Reference block-32 UE8M0 FP8 fake quantization (kernel.py act_quant, round_scale=True)."""
    shape = x.shape
    blocks = x.float().reshape(-1, shape[-1] // block, block)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape)


def lut(device):
    return torch.tensor(FP4 + [-v for v in FP4], device=device)


def ref_unpack_fp8_rows(rows_u8):
    values = rows_u8[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    exps = rows_u8[:, 512:528].long()
    return values * torch.exp2((exps - 127).float()).repeat_interleave(32, 1)


def ref_unpack_fp4_rows(rows_u8):
    raw = rows_u8[:, :256].long()
    values = torch.stack((lut(raw.device)[raw & 15], lut(raw.device)[(raw >> 4) & 15]), -1).flatten(1)
    scales = rows_u8[:, 256:288].contiguous().view(torch.float8_e4m3fn).float()
    return values * scales.repeat_interleave(16, 1)


def ref_rope(x, positions, freqs_cis, inverse=False):
    """inference/model.py apply_rotary_emb on the last 64 dims; x [rows, (heads,) dim]."""
    out = x.clone()
    tail = out[..., -64:].float()
    c = torch.view_as_complex(tail.unflatten(-1, (32, 2)).contiguous())
    f = freqs_cis[positions.long()]
    if inverse:
        f = f.conj()
    if x.ndim == 3:
        f = f[:, None]
    out[..., -64:] = torch.view_as_real(c * f).flatten(-2).to(x.dtype)
    return out


def freqs(seqlen=8192, dim=64, base=160000.0, factor=16, original=65536, fast=32, slow=1):
    from resin_models_cuda.deepseek_v41.primitives import precompute_freqs_cis

    return precompute_freqs_cis(dim, seqlen, original, base, factor, fast, slow).to(DEVICE)


# ---------------------------------------------------------------------------------------------- environment


def test_environment():
    import importlib

    revs = json.loads(os.environ.get("ARC_HOPPER_REVS", "{}"))
    available = {}
    for module in ("flash_mla_sm90", "deep_select", "deep_gemm", "flashinfer", "tilelang", "tile_kernels"):
        try:
            importlib.import_module(module)
            available[module] = True
        except Exception as error:  # noqa: BLE001
            available[module] = f"{type(error).__name__}: {error}"[:200]
    cap = torch.cuda.get_device_capability(0)
    record("environment", capability=list(cap), torch=torch.__version__, cuda=torch.version.cuda,
           available=available, revs=revs, total_gb=torch.cuda.get_device_properties(0).total_memory / 1e9)
    assert cap == (9, 0)


# ---------------------------------------------------------------------------------------------- K3 projections


@pytest.mark.parametrize("m", [1, 7, 256, 2048])
def test_fp8_block32_linear(m):
    """K3 stand-in: TileLang act_quant + block-32 fp8_gemm (the checkpoint kernels) on sm90."""
    from resin_models_cuda.deepseek_v41.hopper import dequantize_block32, fp8_block32_linear

    torch.manual_seed(m)
    n, k = 1280 + 512, 5120
    w = (torch.randn(n, k, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-12, -4, (n // 32, k // 32), device=DEVICE).float()).to(torch.float8_e8m0fnu)
    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    t = time.perf_counter()
    out = fp8_block32_linear(x, w, scale)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    ref = ref_act_quant(x) @ dequantize_block32(w, scale).float().T
    bf16_linear = x.float() @ dequantize_block32(w, scale).float().T
    err = rel_l2(out, ref)
    record("K3_fp8_block32_linear", m=m, n=n, k=k, rel_l2_vs_reference=err,
           rel_l2_vs_unquantized_bf16=rel_l2(out, bf16_linear), first_call_s=elapsed, tol=4e-3)
    assert err < 4e-3


def test_prepared_linear_merge_and_head():
    """Merged Q-A/KV projection through PreparedLinear on sm90, plus the BF16->FP32 vocab-head GEMM (DeepGEMM sm90)."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.hopper import dequantize_block32
    from resin_models_cuda.deepseek_v41.linear import Linear, PreparedLinear

    torch.manual_seed(0)
    with torch.device(DEVICE):
        a, b = Linear(5120, 1280), Linear(5120, 512)
        for lin in (a, b):
            lin.weight.data = (torch.randn_like(lin.weight, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
            lin.scale.data = torch.exp2(torch.randint(-12, -4, lin.scale.shape).float()).to(torch.float8_e8m0fnu)
        merged = PreparedLinear(a, b)
        x = torch.randn(64, 5120, dtype=torch.bfloat16)
        out = merged(x)
        ref = ref_act_quant(x) @ torch.cat((dequantize_block32(a.weight, a.scale),
                                            dequantize_block32(b.weight, b.scale))).float().T
        merged_err = rel_l2(out, ref)
        head_w = torch.randn(129280, 5120, dtype=torch.bfloat16) * 0.02
        head = PreparedLinear(SimpleNamespace(weight=head_w, scale=None), use_fp32_output=True)
        h = torch.randn(9, 5120, dtype=torch.bfloat16)
        logits = head(h)
        ref_logits = h.float() @ head_w.float().T
    head_err = max_abs(logits, ref_logits)
    record("K3_prepared_linear_merged_and_vocab_head", merged_rel_l2=merged_err, head_dtype=str(logits.dtype),
           head_max_abs=head_err, head_rel_l2=rel_l2(logits, ref_logits), tol_merged=4e-3, tol_head_abs=2e-3)
    assert merged_err < 4e-3 and logits.dtype == torch.float32 and head_err < 2e-3


def test_output_projection():
    """O-A stand-in: BF16-dequantized wo_a einsum after block-32 fake quantization (reference formulation)."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.hopper import HopperOutputProjection, dequantize_block32

    torch.manual_seed(1)
    groups, rank, width = 8, 1024, 4096
    w = (torch.randn(groups * rank, width, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-12, -4, (groups * rank // 32, width // 32), device=DEVICE).float()).to(
        torch.float8_e8m0fnu)
    proj = HopperOutputProjection(SimpleNamespace(weight=w, scale=scale), groups, rank)
    values = torch.randn(33, groups, width, device=DEVICE, dtype=torch.bfloat16)
    out = proj(values.clone())
    wo_a = dequantize_block32(w, scale).view(groups, rank, width).float()
    ref = torch.einsum("bgd,grd->bgr", ref_act_quant(values), wo_a)
    err = rel_l2(out, ref)
    record("K3_output_projection_wo_a", rel_l2=err, tol=4e-3)
    assert err < 4e-3


# Block-32 GEMM backends (ARC_HOPPER_FP8_GEMM) against an fp64 evaluation of the checkpoint recipe: activations cast
# per row and 32 K exactly as act_quant (scale 2^ceil(log2(max(amax, 1e-4) * fp32(1/448))), e4m3 round to nearest
# even), weights e4m3 x UE8M0 per 32 x 32 block, exact products and sums. A correct kernel differs from it by the BF16
# output rounding plus FP32 accumulation-order noise; its rel. L2 error may exceed the BF16 rounding's own by 5 %.
# Planted faults exceed it (test_block32_backend_negative_control, test_native_block32_negative_control): weight
# scales shifted by one block (~650x), activation scales rounded down (~130x), BF16-rounded K halves (~1.5x).
BLOCK32_RATIO = 1.05


def _block32_problem(m, n, k, groups=1, seed=0):
    """BF16 activations with per-channel spread, e4m3 weights (block amax ~384 of 448) and UE8M0 bytes spread over
    2^6 around a base that keeps outputs O(1)."""
    import math

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(m, groups, k, generator=gen, device=DEVICE)
    x = (x * torch.exp2(torch.rand(groups, k, generator=gen, device=DEVICE) * 4 - 2)).bfloat16()
    w = (torch.randn(groups, n, k, generator=gen, device=DEVICE) * 96).clamp(-448, 448).to(torch.float8_e4m3fn)
    base = round(math.log2(1.0 / (96.0 * math.sqrt(k * 12.2))))
    spread = torch.randint(-3, 4, (groups, (n + 31) // 32, k // 32), generator=gen, device=DEVICE)
    return x, w, (127 + base + spread).to(torch.uint8)


def _block32_exact(x, w, s):
    """fp64 out [m, groups, n] of the checkpoint recipe (see BLOCK32_RATIO)."""
    blocks = x.float().unflatten(-1, (-1, 32))
    mantissa, exponent = torch.frexp(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) * torch.tensor(
        1.0 / 448.0, dtype=torch.float32, device=x.device))
    scale = torch.ldexp(torch.ones_like(mantissa), torch.where(mantissa == 0.5, exponent - 1, exponent))
    q = ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).double() * scale.double()).flatten(-2)
    n = w.shape[1]
    ws = torch.exp2(s.double() - 127).repeat_interleave(32, 1)[:, :n].repeat_interleave(32, 2)
    return torch.einsum("mgk,gnk->mgn", q, w.double() * ws)


def _block32_errors(out, exact):
    out = out.double().reshape(exact.shape)
    rounding = rel_l2(exact.float().bfloat16().double(), exact)
    err = float((out - exact).norm() / exact.norm())
    return {"rel_l2_vs_exact": err, "bf16_rounding_rel_l2": rounding, "ratio": err / rounding,
            "max_abs": max_abs(out, exact), "finite": bool(torch.isfinite(out).all())}


def _block32_backend_required(backend):
    """native needs only Triton; sgl is required when the image ships the fork (resin_app's REVS name it)."""
    revs = json.loads(os.environ.get("ARC_HOPPER_REVS", "{}"))
    return backend != "sgl" or "sgl_deep_gemm" in revs


def _block32_backend_or_skip(backend):
    """Select `backend` for the projections a test prepares; fail when this image must run it and cannot, skip
    when it does not ship it or refuses it (hopper.fp8_gemm_refusal; test_sgl_fork_guard_on_this_image checks the
    refusal itself)."""
    from resin_models_cuda.deepseek_v41 import hopper

    refusal = hopper.fp8_gemm_refusal(backend)
    if refusal:
        record(f"K3_backend_{backend}", available=False, refused=refusal)
        pytest.skip(f"block-32 GEMM backend {backend} is refused in this image: {refusal}")
    if backend != "tilelang" and not hopper.fp8_gemm_available(backend):
        record(f"K3_backend_{backend}", available=False, required=_block32_backend_required(backend))
        if _block32_backend_required(backend):
            pytest.fail(f"block-32 GEMM backend {backend} cannot run in an image that ships it")
        pytest.skip(f"block-32 GEMM backend {backend} is not in this image")
    hopper.set_fp8_gemm_agreed(backend)


@pytest.fixture
def agreed_reset():
    from resin_models_cuda.deepseek_v41 import hopper

    yield
    hopper.set_fp8_gemm_agreed(None)


def _block32_linears(w, s, widths):
    """Checkpoint Linear modules holding row slices of w / s (32-row aligned), as the runner loads them."""
    from resin_models_cuda.deepseek_v41.linear import Linear

    linears, start = [], 0
    for width in widths:
        with torch.device(DEVICE):
            lin = Linear(w.shape[-1], width)
        lin.weight.data = w[0, start:start + width].clone()
        lin.scale.data = s[0, start // 32:(start + width + 31) // 32].clone().view(torch.float8_e8m0fnu)
        linears.append(lin)
        start += width
    return linears


@pytest.mark.parametrize("backend", ["tilelang", "sgl", "native"])
@pytest.mark.parametrize("m,widths,k", [(1, (1280, 512), 5120), (6, (32768,), 1280), (48, (5120,), 2304),
                                        (130, (2304, 2304), 5120), (2048, (1280, 512), 5120), (7, (320,), 512),
                                        (5, (320,), 544), (0, (1280, 512), 5120)])
def test_block32_gemm_backend(backend, m, widths, k, agreed_reset):
    """Block-32 projections through the engine's call path on each backend: checkpoint Linear modules lowered by
    PreparedLinear (merged when there are two parts, as Q-A + KV and shared w1 | w3 are), called on a strided input
    view (Q-B reads a column slice), against the fp64 checkpoint recipe. K = 544 is a multiple of 32 but not of 128;
    M = 0 returns an empty output."""
    from resin_models_cuda.deepseek_v41.linear import PreparedLinear

    _block32_backend_or_skip(backend)
    n = sum(widths)
    x, w, s = _block32_problem(m, n, k, seed=m + n)
    prepared = PreparedLinear(*_block32_linears(w, s, widths))
    wide = torch.zeros(m, k + 512, dtype=torch.bfloat16, device=DEVICE)
    wide[:, :k] = x[:, 0]
    out = prepared(wide[:, :k])
    torch.cuda.synchronize()
    projection = type(prepared._block32).__name__
    if m == 0:
        record(f"K3_block32_gemm_{backend}", m=m, n=n, k=k, shape=list(out.shape), projection=projection)
        assert out.shape == (0, n)
        return
    errors = _block32_errors(out, _block32_exact(x, w, s))
    record(f"K3_block32_gemm_{backend}", m=m, n=n, k=k, parts=len(widths), **errors, projection=projection,
           tol_ratio=BLOCK32_RATIO)
    assert out.shape == (m, n) and errors["finite"] and errors["ratio"] < BLOCK32_RATIO
    expected = {"tilelang": "partial", "sgl": "SglBlock32Gemm", "native": "Fp8Block32Gemm"}[backend]
    assert projection == expected


@pytest.mark.parametrize("backend", ["tilelang", "sgl", "native"])
def test_block32_backend_negative_control(backend, agreed_reset):
    """The same call path with the weight scales shifted by one 32-row block must fail the check on every backend."""
    from resin_models_cuda.deepseek_v41.linear import PreparedLinear

    _block32_backend_or_skip(backend)
    x, w, s = _block32_problem(6, 1792, 5120, seed=21)
    prepared = PreparedLinear(*_block32_linears(w, s.roll(1, dims=1), (1280, 512)))
    errors = _block32_errors(prepared(x[:, 0]), _block32_exact(x, w, s))
    record(f"K3_block32_negative_control_{backend}", planted="rolled_weight_scales", **errors,
           must_exceed=BLOCK32_RATIO)
    assert errors["ratio"] > BLOCK32_RATIO


def test_sgl_fork_guard_on_this_image(monkeypatch, agreed_reset):
    """The fork guard on this image's own DeepGEMM builds: when the fork's host library and the engine's DeepGEMM
    share GNU_UNIQUE runtime symbols, selecting sgl is refused (status -1, so the agreement raises on every rank) and
    the fork is never imported; otherwise sgl is selectable and runs."""
    import sys

    from resin_models_cuda.deepseek_v41 import hopper
    from resin_models_cuda.deepseek_v41.sm90 import sgl_block32_gemm

    if not _block32_backend_required("sgl"):
        pytest.skip("this image does not ship the sgl-project DeepGEMM fork")
    refusal = sgl_block32_gemm.shared_state_with_upstream()
    monkeypatch.setenv("ARC_HOPPER_FP8_GEMM", "sgl")
    selected, status = hopper.fp8_gemm_local()
    record("K3_sgl_fork_guard", refusal=refusal, status=status,
           fork_imported=sgl_block32_gemm.MODULE in sys.modules)
    if refusal:
        assert "GNU_UNIQUE" in refusal and (selected, status) == ("sgl", -1)
        assert sgl_block32_gemm.MODULE not in sys.modules
        with pytest.raises(RuntimeError, match="GNU_UNIQUE"):
            sgl_block32_gemm.library()
        with pytest.raises(RuntimeError, match="refused"):
            hopper.fp8_gemm_backend()
    else:
        assert (selected, status) == ("sgl", 1)


def test_sgl_deep_gemm_beside_upstream(agreed_reset):
    """The sgl-project fork loads as `sgl_deep_gemm` next to the engine's upstream `deep_gemm`, and both run in one
    process: an upstream BF16 GEMM and an sgl block-32 projection, each against torch."""
    import deep_gemm

    from resin_models_cuda.deepseek_v41.sm90 import sgl_block32_gemm

    _block32_backend_or_skip("sgl")
    fork = sgl_block32_gemm.library()
    a = torch.randn(4, 256, device=DEVICE).bfloat16()
    b = torch.randn(128, 256, device=DEVICE).bfloat16()
    d = torch.empty(4, 128, device=DEVICE, dtype=torch.bfloat16)
    deep_gemm.bf16_gemm_nt(a, b, d)
    upstream_err = rel_l2(d, a.float() @ b.float().T)
    x, w, s = _block32_problem(6, 1792, 5120, seed=5)
    out = sgl_block32_gemm.SglBlock32Gemm(w[0], s[0].view(torch.float8_e8m0fnu))(x[:, 0])
    errors = _block32_errors(out, _block32_exact(x, w, s))
    record("K3_sgl_beside_upstream", upstream_file=deep_gemm.__file__, fork_file=fork.__file__,
           upstream_bf16_rel_l2=upstream_err, **errors)
    assert fork is not deep_gemm and "sgl_deep_gemm" in fork.__file__ and "sgl_deep_gemm" not in deep_gemm.__file__
    assert upstream_err < 1e-2 and errors["ratio"] < BLOCK32_RATIO


@pytest.mark.parametrize("backend", ["tilelang", "native"])
@pytest.mark.parametrize("m", [1, 6, 33, 384])
def test_block32_output_projection(backend, m, agreed_reset):
    """Grouped O-A as the runner prepares it (hopper.output_projection: the BF16 wo_a bmm for tilelang and sgl, one
    FP8 launch over the 8 groups for native) and consumes it (finish_output flattens the groups), vs the fp64
    checkpoint recipe. The native path leaves the attention output it reads unmodified."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.hopper import output_projection

    _block32_backend_or_skip(backend)
    groups, rank, width = 8, 1024, 4096
    x, w, s = _block32_problem(m, rank, width, groups=groups, seed=m)
    source = SimpleNamespace(weight=w.reshape(groups * rank, width),
                             scale=s.reshape(groups * rank // 32, width // 32).view(torch.float8_e8m0fnu))
    proj = output_projection(source, groups, rank)
    attention_out = x.reshape(m, 64, 512).clone()
    out = proj(attention_out).flatten(1)
    errors = _block32_errors(out, _block32_exact(x, w, s).flatten(1))
    unchanged = bool(torch.equal(x.reshape(m, 64, 512), attention_out))
    record(f"K3_block32_output_projection_{backend}", m=m, **errors, module=type(proj).__name__,
           input_unchanged=unchanged, tol_ratio=BLOCK32_RATIO)
    assert errors["finite"] and errors["ratio"] < BLOCK32_RATIO
    assert unchanged or backend != "native"


def test_native_block32_prepared_and_graph(agreed_reset):
    """Native backend through PreparedLinear (merged Q-A + KV), split-K determinism (two calls bit-identical) and a
    CUDA graph replayed on new inputs (the split-K arrival counters re-arm)."""
    from resin_models_cuda.deepseek_v41.linear import PreparedLinear

    _block32_backend_or_skip("native")
    x, w, s = _block32_problem(6, 1792, 5120, seed=3)
    merged = PreparedLinear(*_block32_linears(w, s, (1280, 512)))
    first, second = merged(x[:, 0]), merged(x[:, 0])
    errors = _block32_errors(first, _block32_exact(x, w, s))
    static = x[:, 0].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        merged(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = merged(static)
    x2, _, _ = _block32_problem(6, 1792, 5120, seed=4)
    static.copy_(x2[:, 0])
    graph.replay()
    torch.cuda.synchronize()
    replay_equal = bool(torch.equal(captured, merged(x2[:, 0])))
    repeat_equal = bool(torch.equal(first, second))
    record("K3_native_prepared_merged_graph", **errors, repeat_equal=repeat_equal, graph_replay_equal=replay_equal,
           tol_ratio=BLOCK32_RATIO)
    assert errors["ratio"] < BLOCK32_RATIO and repeat_equal and replay_equal


@pytest.mark.parametrize("m,n,k,groups", [(6, 300, 544, 1), (40, 320, 544, 1), (300, 320, 544, 1), (300, 300, 544, 1),
                                          (300, 1792, 5120, 1), (100, 1024, 4096, 8), (24, 22016, 544, 1),
                                          (48, 22016, 1024, 1)])
def test_native_block32_planner(m, n, k, groups):
    """The kernel with its own plan() at decode and prefill row counts, including K = 544 (a multiple of 32 but not of
    64) and N = 300 (a partial last scale block) on the many-rows path, and N = 22016 (1.3 waves of 128-row tiles on
    H200: the stream-K branch, with one and two FP8 dots per iteration), against the fp64 checkpoint recipe."""
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm, plan

    x, w, s = _block32_problem(m, n, k, groups=groups, seed=m + n + k)
    gemm = Fp8Block32Gemm(w, s)
    out = gemm(x)
    errors = _block32_errors(out, _block32_exact(x, w, s))
    record("K3_native_planner", m=m, n=n, k=k, groups=groups, config=list(plan(m, n, k, groups, gemm.num_sms)),
           **errors, tol_ratio=BLOCK32_RATIO)
    assert errors["finite"] and errors["ratio"] < BLOCK32_RATIO


@pytest.mark.parametrize("m", [6, 300])
def test_native_block32_planner_negative_control(m):
    """Planted on the planner's own paths: weight scales shifted by one 32-K block (the last K block's scale moved to
    the first) must fail the check, and a config whose K step does not divide K must be refused, not run past K."""
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm, plan

    x, w, s = _block32_problem(m, 320, 544, seed=m)
    out = Fp8Block32Gemm(w, s.roll(1, dims=2))(x)
    errors = _block32_errors(out, _block32_exact(x, w, s))
    record("K3_native_planner_negative_control", m=m, planted="k_rolled_weight_scales", **errors,
           must_exceed=BLOCK32_RATIO)
    assert errors["ratio"] > BLOCK32_RATIO
    gemm = Fp8Block32Gemm(w, s)
    small = plan(6, 320, 544, 1, gemm.num_sms)
    with pytest.raises(ValueError, match="does not split"):
        gemm(x[:6], config=small._replace(ksub=2, splits=1))
    with pytest.raises(ValueError, match="does not split"):
        gemm(x[:6], config=small._replace(ksub=2, splits=1, streamk=1))


@pytest.mark.parametrize("family", ["fp8_splitk", "fp8_streamk", "bf16_splitk", "bf16_streamk", "dequant"])
@pytest.mark.parametrize("m,n,k,groups", [(6, 1792, 5120, 1), (13, 320, 544, 1), (6, 1024, 4096, 8)])
def test_native_block32_configs(family, m, n, k, groups):
    """Every work split and MMA form of the native kernel (the tuner picks among them per shape) against the fp64
    checkpoint recipe, deterministic over two calls; K = 544 is a multiple of 32 but not of 128."""
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm, plan

    x, w, s = _block32_problem(m, n, k, groups=groups, seed=m + k)
    gemm = Fp8Block32Gemm(w, s)
    base = plan(m, n, k, groups, gemm.num_sms)._replace(block_n=64, ksub=1)
    config = {
        "fp8_splitk": base._replace(splits=k // 256 if k % 256 == 0 else 1),
        "fp8_streamk": base._replace(splits=1, streamk=2),
        "bf16_splitk": base._replace(splits=2 if k % 64 == 0 else 1, bf16=True),
        "bf16_streamk": base._replace(splits=1, streamk=1, bf16=True),
        "dequant": base._replace(block_n=128, block_m=128, splits=1, num_warps=8, num_stages=3, dequant=True),
    }[family]
    first, second = gemm(x, config=config), gemm(x, config=config)
    errors = _block32_errors(first, _block32_exact(x, w, s))
    repeat_equal = bool(torch.equal(first, second))
    record("K3_native_config", family=family, m=m, n=n, k=k, groups=groups, config=list(config), **errors,
           repeat_equal=repeat_equal, tol_ratio=BLOCK32_RATIO)
    assert errors["finite"] and errors["ratio"] < BLOCK32_RATIO and repeat_equal


@pytest.mark.parametrize("planted", ["rolled_weight_scales", "activation_scale_floor", "bf16_split_partials"])
def test_native_block32_negative_control(planted):
    """The check above must reject planted faults: weight scales shifted by one 32-row block, activation scales
    rounded down instead of up (2^floor(log2(amax / 448)): the block maximum saturates at 448), and two K halves each
    rounded to BF16 before they are added."""
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

    x, w, s = _block32_problem(6, 1792, 5120, seed=11)
    if planted == "rolled_weight_scales":
        out = Fp8Block32Gemm(w, s.roll(1, dims=1))(x)
    elif planted == "activation_scale_floor":
        blocks = x.float().unflatten(-1, (-1, 32))
        scale = torch.exp2(torch.floor(torch.log2(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)))
        values = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
        out = Fp8Block32Gemm(w, s)(values, scale[..., 0])
    else:
        low = Fp8Block32Gemm(w[..., :2560].contiguous(), s[..., :80].contiguous())
        high = Fp8Block32Gemm(w[..., 2560:].contiguous(), s[..., 80:].contiguous())
        out = low(x[..., :2560].contiguous()) + high(x[..., 2560:].contiguous())
    errors = _block32_errors(out, _block32_exact(x, w, s))
    record("K3_native_negative_control", planted=planted, **errors, must_exceed=BLOCK32_RATIO)
    assert errors["ratio"] > BLOCK32_RATIO


# ---------------------------------------------------------------------------------------------- caches + attention


def _paged_cache(pages, tokens, row_bytes):
    return torch.zeros(pages, tokens, 1, row_bytes, dtype=torch.uint8, device=DEVICE)


def _fill_cache(cache, values, fp4):
    from resin_models_cuda.deepseek_v41.attention import pack_kv

    rows = pack_kv(values, fp4=fp4)
    cache.view(-1, cache.shape[-1])[: rows.shape[0]] = rows
    return rows


def test_pack_unpack_kv():
    """Native V4.1 cache rows: TileLang pack (528 B FP8/UE8M0-32, 288 B FP4/E4M3-16) and unpack_kv gather."""
    from resin_models_cuda.deepseek_v41.kernels import unpack_kv

    torch.manual_seed(2)
    out = {}
    for fp4, width in ((False, 528), (True, 288)):
        cache = _paged_cache(8, 128, width)
        values = torch.randn(8 * 128, 512, device=DEVICE, dtype=torch.bfloat16)
        rows = _fill_cache(cache, values, fp4)
        idx = torch.randint(-1, 8 * 128, (500,), device=DEVICE, dtype=torch.int32)
        got = unpack_kv(cache, idx)
        deq = (ref_unpack_fp4_rows if fp4 else ref_unpack_fp8_rows)(rows)
        expected = torch.where(idx[:, None] >= 0, deq[idx.clamp_min(0).long()], 0)
        exact = float((got.float() - expected.bfloat16().float()).abs().max())
        quant_err = rel_l2(deq, values)
        out["fp4" if fp4 else "fp8"] = {"unpack_max_abs_vs_torch": exact, "quantization_rel_l2": quant_err}
        assert exact == 0.0
    record("cache_pack_unpack", **out)


def test_store_attention_kv():
    """DeepInfer fused norm/RoPE/quant/paged-store (TileLang) on sm90 vs reference kv_norm -> rope -> act_quant."""
    from types import SimpleNamespace

    from resin.backend.layers import RMSNorm
    from resin_models_cuda.deepseek_v41.attention import _cos_sin, store_attention_kv

    torch.manual_seed(3)
    f = freqs()
    attn = SimpleNamespace(head_dim=512, rope_head_dim=64, cos_sin=_cos_sin(f),
                           kv_norm=RMSNorm(512, 1e-20).to(DEVICE))
    attn.kv_norm.weight.data = (torch.rand(512, device=DEVICE) + 0.5).bfloat16()
    cache = _paged_cache(4, 128, 528)
    kv = torch.randn(300, 512, device=DEVICE, dtype=torch.bfloat16)
    pos = torch.randint(0, 8000, (300,), device=DEVICE)
    slots = torch.randperm(512, device=DEVICE)[:300].int()
    store_attention_kv(attn, kv, pos, cache, slots)
    norm = attn.kv_norm(kv)
    ref = ref_act_quant(ref_rope(norm, pos, f).float())
    got = ref_unpack_fp8_rows(cache.view(-1, 528)[slots.long()])
    err = rel_l2(got, ref)
    mismatch = float((got != ref).float().mean())
    record("store_attention_kv_fp8", rel_l2=err, element_mismatch_fraction=mismatch, tol=1e-2)
    assert err < 1e-2


@pytest.mark.parametrize("topk", [128, 640])
def test_flash_mla_sparse_sm90(topk):
    """FlashMLA 15f13e5 sm90 sparse prefill kernel (attention sink, d_qk 512, h 64) vs the reference sparse_attn."""
    from resin_models_cuda.deepseek_v41.hopper import _flash_mla_sm90, _sparse_attention, sparse_attention_reference

    assert _flash_mla_sm90() is not None, "flash_mla_sm90 failed to import"
    torch.manual_seed(topk)
    rows, n = 96, 5000
    q = torch.randn(rows, 64, 512, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(n, 512, device=DEVICE, dtype=torch.bfloat16)
    idx = torch.randint(0, n, (rows, topk), device=DEVICE, dtype=torch.int32)
    idx[torch.rand(rows, topk, device=DEVICE) < 0.2] = -1
    idx[0] = -1  # a query with no visible key
    sink = torch.randn(64, device=DEVICE)
    scale = 512 ** -0.5
    out = _sparse_attention(q, kv, sink, idx, scale)
    ref = sparse_attention_reference(q, kv, sink, idx, scale)
    err = rel_l2(out[1:], ref[1:])
    record("K1_flashmla_sm90_sparse", topk=topk, rel_l2=err, empty_row_max_abs=float(out[0].abs().max()), tol=8e-3)
    assert err < 8e-3 and float(out[0].abs().max()) == 0.0


@pytest.mark.parametrize("prefill", [False, True])
def test_hopper_attention(prefill):
    """K1 stand-in end to end: Q-RoPE, native-cache gather (window FP8 + compressed FP4), sparse attention with sink,
    inverse O-RoPE, grouped output layout; vs reference math on dequantized rows."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.hopper import hopper_fused_attention, sparse_attention_reference

    torch.manual_seed(5 + prefill)
    f = freqs()
    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=_cos_sin(f),
                           attn_sink=torch.randn(64, device=DEVICE), softmax_scale=512 ** -0.5)
    window, compressed = _paged_cache(16, 128, 528), _paged_cache(16, 64, 288)
    w_rows = _fill_cache(window, torch.randn(16 * 128, 512, device=DEVICE, dtype=torch.bfloat16), False)
    c_rows = _fill_cache(compressed, torch.randn(16 * 64, 512, device=DEVICE, dtype=torch.bfloat16), True)
    batch, queries = 3, 4
    rows = batch * queries
    q = torch.randn(batch, queries, 64 * 512, device=DEVICE, dtype=torch.bfloat16)
    pos = torch.randint(100, 8000, (batch, queries), device=DEVICE)
    win_idx = torch.randint(0, 16 * 128, (batch, queries, 128), device=DEVICE, dtype=torch.int32)
    win_idx[..., :20] = -1
    ext_idx = torch.randint(0, 16 * 64, (batch, queries, 512), device=DEVICE, dtype=torch.int32)
    ext_idx[..., 400:] = -1
    deq_w, deq_c = ref_unpack_fp8_rows(w_rows).bfloat16(), ref_unpack_fp4_rows(c_rows).bfloat16()
    if prefill:
        values = torch.cat((deq_w, deq_c))
        idx = torch.cat((win_idx, torch.where(ext_idx >= 0, ext_idx + deq_w.shape[0], -1)), -1)
        (out,) = hopper_fused_attention(attn, q, pos, values[:, None], idx, prefill=True)
    else:
        (out,) = hopper_fused_attention(attn, q, pos, window, win_idx, extra_cache=compressed,
                                        extra_indices=ext_idx)
    qr = ref_rope(q.reshape(rows, 64, 512), pos.flatten(), f)
    kv = torch.cat((deq_w, deq_c))
    idx = torch.cat((win_idx, torch.where(ext_idx >= 0, ext_idx + deq_w.shape[0], -1)), -1).reshape(rows, -1)
    ref = sparse_attention_reference(qr, kv, attn.attn_sink, idx, attn.softmax_scale)
    ref = ref_rope(ref, pos.flatten(), f, inverse=True).reshape(rows, 8, 8 * 512)
    err = rel_l2(out, ref)
    record("K1_hopper_attention", mode="prefill" if prefill else "decode", rel_l2=err, tol=1e-2)
    assert err < 1e-2


def _strided_cache(pages, tokens, row_bytes, page_stride, offset):
    storage = torch.zeros(pages * page_stride + offset, dtype=torch.uint8, device=DEVICE)
    return storage.as_strided((pages, tokens, 1, row_bytes), (page_stride, row_bytes, row_bytes, 1), offset)


def _fill_strided(cache, values, fp4):
    """_fill_cache for page-strided views (pages farther apart than one page, as in Resin's slab pool)."""
    from resin_models_cuda.deepseek_v41.attention import pack_kv

    rows = pack_kv(values, fp4=fp4)
    cache.copy_(rows.view(cache.shape))
    return rows


@pytest.mark.parametrize("mode", ["verify_fp4", "draft_fp8", "swa_only", "prefill_rows"])
def test_k1_native_attention(mode):
    """Lane K's K1 kernel (sm90/k1_sparse_mla.py) through hopper_fused_attention on native, page-strided cache rows:
    Q-RoPE + sparse attention with sink + inverse RoPE fused, against the checkpoint reference math, the stage-1
    stand-in, and its own CUDA-graph replay (bit-identical)."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.hopper import (
        _k1_kernel,
        hopper_fused_attention,
        native_sparse_attention,
        sparse_attention_reference,
    )

    if _k1_kernel() is None:
        pytest.skip("no K1 kernel module (resin_models_cuda/deepseek_v41/sm90/k1_sparse_mla.py)")
    torch.manual_seed(31)
    f = freqs()
    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=_cos_sin(f),
                           attn_sink=torch.randn(64, device=DEVICE) * 2, softmax_scale=512 ** -0.5)
    window = _strided_cache(24, 128, 528, 128 * 528 * 3, 128 * 528)
    w_rows = _fill_strided(window, torch.randn(24 * 128, 512, device=DEVICE, dtype=torch.bfloat16), False)
    if mode == "draft_fp8":
        extra = _strided_cache(8, 8, 528, 8 * 528, 0)
        e_rows = _fill_strided(extra, torch.randn(64, 512, device=DEVICE, dtype=torch.bfloat16), False)
        width = 8
    else:
        extra = _strided_cache(24, 64, 288, 202752, 64 * 288)
        e_rows = _fill_strided(extra, torch.randn(24 * 64, 512, device=DEVICE, dtype=torch.bfloat16), True)
        width = 512
    batch, queries = (1, 160) if mode == "prefill_rows" else (5, 6)
    rows = batch * queries
    q = torch.randn(batch, queries, 64 * 512, device=DEVICE, dtype=torch.bfloat16)
    pos = torch.randint(100, 8000, (batch, queries), device=DEVICE)
    win_idx = torch.randint(0, 24 * 128, (batch, queries, 128), device=DEVICE, dtype=torch.int32)
    win_idx[..., :17] = -1
    win_idx[0, 0] = -1                                   # one row with no window key
    ext_idx = torch.randint(0, e_rows.shape[0], (batch, queries, width), device=DEVICE, dtype=torch.int32)
    ext_idx[..., width * 3 // 4:] = -1
    ext_idx[0, 0] = -1                                   # ... and no extra key: output must be 0
    if mode == "swa_only":
        extra_cache = extra_idx = None
    else:
        extra_cache, extra_idx = extra, ext_idx
    (out,) = hopper_fused_attention(attn, q, pos, window, win_idx, extra_cache=extra_cache, extra_indices=extra_idx)
    # reference on dequantized rows
    deq_w = ref_unpack_fp8_rows(w_rows).bfloat16()
    kv, idx = deq_w, win_idx.reshape(rows, -1)
    if extra_cache is not None:
        deq_e = (ref_unpack_fp8_rows(e_rows) if mode == "draft_fp8" else ref_unpack_fp4_rows(e_rows)).bfloat16()
        kv = torch.cat((deq_w, deq_e))
        idx = torch.cat((idx, torch.where(ext_idx >= 0, ext_idx + deq_w.shape[0], -1).reshape(rows, -1)), -1)
    qr = ref_rope(q.reshape(rows, 64, 512), pos.flatten(), f)
    ref = sparse_attention_reference(qr, kv, attn.attn_sink, idx, attn.softmax_scale)
    ref = ref_rope(ref, pos.flatten(), f, inverse=True).reshape(rows, 8, 8 * 512)
    err = rel_l2(out, ref)
    empty_max = float(out[0].abs().max())
    # stage-1 stand-in on the same inputs (per-row BF16 gather + FlashMLA sm90)
    import resin_models_cuda.deepseek_v41.hopper as H

    kernel = H._k1_kernel
    H._k1_kernel = lambda: None
    try:
        (standin,) = hopper_fused_attention(attn, q, pos, window, win_idx, extra_cache=extra_cache,
                                            extra_indices=extra_idx)
    finally:
        H._k1_kernel = kernel
    standin_err = rel_l2(standin, ref)
    # CUDA graph replay must equal eager bit for bit
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        native_sparse_attention(attn, q, pos, window, win_idx, extra_cache=extra_cache, extra_indices=extra_idx)
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        (captured,) = native_sparse_attention(attn, q, pos, window, win_idx, extra_cache=extra_cache,
                                              extra_indices=extra_idx)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    graph_equal = bool(torch.equal(captured, out))
    record("K1_native_attention", mode=mode, rows=rows, rel_l2=err, standin_rel_l2=standin_err,
           empty_row_max_abs=empty_max, graph_equal=graph_equal, tol=1e-2)
    assert err < 1e-2 and err <= standin_err * 1.15 and empty_max == 0.0 and graph_equal


def test_k1_native_rows_flag_out_of_range_indices_and_keep_the_cuda_context():
    """K1 prefill row translation (attention._native_rows) on the GPU: an index past its table, or below -1, is
    clamped and flags its layer's table instead of tripping a device-side assert, without a host sync. After the
    stream's next sync, NativeRowOverflow.check() raises naming the layer and table, and the context still works."""
    from resin_models_cuda.deepseek_v41.attention import NativeRowOverflow, _native_rows

    with torch.device(DEVICE):
        overflow = NativeRowOverflow(3)
    table = torch.arange(1000, 1016, device=DEVICE)[None]
    indices = torch.tensor([[[-1, 0, 15, 16, 10**6, -2]]], device=DEVICE)
    overflow.reset()
    torch.cuda.set_sync_debug_mode("error")
    try:
        rows = _native_rows(table, indices.int(), overflow.flags[1, 1])
        in_range = _native_rows(table, indices.clamp(-1, 15), overflow.flags[2, 1])
        empty = _native_rows(table[:, :0], indices[..., :2], overflow.flags[0, 0])
        overflow.stage()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert rows.tolist() == [[[-1, 1000, 1015, 1015, 1015, -1]]]
    assert in_range.tolist() == [[[-1, 1000, 1015, 1015, 1015, -1]]]
    assert empty.tolist() == [[[-1, -1]]]
    with pytest.raises(RuntimeError, match=r"\(layer 0 window, layer 1 compressed\);"):
        overflow.check()
    # No device-side assert happened: the context still runs and synchronizes work.
    probe = torch.arange(4, device=DEVICE) * 2
    torch.cuda.synchronize()
    record("K1_native_rows_overflow", flagged=overflow.flags.nonzero().tolist())
    assert probe.tolist() == [0, 2, 4, 6]


@pytest.mark.parametrize(
    "size,low,high,dtype",
    [
        (8192, -1, 8192, torch.int32),  # In range: a 2,048-token chunk's C1 rows.
        (8192, -3, 8195, torch.int32),  # Below -1 and past the end.
        (2175, -1, 2175, torch.int64),  # Window rows.
        (1, -2, 3, torch.int64),  # A one-row table: its first row is also its last.
        (0, -1, 0, torch.int64),  # An empty table, every index -1.
        (0, -1, 2, torch.int64),  # An empty table with other indices.
    ],
)
@pytest.mark.parametrize("table_dtype", [torch.int32, torch.int64])
def test_k1_native_rows_one_launch_matches_the_torch_path(
    size, low, high, dtype, table_dtype
):
    """hopper.native_rows, attention._native_rows' single Triton launch on the GPU, against its torch path on the
    CPU: the same int32 rows and flag, also for strided indices. The flag is never cleared by a later call."""
    from resin_models_cuda.deepseek_v41.attention import _native_rows
    from resin_models_cuda.deepseek_v41.hopper import native_rows

    generator = torch.Generator(device=DEVICE).manual_seed(size + low)
    table = torch.randint(
        0, 1 << 30, (1, size), generator=generator, device=DEVICE, dtype=table_dtype
    )
    # [1, 2048, 512] strided indices, as compaction's index_select can leave them.
    indices = torch.randint(
        low, high, (1, 2048, 1024), generator=generator, device=DEVICE, dtype=dtype
    )[..., ::2]
    flags = torch.zeros(2, dtype=torch.bool, device=DEVICE)
    rows = native_rows(table, indices, flags[1])
    expected_flag = torch.zeros((), dtype=torch.bool)
    expected = _native_rows(table.cpu(), indices.cpu(), expected_flag)
    flagged = flags.tolist()
    native_rows(table, torch.full_like(indices, -1), flags[1])
    record(
        "K1_native_rows_one_launch",
        size=size,
        low=low,
        high=high,
        table_dtype=str(table_dtype),
        flagged=flagged,
    )
    assert rows.dtype == torch.int32 and torch.equal(rows.cpu(), expected)
    assert flagged == [False, bool(expected_flag)] and flags.tolist() == flagged


def test_index_q_rope_checkpoint_rounding():
    """The indexer query's RoPE (hopper_paged_index) is bit-identical to the checkpoint's apply_rotary_emb (a CUDA
    complex64 multiply: fused multiply-adds); the default two-product form is not, and its few-ulp differences flip
    FP4 codes of the index query, hence index top-k members (the K2 fidelity fix)."""
    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.hopper import rope_tail

    torch.manual_seed(37)
    f = freqs(seqlen=131072)
    rows, heads = 4096, 32
    q = (torch.randn(rows, heads, 128, device=DEVICE) * torch.exp2(torch.randint(-4, 5, (rows, heads, 1),
                                                                                 device=DEVICE).float())).bfloat16()
    pos = torch.randint(0, 131072, (rows,), device=DEVICE)
    checkpoint = q.clone()
    tail = torch.view_as_complex(checkpoint[..., -64:].float().unflatten(-1, (-1, 2)).contiguous())
    checkpoint[..., -64:] = torch.view_as_real(tail * f[pos][:, None]).flatten(-2).to(torch.bfloat16)
    fused = rope_tail(q.clone(), pos, _cos_sin(f), checkpoint_rounding=True)
    plain = rope_tail(q.clone(), pos, _cos_sin(f))
    mismatch_fused = float((fused != checkpoint).float().mean())
    mismatch_plain = float((plain != checkpoint).float().mean())
    record("index_q_rope_checkpoint_rounding", values=checkpoint[..., -64:].numel(),
           mismatch_fraction_fused=mismatch_fused, mismatch_fraction_unfused=mismatch_plain)
    assert torch.equal(fused, checkpoint)


# ---------------------------------------------------------------------------------------------- K2 indexer


def _index_cache(pages, tokens):
    cache = _paged_cache(pages, tokens, 68)
    flat = cache.view(pages, tokens * 68)
    flat[:, : tokens * 64] = torch.randint(0, 256, (pages, tokens * 64), device=DEVICE, dtype=torch.uint8)
    flat[:, tokens * 64:] = torch.randint(118, 128, (pages, tokens * 4), device=DEVICE, dtype=torch.uint8)
    return cache


@pytest.mark.parametrize("tokens", [64, 128])
def test_fp4_paged_mqa_logits(tokens):
    """K2 stand-in: Triton FP4 paged MQA logits on the native 68 B index rows vs dequantize-everything torch."""
    from resin_models_cuda.deepseek_v41.hopper import fp4_paged_mqa_logits, fp4_paged_mqa_logits_reference
    from resin_models_cuda.deepseek_v41.kernels import fp4_act_quant

    torch.manual_seed(tokens)
    pages, rows, heads, width = 64, 12, 32, 3000
    cache = _index_cache(pages, tokens)
    table = torch.randperm(pages, device=DEVICE, dtype=torch.int32)[None].repeat(rows, 1)
    table[:, 40:] = -1
    lengths = torch.randint(0, min(width, 40 * tokens), (rows,), device=DEVICE, dtype=torch.int32)
    lengths[0] = 0
    q = torch.randn(rows, heads, 128, device=DEVICE, dtype=torch.bfloat16)
    fp4_act_quant(q.view(-1, 128), 32, inplace=True)
    w = torch.randn(rows, heads, device=DEVICE).bfloat16()
    out = fp4_paged_mqa_logits(q, w, cache, table, lengths, width, out_dtype=torch.float32)
    ref = fp4_paged_mqa_logits_reference(q, w, cache, table, lengths, width)
    finite = torch.isfinite(ref)
    same_mask = bool((torch.isfinite(out) == finite).all())
    err = rel_l2(out[finite], ref[finite])
    record("K2_fp4_paged_mqa_logits", tokens_per_page=tokens, rel_l2=err, mask_matches=same_mask, tol=1e-5)
    assert same_mask and err < 1e-5


def test_topk_and_candidates():
    """DeepSelect sm90 top-k (end-bounded, sorted indices) and the CED candidate mask vs the reference
    select_candidate_blocks + masked top-k."""
    import torch.nn.functional as F

    from resin_models_cuda.deepseek_v41.hopper import _deep_select, candidate_mask, topk_indices, topk_indices_torch
    from resin_models_cuda.deepseek_v41.upstream.candidate_blocks import candidate_block_max

    torch.manual_seed(7)
    rows, width = 6, 30000

    def distinct_bf16():
        # Distinct positive normal BF16 bit patterns in a random order per row: no ties at any top-k boundary.
        bits = torch.arange(0x0080, 0x0080 + width, device=DEVICE, dtype=torch.int32)
        order = torch.stack([torch.randperm(width, device=DEVICE) for _ in range(rows)])
        # DeepSelect needs 1024-byte row strides, as the runner's padded logits provide.
        storage = torch.empty(rows, (width + 511) // 512 * 512, device=DEVICE, dtype=torch.bfloat16)
        out = storage[:, :width]
        out.copy_(bits[order].to(torch.int16).view(torch.bfloat16))
        return out

    scores = distinct_bf16()
    lengths = torch.tensor([0, 300, 5000, 17000, 25000, 30000], device=DEVICE, dtype=torch.int32)
    scores.masked_fill_(torch.arange(width, device=DEVICE) >= lengths[:, None].long(), float("-inf"))
    got = topk_indices(scores, 512, lengths)
    ref = topk_indices_torch(scores, 512, lengths)
    same = all(set(got[r][got[r] >= 0].tolist()) == set(ref[r][ref[r] >= 0].tolist()) for r in range(rows))
    # CED: block scores -> 2048 candidate blocks -> masked consumer top-k, vs inference/model.py semantics.
    blocks, valid_blocks = candidate_block_max(scores, lengths, 8)
    num_blocks = (width + 7) // 8
    cand = (topk_indices(blocks, 2048, valid_blocks) if _deep_select() is not None
            else topk_indices_torch(blocks[:, :num_blocks], 2048, valid_blocks))
    consumer = distinct_bf16()
    consumer_ref = consumer.clone()
    masked = candidate_mask(consumer, cand, 8)  # in place, keeps the padded stride
    sel = topk_indices(masked, 512, lengths)
    # reference
    ref_scores = F.pad(scores.float(), (0, -width % 8), value=float("-inf")).unflatten(-1, (-1, 8)).amax(-1)
    last = (lengths.long() - 1) // 8
    ref_scores = ref_scores.masked_fill(torch.arange(num_blocks, device=DEVICE) == last[:, None], float("inf"))
    top = ref_scores.topk(2048, -1)
    keep = torch.zeros_like(ref_scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    keep = keep.repeat_interleave(8, -1)[:, :width]
    ref_consumer = consumer_ref.float().masked_fill(~keep, float("-inf"))
    ref_consumer = ref_consumer.masked_fill(torch.arange(width, device=DEVICE) >= lengths[:, None].long(),
                                            float("-inf"))
    ok_rows = 0
    for r in range(rows):
        n = int(lengths[r])
        k = min(512, n)
        expect = set(ref_consumer[r].topk(k).indices.tolist()) if k else set()
        have = set(sel[r][sel[r] >= 0].tolist())
        ok_rows += int(have == expect)
    record("K2_topk_and_ced_candidates", deep_select=_deep_select() is not None, topk_sets_equal=same,
           ced_rows_equal=ok_rows, rows=rows)
    assert same and ok_rows == rows


# ---------------------------------------------------------------------------------------------- K4 MoE


def test_w4a16_moe():
    """K4 stand-in: FlashInfer SM90 CUTLASS W4A16 MXFP4 MoE, DeepSeek SwiGLU (alpha 1, beta 0, limit 10), top-6,
    EP sentinel routing, vs the reference Expert math. Reported against both the full reference (MXFP8 intermediate)
    and the same math with a BF16 intermediate."""
    from resin_models_cuda.deepseek_v41.hopper import (
        dequantize_fp4,
        prepare_w4a16_experts,
        ref_moe_reference,
        w4a16_moe,
    )

    torch.manual_seed(11)
    local, start, total, dim, inter, topk = 8, 8, 32, 5120, 2304, 6
    w13 = torch.randint(0, 256, (local, 2 * inter, dim // 2), device=DEVICE, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (local, dim, inter // 2), device=DEVICE, dtype=torch.uint8)
    s13 = torch.randint(117, 122, (local, 2 * inter, dim // 32), device=DEVICE, dtype=torch.uint8)
    s2 = torch.randint(117, 122, (local, dim, inter // 32), device=DEVICE, dtype=torch.uint8)
    rows = 300
    x = torch.randn(rows, dim, device=DEVICE, dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(total, device=DEVICE)[:topk] for _ in range(rows)]).int()
    weights = torch.rand(rows, topk, device=DEVICE)
    checkpoint = tuple(t.clone() for t in (w13, s13, w2, s2))
    limit = torch.full((local,), 10.0, device=DEVICE)
    ref_q = ref_moe_reference(x, idx, weights, *checkpoint, start=start, limit=10.0, quantize_intermediate=True)
    ref_b = ref_moe_reference(x, idx, weights, *checkpoint, start=start, limit=10.0, quantize_intermediate=False)
    packed = prepare_w4a16_experts(w13.view(torch.float4_e2m1fn_x2), s13.view(torch.float8_e8m0fnu),
                                   w2.view(torch.float4_e2m1fn_x2), s2.view(torch.float8_e8m0fnu))
    out = w4a16_moe(x, idx, weights, *packed, torch.ones(local, device=DEVICE), torch.zeros(local, device=DEVICE),
                    limit, start=start, local=local)
    err_q, err_b = rel_l2(out, ref_q), rel_l2(out, ref_b)
    record("K4_w4a16_moe", rows=rows, local_experts=local, topk=topk, rel_l2_vs_reference=err_q,
           rel_l2_vs_bf16_intermediate=err_b, tol_bf16_intermediate=1e-2, tol_reference=4e-2,
           note="reference quantizes the SwiGLU output to MXFP8 before w2; the stand-in keeps it BF16")
    del dequantize_fp4
    assert err_b < 1e-2 and err_q < 4e-2


def test_moe_input_quant_modes():
    """Fidelity variants of the K4 stand-in input rounding: "mxfp8_32" (the checkpoint's act_quant, default), "fp8_128"
    (vLLM v0.33 on Hopper: E4M3 with an fp32 amax/448 scale per 128 values) and "none". fp8_128 must equal an
    independent float64 rounding and the unquantized kernel run on the pre-rounded input."""
    from resin_models_cuda.deepseek_v41.hopper import (
        fake_quant_fp8_block32,
        fake_quant_fp8_group128,
        prepare_w4a16_experts,
        w4a16_moe,
    )

    torch.manual_seed(12)
    local, start, total, dim, inter, topk = 4, 0, 16, 5120, 2304, 6
    w13 = torch.randint(0, 256, (local, 2 * inter, dim // 2), device=DEVICE, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (local, dim, inter // 2), device=DEVICE, dtype=torch.uint8)
    s13 = torch.randint(117, 122, (local, 2 * inter, dim // 32), device=DEVICE, dtype=torch.uint8)
    s2 = torch.randint(117, 122, (local, dim, inter // 32), device=DEVICE, dtype=torch.uint8)
    rows = 64
    x = (torch.randn(rows, dim, device=DEVICE) * torch.logspace(-3, 2, dim, device=DEVICE)).bfloat16()
    idx = torch.stack([torch.randperm(total, device=DEVICE)[:topk] for _ in range(rows)]).int()
    weights = torch.rand(rows, topk, device=DEVICE)
    packed = prepare_w4a16_experts(w13.view(torch.float4_e2m1fn_x2), s13.view(torch.float8_e8m0fnu),
                                   w2.view(torch.float4_e2m1fn_x2), s2.view(torch.float8_e8m0fnu))
    extra = (torch.ones(local, device=DEVICE), torch.zeros(local, device=DEVICE),
             torch.full((local,), 10.0, device=DEVICE))

    def run(inp, mode):
        return w4a16_moe(inp, idx, weights, *packed, *extra, start=start, local=local, input_quant=mode)

    # independent float64 rounding to E4M3 with an amax/448 scale per 128 values
    g = x.double().reshape(rows, dim // 128, 128)
    scale = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    expect = ((g / scale).clamp(-448, 448).to(torch.float8_e4m3fn).double() * scale).reshape(rows, dim).bfloat16()
    q128 = fake_quant_fp8_group128(x)
    normal = (g.abs() / scale >= 2 ** -6).reshape(rows, dim)  # E4M3 normal range (subnormals lose relative precision)
    rel = ((q128.double() - x.double()).abs() / x.double().abs().clamp_min(1e-30))[normal]
    same_128 = torch.equal(run(x, "fp8_128"), run(q128, "none"))
    # fp32 arithmetic (as vLLM's group-quant kernel) vs float64 can round a tie differently: at most one E4M3 step
    mismatch = q128 != expect
    step = ((q128.double() - expect.double()).abs() / expect.double().abs().clamp_min(1e-30))[mismatch & normal]
    record("K4_moe_input_quant_modes", rows=rows, fp8_128_mismatch_vs_float64=int(mismatch.sum()),
           fp8_128_mismatch_max_rel=float(step.max()) if step.numel() else 0.0,
           fp8_128_idempotent=bool(torch.equal(fake_quant_fp8_group128(q128), q128)),
           fp8_128_max_rel_err=float(rel.max()), fp8_128_kernel_equals_prerounded=bool(same_128),
           mxfp8_32_kernel_vs_torch_rounding_equal=bool(torch.equal(run(x, "mxfp8_32"),
                                                                    run(fake_quant_fp8_block32(x), "none"))),
           fp8_128_vs_mxfp8_32_output_rel_l2=rel_l2(run(x, "fp8_128"), run(x, "mxfp8_32")),
           none_vs_mxfp8_32_output_rel_l2=rel_l2(run(x, "none"), run(x, "mxfp8_32")),
           accumulation="FP32 inside the CUTLASS grouped GEMM (BF16 operands, E4M3 values exact in BF16)")
    # bf16 inputs over an amax/448 scale land on E4M3 midpoints often, so fp32 and float64 division pick different
    # neighbours for ~1% of values; every difference is one E4M3 step
    assert int(mismatch.sum()) <= 2e-2 * mismatch.numel()
    assert (float(step.max()) if step.numel() else 0.0) <= 2 ** -3 + 2 ** -7
    assert torch.equal(fake_quant_fp8_group128(q128), q128)
    assert float(rel.max()) <= 2 ** -4 + 2 ** -8  # E4M3 half-ulp 2^-4, plus the BF16 output rounding
    assert same_128


@pytest.mark.parametrize("layout", ["ep4", "etp576", "dspark_top3"])
def test_k4_native_moe(layout):
    """Lane K's K4 kernel (sm90/k4_moe.py) on checkpoint-layout experts: EP4 (96 whole experts), expert TP (a
    576-column slice of every expert, fp32 partials) and the DSpark MoE (top-3). Against the checkpoint reference with
    the MXFP8 intermediate (which the W4A16 stand-in skips), plus a bit-identical CUDA-graph replay."""
    from resin_models_cuda.deepseek_v41.hopper import k4_kernel, native_moe, ref_moe_reference

    if k4_kernel() is None:
        pytest.skip("no K4 kernel module (resin_models_cuda/deepseek_v41/sm90/k4_moe.py)")
    torch.manual_seed(41)
    local, start, total, topk, inter = {"ep4": (96, 96, 384, 6, 2304), "etp576": (384, 0, 384, 6, 576),
                                        "dspark_top3": (32, 32, 128, 3, 2304)}[layout]
    dim = 5120
    w13 = torch.randint(0, 256, (local, 2 * inter, dim // 2), device=DEVICE, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (local, dim, inter // 2), device=DEVICE, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (local, 2 * inter, dim // 32), device=DEVICE, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (local, dim, inter // 32), device=DEVICE, dtype=torch.uint8)
    rows = 157
    x = torch.randn(rows, dim, device=DEVICE, dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(total, device=DEVICE)[:topk] for _ in range(rows)]).int()
    weights = torch.rand(rows, topk, device=DEVICE) + 0.05
    weights = weights / weights.sum(-1, keepdim=True) * 1.5
    out = native_moe(x, idx, weights, w13, s13, w2, s2, start=start)
    ref = ref_moe_reference(x, idx, weights, w13, s13, w2, s2, start=start, limit=10.0, quantize_intermediate=True)
    ref_bf16_act = ref_moe_reference(x, idx, weights, w13, s13, w2, s2, start=start, limit=10.0,
                                     quantize_intermediate=False)
    err, err_bf16_act = rel_l2(out, ref), rel_l2(out, ref_bf16_act)
    no_local = ~((idx >= start) & (idx < start + local)).any(-1)
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        native_moe(x, idx, weights, w13, s13, w2, s2, start=start)
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        captured = native_moe(x, idx, weights, w13, s13, w2, s2, start=start)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    graph_equal = bool(torch.equal(captured, out))
    record("K4_native_moe", layout=layout, rows=rows, dtype=str(out.dtype), rel_l2_vs_reference=err,
           rel_l2_vs_bf16_intermediate=err_bf16_act, foreign_rows_zero=bool((out[no_local] == 0).all()),
           graph_equal=graph_equal, tol_reference=2e-2)
    # The W4A16 stand-in is 2.7e-2 from this reference (no MXFP8 intermediate). The kernel reproduces the recipe: it
    # must sit closer to the MXFP8-intermediate reference than to the BF16-intermediate one (kar's fp64 ratio test is
    # the tight check; keeping h/a in fp32 instead of BF16 is allowed and moves a few MXFP8 codes).
    assert out.dtype == torch.float32 and err < 2e-2 and err < err_bf16_act and graph_equal
    assert bool((out[no_local] == 0).all())


# ---------------------------------------------------------------------------------------------- HC, Engram


def test_hc_prenorm_and_sinkhorn():
    """Non-lazy HC (the path the FlashInfer backend runs): DeepGEMM sm90 TF32 prenorm GEMM + TileKernels reduction,
    TileLang Sinkhorn, TileKernels post; vs the reference hc_mixes / hc_post formulas."""
    from resin_models_cuda.deepseek_v41.hc import HCLazyPost, _materialize_native, _prenorm_native
    from resin_models_cuda.deepseek_v41.kernels import hc_split_sinkhorn

    torch.manual_seed(13)
    rows, hc, dim = 77, 4, 5120
    x = torch.randn(1, rows, hc, dim, device=DEVICE, dtype=torch.bfloat16)
    fn = torch.randn(24, hc * dim, device=DEVICE) * 0.01
    mixes = _prenorm_native(x, fn, 1e-20)
    flat = x.flatten(2).float()
    ref = torch.nn.functional.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
    pre_err = rel_l2(mixes, ref)
    scale, base = torch.rand(3, device=DEVICE), torch.randn(24, device=DEVICE) * 0.1
    pre, post, comb = hc_split_sinkhorn(ref, scale, base, hc, 20, 1e-6)
    rpre = torch.sigmoid(ref[..., :hc] * scale[0] + base[:hc]) + 1e-6
    rpost = 2 * torch.sigmoid(ref[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = (ref[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    c = c.softmax(-1) + 1e-6
    c = c / (c.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
        c = c / (c.sum(-1, keepdim=True) + 1e-6)
        c = c / (c.sum(-2, keepdim=True) + 1e-6)
    sink_err = max(max_abs(pre, rpre), max_abs(post, rpost), max_abs(comb, c))
    out = torch.randn(1, rows, dim, device=DEVICE, dtype=torch.bfloat16)
    mat = _materialize_native(out, HCLazyPost(x, pre, post, comb))
    rmat = (post[..., None] * out[..., None, :].float() + (comb[..., None] * x.float().unsqueeze(-2)).sum(-3))
    post_err = rel_l2(mat, rmat)
    record("hc_prenorm_sinkhorn_post", prenorm_rel_l2=pre_err, sinkhorn_max_abs=sink_err, post_rel_l2=post_err,
           tol_prenorm=2e-3, tol_sinkhorn=1e-4, tol_post=1e-2)
    assert pre_err < 2e-3 and sink_err < 1e-4 and post_err < 1e-2


def test_engram_host_uva(tmp_path):
    """Host-resident Engram: memfd shared table + cudaHostRegister UVA view, read by the Triton FP8 row gather."""
    import struct

    from resin_models_cuda.deepseek_v41.embedding_cuda import fp8_embedding
    from resin_models_cuda.deepseek_v41.engram_host import shared_host_tensor

    os.environ["RESIN_ENGRAM_HOST_DIR"] = str(tmp_path / "handles")
    torch.manual_seed(17)
    rows = 1 << 22  # 4M rows: 1 GiB of FP8 rows
    weight = torch.randint(0, 255, (rows, 256), dtype=torch.uint8)
    weight[(weight & 0x7F) == 0x7F] = 0  # no NaN encodings
    scale = torch.randint(110, 130, (rows, 8), dtype=torch.uint8)
    path = tmp_path / "table.safetensors"
    header = {"w": {"dtype": "F8_E4M3", "shape": [rows, 256], "data_offsets": [0, rows * 256]},
              "s": {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [rows * 256, rows * 264]}}
    blob = json.dumps(header).encode()
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(blob)) + blob)
        handle.write(weight.numpy().tobytes())
        handle.write(scale.numpy().tobytes())
    t = time.perf_counter()
    w_dev, stats_w = shared_host_tensor("w", path, loader=True, device=DEVICE)
    s_dev, stats_s = shared_host_tensor("s", path, loader=True, device=DEVICE)
    setup_s = time.perf_counter() - t
    ids = torch.randint(0, rows, (4096, 24), device=DEVICE)
    got = fp8_embedding(ids, w_dev.view(torch.float8_e4m3fn), s_dev.view(torch.float8_e8m0fnu), 0, rows)
    gw, gs = weight.to(DEVICE)[ids.flatten()], scale.to(DEVICE)[ids.flatten()]
    ref = (gw.view(torch.float8_e4m3fn).float()
           * torch.exp2((gs.long() - 127).float()).repeat_interleave(32, 1)).bfloat16().view(4096, 24, 256)
    exact = bool(torch.equal(got, ref))
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        fp8_embedding(ids, w_dev.view(torch.float8_e4m3fn), s_dev.view(torch.float8_e8m0fnu), 0, rows)
    torch.cuda.synchronize()
    per_lookup = (time.perf_counter() - t) / 20
    rows_read = ids.numel()
    record("engram_host_uva", table_gib=rows * 264 / 2**30, setup_s=setup_s, stats=[stats_w, stats_s], exact=exact,
           lookup_rows=rows_read, lookup_ms=per_lookup * 1e3,
           effective_gb_s=rows_read * 264 / per_lookup / 1e9, uva_is_cuda=w_dev.is_cuda)
    assert exact and w_dev.is_cuda


@pytest.mark.parametrize("n,k,fp32", [(32, 5120, False), (128, 512, False), (1024, 5120, True), (512, 5120, False),
                                      (129280, 256, True)])
def test_bf16_prepared_linear_shapes(n, k, fp32):
    """Every BF16 PreparedLinear shape of the runner through DeepGEMM sm90 bf16_gemm_nt: indexer weights_proj/wk,
    C2 compressor (FP32 out), C1 compressor, Markov head (FP32 out)."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.linear import PreparedLinear

    torch.manual_seed(n + k)
    w = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.05
    lin = PreparedLinear(SimpleNamespace(weight=w, scale=None), use_fp32_output=fp32)
    for m in (1, 300):
        x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        out = lin(x)
        ref = x.float() @ w.float().T
        err = rel_l2(out, ref)
        tol = 1e-5 if fp32 else 8e-3
        record("bf16_prepared_linear", n=n, k=k, m=m, fp32_out=fp32, dtype=str(out.dtype), rel_l2=err, tol=tol)
        assert err < tol and out.dtype == (torch.float32 if fp32 else torch.bfloat16)


def test_engram_gate():
    """TileKernels Engram gate (the CUDA path of Engram.forward) vs the reference formula on the same inputs."""
    from resin_models_cuda.deepseek_v41.engram import _gate_kernels, _gate_native

    torch.manual_seed(19)
    rows, hc, dim = 50, 4, 5120
    hidden = torch.randn(1, rows, hc, dim, device=DEVICE, dtype=torch.bfloat16)
    projection = torch.randn(1, rows, (hc + 1) * dim, device=DEVICE, dtype=torch.bfloat16)
    q_w, k_w = torch.rand(hc, dim, device=DEVICE) + 0.5, torch.rand(hc, dim, device=DEVICE) + 0.5
    weight = _gate_kernels().fused_weight(q_w.bfloat16(), k_w.bfloat16())
    out = _gate_native(hidden, projection, weight, 1e-20)
    key, value = projection.split([hc * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc, dim))
    stream = hidden.float()
    rstd = torch.rsqrt(stream.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
    dot = (stream * (q_w.bfloat16().float() * k_w.bfloat16().float()) * key).sum(-1) * rstd * dim ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    ref = stream + gate.unsqueeze(-1) * value.float().unsqueeze(-2)
    err = rel_l2(out, ref)
    record("engram_gate_tilekernels", rel_l2=err, tol=1e-2)
    assert err < 1e-2


# ---------------------------------------------------------------------------------------------- K1 prefill, vLLM port


def _vllm_prefill_case(case):
    """One sequence's prefill chunk on page-strided native caches with randomly placed pages, through the engine glue
    (vllm_sparse_prefill.prefill_attention) and a dict-backed stand-in for Resin's DeviceCache row maps."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.hopper import topk_indices_torch

    ratio, rows, seq_len, lower, padding = {
        "c1_mid": (1, 160, 3000, 0, 0),         # every row: 512 top-k + 128 window keys
        "c2_start": (2, 300, 300, 0, 4),        # first chunk: short top-k and window tails; 4 padding rows
        "swa_only": (0, 200, 1000, 0, 0),
        "c1_replay": (1, 192, 2500, 2250, 0),   # window clipped at swa_start (bounded replay)
        "c1_mask_straddle": (1, 192, 2500, 2400, 0),     # swa_replay_mode mask: swa_start inside the chunk
        "c2_compact_placeholder": (2, 1, 300, 305, 0),   # compact mode: the one retained row precedes swa_start
    }[case]
    f = freqs()
    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=_cos_sin(f), window_size=128,
                           attn_sink=torch.randn(64, device=DEVICE) * 2, softmax_scale=512 ** -0.5, ratio=ratio,
                           layer_id=1)
    pages = -(-seq_len // 128)
    window = _strided_cache(2 * pages + 3, 128, 528, 128 * 528 * 3, 128 * 528)
    w_rows = _fill_strided(window, torch.randn(window.shape[0] * 128, 512, device=DEVICE, dtype=torch.bfloat16), False)
    w_place = torch.randperm(window.shape[0], device=DEVICE)[:pages]
    tokens = 128 // max(ratio, 1)
    compressed = _strided_cache(2 * pages + 3, tokens, 288, 202752, 64 * 288)
    c_rows = _fill_strided(compressed, torch.randn(compressed.shape[0] * tokens, 512, device=DEVICE,
                                                   dtype=torch.bfloat16), True)
    c_place = torch.randperm(compressed.shape[0], device=DEVICE)[:pages]

    def window_rows(pos):
        return (w_place[pos // 128] * 128 + pos % 128).int()

    def compressed_rows(layer, r, pos):
        return (c_place[pos // 128] * (128 // r) + pos % 128 // r).int()

    cache = SimpleNamespace(
        geometry=SimpleNamespace(ratios=(0, ratio), compressed_offsets=(None, 0 if ratio else None)),
        window_rows=window_rows, compressed_rows=compressed_rows, window_cache=lambda layer: window,
        compressed_cache=lambda layer: compressed)
    positions = torch.arange(seq_len - rows, seq_len, device=DEVICE)
    valid = torch.ones(rows, dtype=torch.bool, device=DEVICE)
    if padding:
        valid[-padding:] = False
    metadata = SimpleNamespace(positions=positions[None], valid_token_mask=valid)
    q = torch.randn(1, rows, 64, 512, device=DEVICE, dtype=torch.bfloat16)
    runtime = {"swa_start": lower}
    n = seq_len // ratio if ratio else 0
    if ratio:
        klen = (positions + 1) // ratio
        runtime["indices"] = topk_indices_torch(torch.rand(rows, n, device=DEVICE), 512, klen)[None]
    # reference: dequantized rows by position, window keys first, then the selected compressed positions
    all_pos = torch.arange(seq_len, device=DEVICE)
    deq = [ref_unpack_fp8_rows(w_rows[window_rows(all_pos).long()]).bfloat16()]
    cols = positions[:, None] - 127 + torch.arange(128, device=DEVICE)
    idx = torch.where(cols >= max(lower, 0), cols, -1)
    if ratio:
        deq.append(ref_unpack_fp4_rows(c_rows[compressed_rows(1, ratio, torch.arange(n, device=DEVICE) * ratio)
                                              .long()]).bfloat16())
        sel = runtime["indices"][0]
        idx = torch.cat((idx, torch.where(sel >= 0, sel + seq_len, -1)), -1)
    idx = torch.where(valid[:, None], idx, -1).int()
    kv = torch.cat(deq)
    return attn, cache, metadata, q, runtime, kv, idx, positions, valid, f


@pytest.mark.parametrize("case", ["c1_mid", "c2_start", "swa_only", "c1_replay", "c1_mask_straddle",
                                  "c2_compact_placeholder"])
def test_vllm_attn_prefill_port(case):
    """The opt-in ARC_HOPPER_ATTN_PREFILL=vllm path (sm90/vllm_sparse_prefill.py: vLLM v0.33.0's per-chunk BF16 gather
    of the compressed history and window, top-k-first combined indices with lengths, FlashMLA sm90 sparse prefill)
    through the engine glue, against the checkpoint reference math and the stage-1 stand-in on the same rows; padding
    rows exactly 0; CUDA-graph replay bit-identical to eager. Bounded replay: window keys below swa_start stay hidden
    when swa_start falls inside the chunk (mask mode) or after it (compact placeholder row). Negative controls: a
    window or compressed page table shifted by one page, and (when swa_start is above the chunk start) the combine
    without the swa_start lower bound, as vLLM has it, must fail the tolerance."""
    from resin_models_cuda.deepseek_v41.hopper import hopper_fused_attention, sparse_attention_reference
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as V

    torch.manual_seed(41)
    attn, cache, metadata, q, runtime, kv, idx, positions, valid, f = _vllm_prefill_case(case)
    capacity = int(positions[-1]) + 1
    (out,) = V.prefill_attention(attn, q, cache, metadata, capacity, runtime)
    rows = q.shape[1]
    qr = ref_rope(q.reshape(rows, 64, 512), positions, f)
    ref = sparse_attention_reference(qr, kv, attn.attn_sink, idx, attn.softmax_scale)
    ref = ref_rope(ref, positions, f, inverse=True).reshape(rows, 8, 8 * 512)
    keep = valid
    err = rel_l2(out[keep], ref[keep])
    padding_max = float(out[~keep].abs().max()) if (~keep).any() else 0.0
    (standin,) = hopper_fused_attention(attn, q, positions[None], kv[:, None], idx[None], prefill=True)
    standin_err = rel_l2(standin[keep], ref[keep])
    # CUDA graph replay of the whole layer (the chunk layout is cached in `runtime` by the eager call)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        V.prefill_attention(attn, q, cache, metadata, capacity, runtime)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        (captured,) = V.prefill_attention(attn, q, cache, metadata, capacity, runtime)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    graph_equal = bool(torch.equal(captured, out))
    # negative controls: the same layer with one planted KV-addressing bug each
    lay = runtime["prefill_layout"]["vllm"]
    planted = {}
    common = dict(seq_len=lay["seq_len"], gather_len=lay["gather_len"], window_size=128, ratio=attn.ratio,
                  valid_rows=valid, step=lay["step"])
    assert lay["swa_lower"] == runtime["swa_start"]
    tables = {"window_table": lay["window_table"]}
    if attn.ratio:
        n, table = lay["compressed"][attn.ratio]
        common.update(compressed_cache=cache.compressed_cache(1), compressed_len=n,
                      topk_indices=runtime["indices"][0])
        tables["compressed_table"] = table
    if not bool((valid & (positions >= runtime["swa_start"])).any()):
        tables_read = {k: v for k, v in tables.items() if k != "window_table"}  # no row reads a window key
    else:
        tables_read = tables
    variants = {name: dict(tables, **{name: tables[name].roll(1, -1)}, swa_lower=lay["swa_lower"])
                for name in tables_read}
    if runtime["swa_start"] > int(positions[0]):  # the lower bound matters only when swa_start is above the chunk start
        variants["swa_lower_dropped"] = dict(tables, swa_lower=0)
    for name, args in variants.items():
        wrong = V.sparse_prefill_attention(q[0], positions, attn.cos_sin, attn.attn_sink, attn.softmax_scale,
                                           window_cache=cache.window_cache(1), **common, **args)
        planted[name] = rel_l2(wrong.reshape(rows, 8, -1)[keep], ref[keep])
    record("K1_vllm_prefill_port", case=case, rows=rows, rel_l2=err, standin_rel_l2=standin_err,
           padding_max_abs=padding_max, graph_equal=graph_equal, planted_bug_rel_l2=planted, tol=1e-2)
    assert err < 1e-2 and err <= standin_err * 1.15 and padding_max == 0.0 and graph_equal
    assert all(e > 1e-2 for e in planted.values()), planted


# ---------------------------------------------------------------------------------------------- K2 indexer, vLLM port


def _vllm_index_engine(batch, ctx, seed):
    """A real FP8-index DeviceCache (CacheGeometry index_format="fp8", CacheArena on the GPU, randomly placed pages)
    with every index key of `batch` requests of `ctx` tokens stored through vllm_indexer.store_index_kv, and the
    per-position BF16 k_pre table it was stored from. Layers 1 and 3 are C2 key sources, 5 the C1 source (also the CED
    candidate source), 6 a C1 CED consumer of layer 5's keys."""
    from types import SimpleNamespace

    from resin.backend.cuda.slab import DevicePageGroup
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.batch import _reference
    from resin_models_cuda.deepseek_v41.cache import CacheArena, CacheGeometry

    args = SimpleNamespace(n_layers=7, n_mtp_layers=1, dspark_block_size=5, compress_ratios=(0, 2, 2, 2, 2, 1, 1, 0),
                           kv_source_layers=(1, 3, 5), window_size=128, head_dim=512)
    geometry = CacheGeometry.build(args, prefill_chunk_size=2048, max_batch_size=batch, index_format="fp8")
    g = torch.Generator().manual_seed(seed)
    pages = -(-ctx // 128)
    groups, parent = [], 1
    for packing in geometry.packings:
        used = -(-batch * pages // packing)
        ids = torch.randperm(used * packing, generator=g)[: batch * pages].view(batch, pages)
        groups.append(DevicePageGroup((parent + ids // packing).int().to(DEVICE), (ids % packing).int().to(DEVICE),
                                      torch.zeros(batch, dtype=torch.int32, device=DEVICE)))
        parent += used
    arena = CacheArena(DEVICE, geometry.layout(parent), geometry)
    arena.storage.fill_(255)  # unwritten keys read as FP8 NaN with NaN scales
    arena.reset_scratch()
    cache = arena._make_graph_cache(tuple(groups))
    torch.manual_seed(seed)
    k_pre = (torch.randn(batch, ctx, 128, device=DEVICE) * torch.exp(0.3 * torch.randn(batch, ctx, 1, device=DEVICE))
             ).bfloat16()
    norm_w = (1 + 0.1 * torch.randn(128, device=DEVICE)).bfloat16()
    f = freqs(seqlen=ctx + 64)
    positions = torch.arange(ctx, device=DEVICE).repeat(batch, 1)
    fill = _reference(cache, positions, (1, 2), False, None)
    for layer, ratio in ((1, 2), (3, 2), (5, 1)):
        V.store_index_kv(_vllm_fake_indexer(layer, ratio, norm_w, ctx), k_pre, cache, f, fill)
    torch.cuda.synchronize()
    return SimpleNamespace(cache=cache, k_pre=k_pre, norm_w=norm_w, freqs=f)


def _vllm_fake_indexer(layer, ratio, norm_w, ctx, source=5):
    from types import SimpleNamespace

    return SimpleNamespace(layer=layer, ratio=ratio, owns_k=layer in (1, 3, 5), head_dim=128, rope_dim=64, n_heads=32,
                           local_heads=32, topk=512, max_kv_len=(1 << 20) // ratio, candidate_source=source,
                           candidate_topk=2048, block_size=8, wk=lambda x: x,
                           k_norm=SimpleNamespace(weight=norm_w, eps=1e-6), weights_proj=lambda h: h)


def _vllm_read_keys(env, layer, request, n, storage=None):
    """Independent reader of the FP8 index layout (written from the layout definition, not from the kernels): key t
    of a request lives in page table[t // tpp], 64-key block (t % tpp) // 64 at +8448 B per block, values at
    +row * 128, fp32 scale at +8192 + row * 4. Returns FP8 values as fp32 [n, 128] and scales [n]."""
    cache = env.cache
    ratio = cache.geometry.ratios[layer]
    tpp = 128 // ratio
    group = cache.groups[1]
    packing = cache.geometry.packings[1]
    page_ids = (group.parent_ids[request].long() * packing + group.child_slots[request].long())
    t = torch.arange(n, device=DEVICE)
    stride = cache.geometry.parent_bytes // packing
    base = (cache.geometry.index_offsets[layer] + page_ids[t // tpp] * stride + (t % tpp) // 64 * 8448
            + (t % tpp) % 64 * 128)
    flat = (cache.storage if storage is None else storage).view(-1)
    values = flat[base[:, None] + torch.arange(128, device=DEVICE)].view(torch.float8_e4m3fn).float()
    scale_at = (cache.geometry.index_offsets[layer] + page_ids[t // tpp] * stride + (t % tpp) // 64 * 8448 + 8192
                + (t % tpp) % 64 * 4)
    scales = flat[scale_at[:, None] + torch.arange(4, device=DEVICE)].contiguous().view(torch.float32).flatten()
    return values, scales


def _vllm_key_reference(env, request, ratio, n):
    """vLLM's K store arithmetic in torch: k_norm (fp32, BF16 round), RoPE at the group's first position (fp32, BF16
    round), FP8 with scale 2^ceil(log2(max(amax, 1e-4) / 448)). Returns the BF16 keys, their FP8 dequantization and
    the scales."""
    from resin_models_cuda.deepseek_v41.attention import _cos_sin

    t = torch.arange(n, device=DEVICE)
    k = env.k_pre[request, t * ratio + ratio - 1].float()
    k = (k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * env.norm_w.float()).bfloat16().float()
    cs = _cos_sin(env.freqs)[t * ratio]
    even, odd = k[:, 64::2], k[:, 65::2]
    c, s = cs[:, :32], cs[:, 32:]
    k[:, 64::2], k[:, 65::2] = (even * c - odd * s).bfloat16().float(), (odd * c + even * s).bfloat16().float()
    amax = k.abs().amax(-1).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(amax * torch.tensor(1 / 448, device=DEVICE)))
    q = (k * torch.exp2(-exponent)[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return k, q * torch.exp2(exponent)[:, None], torch.exp2(exponent)


def _vllm_q_reference(q, positions, cos_sin, weights, scale):
    """IndexerQFp8Kernel arithmetic in torch, with the checkpoint's RoPE (hopper.rope_tail checkpoint_rounding)."""
    from resin_models_cuda.deepseek_v41.hopper import rope_tail

    roped = rope_tail(q.clone(), positions, cos_sin, checkpoint_rounding=True).float()
    amax = roped.abs().amax(-1).clamp_min(1e-4) * torch.tensor(1 / 448, device=DEVICE)
    mantissa, exponent = torch.frexp(amax)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)  # exact powers of two stay
    fp8_scale = torch.ldexp(torch.ones_like(amax), exponent)
    q8 = (roped / fp8_scale[..., None]).to(torch.float8_e4m3fn)
    return q8, weights.float() * torch.tensor(scale, dtype=torch.float32) * fp8_scale, roped


def _vllm_logits_ref(q8, w, keys, scales, lengths, requests):
    """fp64 sum_h w[r, h] * relu(q8[r, h] . k[t]) * scale[t] on the exact FP8 operands; -inf past each length."""
    rows = q8.shape[0]
    width = max(int(lengths.max()), 1)
    out = torch.full((rows, width), float("-inf"), dtype=torch.float64, device=DEVICE)
    for r in range(rows):
        n = int(lengths[r])
        if n:
            k = keys[int(requests[r])][:n].double()
            s = torch.relu(q8[r].double() @ k.T) * scales[int(requests[r])][:n].double()
            out[r, :n] = (w[r].double()[:, None] * s).sum(0)
    return out


def _vllm_sets(indices):
    return [set(row[row >= 0].tolist()) for row in indices.reshape(-1, indices.shape[-1]).cpu()]


def _vllm_agreement(got, ref_sets):
    sets = _vllm_sets(got) if torch.is_tensor(got) else got
    total = sum(max(len(r), 1) for r in ref_sets)
    return sum(len(a & r) if r else int(not a) for a, r in zip(sets, ref_sets)) / total


def _vllm_top_sets(logits, k):
    out = []
    for row in logits:
        n = int(torch.isfinite(row).sum())
        out.append(set(row.topk(min(k, n)).indices.tolist()) if n else set())
    return out


def _vllm_candidate_ref(logits, lengths, topk_blocks=2048, block=8):
    """Reference candidate selection: 8-key block maxima of the visible logits, the newest block pinned to +inf, top
    2048 finite blocks (inference/model.py select over blocks)."""
    sets = []
    for row, n in zip(logits, lengths.tolist()):
        if not n:
            sets.append(set())
            continue
        nb = -(-n // block)
        blocks = torch.nn.functional.pad(row[:n], (0, nb * block - n), value=float("-inf")).view(nb, block).amax(-1)
        blocks[nb - 1] = float("inf")
        sets.append(set(blocks.topk(min(topk_blocks, nb)).indices.tolist()))
    return sets


def _vllm_masked(logits, candidates, block=8):
    out = logits.clone()
    for r in range(out.shape[0]):
        keep = torch.zeros(out.shape[1], dtype=torch.bool, device=out.device)
        for b in candidates[r][candidates[r] >= 0].tolist():
            keep[b * block:(b + 1) * block] = True
        out[r] = out[r].masked_fill(~keep, float("-inf"))
    return out


@pytest.mark.parametrize("part", ["store_q", "decode", "prefill", "graph"])
def test_vllm_indexer_port(part):
    """vLLM v0.33.0's sm_90 indexer (vllm_indexer.py, ARC_HOPPER_INDEXER=vllm) on a real FP8-index DeviceCache:
    store_q   K store vs vLLM's arithmetic, read back by an independent layout reader; FP8 index Q (bit exact).
    decode    paged_index on TileLang-prepared verify metadata (B=2 x 6 rows): C2 dense, C1 CED source, C1 consumer;
              logits vs fp64 on the exact FP8 operands, top-512 / candidate set agreement, and top-512 agreement of
              this FP8 recipe and of the checkpoint FP4 recipe with unquantized (BF16 q, k) fp64 logits.
    prefill   gather + fp8_fp4_mqa_logits path (300-row chunk) vs the paged decode path, and a forced budget split.
    graph     CUDA-graph replay of the decode path with changed inputs.
    Planted-bug negative controls: a wrong page stride and a wrong scale layout must break the logits check; a graph
    replay with new inputs must differ from the old output."""
    import dataclasses

    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.indexer import paged_index
    from resin_models_cuda.deepseek_v41.kernels import fp4_act_quant

    batch, ctx = 2, 20000
    env = _vllm_index_engine(batch, ctx, seed=11)
    cache, cos_sin = env.cache, _cos_sin(env.freqs)
    scale = 128 ** -0.5 * 32 ** -0.5

    def inputs(rows, seed):
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        chan = torch.exp(0.5 * torch.randn(32, 128, generator=g, device=DEVICE))
        q = (torch.randn(rows, 32, 128, generator=g, device=DEVICE) * chan).bfloat16()
        w = torch.randn(rows, 32, generator=g, device=DEVICE).bfloat16()
        return q, w

    if part == "store_q":
        # K store: values/scales read back through the independent reader vs vLLM's arithmetic in torch. Triton may
        # contract the RoPE products and rounds log2 approximately, so a few BF16 values or scales may differ: count
        # exact matches, and bound the rest to one e4m3 step.
        scale_mismatch, keys, equal, elements, one_step = 0, 0, 0, 0, True
        for layer, ratio in ((1, 2), (5, 1)):
            for request in range(batch):
                n = ctx // ratio
                _, ref, ref_scales = _vllm_key_reference(env, request, ratio, n)
                values, scales = _vllm_read_keys(env, layer, request, n)
                got = values * scales[:, None]
                same = scales == ref_scales
                scale_mismatch += int((~same).sum())
                keys += n
                equal += int((got[same] == ref[same]).sum())
                elements += int(same.sum()) * 128
                step = 2 ** -3 * ref[same].abs() + 2 ** -9 * ref_scales[same][:, None]
                one_step &= bool(((got[same] - ref[same]).abs() <= step).all())
        # FP8 index Q: bit-exact vs the torch reference of the same arithmetic.
        q, w = inputs(4096, 3)
        pos = torch.randint(0, ctx, (4096,), device=DEVICE, dtype=torch.int32)
        q8, w_out = V.quantize_index_q(q, pos, cos_sin, w, scale)
        q8_ref, w_ref, _ = _vllm_q_reference(q, pos, cos_sin, w, scale)
        q_equal = bool(torch.equal(q8.view(torch.uint8), q8_ref.view(torch.uint8)))
        w_equal = bool(torch.equal(w_out, w_ref))
        record("K2_vllm_port_store_q", keys=keys, key_values_equal_fraction=equal / max(elements, 1),
               key_values_within_one_e4m3_step=one_step, key_scale_mismatches=scale_mismatch,
               q_fp8_bit_exact=q_equal, weights_bit_exact=w_equal)
        assert equal >= 0.999 * elements and one_step and scale_mismatch <= keys // 1000 and q_equal and w_equal
        return

    # verify rows: 6 per request at the end of each context (request 1 is shorter by 7919 tokens)
    contexts = [ctx, ctx - 7919]
    positions = torch.tensor([[c - 6 + j for j in range(6)] for c in contexts], device=DEVICE, dtype=torch.int32)
    rows = positions.numel()
    q, w = inputs(rows, 5)
    requests = torch.arange(batch, device=DEVICE).repeat_interleave(6)
    capacity = ctx + 64

    def keys_of(layer, ratio):
        k, s = [], []
        for request in range(batch):
            values, scales = _vllm_read_keys(env, layer, request, ctx // ratio)
            k.append(values)
            s.append(scales)
        return k, s

    if part == "graph":
        # The engine path in one graph: metadata, C1 source (K store, _decode_metadata, DeepGEMM schedule and logits,
        # torch.topk candidates, top-k) and a CED consumer; replayed after the positions, queries, weights and
        # latents all change.
        pos_in, q_in, w_in = positions.clone(), q.clone(), w.clone()
        latent_in = env.k_pre.gather(1, positions.long()[..., None].expand(-1, -1, 128)).contiguous()
        source = _vllm_fake_indexer(5, 1, env.norm_w, ctx)
        consumer = _vllm_fake_indexer(6, 1, env.norm_w, ctx)

        def step():
            runtime = {"metadata": cache.prepare_metadata(pos_in)}
            sel = paged_index(source, w_in, q_in.view(batch, 6, -1), latent_in, pos_in, capacity, cache, env.freqs,
                              runtime)
            ced = paged_index(consumer, w_in, q_in.view(batch, 6, -1), None, pos_in, capacity, cache, env.freqs,
                              runtime)
            return sel, ced, runtime["candidate_blocks"]

        eager_old = [_vllm_sets(t) for t in step()]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step()
        q2, w2 = inputs(rows, 6)
        q_in.copy_(q2)
        w_in.copy_(w2)
        pos_in.add_(3)  # request 0 now writes keys 20000..20002, past the stored history
        latent_in.copy_(torch.randn_like(latent_in, dtype=torch.float32).bfloat16())
        graph.replay()
        torch.cuda.synchronize()
        replayed = [_vllm_sets(t) for t in captured]
        eager_new = [_vllm_sets(t) for t in step()]
        same_new = replayed == eager_new
        differs_old = all(a != b for a, b in zip(replayed, eager_old))
        record("K2_vllm_port_graph", rows=rows, replay_equals_eager=same_new, replay_differs_from_old=differs_old)
        assert same_new and differs_old
        return

    runtime = {"metadata": cache.prepare_metadata(positions)}
    if part == "decode":
        results, planted = {}, {}
        agreement = {}
        for name, layer, ratio in (("c2_dense", 1, 2), ("c1_source", 5, 1), ("c1_ced", 6, 1)):
            indexer = _vllm_fake_indexer(layer, ratio, env.norm_w, ctx)
            latent = env.k_pre.gather(1, positions.long()[..., None].expand(-1, -1, 128))
            got = paged_index(indexer, w, q.view(batch, 6, -1), latent, positions, capacity, cache, env.freqs,
                              runtime)
            q8, wo = V.quantize_index_q(q, positions.flatten(), cos_sin, w, scale)
            lengths = runtime["metadata"].klen[ratio].flatten()
            k_lay, s_lay = keys_of(5 if layer == 6 else layer, ratio)
            ref = _vllm_logits_ref(q8, wo, k_lay, s_lay, lengths, requests)
            # the port's own logits (pre-mask), for the numeric check and the planted bugs
            blocks, per_page = cache.index_blocks(layer)
            table = V.fp8_block_table(runtime["metadata"].block_tables, ratio, per_page)
            sched = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None].int().contiguous(), 64,
                                                            deep_gemm.get_num_sms())
            logits = V.decode_scores(q8, wo, blocks, table, lengths.int().contiguous(), sched, 20480)
            finite = torch.isfinite(ref)
            err = rel_l2(logits[:, :ref.shape[1]][finite], ref[finite])
            if name == "c2_dense":
                bad = V.fp8_block_table(runtime["metadata"].block_tables, ratio, per_page - 1)
                wrong = V.decode_scores(q8, wo, blocks, bad, lengths.int().contiguous(), sched, 20480)
                planted["page_stride"] = rel_l2(torch.nan_to_num(wrong[:, :ref.shape[1]][finite], 1e30),
                                                ref[finite])
            if name == "c1_source":
                # wrong scale layout: swap the scale sections of the two 64-key blocks of every full C1 page (both
                # blocks written), so the planted logits stay finite and fail on mis-scaled values alone
                storage = cache.storage.clone()
                flat = storage.view(-1)
                group, packing = cache.groups[1], cache.geometry.packings[1]
                full = ctx // 128
                pages = (group.parent_ids[:, :full].long() * packing + group.child_slots[:, :full].long()).flatten()
                base = cache.geometry.index_offsets[5] + pages * (cache.geometry.parent_bytes // packing)
                lo = base[:, None] + 8192 + torch.arange(256, device=DEVICE)
                hi = lo + 8448
                a, b = flat[lo].clone(), flat[hi].clone()
                flat[lo], flat[hi] = b, a
                bad_cache = dataclasses.replace(cache, storage=storage)
                bad_blocks, _ = bad_cache.index_blocks(5)
                wrong = V.decode_scores(q8, wo, bad_blocks, table, lengths.int().contiguous(), sched, 20480)
                planted["scale_layout_finite"] = bool(torch.isfinite(wrong[:, :ref.shape[1]][finite]).all())
                planted["scale_layout"] = rel_l2(wrong[:, :ref.shape[1]][finite], ref[finite])
            if name == "c1_ced":
                sel_ref = _vllm_top_sets(_vllm_masked(ref, runtime["candidate_blocks"]), 512)
            else:
                sel_ref = _vllm_top_sets(ref, 512)
            entry = {"logits_rel_l2": err, "top512_agreement": _vllm_agreement(got, sel_ref)}
            if name == "c1_source":
                entry["candidate_agreement"] = _vllm_agreement(runtime["candidate_blocks"],
                                                               _vllm_candidate_ref(ref, lengths))
            if name in ("c2_dense", "c1_source"):
                # quantization fidelity: FP8 (this port) and FP4 (checkpoint recipe) vs unquantized BF16 q, k
                _, _, roped = _vllm_q_reference(q, positions.flatten(), cos_sin, w, scale)
                wq = w.float() * 2 ** -6
                true_keys, fp4_keys = [], []
                for request in range(batch):
                    kb, _, _ = _vllm_key_reference(env, request, ratio, ctx // ratio)
                    true_keys.append(kb)
                    k4 = kb.bfloat16().clone()
                    fp4_act_quant(k4, 32, inplace=True)
                    fp4_keys.append(k4.float())
                ones = [torch.ones(len(k), device=DEVICE) for k in true_keys]
                true = _vllm_logits_ref(roped.bfloat16().float(), wq, true_keys, ones, lengths, requests)
                q4 = roped.bfloat16().clone()
                fp4_act_quant(q4.view(-1, 128), 32, inplace=True)
                fp4 = _vllm_logits_ref(q4.float(), wq, fp4_keys, ones, lengths, requests)
                true_sets = _vllm_top_sets(true, 512)
                agreement[name] = {"fp8_vllm_port": _vllm_agreement(got, true_sets),
                                   "fp4_checkpoint": _vllm_agreement(_vllm_top_sets(fp4, 512), true_sets)}
            results[name] = entry
        # Observed 1.4e-4 rel L2 for DeepGEMM's sm_90 FP8 paged and contiguous kernels alike, against fp64 on the
        # exact FP8 operands. Hopper's FP8 MMA keeps about 14 bits in its accumulator (DeepSeek-V3 report, 3.3.2);
        # vLLM runs these same kernels. The planted layout bugs below land at >= 1e-2.
        record("K2_vllm_port_decode", rows=rows, results=results, top512_vs_unquantized=agreement,
               planted_bug_rel_l2=planted, tol_rel_l2=1e-3)
        assert all(r["logits_rel_l2"] < 1e-3 and r["top512_agreement"] >= 0.999 for r in results.values()), results
        assert results["c1_source"]["candidate_agreement"] >= 0.999
        assert planted["scale_layout_finite"] and planted["page_stride"] > 1e-2 and planted["scale_layout"] > 1e-2
        return

    # prefill: a 300-row chunk of request 0 ending at ctx, against the paged decode path on the same rows
    chunk = 300
    p_positions = torch.arange(ctx - chunk, ctx, device=DEVICE, dtype=torch.int32)[None]
    row0 = cache.row(0)
    pq, pw = inputs(chunk, 8)
    p_runtime = {"metadata": row0.prepare_metadata(p_positions)}
    d_runtime = {"metadata": row0.prepare_metadata(p_positions)}
    results = {}
    for name, layer, ratio in (("c2_dense", 1, 2), ("c1_source", 5, 1), ("c1_ced", 6, 1)):
        indexer = _vllm_fake_indexer(layer, ratio, env.norm_w, ctx)
        latent = env.k_pre[:1, ctx - chunk:]
        pre = paged_index(indexer, pw, pq.view(1, chunk, -1), latent, p_positions, ctx, row0, env.freqs, p_runtime,
                          prefill=True)
        dec = paged_index(indexer, pw, pq.view(1, chunk, -1), latent, p_positions, ctx + 64, row0, env.freqs,
                          d_runtime)
        entry = {"prefill_vs_paged_top512": _vllm_agreement(pre, _vllm_sets(dec))}
        if name == "c1_source":
            entry["prefill_vs_paged_candidates"] = _vllm_agreement(p_runtime["candidate_blocks"],
                                                                   _vllm_sets(d_runtime["candidate_blocks"]))
        if name == "c2_dense":
            # forced logits-budget split (4 row chunks) gives the same selection
            q8, wo = V.quantize_index_q(pq, p_positions.flatten(), cos_sin, pw, scale)
            lengths = p_runtime["metadata"].klen[2].flatten().int().contiguous()
            blocks, per_page = row0.index_blocks(1)
            keys = ctx // 2
            k, ks = V.gather_fp8_index(blocks, per_page, p_runtime["metadata"].block_tables, chunk,
                                       lengths.amax()[None].contiguous(), 2, keys)
            starts = torch.zeros(chunk, device=DEVICE, dtype=torch.int32)
            whole = V.prefill_select(q8, wo, k, ks, starts, lengths, keys, 512)
            split = V.prefill_select(q8, wo, k, ks, starts, lengths, keys, 512, budget_bytes=4 * keys * 80)
            entry["budget_split_equal"] = _vllm_sets(whole) == _vllm_sets(split)
            k_lay, s_lay = keys_of(1, 2)
            ref = _vllm_logits_ref(q8, wo, k_lay[:1], s_lay[:1], lengths, torch.zeros(chunk, device=DEVICE))
            entry["top512_agreement"] = _vllm_agreement(pre, _vllm_top_sets(ref, 512))
        results[name] = entry
    record("K2_vllm_port_prefill", rows=chunk, results=results)
    assert all(v >= 0.999 if isinstance(v, float) else v for r in results.values() for v in r.values()), results


def _cuda_ms(fn, reps=20):
    """Median CUDA-event time of fn() in ms, after one warm-up call."""
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def _compact_matches_full(compact, full, plan):
    """Bitwise: every compact logit equals the full logit of the key it stands for (candidate_index, point 1)."""
    col = torch.arange(plan.width, device=compact.device)
    keys = plan.ordered.gather(1, (col // 8).expand(plan.ordered.shape[0], -1)) * 8 + col % 8
    visible = col[None, :] < plan.keys[:, None]
    expected = full.gather(1, keys.clamp(0, full.shape[1] - 1))  # a last partial block names keys past the row
    return bool(torch.equal(compact.float()[visible].view(torch.int32), expected.float()[visible].view(torch.int32)))


@pytest.mark.parametrize("ctx", [32768 + 3, 131072 - 5, 524288 + 3])
def test_candidate_scoring_gpu(ctx):
    """candidate_index (ARC_INDEXER_CANDIDATE_SCORING) on DeepGEMM's sm_90 kernels, DeepSelect and a real FP8-index
    DeviceCache; a C1 CED consumer (layer 6) of the C1 candidate source (layer 5), candidates from the source path.
      bitwise   the assumption exactness rests on: compact logits equal the full logits at the candidate keys, for the
                paged (decode) and contiguous (prefill) kernels;
      decode    2 requests x 6 verify rows: the candidate path's int32 output equals the full path's, eager and in a
                CUDA graph captured with one-key rows and replayed with the real lengths, candidates and new queries;
      prefill   a 256-row chunk of request 0 ending at ctx: equal int32 output;
      metrics   top-k overlap with the full path (the gate's metric, 1.0 when exact), rows sent to the full path, and
                per-call times (full; candidate for the first consumer of a forward, which builds the compact pool,
                and for the next three, which reuse it)."""
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.hopper import topk_indices

    batch = 2
    env = _vllm_index_engine(batch, ctx, seed=13)
    cache, cos_sin = env.cache, _cos_sin(env.freqs)
    g = torch.Generator(device=DEVICE).manual_seed(17)

    def quantized(positions):
        rows = positions.numel()
        chan = torch.exp(0.5 * torch.randn(32, 128, generator=g, device=DEVICE))
        q = (torch.randn(rows, 32, 128, generator=g, device=DEVICE) * chan).bfloat16()
        w = torch.randn(rows, 32, generator=g, device=DEVICE).bfloat16()
        return V.quantize_index_q(q, positions.flatten(), cos_sin, w, 128 ** -0.5 * 32 ** -0.5)

    # decode / verify rows
    blocks, per_page = cache.index_blocks(5)
    positions = torch.tensor([[c - 6 + j for j in range(6)] for c in (ctx, ctx - 7919)], device=DEVICE,
                             dtype=torch.int32)
    metadata = cache.prepare_metadata(positions)
    lengths = metadata.klen[1].flatten().int().contiguous()
    table = V.fp8_block_table(metadata.block_tables, 1, per_page)
    width = -(-(ctx + 64) // 1024) * 1024
    rows = lengths.numel()
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], 64, deep_gemm.get_num_sms())
    candidates = torch.empty(rows, 2048, dtype=torch.int32, device=DEVICE)
    V.decode_select(*quantized(positions), blocks, table, lengths, schedule, width, 512, candidate_out=candidates)
    q8, wo = quantized(positions)
    plan = C.order_candidates(candidates, lengths, 8)
    pool, compact_table = C.gather_paged(blocks, table, plan, lengths)
    compact_schedule = deep_gemm.get_paged_mqa_logits_metadata(plan.keys[:, None], 64, deep_gemm.get_num_sms())
    compact = V.decode_scores(q8, wo, pool, compact_table, plan.keys, compact_schedule, plan.width)
    paged_bitwise = _compact_matches_full(compact, V.decode_scores(q8, wo, blocks, table, lengths, schedule, width),
                                          plan)
    decode_fallback = int(C.unsettled_rows(compact, topk_indices(compact, 512, plan.keys), plan, lengths, 512).sum())
    ref = V.decode_select(q8, wo, blocks, table, lengths, schedule, width, 512, candidates=candidates)
    got = C.decode_select(q8, wo, blocks, table, lengths, width, 512, candidates, 8, {})
    decode_identical = bool(torch.equal(got, ref))

    # the candidate path in a CUDA graph captured with one-key rows (the engine captures at position 0), replayed
    # with the real lengths, candidates and new queries
    q_in, w_in = q8.clone(), wo.clone()
    lengths_in = torch.ones_like(lengths)
    candidates_in = torch.full_like(candidates, -1)
    candidates_in[:, 0] = 0

    def step():
        return C.decode_select(q_in, w_in, blocks, table, lengths_in, width, 512, candidates_in, 8, {})

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    q2, w2 = quantized(positions)
    q_in.copy_(q2)
    w_in.copy_(w2)
    lengths_in.copy_(lengths)
    candidates_in.copy_(candidates)
    graph.replay()
    torch.cuda.synchronize()
    graph_identical = bool(torch.equal(captured, V.decode_select(q2, w2, blocks, table, lengths, schedule, width, 512,
                                                                 candidates=candidates)))

    shared = {}
    C.decode_select(q8, wo, blocks, table, lengths, width, 512, candidates, 8, shared)
    ms = {
        "decode_full": _cuda_ms(lambda: V.decode_select(q8, wo, blocks, table, lengths, schedule, width, 512,
                                                        candidates=candidates)),
        "decode_candidate_first_consumer": _cuda_ms(lambda: C.decode_select(q8, wo, blocks, table, lengths, width,
                                                                            512, candidates, 8, {})),
        "decode_candidate_next_consumers": _cuda_ms(lambda: C.decode_select(q8, wo, blocks, table, lengths, width,
                                                                            512, candidates, 8, shared)),
    }

    # prefill chunk of request 0
    chunk, row0 = 256, cache.row(0)
    p_positions = torch.arange(ctx - chunk, ctx, device=DEVICE, dtype=torch.int32)[None]
    p_metadata = row0.prepare_metadata(p_positions)
    p_lengths = p_metadata.klen[1].flatten().int().contiguous()
    p_blocks, p_per_page = row0.index_blocks(5)
    k, k_scale = V.gather_fp8_index(p_blocks, p_per_page, p_metadata.block_tables, chunk,
                                    p_lengths.amax()[None].contiguous(), 1, ctx)
    starts = torch.zeros(chunk, device=DEVICE, dtype=torch.int32)
    p_candidates = torch.empty(chunk, 2048, dtype=torch.int32, device=DEVICE)
    V.prefill_select(*quantized(p_positions), k, k_scale, starts, p_lengths, ctx, 512, candidate_out=p_candidates)
    pq, pw = quantized(p_positions)
    p_table = V.fp8_block_table(p_metadata.block_tables, 1, p_per_page)
    p_plan = C.order_candidates(p_candidates, p_lengths, 8)
    ck, ck_scale = C.gather_contiguous(p_blocks, p_table, p_plan, p_lengths)
    compact_starts = torch.arange(chunk, device=DEVICE, dtype=torch.int32) * p_plan.width
    p_compact = deep_gemm.fp8_fp4_mqa_logits((pq, None), (ck, ck_scale), pw, compact_starts,
                                             compact_starts + p_plan.keys, p_plan.width)
    p_full = deep_gemm.fp8_fp4_mqa_logits((pq, None), (k, k_scale), pw, starts, starts + p_lengths, ctx)
    contiguous_bitwise = _compact_matches_full(p_compact, p_full, p_plan)
    del p_full
    prefill_fallback = int(C.unsettled_rows(p_compact, topk_indices(p_compact, 512, p_plan.keys), p_plan, p_lengths,
                                            512).sum())
    p_ref = V.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, candidates=p_candidates)
    p_got = C.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, p_candidates, 8, p_blocks, p_table)
    p_got_pages = C.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, p_candidates, 8, p_blocks,
                                   p_metadata.block_tables, tokens_per_page=128, blocks_per_page=p_per_page)
    prefill_identical = bool(torch.equal(p_got, p_ref)) and bool(torch.equal(p_got_pages, p_ref))
    ms["prefill_full"] = _cuda_ms(lambda: V.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512,
                                                           candidates=p_candidates), reps=5)
    ms["prefill_candidate"] = _cuda_ms(lambda: C.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512,
                                                                p_candidates, 8, p_blocks, p_table), reps=5)
    record("K2_candidate_scoring", ctx=ctx, decode_rows=rows, prefill_rows=chunk,
           paged_logits_bitwise=paged_bitwise, contiguous_logits_bitwise=contiguous_bitwise,
           decode_identical=decode_identical, graph_identical=graph_identical, prefill_identical=prefill_identical,
           topk_overlap={"L6_consumer_decode": _vllm_agreement(got, _vllm_sets(ref)),
                         "L6_consumer_prefill": _vllm_agreement(p_got, _vllm_sets(p_ref))},
           rows_to_full_path={"decode": decode_fallback, "prefill": prefill_fallback},
           candidate_keys_per_row={"decode_max": int(plan.keys.max()), "prefill_max": int(p_plan.keys.max())},
           ms=ms)
    assert paged_bitwise and contiguous_bitwise, "DeepGEMM logits depend on key position: the setting must stay off"
    assert decode_identical and graph_identical and prefill_identical


# ---------------------------------------------------------------------------------------------- K4 MoE, vLLM port
# resin_models_cuda/deepseek_v41/vllm_moe.py: vLLM v0.33.0's Hopper path (Humming W4A8 indexed GEMMs). Its target is
# vLLM's arithmetic, which departs from the checkpoint recipe (FP8 per 128 columns instead of MXFP8 per 32, routing
# weight after w2). `ref_vllm_moe` is that arithmetic in fp32 torch; the checkpoint references are reported next to the
# W4A16 stand-in on the same inputs. Bit equality with vLLM's own kernels is checked in vLLM's image by
# kar/vllm_moe_ref.py, whose vLLM side is a copy of HummingIndexedExperts.apply calling vLLM's functions (not vLLM's
# layer object). The baseline for the engine's default (deterministic) mode is vLLM with VLLM_BATCH_INVARIANT=1
# (--batch-invariant); the default-kernel comparison covers the ARC_HOPPER_MOE_DETERMINISTIC=0 opt-out.


def ref_fp8_group128(x, pow2):
    """FP8 e4m3 fake quantization per 128 columns (a short last group is zero-padded): scale = amax / 448, rounded up
    to a power of two when pow2 (vLLM's per_token_group_quant_fp8 with UE8M0 on the MoE input)."""
    columns = x.shape[-1]
    padded = torch.nn.functional.pad(x.float(), (0, -columns % 128))
    groups = padded.reshape(*padded.shape[:-1], -1, 128)
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) * (1.0 / 448.0)
    if pow2:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(padded.shape)[..., :columns]


def ref_vllm_moe(hidden, indices, weights, w13, w13_scale, w2, w2_scale, *, start, limit):
    """vLLM v0.33.0's Hopper MoE arithmetic on checkpoint-layout experts ([up | gate] rows): FP8 input per 128 columns
    with a power-of-two scale, fp32 GEMMs rounded to BF16, clamped SwiGLU in fp32, FP8 intermediate per 128 columns,
    and the routing weight applied to the BF16 expert output in an fp32 sum."""
    from resin_models_cuda.deepseek_v41.hopper import dequantize_fp4

    x = ref_fp8_group128(hidden.bfloat16(), pow2=True)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    inter = w13.shape[1] // 2
    for expert in range(w13.shape[0]):
        rows, slot = torch.where(indices == expert + start)
        if not rows.numel():
            continue
        h = (x[rows] @ dequantize_fp4(w13[expert], w13_scale[expert]).T).bfloat16().float()
        up, gate = h[:, :inter].clamp(-limit, limit), h[:, inter:].clamp(max=limit)
        act = ref_fp8_group128(torch.nn.functional.silu(gate) * up, pow2=False)
        y = (act @ dequantize_fp4(w2[expert], w2_scale[expert]).T).bfloat16().float()
        out.index_add_(0, rows, y * weights[rows, slot].float()[:, None])
    return out


# Tolerances. A Humming GEMM output (BF16) differs from the fp32 product of its own FP8 operands by its BF16 rounding,
# and by stream-K: a tile split into s K-slices is the BF16 sum of s BF16-rounded partials, so up to ~sqrt(2 s) BF16
# roundings (2^-9 relative each) for s <= 16. End to end, the FP8 requantization of the SwiGLU output turns a relative
# change d upstream into code flips with probability ~d / step, i.e. an rms error ~sqrt(d * step) with step ~2^-4: the
# 1e-3 of the GEMMs becomes ~1e-2 at the output.
VLLM_GEMM_TOL = 1e-2
# SwiGLU + FP8 on the port's own BF16 gate/up: Humming compiles with --use_fast_math (approximate expf and division),
# which moves an e4m3 code across a rounding boundary now and then. One step is ~6 % of a value, so 2e-3 rel. L2 allows
# about 0.1 % of the codes to move by one step.
VLLM_ACT_TOL = 2e-3
VLLM_E2E_TOL = 2.5e-2
_VLLM_LAYOUTS = {"ep4": (96, 96, 384, 6, 2304), "etp576": (384, 0, 384, 6, 576), "dspark_top3": (32, 32, 128, 3, 2304)}


def _vllm_moe_case(layout, rows, seed):
    local, start, total, topk, inter = _VLLM_LAYOUTS[layout]
    dim = 5120
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    w13 = torch.randint(0, 256, (local, 2 * inter, dim // 2), device=DEVICE, dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (local, dim, inter // 2), device=DEVICE, dtype=torch.uint8, generator=g)
    s13 = torch.randint(118, 123, (local, 2 * inter, dim // 32), device=DEVICE, dtype=torch.uint8, generator=g)
    s2 = torch.randint(118, 123, (local, dim, inter // 32), device=DEVICE, dtype=torch.uint8, generator=g)
    return (local, start, total, topk), (w13, s13, w2, s2), _vllm_moe_inputs(layout, rows, seed + 1)


def _vllm_moe_inputs(layout, rows, seed):
    """Activations, routing (distinct top-k per row) and weights. Under EP, a quarter of the rows route only to other
    ranks' experts (graph padding / foreign rows) and must come out 0."""
    local, start, total, topk, _ = _VLLM_LAYOUTS[layout]
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(rows, 5120, device=DEVICE, generator=g).bfloat16()
    idx = torch.rand(rows, total, device=DEVICE, generator=g).argsort(-1)[:, :topk].int()
    if local < total:
        foreign = torch.cat((torch.arange(start), torch.arange(start + local, total))).to(DEVICE)
        pick = torch.rand(rows // 4, foreign.numel(), device=DEVICE, generator=g).argsort(-1)[:, :topk]
        idx[: rows // 4] = foreign[pick].int()
    weights = torch.rand(rows, topk, device=DEVICE, generator=g) + 0.05
    return x, idx, weights / weights.sum(-1, keepdim=True) * 1.5


def _vllm_moe_graph_check(experts, checkpoint, case_inputs, new_inputs, start):
    """Capture one forward in a CUDA graph. Replay on the captured inputs must match the eager output (bit for bit
    unless a stream-K tile adds more than 3 slices with atomics, which vLLM does too); replay after writing new
    activations, routing and weights into the captured buffers must match ref_vllm_moe on the new inputs (a routing
    plan computed once at capture fails this). Returns (equal, rel. L2 vs eager, rel. L2 vs ref_vllm_moe)."""
    static = [t.clone() for t in case_inputs]
    eager = experts(*static)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        experts(*static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = experts(*static)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    same, vs_eager = bool(torch.equal(captured, eager)), rel_l2(captured, eager)
    for buffer, value in zip(static, new_inputs):
        buffer.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    ref = ref_vllm_moe(*new_inputs, *checkpoint, start=start, limit=10.0)
    return same, vs_eager, rel_l2(captured, ref)


def _vllm_moe_stage_errors(experts, checkpoint, x, idx, weights, start, limit=10.0):
    """Each stage of the port against the fp32 torch form of the same step applied to the port's own inputs to that
    step, on this rank's routes."""
    from resin_models_cuda.deepseek_v41.hopper import dequantize_fp4

    w13, s13, w2, s2 = checkpoint
    local, inter, top_k = w13.shape[0], w13.shape[1] // 2, idx.shape[1]
    plan = experts.plan(idx)
    x_q, x_scale, gate_up = experts.gate_up(x, plan)
    act, act_scale = experts.activate(gate_up, plan)
    down = experts.down(act, act_scale, plan)
    out = experts.combine(down, weights, plan, torch.float32)
    x_deq = x_q.float() * x_scale.repeat_interleave(128, 1)[:, : x.shape[1]]
    act_deq = act.float() * act_scale.repeat_interleave(128, 1)[:, :inter]
    route_expert = idx.flatten().long() - start
    h_ref, a_ref, y_ref, routes = [], [], [], []
    for expert in range(local):
        route = torch.where(route_expert == expert)[0]
        if not route.numel():
            continue
        h = x_deq[route // top_k] @ dequantize_fp4(w13[expert], s13[expert]).T  # checkpoint order [up | gate]
        h_ref.append(torch.cat((h[:, inter:], h[:, :inter]), 1))  # vLLM order [gate | up]
        gate, up = gate_up[route, :inter].float(), gate_up[route, inter:].float()
        a_ref.append(ref_fp8_group128(torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit),
                                      pow2=False))
        y_ref.append(act_deq[route] @ dequantize_fp4(w2[expert], s2[expert]).T)
        routes.append(route)
    routes = torch.cat(routes)
    owned = (idx >= start) & (idx < start + local)
    # Rows of `down` for other ranks' experts are never written; select, do not multiply by zero (0 * NaN).
    combined = torch.where(owned[..., None], down.view(*idx.shape, -1).float() * weights.float()[..., None], 0).sum(1)
    return out, {
        "input_fp8_exact": bool(torch.equal(x_deq, ref_fp8_group128(x, pow2=True))),
        "w13_gemm_rel_l2": rel_l2(gate_up[routes], torch.cat(h_ref)),
        "swiglu_fp8_rel_l2": rel_l2(act_deq[routes], torch.cat(a_ref)),
        "w2_gemm_rel_l2": rel_l2(down[routes], torch.cat(y_ref)),
        "combine_rel_l2": rel_l2(out, combined),
    }


@pytest.mark.parametrize("layout,rows", [("ep4", 5), ("ep4", 157), ("ep4", 1200), ("etp576", 157),
                                         ("dspark_top3", 157)])
def test_vllm_moe_port(layout, rows):
    """vLLM v0.33.0's Hopper MoE port on checkpoint-layout experts: EP4 (decode, mid and prefill-sized row counts),
    expert TP (every expert's 576-column slice, vLLM's own TP4 layout) and the DSpark MoE (top-3). Stage by stage, end to
    end against ref_vllm_moe, under a CUDA graph, and next to the W4A16 stand-in against the checkpoint references."""
    pytest.importorskip("humming", reason="humming-kernels is an engine image layer (infra/h200/resin_app.py)")
    from resin_models_cuda.deepseek_v41.hopper import prepare_w4a16_experts, ref_moe_reference, w4a16_moe
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    (local, start, total, topk), checkpoint, (x, idx, weights) = _vllm_moe_case(layout, rows, seed=43)
    experts = VllmHummingExperts(*(t.clone() for t in checkpoint), start=start, num_experts=total, swiglu_limit=10.0)
    out, stages = _vllm_moe_stage_errors(experts, checkpoint, x, idx, weights, start)
    ref_v = ref_vllm_moe(x, idx, weights, *checkpoint, start=start, limit=10.0)
    ref_q = ref_moe_reference(x, idx, weights, *checkpoint, start=start, limit=10.0, quantize_intermediate=True)
    ref_b = ref_moe_reference(x, idx, weights, *checkpoint, start=start, limit=10.0, quantize_intermediate=False)
    err_v, err_q, err_b = rel_l2(out, ref_v), rel_l2(out, ref_q), rel_l2(out, ref_b)
    no_local = ~((idx >= start) & (idx < start + local)).any(-1)
    standin = {}
    if checkpoint[2].shape[-1] * 2 % 128 == 0:  # the stand-in's SM90 CUTLASS W4A16 GEMMs need K % 128 == 0
        w13, s13, w2, s2 = (t.clone() for t in checkpoint)
        packed = prepare_w4a16_experts(w13.view(torch.float4_e2m1fn_x2), s13.view(torch.float8_e8m0fnu),
                                       w2.view(torch.float4_e2m1fn_x2), s2.view(torch.float8_e8m0fnu))
        limit = torch.full((local,), 10.0, device=DEVICE)
        standin_out = w4a16_moe(x, idx, weights, *packed, torch.ones(local, device=DEVICE),
                                torch.zeros(local, device=DEVICE), limit, start=start, local=local)
        standin = {"rel_l2_vs_reference": rel_l2(standin_out, ref_q),
                   "rel_l2_vs_bf16_intermediate": rel_l2(standin_out, ref_b),
                   "rel_l2_vs_vllm_recipe": rel_l2(standin_out, ref_v)}
    graph_equal, graph_vs_eager, graph_new = _vllm_moe_graph_check(
        experts, checkpoint, (x, idx, weights), _vllm_moe_inputs(layout, rows, seed=97), start)
    record("K4_vllm_moe_port", layout=layout, rows=rows, dtype=str(out.dtype), stages=stages,
           rel_l2_vs_vllm_recipe=err_v, rel_l2_vs_reference=err_q, rel_l2_vs_bf16_intermediate=err_b, standin=standin,
           foreign_rows_zero=bool((out[no_local] == 0).all()), graph_equal=graph_equal,
           graph_rel_l2_vs_eager=graph_vs_eager, graph_new_inputs_rel_l2_vs_vllm_recipe=graph_new,
           tol={"gemm": VLLM_GEMM_TOL, "act": VLLM_ACT_TOL, "e2e": VLLM_E2E_TOL})
    assert out.dtype == torch.float32 and bool((out[no_local] == 0).all())
    assert stages["input_fp8_exact"] and stages["combine_rel_l2"] < 1e-6, stages
    assert stages["w13_gemm_rel_l2"] < VLLM_GEMM_TOL and stages["w2_gemm_rel_l2"] < VLLM_GEMM_TOL, stages
    assert stages["swiglu_fp8_rel_l2"] < VLLM_ACT_TOL, stages
    assert err_v < VLLM_E2E_TOL and graph_vs_eager < VLLM_E2E_TOL and graph_new < VLLM_E2E_TOL
    # The port reproduces vLLM's recipe, not the checkpoint's: it sits closer to ref_vllm_moe than to either checkpoint
    # reference.
    assert err_v < err_q and err_v < err_b


@pytest.mark.parametrize("bug", ["dropped_block", "stale_routing_plan"])
def test_vllm_moe_port_negative_control(bug, monkeypatch):
    """The checks above must fail on planted bugs: a routing plan that loses its last block of routes, and a routing
    plan computed once and reused (as if cached at graph capture)."""
    pytest.importorskip("humming", reason="humming-kernels is an engine image layer (infra/h200/resin_app.py)")
    from resin_models_cuda.deepseek_v41 import vllm_moe

    align = vllm_moe.moe_align_block_size
    cache = {}

    def planted(topk_ids, block_size, *args, **kwargs):
        if bug == "stale_routing_plan":
            if block_size not in cache:
                cache[block_size] = align(topk_ids, block_size, *args, **kwargs)
            return cache[block_size]
        plan = align(topk_ids, block_size, *args, **kwargs)
        plan[2].sub_(block_size)  # the padded route count, so the GEMMs skip the last block
        return plan

    (local, start, total, topk), checkpoint, inputs = _vllm_moe_case("ep4", 157, seed=43)
    experts = vllm_moe.VllmHummingExperts(*(t.clone() for t in checkpoint), start=start, num_experts=total,
                                          swiglu_limit=10.0)
    monkeypatch.setattr(vllm_moe, "moe_align_block_size", planted)
    if bug == "dropped_block":
        detected = rel_l2(experts(*inputs), ref_vllm_moe(*inputs, *checkpoint, start=start, limit=10.0))
    else:
        _, _, detected = _vllm_moe_graph_check(experts, checkpoint, inputs, _vllm_moe_inputs("ep4", 157, seed=97),
                                               start)
    record("K4_vllm_moe_port_negative_control", bug=bug, rel_l2_vs_vllm_recipe=detected, tol=VLLM_E2E_TOL)
    assert not detected < VLLM_E2E_TOL  # the port test's check fails (a skipped block can also leave NaN)


# ------------------------------------------------------------------------------- K4 MoE, vLLM port, deterministic mode
# ARC_HOPPER_MOE_DETERMINISTIC=1 (VllmHummingExperts(deterministic=True)) runs Humming's batch-invariant kernels, as
# vLLM does under VLLM_BATCH_INVARIANT=1. Whether the default kernels add stream-K partials with atomics depends on the
# per-expert route counts, so these cases use kar task K4's routing (kar/tasks/K4_moe/routing.py, same seeds): node
# token counts of the b8, b32 and prefill-2,048 batches on EP4 rank 1, and the b1 and b32 batches under expert TP, where
# vLLM's own kernels vary from run to run.
_VLLM_ATOMIC_SHAPES = [("ep4", 192), ("ep4", 768), ("ep4", 2048), ("etp576", 24), ("etp576", 768)]


def _k4_routes(tokens, start, local, total, topk):
    """kar K4's routing: mildly skewed expert popularity, Gumbel top-k per token, and under EP only the tokens with a
    local expert (the rows the all-to-all delivers to this rank)."""
    g = torch.Generator().manual_seed(1234 + 7919 * tokens + total)
    popularity = torch.exp(torch.randn(total, generator=g) * 0.5)
    noise = -torch.log(-torch.log(torch.rand(tokens, total, generator=g).clamp(1e-9, 1 - 1e-9)))
    idx = (torch.log(popularity)[None] + noise).topk(topk, -1).indices
    return idx[((idx >= start) & (idx < start + local)).any(-1)].int().to(DEVICE)


def _vllm_moe_k4_case(layout, tokens, seed):
    (local, start, total, topk), checkpoint, _ = _vllm_moe_case(layout, 1, seed)
    idx = _k4_routes(tokens, start, local, total, topk)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    x = torch.randn(idx.shape[0], 5120, device=DEVICE, generator=g).bfloat16()
    weights = torch.rand(idx.shape, device=DEVICE, generator=g) + 0.05
    return start, total, checkpoint, (x, idx, weights / weights.sum(-1, keepdim=True) * 1.5)


def _vllm_moe_runs(experts, inputs, count):
    """`count` eager outputs, then `count` CUDA-graph replays of one capture on the same inputs."""
    eager = [experts(*inputs).clone() for _ in range(count)]
    static = [t.clone() for t in inputs]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        experts(*static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = experts(*static)
    replays = []
    for _ in range(count):
        captured.fill_(float("nan"))
        graph.replay()
        replays.append(captured.clone())
    torch.cuda.synchronize()
    return eager, replays


@pytest.mark.parametrize("layout,tokens", _VLLM_ATOMIC_SHAPES)
def test_vllm_moe_port_deterministic(layout, tokens):
    """Deterministic mode: repeated eager runs and CUDA-graph replays are bit-identical, and every stage still matches
    the vLLM recipe."""
    pytest.importorskip("humming", reason="humming-kernels is an engine image layer (infra/h200/resin_app.py)")
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    start, total, checkpoint, inputs = _vllm_moe_k4_case(layout, tokens, seed=43)
    experts = VllmHummingExperts(*(t.clone() for t in checkpoint), start=start, num_experts=total, swiglu_limit=10.0,
                                 deterministic=True)
    eager, replays = _vllm_moe_runs(experts, inputs, 5)
    eager_equal = all(torch.equal(out, eager[0]) for out in eager)
    replays_equal = all(torch.equal(out, eager[0]) for out in replays)
    out, stages = _vllm_moe_stage_errors(experts, checkpoint, *inputs, start)
    err_v = rel_l2(out, ref_vllm_moe(*inputs, *checkpoint, start=start, limit=10.0))
    record("K4_vllm_moe_port_deterministic", layout=layout, tokens=tokens, rows=inputs[0].shape[0],
           eager_equal=eager_equal,
           replays_equal=replays_equal, stages=stages, rel_l2_vs_vllm_recipe=err_v,
           tol={"gemm": VLLM_GEMM_TOL, "act": VLLM_ACT_TOL, "e2e": VLLM_E2E_TOL})
    assert eager_equal and replays_equal
    assert stages["input_fp8_exact"] and stages["combine_rel_l2"] < 1e-6, stages
    assert stages["w13_gemm_rel_l2"] < VLLM_GEMM_TOL and stages["w2_gemm_rel_l2"] < VLLM_GEMM_TOL, stages
    assert stages["swiglu_fp8_rel_l2"] < VLLM_ACT_TOL and err_v < VLLM_E2E_TOL, stages


def test_vllm_moe_port_nondeterministic_control():
    """Negative control for the test above: the default (stream-K) kernels do produce run-to-run differences, so the
    deterministic mode's bit-identity check removes real nondeterminism rather than passing trivially. Required on at
    least one atomic shape; every shape's distinct/runs count is recorded as information. Variation comes from the
    arrival order of atomic BF16 partials and is rare on the 768-token shapes (ep4-768: 1/16, 2/16, 2/32;
    etp576-768: 2/16, 1/64 distinct outputs at gate/batch4), common on the others (16/16), so a per-shape requirement
    failed by chance. A forced-divergence control per shape is lane K's follow-up."""
    pytest.importorskip("humming", reason="humming-kernels is an engine image layer (infra/h200/resin_app.py)")
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    counts = {}
    for layout, tokens in _VLLM_ATOMIC_SHAPES:
        start, total, checkpoint, inputs = _vllm_moe_k4_case(layout, tokens, seed=43)
        experts = VllmHummingExperts(*(t.clone() for t in checkpoint), start=start, num_experts=total,
                                     swiglu_limit=10.0)
        eager, replays = _vllm_moe_runs(experts, inputs, 8)
        distinct = len({out.cpu().numpy().tobytes() for out in eager + replays})
        counts[f"{layout}-{tokens}"] = (distinct, len(eager) + len(replays))
        record("K4_vllm_moe_port_nondeterministic_control", layout=layout, tokens=tokens, rows=inputs[0].shape[0],
               distinct_outputs=distinct, runs=len(eager) + len(replays))
    assert any(distinct > 1 for distinct, _ in counts.values()), counts


# ------------------------------------------------------------------------------- K4 MoE, vLLM port, EP padding ids
def _with_padding_ids(idx, total, seed):
    """Dispatch-shaped routing: Resin's EP transport fills the slots it does not deliver with the id `total`
    (num_experts, expert_parallel_kernels._routes), and capacity padding rows carry no delivered slot at all."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    padded = idx.clone()
    padded[torch.rand(idx.shape, device=DEVICE, generator=g) < 0.4] = total
    padded[-4:] = total
    return padded


def _guard_expert_map(experts):
    """Back expert_map with one more element, holding local expert 0, so that a read at index num_experts takes a
    wrong but deterministic route instead of reading whatever follows the buffer."""
    guarded = torch.cat((experts.expert_map, experts.expert_map.new_zeros(1)))
    experts.expert_map = guarded[:-1]


@pytest.mark.parametrize("planted", [False, True])
@pytest.mark.parametrize("layout", ["ep4", "etp576"])
def test_vllm_moe_port_padding_ids(layout, planted, monkeypatch):
    """Routes with Resin's padding id num_experts are not routes: the output matches ref_vllm_moe and rows without a
    delivered slot are 0. planted=True is the negative control: the routing and combine kernels accept one id more
    (num_experts itself, the bug this guards against); the layer's settings and plan sizes stay as they are."""
    pytest.importorskip("humming", reason="humming-kernels is an engine image layer (infra/h200/resin_app.py)")
    from resin_models_cuda.deepseek_v41 import vllm_moe

    (local, start, total, _), checkpoint, (x, idx, weights) = _vllm_moe_case(layout, 157, seed=43)
    idx = _with_padding_ids(idx, total, seed=5)
    experts = vllm_moe.VllmHummingExperts(*(t.clone() for t in checkpoint), start=start, num_experts=total,
                                          swiglu_limit=10.0)
    _guard_expert_map(experts)
    if planted:
        # One id more for both kernels; the wider bound only enlarges the plan buffers, which are read up to the padded
        # count.
        align, combine = vllm_moe.moe_align_block_size, vllm_moe.moe_fused_mul_sum
        monkeypatch.setattr(vllm_moe, "moe_align_block_size",
                            lambda ids, block, experts, *rest, **kw: align(ids, block, experts + 1, *rest, **kw))
        monkeypatch.setattr(vllm_moe, "moe_fused_mul_sum", lambda *args: combine(*args[:-1], args[-1] + 1))
    out = experts(x, idx, weights)
    err = rel_l2(out, ref_vllm_moe(x, idx, weights, *checkpoint, start=start, limit=10.0))
    no_route = ~((idx >= start) & (idx < start + local)).any(-1)
    zero_rows = bool((out[no_route] == 0).all())
    record("K4_vllm_moe_port_padding_ids", layout=layout, planted=planted, rel_l2_vs_vllm_recipe=err,
           rows_without_route=int(no_route.sum()), zero_rows=zero_rows, tol=VLLM_E2E_TOL)
    passed = err < VLLM_E2E_TOL and zero_rows
    assert passed != planted


# ------------------------------------------------------------------------------- K4 MoE, engine path (RoutedExperts)
def _routed_experts_source(checkpoint, start, total, limit=10.0):
    """The MoEWeights attributes RoutedExperts reads, over checkpoint-layout FP4 experts."""
    from types import SimpleNamespace

    w13, s13, w2, s2 = (t.clone() for t in checkpoint)
    local = w13.shape[0]
    return SimpleNamespace(
        n_routed_experts=total, experts_start_idx=start, experts_end_idx=start + local, n_local_experts=local,
        swiglu_limit=limit, _fused_fp4=True, _fused_w13_weight=w13.view(torch.float4_e2m1fn_x2),
        _fused_w13_scale=s13.view(torch.float8_e8m0fnu), _fused_w2_weight=w2.view(torch.float4_e2m1fn_x2),
        _fused_w2_scale=s2.view(torch.float8_e8m0fnu), _fused_clamp_limits=torch.full((local,), limit, device=DEVICE),
        _fused_output_scales=torch.ones(local, device=DEVICE))


@pytest.mark.parametrize("selection", ["default", "vllm", "vllm_stream_k"])
@pytest.mark.parametrize("layout", ["ep4", "etp576"])
def test_routed_experts_local_hopper_moe_selection(layout, selection, monkeypatch):
    """RoutedExperts.local on Hopper with the routed-expert backend chosen as the runner chooses it (environment ->
    vllm_moe.selected / importable / deterministic -> cuda.agree_hopper_moe -> RoutedExperts), on dispatch-shaped
    inputs: Resin's padding id in undelivered slots, padding rows, and fp32 partials as under EP dispatch. "vllm" runs
    the deterministic kernels (the default); "vllm_stream_k" is the ARC_HOPPER_MOE_DETERMINISTIC=0 opt-out."""
    if selection != "default":
        pytest.importorskip("humming", reason="humming-kernels is an engine image layer (infra/h200/resin_app.py)")
    elif layout == "etp576":
        pytest.skip("the W4A16 stand-in needs K % 128 == 0 (expert TP 576 columns)")
    from resin_models_cuda.deepseek_v41 import vllm_moe
    from resin_models_cuda.deepseek_v41.cuda import agree_hopper_moe
    from resin_models_cuda.deepseek_v41.experts import RoutedExperts
    from resin_models_cuda.deepseek_v41.hopper import ref_moe_reference

    monkeypatch.delenv("ARC_HOPPER_MOE", raising=False)
    monkeypatch.delenv("ARC_HOPPER_MOE_DETERMINISTIC", raising=False)
    if selection != "default":
        monkeypatch.setenv("ARC_HOPPER_MOE", "vllm")
    if selection == "vllm_stream_k":
        monkeypatch.setenv("ARC_HOPPER_MOE_DETERMINISTIC", "0")
    use_vllm, deterministic = agree_hopper_moe(
        selected=vllm_moe.selected(), available=vllm_moe.importable(), deterministic=vllm_moe.deterministic())
    (local, start, total, _), checkpoint, (x, idx, weights) = _vllm_moe_case(layout, 157, seed=43)
    idx = _with_padding_ids(idx, total, seed=5)
    layer = RoutedExperts(_routed_experts_source(checkpoint, start, total), reduce=lambda value: value, block_size=32,
                          scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu, vllm_moe=use_vllm,
                          vllm_moe_deterministic=deterministic)
    # local() under EP dispatch returns fp32 partials; the transport itself is not part of this test.
    layer.dispatch = object()
    out = layer.local(x, idx, weights)
    no_route = ~((idx >= start) & (idx < start + local)).any(-1)
    if selection == "default":
        ref = ref_moe_reference(x, idx, weights, *checkpoint, start=start, limit=10.0, quantize_intermediate=False)
        tol = 1e-2  # the W4A16 stand-in against the BF16-intermediate reference (test_w4a16_moe)
    else:
        ref, tol = ref_vllm_moe(x, idx, weights, *checkpoint, start=start, limit=10.0), VLLM_E2E_TOL
    err = rel_l2(out, ref)
    repeat_equal = bool(torch.equal(layer.local(x, idx, weights), out))
    record("K4_routed_experts_local_selection", layout=layout, selection=selection, use_vllm=layer.use_vllm,
           dtype=str(out.dtype), rel_l2=err, tol=tol, zero_rows=bool((out[no_route] == 0).all()),
           repeat_equal=repeat_equal)
    assert layer.use_vllm == (selection != "default") and out.dtype == torch.float32
    assert err < tol and bool((out[no_route] == 0).all())
    if selection != "default":
        assert layer.vllm_experts.deterministic == (selection == "vllm")
    if selection == "vllm":
        assert repeat_equal


def test_candidate_scoring_gpu_fallback(monkeypatch):
    """candidate_index's full-path fallback on the real kernels (DeepGEMM sm_90, DeepSelect), at 40,003 keys: request
    0's index keys are drawn from 12 distinct rows with scale 1, so exact ties straddle the 512th logit in its rows,
    and request 1's keys stay random.
      decode    tie rows go to the fallback next to settled rows of length 0; then rows forced to the fallback
                (alternate rows, every row). The int32 output equals the full path's every time;
      prefill   64 rows per request, keys not a multiple of 8, compact groups of 3 rows (off DeepGEMM's 4-row query
                blocks): compact logits bitwise equal to one full call's at the candidate keys, group by group; the
                output equals the full path's at the same budget (the fallback's chunks are the full path's), with the
                64-key block table and with the engine page table."""
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.attention import _cos_sin

    ctx = 40003
    env = _vllm_index_engine(2, ctx, seed=19)
    cache, cos_sin = env.cache, _cos_sin(env.freqs)
    g = torch.Generator(device=DEVICE).manual_seed(23)
    blocks, per_page = cache.index_blocks(5)

    def quantized(positions):
        rows = positions.numel()
        chan = torch.exp(0.5 * torch.randn(32, 128, generator=g, device=DEVICE))
        q = (torch.randn(rows, 32, 128, generator=g, device=DEVICE) * chan).bfloat16()
        w = torch.randn(rows, 32, generator=g, device=DEVICE).bfloat16()
        return V.quantize_index_q(q, positions.flatten(), cos_sin, w, 128 ** -0.5 * 32 ** -0.5)

    # request 0's index blocks: 12 distinct FP8 rows, scale 1
    first = V.fp8_block_table(cache.prepare_metadata(torch.tensor([[ctx - 1], [ctx - 1]], device=DEVICE,
                                                                  dtype=torch.int32)).block_tables, 1, per_page)[0]
    ids = first[first >= 0].long().unique()
    base = (torch.randn(12, 128, generator=g, device=DEVICE) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
    tied = torch.empty(ids.numel(), 8448, dtype=torch.uint8, device=DEVICE)
    tied[:, :8192] = base[torch.randint(0, 12, (ids.numel() * 64,), generator=g, device=DEVICE)].view(-1, 8192)
    tied[:, 8192:] = torch.ones(ids.numel(), 64, device=DEVICE).view(torch.uint8)
    blocks.view(blocks.shape[0], -1)[ids] = tied

    real_check, counts = C.unsettled_rows, []

    def spy(*args):
        rows = real_check(*args)
        counts.append(int(rows.sum()))
        return rows

    monkeypatch.setattr(C, "unsettled_rows", spy)

    # decode / verify rows
    positions = torch.tensor([[c - 6 + j for j in range(6)] for c in (ctx, ctx - 7919)], device=DEVICE,
                             dtype=torch.int32)
    metadata = cache.prepare_metadata(positions)
    lengths = metadata.klen[1].flatten().int().contiguous()
    table = V.fp8_block_table(metadata.block_tables, 1, per_page)
    width = -(-(ctx + 64) // 1024) * 1024
    rows = lengths.numel()
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], 64, deep_gemm.get_num_sms())
    candidates = torch.empty(rows, 2048, dtype=torch.int32, device=DEVICE)
    V.decode_select(*quantized(positions), blocks, table, lengths, schedule, width, 512, candidate_out=candidates)
    q8, wo = quantized(positions)
    ref = V.decode_select(q8, wo, blocks, table, lengths, schedule, width, 512, candidates=candidates)
    decode = {"ties": torch.equal(C.decode_select(q8, wo, blocks, table, lengths, width, 512, candidates, 8, {}),
                                  ref)}
    tie_rows = counts[-1]
    for name, forced in (("alternate", torch.arange(rows, device=DEVICE) % 2 == 0),
                         ("every", torch.ones(rows, dtype=torch.bool, device=DEVICE))):
        monkeypatch.setattr(C, "unsettled_rows", lambda *args, forced=forced: forced.clone())
        decode[name] = torch.equal(C.decode_select(q8, wo, blocks, table, lengths, width, 512, candidates, 8, {}),
                                   ref)
    monkeypatch.setattr(C, "unsettled_rows", spy)

    # prefill: 64 rows per request
    chunk = 64
    p_positions = torch.stack([torch.arange(c - chunk, c, device=DEVICE, dtype=torch.int32)
                               for c in (ctx, ctx - 7919)])
    p_metadata = cache.prepare_metadata(p_positions)
    p_lengths = p_metadata.klen[1].flatten().int().contiguous()
    request_lengths = p_lengths.view(2, chunk).amax(1).contiguous()
    k, k_scale = V.gather_fp8_index(blocks, per_page, p_metadata.block_tables, chunk, request_lengths, 1, ctx)
    starts = (torch.arange(2 * chunk, device=DEVICE, dtype=torch.int32) // chunk) * ctx
    p_candidates = torch.empty(2 * chunk, 2048, dtype=torch.int32, device=DEVICE)
    V.prefill_select(*quantized(p_positions), k, k_scale, starts, p_lengths, ctx, 512, candidate_out=p_candidates)
    pq, pw = quantized(p_positions)
    p_table = V.fp8_block_table(p_metadata.block_tables, 1, per_page)
    full = deep_gemm.fp8_fp4_mqa_logits((pq, None), (k, k_scale), pw, starts, starts + p_lengths, ctx)
    bitwise = True
    for r0 in range(0, 2 * chunk, 3):
        r1 = min(2 * chunk, r0 + 3)
        plan = C.order_candidates(p_candidates[r0:r1], p_lengths[r0:r1], 8)
        ck, ck_scale = C.gather_contiguous(blocks, p_table[r0:r1], plan, p_lengths[r0:r1])
        compact_starts = torch.arange(r1 - r0, device=DEVICE, dtype=torch.int32) * plan.width
        compact = deep_gemm.fp8_fp4_mqa_logits((pq[r0:r1], None), (ck, ck_scale), pw[r0:r1], compact_starts,
                                               compact_starts + plan.keys, plan.width)
        bitwise &= _compact_matches_full(compact, full[r0:r1], plan)
    del full
    budget = 3 * 2048 * 8 * 136  # compact groups of 3 rows; fallback chunks of budget // 4 // (2 * ctx) rows
    p_ref = V.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, candidates=p_candidates,
                             budget_bytes=budget)
    p_ref_default = V.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, candidates=p_candidates)
    counts.clear()
    p_got = C.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, p_candidates, 8, blocks, p_table,
                             budget_bytes=budget)
    prefill_tie_rows = sum(counts)
    p_got_pages = C.prefill_select(pq, pw, k, k_scale, starts, p_lengths, ctx, 512, p_candidates, 8, blocks,
                                   p_metadata.block_tables, tokens_per_page=128, blocks_per_page=per_page,
                                   budget_bytes=budget)
    prefill = {"same_budget": torch.equal(p_got, p_ref), "page_table": torch.equal(p_got_pages, p_ref),
               "full_path_budget_invariant": torch.equal(p_ref, p_ref_default)}
    record("K2_candidate_scoring_fallback", ctx=ctx, decode=decode, decode_tie_rows=tie_rows, decode_rows=rows,
           prefill=prefill, prefill_tie_rows=prefill_tie_rows, prefill_rows=2 * chunk,
           prefill_logits_bitwise_odd_groups=bitwise,
           topk_overlap={"decode": _vllm_agreement(C.decode_select(q8, wo, blocks, table, lengths, width, 512,
                                                                   candidates, 8, {}), _vllm_sets(ref)),
                         "prefill": _vllm_agreement(p_got, _vllm_sets(p_ref))})
    assert 0 < tie_rows < rows and prefill_tie_rows > 0, "the tie-heavy request must send rows to the fallback"
    assert bitwise, "DeepGEMM prefill logits depend on row or key position: the setting must stay off"
    assert all(decode.values()) and prefill["same_budget"] and prefill["page_table"]


@pytest.mark.parametrize("m,n,k,groups", [(96, 4608, 5120, 1), (96, 1024, 4096, 8), (192, 5120, 8192, 1),
                                          (192, 32768, 1280, 1), (96, 300, 544, 1), (256, 5120, 2304, 1),
                                          (4096, 1792, 5120, 1)])
def test_native_block32_many_rows(m, n, k, groups, monkeypatch):
    """RESIN_M_FP8_MANY_ROWS (lane v2, 2026-12-04): above 64 rows the activations are cast once and the FP8 MMA with
    per-32 promotion runs on 128-row tiles, in place of the BF16 copies of weights and activations. Against the fp64
    checkpoint recipe within the kernel's own bound (BLOCK32_RATIO, as the swap-AB path at <= 64 rows), and the same
    bits as the swap-AB kernel casting inside every CTA on the same tiles (one K split each, the same order)."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "1")
    monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS_MAX", "4096")
    lane_m.flag.cache_clear()
    try:
        x, w, s = _block32_problem(m, n, k, groups=groups, seed=m + n + k)
        gemm = k3.Fp8Block32Gemm(w, s)
        cfg = k3.plan(m, n, k, groups, gemm.num_sms)
        assert cfg.quant_once and not cfg.dequant and cfg.block_m == k3.MANY_ROWS_BLOCK_M
        out = gemm(x)
        errors = _block32_errors(out, _block32_exact(x, w, s))
        one = cfg._replace(splits=1)
        same = bool(torch.equal(gemm(x, config=one), gemm(x, config=one._replace(quant_once=False))))
        record("K3_native_many_rows", m=m, n=n, k=k, groups=groups, config=list(cfg), **errors,
               tol_ratio=BLOCK32_RATIO, same_bits_as_cast_in_cta=same)
        assert errors["finite"] and errors["ratio"] < BLOCK32_RATIO and same
    finally:
        lane_m.flag.cache_clear()


def test_native_block32_many_rows_switch(monkeypatch):
    """The switch off (the default) keeps the BF16-copy path above 64 rows; on, it changes only 65..MAX rows."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    try:
        monkeypatch.delenv("RESIN_M_FP8_MANY_ROWS", raising=False)
        lane_m.flag.cache_clear()
        assert k3.plan(96, 4608, 5120, 1, 132).dequant
        monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "1")
        lane_m.flag.cache_clear()
        assert k3.plan(16, 4608, 5120, 1, 132) == k3.plan(16, 4608, 5120, 1, 132)._replace(quant_once=False)
        assert k3.plan(96, 4608, 5120, 1, 132).quant_once and k3.plan(4096, 4608, 5120, 1, 132).dequant
    finally:
        lane_m.flag.cache_clear()


@pytest.mark.parametrize("m,n,k", [(16, 4608, 5120), (96, 5120, 8192), (192, 32768, 1280), (96, 25600, 6144),
                                   (4096, 4608, 5120), (96, 1792, 5120)])
def test_native_block32_humming(m, n, k, monkeypatch):
    """RESIN_M_FP8_HUMMING (lane v2, 2026-12-04): one-group projections with N x K >= HUMMING_MIN_NK run vLLM v0.33's
    Hopper path (Humming W8A16 on e4m3 weights with per-row per-32 UE8M0 scales). Against the fp64 product of the BF16
    inputs and the exact weights within the BF16 rounding bound (W8A16 does not apply the checkpoint's activation
    cast: its distance from the checkpoint recipe is recorded, its quality is the benchmark gate's); smaller
    projections keep the block-32 kernels; a prequantized input (e4m3 codes with UE8M0 scales) gives the same output
    as its BF16 values."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
    lane_m.flag.cache_clear()
    try:
        x, w, s = _block32_problem(m, n, k, seed=m + n)
        exact_w = w.double() * torch.exp2(s.double() - 127).repeat_interleave(32, 1)[:, :n].repeat_interleave(32, 2)
        w16 = torch.einsum("mgk,gnk->mgn", x.double(), exact_w)
        gemm = k3.Fp8Block32Gemm(w.clone(), s)
        wide = n * k >= k3.HUMMING_MIN_NK
        assert (gemm.humming is not None) == wide
        out = gemm(x[:, 0])
        errors = _block32_errors(out, w16)
        recipe = _block32_errors(out, _block32_exact(x, w, s))
        record("K3_native_humming", m=m, n=n, k=k, wide=wide, **errors,
               rel_l2_vs_checkpoint_recipe=recipe["rel_l2_vs_exact"], tol_ratio=BLOCK32_RATIO)
        if wide:
            assert errors["finite"] and errors["ratio"] < 2.0  # one BF16 rounding of the output, FP32 accumulation
            blocks = x[:, 0].float().unflatten(-1, (-1, 32))
            e = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 448.0))
            q = (blocks / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            pre = gemm(q.flatten(-2), (e + 127).to(torch.uint8))
            vals = (q.float() * torch.exp2(e)[..., None]).flatten(-2).bfloat16()
            assert torch.equal(pre, gemm(vals))
        else:
            assert errors["finite"] and recipe["ratio"] < BLOCK32_RATIO
    finally:
        lane_m.flag.cache_clear()


def test_native_block32_humming_row_cap(monkeypatch):
    """RESIN_M_FP8_HUMMING_MAX_ROWS: a K < HUMMING_CAP_K projection keeps its checkpoint layout, runs Humming W8A16 up
    to the cap and the block-32 kernels above it (the checkpoint recipe's error there); a wide-K projection is not
    capped."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_MAX_ROWS", "512")
    lane_m.flag.cache_clear()
    try:
        x, w, s = _block32_problem(4096, 32768, 1280, seed=5)
        gemm = k3.Fp8Block32Gemm(w.clone(), s)
        assert gemm.humming is not None and gemm.humming_max_rows == 512
        exact_w = w.double() * torch.exp2(s.double() - 127).repeat_interleave(32, 1)[:, :32768].repeat_interleave(32, 2)
        small = gemm(x[:96, 0])
        w16 = torch.einsum("mgk,gnk->mgn", x[:96].double(), exact_w)
        assert _block32_errors(small, w16)["ratio"] < 2.0  # Humming W8A16 at 96 rows
        big = gemm(x[:, 0])
        recipe = _block32_errors(big, _block32_exact(x, w, s))
        record("K3_native_humming_cap", **recipe, tol_ratio=BLOCK32_RATIO)
        assert recipe["ratio"] < BLOCK32_RATIO  # the block-32 path at 4,096 rows, on the kept checkpoint weights
        wide = k3.Fp8Block32Gemm(*_block32_problem(16, 4608, 5120, seed=6)[1:])
        assert wide.humming_max_rows is None
    finally:
        lane_m.flag.cache_clear()


@pytest.mark.parametrize("m,n,k", [(16, 4608, 5120), (96, 5120, 8192), (96, 32768, 1280), (192, 25600, 6144),
                                   (192, 5120, 15360)])
def test_native_block32_humming_ordered_stream_k(m, n, k, monkeypatch):
    """RESIN_M_FP8_HUMMING_ORDERED (lane v2, 2026-12-04 11:40): Humming's stream-K with every tile's slices added in
    slice order gives the same bits on every call and in a CUDA graph replay (the engine's capture check refused the
    unordered stream-K: 281 of 352 draft tokens differed between replay and eager), within the W8A16 bound of the
    exact product."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_INVARIANT", "0")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_ORDERED", "1")
    lane_m.flag.cache_clear()
    try:
        x, w, s = _block32_problem(m, n, k, seed=m + n + 1)
        gemm = k3.Fp8Block32Gemm(w.clone(), s)
        assert gemm.humming is not None and gemm.humming.include is not None
        exact_w = w.double() * torch.exp2(s.double() - 127).repeat_interleave(32, 1)[:, :n].repeat_interleave(32, 2)
        w16 = torch.einsum("mgk,gnk->mgn", x.double(), exact_w)
        inp = x[:, 0].contiguous()
        first = gemm(inp)
        errors = _block32_errors(first, w16)
        runs = [gemm(inp) for _ in range(20)]
        eager_equal = all(torch.equal(r, first) for r in runs)
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            gemm(inp)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            captured = gemm(inp)
        replays = []
        for _ in range(10):
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            replays.append(bool(torch.equal(captured, first)))
        record("K3_native_humming_ordered", m=m, n=n, k=k, **errors, eager_equal=eager_equal,
               graph_equal=all(replays), tol_ratio=2.0)
        assert errors["finite"] and errors["ratio"] < 2.0
        assert eager_equal and all(replays)
    finally:
        lane_m.flag.cache_clear()
