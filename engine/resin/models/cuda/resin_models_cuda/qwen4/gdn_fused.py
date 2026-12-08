"""Fused Qwen4 Gated DeltaNet decode: one merged input GEMV, two Triton kernels, out_proj.

The unfused decode layer runs four input projections (qkv, z, a, b), the causal
convolution step, the recurrence, about ten torch ops for the gated RMSNorm and
out_proj. Here the four projection weights are one ``[12352, 2048]`` BF16 tensor
(the separate ``Linear`` weights are row views of it, so prefill is unchanged and
no memory is added), read by one GEMM. Two kernels follow:

* ``_conv_kernel``: the width-4 depthwise convolution step + SiLU over the
  qkv columns of the merged projection, shifting each row's window in place
  (one program owns each channel, so the in-place shift has no cross-program
  race).
* ``_recurrence_norm_kernel``: one program per (row, value head) over the whole
  [K, V] FP32 state: q/k L2 norm, decay and beta, the delta-rule update (state
  read once, written once), the output's BF16 rounding, then the gated RMSNorm
  with z, written as the BF16 input of out_proj.

The math and every rounding point follow the unfused path
(``qwen3_5.gdn_decode`` + ``Qwen4GatedRMSNorm``): FP32 recurrence, BF16 rounding
of the convolution output, of sigmoid(beta), of the core output, of the
normalized row and of its weight product.

PDL: both kernels execute ``griddepcontrol.wait`` before reading anything a
predecessor wrote and trigger their dependents right after it, so they may be
launched as programmatic dependents (``RESIN_QWEN4_GDN_PDL=1``).
"""

# No `from __future__ import annotations`: Triton 3.2's interpreter finds constexpr parameters only by evaluated
# annotations, and the CPU test runs these kernels there.
import os
from typing import TYPE_CHECKING, Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

if TYPE_CHECKING:  # type only: keeps this module importable without the engine's native build
    from resin_models_cuda.qwen3_5.cache import RecurrentStatePool

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    HAS_GDC = True
except ImportError:  # older Triton: no PDL intrinsics; PDL launch then raises below
    HAS_GDC = False

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass


def _env_switch(name: str) -> bool:
    raw = os.environ.get(name, "0").strip()
    if raw not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


def fused_decode_enabled() -> bool:
    """``RESIN_QWEN4_GDN_FUSED=1`` routes Qwen4 GDN decode through this module."""
    return _env_switch("RESIN_QWEN4_GDN_FUSED")


def pdl_enabled() -> bool:
    enabled = _env_switch("RESIN_QWEN4_GDN_PDL")
    if enabled and not HAS_GDC:
        raise RuntimeError("RESIN_QWEN4_GDN_PDL=1 but this Triton has no gdc_wait")
    return enabled


@triton.jit
def _conv_kernel(
    proj,
    proj_stride,
    weight,
    states,
    source,
    destination,
    layer_offset,
    out,
    C: tl.constexpr,
    W: tl.constexpr,
    BC: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """One causal depthwise-conv step + SiLU on proj[:, :C]; shifts the window in place."""
    tl.static_assert(W == 4, "Qwen4 GDN uses a width-4 convolution")
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    src = states + tl.load(source + i_n) + layer_offset + o_c * (W - 1)
    dst = states + tl.load(destination + i_n) + layer_offset + o_c * (W - 1)
    b_x = tl.load(proj + i_n.to(tl.int64) * proj_stride + o_c, valid, other=0)
    s0 = tl.load(src, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    acc = s0.to(tl.float32) * tl.load(weight + o_c * W, valid, other=0).to(tl.float32)
    acc += s1.to(tl.float32) * tl.load(weight + o_c * W + 1, valid, other=0).to(tl.float32)
    acc += s2.to(tl.float32) * tl.load(weight + o_c * W + 2, valid, other=0).to(tl.float32)
    acc += b_x.to(tl.float32) * tl.load(weight + o_c * W + 3, valid, other=0).to(tl.float32)
    tl.debug_barrier()
    tl.store(dst, s1, valid)
    tl.store(dst + 1, s2, valid)
    tl.store(dst + 2, b_x, valid)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(
        out + i_n.to(tl.int64) * C + o_c,
        (acc * tl.sigmoid(acc)).to(out.dtype.element_ty),
        valid,
    )


@triton.jit
def _recurrence_norm_kernel(
    mixed,
    proj,
    proj_stride,
    A_log,
    dt_bias,
    norm_weight,
    states,
    source,
    destination,
    layer_offset,
    out,
    scale,
    eps,
    Z_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    i_nh = tl.program_id(0)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    head = i_hv * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    src = tl.load(source + i_n) + layer_offset + head
    dst = tl.load(destination + i_n) + layer_offset + head
    b_h = tl.load(states + src + tile)

    row = mixed + i_n.to(tl.int64) * (2 * H * K + HV * V)
    b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
    b_k = tl.load(row + H * K + i_h * K + o_k).to(tl.float32)
    b_v = tl.load(row + 2 * H * K + i_hv * V + o_v).to(tl.float32)
    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

    prow = proj + i_n.to(tl.int64) * proj_stride
    b_beta = tl.sigmoid(tl.load(prow + B_OFF + i_hv).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + tl.load(dt_bias + i_hv).to(tl.float32)
    A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    b_h *= tl.exp(b_g)
    b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
    b_h += b_k[:, None] * b_v[None, :]
    tl.store(states + dst + tile, b_h)
    b_o = tl.sum(b_h * b_q[:, None], 0).to(tl.bfloat16).to(tl.float32)

    # Gated RMSNorm (Qwen4GatedRMSNorm): rounding points as in the torch module.
    rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
    normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
    normed = (tl.load(norm_weight + o_v).to(tl.float32) * normed).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(prow + Z_OFF + i_hv * V + o_v).to(tl.float32)
    tl.store(
        out + (i_n.to(tl.int64) * HV + i_hv) * V + o_v,
        (normed * tl.sigmoid(gate)).to(out.dtype.element_ty),
    )


def gdn_fused_decode(
    proj: Tensor,
    conv_weight: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    norm_weight: Tensor,
    eps: float,
    pool: "RecurrentStatePool",
    linear_layer: int,
    *,
    num_key_heads: int,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
) -> Tensor:
    """proj: [B, conv_dim + HV*V + 2*HV] = [qkv | z | a | b] of the merged GEMM.

    Updates the row's convolution window and recurrent state in the arena and
    returns the gated-normed core [B, HV*V] (BF16), the input of out_proj.
    """
    batch = proj.shape[0]
    conv_dim = 2 * num_key_heads * key_dim + num_value_heads * value_dim
    value_total = num_value_heads * value_dim
    if proj.shape[1] != conv_dim + value_total + 2 * num_value_heads or proj.stride(1) != 1:
        raise ValueError(f"merged GDN projection has shape {tuple(proj.shape)}")
    if pool.convolution_states is None or pool.convolution_source is None or pool.convolution_destination is None:
        raise ValueError("fused GDN decode needs the pooled convolution windows")
    use_pdl = pdl_enabled()
    pdl = {"launch_pdl": True} if use_pdl else {}
    width = conv_weight.shape[-1]
    mixed = torch.empty((batch, conv_dim), dtype=proj.dtype, device=proj.device)
    block = 1024
    cast(Any, _conv_kernel)[(triton.cdiv(conv_dim, block), batch)](
        proj,
        proj.stride(0),
        conv_weight,
        pool.convolution_states,
        pool.convolution_source,
        pool.convolution_destination,
        linear_layer * pool.convolution_layer_stride,
        mixed,
        C=conv_dim,
        W=width,
        BC=block,
        USE_PDL=use_pdl,
        num_warps=4,
        **pdl,
    )
    out = torch.empty((batch, value_total), dtype=proj.dtype, device=proj.device)
    source, destination, layer_offset = pool.for_layer(linear_layer)
    cast(Any, _recurrence_norm_kernel)[(batch * num_value_heads,)](
        mixed,
        proj,
        proj.stride(0),
        A_log,
        dt_bias,
        norm_weight,
        pool.states,
        source,
        destination,
        layer_offset,
        out,
        key_dim**-0.5,
        eps,
        Z_OFF=conv_dim,
        A_OFF=conv_dim + value_total,
        B_OFF=conv_dim + value_total + num_value_heads,
        H=num_key_heads,
        HV=num_value_heads,
        K=key_dim,
        V=value_dim,
        USE_PDL=use_pdl,
        num_warps=8,
        **pdl,
    )
    return out


@triton.jit
def _conv_verify_kernel(
    proj,
    proj_stride,
    weight,
    states,
    source,
    layer_offset,
    pending_conv,
    out,
    T: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BC: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """T-token causal depthwise conv + SiLU on proj[:, :, :C] without mutating conv state."""
    tl.static_assert(W == 4, "Qwen4 GDN uses a width-4 convolution")
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    w0 = tl.load(weight + o_c * W, valid, other=0).to(tl.float32)
    w1 = tl.load(weight + o_c * W + 1, valid, other=0).to(tl.float32)
    w2 = tl.load(weight + o_c * W + 2, valid, other=0).to(tl.float32)
    w3 = tl.load(weight + o_c * W + 3, valid, other=0).to(tl.float32)
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    src = states + tl.load(source + i_n) + layer_offset + o_c * (W - 1)
    s0 = tl.load(src, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    for t in tl.static_range(T):
        row_idx = i_n.to(tl.int64) * T + t
        b_x = tl.load(proj + row_idx * proj_stride + o_c, valid, other=0)
        tl.store(pending_conv + row_idx * C + o_c, b_x, valid)
        acc = (
            s0.to(tl.float32) * w0
            + s1.to(tl.float32) * w1
            + s2.to(tl.float32) * w2
            + b_x.to(tl.float32) * w3
        )
        acc = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(
            out + row_idx * C + o_c,
            (acc * tl.sigmoid(acc)).to(out.dtype.element_ty),
            valid,
        )
        s0 = s1
        s1 = s2
        s2 = b_x


@triton.jit
def _recurrence_verify_splitv_kernel(
    mixed,
    proj,
    proj_stride,
    A_log,
    dt_bias,
    states,
    source,
    destination,
    layer_offset,
    pending,
    pending_batch_stride,
    out,
    scale,
    Z_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Split-V (BV=32) T-token GDN verification recurrence with deferred commit pending buffer."""
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    head = i_hv * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    src = tl.load(source + i_n) + layer_offset + head
    dst = tl.load(destination + i_n) + layer_offset + head
    b_h = tl.load(states + src + tile)
    conv_dim: tl.constexpr = 2 * H * K + HV * V
    for t in tl.static_range(T):
        row_idx = i_n.to(tl.int64) * T + t
        row = mixed + row_idx * conv_dim
        b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(row + H * K + i_h * K + o_k).to(tl.float32)
        b_v = tl.load(row + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        prow = proj + row_idx * proj_stride
        b_beta = (
            tl.sigmoid(tl.load(prow + B_OFF + i_hv).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + bias
        b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        if t > 0:
            slot = (
                pending
                + i_n.to(tl.int64) * pending_batch_stride
                + ((t - 1) * HV + i_hv).to(tl.int64) * (K + V + 2)
            )
            if i_v == 0:
                tl.store(slot + o_k, b_k)
                tl.store(slot + K + V, b_g)
                tl.store(slot + K + V + 1, b_beta)
            tl.store(slot + K + o_v, b_v)
        b_h *= tl.exp(b_g)
        b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
        b_h += b_k[:, None] * b_v[None, :]
        if t == 0:
            tl.store(states + dst + tile, b_h)
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(
            out + (row_idx * HV + i_hv) * V + o_v,
            b_o.to(out.dtype.element_ty),
        )


@triton.jit
def _gated_rms_norm_proj_kernel(
    core,
    proj,
    proj_stride,
    norm_weight,
    out,
    eps,
    Z_OFF: tl.constexpr,
    HV: tl.constexpr,
    V: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused Qwen4GatedRMSNorm reading gate directly from the strided merged projection."""
    idx = tl.program_id(0).to(tl.int64)
    bt = idx // HV
    hv = idx % HV
    o_v = tl.arange(0, V)
    w = tl.load(norm_weight + o_v).to(tl.float32)
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    b_o = tl.load(core + idx * V + o_v).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
    normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
    normed = (w * normed).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(proj + bt * proj_stride + Z_OFF + hv * V + o_v).to(tl.float32)
    tl.store(out + idx * V + o_v, (normed * tl.sigmoid(gate)).to(out.dtype.element_ty))


@triton.jit
def _recurrence_norm_verify_kernel(
    mixed,
    proj,
    proj_stride,
    A_log,
    dt_bias,
    norm_weight,
    states,
    source,
    destination,
    layer_offset,
    pending,
    pending_batch_stride,
    out,
    scale,
    eps,
    Z_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Full-V T-token GDN verification recurrence fused with Qwen4GatedRMSNorm."""
    i_nh = tl.program_id(0)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    nw = tl.load(norm_weight + o_v).to(tl.float32)
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    head = i_hv * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    src = tl.load(source + i_n) + layer_offset + head
    dst = tl.load(destination + i_n) + layer_offset + head
    b_h = tl.load(states + src + tile)
    conv_dim: tl.constexpr = 2 * H * K + HV * V
    for t in tl.static_range(T):
        row_idx = i_n.to(tl.int64) * T + t
        row = mixed + row_idx * conv_dim
        b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(row + H * K + i_h * K + o_k).to(tl.float32)
        b_v = tl.load(row + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        prow = proj + row_idx * proj_stride
        b_beta = (
            tl.sigmoid(tl.load(prow + B_OFF + i_hv).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + bias
        b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        if t > 0:
            slot = (
                pending
                + i_n.to(tl.int64) * pending_batch_stride
                + ((t - 1) * HV + i_hv).to(tl.int64) * (K + V + 2)
            )
            tl.store(slot + o_k, b_k)
            tl.store(slot + K + o_v, b_v)
            tl.store(slot + K + V, b_g)
            tl.store(slot + K + V + 1, b_beta)
        b_h *= tl.exp(b_g)
        b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
        b_h += b_k[:, None] * b_v[None, :]
        if t == 0:
            tl.store(states + dst + tile, b_h)
        b_o = tl.sum(b_h * b_q[:, None], 0).to(tl.bfloat16).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
        normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
        normed = (nw * normed).to(tl.bfloat16).to(tl.float32)
        gate = tl.load(prow + Z_OFF + i_hv * V + o_v).to(tl.float32)
        tl.store(
            out + (row_idx * HV + i_hv) * V + o_v,
            (normed * tl.sigmoid(gate)).to(out.dtype.element_ty),
        )


@triton.jit
def _gdn_commit_all_layers_kernel(
    states,
    stored,
    committed,
    accepted,
    layer_stride,
    pending,
    pending_layer_stride,
    pending_batch_stride,
    T: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    """Single-launch commit of accepted GDN updates across all linear layers."""
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    layer = tl.program_id(2)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    count = tl.load(accepted + i_n)
    if count > 0:
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        layer_off = layer.to(tl.int64) * layer_stride
        head = i_hv * K * V
        tile = o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(states + tl.load(stored + i_n) + layer_off + head + tile)
        pending_base = (
            pending
            + layer.to(tl.int64) * pending_layer_stride
            + i_n.to(tl.int64) * pending_batch_stride
        )
        for t in tl.static_range(T - 1):
            if t < count:
                slot = pending_base + (t * HV + i_hv).to(tl.int64) * (K + V + 2)
                b_k = tl.load(slot + o_k)
                b_v = tl.load(slot + K + o_v)
                b_g = tl.load(slot + K + V)
                b_beta = tl.load(slot + K + V + 1)
                b_h *= tl.exp(b_g)
                b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
                b_h += b_k[:, None] * b_v[None, :]
        tl.store(states + tl.load(committed + i_n) + layer_off + head + tile, b_h)


@triton.jit
def _conv_commit_all_layers_kernel(
    conv_states,
    conv_source,
    conv_committed,
    accepted,
    conv_layer_stride,
    conv_pending,
    pending_layer_stride,
    pending_batch_stride,
    T: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BC: tl.constexpr,
):
    """Single-launch commit of accepted GDN convolution windows across all linear layers."""
    tl.static_assert(W == 4, "Qwen4 GDN uses a width-4 convolution")
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    layer = tl.program_id(2)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    acc = tl.load(accepted + i_n)
    layer_off = layer.to(tl.int64) * conv_layer_stride
    src = conv_states + tl.load(conv_source + i_n) + layer_off + o_c * (W - 1)
    dst = conv_states + tl.load(conv_committed + i_n) + layer_off + o_c * (W - 1)
    s0 = tl.load(src, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    base = (
        conv_pending
        + layer.to(tl.int64) * pending_layer_stride
        + i_n.to(tl.int64) * pending_batch_stride
    )
    n0 = tl.where(acc == 0, s1, tl.where(acc == 1, s2, s0))
    n1 = tl.where(acc == 0, s2, s0)
    n2 = s0
    for t in tl.static_range(T):
        qt = tl.load(base + t * C + o_c, valid, other=0)
        n0 = tl.where(acc + 1 == 3 + t, qt, n0)
        n1 = tl.where(acc + 2 == 3 + t, qt, n1)
        n2 = tl.where(acc + 3 == 3 + t, qt, n2)
    tl.debug_barrier()
    tl.store(dst, n0, valid)
    tl.store(dst + 1, n1, valid)
    tl.store(dst + 2, n2, valid)


def gdn_fused_verify(
    proj: Tensor,
    conv_weight: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    norm_weight: Tensor,
    eps: float,
    pool: "RecurrentStatePool",
    linear_layer: int,
    conv_pending: Tensor,
    *,
    batch: int,
    tokens: int,
    num_key_heads: int,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
    split_v: bool = True,
    block_v: int = 32,
) -> Tensor:
    """Fused T-token GDN speculative verification on merged proj [B*T, proj_dim].

    Reads each row's pre-verify convolution state from the arena without mutating it,
    saves the T raw qkv inputs to ``conv_pending`` ([B, T, conv_dim]), runs the
    deferred-commit GDN recurrence + gated RMSNorm, and returns BF16 [B, T, HV*V].
    """
    conv_dim = 2 * num_key_heads * key_dim + num_value_heads * value_dim
    value_total = num_value_heads * value_dim
    if proj.ndim != 2 or proj.shape != (batch * tokens, conv_dim + value_total + 2 * num_value_heads):
        raise ValueError(f"merged GDN verify projection has shape {tuple(proj.shape)}")
    if proj.stride(1) != 1:
        raise ValueError("merged GDN verify projection must have unit column stride")
    if pool.pending is None:
        raise ValueError("fused GDN verify requires a pending recurrent buffer")
    if pool.convolution_states is None or pool.convolution_source is None:
        raise ValueError("fused GDN verify requires pooled convolution windows")
    if conv_pending.shape != (batch, tokens, conv_dim) or not conv_pending.is_contiguous():
        raise ValueError(
            f"conv_pending must be contiguous {(batch, tokens, conv_dim)}, got {tuple(conv_pending.shape)}"
        )
    use_pdl = pdl_enabled()
    pdl = {"launch_pdl": True} if use_pdl else {}
    width = conv_weight.shape[-1]
    mixed = torch.empty((batch, tokens, conv_dim), dtype=proj.dtype, device=proj.device)
    block = 1024
    cast(Any, _conv_verify_kernel)[(triton.cdiv(conv_dim, block), batch)](
        proj,
        proj.stride(0),
        conv_weight,
        pool.convolution_states,
        pool.convolution_source,
        linear_layer * pool.convolution_layer_stride,
        conv_pending,
        mixed,
        T=tokens,
        C=conv_dim,
        W=width,
        BC=block,
        USE_PDL=use_pdl,
        num_warps=4,
        **pdl,
    )
    source, destination, layer_offset = pool.for_layer(linear_layer)
    pending_layer = pool.pending[linear_layer]
    out = torch.empty((batch, tokens, value_total), dtype=proj.dtype, device=proj.device)
    if split_v:
        core = torch.empty(
            (batch, tokens, num_value_heads, value_dim), dtype=proj.dtype, device=proj.device
        )
        cast(Any, _recurrence_verify_splitv_kernel)[(value_dim // block_v, batch * num_value_heads)](
            mixed,
            proj,
            proj.stride(0),
            A_log,
            dt_bias,
            pool.states,
            source,
            destination,
            layer_offset,
            pending_layer,
            pending_layer.stride(0),
            core,
            key_dim**-0.5,
            Z_OFF=conv_dim,
            A_OFF=conv_dim + value_total,
            B_OFF=conv_dim + value_total + num_value_heads,
            T=tokens,
            H=num_key_heads,
            HV=num_value_heads,
            K=key_dim,
            V=value_dim,
            BV=block_v,
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl,
        )
        cast(Any, _gated_rms_norm_proj_kernel)[(batch * tokens * num_value_heads,)](
            core,
            proj,
            proj.stride(0),
            norm_weight,
            out,
            eps,
            Z_OFF=conv_dim,
            HV=num_value_heads,
            V=value_dim,
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl,
        )
    else:
        cast(Any, _recurrence_norm_verify_kernel)[(batch * num_value_heads,)](
            mixed,
            proj,
            proj.stride(0),
            A_log,
            dt_bias,
            norm_weight,
            pool.states,
            source,
            destination,
            layer_offset,
            pending_layer,
            pending_layer.stride(0),
            out,
            key_dim**-0.5,
            eps,
            Z_OFF=conv_dim,
            A_OFF=conv_dim + value_total,
            B_OFF=conv_dim + value_total + num_value_heads,
            T=tokens,
            H=num_key_heads,
            HV=num_value_heads,
            K=key_dim,
            V=value_dim,
            USE_PDL=use_pdl,
            num_warps=8,
            **pdl,
        )
    return out


def gdn_verify_commit(
    pool: "RecurrentStatePool",
    conv_pending: Tensor,
    linear_layers: int,
    stored: Tensor,
    committed: Tensor,
    conv_committed: Tensor,
    accepted: Tensor,
    *,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
    conv_dim: int,
    conv_width: int = 4,
    block_v: int = 32,
) -> None:
    """Commit accepted GDN recurrent states and convolution windows across all linear layers in 2 launches."""
    if pool.pending is None:
        raise ValueError("gdn_verify_commit requires a pending recurrent buffer")
    if pool.convolution_states is None or pool.convolution_source is None:
        raise ValueError("gdn_verify_commit requires pooled convolution windows")
    batch = accepted.shape[0]
    tokens = pool.pending.shape[2] + 1
    if conv_pending.shape != (linear_layers, batch, tokens, conv_dim):
        raise ValueError(
            f"conv_pending must have shape {(linear_layers, batch, tokens, conv_dim)}, "
            f"got {tuple(conv_pending.shape)}"
        )
    if conv_pending.stride(2) != conv_dim or conv_pending.stride(3) != 1:
        raise ValueError("conv_pending must be contiguous in its (tokens, conv_dim) trailing dims")
    cast(Any, _gdn_commit_all_layers_kernel)[(value_dim // block_v, batch * num_value_heads, linear_layers)](
        pool.states,
        stored,
        committed,
        accepted,
        pool.layer_stride,
        pool.pending,
        pool.pending.stride(0),
        pool.pending.stride(1),
        T=tokens,
        HV=num_value_heads,
        K=key_dim,
        V=value_dim,
        BV=block_v,
        num_warps=4,
    )
    block = 1024
    cast(Any, _conv_commit_all_layers_kernel)[(triton.cdiv(conv_dim, block), batch, linear_layers)](
        pool.convolution_states,
        pool.convolution_source,
        conv_committed,
        accepted,
        pool.convolution_layer_stride,
        conv_pending,
        conv_pending.stride(0),
        conv_pending.stride(1),
        T=tokens,
        C=conv_dim,
        W=conv_width,
        BC=block,
        num_warps=4,
    )


__all__ = [
    "fused_decode_enabled",
    "gdn_fused_decode",
    "gdn_fused_verify",
    "gdn_verify_commit",
    "pdl_enabled",
]
