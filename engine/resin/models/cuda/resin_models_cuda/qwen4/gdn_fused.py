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


__all__ = ["fused_decode_enabled", "gdn_fused_decode", "pdl_enabled"]
