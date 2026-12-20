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


PDL_KERNELS = {
    "_conv_kernel": ("weight",),
    "_recurrence_norm_kernel": ("A_log", "dt_bias"),
    "_conv_verify_kernel": ("weight",),
    "_recurrence_verify_norm_kernel": ("A_log", "dt_bias"),
}
GDN_COUNTERS = 4096  # covers up to 128 rows x 32 value heads; each call leaves them zero
_CONV_BLOCK = 256
_DEFAULT_BV = 32


def counters_for(device: torch.device | str) -> Tensor:
    """Zeroed counters for one stream of V-tiled ``gdn_fused_decode`` calls."""
    return torch.zeros(GDN_COUNTERS, dtype=torch.int32, device=device)


def pdl_enabled() -> bool:
    if "RESIN_QWEN4_GDN_PDL" in os.environ:
        enabled = _env_switch("RESIN_QWEN4_GDN_PDL")
    else:
        enabled = _env_switch("RESIN_QWEN4_DECODE_PDL")
    if enabled and not HAS_GDC:
        raise RuntimeError("GDN PDL enabled but this Triton has no gdc_wait")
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
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    w0 = tl.load(weight + o_c * W, valid, other=0).to(tl.float32)
    w1 = tl.load(weight + o_c * W + 1, valid, other=0).to(tl.float32)
    w2 = tl.load(weight + o_c * W + 2, valid, other=0).to(tl.float32)
    w3 = tl.load(weight + o_c * W + 3, valid, other=0).to(tl.float32)
    if USE_PDL:
        gdc_wait()
    src = states + tl.load(source + i_n) + layer_offset + o_c * (W - 1)
    dst = states + tl.load(destination + i_n) + layer_offset + o_c * (W - 1)
    b_x = tl.load(proj + i_n.to(tl.int64) * proj_stride + o_c, valid, other=0)
    s0 = tl.load(src, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    if USE_PDL:
        gdc_launch_dependents()
    acc = s0.to(tl.float32) * w0
    acc += s1.to(tl.float32) * w1
    acc += s2.to(tl.float32) * w2
    acc += b_x.to(tl.float32) * w3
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
    core,
    counters,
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
    BV: tl.constexpr,
    V_TILES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    i_nh = pid // V_TILES
    i_vt = pid % V_TILES
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_vt * BV + tl.arange(0, BV)
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    a_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    if USE_PDL:
        gdc_wait()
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
    x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + dt_bias_val
    A = -tl.exp(a_log_val)
    b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    b_h *= tl.exp(b_g)
    b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
    b_h += b_k[:, None] * b_v[None, :]
    tl.store(states + dst + tile, b_h)
    b_o_tile = tl.sum(b_h * b_q[:, None], 0).to(tl.bfloat16)

    if V_TILES == 1:
        if USE_PDL:
            gdc_launch_dependents()
        b_o = b_o_tile.to(tl.float32)
        # Gated RMSNorm (Qwen4GatedRMSNorm): rounding points as in the torch module.
        rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
        normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
        normed = (tl.load(norm_weight + o_v).to(tl.float32) * normed).to(tl.bfloat16).to(tl.float32)
        gate = tl.load(prow + Z_OFF + i_hv * V + o_v).to(tl.float32)
        tl.store(
            out + i_nh.to(tl.int64) * V + o_v,
            (normed * tl.sigmoid(gate)).to(out.dtype.element_ty),
        )
    else:
        tl.store(core + i_nh.to(tl.int64) * V + o_v, b_o_tile)
        tl.debug_barrier()
        counter = counters + i_nh
        if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == V_TILES - 1:
            o_v_all = tl.arange(0, V)
            b_o = tl.load(core + i_nh.to(tl.int64) * V + o_v_all, cache_modifier=".cg").to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
            normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
            normed = (tl.load(norm_weight + o_v_all).to(tl.float32) * normed).to(tl.bfloat16).to(tl.float32)
            gate = tl.load(prow + Z_OFF + i_hv * V + o_v_all).to(tl.float32)
            tl.store(
                out + i_nh.to(tl.int64) * V + o_v_all,
                (normed * tl.sigmoid(gate)).to(out.dtype.element_ty),
            )
            tl.store(counter, 0)
        if USE_PDL:
            gdc_launch_dependents()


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
    counters: Tensor | None = None,
    bv: int | None = None,
    conv_block: int = _CONV_BLOCK,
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
    cast(Any, _conv_kernel)[(triton.cdiv(conv_dim, conv_block), batch)](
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
        BC=conv_block,
        USE_PDL=use_pdl,
        num_warps=4,
        **pdl,
    )
    if bv is None:
        bv = _DEFAULT_BV if value_dim >= 64 else value_dim
    if value_dim % bv or bv & (bv - 1):
        raise ValueError(f"value_dim={value_dim} must be divisible by power-of-two bv={bv}")
    v_tiles = value_dim // bv
    out = torch.empty((batch, value_total), dtype=proj.dtype, device=proj.device)
    if v_tiles > 1:
        core = torch.empty((batch, value_total), dtype=proj.dtype, device=proj.device)
        need_counters = batch * num_value_heads
        if counters is None:
            counters = torch.zeros(need_counters, dtype=torch.int32, device=proj.device)
        elif counters.dtype != torch.int32 or counters.numel() < need_counters:
            raise ValueError(f"GDN counters must be int32 with at least {need_counters} entries")
    else:
        core = out
        counters = pool.source
    source, destination, layer_offset = pool.for_layer(linear_layer)
    num_warps = 4 if bv <= 32 else 8
    cast(Any, _recurrence_norm_kernel)[(batch * num_value_heads * v_tiles,)](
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
        core,
        counters,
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
        BV=bv,
        V_TILES=v_tiles,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **pdl,
    )
    return out


@triton.jit
def _conv_verify_kernel(
    proj,
    proj_stride_b,
    proj_stride_t,
    weight,
    states,
    source,
    layer_offset,
    mixed,
    mixed_stride_b,
    mixed_stride_t,
    win_out,
    win_stride_b,
    win_stride_c,
    T: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BC: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Multi-token (T = k + 1) causal depthwise conv + SiLU on proj[:, :, :C] without mutating states.

    Writes ``mixed [B, T, C]`` and ``win_out [B, C, 3 + T]`` (the stored 3-token window followed by
    the T raw qkv columns) so commit can extract ``accepted + 1 .. accepted + 3`` without stacking.
    """
    tl.static_assert(W == 4, "Qwen4 GDN uses a width-4 convolution")
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    w0 = tl.load(weight + o_c * W, valid, other=0).to(tl.float32)
    w1 = tl.load(weight + o_c * W + 1, valid, other=0).to(tl.float32)
    w2 = tl.load(weight + o_c * W + 2, valid, other=0).to(tl.float32)
    w3 = tl.load(weight + o_c * W + 3, valid, other=0).to(tl.float32)
    if USE_PDL:
        gdc_wait()
    src = states + tl.load(source + i_n) + layer_offset + o_c * (W - 1)
    s0 = tl.load(src, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    wbase = win_out + i_n.to(tl.int64) * win_stride_b + o_c.to(tl.int64) * win_stride_c
    tl.store(wbase + 0, s0, valid)
    tl.store(wbase + 1, s1, valid)
    tl.store(wbase + 2, s2, valid)
    p_row_base = proj + i_n.to(tl.int64) * proj_stride_b
    m_row_base = mixed + i_n.to(tl.int64) * mixed_stride_b
    for t in tl.static_range(T):
        b_x = tl.load(p_row_base + t * proj_stride_t + o_c, valid, other=0)
        tl.store(wbase + 3 + t, b_x, valid)
        acc = (
            s0.to(tl.float32) * w0
            + s1.to(tl.float32) * w1
            + s2.to(tl.float32) * w2
            + b_x.to(tl.float32) * w3
        )
        acc = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(
            m_row_base + t * mixed_stride_t + o_c,
            (acc * tl.sigmoid(acc)).to(mixed.dtype.element_ty),
            valid,
        )
        s0 = s1
        s1 = s2
        s2 = b_x
    if USE_PDL:
        gdc_launch_dependents()


@triton.jit
def _recurrence_verify_norm_kernel(
    mixed,
    mixed_stride_b,
    mixed_stride_t,
    proj,
    proj_stride_b,
    proj_stride_t,
    A_log,
    dt_bias,
    norm_weight,
    states,
    source,
    destination,
    layer_offset,
    pending,
    core,
    counters,
    out,
    scale,
    eps,
    T: tl.constexpr,
    Z_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    V_TILES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """V-tiled multi-token GDN verification recurrence + pending save + fused gated RMSNorm."""
    pid = tl.program_id(0)
    i_nh = pid // V_TILES
    i_vt = pid % V_TILES
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_vt * BV + tl.arange(0, BV)
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    a_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    if USE_PDL:
        gdc_wait()
    head = i_hv * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    src = tl.load(source + i_n) + layer_offset + head
    dst = tl.load(destination + i_n) + layer_offset + head
    b_h = tl.load(states + src + tile)
    A = -tl.exp(a_log_val)

    for t in tl.static_range(T):
        mrow = mixed + i_n.to(tl.int64) * mixed_stride_b + t * mixed_stride_t
        b_q = tl.load(mrow + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(mrow + H * K + i_h * K + o_k).to(tl.float32)
        b_v = tl.load(mrow + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

        prow = proj + i_n.to(tl.int64) * proj_stride_b + t * proj_stride_t
        b_beta = tl.sigmoid(tl.load(prow + B_OFF + i_hv).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + dt_bias_val
        b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

        if t > 0:
            slot = pending + ((i_n * (T - 1) + (t - 1)) * HV + i_hv).to(tl.int64) * (K + V + 2)
            if i_vt == 0:
                tl.store(slot + o_k, b_k)
                tl.store(slot + K + V, b_g)
                tl.store(slot + K + V + 1, b_beta)
            tl.store(slot + K + o_v, b_v)

        b_h *= tl.exp(b_g)
        b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
        b_h += b_k[:, None] * b_v[None, :]
        if t == 0:
            tl.store(states + dst + tile, b_h)
        b_o_tile = tl.sum(b_h * b_q[:, None], 0).to(tl.bfloat16)
        tl.store(core + ((i_n.to(tl.int64) * T + t) * HV + i_hv) * V + o_v, b_o_tile)

    if V_TILES == 1:
        o_v_all = tl.arange(0, V)
        w_all = tl.load(norm_weight + o_v_all).to(tl.float32)
        for t in tl.static_range(T):
            idx = ((i_n.to(tl.int64) * T + t) * HV + i_hv) * V + o_v_all
            b_o = tl.load(core + idx).to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
            normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
            normed = (w_all * normed).to(tl.bfloat16).to(tl.float32)
            prow = proj + i_n.to(tl.int64) * proj_stride_b + t * proj_stride_t
            gate = tl.load(prow + Z_OFF + i_hv * V + o_v_all).to(tl.float32)
            tl.store(out + idx, (normed * tl.sigmoid(gate)).to(out.dtype.element_ty))
    else:
        tl.debug_barrier()
        counter = counters + i_nh
        if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == V_TILES - 1:
            o_v_all = tl.arange(0, V)
            w_all = tl.load(norm_weight + o_v_all).to(tl.float32)
            for t in tl.static_range(T):
                idx = ((i_n.to(tl.int64) * T + t) * HV + i_hv) * V + o_v_all
                b_o = tl.load(core + idx, cache_modifier=".cg").to(tl.float32)
                rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
                normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
                normed = (w_all * normed).to(tl.bfloat16).to(tl.float32)
                prow = proj + i_n.to(tl.int64) * proj_stride_b + t * proj_stride_t
                gate = tl.load(prow + Z_OFF + i_hv * V + o_v_all).to(tl.float32)
                tl.store(out + idx, (normed * tl.sigmoid(gate)).to(out.dtype.element_ty))
            tl.store(counter, 0)
    if USE_PDL:
        gdc_launch_dependents()


@triton.jit
def _gdn_commit_all_layers_kernel(
    states,
    stored,
    committed,
    accepted,
    layer_stride,
    pending,
    pending_layer_stride,
    T: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    """Single-launch multi-layer GDN commit over (V_tile, B * HV, linear_layers)."""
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
        p_base = pending + layer.to(tl.int64) * pending_layer_stride
        for t in tl.static_range(T - 1):
            if t < count:
                slot = p_base + ((i_n * (T - 1) + t) * HV + i_hv).to(tl.int64) * (K + V + 2)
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
    committed_conv,
    conv_layer_stride,
    windows,
    win_stride_b,
    win_stride_l,
    win_stride_c,
    accepted,
    C: tl.constexpr,
    BC: tl.constexpr,
):
    """Single-launch multi-layer GDN convolution window commit from [B, L, C, 3 + T]."""
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    layer = tl.program_id(2)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    acc = tl.load(accepted + i_n)
    src = (
        windows
        + i_n.to(tl.int64) * win_stride_b
        + layer.to(tl.int64) * win_stride_l
        + o_c.to(tl.int64) * win_stride_c
        + acc
        + 1
    )
    s0 = tl.load(src + 0, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    dst = (
        conv_states
        + tl.load(committed_conv + i_n)
        + layer.to(tl.int64) * conv_layer_stride
        + o_c.to(tl.int64) * 3
    )
    tl.store(dst + 0, s0, valid)
    tl.store(dst + 1, s1, valid)
    tl.store(dst + 2, s2, valid)


def gdn_fused_verify(
    proj: Tensor,
    conv_weight: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    norm_weight: Tensor,
    eps: float,
    pool: "RecurrentStatePool",
    linear_layer: int,
    window_out: Tensor,
    *,
    num_key_heads: int,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
    counters: Tensor | None = None,
    bv: int | None = None,
    conv_block: int = _CONV_BLOCK,
) -> Tensor:
    """Fused multi-token GDN verification: [B, T, conv+val+2*HV] -> gated-normed core [B, T, HV*V].

    Writes the convolution window [B, C, 3 + T] into ``window_out``, stores the recurrent state
    after token 0 to ``pool.destination``, saves tokens 1..T-1 into ``pool.pending[linear_layer]``,
    and returns the gated-normed core (BF16) for ``out_proj``.
    """
    batch, tokens, width_in = proj.shape
    conv_dim = 2 * num_key_heads * key_dim + num_value_heads * value_dim
    value_total = num_value_heads * value_dim
    if width_in != conv_dim + value_total + 2 * num_value_heads or proj.stride(2) != 1:
        raise ValueError(f"merged GDN verify projection has shape {tuple(proj.shape)}")
    if tokens < 2:
        raise ValueError(f"gdn_fused_verify requires T >= 2 tokens, got {tokens}")
    if pool.pending is None:
        raise ValueError("gdn_fused_verify requires a pending buffer on the pool")
    if pool.convolution_states is None or pool.convolution_source is None:
        raise ValueError("gdn_fused_verify needs pooled convolution windows")
    if window_out.shape != (batch, conv_dim, conv_weight.shape[-1] - 1 + tokens) or window_out.stride(2) != 1:
        raise ValueError(f"gdn_fused_verify window_out shape {tuple(window_out.shape)} invalid")
    use_pdl = pdl_enabled()
    pdl = {"launch_pdl": True} if use_pdl else {}
    width = conv_weight.shape[-1]
    mixed = torch.empty((batch, tokens, conv_dim), dtype=proj.dtype, device=proj.device)
    cast(Any, _conv_verify_kernel)[(triton.cdiv(conv_dim, conv_block), batch)](
        proj,
        proj.stride(0),
        proj.stride(1),
        conv_weight,
        pool.convolution_states,
        pool.convolution_source,
        linear_layer * pool.convolution_layer_stride,
        mixed,
        mixed.stride(0),
        mixed.stride(1),
        window_out,
        window_out.stride(0),
        window_out.stride(1),
        T=tokens,
        C=conv_dim,
        W=width,
        BC=conv_block,
        USE_PDL=use_pdl,
        num_warps=4,
        **pdl,
    )
    if bv is None:
        bv = _DEFAULT_BV if value_dim >= 64 else value_dim
    if value_dim % bv or bv & (bv - 1):
        raise ValueError(f"value_dim={value_dim} must be divisible by power-of-two bv={bv}")
    v_tiles = value_dim // bv
    out = torch.empty((batch, tokens, value_total), dtype=proj.dtype, device=proj.device)
    core = torch.empty((batch, tokens, value_total), dtype=proj.dtype, device=proj.device)
    if v_tiles > 1:
        need_counters = batch * num_value_heads
        if counters is None:
            counters = torch.zeros(need_counters, dtype=torch.int32, device=proj.device)
        elif counters.dtype != torch.int32 or counters.numel() < need_counters:
            raise ValueError(f"GDN counters must be int32 with at least {need_counters} entries")
    else:
        counters = pool.source
    source, destination, layer_offset = pool.for_layer(linear_layer)
    num_warps = 4 if bv <= 32 else 8
    cast(Any, _recurrence_verify_norm_kernel)[(batch * num_value_heads * v_tiles,)](
        mixed,
        mixed.stride(0),
        mixed.stride(1),
        proj,
        proj.stride(0),
        proj.stride(1),
        A_log,
        dt_bias,
        norm_weight,
        pool.states,
        source,
        destination,
        layer_offset,
        pool.pending[linear_layer],
        core,
        counters,
        out,
        key_dim**-0.5,
        eps,
        T=tokens,
        Z_OFF=conv_dim,
        A_OFF=conv_dim + value_total,
        B_OFF=conv_dim + value_total + num_value_heads,
        H=num_key_heads,
        HV=num_value_heads,
        K=key_dim,
        V=value_dim,
        BV=bv,
        V_TILES=v_tiles,
        USE_PDL=use_pdl,
        num_warps=num_warps,
        **pdl,
    )
    return out


def gdn_fused_commit(
    pool: "RecurrentStatePool",
    linear_layers: int,
    stored: Tensor,
    committed_state: Tensor,
    committed_conv: Tensor,
    windows: Tensor,
    accepted: Tensor,
    *,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
    block_v: int | None = None,
    conv_block: int = _CONV_BLOCK,
) -> None:
    """Commit all linear layers' recurrent states and convolution windows in 2 launches."""
    if pool.pending is None:
        raise ValueError("gdn_fused_commit requires a pending buffer")
    if pool.convolution_states is None:
        raise ValueError("gdn_fused_commit requires pooled convolution states")
    if windows.ndim != 4 or windows.stride(3) != 1:
        raise ValueError(f"gdn_fused_commit windows shape {tuple(windows.shape)} invalid")
    if block_v is None:
        block_v = _DEFAULT_BV if value_dim >= 64 else value_dim
    if block_v <= 0 or value_dim % block_v or block_v & (block_v - 1):
        raise ValueError(f"value_dim={value_dim} must be divisible by power-of-two block_v={block_v}")
    batch = accepted.shape[0]
    tokens = pool.pending.shape[2] + 1
    conv_dim = windows.shape[2]
    cast(Any, _gdn_commit_all_layers_kernel)[(value_dim // block_v, batch * num_value_heads, linear_layers)](
        pool.states,
        stored,
        committed_state,
        accepted,
        pool.layer_stride,
        pool.pending,
        pool.pending.stride(0),
        T=tokens,
        HV=num_value_heads,
        K=key_dim,
        V=value_dim,
        BV=block_v,
        num_warps=4,
    )
    cast(Any, _conv_commit_all_layers_kernel)[(triton.cdiv(conv_dim, conv_block), batch, linear_layers)](
        pool.convolution_states,
        committed_conv,
        pool.convolution_layer_stride,
        windows,
        windows.stride(0),
        windows.stride(1),
        windows.stride(2),
        accepted,
        C=conv_dim,
        BC=conv_block,
        num_warps=4,
    )


__all__ = [
    "GDN_COUNTERS",
    "PDL_KERNELS",
    "counters_for",
    "fused_decode_enabled",
    "gdn_fused_commit",
    "gdn_fused_decode",
    "gdn_fused_verify",
    "pdl_enabled",
]
