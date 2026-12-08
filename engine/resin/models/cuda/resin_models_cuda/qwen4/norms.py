"""Fused per-head norms for Qwen4 (CUDA only; the model keeps the PyTorch forms on CPU).

- ``gated_rms_norm``: the GDN output norm (``Qwen4ExpTextRMSNormGated``),
  ``weight * bf16(x * rsqrt(mean(x^2) + eps)) * sigmoid(gate)``. The PyTorch chain is
  about twelve kernels with FP32 copies of x and gate, 30 calls per decode step.
- ``rms_norm_rope``: the one-centered RMSNorm of the attention q/k heads and the
  indexer query, ``bf16(x * rsqrt(mean(x^2) + eps) * (1 + weight))``, followed by the
  partial NeoX rotary of the first ``R`` features in BF16 math
  (``apply_partial_rotary``): about fifteen kernels per call, 30 calls per step.

Every rounding point of the reference is kept, done on the FP32 bits
(``_round_bf16``) so the compiler cannot drop or contract it: the BF16 normalized row,
the BF16 weight product, each BF16 rotary product and sum. Sigmoid uses IEEE exp and
division (PyTorch's formula). The results differ from the PyTorch chains only by the
order of the per-row sum of squares and the rsqrt implementation; accumulation is FP32.
"""

# No `from __future__ import annotations`: Triton 3.2's interpreter (the CPU kernel test's) finds constexpr
# parameters only by evaluated annotation.
import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton layouts
    from triton.language.extra.cuda import libdevice


def _require_kernel_device(x: Tensor, op: str, interpreted: bool) -> None:
    """CUDA tensors, or CPU tensors when the caller runs Triton's interpreter."""
    if not (x.is_cuda or interpreted):
        raise ValueError(f"{op} is the CUDA kernel; use the PyTorch form on CPU")


@triton.jit
def _round_bf16(x):
    """FP32 -> nearest-even BF16 value, kept in FP32; NaN stays NaN.

    The integer add-and-mask form (moe.py has the same helper: each module loads on its
    own by path in the CPU tests) would carry a NaN payload into the exponent or sign,
    so NaN inputs are passed through unchanged.
    """
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit
def _gated_rms_norm_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rows,
    x_stride,
    gate_stride,
    eps,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
):
    row_ids = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    columns = tl.arange(0, DIM)
    live = (row_ids < rows)[:, None]
    x = tl.load(x_ptr + row_ids[:, None] * x_stride + columns[None, :], mask=live, other=0.0)
    x = x.to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, axis=1) / DIM + eps)
    normed = _round_bf16(x * inverse[:, None])
    scaled = tl.load(weight_ptr + columns).to(tl.float32)[None, :] * normed
    if ROUND_PRODUCT:
        scaled = _round_bf16(scaled)
    logits = tl.load(
        gate_ptr + row_ids[:, None] * gate_stride + columns[None, :], mask=live, other=0.0
    ).to(tl.float32)
    gate = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    tl.store(
        out_ptr + row_ids[:, None] * DIM + columns[None, :],
        (scaled * gate).to(tl.bfloat16),
        mask=live,
    )


_GATED_ROWS = 4  # 32 GDN value heads x 16 decode rows = 512 rows -> 128 programs


def gated_rms_norm(
    x: Tensor, gate: Tensor, weight: Tensor, eps: float, *, interpreted: bool = False
) -> Tensor:
    """``x``, ``gate`` [rows, dim] BF16 CUDA (unit column stride), ``weight`` [dim].

    ``interpreted``: the caller runs Triton's interpreter, so CPU tensors are accepted.
    """
    rows, dim = x.shape
    _require_kernel_device(x, "gated_rms_norm", interpreted)
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(f"gated RMSNorm takes BF16 inputs, got {x.dtype} and {gate.dtype}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"gated RMSNorm weight must be BF16 or FP32, got {weight.dtype}")
    if tuple(gate.shape) != (rows, dim) or tuple(weight.shape) != (dim,):
        raise ValueError(
            f"gate {tuple(gate.shape)} and weight {tuple(weight.shape)} do not match x {(rows, dim)}"
        )
    if x.stride(1) != 1 or gate.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("gated RMSNorm needs unit column strides")
    if dim & (dim - 1):
        raise ValueError(f"gated RMSNorm needs a power-of-two width, got {dim}")
    out = torch.empty((rows, dim), dtype=x.dtype, device=x.device)
    if rows:
        _gated_rms_norm_kernel[(triton.cdiv(rows, _GATED_ROWS),)](
            x,
            gate,
            weight,
            out,
            rows,
            x.stride(0),
            gate.stride(0),
            eps,
            DIM=dim,
            ROWS=_GATED_ROWS,
            ROUND_PRODUCT=weight.dtype == torch.bfloat16,
            num_warps=4,
        )
    return out


@triton.jit
def _rms_norm_rope_kernel(
    x_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    x_token_stride,
    x_head_stride,
    rope_stride,
    eps,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    columns = tl.arange(0, DIM)
    half = ROTARY // 2
    rotated = columns < ROTARY
    partner = tl.where(columns < half, columns + half, columns - half)
    partner = tl.where(rotated, partner, columns)
    row = x_ptr + token * x_token_stride + head * x_head_stride
    x = tl.load(row + columns).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + eps)
    scale = 1.0 + tl.load(weight_ptr + columns).to(tl.float32)
    normed = _round_bf16(x * inverse * scale)
    x_partner = tl.load(row + partner).to(tl.float32)
    scale_partner = 1.0 + tl.load(weight_ptr + partner).to(tl.float32)
    normed_partner = _round_bf16(x_partner * inverse * scale_partner)
    # rotate_half: (-second, first); BF16 products and sum as the reference.
    signed_partner = tl.where(columns < half, -normed_partner, normed_partner)
    rope = token * rope_stride + tl.where(rotated, columns, 0)
    cos = tl.load(cos_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
    turned = _round_bf16(normed * cos) + _round_bf16(signed_partner * sin)
    result = tl.where(rotated, turned, normed)
    out = out_ptr + (token * HEADS + head) * DIM + columns
    tl.store(out, result.to(tl.bfloat16))


def rms_norm_rope(
    x: Tensor, weight: Tensor, eps: float, cos: Tensor, sin: Tensor, *, interpreted: bool = False
) -> Tensor:
    """``apply_partial_rotary(rms_norm_one_centered(x, weight, eps), cos, sin)``.

    ``x`` [B, T, H, D] BF16 CUDA with unit feature stride (a column slice of a wider
    projection is fine); ``cos``/``sin`` [B, T, 1, R] BF16 (R even, R <= D). Returns a
    contiguous [B, T, H, D] BF16 tensor. ``interpreted``: the caller runs Triton's
    interpreter, so CPU tensors are accepted.
    """
    _require_kernel_device(x, "rms_norm_rope", interpreted)
    if x.dim() != 4 or cos.dim() != 4 or cos.shape[2] != 1:
        raise ValueError(f"expected x [B, T, H, D] and cos [B, T, 1, R], got {x.shape}, {cos.shape}")
    batch, tokens, heads, dim = x.shape
    rotary = cos.shape[-1]
    if (
        x.dtype != torch.bfloat16
        or cos.dtype != torch.bfloat16
        or sin.dtype != torch.bfloat16
        or weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(f"rms_norm_rope dtypes x={x.dtype} cos={cos.dtype} sin={sin.dtype} w={weight.dtype}")
    if tuple(cos.shape) != (batch, tokens, 1, rotary) or sin.shape != cos.shape:
        raise ValueError(f"cos/sin {tuple(cos.shape)}/{tuple(sin.shape)} do not match x {tuple(x.shape)}")
    if tuple(weight.shape) != (dim,) or dim & (dim - 1) or rotary % 2 or rotary > dim:
        raise ValueError(f"unsupported norm/rotary geometry D={dim} R={rotary} w={tuple(weight.shape)}")
    # Rows are (batch, token) pairs at one stride; a size-1 dim's stride is arbitrary
    # (decode is [B, 1, H, D], a prompt [1, T, H, D]).
    if tokens == 1:
        token_stride = x.stride(0)
    elif batch == 1 or x.stride(0) == tokens * x.stride(1):
        token_stride = x.stride(1)
    else:
        raise ValueError(f"x strides {x.stride()} are not [token, head, 1] addressable")
    if x.stride(3) != 1 or not weight.is_contiguous():
        raise ValueError(f"x strides {x.stride()} need a unit feature stride")
    cos_rows = cos.reshape(batch * tokens, rotary)
    sin_rows = sin.reshape(batch * tokens, rotary)
    if cos_rows.stride(1) != 1 or sin_rows.stride() != cos_rows.stride():
        raise ValueError("cos/sin need unit feature strides and equal layouts")
    out = torch.empty((batch, tokens, heads, dim), dtype=x.dtype, device=x.device)
    if batch * tokens:
        _rms_norm_rope_kernel[(batch * tokens, heads)](
            x,
            weight,
            cos_rows,
            sin_rows,
            out,
            token_stride,
            x.stride(2),
            cos_rows.stride(0),
            eps,
            HEADS=heads,
            DIM=dim,
            ROTARY=rotary,
            num_warps=2,
        )
    return out


@triton.jit
def _qkvi_norm_rope_kv_store_kernel(
    qkvi_ptr,
    q_w_ptr,
    k_w_ptr,
    iq_w_ptr,
    cos_ptr,
    sin_ptr,
    base_pages_ptr,
    offsets_ptr,
    q_out_ptr,
    gate_out_ptr,
    iq_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    ik_cache_ptr,
    qkvi_stride,
    rope_stride,
    k_page_stride,
    k_off_stride,
    layer,
    full_layers,
    rows_per_unit,
    eps,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    IDX_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IDX_DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused Q/K/IQ one-centered RMSNorm + partial NeoX RoPE + gate split + paged K/V/IK store.

    Grid: (B * T, Q_HEADS + 2 * KV_HEADS + IDX_HEADS + 1).
    Each program handles one head (or the single index-key row) for one token directly from the
    fused QKVI projection ``[q_and_gate (Q_HEADS*2*HD); k (KV_HEADS*HD); v (KV_HEADS*HD); iq (IDX_HEADS*ID); ik (ID)]``.
    Exact BF16 rounding points match ``_rms_norm_rope_kernel`` and ``Qwen4Attention.forward``.
    """
    token = tl.program_id(0).to(tl.int64)
    hid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    base = qkvi_ptr + token * qkvi_stride
    half: tl.constexpr = ROTARY // 2
    if hid < Q_HEADS:
        h = hid
        cols_h = tl.arange(0, HEAD_DIM)
        rot_h = cols_h < ROTARY
        part_h = tl.where(rot_h, tl.where(cols_h < half, cols_h + half, cols_h - half), cols_h)
        q_row = base + h * (2 * HEAD_DIM)
        x = tl.load(q_row + cols_h).to(tl.float32)
        gate = tl.load(q_row + HEAD_DIM + cols_h)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
        scale = 1.0 + tl.load(q_w_ptr + cols_h).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(q_row + part_h).to(tl.float32)
        sp = 1.0 + tl.load(q_w_ptr + part_h).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols_h < half, -np_, np_)
        rope = token * rope_stride + tl.where(rot_h, cols_h, 0)
        c = tl.load(cos_ptr + rope, mask=rot_h, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rot_h, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rot_h, turned, normed).to(q_out_ptr.dtype.element_ty)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(q_out_ptr + (token * Q_HEADS + h) * HEAD_DIM + cols_h, res)
        tl.store(gate_out_ptr + (token * Q_HEADS + h) * HEAD_DIM + cols_h, gate)
    elif hid < Q_HEADS + KV_HEADS:
        h = hid - Q_HEADS
        cols_k = tl.arange(0, HEAD_DIM)
        rot_k = cols_k < ROTARY
        part_k = tl.where(rot_k, tl.where(cols_k < half, cols_k + half, cols_k - half), cols_k)
        k_row = base + Q_HEADS * 2 * HEAD_DIM + h * HEAD_DIM
        x = tl.load(k_row + cols_k).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
        scale = 1.0 + tl.load(k_w_ptr + cols_k).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(k_row + part_k).to(tl.float32)
        sp = 1.0 + tl.load(k_w_ptr + part_k).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols_k < half, -np_, np_)
        rope = token * rope_stride + tl.where(rot_k, cols_k, 0)
        c = tl.load(cos_ptr + rope, mask=rot_k, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rot_k, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rot_k, turned, normed).to(k_cache_ptr.dtype.element_ty)
        kv_page = tl.load(base_pages_ptr + token).to(tl.int64) + layer
        off = tl.load(offsets_ptr + token).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(k_cache_ptr + kv_page * k_page_stride + off * k_off_stride + h * HEAD_DIM + cols_k, res)
    elif hid < Q_HEADS + 2 * KV_HEADS:
        h = hid - (Q_HEADS + KV_HEADS)
        cols_v = tl.arange(0, HEAD_DIM)
        v_row = base + Q_HEADS * 2 * HEAD_DIM + KV_HEADS * HEAD_DIM + h * HEAD_DIM
        v = tl.load(v_row + cols_v)
        kv_page = tl.load(base_pages_ptr + token).to(tl.int64) + layer
        off = tl.load(offsets_ptr + token).to(tl.int64)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(v_cache_ptr + kv_page * k_page_stride + off * k_off_stride + h * HEAD_DIM + cols_v, v)
    elif hid < Q_HEADS + 2 * KV_HEADS + IDX_HEADS:
        h = hid - (Q_HEADS + 2 * KV_HEADS)
        cols_iq = tl.arange(0, IDX_DIM)
        rot_iq = cols_iq < ROTARY
        part_iq = tl.where(rot_iq, tl.where(cols_iq < half, cols_iq + half, cols_iq - half), cols_iq)
        iq_row = base + Q_HEADS * 2 * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + h * IDX_DIM
        x = tl.load(iq_row + cols_iq).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / IDX_DIM + eps)
        scale = 1.0 + tl.load(iq_w_ptr + cols_iq).to(tl.float32)
        normed = _round_bf16(x * inv * scale)
        xp = tl.load(iq_row + part_iq).to(tl.float32)
        sp = 1.0 + tl.load(iq_w_ptr + part_iq).to(tl.float32)
        np_ = _round_bf16(xp * inv * sp)
        signed_p = tl.where(cols_iq < half, -np_, np_)
        rope = token * rope_stride + tl.where(rot_iq, cols_iq, 0)
        c = tl.load(cos_ptr + rope, mask=rot_iq, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + rope, mask=rot_iq, other=0.0).to(tl.float32)
        turned = _round_bf16(normed * c) + _round_bf16(signed_p * s)
        res = tl.where(rot_iq, turned, normed).to(iq_out_ptr.dtype.element_ty)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(iq_out_ptr + (token * IDX_HEADS + h) * IDX_DIM + cols_iq, res)
    else:
        cols_ik = tl.arange(0, IDX_DIM)
        ik_row = base + Q_HEADS * 2 * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + IDX_HEADS * IDX_DIM
        ik = tl.load(ik_row + cols_ik)
        idx_page = tl.load(base_pages_ptr + token).to(tl.int64) + full_layers
        off = tl.load(offsets_ptr + token).to(tl.int64)
        idx_row = idx_page * rows_per_unit + layer * PAGE_TOKENS + off
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(ik_cache_ptr + idx_row * IDX_DIM + cols_ik, ik)


PDL_KERNELS = {"_qkvi_norm_rope_kv_store_kernel": ()}


def qkvi_norm_rope_kv_store(
    projected: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    iq_weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    base_pages: Tensor,
    offsets: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    ik_cache: Tensor,
    *,
    layer: int,
    full_layers: int,
    rows_per_unit: int,
    page_tokens: int,
    q_heads: int,
    kv_heads: int,
    idx_heads: int,
    head_dim: int,
    idx_dim: int,
    eps: float,
    pdl: bool = False,
    interpreted: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused Q/K/IQ norm+RoPE + gate split + paged K/V/IK cache store from one QKVI projection."""
    _require_kernel_device(projected, "qkvi_norm_rope_kv_store", interpreted)
    if projected.ndim != 3:
        raise ValueError(f"expected projected [B, T, W], got {tuple(projected.shape)}")
    batch, tokens, width = projected.shape
    expected_width = q_heads * 2 * head_dim + 2 * kv_heads * head_dim + (idx_heads + 1) * idx_dim
    if width != expected_width:
        raise ValueError(f"projected width {width} != expected {expected_width}")
    rotary = cos.shape[-1]
    allowed_dtypes = (torch.bfloat16, torch.float32) if interpreted else (torch.bfloat16,)
    if (
        projected.dtype not in allowed_dtypes
        or cos.dtype != projected.dtype
        or sin.dtype != projected.dtype
        or k_cache.dtype != projected.dtype
        or v_cache.dtype != projected.dtype
        or ik_cache.dtype != projected.dtype
    ):
        raise ValueError("qkvi_norm_rope_kv_store requires matching BF16 activations and caches")
    if (
        head_dim & (head_dim - 1)
        or idx_dim & (idx_dim - 1)
        or rotary % 2
        or rotary > min(head_dim, idx_dim)
    ):
        raise ValueError(f"unsupported QKVI geometry HD={head_dim} ID={idx_dim} R={rotary}")
    if tuple(cos.shape) != (batch, tokens, rotary) or sin.shape != cos.shape:
        raise ValueError(f"cos/sin {tuple(cos.shape)}/{tuple(sin.shape)} do not match {(batch, tokens, rotary)}")
    if tuple(base_pages.shape) != (batch, tokens) or tuple(offsets.shape) != (batch, tokens):
        raise ValueError(f"base_pages/offsets shapes must match {(batch, tokens)}")
    if (
        k_cache.stride() != v_cache.stride()
        or k_cache.stride(2) != head_dim
        or k_cache.stride(3) != 1
        or ik_cache.stride(0) != idx_dim
        or ik_cache.stride(1) != 1
    ):
        raise ValueError("unsupported KV/index cache strides for qkvi_norm_rope_kv_store")
    flat = batch * tokens
    proj_2d = projected.reshape(flat, width)
    if proj_2d.stride(1) != 1:
        raise ValueError("projected must have unit feature stride")
    cos_2d = cos.reshape(flat, rotary)
    sin_2d = sin.reshape(flat, rotary)
    if cos_2d.stride(1) != 1 or sin_2d.stride() != cos_2d.stride():
        raise ValueError("cos/sin must have unit feature strides and equal layouts")
    pages_1d = base_pages.reshape(flat).contiguous()
    offs_1d = offsets.reshape(flat).contiguous()
    q_out = torch.empty((batch, tokens, q_heads, head_dim), dtype=projected.dtype, device=projected.device)
    gate_out = torch.empty((batch, tokens, q_heads, head_dim), dtype=projected.dtype, device=projected.device)
    iq_out = torch.empty((batch, tokens, idx_heads, idx_dim), dtype=projected.dtype, device=projected.device)
    if flat:
        extra = {"launch_pdl": True} if pdl else {}
        _qkvi_norm_rope_kv_store_kernel[(flat, q_heads + 2 * kv_heads + idx_heads + 1)](
            proj_2d,
            q_weight,
            k_weight,
            iq_weight,
            cos_2d,
            sin_2d,
            pages_1d,
            offs_1d,
            q_out,
            gate_out,
            iq_out,
            k_cache,
            v_cache,
            ik_cache,
            proj_2d.stride(0),
            cos_2d.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            layer,
            full_layers,
            rows_per_unit,
            eps,
            Q_HEADS=q_heads,
            KV_HEADS=kv_heads,
            IDX_HEADS=idx_heads,
            HEAD_DIM=head_dim,
            IDX_DIM=idx_dim,
            ROTARY=rotary,
            PAGE_TOKENS=page_tokens,
            USE_PDL=pdl,
            num_warps=4,
            **extra,
        )
    return q_out, gate_out, iq_out


__all__ = ["PDL_KERNELS", "gated_rms_norm", "qkvi_norm_rope_kv_store", "rms_norm_rope"]
