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

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    HAS_GDC = True
except ImportError:
    HAS_GDC = False

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass


PDL_KERNELS = {
    "_fused_qkv_idx_norm_rope_kv_store_kernel": (),
}
_PAGE_TOKENS = 128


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


@triton.jit(do_not_specialize=("rows", "x_stride", "gate_tok_stride", "gate_head_stride"))
def _gated_rms_norm_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rows,
    x_stride,
    gate_tok_stride,
    gate_head_stride,
    eps,
    HEADS: tl.constexpr,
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
    if HEADS == 1:
        gate_off = row_ids[:, None] * gate_tok_stride + columns[None, :]
    else:
        gate_off = (
            (row_ids // HEADS)[:, None] * gate_tok_stride
            + (row_ids % HEADS)[:, None] * gate_head_stride
            + columns[None, :]
        )
    logits = tl.load(gate_ptr + gate_off, mask=live, other=0.0).to(tl.float32)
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
    """``x`` [rows, dim] BF16 CUDA, ``gate`` [rows, dim] or [tokens, heads, dim] with
    ``tokens * heads == rows`` and unit column stride, ``weight`` [dim].

    ``interpreted``: the caller runs Triton's interpreter, so CPU tensors are accepted.
    """
    rows, dim = x.shape
    _require_kernel_device(x, "gated_rms_norm", interpreted)
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(f"gated RMSNorm takes BF16 inputs, got {x.dtype} and {gate.dtype}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"gated RMSNorm weight must be BF16 or FP32, got {weight.dtype}")
    if tuple(weight.shape) != (dim,):
        raise ValueError(f"weight {tuple(weight.shape)} does not match x {(rows, dim)}")
    if gate.ndim == 2:
        if tuple(gate.shape) != (rows, dim) or gate.stride(1) != 1:
            raise ValueError(f"gate {tuple(gate.shape)} stride {gate.stride()} invalid for {(rows, dim)}")
        gate_heads = 1
        gate_tok_stride = gate.stride(0)
        gate_head_stride = 0
    elif gate.ndim == 3:
        if gate.shape[0] * gate.shape[1] != rows or gate.shape[2] != dim or gate.stride(2) != 1:
            raise ValueError(f"gate {tuple(gate.shape)} stride {gate.stride()} invalid for {(rows, dim)}")
        gate_heads = gate.shape[1]
        gate_tok_stride = gate.stride(0)
        gate_head_stride = gate.stride(1)
    else:
        raise ValueError(f"gate {tuple(gate.shape)} must be 2D or 3D")
    if x.stride(1) != 1 or not weight.is_contiguous():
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
            gate_tok_stride,
            gate_head_stride,
            eps,
            HEADS=gate_heads,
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
def _norm_rope_vec(src_row, w_ptr, cos_ptr, sin_ptr, tok, rope_stride, eps, DIM: tl.constexpr, ROTARY: tl.constexpr):
    """Per-head one-centered RMSNorm + partial NeoX RoPE with exact BF16 rounding points."""
    cols = tl.arange(0, DIM)
    half = ROTARY // 2
    rotated = cols < ROTARY
    partner = tl.where(cols < half, cols + half, cols - half)
    partner = tl.where(rotated, partner, cols)
    x = tl.load(src_row + cols).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + eps)
    scale = 1.0 + tl.load(w_ptr + cols).to(tl.float32)
    normed = _round_bf16(x * inverse * scale)
    x_partner = tl.load(src_row + partner).to(tl.float32)
    scale_partner = 1.0 + tl.load(w_ptr + partner).to(tl.float32)
    normed_partner = _round_bf16(x_partner * inverse * scale_partner)
    signed_partner = tl.where(cols < half, -normed_partner, normed_partner)
    rope = tok * rope_stride + tl.where(rotated, cols, 0)
    c = tl.load(cos_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + rope, mask=rotated, other=0.0).to(tl.float32)
    turned = _round_bf16(normed * c) + _round_bf16(signed_partner * s)
    return tl.where(rotated, _round_bf16(turned), normed).to(src_row.dtype.element_ty)


@triton.jit
def _resolve_cache_slot(
    positions_ptr,
    token_rows_ptr,
    slab_ids_ptr,
    slotnums_ptr,
    first_blocks_ptr,
    tok,
    tokens_per_row,
    pos_b_stride,
    pos_t_stride,
    slab_stride,
    slot_stride,
    table_width,
    PAGE: tl.constexpr,
    SHIFT: tl.constexpr,
    IS_PACKED: tl.constexpr,
):
    b = tok // tokens_per_row
    t = tok % tokens_per_row
    pos = tl.load(positions_ptr + b * pos_b_stride + t * pos_t_stride).to(tl.int64)
    physical = pos + SHIFT
    table_row = tl.load(token_rows_ptr + tok).to(tl.int64) if IS_PACKED else b
    logical = physical // PAGE
    first = tl.load(first_blocks_ptr + table_row).to(tl.int64)
    col = logical - first
    valid = (col >= 0) & (col < table_width) & (physical >= 0)
    gather = tl.minimum(tl.maximum(col, 0), table_width - 1)
    slab = tl.where(valid, tl.load(slab_ids_ptr + table_row * slab_stride + gather).to(tl.int64), 0)
    slot = tl.where(valid, tl.load(slotnums_ptr + table_row * slot_stride + gather).to(tl.int64), 0)
    offset = tl.where(valid, physical % PAGE, 0)
    return slab, slot, offset


@triton.jit(
    do_not_specialize=(
        "fused_stride",
        "rope_stride",
        "tokens_per_row",
        "pos_b_stride",
        "pos_t_stride",
        "slab_stride",
        "slot_stride",
        "table_width",
        "kv_page_stride",
        "kv_tok_stride",
        "slab_units",
        "block_units",
        "cache_layer",
        "full_layers",
        "rows_per_unit",
        "mtp_blocks_per_slab",
        "mtp_rows_per_block",
    )
)
def _fused_qkv_idx_norm_rope_kv_store_kernel(
    fused_ptr,
    q_norm_w,
    k_norm_w,
    idx_q_norm_w,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    token_rows_ptr,
    slab_ids_ptr,
    slotnums_ptr,
    first_blocks_ptr,
    q_out_ptr,
    idx_q_out_ptr,
    keys_cache_ptr,
    values_cache_ptr,
    index_rows_ptr,
    fused_stride,
    rope_stride,
    tokens_per_row,
    pos_b_stride,
    pos_t_stride,
    slab_stride,
    slot_stride,
    table_width,
    kv_page_stride,
    kv_tok_stride,
    slab_units,
    block_units,
    cache_layer,
    full_layers,
    rows_per_unit,
    mtp_blocks_per_slab,
    mtp_rows_per_block,
    eps,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    IDX_HEADS: tl.constexpr,
    IDX_DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    PAGE: tl.constexpr,
    SHIFT: tl.constexpr,
    IS_MTP: tl.constexpr,
    IS_PACKED: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """One PDL kernel for QSA post-projection boundary: Q/K/idx_q norm+RoPE + paged K/V/idx_k scatter."""
    if USE_PDL:
        gdc_wait()
    tok = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1)
    row_base = fused_ptr + tok * fused_stride
    Q_END: tl.constexpr = HEADS * 2 * DIM
    K_END: tl.constexpr = Q_END + KV_HEADS * DIM
    V_END: tl.constexpr = K_END + KV_HEADS * DIM
    IQ_END: tl.constexpr = V_END + IDX_HEADS * IDX_DIM

    if item < HEADS:
        src_q = row_base + item * (2 * DIM)
        res_q = _norm_rope_vec(src_q, q_norm_w, cos_ptr, sin_ptr, tok, rope_stride, eps, DIM, ROTARY)
        if USE_PDL:
            gdc_launch_dependents()
        cols_q = tl.arange(0, DIM)
        tl.store(q_out_ptr + (tok * HEADS + item) * DIM + cols_q, res_q)
    elif item < HEADS + KV_HEADS:
        kh_k = item - HEADS
        src_k = row_base + Q_END + kh_k * DIM
        res_k = _norm_rope_vec(src_k, k_norm_w, cos_ptr, sin_ptr, tok, rope_stride, eps, DIM, ROTARY)
        slab_k, slot_k, offset_k = _resolve_cache_slot(
            positions_ptr,
            token_rows_ptr,
            slab_ids_ptr,
            slotnums_ptr,
            first_blocks_ptr,
            tok,
            tokens_per_row,
            pos_b_stride,
            pos_t_stride,
            slab_stride,
            slot_stride,
            table_width,
            PAGE,
            SHIFT,
            IS_PACKED,
        )
        if USE_PDL:
            gdc_launch_dependents()
        kv_page_k = (
            slab_k * mtp_blocks_per_slab + slot_k
            if IS_MTP
            else slab_k * slab_units + slot_k * block_units + cache_layer
        )
        cols_k = tl.arange(0, DIM)
        dst_k = keys_cache_ptr + kv_page_k * kv_page_stride + offset_k * kv_tok_stride + kh_k * DIM + cols_k
        tl.store(dst_k, res_k)
    elif item < HEADS + 2 * KV_HEADS:
        kh_v = item - HEADS - KV_HEADS
        cols_v = tl.arange(0, DIM)
        val_v = tl.load(row_base + K_END + kh_v * DIM + cols_v)
        slab_v, slot_v, offset_v = _resolve_cache_slot(
            positions_ptr,
            token_rows_ptr,
            slab_ids_ptr,
            slotnums_ptr,
            first_blocks_ptr,
            tok,
            tokens_per_row,
            pos_b_stride,
            pos_t_stride,
            slab_stride,
            slot_stride,
            table_width,
            PAGE,
            SHIFT,
            IS_PACKED,
        )
        if USE_PDL:
            gdc_launch_dependents()
        kv_page_v = (
            slab_v * mtp_blocks_per_slab + slot_v
            if IS_MTP
            else slab_v * slab_units + slot_v * block_units + cache_layer
        )
        dst_v = values_cache_ptr + kv_page_v * kv_page_stride + offset_v * kv_tok_stride + kh_v * DIM + cols_v
        tl.store(dst_v, val_v)
    elif item < HEADS + 2 * KV_HEADS + IDX_HEADS:
        ih = item - HEADS - 2 * KV_HEADS
        src_iq = row_base + V_END + ih * IDX_DIM
        res_iq = _norm_rope_vec(src_iq, idx_q_norm_w, cos_ptr, sin_ptr, tok, rope_stride, eps, IDX_DIM, ROTARY)
        if USE_PDL:
            gdc_launch_dependents()
        cols_iq = tl.arange(0, IDX_DIM)
        tl.store(idx_q_out_ptr + (tok * IDX_HEADS + ih) * IDX_DIM + cols_iq, res_iq)
    else:
        cols_ik = tl.arange(0, IDX_DIM)
        ik_val = tl.load(row_base + IQ_END + cols_ik)
        slab_i, slot_i, offset_i = _resolve_cache_slot(
            positions_ptr,
            token_rows_ptr,
            slab_ids_ptr,
            slotnums_ptr,
            first_blocks_ptr,
            tok,
            tokens_per_row,
            pos_b_stride,
            pos_t_stride,
            slab_stride,
            slot_stride,
            table_width,
            PAGE,
            SHIFT,
            IS_PACKED,
        )
        if USE_PDL:
            gdc_launch_dependents()
        if IS_MTP:
            kv_page_i = slab_i * mtp_blocks_per_slab + slot_i
            idx_row = kv_page_i * mtp_rows_per_block + rows_per_unit + offset_i
        else:
            idx_page = slab_i * slab_units + slot_i * block_units + full_layers
            idx_row = idx_page * rows_per_unit + cache_layer * PAGE + offset_i
        tl.store(index_rows_ptr + idx_row * IDX_DIM + cols_ik, ik_val)


def fused_qkv_idx_norm_rope_kv_store(
    fused_out: Tensor,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    idx_q_norm_w: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
    cache,
    *,
    cache_group: int,
    cache_layer: int,
    storage_shift: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    idx_heads: int,
    idx_dim: int,
    pdl: bool = False,
    interpreted: bool = False,
) -> tuple[Tensor, Tensor]:
    """Fused Q/K/idx_q RMSNorm+RoPE and paged K/V/idx_k scatter from merged ``qkv_idx`` output.

    ``fused_out``: [B, T, heads*2*head_dim + 2*kv_heads*head_dim + (idx_heads+1)*idx_dim] BF16.
    Returns contiguous ``(query [B, T, heads, head_dim], index_query [B, T, idx_heads, idx_dim])``.
    """
    _require_kernel_device(fused_out, "fused_qkv_idx_norm_rope_kv_store", interpreted)
    if fused_out.dim() != 3 or positions.dim() != 2:
        raise ValueError(f"expected 3D fused_out and 2D positions, got {fused_out.shape}, {positions.shape}")
    batch, tokens, width = fused_out.shape
    expected_width = heads * 2 * head_dim + 2 * kv_heads * head_dim + (idx_heads + 1) * idx_dim
    if width != expected_width or fused_out.stride(2) != 1:
        raise ValueError(f"fused_out shape {tuple(fused_out.shape)} stride {fused_out.stride()} invalid")
    if interpreted and fused_out.dtype == cos.dtype == sin.dtype == torch.float32:
        pass  # Triton's interpreter reads FP32 cleanly (results still rounded at BF16 points)
    elif fused_out.dtype != torch.bfloat16 or cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16:
        raise ValueError("fused_qkv_idx_norm_rope_kv_store requires BF16 fused_out/cos/sin")
    if tokens == 1:
        fused_stride = fused_out.stride(0)
    elif batch == 1 or fused_out.stride(0) == tokens * fused_out.stride(1):
        fused_stride = fused_out.stride(1)
    else:
        raise ValueError(f"fused_out strides {fused_out.stride()} are not [token, width] addressable")
    rotary = cos.shape[-1]
    if tuple(cos.shape) != (batch, tokens, rotary) or sin.shape != cos.shape:
        raise ValueError(f"cos/sin {tuple(cos.shape)}/{tuple(sin.shape)} disagree with {(batch, tokens, rotary)}")
    cos_rows = cos.reshape(batch * tokens, rotary)
    sin_rows = sin.reshape(batch * tokens, rotary)
    if cos_rows.stride(1) != 1 or sin_rows.stride() != cos_rows.stride():
        raise ValueError("cos/sin need unit feature strides and equal layouts")
    if (
        head_dim & (head_dim - 1)
        or idx_dim & (idx_dim - 1)
        or rotary % 2
        or rotary > min(head_dim, idx_dim)
    ):
        raise ValueError(f"unsupported norm/rotary geometry D={head_dim} ID={idx_dim} R={rotary}")
    if (
        tuple(q_norm_w.shape) != (head_dim,)
        or tuple(k_norm_w.shape) != (head_dim,)
        or tuple(idx_q_norm_w.shape) != (idx_dim,)
        or not (q_norm_w.is_contiguous() and k_norm_w.is_contiguous() and idx_q_norm_w.is_contiguous())
    ):
        raise ValueError("norm weights must be contiguous and match head dims")
    if cache_group not in (0, 2):
        raise ValueError(f"unsupported Qwen4 cache_group {cache_group}")
    is_mtp = cache_group == 2
    if is_mtp and cache_layer != 0:
        raise ValueError(f"MTP_GROUP has only layer 0, got {cache_layer}")
    group = cache.groups[cache_group]
    if group.live_state:
        raise ValueError("KV cache group must not be live_state")
    if group.slab_ids.shape[1] == 0:
        raise ValueError("cache page table width must be positive")
    if group.slab_ids.stride(1) != 1 or group.slotnums.stride(1) != 1 or not group.first_blocks.is_contiguous():
        raise ValueError("cache page tables need unit column strides")
    keys_cache, values_cache = cache.kv_tensors(cache_group)
    if (
        keys_cache.stride() != values_cache.stride()
        or keys_cache.stride(3) != 1
        or keys_cache.stride(2) != head_dim
    ):
        raise ValueError("KV cache tensors need matching contiguous head strides")
    index_rows = cache.index_rows
    if index_rows.shape[-1] != idx_dim or not index_rows.is_contiguous():
        raise ValueError("index_rows must be contiguous [N, idx_dim]")
    geometry = cache.geometry
    rows_per_unit = geometry.unit_elements // geometry.index_dim
    mtp_rows_per_block = (geometry.mtp_block_elements // geometry.index_dim) if is_mtp else 0
    is_packed = hasattr(cache, "token_rows")
    token_rows = cache.token_rows if is_packed else positions

    q_out = torch.empty((batch, tokens, heads, head_dim), dtype=fused_out.dtype, device=fused_out.device)
    idx_q_out = torch.empty((batch, tokens, idx_heads, idx_dim), dtype=fused_out.dtype, device=fused_out.device)
    total_tokens = batch * tokens
    if total_tokens:
        use_pdl = bool(pdl and not interpreted)
        if use_pdl and not HAS_GDC:
            raise RuntimeError("PDL enabled but this Triton has no gdc_wait")
        launch = {"launch_pdl": True} if use_pdl else {}
        items = heads + 2 * kv_heads + idx_heads + 1
        _fused_qkv_idx_norm_rope_kv_store_kernel[(total_tokens, items)](
            fused_out,
            q_norm_w,
            k_norm_w,
            idx_q_norm_w,
            cos_rows,
            sin_rows,
            positions,
            token_rows,
            group.slab_ids,
            group.slotnums,
            group.first_blocks,
            q_out,
            idx_q_out,
            keys_cache,
            values_cache,
            index_rows,
            fused_stride,
            cos_rows.stride(0),
            tokens,
            positions.stride(0),
            positions.stride(1),
            group.slab_ids.stride(0),
            group.slotnums.stride(0),
            group.slab_ids.shape[1],
            keys_cache.stride(0),
            keys_cache.stride(1),
            geometry.slab_units,
            geometry.block_units,
            cache_layer,
            geometry.full_layers,
            rows_per_unit,
            geometry.mtp_blocks_per_slab,
            mtp_rows_per_block,
            eps,
            HEADS=heads,
            KV_HEADS=kv_heads,
            DIM=head_dim,
            IDX_HEADS=idx_heads,
            IDX_DIM=idx_dim,
            ROTARY=rotary,
            PAGE=_PAGE_TOKENS,
            SHIFT=storage_shift,
            IS_MTP=is_mtp,
            IS_PACKED=is_packed,
            USE_PDL=use_pdl,
            num_warps=2,
            **launch,
        )
    return q_out, idx_q_out


__all__ = ["PDL_KERNELS", "fused_qkv_idx_norm_rope_kv_store", "gated_rms_norm", "rms_norm_rope"]
