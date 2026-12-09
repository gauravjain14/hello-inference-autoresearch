"""Fused Triton varlen causal depthwise conv1d + SiLU and GDN beta/decay for Qwen4 prefill.

Replaces ``StateLayout.causal_conv`` + ``F.silu`` + ``torch.split`` + 6 PyTorch beta/decay
launches in ``Qwen4GatedDeltaNet.forward`` (30 layers) and ``Qwen4PLELayer.forward`` (1 layer).

Previously, ``StateLayout.causal_conv`` allocated a ``[T + N*S, C]`` extended buffer (~604 MB
at T=36864, C=8192), scattered tokens and states, transposed twice, ran cuDNN conv1d, gathered
outputs, transposed again, and ran ``F.silu`` (~4.2 GB HBM traffic per GDN layer).

Here:
1. ``_varlen_conv1d_silu_kernel`` reads directly from the strided ``qkv`` slice of the merged
   GDN projection ``[T, 12352]`` (or contiguous PLE ``[T, 8192]``) and per-row initial states
   ``[N, C, S]``, accumulates width-4 depthwise conv in FP32, rounds to BF16 (matching PyTorch
   BF16 ``conv1d``), applies SiLU in FP32 -> BF16, and writes either directly into contiguous
   ``(q, k, v)`` tensors (zero split/copy overhead for FLA) or a single ``[1, T, C]`` tensor.
2. ``_varlen_conv1d_tail_kernel`` writes each packed row's final ``[N, C, S]`` state directly.
3. ``_gdn_beta_decay_kernel`` computes ``beta = bf16(sigmoid(b))`` and
   ``decay = -exp(A_log) * softplus(a + dt_bias)`` from the strided ``a, b`` columns in 1 launch.

Kernel sources take no postponed annotations: Triton's interpreter reads constexpr parameters
from evaluated annotations.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

PDL_KERNELS = {
    "_varlen_conv1d_silu_kernel": ("w_ptr",),
    "_varlen_conv1d_tail_kernel": (),
    "_gdn_beta_decay_kernel": ("a_log_ptr", "dt_bias_ptr"),
}


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit(
    do_not_specialize=(
        "T",
        "C",
        "x_row_stride",
        "state_row_stride",
        "state_ch_stride",
        "key_dim",
        "val_dim",
    )
)
def _varlen_conv1d_silu_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    cu_seqlens_ptr,
    token_rows_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    T,
    C,
    x_row_stride,
    state_row_stride,
    state_ch_stride,
    key_dim,
    val_dim,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    SPLIT_QKV: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tl.static_assert(W == 4, "Qwen4 causal conv1d uses width-4 kernels")
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c0 = pid_c * BC
    c_ids = c0 + tl.arange(0, BC)
    c_valid = c_ids < C

    w0 = tl.load(w_ptr + c_ids * W + 0, mask=c_valid, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c_ids * W + 1, mask=c_valid, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c_ids * W + 2, mask=c_valid, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c_ids * W + 3, mask=c_valid, other=0.0).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    t_ids = pid_t * BT + tl.arange(0, BT)
    t_valid = t_ids < T
    row_ids = tl.load(token_rows_ptr + t_ids, mask=t_valid, other=0)
    row_starts = tl.load(cu_seqlens_ptr + row_ids, mask=t_valid, other=0)
    local_t = t_ids - row_starts

    S: tl.constexpr = (W - 1) * DILATION
    min_local = tl.min(tl.where(t_valid, local_t, S), axis=0)
    mask_2d = t_valid[:, None] & c_valid[None, :]
    c_i64 = c_ids.to(tl.int64)[None, :]

    if min_local >= S:
        x0 = tl.load(x_ptr + (t_ids - 3 * DILATION).to(tl.int64)[:, None] * x_row_stride + c_i64, mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + (t_ids - 2 * DILATION).to(tl.int64)[:, None] * x_row_stride + c_i64, mask=mask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + (t_ids - 1 * DILATION).to(tl.int64)[:, None] * x_row_stride + c_i64, mask=mask_2d, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + t_ids.to(tl.int64)[:, None] * x_row_stride + c_i64, mask=mask_2d, other=0.0).to(tl.float32)
        acc = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
    else:
        st_base = row_ids.to(tl.int64)[:, None] * state_row_stride + c_i64 * state_ch_stride
        # Tap 0: offset -3 * DILATION
        p0 = local_t - 3 * DILATION
        in_x0 = t_valid & (p0 >= 0)
        in_s0 = t_valid & (p0 < 0)
        vx0 = tl.load(x_ptr + tl.where(in_x0, t_ids - 3 * DILATION, 0).to(tl.int64)[:, None] * x_row_stride + c_i64, mask=in_x0[:, None] & c_valid[None, :], other=0.0).to(tl.float32)
        vs0 = tl.load(state_ptr + st_base + tl.where(in_s0, S + p0, 0).to(tl.int64)[:, None], mask=in_s0[:, None] & c_valid[None, :], other=0.0).to(tl.float32)
        acc = tl.where(in_x0[:, None], vx0, vs0) * w0[None, :]

        # Tap 1: offset -2 * DILATION
        p1 = local_t - 2 * DILATION
        in_x1 = t_valid & (p1 >= 0)
        in_s1 = t_valid & (p1 < 0)
        vx1 = tl.load(x_ptr + tl.where(in_x1, t_ids - 2 * DILATION, 0).to(tl.int64)[:, None] * x_row_stride + c_i64, mask=in_x1[:, None] & c_valid[None, :], other=0.0).to(tl.float32)
        vs1 = tl.load(state_ptr + st_base + tl.where(in_s1, S + p1, 0).to(tl.int64)[:, None], mask=in_s1[:, None] & c_valid[None, :], other=0.0).to(tl.float32)
        acc += tl.where(in_x1[:, None], vx1, vs1) * w1[None, :]

        # Tap 2: offset -1 * DILATION
        p2 = local_t - 1 * DILATION
        in_x2 = t_valid & (p2 >= 0)
        in_s2 = t_valid & (p2 < 0)
        vx2 = tl.load(x_ptr + tl.where(in_x2, t_ids - 1 * DILATION, 0).to(tl.int64)[:, None] * x_row_stride + c_i64, mask=in_x2[:, None] & c_valid[None, :], other=0.0).to(tl.float32)
        vs2 = tl.load(state_ptr + st_base + tl.where(in_s2, S + p2, 0).to(tl.int64)[:, None], mask=in_s2[:, None] & c_valid[None, :], other=0.0).to(tl.float32)
        acc += tl.where(in_x2[:, None], vx2, vs2) * w2[None, :]

        # Tap 3: offset 0 (always inside x)
        x3 = tl.load(x_ptr + t_ids.to(tl.int64)[:, None] * x_row_stride + c_i64, mask=mask_2d, other=0.0).to(tl.float32)
        acc += x3 * w3[None, :]

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if x_ptr.dtype.element_ty == tl.bfloat16:
        acc = _round_bf16(acc)
    if APPLY_SILU:
        out_val = (acc * (1.0 / (1.0 + tl.exp(-acc)))).to(x_ptr.dtype.element_ty)
    else:
        out_val = acc.to(x_ptr.dtype.element_ty)

    if SPLIT_QKV:
        if c0 < key_dim:
            tl.store(q_out_ptr + t_ids.to(tl.int64)[:, None] * key_dim + c_i64, out_val, mask=mask_2d)
        elif c0 < 2 * key_dim:
            tl.store(k_out_ptr + t_ids.to(tl.int64)[:, None] * key_dim + (c_ids - key_dim).to(tl.int64)[None, :], out_val, mask=mask_2d)
        else:
            tl.store(v_out_ptr + t_ids.to(tl.int64)[:, None] * val_dim + (c_ids - 2 * key_dim).to(tl.int64)[None, :], out_val, mask=mask_2d)
    else:
        tl.store(q_out_ptr + t_ids.to(tl.int64)[:, None] * C + c_i64, out_val, mask=mask_2d)


@triton.jit(
    do_not_specialize=(
        "C",
        "x_row_stride",
        "state_row_stride",
        "state_ch_stride",
    )
)
def _varlen_conv1d_tail_kernel(
    x_ptr,
    state_ptr,
    cu_seqlens_ptr,
    out_state_ptr,
    C,
    x_row_stride,
    state_row_stride,
    state_ch_stride,
    S: tl.constexpr,
    BC: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    c_ids = tl.program_id(1) * BC + tl.arange(0, BC)
    c_valid = c_ids < C
    c_i64 = c_ids.to(tl.int64)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    start = tl.load(cu_seqlens_ptr + row)
    end = tl.load(cu_seqlens_ptr + row + 1)
    length = end - start
    in_st_base = row.to(tl.int64) * state_row_stride + c_i64 * state_ch_stride
    out_st_base = (row.to(tl.int64) * C + c_i64) * S

    for s in tl.static_range(S):
        ext_pos = length + s
        from_state = ext_pos < S
        tok_idx = end - S + s
        v_x = tl.load(
            x_ptr + tl.where(from_state, 0, tok_idx).to(tl.int64) * x_row_stride + c_i64,
            mask=c_valid & (~from_state),
            other=0,
        )
        v_s = tl.load(
            state_ptr + in_st_base + tl.where(from_state, ext_pos, 0).to(tl.int64),
            mask=c_valid & from_state,
            other=0,
        )
        tl.store(out_state_ptr + out_st_base + s, tl.where(from_state, v_s, v_x), mask=c_valid)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=("T", "proj_stride", "a_off", "b_off"))
def _gdn_beta_decay_kernel(
    proj_ptr,
    a_log_ptr,
    dt_bias_ptr,
    beta_ptr,
    decay_ptr,
    T,
    proj_stride,
    a_off,
    b_off,
    HV: tl.constexpr,
    BT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    h_ids = tl.arange(0, HV)
    neg_A = -tl.exp(tl.load(a_log_ptr + h_ids).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h_ids).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    t_ids = tl.program_id(0) * BT + tl.arange(0, BT)
    t_valid = t_ids < T
    row_base = t_ids.to(tl.int64)[:, None] * proj_stride
    a = tl.load(proj_ptr + row_base + (a_off + h_ids)[None, :], mask=t_valid[:, None], other=0.0).to(tl.float32)
    b = tl.load(proj_ptr + row_base + (b_off + h_ids)[None, :], mask=t_valid[:, None], other=0.0).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    x = a + dt_b[None, :]
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    decay = neg_A[None, :] * sp
    beta = (1.0 / (1.0 + tl.exp(-b))).to(tl.bfloat16)

    out_base = t_ids.to(tl.int64)[:, None] * HV + h_ids[None, :]
    tl.store(beta_ptr + out_base, beta, mask=t_valid[:, None])
    tl.store(decay_ptr + out_base, decay, mask=t_valid[:, None])


def varlen_causal_conv1d_silu_qkv(
    proj: Tensor,
    init_state: Tensor,
    conv_weight: Tensor,
    cu_seqlens: Tensor,
    token_rows: Tensor,
    *,
    key_dim: int,
    val_dim: int,
    pdl: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused varlen width-4 depthwise causal conv1d + SiLU on ``proj[:, :2*key_dim+val_dim]``.

    ``proj`` is ``[T, >= conv_dim]`` BF16 (unit last stride); ``init_state`` is ``[N, C, 3]`` BF16;
    ``conv_weight`` is ``[C, 1, 4]`` or ``[C, 4]`` BF16. Returns contiguous
    ``(query [1, T, key_dim], key [1, T, key_dim], value [1, T, val_dim], new_state [N, C, 3])``.
    """
    conv_dim = 2 * key_dim + val_dim
    tokens = proj.shape[0]
    rows = init_state.shape[0]
    if proj.ndim != 2 or proj.stride(1) != 1 or proj.shape[1] < conv_dim:
        raise ValueError(f"proj {tuple(proj.shape)} stride {proj.stride()} invalid for conv_dim={conv_dim}")
    if init_state.shape != (rows, conv_dim, 3) or init_state.stride(2) != 1:
        raise ValueError(f"init_state {tuple(init_state.shape)} must be [N, {conv_dim}, 3] with unit last stride")
    if key_dim % 64 or val_dim % 64:
        raise ValueError(f"key_dim={key_dim} and val_dim={val_dim} must be multiples of 64")
    w = conv_weight.reshape(conv_dim, 4).contiguous()
    q_out = torch.empty((1, tokens, key_dim), dtype=proj.dtype, device=proj.device)
    k_out = torch.empty((1, tokens, key_dim), dtype=proj.dtype, device=proj.device)
    v_out = torch.empty((1, tokens, val_dim), dtype=proj.dtype, device=proj.device)
    new_state = torch.empty((rows, conv_dim, 3), dtype=proj.dtype, device=proj.device)
    launch = {"launch_pdl": True} if pdl else {}
    bt, bc = 64, 64
    if tokens:
        _varlen_conv1d_silu_kernel[(triton.cdiv(tokens, bt), triton.cdiv(conv_dim, bc))](
            proj,
            init_state,
            w,
            cu_seqlens,
            token_rows,
            q_out,
            k_out,
            v_out,
            tokens,
            conv_dim,
            proj.stride(0),
            init_state.stride(0),
            init_state.stride(1),
            key_dim,
            val_dim,
            W=4,
            DILATION=1,
            SPLIT_QKV=True,
            APPLY_SILU=True,
            BT=bt,
            BC=bc,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )
    if rows:
        _varlen_conv1d_tail_kernel[(rows, triton.cdiv(conv_dim, 128))](
            proj,
            init_state,
            cu_seqlens,
            new_state,
            conv_dim,
            proj.stride(0),
            init_state.stride(0),
            init_state.stride(1),
            S=3,
            BC=128,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )
    return q_out, k_out, v_out, new_state


def varlen_causal_conv1d_silu(
    tokens_in: Tensor,
    init_state: Tensor,
    conv_weight: Tensor,
    cu_seqlens: Tensor,
    token_rows: Tensor,
    *,
    dilation: int = 1,
    apply_silu: bool = True,
    pdl: bool = False,
) -> tuple[Tensor, Tensor]:
    """Generic varlen width-4 depthwise causal conv1d (+ optional SiLU) for PLE (dilation=3) or GDN.

    ``tokens_in`` is ``[1, T, C]`` BF16; ``init_state`` is ``[N, C, S]`` BF16 where ``S = 3 * dilation``.
    Returns ``(out [1, T, C] BF16, new_state [N, C, S] BF16)``.
    """
    if tokens_in.ndim != 3 or tokens_in.shape[0] != 1:
        raise ValueError(f"expected [1, T, C], got {tuple(tokens_in.shape)}")
    x = tokens_in[0]
    if x.stride(1) != 1:
        x = x.contiguous()
    tokens, channels = x.shape
    rows = init_state.shape[0]
    state_len = 3 * dilation
    if init_state.shape != (rows, channels, state_len):
        raise ValueError(f"init_state {tuple(init_state.shape)} disagrees with (N, {channels}, {state_len})")
    if init_state.stride(2) != 1:
        init_state = init_state.contiguous()
    w = conv_weight.reshape(channels, 4).contiguous()
    out = torch.empty((1, tokens, channels), dtype=x.dtype, device=x.device)
    new_state = torch.empty((rows, channels, state_len), dtype=x.dtype, device=x.device)
    launch = {"launch_pdl": True} if pdl else {}
    bt, bc = 64, 64
    if tokens:
        _varlen_conv1d_silu_kernel[(triton.cdiv(tokens, bt), triton.cdiv(channels, bc))](
            x,
            init_state,
            w,
            cu_seqlens,
            token_rows,
            out,
            out,
            out,
            tokens,
            channels,
            x.stride(0),
            init_state.stride(0),
            init_state.stride(1),
            0,
            0,
            W=4,
            DILATION=dilation,
            SPLIT_QKV=False,
            APPLY_SILU=apply_silu,
            BT=bt,
            BC=bc,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )
    if rows:
        _varlen_conv1d_tail_kernel[(rows, triton.cdiv(channels, 128))](
            x,
            init_state,
            cu_seqlens,
            new_state,
            channels,
            x.stride(0),
            init_state.stride(0),
            init_state.stride(1),
            S=state_len,
            BC=128,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )
    return out, new_state


def gdn_beta_decay(
    proj: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    *,
    a_off: int,
    b_off: int,
    num_value_heads: int,
    pdl: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute ``beta [1, T, HV]`` BF16 and ``decay [1, T, HV]`` FP32 from merged GDN ``proj``."""
    tokens = proj.shape[0]
    if num_value_heads & (num_value_heads - 1):
        raise ValueError(f"num_value_heads must be power of 2, got {num_value_heads}")
    beta = torch.empty((1, tokens, num_value_heads), dtype=proj.dtype, device=proj.device)
    decay = torch.empty((1, tokens, num_value_heads), dtype=torch.float32, device=proj.device)
    launch = {"launch_pdl": True} if pdl else {}
    bt = 64
    if tokens:
        _gdn_beta_decay_kernel[(triton.cdiv(tokens, bt),)](
            proj,
            a_log.contiguous(),
            dt_bias.contiguous(),
            beta,
            decay,
            tokens,
            proj.stride(0),
            a_off,
            b_off,
            HV=num_value_heads,
            BT=bt,
            USE_PDL=pdl,
            num_warps=4,
            **launch,
        )
    return beta, decay


def warmup_conv_prefill(
    device,
    *,
    conv_dim: int = 8192,
    key_dim: int = 2048,
    val_dim: int = 4096,
    num_value_heads: int = 32,
    ple_width: int = 8192,
    pdl: bool = False,
) -> None:
    """Pre-compile varlen conv1d + SiLU (GDN dilation=1, PLE dilation=3) and beta/decay kernels."""
    dev = torch.device(device)
    proj = torch.zeros((4, conv_dim + val_dim + 2 * num_value_heads), dtype=torch.bfloat16, device=dev)
    st3 = torch.zeros((1, conv_dim, 3), dtype=torch.bfloat16, device=dev)
    w_gdn = torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, 4], dtype=torch.long, device=dev)
    tr = torch.zeros((4,), dtype=torch.long, device=dev)
    varlen_causal_conv1d_silu_qkv(proj, st3, w_gdn, cu, tr, key_dim=key_dim, val_dim=val_dim, pdl=pdl)
    a_log = torch.zeros((num_value_heads,), dtype=torch.float32, device=dev)
    for dt_dtype in (torch.bfloat16, torch.float32):
        dt_b = torch.zeros((num_value_heads,), dtype=dt_dtype, device=dev)
        gdn_beta_decay(
            proj, a_log, dt_b, a_off=conv_dim + val_dim, b_off=conv_dim + val_dim + num_value_heads,
            num_value_heads=num_value_heads, pdl=pdl,
        )
    ple_in = torch.zeros((1, 4, ple_width), dtype=torch.bfloat16, device=dev)
    st9 = torch.zeros((1, ple_width, 9), dtype=torch.bfloat16, device=dev)
    w_ple = torch.zeros((ple_width, 1, 4), dtype=torch.bfloat16, device=dev)
    # Qwen4PLELayer calls varlen_causal_conv1d_silu with pdl=False; warm both if pdl is enabled.
    for ple_pdl in ((False, True) if pdl else (False,)):
        varlen_causal_conv1d_silu(ple_in, st9, w_ple, cu, tr, dilation=3, apply_silu=True, pdl=ple_pdl)


__all__ = [
    "PDL_KERNELS",
    "gdn_beta_decay",
    "varlen_causal_conv1d_silu",
    "varlen_causal_conv1d_silu_qkv",
    "warmup_conv_prefill",
]
