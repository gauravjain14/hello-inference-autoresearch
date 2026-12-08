"""Varlen recurrent Gated DeltaNet scan for short packed prefill segments.

For long prefill sequences, FLA's ``chunk_gated_delta_rule`` amortizes state updates
through matrix-multiply chunks. For short packed segments (resumed suffixes after a
prefix-cache hit, or the short tail after an in-chunk interior state checkpoint),
FLA's multi-kernel chunk pipeline has high fixed launch overhead per layer.

This Triton kernel runs the exact FP32 Gated DeltaNet recurrence in one launch per
layer over packed varlen rows (``cu_seqlens``), parallelized across ``(row, value_head,
V_tile)`` so small batches saturate SMs. The math matches
``chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)`` and ``qwen3_5/gdn_decode.py``:
in-kernel FP32 Q/K L2 norm with ``eps=1e-6``, query scale ``K**-0.5``, FP32 recurrent
state, and output rounded to ``value.dtype``.
"""

# No postponed annotations: Triton's interpreter reads tl.constexpr from evaluated annotations.
import os
from typing import Any, cast

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

# Crossover where single-kernel recurrence beats FLA's multi-kernel chunk pipeline.
SMALL_PREFILL_MAX_LEN = 64
_BV = 32
_QK_L2_EPS = 1e-6


if triton is not None:

    @triton.jit
    def _gdn_varlen_recurrent_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        h0_ptr,
        out_ptr,
        ht_ptr,
        cu_ptr,
        q_stride_t,
        k_stride_t,
        v_stride_t,
        g_stride_t,
        beta_stride_t,
        out_stride_t,
        scale,
        HK: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
    ):
        n = tl.program_id(0)
        vh = tl.program_id(1)
        iv = tl.program_id(2)
        kh = vh // (HV // HK)

        start = tl.load(cu_ptr + n)
        end = tl.load(cu_ptr + n + 1)

        ok = tl.arange(0, K)
        ov = iv * BV + tl.arange(0, BV)
        state_base = (n * HV + vh) * K * V
        tile = ok[:, None] * V + ov[None, :]
        h = tl.load(h0_ptr + state_base + tile).to(tl.float32)

        for t in range(start, end):
            q_t = tl.load(q_ptr + t * q_stride_t + kh * K + ok).to(tl.float32)
            k_t = tl.load(k_ptr + t * k_stride_t + kh * K + ok).to(tl.float32)
            v_t = tl.load(v_ptr + t * v_stride_t + vh * V + ov).to(tl.float32)
            g_t = tl.load(g_ptr + t * g_stride_t + vh).to(tl.float32)
            b_t = tl.load(beta_ptr + t * beta_stride_t + vh).to(tl.float32)

            q_t = q_t / tl.sqrt(tl.sum(q_t * q_t) + 1e-6) * scale
            k_t = k_t / tl.sqrt(tl.sum(k_t * k_t) + 1e-6)

            h = h * tl.exp(g_t)
            v_pred = tl.sum(h * k_t[:, None], axis=0)
            delta = (v_t - v_pred) * b_t
            h = h + k_t[:, None] * delta[None, :]
            o_t = tl.sum(h * q_t[:, None], axis=0)
            tl.store(out_ptr + t * out_stride_t + vh * V + ov, o_t.to(out_ptr.dtype.element_ty))

        tl.store(ht_ptr + state_base + tile, h)


def gdn_varlen_recurrent_reference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact FP32 PyTorch reference for CPU testing and numerical verification."""
    _, tokens, num_k_heads, key_dim = query.shape
    num_v_heads, value_dim = value.shape[2], value.shape[3]
    head_ratio = num_v_heads // num_k_heads
    scale = key_dim**-0.5
    rows = cu_seqlens.numel() - 1
    out = torch.empty((1, tokens, num_v_heads, value_dim), dtype=value.dtype, device=value.device)
    final_state = torch.empty_like(initial_state, dtype=torch.float32)
    q = query[0].float()
    k = key[0].float()
    v = value[0].float()
    g = decay[0].float()
    b = beta[0].float()
    ends = cu_seqlens.tolist()
    for row in range(rows):
        h = initial_state[row].float().clone()
        for t in range(ends[row], ends[row + 1]):
            qt = q[t]
            kt = k[t]
            qt = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + _QK_L2_EPS) * scale
            kt = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + _QK_L2_EPS)
            if head_ratio > 1:
                qt = qt.repeat_interleave(head_ratio, dim=0)
                kt = kt.repeat_interleave(head_ratio, dim=0)
            h = h * torch.exp(g[t])[:, None, None]
            v_pred = (h * kt[:, :, None]).sum(dim=1)
            delta = (v[t] - v_pred) * b[t][:, None]
            h = h + kt[:, :, None] * delta[:, None, :]
            out[0, t] = (h * qt[:, :, None]).sum(dim=1).to(value.dtype)
        final_state[row] = h
    return out, final_state


def gdn_varlen_recurrent(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
) -> tuple[Tensor, Tensor]:
    """Packed varlen Gated DeltaNet scan: returns ``(output [1, T, Hv, V], final_state [N, Hv, K, V])``."""
    if not query.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        return gdn_varlen_recurrent_reference(
            query, key, value, decay, beta, initial_state, cu_seqlens
        )
    batch, tokens, num_k_heads, key_dim = query.shape
    num_v_heads, value_dim = value.shape[2], value.shape[3]
    if batch != 1 or value.shape[:2] != (1, tokens) or key.shape != query.shape:
        raise ValueError("gdn_varlen_recurrent expects packed [1, T, H, D] inputs")
    if num_v_heads % num_k_heads or value_dim % _BV or (key_dim & (key_dim - 1)):
        raise ValueError(
            f"unsupported GDN geometry Hk={num_k_heads} Hv={num_v_heads} K={key_dim} V={value_dim}"
        )
    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    g = decay.contiguous()
    b = beta.contiguous()
    h0 = initial_state.contiguous()
    cu = cu_seqlens.to(dtype=torch.int64, device=q.device).contiguous()
    rows = cu.numel() - 1
    out = torch.empty_like(v)
    ht = torch.empty((rows, num_v_heads, key_dim, value_dim), dtype=torch.float32, device=q.device)
    grid = (rows, num_v_heads, value_dim // _BV)
    cast(Any, _gdn_varlen_recurrent_kernel)[grid](
        q,
        k,
        v,
        g,
        b,
        h0,
        out,
        ht,
        cu,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        g.stride(1),
        b.stride(1),
        out.stride(1),
        key_dim**-0.5,
        HK=num_k_heads,
        HV=num_v_heads,
        K=key_dim,
        V=value_dim,
        BV=_BV,
        num_warps=4,
    )
    return out, ht


def compile_gdn_varlen_recurrent(
    device: torch.device,
    *,
    num_key_heads: int,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compile the varlen GDN kernel ahead of time so serving sees zero Triton JIT."""
    with torch.cuda.device(device):
        q = torch.empty((1, 1, num_key_heads, key_dim), dtype=dtype, device=device)
        v = torch.empty((1, 1, num_value_heads, value_dim), dtype=dtype, device=device)
        g = torch.empty((1, 1, num_value_heads), dtype=torch.float32, device=device)
        b = torch.empty((1, 1, num_value_heads), dtype=dtype, device=device)
        h = torch.empty((1, num_value_heads, key_dim, value_dim), dtype=torch.float32, device=device)
        cu = torch.tensor([0, 1], dtype=torch.int64, device=device)
        gdn_varlen_recurrent(q, q, v, g, b, h, cu)


__all__ = [
    "SMALL_PREFILL_MAX_LEN",
    "compile_gdn_varlen_recurrent",
    "gdn_varlen_recurrent",
    "gdn_varlen_recurrent_reference",
]
