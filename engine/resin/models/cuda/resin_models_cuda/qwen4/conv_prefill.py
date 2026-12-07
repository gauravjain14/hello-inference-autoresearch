"""Fused Triton depthwise causal conv1d + SiLU + tail-state extraction for packed Qwen4 prefill.

Replaces ``StateLayout.causal_conv`` (extend + index_put + transpose + generic depthwise conv2d
+ index_select + transpose + SiLU + tail gather = 6 kernels, ~42 ms per 8K prefill) with one
coalesced kernel reading row-major ``[T, C]`` tokens directly.
"""

# No `from __future__ import annotations`: Triton's constexpr parser evaluates annotations.
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _packed_causal_conv1d_kernel(
    tokens_ptr,
    states_ptr,
    weight_ptr,
    out_ptr,
    new_states_ptr,
    row_starts_ptr,
    row_ends_ptr,
    C,
    K: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    row = tl.program_id(2).to(tl.int64)

    row_start = tl.load(row_starts_ptr + row).to(tl.int64)
    row_end = tl.load(row_ends_ptr + row).to(tl.int64)
    row_len = row_end - row_start

    t_base = pid_t.to(tl.int64) * BLOCK_T
    if t_base >= row_len:
        return

    c_offs = pid_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < C
    C64 = C.to(tl.int64)

    t_local = t_base + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_local < row_len

    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    state_row_base = row * C64 * STATE_LEN
    for tap in tl.static_range(K):
        w = tl.load(weight_ptr + c_offs * K + tap, mask=c_mask, other=0.0).to(tl.float32)
        ext_idx = t_local + tap * DILATION
        if pid_t == 0:
            from_state = (ext_idx < STATE_LEN) & t_mask
            from_tok = (ext_idx >= STATE_LEN) & t_mask
            s_idx = tl.where(from_state, ext_idx, 0)
            s_val = tl.load(
                states_ptr + state_row_base + c_offs[None, :] * STATE_LEN + s_idx[:, None],
                mask=from_state[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            tok_idx = tl.where(from_tok, row_start + ext_idx - STATE_LEN, 0)
            t_val = tl.load(
                tokens_ptr + tok_idx[:, None] * C64 + c_offs[None, :],
                mask=from_tok[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            val = tl.where(from_state[:, None], s_val, t_val)
        else:
            tok_idx = row_start + ext_idx - STATE_LEN
            val = tl.load(
                tokens_ptr + tok_idx[:, None] * C64 + c_offs[None, :],
                mask=t_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        acc += val * w[None, :]

    raw = acc.to(tl.bfloat16)
    if APPLY_SILU:
        rf = raw.to(tl.float32)
        out_val = (rf / (1.0 + tl.exp(-rf))).to(tl.bfloat16)
    else:
        out_val = raw
    tl.store(
        out_ptr + (row_start + t_local)[:, None] * C64 + c_offs[None, :],
        out_val,
        mask=t_mask[:, None] & c_mask[None, :],
    )

    # Extract each row's new trailing state [C, STATE_LEN] once per (pid_c, row).
    if pid_t == 0:
        for j in tl.static_range(STATE_LEN):
            ext_j = row_len + j
            if ext_j < STATE_LEN:
                v = tl.load(
                    states_ptr + state_row_base + c_offs * STATE_LEN + ext_j,
                    mask=c_mask,
                    other=0.0,
                )
            else:
                v = tl.load(
                    tokens_ptr + (row_start + ext_j - STATE_LEN) * C64 + c_offs,
                    mask=c_mask,
                    other=0.0,
                )
            tl.store(
                new_states_ptr + state_row_base + c_offs * STATE_LEN + j,
                v,
                mask=c_mask,
            )


def packed_causal_conv1d(
    tokens: Tensor,
    states: Tensor,
    conv: torch.nn.Conv1d,
    packing: Any,
    *,
    apply_silu: bool = True,
) -> tuple[Tensor, Tensor]:
    """Fused per-row causal depthwise conv1d (+ optional SiLU) for packed prompt tokens.

    ``tokens``: [1, T, C] BF16; ``states``: [N, C, S] BF16 with S == (K - 1) * dilation.
    Returns ``(outputs [1, T, C] BF16, new_states [N, C, S] BF16)``.
    Falls back to ``packing.layout(S).causal_conv`` on CPU or unsupported geometries.
    """
    state_len = states.shape[-1]
    dilation = int(conv.dilation[0])
    kernel_size = int(conv.kernel_size[0])
    if (
        not tokens.is_cuda
        or tokens.dtype != torch.bfloat16
        or states.dtype != torch.bfloat16
        or conv.bias is not None
        or state_len != (kernel_size - 1) * dilation
        or kernel_size not in (2, 3, 4, 5, 6, 8)
    ):
        raw, new_states = packing.layout(state_len).causal_conv(tokens, states, conv)
        return (torch.nn.functional.silu(raw) if apply_silu else raw), new_states

    x = tokens[0].contiguous()
    s = states.contiguous()
    w = conv.weight[:, 0, :].contiguous()
    T, C = x.shape
    N = s.shape[0]
    out = torch.empty((T, C), dtype=torch.bfloat16, device=x.device)
    new_states = torch.empty_like(s)
    max_len = max(end - start for start, end in zip(packing.starts, packing.ends, strict=True))
    block_t = 64
    block_c = 64
    grid = (triton.cdiv(C, block_c), triton.cdiv(max_len, block_t), N)
    cast(Any, _packed_causal_conv1d_kernel)[grid](
        x,
        s,
        w,
        out,
        new_states,
        packing.row_starts,
        packing.row_ends,
        C,
        K=kernel_size,
        DILATION=dilation,
        STATE_LEN=state_len,
        APPLY_SILU=apply_silu,
        BLOCK_T=block_t,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out.unsqueeze(0), new_states


__all__ = ["packed_causal_conv1d"]
