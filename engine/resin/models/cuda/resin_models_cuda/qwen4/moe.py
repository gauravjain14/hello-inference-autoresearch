"""FP8 block-128 (W8A8, dynamic per-token-group activations) routed experts for sm90.

Stand-in origin: a port of vLLM's Triton ``fused_moe_kernel`` block-quantized path
and ``per_token_group_quant_fp8`` (vllm/model_executor/layers/fused_moe/fused_moe.py,
vllm/model_executor/layers/quantization/utils/fp8_utils.py), which is what vLLM runs
for block-FP8 MoE checkpoints on Hopper when DeepGEMM is off. This is the checkpoint's
own numeric recipe (``quant_method: fp8``, ``weight_block_size [128, 128]``,
``activation_scheme: dynamic``): FP32 activation scales, no UE8M0 rounding.

Routing alignment is pure torch with fixed output shapes and no host syncs, so the
whole block is CUDA-graph capturable and makes the same kernel choice in and out of
capture (the tile configuration depends only on the routed row count).
"""

from __future__ import annotations

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

FP8_MAX = 448.0
GROUP = 128


@triton.jit
def _per_token_group_quant_fp8_kernel(
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    groups_per_row,
    y_row_stride,
    eps,
    fp8_max,
    GROUP_SIZE: tl.constexpr,
):
    g = tl.program_id(0)
    row = g // groups_per_row
    column_group = g % groups_per_row
    cols = tl.arange(0, GROUP_SIZE)
    y = tl.load(y_ptr + row * y_row_stride + column_group * GROUP_SIZE + cols).to(
        tl.float32
    )
    absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    scale = absmax / fp8_max
    quantized = tl.clamp(y / scale, -fp8_max, fp8_max)
    tl.store(
        y_q_ptr + g.to(tl.int64) * GROUP_SIZE + cols,
        quantized.to(y_q_ptr.dtype.element_ty),
    )
    tl.store(y_s_ptr + g, scale)


def per_token_group_quant_fp8(x: Tensor) -> tuple[Tensor, Tensor]:
    """E4M3 values [M, K] and FP32 scales [M, K/128] (absmax / 448 per 128 columns)."""
    if x.ndim != 2 or x.shape[1] % GROUP or x.stride(1) != 1:
        raise ValueError("per-token-group FP8 quantization takes [M, K%128==0] rows")
    rows, columns = x.shape
    quantized = torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, columns // GROUP), dtype=torch.float32, device=x.device)
    if rows:
        cast(Any, _per_token_group_quant_fp8_kernel)[(rows * (columns // GROUP),)](
            x,
            quantized,
            scales,
            columns // GROUP,
            x.stride(0),
            1e-10,
            FP8_MAX,
            GROUP_SIZE=GROUP,
            num_warps=1,
        )
    return quantized, scales


@triton.jit
def _fused_moe_fp8_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    stride_asm,
    stride_bse,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    TOP_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_rows = offs_token // TOP_K
    a_ptrs = a_ptr + a_rows[:, None] * stride_am + offs_k[None, :]
    b_ptrs = b_ptr + expert * stride_be + offs_k[:, None] + offs_bn[None, :] * stride_bn
    a_scale_ptrs = a_scale_ptr + a_rows * stride_asm
    b_scale_ptrs = b_scale_ptr + expert * stride_bse + (offs_bn // 128) * stride_bsn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        remaining = K - k * BLOCK_SIZE_K
        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < remaining),
            other=0.0,
        )
        b = tl.load(b_ptrs, mask=offs_k[:, None] < remaining, other=0.0)
        k_group = (k * BLOCK_SIZE_K) // 128
        a_scale = tl.load(a_scale_ptrs + k_group, mask=token_mask, other=0.0)
        b_scale = tl.load(b_scale_ptrs + k_group)
        accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K

    if MUL_ROUTED_WEIGHT:
        weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * weight[:, None]
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(c_ptr.dtype.element_ty), mask=c_mask)


def _tile(routes: int) -> dict[str, int]:
    # vLLM's default block-FP8 shapes on H100/H200: small M for decode-sized
    # route counts, 64-row tiles for prompt chunks. Chosen from the route count
    # only, so eager and captured replays launch the same kernel.
    if routes <= 1024:
        return dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=1)
    return dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=8)


def align_routes(
    topk_ids: Tensor, num_experts: int, block_m: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Sort routes by expert, padding each expert's run to a multiple of ``block_m``.

    Returns (sorted route ids with sentinel ``routes`` for padding, expert id per
    row block, number of padded rows as a one-element device tensor). Output
    shapes depend only on the route count, never on the routing itself.
    """
    flat = topk_ids.reshape(-1).long()
    routes = flat.numel()
    device = flat.device
    counts = torch.zeros(num_experts, dtype=torch.long, device=device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    padded = (counts + block_m - 1) // block_m * block_m
    ends = padded.cumsum(0)
    starts = ends - padded
    order = torch.argsort(flat, stable=True)
    sorted_experts = flat[order]
    first = counts.cumsum(0) - counts
    rank = torch.arange(routes, device=device) - first[sorted_experts]
    capacity = (routes + num_experts * (block_m - 1) + block_m - 1) // block_m * block_m
    sorted_ids = torch.full((capacity,), routes, dtype=torch.int32, device=device)
    sorted_ids[starts[sorted_experts] + rank] = order.to(torch.int32)
    block_starts = torch.arange(0, capacity, block_m, device=device)
    expert_ids = torch.searchsorted(ends, block_starts, right=True).clamp_max(
        num_experts - 1
    )
    return sorted_ids, expert_ids.to(torch.int32), ends[-1:].to(torch.int32)


def _grouped_gemm(
    a: Tensor,
    a_scale: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    sorted_ids: Tensor,
    expert_ids: Tensor,
    padded_rows: Tensor,
    routes: int,
    top_k: int,
    tile: dict[str, int],
    topk_weights: Tensor | None,
) -> Tensor:
    _, n, k = weight.shape
    out = torch.empty((routes, n), dtype=torch.bfloat16, device=a.device)
    em = sorted_ids.numel()
    grid = (triton.cdiv(em, tile["BLOCK_SIZE_M"]) * triton.cdiv(n, tile["BLOCK_SIZE_N"]),)
    cast(Any, _fused_moe_fp8_kernel)[grid](
        a,
        weight,
        out,
        a_scale,
        weight_scale,
        out if topk_weights is None else topk_weights,
        sorted_ids,
        expert_ids,
        padded_rows,
        n,
        k,
        em,
        routes,
        a.stride(0),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        a_scale.stride(0),
        weight_scale.stride(0),
        weight_scale.stride(1),
        MUL_ROUTED_WEIGHT=topk_weights is not None,
        TOP_K=top_k,
        num_warps=4,
        num_stages=3,
        **tile,
    )
    return out


def fused_experts_fp8(
    hidden: Tensor,
    w13: Tensor,
    w13_scale: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
) -> Tensor:
    """sum_k w_k * down_k(silu(gate_k(x)) * up_k(x)) over each token's routed experts.

    hidden [T, H] BF16; w13 [E, 2I, H] E4M3 (gate rows then up rows) with
    [E, 2I/128, H/128] FP32 scales; w2 [E, H, I] E4M3 with [E, H/128, I/128].
    """
    tokens, top_k = topk_ids.shape
    routes = tokens * top_k
    num_experts, two_i, _ = w13.shape
    tile = _tile(routes)
    sorted_ids, expert_ids, padded_rows = align_routes(
        topk_ids, num_experts, tile["BLOCK_SIZE_M"]
    )
    qa, qa_scale = per_token_group_quant_fp8(hidden)
    gate_up = _grouped_gemm(
        qa, qa_scale, w13, w13_scale, sorted_ids, expert_ids, padded_rows,
        routes, top_k, tile, None,
    )
    gate, up = gate_up.float().split(two_i // 2, dim=-1)
    activated = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    qb, qb_scale = per_token_group_quant_fp8(activated)
    down = _grouped_gemm(
        qb, qb_scale, w2, w2_scale, sorted_ids, expert_ids, padded_rows,
        routes, 1, tile, topk_weights.reshape(-1).float().contiguous(),
    )
    return down.view(tokens, top_k, -1).float().sum(1).to(hidden.dtype)


def reference_experts_fp8(
    hidden: Tensor,
    w13: Tensor,
    w13_scale: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
) -> Tensor:
    """Per-expert dequantized reference with the same activation rounding (tests)."""

    def dequant(weight: Tensor, scale: Tensor) -> Tensor:
        expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return weight.float() * expanded[: weight.shape[0], : weight.shape[1]]

    def act_quant(x: Tensor) -> Tensor:
        groups = x.float().view(x.shape[0], -1, 128)
        scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) / FP8_MAX
        q = (groups / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return (q.float() * scale).view_as(x)

    out = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    xq = act_quant(hidden)
    for token in range(hidden.shape[0]):
        for slot in range(topk_ids.shape[1]):
            e = int(topk_ids[token, slot])
            gate_up = xq[token] @ dequant(w13[e], w13_scale[e]).t()
            gate, up = gate_up.to(torch.bfloat16).float().chunk(2)
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            down = act_quant(act[None])[0] @ dequant(w2[e], w2_scale[e]).t()
            out[token] += (down * topk_weights[token, slot].float()).to(
                torch.bfloat16
            ).float()
    return out.to(hidden.dtype)


__all__ = [
    "align_routes",
    "fused_experts_fp8",
    "per_token_group_quant_fp8",
    "reference_experts_fp8",
]
