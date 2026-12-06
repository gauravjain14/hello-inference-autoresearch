"""Fused hyper-connection (HC) ops for Qwen4 decode.

The reference ``Qwen4GatedResidual`` plus the following ``inject`` is about 23 small
PyTorch kernels per call (group RMSNorm in FP32, two low-rank projections, sigmoid
gates, a mean over the streams, the gated residual add), and a decode step makes 81
calls. Decode runs them as three launches per call instead:

1. ``inject_norm``: the previous block's gated residual add (``hyper + output * 2 *
   sigmoid(logits / hc)``) and the group RMSNorm of the result, one program per
   (row, stream);
2. one GEMM of the normed streams against ``[input_mix_weight_down;
   block_inject_weight]`` (the two weights share one storage, see
   ``Qwen4GatedResidual.fuse_projections``);
3. ``mix_up``: ``silu(down / hc)``, the up projection, ``sigmoid``, the product with
   the normed streams and the mean over the streams, one program per column block.

Every intermediate is rounded to BF16 where the reference rounds it (the reference
runs these ops on BF16 tensors), so the results differ from the eager chain only by
reduction order and the exp/rsqrt implementations.

On CPU tensors the same math runs as PyTorch ops (``*_reference``); the CUDA runner
always takes the Triton kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _inject_norm_kernel(
    hyper,
    output,
    logits,
    logits_stride,
    hyper_out,
    normed,
    norm_weight,
    eps,
    HIDDEN: tl.constexpr,
    STREAMS: tl.constexpr,
    INJECT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    stream = tl.program_id(1)
    columns = tl.arange(0, HIDDEN)
    offset = row * (STREAMS * HIDDEN) + stream * HIDDEN + columns
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    scale = 1.0 + tl.load(norm_weight + stream * HIDDEN + columns).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(hyper + offset)
    if INJECT:
        raw = tl.load(logits + row * logits_stride + stream).to(tl.float32)
        block = tl.load(output + row * HIDDEN + columns).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
        gate = (1.0 / (1.0 + tl.exp(-scaled))).to(tl.bfloat16).to(tl.float32) * 2.0
        added = (block * gate).to(tl.bfloat16).to(tl.float32)
        x = (x.to(tl.float32) + added).to(tl.bfloat16)
        tl.store(hyper_out + offset, x)
    elif USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    xf = x.to(tl.float32)
    inverse = tl.rsqrt(tl.sum(xf * xf, axis=0) / HIDDEN + eps)
    tl.store(normed + offset, (xf * inverse * scale).to(tl.bfloat16))


@triton.jit
def _mix_up_kernel(
    projected,
    projected_stride,
    up_weight,
    normed,
    mixed,
    rows,
    HIDDEN: tl.constexpr,
    LOWRANK: tl.constexpr,
    STREAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row_ids = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    inner = tl.arange(0, LOWRANK)
    live = row_ids < rows
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    raw = tl.load(
        projected + row_ids[:, None] * projected_stride + inner[None, :],
        mask=live[:, None],
        other=0.0,
    ).to(tl.float32)
    scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
    activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
    total = tl.zeros([BLOCK_ROWS, BLOCK_COLUMNS], dtype=tl.float32)
    for stream in tl.static_range(STREAMS):
        features = stream * HIDDEN + columns
        weight = tl.load(up_weight + features[None, :] * LOWRANK + inner[:, None])
        up = tl.dot(activated, weight).to(tl.bfloat16).to(tl.float32)
        gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
        values = tl.load(
            normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        total += (gate * values).to(tl.bfloat16).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        mixed + row_ids[:, None] * HIDDEN + columns[None, :],
        (total / STREAMS).to(tl.bfloat16),
        mask=live[:, None],
    )


_MIX_ROWS = 16  # tl.dot needs at least 16 rows; decode batches are padded by masking
_MIX_COLUMNS = 16  # 2048 / 16 = 128 programs per 16 rows: one per SM at batch <= 16
# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {"_inject_norm_kernel": ("norm_weight",), "_mix_up_kernel": ()}


def _launch(pdl: bool) -> dict[str, bool]:
    return {"launch_pdl": True} if pdl else {}


def _check(tensor: Tensor, name: str, shape: tuple[int, ...]) -> None:
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {tensor.dtype}")


def apply_pending(hyper: Tensor, pending: tuple[Tensor, Tensor], streams: int) -> Tensor:
    """The reference ``inject`` with weights ``2 * sigmoid(logits / hc)`` (PyTorch ops)."""
    output, logits = pending
    weights = 2 * torch.sigmoid(logits / streams)
    return hyper + (output.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def inject_norm_reference(
    hyper: Tensor,
    pending: tuple[Tensor, Tensor] | None,
    norm_weight: Tensor,
    eps: float,
    streams: int,
) -> tuple[Tensor, Tensor]:
    """PyTorch form of ``inject_norm`` (the reference model's op order)."""
    if pending is not None:
        hyper = apply_pending(hyper, pending, streams)
    grouped = hyper.float().unflatten(-1, (streams, -1))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)
    normed = (normalized.flatten(-2) * (1.0 + norm_weight.float())).to(hyper.dtype)
    return hyper, normed


def inject_norm(
    hyper: Tensor,
    pending: tuple[Tensor, Tensor] | None,
    norm_weight: Tensor,
    eps: float,
    streams: int,
    pdl: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply a pending gated residual add, then the per-stream RMSNorm.

    ``hyper`` [rows, streams * hidden]; ``pending`` is ``(output [rows, hidden],
    logits [rows, streams])`` of the previous block, with ``logits`` the raw
    ``block_inject_weight`` projection. Returns the new hyper state and its norm.
    ``pdl`` launches the kernel with programmatic dependent launch (qwen4/pdl.py).
    """
    if not hyper.is_cuda:
        return inject_norm_reference(hyper, pending, norm_weight, eps, streams)
    rows, width = hyper.shape
    hidden = width // streams
    _check(hyper, "hyper", (rows, width))
    if not hyper.is_contiguous() or not norm_weight.is_contiguous():
        raise ValueError("hyper and the norm weight must be contiguous")
    if hidden * streams != width or hidden & (hidden - 1) or norm_weight.numel() != width:
        raise ValueError(f"unsupported HC geometry width={width} streams={streams}")
    normed = torch.empty_like(hyper)
    if pending is None:
        output, logits, hyper_out, stride = hyper, hyper, hyper, 0
    else:
        output, logits = pending
        _check(output, "output", (rows, hidden))
        _check(logits, "inject logits", (rows, streams))
        if not output.is_contiguous() or logits.stride(-1) != 1:
            raise ValueError("block output must be contiguous and logits unit-strided")
        hyper_out, stride = torch.empty_like(hyper), logits.stride(0)
    _inject_norm_kernel[(rows, streams)](
        hyper,
        output,
        logits,
        stride,
        hyper_out,
        normed,
        norm_weight,
        eps,
        HIDDEN=hidden,
        STREAMS=streams,
        INJECT=pending is not None,
        USE_PDL=pdl,
        num_warps=8,
        **_launch(pdl),
    )
    return hyper_out, normed


def mix_up_reference(
    projected: Tensor, up_weight: Tensor, normed: Tensor, streams: int
) -> Tensor:
    """PyTorch form of ``mix_up`` (the reference model's op order)."""
    mix = torch.nn.functional.silu(projected / streams)
    mix = torch.sigmoid(torch.nn.functional.linear(mix, up_weight))
    shape = (streams, normed.shape[-1] // streams)
    return (mix.unflatten(-1, shape) * normed.unflatten(-1, shape)).mean(-2)


def mix_up(
    projected: Tensor, up_weight: Tensor, normed: Tensor, streams: int, pdl: bool = False
) -> Tensor:
    """``mean_s(sigmoid(up(silu(projected / hc)))_s * normed_s)`` -> [rows, hidden].

    ``projected`` [rows, lowrank] (may be a column slice of a wider GEMM output),
    ``up_weight`` [streams * hidden, lowrank], ``normed`` [rows, streams * hidden].
    ``pdl`` launches the kernel with programmatic dependent launch (qwen4/pdl.py).
    """
    if not normed.is_cuda:
        return mix_up_reference(projected, up_weight, normed, streams)
    rows, width = normed.shape
    hidden = width // streams
    lowrank = up_weight.shape[1]
    _check(normed, "normed", (rows, width))
    _check(projected, "projected", (rows, lowrank))
    _check(up_weight, "up weight", (width, lowrank))
    if projected.stride(-1) != 1 or not up_weight.is_contiguous() or not normed.is_contiguous():
        raise ValueError("mix_up needs unit-strided projections and contiguous weights")
    if hidden % _MIX_COLUMNS or lowrank & (lowrank - 1):
        raise ValueError(f"unsupported HC geometry hidden={hidden} lowrank={lowrank}")
    mixed = torch.empty((rows, hidden), dtype=normed.dtype, device=normed.device)
    grid = (hidden // _MIX_COLUMNS, triton.cdiv(rows, _MIX_ROWS))
    _mix_up_kernel[grid](
        projected,
        projected.stride(0),
        up_weight,
        normed,
        mixed,
        rows,
        HIDDEN=hidden,
        LOWRANK=lowrank,
        STREAMS=streams,
        BLOCK_ROWS=_MIX_ROWS,
        BLOCK_COLUMNS=_MIX_COLUMNS,
        USE_PDL=pdl,
        num_warps=4,
        **_launch(pdl),
    )
    return mixed


def hyper_decode(
    hyper: Tensor,
    pending: tuple[Tensor, Tensor] | None,
    *,
    norm_weight: Tensor,
    eps: float,
    streams: int,
    projection: Tensor,
    up_weight: Tensor,
    pdl: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """One hyper-connection on [rows, streams * hidden] with ``pending`` folded in.

    ``projection`` is ``[down; inject]`` ([lowrank + streams, width]) or just the down
    weight ([lowrank, width]) for the final mixer. Returns the injected hyper state,
    the block input [rows, hidden] and the raw inject logits [rows, streams] (None
    without an inject projection). ``pdl``: both Triton kernels use PDL (qwen4/pdl.py).
    """
    lowrank = up_weight.shape[1]
    if projection.shape[0] not in (lowrank, lowrank + streams):
        raise ValueError(f"projection has {projection.shape[0]} rows for lowrank {lowrank}")
    hyper, normed = inject_norm(hyper, pending, norm_weight, eps, streams, pdl)
    projected = torch.nn.functional.linear(normed, projection)
    mixed = mix_up(projected[:, :lowrank], up_weight, normed, streams, pdl)
    logits = projected[:, lowrank:] if projection.shape[0] > lowrank else None
    return hyper, mixed, logits


__all__ = [
    "PDL_KERNELS",
    "apply_pending",
    "hyper_decode",
    "inject_norm",
    "inject_norm_reference",
    "mix_up",
    "mix_up_reference",
]
