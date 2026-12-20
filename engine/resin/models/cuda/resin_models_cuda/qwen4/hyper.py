"""Fused hyper-connection (HC) ops for Qwen4 decode.

The reference ``Qwen4GatedResidual`` plus the following ``inject`` is about 23 small
PyTorch kernels per call (group RMSNorm in FP32, two low-rank projections, sigmoid
gates, a mean over the streams, the gated residual add), and a decode step makes 81
calls. Decode runs them as three launches per call instead:

1. ``inject_norm``: the previous block's gated residual add (``hyper + output * 2 *
   sigmoid(logits / hc)``) and the group RMSNorm of the result, one program per
   (row, stream);
2. ``down_projection``: one split-K GEMV of the normed streams against
   ``[input_mix_weight_down; block_inject_weight]`` (the two weights share one storage,
   see ``Qwen4GatedResidual.fuse_projections``), the partials summed in a fixed order
   by the last program of each output block;
3. ``mix_up``: ``silu(down / hc)``, the up projection, ``sigmoid``, the product with
   the normed streams and the mean over the streams, one program per column block.

With PDL the down and up weights are loaded before each kernel's grid-dependency
wait, so they stream from HBM while the kernel before it still runs (a cuBLAS GEMM
in step 2 never waits or triggers, so it could not overlap).

Every intermediate is rounded to BF16 where the reference rounds it (the reference
runs these ops on BF16 tensors), so the results differ from the eager chain only by
reduction order and the exp/rsqrt implementations.

On CPU tensors the same math runs as PyTorch ops (``*_reference``); the CUDA runner
always takes the Triton kernels.

Prompt-sized blocks (more than ``DOWN_MAX_ROWS`` rows) keep step 1, run step 2 on
cuBLAS over the projection zero-padded to 272 rows, and step 3 as the reference's
silu + cuBLAS up GEMM followed by ``_gate_mean_kernel`` (sigmoid, product, stream mean).
This is chosen by row count alone, so it serves every caller with that many rows: prefill
with RESIN_QWEN4_HC_PREFILL=fused, and the MTP drafter's prompt chunk whatever that
switch says (tests/test_qwen4_hyper.py compares both paths with the PyTorch forms).
"""

# No `from __future__ import annotations`: Triton 3.2's interpreter (the CPU kernel test's) finds constexpr
# parameters only by evaluated annotation (as norms.py and gdn_fused.py note).
import os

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
def _down_kernel(
    normed,
    projection,
    partials,
    counters,
    projected,
    rows,
    outputs,
    WIDTH: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """``projected = normed @ projection.T`` (FP32 accumulation, BF16 out), split over K.

    Program (n block, split, row block) multiplies one K slice; it writes its FP32
    partial, and the last program of its (row block, n block) to arrive (device
    counter, reset by that program) sums the SPLIT partials in split order and
    stores the BF16 result: deterministic, no float atomics.
    """
    block_n = tl.program_id(0)
    split = tl.program_id(1)
    block_r = tl.program_id(2)
    BLOCK_K: tl.constexpr = WIDTH // SPLIT
    cols = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = split * BLOCK_K + tl.arange(0, BLOCK_K)
    col_live = cols < outputs
    # Weights only: loaded before the grid-dependency wait, so they stream while the
    # preceding inject_norm runs (qwen4/pdl.py).
    weight = tl.load(projection + cols[:, None] * WIDTH + ks[None, :], mask=col_live[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row_ids = block_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    live = row_ids < rows
    x = tl.load(normed + row_ids[:, None] * WIDTH + ks[None, :], mask=live[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    partial = tl.dot(x, tl.trans(weight))
    mask = live[:, None] & col_live[None, :]
    offsets = row_ids[:, None] * outputs + cols[None, :]
    stride = rows * outputs
    tl.store(partials + split * stride + offsets, partial, mask=mask)
    tl.debug_barrier()
    counter = counters + block_r * tl.num_programs(0) + block_n
    if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:
        total = tl.zeros([BLOCK_ROWS, BLOCK_N], dtype=tl.float32)
        for part in tl.static_range(SPLIT):
            total += tl.load(partials + part * stride + offsets, mask=mask, other=0.0, cache_modifier=".cg")
        tl.store(projected + offsets, total.to(tl.bfloat16), mask=mask)
        tl.store(counter, 0)


@triton.jit
def _down_b1_kernel(
    normed,
    projection,
    partials,
    counters,
    projected,
    outputs,
    WIDTH: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-row (B=1) split-K GEMV down projection (zero 16-row pad, full PDL weight prefetch)."""
    block_n = tl.program_id(0)
    split = tl.program_id(1)
    BLOCK_K: tl.constexpr = WIDTH // SPLIT
    cols = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = split * BLOCK_K + tl.arange(0, BLOCK_K)
    col_live = cols < outputs
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    weight = tl.load(projection + cols[:, None].to(tl.int64) * WIDTH + ks[None, :], mask=col_live[:, None], other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(normed + ks).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    partial = tl.sum(weight.to(tl.float32) * x[None, :], axis=1)
    tl.store(partials + split * outputs + cols, partial, mask=col_live)
    tl.debug_barrier()
    counter = counters + block_n
    if tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu") == SPLIT - 1:
        total = tl.zeros([BLOCK_N], dtype=tl.float32)
        for part in tl.static_range(SPLIT):
            total += tl.load(partials + part * outputs + cols, mask=col_live, other=0.0, cache_modifier=".cg")
        tl.store(projected + cols, total.to(tl.bfloat16), mask=col_live)
        tl.store(counter, 0)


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
    # Lane j covers stream j // BLOCK_COLUMNS, column j % BLOCK_COLUMNS: all streams in one dot.
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + tl.program_id(0) * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    inner = tl.arange(0, LOWRANK)
    live = row_ids < rows
    # Weights only: loaded before the grid-dependency wait, so they stream while the
    # down projection runs (qwen4/pdl.py). Row-major [features, LOWRANK] tile (rows
    # contiguous), transposed for the dot.
    weight = tl.load(up_weight + features[:, None] * LOWRANK + inner[None, :])
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    raw = tl.load(
        projected + row_ids[:, None] * projected_stride + inner[None, :],
        mask=live[:, None],
        other=0.0,
    ).to(tl.float32)
    scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
    activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
    up = tl.dot(activated, tl.trans(weight)).to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
    values = tl.load(
        normed + row_ids[:, None] * (STREAMS * HIDDEN) + features[None, :],
        mask=live[:, None],
        other=0.0,
    ).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    products = (gate * values).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(tl.reshape(products, [BLOCK_ROWS, STREAMS, BLOCK_COLUMNS]), axis=1)
    tl.store(
        mixed + row_ids[:, None] * HIDDEN + columns[None, :],
        (total / STREAMS).to(tl.bfloat16),
        mask=live[:, None],
    )


@triton.jit
def _mix_up_b1_kernel(
    projected,
    up_weight,
    normed,
    mixed,
    HIDDEN: tl.constexpr,
    LOWRANK: tl.constexpr,
    STREAMS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-row (B=1) SiLU + GEMV up + sigmoid + stream mean (zero 16-row pad, full PDL weight prefetch)."""
    columns = tl.program_id(0) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + tl.program_id(0) * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    inner = tl.arange(0, LOWRANK)
    # Weights only: loaded before the grid-dependency wait (qwen4/pdl.py).
    weight = tl.load(up_weight + features[:, None] * LOWRANK + inner[None, :])
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    raw = tl.load(projected + inner).to(tl.float32)
    scaled = (raw / STREAMS).to(tl.bfloat16).to(tl.float32)
    activated = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16).to(tl.float32)
    up = tl.sum(weight.to(tl.float32) * activated[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
    values = tl.load(normed + features).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    products = (gate * values).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(tl.reshape(products, [STREAMS, BLOCK_COLUMNS]), axis=0)
    tl.store(mixed + columns, (total / STREAMS).to(tl.bfloat16))


@triton.jit
def _gate_mean_kernel(
    up,
    normed,
    mixed,
    HIDDEN: tl.constexpr,
    STREAMS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """``mean_s(bf16(bf16(sigmoid(up_s)) * normed_s))`` for one (row, column block): the epilogue of the prompt
    path's cuBLAS up GEMM (``up`` is its BF16 output, as the reference rounds it)."""
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    features = tl.arange(0, STREAMS)[:, None] * HIDDEN + columns[None, :]
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    raw = tl.load(up + row * (STREAMS * HIDDEN) + features).to(tl.float32)
    values = tl.load(normed + row * (STREAMS * HIDDEN) + features).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    gate = (1.0 / (1.0 + tl.exp(-raw))).to(tl.bfloat16).to(tl.float32)
    products = (gate * values).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(products, axis=0)
    tl.store(mixed + row * HIDDEN + columns, (total / STREAMS).to(tl.bfloat16))


# Prompt-sized mix_up (rows > DOWN_MAX_ROWS): silu as PyTorch ops, the up GEMM on cuBLAS (BF16 out), then
# _gate_mean_kernel, one program per row. cuBLAS runs the K = 256 up GEMM near the tensor-core peak, which a Triton
# kernel fusing it with the gate did not reach on H200 (measurements in the commit history); narrow gate programs
# (256 columns) were several times slower than whole rows.
_GATE_COLUMNS = 2048
_GATE_WARPS = 8
_MIX_ROWS = 16  # tl.dot needs at least 16 rows; decode batches > 1 are padded by masking
_MIX_COLUMNS = 32  # 4 * 32 = 128 output rows per program (Hopper WGMMA N=128) for B > 1
_MIX_B1_COLUMNS = 4  # 512 programs x 16 rows (8 KB weight tile) for zero-pad B=1 GEMV
_MIX_WARPS = 4
_DOWN_ROWS = 16  # rows per down-projection program (tl.dot minimum; masked)
_DOWN_N = 32  # projection rows per program for B > 1 (260 -> 9 blocks x 16 splits = 144 programs)
_DOWN_B1_N = 8  # projection rows per program for zero-pad B=1 GEMV (260 -> 33 blocks x 16 splits)
_DOWN_SPLIT = 16  # K slices: 8192 / 16 = 512 columns
# Rows the down GEMV takes (decode 1-16, speculative verify B * (k + 1)); more rows go to F.linear.
DOWN_MAX_ROWS = 64
# Counters for one stream of down projections: (row blocks) x (n blocks) of them, each left zero by its call.
DOWN_COUNTERS = 1024
# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {
    "_inject_norm_kernel": ("norm_weight",),
    "_down_kernel": ("projection",),
    "_down_b1_kernel": ("projection",),
    "_mix_up_kernel": ("up_weight",),
    "_mix_up_b1_kernel": ("up_weight",),
    "_gate_mean_kernel": (),
}


PREFILL_ENV = "RESIN_QWEN4_HC_PREFILL"
PREFILL_MODES = ("reference", "fused")


def prefill_mode() -> str:
    """The prompt-path HC chosen by RESIN_QWEN4_HC_PREFILL (unset: "reference", the PyTorch ops of
    ``Qwen4GatedResidual.forward``; "fused": ``hyper_decode``'s kernels with the inject folded into the next norm);
    an unknown value is an error."""
    mode = os.environ.get(PREFILL_ENV, "reference")
    if mode not in PREFILL_MODES:
        raise ValueError(f"{PREFILL_ENV}={mode!r}: expected one of {PREFILL_MODES}")
    return mode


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
    hyper_out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply a pending gated residual add, then the per-stream RMSNorm.

    ``hyper`` [rows, streams * hidden]; ``pending`` is ``(output [rows, hidden],
    logits [rows, streams])`` of the previous block, with ``logits`` the raw
    ``block_inject_weight`` projection. Returns the new hyper state and its norm.
    ``pdl`` launches the kernel with programmatic dependent launch (qwen4/pdl.py).
    ``hyper_out`` (only with ``pending``): a contiguous buffer, not ``hyper``, that
    receives the new hyper state and is returned (a prompt graph region's static output).
    """
    if hyper_out is not None:
        if pending is None:
            raise ValueError("hyper_out needs a pending inject (without one the state is unchanged)")
        if hyper_out.shape != hyper.shape or hyper_out.dtype != hyper.dtype or not hyper_out.is_contiguous():
            raise ValueError("hyper_out must be a contiguous tensor of hyper's shape and dtype")
        if hyper_out.data_ptr() == hyper.data_ptr():
            raise ValueError("hyper_out must not alias hyper")
    if not hyper.is_cuda:
        hyper, normed = inject_norm_reference(hyper, pending, norm_weight, eps, streams)
        if hyper_out is None:
            return hyper, normed
        return hyper_out.copy_(hyper), normed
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
        stride = logits.stride(0)
        if hyper_out is None:
            hyper_out = torch.empty_like(hyper)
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
    projected: Tensor,
    up_weight: Tensor,
    normed: Tensor,
    streams: int,
    pdl: bool = False,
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
    if lowrank & (lowrank - 1):
        raise ValueError(f"unsupported HC geometry hidden={hidden} lowrank={lowrank}")
    mixed = torch.empty((rows, hidden), dtype=normed.dtype, device=normed.device)
    if rows > DOWN_MAX_ROWS:
        # Prompt-sized blocks, chosen by shape only (as down_projection), so eager and captured calls agree.
        if hidden % _GATE_COLUMNS:
            raise ValueError(f"unsupported HC geometry hidden={hidden}")
        # The reference's own ops and rounding points: BF16 silu(projected / hc), BF16 up projection.
        up = torch.nn.functional.linear(torch.nn.functional.silu(projected / streams), up_weight)
        _gate_mean_kernel[(rows, hidden // _GATE_COLUMNS)](
            up,
            normed,
            mixed,
            HIDDEN=hidden,
            STREAMS=streams,
            BLOCK_COLUMNS=_GATE_COLUMNS,
            USE_PDL=pdl,
            num_warps=_GATE_WARPS,
            **_launch(pdl),
        )
        return mixed
    if rows == 1:
        b1_cols = min(_MIX_B1_COLUMNS, hidden)
        if hidden % b1_cols:
            raise ValueError(f"unsupported HC geometry hidden={hidden} lowrank={lowrank}")
        _mix_up_b1_kernel[(hidden // b1_cols,)](
            projected,
            up_weight,
            normed,
            mixed,
            HIDDEN=hidden,
            LOWRANK=lowrank,
            STREAMS=streams,
            BLOCK_COLUMNS=b1_cols,
            USE_PDL=pdl,
            num_warps=_MIX_WARPS,
            **_launch(pdl),
        )
        return mixed
    block_columns = min(_MIX_COLUMNS, hidden)
    if hidden % block_columns:
        raise ValueError(f"unsupported HC geometry hidden={hidden} lowrank={lowrank}")
    grid = (hidden // block_columns, triton.cdiv(rows, _MIX_ROWS))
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
        BLOCK_COLUMNS=block_columns,
        USE_PDL=pdl,
        num_warps=_MIX_WARPS,
        **_launch(pdl),
    )
    return mixed


# cuBLAS runs the prompt-sized down|inject GEMM (N = 256 + 4) about 4x faster on H200 with N padded by zero rows
# to a multiple of 16 (commit history); N = 256 (the final mixer) is already one.
PROJECTION_ROW_MULTIPLE = 16


def pad_projection(projection: Tensor) -> Tensor:
    """``projection`` with zero rows appended up to a multiple of ``PROJECTION_ROW_MULTIPLE`` (itself when it is
    one already); the extra output columns are zero and ``down_projection`` drops them."""
    rows = projection.shape[0]
    target = -(-rows // PROJECTION_ROW_MULTIPLE) * PROJECTION_ROW_MULTIPLE
    if target == rows:
        return projection
    return torch.cat((projection, projection.new_zeros(target - rows, projection.shape[1])))


def counters_for(device: torch.device | str) -> Tensor:
    """Zeroed counters for one stream of ``down_projection`` calls (each call leaves them zero)."""
    return torch.zeros(DOWN_COUNTERS, dtype=torch.int32, device=device)


def down_projection(
    normed: Tensor,
    projection: Tensor,
    counters: Tensor | None = None,
    pdl: bool = False,
    *,
    interpreted: bool = False,
    padded: Tensor | None = None,
) -> Tensor:
    """``normed @ projection.T`` -> BF16 [rows, outputs] (the HC down + inject GEMM).

    CUDA (or ``interpreted``: Triton's CPU interpreter) runs ``_down_b1_kernel`` (B=1) or
    ``_down_kernel`` (2..``DOWN_MAX_ROWS``); more rows, and other CPU tensors, take ``F.linear``.
    ``counters`` (``counters_for``) may be shared by the calls of one stream; without it the call
    allocates its own. ``pdl`` as in ``inject_norm``. ``padded`` (``pad_projection``): ``projection``
    with zero rows appended; prompt-sized blocks multiply it instead and return the first ``outputs``
    columns (a strided view).
    """
    if not normed.is_cuda and not interpreted:
        return torch.nn.functional.linear(normed, projection)
    rows, width = normed.shape
    if not 1 <= rows <= DOWN_MAX_ROWS:
        if padded is None:
            return torch.nn.functional.linear(normed, projection)
        outputs = projection.shape[0]
        if padded.shape[0] < outputs or padded.shape[1] != width:
            raise ValueError(f"padded projection {tuple(padded.shape)} does not cover {tuple(projection.shape)}")
        return torch.nn.functional.linear(normed, padded)[:, :outputs]
    outputs = projection.shape[0]
    if interpreted and normed.dtype == projection.dtype == torch.float32:
        pass  # Triton's interpreter does not read BF16 correctly; its tests run FP32 (results still rounded to BF16)
    else:
        _check(normed, "normed", (rows, width))
        _check(projection, "projection", (outputs, width))
    if tuple(projection.shape) != (outputs, width):
        raise ValueError(f"projection has shape {tuple(projection.shape)}, expected ({outputs}, {width})")
    if not normed.is_contiguous() or not projection.is_contiguous():
        raise ValueError("down_projection needs contiguous normed rows and projection")
    if width % _DOWN_SPLIT or (width // _DOWN_SPLIT) & (width // _DOWN_SPLIT - 1):
        raise ValueError(f"width {width} does not split into {_DOWN_SPLIT} power-of-two slices")
    if rows == 1:
        grid_b1 = (triton.cdiv(outputs, _DOWN_B1_N), _DOWN_SPLIT)
        if counters is None:
            counters = counters_for(normed.device)
        if counters.dtype != torch.int32 or counters.numel() < grid_b1[0]:
            raise ValueError(f"counters must be int32 with at least {grid_b1[0]} entries")
        partials = torch.empty((_DOWN_SPLIT, outputs), dtype=torch.float32, device=normed.device)
        projected = torch.empty((1, outputs), dtype=normed.dtype, device=normed.device)
        _down_b1_kernel[grid_b1](
            normed,
            projection,
            partials,
            counters,
            projected,
            outputs,
            WIDTH=width,
            SPLIT=_DOWN_SPLIT,
            BLOCK_N=_DOWN_B1_N,
            USE_PDL=pdl,
            num_warps=4,
            **_launch(pdl),
        )
        return projected
    grid = (triton.cdiv(outputs, _DOWN_N), _DOWN_SPLIT, triton.cdiv(rows, _DOWN_ROWS))
    if counters is None:
        counters = counters_for(normed.device)
    if counters.dtype != torch.int32 or counters.numel() < grid[0] * grid[2]:
        raise ValueError(f"counters must be int32 with at least {grid[0] * grid[2]} entries")
    partials = torch.empty((_DOWN_SPLIT, rows, outputs), dtype=torch.float32, device=normed.device)
    projected = torch.empty((rows, outputs), dtype=normed.dtype, device=normed.device)
    _down_kernel[grid](
        normed,
        projection,
        partials,
        counters,
        projected,
        rows,
        outputs,
        WIDTH=width,
        SPLIT=_DOWN_SPLIT,
        BLOCK_ROWS=_DOWN_ROWS,
        BLOCK_N=_DOWN_N,
        USE_PDL=pdl,
        num_warps=4,
        **_launch(pdl),
    )
    return projected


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
    counters: Tensor | None = None,
    padded_projection: Tensor | None = None,
    hyper_out: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """One hyper-connection on [rows, streams * hidden] with ``pending`` folded in.

    ``projection`` is ``[down; inject]`` ([lowrank + streams, width]) or just the down
    weight ([lowrank, width]) for the final mixer. Returns the injected hyper state,
    the block input [rows, hidden] and the raw inject logits [rows, streams] (None
    without an inject projection). ``pdl``: the Triton kernels use PDL (qwen4/pdl.py);
    ``counters`` and ``padded_projection`` as in ``down_projection``; ``hyper_out`` as
    in ``inject_norm``.
    """
    lowrank = up_weight.shape[1]
    if projection.shape[0] not in (lowrank, lowrank + streams):
        raise ValueError(f"projection has {projection.shape[0]} rows for lowrank {lowrank}")
    hyper, normed = inject_norm(hyper, pending, norm_weight, eps, streams, pdl, hyper_out)
    projected = down_projection(normed, projection, counters, pdl, padded=padded_projection)
    mixed = mix_up(projected[:, :lowrank], up_weight, normed, streams, pdl)
    logits = projected[:, lowrank:] if projection.shape[0] > lowrank else None
    return hyper, mixed, logits


__all__ = [
    "DOWN_COUNTERS",
    "DOWN_MAX_ROWS",
    "PDL_KERNELS",
    "PREFILL_ENV",
    "PREFILL_MODES",
    "apply_pending",
    "counters_for",
    "down_projection",
    "hyper_decode",
    "inject_norm",
    "inject_norm_reference",
    "mix_up",
    "mix_up_reference",
    "pad_projection",
    "prefill_mode",
]
