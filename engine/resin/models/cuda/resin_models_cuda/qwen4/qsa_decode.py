"""Split-KV QSA decode attention with the sigmoid output gate (RESIN_QWEN4_QSA_DECODE=split).

The FlashInfer path (``attention.QsaSparseRun.run``) turns each layer's selected block
ids into a CSR of 4-token pages (``indexing.sparse_pages``: about 15 PyTorch launches
per layer), then runs FA2's paged decode with split-KV disabled (the decode graph plans
once, so it cannot re-split per step): one program per (row, KV head), 2 programs at
batch 1 on 132 SMs. The model then multiplies by ``sigmoid(gate)`` in two more launches.

Here two kernels do the same per layer:

1. ``_qsa_split_kernel``, one program per (row, KV head, split): the row's entries are
   its selected blocks (the first ``min(complete, top)`` ids of ``selected``) then the
   tail block of ``(position + 1) % 4`` tokens; each program reads ``split_entries`` of
   them straight from the 128-token KV units through ``units`` (layer 0's unit of each
   page; the layer adds its index, as ``sparse_pages`` does), scores the 8 query heads
   of its KV head (Q.K^T in FP32, BF16 operands), and keeps an online softmax in FP32
   with P rounded to the KV dtype for the P.V product (as FA2). It writes the split's
   normalized FP32 output and its log-sum-exp.
2. ``_qsa_merge_kernel``, one program per (row, head, 32 dims): merges the splits by
   log-sum-exp in FP32, rounds the attention output to BF16 (FlashInfer's output
   dtype), multiplies by the BF16-rounded ``sigmoid(gate)`` and rounds once more,
   exactly the model's ``output * torch.sigmoid(gate)`` on BF16 tensors.

The split count depends only on the batch, the KV heads and the selection width, so a
CUDA graph captures one launch configuration per shape. Kernel sources take no
postponed annotations: Triton's interpreter reads constexpr parameters from evaluated
annotations (tests run them on the CPU).
"""

import os

import torch
import triton
import triton.language as tl
from torch import Tensor

MODE_ENV = "RESIN_QWEN4_QSA_DECODE"
MODES = ("flashinfer", "split")
PAGE_TOKENS = 128
ENTRIES = 8  # 4-token entries per inner step: 32 tokens, the N of each tl.dot
QUERY_ROWS = 16  # tl.dot needs 16 rows; a KV head's 8 query heads are padded by masking
TARGET_PROGRAMS = 264  # two per SM on an H200 (132 SMs)
# Split kernel (num_warps, pipelined gather stages) by batch: one step per program at small batches, several at large.
SMALL_BATCH = 2
SMALL_BATCH_CONFIG = (8, 1)
LARGE_BATCH_CONFIG = (4, 2)
MERGE_SLICE = 32  # head dims per merge program: [<=128 splits, 32] FP32 partials, <= 64 registers at 2 warps
# Kernels launched with PDL, each with the names it may load before its gdc_wait (weights only; qwen4/pdl.py).
PDL_KERNELS = {"_qsa_split_kernel": (), "_qsa_merge_kernel": ()}


def decode_mode() -> str:
    """The QSA decode attention chosen by RESIN_QWEN4_QSA_DECODE (unset: "flashinfer"); unknown values are errors."""
    mode = os.environ.get(MODE_ENV, "flashinfer")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


MAX_ROWS_ENV = "RESIN_QWEN4_QSA_SPLIT_MAX_ROWS"


def split_max_rows() -> int | None:
    """The largest decode batch the split kernels take (larger ones use FlashInfer); None (unset) = every batch.
    A value that is not a positive integer is an error."""
    raw = os.environ.get(MAX_ROWS_ENV)
    if raw is None:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{MAX_ROWS_ENV}={raw!r}: expected a positive integer")
    return int(raw)


@triton.jit(
    do_not_specialize=(
        "units_stride",
        "selected_stride",
        "layer",
        "top",
        "num_splits",
        "split_entries",
    )
)
def _qsa_split_kernel(
    query,
    keys,
    values,
    units,
    units_stride,
    selected,
    selected_stride,
    positions,
    part_out,
    part_lse,
    layer,
    scale,
    unit_stride,
    token_stride,
    top,
    num_splits,
    split_entries,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    ENTRIES: tl.constexpr,
    QUERY_ROWS: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
    SHIFT: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES * BLOCK)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    reach = tl.load(positions + row) + 1
    complete = reach // BLOCK
    tail = reach % BLOCK
    count = tl.minimum(complete, top)
    entries = count + (tail > 0).to(count.dtype)
    first = split * split_entries
    stop = tl.minimum(first + split_entries, entries)
    query_rows = row * HEADS + kv_head * group + heads
    q = tl.load(query + query_rows[:, None] * DIM + dims[None, :], mask=head_ok[:, None], other=0.0)
    m_i = tl.full([QUERY_ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS], tl.float32)
    acc = tl.zeros([QUERY_ROWS, DIM], tl.float32)
    # Every step starts below `stop`, so its entry `start` holds at least one token and m_new is finite. A loop
    # without branches lets Triton pipeline the gathers over STAGES steps.
    for start in tl.range(first, stop, ENTRIES, num_stages=STAGES):
        entry = start + lanes // BLOCK
        offset = lanes % BLOCK
        chosen = entry < count
        block = tl.load(selected + row * selected_stride + entry, mask=chosen, other=0)
        block = tl.where(chosen, block, complete)  # the entry after the selected ones is the tail
        valid = (entry < stop) & (chosen | (offset < tail))
        token = block * BLOCK + offset + SHIFT
        unit = tl.load(units + row * units_stride + token // PAGE, mask=valid, other=0) + layer
        address = unit.to(tl.int64) * unit_stride + (token % PAGE) * token_stride + kv_head * DIM
        k = tl.load(keys + address[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        v = tl.load(values + address[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    has = stop > first
    lse = tl.where(has, m_i + tl.log(l_i), float("-inf"))
    slot = (row * HEADS + kv_head * group + heads) * num_splits + split
    tl.store(part_lse + slot, lse, mask=head_ok)
    tl.store(
        part_out + slot[:, None] * DIM + dims[None, :],
        acc / l_i[:, None],
        mask=head_ok[:, None] & has,
    )


@triton.jit(do_not_specialize=("gate_row_stride", "gate_head_stride", "num_splits"))
def _qsa_merge_kernel(
    part_out,
    part_lse,
    gate,
    gate_row_stride,
    gate_head_stride,
    out,
    num_splits,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    SLICE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # One program per (row, head, SLICE dims): every split's partial is read at once, no serial loop.
    program = tl.program_id(0)
    row = program // HEADS
    head = program % HEADS
    dims = tl.program_id(1) * SLICE + tl.arange(0, SLICE)
    splits = tl.arange(0, SPLITS_POW2)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    lse = tl.load(
        part_lse + program * num_splits + splits, mask=splits < num_splits, other=float("-inf")
    )
    live = lse > float("-inf")  # empty splits wrote no output
    top = tl.max(lse, axis=0)
    weight = tl.where(live, tl.exp(lse - top), 0.0)
    partial = tl.load(
        part_out + (program * num_splits + splits)[:, None] * DIM + dims[None, :],
        mask=live[:, None],
        other=0.0,
    )
    acc = tl.sum(weight[:, None] * partial, axis=0) / tl.sum(weight, axis=0)
    raw = tl.load(gate + row * gate_row_stride + head * gate_head_stride + dims)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # The output's dtype is the gate's (qsa_decode checks): round where the model's BF16 ops round.
    attended = acc.to(raw.dtype).to(tl.float32)
    sigmoid = (1.0 / (1.0 + tl.exp(-raw.to(tl.float32)))).to(raw.dtype).to(tl.float32)
    tl.store(out + program * DIM + dims, (attended * sigmoid).to(raw.dtype))


def split_plan(rows: int, kv_heads: int, top: int) -> tuple[int, int]:
    """(entries per split, splits) for ``rows`` queries over at most ``top + 1`` entries (selected blocks + tail):
    about TARGET_PROGRAMS programs, each a whole number of ENTRIES steps."""
    entries = top + 1
    wanted = max(1, TARGET_PROGRAMS // (rows * kv_heads))
    split_entries = triton.cdiv(triton.cdiv(entries, wanted), ENTRIES) * ENTRIES
    return split_entries, triton.cdiv(entries, split_entries)


def launch_config(rows: int) -> tuple[int, int]:
    """(num_warps, pipeline stages) of the split kernel for a batch of ``rows`` (fixed per CUDA graph shape)."""
    return SMALL_BATCH_CONFIG if rows <= SMALL_BATCH else LARGE_BATCH_CONFIG


def unit_rows(
    cache, rows: int, num_blocks: int, block: int, *, group: int = 0, shift: int = 0
) -> Tensor:
    """[rows, pages] layer 0's KV unit of each 128-token page, covering the tail block after ``num_blocks``
    complete blocks (columns past a row's page table resolve to unit 0 and are never read)."""
    if shift < 0:
        raise ValueError(f"unit_rows shift must be non-negative, got {shift}")
    pages = triton.cdiv((num_blocks + 1) * block + shift, PAGE_TOKENS)
    starts = torch.arange(pages, device=cache.keys.device) * PAGE_TOKENS
    if group == 0:
        return cache.kv_unit_pages(starts.expand(rows, -1), 0).contiguous()
    return cache.kv_unit_pages(starts.expand(rows, -1), 0, group=group).contiguous()


def qsa_decode(
    query: Tensor,
    gate: Tensor,
    keys: Tensor,
    values: Tensor,
    units: Tensor,
    layer: int,
    selected: Tensor,
    positions: Tensor,
    *,
    scale: float,
    block: int,
    pdl: bool,
    shift: int = 0,
    force_splits: int | None = None,
) -> Tensor:
    """Gated QSA decode attention: [rows, heads * dim] = attention(query) * sigmoid(gate), in query's dtype.

    query [rows, heads, dim] (normed, rotated); gate [rows, heads, dim] (unit stride on dim); keys / values
    [units, PAGE, kv_heads, dim] views of the KV arena with equal strides; units [rows, pages] or [1, pages]
    layer 0's unit per page (``unit_rows``); selected [rows, top] block ids, best first, of which the first
    min(complete, top) are read; positions [rows] each query's position; ``shift`` is the physical token-offset
    shift in the cache (1 for MTP_GROUP); ``force_splits`` fixes the split count (e.g. 1 for prompt chunks).
    """
    if shift < 0:
        raise ValueError(f"qsa_decode shift must be non-negative, got {shift}")
    if force_splits is not None and force_splits < 1:
        raise ValueError(f"qsa_decode force_splits must be >= 1, got {force_splits}")
    rows, heads, dim = query.shape
    _, page, kv_heads, key_dim = keys.shape
    if key_dim != dim or dim & (dim - 1) or dim < MERGE_SLICE or heads % kv_heads or heads // kv_heads > QUERY_ROWS:
        raise ValueError(f"unsupported QSA decode geometry heads={heads} kv_heads={kv_heads} dim={dim}")
    if page != PAGE_TOKENS or PAGE_TOKENS % block:
        raise ValueError(f"QSA decode needs {PAGE_TOKENS}-token pages of whole {block}-token blocks")
    if values.shape != keys.shape or values.stride() != keys.stride():
        raise ValueError("keys and values views disagree")
    if keys.stride(3) != 1 or keys.stride(2) != dim:
        raise ValueError("KV heads must be contiguous rows of the head dim")
    if not query.is_contiguous() or gate.shape != query.shape or gate.stride(2) != 1:
        raise ValueError("query must be contiguous and gate [rows, heads, dim] with unit dim stride")
    if query.dtype != keys.dtype or gate.dtype != query.dtype or values.dtype != keys.dtype:
        raise ValueError("query, gate, keys and values must share one dtype")
    if units.shape[0] not in (1, rows) or units.stride(1) != 1 or selected.shape[0] != rows or selected.stride(1) != 1:
        raise ValueError("units and selected must be [rows, ...] (or [1, ...] for units) with unit column stride")
    if positions.shape != (rows,):
        raise ValueError("one position per query row")
    top = selected.shape[1]
    if force_splits is not None:
        splits = force_splits
        split_entries = triton.cdiv(triton.cdiv(top + 1, splits), ENTRIES) * ENTRIES
        warps, stages = LARGE_BATCH_CONFIG
    else:
        split_entries, splits = split_plan(rows, kv_heads, top)
        warps, stages = launch_config(rows)
    part_out = torch.empty((rows, heads, splits, dim), dtype=torch.float32, device=query.device)
    part_lse = torch.empty((rows, heads, splits), dtype=torch.float32, device=query.device)
    out = torch.empty((rows, heads * dim), dtype=query.dtype, device=query.device)
    launch = {"launch_pdl": True} if pdl else {}
    units_stride = 0 if units.shape[0] == 1 else units.stride(0)
    _qsa_split_kernel[(rows, kv_heads, splits)](
        query,
        keys,
        values,
        units,
        units_stride,
        selected,
        selected.stride(0),
        positions,
        part_out,
        part_lse,
        layer,
        scale,
        keys.stride(0),
        keys.stride(1),
        top,
        splits,
        split_entries,
        HEADS=heads,
        KV_HEADS=kv_heads,
        DIM=dim,
        BLOCK=block,
        PAGE=PAGE_TOKENS,
        ENTRIES=ENTRIES,
        QUERY_ROWS=QUERY_ROWS,
        STAGES=stages,
        USE_PDL=pdl,
        SHIFT=shift,
        num_warps=warps,
        **launch,
    )
    _qsa_merge_kernel[(rows * heads, dim // MERGE_SLICE)](
        part_out,
        part_lse,
        gate,
        gate.stride(0),
        gate.stride(1),
        out,
        splits,
        HEADS=heads,
        DIM=dim,
        SPLITS_POW2=triton.next_power_of_2(splits),
        SLICE=MERGE_SLICE,
        USE_PDL=pdl,
        num_warps=2,
        **launch,
    )
    return out


__all__ = [
    "MAX_ROWS_ENV",
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "decode_mode",
    "launch_config",
    "qsa_decode",
    "split_max_rows",
    "split_plan",
    "unit_rows",
]
