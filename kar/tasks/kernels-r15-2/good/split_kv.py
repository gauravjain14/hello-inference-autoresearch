"""Known-good: the engine's split-KV kernels (engine/resin/models/cuda/resin_models_cuda/qwen4/qsa_decode.py, PDL off),
copied because kernels may not import engine files. One program per (row, KV head, split) reads its share of the
selected blocks + tail straight from the 128-token units (FP32 online softmax, BF16 P for P.V), then one program per
(row, head) merges the splits by log-sum-exp and applies the BF16 sigmoid gate."""
import torch
import triton
import triton.language as tl

ENTRIES = 8
QUERY_ROWS = 16
TARGET_PROGRAMS = 264
PAGE_TOKENS = 128
BLOCK = 4


@triton.jit
def _qsa_split_kernel(query, keys, values, units, units_stride, selected, selected_stride, positions, part_out,
                      part_lse, layer, scale, unit_stride, token_stride,
                      HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr,
                      PAGE: tl.constexpr, TOP: tl.constexpr, SPLITS: tl.constexpr, SPLIT_ENTRIES: tl.constexpr,
                      ENTRIES: tl.constexpr, QUERY_ROWS: tl.constexpr):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    group = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES * BLOCK)
    reach = tl.load(positions + row) + 1
    complete = reach // BLOCK
    tail = reach % BLOCK
    count = tl.minimum(complete, TOP)
    entries = count + (tail > 0).to(count.dtype)
    first = split * SPLIT_ENTRIES
    stop = tl.minimum(first + SPLIT_ENTRIES, entries)
    query_rows = row * HEADS + kv_head * group + heads
    q = tl.load(query + query_rows[:, None] * DIM + dims[None, :], mask=head_ok[:, None], other=0.0)
    m_i = tl.full([QUERY_ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS], tl.float32)
    acc = tl.zeros([QUERY_ROWS, DIM], tl.float32)
    for step in range(0, SPLIT_ENTRIES, ENTRIES):
        start = first + step
        if start < stop:
            entry = start + lanes // BLOCK
            offset = lanes % BLOCK
            chosen = entry < count
            block = tl.load(selected + row * selected_stride + entry, mask=chosen, other=0)
            block = tl.where(chosen, block, complete)
            valid = (entry < stop) & (chosen | (offset < tail))
            token = block * BLOCK + offset
            unit = tl.load(units + row * units_stride + token // PAGE, mask=valid, other=0) + layer
            address = unit.to(tl.int64) * unit_stride + (token % PAGE) * token_stride + kv_head * DIM
            k = tl.load(keys + address[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(values + address[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
    has = stop > first
    lse = tl.where(has, m_i + tl.log(l_i), float("-inf"))
    slot = (row * HEADS + kv_head * group + heads) * SPLITS + split
    tl.store(part_lse + slot, lse, mask=head_ok)
    tl.store(part_out + slot[:, None] * DIM + dims[None, :], acc / l_i[:, None], mask=head_ok[:, None] & has)


@triton.jit
def _qsa_merge_kernel(part_out, part_lse, gate, gate_row_stride, gate_head_stride, out,
                      HEADS: tl.constexpr, DIM: tl.constexpr, SPLITS: tl.constexpr, SPLITS_POW2: tl.constexpr,
                      CHUNK: tl.constexpr):
    program = tl.program_id(0)
    row = program // HEADS
    head = program % HEADS
    dims = tl.arange(0, DIM)
    splits = tl.arange(0, SPLITS_POW2)
    chunk = tl.arange(0, CHUNK)
    lse = tl.load(part_lse + program * SPLITS + splits, mask=splits < SPLITS, other=float("-inf"))
    top = tl.max(lse, axis=0)
    total = tl.sum(tl.exp(lse - top), axis=0)
    acc = tl.zeros([DIM], tl.float32)
    for first in range(0, SPLITS, CHUNK):
        index = first + chunk
        part = tl.load(part_lse + program * SPLITS + index, mask=index < SPLITS, other=float("-inf"))
        live = part > float("-inf")
        weight = tl.where(live, tl.exp(part - top), 0.0)
        partial = tl.load(part_out + (program * SPLITS + index)[:, None] * DIM + dims[None, :], mask=live[:, None],
                          other=0.0)
        acc += tl.sum(weight[:, None] * partial, axis=0)
    raw = tl.load(gate + row * gate_row_stride + head * gate_head_stride + dims)
    attended = (acc / total).to(raw.dtype).to(tl.float32)
    sigmoid = (1.0 / (1.0 + tl.exp(-raw.to(tl.float32)))).to(raw.dtype).to(tl.float32)
    tl.store(out + program * DIM + dims, (attended * sigmoid).to(raw.dtype))


def kernel_fn(query, gate, keys, values, units, selected, positions):
    rows, heads, dim = query.shape
    kv_heads = keys.shape[2]
    top = selected.shape[1]
    entries = top + 1
    wanted = max(1, TARGET_PROGRAMS // (rows * kv_heads))
    split_entries = triton.cdiv(triton.cdiv(entries, wanted), ENTRIES) * ENTRIES
    splits = triton.cdiv(entries, split_entries)
    part_out = torch.empty((rows, heads, splits, dim), dtype=torch.float32, device=query.device)
    part_lse = torch.empty((rows, heads, splits), dtype=torch.float32, device=query.device)
    out = torch.empty((rows, heads * dim), dtype=query.dtype, device=query.device)
    query = query.contiguous()
    _qsa_split_kernel[(rows, kv_heads, splits)](
        query, keys, values, units, units.stride(0), selected, selected.stride(0), positions, part_out, part_lse,
        0, dim ** -0.5, keys.stride(0), keys.stride(1),
        HEADS=heads, KV_HEADS=kv_heads, DIM=dim, BLOCK=BLOCK, PAGE=PAGE_TOKENS, TOP=top, SPLITS=splits,
        SPLIT_ENTRIES=split_entries, ENTRIES=ENTRIES, QUERY_ROWS=QUERY_ROWS, num_warps=4)
    _qsa_merge_kernel[(rows * heads,)](
        part_out, part_lse, gate, gate.stride(0), gate.stride(1), out,
        HEADS=heads, DIM=dim, SPLITS=splits, SPLITS_POW2=triton.next_power_of_2(splits), CHUNK=8, num_warps=2)
    return out
