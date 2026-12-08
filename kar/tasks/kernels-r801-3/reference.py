"""Reference and exact implementations of Qwen4 QSA prefill (block_keys + select_blocks + gated sparse attention).

`reference` mirrors the engine's current QsaPromptRun + sigmoid_gate math (eager PyTorch block_keys, FP32
query_chunk=1024 select_blocks, sparse_pages CSR scatter, unshared 1-query paged attention, BF16 sigmoid_gate).
`exact` evaluates the same QSA semantics in FP64 after the checkpoint's BF16 block-key rounding points.
"""
import math
import torch
import triton
import triton.language as tl

HEADS = 16
KV_HEADS = 2
DIM = 256
INDEX_HEADS = 4
INDEX_DIM = 128
ROTARY = 64
BLOCK = 4
TOP = 512
PAGE = 128
LAYER = 1
EPS = 1e-6


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_partial_rotary(x, cos, sin):
    rotary = cos.shape[-1]
    head, rest = x[..., :rotary], x[..., rotary:]
    return torch.cat((head * cos + _rotate_half(head) * sin, rest), dim=-1)


def _rms_norm_one_centered(x, weight, eps):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def _eager_block_keys(index_rows, page_rows, num_blocks, norm_weight, cos, sin):
    positions = torch.arange(num_blocks * BLOCK, device=cos.device)
    addr = page_rows[0, positions // PAGE] + LAYER * PAGE + (positions % PAGE)
    raw = index_rows[addr]
    pooled = raw.view(num_blocks, BLOCK, -1).float().mean(1).to(raw.dtype)
    normed = _rms_norm_one_centered(pooled, norm_weight, EPS)
    return _apply_partial_rotary(normed, cos, sin)


def _eager_select_blocks(index_query, keys, positions, query_chunk=1024):
    num_blocks, dim = keys.shape
    count = index_query.shape[0]
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    top = min(TOP, num_blocks)
    valid_cols = torch.arange(num_blocks, device=keys.device)
    scale = 1.0 / math.sqrt(dim)
    chunks = []
    for start in range(0, count, query_chunk):
        end = min(count, start + query_chunk)
        q = index_query[start:end].float()
        scores = torch.matmul(q, keys.float().t())
        scores = torch.relu(scores).sum(1) * scale
        valid = valid_cols < complete[start:end, None]
        scores = torch.where(valid, scores, float("-inf"))
        chunks.append(torch.topk(scores, top, dim=-1).indices)
    return torch.cat(chunks), torch.clamp(complete, max=top)


def _eager_sparse_pages(units, selected, counts, positions):
    """Engine's indexing.sparse_pages (17.86M int32 scatter per layer at 36k)."""
    count, top = selected.shape
    per_page = PAGE // BLOCK
    pages_per_unit = 2 * PAGE // BLOCK
    tail = torch.remainder(positions + 1, BLOCK)
    tail_block = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    blocks = torch.cat((selected, tail_block[:, None]), dim=1)
    page_idx = torch.div(blocks * BLOCK, PAGE, rounding_mode="floor").clamp(max=units.shape[1] - 1)
    unit_ids = units[0, page_idx]
    pages = unit_ids * pages_per_unit + torch.remainder(blocks, per_page)
    has_tail = tail > 0
    lengths = counts + has_tail.long()
    indptr = torch.zeros(count + 1, dtype=torch.long, device=selected.device)
    indptr[1:] = lengths.cumsum(0)
    columns = torch.arange(top + 1, device=selected.device)
    valid = torch.cat((columns[None, :top] < counts[:, None], has_tail[:, None]), dim=1)
    dest = indptr[:-1, None] + torch.cat((columns[None, :top].expand(count, -1), counts[:, None]), dim=1)
    capacity = count * (top + 1) + 1
    out_indices = torch.empty(capacity, dtype=torch.int32, device=selected.device)
    dest = torch.where(valid, dest, capacity - 1)
    out_indices.index_put_((dest.reshape(-1),), pages.reshape(-1).to(torch.int32))
    last = torch.where(has_tail, tail, BLOCK).to(torch.int32)
    return indptr.to(torch.int32), out_indices, last


@triton.jit
def _unshared_1q_paged_attn_kernel(
    query_ptr,
    keys_ptr,
    values_ptr,
    indptr_ptr,
    pages_ptr,
    last_ptr,
    out_ptr,
    layer_pages,
    scale,
    unit_stride,
    token_stride,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGES_PER_UNIT: tl.constexpr,
    ENTRIES: tl.constexpr,
    QUERY_ROWS: tl.constexpr,
):
    """Unshared 1-query-per-CTA paged attention matching BatchDecodeWithPagedKVCacheWrapper(disable_split_kv=True)."""
    q_idx = tl.program_id(0)
    kv_head = tl.program_id(1)
    group = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES * BLOCK)

    start = tl.load(indptr_ptr + q_idx)
    stop = tl.load(indptr_ptr + q_idx + 1)
    last_len = tl.load(last_ptr + q_idx)

    q_rows = q_idx.to(tl.int64) * HEADS + kv_head * group + heads
    q = tl.load(query_ptr + q_rows[:, None] * DIM + dims[None, :], mask=head_ok[:, None], other=0.0)

    m_i = tl.full([QUERY_ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS], tl.float32)
    acc = tl.zeros([QUERY_ROWS, DIM], tl.float32)

    for base in range(start, stop, ENTRIES):
        entry = base + lanes // BLOCK
        offset = lanes % BLOCK
        is_last = entry == (stop - 1)
        valid = (entry < stop) & ((~is_last) | (offset < last_len))
        page_id = tl.load(pages_ptr + entry, mask=entry < stop, other=0) + layer_pages
        unit = page_id // PAGES_PER_UNIT
        in_unit_tok = (page_id % PAGES_PER_UNIT) * BLOCK + offset
        addr = unit.to(tl.int64) * unit_stride + in_unit_tok.to(tl.int64) * token_stride + kv_head * DIM
        k = tl.load(keys_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        v = tl.load(values_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    out = (acc / l_i[:, None]).to(query_ptr.dtype.element_ty)
    tl.store(out_ptr + q_rows[:, None] * DIM + dims[None, :], out, mask=head_ok[:, None])


def reference(
    query,
    gate,
    index_query,
    keys,
    values,
    index_rows,
    page_rows,
    units,
    positions,
    norm_weight,
    block_cos,
    block_sin,
):
    """Current engine op: eager block_keys -> FP32 select_blocks -> sparse_pages -> 1-query paged attn -> sigmoid_gate."""
    n_queries, heads, dim = query.shape
    num_blocks = block_cos.shape[0]
    bkeys = _eager_block_keys(index_rows, page_rows, num_blocks, norm_weight, block_cos, block_sin)
    selected, counts = _eager_select_blocks(index_query, bkeys, positions)
    indptr, base_pages, last = _eager_sparse_pages(units, selected, counts, positions)
    pages_per_unit = 2 * PAGE // BLOCK
    out_attn = torch.empty_like(query)
    _unshared_1q_paged_attn_kernel[(n_queries, KV_HEADS)](
        query,
        keys,
        values,
        indptr,
        base_pages,
        last,
        out_attn,
        LAYER * pages_per_unit,
        dim**-0.5,
        keys.stride(0),
        keys.stride(1),
        HEADS=heads,
        KV_HEADS=KV_HEADS,
        DIM=dim,
        BLOCK=BLOCK,
        PAGES_PER_UNIT=pages_per_unit,
        ENTRIES=8,
        QUERY_ROWS=16,
        num_warps=4,
    )
    return out_attn.reshape(n_queries, -1) * torch.sigmoid(gate.reshape(n_queries, -1))


def exact(
    query,
    gate,
    index_query,
    keys,
    values,
    index_rows,
    page_rows,
    units,
    positions,
    norm_weight,
    block_cos,
    block_sin,
):
    """FP64 exact attention over the QSA selected blocks and tail tokens."""
    n_queries, heads, dim = query.shape
    num_blocks = block_cos.shape[0]
    group = heads // KV_HEADS
    scale = dim**-0.5

    # Exact block keys following checkpoint's BF16 rounding points, then FP64 scoring + attention.
    bkeys = _eager_block_keys(index_rows, page_rows, num_blocks, norm_weight, block_cos, block_sin)
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    tail = torch.remainder(positions + 1, BLOCK)
    top = min(TOP, num_blocks)
    valid_cols = torch.arange(num_blocks, device=query.device)
    idx_scale = 1.0 / math.sqrt(INDEX_DIM)

    # Materialize contiguous K/V for the single sequence row in FP64 (only 36k * 2 * 256 * 8 = 150 MB).
    total_toks = int(positions.max().item()) + 1
    all_toks = torch.arange(total_toks, device=query.device)
    all_units = units[0, all_toks // PAGE] + LAYER
    all_offs = all_toks % PAGE
    k_seq = keys[all_units, all_offs].double()  # [T, KV_HEADS, DIM]
    v_seq = values[all_units, all_offs].double()

    bkeys_d = bkeys.double()
    out = torch.empty((n_queries, heads * dim), dtype=torch.float64, device=query.device)
    blk_offs = torch.arange(BLOCK, device=query.device)
    chunk = 64
    for start in range(0, n_queries, chunk):
        end = min(n_queries, start + chunk)
        m = end - start
        iq_d = index_query[start:end].double()
        sc = torch.matmul(iq_d, bkeys_d.t())
        sc = torch.relu(sc).sum(1) * idx_scale
        sc = torch.where(valid_cols < complete[start:end, None], sc, float("-inf"))
        sel = torch.topk(sc, top, dim=-1).indices  # [m, top]
        c_chunk = complete[start:end]
        t_chunk = tail[start:end]
        # Build token indices [m, top * BLOCK + BLOCK] with validity mask.
        all_blks = torch.cat((sel, c_chunk[:, None]), dim=1)  # [m, top + 1]
        tok_ids = (all_blks[:, :, None] * BLOCK + blk_offs[None, None, :]).reshape(m, -1)
        col_blk = torch.arange(top, device=query.device)[None, :, None]
        sel_valid = (col_blk < c_chunk[:, None, None]).expand(m, top, BLOCK)
        tail_valid = (blk_offs[None, None, :] < t_chunk[:, None, None])
        tok_valid = torch.cat((sel_valid, tail_valid), dim=1).reshape(m, -1)
        tok_safe = torch.where(tok_valid, tok_ids, 0)

        k_c = k_seq[tok_safe]  # [m, S, KV_HEADS, DIM]
        v_c = v_seq[tok_safe]
        q_c = query[start:end].double().view(m, KV_HEADS, group, dim)
        logits = torch.einsum("mhgd,mshd->mhgs", q_c, k_c) * scale
        logits = logits.masked_fill(~tok_valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        attn = torch.einsum("mhgs,mshd->mhgd", probs, v_c).reshape(m, heads * dim)
        g_c = gate[start:end].double().reshape(m, heads * dim)
        out[start:end] = attn * torch.sigmoid(g_c)
    return out
