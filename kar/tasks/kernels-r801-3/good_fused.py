"""Fused QSA prefill candidate:
1. Single-kernel Triton block_keys (4 raw keys -> FP32 mean -> BF16 -> one-centered RMSNorm -> partial RoPE).
2. BF16 tensor-core causal block scoring (1D LPT-scheduled Q-tiles keeping Q in registers, K in L2, zero upper-triangle work) + top-512.
3. Block-coalesced multi-query-tiled sparse attention (G=8 queries x 8 GQA heads = 64 Q rows per CTA, sorted ascending union blocks, direct 128-token KV unit addressing, kv_head-major grid for L2 KV residency, fused sigmoid_gate epilogue).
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


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit
def _block_keys_kernel(
    index_rows_ptr,
    page_rows_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    num_blocks,
    layer_rows,
    eps,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    HALF: tl.constexpr,
    REST: tl.constexpr,
    TILE_B: tl.constexpr,
):
    tile = tl.program_id(0)
    blk = tile * TILE_B + tl.arange(0, TILE_B)
    live = blk < num_blocks
    blocks_per_page: tl.constexpr = PAGE // BLOCK
    page = blk // blocks_per_page
    in_page = (blk % blocks_per_page) * BLOCK
    base = tl.load(page_rows_ptr + page, mask=live, other=0) + layer_rows + in_page

    h_offs = tl.arange(0, HALF)
    r_offs = tl.arange(0, REST)
    p0 = tl.zeros([TILE_B, HALF], dtype=tl.float32)
    p1 = tl.zeros([TILE_B, HALF], dtype=tl.float32)
    pr = tl.zeros([TILE_B, REST], dtype=tl.float32)

    for off in tl.static_range(BLOCK):
        row_addr = (base + off).to(tl.int64)[:, None] * DIM
        p0 += tl.load(index_rows_ptr + row_addr + h_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        p1 += tl.load(index_rows_ptr + row_addr + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(
            tl.float32
        )
        pr += tl.load(index_rows_ptr + row_addr + (ROTARY + r_offs)[None, :], mask=live[:, None], other=0.0).to(
            tl.float32
        )

    p0 = _round_bf16(p0 * (1.0 / BLOCK))
    p1 = _round_bf16(p1 * (1.0 / BLOCK))
    pr = _round_bf16(pr * (1.0 / BLOCK))

    sum_sq = tl.sum(p0 * p0, axis=1) + tl.sum(p1 * p1, axis=1) + tl.sum(pr * pr, axis=1)
    inv = tl.rsqrt(sum_sq * (1.0 / DIM) + eps)

    w0 = 1.0 + tl.load(norm_weight_ptr + h_offs).to(tl.float32)
    w1 = 1.0 + tl.load(norm_weight_ptr + HALF + h_offs).to(tl.float32)
    wr = 1.0 + tl.load(norm_weight_ptr + ROTARY + r_offs).to(tl.float32)

    n0 = _round_bf16(p0 * inv[:, None] * w0[None, :])
    n1 = _round_bf16(p1 * inv[:, None] * w1[None, :])
    nr = _round_bf16(pr * inv[:, None] * wr[None, :])

    rope_base = blk.to(tl.int64)[:, None] * ROTARY
    c0 = tl.load(cos_ptr + rope_base + h_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + rope_base + h_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + rope_base + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + rope_base + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(tl.float32)

    r0 = _round_bf16(_round_bf16(n0 * c0) + _round_bf16(-n1 * s0))
    r1 = _round_bf16(_round_bf16(n1 * c1) + _round_bf16(n0 * s1))

    out_base = blk.to(tl.int64)[:, None] * DIM
    tl.store(out_ptr + out_base + h_offs[None, :], r0.to(tl.bfloat16), mask=live[:, None])
    tl.store(out_ptr + out_base + (HALF + h_offs)[None, :], r1.to(tl.bfloat16), mask=live[:, None])
    tl.store(out_ptr + out_base + (ROTARY + r_offs)[None, :], nr.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _qsa_prefill_scores_kernel(
    q_ptr,
    k_ptr,
    pos_ptr,
    scores_ptr,
    n_queries,
    num_blocks,
    scale,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """BF16 tensor-core causal QSA block scoring (H_idx=4 hoisted into registers, LPT reverse Q-tile order)."""
    num_tiles = tl.num_programs(0)
    tile = num_tiles - 1 - tl.program_id(0)
    q_offs = tile * BM + tl.arange(0, BM)
    q_ok = q_offs < n_queries
    complete = tl.where(q_ok, (tl.load(pos_ptr + q_offs, mask=q_ok, other=0) + 1) // BLOCK, 0)
    max_complete = tl.max(complete, axis=0)
    min_complete = tl.min(tl.where(q_ok, complete, num_blocks), axis=0)

    dims = tl.arange(0, DIM)
    q_base = q_offs.to(tl.int64)[:, None] * (4 * DIM) + dims[None, :]
    q0 = tl.load(q_ptr + q_base + 0 * DIM, mask=q_ok[:, None], other=0.0)
    q1 = tl.load(q_ptr + q_base + 1 * DIM, mask=q_ok[:, None], other=0.0)
    q2 = tl.load(q_ptr + q_base + 2 * DIM, mask=q_ok[:, None], other=0.0)
    q3 = tl.load(q_ptr + q_base + 3 * DIM, mask=q_ok[:, None], other=0.0)

    k_local = tl.arange(0, BN)
    for k_start in tl.range(0, max_complete, BN, num_stages=3):
        k_offs = k_start + k_local
        k_ok = k_offs < num_blocks
        k_t = tl.trans(tl.load(k_ptr + k_offs.to(tl.int64)[:, None] * DIM + dims[None, :], mask=k_ok[:, None], other=0.0))
        acc = tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0)
        acc += tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0)
        acc += tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0)
        acc += tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0)
        acc = acc * scale
        if k_start + BN > min_complete:
            acc = tl.where(k_offs[None, :] < complete[:, None], acc, float("-inf"))
        out_off = q_offs.to(tl.int64)[:, None] * num_blocks + k_offs[None, :]
        tl.store(scores_ptr + out_off, acc, mask=q_ok[:, None] & k_ok[None, :])


@triton.jit
def _scatter_union_bitmap_kernel(
    selected_ptr,
    pos_ptr,
    bitmap_ptr,
    n_queries,
    num_blocks,
    TOP_WIDTH: tl.constexpr,
    TOP_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
):
    q = tl.program_id(0)
    g = q // G
    q_local = q % G
    complete = (tl.load(pos_ptr + q) + 1) // BLOCK
    count = tl.minimum(complete, TOP_WIDTH)
    offs = tl.arange(0, TOP_POW2)
    valid = offs < count
    blk = tl.load(selected_ptr + q.to(tl.int64) * TOP_WIDTH + offs, mask=valid, other=0)
    bit = (1 << ((g % 4) * G + q_local)).to(tl.int32)
    super_g = g // 4
    tl.atomic_or(bitmap_ptr + super_g.to(tl.int64) * num_blocks + blk, bit, mask=valid)


@triton.jit
def _compact_union_bitmap_kernel(
    bitmap_ptr,
    pos_ptr,
    union_packed_ptr,
    union_counts_ptr,
    n_queries,
    num_blocks,
    max_union,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
    CHUNK: tl.constexpr,
):
    g = tl.program_id(0)
    q_last = tl.minimum((g + 1) * G, n_queries) - 1
    max_c = tl.minimum((tl.load(pos_ptr + q_last) + 1) // BLOCK, num_blocks)
    super_g = g // 4
    shift = (g % 4) * G
    mask_bits: tl.constexpr = (1 << G) - 1

    out_off = 0
    out_base = g.to(tl.int64) * max_union
    bmp_base = super_g.to(tl.int64) * num_blocks
    c_offs = tl.arange(0, CHUNK)
    for b_base in range(0, max_c, CHUNK):
        b = b_base + c_offs
        live = b < max_c
        word = tl.load(bitmap_ptr + bmp_base + b, mask=live, other=0)
        msk = (word >> shift) & mask_bits
        nz = live & (msk != 0)
        pos = tl.cumsum(nz.to(tl.int32), axis=0) - 1
        packed = (b.to(tl.int32) << G) | msk
        tl.store(union_packed_ptr + out_base + out_off + pos, packed, mask=nz)
        out_off += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(union_counts_ptr + g, out_off)


@triton.jit
def _qsa_tiled_attn_kernel(
    query_ptr,
    gate_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    union_packed_ptr,
    union_counts_ptr,
    pos_ptr,
    out_ptr,
    n_queries,
    max_union,
    layer,
    scale,
    unit_stride,
    token_stride,
    gate_row_stride,
    gate_head_stride,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    G: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    TAIL_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Query-tiled block-coalesced sparse attention + fused sigmoid gate.

    Grid is (num_groups, KV_HEADS) so all groups for kv_head=0 run while kv_head=0's KV stays resident in L2.
    """
    g = tl.program_id(0)
    kv_head = tl.program_id(1)
    q_start = g * G
    q_len = tl.minimum(G, n_queries - q_start)
    u_count = tl.load(union_counts_ptr + g)

    r = tl.arange(0, BM)
    q_local = r // GROUP
    h_local = r % GROUP
    q_ok = q_local < q_len
    q_idx = tl.minimum(q_start + q_local, n_queries - 1)
    q_bit = (1 << q_local).to(tl.int32)
    q_head = kv_head * GROUP + h_local
    dims = tl.arange(0, DIM)

    q_ptr_off = (q_idx.to(tl.int64) * HEADS + q_head) * DIM
    q = tl.load(query_ptr + q_ptr_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)

    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, DIM], dtype=tl.float32)
    qk_scale = scale * 1.4426950408889634

    BN: tl.constexpr = BN_BLOCKS * BLOCK
    lanes = tl.arange(0, BN)
    mask_bits: tl.constexpr = (1 << G) - 1
    u_base_ptr = union_packed_ptr + g.to(tl.int64) * max_union

    for u_base in tl.range(0, u_count, BN_BLOCKS, num_stages=STAGES):
        u_lane = u_base + lanes // BLOCK
        tok_off = lanes % BLOCK
        lane_valid = u_lane < u_count
        packed_l = tl.load(u_base_ptr + u_lane, mask=lane_valid, other=0)
        blk_l = packed_l >> G
        msk_l = tl.where(lane_valid, packed_l & mask_bits, 0)
        token = blk_l * BLOCK + tok_off
        unit = tl.load(units_ptr + token // PAGE, mask=lane_valid, other=0) + layer
        kv_addr = unit.to(tl.int64) * unit_stride + (token % PAGE).to(tl.int64) * token_stride + kv_head * DIM
        k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :], mask=lane_valid[:, None], other=0.0)
        v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :], mask=lane_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
        keep = (q_bit[:, None] & msk_l[None, :]) != 0
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        has_m = m_new > float("-inf")
        alpha = tl.where(has_m, tl.exp2(m_i - m_new), 0.0)
        p = tl.where(keep, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    # Tail tokens: contiguous window [complete_0 * BLOCK, pos_last] covers all G consecutive queries (<= 11 tokens).
    pos_0 = tl.load(pos_ptr + q_start)
    pos_last = tl.load(pos_ptr + q_start + q_len - 1)
    tail_start = ((pos_0 + 1) // BLOCK) * BLOCK
    tail_end = pos_last + 1
    if tail_start < tail_end:
        pos_q = tl.load(pos_ptr + q_idx, mask=q_ok, other=0)
        complete_q = (pos_q + 1) // BLOCK
        t_lanes = tl.arange(0, TAIL_N)
        t_tok = tail_start + t_lanes
        t_valid = t_tok < tail_end
        t_unit = tl.load(units_ptr + t_tok // PAGE, mask=t_valid, other=0) + layer
        t_addr = t_unit.to(tl.int64) * unit_stride + (t_tok % PAGE).to(tl.int64) * token_stride + kv_head * DIM
        k_t = tl.load(keys_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
        v_t = tl.load(values_ptr + t_addr[:, None] + dims[None, :], mask=t_valid[:, None], other=0.0)
        s_t = tl.dot(q, tl.trans(k_t), out_dtype=tl.float32) * qk_scale
        keep_t = (
            t_valid[None, :]
            & (t_tok[None, :] >= (complete_q * BLOCK)[:, None])
            & (t_tok[None, :] <= pos_q[:, None])
            & q_ok[:, None]
        )
        s_t = tl.where(keep_t, s_t, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s_t, axis=1))
        has_m = m_new > float("-inf")
        alpha = tl.where(has_m, tl.exp2(m_i - m_new), 0.0)
        p_t = tl.where(keep_t, tl.exp2(s_t - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_t, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p_t.to(v_t.dtype), v_t, out_dtype=tl.float32)

    l_safe = tl.where(q_ok, l_i, 1.0)
    attended = (acc / l_safe[:, None]).to(tl.bfloat16).to(tl.float32)
    gate_off = q_idx.to(tl.int64) * gate_row_stride + q_head.to(tl.int64) * gate_head_stride
    g_raw = tl.load(gate_ptr + gate_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)
    sig = (1.0 / (1.0 + tl.exp(-g_raw.to(tl.float32)))).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + q_ptr_off[:, None] + dims[None, :], (attended * sig).to(tl.bfloat16), mask=q_ok[:, None])


def kernel_fn(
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
    n_queries, heads, dim = query.shape
    num_blocks = block_cos.shape[0]
    device = query.device
    top = min(TOP, num_blocks)

    # 1. Fused block_keys
    bkeys = torch.empty((num_blocks, INDEX_DIM), dtype=torch.bfloat16, device=device)
    _block_keys_kernel[(triton.cdiv(num_blocks, 32),)](
        index_rows,
        page_rows[0],
        norm_weight,
        block_cos,
        block_sin,
        bkeys,
        num_blocks,
        LAYER * PAGE,
        EPS,
        BLOCK=BLOCK,
        PAGE=PAGE,
        DIM=INDEX_DIM,
        ROTARY=ROTARY,
        HALF=ROTARY // 2,
        REST=INDEX_DIM - ROTARY,
        TILE_B=32,
        num_warps=4,
    )

    # 2. Fused BF16 tensor-core causal scoring + top-k (in Q-chunks to keep peak memory small and L2-hot)
    selected = torch.empty((n_queries, top), dtype=torch.int32, device=device)
    q_chunk = min(n_queries, 2048)
    scores_buf = torch.empty((q_chunk, num_blocks), dtype=torch.float32, device=device)
    idx_scale = 1.0 / math.sqrt(INDEX_DIM)
    for start in range(0, n_queries, q_chunk):
        end = min(n_queries, start + q_chunk)
        m = end - start
        sc = scores_buf[:m]
        sc.fill_(float("-inf"))
        _qsa_prefill_scores_kernel[(triton.cdiv(m, 64),)](
            index_query[start:end],
            bkeys,
            positions[start:end],
            sc,
            m,
            num_blocks,
            idx_scale,
            BLOCK=BLOCK,
            DIM=INDEX_DIM,
            BM=64,
            BN=128,
            num_warps=8,
        )
        selected[start:end] = torch.topk(sc, top, dim=-1).indices.to(torch.int32)

    # 3. Block-coalesced union builder + query-tiled sparse attention with fused sigmoid_gate
    G = 8
    num_groups = triton.cdiv(n_queries, G)
    num_super = triton.cdiv(num_groups, 4)
    bitmap = torch.zeros((num_super, num_blocks), dtype=torch.int32, device=device)
    _scatter_union_bitmap_kernel[(n_queries,)](
        selected,
        positions,
        bitmap,
        n_queries,
        num_blocks,
        TOP_WIDTH=top,
        TOP_POW2=triton.next_power_of_2(top),
        BLOCK=BLOCK,
        G=G,
        num_warps=4,
    )
    max_union = min(num_blocks, G * top)
    union_packed = torch.empty((num_groups, max_union), dtype=torch.int32, device=device)
    union_counts = torch.empty((num_groups,), dtype=torch.int32, device=device)
    _compact_union_bitmap_kernel[(num_groups,)](
        bitmap,
        positions,
        union_packed,
        union_counts,
        n_queries,
        num_blocks,
        max_union,
        BLOCK=BLOCK,
        G=G,
        CHUNK=1024,
        num_warps=4,
    )

    out = torch.empty((n_queries, heads * dim), dtype=query.dtype, device=device)
    _qsa_tiled_attn_kernel[(num_groups, KV_HEADS)](
        query,
        gate,
        keys,
        values,
        units[0],
        union_packed,
        union_counts,
        positions,
        out,
        n_queries,
        max_union,
        LAYER,
        dim**-0.5,
        keys.stride(0),
        keys.stride(1),
        gate.stride(0),
        gate.stride(1),
        HEADS=heads,
        KV_HEADS=KV_HEADS,
        DIM=dim,
        BLOCK=BLOCK,
        PAGE=PAGE,
        G=G,
        GROUP=heads // KV_HEADS,
        BM=G * (heads // KV_HEADS),
        BN_BLOCKS=8,
        TAIL_N=16,
        STAGES=2,
        num_warps=8,
    )
    return out
