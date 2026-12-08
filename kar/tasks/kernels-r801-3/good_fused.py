"""Winning V3 fused QSA prefill candidate (matches resin_models_cuda/qwen4/qsa_prefill.py):
1. Single-kernel Triton block_keys (4 raw keys -> FP32 mean -> BF16 -> one-centered RMSNorm -> partial RoPE).
2. 1D LPT-scheduled BF16 tensor-core causal block scoring (FP32 accumulation, skipping upper causal triangle)
   + exact 4-pass IEEE-754 float-bit 256-bin radix top-512.
3. Pre-resolved KV-row union builder + query-tiled block-coalesced sparse attention (G=16 x 8 GQA heads = 128 Q rows
   per CTA, BN=64, STAGES=3, num_warps=8, LPT reverse scheduling, kv_head-major L2 residency) + fused BF16 sigmoid gate.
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
        p1 += tl.load(index_rows_ptr + row_addr + (HALF + h_offs)[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        pr += tl.load(index_rows_ptr + row_addr + (ROTARY + r_offs)[None, :], mask=live[:, None], other=0.0).to(tl.float32)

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
    tl.store(out_ptr + out_base + h_offs[None, :], r0.to(out_ptr.dtype.element_ty), mask=live[:, None])
    tl.store(out_ptr + out_base + (HALF + h_offs)[None, :], r1.to(out_ptr.dtype.element_ty), mask=live[:, None])
    tl.store(out_ptr + out_base + (ROTARY + r_offs)[None, :], nr.to(out_ptr.dtype.element_ty), mask=live[:, None])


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
    STAGES: tl.constexpr = 3,
):
    num_tiles = tl.num_programs(0)
    tile = num_tiles - 1 - tl.program_id(0)
    q_offs = tile * BM + tl.arange(0, BM)
    q_ok = q_offs < n_queries
    complete = tl.where(q_ok, (tl.load(pos_ptr + q_offs, mask=q_ok, other=0) + 1) // BLOCK, 0)
    max_complete = tl.minimum(tl.max(complete, axis=0), num_blocks)
    min_complete = tl.min(tl.where(q_ok, complete, num_blocks), axis=0)

    dims = tl.arange(0, DIM)
    q_base = q_offs.to(tl.int64)[:, None] * (4 * DIM) + dims[None, :]
    q0 = tl.load(q_ptr + q_base + 0 * DIM, mask=q_ok[:, None], other=0.0)
    q1 = tl.load(q_ptr + q_base + 1 * DIM, mask=q_ok[:, None], other=0.0)
    q2 = tl.load(q_ptr + q_base + 2 * DIM, mask=q_ok[:, None], other=0.0)
    q3 = tl.load(q_ptr + q_base + 3 * DIM, mask=q_ok[:, None], other=0.0)
    k_local = tl.arange(0, BN)

    for k_start in tl.range(0, max_complete, BN, num_stages=STAGES):
        k_offs = k_start + k_local
        k_ok = k_offs < num_blocks
        k_t = tl.trans(
            tl.load(k_ptr + k_offs.to(tl.int64)[:, None] * DIM + dims[None, :], mask=k_ok[:, None], other=0.0)
        )
        acc = tl.maximum(tl.dot(q0, k_t, out_dtype=tl.float32), 0.0)
        acc += tl.maximum(tl.dot(q1, k_t, out_dtype=tl.float32), 0.0)
        acc += tl.maximum(tl.dot(q2, k_t, out_dtype=tl.float32), 0.0)
        acc += tl.maximum(tl.dot(q3, k_t, out_dtype=tl.float32), 0.0)
        acc = acc * scale
        if k_start + BN > min_complete:
            valid = k_offs[None, :] < complete[:, None]
            acc = tl.where(valid, acc, float("-inf"))
        out_off = q_offs.to(tl.int64)[:, None] * num_blocks + k_offs[None, :]
        tl.store(scores_ptr + out_off, acc, mask=q_ok[:, None] & k_ok[None, :])


@triton.jit
def _qsa_radix_topk_kernel(
    scores_ptr,
    pos_ptr,
    out_idx_ptr,
    num_blocks,
    TOP_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    q = tl.program_id(0)
    complete = tl.minimum((tl.load(pos_ptr + q) + 1) // BLOCK, num_blocks)
    out_base = q.to(tl.int64) * TOP_WIDTH
    if complete <= TOP_WIDTH:
        offs = tl.arange(0, TOP_WIDTH)
        tl.store(out_idx_ptr + out_base + offs, tl.where(offs < complete, offs, 0).to(tl.int32))
        return

    row_base = q.to(tl.int64) * num_blocks
    c_offs = tl.arange(0, CHUNK)
    bins = tl.arange(0, 256)

    hist0 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        hist0 += tl.histogram(d0, 256, mask=live)

    total0 = tl.sum(hist0, axis=0)
    ge0 = total0 - tl.cumsum(hist0, axis=0) + hist0
    gt0 = ge0 - hist0
    is_th0 = (gt0 < TOP_WIDTH) & (ge0 >= TOP_WIDTH)
    th0 = tl.sum(tl.where(is_th0, bins, 0), axis=0)
    above0 = tl.sum(tl.where(is_th0, gt0, 0), axis=0)
    rem0 = TOP_WIDTH - above0
    th0_cnt = tl.sum(tl.where(is_th0, hist0, 0), axis=0)

    out_pos = 0
    if rem0 == th0_cnt:
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
            d0 = ((bits >> 23) & 0xFF).to(tl.int32)
            take = live & (d0 >= th0)
            pos = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=take)
            out_pos += tl.sum(take.to(tl.int32), axis=0)
        return

    hist1 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        is_gt0 = live & (d0 > th0)
        pos = tl.cumsum(is_gt0.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt0)
        out_pos += tl.sum(is_gt0.to(tl.int32), axis=0)
        in_th0 = live & (d0 == th0)
        d1 = ((bits >> 15) & 0xFF).to(tl.int32)
        hist1 += tl.histogram(d1, 256, mask=in_th0)

    total1 = tl.sum(hist1, axis=0)
    ge1 = total1 - tl.cumsum(hist1, axis=0) + hist1
    gt1 = ge1 - hist1
    is_th1 = (gt1 < rem0) & (ge1 >= rem0)
    th1 = tl.sum(tl.where(is_th1, bins, 0), axis=0)
    above1 = tl.sum(tl.where(is_th1, gt1, 0), axis=0)
    rem1 = rem0 - above1
    th1_cnt = tl.sum(tl.where(is_th1, hist1, 0), axis=0)

    if rem1 == th1_cnt:
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
            d0 = ((bits >> 23) & 0xFF).to(tl.int32)
            d1 = ((bits >> 15) & 0xFF).to(tl.int32)
            take = live & (d0 == th0) & (d1 >= th1)
            pos = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=take)
            out_pos += tl.sum(take.to(tl.int32), axis=0)
        return

    hist2 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        in_th0 = live & (d0 == th0)
        d1 = ((bits >> 15) & 0xFF).to(tl.int32)
        is_gt1 = in_th0 & (d1 > th1)
        pos = tl.cumsum(is_gt1.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt1)
        out_pos += tl.sum(is_gt1.to(tl.int32), axis=0)
        in_th1 = in_th0 & (d1 == th1)
        d2 = ((bits >> 7) & 0xFF).to(tl.int32)
        hist2 += tl.histogram(d2, 256, mask=in_th1)

    total2 = tl.sum(hist2, axis=0)
    ge2 = total2 - tl.cumsum(hist2, axis=0) + hist2
    gt2 = ge2 - hist2
    is_th2 = (gt2 < rem1) & (ge2 >= rem1)
    th2 = tl.sum(tl.where(is_th2, bins, 0), axis=0)
    above2 = tl.sum(tl.where(is_th2, gt2, 0), axis=0)
    rem2 = rem1 - above2
    th2_cnt = tl.sum(tl.where(is_th2, hist2, 0), axis=0)

    hist3 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
        d0 = ((bits >> 23) & 0xFF).to(tl.int32)
        d1 = ((bits >> 15) & 0xFF).to(tl.int32)
        in_th1 = live & (d0 == th0) & (d1 == th1)
        d2 = ((bits >> 7) & 0xFF).to(tl.int32)
        is_gt2 = in_th1 & ((d2 > th2) if rem2 < th2_cnt else (d2 >= th2))
        pos = tl.cumsum(is_gt2.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt2)
        out_pos += tl.sum(is_gt2.to(tl.int32), axis=0)
        if rem2 < th2_cnt:
            in_th2 = in_th1 & (d2 == th2)
            d3 = (bits & 0x7F).to(tl.int32)
            hist3 += tl.histogram(d3, 256, mask=in_th2)

    if rem2 < th2_cnt and rem2 > 0:
        total3 = tl.sum(hist3, axis=0)
        ge3 = total3 - tl.cumsum(hist3, axis=0) + hist3
        gt3 = ge3 - hist3
        is_th3 = (gt3 < rem2) & (ge3 >= rem2)
        th3 = tl.sum(tl.where(is_th3, bins, 0), axis=0)
        above3 = tl.sum(tl.where(is_th3, gt3, 0), axis=0)
        need = rem2 - above3
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            bits = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), 0)
            d0 = ((bits >> 23) & 0xFF).to(tl.int32)
            d1 = ((bits >> 15) & 0xFF).to(tl.int32)
            d2 = ((bits >> 7) & 0xFF).to(tl.int32)
            in_th2 = live & (d0 == th0) & (d1 == th1) & (d2 == th2)
            d3 = (bits & 0x7F).to(tl.int32)
            is_gt3 = in_th2 & (d3 > th3)
            pos = tl.cumsum(is_gt3.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt3)
            out_pos += tl.sum(is_gt3.to(tl.int32), axis=0)
            if need > 0:
                is_eq3 = in_th2 & (d3 == th3)
                peq = tl.cumsum(is_eq3.to(tl.int32), axis=0) - 1
                take = is_eq3 & (peq < need)
                tl.store(out_idx_ptr + out_base + out_pos + peq, b.to(tl.int32), mask=take)
                taken = tl.sum(take.to(tl.int32), axis=0)
                out_pos += taken
                need -= taken


@triton.jit
def _scatter_union_bitmap_kernel(
    selected_ptr,
    pos_ptr,
    bitmap_ptr,
    num_blocks,
    TOP_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    G: tl.constexpr,
    GPW: tl.constexpr,
):
    q = tl.program_id(0)
    g = q // G
    ql = q % G
    complete = (tl.load(pos_ptr + q) + 1) // BLOCK
    count = tl.minimum(complete, TOP_WIDTH)
    offs = tl.arange(0, TOP_WIDTH)
    valid = offs < count
    blk = tl.load(selected_ptr + q.to(tl.int64) * TOP_WIDTH + offs, mask=valid, other=0)
    bit = (1 << ((g % GPW) * G + ql)).to(tl.int32)
    super_g = g // GPW
    tl.atomic_or(bitmap_ptr + super_g.to(tl.int64) * num_blocks + blk, bit, mask=valid)


@triton.jit
def _compact_resolved_kernel(
    bitmap_ptr,
    pos_ptr,
    units_ptr,
    union_row_ptr,
    union_msk_ptr,
    union_cnt_ptr,
    n_queries,
    num_blocks,
    max_union,
    layer,
    rows_per_unit,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    G: tl.constexpr,
    GPW: tl.constexpr,
    CHUNK: tl.constexpr,
):
    g = tl.program_id(0)
    qlast = tl.minimum((g + 1) * G - 1, n_queries - 1)
    mc = tl.minimum((tl.load(pos_ptr + qlast) + 1) // BLOCK, num_blocks)
    super_g = g // GPW
    shift = (g % GPW) * G
    mask_bits: tl.constexpr = (1 << G) - 1
    b_per_page: tl.constexpr = PAGE // BLOCK

    out_off = 0
    out_base = g.to(tl.int64) * max_union
    bmp_base = super_g.to(tl.int64) * num_blocks
    c_offs = tl.arange(0, CHUNK)
    for b0 in range(0, mc, CHUNK):
        b = b0 + c_offs
        live = b < mc
        word = tl.load(bitmap_ptr + bmp_base + b, mask=live, other=0)
        msk = (word >> shift) & mask_bits
        nz = live & (msk != 0)
        pos = tl.cumsum(nz.to(tl.int32), axis=0) - 1
        unit = tl.load(units_ptr + b // b_per_page, mask=nz, other=0) + layer
        kv_row = (unit * rows_per_unit + (b % b_per_page) * BLOCK).to(tl.int32)
        tl.store(union_row_ptr + out_base + out_off + pos, kv_row, mask=nz)
        tl.store(union_msk_ptr + out_base + out_off + pos, msk.to(union_msk_ptr.dtype.element_ty), mask=nz)
        out_off += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(union_cnt_ptr + g, out_off)


@triton.jit
def _qsa_tiled_attn_kernel(
    query_ptr,
    gate_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    union_row_ptr,
    union_msk_ptr,
    union_cnt_ptr,
    pos_ptr,
    out_ptr,
    n_queries,
    max_union,
    layer,
    scale,
    unit_stride,
    token_stride,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    TAIL_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    num_groups = tl.num_programs(0)
    g = num_groups - 1 - tl.program_id(0)
    kv_head = tl.program_id(1)
    q_start = g * G
    q_len = tl.minimum(G, n_queries - q_start)
    u_count = tl.load(union_cnt_ptr + g)

    group: tl.constexpr = HEADS // KV_HEADS
    r = tl.arange(0, BM)
    q_local = r // group
    h_local = r % group
    q_ok = q_local < q_len
    q_idx = tl.minimum(q_start + q_local, n_queries - 1)
    q_bit = (1 << q_local).to(tl.int32)
    q_head = kv_head * group + h_local
    dims = tl.arange(0, DIM)

    q_ptr_off = (q_idx.to(tl.int64) * HEADS + q_head) * DIM
    q = tl.load(query_ptr + q_ptr_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)

    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, DIM], dtype=tl.float32)
    qk_scale = scale * 1.4426950408889634

    BN: tl.constexpr = BN_BLOCKS * BLOCK
    lanes = tl.arange(0, BN)
    u_row_base = union_row_ptr + g.to(tl.int64) * max_union
    u_msk_base = union_msk_ptr + g.to(tl.int64) * max_union
    kv_head_off = kv_head * DIM

    for u_base in tl.range(0, u_count, BN_BLOCKS, num_stages=STAGES):
        u_lane = u_base + lanes // BLOCK
        tok_off = lanes % BLOCK
        lane_valid = u_lane < u_count
        kv_row = tl.load(u_row_base + u_lane, mask=lane_valid, other=0)
        msk_l = tl.load(u_msk_base + u_lane, mask=lane_valid, other=0).to(tl.int32)
        kv_addr = (kv_row + tok_off).to(tl.int64) * token_stride + kv_head_off
        k = tl.load(keys_ptr + kv_addr[:, None] + dims[None, :], mask=lane_valid[:, None], other=0.0)
        v = tl.load(values_ptr + kv_addr[:, None] + dims[None, :], mask=lane_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
        keep = (q_bit[:, None] & msk_l[None, :]) != 0
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    pos_0 = tl.load(pos_ptr + q_start)
    pos_last = tl.load(pos_ptr + q_start + q_len - 1)
    tail_start = ((pos_0 + 1) // BLOCK) * BLOCK
    tail_end = pos_last + 1
    if tail_start < tail_end:
        pos_q = tl.load(pos_ptr + q_idx, mask=q_ok, other=0)
        complete_q = (pos_q + 1) // BLOCK
        t_lanes = tl.arange(0, TAIL_N)
        for t_base in range(tail_start, tail_end, TAIL_N):
            t_tok = t_base + t_lanes
            t_valid = t_tok < tail_end
            t_unit = tl.load(units_ptr + t_tok // PAGE, mask=t_valid, other=0) + layer
            t_addr = t_unit.to(tl.int64) * unit_stride + (t_tok % PAGE).to(tl.int64) * token_stride + kv_head_off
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
            m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.exp2(m_i - m_safe)
            p_t = tl.exp2(s_t - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p_t, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_t.to(v_t.dtype), v_t, out_dtype=tl.float32)
            m_i = m_new

    l_safe = tl.where(q_ok, l_i, 1.0)
    g_raw = tl.load(gate_ptr + q_ptr_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)
    attended = (acc / l_safe[:, None]).to(g_raw.dtype).to(tl.float32)
    sig = (1.0 / (1.0 + tl.exp(-g_raw.to(tl.float32)))).to(g_raw.dtype).to(tl.float32)
    tl.store(out_ptr + q_ptr_off[:, None] + dims[None, :], (attended * sig).to(g_raw.dtype), mask=q_ok[:, None])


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
    n_queries = query.shape[0]
    num_blocks = block_cos.shape[0]
    device = query.device

    bkeys = torch.empty((num_blocks, INDEX_DIM), dtype=index_rows.dtype, device=device)
    _block_keys_kernel[(triton.cdiv(num_blocks, 32),)](
        index_rows,
        page_rows,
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

    pos_i32 = positions.to(dtype=torch.int32).contiguous()
    q_chunk = min(n_queries, 8192)
    scores_buf = torch.empty((q_chunk, num_blocks), dtype=torch.float32, device=device)
    selected = torch.empty((n_queries, TOP), dtype=torch.int32, device=device)
    idx_scale = 1.0 / math.sqrt(INDEX_DIM)
    bn = 128 if num_blocks >= 128 else triton.next_power_of_2(max(16, num_blocks))

    for start in range(0, n_queries, q_chunk):
        end = min(n_queries, start + q_chunk)
        m = end - start
        sc = scores_buf[:m]
        _qsa_prefill_scores_kernel[(triton.cdiv(m, 64),)](
            index_query[start:end],
            bkeys,
            pos_i32[start:end],
            sc,
            m,
            num_blocks,
            idx_scale,
            BLOCK=BLOCK,
            DIM=INDEX_DIM,
            BM=64,
            BN=bn,
            STAGES=3 if bn == 128 else 2,
            num_warps=8,
        )
        _qsa_radix_topk_kernel[(m,)](
            sc,
            pos_i32[start:end],
            selected[start:end],
            num_blocks,
            TOP_WIDTH=TOP,
            BLOCK=BLOCK,
            CHUNK=512,
            num_warps=4,
        )

    G = 16
    gpw = 32 // G
    num_groups = triton.cdiv(n_queries, G)
    num_super = triton.cdiv(num_groups, gpw)
    bitmap = torch.zeros((num_super, num_blocks), dtype=torch.int32, device=device)
    _scatter_union_bitmap_kernel[(n_queries,)](
        selected,
        pos_i32,
        bitmap,
        num_blocks,
        TOP_WIDTH=TOP,
        BLOCK=BLOCK,
        G=G,
        GPW=gpw,
        num_warps=4,
    )

    max_union = min(num_blocks, G * TOP)
    union_row = torch.empty((num_groups, max_union), dtype=torch.int32, device=device)
    union_msk = torch.empty((num_groups, max_union), dtype=torch.int32, device=device)
    union_cnt = torch.empty((num_groups,), dtype=torch.int32, device=device)
    rows_per_unit = keys.stride(0) // keys.stride(1)
    _compact_resolved_kernel[(num_groups,)](
        bitmap,
        pos_i32,
        units,
        union_row,
        union_msk,
        union_cnt,
        n_queries,
        num_blocks,
        max_union,
        LAYER,
        rows_per_unit,
        BLOCK=BLOCK,
        PAGE=PAGE,
        G=G,
        GPW=gpw,
        CHUNK=1024 if num_blocks >= 1024 else triton.next_power_of_2(max(64, num_blocks)),
        num_warps=4,
    )

    out = torch.empty((n_queries, HEADS * DIM), dtype=query.dtype, device=device)
    _qsa_tiled_attn_kernel[(num_groups, KV_HEADS)](
        query,
        gate,
        keys,
        values,
        units,
        union_row,
        union_msk,
        union_cnt,
        pos_i32,
        out,
        n_queries,
        max_union,
        LAYER,
        DIM**-0.5,
        keys.stride(0),
        keys.stride(1),
        HEADS=HEADS,
        KV_HEADS=KV_HEADS,
        DIM=DIM,
        BLOCK=BLOCK,
        PAGE=PAGE,
        G=G,
        BM=128,
        BN_BLOCKS=16,
        TAIL_N=32,
        STAGES=3,
        num_warps=8,
    )
    return out
