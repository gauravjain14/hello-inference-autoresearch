"""Targeted H200 optimization sweep for QSA prefill Stage 2 (scoring + top-512) and Stage 3 (block-coalesced attention).

Tests at 36,864 tok (N=34,813, NB=9,216) and 16,384 tok (N=14,333, NB=4,096):
1. Stage 2 scoring isolated: 1D vs 2D causal BF16-TC grid (BM x BN in {64x128, 128x128, 128x64}, warps 4/8).
2. Stage 2 top-512 isolated: torch.topk vs 4-pass 8-bit radix vs 2-pass 11-bit+10-bit radix (2048-bin + 1024-bin).
3. Stage 3 union builder isolated (bitmap zero + scatter + compact with pre-resolved KV unit_row).
4. Stage 3 attention kernel isolated: pre-resolved unit_row, branchless m_safe softmax, sweeping
   (G, BN_BLOCKS, STAGES, num_warps) for G in {8, 16}, BN_BLOCKS in {8, 16, 32}, plus G=16 split-H4 (BM=64).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

TASK_DIR = Path(__file__).resolve().parents[1] / "tasks" / "kernels-r801-3"
sys.path.insert(0, str(TASK_DIR))

import good_fused  # noqa: E402
import inputs as task_inputs  # noqa: E402
import reference as task_ref  # noqa: E402


@triton.jit
def _qsa_scores_2d_kernel(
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
    """2D-grid BF16-TC causal scoring: K loaded once per CTA, 1 head at a time (low regs, full SM saturation)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    q_offs = pid_m * BM + tl.arange(0, BM)
    q_ok = q_offs < n_queries
    complete = tl.where(q_ok, (tl.load(pos_ptr + q_offs, mask=q_ok, other=0) + 1) // BLOCK, 0)
    max_complete = tl.max(complete, axis=0)
    k_start = pid_n * BN
    if k_start >= max_complete:
        return

    k_offs = k_start + tl.arange(0, BN)
    k_ok = k_offs < num_blocks
    dims = tl.arange(0, DIM)
    k_t = tl.trans(tl.load(k_ptr + k_offs.to(tl.int64)[:, None] * DIM + dims[None, :], mask=k_ok[:, None], other=0.0))

    q_base = q_offs.to(tl.int64)[:, None] * (4 * DIM) + dims[None, :]
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for h in tl.static_range(4):
        qh = tl.load(q_ptr + q_base + h * DIM, mask=q_ok[:, None], other=0.0)
        acc += tl.maximum(tl.dot(qh, k_t, out_dtype=tl.float32), 0.0)
    acc = acc * scale

    min_complete = tl.min(tl.where(q_ok, complete, num_blocks), axis=0)
    if k_start + BN > min_complete:
        acc = tl.where(k_offs[None, :] < complete[:, None], acc, float("-inf"))
    out_off = q_offs.to(tl.int64)[:, None] * num_blocks + k_offs[None, :]
    tl.store(scores_ptr + out_off, acc, mask=q_ok[:, None] & k_ok[None, :])


@triton.jit
def _radix_pass_nbins(
    scores_ptr,
    row_base,
    complete,
    prefix_mask,
    prefix_val,
    rem_k,
    SHIFT: tl.constexpr,
    MASK_D: tl.constexpr,
    NBINS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    c_offs = tl.arange(0, CHUNK)
    bins = tl.arange(0, NBINS)
    hist = tl.zeros([NBINS], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        u = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), tl.zeros([CHUNK], dtype=tl.uint32))
        in_pfx = live & ((u & prefix_mask) == prefix_val)
        digit = ((u >> SHIFT) & MASK_D).to(tl.int32)
        hist += tl.histogram(digit, NBINS, mask=in_pfx)
    total = tl.sum(hist, axis=0)
    csum = tl.cumsum(hist, axis=0)
    ge_count = total - csum + hist
    gt_count = ge_count - hist
    is_th = (gt_count < rem_k) & (ge_count >= rem_k)
    th_bin = tl.sum(tl.where(is_th, bins, 0), axis=0)
    gt_sum = tl.sum(tl.where(is_th, gt_count, 0), axis=0)
    rem_k = rem_k - gt_sum
    prefix_val = prefix_val | (th_bin.to(tl.uint32) << SHIFT)
    prefix_mask = prefix_mask | (tl.full((), MASK_D, dtype=tl.uint32) << SHIFT)
    return prefix_mask, prefix_val, rem_k


@triton.jit
def _qsa_radix_topk_3pass_kernel(
    scores_ptr,
    pos_ptr,
    out_idx_ptr,
    n_queries,
    num_blocks,
    TOP: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """3-pass radix top-K: 11-bit (2048 bins, full exp+3 mant) -> 10-bit (1024 bins) -> 10-bit (1024 bins)."""
    q = tl.program_id(0)
    complete = tl.minimum((tl.load(pos_ptr + q) + 1) // BLOCK, num_blocks)
    out_base = q.to(tl.int64) * TOP
    if complete <= TOP:
        offs = tl.arange(0, TOP)
        tl.store(out_idx_ptr + out_base + offs, tl.where(offs < complete, offs, 0).to(tl.int32))
        return

    row_base = q.to(tl.int64) * num_blocks
    c_offs = tl.arange(0, CHUNK)
    prefix_mask = tl.zeros((), dtype=tl.uint32)
    prefix_val = tl.zeros((), dtype=tl.uint32)
    rem_k = TOP

    prefix_mask, prefix_val, rem_k = _radix_pass_nbins(
        scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 20, 0x7FF, 2048, CHUNK
    )
    prefix_mask, prefix_val, rem_k = _radix_pass_nbins(
        scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 10, 0x3FF, 1024, CHUNK
    )
    prefix_mask, prefix_val, rem_k = _radix_pass_nbins(
        scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 0, 0x3FF, 1024, CHUNK
    )

    out_pos = 0
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        u = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), tl.zeros([CHUNK], dtype=tl.uint32))
        is_gt = live & (u > prefix_val)
        pos = tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt)
        out_pos += tl.sum(is_gt.to(tl.int32), axis=0)

    if rem_k > 0:
        need = rem_k
        for b_base in range(0, complete, CHUNK):
            if need > 0:
                b = b_base + c_offs
                live = b < complete
                s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
                u = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), tl.zeros([CHUNK], dtype=tl.uint32))
                is_eq = live & (u == prefix_val)
                pos = tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
                take = is_eq & (pos < need)
                tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=take)
                taken = tl.sum(take.to(tl.int32), axis=0)
                out_pos += taken
                need -= taken


@triton.jit
def _scatter_bitmap_gen(
    sel_p, pos_p, bmp_p, nq, nb,
    TW: tl.constexpr, TP: tl.constexpr, B: tl.constexpr, GG: tl.constexpr, GPW: tl.constexpr,
):
    q = tl.program_id(0)
    g = q // GG
    ql = q % GG
    c = tl.minimum((tl.load(pos_p + q) + 1) // B, TW)
    offs = tl.arange(0, TP)
    v = offs < c
    blk = tl.load(sel_p + q.to(tl.int64) * TW + offs, mask=v, other=0)
    bit = (1 << ((g % GPW) * GG + ql)).to(tl.int32)
    tl.atomic_or(bmp_p + (g // GPW).to(tl.int64) * nb + blk, bit, mask=v)


@triton.jit
def _compact_resolved_kernel(
    bmp_p,
    pos_p,
    units_p,
    union_row_p,
    union_msk_p,
    union_cnt_p,
    nq,
    nb,
    max_union,
    layer,
    rows_per_unit,
    B: tl.constexpr,
    PAGE: tl.constexpr,
    GG: tl.constexpr,
    GPW: tl.constexpr,
    CH: tl.constexpr,
):
    """Compact non-zero union blocks and pre-resolve each block's KV arena row index (eliminates inner-loop unit lookup)."""
    g = tl.program_id(0)
    ql = tl.minimum((g + 1) * GG, nq) - 1
    mc = tl.minimum((tl.load(pos_p + ql) + 1) // B, nb)
    sg = g // GPW
    sh = (g % GPW) * GG
    mb: tl.constexpr = (1 << GG) - 1
    b_per_page: tl.constexpr = PAGE // B

    oo = 0
    ob = g.to(tl.int64) * max_union
    bb = sg.to(tl.int64) * nb
    co = tl.arange(0, CH)
    for b0 in range(0, mc, CH):
        b = b0 + co
        lv = b < mc
        w = tl.load(bmp_p + bb + b, mask=lv, other=0)
        m = (w >> sh) & mb
        nz = lv & (m != 0)
        p = tl.cumsum(nz.to(tl.int32), axis=0) - 1
        unit = tl.load(units_p + b // b_per_page, mask=nz, other=0) + layer
        kv_row = (unit * rows_per_unit + (b % b_per_page) * B).to(tl.int32)
        tl.store(union_row_p + ob + oo + p, kv_row, mask=nz)
        tl.store(union_msk_p + ob + oo + p, m.to(union_msk_p.dtype.element_ty), mask=nz)
        oo += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(union_cnt_p + g, oo)


@triton.jit
def _qsa_tiled_attn_v2_kernel(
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
    gate_row_stride,
    gate_head_stride,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    G: tl.constexpr,
    H_CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    TAIL_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    """V2 query-tiled sparse attention: pre-resolved KV row (1 indirect load), branchless m_safe softmax, H_CHUNK support."""
    g = tl.program_id(0)
    kv_h_chunk = tl.program_id(1)
    chunks_per_kv: tl.constexpr = (HEADS // KV_HEADS) // H_CHUNK
    kv_head = kv_h_chunk // chunks_per_kv
    h_chunk_id = kv_h_chunk % chunks_per_kv

    q_start = g * G
    q_len = tl.minimum(G, n_queries - q_start)
    u_count = tl.load(union_cnt_ptr + g)

    r = tl.arange(0, BM)
    q_local = r // H_CHUNK
    h_local = r % H_CHUNK
    q_ok = q_local < q_len
    q_idx = tl.minimum(q_start + q_local, n_queries - 1)
    q_bit = (1 << q_local).to(tl.int32)
    group: tl.constexpr = HEADS // KV_HEADS
    q_head = kv_head * group + h_chunk_id * H_CHUNK + h_local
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
        t_tok = tail_start + t_lanes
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

    l_safe = tl.where(q_ok, l_i, 1.0)
    attended = (acc / l_safe[:, None]).to(tl.bfloat16).to(tl.float32)
    gate_off = q_idx.to(tl.int64) * gate_row_stride + q_head.to(tl.int64) * gate_head_stride
    g_raw = tl.load(gate_ptr + gate_off[:, None] + dims[None, :], mask=q_ok[:, None], other=0.0)
    sig = (1.0 / (1.0 + tl.exp(-g_raw.to(tl.float32)))).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + q_ptr_off[:, None] + dims[None, :], (attended * sig).to(tl.bfloat16), mask=q_ok[:, None])


def bench_ms(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    inp = task_inputs.make(seed=42, context=0, seq_len=36864, device="cuda")
    query, gate, index_query, keys, values, index_rows, page_rows, units, positions, norm_weight, bcos, bsin = inp
    n_q = query.shape[0]
    nb = bcos.shape[0]
    idx_scale = 1.0 / math.sqrt(128)

    bkeys = torch.empty((nb, 128), dtype=torch.bfloat16, device="cuda")
    good_fused._block_keys_kernel[(triton.cdiv(nb, 32),)](
        index_rows, page_rows[0], norm_weight, bcos, bsin, bkeys, nb, task_inputs.LAYER * 128, 1e-6,
        BLOCK=4, PAGE=128, DIM=128, ROTARY=64, HALF=32, REST=64, TILE_B=32, num_warps=4,
    )
    ref_out = task_ref.reference(*inp)

    results = {"n_queries": n_q, "num_blocks": nb, "scoring": {}, "topk": {}, "attention": {}}

    # 1. Isolate scoring kernel variants on full N=34813 and q_chunk=8192
    sc_full = torch.empty((n_q, nb), dtype=torch.float32, device="cuda")
    for bm, bn, nw in [(64, 128, 4), (64, 128, 8), (128, 128, 8), (128, 64, 4)]:
        t = bench_ms(lambda bm=bm, bn=bn, nw=nw: _qsa_scores_2d_kernel[(triton.cdiv(n_q, bm), triton.cdiv(nb, bn))](
            index_query, bkeys, positions, sc_full, n_q, nb, idx_scale, BLOCK=4, DIM=128, BM=bm, BN=bn, num_warps=nw,
        ), warmup=2, reps=8)
        results["scoring"][f"2d_full_{bm}x{bn}_w{nw}_ms"] = round(t, 3)

    t_1d = bench_ms(lambda: good_fused._qsa_prefill_scores_kernel[(triton.cdiv(n_q, 64),)](
        index_query, bkeys, positions, sc_full, n_q, nb, idx_scale, BLOCK=4, DIM=128, BM=64, BN=128, STAGES=3, num_warps=8,
    ), warmup=2, reps=8)
    results["scoring"]["1d_full_64x128_w8_ms"] = round(t_1d, 3)

    # Populate sc_full with exact -inf for torch.topk baseline
    sc_full.fill_(float("-inf"))
    _qsa_scores_2d_kernel[(triton.cdiv(n_q, 128), triton.cdiv(nb, 128))](
        index_query, bkeys, positions, sc_full, n_q, nb, idx_scale, BLOCK=4, DIM=128, BM=128, BN=128, num_warps=8,
    )

    # 2. Isolate topk variants on sc_full
    sel_torch = torch.empty((n_q, 512), dtype=torch.int32, device="cuda")
    def _run_torch_topk():
        sel_torch.copy_(torch.topk(sc_full, 512, dim=-1).indices)
    results["topk"]["torch_topk_full_ms"] = round(bench_ms(_run_torch_topk, warmup=2, reps=8), 3)

    sel_rad3 = torch.empty((n_q, 512), dtype=torch.int32, device="cuda")
    for ch, nw in [(1024, 4), (1024, 8), (2048, 8)]:
        try:
            t_r = bench_ms(lambda ch=ch, nw=nw: _qsa_radix_topk_3pass_kernel[(n_q,)](
                sc_full, positions, sel_rad3, n_q, nb, TOP=512, BLOCK=4, CHUNK=ch, num_warps=nw,
            ), warmup=2, reps=8)
            a_s = torch.sort(sel_rad3[:1024], dim=-1).values
            b_s = torch.sort(sel_torch[:1024], dim=-1).values
            exact_frac = float((a_s == b_s).all(dim=-1).float().mean().item())
            results["topk"][f"radix3_ch{ch}_w{nw}"] = {"ms": round(t_r, 3), "exact_frac": exact_frac}
        except Exception as e:
            results["topk"][f"radix3_ch{ch}_w{nw}_err"] = str(e)[:200]

    # 3. Isolate union builder vs attention V2 kernel across (G, H_CHUNK, BN_BLOCKS, STAGES, num_warps)
    rows_per_unit = keys.stride(0) // keys.stride(1)
    out = torch.empty((n_q, 16 * 256), dtype=torch.bfloat16, device="cuda")
    for G in (8, 16):
        gpw = 32 // G
        num_groups = triton.cdiv(n_q, G)
        num_super = triton.cdiv(num_groups, gpw)
        bitmap = torch.zeros((num_super, nb), dtype=torch.int32, device="cuda")
        max_union = min(nb, G * 512)
        union_row = torch.empty((num_groups, max_union), dtype=torch.int32, device="cuda")
        union_msk = torch.empty((num_groups, max_union), dtype=torch.uint8 if G == 8 else torch.int32, device="cuda")
        union_cnt = torch.empty((num_groups,), dtype=torch.int32, device="cuda")

        def _build():
            bitmap.zero_()
            _scatter_bitmap_gen[(n_q,)](sel_torch, positions, bitmap, n_q, nb, TW=512, TP=512, B=4, GG=G, GPW=gpw, num_warps=4)
            _compact_resolved_kernel[(num_groups,)](
                bitmap, positions, units[0], union_row, union_msk, union_cnt,
                n_q, nb, max_union, task_inputs.LAYER, rows_per_unit,
                B=4, PAGE=128, GG=G, GPW=gpw, CH=1024, num_warps=4,
            )

        t_build = bench_ms(_build, warmup=2, reps=8)
        avg_u = float(union_cnt.float().mean().item())
        results["attention"][f"G{G}_union_build_ms"] = round(t_build, 3)
        results["attention"][f"G{G}_avg_union"] = round(avg_u, 1)

        configs = (
            [(8, 16, 2, 8), (8, 16, 3, 8), (8, 32, 2, 8), (8, 32, 1, 8), (8, 16, 2, 4)]
            if G == 8
            else [(8, 16, 2, 8), (8, 32, 1, 8), (4, 16, 2, 8), (4, 32, 2, 8)]
        )
        tail_n = triton.next_power_of_2(max(16, G + 3))
        for h_chunk, bn_b, st, nw in configs:
            chunks_per_kv = 8 // h_chunk
            key = f"G{G}_H{h_chunk}_BN{bn_b}_s{st}_w{nw}"
            try:
                def _attn(h_chunk=h_chunk, bn_b=bn_b, st=st, nw=nw, chunks_per_kv=chunks_per_kv):
                    _qsa_tiled_attn_v2_kernel[(num_groups, 2 * chunks_per_kv)](
                        query, gate, keys, values, units[0], union_row, union_msk, union_cnt, positions, out,
                        n_q, max_union, task_inputs.LAYER, 256**-0.5,
                        keys.stride(0), keys.stride(1), gate.stride(0), gate.stride(1),
                        HEADS=16, KV_HEADS=2, DIM=256, BLOCK=4, PAGE=128,
                        G=G, H_CHUNK=h_chunk, BM=G * h_chunk, BN_BLOCKS=bn_b, TAIL_N=tail_n, STAGES=st,
                        num_warps=nw,
                    )
                t_a = bench_ms(_attn, warmup=2, reps=8)
                err = float((out.float() - ref_out.float()).abs().max().item())
                results["attention"][key] = {"attn_ms": round(t_a, 3), "total_ms": round(t_a + t_build, 3), "max_err": round(err, 5)}
            except Exception as e:
                results["attention"][key] = {"err": str(e)[:200]}

    print(json.dumps(results, indent=2), flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
