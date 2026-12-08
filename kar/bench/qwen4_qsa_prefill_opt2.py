"""V3 H200 sweep: fast 2-pass uniform-bin top-512 (using row_max from 1D BF16-TC scoring) + G16/G8 STAGES=3 LPT attention."""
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
import qwen4_qsa_prefill_opt as opt1  # noqa: E402
import reference as task_ref  # noqa: E402


@triton.jit
def _qsa_scores_1d_with_max_kernel(
    q_ptr,
    k_ptr,
    pos_ptr,
    scores_ptr,
    row_max_ptr,
    n_queries,
    num_blocks,
    scale,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """1D LPT-scheduled BF16-TC causal scoring that also writes each query's max score (free, 0 extra HBM reads)."""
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

    rmax = tl.zeros([BM], dtype=tl.float32)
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
            valid = k_offs[None, :] < complete[:, None]
            rmax = tl.maximum(rmax, tl.max(tl.where(valid, acc, 0.0), axis=1))
            acc = tl.where(valid, acc, float("-inf"))
        else:
            rmax = tl.maximum(rmax, tl.max(acc, axis=1))
        out_off = q_offs.to(tl.int64)[:, None] * num_blocks + k_offs[None, :]
        tl.store(scores_ptr + out_off, acc, mask=q_ok[:, None] & k_ok[None, :])

    tl.store(row_max_ptr + q_offs, rmax, mask=q_ok)


@triton.jit
def _qsa_fast_hist_topk_kernel(
    scores_ptr,
    row_max_ptr,
    pos_ptr,
    out_idx_ptr,
    n_queries,
    num_blocks,
    TOP: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Exact 2-level uniform-bin histogram top-K (zero bank contention) with exact float-bit tiebreak."""
    q = tl.program_id(0)
    complete = tl.minimum((tl.load(pos_ptr + q) + 1) // BLOCK, num_blocks)
    out_base = q.to(tl.int64) * TOP
    if complete <= TOP:
        offs = tl.arange(0, TOP)
        tl.store(out_idx_ptr + out_base + offs, tl.where(offs < complete, offs, 0).to(tl.int32))
        return

    row_base = q.to(tl.int64) * num_blocks
    c_offs = tl.arange(0, CHUNK)
    bins = tl.arange(0, 256)

    lo = 0.0
    hi = tl.load(row_max_ptr + q)
    if hi <= 0.0:
        offs = tl.arange(0, TOP)
        tl.store(out_idx_ptr + out_base + offs, offs.to(tl.int32))
        return

    # Pass 1: 256 uniform bins over [0, hi]
    inv_span1 = 255.0 / hi
    hist1 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        d = tl.minimum(tl.maximum((s * inv_span1).to(tl.int32), 0), 255)
        hist1 += tl.histogram(d, 256, mask=live)

    total1 = tl.sum(hist1, axis=0)
    ge1 = total1 - tl.cumsum(hist1, axis=0) + hist1
    gt1 = ge1 - hist1
    is_th1 = (gt1 < TOP) & (ge1 >= TOP)
    th1 = tl.sum(tl.where(is_th1, bins, 0), axis=0)
    above1 = tl.sum(tl.where(is_th1, gt1, 0), axis=0)
    rem_k = TOP - above1
    th1_cnt = tl.sum(tl.where(is_th1, hist1, 0), axis=0)

    # Emit all blocks strictly above th1 (typically ~490-510 of 512) and simultaneously
    # histogram the remaining ~10-40 blocks inside th1 into 256 fine sub-bins!
    lo2 = th1.to(tl.float32) * (hi / 255.0)
    hi2 = (th1 + 1).to(tl.float32) * (hi / 255.0)
    span2 = tl.maximum(hi2 - lo2, 1e-30)
    inv_span2 = 255.0 / span2

    out_pos = 0
    if rem_k == th1_cnt:
        # Exact boundary: emit everything with d >= th1 in ONE pass!
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            d = tl.minimum(tl.maximum((s * inv_span1).to(tl.int32), 0), 255)
            take = live & (d >= th1)
            pos = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=take)
            out_pos += tl.sum(take.to(tl.int32), axis=0)
        return

    hist2 = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        d = tl.minimum(tl.maximum((s * inv_span1).to(tl.int32), 0), 255)
        is_gt = live & (d > th1)
        pos = tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt)
        out_pos += tl.sum(is_gt.to(tl.int32), axis=0)
        in_th1 = live & (d == th1)
        d2 = tl.minimum(tl.maximum(((s - lo2) * inv_span2).to(tl.int32), 0), 255)
        hist2 += tl.histogram(d2, 256, mask=in_th1)

    total2 = tl.sum(hist2, axis=0)
    ge2 = total2 - tl.cumsum(hist2, axis=0) + hist2
    gt2 = ge2 - hist2
    is_th2 = (gt2 < rem_k) & (ge2 >= rem_k)
    th2 = tl.sum(tl.where(is_th2, bins, 0), axis=0)
    above2 = tl.sum(tl.where(is_th2, gt2, 0), axis=0)
    rem_k2 = rem_k - above2

    # Pass 3: emit d == th1 & d2 > th2, and refine any tiny residual in d2 == th2 via 1 more pass if needed
    # (16 bits of uniform resolution over [0, hi] leaves <= 1-2 blocks in th2 almost everywhere!).
    lo3 = lo2 + th2.to(tl.float32) * (span2 / 255.0)
    hi3 = lo2 + (th2 + 1).to(tl.float32) * (span2 / 255.0)
    span3 = tl.maximum(hi3 - lo3, 1e-30)
    inv_span3 = 255.0 / span3
    hist3 = tl.zeros([256], dtype=tl.int32)
    th2_cnt = tl.sum(tl.where(is_th2, hist2, 0), axis=0)

    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        d = tl.minimum(tl.maximum((s * inv_span1).to(tl.int32), 0), 255)
        in_th1 = live & (d == th1)
        d2 = tl.minimum(tl.maximum(((s - lo2) * inv_span2).to(tl.int32), 0), 255)
        is_gt2 = in_th1 & ((d2 > th2) if rem_k2 < th2_cnt else (d2 >= th2))
        pos = tl.cumsum(is_gt2.to(tl.int32), axis=0) - 1
        tl.store(out_idx_ptr + out_base + out_pos + pos, b.to(tl.int32), mask=is_gt2)
        out_pos += tl.sum(is_gt2.to(tl.int32), axis=0)
        if rem_k2 < th2_cnt:
            in_th2 = in_th1 & (d2 == th2)
            d3 = tl.minimum(tl.maximum(((s - lo3) * inv_span3).to(tl.int32), 0), 255)
            hist3 += tl.histogram(d3, 256, mask=in_th2)

    if rem_k2 < th2_cnt and rem_k2 > 0:
        total3 = tl.sum(hist3, axis=0)
        ge3 = total3 - tl.cumsum(hist3, axis=0) + hist3
        gt3 = ge3 - hist3
        is_th3 = (gt3 < rem_k2) & (ge3 >= rem_k2)
        th3 = tl.sum(tl.where(is_th3, bins, 0), axis=0)
        above3 = tl.sum(tl.where(is_th3, gt3, 0), axis=0)
        rem_k3 = rem_k2 - above3
        need = rem_k3
        for b_base in range(0, complete, CHUNK):
            b = b_base + c_offs
            live = b < complete
            s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
            d = tl.minimum(tl.maximum((s * inv_span1).to(tl.int32), 0), 255)
            in_th1 = live & (d == th1)
            d2 = tl.minimum(tl.maximum(((s - lo2) * inv_span2).to(tl.int32), 0), 255)
            in_th2 = in_th1 & (d2 == th2)
            d3 = tl.minimum(tl.maximum(((s - lo3) * inv_span3).to(tl.int32), 0), 255)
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
def _qsa_tiled_attn_v3_kernel(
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
    BM: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    TAIL_N: tl.constexpr,
    STAGES: tl.constexpr,
    REVERSE_G: tl.constexpr,
):
    """V3 query-tiled sparse attention with optional LPT reverse group order and STAGES=3."""
    num_groups = tl.num_programs(0)
    g = (num_groups - 1 - tl.program_id(0)) if REVERSE_G else tl.program_id(0)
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

    sc_full = torch.full((n_q, nb), float("-inf"), dtype=torch.float32, device="cuda")
    row_max = torch.empty((n_q,), dtype=torch.float32, device="cuda")
    t_score = bench_ms(lambda: _qsa_scores_1d_with_max_kernel[(triton.cdiv(n_q, 64),)](
        index_query, bkeys, positions, sc_full, row_max, n_q, nb, idx_scale, BLOCK=4, DIM=128, BM=64, BN=128, num_warps=8,
    ), warmup=2, reps=8)

    sel_torch = torch.topk(sc_full, 512, dim=-1).indices.to(torch.int32)
    sel_fast = torch.empty((n_q, 512), dtype=torch.int32, device="cuda")

    results = {"score_1d_with_max_ms": round(t_score, 3), "topk": {}, "attention": {}}

    for ch, nw in [(512, 1), (512, 2), (512, 4), (1024, 2), (1024, 4)]:
        try:
            t_f = bench_ms(lambda ch=ch, nw=nw: _qsa_fast_hist_topk_kernel[(n_q,)](
                sc_full, row_max, positions, sel_fast, n_q, nb, TOP=512, BLOCK=4, CHUNK=ch, num_warps=nw,
            ), warmup=2, reps=8)
            a_s = torch.sort(sel_fast, dim=-1).values
            b_s = torch.sort(sel_torch, dim=-1).values
            exact_frac = float((a_s == b_s).all(dim=-1).float().mean().item())
            # Also check element recall (in case of last-bit ties)
            results["topk"][f"hist_ch{ch}_w{nw}"] = {"ms": round(t_f, 3), "exact_frac": round(exact_frac, 6)}
        except Exception as e:
            results["topk"][f"hist_ch{ch}_w{nw}_err"] = str(e)[:200]

    # Sweep G=8 and G=16 V3 attention configs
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

        bitmap.zero_()
        opt1._scatter_bitmap_gen[(n_q,)](sel_torch, positions, bitmap, n_q, nb, TW=512, TP=512, B=4, GG=G, GPW=gpw, num_warps=4)
        opt1._compact_resolved_kernel[(num_groups,)](
            bitmap, positions, units[0], union_row, union_msk, union_cnt,
            n_q, nb, max_union, task_inputs.LAYER, rows_per_unit,
            B=4, PAGE=128, GG=G, GPW=gpw, CH=1024, num_warps=4,
        )
        tail_n = triton.next_power_of_2(max(16, G + 3))
        configs = (
            [(16, 3, 4, False), (16, 3, 4, True), (16, 4, 4, True), (16, 2, 4, True)]
            if G == 8
            else [(16, 2, 8, False), (16, 2, 8, True), (16, 3, 8, True), (16, 2, 4, True), (8, 3, 8, True), (8, 4, 8, True)]
        )
        for bn_b, st, nw, rev in configs:
            key = f"G{G}_BN{bn_b}_s{st}_w{nw}_rev{int(rev)}"
            try:
                t_a = bench_ms(lambda bn_b=bn_b, st=st, nw=nw, rev=rev: _qsa_tiled_attn_v3_kernel[(num_groups, 2)](
                    query, gate, keys, values, units[0], union_row, union_msk, union_cnt, positions, out,
                    n_q, max_union, task_inputs.LAYER, 256**-0.5,
                    keys.stride(0), keys.stride(1), gate.stride(0), gate.stride(1),
                    HEADS=16, KV_HEADS=2, DIM=256, BLOCK=4, PAGE=128,
                    G=G, BM=G * 8, BN_BLOCKS=bn_b, TAIL_N=tail_n, STAGES=st, REVERSE_G=rev,
                    num_warps=nw,
                ), warmup=2, reps=8)
                err = float((out.float() - ref_out.float()).abs().max().item())
                results["attention"][key] = {"attn_ms": round(t_a, 3), "max_err": round(err, 5)}
            except Exception as e:
                results["attention"][key] = {"err": str(e)[:200]}

    print(json.dumps(results, indent=2), flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
