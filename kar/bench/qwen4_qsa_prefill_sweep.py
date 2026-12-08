"""Stage-by-stage H200 microbenchmark & variant sweep for Qwen4 QSA prefill kernels.

Measures:
1. Reference breakdown: eager block_keys, FP32 select_blocks, sparse_pages, unshared 1q attn, sigmoid_gate.
2. Fused candidate breakdown: Triton block_keys, BF16-TC causal scoring (varying BM, BN, q_chunk),
   torch.topk vs Triton radix-select top-512, union builder + tiled sparse attn across G in {1, 4, 8}
   and BN_BLOCKS in {8, 16} on BOTH correlated (realistic) and uncorrelated (worst-case random) inputs.
3. Correctness against reference at 4k, 16k, 36k, and resume_16k_2k.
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
def _radix_pass(
    scores_ptr,
    row_base,
    complete,
    prefix_mask,
    prefix_val,
    rem_k,
    SHIFT: tl.constexpr,
    MASK_D: tl.constexpr,
    CHUNK: tl.constexpr,
):
    c_offs = tl.arange(0, CHUNK)
    bins = tl.arange(0, 256)
    hist = tl.zeros([256], dtype=tl.int32)
    for b_base in range(0, complete, CHUNK):
        b = b_base + c_offs
        live = b < complete
        s = tl.load(scores_ptr + row_base + b, mask=live, other=0.0)
        u = tl.where(s > 0.0, s.to(tl.uint32, bitcast=True), tl.zeros([CHUNK], dtype=tl.uint32))
        in_pfx = live & ((u & prefix_mask) == prefix_val)
        digit = ((u >> SHIFT) & MASK_D).to(tl.int32)
        hist += tl.histogram(digit, 256, mask=in_pfx)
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
def _qsa_radix_topk_kernel(
    scores_ptr,
    pos_ptr,
    out_idx_ptr,
    n_queries,
    num_blocks,
    TOP: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """4-pass 8-bit radix-select top-K over non-negative FP32 scores in [0, complete[q])."""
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

    prefix_mask, prefix_val, rem_k = _radix_pass(scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 23, 0xFF, CHUNK)
    prefix_mask, prefix_val, rem_k = _radix_pass(scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 15, 0xFF, CHUNK)
    prefix_mask, prefix_val, rem_k = _radix_pass(scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 7, 0xFF, CHUNK)
    prefix_mask, prefix_val, rem_k = _radix_pass(scores_ptr, row_base, complete, prefix_mask, prefix_val, rem_k, 0, 0x7F, CHUNK)

    # Emit strictly-greater blocks first, then up to rem_k equal-threshold blocks.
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
def _qsa_direct_1q_attn_kernel(
    query_ptr,
    gate_ptr,
    keys_ptr,
    values_ptr,
    units_ptr,
    selected_ptr,
    pos_ptr,
    out_ptr,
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
    TOP: tl.constexpr,
    ENTRIES: tl.constexpr,
    QUERY_ROWS: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Direct 1-query-per-CTA (G=1) with kv_head-major L2 swizzling and fused sigmoid_gate."""
    q_idx = tl.program_id(0)
    kv_head = tl.program_id(1)
    group: tl.constexpr = HEADS // KV_HEADS
    heads = tl.arange(0, QUERY_ROWS)
    head_ok = heads < group
    dims = tl.arange(0, DIM)
    lanes = tl.arange(0, ENTRIES * BLOCK)

    reach = tl.load(pos_ptr + q_idx) + 1
    complete = reach // BLOCK
    tail = reach % BLOCK
    count = tl.minimum(complete, TOP)
    entries = count + (tail > 0).to(count.dtype)

    q_head = kv_head * group + heads
    q_rows = q_idx.to(tl.int64) * HEADS + q_head
    q = tl.load(query_ptr + q_rows[:, None] * DIM + dims[None, :], mask=head_ok[:, None], other=0.0)

    m_i = tl.full([QUERY_ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([QUERY_ROWS], tl.float32)
    acc = tl.zeros([QUERY_ROWS, DIM], tl.float32)
    qk_scale = scale * 1.4426950408889634

    for start in tl.range(0, entries, ENTRIES, num_stages=STAGES):
        entry = start + lanes // BLOCK
        offset = lanes % BLOCK
        chosen = entry < count
        blk = tl.load(selected_ptr + q_idx.to(tl.int64) * TOP + entry, mask=chosen, other=0)
        blk = tl.where(chosen, blk, complete)
        valid = (entry < entries) & (chosen | (offset < tail))
        token = blk * BLOCK + offset
        unit = tl.load(units_ptr + token // PAGE, mask=valid, other=0) + layer
        addr = unit.to(tl.int64) * unit_stride + (token % PAGE).to(tl.int64) * token_stride + kv_head * DIM
        k = tl.load(keys_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        v = tl.load(values_ptr + addr[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    attended = (acc / l_i[:, None]).to(tl.bfloat16).to(tl.float32)
    gate_off = q_idx.to(tl.int64) * gate_row_stride + q_head.to(tl.int64) * gate_head_stride
    g_raw = tl.load(gate_ptr + gate_off[:, None] + dims[None, :], mask=head_ok[:, None], other=0.0)
    sig = (1.0 / (1.0 + tl.exp(-g_raw.to(tl.float32)))).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + q_rows[:, None] * DIM + dims[None, :], (attended * sig).to(tl.bfloat16), mask=head_ok[:, None])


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


def run_union_attn(query, gate, keys, values, units, selected, positions, num_blocks, G, bn_blocks, stages, warps):
    n_queries, heads, dim = query.shape
    device = query.device
    top = selected.shape[1]
    groups_per_word = 32 // G
    num_groups = triton.cdiv(n_queries, G)
    num_super = triton.cdiv(num_groups, groups_per_word)
    bitmap = torch.zeros((num_super, num_blocks), dtype=torch.int32, device=device)

    @triton.jit
    def _scatter(sel_p, pos_p, bmp_p, nq, nb, TW: tl.constexpr, TP: tl.constexpr, B: tl.constexpr, GG: tl.constexpr, GPW: tl.constexpr):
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
    def _compact(bmp_p, pos_p, up_p, uc_p, nq, nb, mu, B: tl.constexpr, GG: tl.constexpr, GPW: tl.constexpr, CH: tl.constexpr):
        g = tl.program_id(0)
        ql = tl.minimum((g + 1) * GG, nq) - 1
        mc = tl.minimum((tl.load(pos_p + ql) + 1) // B, nb)
        sg = g // GPW
        sh = (g % GPW) * GG
        mb: tl.constexpr = (1 << GG) - 1
        oo = 0
        ob = g.to(tl.int64) * mu
        bb = sg.to(tl.int64) * nb
        co = tl.arange(0, CH)
        for b0 in range(0, mc, CH):
            b = b0 + co
            lv = b < mc
            w = tl.load(bmp_p + bb + b, mask=lv, other=0)
            m = (w >> sh) & mb
            nz = lv & (m != 0)
            p = tl.cumsum(nz.to(tl.int32), axis=0) - 1
            tl.store(up_p + ob + oo + p, (b.to(tl.int32) << GG) | m, mask=nz)
            oo += tl.sum(nz.to(tl.int32), axis=0)
        tl.store(uc_p + g, oo)

    max_union = min(num_blocks, G * top)
    union_packed = torch.empty((num_groups, max_union), dtype=torch.int32, device=device)
    union_counts = torch.empty((num_groups,), dtype=torch.int32, device=device)
    out = torch.empty((n_queries, heads * dim), dtype=query.dtype, device=device)
    tail_n = triton.next_power_of_2(max(16, G + 4 - 1))

    def _run():
        bitmap.zero_()
        _scatter[(n_queries,)](selected, positions, bitmap, n_queries, num_blocks, TW=top, TP=triton.next_power_of_2(top), B=4, GG=G, GPW=groups_per_word, num_warps=4)
        _compact[(num_groups,)](bitmap, positions, union_packed, union_counts, n_queries, num_blocks, max_union, B=4, GG=G, GPW=groups_per_word, CH=1024, num_warps=4)
        good_fused._qsa_tiled_attn_kernel[(num_groups, 2)](
            query, gate, keys, values, units[0], union_packed, union_counts, positions, out,
            n_queries, max_union, task_inputs.LAYER, dim**-0.5,
            keys.stride(0), keys.stride(1), gate.stride(0), gate.stride(1),
            HEADS=heads, KV_HEADS=2, DIM=dim, BLOCK=4, PAGE=128,
            G=G, GROUP=heads // 2, BM=G * (heads // 2), BN_BLOCKS=bn_blocks, TAIL_N=tail_n, STAGES=stages,
            num_warps=warps,
        )
        return out

    _run()
    torch.cuda.synchronize()
    avg_union = float(union_counts.float().mean().item())
    t_ms = bench_ms(_run)
    return t_ms, avg_union, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    report = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "shapes": {},
    }

    for name, ctx, seq in [("prefill_4k", 0, 4096), ("prefill_16k", 0, 16384), ("prefill_36k", 0, 36864)]:
        inp = task_inputs.make(seed=42, context=ctx, seq_len=seq, device="cuda")
        query, gate, index_query, keys, values, index_rows, page_rows, units, positions, norm_weight, bcos, bsin = inp
        n_q = query.shape[0]
        nb = bcos.shape[0]

        ref_out = task_ref.reference(*inp)
        fused_out = good_fused.kernel_fn(*inp)
        max_err = float((ref_out.float() - fused_out.float()).abs().max().item())
        mean_err = float((ref_out.float() - fused_out.float()).abs().mean().item())

        t_ref_total = bench_ms(lambda: task_ref.reference(*inp), warmup=2, reps=5)
        t_fused_total = bench_ms(lambda: good_fused.kernel_fn(*inp), warmup=2, reps=8)

        # Stage-by-stage breakdown
        t_bkeys_ref = bench_ms(lambda: task_ref._eager_block_keys(index_rows, page_rows, nb, norm_weight, bcos, bsin))
        bkeys = torch.empty((nb, 128), dtype=torch.bfloat16, device="cuda")
        t_bkeys_fused = bench_ms(lambda: good_fused._block_keys_kernel[(triton.cdiv(nb, 32),)](
            index_rows, page_rows[0], norm_weight, bcos, bsin, bkeys, nb, task_inputs.LAYER * 128, 1e-6,
            BLOCK=4, PAGE=128, DIM=128, ROTARY=64, HALF=32, REST=64, TILE_B=32, num_warps=4,
        ))
        bkeys_ref = task_ref._eager_block_keys(index_rows, page_rows, nb, norm_weight, bcos, bsin)
        bkeys_err = float((bkeys.float() - bkeys_ref.float()).abs().max().item())

        t_sel_ref = bench_ms(lambda: task_ref._eager_select_blocks(index_query, bkeys, positions), warmup=1, reps=3)
        sel_ref, counts_ref = task_ref._eager_select_blocks(index_query, bkeys, positions)
        t_spages_ref = bench_ms(lambda: task_ref._eager_sparse_pages(units, sel_ref, counts_ref, positions), warmup=2, reps=5)

        # Score + topk variants
        idx_scale = 1.0 / math.sqrt(128)
        sel_tc_torch = torch.empty((n_q, 512), dtype=torch.int32, device="cuda")
        sel_tc_radix = torch.empty((n_q, 512), dtype=torch.int32, device="cuda")

        def run_score_torch(q_chunk, bm, bn, warps):
            sc_buf = torch.empty((min(n_q, q_chunk), nb), dtype=torch.float32, device="cuda")
            def _f():
                for s0 in range(0, n_q, q_chunk):
                    e0 = min(n_q, s0 + q_chunk)
                    m = e0 - s0
                    sc = sc_buf[:m]
                    sc.fill_(float("-inf"))
                    good_fused._qsa_prefill_scores_kernel[(triton.cdiv(m, bm),)](
                        index_query[s0:e0], bkeys, positions[s0:e0], sc, m, nb, idx_scale,
                        BLOCK=4, DIM=128, BM=bm, BN=bn, STAGES=3, num_warps=warps,
                    )
                    sel_tc_torch[s0:e0] = torch.topk(sc, 512, dim=-1).indices.to(torch.int32)
            return bench_ms(_f, warmup=2, reps=6)

        def run_score_radix(q_chunk, bm, bn, warps):
            sc_buf = torch.empty((min(n_q, q_chunk), nb), dtype=torch.float32, device="cuda")
            def _f():
                for s0 in range(0, n_q, q_chunk):
                    e0 = min(n_q, s0 + q_chunk)
                    m = e0 - s0
                    sc = sc_buf[:m]
                    good_fused._qsa_prefill_scores_kernel[(triton.cdiv(m, bm),)](
                        index_query[s0:e0], bkeys, positions[s0:e0], sc, m, nb, idx_scale,
                        BLOCK=4, DIM=128, BM=bm, BN=bn, STAGES=3, num_warps=warps,
                    )
                    _qsa_radix_topk_kernel[(m,)](
                        sc, positions[s0:e0], sel_tc_radix[s0:e0], m, nb, TOP=512, BLOCK=4, CHUNK=1024, num_warps=4,
                    )
            t = bench_ms(_f, warmup=2, reps=6)
            return t

        score_results = {
            "ref_fp32_ms": round(t_sel_ref, 3),
            "tc_torch_c2048_64x128_ms": round(run_score_torch(2048, 64, 128, 8), 3),
            "tc_torch_c4096_64x128_ms": round(run_score_torch(4096, 64, 128, 8), 3),
        }
        try:
            t_rad = run_score_radix(4096, 64, 128, 8)
            # Check exact set match between radix topk and torch topk on first 512 queries
            a_sorted = torch.sort(sel_tc_radix[:512], dim=-1).values
            b_sorted = torch.sort(sel_tc_torch[:512], dim=-1).values
            radix_exact_frac = float((a_sorted == b_sorted).all(dim=-1).float().mean().item())
            score_results["tc_radix_c4096_64x128_ms"] = round(t_rad, 3)
            score_results["radix_exact_match_frac"] = radix_exact_frac
        except Exception as e:
            score_results["tc_radix_err"] = str(e)[:300]

        # Attention sweep: G=1 direct vs G=4, G=8 union-tiled (correlated + uncorrelated random)
        sel_i32 = sel_ref.to(torch.int32).contiguous()
        out_1q = torch.empty((n_q, 16 * 256), dtype=torch.bfloat16, device="cuda")
        t_attn_1q = bench_ms(lambda: _qsa_direct_1q_attn_kernel[(n_q, 2)](
            query, gate, keys, values, units[0], sel_i32, positions, out_1q,
            task_inputs.LAYER, 256**-0.5, keys.stride(0), keys.stride(1), gate.stride(0), gate.stride(1),
            HEADS=16, KV_HEADS=2, DIM=256, BLOCK=4, PAGE=128, TOP=512, ENTRIES=8, QUERY_ROWS=16, STAGES=2, num_warps=4,
        ))
        err_1q = float((out_1q.float() - ref_out.float()).abs().max().item())

        attn_results = {"direct_1q_l2swiz_ms": round(t_attn_1q, 3), "direct_1q_max_err": round(err_1q, 5)}
        for G, bn_b, st, nw in [(4, 8, 2, 4), (4, 16, 2, 8), (8, 8, 2, 8), (8, 16, 2, 8)]:
            t_u, avg_u, o_u = run_union_attn(query, gate, keys, values, units, sel_i32, positions, nb, G, bn_b, st, nw)
            err_u = float((o_u.float() - ref_out.float()).abs().max().item())
            attn_results[f"union_G{G}_BN{bn_b}_w{nw}"] = {
                "ms": round(t_u, 3),
                "avg_union_blocks": round(avg_u, 1),
                "max_err": round(err_u, 5),
            }

        # Worst-case uncorrelated random selections at 36k
        if name == "prefill_36k":
            g_rnd = torch.Generator(device="cuda").manual_seed(999)
            rnd_sel = torch.randint(0, 512, (n_q, 512), generator=g_rnd, device="cuda", dtype=torch.int32)
            # Random distinct-ish blocks across [0, complete)
            comp = ((positions + 1) // 4).clamp(min=512)
            rnd_sel = (torch.rand((n_q, 512), generator=g_rnd, device="cuda") * comp[:, None]).to(torch.int32)
            t_u4_r, avg_u4_r, _ = run_union_attn(query, gate, keys, values, units, rnd_sel, positions, nb, 4, 8, 2, 4)
            t_u8_r, avg_u8_r, _ = run_union_attn(query, gate, keys, values, units, rnd_sel, positions, nb, 8, 8, 2, 8)
            attn_results["uncorr_G4_ms"] = round(t_u4_r, 3)
            attn_results["uncorr_G4_avg_union"] = round(avg_u4_r, 1)
            attn_results["uncorr_G8_ms"] = round(t_u8_r, 3)
            attn_results["uncorr_G8_avg_union"] = round(avg_u8_r, 1)

        report["shapes"][name] = {
            "n_queries": n_q,
            "num_blocks": nb,
            "ref_total_ms": round(t_ref_total, 3),
            "fused_total_ms": round(t_fused_total, 3),
            "speedup": round(t_ref_total / max(t_fused_total, 1e-6), 2),
            "max_err": round(max_err, 5),
            "mean_err": round(mean_err, 6),
            "bkeys_ref_ms": round(t_bkeys_ref, 3),
            "bkeys_fused_ms": round(t_bkeys_fused, 3),
            "bkeys_max_err": round(bkeys_err, 6),
            "sparse_pages_ref_ms": round(t_spages_ref, 3),
            "scoring": score_results,
            "attention": attn_results,
        }
        print(json.dumps({name: report["shapes"][name]}, indent=1), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
