"""Comprehensive H200 microbenchmark for Qwen4-35B-A3B prefill optimizations:

1. QSA Prefill across Q in {16, 64, 128, 256, 512, 1024, 2048, 4096, 34813} at ctx in {4K, 16K, 36K, 100K}:
   - Stage breakdown: block_keys, score_wgmma (BM=16 vs BM=32), topk512_radix (sorted)
   - Attention comparison: Direct-Unit Split-KV vs Direct-Unit Fused vs BQ=8 Union WGMMA vs BQ=16 Union WGMMA
   - Full fused vs reference speedup and max_abs_diff!
2. GDN Prefill (merged [12352, 2048] GEMM + varlen_causal_conv1d_silu_qkv + gdn_beta_decay) vs unfused 4 GEMMs + StateLayout.causal_conv + F.silu + beta/decay across T in {64, 256, 1024, 4096, 36864}.
3. QSA Input Projection (merged [9856, 2048] GEMM) vs unfused 4 GEMMs across T in {1, 8, 16, 64, 256, 1024, 4096, 36864}.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy  # noqa: F401
import torch
import torch.nn.functional as F
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine/resin/models/cuda"))
sys.path.insert(0, str(ROOT / "kar/tasks/kernels-r19-2"))
sys.path.insert(0, str(ROOT / "kar/tasks/kernels-r19-2/good"))

import fused as qf  # noqa: E402
import inputs as qin  # noqa: E402
import reference as qref  # noqa: E402
from resin_models_cuda.qwen4 import conv_prefill as cp  # noqa: E402
from resin_models_cuda.qwen4.packing import PackedRows  # noqa: E402


def cuda_time_ms(fn, warmup=3, reps=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        s[i].record()
        fn()
        e[i].record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) for a, b in zip(s, e))
    return ts[len(ts) // 2]


def bench_qsa_shape(n, ctx, overlap="realistic", run_ref=True):
    args = qin.make(42, n, ctx, overlap=overlap, device="cuda")
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer = args
    nb, rotary = block_cos.shape
    top = min(qf.TOP_BLOCKS, nb)
    device = query.device
    kv_tok_stride = keys.stride(1)
    rows_per_unit = keys.stride(0) // kv_tok_stride

    # 1. Block keys
    k_block = torch.empty((nb, qf.IDX_DIM), dtype=torch.bfloat16, device=device)
    t_bk = cuda_time_ms(lambda: qf._block_keys_kernel[(triton.cdiv(nb, 16),)](
        index_rows, page_rows, layer * qf.PAGE, k_norm_w, block_cos, block_sin, k_block, nb, qf.EPS,
        BLOCK=4, PAGE=128, DIM=128, ROTARY=rotary, TILE=16, num_warps=4,
    ))

    # 2. Indexer score + topk
    selected = torch.empty((n, top), dtype=torch.int32, device=device)
    score_bm = 16 if n <= 128 else 32
    score_bn = 128
    score_stride = triton.cdiv(nb, 32) * 32
    max_rows_l2 = max(score_bm, ((qf.SCORE_CHUNK_MB * 1024 * 1024) // 4) // score_stride)
    q_chunk = min(n, (max_rows_l2 // score_bm) * score_bm) if n > score_bm else n
    scores_buf = torch.empty((q_chunk, score_stride), dtype=torch.float32, device=device)
    inv_sqrt = 1.0 / math.sqrt(qf.IDX_DIM)
    n_tiles_max = triton.cdiv(nb, score_bn)

    def run_score_topk():
        for q0 in range(0, n, q_chunk):
            m_cur = min(q_chunk, n - q0)
            m_blocks = triton.cdiv(m_cur, score_bm)
            num_splits = min(n_tiles_max, max(1, triton.cdiv(qf.TARGET_PROGRAMS, m_blocks)))
            qf._qsa_score_wgmma_kernel[(m_blocks, num_splits)](
                index_query, k_block, positions, scores_buf, score_stride, q0, m_cur, nb, num_splits, inv_sqrt,
                BM=score_bm, BN=score_bn, IDX_H=4, IDX_D=128, BLOCK=4, STAGES=2,
                num_warps=4 if score_bm == 16 else 8,
            )
            qf._MOD.launch_topk(
                m_cur, scores_buf.data_ptr(), positions.data_ptr(), selected.data_ptr(),
                score_stride, m_cur, q0, nb, top, 4,
            )

    t_idx = cuda_time_ms(run_score_topk)

    # 3. Direct-Unit Split-KV (when splits > 1) and Direct-Unit Fused (splits=1)
    out_direct_split = torch.empty((n, qf.HEADS * qf.HEAD_DIM), dtype=torch.bfloat16, device=device)
    split_entries, splits = qf._split_plan(n, qf.KV_HEADS, top)
    t_direct_split = None
    if splits > 1 and n <= 256:
        part_out = torch.empty((n, qf.HEADS, splits, qf.HEAD_DIM), dtype=torch.float32, device=device)
        part_lse = torch.empty((n, qf.HEADS, splits), dtype=torch.float32, device=device)
        warps, stages = (8, 1) if n <= 2 else (4, 2)

        def run_ds():
            qf._qsa_direct_split_kernel[(n, qf.KV_HEADS, splits)](
                query, keys, values, units, selected, selected.stride(0), positions, part_out, part_lse,
                layer, qf.SCALE * qf.LOG2E, query.stride(0), query.stride(1), keys.stride(0), kv_tok_stride,
                top, splits, split_entries,
                HEADS=16, KV_HEADS=2, DIM=256, BLOCK=4, PAGE=128, ENTRIES_STEP=8, QUERY_ROWS_PAD=16,
                STAGES=stages, num_warps=warps,
            )
            qf._qsa_direct_merge_kernel[(n * 16, 256 // 32)](
                part_out, part_lse, gate, out_direct_split, gate.stride(0), gate.stride(1), out_direct_split.stride(0),
                splits, HEADS=16, DIM=256, SPLITS_POW2=triton.next_power_of_2(splits), SLICE=32, num_warps=2,
            )

        t_direct_split = round(cuda_time_ms(run_ds), 4)

    out_direct_fused = torch.empty((n, qf.HEADS * qf.HEAD_DIM), dtype=torch.bfloat16, device=device)
    t_direct_fused = None
    if n <= 4096:
        t_direct_fused = round(cuda_time_ms(lambda: qf._qsa_direct_fused_kernel[(n, 2)](
            query, gate, keys, values, units, selected, selected.stride(0), positions, out_direct_fused,
            layer, qf.SCALE * qf.LOG2E, query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
            out_direct_fused.stride(0), keys.stride(0), kv_tok_stride, top,
            HEADS=16, KV_HEADS=2, DIM=256, BLOCK=4, PAGE=128, ENTRIES_STEP=8, QUERY_ROWS_PAD=16,
            STAGES=2, num_warps=4,
        )), 4)

    # 4. BQ=8 Union + WGMMA (M=64)
    out_u8 = torch.empty((n, qf.HEADS * qf.HEAD_DIM), dtype=torch.bfloat16, device=device)
    ng8 = triton.cdiv(n, 8)
    max_u8 = min(nb, 8 * top)
    ukv8 = torch.empty((ng8, max_u8), dtype=torch.int32, device=device)
    um8 = torch.empty((ng8, max_u8), dtype=torch.uint8, device=device)
    uc8 = torch.empty((ng8,), dtype=torch.int32, device=device)
    stripe8 = min(max(triton.cdiv(nb, 128) * 128, 128), 65536)

    def run_u8():
        qf._MOD.launch_union(
            8, ng8, selected.data_ptr(), positions.data_ptr(), units.data_ptr(),
            ukv8.data_ptr(), um8.data_ptr(), uc8.data_ptr(),
            n, nb, top, max_u8, stripe8, layer, rows_per_unit, 4, 128,
        )
        qf._qsa_union_attn_kernel[(ng8, 2)](
            query, gate, keys, values, units, ukv8, um8, uc8, positions, out_u8,
            n, layer, max_u8, query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
            keys.stride(0), out_u8.stride(0), qf.SCALE * qf.LOG2E,
            HEADS=16, KV_HEADS=2, DIM=256, KV_TOK_STRIDE=kv_tok_stride, BLOCK=4, PAGE=128,
            BQ=8, BN_BLOCKS=16, STAGES=2, num_warps=4,
        )

    t_u8 = round(cuda_time_ms(run_u8), 4)
    mean_u8 = round(float(uc8.float().mean()), 1)

    # 5. BQ=16 Union + WGMMA (M=128)
    out_u16 = torch.empty((n, qf.HEADS * qf.HEAD_DIM), dtype=torch.bfloat16, device=device)
    ng16 = triton.cdiv(n, 16)
    max_u16 = min(nb, 16 * top)
    ukv16 = torch.empty((ng16, max_u16), dtype=torch.int32, device=device)
    um16 = torch.empty((ng16, max_u16), dtype=torch.int16, device=device)
    uc16 = torch.empty((ng16,), dtype=torch.int32, device=device)
    stripe16 = min(max(triton.cdiv(nb, 128) * 128, 128), 32768)

    def run_u16():
        qf._MOD.launch_union(
            16, ng16, selected.data_ptr(), positions.data_ptr(), units.data_ptr(),
            ukv16.data_ptr(), um16.data_ptr(), uc16.data_ptr(),
            n, nb, top, max_u16, stripe16, layer, rows_per_unit, 4, 128,
        )
        qf._qsa_union_attn_kernel[(ng16, 2)](
            query, gate, keys, values, units, ukv16, um16, uc16, positions, out_u16,
            n, layer, max_u16, query.stride(0), query.stride(1), gate.stride(0), gate.stride(1),
            keys.stride(0), out_u16.stride(0), qf.SCALE * qf.LOG2E,
            HEADS=16, KV_HEADS=2, DIM=256, KV_TOK_STRIDE=kv_tok_stride, BLOCK=4, PAGE=128,
            BQ=16, BN_BLOCKS=16, STAGES=2, num_warps=8,
        )

    t_u16 = round(cuda_time_ms(run_u16), 4)
    mean_u16 = round(float(uc16.float().mean()), 1)

    t_ref = None
    max_diff = None
    if run_ref:
        ref_out = qref.reference(*args)
        t_ref = round(cuda_time_ms(lambda: qref.reference(*args), warmup=1, reps=3), 3)
        fused_out = qf.kernel_fn(*args)
        max_diff = round(float((fused_out.float() - ref_out.float()).abs().max()), 5)

    diff_u8_u16 = round(float((out_u8.float() - out_u16.float()).abs().max()), 5)
    rec = {
        "Q": n, "ctx": ctx, "NB": nb, "overlap": overlap,
        "bk_ms": round(t_bk, 4), "idx_ms": round(t_idx, 4),
        "direct_split_ms": t_direct_split, "splits": splits,
        "direct_fused_ms": t_direct_fused,
        "u8_ms": t_u8, "mean_u8": mean_u8,
        "u16_ms": t_u16, "mean_u16": mean_u16,
        "ref_ms": t_ref, "max_diff": max_diff, "diff_u8_u16": diff_u8_u16,
    }
    print("QSA", json.dumps(rec), flush=True)
    return rec


def bench_gdn_and_qsa_gemms():
    device = "cuda"
    g = torch.Generator(device=device).manual_seed(7)
    H = 2048
    # GDN weights
    w_qkv = (torch.randn(8192, H, generator=g, device=device) * 0.02).bfloat16()
    w_z = (torch.randn(4096, H, generator=g, device=device) * 0.02).bfloat16()
    w_a = (torch.randn(32, H, generator=g, device=device) * 0.02).bfloat16()
    w_b = (torch.randn(32, H, generator=g, device=device) * 0.02).bfloat16()
    w_gdn_merged = torch.cat([w_qkv, w_z, w_a, w_b], dim=0).contiguous()
    conv = torch.nn.Conv1d(8192, 8192, 4, groups=8192, bias=False).to(device=device, dtype=torch.bfloat16)
    a_log = torch.randn(32, generator=g, device=device) * 0.1
    dt_bias = torch.ones(32, device=device, dtype=torch.bfloat16)

    # QSA weights
    w_q = (torch.randn(8192, H, generator=g, device=device) * 0.02).bfloat16()
    w_k = (torch.randn(512, H, generator=g, device=device) * 0.02).bfloat16()
    w_v = (torch.randn(512, H, generator=g, device=device) * 0.02).bfloat16()
    w_iqk = (torch.randn(640, H, generator=g, device=device) * 0.02).bfloat16()
    w_qsa_merged = torch.cat([w_q, w_k, w_v, w_iqk], dim=0).contiguous()

    gdn_rows = []
    qsa_gemm_rows = []
    for T in (64, 256, 1024, 4096, 36864):
        hidden = torch.randn(1, T, H, generator=g, device=device).bfloat16()
        # 4-row packed split to test varlen boundary handling
        spans = [(0, T // 4), (T // 4, T // 2), (T // 2, 3 * T // 4), (3 * T // 4, T)]
        packing = PackedRows(spans, device)
        init_st = torch.randn(4, 8192, 3, generator=g, device=device).bfloat16()
        layout = packing.layout(3)

        def run_gdn_unfused():
            qkv = F.linear(hidden, w_qkv)
            raw, tail = layout.causal_conv(qkv, init_st, conv)
            mixed = F.silu(raw)
            q, k, v = torch.split(mixed, [2048, 2048, 4096], dim=-1)
            z = F.linear(hidden, w_z)
            beta = F.linear(hidden, w_b).sigmoid()
            decay = -a_log.float().exp() * F.softplus(F.linear(hidden, w_a).float() + dt_bias)
            return q, k, v, z, beta, decay, tail

        def run_gdn_fused():
            proj = F.linear(hidden[0], w_gdn_merged)
            q, k, v, tail = cp.varlen_causal_conv1d_silu_qkv(
                proj, init_st, conv.weight, packing.cu_seqlens, packing.token_rows, key_dim=2048, val_dim=4096
            )
            beta, decay = cp.gdn_beta_decay(
                proj, a_log, dt_bias, a_off=8192 + 4096, b_off=8192 + 4096 + 32, num_value_heads=32
            )
            z = proj[:, 8192 : 8192 + 4096]
            return q, k, v, z, beta, decay, tail

        u_res = run_gdn_unfused()
        f_res = run_gdn_fused()
        diffs = {
            "q": round(float((u_res[0].float() - f_res[0].float()).abs().max()), 5),
            "k": round(float((u_res[1].float() - f_res[1].float()).abs().max()), 5),
            "v": round(float((u_res[2].float() - f_res[2].float()).abs().max()), 5),
            "z": round(float((u_res[3][0].float() - f_res[3].float()).abs().max()), 5),
            "beta": round(float((u_res[4].float() - f_res[4].float()).abs().max()), 5),
            "decay": round(float((u_res[5].float() - f_res[5].float()).abs().max()), 5),
            "tail": round(float((u_res[6].float() - f_res[6].float()).abs().max()), 5),
        }
        t_u = cuda_time_ms(run_gdn_unfused)
        t_f = cuda_time_ms(run_gdn_fused)
        rec = {"T": T, "unfused_ms": round(t_u, 4), "fused_ms": round(t_f, 4), "speedup": round(t_u / t_f, 2), "diffs": diffs}
        print("GDN_PRE", json.dumps(rec), flush=True)
        gdn_rows.append(rec)

        t_qu = cuda_time_ms(lambda: (
            F.linear(hidden, w_q), F.linear(hidden, w_k), F.linear(hidden, w_v), F.linear(hidden, w_iqk)
        ))
        t_qf = cuda_time_ms(lambda: F.linear(hidden, w_qsa_merged))
        qrec = {"T": T, "unfused_ms": round(t_qu, 4), "fused_ms": round(t_qf, 4), "speedup": round(t_qu / t_qf, 2)}
        print("QSA_GEMM", json.dumps(qrec), flush=True)
        qsa_gemm_rows.append(qrec)

    return gdn_rows, qsa_gemm_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    qsa_rows = []
    # Sweep Q in {16, 64, 128, 256, 512, 1024, 2048, 4096} across ctx in {4K, 16K, 36K} + 36K cold prefill + 100K ctx
    for q, ctx, ref in (
        (64, 4096, True),
        (64, 16384, True),
        (64, 36864, True),
        (128, 16384, False),
        (256, 4096, True),
        (256, 16384, True),
        (256, 36864, True),
        (512, 16384, False),
        (512, 36864, False),
        (1024, 4096, True),
        (1024, 16384, True),
        (1024, 36864, True),
        (2048, 36864, False),
        (4096, 4096, True),
        (4096, 16384, True),
        (4096, 36864, True),
        (34813, 2051, True),
        (64, 100000, False),
        (256, 100000, False),
        (1024, 100000, False),
    ):
        qsa_rows.append(bench_qsa_shape(q, ctx, overlap="realistic", run_ref=ref))
    # Also test low overlap at Q=256, 512, 1024
    for q in (256, 512, 1024):
        qsa_rows.append(bench_qsa_shape(q, 16384, overlap="low", run_ref=False))

    gdn_rows, qsa_gemm_rows = bench_gdn_and_qsa_gemms()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 2),
        "qsa": qsa_rows,
        "gdn_pre": gdn_rows,
        "qsa_gemm": qsa_gemm_rows,
    }, indent=1))


if __name__ == "__main__":
    main()
