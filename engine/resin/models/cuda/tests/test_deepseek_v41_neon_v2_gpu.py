"""Neon Phase 2 v2 GPU verification & A/B microbenchmarks (4x H200).

Verifies correctness, CUDA-graph bit-exact determinism, and measures exact timings for:
1. _hc_transition_a_large (M >= 512) & BLOCK_R=32 (64 <= M < 512) vs original tiled HC
2. Deterministic moe_align_block_size (_align_small tl.sort + large torch.sort) + RESIN_M_MOE_ORDERED=1
   under pathological identical routing (32 identical decode sequences & 4096 identical prefill tokens)
3. prefill_select 256-col padded DeepSelect at keys=52048 (% 256 != 0) vs torch.topk
4. shared_k_logits (wave-quantized splits + hoisted lens) vs DeepGEMM decode_scores at b1..b16 @100k (H=32)
5. HummingDense on wq_a+wkv (1792x5120) and shared.w13 (1152x5120) vs Fp8Block32Gemm at M=6..4096
6. Prefill attention A/B: vllm_sparse_prefill (H=16 padded to 64) vs k1_sparse_mla (H=16 native) at M=4096 & 140
7. EngramRuntime async side-stream prefetch inside CUDA graph capture & replay
8. 4x H200 all-reduce benchmark (FlashInfer MNNVL 48MB vs symm_twoshot 48MB vs NCCL) at M=6..4096
"""

from __future__ import annotations

import json
import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _bench_us(fn, *, warm: int = 8, iters: int = 25) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_1_hc_transition_large_correctness_and_speed(monkeypatch):
    from resin_models_cuda.deepseek_v41 import lane_m

    device = torch.device("cuda:0")
    dim, hc, nmix = 5120, 4, 24
    g = torch.Generator(device=device).manual_seed(42)
    fn = torch.randn(nmix, hc * dim, dtype=torch.float32, device=device, generator=g) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.randn(nmix, dtype=torch.float32, device=device, generator=g) * 0.1
    norm_w = torch.ones(dim, dtype=torch.bfloat16, device=device)

    monkeypatch.setenv("RESIN_M_HC_TF32", "1")
    report = []
    for rows in (6, 96, 140, 2048, 4096):
        out = torch.randn(rows, dim, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        res = torch.randn(rows, hc, dim, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        post = torch.rand(rows, hc, dtype=torch.float32, device=device, generator=g)
        comb = torch.softmax(torch.randn(rows, hc, hc, dtype=torch.float32, device=device, generator=g), dim=-1)
        pre = torch.rand(rows, hc, dtype=torch.float32, device=device, generator=g)

        monkeypatch.setenv("RESIN_M_HC_LARGE", "0")
        v0, r0, pr0, po0, co0 = lane_m.hc_transition(
            out, res, post, comb, pre, fn, scale, base, norm_w, norm_eps=1e-6, hc_eps=1e-6, iters=20
        )
        t_old = _bench_us(lambda: lane_m.hc_transition(
            out, res, post, comb, pre, fn, scale, base, norm_w, norm_eps=1e-6, hc_eps=1e-6, iters=20
        ))

        monkeypatch.setenv("RESIN_M_HC_LARGE", "1")
        v1, r1, pr1, po1, co1 = lane_m.hc_transition(
            out, res, post, comb, pre, fn, scale, base, norm_w, norm_eps=1e-6, hc_eps=1e-6, iters=20
        )
        t_new = _bench_us(lambda: lane_m.hc_transition(
            out, res, post, comb, pre, fn, scale, base, norm_w, norm_eps=1e-6, hc_eps=1e-6, iters=20
        ))

        r_diff = (r0.float() - r1.float()).abs().max().item()
        v_diff = (v0.float() - v1.float()).abs().max().item()
        pr_diff = (pr0 - pr1).abs().max().item()
        po_diff = (po0 - po1).abs().max().item()
        co_diff = (co0 - co1).abs().max().item()
        assert r_diff <= 0.02 and v_diff <= 0.04 and max(pr_diff, po_diff, co_diff) <= 1e-3, (rows, r_diff, v_diff, pr_diff, po_diff, co_diff)
        report.append({
            "rows": rows, "old_us": t_old, "new_us": t_new,
            "speedup": round(t_old / max(t_new, 0.1), 2),
            "r_diff": round(r_diff, 5), "v_diff": round(v_diff, 5), "mix_diff": round(max(pr_diff, po_diff, co_diff), 6),
        })
    print("\n[V2_HC]", json.dumps(report))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_2_deterministic_align_and_ordered_moe_identical_routing(monkeypatch):
    from resin_models_cuda.deepseek_v41 import lane_m, vllm_moe

    device = torch.device("cuda:0")
    local, start, total, topk, hidden, inter = 64, 0, 256, 6, 5120, 2304
    g = torch.Generator(device=device).manual_seed(11)
    w13 = torch.randint(0, 256, (local, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=g)
    s13 = torch.randint(120, 128, (local, 2 * inter, hidden // 32), dtype=torch.uint8, device=device, generator=g)
    w2 = torch.randint(0, 256, (local, hidden, inter // 2), dtype=torch.uint8, device=device, generator=g)
    s2 = torch.randint(120, 128, (local, hidden, inter // 32), dtype=torch.uint8, device=device, generator=g)

    monkeypatch.setenv("RESIN_M_FUSED_ALIGN", "1")
    lane_m.flag.cache_clear()

    monkeypatch.setenv("RESIN_M_MOE_ORDERED", "0")
    ref_mod = vllm_moe.VllmHummingExperts(
        w13.clone(), s13.clone(), w2.clone(), s2.clone(),
        start=start, num_experts=total, swiglu_limit=7.0, deterministic=True,
    )
    monkeypatch.setenv("RESIN_M_MOE_ORDERED", "1")
    ord_mod = vllm_moe.VllmHummingExperts(
        w13.clone(), s13.clone(), w2.clone(), s2.clone(),
        start=start, num_experts=total, swiglu_limit=7.0, deterministic=True,
    )

    # Pathological capture cases: 192 identical rows (batch=32 * next_n=6 -> 1152 routes in _align_small)
    # and 4096 identical rows (24576 routes in torch.sort large path), all hitting the same 6 local experts!
    for rows in (192, 4096):
        x0 = torch.randn(1, hidden, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        x = x0.expand(rows, hidden).contiguous()
        ids = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device=device).expand(rows, topk).contiguous()
        wts = torch.full((rows, topk), 1.0 / topk, dtype=torch.float32, device=device)

        # Verify bit-exact identical sorted_ids across 5 calls
        p0 = ord_mod.plan(ids)
        for _ in range(5):
            p1 = ord_mod.plan(ids)
            assert torch.equal(p0.w13[0], p1.w13[0]), f"sorted_ids non-deterministic at rows={rows}"
            assert torch.equal(p0.w13[1], p1.w13[1])

        # Verify CUDA graph replay == eager bit-for-bit!
        with torch.inference_mode():
            eager1 = ord_mod(x, ids, wts, out_dtype=torch.bfloat16)
            eager2 = ord_mod(x, ids, wts, out_dtype=torch.bfloat16)
            assert torch.equal(eager1, eager2), f"eager mismatch at rows={rows}"

            gx, gids, gwts = x.clone(), ids.clone(), wts.clone()
            # Warmup before capture
            _ = ord_mod(gx, gids, gwts, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gout = ord_mod(gx, gids, gwts, out_dtype=torch.bfloat16)
            for rep in range(5):
                gout.zero_()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(eager1, gout), f"graph replay {rep} != eager at rows={rows}"

    # Benchmark uniform routing at decode & prefill shapes
    bench = []
    for rows in (6, 24, 48, 96, 140, 4096):
        x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        ids = torch.rand(rows, total, device=device, generator=g).topk(topk, dim=1).indices.to(torch.int32)
        wts = torch.softmax(torch.randn(rows, topk, device=device, generator=g), dim=1)
        t_bi = _bench_us(lambda: ref_mod(x, ids, wts, out_dtype=torch.bfloat16), warm=5, iters=15)
        t_ord = _bench_us(lambda: ord_mod(x, ids, wts, out_dtype=torch.bfloat16), warm=5, iters=15)
        bench.append({"rows": rows, "bi_us": t_bi, "ord_us": t_ord, "speedup": round(t_bi / max(t_ord, 0.1), 2)})
    print("\n[V2_MOE]", json.dumps(bench))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_3_prefill_select_deepselect_padded():
    import deep_gemm
    from resin_models_cuda.deepseek_v41 import hopper, vllm_indexer

    device = torch.device("cuda:0")
    rows, heads, dim, keys, topk = 1024, 32, 128, 52048, 2048
    g = torch.Generator(device=device).manual_seed(21)
    q = (torch.randn(rows, heads, dim, device=device, generator=g) * 0.5).clamp(-4, 4).to(torch.float8_e4m3fn)
    w = torch.rand(rows, heads, dtype=torch.float32, device=device, generator=g) * 0.2
    k = (torch.randn(keys, dim, device=device, generator=g) * 0.5).clamp(-4, 4).to(torch.float8_e4m3fn)
    ks = torch.rand(keys, dtype=torch.float32, device=device, generator=g) * 0.5 + 0.1
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    lengths = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32, device=device)

    # New padded DeepSelect path
    sel_new = vllm_indexer.prefill_select(q, w, k, ks, starts, lengths, keys, topk)
    assert sel_new.shape == (rows, topk)

    # Compare vs unpadded torch.topk reference
    logits_ref = deep_gemm.fp8_fp4_mqa_logits((q, None), (k, ks), w, starts, starts + lengths, keys)
    sel_ref = hopper.topk_indices_torch(logits_ref, topk, lengths)

    # Set equality per row (ignoring ties)
    same = 0
    for r in range(min(32, rows)):
        s_new = set(sel_new[r].tolist())
        s_ref = set(sel_ref[r].tolist())
        same += len(s_new & s_ref) / topk
    overlap = same / min(32, rows)
    assert overlap > 0.999, f"DeepSelect padded overlap too low: {overlap}"

    t_old = _bench_us(lambda: hopper.topk_indices_torch(
        deep_gemm.fp8_fp4_mqa_logits((q, None), (k, ks), w, starts, starts + lengths, keys), topk, lengths
    ), warm=3, iters=10)
    t_new = _bench_us(lambda: vllm_indexer.prefill_select(q, w, k, ks, starts, lengths, keys, topk), warm=3, iters=10)
    print("\n[V2_PREFILL_INDEX]", json.dumps({"keys": keys, "rows": rows, "overlap": round(overlap, 5), "old_us": t_old, "new_us": t_new, "speedup": round(t_old / max(t_new, 0.1), 2)}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_4_shared_k_logits_vs_deepgemm():
    import deep_gemm
    from resin_models_cuda.deepseek_v41 import cache as ds_cache, shared_k_logits, vllm_indexer

    device = torch.device("cuda:0")
    heads, dim, next_n = 32, 128, 6
    seq_len = 50_000  # 100k context @ ratio=2
    width = 50_176  # multiple of 256
    blocks_per_seq = (seq_len + 63) // 64
    max_seqs = 16
    total_blocks = max_seqs * blocks_per_seq + 8
    g = torch.Generator(device=device).manual_seed(31)
    raw = torch.randint(0, 120, (total_blocks, ds_cache.FP8_INDEX_BLOCK_BYTES), dtype=torch.uint8, device=device, generator=g)
    # Set valid FP32 scales (all 0.5f) in the scale tail of each block
    raw.view(torch.float32)[:, (64 * 128) // 4:].fill_(0.5)
    # DeepGEMM fp8_fp4_paged_mqa_logits expects 4D [blocks, 64, 1, 132] uint8 (64*128 fp8 + 64*4 fp32 scales)
    blocks_4d = raw.view(total_blocks, 64, 1, ds_cache.FP8_INDEX_BLOCK_BYTES // 64)

    report = []
    for seqs in (1, 2, 4, 8, 16):
        rows = seqs * next_n
        q = (torch.randn(rows, heads, dim, device=device, generator=g) * 0.5).clamp(-4, 4).to(torch.float8_e4m3fn)
        w = torch.rand(rows, heads, dtype=torch.float32, device=device, generator=g) * 0.2
        lengths = torch.full((rows,), seq_len, dtype=torch.int32, device=device)
        table = torch.arange(seqs * blocks_per_seq, dtype=torch.int32, device=device).view(seqs, blocks_per_seq)
        table = table.repeat_interleave(next_n, dim=0).contiguous()
        sched = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], 64, deep_gemm.get_num_sms())

        out_dg = vllm_indexer.decode_scores(q, w, blocks_4d, table, lengths, sched, width)
        out_sk = shared_k_logits.shared_k_scores(q, w, blocks_4d, table, lengths, width, next_n)
        max_diff = (out_dg[:, :seq_len] - out_sk[:, :seq_len]).abs().max().item()
        assert max_diff < 0.25, f"max_diff={max_diff}"

        t_dg = _bench_us(lambda: vllm_indexer.decode_scores(q, w, blocks_4d, table, lengths, sched, width), warm=5, iters=15)
        t_sk = _bench_us(lambda: shared_k_logits.shared_k_scores(q, w, blocks_4d, table, lengths, width, next_n), warm=5, iters=15)
        entry = {
            "seqs": seqs, "rows": rows, "splits": shared_k_logits.splits(seqs, 132),
            "dg_us": t_dg, "sk_us": t_sk, "winner": "sk" if t_sk < t_dg else "dg",
            "max_diff": round(max_diff, 5),
        }
        if seqs == 16:
            # Sweep splits & warps/stages at b16
            flat = torch.as_strided(blocks_4d, (blocks_4d.shape[0] * ds_cache.FP8_INDEX_BLOCK_BYTES,), (1,), blocks_4d.storage_offset())
            out_tmp = torch.empty(rows, width, dtype=torch.float32, device=device)
            g0, g1, g2 = shared_k_logits.row_groups(next_n)
            sweep = {}
            for sp in (8, 16, 17):
                for nw, ns in ((4, 2), (4, 3), (8, 2), (8, 3)):
                    t = _bench_us(lambda sp=sp, nw=nw, ns=ns: shared_k_logits._shared_k_logits_kernel[(seqs, sp)](
                        q, w, flat.view(torch.float8_e4m3fn), flat.view(torch.float32), table, table.stride(0),
                        lengths, out_tmp, out_tmp.stride(0), NEXT_N=next_n, NEXT_P2=8, HEADS=heads, DIM=dim,
                        BLOCK=64, BLOCK_BYTES=ds_cache.FP8_INDEX_BLOCK_BYTES, G0=g0, G1=g1, G2=g2,
                        num_warps=nw, num_stages=ns,
                    ), warm=3, iters=10)
                    sweep[f"sp{sp}_w{nw}_s{ns}"] = t
            entry["b16_sweep"] = sweep
        report.append(entry)
    print("\n[V2_INDEX_DECODE]", json.dumps(report))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_5_humming_dense_min_nk(monkeypatch):
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(51)
    monkeypatch.setenv("RESIN_M_FP8_HUMMING", "1")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_INVARIANT", "0")
    monkeypatch.setenv("RESIN_M_FP8_HUMMING_ORDERED", "1")
    lane_m.flag.cache_clear()

    report = []
    for name, n, k in (("wq_a+wkv", 1792, 5120), ("shared.w13", 1152, 5120)):
        w = (torch.randn(n, k, device=device, generator=g) * 0.5).clamp(-4, 4).to(torch.float8_e4m3fn)
        s = torch.randint(122, 128, ((n + 31) // 32, k // 32), dtype=torch.uint8, device=device, generator=g).view(torch.float8_e8m0fnu)

        monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "20000000")
        g_b32 = Fp8Block32Gemm(w.clone(), s.clone())
        assert g_b32.humming is None

        monkeypatch.setenv("RESIN_M_FP8_HUMMING_MIN_NK", "5000000")
        g_hum = Fp8Block32Gemm(w.clone(), s.clone())
        assert g_hum.humming is not None

        for rows in (6, 24, 48, 96, 4096):
            x = torch.randn(rows, k, dtype=torch.bfloat16, device=device, generator=g) * 0.2
            monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "0")
            lane_m.flag.cache_clear()
            t_b32 = _bench_us(lambda: g_b32(x), warm=5, iters=15)
            monkeypatch.setenv("RESIN_M_FP8_MANY_ROWS", "1")
            lane_m.flag.cache_clear()
            t_many = _bench_us(lambda: g_b32(x), warm=5, iters=15)
            t_hum = _bench_us(lambda: g_hum(x), warm=5, iters=15)
            report.append({"proj": name, "rows": rows, "b32_us": t_b32, "many_us": t_many, "hum_us": t_hum})
    print("\n[V2_DENSE_HUMMING]", json.dumps(report))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_6_prefill_attention_vllm_vs_k1():
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla, vllm_sparse_prefill

    device = torch.device("cuda:0")
    heads, dim, win = 16, 512, 128
    g = torch.Generator(device=device).manual_seed(61)
    cos_sin = torch.zeros(131072, 64, dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0
    sink = torch.zeros(heads, dtype=torch.float32, device=device)
    scale = dim ** -0.5

    # Build small realistic FP8 window cache (64 pages x 128 tokens) & FP4 compressed cache (512 pages x 64 tokens)
    win_pages = 64
    win_cache = torch.randint(0, 100, (win_pages, 128, 1, 528), dtype=torch.uint8, device=device, generator=g)
    win_cache[..., 512:].fill_(126)
    comp_pages = 512
    comp_cache = torch.randint(0, 100, (comp_pages, 64, 1, 288), dtype=torch.uint8, device=device, generator=g)
    comp_cache[..., 256:].fill_(56)

    report = []
    for rows, topk in ((4096, 0), (4096, 2048), (140, 2048)):
        seq_len = 4096 + rows if topk == 0 else 32768
        gather_len = rows + win - 1
        q = torch.randn(rows, heads, dim, dtype=torch.bfloat16, device=device, generator=g) * 0.1
        pos = torch.arange(seq_len - rows, seq_len, dtype=torch.int32, device=device)
        win_table = torch.arange(seq_len // 128, dtype=torch.int32, device=device).remainder(win_pages)[None].contiguous()
        comp_len = seq_len // 2 if topk else 0
        comp_table = torch.arange(comp_len // 64, dtype=torch.int32, device=device).remainder(comp_pages)[None].contiguous() if topk else None
        topk_idx = torch.randint(0, max(1, comp_len), (rows, topk), dtype=torch.int32, device=device, generator=g) if topk else None

        # K1 native rows
        w_rows = (pos[:, None] - torch.arange(win - 1, -1, -1, dtype=torch.int32, device=device)[None]).clamp(min=0).remainder(win_pages * 128)
        e_rows = topk_idx.remainder(comp_pages * 64) if topk else w_rows[:, :0]

        t_vllm = _bench_us(lambda: vllm_sparse_prefill.sparse_prefill_attention(
            q, pos, cos_sin, sink, scale,
            window_cache=win_cache, window_table=win_table, seq_len=seq_len, gather_len=gather_len,
            window_size=win, compressed_cache=comp_cache if topk else None, compressed_table=comp_table,
            compressed_len=comp_len, ratio=2 if topk else 0, topk_indices=topk_idx,
        ), warm=4, iters=12)

        t_k1 = _bench_us(lambda: k1_sparse_mla.kernel_fn(
            q, pos, cos_sin, win_cache, w_rows, comp_cache if topk else win_cache, e_rows, sink, scale
        ), warm=4, iters=12)
        report.append({"rows": rows, "topk": topk, "vllm_us": t_vllm, "k1_us": t_k1, "winner": "k1" if t_k1 < t_vllm else "vllm"})
    print("\n[V2_PREFILL_ATTN]", json.dumps(report))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_7_engram_prefetch_cuda_graph():
    from resin_models_cuda.deepseek_v41.engram import EngramRuntime

    device = torch.device("cuda:0")
    dim = 160
    g = torch.Generator(device=device).manual_seed(71)

    class _FakeEmbed:
        lookup = None
        def __init__(self):
            self.weight = (torch.randn(1024, dim, device=device, generator=g) * 0.5).clamp(-4, 4).to(torch.float8_e4m3fn)
            self.scale = torch.full((1024, dim // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        def local(self, indices):
            from resin_models_cuda.deepseek_v41.embedding_cuda import fp8_embedding
            return fp8_embedding(indices, self.weight, self.scale, 0, 1024)

    class _FakeLayer:
        def __init__(self, idx):
            self.layer_hash_index = idx
            self.hash_columns = 16
            self.embed = _FakeEmbed()

    rt = EngramRuntime({1: _FakeLayer(0), 15: _FakeLayer(1)}, overlap=True)
    hashes = torch.randint(0, 1024, (1, 96, 2, 16), dtype=torch.int64, device=device, generator=g)

    with torch.inference_mode():
        hooks = rt.fetch(hashes)
        ref1 = hooks[1]() + hooks[15]()
        torch.cuda.synchronize()

        gh = hashes.clone()
        # Warmup before graph capture
        h_w = rt.fetch(gh)
        _ = h_w[1]() + h_w[15]()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            h_g = rt.fetch(gh)
            # Simulate intervening work on main stream between layer 1 and layer 15
            a = h_g[1]()
            dummy = a * 1.0
            b = h_g[15]()
            gout = dummy + b
        for _ in range(5):
            gout.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(ref1, gout), "Engram prefetch CUDA graph replay mismatch!"
    print("\n[V2_ENGRAM_PREFETCH] PASS (bit-exact CUDA graph capture + replay)")


def _ar_worker(rank: int, world: int, port: int, out_queue):
    from resin import Parallelism
    from resin.backend.cuda.parallel import TensorParallelContext
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41 import nvlink_allreduce

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(seconds=120), device_id=device)
    groups = ParallelGroups.create(Parallelism(world_size=world, attn_tp=world, ep=world))
    tp = TensorParallelContext.from_group(groups.attn_tp)
    pg = tp.process_group
    try:
        rows_list = [6, 96, 140, 2048, 4096]
        dim = 5120
        fi = nvlink_allreduce.NvlinkAllReduce(
            pg, device=device, dtype=torch.bfloat16, hidden_dim=dim,
            max_bytes=48 * 1024 * 1024, backend="flashinfer", rank_group=groups.attn_tp,
        )
        symm = nvlink_allreduce.NvlinkAllReduce(
            pg, device=device, dtype=torch.bfloat16, hidden_dim=dim,
            max_bytes=48 * 1024 * 1024, backend="symm_twoshot",
        )
        results = []
        for rows in rows_list:
            x = torch.full((rows, dim), float(rank + 1) * 0.25, dtype=torch.bfloat16, device=device)
            y_nccl = x.clone()
            dist.all_reduce(y_nccl, group=pg)
            y_fi = fi(x)
            y_sym = symm(x)
            fi_diff = (y_fi - y_nccl).abs().max().item()
            sym_diff = (y_sym - y_nccl).abs().max().item()
            assert fi_diff <= 1e-2 and sym_diff <= 1e-2, (rows, fi_diff, sym_diff)

            def _run_nccl():
                t = x.clone()
                dist.all_reduce(t, group=pg)
                return t

            t_nccl = _bench_us(_run_nccl, warm=5, iters=15)
            t_fi = _bench_us(lambda: fi(x), warm=5, iters=15)
            t_sym = _bench_us(lambda: symm(x), warm=5, iters=15)
            results.append({
                "rows": rows, "mb": round(rows * dim * 2 / 1e6, 2),
                "nccl_us": t_nccl, "fi_us": t_fi, "symm_us": t_sym,
                "fi_backend": fi.backend, "symm_backend": symm.backend,
                "best": min((("nccl", t_nccl), ("fi", t_fi), ("symm", t_sym)), key=lambda z: z[1])[0],
            })
        if rank == 0:
            out_queue.put(results)
    finally:
        nvlink_allreduce._CACHE.clear()
        del fi, symm
        torch.cuda.synchronize(device)
        groups.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_8_allreduce_4gpu_large_rows():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29641
    mp.spawn(_ar_worker, args=(4, port, q), nprocs=4, join=True)
    res = q.get(timeout=30)
    print("\n[V2_ALLREDUCE_4GPU]", json.dumps(res))
