"""4x H200 GPU bit-exactness & speedup tests for Neon v5 kernels:
1. Fused residual (shared expert) epilogue in _moe_fused_mul_sum_kernel (decode b1/b16 + prefill 4096 + CUDA graph).
2. TP4-sharded prefill FP8 indexer (_tp_prefill_select) bit-exactness & latency at 131k and 262k keys.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def test_1_fused_moe_residual_bit_exact():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from resin_models_cuda.deepseek_v41.vllm_moe import moe_fused_mul_sum

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    num_experts = 384
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    expert_map[:96] = torch.arange(96, dtype=torch.int32, device=device)

    for tokens, valid_n in ((6, 4), (96, 72), (4096, 4096)):
        top_k, hidden = 6, 5120
        inputs = torch.randn(tokens, top_k, hidden, dtype=torch.bfloat16, device=device) * 0.2
        weights = torch.rand(tokens, top_k, dtype=torch.float32, device=device)
        topk_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, device=device)
        shared = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.2
        vr = torch.tensor(valid_n, dtype=torch.int32, device=device)

        ref_partial = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
        moe_fused_mul_sum(inputs, weights, ref_partial, topk_ids, expert_map, num_experts, valid_rows=vr)
        ref = ref_partial + shared

        got = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
        moe_fused_mul_sum(inputs, weights, got, topk_ids, expert_map, num_experts, valid_rows=vr, residual=shared)
        assert torch.equal(got, ref), f"mismatch at tokens={tokens}, max_diff={(got.float()-ref.float()).abs().max()}"

        # Also verify CUDA graph capture & replay bit-exactness for decode shapes.
        if tokens <= 96:
            g_out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
            # Warmup before capture
            moe_fused_mul_sum(inputs, weights, g_out, topk_ids, expert_map, num_experts, valid_rows=vr, residual=shared)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                moe_fused_mul_sum(inputs, weights, g_out, topk_ids, expert_map, num_experts, valid_rows=vr, residual=shared)
            g_out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(g_out, ref), f"CUDA graph mismatch at tokens={tokens}"

    # Microbenchmark b1 (6 rows) x 43 layers
    tokens, top_k, hidden = 6, 6, 5120
    inputs = torch.randn(tokens, top_k, hidden, dtype=torch.bfloat16, device=device)
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=device)
    topk_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, device=device)
    shared = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=device)
    vr = torch.tensor(6, dtype=torch.int32, device=device)
    for _ in range(20):
        moe_fused_mul_sum(inputs, weights, out, topk_ids, expert_map, num_experts, valid_rows=vr)
        _ = out + shared
        moe_fused_mul_sum(inputs, weights, out, topk_ids, expert_map, num_experts, valid_rows=vr, residual=shared)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(430):
        moe_fused_mul_sum(inputs, weights, out, topk_ids, expert_map, num_experts, valid_rows=vr)
        _ = out + shared
    ev1.record()
    torch.cuda.synchronize()
    sep_ms = ev0.elapsed_time(ev1) / 10.0

    ev0.record()
    for _ in range(430):
        moe_fused_mul_sum(inputs, weights, out, topk_ids, expert_map, num_experts, valid_rows=vr, residual=shared)
    ev1.record()
    torch.cuda.synchronize()
    fused_ms = ev0.elapsed_time(ev1) / 10.0
    print(f"[v5_test1] b1x43 combine+add: separate={sep_ms:.3f}ms fused={fused_ms:.3f}ms saved={sep_ms - fused_ms:.3f}ms", flush=True)


def _tp4_indexer_worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        from resin_models_cuda.deepseek_v41.vllm_indexer import _tp_prefill_select, prefill_select

        tp_group = SimpleNamespace(size=world_size, local_rank=rank, handle=dist.group.WORLD)
        heads, dim, topk, cand_topk, block_size = 32, 128, 512, 2048, 8

        # 1. Exactness check on divisible (4096) and non-divisible (461) row counts, source + consumer!
        for rows, keys in ((461, 16384), (4096, 65536)):
            torch.manual_seed(1234 + rows)
            q = (torch.randn(rows, heads, dim, device=device, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
            w = torch.randn(rows, heads, device=device, dtype=torch.float32) * 0.1
            k = (torch.randn(keys, dim, device=device, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
            k_scale = torch.ones(keys, device=device, dtype=torch.float32)
            starts = torch.zeros(rows, dtype=torch.int32, device=device)
            lengths = torch.linspace(keys - rows + 1, keys, rows, device=device).int().clamp(min=1, max=keys)

            # Source layer (writes candidate_out + selected)
            ref_cand = torch.empty((rows, cand_topk), dtype=torch.int32, device=device)
            ref_sel = prefill_select(q, w, k, k_scale, starts, lengths, keys, topk, candidate_out=ref_cand, block_size=block_size)
            got_sel, got_cand = _tp_prefill_select(
                tp_group, q, w, k, k_scale, starts, lengths, keys, topk, candidate_topk=cand_topk, block_size=block_size
            )
            assert torch.equal(got_sel, ref_sel), f"rank {rank} source sel mismatch rows={rows}"
            assert got_cand is not None and torch.equal(got_cand, ref_cand), f"rank {rank} source cand mismatch rows={rows}"

            # Consumer layer (reads candidates + selects topk)
            ref_cons = prefill_select(q, w, k, k_scale, starts, lengths, keys, topk, candidates=ref_cand, block_size=block_size)
            got_cons, _ = _tp_prefill_select(
                tp_group, q, w, k, k_scale, starts, lengths, keys, topk, candidates=got_cand, block_size=block_size
            )
            assert torch.equal(got_cons, ref_cons), f"rank {rank} consumer sel mismatch rows={rows}"

        # 2. Latency benchmark at 4096 rows x 131072 keys (262k context) and 262144 keys (524k context)
        for keys in (131072, 262144):
            rows = 4096
            torch.manual_seed(99)
            q = (torch.randn(rows, heads, dim, device=device, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
            w = torch.randn(rows, heads, device=device, dtype=torch.float32) * 0.1
            k = (torch.randn(keys, dim, device=device, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
            k_scale = torch.ones(keys, device=device, dtype=torch.float32)
            starts = torch.zeros(rows, dtype=torch.int32, device=device)
            lengths = torch.full((rows,), keys, dtype=torch.int32, device=device)

            # Warmup
            _ = prefill_select(q, w, k, k_scale, starts, lengths, keys, topk, block_size=block_size)
            _ = _tp_prefill_select(tp_group, q, w, k, k_scale, starts, lengths, keys, topk, block_size=block_size)
            dist.barrier()
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(3):
                _ = prefill_select(q, w, k, k_scale, starts, lengths, keys, topk, block_size=block_size)
            torch.cuda.synchronize()
            full_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(3):
                _ = _tp_prefill_select(tp_group, q, w, k, k_scale, starts, lengths, keys, topk, block_size=block_size)
            torch.cuda.synchronize()
            tp_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

            if rank == 0:
                print(
                    f"[v5_test2] keys={keys} (ctx={keys*2}): full={full_ms:.2f}ms/layer tp4={tp_ms:.2f}ms/layer "
                    f"speedup={full_ms/max(tp_ms,0.01):.2f}x (11 layers saved={(full_ms-tp_ms)*11:.1f}ms)",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


def test_2_tp4_prefill_indexer_bit_exact_and_speed():
    if torch.cuda.device_count() < 4:
        pytest.skip("4 GPUs required")
    mp.spawn(_tp4_indexer_worker, args=(4, 29741), nprocs=4, join=True)
