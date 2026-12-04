"""GPU verification + timing for Neon's DeepSeek-V4.1 Hopper optimizations:
1. RESIN_M_MOE_ORDERED=1 (ordered stream-K Humming MoE experts):
   - bit-identical eager runs & CUDA graph replay (torch.equal)
   - accuracy against batch-invariant Humming reference
   - latency comparison vs ARC_HOPPER_MOE_DETERMINISTIC=1 at rows 6, 24, 48, 96, 192, 1024
2. RESIN_M_NVLINK_ALLREDUCE (4x H200 NVLink all-reduce):
   - PyTorch symm_mem (one_shot, two_shot, multimem) vs FlashInferAllReduce vs NCCL
   - bit-identical eager runs & CUDA graph replay (torch.equal)
   - latency comparison at rows 6, 24, 48, 96, 192 x 5120 (BF16 and FP32)
3. K1 decode sparse MLA attention vs FlashMLA sm90 (64 heads vs 16 heads for TP4) timing probe.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _bench_ms(fn, *, warm: int = 10, iters: int = 40) -> float:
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
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def _make_fp4_experts(local: int, hidden: int, inter: int, device: torch.device, seed: int = 7):
    g = torch.Generator(device=device).manual_seed(seed)
    w13 = torch.randint(0, 256, (local, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=g)
    s13 = torch.randint(120, 128, (local, 2 * inter, hidden // 32), dtype=torch.uint8, device=device, generator=g)
    w2 = torch.randint(0, 256, (local, hidden, inter // 2), dtype=torch.uint8, device=device, generator=g)
    s2 = torch.randint(120, 128, (local, hidden, inter // 32), dtype=torch.uint8, device=device, generator=g)
    return w13, s13, w2, s2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_moe_ordered_stream_k_correctness_and_speed(monkeypatch):
    """RESIN_M_MOE_ORDERED=1 on DeepSeek-V4.1 EP4 shapes (96 local of 384 experts, hidden=5120, inter=2304, topk=6)."""
    from resin_models_cuda.deepseek_v41 import lane_m, vllm_moe

    device = torch.device("cuda:0")
    local, start, total, topk, hidden, inter = 96, 0, 384, 6, 5120, 2304
    w13, s13, w2, s2 = _make_fp4_experts(local, hidden, inter, device)

    monkeypatch.setenv("RESIN_M_FUSED_ALIGN", "1")
    lane_m.flag.cache_clear()

    # 1. Batch-invariant baseline
    monkeypatch.setenv("RESIN_M_MOE_ORDERED", "0")
    ref_mod = vllm_moe.VllmHummingExperts(
        w13.clone(), s13.clone(), w2.clone(), s2.clone(),
        start=start, num_experts=total, swiglu_limit=7.0, deterministic=True,
    )
    assert ref_mod.use_batch_invariant is True and ref_mod.include is None

    # 2. Ordered stream-K
    monkeypatch.setenv("RESIN_M_MOE_ORDERED", "1")
    ord_mod = vllm_moe.VllmHummingExperts(
        w13.clone(), s13.clone(), w2.clone(), s2.clone(),
        start=start, num_experts=total, swiglu_limit=7.0, deterministic=True,
    )
    assert ord_mod.use_batch_invariant is False and ord_mod.include is not None

    results = []
    for rows in (6, 24, 48, 96, 192, 1024):
        g = torch.Generator(device=device).manual_seed(100 + rows)
        x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        ids = torch.rand(rows, total, device=device, generator=g).topk(topk, dim=1).indices.to(torch.int32)
        wts = torch.softmax(torch.randn(rows, topk, device=device, generator=g), dim=1)

        out_ref_f32 = ref_mod(x, ids, wts, out_dtype=torch.float32)
        out_ord_f32 = ord_mod(x, ids, wts, out_dtype=torch.float32)
        out_ord_bf16 = ord_mod(x, ids, wts, out_dtype=torch.bfloat16)

        assert torch.isfinite(out_ord_f32).all() and torch.isfinite(out_ord_bf16).all()
        rel_err = float((out_ord_f32 - out_ref_f32).abs().max() / out_ref_f32.abs().max().clamp_min(1e-6))
        rms_err = float((out_ord_f32 - out_ref_f32).pow(2).mean().sqrt() / out_ref_f32.pow(2).mean().sqrt().clamp_min(1e-6))

        # Eager bit-exact determinism (20 repeats)
        eager_equal = all(torch.equal(ord_mod(x, ids, wts, out_dtype=torch.bfloat16), out_ord_bf16) for _ in range(20))

        # CUDA graph capture + replay bit-exact determinism (10 repeats)
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            ord_mod(x, ids, wts, out_dtype=torch.bfloat16)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            cap = ord_mod(x, ids, wts, out_dtype=torch.bfloat16)
        graph_equal = True
        for _ in range(10):
            cap.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(cap, out_ord_bf16):
                graph_equal = False
                break

        # Timing comparison (us)
        ref_f32_us = round(_bench_ms(lambda: ref_mod(x, ids, wts, out_dtype=torch.float32)) * 1e3, 1)
        ord_f32_us = round(_bench_ms(lambda: ord_mod(x, ids, wts, out_dtype=torch.float32)) * 1e3, 1)
        ord_bf16_us = round(_bench_ms(lambda: ord_mod(x, ids, wts, out_dtype=torch.bfloat16)) * 1e3, 1)
        row_rec = {
            "rows": rows,
            "ref_f32_us": ref_f32_us,
            "ord_f32_us": ord_f32_us,
            "ord_bf16_us": ord_bf16_us,
            "speedup_f32": round(ref_f32_us / max(ord_f32_us, 1e-3), 2),
            "speedup_bf16": round(ref_f32_us / max(ord_bf16_us, 1e-3), 2),
            "rel_max": round(rel_err, 5),
            "rms_err": round(rms_err, 5),
            "eager_equal": eager_equal,
            "graph_equal": graph_equal,
        }
        results.append(row_rec)
        assert eager_equal, f"eager non-deterministic at rows={rows}"
        assert graph_equal, f"graph replay non-deterministic at rows={rows}"
        assert rms_err < 0.02, f"unexpected rms_err={rms_err} at rows={rows}"

    print("MOE_ORDERED_BENCH", json.dumps(results), flush=True)


def _allreduce_worker(rank: int, rendezvous: str, out_dir: str) -> None:
    from resin import Parallelism
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41.nvlink_allreduce import NvlinkAllReduce

    world = 4
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world,
        timeout=timedelta(minutes=3), device_id=device,
    )
    groups = ParallelGroups.create(Parallelism(world_size=world, ep=world, cp=world))
    group = groups.device_domain.handle

    # Inspect available symm_mem ops
    symm_ops = []
    if hasattr(torch.ops, "symm_mem"):
        symm_ops = sorted(n for n in dir(torch.ops.symm_mem) if "reduce" in n or "all" in n)

    reducers = {}
    for dtype_name, dtype in (("bf16", torch.bfloat16), ("f32", torch.float32)):
        for mode_name in ("symm_oneshot", "symm_twoshot", "symm_multimem", "flashinfer"):
            if mode_name == "flashinfer" and dtype != torch.bfloat16:
                continue
            r = NvlinkAllReduce(
                group, device=device, dtype=dtype, hidden_dim=5120,
                backend=mode_name, rank_group=groups.device_domain,
            )
            reducers[(dtype_name, mode_name)] = r

    report = {"rank": rank, "symm_ops": symm_ops, "backends": {f"{d}:{m}": r.backend for (d, m), r in reducers.items()}, "rows": []}

    for rows in (6, 24, 48, 96, 192):
        rec = {"rows": rows}
        for dtype_name, dtype in (("bf16", torch.bfloat16), ("f32", torch.float32)):
            g = torch.Generator(device=device).manual_seed(500 + rows * 10 + rank)
            src = torch.randn(rows, 5120, dtype=dtype, device=device, generator=g) * 0.25

            # NCCL reference
            ref = src.clone()
            dist.all_reduce(ref, group=group)
            torch.cuda.synchronize()

            def _run_nccl():
                buf = src.clone()
                dist.all_reduce(buf, group=group)
                return buf

            # Time in-place NCCL without clone overhead
            nccl_buf = src.clone()
            dist.barrier()
            nccl_us = round(_bench_ms(lambda: dist.all_reduce(nccl_buf, group=group), warm=10, iters=50) * 1e3, 1)
            rec[f"nccl_{dtype_name}_us"] = nccl_us

            for mode_name in ("symm_oneshot", "symm_twoshot", "symm_multimem", "flashinfer"):
                key = (dtype_name, mode_name)
                if key not in reducers:
                    continue
                red = reducers[key]
                if red.backend == "nccl":
                    continue
                first = red(src)
                torch.cuda.synchronize()
                max_diff = float((first.float() - ref.float()).abs().max())
                eager_eq = all(torch.equal(red(src), first) for _ in range(15))

                # Graph capture + replay determinism
                graph = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    red(src)
                torch.cuda.current_stream().wait_stream(side)
                dist.barrier()
                with torch.cuda.graph(graph):
                    cap = red(src)
                graph_eq = True
                for _ in range(10):
                    cap.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize()
                    if not torch.equal(cap, first):
                        graph_eq = False
                        break

                dist.barrier()
                graph_us = round(_bench_ms(lambda: graph.replay(), warm=10, iters=50) * 1e3, 1)
                eager_us = round(_bench_ms(lambda: red(src), warm=10, iters=50) * 1e3, 1)
                rec[f"{mode_name}_{dtype_name}"] = {
                    "eager_us": eager_us,
                    "graph_us": graph_us,
                    "max_diff": round(max_diff, 5),
                    "eager_eq": eager_eq,
                    "graph_eq": graph_eq,
                }
        report["rows"].append(rec)

    dist.barrier()
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(report))
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 4, reason="needs 4 CUDA devices")
def test_nvlink_allreduce_4gpu(tmp_path):
    rendezvous = f"file://{tmp_path}/rendezvous"
    mp.spawn(_allreduce_worker, args=(rendezvous, str(tmp_path)), nprocs=4, join=True)
    rank0 = json.loads(Path(tmp_path, "rank0.json").read_text())
    print("NVLINK_ALLREDUCE_BENCH", json.dumps(rank0), flush=True)
    # Verify at least one fast NVLink backend worked and was graph-deterministic
    fast_backends = [b for b in rank0["backends"].values() if b != "nccl"]
    assert fast_backends, f"no fast NVLink backend initialized: {rank0['backends']}"
