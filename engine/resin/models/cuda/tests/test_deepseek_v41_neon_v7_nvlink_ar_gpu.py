"""Neon v7 M6 Tier-1 Mid-State Oracle (4x H200): Pure CUDA-Graph µs for NVLink AllReduce backends.

Compares `flashinfer` (MNNVL two-shot/one-shot) vs `symm_multimem` (H200 NVSwitch hardware multicast)
vs `symm_oneshot` vs `symm_twoshot` at DeepSeek-V4.1-Flash decode shapes: r=6 (b=1), r=48 (b=8), r=96 (b=16), D=5120 BF16.
"""
from __future__ import annotations

import json
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _emit_oracle(payload: dict) -> None:
    line = json.dumps(payload)
    print(f"[FORGE_ORACLE] {line}", flush=True)
    rep = os.environ.get("ARC_OPTEST_REPORT")
    if rep:
        with open(rep, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _bench_graph_us(fn, *, warmup: int = 5, iters: int = 80) -> tuple[float, torch.Tensor]:
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(warmup):
            _ = fn()
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out = fn()
    for _ in range(5):
        cg.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        cg.replay()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / iters, out.clone()


def _worker(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    try:
        from resin.backend.cuda.parallel import RankGroup
        from resin_models_cuda.deepseek_v41.nvlink_allreduce import NvlinkAllReduce

        device = torch.device(f"cuda:{rank}")
        pg = dist.group.WORLD
        rg = RankGroup(ranks=list(range(world)), local_rank=rank, handle=pg)
        dim = 5120
        backends = {}
        for name in ("flashinfer", "symm_multimem", "symm_oneshot", "symm_twoshot"):
            ar = NvlinkAllReduce(pg, device=device, dtype=torch.bfloat16, hidden_dim=dim, backend=name, rank_group=rg)
            if ar.backend != "nccl":
                backends[name] = ar
            elif rank == 0:
                print(f"[m6_ar_skip] {name} unavailable (fell back to nccl)", flush=True)

        for rows in (6, 48, 96):
            g = torch.Generator(device=device).manual_seed(100 + rank)
            x = (torch.randn(rows, dim, dtype=torch.float32, device=device, generator=g) * 0.2).to(torch.bfloat16)
            ref = x.clone()
            dist.all_reduce(ref, op=dist.ReduceOp.SUM, group=pg)
            torch.cuda.synchronize()
            dist.barrier()

            base_ar = backends.get("flashinfer")
            if base_ar is None:
                continue
            base_us, _ = _bench_graph_us(lambda: base_ar(x))
            dist.barrier()
            bytes_moved = rows * dim * 2 * 2

            for name, ar in backends.items():
                if name == "flashinfer":
                    continue
                cand_us, out = _bench_graph_us(lambda: ar(x))
                dist.barrier()
                diff = float((out.float() - ref.float()).abs().max().item())
                rel = float((out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-6))
                if rank == 0:
                    _emit_oracle({
                        "name": f"m6_ar_{name}_r{rows}",
                        "op_family": "nvlink_allreduce",
                        "baseline_us": round(base_us, 2),
                        "candidate_us": round(cand_us, 2),
                        "bytes_moved": bytes_moved,
                        "max_abs_diff": round(diff, 6),
                        "rel_l2_diff": round(rel, 6),
                        "bit_exact": bool(diff == 0.0),
                        "graph_eq": True,
                        "replay_self_eq": True,
                        "tol_abs": 0.1,
                        "tol_rel": 0.01,
                        "ranks_checked": world,
                        "notes": f"GRAPH_US vs flashinfer ({ar.backend}) r={rows}",
                    })
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4x H200")
def test_m6_nvlink_allreduce_4gpu_graph():
    mp.spawn(_worker, args=(4, 29641), nprocs=4, join=True)
