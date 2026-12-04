"""The prompt chunk's MoE all-to-all, alone: is DeepSeek-V4.1-Flash's 57.7 ms of dispatch + sanitize + combine per
4,096-token chunk (rank 0, 4x H200, run 143750's kernel table at 77k) transfer, or waiting for slower ranks?

The engine's own transport (ExpertParallelDispatch at a fixed capacity -> FlashInfer's TRT-LLM moe_alltoall) at the
chunk's shape: 4 ranks, 1,024 rows each (context parallelism splits the chunk), top-6 of 384 experts drawn uniformly
(balanced), BF16 hidden of 5,120, FP32 expert partials combined; the local expert op allocates its output and does no
work, so every rank arrives at once and the time is the transport's. A second run delays rank 1 by a fixed time before
each dispatch (a sleep kernel): rank 0's dispatch + sanitize should grow by that delay if waiting is what they measure.
Per call: wall time per rank (CUDA events), and rank 0's kernel times by name (torch profiler), as in the run's table.

Prediction (before the run): transport alone 0.25-0.4 ms per full-layer call (dispatch + sanitize + combine), so 6-9
ms of a chunk's 20 full layers, and about 45 of rank 0's 57.7 ms is waiting; the delay shows up one-for-one on rank 0.
Floor: 25.9 MB of BF16 dispatch + 51.8 MB of FP32 combine per rank per call over NVLink at 450 GB/s: 0.17 ms.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
ROWS = 1024
WIDTH = 5120
TOP_K = 6
EXPERTS = 384
WARM, TIMED = 5, 20
DELAY_US = 500

pytestmark = pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < WORLD, reason=f"needs {WORLD} CUDA devices and NCCL")


def _rank(rank: int, rendezvous: str, out: str) -> None:
    from resin import Parallelism
    from resin.backend.expert_parallel import ExpertParallelDispatch
    from resin.backend.topology import ParallelGroups

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=WORLD,
                            timeout=timedelta(minutes=3), device_id=device)
    groups = ParallelGroups.create(Parallelism(world_size=WORLD, ep=WORLD, attn_dp=WORLD))

    def local(hidden, indices, weights):
        return hidden.new_empty(hidden.shape, dtype=torch.float32)  # no expert work: the transport alone

    dispatch = ExpertParallelDispatch(local, num_experts=EXPERTS, group=groups.ep)
    g = torch.Generator(device=device).manual_seed(1234 + rank)
    hidden = torch.randn(ROWS, WIDTH, device=device, generator=g).to(torch.bfloat16)
    indices = torch.rand(ROWS, EXPERTS, device=device, generator=g).topk(TOP_K, dim=1).indices.to(torch.int64)
    weights = torch.softmax(torch.randn(ROWS, TOP_K, device=device, generator=g), dim=1)
    # calibrate the sleep kernel: cycles per microsecond on this GPU
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(2_000_000)
    end.record()
    torch.cuda.synchronize()
    cycles = int(DELAY_US * 2_000_000 / (start.elapsed_time(end) * 1e3))
    result = {"rank": rank, "sleep_cycles": cycles}

    def call(delay: bool):
        if delay and rank == 1:
            torch.cuda._sleep(cycles)
        return dispatch(hidden, indices, weights)

    with dispatch.fixed_capacity(ROWS):
        for mode in ("balanced", "rank1_delayed"):
            delay = mode != "balanced"
            for _ in range(WARM):
                call(delay)
            torch.cuda.synchronize()
            times = []
            for _ in range(TIMED):
                dist.barrier()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if delay and rank == 1:
                    torch.cuda._sleep(cycles)  # the delay sits before the timed region on rank 1
                start.record()
                dispatch(hidden, indices, weights)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) * 1e3)
            times.sort()
            result[mode] = {"median_us": round(times[len(times) // 2], 1), "min_us": round(times[0], 1),
                            "max_us": round(times[-1], 1)}
            # each rank's kernels by name over a few calls, as the run's kernel table reports them (the shortest
            # dispatch over ranks is the transfer; the rest of a rank's is waiting, comm_skew's split)
            from torch.profiler import ProfilerActivity, profile

            dist.barrier()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    call(delay)
                torch.cuda.synchronize()
            kernels = {}
            for e in prof.key_averages():
                t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
                if t and e.count:
                    kernels[e.key[:90]] = round(t / 5, 1)  # us per call
            result[mode]["kernels_us_per_call"] = dict(sorted(kernels.items(), key=lambda kv: -kv[1])[:12])
    dist.barrier()
    Path(out, f"rank{rank}.json").write_text(json.dumps(result))
    dist.destroy_process_group()


def test_prompt_chunk_all_to_all_alone(tmp_path):
    rendezvous = f"file://{tmp_path}/rendezvous"
    mp.spawn(_rank, args=(rendezvous, str(tmp_path)), nprocs=WORLD, join=True)
    ranks = [json.loads(Path(tmp_path, f"rank{r}.json").read_text()) for r in range(WORLD)]
    summary = {"floor_us": 170, "delay_us": DELAY_US, "ranks": ranks}
    print("A2A_ALONE", json.dumps(summary), flush=True)
    assert all(r["balanced"]["median_us"] > 0 for r in ranks)

