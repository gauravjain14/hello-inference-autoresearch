"""Hardware bring-up probe: what these GPUs deliver, measured, not read from a datasheet (docs/hardware_bringup.md).

Plain torch, no Modal: it runs on any CUDA or ROCm build of torch, and on CPU (tests). It measures
  hbm          HBM bandwidth: the faster of a device copy (bytes read + written per second) and a read-only sum
  gemm         dense GEMM throughput per dtype: bf16 (matmul), fp8 (torch._scaled_mm, e4m3) and fp4 (torch._scaled_mm on
               MXFP4: e2m1 pairs with E8M0 scales per 32 values). A dtype the device lacks is
               {"supported": false, "why": "arch"}; one this torch build cannot run is {"why": "stack"}: never a number
  allreduce    NCCL/RCCL (gloo on CPU) all-reduce and all-to-all across every GPU of the deployment, as bus bandwidth
  alltoall     in nccl-tests' convention (all-reduce algbw x 2(n-1)/n, all-to-all algbw x (n-1)/n), per message size
and the device facts (name, compute capability, SMs, memory, driver, torch and CUDA versions).

    python -m infra.hwprobe --out hwprobe.json            (every visible GPU)
    python -m infra.hwprobe --out hwprobe.json --quick    (small sizes: a smoke test)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

SCHEMA = "hwprobe/2"
# GEMM shapes measured per dtype: rows x 5120 input and 5120 output (DeepSeek's hidden size), and the expert's 2304 wide layer
SHAPES = {"rows": [1, 8, 64, 512, 4096], "widths": [[5120, 5120], [5120, 2304]]}
SHAPES_QUICK = {"rows": [1, 8], "widths": [[256, 128]]}
# Sizes and repetitions (SETTINGS) and the small set used for smoke tests and CPU (QUICK).
SETTINGS = {"hbm_bytes": 4 << 30, "gemm_n": 8192, "coll_bytes": [4 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20], "warmup": 5,
            "reps": 20}
QUICK = {"hbm_bytes": 8 << 20, "gemm_n": 256, "coll_bytes": [1 << 16, 1 << 20], "warmup": 1, "reps": 3}
# The lowest compute capability with tensor cores for a dtype (NVIDIA). Below it the dtype is "arch"-unsupported.
MIN_CC = {"bf16": (8, 0), "fp8": (8, 9), "fp4": (10, 0)}


def _sig(x: float) -> float:
    """Four significant digits: a CPU smoke test's tiny numbers stay above zero."""
    return float(f"{x:.4g}")


def _sync(dev) -> None:
    import torch
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timed(fn, dev, warmup: int, reps: int) -> list[float]:
    """Seconds per call of `fn`, `reps` times after `warmup` calls (CUDA events on a GPU, the wall clock on CPU)."""
    import torch
    for _ in range(warmup):
        fn()
    _sync(dev)
    out = []
    for _ in range(reps):
        if dev.type == "cuda":
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            out.append(a.elapsed_time(b) / 1e3)
        else:
            t0 = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t0)
    return out


def device_facts(dev) -> dict:
    import torch
    facts = {"type": dev.type, "torch": torch.__version__, "cuda": torch.version.cuda,
             "hip": getattr(torch.version, "hip", None)}
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        facts.update(name=p.name, cc=f"{p.major}.{p.minor}", sms=p.multi_processor_count,
                     mem_gb=round(p.total_memory / 1e9, 1),
                     arch=getattr(p, "gcnArchName", None) or f"sm_{p.major}{p.minor}")
        try:
            import subprocess
            facts["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                             capture_output=True, text=True, timeout=30).stdout.split("\n")[0].strip()
        except Exception:  # noqa: BLE001 - ROCm hosts have no nvidia-smi
            facts["driver"] = None
    else:
        facts.update(name=f"cpu ({os.cpu_count()} threads)", cc=None)
    return facts


def hbm(dev, nbytes: int, warmup: int, reps: int) -> dict:
    """The better of two streams over one nbytes buffer: a copy (nbytes read + nbytes written) and a read-only sum. A
    floor divides by this, so it takes the faster one: a decode step mostly reads."""
    import torch
    n = nbytes // 4
    src = torch.ones(n, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)
    copy = timed(lambda: dst.copy_(src), dev, warmup, reps)
    read = timed(lambda: src.sum(), dev, warmup, reps)
    rates = {"copy": (2 * n * 4 / min(copy), 2 * n * 4 / statistics.median(copy)),
             "read": (n * 4 / min(read), n * 4 / statistics.median(read))}
    best = max(rates, key=lambda k: rates[k][0])
    return {"tbs": _sig(rates[best][0] / 1e12), "tbs_median": _sig(rates[best][1] / 1e12), "stream": best,
            "copy_tbs": _sig(rates["copy"][0] / 1e12), "read_tbs": _sig(rates["read"][0] / 1e12), "bytes": n * 4,
            "reps": reps, "method": f"best of a device copy and a read-only sum over {n * 4} B ({best} won), best of "
                                    f"{reps}"}


def _cc(dev) -> tuple[int, int] | None:
    import torch
    return torch.cuda.get_device_capability(dev) if dev.type == "cuda" else None


def _gemm_fn(dtype: str, n: int, dev):
    """A callable doing one n x n x n GEMM in `dtype`, or raises."""
    import torch
    if dtype == "bf16":
        a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        return lambda: torch.matmul(a, b)
    one = torch.ones((), device=dev, dtype=torch.float32)
    if dtype == "fp8":
        f8 = torch.float8_e4m3fnuz if getattr(torch.version, "hip", None) else torch.float8_e4m3fn
        a = torch.randn(n, n, device=dev).to(f8)
        b = torch.randn(n, n, device=dev).to(f8).t()  # _scaled_mm takes the second operand column-major
        return lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    if dtype == "fp4":
        # MXFP4: two e2m1 values per byte, one E8M0 scale per 32 values. Every scale is 1.0 (127), so the swizzled
        # scale layout the kernel expects holds the same values in any order.
        fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
        a = torch.randint(0, 256, (n, n // 2), device=dev, dtype=torch.uint8).view(fp4)
        b = torch.randint(0, 256, (n, n // 2), device=dev, dtype=torch.uint8).view(fp4).t()
        rows, cols = -(-n // 128) * 128, -(-(n // 32) // 4) * 4
        s = torch.full((rows * cols,), 127, device=dev, dtype=torch.uint8).view(e8m0)
        return lambda: torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
    raise ValueError(dtype)


def gemm(dev, dtype: str, n: int, warmup: int, reps: int) -> dict:
    cc = _cc(dev)
    hip = bool(dev.type == "cuda" and _hip())
    if dev.type != "cuda" and dtype != "bf16":
        return {"supported": False, "why": "arch", "detail": f"{dtype} GEMM on {dev.type}: no tensor cores"}
    if cc is not None and not hip and cc < MIN_CC[dtype]:
        need = ".".join(map(str, MIN_CC[dtype]))
        return {"supported": False, "why": "arch",
                "detail": f"compute capability {cc[0]}.{cc[1]} has no {dtype} tensor cores (needs {need})"}
    try:
        fn = _gemm_fn(dtype, n, dev)
        ts = timed(fn, dev, warmup, reps)
    except Exception as e:  # noqa: BLE001 - the arch has it, this torch build can't run it
        return {"supported": False, "why": "stack", "detail": f"{type(e).__name__}: {e}"[:300]}
    flops = 2 * n ** 3
    return {"supported": True, "tflops": _sig(flops / min(ts) / 1e12),
            "tflops_median": _sig(flops / statistics.median(ts) / 1e12), "shape": [n, n, n], "reps": reps,
            "method": {"bf16": "torch.matmul", "fp8": "torch._scaled_mm e4m3, per-tensor scales",
                       "fp4": "torch._scaled_mm MXFP4 (e2m1, E8M0 per 32)"}[dtype] + ", best of reps"}


def _hip() -> bool:
    import torch
    return bool(getattr(torch.version, "hip", None))


def gemm_shapes(dev, shapes: dict, warmup: int, reps: int) -> dict:
    """GEMM rates for small row counts, per dtype: what a decode step's matmuls really look like (few rows, wide weights).
    The weights are dense and 1 byte (FP8) or 2 bytes (BF16) per value; the rate is 2 x rows x in x out / time."""
    import torch
    out: dict = {}
    for dtype in ("bf16", "fp8"):
        if dev.type != "cuda" and dtype == "fp8":
            out[dtype] = {"supported": False, "why": "arch", "detail": "no tensor cores on this device"}
            continue
        rows_out = []
        for (d_in, d_out) in shapes["widths"]:
            # fp8 needs at least 16 rows (torch._scaled_mm): smaller row counts are measured at 16, once
            for rows in (sorted({max(r, 16) for r in shapes["rows"]}) if dtype == "fp8" else shapes["rows"]):
                try:
                    if dtype == "bf16":
                        a = torch.randn(rows, d_in, device=dev, dtype=torch.bfloat16)
                        w = torch.randn(d_in, d_out, device=dev, dtype=torch.bfloat16)
                        ts = timed(lambda: torch.matmul(a, w), dev, warmup, reps)
                    else:
                        one = torch.ones((), device=dev, dtype=torch.float32)
                        f8 = torch.float8_e4m3fnuz if getattr(torch.version, "hip", None) else torch.float8_e4m3fn
                        a = torch.randn(rows, d_in, device=dev).to(f8)
                        w = torch.randn(d_out, d_in, device=dev).to(f8).t()  # [d_in, d_out], column-major as _scaled_mm needs
                        ts = timed(lambda: torch._scaled_mm(a, w, scale_a=one, scale_b=one, out_dtype=torch.bfloat16), dev, warmup, reps)
                except Exception as e:  # noqa: BLE001 - this torch build can't run the shape
                    rows_out.append({"rows": rows, "in": d_in, "out": d_out, "supported": False, "why": "stack", "detail": f"{type(e).__name__}: {e}"[:160]})
                    continue
                n = rows if dtype == "bf16" else a.shape[0]
                fl = 2 * n * d_in * d_out
                rows_out.append({"rows": n, "in": d_in, "out": d_out, "supported": True, "tflops": _sig(fl / min(ts) / 1e12),
                                 "us": _sig(min(ts) * 1e6), "us_median": _sig(statistics.median(ts) * 1e6)})
        out[dtype] = {"supported": True, "rows": rows_out, "method": "best of reps, plain torch matmul (bf16) and torch._scaled_mm e4m3 with per-tensor scales (fp8, 16 rows minimum)"}
    return out


def launch_cost(dev, reps: int) -> dict:
    """What one small GPU operation costs: the host time to launch it (no waiting), and the time per operation when many run
    back to back. A tiny in-place add on 1 element, 2,000 times."""
    import torch
    x = torch.zeros(1, device=dev)
    n = 2000 if reps > 5 else 200
    for _ in range(50):
        x.add_(1)
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        x.add_(1)
    host = time.perf_counter() - t0
    _sync(dev)
    total = time.perf_counter() - t0
    return {"operation": "in-place add on one value", "calls": n, "host_us": _sig(host / n * 1e6), "total_us": _sig(total / n * 1e6),
            "method": "one thread issuing operations without waiting; total_us includes the GPU finishing them"}


def host_copies(dev, reps: int, sizes: list[int]) -> dict | None:
    """Pinned host memory to GPU and back, per size; the rate a bound may use for anything read from the host."""
    import torch
    if dev.type != "cuda":
        return None
    out: dict = {"h2d": [], "d2h": []}
    for size in sizes:
        n = size // 4
        for what, src, dst in (("h2d", torch.empty(n, pin_memory=True), torch.empty(n, device=dev)), ("d2h", torch.ones(n, device=dev), torch.empty(n, pin_memory=True))):
            ts = timed(lambda: dst.copy_(src, non_blocking=True), dev, 3, max(5, reps // 2))
            out[what].append({"bytes": n * 4, "gbs": _sig(n * 4 / min(ts) / 1e9)})
    out["method"] = "torch copy between pinned host memory and the device, best of reps"
    return out


GRAPH_CALLS = 20  # collectives captured back to back in one CUDA graph


def graph_times(fn, dev, calls: int, reps: int) -> list[float]:
    """Seconds per call of `fn` when `calls` of them run inside one captured CUDA graph, as an engine's decode step runs
    them: no host launch between calls. Raises when the call can't be captured."""
    import torch
    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream(dev).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    return [t / calls for t in timed(graph.replay, dev, 2, reps)]


def _coll_worker(rank: int, world: int, cuda: bool, init: str, sizes: list[int], warmup: int, reps: int,
                 out: str) -> None:
    import torch
    import torch.distributed as dist
    dev = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    dist.init_process_group("nccl" if cuda else "gloo", init_method=init, rank=rank, world_size=world,
                            **({"device_id": dev} if cuda else {}))  # binds the rank to its GPU (barriers included)
    by_world: dict = {}
    try:
        groups = {}
        for n_ranks in sorted({w for w in (2, 4, 8, world) if 2 <= w <= world}):  # the smaller groups too, on the first ranks
            groups[n_ranks] = dist.new_group(list(range(n_ranks))) if n_ranks < world else None
        for n_ranks, group in groups.items():
            rows = []
            member = rank < n_ranks
            for size in sizes:
                n = max(n_ranks, size // 2 // n_ranks * n_ranks)  # bf16 elements, divisible by the group for all-to-all
                x = torch.ones(n, dtype=torch.bfloat16, device=dev)
                y = torch.empty_like(x)
                gathered = torch.empty(n * n_ranks, dtype=torch.bfloat16, device=dev)
                moved = n * 2
                res = {"bytes": moved}
                ops = (("allreduce", lambda: dist.all_reduce(x, group=group), 2 * (n_ranks - 1) / n_ranks, moved),
                       ("alltoall", lambda: dist.all_to_all_single(y, x, group=group), (n_ranks - 1) / n_ranks, moved),
                       ("allgather", lambda: dist.all_gather_into_tensor(gathered, x, group=group), (n_ranks - 1) / n_ranks, moved * n_ranks))
                for op, fn, factor, shown in ops:
                    dist.barrier()
                    ts = timed(fn, dev, warmup, reps) if member else [float("nan")]
                    if member:
                        t = torch.tensor([min(ts), statistics.median(ts)], dtype=torch.float64, device=dev)
                        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)  # the slowest rank sets the collective's time
                        best, med = t.tolist()
                        res[op] = {"busbw_gbs": _sig(moved / best * factor / 1e9) if op != "allgather" else _sig(moved / best * (n_ranks - 1) / 1e9),
                                   "busbw_gbs_median": _sig(moved / med * factor / 1e9) if op != "allgather" else _sig(moved / med * (n_ranks - 1) / 1e9),
                                   "us": _sig(best * 1e6), "us_median": _sig(med * 1e6)}
                        if cuda and size <= (16 << 20):  # inside a CUDA graph, as a captured decode step runs them
                            try:
                                dist.barrier()
                                g = graph_times(fn, dev, GRAPH_CALLS, max(5, reps // 2))
                                t = torch.tensor([min(g), statistics.median(g)], dtype=torch.float64, device=dev)
                                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
                                res[op]["graph_us"], res[op]["graph_us_median"] = (_sig(x * 1e6) for x in t.tolist())
                            except Exception as e:  # noqa: BLE001 - a build that can't capture this collective: said, never a number
                                res[op]["graph_error"] = f"{type(e).__name__}: {e}"[:200]
                    del fn
                if member:
                    rows.append(res)
                del x, y, gathered
            if member and rank == 0:
                by_world[str(n_ranks)] = rows
    finally:
        dist.destroy_process_group()
    if rank == 0:
        with open(out, "w") as fh:
            json.dump(by_world, fh)


def collectives(world: int, cuda: bool, sizes: list[int], warmup: int, reps: int, workdir: str) -> dict | None:
    """All-reduce and all-to-all bus bandwidth across `world` devices (GPUs, or CPU processes over gloo), per message
    size; None for one device."""
    if world < 2:
        return None
    import torch
    import torch.multiprocessing as mp
    if cuda and world > torch.cuda.device_count():
        raise ValueError(f"{world} GPUs asked for, {torch.cuda.device_count()} visible")
    init = f"file://{os.path.abspath(os.path.join(workdir, f'hwprobe.rendezvous.{os.getpid()}.{time.time_ns()}'))}"
    out = os.path.join(workdir, "hwprobe.collectives.json")
    mp.spawn(_coll_worker, args=(world, cuda, init, sizes, warmup, reps, out), nprocs=world, join=True)
    with open(out) as fh:
        by_world = json.load(fh)
    rows = by_world[str(world)]
    top = rows[-1]
    return {"world": world, "by_size": rows, "by_world": by_world,
            "allreduce_gbs": top["allreduce"]["busbw_gbs"], "alltoall_gbs": top["alltoall"]["busbw_gbs"], "allgather_gbs": top["allgather"]["busbw_gbs"],
            "at_bytes": top["bytes"],
            "method": "torch.distributed (NCCL/RCCL; gloo on CPU), bus bandwidth in nccl-tests' convention; the "
                      "headline is the largest message (smaller messages are latency-bound and slower)"}


def probe(quick: bool = False, world: int | None = None, workdir: str = ".", cpu: bool = False) -> dict:
    """The whole probe. cpu=True measures the host instead (tests: the code paths, not a GPU)."""
    import torch
    s = QUICK if quick else SETTINGS
    cuda = torch.cuda.is_available() and not cpu
    dev = torch.device("cuda", 0) if cuda else torch.device("cpu")
    world = world if world is not None else (torch.cuda.device_count() if cuda else 1)
    t0 = time.time()
    res = {"schema": SCHEMA, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "count": world, "device": device_facts(dev),
           "settings": s, "quick": quick}
    res["hbm"] = hbm(dev, s["hbm_bytes"], s["warmup"], s["reps"])
    res["gemm"] = {d: gemm(dev, d, s["gemm_n"], s["warmup"], s["reps"]) for d in ("bf16", "fp8", "fp4")}
    res["gemm_shapes"] = gemm_shapes(dev, SHAPES_QUICK if quick else SHAPES, s["warmup"], s["reps"])
    res["launch"] = launch_cost(dev, s["reps"])
    res["copies"] = host_copies(dev, s["reps"], [1 << 20] if quick else [1 << 20, 16 << 20, 256 << 20, 1 << 30])
    res["collectives"] = collectives(world, cuda, s["coll_bytes"], s["warmup"], s["reps"], workdir)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpus", type=int, default=None, help="devices for the collectives (default: every visible one)")
    a = ap.parse_args()
    res = probe(a.quick, a.gpus, os.path.dirname(os.path.abspath(a.out)))
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
