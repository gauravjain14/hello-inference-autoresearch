"""Bound probe, run in a GPU box: the rates this GPU really delivers, for kernel floors (arc/kernel_tasks.py).

    python kernel_probe.py --out probe.json

Measures DRAM and L2 read bandwidth, tensor-core throughput (BF16, FP16, FP32 matmul), and the time of an empty
CUDA-graph node. Without CUDA it writes {"source": "none"}: the loop then ranks with spec-sheet floors, which never close
a gap. FP8 tensor-core peak is reported as twice the measured BF16 peak, marked `derived` (torch has no FP8 matmul).
"""
from __future__ import annotations

import argparse
import json
import sys
import time


def _best(fn, sync, n: int = 8) -> float:
    fn()
    sync()
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        fn()
        sync()
        best = min(best, time.perf_counter() - t)
    return best


def measure() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {"source": "none", "why": "no CUDA device"}
    dev, sync = torch.device("cuda"), torch.cuda.synchronize
    free = torch.cuda.mem_get_info()[0]
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "source": "measured", "derived": {}}
    n = int(min(8 << 30, free // 4)) // 4
    x = torch.ones(n, device=dev)
    out["dram_gbs"] = round(n * 4 / _best(lambda: x.sum(), sync) / 1e9, 1)
    small = torch.ones((16 << 20) // 4, device=dev)  # fits any datacentre GPU's L2
    reps = 64

    def l2():
        for _ in range(reps):
            small.sum()
    out["l2_gbs"] = round(reps * small.numel() * 4 / _best(l2, sync) / 1e9, 1)
    out["l2_bytes"] = 16 << 20
    for name, dt in (("bf16_tflops", torch.bfloat16), ("fp16_tflops", torch.float16), ("fp32_tflops", torch.float32)):
        m = 8192
        a, b = torch.ones(m, m, device=dev, dtype=dt), torch.ones(m, m, device=dev, dtype=dt)
        out[name] = round(2 * m ** 3 / _best(lambda: a @ b, sync, 4) / 1e12, 1)
    out["fp8_tflops"] = round(2 * out["bf16_tflops"], 1)
    out["derived"]["fp8_tflops"] = "2 x measured BF16 tensor-core peak"
    z = torch.zeros(1, device=dev)

    def graph_us(nodes: int) -> float:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(nodes):
                z.add_(0)
        return _best(g.replay, sync, 30) * 1e6
    out["launch_us"] = round(max(0.0, (graph_us(1000) - graph_us(100)) / 900), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        res = measure()
    except Exception as e:  # noqa: BLE001 - no probe is an answer: floors stay spec-sheet
        res = {"source": "none", "why": f"{type(e).__name__}: {e}"[:300]}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
