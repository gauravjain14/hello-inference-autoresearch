"""How much does one small GPU job cost inside a captured graph, with and without overlapping its start with the job
before it? (programmatic dependent launch, needs an H100/H200-class GPU)

Two chains of 60 small jobs, each reading the row the job before it wrote: 8 rows of 2,304 values (one user's step).
Prints microseconds per job for: plain, waiting only, and waiting plus an early signal to the next job. The results must
be the same in every mode."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out: dict = {}
    try:
        import torch
        import triton
        import triton.language as tl
        from triton.language.extra import cuda
        torch.cuda.set_device(0)

        @triton.jit
        def step(X, W, Y, MODE: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
            if MODE >= 1:
                cuda.gdc_wait()
            if MODE == 2:
                cuda.gdc_launch_dependents()
            row = tl.program_id(0)
            cols = tl.arange(0, BLOCK)
            mask = cols < D
            x = tl.load(X + row * D + cols, mask, 0).to(tl.float32)
            y = x * tl.rsqrt(tl.sum(x * x, 0) / D + 1e-6) * tl.load(W + cols, mask, 0).to(tl.float32)
            tl.store(Y + row * D + cols, y.to(tl.bfloat16), mask)

        D, rows, jobs = 2304, 8, 60
        x = torch.randn(rows, D, device="cuda").bfloat16()
        w = torch.randn(D, device="cuda").bfloat16() * 0.5 + 1
        ref = None
        for mode, name in ((0, "plain"), (1, "wait"), (2, "wait and early signal")):
            buf = [x] + [torch.empty_like(x) for _ in range(jobs)]

            def chain():
                for i in range(jobs):
                    step[(rows,)](buf[i], w, buf[i + 1], mode, D, 4096, num_warps=4,
                                  **({"launch_pdl": True} if mode else {}))

            chain()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                chain()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(200):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            us = a.elapsed_time(b) / 200 / jobs * 1000
            same = True if ref is None else bool(torch.equal(buf[-1], ref))
            ref = buf[-1].clone() if ref is None else ref
            out[name] = {"us_per_job": round(us, 3), "same_result": same}
            print(f"[ispeed] job start overlap, {name}: {us:.2f} us per job, same result {same}", flush=True)
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:1500]
        out["traceback"] = traceback.format_exc()[-3000:]
        print(f"[ispeed] pdl ERROR {out['error']}\n{out['traceback'][-1500:]}", flush=True)
    json.dump(out, open(cfg["out"], "w"), indent=1, default=str)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
