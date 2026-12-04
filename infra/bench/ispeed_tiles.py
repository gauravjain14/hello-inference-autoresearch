"""Humming tile shapes for Inkling's expert multiplies, timed on one H200 with random weights of the checkpoint's shape.

One worker per call (arc: started by ispeed_app.ours with worker=ispeed_tiles.py). For each projection and each row
count, time the library's own choice and each candidate tile on the same routes; a candidate's output must match the
library's to rounding. Prints microseconds per call; the plan is to keep a tile only where it is clearly faster.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback

ROWS = (32, 128, 512, 8)


def candidates() -> list[dict]:
    out = []
    for m, n, k in itertools.product((8, 16, 24), (256, 128), (128, 64)):
        for stages, ctas in ((4, 2), (4, 1)):
            out.append({"block_shape": (m, n, k), "warp_shape": (m, 32, 64), "use_stream_k": False, "use_f16_accum": False,
                        "num_stages": stages, "num_ctas_per_sm": ctas})
    for m, stages in itertools.product((16, 24), (4,)):
        out.append({"mma_type": "wgmma", "block_shape": (m, 256, 64), "warp_shape": (m, 32, 64), "num_stages": stages,
                    "num_ctas_per_sm": 1, "use_warp_spec": True, "use_tma": True, "use_stream_k": False,
                    "smem_reuse_mode": "none", "producer_stage_unroll": 1, "wgmma_split_issue_wait": True,
                    "wgmma_use_late_as": False, "raster_group_m": 1})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out: dict = {"rows": {}}

    def save():
        json.dump(out, open(cfg["out"], "w"), indent=1, default=str)

    begun = time.time()
    try:
        import torch
        torch.cuda.set_device(0)
        sys.path.insert(0, "/opt/arc/models_cuda")
        from resin_models_cuda import humming_moe as H
        torch.manual_seed(0)
        E, map_ = 128, None
        gemms = {}
        for name, n, k in (("w13", 2304, 2304), ("w2", 2304, 1152)):
            w = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device="cuda")
            sc = torch.randint(40, 70, (E, n, k // 16), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
            gs = torch.full((E,), 0.01, device="cuda")
            gemms[name] = H.HummingExpertGemm(w, sc, weight_format="nvfp4", global_scale=gs, batch_invariant=False,
                                              stream_k=False)
            print(f"[ispeed] tiles {name} library list {[(a, b, c['block_shape']) for a, b, c in gemms[name].tuning]}", flush=True)
        map_ = H.local_expert_map(E, 0, E, "cuda")

        def run(gemm, x, ids, tuning, top_k):
            gemm.tuning, gemm.tuning_json = tuning, json.dumps(tuning)
            valid = ids.numel()
            block = gemm.block_size(valid)
            align = H.moe_align_block_size(ids, block, E, map_, E)
            o = torch.empty((ids.numel(), gemm.shape_n), dtype=torch.bfloat16, device="cuda")
            gemm(x, o, align, top_k=top_k, valid_rows=valid)
            return lambda: gemm(x, o, align, top_k=top_k, valid_rows=valid), o

        def time_us(fn, reps=40):
            for _ in range(4):
                fn()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(reps):
                fn()
            b.record()
            torch.cuda.synchronize()
            return a.elapsed_time(b) / reps * 1000

        for rows in cfg.get("rows", ROWS):
            ids = torch.stack([torch.randperm(E, device="cuda")[:8] for _ in range(rows)]).int().contiguous()
            for name, gemm in gemms.items():
                library = list(gemm.tuning)
                k = gemm.shape_k
                # w13 reads each token once; w2 reads the activated row of each route
                x = torch.randn(rows if name == "w13" else rows * 8, k, device="cuda").bfloat16()
                top = 8 if name == "w13" else 1
                base_fn, base_out = run(gemm, x, ids if name == "w13" else ids, library, top)
                base_us = time_us(base_fn)
                ref = base_out.clone()
                table = [{"tile": "library", "us": round(base_us, 2)}]
                for c in cfg.get("candidates") or candidates():
                    if time.time() - begun > cfg.get("budget_s", 480):
                        table.append({"tile": c["block_shape"], "skipped": "time limit"})
                        continue
                    try:
                        t0 = time.time()
                        fn, o = run(gemm, x, ids, [[0, 1 << 30, c]], top)
                        us = time_us(fn)
                        a, b = o.float(), ref.float()
                        rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
                        table.append({"tile": c["block_shape"], "stages": c["num_stages"], "ctas": c.get("num_ctas_per_sm"),
                                      "kind": c.get("mma_type", "default"), "us": round(us, 2), "rel": round(rel, 5),
                                      "compile_s": round(time.time() - t0, 1)})
                    except BaseException as e:  # noqa: BLE001 - an unsupported tile is a result, not a failure of the sweep
                        table.append({"tile": c["block_shape"], "error": f"{type(e).__name__}: {e}"[:160]})
                gemm.tuning, gemm.tuning_json = library, json.dumps(library)
                good = [t for t in table if "us" in t and t.get("rel", 0) < 2e-3]
                best = min(good, key=lambda t: t["us"])
                out["rows"][f"{rows}:{name}"] = table
                print(f"[ispeed] tiles rows={rows} {name}: library {base_us:.1f} us, best {best}", flush=True)
                save()
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:2000]
        out["traceback"] = traceback.format_exc()[-4000:]
        print(f"[ispeed] tiles ERROR {out['error']}\n{out['traceback'][-2500:]}", flush=True)
    save()
    print("[ispeed] tiles done", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
