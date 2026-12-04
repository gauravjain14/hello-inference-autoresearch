"""One Inkling-2-Mini start (load + graph capture, the v0 run's settings) with a stack-dump method running alongside:
  faulthandler  the old load watch's method: faulthandler.dump_traceback_later(every_s, repeat=True) (a C thread, no GIL)
  sampler       the new load watch (infra/launcher/resin_worker.py LoadWatch: a Python thread under the GIL)
  off           nothing
Crash traces (faulthandler.enable) are on in every case, so a crash prints where it happened."""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    faulthandler.enable(file=sys.stderr, all_threads=True)
    out = {"name": cfg["name"], "method": cfg["method"], "every_s": cfg["every_s"]}
    t0 = time.time()
    watch = None
    if cfg["method"] == "faulthandler":
        faulthandler.dump_traceback_later(cfg["every_s"], repeat=True, file=open(os.devnull, "w"))
    elif cfg["method"] == "sampler":
        import resin_worker
        watch = resin_worker.LoadWatch(os.path.dirname(cfg["out"]), 0, every_s=cfg["every_s"])
    import torch
    from deploy.models import create_runner, get_model, prepare_runtime
    spec = get_model("inkling2-mini")
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    prepare_runtime(spec)
    runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=1048576, max_batch_size=32,
                           prefill_chunk_size=8192, draft_tokens=0, gpu_memory_utilization=0.9)
    out["load_s"] = round(time.time() - t0, 1)
    print(f"[ispeed] {cfg['name']} loaded at {out['load_s']} s", flush=True)
    t1 = time.time()
    runner.capture_cuda_graphs()
    out["capture_s"] = round(time.time() - t1, 1)
    if cfg["method"] == "faulthandler":
        faulthandler.cancel_dump_traceback_later()
    if watch:
        watch.done()
        try:
            out["samples"] = open(watch.path + ".stack").read().count("Timeout (")
        except OSError:
            out["samples"] = 0
    out["dumps_expected"] = int((time.time() - t0) / cfg["every_s"]) if cfg["method"] != "off" else 0
    out["ok"] = True
    json.dump(out, open(cfg["out"], "w"))
    print(f"[ispeed] {cfg['name']} done {json.dumps(out)}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
