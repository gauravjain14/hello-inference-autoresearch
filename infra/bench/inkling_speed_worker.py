"""One engine configuration of the Inkling decode check (its own process, so GPU memory is freed between them).

  timed    GSM8K questions: total tokens per second, steps per second, tokens per step, and the same numbers for the
           steps where every row was decoding; then 60 steady decode steps at 64 rows
  profile  decode without CUDA graphs, so the profiler can name every GPU kernel in a step at 64 rows
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out: dict = {k: cfg[k] for k in ("name", "draft", "batch", "mode")}
    try:
        import torch
        from deploy.models import create_recipe, create_runner, get_model, prepare_runtime
        from resin import Engine, SamplingParams, SchedulerConfig
        import resin_worker as W
        t0 = time.time()
        spec = get_model("inkling2-mini")
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        prepare_runtime(spec)
        profile = cfg["mode"] == "profile"
        kw = {"decode_graph": "disabled"} if profile else {}
        runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=131072,
                               max_batch_size=cfg["batch"], prefill_chunk_size=8192, draft_tokens=cfg["draft"],
                               gpu_memory_utilization=0.9, **kw)
        runner.capture_cuda_graphs()
        recipe = create_recipe(spec, cfg["checkpoint"], runner=runner)
        stop = [int(x) for x in recipe.stop_token_ids]
        bt = getattr(runner.runner_config, "max_batch_tokens", 8192)
        engine = Engine(runner, max_running_requests=cfg["batch"], context_length=131072, prefix_cache=False,
                        enable_overlap=True, max_top_logprobs=32,
                        scheduler_config=SchedulerConfig(max_batch_tokens=bt, prefill_chunk_size=8192))
        out.update(ready_s=round(time.time() - t0, 1), device=torch.cuda.get_device_name(0), max_batch_tokens=bt)
        rows = json.load(open(cfg["suite"]))["gsm8k"][: cfg["questions"]]
        if not profile:
            leases = [engine.submit(r["ids"], sampling_params=SamplingParams(
                max_output_tokens=r["max_tokens"], temperature=0.0, stop_token_ids=stop)) for r in rows]
            walls, events, t = [], [], time.perf_counter()
            while engine.has_work():
                s = time.perf_counter()
                ev = engine.step() or []
                walls.append(time.perf_counter() - s)
                events.append(len(ev))
            wall = time.perf_counter() - t
            tokens = sum(len(lease.take_result()) for lease in leases)
            full = [(w, e) for w, e in zip(walls, events) if e >= cfg["batch"] * (1 if cfg["draft"] == 0 else 0.9)]
            out["questions"] = {"n": len(rows), "tokens": tokens, "seconds": round(wall, 2),
                                "tokens_per_s": round(tokens / wall, 1), "steps": len(walls),
                                "steps_per_s": round(len(walls) / wall, 2), "tokens_per_step": round(tokens / len(walls), 2),
                                "full_steps": len(full), "full_step_ms_median": round(1000 * statistics.median(w for w, _ in full), 3) if full else None,
                                "full_tokens_per_step": round(statistics.mean(e for _, e in full), 2) if full else None,
                                "full_tokens_per_s": round(sum(e for _, e in full) / sum(w for w, _ in full), 1) if full else None}
            print(f"[check] {cfg['name']} questions {json.dumps(out['questions'])}", flush=True)
            spec_stats = getattr(runner, "speculative_stats", None)
            out["drafter"] = str(spec_stats)[:400]
        prompt = rows[0]["ids"]
        for b in ([64] if not profile else [64]):
            out[f"decode_b{b}"] = W.decode_regime(engine, SamplingParams, prompt, b, steps_timed=60, steps_prof=20,
                                                  profile=profile)
            d = out[f"decode_b{b}"]
            print(f"[check] {cfg['name']} decode b{b}: {json.dumps({k: d.get(k) for k in ('wall_ms', 'tokens_per_step', 'gpu_busy_ms', 'host_gap_ms', 'distinct_kernels')})}", flush=True)
            if profile:
                print("[check] top kernels " + json.dumps(d.get("kernels", [])[:14]), flush=True)
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:1500]
        out["traceback"] = traceback.format_exc()[-3000:]
    json.dump(out, open(cfg["out"], "w"), indent=1, default=str)
    print(f"[check] {cfg['name']} done error={out.get('error')}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
