"""Lane D: one Resin engine with the inference-observe tap attached, serving OpenAI HTTP on 127.0.0.1:<port>.

Runs inside the `arc-io-resin` container (infra/io/io_app.py starts it as a subprocess). The tap wraps the runner
before the Engine binds it and before CUDA graphs are captured, so expert-routing counters are captured too.

    python serve_resin.py --model gpt-oss-20b --checkpoint <snapshot dir> --port 18100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--gmu", type=float, default=0.25, help="GPU memory utilisation (sizes the KV pool)")
    ap.add_argument("--moe", type=int, default=1, help="count expert routing on the GPU (gpt-oss)")
    ap.add_argument("--status", default="/tmp/io_engine_status.json")
    ap.add_argument("--tap", type=int, default=1, help="0: no tap at all (the A/B baseline)")
    a = ap.parse_args()

    def status(**kw) -> None:
        with open(a.status, "w") as f:
            json.dump({"t": time.time(), **kw}, f)

    t0 = time.time()
    status(state="loading")
    import torch

    from deploy.models import create_recipe, create_runner, get_model, prepare_runtime
    from io_taps.resin_tap import ResinTap
    from resin import Engine, SchedulerConfig
    from resin.server import HttpServer

    spec = get_model(a.model)
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    prepare_runtime(spec)
    runner = create_runner(spec, a.checkpoint, device="cuda:0", context_length=a.context + (spec.family == "gpt_oss"),
                           max_batch_size=a.max_batch, prefill_chunk_size=a.chunk, draft_tokens=0,
                           gpu_memory_utilization=a.gmu)
    load_s = time.time() - t0
    tap = ResinTap(metrics_url=f"http://127.0.0.1:{a.port}/metrics") if a.tap else None
    if tap:
        tap.attach(runner, moe=bool(a.moe))  # before the Engine binds forward/enqueue/release, before graph capture
    status(state="capturing", load_s=round(load_s, 1))
    t1 = time.time()
    runner.capture_cuda_graphs()
    capture_s = time.time() - t1
    recipe = create_recipe(spec, a.checkpoint, runner=runner)
    batch_tokens = getattr(runner.runner_config, "max_batch_tokens", a.chunk)
    options = dict(max_running_requests=a.max_batch, context_length=a.context, prefix_cache=True, enable_overlap=True,
                   scheduler_config=SchedulerConfig(max_batch_tokens=batch_tokens, prefill_chunk_size=a.chunk))
    engine = Engine(runner, **options)
    gpu = torch.cuda.get_device_name(0)
    tap and tap.hello(model=spec.repo_id, runner=runner, config={
        "engine_template": "resin @157eb81 (vendored in autoresearch-claude/engine/resin)",
        "runner": type(runner).__mro__[1].__name__, "device": gpu, "max_running_requests": a.max_batch,
        "context_length": a.context, "prefill_chunk_size": a.chunk, "max_batch_tokens": batch_tokens,
        "gpu_memory_utilization": a.gmu, "prefix_caching": True, "overlap_schedule": True, "tp": 1,
        "cuda_graph_decode": "full", "cuda_graph_prefill": "breakable", "spec_method": None,
        "load_s": round(load_s, 1), "capture_s": round(capture_s, 1)})
    if tap:
        tap.start()

    # warm up as Resin's own launcher does: several decode steps through the real path
    from resin import SamplingParams
    from resin.recipe import Message, Role, Text

    prompt = recipe.render([Message(Role.USER, [Text("Count from 1 to 100.")])])
    lease = engine.submit(token_ids=prompt.token_ids, media=prompt.media,
                          sampling_params=SamplingParams(max_output_tokens=64, stop_token_ids=recipe.stop_token_ids,
                                                         temperature=0.0))
    while engine.has_work():
        engine.step()
    lease.take_result()
    torch.cuda.synchronize()
    status(state="ready", load_s=round(load_s, 1), capture_s=round(capture_s, 1), gpu=gpu,
           cache=str(getattr(runner, "cache_capacity_plan", ""))[:400], ready_s=round(time.time() - t0, 1))
    print(f"[serve_resin] ready on :{a.port} after {time.time() - t0:.0f}s ({gpu})", flush=True)
    sys.stdout.flush()
    HttpServer(engine, recipe=recipe, model=spec.repo_id).serve(host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    os.environ.setdefault("IO_TAP_INSTANCE", "engine")
    main()
