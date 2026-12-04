"""Several Inkling engines in one process, one after another (the far-check's sequence): each sets its mode's switches,
creates its runner, captures its CUDA graphs, serves one prompt, and is torn down (del, gc, empty_cache). With
faulthandler on, a crash prints the Python frames that led to it."""
import faulthandler
import gc
import json
import os
import sys
import time

faulthandler.enable(all_threads=True)
ENV = {"single": {}, "far": {"RESIN_INKLING_FAR_LOOP": "1"}, "farfa": {"RESIN_INKLING_FAR_FA": "1"},
       "shear": {"RESIN_INKLING_SHEAR_BIAS": "1"}, "loopmix": {"RESIN_INKLING_LOOP_MIX_ROWS": "1"},
       "shearproj": {"RESIN_INKLING_SHEAR_BIAS": "1", "RESIN_INKLING_SHEAR_PROJECT": "1"},
       "fsl": {"RESIN_INKLING_FAR_FA": "1", "RESIN_INKLING_SHEAR_BIAS": "1", "RESIN_INKLING_LOOP_MIX_ROWS": "1",
               "RESIN_INKLING_SHEAR_PROJECT": "1"}}
SWITCHES = sorted({k for v in ENV.values() for k in v})
ROWS = [876, 899, 1673, 1801, 1826, 1846, 12032, 14143]  # the sched lane's rows (far-check-1204-023553)


def survivors(torch) -> str:
    """What outlives a torn-down engine: device memory, live CUDA graphs, runners and engines, CUDA tensors."""
    free, total = torch.cuda.mem_get_info()
    graphs = runners = engines = 0
    tensors = []
    for o in gc.get_objects():
        try:
            name = type(o).__name__
            if name == "CUDAGraph":
                graphs += 1
            elif name.endswith("Runner"):
                runners += 1
            elif name == "Engine":
                engines += 1
            elif isinstance(o, torch.Tensor) and o.is_cuda:
                tensors.append((o.untyped_storage().nbytes(), tuple(o.shape), str(o.dtype)))
        except Exception:  # noqa: BLE001
            pass
    tensors.sort(reverse=True)
    return (f"device free {free / 2**30:.2f} of {total / 2**30:.2f} GiB, allocated {torch.cuda.memory_allocated() / 2**30:.3f} GiB, "
            f"reserved {torch.cuda.memory_reserved() / 2**30:.3f} GiB, live CUDAGraph {graphs}, *Runner {runners}, Engine {engines}, "
            f"CUDA tensors {len(tensors)} ({sum(t[0] for t in tensors) / 2**20:.1f} MiB), largest {tensors[:6]}")


def main() -> None:
    cfg = json.load(open(sys.argv[1]))
    os.environ.update(cfg.get("env") or {})
    import torch
    from deploy.models import create_runner, get_model, prepare_runtime
    from resin import Engine, SamplingParams, SchedulerConfig
    spec = get_model("inkling2-mini")
    torch.cuda.set_device(0)
    prepare_runtime(spec)
    print(f"[repro] before any engine: {survivors(torch)}", flush=True)
    e = cfg["engine"]
    if cfg.get("prompt_file"):
        rows = json.load(open(cfg["prompt_file"]))["targets"][cfg["target"]]
        prompt = list(rows[cfg.get("request", 0)]["ids"])
    else:
        prompt = [1000 + (i * 7919) % 150000 for i in range(cfg["prompt_tokens"])]
    import numpy as np
    got = {}
    for n, mode in enumerate(cfg["modes"]):
        for k in SWITCHES:
            os.environ.pop(k, None)
        os.environ.update(ENV[mode])
        t0 = time.time()
        print(f"[repro] engine {n} {mode}: creating", flush=True)
        runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=e["context"],
                               max_batch_size=e["max_batch"], prefill_chunk_size=e["chunk"],
                               draft_tokens=e["draft_tokens"], gpu_memory_utilization=e["gmu"])
        print(f"[repro] engine {n} {mode}: capturing", flush=True)
        runner.capture_cuda_graphs()
        bt = getattr(runner.runner_config, "max_batch_tokens", e["chunk"])
        engine = Engine(runner, max_running_requests=e["max_batch"], context_length=e["context"], prefix_cache=False,
                        enable_overlap=True, scheduler_config=SchedulerConfig(max_batch_tokens=bt, prefill_chunk_size=e["chunk"]))
        print(f"[repro] engine {n} {mode}: serving", flush=True)
        lease = engine.submit(prompt, sampling_params=SamplingParams(max_output_tokens=16, temperature=0.0,
                                                                     stop_token_ids=[], prompt_logprobs=True))
        while engine.has_work():
            engine.step()
        pl = lease.prompt_logprobs or []
        lp = np.array([np.nan if x is None else x.logprob for x in pl], dtype=np.float64)
        gen = list(map(int, lease.take_result()))
        got[mode] = lp
        if len(got) > 1:
            base = got[cfg["modes"][0]]
            d = lp - base
            # token j's logprob comes from query row j-1
            pos = np.arange(len(d)) - 1
            far = np.maximum(pos - 1024 + 1, 0)
            summary = {}
            for name, m in (("0", far == 0), ("1-1023", (far >= 1) & (far < 1024)), ("1024-8191", (far >= 1024) & (far < 8192)),
                            ("8192+", far >= 8192)):
                v = np.abs(d[m & np.isfinite(d)])
                summary[name] = {"n": int(v.size), "mean_abs": float(v.mean()) if v.size else None,
                                 "over_0.5": int((v > 0.5).sum()), "zero": int((v == 0).sum())}
            at = {int(r): float(d[r + 1]) for r in ROWS if r + 1 < len(d)}
            print(f"[repro] {mode} vs {cfg['modes'][0]}: identical {bool(np.array_equal(np.nan_to_num(lp, nan=-999), np.nan_to_num(base, nan=-999)))}, "
                  f"by far keys {json.dumps(summary)}, rows {json.dumps(at)}", flush=True)
        print(f"[repro] engine {n} {mode}: done in {time.time() - t0:.1f} s, first tokens {gen[:4]}", flush=True)
        del engine, runner, lease, pl
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[repro] after engine {n} {mode} teardown: {survivors(torch)}", flush=True)
    print("[repro] all engines done", flush=True)


if __name__ == "__main__":
    main()
