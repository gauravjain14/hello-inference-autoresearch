"""One engine per mode in one process, the far-check's prompts (the fixed benchmark's t16k requests concatenated: 1, 6
and 18 of them by default), each read with prompt logprobs on and then greedy tokens; every engine's raw prompt
logprobs and tokens saved (npz) for a bit-for-bit comparison across engine commits (engine_identity.py compare).

Modes: the far-check's switch sets; `fsl_unguarded` is fsl with far_flash handing FlashAttention-4 the page table
itself, the call before the page-table guard (only on an engine that has the guard). On an engine with the guard, every
mode counts the guard's calls from Python (eager steps and graph captures; replays do not call Python).

  config: {engine, prompt_file, target, lengths, gen, modes, out_dir}
"""
import gc
import json
import os
import sys
import time

FSL = {"RESIN_INKLING_FAR_FA": "1", "RESIN_INKLING_SHEAR_BIAS": "1", "RESIN_INKLING_LOOP_MIX_ROWS": "1",
       "RESIN_INKLING_SHEAR_PROJECT": "1"}
ENV = {"single": {}, "farfa": {"RESIN_INKLING_FAR_FA": "1"}, "fsl": FSL, "fsl_unguarded": FSL}
SWITCHES = sorted({k for v in ENV.values() for k in v} | {"RESIN_INKLING_FAR_LOOP", "RESIN_INKLING_CONV_ROWS"})


def main() -> None:
    cfg = json.load(open(sys.argv[1]))
    import numpy as np
    import torch
    from deploy.models import create_runner, get_model, prepare_runtime
    from resin import Engine, SamplingParams, SchedulerConfig
    from resin_models_cuda.inkling2 import attention_sm90 as A

    guard = getattr(A, "guarded_page_table", None)
    spec = get_model("inkling2-mini")
    torch.cuda.set_device(0)
    prepare_runtime(spec)
    e = cfg["engine"]
    rows = json.load(open(cfg["prompt_file"]))["targets"][cfg["target"]]
    prompts = [[t for r in rows[:count] for t in r["ids"]] for count in cfg["lengths"]]
    summary = {"prompt_tokens": [len(p) for p in prompts], "has_guard": guard is not None, "engines": {}}
    for n, mode in enumerate(cfg["modes"]):
        for k in SWITCHES:
            os.environ.pop(k, None)
        os.environ.update(ENV[mode])
        calls = [0]
        if guard is not None:
            def counted(page_table, max_query_len, _skip=mode == "fsl_unguarded"):
                calls[0] += 1
                return page_table if _skip else guard(page_table, max_query_len)
            A.guarded_page_table = counted
        elif mode == "fsl_unguarded":
            raise SystemExit("fsl_unguarded needs an engine with the page-table guard")
        far_calls = list(getattr(A, "FAR_FA_CALLS", [None]))[0]
        t0 = time.time()
        print(f"[identity] engine {n} {mode}: creating", flush=True)
        runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=e["context"],
                               max_batch_size=e["max_batch"], prefill_chunk_size=e["chunk"],
                               draft_tokens=e["draft_tokens"], gpu_memory_utilization=e["gmu"])
        runner.capture_cuda_graphs()
        bt = getattr(runner.runner_config, "max_batch_tokens", e["chunk"])
        engine = Engine(runner, max_running_requests=e["max_batch"], context_length=e["context"], prefix_cache=False,
                        enable_overlap=True, scheduler_config=SchedulerConfig(max_batch_tokens=bt,
                                                                              prefill_chunk_size=e["chunk"]))
        arrays = {}
        for i, ids in enumerate(prompts):
            lease = engine.submit(ids, sampling_params=SamplingParams(
                max_output_tokens=cfg["gen"], temperature=0.0, stop_token_ids=[], prompt_logprobs=True))
            while engine.has_work():
                engine.step()
            pl = lease.prompt_logprobs or []
            arrays[f"lp{i}"] = np.array([np.nan if x is None else x.logprob for x in pl], dtype=np.float64)
            arrays[f"gen{i}"] = np.array(list(map(int, lease.take_result())), dtype=np.int64)
            del lease, pl
        name = f"engine{n}-{mode}"
        np.savez(f"{cfg['out_dir']}/{name}.npz", **arrays)
        far_after = list(getattr(A, "FAR_FA_CALLS", [None]))[0]
        summary["engines"][name] = {
            "mode": mode, "env": {k: os.environ.get(k) for k in SWITCHES}, "seconds": round(time.time() - t0, 1),
            "guard_calls": calls[0] if guard is not None else None,
            "far_flash_calls": None if far_calls is None else far_after - far_calls,
            "positions": [int(arrays[f"lp{i}"].size) for i in range(len(prompts))],
            "tokens": [int(arrays[f"gen{i}"].size) for i in range(len(prompts))]}
        json.dump(summary, open(f"{cfg['out_dir']}/summary.json", "w"), indent=1)
        print(f"[identity] {name}: {json.dumps(summary['engines'][name])}", flush=True)
        del engine, runner
        gc.collect()
        torch.cuda.empty_cache()
    if guard is not None:
        A.guarded_page_table = guard
    print("[identity] all engines done", flush=True)


if __name__ == "__main__":
    main()
