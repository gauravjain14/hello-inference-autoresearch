"""Far loop and FAR_FA against the single loop through the serving path (the lead, 2026-12-04 01:45): one engine per mode
(single / far loop / FAR_FA; the switch set before the runner and its graphs are built), the same long prompts (the
fixed benchmark's own ~16k-token requests concatenated to ~16k, ~98k and ~295k), each read with prompt logprobs on
(every prompt position's logprob of the next prompt token: prefill chunks, chunk boundaries) and then 128 greedy tokens
(decode and speculative verify rows: the first token where the modes part). Each mode is compared with the single loop position by position.

  config: {checkpoint, engine, prompts, target, lengths: [prompt counts], modes, out}
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback

ENV = {"single": {}, "far": {"RESIN_INKLING_FAR_LOOP": "1"}, "farfa": {"RESIN_INKLING_FAR_FA": "1"},
       "single_chunk4096": {}, "farfa_shear": {"RESIN_INKLING_FAR_FA": "1", "RESIN_INKLING_SHEAR_BIAS": "1"},
       "fsl": {"RESIN_INKLING_FAR_FA": "1", "RESIN_INKLING_SHEAR_BIAS": "1", "RESIN_INKLING_LOOP_MIX_ROWS": "1",
               "RESIN_INKLING_SHEAR_PROJECT": "1"}}  # release-farfa-fsl's switches
SWITCHES = ("RESIN_INKLING_FAR_LOOP", "RESIN_INKLING_FAR_FA", "RESIN_INKLING_SHEAR_BIAS", "RESIN_INKLING_SHEAR_PROJECT",
            "RESIN_INKLING_LOOP_MIX_ROWS", "RESIN_INKLING_CONV_ROWS")  # the control: the single loop under another prefill schedule
CHUNK = {"single_chunk4096": 4096}


EXTENT = 1024  # Inkling-2-Mini's global layers' relative-bias extent (config.rel_extent): keys at least this far behind
                # a query are the far region FAR_FA and the far loop take


def where(single, mode_lp, chunk: int, base_chunk: int, top: int = 20) -> dict:
    """Where the differences sit. Token j's logprob comes from the query row at position j - 1 (prompt_logprobs[0] is
    None); that row sees j keys, of which max(0, j - EXTENT) are at least EXTENT behind it (the far region). For the 20
    largest |d|: the token, the query row, its place in its prefill chunk (each prompt starts a fresh chunk: no prefix
    cache), and its far keys; and the mean |d|, mean signed d (mode - single) and positions over 0.5 by far-region
    size and by place in the chunk."""
    import numpy as np

    d = mode_lp - single
    ad = np.abs(d)
    ok = np.isfinite(ad)
    j = np.arange(d.size)
    q = j - 1
    far = np.maximum(j - EXTENT, 0)
    order = np.argsort(np.where(ok, ad, -1.0))[::-1][:top]
    largest = [{"token": int(t), "query": int(q[t]), "in_chunk": int(q[t] % chunk),
                "in_chunk_of_8192": int(q[t] % base_chunk), "far_keys": int(far[t]), "d": round(float(d[t]), 4),
                "single": round(float(single[t]), 4), "mode": round(float(mode_lp[t]), 4)} for t in order if ok[t]]

    def stats(mask):
        m = mask & ok
        return {"positions": int(m.sum()), "abs_mean": round(float(ad[m].mean()), 5) if m.any() else None,
                "signed_mean": round(float(d[m].mean()), 5) if m.any() else None, "over_0.5": int((ad[m] > 0.5).sum())}
    by_far = {"0": stats(far == 0), "1-63": stats((far >= 1) & (far < 64)), "64-1023": stats((far >= 64) & (far < 1024)),
              "1024-8191": stats((far >= 1024) & (far < 8192)), "8192+": stats(far >= 8192)}
    pos = q % chunk
    by_chunk = {"0-63": stats((pos >= 0) & (pos < 64)), "64-1023": stats((pos >= 64) & (pos < 1024)),
                f"1024-{chunk - 1}": stats(pos >= 1024)}
    return {"largest": largest, "by_far_keys": by_far, "by_place_in_chunk": by_chunk}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out: dict = {"modes": {}, "compare": {}}
    try:
        import numpy as np
        import torch
        from deploy.models import create_runner, get_model, prepare_runtime
        from resin import Engine, SamplingParams, SchedulerConfig
        spec = get_model("inkling2-mini")
        torch.cuda.set_device(0)
        prepare_runtime(spec)
        e = cfg["engine"]
        rows = json.load(open(cfg["prompts"]))["targets"][cfg["target"]]
        prompts = []
        for count in cfg["lengths"]:
            ids = [t for r in rows[:count] for t in r["ids"]]
            prompts.append(ids)
        out["prompt_tokens"] = [len(p) for p in prompts]
        got: dict = {}
        for mode in cfg["modes"]:
            for k in SWITCHES:
                os.environ.pop(k, None)
            os.environ.update(ENV[mode])
            t0 = time.time()
            runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=e["context"],
                                   max_batch_size=e["max_batch"], prefill_chunk_size=CHUNK.get(mode, e["chunk"]),
                                   draft_tokens=e["draft_tokens"], gpu_memory_utilization=e["gmu"])
            runner.capture_cuda_graphs()
            bt = getattr(runner.runner_config, "max_batch_tokens", e["chunk"])
            engine = Engine(runner, max_running_requests=e["max_batch"], context_length=e["context"],
                            prefix_cache=False, enable_overlap=True,
                            scheduler_config=SchedulerConfig(max_batch_tokens=bt,
                                                             prefill_chunk_size=CHUNK.get(mode, e["chunk"])))
            got[mode] = []
            for ids in prompts:
                lease = engine.submit(ids, sampling_params=SamplingParams(
                    max_output_tokens=128, temperature=0.0, stop_token_ids=[], prompt_logprobs=True))
                while engine.has_work():
                    engine.step()
                pl = lease.prompt_logprobs or []
                prompt_lp = np.array([np.nan if x is None else x.logprob for x in pl], dtype=np.float64)
                gen = list(map(int, lease.take_result()))
                got[mode].append({"prompt_lp": prompt_lp, "gen": gen})
            out["modes"][mode] = {"env": {k: os.environ.get(k) for k in SWITCHES},
                                  "seconds": round(time.time() - t0, 1)}
            print(f"[far-check] {mode} done in {out['modes'][mode]['seconds']} s", flush=True)
            del engine, runner
            gc.collect()
            torch.cuda.empty_cache()
        base = got.get("single")
        for mode in cfg["modes"]:
            if mode == "single" or not base:
                continue
            rows_out = []
            for i, (a, b) in enumerate(zip(base, got[mode])):
                n = min(len(a["prompt_lp"]), len(b["prompt_lp"]))
                d = np.abs(a["prompt_lp"][:n] - b["prompt_lp"][:n])
                d = d[np.isfinite(d)]
                first = next((j for j, (x, y) in enumerate(zip(a["gen"], b["gen"])) if x != y), None)
                rows_out.append({"prompt_tokens": out["prompt_tokens"][i], "positions": int(d.size),
                                 "prompt_lp_abs_diff_mean": float(d.mean()) if d.size else None,
                                 "prompt_lp_abs_diff_p99": float(np.percentile(d, 99)) if d.size else None,
                                 "prompt_lp_abs_diff_max": float(d.max()) if d.size else None,
                                 "positions_over_0.05": int((d > 0.05).sum()), "positions_over_0.5": int((d > 0.5).sum()),
                                 "prompt_lp_mean_single": float(np.nanmean(a["prompt_lp"][:n])),
                                 "prompt_lp_mean_mode": float(np.nanmean(b["prompt_lp"][:n])),
                                 "gen_first_divergence": first,
                                 **where(a["prompt_lp"][:n], b["prompt_lp"][:n], CHUNK.get(mode, e["chunk"]),
                                         e["chunk"])})
            out["compare"][mode] = rows_out
            print(f"[far-check] {mode} vs single: {json.dumps(rows_out)}", flush=True)
    except BaseException as ex:  # noqa: BLE001
        out["error"] = f"{type(ex).__name__}: {ex}"[:1500]
        out["traceback"] = traceback.format_exc()[-3000:]
    json.dump(out, open(cfg["out"], "w"), indent=1, default=str)
    print(f"[far-check] done error={out.get('error')}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
