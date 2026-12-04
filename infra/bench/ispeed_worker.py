"""Our Inkling engine, one configuration, its own process: closed-loop loads (N questions in flight) with a record of
every engine step, so a run splits into reading prompts (prefill) and writing tokens (decode) by rows in the batch.

Config: {name, draft, batch, prefix_cache, checkpoint, suite, out, runner: {...}, probe: [prompt lengths],
loads: [{conc, questions, skip}], answers: bool, profile: [[rows, steps]], profile_prefill: [lengths]}
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import traceback


def pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3) if v else None


class Trace:
    """Wraps the runner's two entry points: (seconds at entry, seconds inside, phase, rows, tokens)."""

    def __init__(self, runner):
        self.calls = []
        for name in ("forward", "enqueue"):
            setattr(runner, name, self.wrap(getattr(runner, name)))
        self.depth = 0

    def wrap(self, fn):
        def call(plan, **kw):
            if self.depth:
                return fn(plan, **kw)
            self.depth, t = 1, time.perf_counter()
            try:
                return fn(plan, **kw)
            finally:
                self.depth = 0
                self.calls.append((t, time.perf_counter() - t, "prefill" if int(plan.phase) == 0 or "PREFILL" in str(plan.phase).upper()
                                   else "decode", plan.num_sequences, plan.num_tokens))
        return call


def bucket(n):
    return next(b for b in (1, 2, 4, 8, 16, 32, 48, 63, 64, 128, 256) if n <= b)


def load(engine, trace, SamplingParams, rows, conc, stop, answers=None):
    import torch
    torch.cuda.synchronize()
    trace.calls.clear()
    by_id, recs, leases, nxt = {}, {}, {}, 0
    t0 = time.perf_counter()
    steps = []  # (wall, events, running, waiting)
    while nxt < len(rows) or engine.has_work():
        while nxt < len(rows) and len(by_id) < conc:
            r = rows[nxt]
            lease = engine.submit(r["ids"], sampling_params=SamplingParams(
                max_output_tokens=r["max_tokens"], temperature=0.0, stop_token_ids=stop))
            by_id[lease.request_id] = nxt
            leases[nxt] = lease
            recs[nxt] = {"t0": time.perf_counter(), "n": 0}
            nxt += 1
        s = time.perf_counter()
        evs = engine.step() or []
        e = time.perf_counter()
        for ev in evs:
            i = by_id.get(ev.request_id)
            if i is None:
                continue
            rec = recs[i]
            rec.setdefault("first", e)
            rec["n"] += 1
            rec["last"] = e
            if ev.finished:
                del by_id[ev.request_id]
        steps.append((e - s, len(evs), len(by_id)))
    wall = time.perf_counter() - t0
    if answers is not None:
        for i, r in enumerate(rows):
            ids = [int(x) for x in leases[i].take_result()]
            answers.append({"id": r["id"], "i": i, "ids": ids, "n_out": len(ids), "max": r["max_tokens"]})
    else:
        for lease in leases.values():
            lease.take_result()
    tokens = sum(r["n"] for r in recs.values())
    phases = {}
    for k, (t, inside, phase, n, toks) in enumerate(trace.calls):
        gap = (trace.calls[k + 1][0] if k + 1 < len(trace.calls) else t0 + wall) - t
        key = f"{phase}:{bucket(n)}"
        p = phases.setdefault(key, {"calls": 0, "s": 0.0, "ms": [], "tokens": 0, "rows": 0})
        p["calls"] += 1
        p["s"] += gap
        p["ms"].append(gap * 1000)
        p["tokens"] += toks
        p["rows"] += n
    for p in phases.values():
        ms = p.pop("ms")
        p.update(ms_median=round(st.median(ms), 2), s=round(p["s"], 2))
    speeds = [(r["n"] - 1) / (r["last"] - r["first"]) for r in recs.values() if r["n"] > 8 and r["last"] > r["first"]]
    ttft = [r["first"] - r["t0"] for r in recs.values() if "first" in r]
    full = [(w, e) for w, e, run in steps if run >= conc]
    # the same measure as ispeed_client.load: tokens per second until the last question was sent (all slots busy)
    last_sent = max(r["t0"] for r in recs.values())
    busy = sum(r["n"] * max(0.0, min(last_sent, r["last"]) - r["first"]) / max(1e-9, r["last"] - r["first"])
               for r in recs.values() if "last" in r)
    return {"busy_s": round(last_sent - t0, 2), "busy_tok_s": round(busy / max(1e-9, last_sent - t0), 1),
            "conc": conc, "questions": len(rows), "tokens": tokens, "seconds": round(wall, 2), "tok_s": round(tokens / wall, 1),
            "prompt_tokens": sum(len(r["ids"]) for r in rows), "steps": len(steps),
            "kept_full_s": round(sum(w for w, _ in full), 2), "kept_full_tok_s": round(sum(e for _, e in full) / max(1e-9, sum(w for w, _ in full)), 1),
            "reply_tok_s_median": pct(speeds, 0.5), "reply_tok_s_slowest10": pct(speeds, 0.1),
            "ttft_s_median": pct(ttft, 0.5), "ttft_s_p90": pct(ttft, 0.9),
            "phases": dict(sorted(phases.items(), key=lambda kv: -kv[1]["s"]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out = {"config": {k: v for k, v in cfg.items() if k != "suite"}}

    def save():
        json.dump(out, open(cfg["out"], "w"), indent=1, default=str)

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
        runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=cfg.get("context", 131072),
                               max_batch_size=cfg["batch"], prefill_chunk_size=8192, draft_tokens=cfg["draft"],
                               gpu_memory_utilization=0.9, **cfg.get("runner", {}))
        out["load_s"] = round(time.time() - t0, 1)
        runner.capture_cuda_graphs()
        out["ready_s"] = round(time.time() - t0, 1)
        recipe = create_recipe(spec, cfg["checkpoint"], runner=runner)
        stop = [int(x) for x in recipe.stop_token_ids]
        trace = Trace(runner)
        engine = Engine(runner, max_running_requests=cfg["batch"], context_length=cfg.get("context", 131072),
                        prefix_cache=cfg.get("prefix_cache", False), enable_overlap=True, max_top_logprobs=32,
                        scheduler_config=SchedulerConfig(max_batch_tokens=8192, prefill_chunk_size=8192))
        print(f"[ispeed] {cfg['name']} ready {out['ready_s']} s (load {out['load_s']})", flush=True)
        gsm = json.load(open(cfg["suite"]))["gsm8k"]
        out["prompt_lengths"] = {q: pct([len(r["ids"]) for r in gsm], q) for q in (0.0, 0.1, 0.5, 0.9, 0.999)}
        load(engine, trace, SamplingParams, gsm[-8:], 4, stop)  # warm
        # one prompt at a time: the time to read it, with nothing else running
        out["probe"] = {}
        base = [t for r in gsm[:80] for t in r["ids"]]
        for n in cfg.get("probe", []):
            ms = []
            for k in range(6):
                if cfg.get("prefix_cache"):
                    engine.clear_prefix_cache()
                torch.cuda.synchronize()
                t = time.perf_counter()
                lease = engine.submit(base[k * 37: k * 37 + n], sampling_params=SamplingParams(
                    max_output_tokens=1, temperature=0.0, stop_token_ids=[]))
                while engine.has_work():
                    engine.step()
                ms.append((time.perf_counter() - t) * 1000)
                lease.take_result()
            out["probe"][n] = round(st.median(ms), 2)
        print(f"[ispeed] {cfg['name']} prompt read ms {json.dumps(out['probe'])}", flush=True)
        save()
        out["loads"] = []
        for ld in cfg.get("loads", []):
            rows = gsm[ld.get("skip", 0): ld.get("skip", 0) + ld["questions"]]
            if ld.get("max_tokens"):
                rows = [{**r, "max_tokens": ld["max_tokens"]} for r in rows]
            if cfg.get("prefix_cache"):
                engine.clear_prefix_cache()
            answers = [] if ld.get("answers", True) else None
            res = load(engine, trace, SamplingParams, rows, ld["conc"], stop, answers)
            if answers is not None:
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(os.path.join(cfg["checkpoint"], "tokenizer.json"))
                import grading
                gold, right = {r["id"]: r["gold"] for r in rows}, 0
                with open(os.path.join(os.path.dirname(cfg["out"]), f"gsm8k.c{ld['conc']}.jsonl"), "w") as f:
                    for a in answers:
                        text = tok.decode(a["ids"], skip_special_tokens=False)
                        final = grading.final_text("inkling", text)
                        right += bool(final is not None and grading.gsm8k_last(final, gold[a["id"]]))
                        fin = "stop" if a["ids"] and a["ids"][-1] in stop else ("length" if a["n_out"] >= a["max"] else "stop")
                        f.write(json.dumps({"id": a["id"], "i": a["i"], "text": text,
                                            "finish": fin, "n_out": a["n_out"], "n_in": 0}) + "\n")
                res["right"], res["score"] = right, round(100 * right / max(1, len(rows)), 2)
            out["loads"].append(res)
            save()
            print(f"[ispeed] {cfg['name']} load {json.dumps({k: v for k, v in res.items() if k != 'phases'})}", flush=True)
            print(f"[ispeed] {cfg['name']} phases {json.dumps(dict(list(res['phases'].items())[:8]))}", flush=True)
        out["speculation"] = str(getattr(runner, "speculative_stats", lambda: None)())[:600]
        print(f"[ispeed] {cfg['name']} drafter {out['speculation']}", flush=True)
        for b, steps in cfg.get("profile", []):
            # different prompts in every row, so the rows use different experts as real traffic does
            leases = [engine.submit(gsm[i]["ids"], sampling_params=SamplingParams(
                max_output_tokens=400, temperature=0.0, stop_token_ids=[])) for i in range(b)]
            warm = 0
            while engine.has_work() and warm < 400:
                warm += 1
                if len(engine.step() or []) >= b and warm > 12:
                    break
            for _ in range(10):
                engine.step()
            torch.cuda.synchronize()
            walls = []
            for _ in range(40):
                t = time.perf_counter()
                engine.step()
                walls.append((time.perf_counter() - t) * 1000)
            from torch.profiler import ProfilerActivity, profile as tprof
            with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(steps):
                    engine.step()
                torch.cuda.synchronize()
            kt = W.kernel_table(prof, steps, top=60)
            kt["wall_ms"] = round(st.median(walls), 3)
            out[f"profile_b{b}"] = kt
            for lease in leases:
                engine.cancel(lease)
            while engine.has_work():
                engine.step()
            save()
            print(f"[ispeed] {cfg['name']} profile b{b}: wall {kt['wall_ms']} busy {kt['gpu_busy_ms']} kernels {kt['distinct_kernels']}", flush=True)
        for n in cfg.get("profile_prefill", []):
            from torch.profiler import ProfilerActivity, profile as tprof
            if cfg.get("prefix_cache"):
                engine.clear_prefix_cache()
            with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                lease = engine.submit(base[500: 500 + n], sampling_params=SamplingParams(
                    max_output_tokens=1, temperature=0.0, stop_token_ids=[]))
                while engine.has_work():
                    engine.step()
                torch.cuda.synchronize()
            lease.take_result()
            kt = W.kernel_table(prof, 1, top=60)
            kt["launches"] = sum(k["calls"] for k in kt["kernels"])
            out[f"profile_prefill_{n}"] = kt
            save()
            print(f"[ispeed] {cfg['name']} profile prefill {n}: busy {kt['gpu_busy_ms']} launches {kt['launches']}", flush=True)
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:3000]
        out["traceback"] = traceback.format_exc()[-6000:]
        print(f"[ispeed] {cfg['name']} ERROR {out['error'][:1500]}\n{out['traceback'][-2500:]}", flush=True)
    save()
    print(f"[ispeed] {cfg['name']} done error={out.get('error', '')[:200]}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
