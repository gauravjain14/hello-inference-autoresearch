"""Our engine on Inkling-2-Mini (1x H200): the same token-id prompts, greedy, through Resin's Engine with the settings
of the qualification run (infra/launcher/resin_worker.py). One result line per question, saved per benchmark."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback


def _attention_read_back() -> dict | None:
    """What Inkling runs with, read from its modules (the same read-back as resin_worker.inkling_attention)."""
    try:
        from resin_models_cuda.inkling2 import attention_sm90 as a
    except ImportError:
        return None
    try:
        from resin_models_cuda.inkling2 import triton as t
    except ImportError:
        t = None
    call = lambda m, name: getattr(m, name)() if m is not None and callable(getattr(m, name, None)) else None  # noqa: E731
    # every RESIN_INKLING_* switch either module declares, with its value in this process
    switches = sorted({v for m in (a, t) if m is not None for v in vars(m).values()
                       if isinstance(v, str) and v.startswith("RESIN_INKLING_")})
    return {"far_loop": call(a, "far_loop"), "far_fa": call(a, "far_fa"), "shear_bias": call(a, "shear_on"),
            "shear_project": call(a, "shear_project_on"), "loop_mix_rows": call(t, "loop_mix_rows"),
            "conv_rows": call(t, "conv_rows"),
            "far_fa_calls": (getattr(a, "FAR_FA_CALLS", None) or [None])[0],
            "env": {k: os.environ.get(k) for k in switches}}



def _rule() -> str:
    """The speculative verification rule the engine runs (resin.backend.cuda.verification.rule)."""
    from resin.backend.cuda import verification
    return verification.rule()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    out_dir = cfg["out_dir"]
    meta = {"engine": cfg["engine"], "session": []}

    def save():
        json.dump(meta, open(f"{out_dir}/worker.json", "w"), indent=1, default=str)

    t0 = time.time()
    try:
        import torch
        from deploy.models import create_recipe, create_runner, get_model, prepare_runtime
        from resin import Engine, SamplingParams, SchedulerConfig
        from tokenizers import Tokenizer
        import client
        e = cfg["engine"]
        spec = get_model("inkling2-mini")
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        prepare_runtime(spec)
        runner = create_runner(spec, cfg["checkpoint"], device="cuda:0", context_length=e["context"],
                               max_batch_size=e["max_batch"], prefill_chunk_size=e["chunk"],
                               draft_tokens=e["draft_tokens"], gpu_memory_utilization=e["gmu"])
        runner.capture_cuda_graphs()
        recipe = create_recipe(spec, cfg["checkpoint"], runner=runner)
        batch_tokens = getattr(runner.runner_config, "max_batch_tokens", e["chunk"])
        tier = {}
        if float(e.get("prefix_cache_storage_gb") or 0) > 0:  # a host prefix tier, as resin_worker.host_tier builds it
            from resin import MemoryCacheStorage
            tier = {"prefix_cache_storage": MemoryCacheStorage(max_bytes=int(float(e["prefix_cache_storage_gb"]) * 2**30)),
                    "prefix_cache_storage_policy": e.get("prefix_cache_storage_policy") or "write_through"}
        engine = Engine(runner, max_running_requests=e["max_batch"], context_length=e["context"],
                        prefix_cache=e["prefix_cache"], enable_overlap=e["enable_overlap"], max_top_logprobs=32,
                        scheduler_config=SchedulerConfig(max_batch_tokens=batch_tokens, prefill_chunk_size=e["chunk"]),
                        **tier)
        if e.get("decode_turns"):  # a named setting's decode turns, as the product's worker applies them on one GPU
            from resin import BatchPhase
            from resin.backend.decode_turns import DecodeTurns, EngineTurns
            engine = EngineTurns(engine, DecodeTurns(int(e["decode_turns"][0]), bool(e["decode_turns"][1])),
                                 prefill=BatchPhase.PREFILL, decode=BatchPhase.DECODE)
        # read back what this engine runs with, for the record: the turns, and the switches read from the environment
        turns = getattr(engine, "decode_turns", None)
        meta["read_back"] = {"decode_turns": None if turns is None else [turns.decode_steps_per_prefill,
                                                                         turns.decode_on_prefilling_ranks],
                             "env": {k: os.environ.get(k) for k in ("RESIN_INKLING_FAR_LOOP", "RESIN_STACK_SHORT_FIRST",
                                                                     "RESIN_SPEC_VERIFY", "RESIN_INKLING_FAR_FA")},
                             "spec_verify": _rule(),
                             "attention": _attention_read_back(),
                             "prefix_cache_storage": ({"gb": float(e["prefix_cache_storage_gb"]),
                                                       "policy": tier["prefix_cache_storage_policy"]} if tier else None)}
        tok = Tokenizer.from_file(os.path.join(cfg["checkpoint"], "tokenizer.json"))
        stop = [int(x) for x in recipe.stop_token_ids]
        meta.update(device=torch.cuda.get_device_name(0), ready_s=round(time.time() - t0, 1), stop_token_ids=stop,
                    max_batch_tokens=batch_tokens, runner=str(getattr(runner, "benchmark_metadata", ""))[:1500])
        assert stop == [cfg["stop"]], (stop, cfg["stop"])
        save()
        suite = json.load(open(cfg["suite"]))
        if e.get("http"):  # the same questions through the product's HTTP server (chat), graded the same way
            meta["http"] = http_session(engine, recipe, tok, suite, cfg["plan"], out_dir, meta, save)
            meta["done"] = True
            save()
            os._exit(0)
        for p in cfg["plan"]:
            rows, t = client.pick(suite, p), time.time()
            leases = []
            for r in rows:
                leases.append(engine.submit(r["ids"], sampling_params=SamplingParams(
                    max_output_tokens=r["max_tokens"], temperature=0.0, stop_token_ids=stop)))
            outs: dict[int, list[int]] = {}
            while engine.has_work():
                engine.step()
            n_tok = 0
            with open(f"{out_dir}/{p.get('as', p['bench'])}.pass{p['pass']}.jsonl", "w") as f:
                for i, (r, lease) in enumerate(zip(rows, leases)):
                    ids = [int(x) for x in lease.take_result()]
                    n_tok += len(ids)
                    fin = "stop" if ids and ids[-1] in stop else ("length" if len(ids) >= r["max_tokens"] else "stop")
                    f.write(json.dumps({"id": r["id"], "i": i, "text": tok.decode(ids, skip_special_tokens=False),
                                        "finish": fin, "n_out": len(ids), "n_in": len(r["ids"])}) + "\n")
            meta["session"].append({**p, "asked": len(rows), "of": len(rows), "errors": 0, "out_tokens": n_tok,
                                    "seconds": round(time.time() - t, 1)})
            engine.clear_prefix_cache()
            save()
            print(f"[bench] {json.dumps(meta['session'][-1])}", flush=True)
            open(f"{out_dir}/progress", "a").write(p.get("as", p["bench"]) + "\n")
    except BaseException as ex:  # noqa: BLE001
        meta["error"] = f"{type(ex).__name__}: {ex}"[:2000]
        meta["traceback"] = traceback.format_exc()[-5000:]
        save()
        raise
    meta["http_check"] = http_check(engine, recipe)  # the gate's engine must also be one the product can serve
    meta["done"] = True
    save()
    os._exit(0)


USER = "<|message_user|><|content_text|>"


def http_session(engine, recipe, tok, suite, plan, out_dir, meta, save, port: int = 8124) -> dict:
    """Each plan's questions through resin.server.HttpServer's /v1/chat/completions on this engine, as the product serves
    it. The server has no token-id completions route, so each question goes as its user message (taken from the suite's
    own ids; the recipe adds the thinking-effort line itself, default 0.9, as the suite's template did), and each reply's
    prompt length is checked against the suite's (`len_match`). The reply is written back in the raw form the grader
    reads: thinking, then <|content_text|> answer <|end_message|> when an answer was reached."""
    import http.client
    import threading

    import client
    from resin.server import HttpServer
    server = HttpServer(engine, recipe=recipe, model="inkling")
    errors: list = []
    thread = threading.Thread(target=lambda: _serve(server, port, errors), daemon=True)
    thread.start()
    for _ in range(1000):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                break
        except OSError:
            time.sleep(0.05)
    out = {"served_by": type(server._coordinator).__name__ if server._coordinator else "native engine actor", "plans": []}
    try:
        for p in plan:
            rows, t, lock, nxt = client.pick(suite, p), time.time(), threading.Lock(), [0]
            res: list = [None] * len(rows)

            def work():
                while True:
                    with lock:
                        if nxt[0] >= len(rows):
                            return
                        i = nxt[0]
                        nxt[0] += 1
                    r = rows[i]
                    text = tok.decode(r["ids"], skip_special_tokens=False)
                    user = text.split(USER, 1)[1].split("<|end_message|>", 1)[0] if USER in text else None
                    rec = {"id": r["id"], "i": i, "n_ids": len(r["ids"])}
                    if user is None:
                        res[i] = {**rec, "error": "no user message in the suite's prompt"}
                        continue
                    body = {"model": "inkling", "messages": [{"role": "user", "content": user}],
                            "max_tokens": r["max_tokens"], "temperature": 0.0}
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=7200)
                        c.request("POST", "/v1/chat/completions", body=json.dumps(body),
                                  headers={"Content-Type": "application/json"})
                        resp = c.getresponse()
                        d = json.loads(resp.read() or b"{}")
                        if resp.status != 200:
                            raise RuntimeError(f"HTTP {resp.status}: {str(d)[:200]}")
                        ch, u = d["choices"][0], d.get("usage") or {}
                        m = ch.get("message") or {}
                        answer = m.get("content")
                        raw = (m.get("reasoning_content") or "") + (f"<|content_text|>{answer}<|end_message|>" if answer else "")
                        res[i] = {**rec, "text": raw, "finish": ch.get("finish_reason"), "n_out": u.get("completion_tokens"),
                                  "n_in": u.get("prompt_tokens"), "len_match": u.get("prompt_tokens") == len(r["ids"])}
                    except Exception as ex:  # noqa: BLE001 - recorded; the grader counts it wrong
                        res[i] = {**rec, "error": f"{type(ex).__name__}: {ex}"[:300]}

            threads = [threading.Thread(target=work) for _ in range(int(p["conc"]))]
            [x.start() for x in threads]
            [x.join() for x in threads]
            with open(f"{out_dir}/{p.get('as', p['bench'])}.pass{p['pass']}.jsonl", "w") as f:
                for r in res:
                    f.write(json.dumps(r) + "\n")
            s = {**p, "asked": len(rows), "of": len(rows), "errors": sum("error" in r for r in res),
                 "len_match": sum(bool(r.get("len_match")) for r in res), "out_tokens": sum(r.get("n_out") or 0 for r in res),
                 "seconds": round(time.time() - t, 1), "via": "http chat"}
            out["plans"].append(s)
            meta["session"].append(s)
            save()
            print(f"[bench] {json.dumps(s)}", flush=True)
            open(f"{out_dir}/progress", "a").write(p.get("as", p["bench"]) + "\n")
    finally:
        server.shutdown()
        thread.join(timeout=60)
    if errors:
        out["server_error"] = str(errors[0])[:500]
    return out


def http_check(engine, recipe, port: int = 8123) -> dict:
    """Serve one chat request through the product's HTTP server (resin.server.HttpServer) on the engine this session
    measured, as the product's worker serves it. The quality runs drive the engine directly, so without this a setting
    could pass its gate on an engine the server refuses (release-combined, 2026-12-03: 'EngineTurns' object is not an
    instance of 'Engine')."""
    import http.client
    import threading

    from resin.server import HttpServer
    out: dict = {"ok": False}
    try:
        server = HttpServer(engine, recipe=recipe, model="check")
    except BaseException as e:  # noqa: BLE001 - the failure is the result
        return {**out, "error": f"{type(e).__name__}: {e}"[:500]}
    errors: list = []
    thread = threading.Thread(target=lambda: _serve(server, port, errors), daemon=True)
    thread.start()
    try:
        for _ in range(500):
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                time.sleep(0.05)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        body = {"model": "check", "messages": [{"role": "user", "content": "What is 2 + 3? Answer with the number."}],
                "max_tokens": 256, "temperature": 0.0}
        c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = json.loads(r.read() or b"{}")
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        out.update(ok=r.status == 200 and bool(text), status=r.status, text=text[-200:],
                   served_by=type(server._coordinator).__name__ if server._coordinator else "native engine actor")
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:500]
    finally:
        server.shutdown()
        thread.join(timeout=30)
    if errors:
        out["server_error"] = str(errors[0])[:500]
        out["ok"] = False
    return out


def _serve(server, port, errors):
    try:
        server.serve(port=port)
    except BaseException as e:  # noqa: BLE001
        errors.append(e)


if __name__ == "__main__":
    sys.exit(main())
