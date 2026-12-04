"""Sends one benchmark's token-id prompts to an OpenAI /v1/completions server (vLLM, or our engine's server).

Runs inside the GPU container, only the standard library. Every question is sent with temperature 0 and the suite's
token limit; results go to one JSON line per question. `budget_s`: after this many seconds no new question is sent
(the ones already sent finish), so the answered set is a prefix of the fixed order and not a hand-picked one.
"""
from __future__ import annotations

import http.client
import json
import threading
import time


def ask(port: int, model: str, ids: list[int], max_tokens: int, extra: dict, timeout: float) -> dict:
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, **extra}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
    finally:
        conn.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    d = json.loads(data)
    ch = d["choices"][0]
    return {"text": ch["text"], "finish": ch.get("finish_reason"), "n_out": (d.get("usage") or {}).get("completion_tokens"),
            "n_in": (d.get("usage") or {}).get("prompt_tokens")}


def run(rows: list[dict], *, port: int, model: str, conc: int, out_path: str, extra: dict | None = None,
        budget_s: float = 1e9, timeout: float = 3600) -> dict:
    lock, nxt, t0 = threading.Lock(), [0], time.time()
    fh = open(out_path, "w")
    stats = {"asked": 0, "errors": 0, "out_tokens": 0}

    def worker():
        while True:
            with lock:
                if nxt[0] >= len(rows) or time.time() - t0 > budget_s:
                    return
                i = nxt[0]
                nxt[0] += 1
            row, t = rows[i], time.time()
            rec = {"id": row["id"], "i": i}
            for attempt in range(3):
                try:
                    rec.update(ask(port, model, row["ids"], row["max_tokens"], extra or {}, timeout))
                    rec.pop("error", None)
                    break
                except Exception as e:  # noqa: BLE001 - a failed request is recorded, then retried twice
                    rec["error"] = f"{type(e).__name__}: {e}"[:300]
                    time.sleep(1)
            rec["s"] = round(time.time() - t, 3)
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                stats["asked"] += 1
                stats["errors"] += "error" in rec
                stats["out_tokens"] += rec.get("n_out") or 0

    threads = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    fh.close()
    return {**stats, "of": len(rows), "seconds": round(time.time() - t0, 1), "conc": conc}


def pick(suite: dict, p: dict) -> list[dict]:
    """The plan entry's questions. `as` names a variant of a benchmark: `task` keeps one task, `max_tokens` changes the
    limit (the prompts are the same token ids); `order_seed` submits the same questions in another order (a seeded
    shuffle), which changes which requests share a step and so the engine's batch-dependent numerics, not its algorithm."""
    rows = suite[p["bench"]]
    if p.get("task"):
        rows = [r for r in rows if r["meta"]["task"] == p["task"]]
    if p.get("max_tokens"):
        rows = [{**r, "max_tokens": p["max_tokens"]} for r in rows]
    if p.get("order_seed") is not None:
        import random
        rows = list(rows)
        random.Random(int(p["order_seed"])).shuffle(rows)
    return rows


def session(suite: dict, plan: list[dict], *, port: int, model: str, out_dir: str, commit, extra: dict | None = None,
            log=print) -> list[dict]:
    """Run the plan ([{bench, pass, conc, budget_s}]) in order; results are committed after every benchmark."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    done = []
    for p in plan:
        rows = pick(suite, p)
        try:
            s = run(rows, port=port, model=model, conc=p["conc"], extra=extra, budget_s=p.get("budget_s", 1e9),
                    out_path=f"{out_dir}/{p.get('as', p['bench'])}.pass{p.get('pass', 1)}.jsonl")
        except Exception as e:  # noqa: BLE001 - one benchmark must not cost the others
            s = {"error": f"{type(e).__name__}: {e}"[:500]}
        done.append({**p, **s})
        json.dump(done, open(f"{out_dir}/session.json", "w"), indent=1)
        commit()
        log(f"[bench] {json.dumps(done[-1])}", flush=True)
    return done
