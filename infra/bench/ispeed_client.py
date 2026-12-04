"""Closed-loop client for an OpenAI /v1/completions server: N questions in flight, streamed, so each reply's own speed
and time to first token are measured. Same measures as ispeed_worker.load. Standard library only."""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.request


def pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3) if v else None


def ready(proc, log_path, timeout_s=3000):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}: {open(log_path, errors='replace').read()[-3000:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    raise TimeoutError("server not ready")


def ask(model, row, stop):
    body = {"model": model, "prompt": row["ids"], "max_tokens": row["max_tokens"], "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, "stop_token_ids": [stop], "skip_special_tokens": False}
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=3600)
    rec = {"t0": time.perf_counter(), "n": 0}
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            if d.get("choices") and "first" not in rec:
                rec["first"] = time.perf_counter()
            if d.get("choices"):
                rec["last"] = time.perf_counter()
            if d.get("usage"):
                rec["n"] = d["usage"]["completion_tokens"]
    finally:
        conn.close()
    return rec


def load(rows, conc, model, stop):
    lock, nxt, recs, errors = threading.Lock(), [0], [], []

    def work():
        while True:
            with lock:
                if nxt[0] >= len(rows):
                    return
                i = nxt[0]
                nxt[0] += 1
            try:
                rec = ask(model, rows[i], stop)
                with lock:
                    recs.append(rec)
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors.append(f"{type(e).__name__}: {e}"[:300])

    t0 = time.perf_counter()
    th = [threading.Thread(target=work) for _ in range(conc)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.perf_counter() - t0
    tokens = sum(r["n"] for r in recs)
    speeds = [(r["n"] - 1) / (r["last"] - r["first"]) for r in recs if r["n"] > 8 and r["last"] > r["first"]]
    ttft = [r["first"] - r["t0"] for r in recs if "first" in r]
    # tokens per second while all `conc` were in flight: until the last question was sent
    last_sent = max(r["t0"] for r in recs) if recs else t0
    full = sum(r["n"] * max(0.0, min(last_sent, r["last"]) - r["first"]) / max(1e-9, r["last"] - r["first"]) for r in recs if "last" in r)
    return {"conc": conc, "questions": len(rows), "tokens": tokens, "seconds": round(wall, 2), "tok_s": round(tokens / wall, 1),
            "kept_full_s": round(last_sent - t0, 2), "kept_full_tok_s": round(full / max(1e-9, last_sent - t0), 1),
            "reply_tok_s_median": pct(speeds, 0.5), "reply_tok_s_slowest10": pct(speeds, 0.1),
            "ttft_s_median": pct(ttft, 0.5), "ttft_s_p90": pct(ttft, 0.9), "errors": errors[:3], "n_errors": len(errors)}
