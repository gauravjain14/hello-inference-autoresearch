"""Try it: a model's live endpoint, from the app (the owner, 2026-12-04: "where is the app I can use?").

POST /app/models/{slug}/chat streams the live endpoint's chat completion back to the page. The endpoint is the one the
launch endpoint's newest record says is live for this model (arc/model_results._live), and the request carries the
owner's key, read here from state/launch_keys.json: the key never reaches the browser and is never echoed in an error.
The gateway meters it like any request with that key (infra/launcher/gateway.py).

Limits, on top of the gateway's own: at most MAX_MESSAGES messages of at most MAX_CHARS characters each, max_tokens at
most MAX_TOKENS, at most RATE requests a minute and CONCURRENT at once from this app (429 beyond, with the wait).
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

MAX_MESSAGES = 24
MAX_CHARS = 16_000
MAX_TOKENS = 2048
RATE = 12            # requests a minute from this app
CONCURRENT = 2
TIMEOUT_S = 300.0

_lock = threading.Lock()
_recent: deque = deque()
_active = 0


def key_file() -> Path:
    from arc import ledger
    return ledger.ROOT / "state" / "launch_keys.json"


def owner_key() -> str | None:
    """The owner's key for the launch endpoint (state/launch_keys.json, written by `launch.py keys add`); None if absent
    or revoked."""
    try:
        d = json.loads(key_file().read_text())
    except (OSError, ValueError):
        return None
    k = d.get("owner") if isinstance(d, dict) else None
    if not isinstance(k, dict) or k.get("revoked") or not k.get("key"):
        return None
    return str(k["key"])


def clean(body: dict) -> dict:
    """The request as the endpoint gets it: the messages (roles user/assistant/system, text only, bounded), stream on,
    max_tokens bounded; nothing else from the browser is passed on."""
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or len(msgs) > MAX_MESSAGES:
        raise ValueError(f"send 1 to {MAX_MESSAGES} messages")
    out = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system") or not isinstance(m.get("content"), str):
            raise ValueError("each message needs a role (user, assistant or system) and text content")
        if len(m["content"]) > MAX_CHARS:
            raise ValueError(f"a message is at most {MAX_CHARS:,} characters")
        out.append({"role": m["role"], "content": m["content"]})
    mt = body.get("max_tokens", 1024)
    mt = int(mt) if isinstance(mt, (int, float)) and mt > 0 else 1024
    return {"messages": out, "stream": True, "max_tokens": min(mt, MAX_TOKENS), "stream_options": {"include_usage": True}}


def admit() -> float | None:
    """None when this request may go now; else the seconds to wait (rate or concurrency)."""
    global _active
    now = time.time()
    with _lock:
        while _recent and now - _recent[0] > 60:
            _recent.popleft()
        if _active >= CONCURRENT:
            return 5.0
        if len(_recent) >= RATE:
            return round(60 - (now - _recent[0]), 1)
        _recent.append(now)
        _active += 1
        return None


def release() -> None:
    global _active
    with _lock:
        _active = max(0, _active - 1)


_models: dict = {}


def served_model(url: str, key: str) -> str | None:
    """The model id the endpoint serves (GET /v1/models, as the launch smoke test asks), cached per endpoint."""
    if url in _models:
        return _models[url]
    import httpx
    try:
        r = httpx.get(url.rstrip("/") + "/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=20.0)
        mid = (r.json().get("data") or [{}])[0].get("id") if r.status_code == 200 else None
    except Exception:  # noqa: BLE001
        mid = None
    if mid:
        _models[url] = mid
    return mid


def stream(url: str, key: str, payload: dict, model: str | None):
    """Yield the endpoint's server-sent events as they come (bytes), then one closing event of ours with the measured
    time to first token and the whole time: `data: {"arc": {...}}`. Errors become one `data: {"error": ...}` event
    without the key or the endpoint's headers."""
    import httpx
    t0 = time.time()
    first = None
    try:
        with httpx.Client(timeout=httpx.Timeout(TIMEOUT_S, connect=15.0)) as c:
            model = model or served_model(url, key)
            body = {**payload, **({"model": model} if model else {})}
            with c.stream("POST", url.rstrip("/") + "/v1/chat/completions", json=body,
                          headers={"Authorization": f"Bearer {key}", "Accept": "text/event-stream"}) as r:
                if r.status_code != 200:
                    text = r.read().decode("utf-8", "replace")[:300].replace(key, "<key>")
                    yield f"data: {json.dumps({'error': {'status': r.status_code, 'message': text}})}\n\n".encode()
                    return
                for chunk in r.iter_raw():
                    if first is None and chunk.strip():
                        first = time.time()
                    yield chunk
    except Exception as e:  # noqa: BLE001  (a failure is said, never the key)
        yield f"data: {json.dumps({'error': {'message': f'{type(e).__name__}: {str(e)[:200]}'.replace(key, '<key>')}})}\n\n".encode()
    finally:
        release()
        yield f"data: {json.dumps({'arc': {'ttft_s': round(first - t0, 3) if first else None, 'total_s': round(time.time() - t0, 3)}})}\n\n".encode()
