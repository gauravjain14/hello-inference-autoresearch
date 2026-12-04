"""The launch endpoint's front door (the owner, 2026-12-04: an OpenAI-compatible endpoint behind per-key auth, with
per-key usage metering and a price per 1M tokens). It runs in the serving container beside the engine
(infra/launcher/serve_app.py with gateway on): the engine listens on loopback, this listens on the served port.
Standard library only, as infra/launcher/router.py, so the job image's Python runs it.

- Keys. Every path but GET /health and GET /v1/pricing needs `Authorization: Bearer <key>`. A key is checked by its
  sha256 against the key store (infra/launcher/launch.py `keys add` writes it; the plaintext is shown once and never
  stored). A revoked or unknown key gets 401 in OpenAI's error shape. The client's Authorization header never reaches
  the engine.
- Routes. GET /v1/models, POST /v1/chat/completions and POST /v1/responses go to the engine as they are, except that a
  streamed chat completion always asks the engine for its usage (stream_options.include_usage); when the client did
  not ask, that usage-only chunk is metered and not relayed, so the client sees what OpenAI would send it.
- Metering. One record per request, after its last byte: t, key id and name, path, model, stream, status, prompt,
  cached and output tokens (the engine's own usage: prompt_tokens, prompt_tokens_details.cached_tokens,
  completion_tokens; the Responses API's input/output names likewise), seconds to the first byte and in all, and the
  price the price card gives it. A request the engine answers with no usage is metered with tokens null and says so.
  Records go to `Meter` (a JSONL file per container on the gateway volume; the container commits it), and
  GET /v1/usage returns the caller's own totals from this container.
- Health. GET /health: 200 {"status": "ok", ...} when the engine's /health answers 200, else 503.
- Limits (the lead's review, 2026-12-04). A request's key is checked before its body is read; a body is read only when
  its Content-Length is a non-negative integer at most MAX_BODY (the engine's own body limit: 413 above it, 400 when it
  is missing or not a number), and never past it. Only known keys are cached (an LRU of KEY_CACHE); an unknown key is
  looked up each time. A client (its address as Modal's proxy appends it to X-Forwarded-For) that gets AUTH_FAILS 401s
  within AUTH_WINDOW_S gets 429 until the window passes. At most MAX_CONNECTIONS connections are served at once (503
  beyond), and a connection that sends nothing for SOCKET_TIMEOUT_S is closed. Anything a request raises is answered
  500 with no detail (it goes to the container's log).
"""
from __future__ import annotations

import collections
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FORWARD = {("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/responses")}
OPEN = {("GET", "/health"), ("GET", "/v1/pricing"), ("GET", "/"), ("GET", "/v1")}
PUBLIC_HEALTH = ("model", "version", "claim")  # all /health says (with its status) to anyone: no path, app id or commit;
#                                               the release's full record is /v1/release, for any valid key
HOP = ("host", "content-length", "transfer-encoding", "connection", "keep-alive", "authorization", "te", "upgrade",
       "proxy-connection", "trailer")
UPSTREAM_TIMEOUT_S = 3600.0
MAX_BODY = 32 * 1024 * 1024  # the engine's own request-body limit (resin-http lib.rs, DefaultBodyLimit 32 MiB): a 1M-token
#                             context is ~4-8 MiB of JSON text, and nothing larger reaches the engine anyway
KEY_CACHE = 4096  # known keys kept (LRU); unknown ones are never kept
AUTH_FAILS, AUTH_WINDOW_S, AUTH_CLIENTS = 20, 60.0, 65536  # 401s per client per window; clients tracked (LRU)
MAX_CONNECTIONS = 256  # served at once; the engine runs at most its max_batch requests, the rest wait in its queue
SOCKET_TIMEOUT_S = 120.0  # a connection silent this long is closed (a stream's chunks come every few ms)


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _error(status: int, message: str, code: str) -> bytes:
    return json.dumps({"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error",
                                 "code": code}}).encode()


INTERNAL_HOST = re.compile(r"^(\d{1,3}(\.\d{1,3}){3}|\[[0-9a-fA-F:]+\]|localhost)(:\d+)?$")


def public_base(headers, configured: str | None) -> str:
    """The address a person reached this endpoint at, for the links on its landing page: the proxy's X-Forwarded-Host,
    else the deployer's public URL (ARC_SERVE_PUBLIC_URL), else a Host that is a name; never a container's internal
    address (2026-12-04 06:09: Modal's proxy sent Host 172.20.3.132:18100, which the page showed); else relative."""
    fwd = (headers.get("X-Forwarded-Host") or "").split(",")[0].strip()
    if fwd and not INTERNAL_HOST.match(fwd):
        return f"https://{fwd}"
    if configured:
        return configured.rstrip("/")
    host = (headers.get("Host") or "").split(",")[0].strip()
    return f"https://{host}" if host and not INTERNAL_HOST.match(host) else ""


def landing(info: dict, base: str) -> dict:
    """What GET / and GET /v1 tell anyone: the model, its measured claim, how to call it. Nothing internal. `base`:
    public_base (a scheme and host, or "" for relative links)."""
    model = info.get("model") or "the model"
    base = base if "://" in base or not base else f"https://{base}"
    return {"model": model, "claim": info.get("claim"), "api": "OpenAI-compatible API. Every request needs a key",
            "auth": "Authorization: Bearer <your key>", "health": f"{base}/health",
            "example": (f"curl {base}/v1/chat/completions \\\n  -H \"Authorization: Bearer $ARC_API_KEY\" "
                        f"-H \"Content-Type: application/json\" \\\n  -d '{{\"model\": \"{model}\", "
                        f"\"messages\": [{{\"role\": \"user\", \"content\": \"Hello\"}}]}}'")}


# The app's design language, its tokens copied from app/src/styles/frontier.css (main 2941e1cd; docs/design_direction.md):
# Apple neutrals, the one accent for ours, large tight display type, hairlines. Light and dark follow the reader's system.
LANDING_CSS = """
:root {
  --fx-font: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Helvetica Neue", Helvetica, Arial, sans-serif;
  --fx-mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
  --fx-s1: 8px; --fx-s2: 16px; --fx-s3: 24px; --fx-s4: 32px; --fx-s6: 48px; --fx-s8: 64px; --fx-s12: 96px; --fx-s16: 128px;
  --fx-bg: #ffffff; --fx-surface: #f5f5f7; --fx-ink: #1d1d1f; --fx-ink-2: #6e6e73; --fx-ink-3: #6e6e73;
  --fx-line: rgba(0, 0, 0, 0.08); --fx-accent: #2f5bff; --fx-accent-soft: rgba(47, 91, 255, 0.14); --fx-ref: #c7c7cc;
  --fx-ease: cubic-bezier(.2, .7, .2, 1);
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) { :root {
  --fx-bg: #000000; --fx-surface: #1c1c1e; --fx-ink: #f5f5f7; --fx-ink-2: #a1a1a6; --fx-ink-3: #86868b;
  --fx-line: rgba(255, 255, 255, 0.12); --fx-accent: #6e8bff; --fx-accent-soft: rgba(110, 139, 255, 0.2); --fx-ref: #48484a;
} }
* { box-sizing: border-box; }
body { margin: 0; background: var(--fx-bg); color: var(--fx-ink); font-family: var(--fx-font); -webkit-font-smoothing: antialiased;
  font-variant-numeric: tabular-nums; }
.fx-wrap { max-width: 1040px; margin: 0 auto; padding: var(--fx-s12) var(--fx-s4) var(--fx-s16); }
.fx-status { display: flex; align-items: center; flex-wrap: wrap; gap: var(--fx-s2); }
.fx-pill { display: inline-flex; align-items: center; height: 32px; padding: 0 14px; border-radius: 999px; font-size: 14px;
  font-weight: 500; background: var(--fx-surface); color: var(--fx-ink); }
.fx-pill::before { content: ""; width: 8px; height: 8px; margin-right: 8px; border-radius: 50%; background: var(--fx-ink-2); }
.fx-pill.is-ready::before { background: var(--fx-accent); }
.fx-eyebrow { font-family: var(--fx-mono); font-size: 13px; letter-spacing: 0.02em; color: var(--fx-ink-2); text-transform: uppercase; }
.fx-title { margin: var(--fx-s3) 0 0; max-width: 820px; font-size: 64px; line-height: 1.05; font-weight: 600; letter-spacing: -0.035em; }
.fx-lede { margin: var(--fx-s4) 0 0; max-width: 680px; font-size: 28px; line-height: 1.3; font-weight: 400; letter-spacing: -0.015em; }
.fx-lede strong { font-weight: 600; color: var(--fx-accent); }
.fx-sec { margin-top: var(--fx-s12); }
.fx-sec h2 { margin: 0; font-size: 40px; line-height: 1.1; font-weight: 600; letter-spacing: -0.03em; }
.fx-sub { margin: var(--fx-s2) 0 0; max-width: 640px; font-size: 17px; line-height: 1.47; color: var(--fx-ink-2); }
.fx-sub code { font-family: var(--fx-mono); font-size: 15px; color: var(--fx-ink); }
.fx-code { margin: var(--fx-s4) 0 0; padding: var(--fx-s3); background: var(--fx-surface); border-radius: 14px; overflow-x: auto;
  font-family: var(--fx-mono); font-size: 13px; line-height: 1.6; color: var(--fx-ink); white-space: pre; }
.fx-facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: var(--fx-s8); border-top: 1px solid var(--fx-line); }
.fx-fact { padding: var(--fx-s3) var(--fx-s3) 0 0; min-width: 0; }
.fx-fact + .fx-fact { padding-left: var(--fx-s3); border-left: 1px solid var(--fx-line); }
.fx-fact-l { font-size: 13px; color: var(--fx-ink-2); }
.fx-fact-v { margin-top: var(--fx-s1); font-family: var(--fx-mono); font-size: 15px; color: var(--fx-ink); overflow-wrap: anywhere; }
.fx-fact-v a { color: var(--fx-accent); text-decoration: none; }
.fx-fact-v a:hover { text-decoration: underline; }
.fx-in { animation: fx-rise 600ms var(--fx-ease) both; }
.fx-wrap > .fx-in:nth-child(2) { animation-delay: 60ms; } .fx-wrap > .fx-in:nth-child(3) { animation-delay: 120ms; }
@keyframes fx-rise { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .fx-in { animation: none; } }
@media (max-width: 720px) {
  .fx-wrap { padding: var(--fx-s8) var(--fx-s3) var(--fx-s12); }
  .fx-title { font-size: 40px; }
  .fx-lede { font-size: 21px; }
  .fx-sec { margin-top: var(--fx-s8); }
  .fx-sec h2 { font-size: 32px; }
  .fx-code { padding: var(--fx-s2); white-space: pre-wrap; overflow-wrap: anywhere; }
  .fx-facts { grid-template-columns: minmax(0, 1fr); margin-top: var(--fx-s6); }
  .fx-fact, .fx-fact + .fx-fact { display: flex; justify-content: space-between; align-items: baseline; gap: var(--fx-s2);
    padding: var(--fx-s2) 0; border-left: 0; }
  .fx-fact + .fx-fact { border-top: 1px solid var(--fx-line); }
  .fx-fact-v { margin-top: 0; font-size: 14px; }
}
"""


def landing_html(d: dict, ready: bool = True) -> bytes:
    """The landing page in the app's design language (LANDING_CSS): the model as the title, its measured claim as the
    one line (the figure in the accent), how to call it, where the status is. Nothing internal."""
    import html as H
    import re
    e = lambda x: H.escape(str(x or ""))  # noqa: E731
    model = str(d.get("model") or "")
    name = model.split("/")[-1] or model
    claim = ""
    if d.get("claim"):
        m = re.match(r"^(\d+%(?: to \d+%)? faster|Up to \d+% faster|As fast)( .*)$", d["claim"])
        claim = (f'<p class="fx-lede"><strong>{e(m.group(1))}</strong>{e(m.group(2))}.</p>' if m
                 else f'<p class="fx-lede">{e(d["claim"])}.</p>')
    health = e(d.get("health") or "/health")
    facts = [("Chat", "/v1/chat/completions"), ("Responses", "/v1/responses"), ("Models", "/v1/models")]
    facts_html = "".join(f'<div class="fx-fact"><div class="fx-fact-l">{k}</div><div class="fx-fact-v">{v}</div></div>'
                         for k, v in facts)
    facts_html += (f'<div class="fx-fact"><div class="fx-fact-l">Status</div>'
                   f'<div class="fx-fact-v"><a href="{health}">/health</a></div></div>')
    pill = ('<span class="fx-pill is-ready">Running</span>' if ready else '<span class="fx-pill">Starting</span>')
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{e(name)}</title><style>{LANDING_CSS}</style></head><body><main class=\"fx-wrap\">"
            f'<header class="fx-in"><div class="fx-status"><span class="fx-eyebrow">{e(model)}</span>{pill}</div>'
            f'<h1 class="fx-title">{e(name)}</h1>{claim}</header>'
            f'<section class="fx-sec fx-in"><h2>Call it</h2>'
            f'<p class="fx-sub">{e(d.get("api"))}; put yours in <code>$ARC_API_KEY</code> and run:</p>'
            f'<pre class="fx-code">{e(d.get("example"))}</pre></section>'
            f'<div class="fx-facts fx-in">{facts_html}</div>'
            "</main></body></html>").encode()


TOKEN_EVENTS = ("response.output_text.delta", "response.reasoning_text.delta", "response.reasoning_summary_text.delta",
                "response.function_call_arguments.delta", "response.refusal.delta")


def carries_token(obj: dict) -> bool:
    """Whether a streamed event carries output (a token or more): a chat delta with content, reasoning, a tool call or a
    refusal, a completion's text, or a Responses delta event. The first chunk of a chat stream (its role, no content)
    does not: its time is first_byte_s, never first_token_s."""
    if not isinstance(obj, dict):
        return False
    if obj.get("type") in TOKEN_EVENTS:
        return bool(obj.get("delta"))
    for c in obj.get("choices") or []:
        d = (c or {}).get("delta") or {}
        if any(d.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls", "refusal")) or c.get("text"):
            return True
    return False


TEXT_MAX_CHARS = 65536  # a captured prompt or answer is cut here (a debugging aid, not an archive)


class Answer:
    """What an answer said, for the meter's output-sanity fields: whether it had any non-whitespace content or tool
    call (empty_answer), and why it stopped (finish_reason: the first choice's, or a Responses status). With `capture`
    (a key that opted in to text capture), its text too, up to TEXT_MAX_CHARS."""

    def __init__(self, capture: bool = False):
        self.said, self.finish, self.capture, self.parts, self.n = False, None, capture, [], 0

    def _keep(self, text) -> None:
        if self.capture and text and self.n < TEXT_MAX_CHARS:
            t = str(text)[: TEXT_MAX_CHARS - self.n]
            self.parts.append(t)
            self.n += len(t)

    def text(self) -> str:
        return "".join(self.parts)

    def take(self, obj: dict) -> None:
        if not isinstance(obj, dict):
            return
        if obj.get("type") in ("response.output_text.delta", "response.refusal.delta"):
            self._keep(obj.get("delta"))
        if obj.get("type") in TOKEN_EVENTS and str(obj.get("delta") or "").strip():
            self.said = True
        if obj.get("type") in ("response.completed", "response.incomplete") and isinstance(obj.get("response"), dict):
            r = obj["response"]
            self.finish = ((r.get("incomplete_details") or {}).get("reason") or r.get("status") or self.finish)
            for item in r.get("output") or []:
                for c in (item or {}).get("content") or []:
                    if str((c or {}).get("text") or "").strip():
                        self.said = True
        if isinstance(obj.get("output"), list) and obj.get("object") == "response":  # a Responses body
            self.take({"type": "response.completed", "response": obj})
        for c in obj.get("choices") or []:
            c = c or {}
            m = c.get("delta") or c.get("message") or {}
            self._keep(m.get("content") or c.get("text"))
            if str(m.get("content") or c.get("text") or "").strip() or m.get("tool_calls"):
                self.said = True
            if c.get("finish_reason"):
                self.finish = c["finish_reason"]

    def fields(self) -> dict:
        return {"empty_answer": not self.said, "finish_reason": self.finish}


def _autoscale():
    try:
        from infra.launcher import autoscale
    except ImportError:  # in the container the launcher's files are one flat folder
        import autoscale
    return autoscale


INTERNAL_KEYS = ("autoscaler",)  # the key names that may read the router's load (GET /internal/load)


def canary_bucket(key_id: str, salt: str) -> float:
    """A key's place in [0, 1) for a canary (infra/launcher/canary.py bucket, by the key's id)."""
    return int(hashlib.sha256((salt + key_id).encode()).hexdigest()[:8], 16) / 2 ** 32


def token_timing(times: list[float], output_tokens: int | None) -> dict:
    """A stream's output timing from the times (seconds since the request came) of its token-carrying events:
    first_token_s (TTFT); the gaps between those events, p50 and p95 (ITL as the client sees it: a chunk can carry more
    than one token, so this is per chunk); and TPOT, the mean time per output token after the first (from the usage)."""
    out = {"first_token_s": round(times[0], 4) if times else None, "token_chunks": len(times)}
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    if gaps:
        pick = lambda q: gaps[min(len(gaps) - 1, max(0, int(round(q * len(gaps) + 0.5)) - 1))]  # noqa: E731 - nearest rank
        out.update(itl_p50_s=round(pick(0.50), 4), itl_p95_s=round(pick(0.95), 4), itl_basis="between token chunks")
    if times and output_tokens and output_tokens > 1:
        out["tpot_s"] = round((times[-1] - times[0]) / (output_tokens - 1), 5)
    return out


def usage_of(obj: dict | None) -> dict | None:
    """The engine's usage, in one shape: {prompt, cached, output}. Chat completions' names or the Responses API's."""
    if not isinstance(obj, dict):
        return None
    u = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
    if u is None and isinstance(obj.get("response"), dict):  # a Responses stream's response.completed event
        u = obj["response"].get("usage") if isinstance(obj["response"].get("usage"), dict) else None
    if u is None:
        return None
    if "prompt_tokens" in u or "completion_tokens" in u:
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        return {"prompt": u.get("prompt_tokens"), "cached": cached, "output": u.get("completion_tokens")}
    if "input_tokens" in u or "output_tokens" in u:
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens")
        return {"prompt": u.get("input_tokens"), "cached": cached, "output": u.get("output_tokens")}
    return None


def charge(usage: dict | None, card: dict) -> float | None:
    """What the owner's price gives a request: (prompt - cached) input tokens, cached input tokens and output tokens,
    each at its rate per 1M tokens. None while no price is set (card["price"] null): the tokens are metered anyway."""
    price = (card or {}).get("price")
    if not isinstance(price, dict) or not usage or usage.get("prompt") is None or usage.get("output") is None:
        return None
    cached = usage.get("cached") or 0
    usd = ((usage["prompt"] - cached) * price["usd_per_1m_input"] + cached * price["usd_per_1m_cached_input"]
           + usage["output"] * price["usd_per_1m_output"]) / 1e6
    return round(usd, 8)


class Keys:
    """Key hash -> {id, name, revoked}. `lookup(hash)` reads the store (a modal.Dict in the container; any mapping in
    tests); answers are kept for `ttl_s` (a revoked key stops working within that)."""

    def __init__(self, lookup, ttl_s: float = 30.0, size: int = KEY_CACHE):
        self.lookup, self.ttl_s, self.size = lookup, ttl_s, size
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.lock = threading.Lock()

    def check(self, key: str) -> dict | None:
        h = key_hash(key)
        now = time.time()
        with self.lock:
            hit = self.cache.get(h)
            if hit:
                self.cache.move_to_end(h)
        if hit and now - hit[0] < self.ttl_s:
            rec = hit[1]
        else:
            try:
                rec = self.lookup(h)
            except Exception:  # noqa: BLE001 - a store that can't be read admits no one
                rec = None
            with self.lock:
                if isinstance(rec, dict) and not rec.get("revoked"):  # only known keys are kept
                    self.cache[h] = (now, rec)
                    self.cache.move_to_end(h)
                    while len(self.cache) > self.size:
                        self.cache.popitem(last=False)
                else:
                    self.cache.pop(h, None)
        if not isinstance(rec, dict) or rec.get("revoked"):
            return None
        return {"id": rec.get("id") or h[:12], "name": rec.get("name"), "limits": rec.get("limits") or {},
                "capture": rec.get("capture") or None}


# ---- per-key limits ----------------------------------------------------------------------------------------------
LIMITS = {  # name: (type, what it counts) -- each stored with its key in the hash store (launch.py keys_limits)
    "requests_per_minute": (int, "requests in the last 60 seconds"),
    "concurrent_requests": (int, "requests in flight at once"),
    "tokens_per_day": (int, "prompt and output tokens since 00:00 UTC"),
    "usd_per_day": (float, "spend since 00:00 UTC, at the owner's price (only once a price is set)"),
    "usd_per_month": (float, "spend since the 1st of the month UTC, at the owner's price (only once a price is set)"),
}


def limits_checked(d: dict | None) -> dict:
    """A key's limits as stored: known names only, each a non-negative number (None or a missing name: no limit)."""
    out = {}
    for k, v in (d or {}).items():
        if k not in LIMITS:
            raise ValueError(f"unknown limit {k!r}; the limits are {sorted(LIMITS)}")
        if v is None:
            continue
        typ = LIMITS[k][0]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or (typ is int and v != int(v)):
            raise ValueError(f"{k}: a non-negative {'whole number' if typ is int else 'number'}, or null")
        out[k] = typ(v)
    return out


def _utc(now: float, fmt: str) -> str:
    return time.strftime(fmt, time.gmtime(now))


def _next_day(now: float) -> float:
    import calendar
    g = time.gmtime(now)
    return calendar.timegm((g.tm_year, g.tm_mon, g.tm_mday, 0, 0, 0)) + 86400


def _next_month(now: float) -> float:
    import calendar
    g = time.gmtime(now)
    y, m = (g.tm_year + 1, 1) if g.tm_mon == 12 else (g.tm_year, g.tm_mon + 1)
    return calendar.timegm((y, m, 1, 0, 0, 0))


class Limits:
    """Per-key limits, enforced at the door: a request over one is refused (429) with the limit named and when it
    resets. The counts live in `store` (a modal.Dict in the container, any mapping in tests) under
    "limits-state:<key id>", read at a key's first request and written behind every `flush_s` and at exit, so a
    restarted container goes on from them (at most `flush_s` of counts can be lost with a container that dies). The
    requests in flight are this container's (the endpoint runs one). A request is admitted while the day's tokens or
    spend are below the limit; its own tokens then count."""

    def __init__(self, store, clock=time.time, flush_s: float = 1.0):
        self.store, self.clock, self.flush_s = store, clock, flush_s
        self.state: dict[str, dict] = {}
        self.inflight: collections.Counter = collections.Counter()
        self.dirty: set[str] = set()
        self.lock = threading.Lock()

    def _st(self, kid: str, now: float) -> dict:
        st = self.state.get(kid)
        if st is None:
            try:
                saved = self.store.get(f"limits-state:{kid}") or {}
            except Exception:  # noqa: BLE001 - an unreadable store: the counts start here (said in view)
                saved = {"unread": True}
            st = {"recent": [float(t) for t in saved.get("recent") or []], "day": dict(saved.get("day") or {}),
                  "month": dict(saved.get("month") or {})}
            self.state[kid] = st
        st["recent"] = [t for t in st["recent"] if now - t < 60.0]
        if st["day"].get("date") != _utc(now, "%Y-%m-%d"):
            st["day"] = {"date": _utc(now, "%Y-%m-%d"), "tokens": 0, "usd": 0.0}
        if st["month"].get("month") != _utc(now, "%Y-%m"):
            st["month"] = {"month": _utc(now, "%Y-%m"), "usd": 0.0}
        return st

    def admit(self, key: dict, priced: bool) -> dict | None:
        """None, and the request counted (one more in the minute, one more in flight), or the limit that refuses it:
        {limit, value, resets_at (epoch, or None: when a request in flight ends), message}."""
        lim, kid, now = key.get("limits") or {}, key["id"], self.clock()
        with self.lock:
            st = self._st(kid, now)
            hit = None
            if lim.get("requests_per_minute") is not None and len(st["recent"]) >= lim["requests_per_minute"]:
                hit = ("requests_per_minute", lim["requests_per_minute"],
                       (min(st["recent"]) + 60.0) if st["recent"] else now)
            elif lim.get("concurrent_requests") is not None and self.inflight[kid] >= lim["concurrent_requests"]:
                hit = ("concurrent_requests", lim["concurrent_requests"], None)
            elif lim.get("tokens_per_day") is not None and st["day"]["tokens"] >= lim["tokens_per_day"]:
                hit = ("tokens_per_day", lim["tokens_per_day"], _next_day(now))
            elif priced and lim.get("usd_per_day") is not None and st["day"]["usd"] >= lim["usd_per_day"]:
                hit = ("usd_per_day", lim["usd_per_day"], _next_day(now))
            elif priced and lim.get("usd_per_month") is not None and st["month"]["usd"] >= lim["usd_per_month"]:
                hit = ("usd_per_month", lim["usd_per_month"], _next_month(now))
            if hit is None:
                st["recent"].append(now)
                self.inflight[kid] += 1
                self.dirty.add(kid)
                return None
        name, value, resets = hit
        pl = "" if value == 1 else "s"
        what = {"requests_per_minute": f"{value} request{pl} per minute", "concurrent_requests": f"{value} request{pl} at once",
                "tokens_per_day": f"{value:,} tokens per day (UTC)", "usd_per_day": f"${value:g} of spend per day (UTC)",
                "usd_per_month": f"${value:g} of spend per month (UTC)"}[name]
        when = ("when one of this key's requests in flight ends" if resets is None else
                f"at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(resets))} (in {max(0, int(resets - now + 0.999))} s)")
        return {"limit": name, "value": value, "resets_at": resets,
                "retry_after_s": None if resets is None else max(1, int(resets - now + 0.999)),
                "message": f"this key's limit of {what} is reached; it resets {when}"}

    def done(self, key: dict) -> None:
        """A request admitted by `admit` has ended (one fewer in flight)."""
        with self.lock:
            self.inflight[key["id"]] = max(0, self.inflight[key["id"]] - 1)

    def add(self, key: dict, tokens: int | None, usd: float | None) -> None:
        """A metered answer's tokens (prompt and output) and spend, on the key's day and month."""
        now = self.clock()
        with self.lock:
            st = self._st(key["id"], now)
            st["day"]["tokens"] += int(tokens or 0)
            st["day"]["usd"] = round(st["day"]["usd"] + float(usd or 0.0), 8)
            st["month"]["usd"] = round(st["month"]["usd"] + float(usd or 0.0), 8)
            self.dirty.add(key["id"])

    def flush(self) -> int:
        """Write the changed keys' counts to the store; how many were written."""
        with self.lock:
            todo = {k: json.loads(json.dumps(self.state[k])) for k in self.dirty if k in self.state}
            self.dirty.clear()
        for k, v in todo.items():
            try:
                self.store[f"limits-state:{k}"] = v
            except Exception:  # noqa: BLE001 - kept dirty: the next flush tries again
                with self.lock:
                    self.dirty.add(k)
        return len(todo)

    def run_flusher(self) -> None:
        def loop() -> None:
            while True:
                time.sleep(self.flush_s)
                self.flush()
        threading.Thread(target=loop, daemon=True, name="limits-flush").start()

    def view(self, key: dict) -> dict:
        """The key's limits and its counts now."""
        now = self.clock()
        with self.lock:
            st = self._st(key["id"], now)
            return {"limits": key.get("limits") or {}, "requests_last_minute": len(st["recent"]),
                    "in_flight": self.inflight[key["id"]], "tokens_today": st["day"]["tokens"],
                    "usd_today": st["day"]["usd"], "usd_this_month": st["month"]["usd"],
                    "day": st["day"]["date"], "month": st["month"]["month"]}


class Failures:
    """401s per client within a window; a client over the limit is refused (429) until its window passes."""

    def __init__(self, limit: int = AUTH_FAILS, window_s: float = AUTH_WINDOW_S, clients: int = AUTH_CLIENTS):
        self.limit, self.window_s, self.clients = limit, window_s, clients
        self.seen: collections.OrderedDict = collections.OrderedDict()
        self.lock = threading.Lock()

    def _recent(self, client: str, now: float) -> collections.deque:
        q = self.seen.setdefault(client, collections.deque())
        self.seen.move_to_end(client)
        while q and now - q[0] > self.window_s:
            q.popleft()
        while len(self.seen) > self.clients:
            self.seen.popitem(last=False)
        return q

    def blocked(self, client: str) -> bool:
        with self.lock:
            return len(self._recent(client, time.time())) >= self.limit

    def add(self, client: str) -> None:
        with self.lock:
            self._recent(client, time.time()).append(time.time())


class Meter:
    """One JSONL file of records (opened, appended and closed per record: the container commits the volume between
    writes), and per-key totals in memory."""

    def __init__(self, path: str | None):
        self.path, self.lock, self.totals = path, threading.Lock(), {}
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def record(self, rec: dict) -> None:
        with self.lock:
            if self.path:
                with open(self.path, "a") as fh:
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            t = self.totals.setdefault(rec["key_id"], {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                                                       "output_tokens": 0, "usd": 0.0, "unmetered": 0})
            t["requests"] += 1
            if rec.get("prompt_tokens") is None:
                t["unmetered"] += 1
            else:
                t["prompt_tokens"] += rec["prompt_tokens"]
                t["cached_tokens"] += rec.get("cached_tokens") or 0
                t["output_tokens"] += rec["output_tokens"] or 0
                t["usd"] = round(t["usd"] + (rec.get("usd") or 0.0), 8)


def capture_on(key: dict, now: float | None = None) -> dict | None:
    """A key's text-capture opt-in in force now: {"retain_days", "until"} (launch.keys_capture), or None."""
    c = key.get("capture") or None
    now = time.time() if now is None else now
    if not isinstance(c, dict) or not c.get("enabled") or (c.get("until") and float(c["until"]) < now):
        return None
    return c


class TextLog:
    """The prompts and answers of keys that opted in to text capture, one JSONL file per container (beside the meter's,
    on the gateway volume), each record with its own retain_until; nothing is written for any other key."""

    def __init__(self, path: str | None):
        self.path, self.lock = path, threading.Lock()
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(self, rec: dict) -> None:
        if not self.path:
            return
        with self.lock, open(self.path, "a") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


class Gateway:
    def __init__(self, upstream: tuple[str, int], keys: Keys, meter: Meter, price, info, public_url: str | None = None,
                 limits: "Limits | None" = None, canary=None, pool=None, text_log: "TextLog | None" = None):
        """price: the card (a dict), or a function returning it now (the owner's price, set without a redeploy); info:
        what /health says (a dict, or a function: a release's launch status, set without a redeploy); public_url: the
        endpoint's address as its users reach it (for the landing page's links), when the deployer knows it."""
        self.upstream, self.keys, self.meter, self._price, self._info = upstream, keys, meter, price, info
        self.public_url = public_url
        self.limits = limits
        self._canary = canary  # a function giving the canary's config now ({version, url, share, salt, token}) or None
        self._pool = pool  # a function giving the other replicas now ([{name, url, token, draining}]) or None
        self.text_log = text_log
        self.inflight: collections.Counter = collections.Counter()  # requests in flight per replica ("r0": this one)
        self.inflight_lock = threading.Lock()

    def replicas(self) -> list[dict]:
        try:
            p = self._pool() if callable(self._pool) else self._pool
        except Exception:  # noqa: BLE001 - no pool read: this replica alone
            p = None
        return [r for r in (p or []) if isinstance(r, dict) and r.get("name") and r.get("url") and r.get("token")]

    def route(self, key: dict, conv: str | None = None) -> dict:
        """Where a request goes: the canary (its share of keys, by bucket of the key's id and the canary's salt;
        infra/launcher/canary.py), else a replica of this release (infra/launcher/autoscale.py pick: least in flight,
        the conversation kept on its replica within a bound), "r0" being this one's own engine; with the release and
        the replica that will answer, for the meter."""
        own = {"remote": False, "release": (self.info or {}).get("version"), "replica": "r0"}
        try:
            c = self._canary() if callable(self._canary) else self._canary
        except Exception:  # noqa: BLE001 - no canary read: this release answers
            c = None
        from urllib.parse import urlparse
        if (c and c.get("url") and c.get("token") and float(c.get("share") or 0) > 0
                and canary_bucket(key["id"], str(c.get("salt") or "")) < float(c["share"])):
            u = urlparse(c["url"])
            return {"remote": True, "release": c.get("version"), "replica": "canary", "scheme": u.scheme,
                    "host": u.hostname, "port": u.port or (443 if u.scheme == "https" else 80), "token": c["token"]}
        pool = {r["name"]: r for r in self.replicas() if not r.get("draining")}
        if not pool:
            return own
        with self.inflight_lock:
            name = _autoscale().pick(["r0", *pool], dict(self.inflight), conv)
        if name == "r0":
            return own
        r, u = pool[name], urlparse(pool[name]["url"])
        return {"remote": True, "release": r.get("version") or own["release"], "replica": name, "scheme": u.scheme,
                "host": u.hostname, "port": u.port or (443 if u.scheme == "https" else 80), "token": r["token"]}

    def load(self) -> dict:
        """Requests in flight per replica now (the autoscaler's signal), with the pool as read."""
        with self.inflight_lock:
            counts = {k: v for k, v in self.inflight.items() if v}
        reps = self.replicas()
        return {"inflight": counts, "total": sum(counts.values()),
                "replicas": ["r0", *[r["name"] for r in reps if not r.get("draining")]],
                "draining": [r["name"] for r in reps if r.get("draining")]}

    def conn_for(self, route: dict, timeout: float = UPSTREAM_TIMEOUT_S):
        """This release's engine, or the canary's door over HTTPS."""
        if route.get("remote"):  # https in service; http only for a door on this machine (tests)
            cls = http.client.HTTPSConnection if route.get("scheme") == "https" else http.client.HTTPConnection
            return cls(route["host"], route["port"], timeout=timeout)
        return self.conn(timeout)

    @property
    def priced(self) -> bool:
        """Whether the owner has set a price (spend caps apply only then)."""
        return isinstance((self.price or {}).get("price"), dict)

    @property
    def info(self) -> dict:
        return self._info() if callable(self._info) else self._info

    @property
    def price(self) -> dict:
        return self._price() if callable(self._price) else self._price

    def conn(self, timeout: float = UPSTREAM_TIMEOUT_S) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.upstream[0], self.upstream[1], timeout=timeout)

    def engine_ok(self) -> bool:
        try:
            c = self.conn(5)
            c.request("GET", "/health")
            ok = c.getresponse().status == 200
            c.close()
            return ok
        except OSError:
            return False

    def server(self, host: str, port: int, max_connections: int = MAX_CONNECTIONS,
               timeout_s: float = SOCKET_TIMEOUT_S) -> ThreadingHTTPServer:
        gw = self
        self.failures = getattr(self, "failures", None) or Failures()

        class Handler(_Handler):
            gateway = gw
            timeout = timeout_s  # BaseHTTPRequestHandler: the connection's socket timeout
        return _Server((host, port), Handler, max_connections)


class _Server(ThreadingHTTPServer):
    """A thread per connection, at most `max_connections` at once: beyond, a short 503 and the connection closed."""
    daemon_threads = True

    def __init__(self, addr, handler, max_connections: int):
        self.slots = threading.BoundedSemaphore(max_connections)
        super().__init__(addr, handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            body = _error(503, "too many connections; try again", "overloaded")
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                                b"Connection: close\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n"
                                + body)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class _Handler(BaseHTTPRequestHandler):
    gateway: Gateway
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:  # the meter is the request log
        pass

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._route("GET")

    def do_POST(self) -> None:
        self._route("POST")

    def _client(self) -> str:
        """The client's address: the last X-Forwarded-For entry (the one Modal's proxy appends; earlier ones are the
        client's own word), else the socket's peer."""
        xff = [x.strip() for x in (self.headers.get("X-Forwarded-For") or "").split(",") if x.strip()]
        return xff[-1] if xff else str(self.client_address[0])

    def _refuse(self, status: int, message: str, code: str) -> None:
        """An answer sent before the body was read: the connection is closed after it (its unread body would be taken
        for the next request)."""
        self.close_connection = True
        self.send_response(status)
        body = _error(status, message, code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _route(self, method: str) -> None:
        try:
            self._route_checked(method)
        except Exception:  # noqa: BLE001 - never a traceback to the client; the container's log has it
            print(f"[gateway] {method} {self.path[:200]}: {traceback.format_exc()[-1500:]}", file=sys.stderr, flush=True)
            try:
                self._refuse(500, "internal error", "internal_error")
            except Exception:  # noqa: BLE001 - the client may be gone
                pass

    def _route_checked(self, method: str) -> None:
        gw, path = self.gateway, self.path.split("?")[0]
        if (method, path) == ("GET", "/health"):
            ok = gw.engine_ok()
            info = gw.info
            return self._send(200 if ok else 503, json.dumps({"status": "ok" if ok else "engine not ready",
                                                              **{k: info[k] for k in PUBLIC_HEALTH if info.get(k)}}).encode())
        if (method, path) == ("GET", "/v1/pricing"):
            return self._send(200, json.dumps(gw.price).encode())
        if (method, path) in (("GET", "/"), ("GET", "/v1")):  # a person who opens the URL: what it is, how to call it
            info = gw.info
            d = landing({k: info.get(k) for k in PUBLIC_HEALTH}, public_base(self.headers, gw.public_url))
            accept = (self.headers.get("Accept") or "").lower()
            if "application/json" in accept and "text/html" not in accept:
                return self._send(200, json.dumps(d).encode())
            return self._send(200, landing_html(d, gw.engine_ok()), "text/html; charset=utf-8")
        client, failures = self._client(), getattr(gw, "failures", None)
        if failures is not None and failures.blocked(client):
            return self._refuse(429, "too many requests with an invalid API key; wait a minute", "rate_limited")
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
        key = gw.keys.check(token) if token else None
        if key is None:
            if failures is not None:
                failures.add(client)
            return self._refuse(401, "missing or invalid API key", "invalid_api_key")
        limited = gw.limits is not None and (method, path) in FORWARD
        if limited:  # a known key: its body (within MAX_BODY) is read first, so the 429 reaches it (a socket closed
            hit = gw.limits.admit(key, gw.priced)  # with unread data is reset, and the client sees no answer)
            if hit is not None:
                gw.meter.record({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "request_id": uuid.uuid4().hex[:16],
                                 "key_id": key["id"], "key_name": key["name"], "path": path, "status": 429,
                                 "limited": hit["limit"], "prompt_tokens": None, "output_tokens": None, "usd": None,
                                 "unmetered": "refused at the door: " + hit["limit"]})
                return self._refuse_limit(hit)
        try:
            return self._admitted(method, path, key, client)
        finally:
            if limited:
                gw.limits.done(key)

    def _refuse_limit(self, hit: dict) -> None:
        """429 for a key over one of its limits: the limit named, when it resets (and Retry-After when that is known).
        The request's body is read first when its size is valid (the connection then stays open); else it is closed."""
        raw = self.headers.get("Content-Length")
        size = int(raw) if raw is not None and raw.strip().isdigit() else (0 if raw is None else -1)
        if 0 <= size <= MAX_BODY:
            self.rfile.read(size)
        else:
            self.close_connection = True
        self.send_response(429)
        body = json.dumps({"error": {"message": hit["message"], "type": "rate_limit_exceeded", "code": hit["limit"],
                                     "limit": hit["value"], "resets_at": None if hit["resets_at"] is None else
                                     time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(hit["resets_at"]))}}).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if hit.get("retry_after_s") is not None:
            self.send_header("Retry-After", str(hit["retry_after_s"]))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _admitted(self, method: str, path: str, key: dict, client: str) -> None:
        gw = self.gateway
        body = b""
        if method == "POST":  # after the key: an unknown client's body is never read
            raw = self.headers.get("Content-Length")
            try:
                size = int(raw) if raw is not None and raw.strip().isdigit() else -1
            except ValueError:
                size = -1
            if size < 0:
                return self._refuse(400, "a body needs a valid Content-Length", "invalid_content_length")
            if size > MAX_BODY:
                return self._refuse(413, f"the body is over {MAX_BODY} bytes", "body_too_large")
            body = self.rfile.read(size)
        if (method, path) == ("GET", "/v1/release"):  # the release's record: engine, launch status, its cited records
            return self._send(200, json.dumps(gw.info).encode())
        if (method, path) == ("GET", "/v1/usage"):  # the caller's own totals, and the address the door counts it by
            return self._send(200, json.dumps({"key_id": key["id"], "name": key["name"], "this_container": True,
                                               "client_seen": client, "peer": str(self.client_address[0]),
                                               "x_forwarded_for": (self.headers.get("X-Forwarded-For") or "")[:300],
                                               **gw.meter.totals.get(key["id"], {})}).encode())
        if (method, path) == ("GET", "/internal/load"):  # the router's requests in flight per replica (the autoscaler)
            if key.get("name") not in INTERNAL_KEYS:
                return self._send(403, _error(403, "this route is internal", "forbidden"))
            return self._send(200, json.dumps(gw.load()).encode())
        if (method, path) == ("GET", "/v1/limits"):  # the caller's own limits and counts
            return self._send(200, json.dumps({"key_id": key["id"], "name": key["name"],
                                               **(gw.limits.view(key) if gw.limits is not None else
                                                  {"limits": key.get("limits") or {}, "enforced": False})}).encode())
        if (method, path) not in FORWARD:
            return self._send(404, _error(404, f"{method} {path} is not served here", "not_found"))
        self._forward(method, path, body, key)

    def _forward(self, method: str, path: str, body: bytes, key: dict) -> None:
        gw, t0, rid = self.gateway, time.time(), uuid.uuid4().hex[:16]
        req = None
        asked_usage, stream = True, False
        if method == "POST":
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                return self._send(400, _error(400, "the body is not JSON", "invalid_json"))
            stream = bool(req.get("stream"))
            if path == "/v1/chat/completions" and stream:
                so = req.get("stream_options") if isinstance(req.get("stream_options"), dict) else {}
                asked_usage = bool(so.get("include_usage"))
                req["stream_options"] = {**so, "include_usage": True}
                body = json.dumps(req).encode()
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Content-Length"] = str(len(body))
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "request_id": rid, "key_id": key["id"], "key_name": key["name"],
               "path": path, "model": (req or {}).get("model"), "stream": stream}
        state = {"status": 502, "first": None, "metered": False, "times": []}
        cap = capture_on(key) if gw.text_log is not None and method == "POST" else None
        answer = Answer(capture=cap is not None)
        route = gw.route(key, _autoscale().conversation_key(req, dict(self.headers)) if req is not None else None)
        with gw.inflight_lock:
            gw.inflight[route["replica"]] += 1
        if route["remote"]:  # a canary's or another replica's door: its internal key, never the customer's
            headers["Authorization"] = f"Bearer {route['token']}"
            headers["Host"] = route["host"]

        def meter(usage: dict | None, times: list[float] | None = None) -> None:  # before the client's last byte
            if method != "POST" or state["metered"]:
                return
            state["metered"] = True
            sane = answer.fields() if state["status"] == 200 and usage else {}
            first = state["first"]
            if gw.limits is not None and usage:  # the key's day and month: tokens and spend
                gw.limits.add(key, (usage.get("prompt") or 0) + (usage.get("output") or 0), charge(usage, gw.price))
            if cap is not None:  # this key opted in: its prompt and answer, kept until retain_until
                prompt = (req or {}).get("messages") if (req or {}).get("messages") is not None else (req or {}).get("input")
                gw.text_log.write({"t": rec["t"], "request_id": rid, "key_id": key["id"], "key_name": key["name"],
                                   "retain_until": time.time() + 86400 * float(cap.get("retain_days") or 7),
                                   "prompt": json.dumps(prompt, default=str)[:TEXT_MAX_CHARS],
                                   "answer": answer.text()})
            gw.meter.record({**rec, "status": state["status"], "prompt_tokens": (usage or {}).get("prompt"),
                             "cached_tokens": (usage or {}).get("cached"), "output_tokens": (usage or {}).get("output"),
                             "usd": charge(usage, gw.price), "first_byte_s": round(first, 4) if first is not None else None,
                             **token_timing(times or [], (usage or {}).get("output")), **sane,
                             "release": route["release"], "replica": route["replica"],
                             "total_s": round(time.time() - t0, 4),
                             **({} if usage else {"unmetered": "the engine's answer carried no usage"})})
        try:
            c = gw.conn_for(route)
            c.request(method, path, body=body if method == "POST" else None, headers=headers)
            r = c.getresponse()
            state["status"], state["first"] = r.status, time.time() - t0
            if stream and r.status == 200:
                self._relay_stream(r, drop_usage_chunk=not asked_usage, before_end=meter, t0=t0, times=state["times"],
                                   answer=answer)
            else:
                data, usage, times = r.read(), None, []
                if r.status == 200 and method == "POST":
                    try:
                        obj = json.loads(data)
                        usage = usage_of(obj)
                        answer.take(obj)
                    except ValueError:
                        usage = None
                    if (usage or {}).get("output"):  # not streamed: every token reaches the client with the body
                        times = [time.time() - t0]
                meter(usage, times)
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Request-Id", rid)
                self.end_headers()
                self.wfile.write(data)
            c.close()
        except OSError as e:
            if state["first"] is None:
                meter(None)
                self._send(502, _error(502, f"the engine did not answer: {type(e).__name__}", "upstream_error"))
        finally:
            meter(None, state["times"])  # a request cut off part way is still on record (its tokens unknown)
            with gw.inflight_lock:
                gw.inflight[route["replica"]] -= 1

    def _relay_stream(self, r, drop_usage_chunk: bool, before_end, t0: float | None = None,
                      times: list[float] | None = None, answer: "Answer | None" = None) -> None:
        """Relay server-sent events as they come (chunked), reading each event's JSON for usage and for output (the
        times its token-carrying events arrived, since `t0`); `before_end(usage, times)` runs before the last event and
        the end of the stream are sent."""
        t0 = time.time() if t0 is None else t0
        times = [] if times is None else times
        self.send_response(200)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        usage, buf, pending = None, b"", b""  # the last event is held back until the request is metered

        def out(b: bytes) -> None:
            if b:
                self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                self.wfile.flush()
        while True:
            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                event, buf = buf.split(b"\n\n", 1)
                keep = True
                for line in event.split(b"\n"):
                    if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
                        try:
                            obj = json.loads(line[5:].strip())
                        except ValueError:
                            continue
                        if carries_token(obj):
                            times.append(time.time() - t0)
                        if answer is not None:
                            answer.take(obj)
                        u = usage_of(obj)
                        if u is not None:
                            usage = u
                            if drop_usage_chunk and not obj.get("choices"):
                                keep = False
                if keep:
                    held, pending = pending, event + b"\n\n"
                    out(held)
        before_end(usage, times)
        out(pending)
        out(buf)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def per_1m(usd_per_gpu_h: float, tok_s_per_gpu: float) -> float:
    return round(usd_per_gpu_h / (tok_s_per_gpu * 3600.0) * 1e6, 4)


def cost_card(usd_per_gpu_h: float, rate_source: str, tok_s_per_gpu: float, measured_by: str,
              price: dict | None = None) -> dict:
    """What 1M tokens cost at a measured load's throughput, every token together (prompt and output):
    usd_per_gpu_h / (total tokens/s per GPU x 3600) x 1e6. The only exact figure: a split by kind (input, cached,
    output) needs the load's GPU time split by phase, which the priced loads did not record, so none is given. A
    calculation and not a price: the price is the owner's (`price`, null until set; the gateway meters tokens either
    way)."""
    cost = per_1m(usd_per_gpu_h, tok_s_per_gpu)
    return {"kind": "cost at measured throughput (a calculation, not a price; the price is the owner's)",
            "usd_per_gpu_h": usd_per_gpu_h, "rate_source": rate_source, "tok_s_per_gpu": tok_s_per_gpu,
            "cost_usd_per_1m_tokens": cost,
            "arithmetic": f"${usd_per_gpu_h:g} per GPU-hour / ({tok_s_per_gpu:g} tokens/s per GPU x 3600 s) x "
                          f"1,000,000 = ${cost:g} per 1M tokens, prompt and output together",
            "per_kind": "not given: the priced load did not record its GPU time by phase",
            "measured_by": measured_by, "price": price or "not set (the owner's call)"}