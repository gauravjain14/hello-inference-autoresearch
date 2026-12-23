"""The model-API proxy: a sandboxed agent's only path off the machine.

The orchestrator runs one per agent, on a Unix socket bound into that agent's sandbox (arc/sandbox.py), so every
request is attributed to the agent whose socket it came in on. It forwards only the model API's message endpoints
(ALLOWED), only to UPSTREAM, and adds the credentials itself: the operator's ANTHROPIC_API_KEY if set, else the OAuth
access token Claude Code keeps in ~/.claude/.credentials.json (read per request, so a refresh by the operator's Claude
Code is picked up). Whatever auth header the agent sends is dropped.

What a request may carry:
  size        at most MAX_BODY bytes, with a Content-Length (no chunked uploads), arriving within READ_TIMEOUT_S
  betas       only BETAS (anthropic-beta values; others are dropped): no MCP connector, no server-side code
  body        an allowlisted schema (check_body): the top-level fields in TOP; message content blocks of BLOCKS;
              sources "base64" or "text" only (never "url" or "file", which the API would fetch); custom tools only.
              Anything else is refused with a 400 and logged.
Spend: before forwarding, the proxy reserves an upper bound of the request's cost (reservation): its prompt at one
token per byte (images and PDF pages at a per-item bound), priced at the cache-write rate when it asks for caching,
plus max_tokens at the output rate. A request whose reservation does not fit under the agent's or the run's cap (with
what is spent and what requests in flight hold) gets a 403 `budget_exhausted` (a status the client does not retry).
When the response ends, the reservation settles to the true cost from its `usage` (JSON body, or the SSE stream's
message_start and message_delta); a response whose usage never arrived (cut off, or the client gone) settles at the
reservation. At most MAX_CONNECTIONS requests are served at once per agent; more get a 503. Every request is logged
(path, status, bytes, what was dropped or refused, the charge; no headers or bodies).

A dry run's proxy never contacts the upstream: allowed paths get a canned refusal, others a 403. Tests may point a
dry run's proxy at a loopback upstream (ARC_PROXY_TEST_UPSTREAM=http://127.0.0.1:<port>); nothing else can.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import http.client
import json
import os
import re
import socketserver
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from arc import canonical, caps

UPSTREAM = "api.anthropic.com"
ALLOWED = ("/v1/messages", "/v1/messages/count_tokens")
DROP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
        "transfer-encoding", "upgrade", "host", "content-length", "x-api-key", "authorization", "cookie",
        "anthropic-beta", "accept-encoding"}  # accept-encoding: responses come back uncompressed, so usage is readable
OAUTH_BETA = "oauth-2025-04-20"
MAX_BODY = 32 << 20  # the Messages API's own request limit
READ_TIMEOUT_S = 30  # for the request line, headers and body
MAX_CONNECTIONS = 16  # requests served at once per agent
# anthropic-beta values a lane agent may use: Claude Code's own and the model features it relies on. Anything else is
# dropped and logged (an operator can extend the list in state/operator.json "proxy_betas").
BETAS = frozenset({
    "claude-code-20250219", OAUTH_BETA, "interleaved-thinking-2025-05-14", "fine-grained-tool-streaming-2025-05-14",
    "context-management-2025-06-27", "context-1m-2025-08-07", "token-efficient-tools-2025-02-19",
    "prompt-caching-2024-07-31", "extended-cache-ttl-2025-04-11", "compact-2026-01-12", "task-budgets-2026-03-13",
    "effort-2025-11-24", "thinking-display-updates-2026-08-18", "mid-conversation-output-config-2026-07-01",
    "mid-conversation-system-clear-at-2026-08-21", "server-side-fallback-2026-07-01", "structured-outputs-2025-11-13",
    "cache-diagnosis-2026-04-07", "redact-thinking-2026-02-12",
    # sent by Claude Code (seen through this proxy, 2026-12-02); none adds a network path
    "per-turn-control-2026-07-01", "mid-conversation-tool-changes-2026-07-01", "thinking-token-count-2026-05-13",
    "advanced-tool-use-2025-11-20",
})
# The request schema a lane may send (Claude Code's, seen through this proxy, plus the documented sampling fields).
TOP = {"model", "messages", "system", "max_tokens", "metadata", "stop_sequences", "stream", "temperature", "top_p",
       "top_k", "tools", "tool_choice", "thinking", "output_config", "context_management", "cache_control", "speed"}
BLOCKS = {"text", "image", "document", "tool_use", "tool_result", "thinking", "redacted_thinking"}
RESULT_BLOCKS = {"text", "image", "document"}  # inside a tool_result
SOURCES = {"base64", "text"}
TOOL_KEYS = {"type", "name", "description", "input_schema", "cache_control", "defer_loading", "eager_input_streaming",
             "strict", "input_examples"}
IMAGE_TOKENS = 8_000  # an upper bound per image (the API scales images down before counting)
PDF_PAGE_TOKENS = 10_000  # an upper bound per PDF page (its text and its page image)
OVERHEAD_TOKENS = 2_000  # the API's own tool-use and system preamble


class Refused(ValueError):
    pass


def _dotenv_anthropic_key() -> str | None:
    """Read ANTHROPIC_API_KEY from ~/.config/arc/env or ~/.env (respects Path.home() in tests)."""
    pat = re.compile(r'^\s*(?:export\s+)?ANTHROPIC_API_KEY\s*=\s*["\']?([^"\'#\s]+)["\']?')
    for env_p in (Path.home() / ".config" / "arc" / "env", Path.home() / ".env"):
        if not env_p.is_file():
            continue
        try:
            for ln in env_p.read_text(encoding="utf-8", errors="replace").splitlines():
                m = pat.match(ln)
                if m and m.group(1).strip():
                    return m.group(1).strip()
        except OSError:
            pass
    return None


def credentials() -> dict | None:
    """The auth headers to add upstream, or None when the operator has none.
    Prefers ANTHROPIC_API_KEY (env, ~/.config/arc/env, ~/.env) over OAuth."""
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip() or _dotenv_anthropic_key()
    if key:
        return {"x-api-key": key}
    try:
        tok = json.loads((Path.home() / ".claude" / ".credentials.json").read_text())["claudeAiOauth"]["accessToken"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {"authorization": f"Bearer {tok}"}


def allowed_betas() -> frozenset:
    try:
        op = json.loads(canonical.state("operator.json", caps.ROOT).read_text()).get("proxy_betas") or []
        return BETAS | frozenset(str(b) for b in op)
    except (OSError, ValueError, TypeError):
        return BETAS


def clean_betas(values: list[str], allowed: frozenset) -> tuple[list[str], list[str]]:
    """(kept, dropped) anthropic-beta values, from every anthropic-beta header of the request."""
    keep, drop = [], []
    for v in values:
        for b in (x.strip() for x in v.split(",")):
            if b:
                (keep if b in allowed else drop).append(b)
    return list(dict.fromkeys(keep)), drop


# ---- the request schema ------------------------------------------------------------------------------------------
def _need(ok, why: str) -> None:
    if not ok:
        raise Refused(why)


def _source(src, where: str, image: bool) -> None:
    _need(isinstance(src, dict), f"{where}: source must be an object")
    _need(src.get("type") in ({"base64"} if image else SOURCES),
          f"{where}: source type {str(src.get('type'))[:40]!r} is not allowed (base64{'' if image else ' or text'} "
          f"only: the API would fetch a url or file)")
    _need(set(src) <= {"type", "media_type", "data"}, f"{where}: source fields {sorted(set(src) - {'type', 'media_type', 'data'})}")


BLOCK_KEYS = {"text": {"type", "text", "cache_control", "citations"},
              "image": {"type", "source", "cache_control"},
              "document": {"type", "source", "cache_control", "title", "context", "citations"},
              "tool_use": {"type", "id", "name", "input", "cache_control", "caller"},
              "tool_result": {"type", "tool_use_id", "content", "is_error", "cache_control"},
              "thinking": {"type", "thinking", "signature"},
              "redacted_thinking": {"type", "data"}}


def _block(b, where: str, allowed: set) -> None:
    _need(isinstance(b, dict), f"{where}: a content block must be an object")
    t = b.get("type")
    _need(t in allowed, f"{where}: content block type {str(t)[:40]!r} is not allowed")
    extra = sorted(set(b) - BLOCK_KEYS[t])
    _need(not extra, f"{where} ({t}): fields not allowed: {extra[:5]}")
    if t in ("image", "document"):
        _source(b.get("source"), f"{where} ({t})", image=t == "image")
    elif t == "text":
        for c in b.get("citations") or []:
            _need(isinstance(c, dict) and c.get("type") in ("char_location", "page_location", "content_block_location"),
                  f"{where}: citation type not allowed")
    elif t == "tool_use":  # Claude Code echoes the API's caller; only a direct call (no server-side code execution)
        _need(b.get("caller") in (None, {"type": "direct"}), f"{where} (tool_use): caller must be direct")
    elif t == "tool_result":
        content = b.get("content")
        if isinstance(content, list):
            for i, x in enumerate(content):
                _block(x, f"{where}.content[{i}]", RESULT_BLOCKS)
        else:
            _need(content is None or isinstance(content, str), f"{where} (tool_result): content")


def _content(content, where: str) -> None:
    if isinstance(content, str):
        return
    _need(isinstance(content, list), f"{where}: content must be text or a list of blocks")
    for i, b in enumerate(content):
        _block(b, f"{where}[{i}]", BLOCKS)


def check_body(req) -> None:
    """Refuse (Refused) anything outside the request schema a lane may send."""
    _need(isinstance(req, dict), "the request body must be a JSON object")
    _need(set(req) <= TOP, f"top-level fields not allowed: {sorted(set(req) - TOP)[:10]}")
    for i, m in enumerate(req.get("messages") or []):
        _need(isinstance(m, dict) and m.get("role") in ("user", "assistant", "system")
              and set(m) <= {"role", "content", "output_config", "clear_at"},
              f"messages[{i}]: role, content, output_config and clear_at only")
        _need(set(m) <= {"role", "content"} or m["role"] == "system", f"messages[{i}]: only a system message "
                                                                      f"carries output_config or clear_at")
        _need(m.get("output_config") is None or (isinstance(m["output_config"], dict)
                                                 and set(m["output_config"]) <= {"effort"}),
              f"messages[{i}].output_config: effort only")
        _need(m.get("clear_at") in (None, "next_user_message"), f"messages[{i}].clear_at")
        _content(m.get("content"), f"messages[{i}].content")
    sysp = req.get("system")
    if sysp is not None and not isinstance(sysp, str):
        _need(isinstance(sysp, list), "system must be text or a list of text blocks")
        for i, b in enumerate(sysp):
            _block(b, f"system[{i}]", {"text"})
    tools = req.get("tools")
    if tools is not None:
        _need(isinstance(tools, list), "tools must be a list")
        for i, t in enumerate(tools):
            _need(isinstance(t, dict) and t.get("type") in (None, "custom"),
                  f"tools[{i}]: only custom tools (type {str(t.get('type') if isinstance(t, dict) else t)[:40]!r} "
                  f"is a server tool or unknown)")
            _need(set(t) <= TOOL_KEYS, f"tools[{i}]: fields {sorted(set(t) - TOOL_KEYS)[:5]}")
    tc = req.get("tool_choice")
    _need(tc is None or (isinstance(tc, dict) and tc.get("type") in ("auto", "any", "tool", "none")
                         and set(tc) <= {"type", "name", "disable_parallel_tool_use"}), "tool_choice")
    th = req.get("thinking")
    _need(th is None or (isinstance(th, dict) and th.get("type") in ("enabled", "disabled", "adaptive", "between_tools")
                         and set(th) <= {"type", "budget_tokens", "display"}), "thinking")
    oc = req.get("output_config")
    _need(oc is None or (isinstance(oc, dict) and set(oc) <= {"effort", "format", "task_budget"}), "output_config")
    if isinstance(oc, dict) and oc.get("format") is not None:
        _need(isinstance(oc["format"], dict) and oc["format"].get("type") == "json_schema", "output_config.format")
    cm = req.get("context_management")
    if cm is not None:
        _need(isinstance(cm, dict) and set(cm) <= {"edits"} and isinstance(cm.get("edits", []), list),
              "context_management")
        for e in cm.get("edits", []):
            _need(isinstance(e, dict) and str(e.get("type", "")).startswith("clear_"),
                  "context_management: only clear_* edits")
    md = req.get("metadata")
    _need(md is None or (isinstance(md, dict) and set(md) <= {"user_id"}), "metadata: user_id only")
    _need(req.get("speed") in (None, "standard", "fast"), "speed")


# ---- the reservation ---------------------------------------------------------------------------------------------
def _binary(req) -> tuple[int, int, int]:
    """(bytes of base64 payloads, images, PDF pages) in the request."""
    size = images = pages = 0

    def walk(blocks) -> None:
        nonlocal size, images, pages
        for b in blocks if isinstance(blocks, list) else []:
            if not isinstance(b, dict):
                continue
            src = b.get("source") if isinstance(b.get("source"), dict) else {}
            if b.get("type") in ("image", "document") and src.get("type") == "base64":
                data = src.get("data") or ""
                size += len(data)
                if b["type"] == "image":
                    images += 1
                else:
                    try:
                        raw = base64.b64decode(data, validate=False)
                    except (binascii.Error, ValueError):
                        raw = b""
                    pages += max(1, len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", raw)))
            if b.get("type") == "tool_result":
                walk(b.get("content"))
    for m in req.get("messages") or []:
        if isinstance(m, dict):
            walk(m.get("content"))
    return size, images, pages


def _cache_rate(raw: bytes) -> float:
    """The prompt's rate as a multiple of the input rate: a 1-hour cache write (2x), a 5-minute one (1.25x), or none."""
    if b'"cache_control"' not in raw:
        return 1.0
    return 2.0 if re.search(rb'"ttl"\s*:\s*"1h"', raw) else 1.25


def reservation(req: dict, raw: bytes) -> float:
    """An upper bound of the request's cost: the prompt at one token per byte of everything but binary payloads
    (a token is at least one byte), plus a bound per image and PDF page and the API's own preamble, at the input or
    cache-write rate; plus max_tokens at the output rate; doubled in fast mode."""
    b64, images, pages = _binary(req)
    prompt = max(0, len(raw) - b64) + images * IMAGE_TOKENS + pages * PDF_PAGE_TOKENS + OVERHEAD_TOKENS
    out = req.get("max_tokens") if isinstance(req.get("max_tokens"), int) and req["max_tokens"] > 0 else 128_000
    pin, pout, _ = caps.price(req.get("model") if isinstance(req.get("model"), str) else None)
    cost = (prompt * pin * _cache_rate(raw) + out * pout) / 1e6
    return cost * (2 if req.get("speed") == "fast" else 1)


class UsageTap:
    """Reads the usage of a /v1/messages response as it streams past: from the JSON body at its end, or from the SSE
    stream's message_start and message_delta events (their usage fields are cumulative; the larger value counts)."""

    def __init__(self, sse: bool, limit: int = 64 << 20):
        self.sse, self.limit = sse, limit
        self.buf = b""
        self.size = 0
        self.model: str | None = None
        self.usage: dict = {}
        self.complete = False

    def _merge(self, u) -> None:
        if not isinstance(u, dict):
            return
        for k, v in u.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.usage[k] = max(self.usage.get(k, 0), v)
            elif k == "cache_creation" and isinstance(v, dict):
                cc = self.usage.setdefault("cache_creation", {})
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                        cc[kk] = max(cc.get(kk, 0), vv)
            elif k == "speed" and isinstance(v, str):
                self.usage["speed"] = v

    def _event(self, ev) -> None:
        if not isinstance(ev, dict):
            return
        if ev.get("type") == "message_start" and isinstance(ev.get("message"), dict):
            self.model = ev["message"].get("model") or self.model
            self._merge(ev["message"].get("usage"))
        elif ev.get("type") == "message_delta":
            self._merge(ev.get("usage"))
        elif ev.get("type") == "message_stop":
            self.complete = True

    def feed(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if not self.sse:
            if len(self.buf) < self.limit:
                self.buf += chunk[: self.limit - len(self.buf)]
            return
        self.buf += chunk
        *lines, self.buf = self.buf.split(b"\n")
        if len(self.buf) > self.limit:
            self.buf = b""
        for ln in lines:
            if ln.startswith(b"data:"):
                try:
                    self._event(json.loads(ln[5:]))
                except ValueError:
                    continue

    def close(self) -> None:
        if self.sse:
            return
        try:
            msg = json.loads(self.buf)
        except ValueError:
            return
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            self.model = msg.get("model") or self.model
            self._merge(msg["usage"])
            self.complete = True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # each response is delimited by closing the connection
    server: "ModelProxy"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self.server.read_timeout)  # the request must arrive in time

    def log_message(self, *args) -> None:  # the proxy writes its own log
        pass

    def do_POST(self) -> None:
        self._forward("POST")

    def do_GET(self) -> None:
        self._forward("GET")

    def _reply(self, status: int, payload: dict, note: dict | None = None) -> None:
        body = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("x-should-retry", "false")
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass
        self.server.note(self.command, self.path, status, 0, **(note or {}))

    def _deny(self, status: int, why: str, etype: str = "permission_error", **note) -> None:
        self._reply(status, {"type": "error", "error": {"type": etype, "message": why}}, {"why": why[:300], **note})

    def _body(self) -> bytes | None:
        """The request body, or None after refusing it (chunked, no valid length, too large, short or too slow)."""
        if self.headers.get("transfer-encoding"):
            self._deny(411, "chunked request bodies are not accepted: send a Content-Length")
            return None
        n = (self.headers.get("content-length") or "0").strip()
        if not re.fullmatch(r"\d{1,15}", n):
            self._deny(400, "invalid Content-Length")
            return None
        if int(n) > MAX_BODY:
            self._deny(413, f"a request body of {int(n)} bytes is over the proxy's limit of {MAX_BODY}")
            return None
        try:
            body = self.rfile.read(int(n))
        except TimeoutError:
            self._deny(408, f"the request body did not arrive within {self.server.read_timeout:g} s")
            return None
        if len(body) != int(n):
            self._deny(400, "the request body is shorter than its Content-Length")
            return None
        return body

    def _forward(self, method: str) -> None:
        srv = self.server
        base = self.path.split("?", 1)[0]
        if base == "/arc/budget" and method == "GET":
            return self._reply(200, srv.budget())
        if base not in ALLOWED or method != "POST":
            return self._deny(403, f"{method} {base[:100]} is not a model API request this proxy forwards")
        raw = self._body()
        if raw is None:
            return
        try:
            request = json.loads(raw)
            check_body(request)
        except (ValueError, Refused) as e:
            return self._deny(400, f"refused by the proxy: {e}"[:400], "invalid_request_error", refused=True)
        betas, beta_dropped = clean_betas(self.headers.get_all("anthropic-beta") or [], allowed_betas())
        dropped = [f"beta:{b}" for b in beta_dropped]
        metered = base == "/v1/messages" and srv.meter is not None  # token counting is free
        held = reservation(request, raw) if metered else 0.0
        if metered:
            why = srv.meter.reserve(srv.agent, held)
            if why:
                return self._deny(403, why, dropped=dropped)
        self._open = metered  # a reservation to settle, exactly once
        try:
            self._relay(method, raw, request, betas, dropped, held)
        finally:
            if self._open:
                self._settle(held, None, None, "proxy error")

    def _settle(self, held: float, model, usage, basis: str) -> float | None:
        if not getattr(self, "_open", False):
            return None
        self._open = False
        return self.server.meter.settle(self.server.agent, held, model, usage, basis)

    def _relay(self, method: str, raw: bytes, request: dict, betas: list[str], dropped: list[str], held: float) -> None:
        srv = self.server
        if srv.dry and not srv.upstream_override:
            self._settle(held, None, {}, "dry run: not forwarded")
            return self._deny(403, "dry run: the proxy does not contact the model API", dropped=dropped)
        auth = {} if srv.upstream_override else credentials()
        if auth is None:
            self._settle(held, None, {}, "not forwarded")
            return self._deny(503, "the operator has no model API credentials", "api_error", dropped=dropped)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in DROP}
        if "authorization" in auth and OAUTH_BETA not in betas:
            betas.append(OAUTH_BETA)
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
        headers.update(auth)
        host, port, tls = srv.upstream_override or (UPSTREAM, 443, True)
        conn = (http.client.HTTPSConnection if tls else http.client.HTTPConnection)(host, port, timeout=900)
        self.connection.settimeout(900)  # the response may take minutes
        tap = UsageTap(sse=bool(request.get("stream")))
        status, n, err, gone, sent, ssl_err = 502, 0, None, False, False, False
        try:
            conn.request(method, self.path, body=raw, headers=headers)
            sent = True
            resp = conn.getresponse()
            status = resp.status
            tap.sse = tap.sse or "text/event-stream" in (resp.getheader("content-type") or "")
            try:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in DROP | {"set-cookie"}:
                        self.send_header(k, v)
                self.end_headers()
            except OSError:
                gone = True
            while not gone and (chunk := resp.read1(65536)):
                tap.feed(chunk)
                n += len(chunk)
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    gone = True  # the client left: stop the upstream; the usage is known only if it already came
        except (OSError, http.client.HTTPException) as e:
            err = str(e)[:200]
            ssl_err = isinstance(e, ssl.SSLError)
        finally:
            conn.close()
            tap.close()
        if tap.complete:
            charge = self._settle(held, tap.model or request.get("model"), tap.usage, "usage")
        elif (not sent or ssl_err) and status == 502 and n == 0:  # TLS/connect error before any upstream response
            charge = self._settle(held, request.get("model"), {}, "transport error before response")
        elif gone or err or status == 200:  # it may have run: the reservation, the upper bound
            charge = self._settle(held, request.get("model"), None,
                                  "the client left before the usage" if gone else "no usage arrived")
        else:  # an error answer from the API, before any generation: not billed
            charge = self._settle(held, request.get("model"), tap.usage or {}, f"status {status}")
        srv.note(method, self.path, status, n, error=err, dropped=dropped, client_gone=gone or None,
                 usd=None if charge is None else round(charge, 6), reserved=round(held, 6) if srv.meter else None)


class ModelProxy(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 64  # the listen backlog: a burst of connects waits instead of failing

    def __init__(self, socket_path: Path, log_path: Path, dry: bool = False, agent: str = "agent",
                 meter: caps.ApiMeter | None = None, upstream: tuple[str, int, bool] | None = None,
                 read_timeout: float = READ_TIMEOUT_S, max_connections: int = MAX_CONNECTIONS):
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(str(socket_path), _Handler)
        self.socket_path, self.log_path, self.dry, self.agent, self.meter = socket_path, log_path, dry, agent, meter
        self.upstream_override = upstream
        self.read_timeout = read_timeout
        self._slots = threading.BoundedSemaphore(max_connections)
        self._lock = threading.Lock()

    def process_request(self, request, client_address) -> None:
        """A thread per request, at most max_connections at once; beyond that a 503, without a thread."""
        if not self._slots.acquire(blocking=False):
            try:
                request.setblocking(False)
                try:  # take what the client already sent (without waiting), so closing does not reset it
                    request.recv(1 << 16)
                except OSError:
                    pass
                request.settimeout(1)
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\ncontent-type: application/json\r\n"
                                b"x-should-retry: false\r\n\r\n"
                                b'{"type": "error", "error": {"type": "overloaded_error", '
                                b'"message": "too many requests in flight from this agent"}}')
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            self.note("-", "-", 503, 0, why="too many requests in flight")
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def budget(self) -> dict:
        m = self.meter
        if not m:
            return {"agent": self.agent, "api": None}
        return {"agent": self.agent, "api": {"spent_usd": round(m.spent(self.agent), 4), "cap_usd": m.cap_for(self.agent),
                                             "held_usd": round(m.held.get(self.agent, 0.0), 4),
                                             "run_spent_usd": round(m.spent(), 4), "run_cap_usd": m.run_cap_for(self.agent)}}

    def note(self, method: str, path: str, status: int, size: int, error: str | None = None, **extra) -> None:
        rec = {"t": time.time(), "agent": self.agent, "method": method, "path": path.split("?", 1)[0][:200],
               "status": status, "bytes": size, **({"error": error} if error else {}),
               **{k: v for k, v in extra.items() if v not in (None, [])}}
        with self._lock, open(self.log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def start(self) -> "ModelProxy":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


def socket_path(run_dir: Path, agent: str = "") -> Path:
    """A short path (Unix sockets allow ~108 bytes) in the operator's own directory (mode 0700), fresh per process and
    agent: nothing is ever removed. Inside the sandbox it is always bound at arc.sandbox.MODEL_SOCKET."""
    d = Path(f"/tmp/arc-{os.getuid()}")
    d.mkdir(mode=0o700, exist_ok=True)
    tag = hashlib.sha1(f"{run_dir.resolve()}\0{agent}".encode()).hexdigest()[:12]
    return d / f"{tag}-{os.getpid()}-{threading.get_ident() % 100000}.sock"


def loopback_upstream(dry: bool) -> tuple[str, int, bool] | None:
    """A dry run's loopback upstream for tests (ARC_PROXY_TEST_UPSTREAM=http://127.0.0.1:<port>), else None."""
    m = re.fullmatch(r"http://127\.0\.0\.1:(\d{1,5})", os.environ.get("ARC_PROXY_TEST_UPSTREAM", ""))
    return ("127.0.0.1", int(m.group(1)), False) if (dry and m) else None


def start(run_dir: Path, dry: bool, agent: str = "agent", meter: caps.ApiMeter | None = None) -> ModelProxy:
    """The proxy for one agent; the request log is runs/<rid>/proxy/requests.jsonl. A dry run under test may shorten
    the read timeout (ARC_PROXY_TEST_READ_TIMEOUT, with ARC_PROXY_TEST_UPSTREAM set)."""
    (run_dir / "proxy").mkdir(parents=True, exist_ok=True)
    up = loopback_upstream(dry)
    rt = READ_TIMEOUT_S
    if up and re.fullmatch(r"\d{1,2}(\.\d+)?", os.environ.get("ARC_PROXY_TEST_READ_TIMEOUT", "")):
        rt = max(0.5, min(READ_TIMEOUT_S, float(os.environ["ARC_PROXY_TEST_READ_TIMEOUT"])))
    return ModelProxy(socket_path(run_dir, agent), run_dir / "proxy" / "requests.jsonl", dry=dry, agent=agent,
                      meter=meter, upstream=up, read_timeout=rt).start()
