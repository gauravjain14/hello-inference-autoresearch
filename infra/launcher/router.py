"""The front door: several upstream engines behind one port, each session kept on one upstream.

    python infra/launcher/router.py --port 18100 --upstream c0=http://127.0.0.1:18101 --upstream c1=... \\
        [--policy share|least] [--share c0=0.9 --share c1=0.1] [--require-all] [--exit-on-down] \\
        [--stats-file F] [--log F] [--host 127.0.0.1] [--token-file F] [--upstream-header-file F] [--routes-file F]

Two users. The release phase (arc/release.py) puts the current release and a canary behind it with their recorded
shares; the engine job puts N copies of one engine behind it (lane G2). Standard library only, so any Python 3.10+
runs it (the job image's /opt/resin-deps/.venv/bin/python included).

- Sessions. A session is the `X-Session-Id` header when the client sends one, else the first two chat messages
  (infra/h200/arc_v41_proxy.SessionRouter's rule: AgentX busts the first-turn prefix per session). A session stays on
  its upstream while that upstream is ready, so its prefix cache is reused. A request with neither is routed alone.
- New sessions. `share` (default): a hash of the session against the ready upstreams' shares, so the same session
  lands on the same release even after a restart. `least`: the ready upstream with the fewest requests in flight (then the fewest sessions).
- Readiness. Every `--probe-s` seconds each upstream's GET /health is probed; an upstream that fails `--down-after`
  probes in a row, or refuses a connection, is skipped until it answers again, and its sessions move. GET /health
  here answers 200 when at least one upstream is ready (`--require-all`: every one), else 503. `--exit-on-down` ends
  the router with code 3 when an upstream that was up goes down (an engine job must not measure fewer copies).
- Tagging. Every relayed response carries `X-Arc-Upstream: <id>` (a release id, for releases), and the upstream
  gets the same header. `--log` writes one line per request: {t, upstream, session, new_session, status, refused};
  `session` is salted per process, so a log line never lets anyone test a guess of a prompt, and the client's
  X-Request-Id is written only with `--log-request-ids` (benchmarks join it to the harness's records; live traffic
  keeps client ids out, as lane L1's telemetry does). GET /router/stats returns the per-upstream counts; `--stats-file` is rewritten every probe.
- Auth. With `--token-file` (one token per line), every path needs `Authorization: Bearer <token>`, and the client's
  Authorization header is never forwarded. Without it the router binds only to a loopback address: no public endpoint
  without auth. `--upstream-header-file` (JSON {header: value}) adds headers to every upstream request, e.g. Modal's
  proxy-auth `Modal-Key` and `Modal-Secret`.
- Routes. `--routes-file` (JSON {"upstreams": [{"id", "url", "share"}], "killed": false}) replaces the upstreams and
  shares whenever the file changes; sessions on an upstream that is still listed stay where they are. An upstream with
  `"off": true` gets no request, and its sessions move at once (a canary that is taken out).
- Kill switch. `"killed": true` in the routes file (or Router.kill): every request is refused with 503 until it is
  lifted, and /health says so. GET /health/live answers 200 while this process runs, whatever the upstreams do.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

TAG = "X-Arc-Upstream"
CONNECT_S, CONNECT_TRIES = 3.0, 4  # a lost SYN or DNS answer otherwise holds a request for 5 to 137 s (seen 2026-12-03)
MAX_IDLE = 256  # kept-alive connections per upstream
HOP = ("host", "content-length", "transfer-encoding", "connection", "keep-alive", "proxy-connection", "te",
       "upgrade", "trailer")


def session_key(headers, body: bytes | None) -> tuple[str | None, bool]:
    """(key, sticky). The client's X-Session-Id, else a hash of the first two chat messages, else none."""
    sid = headers.get("X-Session-Id") if headers is not None else None
    if sid:
        return hashlib.sha1(b"sid:" + sid.encode()).hexdigest(), True
    try:
        msgs = json.loads(body or b"{}").get("messages")
    except (ValueError, AttributeError):
        msgs = None
    if isinstance(msgs, list) and msgs:
        return hashlib.sha1(json.dumps(msgs[:2], sort_keys=True).encode()).hexdigest(), True
    return None, False


class Upstream:
    def __init__(self, uid: str, url: str, share: float = 1.0):
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"upstream {uid}: {url!r} is not an http(s) URL")
        self.id, self.url, self.share = uid, url.rstrip("/"), float(share)
        self.https, self.host = u.scheme == "https", u.hostname
        self.port = u.port or (443 if self.https else 80)
        self.base = u.path.rstrip("/")
        self.off = False  # taken out: no request goes there, and its sessions move
        self.ready = False
        self.ever_up = False
        self.fails = 0
        self.requests = self.sessions = self.errors = self.inflight = 0
        self._idle: list[http.client.HTTPConnection] = []  # kept alive, shared by every client's thread
        self._idle_lock = threading.Lock()

    def connect(self, timeout: float) -> http.client.HTTPConnection:
        """A new connection; `timeout` is for its reads. Connecting itself is quick or tried again."""
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        for i in range(CONNECT_TRIES):
            conn = cls(self.host, self.port, timeout=min(timeout, CONNECT_S))
            try:
                conn.connect()
            except (socket.timeout, socket.gaierror):
                conn.close()
                if i + 1 == CONNECT_TRIES:
                    raise
                continue
            conn.sock.settimeout(timeout)
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # tokens leave as they come
            return conn
        raise AssertionError("unreachable")

    def take(self, timeout: float, new: bool = False) -> tuple[http.client.HTTPConnection, bool]:
        """(a connection, was it kept alive from an earlier request)."""
        if not new:
            with self._idle_lock:
                if self._idle:
                    return self._idle.pop(), True
        return self.connect(timeout), False

    def give(self, conn: http.client.HTTPConnection) -> None:
        with self._idle_lock:
            if len(self._idle) < MAX_IDLE:
                self._idle.append(conn)
                return
        conn.close()

    def view(self) -> dict:
        return {"url": self.url, "share": self.share, "off": self.off, "ready": self.ready, "requests": self.requests,
                "sessions": self.sessions, "errors": self.errors, "inflight": self.inflight}


class Router:
    def __init__(self, upstreams: list[Upstream], policy: str = "share", require_all: bool = False,
                 upstream_headers: dict | None = None, down_after: int = 3, timeout_s: float = 7200.0):
        if policy not in ("share", "least"):
            raise ValueError(f"policy must be share or least, not {policy!r}")
        if not upstreams:
            raise ValueError("at least one upstream")
        if len({u.id for u in upstreams}) != len(upstreams):
            raise ValueError("upstream ids must be unique")
        self.ups = {u.id: u for u in upstreams}
        self.policy, self.require_all, self.down_after, self.timeout_s = policy, require_all, down_after, timeout_s
        # headers added to every upstream request: a dict, or a function of the upstream (credentials that expire)
        self._extra = upstream_headers if callable(upstream_headers) else (lambda _up, h=dict(upstream_headers or {}): h)
        self.killed: str | None = None  # why every request is refused, while the kill switch is on
        self.sticky: dict[str, str] = {}
        self.lock = threading.Lock()
        self.down: list[str] = []  # upstreams that were up and went down, in order

    def extra(self, up: Upstream) -> dict:
        try:
            return dict(self._extra(up) or {})
        except Exception as e:  # noqa: BLE001 - no credentials: the request can't be sent, like a refused connection
            raise OSError(f"no credentials for upstream {up.id}: {type(e).__name__}") from e

    def kill(self, why: str | None) -> None:
        """Refuse every request from now on (None: lift it)."""
        with self.lock:
            self.killed = (why or "killed") if why is not None else None

    # ---- choosing --------------------------------------------------------------------------------------------
    def _new(self, key: str, ready: list[Upstream]) -> Upstream:
        if self.policy == "least":
            return min(ready, key=lambda u: (u.inflight, u.sessions, u.id))  # ties: fewest sessions so far
        total = sum(max(0.0, u.share) for u in ready)
        if total <= 0:  # every ready upstream has share 0 (e.g. only a canary at 0 is left): spread evenly
            return ready[int(key[:8], 16) % len(ready)]
        x = int(key[:13], 16) / 16 ** 13 * total
        for u in sorted(ready, key=lambda u: u.id):
            x -= max(0.0, u.share)
            if x < 0:
                return u
        return sorted(ready, key=lambda u: u.id)[-1]

    def acquire(self, key: str | None, sticky: bool) -> tuple[Upstream | None, bool]:
        """The upstream for one request, counted in flight; (None, False) when no upstream is ready."""
        with self.lock:
            ready = [u for u in self.ups.values() if u.ready and not u.off]
            if not ready or self.killed is not None:
                return None, False
            k = key or uuid.uuid4().hex
            cur = self.ups.get(self.sticky.get(k, "")) if sticky else None
            new = cur is None or not cur.ready or cur.off
            up = self._new(k, ready) if new else cur
            if sticky and new:
                self.sticky[k] = up.id
                up.sessions += 1
            up.inflight += 1
            up.requests += 1
            return up, new and sticky

    def release(self, up: Upstream, ok: bool) -> None:
        with self.lock:
            up.inflight -= 1
            if not ok:
                up.errors += 1

    def any_ready(self) -> Upstream | None:
        with self.lock:
            ready = sorted((u for u in self.ups.values() if u.ready and not u.off), key=lambda u: (u.inflight, u.id))
            return ready[0] if ready else None

    def healthy(self) -> bool:
        with self.lock:
            states = [u.ready for u in self.ups.values() if not u.off]
            if self.killed is not None:
                return False
        return bool(states) and all(states) if self.require_all else any(states)

    # ---- readiness -------------------------------------------------------------------------------------------
    def mark(self, up: Upstream, ok: bool, hard: bool = False) -> None:
        with self.lock:
            if ok:
                up.fails, up.ready, up.ever_up = 0, True, True
                return
            up.fails = self.down_after if hard else up.fails + 1
            if up.fails >= self.down_after and up.ready:
                up.ready = False
                if up.ever_up:
                    self.down.append(up.id)

    def probe_once(self) -> None:
        for up in list(self.ups.values()):
            try:
                conn = up.connect(timeout=5)
                conn.request("GET", up.base + "/health", headers=self.extra(up))
                r = conn.getresponse()
                r.read()
                conn.close()
                self.mark(up, r.status == 200)
            except Exception:  # noqa: BLE001 - no answer, or no credentials for it: either way it can't be used
                self.mark(up, False)

    def set_routes(self, routes: list[dict]) -> None:
        """Replace the upstreams and shares; an upstream still listed keeps its state and its sessions."""
        with self.lock:
            new = {}
            for r in routes:
                old = self.ups.get(r["id"])
                if old is not None and old.url == str(r["url"]).rstrip("/"):
                    old.share = float(r.get("share", 1.0))
                    new[old.id] = old
                else:
                    new[r["id"]] = Upstream(r["id"], r["url"], r.get("share", 1.0))
                new[r["id"]].off = r.get("off") is True
            if not new:
                raise ValueError("routes name no upstream")
            self.ups = new
            self.sticky = {k: v for k, v in self.sticky.items() if v in new}

    def stats(self) -> dict:
        with self.lock:
            return {"t": time.time(), "policy": self.policy, "healthy": None, "killed": self.killed,
                    "upstreams": {u.id: u.view() for u in self.ups.values()}, "down": list(self.down)}


def _tokens(path: str | None) -> list[bytes]:
    if not path:
        return []
    toks = [ln.strip().encode() for ln in open(path).read().splitlines() if ln.strip()]
    if not toks:
        raise ValueError(f"{path} holds no token")
    return [hashlib.sha256(t).digest() for t in toks]


def _loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024  # the default backlog of 5 resets connections when hundreds of sessions start at once


def serve(router: Router, host: str = "127.0.0.1", port: int = 0, tokens: list[bytes] | None = None,
          log_path: str | None = None, log_request_ids: bool = False) -> ThreadingHTTPServer:
    """Start the front door in a background thread; returns the server (server_address has the port)."""
    if not tokens and not _loopback(host):
        raise ValueError(f"refusing to listen on {host} without --token-file: no public endpoint without auth")
    log = open(log_path, "a", buffering=1) if log_path else None
    salt = os.urandom(16)
    log_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *args):  # quiet; --log has the per-request lines
            pass

        def _authorized(self) -> bool:
            if not tokens:
                return True
            got = self.headers.get("Authorization", "")
            if not got.startswith("Bearer "):
                return False
            h = hashlib.sha256(got[7:].strip().encode()).digest()
            return any(hmac.compare_digest(h, t) for t in tokens)

        def _json(self, status: int, payload: dict, extra: dict | None = None) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send(self, up: Upstream, method: str, body: bytes | None):
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP
                       and not (tokens and k.lower() == "authorization")}
            headers.update(router.extra(up))
            headers[TAG] = up.id
            if body is not None:
                headers["Content-Length"] = str(len(body))
            for attempt in (0, 1):
                conn, reused = up.take(router.timeout_s, new=bool(attempt))
                try:
                    conn.request(method, up.base + self.path, body=body, headers=headers)
                    return conn, conn.getresponse()
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                    conn.close()  # a kept-alive connection the upstream had closed: once more on a new one
                    if not reused or attempt:
                        raise
                except BaseException:
                    conn.close()
                    raise
            raise AssertionError("unreachable")

        def _relay(self, up: Upstream, method: str, body: bytes | None) -> int:
            conn, resp = self._send(up, method, body)
            try:
                status = self._answer(up, resp)
            except BaseException as e:  # the client went away (closing here cancels the generation), or the upstream did
                conn.close()
                if isinstance(e, OSError):
                    self.close_connection = True
                raise
            if resp.will_close:
                conn.close()
            else:
                up.give(conn)
            return status

        def _answer(self, up: Upstream, resp) -> int:
            self.send_response(resp.status)
            chunked = resp.getheader("Transfer-Encoding", "").lower() == "chunked" or resp.getheader(
                "Content-Length") is None
            for k, v in resp.getheaders():
                if k.lower() not in HOP and k.lower() != TAG.lower():
                    self.send_header(k, v)
            self.send_header(TAG, up.id)
            if chunked:  # SSE: every piece goes out as soon as it arrives
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    data = resp.read1(65536)
                    if not data:
                        break
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            return resp.status

        def _route(self, method: str) -> None:
            if not self._authorized():
                return self._json(401, {"error": {"message": "missing or wrong bearer token",
                                                  "type": "authentication_error"}})
            path = self.path.split("?")[0]
            if path == "/health/live":
                return self._json(200, {"status": "ok"})
            if path == "/health":
                ok = router.healthy()
                return self._json(200 if ok else 503, {"status": "ok" if ok else "unavailable",
                                                       **({"killed": router.killed} if router.killed else {})})
            if path == "/router/stats":
                return self._json(200, {**router.stats(), "healthy": router.healthy()})
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else None
            key, sticky = session_key(self.headers, body) if method == "POST" else (None, False)
            for attempt in (0, 1):  # a refused connection never reached the engine: once more on another upstream
                up, new = router.acquire(key, sticky)
                if up is None:
                    why = f"stopped by the kill switch: {router.killed}" if router.killed else "no upstream is ready"
                    return self._json(503, {"error": {"message": why, "type": "unavailable"}})
                status, ok, refused = 502, False, False
                try:
                    status = self._relay(up, method, body)
                    ok = status < 500
                except (socket.timeout, http.client.HTTPException, OSError) as e:
                    refused = isinstance(e, ConnectionRefusedError)
                    if refused:
                        router.mark(up, False, hard=True)
                    if not (refused and attempt == 0) and not getattr(self, "_headers_sent", False):
                        try:
                            self._json(502, {"error": {"message": f"upstream {up.id}: {type(e).__name__}",
                                                       "type": "upstream_error"}}, {TAG: up.id})
                        except OSError:
                            pass
                finally:
                    router.release(up, ok)
                    if log is not None:
                        with log_lock:
                            log.write(json.dumps({"t": time.time(), "upstream": up.id,
                                                  "session": hashlib.sha256(salt + key.encode()).hexdigest()[:16]
                                                  if key else None, "new_session": new,
                                                  "status": status, "refused": refused,
                                                  **({"x_request_id": self.headers.get("X-Request-Id")}
                                                     if log_request_ids else {})}) + "\n")
                if not refused:
                    return

        def send_response(self, code, message=None):  # noqa: D401 - remember that a status line went out
            self._headers_sent = True
            super().send_response(code, message)

        def handle_one_request(self):
            self._headers_sent = False
            super().handle_one_request()

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    server = _Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="router", daemon=True).start()
    return server


def _pairs(items: list[str], what: str) -> list[tuple[str, str]]:
    out = []
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"--{what} wants id=value, got {it!r}")
        out.append((k, v))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--upstream", action="append", default=[], help="id=url, repeated")
    ap.add_argument("--share", action="append", default=[], help="id=fraction (policy share; default equal)")
    ap.add_argument("--policy", choices=("share", "least"), default="share")
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--exit-on-down", action="store_true")
    ap.add_argument("--probe-s", type=float, default=2.0)
    ap.add_argument("--down-after", type=int, default=3)
    ap.add_argument("--stats-file")
    ap.add_argument("--log")
    ap.add_argument("--log-request-ids", action="store_true", help="also log the client's X-Request-Id (benchmarks)")
    ap.add_argument("--token-file")
    ap.add_argument("--upstream-header-file")
    ap.add_argument("--routes-file")
    a = ap.parse_args(argv)
    shares = dict(_pairs(a.share, "share"))
    ups = [Upstream(k, v, float(shares.get(k, 1.0))) for k, v in _pairs(a.upstream, "upstream")]
    routes_mtime = None
    if a.routes_file:
        ups = [Upstream(r["id"], r["url"], r.get("share", 1.0)) for r in json.load(open(a.routes_file))["upstreams"]]
        routes_mtime = 0.0  # read once more below: its kill switch and its `off` marks
    extra = json.load(open(a.upstream_header_file)) if a.upstream_header_file else {}
    router = Router(ups, policy=a.policy, require_all=a.require_all, upstream_headers=extra, down_after=a.down_after)
    server = serve(router, a.host, a.port, _tokens(a.token_file), a.log, a.log_request_ids)
    print(f"[router] listening on {a.host}:{server.server_address[1]}: "
          + ", ".join(f"{u.id}={u.url}" for u in router.ups.values()), flush=True)

    def write_stats() -> None:
        if a.stats_file:
            tmp = a.stats_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump({**router.stats(), "healthy": router.healthy()}, f)
            os.replace(tmp, a.stats_file)

    try:
        while True:
            if a.routes_file and os.stat(a.routes_file).st_mtime != routes_mtime:
                routes_mtime = os.stat(a.routes_file).st_mtime
                try:
                    routes = json.load(open(a.routes_file))
                    router.set_routes(routes["upstreams"])
                    router.kill(str(routes.get("why") or "killed") if routes.get("killed") is True else None)
                except (ValueError, KeyError, TypeError) as e:
                    print(f"[router] routes file ignored: {e}", flush=True)
            router.probe_once()
            write_stats()
            if a.exit_on_down and router.down:
                print(f"[router] upstream {router.down[0]} went down: exiting", flush=True)
                return 3
            time.sleep(a.probe_s)
    except KeyboardInterrupt:
        return 0
    finally:
        write_stats()


if __name__ == "__main__":
    sys.exit(main())
