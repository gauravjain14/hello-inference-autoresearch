"""The model-API proxy's limits and the spend caps: prices, the meter's reservations, alerts, the request schema, usage
metering over a real Unix socket against a loopback upstream, and the sandbox's object-store mounts."""
from __future__ import annotations

import base64
import http.server
import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from arc import agents, caps, model_proxy, sandbox


# ---- prices and the meter ----------------------------------------------------------------------------------------
def test_prices_by_longest_prefix_and_unknown_models_at_the_top_rate():
    t = caps.PRICES
    assert caps.price("claude-opus-5-5", t) == (4.0, 20.0, 0.20)
    assert caps.price("claude-opus-5", t) == (5.0, 25.0, 0.50)
    assert caps.price("claude-sonnet-5-5[1m]", t) == (2.0, 10.0, 0.10)
    assert caps.price("some-new-model", t) == (10.0, 50.0, 1.0)
    assert caps.price(None, t) == (10.0, 50.0, 1.0)


def test_usage_cost_counts_every_meter():
    u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000,
         "cache_creation_input_tokens": 2_000_000, "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000}}
    # 4 in + 20 out + 0.2 read + 4*1.25 (5-minute write) + 4*2 (1-hour write)
    assert caps.usd("claude-opus-5-5", u, table=caps.PRICES) == pytest.approx(4 + 20 + 0.2 + 5 + 8)
    assert caps.usd("claude-opus-5-5", {"output_tokens": 1_000_000, "speed": "fast"}, table=caps.PRICES) == 40
    assert caps.usd("claude-opus-5-5", {"input_tokens": -5, "output_tokens": "x"}, table=caps.PRICES) == 0


def test_meter_reserves_settles_and_persists(tmp_path):
    log = tmp_path / "spend.jsonl"
    m = caps.ApiMeter(log, agent_cap=5, run_cap=8)
    assert m.reserve("a", 3) is None and m.reserve("a", 2) is None
    assert "holds $5.00 for requests in flight" in m.reserve("a", 0.01)  # what is held counts against the cap
    m.settle("a", 3, "claude-opus-5-5", {"input_tokens": 250_000}, "usage")  # true cost $1
    m.settle("a", 2, "claude-opus-5-5", None, "the client left before the usage")  # the reservation: $2
    assert m.spent("a") == pytest.approx(3) and m.held["a"] == 0
    assert m.reserve("b", 4.0) is None
    assert "the run's agents have spent or hold $7.00" in m.reserve("c", 1.2)  # the run's cap, $8
    m.settle("b", 4.0, "claude-opus-5-5", {}, "status 529")  # an error answer: not billed
    again = caps.ApiMeter(log, agent_cap=5, run_cap=8)  # a restarted orchestrator resumes the totals
    assert again.spent("a") == pytest.approx(3) and again.spent() == pytest.approx(3)


def test_the_run_api_cap_is_derived_from_budget_and_agents():
    from arc.spec import RunSpec
    s = RunSpec.model_validate({"model": "a/b"})
    assert s.lanes.max_agent_usd == 25 and s.lanes.max_api_usd is None
    assert s.api_cap() == 75  # one wave: 3 agents x $25 > half of the $25 budget
    assert RunSpec.model_validate({"model": "a/b", "budget_usd": 800}).api_cap() == 400  # half the budget
    assert RunSpec.model_validate({"model": "a/b", "lanes": {"max_api_usd": 30}}).api_cap() == 30  # the owner's
    for bad in ({"max_agent_usd": 0}, {"max_agent_usd": float("inf")}, {"max_agent_usd": float("nan")},
                {"max_agent_usd": 5000}, {"max_api_usd": 1e309}, {"max_api_usd": -1}, {"max_job_usd": float("inf")},
                {"max_concurrent": 0}, {"max_concurrent": 10_000}):
        with pytest.raises(ValueError):
            RunSpec.model_validate({"model": "a/b", "lanes": bad})
    tiny = RunSpec.model_validate({"model": "a/b", "budget_usd": 0.5, "lanes": {"max_agent_usd": 0.3, "max_concurrent": 1}})
    assert tiny.api_cap() == 1  # rounded up: never less than one wave, never $0


def test_out_of_range_caps_get_a_422_not_a_500():
    from fastapi.testclient import TestClient
    from arc.launcher import app
    c = TestClient(app)
    for lanes in ('{"max_api_usd": 1e309}', '{"max_agent_usd": NaN}', '{"max_concurrent": 10000}'):
        r = c.post("/v1/preview", content='{"model": "openai/gpt-oss-20b", "lanes": %s}' % lanes,
                   headers={"content-type": "application/json"})
        assert r.status_code == 422 and r.json()["detail"][0]["loc"][:2] == ["body", "lanes"], (lanes, r.text[:200])


def test_alerts_fire_once_per_scope_and_level():
    due = caps.alerts_due([("run:api", 21, 25), ("agent:x:api", 1, 5), ("agent:y:api", 6, 5)], set())
    assert {(a["scope"], a["level"]) for a in due} == {("run:api", "approaching"), ("agent:y:api", "approaching"),
                                                       ("agent:y:api", "reached")}
    seen = {(a["scope"], a["level"]) for a in due}
    assert caps.alerts_due([("run:api", 24, 25), ("agent:y:api", 9, 5)], seen) == []
    refused = caps.alerts_due([("agent:x:api", 4.4, 5)], seen, {"agent:x:api"})  # refused before $5: reached
    assert [(a["level"], "refused at the cap" in a["summary"]) for a in refused] == [("approaching", False),
                                                                                    ("reached", True)]


# ---- what a request may carry ------------------------------------------------------------------------------------
def test_only_listed_betas_pass():
    keep, drop = model_proxy.clean_betas(["mcp-client-2025-04-04, claude-code-20250219", "web-fetch-2025-09-10"],
                                         model_proxy.BETAS)
    assert keep == ["claude-code-20250219"] and drop == ["mcp-client-2025-04-04", "web-fetch-2025-09-10"]


CLAUDE_CODE = {  # the shape Claude Code sends (seen through the proxy, 2026-12-02)
    "model": "claude-opus-5-5", "max_tokens": 128000, "stream": True, "metadata": {"user_id": "u"},
    "system": [{"type": "text", "text": "You are", "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                 {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                                   {"type": "tool_use", "id": "t1", "name": "Read", "caller": {"type": "direct"},
                                                    "input": {"file_path": "/a", "url": "not fetched: tool input"}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                     {"type": "text", "text": "file"},
                     {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}]}]},
                 {"role": "system", "content": [{"type": "text", "text": "reminder", "cache_control": {"type": "ephemeral"}}],
                  "output_config": {"effort": "medium"}}],
    "tools": [{"name": "Read", "description": "d", "input_schema": {"type": "object"}, "defer_loading": False}],
    "thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"},
    "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}}


def _with(**kw) -> dict:
    return {**json.loads(json.dumps(CLAUDE_CODE)), **kw}


@pytest.mark.parametrize("body,why", [
    (_with(mcp_servers=[{"type": "url", "url": "https://x", "name": "x"}]), "top-level fields not allowed"),
    (_with(container={"skills": []}), "top-level fields not allowed"),
    (_with(tools=[{"type": "web_fetch_20250910", "name": "web_fetch"}]), "only custom tools"),
    (_with(tools=[{"type": "mcp_toolset", "mcp_server_name": "x"}]), "only custom tools"),
    (_with(messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://x"}}]}]),
     "source type 'url' is not allowed"),
    (_with(messages=[{"role": "user", "content": [{"type": "document", "source": {"type": "file", "file_id": "f"}}]}]),
     "source type 'file' is not allowed"),
    (_with(messages=[{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [
        {"type": "document", "source": {"type": "url", "url": "https://x"}}]}]}]), "source type 'url'"),
    (_with(messages=[{"role": "user", "content": [{"type": "server_tool_use", "name": "web_search"}]}]),
     "content block type 'server_tool_use'"),
    (_with(messages=[{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [
        {"type": "tool_reference", "tool_name": "x"}]}]}]), "content block type 'tool_reference'"),
    (_with(system=[{"type": "document", "source": {"type": "url", "url": "https://x"}}]), "content block type"),
    (_with(context_management={"edits": [{"type": "compact_20260112"}]}), "only clear_* edits"),
    (_with(messages=[{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x", "input": {},
                                                         "caller": {"type": "code_execution_20260120"}}]}]),
     "caller must be direct"),
    (_with(messages=[{"role": "user", "content": "x", "output_config": {"effort": "max"}}]), "only a system message"),
    (_with(messages=[{"role": "system", "content": "x", "output_config": {"format": {}}}]), "effort only"),
    ([1, 2], "JSON object"),
])
def test_the_body_schema_refuses_anything_else(body, why):
    with pytest.raises(model_proxy.Refused, match=why.replace("(", r"\(").replace("*", r"\*")):
        model_proxy.check_body(body)


def test_the_body_schema_takes_claude_codes_requests():
    model_proxy.check_body(CLAUDE_CODE)
    model_proxy.check_body({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5,
                            "system": "plain", "tools": [{"type": "custom", "name": "x", "input_schema": {}}]})


def test_the_reservation_is_an_upper_bound():
    raw = json.dumps(CLAUDE_CODE).encode()
    r = model_proxy.reservation(CLAUDE_CODE, raw)
    prompt = len(raw) - 4 + model_proxy.IMAGE_TOKENS + model_proxy.OVERHEAD_TOKENS  # one token per byte, a bound/image
    assert r == pytest.approx((prompt * 4 * 1.25 + 128_000 * 20) / 1e6)  # cache_control: the 5-minute write rate
    pdf = base64.b64encode(b"%PDF /Type /Page x /Type /Pages /Type /Page y").decode()
    doc = {"model": "claude-opus-5-5", "max_tokens": 10, "speed": "fast", "messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf}}]}]}
    raw = json.dumps(doc).encode()
    prompt = len(raw) - len(pdf) + 2 * model_proxy.PDF_PAGE_TOKENS + model_proxy.OVERHEAD_TOKENS
    assert model_proxy.reservation(doc, raw) == pytest.approx(2 * (prompt * 4 + 10 * 20) / 1e6)


def test_usage_tap_reads_sse_across_chunk_boundaries_and_json_bodies():
    sse = (b'event: message_start\ndata: {"type": "message_start", "message": {"model": "claude-opus-5-5", '
           b'"usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 1}}}\n\n'
           b'data: {"type": "message_delta", "usage": {"output_tokens": 70}}\n\ndata: {"type": "message_stop"}\n\n')
    tap = model_proxy.UsageTap(sse=True)
    for i in range(0, len(sse), 7):
        tap.feed(sse[i:i + 7])
    tap.close()
    assert tap.complete and tap.model == "claude-opus-5-5"
    assert tap.usage == {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 70}
    js = model_proxy.UsageTap(sse=False)
    js.feed(b'{"model": "claude-sonnet-5-5", "usage": {"input_tokens": 3, "output_tokens": 4}}')
    js.close()
    assert js.complete and js.usage == {"input_tokens": 3, "output_tokens": 4}


# ---- the proxy over its socket -----------------------------------------------------------------------------------
class _Upstream(http.server.BaseHTTPRequestHandler):
    """Bills each request its max_tokens as output (so the true cost is the reservation's output part)."""
    seen: list = []
    release = threading.Event()  # user_id "hold": the stream pauses after its first event until the test sets it

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        _Upstream.seen.append({"headers": dict(self.headers), "body": body})
        n = int(body.get("max_tokens") or 0)
        uid = str((body.get("metadata") or {}).get("user_id") or "0")
        if body.get("stream") and uid == "hold":  # deterministic: more events only after the client has left
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"type": "message_start", "message": {"model": "claude-opus-5-5", '
                             b'"usage": {"input_tokens": 1, "output_tokens": 1}}}\n\n')
            self.wfile.flush()
            _Upstream.release.wait(30)
            try:
                self.wfile.write(b"data: {}\n\n" * 10)  # the proxy's write of this to the closed client fails
                self.wfile.flush()
                time.sleep(1)
                self.wfile.write(b'data: {"type": "message_delta", "usage": {"output_tokens": %d}}\n\n' % n)
                self.wfile.flush()
            except OSError:
                pass  # the proxy hung up on us once its client left
            return
        wait = float(uid)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"type": "message_start", "message": {"model": "claude-opus-5-5", '
                             b'"usage": {"input_tokens": 1, "output_tokens": 1}}}\n\n' + b"data: {}\n\n" * 2000)
            self.wfile.flush()
            time.sleep(wait)
            self.wfile.write(b'data: {"type": "message_delta", "usage": {"output_tokens": %d}}\n\n'
                             b'data: {"type": "message_stop"}\n\n' % n)
            return
        time.sleep(wait)
        out = json.dumps({"model": body.get("model"), "usage": {"input_tokens": 0, "output_tokens": n}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture()
def proxy(tmp_path):
    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    meter = caps.ApiMeter(tmp_path / "spend.jsonl", agent_cap=5, run_cap=25)
    sock = model_proxy.socket_path(tmp_path, "lane-a")  # short (Unix socket paths are limited) and fresh
    p = model_proxy.ModelProxy(sock, tmp_path / "requests.jsonl", dry=True, agent="lane-a", meter=meter,
                               upstream=("127.0.0.1", up.server_address[1], False), read_timeout=1,
                               max_connections=16).start()
    _Upstream.seen = []
    yield p
    p.shutdown()
    up.shutdown()


def _send(p, method, path, body=b"{}", headers="", length=None, read=True) -> tuple[int, bytes]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(str(p.socket_path))
    try:  # a proxy that refuses at once (503 with every slot taken) may answer and close before the request is sent:
        s.sendall(f"{method} {path} HTTP/1.1\r\nHost: x\r\n{headers}"  # its answer is still in our buffer
                  f"Content-Length: {len(body) if length is None else length}\r\n\r\n".encode() + body)
    except (BrokenPipeError, ConnectionResetError):  # 1 failure in a loaded suite shard (5b4cf967), 0 in 20 copies
        pass
    out = b""
    try:  # read to the end: the loop ends only when the proxy closes (a socket left open times out and fails)
        while chunk := s.recv(65536):
            out += chunk
    except ConnectionResetError:
        pass
    return (int(out.split(b" ", 2)[1]) if out else 0), out.split(b"\r\n\r\n", 1)[-1]


def _msg(**kw) -> bytes:
    return json.dumps({"model": "claude-opus-5-5", "max_tokens": 16, "messages": [], **kw}).encode()


def test_proxy_settles_to_usage_and_refuses_what_does_not_fit(proxy):
    assert _send(proxy, "POST", "/v1/messages", _msg(max_tokens=100_000))[0] == 200  # reserved ~$2.01, costs $2
    assert proxy.meter.spent("lane-a") == pytest.approx(2.0) and proxy.meter.held["lane-a"] == 0
    assert _send(proxy, "POST", "/v1/messages", _msg(max_tokens=100_000, stream=True))[0] == 200  # $2 more
    status, body = _send(proxy, "POST", "/v1/messages", _msg(max_tokens=60_000))  # $1.20 > the $1 left
    assert status == 403 and b"budget_exhausted" in body
    assert _send(proxy, "POST", "/v1/messages", _msg(max_tokens=40_000))[0] == 200  # $0.80 fits
    assert proxy.meter.spent("lane-a") <= 5.0
    assert _send(proxy, "POST", "/v1/messages/count_tokens", _msg())[0] == 200  # free, not capped
    budget = json.loads(_send(proxy, "GET", "/arc/budget")[1])
    assert budget["agent"] == "lane-a" and budget["api"]["cap_usd"] == 5 and budget["api"]["held_usd"] == 0


def test_parallel_requests_cannot_pass_the_cap(proxy):
    body = _msg(max_tokens=30_000, metadata={"user_id": "1.0"})  # reserved ~$0.60, held for a second upstream
    out: list[int] = []
    threads = [threading.Thread(target=lambda: out.append(_send(proxy, "POST", "/v1/messages", body)[0]))
               for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out.count(200) == 8 and out.count(403) == 2, out  # $0.60 each against $5: eight fit
    assert proxy.meter.spent("lane-a") <= 5.0 + 1e-9


def test_a_client_that_leaves_is_charged_the_reservation(proxy):
    body = _msg(max_tokens=50_000, stream=True, metadata={"user_id": "hold"})  # true cost would be $1
    _Upstream.release.clear()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(proxy.socket_path))
    s.sendall(f"POST /v1/messages HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    s.recv(1024)
    s.close()  # gone after the first bytes, before any usage: only then does the upstream go on
    _Upstream.release.set()
    # wait for the settlement itself, not a fixed time: the proxy writes it once its upstream read notices the
    # client is gone (the mock upstream streams for 2 s), and other records may land after it
    deadline, left = time.monotonic() + 60, []
    while not left and time.monotonic() < deadline:
        lines = proxy.meter.log.read_text().splitlines() if proxy.meter.log.exists() else []
        left = [r for r in map(json.loads, lines) if r.get("basis") == "the client left before the usage"]
        if not left:
            time.sleep(0.05)
    assert left, "no settlement for the client that left"
    rec = left[-1]
    assert rec["usd"] == pytest.approx(rec["reserved"])
    assert rec["usd"] >= 1.0  # never less than what the response would have cost


def test_proxy_strips_credentials_and_betas(proxy):
    _send(proxy, "POST", "/v1/messages", _msg(), "x-api-key: sk-agent\r\nauthorization: Bearer agent\r\n"
                                                  "accept-encoding: gzip, br\r\n"
                                                  "anthropic-beta: mcp-client-2025-04-04,claude-code-20250219\r\n")
    got = _Upstream.seen[-1]
    lower = {k.lower(): v for k, v in got["headers"].items()}
    assert "x-api-key" not in lower and "authorization" not in lower  # a dry test upstream gets no credentials
    assert lower["anthropic-beta"] == "claude-code-20250219"
    assert lower.get("accept-encoding", "identity") == "identity"  # uncompressed, so the usage can be read
    log = [json.loads(ln) for ln in proxy.log_path.read_text().splitlines()]
    assert "beta:mcp-client-2025-04-04" in log[-1]["dropped"]


def test_proxy_refuses_bodies_outside_the_schema_before_the_upstream(proxy):
    status, body = _send(proxy, "POST", "/v1/messages", _msg(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://evil.example/x.png"}}]}]))
    assert status == 400 and b"source type 'url' is not allowed" in body
    assert _send(proxy, "POST", "/v1/messages", _msg(mcp_servers=[]))[0] == 400
    assert _Upstream.seen == []
    log = [json.loads(ln) for ln in proxy.log_path.read_text().splitlines()]
    assert log[-1]["refused"] is True and "top-level fields" in log[-1]["why"]


def test_proxy_size_time_and_connection_limits(proxy):
    assert _send(proxy, "POST", "/v1/messages", b"{}", length=10_000_000_000)[0] == 413
    assert _send(proxy, "POST", "/v1/messages", b"{}", "transfer-encoding: chunked\r\n")[0] == 411
    assert _send(proxy, "POST", "/v1/messages", b"{}", length="-1")[0] == 400
    assert _send(proxy, "POST", "/v1/messages", b"not json")[0] == 400
    assert _send(proxy, "GET", "/v1/messages")[0] == 403
    t0 = time.time()
    assert _send(proxy, "POST", "/v1/messages", b"{}", length=1000)[0] == 408  # the body never comes: 1 s
    assert time.time() - t0 < 5
    held = []
    for _ in range(16):  # every slot, each sending nothing
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(proxy.socket_path))
        held.append(s)
    time.sleep(0.2)
    assert _send(proxy, "GET", "/arc/budget")[0] == 503  # a fifth gets no thread
    time.sleep(1.5)  # the read timeout frees them
    assert _send(proxy, "GET", "/arc/budget")[0] == 200


# ---- the sandbox's mounts ----------------------------------------------------------------------------------------
def _git(*a, cwd):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


def test_alternates_outside_the_main_store_are_never_mounted(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    clone = tmp_path / "clone"
    _git("clone", "-q", "--shared", str(main), str(clone), cwd=tmp_path)
    secret = tmp_path / "dot-ssh"
    secret.mkdir()
    alt = clone / ".git" / "objects" / "info" / "alternates"
    alt.write_text(alt.read_text() + f"{secret}\n../../../../dot-ssh\n")
    got = sandbox.object_stores(clone, main / ".git" / "objects")
    assert got == [(clone / ".git" / "objects").resolve(), (main / ".git" / "objects").resolve()]
    # the main repository may itself borrow (a clone of a clone): its own chain is trusted, nothing else
    home = tmp_path / "home"
    _git("clone", "-q", "--shared", str(main), str(home), cwd=tmp_path)
    clone2 = tmp_path / "clone2"
    _git("clone", "-q", "--shared", str(home), str(clone2), cwd=tmp_path)
    alt2 = clone2 / ".git" / "objects" / "info" / "alternates"
    alt2.write_text(alt2.read_text() + f"{secret}\n")
    assert sandbox.object_stores(clone2, home / ".git" / "objects") == [
        (clone2 / ".git" / "objects").resolve(), (home / ".git" / "objects").resolve(),
        (main / ".git" / "objects").resolve()]


def test_a_clone_with_a_link_out_is_not_started(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "ROOT", tmp_path)
    clone = tmp_path / "clone"
    clone.mkdir()
    _git("init", "-q", cwd=clone)
    info = clone / ".git" / "objects" / "info"
    info.rename(clone / ".git" / "objects" / "info-moved")
    info.symlink_to(tmp_path)
    with pytest.raises(agents.SandboxUnavailable, match="is a link"):
        agents.start("r", "a", "kernels", "brief", clone, mock=True, budget_usd=1)
