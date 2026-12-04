"""The front door (infra/launcher/router.py) against fake upstreams on this machine: no GPU, no network."""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from infra.launcher import router as R


class Fake:
    """One upstream engine: /health (settable), /v1/models, and chat completions that report what they saw."""

    def __init__(self, name: str):
        self.name, self.health, self.seen = name, 200, []
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.seen.append(("GET", self.path, dict(self.headers)))
                if self.path == "/health":
                    return self._send(fake.health, {"status": "ok" if fake.health == 200 else "unavailable"})
                return self._send(200, {"object": "list", "data": [{"id": "m"}], "upstream": fake.name})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                fake.seen.append(("POST", self.path, dict(self.headers)))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for i in range(3):
                        piece = f"data: {json.dumps({'i': i, 't': time.time()})}\n\n".encode()
                        self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.2)
                    self.wfile.write(b"0\r\n\r\n")
                    return
                return self._send(200, {"upstream": fake.name})

        self.server = R._Server(("127.0.0.1", 0), H)  # an engine's backlog is large too
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def fakes():
    fs = [Fake("c0"), Fake("c1")]
    yield fs
    for f in fs:
        f.server.shutdown()


def _start(fakes, tokens=None, **kw):
    ups = [R.Upstream(f.name, f.url, kw.pop(f"share_{f.name}", 1.0)) for f in fakes]
    r = R.Router(ups, **kw)
    r.probe_once()
    s = R.serve(r, "127.0.0.1", 0, tokens=tokens)
    return r, s, s.server_address[1]


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if body is not None else None
    c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    out = r.read()
    c.close()
    return r.status, dict(r.getheaders()), (json.loads(out) if out and r.getheader("Content-Type", "").startswith(
        "application/json") else out)


def _chat(session: int, turn: int = 0) -> dict:
    return {"model": "m", "messages": [{"role": "system", "content": "sys"},
                                       {"role": "user", "content": f"session {session}"},
                                       {"role": "assistant", "content": f"turn {turn}"}]}


def test_a_session_stays_on_one_upstream_and_every_response_names_it(fakes):
    r, s, port = _start(fakes, policy="least")
    first = {}
    for turn in range(4):
        for sess in range(6):
            st, h, body = _req(port, "POST", "/v1/chat/completions", _chat(sess, turn))
            assert st == 200 and h[R.TAG] == body["upstream"]
            assert first.setdefault(sess, body["upstream"]) == body["upstream"]
    assert set(first.values()) == {"c0", "c1"}  # least-in-flight spreads new sessions
    seen = [x for f in fakes for x in f.seen if x[0] == "POST"]
    assert all(x[2].get(R.TAG) for x in seen)  # the upstream is told which id it served as
    st = r.stats()["upstreams"]
    assert st["c0"]["sessions"] + st["c1"]["sessions"] == 6 and st["c0"]["requests"] + st["c1"]["requests"] == 24
    s.shutdown()


def test_x_session_id_wins_over_the_messages(fakes):
    r, s, port = _start(fakes, policy="least")
    ups = {_req(port, "POST", "/v1/chat/completions", _chat(n), {"X-Session-Id": "one"})[2]["upstream"]
           for n in range(8)}
    assert len(ups) == 1
    s.shutdown()


def test_shares_decide_new_sessions_and_a_zero_share_gets_none(fakes):
    r, s, port = _start(fakes, share_c0=1.0, share_c1=0.0)
    got = {_req(port, "POST", "/v1/chat/completions", _chat(n))[2]["upstream"] for n in range(40)}
    assert got == {"c0"}
    s.shutdown()
    r2 = R.Router([R.Upstream("a", "http://127.0.0.1:1", 0.9), R.Upstream("b", "http://127.0.0.1:2", 0.1)])
    for u in r2.ups.values():
        u.ready = True
    picks = [r2.acquire(hashlib.sha1(str(n).encode()).hexdigest(), True)[0].id for n in range(2000)]
    assert 0.06 < picks.count("b") / len(picks) < 0.14  # the canary's share, within sampling noise


def test_an_unready_upstream_is_skipped_and_its_sessions_move(fakes):
    r, s, port = _start(fakes, policy="least")
    on = {n: _req(port, "POST", "/v1/chat/completions", _chat(n))[2]["upstream"] for n in range(6)}
    moved = [n for n, u in on.items() if u == "c1"]
    assert moved
    fakes[1].health = 503
    for _ in range(3):
        r.probe_once()
    assert not r.ups["c1"].ready
    assert {_req(port, "POST", "/v1/chat/completions", _chat(n))[2]["upstream"] for n in range(6)} == {"c0"}
    assert r.down == ["c1"]  # it was up, then went down: --exit-on-down ends on this
    fakes[0].health = 503
    for _ in range(3):
        r.probe_once()
    assert _req(port, "POST", "/v1/chat/completions", _chat(0))[0] == 503
    assert _req(port, "GET", "/health")[0] == 503
    s.shutdown()


def test_health_needs_every_upstream_with_require_all(fakes):
    fakes[1].health = 503
    r, s, port = _start(fakes, require_all=True)
    assert _req(port, "GET", "/health")[0] == 503
    fakes[1].health = 200
    r.probe_once()
    assert _req(port, "GET", "/health")[0] == 200
    s.shutdown()


def test_a_refused_connection_takes_the_upstream_out_at_once(fakes):
    r, s, port = _start(fakes, policy="least")
    fakes[1].server.shutdown()
    fakes[1].server.server_close()
    got = [_req(port, "POST", "/v1/chat/completions", _chat(n)) for n in range(8)]
    assert all(st == 200 and b["upstream"] == "c0" for st, _, b in got)  # retried on c0, never a 502
    assert not r.ups["c1"].ready and r.stats()["upstreams"]["c1"]["errors"] == 1
    s.shutdown()


def test_streams_are_relayed_piece_by_piece(fakes):
    r, s, port = _start(fakes)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps({**_chat(1), "stream": True}),
              headers={"Content-Type": "application/json"})
    resp = c.getresponse()
    assert resp.status == 200 and resp.getheader(R.TAG)
    arrivals = []
    buf = b""
    while True:
        piece = resp.read1(65536)
        if not piece:
            break
        buf += piece
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            arrivals.append(time.time())
    assert len(arrivals) == 3
    assert arrivals[1] - arrivals[0] > 0.1 and arrivals[2] - arrivals[1] > 0.1  # not buffered to the end
    c.close()
    s.shutdown()


def test_auth_bearer_tokens_are_required_and_never_forwarded(fakes, tmp_path):
    (tmp_path / "tokens").write_text("s3cret\n")
    r, s, port = _start(fakes, tokens=R._tokens(str(tmp_path / "tokens")))
    assert _req(port, "GET", "/health")[0] == 401
    assert _req(port, "POST", "/v1/chat/completions", _chat(1))[0] == 401
    assert _req(port, "POST", "/v1/chat/completions", _chat(1), {"Authorization": "Bearer nope"})[0] == 401
    assert _req(port, "GET", "/router/stats", headers={"Authorization": "Bearer nope"})[0] == 401
    st, _, _ = _req(port, "POST", "/v1/chat/completions", _chat(1), {"Authorization": "Bearer s3cret"})
    assert st == 200
    assert not any("Authorization" in x[2] for f in fakes for x in f.seen if x[0] == "POST")
    s.shutdown()


def test_no_public_listener_without_tokens(fakes):
    r = R.Router([R.Upstream("c0", fakes[0].url)])
    with pytest.raises(ValueError, match="without --token-file"):
        R.serve(r, "0.0.0.0", 0)


def test_upstream_headers_reach_requests_and_probes(fakes):
    r, s, port = _start(fakes, upstream_headers={"Modal-Key": "k", "Modal-Secret": "s"})
    _req(port, "POST", "/v1/chat/completions", _chat(1))
    for f in fakes:
        assert all(x[2].get("Modal-Key") == "k" and x[2].get("Modal-Secret") == "s" for x in f.seen)
    s.shutdown()


def test_new_routes_keep_sessions_on_upstreams_still_listed(fakes):
    r, s, port = _start(fakes, policy="least")
    on = {n: _req(port, "POST", "/v1/chat/completions", _chat(n))[2]["upstream"] for n in range(6)}
    r.set_routes([{"id": "c0", "url": fakes[0].url, "share": 1.0}, {"id": "c1", "url": fakes[1].url, "share": 0.0}])
    assert {n: _req(port, "POST", "/v1/chat/completions", _chat(n))[2]["upstream"] for n in range(6)} == on
    r.set_routes([{"id": "c0", "url": fakes[0].url}])
    assert {_req(port, "POST", "/v1/chat/completions", _chat(n))[2]["upstream"] for n in range(6)} == {"c0"}
    s.shutdown()


def test_command_line_exits_3_when_an_upstream_goes_down(fakes, tmp_path):
    import subprocess
    import sys
    stats = tmp_path / "stats.json"
    p = subprocess.Popen([sys.executable, "-m", "infra.launcher.router", "--port", "0", "--policy", "least",
                          "--require-all", "--exit-on-down", "--probe-s", "0.2", "--stats-file", str(stats),
                          "--upstream", f"c0={fakes[0].url}", "--upstream", f"c1={fakes[1].url}"],
                         stdout=subprocess.PIPE, text=True, cwd=str(Path(__file__).resolve().parents[2]))
    deadline = time.time() + 20
    while time.time() < deadline and not (stats.exists() and json.loads(stats.read_text())["healthy"]):
        time.sleep(0.1)
    assert json.loads(stats.read_text())["healthy"]
    fakes[1].health = 503
    assert p.wait(timeout=20) == 3
    assert json.loads(stats.read_text())["down"] == ["c1"]


def test_256_streams_at_once_are_not_serialized(fakes):
    r, s, port = _start(fakes, policy="least")
    ok = []

    def one(n):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/chat/completions", body=json.dumps({**_chat(n), "stream": True}),
                  headers={"Content-Type": "application/json"})
        resp = c.getresponse()
        ok.append(resp.status == 200 and resp.read().count(b"data: ") == 3)
        c.close()

    t0 = time.time()
    ts = [threading.Thread(target=one, args=(n,)) for n in range(256)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(ok) == 256 and all(ok)
    assert time.time() - t0 < 6  # each stream takes 0.6 s; in series they would take 150 s
    st = r.stats()["upstreams"]
    assert abs(st["c0"]["sessions"] - st["c1"]["sessions"]) <= 32
    s.shutdown()


def test_the_log_names_the_upstream_and_keeps_client_ids_out_unless_asked(fakes, tmp_path):
    for flag in (False, True):
        log = tmp_path / f"log-{flag}.jsonl"
        r = R.Router([R.Upstream(f.name, f.url) for f in fakes], policy="least")
        r.probe_once()
        s = R.serve(r, "127.0.0.1", 0, log_path=str(log), log_request_ids=flag)
        port = s.server_address[1]
        _req(port, "POST", "/v1/chat/completions", _chat(1), {"X-Request-Id": "client-42"})
        _req(port, "POST", "/v1/chat/completions", _chat(1), {"X-Request-Id": "client-43"})
        s.shutdown()
        lines = [json.loads(x) for x in log.read_text().splitlines()]
        key, _ = R.session_key({}, json.dumps(_chat(1)).encode())
        assert [x["upstream"] for x in lines] == [lines[0]["upstream"]] * 2 and lines[0]["new_session"]
        assert lines[0]["session"] == lines[1]["session"] and lines[0]["session"] != key[:16]  # salted
        assert ("client-42" in log.read_text()) is flag
