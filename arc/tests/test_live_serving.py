"""The serving side of the live loop: the front door and its kill switch, the GPU lease of a deployed release, the
launcher a rollback deploys with, and a release's cost (arc/live/frontdoor.py, holder.py, arc/release.py, spend.py)."""
from __future__ import annotations

import contextlib
import http.server
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pytest

from arc import ledger, release, serving_auth, spend
from arc.live import frontdoor, holder


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    return tmp_path


class Up:
    """A fake release: answers /health, and says who it is."""

    def __init__(self, name):
        me = self
        self.name, self.headers, self.n = name, [], 0

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _go(self):
                n = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(n)
                me.n += self.path.startswith("/v1")
                body = json.dumps({"me": name}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST = _go
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


class Auth:
    how = "test"

    def headers(self, url):
        return {}


def ask(port, token, session, path="/v1/chat/completions"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"{}" if path.startswith("/v1") else None,
                                 headers={"Authorization": f"Bearer {token}", "X-Session-Id": session})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def door(home):
    a, b = Up("a"), Up("b")
    frontdoor.routes("r1", [{"id": "a", "url": a.url, "share": 0.5}, {"id": "b", "url": b.url, "share": 0.5}])
    router, server = frontdoor.serve("r1", 0, auth=Auth(), once=True)
    yield router, server.server_address[1], frontdoor.token("r1"), a, b
    server.shutdown()


def test_the_front_door_needs_its_token_and_splits_sessions_by_share(door):
    router, port, tok, a, b = door
    assert ask(port, "wrong", "s")[0] == 401 and ask(port, tok, "s", "/health")[0] == 200
    for i in range(200):
        assert ask(port, tok, f"s{i}")[0] == 200
    assert 60 < a.n < 140 and a.n + b.n == 200


def test_the_kill_switch_stops_one_release_or_everything_and_sessions_move(door):
    router, port, tok, a, b = door
    for i in range(40):
        ask(port, tok, f"s{i}")
    frontdoor.kill("r1", "bad answers", "owner", release="b")
    frontdoor.apply(router, frontdoor._read(frontdoor.folder("r1") / "routes.json"), frontdoor.killed("r1"))
    before = b.n
    assert all(ask(port, tok, f"s{i}") == (200, {"me": "a"}) for i in range(40)) and b.n == before
    frontdoor.kill("r1", "stop it all", "owner")
    frontdoor.apply(router, frontdoor._read(frontdoor.folder("r1") / "routes.json"), frontdoor.killed("r1"))
    st, body = ask(port, tok, "s1")
    assert st == 503 and "kill switch: stop it all" in body["error"]["message"]
    assert ask(port, tok, "s", "/health")[0] == 503 and ask(port, tok, "s", "/health/live")[0] == 200
    frontdoor.resume("r1", by="owner")
    frontdoor.resume("r1", release="b", by="owner")
    frontdoor.apply(router, frontdoor._read(frontdoor.folder("r1") / "routes.json"), frontdoor.killed("r1"))
    assert ask(port, tok, "s1")[0] == 200
    assert [r["kind"] for r in ledger.read("r1", "control")] == ["kill_switch"] * 2 + ["kill_switch_lifted"] * 2


def test_a_kill_file_that_cannot_be_read_stops_the_traffic(home):
    (frontdoor.folder("r1")).mkdir(parents=True)
    (frontdoor.folder("r1") / "kill.json").write_text("{not json")
    assert frontdoor.killed("r1")["all"]


def test_credentials_are_fresh_and_never_fall_back_to_none():
    import base64
    made = []

    def login(url):
        made.append(url)
        p = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + (30 if len(made) == 1 else 300)}).encode()).decode()
        return f"x.{p.rstrip('=')}.{len(made)}"
    a = serving_auth.Auth("modal_login", login=login)
    first = a.headers("https://e.modal.direct/v1")  # ends within the renewal margin: the next call makes a new one
    second = a.headers("https://e.modal.direct/v1")
    assert first != second and a.headers("https://e.modal.direct/health") == second and len(made) == 2
    from infra.launcher import router as R

    def broken(_up):
        raise RuntimeError("login refused")
    r = R.Router([R.Upstream("a", "http://127.0.0.1:1")], upstream_headers=broken)
    with pytest.raises(OSError, match="no credentials"):
        r.extra(r.ups["a"])
    r.probe_once()
    assert r.any_ready() is None


# ---- the lease of a deployed release ---------------------------------------------------------------------------------
def _hold(tmp_path, looks):
    state, log = tmp_path / "lease.json", []

    @contextlib.contextmanager
    def lease(gpus, label, **kw):
        log.append("acquire")
        yield
        log.append("release")
    seq = iter(looks)

    def look(app):
        holder.deployed(state)  # the deploy command has ended
        return next(seq)
    holder.hold("arc-rel-x", "run-r1-serve-x", 1, state, 10, look=look, poll_s=0, lease=lease)
    return log, holder.read(state), list(seq)


UP, GONE = {"running": ["ap-1"]}, {"running": []}


def test_the_lease_is_held_while_the_app_is_up_and_given_back_after_two_clear_looks(tmp_path):
    log, st, left = _hold(tmp_path, [UP, UP, GONE, UP, GONE, None, GONE, GONE, UP])
    assert log == ["acquire", "release"] and st["state"] == "released" and st["was_seen"]
    assert left == [UP]  # an app seen again, and a look Modal did not answer, both start the count over


# ---- a rollback's launcher -------------------------------------------------------------------------------------------
def test_a_release_deploys_from_its_own_launcher_commit(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "infra/launcher").mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True,  # noqa: E731
                                    capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    for p in release.BUILDER:
        (repo / p).write_text(f"# {p} as released\n")
    git("add", "-A")
    git("commit", "-qm", "released")
    old = git("rev-parse", "HEAD")
    monkeypatch.setattr(ledger, "ROOT", repo)
    monkeypatch.setattr("arc.agents.WT_ROOT", tmp_path / "wt")
    rel = {"version": "rel-1", "launcher_commit": old,
           "image": {"builder": {p: release._blob(old, p) for p in release.BUILDER}}}
    (repo / release.BUILDER[2]).write_text("# today's serving app\n")
    git("commit", "-qam", "today")
    tree = release.launcher_tree(rel)
    assert (tree / release.BUILDER[2]).read_text() == f"# {release.BUILDER[2]} as released\n"
    (tree / release.BUILDER[2]).write_text("# edited\n")
    with pytest.raises(ValueError, match="was changed"):
        release.launcher_tree(rel)
    with pytest.raises(ValueError, match="not what the release was made from"):
        release.launcher_tree({**rel, "launcher_commit": git("rev-parse", "HEAD")})
    with pytest.raises(ValueError, match="cannot be rebuilt"):
        release.launcher_tree({**rel, "launcher_commit": "0" * 40})


# ---- its cost --------------------------------------------------------------------------------------------------------
def test_a_release_apps_cost_counts_for_the_run_that_deployed_it(home, monkeypatch):
    ledger.append("r1", "releases", {"kind": "deploy_started", "deploy": "d1", "version": "rel-1", "app": "arc-rel-1"})
    rows = [{"description": d, "cost": c, "interval_start": "2026-12-03T08:00:00"}
            for d, c in (("arc-run-r1-resin", 1.0), ("arc-rel-1", 2.0), ("arc-rel-2", 4.0), ("arc-run-r10-x", 8.0))]
    monkeypatch.setattr(spend, "billing", lambda **k: {"t": time.time(), "rows": rows, "error": None})
    monkeypatch.setattr(spend, "LEASE_LOG", home / "none.jsonl")
    s = spend.run_spend("r1", "H200", 100.0)
    assert s["billed_usd"] == 3.0 and s["by_app"]["arc-rel-1"] == 2.0 and "arc-rel-1" in s["rule"]
    assert spend.run_spend("r2", "H200", 100.0)["billed_usd"] == 0.0


# ---- the front door's own connections ----------------------------------------------------------------------------------
def test_requests_share_kept_alive_connections_to_a_release(door, monkeypatch):
    """Seen live on 2026-12-03: each client thread opened its own connection, so each request paid for DNS, TCP and TLS."""
    from infra.launcher import router as R
    made = []
    real = R.Upstream.connect
    monkeypatch.setattr(R.Upstream, "connect", lambda self, timeout: made.append(self.id) or real(self, timeout))
    router, port, tok, a, b = door
    for i in range(30):
        assert ask(port, tok, f"s{i}")[0] == 200
    assert len(made) <= 2


def test_a_connection_that_is_lost_while_connecting_is_tried_again_soon(monkeypatch):
    """Seen live: a lost connection attempt held a request for 137 s, the kernel's own give-up time."""
    import socket

    from infra.launcher import router as R
    up = Up("a")
    u = R.Upstream("a", up.url)
    tries, real = [], R.http.client.HTTPConnection.connect

    def flaky(self):
        tries.append(self.timeout)
        if len(tries) < 3:
            raise socket.timeout("no answer")
        real(self)
    monkeypatch.setattr(R.http.client.HTTPConnection, "connect", flaky)
    conn = u.connect(900.0)
    assert len(tries) == 3 and max(tries) <= R.CONNECT_S and conn.sock.gettimeout() == 900.0
    conn.close()


def test_a_kept_alive_connection_the_release_closed_is_replaced(door):
    router, port, tok, a, b = door
    assert ask(port, tok, "s1")[0] == 200
    for u in router.ups.values():
        for c in u._idle:
            c.sock.shutdown(2)  # what the release closing it looks like on the next write
    for i in range(10):
        assert ask(port, tok, f"t{i}")[0] == 200


def test_a_release_modal_does_not_know_yet_is_not_ready_rather_than_a_crash():
    """Seen live on 2026-12-03: the login token of a just-deployed app was refused, and the watcher ended."""
    tries = []

    def login(url):
        tries.append(url)
        raise RuntimeError("No associated app found for webhook label")
    a = serving_auth.Auth("modal_login", login=login)
    c = release.check("https://x.modal.direct", a, "m", timeout=1)
    assert c["ok"] is False and "no credentials" in c["error"] and not c["liveness"]["ok"] and not c["ready"]["ok"]
    now = [0.0]
    w = release.wait_ready("https://x.modal.direct", a, "m", timeout_s=30, interval_s=10, clock=lambda: now[0],
                           sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert w["ok"] is False and w["waited_s"] == 30 and len(tries) == 5  # it kept trying until the time was up


def test_readiness_through_the_real_order_of_events():
    """What a fresh deploy went through live, in order: Modal refuses the login (it does not know the app yet); it knows
    the app but routes nothing (503, 503); the engine is up but not ready (200 health, 503 completion); ready."""
    import http.server
    step = {"n": 0}

    class Modal(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not self.headers.get("Modal-Authorization"):
                return self._send(401, {"error": "proxy auth required"})
            if step["n"] <= 3:
                return self._send(503, {"error": "endpoint routing info may be stale" if step["n"] == 2 else "no upstreams"})
            self._send(200, {"status": "ok"} if self.path == "/health" else {"data": [{"id": "m"}]})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._send(*((503, {}) if step["n"] <= 4 else (200, {"choices": [{}]})))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Modal)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def login(url):
        if step["n"] <= 1:
            raise RuntimeError("NotFoundError: No associated app found for webhook label")
        return "x.e30.y"
    seen = []

    def sleep(_s):
        seen.append(step["n"])
    real = release.check

    def check(*a, **k):
        step["n"] += 1
        return real(*a, **k)
    release.check = check
    try:
        auth = serving_auth.Auth("modal_login", login=login)
        w = release.wait_ready(f"http://127.0.0.1:{srv.server_address[1]}", auth, "m", timeout_s=600, interval_s=0, sleep=sleep)
    finally:
        release.check = real
        srv.shutdown()
    assert w["ok"] and seen == [1, 2, 3, 4] and step["n"] == 5  # every stage was waited through, none ended it
