"""Per-key limits at the launch endpoint's door (infra/launcher/gateway.py Limits): requests per minute, requests at
once, tokens per day, spend per day and month (once a price is set); a refusal is a 429 that names the limit and when
it resets, it is metered, and the counts live in the store, so a restarted container goes on from them."""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import gateway as G  # noqa: E402

USAGE = {"prompt_tokens": 120, "completion_tokens": 7, "total_tokens": 127, "prompt_tokens_details": {"cached_tokens": 64}}
PRICED = G.cost_card(5.9, "b", 4889.6, "m", price={"usd_per_1m_input": 0.5, "usd_per_1m_cached_input": 0.1,
                                                     "usd_per_1m_output": 2.0})
UNPRICED = G.cost_card(5.9, "b", 4889.6, "m")
T0 = 1_796_400_000.0  # 2026-12-04 (UTC)


class Engine(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    hold = 0.0

    def log_message(self, *a):
        pass

    def do_GET(self):
        b = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(Engine.hold)
        b = json.dumps({"choices": [{"message": {"content": "hi"}}], "usage": USAGE}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def door(tmp_path):
    """A gateway whose key sk-good has the limits a test sets; its Limits on `store` with a test clock."""
    Engine.hold = 0.0
    eng = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    keys = {G.key_hash("sk-good"): {"id": "k1", "name": "acme", "limits": {}}}
    store, clock, servers = {}, Clock(), []

    def make(limits: dict, price=PRICED, fresh_store: dict | None = None):
        keys[G.key_hash("sk-good")]["limits"] = G.limits_checked(limits)
        lim = G.Limits(store if fresh_store is None else fresh_store, clock=clock)
        meter = G.Meter(str(tmp_path / "usage" / f"c{len(servers)}.jsonl"))
        g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys(keys.get, ttl_s=0), meter, price, {"model": "m"},
                      limits=lim)
        srv = g.server("127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv.server_address[1], lim, meter
    yield make, store, clock
    for s in servers:
        s.shutdown()
    eng.shutdown()


def post(port, key="sk-good"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "m", "messages": []}),
              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, json.loads(r.read() or b"null"), dict(r.getheaders())


def test_requests_per_minute_refuses_with_the_limit_named_and_its_reset(door):
    make, store, clock = door
    port, lim, meter = make({"requests_per_minute": 2})
    assert post(port)[0] == 200 and post(port)[0] == 200
    st, body, headers = post(port)
    err = body["error"]
    assert st == 429 and err["code"] == "requests_per_minute" and err["limit"] == 2
    assert "2 requests per minute" in err["message"] and "resets at" in err["message"] and err["resets_at"].endswith("Z")
    assert headers["Retry-After"] == "60"
    assert [r.get("limited") for r in map(json.loads, Path(meter.path).read_text().splitlines())][-1] == \
        "requests_per_minute"  # the refusal is metered
    clock.t += 60.0
    assert post(port)[0] == 200


def test_requests_at_once_are_held_to_the_limit_until_one_ends(door):
    make, store, clock = door
    port, lim, meter = make({"concurrent_requests": 1})
    Engine.hold = 0.6
    first = []
    t = threading.Thread(target=lambda: first.append(post(port)[0]))
    t.start()
    time.sleep(0.25)
    st, body, headers = post(port)
    assert st == 429 and body["error"]["code"] == "concurrent_requests" and "Retry-After" not in headers
    assert "when one of this key's requests in flight ends" in body["error"]["message"]
    t.join()
    Engine.hold = 0.0
    assert first == [200] and post(port)[0] == 200


def test_tokens_per_day_count_prompt_and_output_and_reset_at_midnight_utc(door):
    make, store, clock = door
    port, lim, meter = make({"tokens_per_day": 200})
    assert post(port)[0] == 200  # 127 tokens: below 200, the next is admitted
    assert post(port)[0] == 200  # 254: at or over
    st, body, _ = post(port)
    assert st == 429 and body["error"]["code"] == "tokens_per_day" and body["error"]["resets_at"] == "2026-12-05T00:00:00Z"
    clock.t = G._next_day(T0) + 1
    assert post(port)[0] == 200


def test_spend_caps_count_only_once_a_price_is_set(door):
    make, store, clock = door
    one = G.charge(G.usage_of({"usage": USAGE}), PRICED)
    port, lim, meter = make({"usd_per_day": one * 1.5, "usd_per_month": one * 10}, price=UNPRICED)
    for _ in range(3):
        assert post(port)[0] == 200  # no price: no spend, no cap
    port, lim, meter = make({"usd_per_day": one * 1.5}, price=PRICED, fresh_store={})
    assert post(port)[0] == 200 and post(port)[0] == 200
    st, body, _ = post(port)
    assert st == 429 and body["error"]["code"] == "usd_per_day"
    port, lim, meter = make({"usd_per_month": one * 1.5}, price=PRICED, fresh_store={})
    post(port), post(port)
    clock.t = G._next_day(clock.t) + 1  # a new day, the same month: still over
    st, body, _ = post(port)
    assert st == 429 and body["error"]["code"] == "usd_per_month" and body["error"]["resets_at"] == "2027-01-01T00:00:00Z"


def test_the_counts_survive_a_container_restart(door):
    make, store, clock = door
    port, lim, meter = make({"requests_per_minute": 2, "tokens_per_day": 1000})
    post(port), post(port)
    assert lim.flush() == 1 and store["limits-state:k1"]["day"]["tokens"] == 254
    port2, lim2, _ = make({"requests_per_minute": 2, "tokens_per_day": 1000})  # a new container, the same store
    st, body, _ = post(port2)
    assert st == 429 and body["error"]["code"] == "requests_per_minute"
    clock.t += 61
    assert post(port2)[0] == 200 and lim2.view({"id": "k1", "limits": {}})["tokens_today"] == 381


def test_a_key_reads_its_own_limits_and_counts(door):
    make, store, clock = door
    port, lim, meter = make({"requests_per_minute": 5})
    post(port)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/v1/limits", headers={"Authorization": "Bearer sk-good"})
    got = json.loads(c.getresponse().read())
    assert got["limits"] == {"requests_per_minute": 5} and got["requests_last_minute"] == 1 and got["tokens_today"] == 127


def test_limits_are_checked_when_set():
    assert G.limits_checked({"requests_per_minute": 60, "usd_per_day": 2.5, "tokens_per_day": None}) == \
        {"requests_per_minute": 60, "usd_per_day": 2.5}
    for bad in ({"rpm": 1}, {"requests_per_minute": -1}, {"concurrent_requests": 1.5}, {"usd_per_day": "5"},
                {"tokens_per_day": True}):
        with pytest.raises(ValueError):
            G.limits_checked(bad)


def test_launch_keys_limits_sets_reads_and_records(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    store = {G.key_hash("sk-x"): {"id": "k9", "name": "acme", "revoked": False}}
    monkeypatch.setattr(launch, "keys_store", lambda: store)
    out = launch.keys_limits("acme", {"requests_per_minute": 60, "concurrent_requests": 4}, by="owner", why="trial")
    assert out["limits"] == {"requests_per_minute": 60, "concurrent_requests": 4}
    assert launch.keys_limits("k9", {"concurrent_requests": None})["limits"] == {"requests_per_minute": 60}
    assert store[G.key_hash("sk-x")]["limits"] == {"requests_per_minute": 60}
    rec = [r for r in ledger.read(launch.LINE, "releases") if r["kind"] == "key_limits"]
    assert rec[0]["by"] == "owner" and rec[0]["why"] == "trial" and rec[1]["previous"] == out["limits"]
    with pytest.raises(SystemExit):
        launch.keys_limits("nobody", {"requests_per_minute": 1})
    assert launch.keys_limits("acme", clear=True)["limits"] == {}


def test_a_refusal_reads_the_body_first_so_the_client_gets_its_429_on_a_kept_connection(door):
    make, store, clock = door
    port, lim, meter = make({"requests_per_minute": 1})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    big = json.dumps({"model": "m", "messages": [{"role": "user", "content": "x" * 2_000_000}]})
    h = {"Authorization": "Bearer sk-good", "Content-Type": "application/json"}
    statuses = []
    for _ in range(3):  # one connection: admitted, then refused twice; never a reset
        c.request("POST", "/v1/chat/completions", body=big, headers=h)
        r = c.getresponse()
        r.read()
        statuses.append(r.status)
    assert statuses == [200, 429, 429]


def test_the_roll_out_s_limits_check_sees_the_second_request_refused(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    store = {}
    monkeypatch.setattr(launch, "keys_store", lambda: store)
    monkeypatch.setattr(launch, "KEYS_FILE", tmp_path / "keys.json")
    answers = iter([(200, {}), (429, {"error": {"code": "requests_per_minute", "message": "limit"}})])
    monkeypatch.setattr(launch, "http", lambda *a, **k: next(answers))
    out = launch.limits_check("https://e", sleep=lambda s: pytest.fail("a new key needs no wait"))
    assert out["ok"] and out["statuses"] == [200, 429]
    entry = next(v for v in store.values() if v["name"] == "limits-test")
    assert entry["limits"] == {"requests_per_minute": 1}
    assert [r["kind"] for r in ledger.read(launch.LINE, "releases")][-1] == "limits_check"


def test_one_reads_as_one_in_a_refusal():
    lim, key = G.Limits({}, clock=lambda: T0), {"id": "z", "limits": {"requests_per_minute": 1}}
    assert lim.admit(key, False) is None
    assert "limit of 1 request per minute" in lim.admit(key, False)["message"]
