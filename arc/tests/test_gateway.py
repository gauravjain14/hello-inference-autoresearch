"""The launch endpoint's front door (infra/launcher/gateway.py) against a stand-in engine that answers as Resin's
OpenAI server does (usage with prompt_tokens_details.cached_tokens; a usage-only last chunk when a stream asks)."""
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


class Engine(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *a):
        pass

    def _json(self, status, obj):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        Engine.seen.append(("GET", self.path, dict(self.headers)))
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        return self._json(200, {"object": "list", "data": [{"id": "inkling"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Engine.seen.append(("POST", self.path, dict(self.headers), body))
        if not body.get("stream"):
            return self._json(200, {"id": "c1", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                    "usage": USAGE})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        events = [{"choices": [{"delta": {"content": "h"}}]}, {"choices": [{"delta": {"content": "i"}}]}]
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({"choices": [], "usage": USAGE})
        for e in events:
            b = f"data: {json.dumps(e)}\n\n".encode()
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
        b = b"data: [DONE]\n\n"
        self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n0\r\n\r\n")


PRICE = G.cost_card(5.906, "test bill", 4889.6, "test record",
                    price={"usd_per_1m_input": 0.5, "usd_per_1m_cached_input": 0.1, "usd_per_1m_output": 2.0})


@pytest.fixture
def gw(tmp_path):
    Engine.seen = []
    eng = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    store = {G.key_hash("sk-good"): {"id": "k1", "name": "owner"}, G.key_hash("sk-old"): {"id": "k2", "revoked": True}}
    meter = G.Meter(str(tmp_path / "usage" / "c.jsonl"))
    g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys(store.get), meter, PRICE, {"model": "inkling"})
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], meter, tmp_path / "usage" / "c.jsonl"
    srv.shutdown()
    eng.shutdown()


def _req(port, method, path, body=None, key=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = c.getresponse()
    return r.status, r.read()


def test_health_and_the_price_card_are_open_and_everything_else_needs_a_good_key(gw):
    port, _, _ = gw
    assert _req(port, "GET", "/health")[0] == 200 and json.loads(_req(port, "GET", "/v1/pricing")[1]) == PRICE
    for key in (None, "sk-bad", "sk-old"):
        st, b = _req(port, "GET", "/v1/models", key=key)
        assert st == 401 and json.loads(b)["error"]["code"] == "invalid_api_key"
    st, b = _req(port, "GET", "/v1/models", key="sk-good")
    assert st == 200 and json.loads(b)["data"][0]["id"] == "inkling"
    assert all("Authorization" not in s[2] and "authorization" not in s[2] for s in Engine.seen)  # never forwarded


def test_a_request_is_metered_with_its_prompt_cached_and_output_tokens_and_its_price(gw):
    port, meter, path = gw
    st, b = _req(port, "POST", "/v1/chat/completions", {"model": "inkling", "messages": [{"role": "user", "content": "x"}]},
                 key="sk-good")
    assert st == 200 and json.loads(b)["usage"] == USAGE
    rec, = [json.loads(x) for x in path.read_text().splitlines()]
    assert (rec["key_id"], rec["key_name"], rec["prompt_tokens"], rec["cached_tokens"], rec["output_tokens"]) == \
        ("k1", "owner", 120, 64, 7)
    assert rec["usd"] == round(((120 - 64) * 0.5 + 64 * 0.1 + 7 * 2.0) / 1e6, 8) and rec["status"] == 200
    st, b = _req(port, "GET", "/v1/usage", key="sk-good")
    assert json.loads(b)["requests"] == 1 and json.loads(b)["cached_tokens"] == 64


@pytest.mark.parametrize("asked", [False, True])
def test_a_stream_is_metered_and_the_client_sees_the_usage_chunk_only_when_it_asked(gw, asked):
    port, _, path = gw
    body = {"model": "inkling", "messages": [{"role": "user", "content": "x"}], "stream": True,
            **({"stream_options": {"include_usage": True}} if asked else {})}
    st, b = _req(port, "POST", "/v1/chat/completions", body, key="sk-good")
    datas = [ln[5:].strip() for ln in b.decode().split("\n") if ln.startswith("data:")]
    assert st == 200 and datas[-1] == "[DONE]" and len(datas) == (4 if asked else 3)
    assert Engine.seen[-1][3]["stream_options"]["include_usage"] is True  # the engine is always asked
    rec = json.loads(path.read_text().splitlines()[-1])
    assert rec["stream"] is True and (rec["prompt_tokens"], rec["cached_tokens"], rec["output_tokens"]) == (120, 64, 7)


def test_the_cost_card_gives_the_all_token_cost_with_its_arithmetic_no_split_and_no_price():
    c = G.cost_card(5.9059, "bill", 4889.6, "rec")
    assert c["cost_usd_per_1m_tokens"] == 0.3355 and c["price"] == "not set (the owner's call)"
    assert c["arithmetic"] == ("$5.9059 per GPU-hour / (4889.6 tokens/s per GPU x 3600 s) x 1,000,000 = $0.3355 per 1M "
                               "tokens, prompt and output together")
    assert c["kind"].startswith("cost at measured throughput") and "not given" in c["per_kind"]
    assert G.charge({"prompt": 10, "cached": 2, "output": 3}, c) is None  # metered, never charged without a price


def test_the_deploy_checks_pass_on_a_door_that_refuses_without_a_key_and_serves_with_one(gw):
    from infra.launcher import launch
    port, _, _ = gw
    got = launch.checks(f"http://127.0.0.1:{port}", "sk-good")
    assert got["ok"] and got["auth"] == {"ok": True, "no_key": 401, "wrong_key": 401}
    assert got["readiness"]["models"] == ["inkling"] and got["liveness"]["status"] == 200


def _warden_world(monkeypatch, tmp_path, boxes_seq, grab_ok=True):
    import contextlib
    from arc import gpu_lease as GL, ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append(launch.LINE, "releases", {"kind": "current", "version": "rel-x", "url": "https://u"})
    seq = iter(boxes_seq)
    monkeypatch.setattr(launch, "app_id_of", lambda app: "ap-1")
    monkeypatch.setattr(launch, "boxes_of", lambda app_id: next(seq, []))
    stopped, leases = [], []

    @contextlib.contextmanager
    def lease(gpus, label, wait_s, poll_s, priority):
        if not grab_ok:
            raise TimeoutError("no GPU")
        leases.append(("taken", label, priority))
        yield "L1"
        leases.append(("released", label))
    monkeypatch.setattr(GL, "gpu_lease", lease)
    monkeypatch.setattr(launch, "stop_containers", lambda app: stopped.append(app) or ["ta-1"])
    real_run = launch.subprocess.run
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: stopped.append(" ".join(argv[1:4]) + " " + argv[-1])
                        if argv[1:3] == ["app", "stop"] else real_run(argv, **k))
    return launch, leases, stopped, lambda: [r["kind"] for r in ledger.read(launch.LINE, "releases")]


def test_the_warden_takes_a_top_class_lease_while_a_container_runs_and_releases_it_after_two_empty_looks(
        monkeypatch, tmp_path):
    launch, leases, stopped, kinds = _warden_world(monkeypatch, tmp_path, [[], ["ta-1"], ["ta-1"], [], [], []])
    launch.warden(poll_s=0, once=True)
    assert leases == [("taken", launch.SERVING_LABEL, "launch"), ("released", launch.SERVING_LABEL)] and stopped == []
    assert kinds()[1:] == ["endpoint_lease_taken", "endpoint_lease_released"]


def test_a_container_that_can_not_get_a_gpu_is_stopped_never_a_ninth(monkeypatch, tmp_path):
    launch, leases, stopped, kinds = _warden_world(monkeypatch, tmp_path, [["ta-1"], [], []], grab_ok=False)
    launch.warden(poll_s=0, once=True)
    assert leases == [] and stopped == ["app stop --yes ap-1"] and "endpoint_container_stopped_no_gpu" in kinds()


def _loads(monkeypatch, tmp_path, ours: float, vllm: float):
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    rid = "fixedbench-inkling-2-mini-h200x1-test"
    ledger.append(rid, "benchmark", {"kind": "load_done", "measured": "measured", "engine": "vllm", "conc": 16, "app_id": "ap-v",
                                     "points": [{"conc": 16, "tput_per_gpu": vllm, "valid": True}]})
    ledger.append(rid, "benchmark", {"kind": "load_done", "measured": "measured", "engine": "resin", "conc": 16, "app_id": "ap-o",
                                     "points": [{"conc": 16, "tput_per_gpu": ours, "output_tput_per_gpu": 1.0,
                                                 "valid": True}]})
    return {"app_id": "ap-o", "points": [{"conc": 16, "tput_per_gpu": ours}]}


def test_release_is_not_launchable_below_vllm_and_the_refusal_names_the_shortfall_and_both_records(monkeypatch, tmp_path):
    from infra.launcher import launch
    rule = launch.launch_rule(_loads(monkeypatch, tmp_path, 4889.6, 10585.1), "passed")
    assert rule["launchable"] is False and rule["swappable"] is False
    assert rule["why"].startswith("4,889.6 total tokens/s per GPU is 53.8% short of vLLM's 10,585.1 at 16 users (0.462x)")
    assert "record 2" in rule["ours"]["record"] and "record 1" in rule["reference"]["record"]


def test_a_setting_at_or_above_vllm_with_its_gate_passed_is_launchable_and_one_without_its_gate_is_not(
        monkeypatch, tmp_path):
    from infra.launcher import launch
    res = _loads(monkeypatch, tmp_path, 11000.0, 10585.1)
    one = launch.launch_rule(res, "passed")  # one load of the sweep: it may serve the private endpoint, not launch
    assert one["launchable"] is False and one["swappable"] is True
    assert one["status"] == "measured at 16 users only; sweep not started"
    assert "not measured at 1, 2, 4 and 8 users" in one["why"]
    waiting = launch.launch_rule(res, "waiting")
    assert waiting["launchable"] is False and waiting["swappable"] is False
    assert waiting["why"].startswith("its quality gate is 'waiting', not passed")


# ---- the lead's review (2026-12-04): limits at the door -----------------------------------------------------------
import socket  # noqa: E402


def _raw(port, data: bytes, timeout=10.0) -> bytes:
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.sendall(data)
    out = b""
    try:
        while True:
            b = s.recv(65536)
            if not b:
                break
            out += b
            if b"\r\n\r\n" in out:
                head, _, rest = out.partition(b"\r\n\r\n")
                n = [int(x.split(b":")[1]) for x in head.split(b"\r\n") if x.lower().startswith(b"content-length")]
                if n and len(rest) >= n[0]:
                    break
    except socket.timeout:
        pass
    s.close()
    return out


def _status(resp: bytes) -> int:
    return int(resp.split(b" ", 2)[1])


def test_the_key_is_checked_before_any_body_is_read(gw):
    port, _, _ = gw  # a billion-byte body that never comes: refused at once, unread
    r = _raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000000\r\n\r\n", timeout=5)
    assert _status(r) == 401 and b"Connection: close" in r


@pytest.mark.parametrize("cl,want", [(None, 400), ("abc", 400), ("-5", 400), ("1e3", 400), ("101", 413)])
def test_a_body_needs_a_valid_length_within_the_cap(gw, monkeypatch, cl, want):
    monkeypatch.setattr(G, "MAX_BODY", 100)
    port, _, _ = gw
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-good\r\n"
    head += (f"Content-Length: {cl}\r\n".encode() if cl is not None else b"") + b"\r\n"
    assert _status(_raw(port, head, timeout=5)) == want


def test_a_malformed_key_or_a_body_that_is_not_utf8_is_a_client_error_never_a_500(gw):
    port, _, _ = gw
    r = _raw(port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer \xff\xfe\x00z\r\n\r\n")
    assert _status(r) == 401
    r = _raw(port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Basic\r\n\r\n")
    assert _status(r) == 401
    body = b"\xff\xfe{not utf-8"
    r = _raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-good\r\nContent-Length: "
             + str(len(body)).encode() + b"\r\n\r\n" + body)
    assert _status(r) == 400 and b"Traceback" not in r


def test_only_known_keys_are_cached_and_the_cache_is_bounded():
    store = {G.key_hash(f"sk-{i}"): {"id": f"k{i}"} for i in range(3)}
    keys = G.Keys(store.get, size=2)
    for i in range(1000):
        assert keys.check(f"sk-unknown-{i}") is None
    assert len(keys.cache) == 0
    for i in range(3):
        assert keys.check(f"sk-{i}")["id"] == f"k{i}"
    assert len(keys.cache) == 2


def test_a_client_with_too_many_bad_keys_is_refused_for_a_while(gw):
    port, _, _ = gw
    for _ in range(G.AUTH_FAILS):
        assert _status(_raw(port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-bad\r\n\r\n")) == 401
    assert _status(_raw(port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-good\r\n\r\n")) == 429
    other = b"GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: 6.6.6.6, 10.0.0.9\r\nAuthorization: Bearer sk-good\r\n\r\n"
    assert _status(_raw(port, other)) == 200  # another client (the address the proxy appended) is not


def test_connections_are_capped_and_a_silent_one_is_closed(tmp_path):
    g = G.Gateway(("127.0.0.1", 9), G.Keys({}.get), G.Meter(None), PRICE, {"model": "m"})
    srv = g.server("127.0.0.1", 0, max_connections=1, timeout_s=0.5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    silent = socket.create_connection(("127.0.0.1", port))  # takes the only slot, sends nothing
    import time as _t
    _t.sleep(0.1)
    assert _status(_raw(port, b"GET /v1/pricing HTTP/1.1\r\nHost: x\r\n\r\n")) == 503
    _t.sleep(1.0)  # the silent one is closed after its timeout: the slot is free again
    assert _status(_raw(port, b"GET /v1/pricing HTTP/1.1\r\nHost: x\r\n\r\n")) == 200
    silent.close()
    srv.shutdown()


def test_usage_shows_the_address_the_door_counts_a_client_by(gw):
    port, _, _ = gw
    r = _raw(port, b"GET /v1/usage HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: 1.2.3.4, 9.9.9.9\r\n"
                   b"Authorization: Bearer sk-good\r\n\r\n")
    got = json.loads(r.partition(b"\r\n\r\n")[2])
    assert got["client_seen"] == "9.9.9.9" and got["x_forwarded_for"] == "1.2.3.4, 9.9.9.9" and got["peer"] == "127.0.0.1"


def test_a_planned_wake_takes_its_lease_first_and_releases_it_when_the_container_is_gone(monkeypatch, tmp_path):
    launch, leases, stopped, kinds = _warden_world(monkeypatch, tmp_path, [[], ["ta-1"], ["ta-1"], [], []])
    out = launch.warden_check(poll_s=0)
    assert out["seen_container"] is True and leases == [("taken", launch.SERVING_LABEL, "launch"),
                                                        ("released", launch.SERVING_LABEL)]
    assert kinds()[1:] == ["endpoint_lease_taken", "endpoint_lease_released"] and stopped == []


def _model_loads(monkeypatch, tmp_path, run, ours: dict, vllm: float):
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append(run, "benchmark", {"kind": "load_done", "measured": "measured", "engine": "vllm", "conc": 16, "app_id": "ap-v",
                                     "points": [{"conc": 16, "tput_per_gpu": vllm, "valid": True}]})
    ledger.append(run, "benchmark", {"kind": "load_done", "measured": "measured", "engine": "resin", "conc": 16, "app_id": "ap-o",
                                     "points": [{"conc": 16, "valid": True, **ours.pop("pt")}], **ours})


def test_deepseek_frozen_1203_is_refused_with_both_records_and_its_forced_acceptance_note(monkeypatch, tmp_path):
    from infra.launcher import launch
    _model_loads(monkeypatch, tmp_path, "fixedbench-deepseek-v4-1-flash-h200x4-1203",
                 {"pt": {"tput_per_gpu": 18206.4}, "synthetic_al": 3.51,
                  "named_setting": {"name": "frozen-1203", "gate": "passed"}}, 26702.1)
    v = launch.verdict("deepseek-ai/DeepSeek-V4.1-Flash")
    assert (v["setting"], v["gate"], v["launchable"]) == ("frozen-1203", "passed", False)
    assert v["why"].startswith("18,206.4 total tokens/s per GPU is 31.8% short of vLLM's 26,702.1 at 16 users (0.682x)")
    assert "record 2" in v["ours"]["record"] and "record 1" in v["reference"]["record"]
    assert "forced" in v["note"] and "3.51" in v["note"]


def test_each_model_is_judged_on_its_own_runs_only(monkeypatch, tmp_path):
    from infra.launcher import launch
    _model_loads(monkeypatch, tmp_path, "fixedbench-inkling-2-mini-h200x1-1203",
                 {"pt": {"tput_per_gpu": 4889.6}, "named_setting": {"name": "release", "gate": "passed"}}, 10585.1)
    _model_loads(monkeypatch, tmp_path, "fixedbench-deepseek-v4-1-flash-h200x4-1203",
                 {"pt": {"tput_per_gpu": 30000.0}, "named_setting": {"name": "frozen-1203", "gate": "passed"}}, 26702.1)
    ink = launch.verdict("thinkingmachines/Inkling-2-Mini", "release")
    ds = launch.verdict("deepseek-ai/DeepSeek-V4.1-Flash")
    assert ink["launchable"] is False and "10,585.1" in ink["why"] and "inkling" in ink["reference"]["record"]
    assert ds["swappable"] is True and "deepseek" in ds["reference"]["record"]  # a synthetic pass: 30,000 >= 26,702.1
    assert ds["launchable"] is False  # one load of the sweep only



def test_a_wake_ends_by_app_stop_and_the_app_stays_stopped(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    seen = iter([["ta-1"], ["ta-2"], []])
    monkeypatch.setattr(launch, "app_id_of", lambda app: "ap-9")
    monkeypatch.setattr(launch, "boxes_of", lambda app_id: next(seen, []))
    monkeypatch.setattr(launch, "deploy_only", lambda v: pytest.fail("a warm release redeployed starts a container"))
    calls = []
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: calls.append(argv[1:]))
    out = launch.end_wake("rel-x", every_s=0)
    assert calls == [["app", "stop", "--yes", "ap-9"]] and out["left"] == [] and out["redeployed"] is False
    rec = ledger.read(launch.LINE, "releases")[-1]
    assert rec["kind"] == "wake_ended" and rec["redeployed"] is False and rec["containers"] == ["ta-1"]


def test_a_no_wake_deploy_that_starts_a_container_anyway_stops_its_app(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    f = launch.rel_file("rel-w")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"launcher_commit": "L", "price": G.cost_card(5.9, "b", 9999.0, "m"),
                             "engine_tree": str(tmp_path)}))
    monkeypatch.setattr(launch, "_git", lambda *a, **k: "" if a[0] == "status" else "L")
    envs = []
    monkeypatch.setattr(launch.R, "modal_deploy", lambda f, e, g, root, env: envs.append(env) or
                        {"rc": 0, "url": "https://p", "tail": ""})
    monkeypatch.setattr(launch, "app_id_of", lambda app: "ap-w")
    monkeypatch.setattr(launch, "boxes_of", lambda app_id: ["ta-1"])
    calls = []
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: calls.append(argv[1:]))
    out = launch.deploy_only("rel-w")
    assert envs[0]["ARC_SERVE_NO_WAKE"] == "1" and out["woke"] == ["ta-1"] and calls == [["app", "stop", "--yes", "ap-w"]]
    assert ledger.read(launch.LINE, "releases")[-1]["kind"] == "deploy_failed"


def test_a_launchable_release_runs_warm_and_a_private_test_scales_to_zero_in_two_minutes():
    from infra.launcher import launch
    warm, test = launch.serving_size(True), launch.serving_size(False)
    assert (warm["min_containers"], warm["max_containers"], warm["scale_to_zero"]) == (1, 1, False)
    assert "reservation" in warm["needs"]
    assert (test["min_containers"], test["scaledown_s"], test["scale_to_zero"]) == (0, 120, True)


def test_a_swap_rolls_the_new_release_out_under_the_stable_name_and_keeps_the_url_and_the_keys(monkeypatch, tmp_path):
    import contextlib
    from arc import gpu_lease as GL, ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "KEYS_FILE", tmp_path / "keys.json")
    (tmp_path / "keys.json").write_text(json.dumps({"smoke": {"key": "sk-smoke"}, "owner": {"key": "sk-owner"}}))
    stable = launch.stable_app()
    url = f"https://u--{stable}-engine.modal.direct"
    ledger.append(launch.LINE, "releases", {"kind": "current", "version": "rel-old", "url": url, "app": stable})
    new = {"version": "rel-new", "launchable": True, "engine_tree": str(tmp_path),
           "launch_rule": {"why": "gate passed, and 11,000 >= vLLM's 10,585.1", "ours": {"record": "rec 30"},
                           "reference": {"record": "rec 11"}},
           "engine_commit": "c" * 40, "setting": "release-launch", "launcher_commit": "l", "checkpoint_revision": "r",
           "source": "s", "price": G.cost_card(5.9, "b", 9999.0, "m"), "serving": launch.serving_size(True),
           "deploys_from": {"launcher_commit": "l", "suite": {"ok": True}}}
    monkeypatch.setattr(launch, "build", lambda s, j, e: new)
    marks = []
    monkeypatch.setattr(launch, "mark", lambda v, c, n, by, public_claim=None: marks.append((v, c, n, public_claim)))
    launch.rel_file("rel-new").parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(launch, "deploy", lambda v, make_current=True: {"deployed": True, "url": "https://private",
                                                                        "smoke": {"ok": True}, "current": make_current,
                                                                        "engine_check": {"ok": True}})
    monkeypatch.setattr(launch, "engine_check", lambda u, k, rel: {"ok": True})
    deployed = []
    monkeypatch.setattr(launch.R, "modal_deploy", lambda f, e, g, root, env: deployed.append(env) or
                        {"rc": 0, "url": url, "tail": ""})
    health = iter([(200, {"version": "rel-old"}), (200, {"version": "rel-old"}), (200, {"version": "rel-new"})])
    monkeypatch.setattr(launch, "http", lambda m, u, **k: next(health))
    monkeypatch.setattr(launch, "checks", lambda u, k: {"ok": True, "key": k})
    monkeypatch.setattr(launch, "app_id_of", lambda app: "ap-stable")
    drain = iter([["ta-old", "ta-new"], ["ta-new"]])
    monkeypatch.setattr(launch, "boxes_of", lambda app_id: next(drain, ["ta-new"]))

    @contextlib.contextmanager
    def lease(*a, **k):
        yield "L"
    monkeypatch.setattr(GL, "gpu_lease", lease)
    stops = []
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: stops.append(argv[-1]))
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    out = launch.swap("release-launch", tmp_path / "job.json", tmp_path)
    assert out["swapped"] and out["roll_out"]["url"] == url and out["roll_out"]["app"] == stable
    assert deployed[0]["ARC_SERVE_APP"] == stable  # deployed under the stable name: the same URL
    assert stops == [launch.R.app_for("rel-new")]  # only the private copy is stopped, never the stable app
    cur = launch.current()
    assert (cur["version"], cur["url"], cur["app"]) == ("rel-new", url, stable)
    assert json.loads((tmp_path / "keys.json").read_text())["owner"]["key"] == "sk-owner"  # the keys are untouched
    ep = [r for r in ledger.read(launch.LINE, "releases") if r["kind"] == "endpoint"][-1]
    assert ep["url"] == url and ep["stable"] is True and ep["status"] == "live"
    assert marks and marks[0][:2] == ("rel-new", True) and "rec 30" in marks[0][2] and "rec 11" in marks[0][2]


def test_a_swap_to_a_release_that_is_not_launchable_is_refused_before_anything_runs(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "build", lambda s, j, e: {"version": "rel-x", "launchable": False,
                                                          "launch_rule": {"why": "0.462x of vLLM"}})
    monkeypatch.setattr(launch, "deploy", lambda v, make_current=True: pytest.fail("deployed a release that is not launchable"))
    with pytest.raises(SystemExit, match="0.462x of vLLM"):
        launch.swap("release", tmp_path / "j.json", tmp_path)



def test_a_swap_is_refused_on_a_launcher_commit_whose_suite_did_not_pass(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    d = tmp_path / "logs" / "suite_modal" / "abcdef12"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"ok": False, "commit": "abcdef1234"}))
    assert launch.suite_verdict("abcdef1234")["ok"] is False and launch.suite_verdict("12345678")["ok"] is None
    monkeypatch.setattr(launch, "build", lambda s, j, e: {"version": "rel-x", "launchable": True,
                                                          "launcher_commit": "abcdef1234",
                                                          "deploys_from": {"suite": launch.suite_verdict("abcdef1234")}})
    monkeypatch.setattr(launch, "deploy", lambda v, make_current=True: pytest.fail("deployed from a commit whose suite failed"))
    with pytest.raises(SystemExit, match="its suite did not pass"):
        launch.swap("release-x", tmp_path / "j.json", tmp_path)
    assert ledger.read(launch.LINE, "releases")[-1]["kind"] == "swap_refused"


def test_an_engine_other_than_the_measured_one_serves_only_with_a_bit_identical_record(tmp_path):
    from infra.launcher import launch
    f = tmp_path / "identity.json"
    f.write_text(json.dumps({"from": "d968946a" + "0" * 32, "to": "abcdef12" + "1" * 32, "identical": True,
                             "summary": "tokens and logprobs bit-identical on the serving path"}))
    got = launch.identity_of(f)
    assert got["base_commit"].startswith("d968946a") and got["commit"].startswith("abcdef12") and got["bit_identical"]
    f.write_text(json.dumps({"base_commit": "d968946a", "commit": "abcdef12", "bit_identical": False}))
    assert launch.identity_of(f)["bit_identical"] is False


def test_a_rate_rests_on_whole_billed_hours_when_the_last_hour_is_not_on_the_bill_yet(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "state").mkdir()
    rows = [{"object_id": "ap-1", "interval_start": "2026-12-04T10:00:00", "cost": "2.1654"},
            {"object_id": "ap-1", "interval_start": "2026-12-04T11:00:00", "cost": "5.8779"}]
    (tmp_path / "state" / "billing_cache.json").write_text(json.dumps({"rows": rows}))
    rate, how = launch.billed_rate("ap-1", 101.8)  # it ran into a third hour, not billed yet
    assert rate == 5.8779 and "whole billed hour" in how
    rows.append({"object_id": "ap-1", "interval_start": "2026-12-04T12:00:00", "cost": "1.9"})
    (tmp_path / "state" / "billing_cache.json").write_text(json.dumps({"rows": rows}))
    rate, how = launch.billed_rate("ap-1", 101.8)  # every hour on record: the whole bill over the wall time
    assert rate == round((2.1654 + 5.8779 + 1.9) / (101.8 / 60), 4) and "over 101.8 wall minutes" in how


def test_public_health_says_status_model_version_and_the_claim_only_and_the_record_needs_a_key(tmp_path):
    import re
    eng = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    info = {"model": "thinkingmachines/Inkling-2-Mini", "version": "rel-0ae3404d4c3e",
            "engine_commit": "d968946ad818bba5566208ed16ff89670ba83fef", "launch_candidate": True,
            "claim": "19% faster than vLLM on InferenceX AgentX, 16 concurrent users, same quality",
            "note": "ours runs/fixedbench-x/ledger/benchmark.jsonl record 28 (app ap-N1XvUUXS0xPmSjarOGycG6)"}
    g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys({G.key_hash("sk-good"): {"id": "k1"}}.get),
                  G.Meter(None), PRICE, lambda: info)
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    st, body = _req(port, "GET", "/health")
    h = json.loads(body)
    assert st == 200 and set(h) == {"status", "model", "version", "claim"} and h["claim"].startswith("19% faster")
    text = body.decode()
    assert not re.search(r"runs/|\.jsonl|ap-[A-Za-z0-9]{6,}|[0-9a-f]{40}|d968946a", text), text  # no path, app id, commit
    assert _req(port, "GET", "/v1/release")[0] == 401
    st, body = _req(port, "GET", "/v1/release", key="sk-good")
    assert st == 200 and json.loads(body)["engine_commit"].startswith("d968946a") and "record 28" in json.loads(body)["note"]
    srv.shutdown()
    eng.shutdown()


def test_the_claim_is_plain_and_follows_the_rule():
    from infra.launcher import launch
    rule = {"launchable": False, "swappable": True, "benchmark": "fixed",
            "loads": [{"users": 1, "ours": None, "vllm": None},
                      {"users": 16, "ratio": 1.193, "ours": {"tok_s_per_gpu": 12622.5}, "vllm": {"tok_s_per_gpu": 10585.1}}]}
    assert launch.claim(rule) == ("19% faster than vLLM on InferenceX AgentX at 16 concurrent users, same quality; "
                                  "other user counts not measured yet")
    assert launch.claim({**rule, "swappable": False}) is None


def _landing_gw():
    eng = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    info = {"model": "thinkingmachines/Inkling-2-Mini", "version": "rel-x", "engine_commit": "d968946a" + "0" * 32,
            "claim": "19% faster than vLLM on InferenceX AgentX, 16 concurrent users, same quality",
            "note": "ours runs/fixedbench-x/ledger/benchmark.jsonl record 28 (app ap-N1XvUUXS0xPmSjarOGycG6)"}
    g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys({}.get), G.Meter(None), PRICE, lambda: info)
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, eng


@pytest.mark.parametrize("path", ["/", "/v1"])
def test_whoever_opens_the_url_gets_a_small_page_and_json_when_asked(path):
    import re
    srv, eng = _landing_gw()
    port = srv.server_address[1]
    r = _raw(port, f"GET {path} HTTP/1.1\r\nHost: arc-inkling-2-mini.example\r\nAccept: text/html\r\n\r\n".encode())
    head, _, body = r.partition(b"\r\n\r\n")
    page = body.decode()
    assert _status(r) == 200 and b"text/html" in head
    for want in ("thinkingmachines/Inkling-2-Mini", "19% faster</strong> than vLLM on InferenceX AgentX, 16 concurrent users",
                 "OpenAI-compatible", "$ARC_API_KEY",
                 "https://arc-inkling-2-mini.example/health", "https://arc-inkling-2-mini.example/v1/chat/completions"):
        assert want in page, want
    assert not re.search(r"runs/|\.jsonl|ap-[A-Za-z0-9]{6,}|[0-9a-f]{40}|d968946a", page)
    r = _raw(port, f"GET {path} HTTP/1.1\r\nHost: h\r\nAccept: application/json\r\n\r\n".encode())
    d = json.loads(r.partition(b"\r\n\r\n")[2])
    assert _status(r) == 200 and d["model"] == "thinkingmachines/Inkling-2-Mini" and "$ARC_API_KEY" in d["example"]
    assert set(d) == {"model", "claim", "api", "auth", "health", "example"}
    srv.shutdown()
    eng.shutdown()


@pytest.mark.parametrize("path", ["/v1/models", "/metrics", "/index.html", "/v1/release", "/anything"])
def test_every_other_path_still_needs_a_key(path):
    srv, eng = _landing_gw()
    assert _status(_raw(srv.server_address[1], f"GET {path} HTTP/1.1\r\nHost: h\r\n\r\n".encode())) == 401
    srv.shutdown()
    eng.shutdown()


@pytest.mark.parametrize("make_current", [True, False])
def test_a_deploy_runs_its_smoke_whether_or_not_it_becomes_current(monkeypatch, tmp_path, make_current):
    import contextlib
    from arc import gpu_lease as GL, ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "KEYS_FILE", tmp_path / "keys.json")
    (tmp_path / "keys.json").write_text(json.dumps({"smoke": {"key": "sk-smoke"}}))
    f = launch.rel_file("rel-d")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"launcher_commit": "L", "engine_commit": "E", "engine_tree": str(tmp_path),
                             "price": G.cost_card(5.9, "b", 1000.0, "m")}))
    monkeypatch.setattr(launch, "_git", lambda *a, **k: "" if a[0] == "status" else ("L" if "cwd" not in k else "E"))

    @contextlib.contextmanager
    def lease(*a, **k):
        yield "L1"
    monkeypatch.setattr(GL, "gpu_lease", lease)
    monkeypatch.setattr(launch.R, "modal_deploy", lambda *a, **k: {"rc": 0, "url": "https://p", "tail": ""})
    monkeypatch.setattr(launch, "wait_ready", lambda url: 1.0)
    monkeypatch.setattr(launch, "checks", lambda url, key: {"ok": True})
    monkeypatch.setattr(launch, "smoke", lambda url, name: {"ok": True})
    monkeypatch.setattr(launch, "end_wake", lambda v: {"left": []})
    monkeypatch.setattr(launch, "engine_check", lambda u, k, rel: {"ok": True})
    out = launch.deploy("rel-d", make_current=make_current)
    assert out["smoke"] == {"ok": True}
    kinds = [r["kind"] for r in ledger.read(launch.LINE, "releases")]
    assert ("current" in kinds) is make_current and "smoke" in kinds


def _sweep(monkeypatch, tmp_path, ours: dict, vllm: dict, setting="s1", started=()):
    """Fixed-benchmark loads of ours (of `setting`) and of vLLM at the given user counts, and loads begun, not done."""
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    rid = "fixedbench-inkling-2-mini-h200x1-sweep"
    for u, t in vllm.items():
        ledger.append(rid, "benchmark", {"kind": "load_done", "measured": "measured", "engine": "vllm", "conc": u, "app_id": f"ap-v{u}",
                                         "points": [{"conc": u, "tput_per_gpu": t, "valid": True}]})
    for u, t in ours.items():
        ledger.append(rid, "benchmark", {"kind": "load_done", "measured": "measured", "engine": "resin", "conc": u, "app_id": f"ap-o{u}",
                                         "named_setting": {"name": setting, "gate": "passed"},
                                         "points": [{"conc": u, "tput_per_gpu": t, "valid": True}]})
    for u in started:
        ledger.append(rid, "benchmark", {"kind": "load_start", "engine": "resin", "conc": u,
                                         "server": {"engine": "resin", "setting": setting}})
    return {"app_id": "ap-o16", "points": [{"conc": 16, "tput_per_gpu": ours[16]}]}


VLLM = {1: 900.0, 2: 1700.0, 4: 3100.0, 8: 5600.0, 16: 10585.1, 32: 15000.0}


def test_the_sweep_rule_names_every_load_not_measured_and_says_the_sweep_is_running(monkeypatch, tmp_path):
    from infra.launcher import launch
    res = _sweep(monkeypatch, tmp_path, {8: 6000.0, 16: 12622.5}, VLLM, started=(1, 2, 4))
    rule = launch.launch_rule(res, "passed")
    assert rule["launchable"] is False and rule["swappable"] is True
    assert rule["missing"] == [1, 2, 4] and "not measured at 1, 2 and 4 users" in rule["why"]
    assert rule["status"] == "measured at 8 and 16 users only; sweep running: measuring at 1, 2 and 4 users"
    rows = {r["users"]: r for r in rule["loads"]}
    assert rows[16]["ratio"] == 1.192 and "record" in rows[16]["ours"]["record"] and rows[4]["ours"] is None
    assert launch.claim(rule) == ("7% to 19% faster than vLLM on InferenceX AgentX at 8 and 16 concurrent users, "
                                  "same quality; other user counts not measured yet")
    note = launch.rule_note(rule)
    assert "8 users: ours 6,000.0" in note and "16 users: ours 12,622.5" in note and note.count("record") >= 4


def test_one_losing_load_of_the_sweep_refuses_it_and_names_the_load(monkeypatch, tmp_path):
    from infra.launcher import launch
    ours = {1: 950.0, 2: 1800.0, 4: 3000.0, 8: 6000.0, 16: 12622.5, 32: 16000.0}  # 4 users: below vLLM's 3,100
    rule = launch.launch_rule(_sweep(monkeypatch, tmp_path, ours, VLLM), "passed")
    assert rule["launchable"] is False and rule["swappable"] is False and launch.claim(rule) is None
    assert rule["why"] == "3,000.0 total tokens/s per GPU is 3.2% short of vLLM's 3,100.0 at 4 users (0.968x)"


def test_the_whole_sweep_at_or_above_vllm_with_the_gate_passed_is_a_launch_candidate(monkeypatch, tmp_path):
    from infra.launcher import launch
    ours = {1: 950.0, 2: 1800.0, 4: 3100.0, 8: 6000.0, 16: 12622.5, 32: 16000.0}
    rule = launch.launch_rule(_sweep(monkeypatch, tmp_path, ours, VLLM), "passed")
    assert rule["launchable"] is True and rule["required"] == [1, 2, 4, 8, 16] and rule["missing"] == []
    assert all(r["ok"] for r in rule["loads"]) and rule["status"].startswith("launch candidate")
    assert launch.claim(rule) == ("Up to 19% faster than vLLM on InferenceX AgentX at every load from 1 to 16 "
                                  "concurrent users, same quality")
    assert launch.launch_rule(_sweep(monkeypatch, tmp_path / "w", ours, VLLM), "waiting")["launchable"] is False


def test_the_sweep_is_1_to_16_users_and_loads_beyond_it_never_count(monkeypatch, tmp_path):
    from infra.launcher import launch
    assert launch.SWEEP == (1, 2, 4, 8, 16) and launch.SWEEP_WHEN_PRESENT == ()  # the owner: no 32 or 64 users
    ours = {1: 950.0, 2: 1800.0, 4: 3100.0, 8: 6000.0, 16: 12622.5, 32: 1.0}  # a losing 32-user load: not the goal's
    rule = launch.launch_rule(_sweep(monkeypatch, tmp_path, ours, {**VLLM, 64: 20000.0}), "passed")
    assert rule["required"] == [1, 2, 4, 8, 16] and rule["launchable"] is True


def test_a_swap_of_a_setting_measured_at_one_load_serves_privately_but_is_no_launch_candidate(monkeypatch, tmp_path):
    from infra.launcher import launch
    res = _sweep(monkeypatch, tmp_path, {16: 12622.5}, VLLM, started=(1, 2, 4, 8))
    rule = launch.launch_rule(res, "passed")
    assert launch.serving_size(bool(rule["swappable"] or rule["launchable"]))["min_containers"] == 1
    assert rule["status"] == "measured at 16 users only; sweep running: measuring at 1, 2, 4 and 8 users"


def _engine_world(monkeypatch, read_back: dict, host_tier=None, limit_gb=292.0, asked=(167936, 299008)):
    from infra.launcher import launch
    body = {"engine": {"read_back": read_back, "host_tier": host_tier, "container_memory": {"limit_gb": limit_gb},
                       "asked_memory_mib": list(asked)}}
    monkeypatch.setattr(launch, "http", lambda m, u, **k: (200, body))
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    return launch


TIER_REL = {"measured_config": {"prefix_cache_storage_gb": 100, "env": {
    "RESIN_RETRACT_RESTORE": "1", "RESIN_INKLING_FAR_FA": "1", "ARC_MOE_TUNING_TABLE": "inkling2_h200_humming-0.1.19.json"}}}
GOOD_RB = {"flags_as_asked": {"RESIN_RETRACT_RESTORE": True, "RESIN_INKLING_FAR_FA": True, "ARC_MOE_TUNING_TABLE": True},
           "inkling_experts": {"tuning_table": {"path": "/x/tuning/inkling2_h200_humming-0.1.19.json", "sha256": "ab",
                                                "entries": 12}}}


def test_the_deployed_engine_reads_back_its_switches_its_tuning_table_and_its_host_tier(monkeypatch):
    launch = _engine_world(monkeypatch, GOOD_RB, host_tier={"serving_s": 60.0, "h2d": {"copies": 0}})
    got = launch.engine_check("https://e", "sk", TIER_REL)
    assert got["ok"] and got["switches"]["as_asked"]["RESIN_RETRACT_RESTORE"] is True
    assert got["tuning_table"]["ok"] and got["host_tier"]["container_limit_gb"] == 292.0


def test_a_switch_not_as_measured_or_a_table_that_did_not_load_fails_the_check(monkeypatch):
    rb = {**GOOD_RB, "flags_as_asked": {**GOOD_RB["flags_as_asked"], "RESIN_RETRACT_RESTORE": False}}
    launch = _engine_world(monkeypatch, rb, host_tier={"serving_s": 60.0})
    got = launch.engine_check("https://e", "sk", TIER_REL)
    assert not got["ok"] and not got["switches"]["ok"]
    rb = {**GOOD_RB, "inkling_experts": {"tuning_table": {"error": "FileNotFoundError: x"}}}
    launch = _engine_world(monkeypatch, rb, host_tier={"serving_s": 60.0})
    assert not launch.engine_check("https://e", "sk", TIER_REL)["tuning_table"]["ok"]


def test_a_container_without_the_tiers_memory_or_a_tier_that_never_serves_fails_the_check(monkeypatch):
    launch = _engine_world(monkeypatch, GOOD_RB, host_tier={"serving_s": 60.0}, limit_gb=192.0, asked=(65536, 196608))
    got = launch.engine_check("https://e", "sk", TIER_REL)
    assert not got["ok"] and not got["host_tier"]["ok"]
    launch = _engine_world(monkeypatch, GOOD_RB, host_tier=None)
    assert not launch.engine_check("https://e", "sk", TIER_REL, wait_s=0)["host_tier"]["ok"]


def _line(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    stable = launch.stable_app()
    for v in ("rel-a", "rel-b"):
        ledger.append(launch.LINE, "releases", {"kind": "current", "version": v, "url": "https://s", "app": stable,
                                                "rolled_out": True})
        f = launch.rel_file(v)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"version": v, "launcher_commit": "l" * 40, "engine_commit": "e" * 40,
                                 "setting": "s1", "price": G.cost_card(5.9, "b", 9999.0, "m"),
                                 "engine_tree": "/gone"}))
    return launch, ledger


def test_a_rollback_is_refused_for_a_version_that_never_served_or_is_current(monkeypatch, tmp_path):
    launch, ledger = _line(monkeypatch, tmp_path)
    monkeypatch.setattr(launch, "tree_at", lambda c: pytest.fail("no worktree for a refused rollback"))
    assert "never served" in launch.rollback("rel-x")["why"]
    assert "current already" in launch.rollback("rel-b")["why"]
    assert [r["kind"] for r in ledger.read(launch.LINE, "releases")][-2:] == ["swap_refused", "swap_refused"]


def test_a_rollback_rolls_the_old_release_out_from_its_own_launcher_and_engine_and_records_it(monkeypatch, tmp_path):
    launch, ledger = _line(monkeypatch, tmp_path)
    trees = []
    monkeypatch.setattr(launch, "tree_at", lambda c: trees.append(c) or tmp_path / c[:12])
    ran = {}

    def run(argv, cwd=None, **k):
        ran.update(argv=argv, cwd=cwd)
        out = {"ok": True, "app": launch.stable_app(), "url": "https://s"}
        return type("P", (), {"stdout": "ROLLED" + json.dumps(out), "stderr": "", "returncode": 0})()
    monkeypatch.setattr(launch.subprocess, "run", run)
    marks = []
    monkeypatch.setattr(launch, "mark", lambda v, c, n, by, public_claim=None: marks.append((v, c, by)))
    out = launch.rollback("rel-a", request="sha-1")
    assert out["swapped"] and trees == ["l" * 40, "e" * 40] and ran["cwd"] == tmp_path / ("l" * 12)
    copy = json.loads(Path(ran["argv"][-1]).read_text())
    assert copy["engine_tree"] == str(tmp_path / ("e" * 12)) and copy["version"] == "rel-a"
    kinds = [r["kind"] for r in ledger.read(launch.LINE, "releases")]
    assert kinds[-3:] == ["rollback_started", "release_stopped", "endpoint"]
    assert marks and marks[0][0] == "rel-a" and "sha-1" in marks[0][2]


def test_the_app_s_requests_are_carried_out_once_each_and_cite_their_request(monkeypatch, tmp_path):
    launch, ledger = _line(monkeypatch, tmp_path)
    ledger.append(launch.LINE, "releases", {"kind": "rollback_requested", "version": "rel-a", "by": "owner", "why": "w"})
    ledger.append(launch.LINE, "releases", {"kind": "swap_requested", "setting": "s2", "by": "owner", "why": "w"})
    done = []
    monkeypatch.setattr(launch, "rollback", lambda v, request=None: done.append(("rollback", v, request)) or
                        {"swapped": True})

    def resolve(s):
        raise SystemExit(f"{s}: no valid fixed-benchmark load of ours on record")
    monkeypatch.setattr(launch, "resolve_setting", resolve)
    launch.requests(poll_s=0, once=True)
    launch.requests(poll_s=0, once=True)  # nothing left: each request is taken once
    assert len(done) == 1 and done[0][:2] == ("rollback", "rel-a") and len(done[0][2]) == 64
    recs = ledger.read(launch.LINE, "releases")
    assert [r["kind"] for r in recs].count("request_taken") == 2
    refused = [r for r in recs if r["kind"] == "swap_refused"][-1]
    assert "no valid fixed-benchmark load" in refused["summary"] and refused["request"]
    assert [r["swapped"] for r in recs if r["kind"] == "request_done"] == [True, False]


def _stop_first_world(monkeypatch, tmp_path, bad: str | None = None):
    """Two releases, rel-old current under the stable name; Modal, git and HTTP stood in for. `bad`: the version whose
    smoke fails on the stable URL."""
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    stable = launch.stable_app()
    ledger.append(launch.LINE, "releases", {"kind": "current", "version": "rel-old", "url": "https://s", "app": stable,
                                            "rolled_out": True})
    for v, c in (("rel-new", "n"), ("rel-old", "o")):
        f = launch.rel_file(v)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"version": v, "launcher_commit": c * 40, "engine_commit": c.upper() * 40,
                                 "price": G.cost_card(5.9, "b", 9999.0, "m"), "engine_tree": str(tmp_path / v)}))
    monkeypatch.setattr(launch, "_git", lambda *a, cwd=None: "" if a[0] == "status" else
                        {"L": "n" * 40, "E": "N" * 40, "LO": "o" * 40, "EO": "O" * 40}[Path(cwd).name])
    monkeypatch.setattr(launch, "tree_at", lambda c: tmp_path / ("LO" if c == "o" * 40 else "EO"))
    events, live = [], {"v": "rel-old"}
    monkeypatch.setattr(launch, "app_id_of", lambda app: "ap-stable")
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: events.append(("stop", argv[-1])) or live.update(v=None))
    monkeypatch.setattr(launch, "boxes_of", lambda app_id: [])

    def deploy(f, engine, gpu, root, env):
        v = json.loads(Path(f).read_text())["version"]
        events.append(("deploy", v, Path(root).name, Path(engine).name, env["ARC_SERVE_APP"]))
        live.update(v=v)
        return {"rc": 0, "url": "https://s", "tail": ""}
    monkeypatch.setattr(launch.R, "modal_deploy", deploy)
    monkeypatch.setattr(launch, "http", lambda m, u, **k: (200, {"version": live["v"]}) if live["v"] else (503, None))
    monkeypatch.setattr(launch, "key_of", lambda n: "sk")
    monkeypatch.setattr(launch, "checks", lambda u, k: {"ok": True})
    monkeypatch.setattr(launch, "engine_check", lambda u, k, rel: {"ok": True})
    monkeypatch.setattr(launch, "smoke", lambda u, n: {"ok": live["v"] != bad})
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    return launch, ledger, events, stable


def test_a_stop_first_roll_stops_the_old_container_before_the_new_one_and_checks_it_on_the_stable_url(monkeypatch, tmp_path):
    launch, ledger, events, stable = _stop_first_world(monkeypatch, tmp_path)
    out = launch.stop_first_roll("rel-new", tmp_path / "L", tmp_path / "E", fallback="rel-old")
    assert out["ok"] and out["stop_first"] and events[0] == ("stop", "ap-stable")
    assert events[1] == ("deploy", "rel-new", "L", "E", stable)  # its own launcher and engine, the stable name
    cur = launch.current()
    assert (cur["version"], cur["stop_first"], cur["app"]) == ("rel-new", True, stable) and "outage_s" in cur


def test_a_failed_stop_first_roll_rolls_back_to_the_fallback_the_same_way(monkeypatch, tmp_path):
    launch, ledger, events, stable = _stop_first_world(monkeypatch, tmp_path, bad="rel-new")
    out = launch.stop_first_roll("rel-new", tmp_path / "L", tmp_path / "E", fallback="rel-old")
    assert not out["ok"] and out["fallback"]["ok"]
    assert [e[:2] for e in events] == [("stop", "ap-stable"), ("deploy", "rel-new"), ("stop", "ap-stable"),
                                       ("deploy", "rel-old")]
    assert events[3][2:4] == ("LO", "EO")  # the fallback from its own launcher and engine commits
    kinds = [r["kind"] for r in ledger.read(launch.LINE, "releases")]
    assert kinds[-4:] == ["stop_first_started", "stop_first_failed", "stop_first_started", "current"]
    assert launch.current()["version"] == "rel-old"


def test_stop_first_is_refused_unless_the_endpoint_is_private(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append(launch.LINE, "releases", {"kind": "current", "version": "rel-old", "url": "https://s"})
    now = time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime())
    old = time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime(time.time() - 7200))
    use = [{"t": now, "key_name": "owner"}, {"t": now, "key_name": "smoke"}, {"t": old, "key_name": "acme"}]
    monkeypatch.setattr(launch, "usage_records", lambda: use)
    monkeypatch.setattr(launch, "status_of", lambda v: {"launch_candidate": False})
    assert launch.private_now({"version": "rel-new", "launchable": False})["ok"]  # acme: more than an hour ago
    use.append({"t": now, "key_name": "acme"})
    got = launch.private_now({"version": "rel-new", "launchable": False})
    assert not got["ok"] and got["other_keys"] == ["acme"]
    use.pop()
    assert "is a launch candidate" in launch.private_now({"version": "rel-new", "launchable": True})["why"]
    monkeypatch.setattr(launch, "status_of", lambda v: {"launch_candidate": True})
    assert "marked a launch candidate" in launch.private_now({"version": "rel-new", "launchable": False})["why"]
    monkeypatch.setattr(launch, "usage_records", lambda: (_ for _ in ()).throw(RuntimeError("no volume")))
    monkeypatch.setattr(launch, "status_of", lambda v: {})
    assert "metering could not be read" in launch.private_now({"version": "rel-new"})["why"]


def test_the_launch_rule_says_a_public_endpoint_needs_blue_green_with_a_spare_gpu(monkeypatch, tmp_path):
    from infra.launcher import launch
    ours = {1: 950.0, 2: 1800.0, 4: 3100.0, 8: 6000.0, 16: 12622.5, 32: 16000.0}
    rule = launch.launch_rule(_sweep(monkeypatch, tmp_path, ours, VLLM), "passed")
    assert "blue/green with a spare GPU" in rule["public_needs"] and "blue/green" in rule["status"]


class SlowEngine(BaseHTTPRequestHandler):
    """A stream as an engine sends it: the role chunk at once, the first content 0.3 s later, then a content chunk
    every 0.05 s (the last one carrying two tokens), then the usage chunk."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        b = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body.get("stream"):
            time.sleep(0.2)
            b = json.dumps({"choices": [{"message": {"content": "hi"}}], "usage": USAGE}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return self.wfile.write(b)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(e, wait=0.0):
            time.sleep(wait)
            b = f"data: {json.dumps(e)}\n\n".encode() if e is not None else b"data: [DONE]\n\n"
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            self.wfile.flush()
        send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        send({"choices": [{"delta": {"content": "a"}}]}, 0.3)
        for t in ("b", "c", "d", "ef"):
            send({"choices": [{"delta": {"content": t}}]}, 0.05)
        send({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15}})
        send(None)
        self.wfile.write(b"0\r\n\r\n")


def _timed_gw(tmp_path):
    eng = ThreadingHTTPServer(("127.0.0.1", 0), SlowEngine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    meter = G.Meter(str(tmp_path / "usage" / "c.jsonl"))
    g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys({G.key_hash("sk-good"): {"id": "k1", "name": "t"}}.get),
                  meter, PRICE, lambda: {})
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, eng, tmp_path / "usage" / "c.jsonl"


def test_a_stream_is_metered_with_its_first_token_not_its_first_byte_and_its_inter_token_times(tmp_path):
    srv, eng, f = _timed_gw(tmp_path)
    st, body = _req(srv.server_address[1], "POST", "/v1/chat/completions",
                    {"model": "m", "messages": [], "stream": True}, key="sk-good")
    assert st == 200 and b'"content": "a"' in body
    rec = json.loads(f.read_text().splitlines()[-1])
    assert rec["first_byte_s"] < 0.2 and rec["first_token_s"] >= 0.3  # the role chunk is a byte, not a token
    assert rec["token_chunks"] == 5 and rec["itl_basis"] == "between token chunks"
    assert 0.04 <= rec["itl_p50_s"] <= 0.15 and rec["itl_p95_s"] >= rec["itl_p50_s"]
    assert rec["output_tokens"] == 6 and 0.03 <= rec["tpot_s"] <= 0.1  # 4 gaps of ~0.05 s over 5 tokens after the first
    srv.shutdown()
    eng.shutdown()


def test_an_answer_not_streamed_has_its_first_token_when_its_body_arrives(tmp_path):
    srv, eng, f = _timed_gw(tmp_path)
    st, _ = _req(srv.server_address[1], "POST", "/v1/chat/completions", {"model": "m", "messages": []}, key="sk-good")
    rec = json.loads(f.read_text().splitlines()[-1])
    assert st == 200 and rec["first_token_s"] >= 0.2 and rec["token_chunks"] == 1 and "itl_p50_s" not in rec
    srv.shutdown()
    eng.shutdown()


def test_which_events_carry_a_token():
    assert not G.carries_token({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
    assert G.carries_token({"choices": [{"delta": {"reasoning_content": "x"}}]})
    assert G.carries_token({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]})
    assert G.carries_token({"type": "response.output_text.delta", "delta": "x"})
    assert not G.carries_token({"type": "response.created"}) and not G.carries_token({"choices": [], "usage": {}})


def test_the_landing_page_never_links_to_the_container_s_internal_address():
    pub = "https://u--arc-inkling-2-mini-engine.us-east.modal.direct"
    internal = {"Host": "172.20.3.132:18100"}
    assert G.public_base(internal, pub) == pub  # what Modal's proxy sent on 2026-12-04: the deployer's URL wins
    assert G.public_base(internal, None) == ""  # nothing known: relative links, never the internal address
    assert G.public_base({**internal, "X-Forwarded-Host": "u--x.modal.direct"}, pub) == "https://u--x.modal.direct"
    assert G.public_base({"Host": "arc-inkling-2-mini.example"}, None) == "https://arc-inkling-2-mini.example"
    assert G.public_base({"Host": "localhost:8000"}, None) == ""
    page = G.landing_html(G.landing({"model": "m/M", "claim": None}, G.public_base(internal, None))).decode()
    assert "172.20" not in page and 'href="/health"' in page and "curl /v1/chat/completions" in page


def test_the_served_landing_page_links_to_the_public_url_the_deployer_gave(tmp_path):
    eng = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    pub = "https://u--arc-inkling-2-mini-engine.us-east.modal.direct"
    g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys({}.get), G.Meter(None), PRICE,
                  lambda: {"model": "m/M"}, public_url=pub)
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    r = _raw(srv.server_address[1], b"GET / HTTP/1.1\r\nHost: 172.20.3.132:18100\r\nAccept: text/html\r\n\r\n")
    page = r.partition(b"\r\n\r\n")[2].decode()
    assert f"{pub}/health" in page and f"curl {pub}/v1/chat/completions" in page and "172.20" not in page
    srv.shutdown()
    eng.shutdown()


def test_the_sweep_status_reads_measuring_and_queued_loads_as_the_sweep_driver_does(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    res = _sweep(monkeypatch, tmp_path, {16: 12622.5}, VLLM)
    rid = "fixedbench-inkling-2-mini-h200x1-sweep"
    srv = {"engine": "resin", "setting": "s1"}

    def post(kind, u, sid, **kw):
        ledger.append(rid, "benchmark", {"kind": kind, "engine": "resin", "conc": u, "label": f"s1-c{u}",
                                         "start_id": sid, "server": srv, **kw})
    post("load_queued", 1, "a")
    post("load_start", 1, "a")      # its GPU acquired: measuring
    post("load_queued", 2, "b")     # posted, waiting for a GPU: queued
    post("load_queued", 4, "c")
    post("load_stopped", 4, "c")    # stopped while queued: neither
    rule = launch.launch_rule(res, "passed")
    assert rule["status"] == ("measured at 16 users only; sweep running: measuring at 1 user; queued at 2 users; "
                              "not posted at 4 and 8 users")
    assert "not measured at 1, 2, 4 and 8 users" in rule["why"]


def test_one_user_reads_as_one_user():
    from infra.launcher import launch
    assert launch._n([1]) == "1 user" and launch._n([1, 2]) == "1 and 2 users" and launch._n([16]) == "16 users"
    assert launch._n([1], "concurrent users") == "1 concurrent user"

