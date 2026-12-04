"""The gateway's canary routing (infra/launcher/gateway.py Gateway.route) and the meter's output-sanity fields: a key
goes to the canary by its bucket, with the canary's internal key, and its record names the release that answered."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import gateway as G  # noqa: E402

USAGE = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}


def engine(name: str, content: str = "hello", finish: str = "stop"):
    seen = []

    class E(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"auth": self.headers.get("Authorization"), "stream": body.get("stream")})
            if not body.get("stream"):
                b = json.dumps({"object": "chat.completion", "choices": [{"message": {"content": content},
                                "finish_reason": finish}], "usage": USAGE, "served_by": name}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                return self.wfile.write(b)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for e in ({"choices": [{"delta": {"role": "assistant", "content": ""}}]},
                      {"choices": [{"delta": {"content": content}}]},
                      {"choices": [{"delta": {}, "finish_reason": finish}]}, {"choices": [], "usage": USAGE}):
                b = f"data: {json.dumps(e)}\n\n".encode()
                self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            b = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n0\r\n\r\n")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), E)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


@pytest.fixture
def two(tmp_path):
    cur, cur_seen = engine("current")
    can, can_seen = engine("canary", content="   ", finish="length")  # the canary answers blank, to the limit
    keys = {G.key_hash(f"sk-{i}"): {"id": f"id{i:03d}", "name": f"c{i}"} for i in range(200)}
    conf = {"value": None}
    meter = G.Meter(str(tmp_path / "u.jsonl"))
    g = G.Gateway(("127.0.0.1", cur.server_address[1]), G.Keys(keys.get), meter, G.cost_card(5.9, "b", 1e4, "m"),
                  {"model": "m", "version": "rel-cur"}, canary=lambda: conf["value"])
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    door = {"version": "rel-can", "url": f"http://127.0.0.1:{can.server_address[1]}", "salt": "s1", "token": "sk-canary-internal"}
    yield srv.server_address[1], conf, door, cur_seen, can_seen, tmp_path / "u.jsonl"
    for s in (srv, cur, can):
        s.shutdown()


def call(port, key, stream=False):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "m", "messages": [], "stream": stream}),
              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def last(f):
    return json.loads(Path(f).read_text().splitlines()[-1])


def test_no_canary_means_the_current_release_answers_and_its_record_says_so(two):
    port, conf, door, cur_seen, can_seen, f = two
    assert call(port, "sk-1")[0] == 200 and len(cur_seen) == 1 and can_seen == []
    rec = last(f)
    assert rec["release"] == "rel-cur" and rec["empty_answer"] is False and rec["finish_reason"] == "stop"


def test_a_key_in_the_canary_s_share_goes_to_the_canary_with_its_internal_key_only(two):
    port, conf, door, cur_seen, can_seen, f = two
    conf["value"] = {**door, "share": 1.0}
    st, _ = call(port, "sk-7", stream=True)
    assert st == 200 and can_seen[-1]["auth"] == "Bearer sk-canary-internal" and cur_seen == []
    rec = last(f)
    assert rec["release"] == "rel-can" and rec["key_name"] == "c7"  # metered at this door, under the customer's key
    assert rec["empty_answer"] is True and rec["finish_reason"] == "length"  # what the comparison reads


def test_the_share_splits_by_key_and_a_key_stays_on_its_side(two):
    port, conf, door, cur_seen, can_seen, f = two
    conf["value"] = {**door, "share": 0.25}
    sides = {}
    for i in range(80):
        call(port, f"sk-{i}")
        sides[i] = last(f)["release"]
    on = sum(1 for v in sides.values() if v == "rel-can")
    assert 8 <= on <= 32  # about a quarter of 80 keys
    for i in range(0, 80, 7):
        call(port, f"sk-{i}")
        assert last(f)["release"] == sides[i]  # the same key, the same release
    assert all((v == "rel-can") == (G.canary_bucket(f"id{i:03d}", "s1") < 0.25) for i, v in sides.items())


def test_a_canary_with_no_share_or_no_token_takes_nothing(two):
    port, conf, door, cur_seen, can_seen, f = two
    for c in ({**door, "share": 0.0}, {**door, "share": 1.0, "token": None}, {**door, "share": 1.0, "url": None}):
        conf["value"] = c
        call(port, "sk-3")
    assert can_seen == [] and len(cur_seen) == 3


def test_what_an_answer_said_is_read_from_bodies_and_streams():
    a = G.Answer()
    a.take({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
    a.take({"choices": [{"delta": {"tool_calls": [{"index": 0}]}, "finish_reason": "tool_calls"}]})
    assert a.fields() == {"empty_answer": False, "finish_reason": "tool_calls"}
    b = G.Answer()
    b.take({"object": "response", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"content": [{"type": "output_text", "text": " "}]}]})
    assert b.fields() == {"empty_answer": True, "finish_reason": "max_output_tokens"}


@pytest.fixture
def pooled(tmp_path):
    r0, r0_seen = engine("r0")
    r1, r1_seen = engine("r1")
    keys = {G.key_hash(f"sk-{i}"): {"id": f"id{i:03d}", "name": f"c{i}"} for i in range(50)}
    keys[G.key_hash("sk-auto")] = {"id": "auto", "name": "autoscaler"}
    pool = {"value": [{"name": "r1", "url": f"http://127.0.0.1:{r1.server_address[1]}", "token": "sk-internal",
                       "version": "rel-cur"}]}
    g = G.Gateway(("127.0.0.1", r0.server_address[1]), G.Keys(keys.get), G.Meter(str(tmp_path / "u.jsonl")),
                  G.cost_card(5.9, "b", 1e4, "m"), {"model": "m", "version": "rel-cur"}, pool=lambda: pool["value"])
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], g, pool, r0_seen, r1_seen, tmp_path / "u.jsonl"
    for s in (srv, r0, r1):
        s.shutdown()


def chat(port, key, first="q", extra=()):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": first}, *extra]
    c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "m", "messages": msgs}),
              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def test_the_router_keeps_a_conversation_on_one_replica_and_spreads_conversations(pooled):
    port, g, pool, r0_seen, r1_seen, f = pooled
    sides = []
    for turn in range(4):  # one conversation, growing: the same replica each turn
        chat(port, "sk-1", first="the same opening", extra=[{"role": "user", "content": str(i)} for i in range(turn)])
        sides.append(last(f)["replica"])
    assert len(set(sides)) == 1
    for i in range(30):
        chat(port, "sk-2", first=f"conversation {i}")
    assert len(r0_seen) > 3 and len(r1_seen) > 3  # many conversations land on both replicas
    assert all(s["auth"] in (None, "Bearer sk-2", "Bearer sk-1") for s in r0_seen)  # r0 is this door's own engine
    assert all(s["auth"] == "Bearer sk-internal" for s in r1_seen)  # another replica: its internal key only


def test_a_draining_replica_takes_nothing_new_and_the_autoscaler_reads_the_load(pooled):
    port, g, pool, r0_seen, r1_seen, f = pooled
    pool["value"] = [{**pool["value"][0], "draining": True}]
    for i in range(10):
        chat(port, "sk-3", first=f"c{i}")
    assert r1_seen == []
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/internal/load", headers={"Authorization": "Bearer sk-auto"})
    load = json.loads(c.getresponse().read())
    assert load["replicas"] == ["r0"] and load["draining"] == ["r1"] and load["total"] == 0
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/internal/load", headers={"Authorization": "Bearer sk-3"})
    assert c.getresponse().status == 403  # a customer's key may not read it
