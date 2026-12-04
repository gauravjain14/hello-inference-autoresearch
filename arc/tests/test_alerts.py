"""Alert rules and notifications (arc/alerts.py): rules, state changes in the ledger, the observers over the app's own
records, signed delivery to a local receiver (no external endpoint), and the routes' owner check."""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from arc import alerts as A
from arc import ledger


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    return tmp_path


class Receiver:
    """A local HTTP receiver: records every POST; answers with the statuses queued (200 when none are left)."""

    def __init__(self, statuses=()):
        self.got, self.statuses = [], list(statuses)
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.got.append({"path": self.path, "headers": dict(self.headers), "body": body})
                self.send_response(outer.statuses.pop(0) if outer.statuses else 200)
                self.end_headers()

            def log_message(self, *a):
                pass
        self.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/hook"

    def close(self):
        self.srv.shutdown()


def test_built_in_rules_and_targets(home):
    rs = {r["id"]: r for r in A.rules()}
    assert rs["default-error_rate"]["active"] and rs["default-error_rate"]["target"] == 0.05
    assert not rs["default-latency_p95"]["active"] and "no target" in rs["default-latency_p95"]["inactive_because"]
    A.set_rule({"id": "default-latency_p95", "alert": "latency_p95", "target": 2.0, "by": "owner"})
    assert {r["id"]: r for r in A.rules()}["default-latency_p95"]["active"]
    with pytest.raises(A.Invalid):
        A.set_rule({"alert": "nope"})
    with pytest.raises(A.Invalid):
        A.set_rule({"alert": "error_rate", "scope": {"zone": "x"}})


def test_state_changes_are_recorded_once_and_resolve(home):
    seen = {"firing": True}

    def obs(rule, now):
        return [{"subject": "m:line", "firing": seen["firing"], "value": 0.2, "summary": "s"}] \
            if rule["alert"] == "error_rate" else []
    r1 = A.evaluate(observe_fn=obs, deliver=lambda *a: 200)
    assert [(c["subject"], c["state"], c["previous"]) for c in r1["changes"]] == [("m:line", "firing", "ok")]
    assert A.evaluate(observe_fn=obs)["changes"] == []  # still firing: nothing new
    seen["firing"] = False
    r3 = A.evaluate(observe_fn=obs)
    assert [c["state"] for c in r3["changes"]] == ["resolved"]
    assert A.evaluate(observe_fn=obs)["changes"] == []  # resolved stays resolved while it is clear
    seen["firing"] = True
    assert [c["state"] for c in A.evaluate(observe_fn=obs)["changes"]] == ["firing"]
    v = A.view()
    assert v["firing"] == 1 and [h["state"] for h in v["history"]] == ["firing", "resolved", "firing"]


def test_a_rule_that_raises_is_reported_and_the_others_run(home):
    def obs(rule, now):
        if rule["alert"] == "error_rate":
            raise RuntimeError("records unreadable")
        return [{"subject": "x", "firing": True}] if rule["alert"] == "gate_failed" else []
    r = A.evaluate(observe_fn=obs)
    assert r["errors"][0]["rule"] == "default-error_rate" and [c["alert"] for c in r["changes"]] == ["gate_failed"]


def test_signed_webhook_slack_and_email_to_a_local_receiver(home):
    rx = Receiver()
    try:
        hook = A.subscribe({"channel": "webhook", "url": rx.url, "events": ["*"], "by": "owner"})
        A.subscribe({"channel": "slack", "url": rx.url + "/slack", "events": ["gate_failed"], "by": "owner"})
        A.subscribe({"channel": "email", "url": rx.url + "/mail", "events": ["error_rate"], "to": ["a@b.c"],
                     "by": "owner"})
        assert hook["secret"] and hook["secret"] not in json.dumps(A.subscriptions())  # shown once, never listed
        r = A.evaluate(observe_fn=lambda rule, now: [{"subject": "m:s1", "firing": True, "value": "failed",
                                                      "summary": "setting s1: gate failed"}]
                       if rule["alert"] == "gate_failed" else [])
        assert len(r["changes"]) == 1 and all(d["ok"] for d in r["deliveries"])
        paths = sorted(g["path"] for g in rx.got)
        assert paths == ["/hook", "/hook/slack"]  # the email subscription wants error_rate only
        g = next(x for x in rx.got if x["path"] == "/hook")
        ts, sig = g["headers"]["X-Arc-Timestamp"], g["headers"]["X-Arc-Signature"]
        want = "sha256=" + hmac.new(hook["secret"].encode(), ts.encode() + b"." + g["body"], hashlib.sha256).hexdigest()
        assert sig == want
        ev = json.loads(g["body"])
        assert ev["event"] == "alert.firing" and ev["alert"]["subject"] == "m:s1" and ev["alert"]["sha"]
        assert json.loads(next(x for x in rx.got if x["path"] == "/hook/slack")["body"])["text"].startswith("[FIRING]")
        rx.got.clear()
        A.evaluate(observe_fn=lambda rule, now: [{"subject": "m:line", "firing": True, "value": 0.5}]
                   if rule["alert"] == "error_rate" else [])
        mail = json.loads(next(x for x in rx.got if x["path"] == "/hook/mail")["body"])
        assert mail["to"] == ["a@b.c"] and mail["subject"].startswith("[FIRING] error_rate")
    finally:
        rx.close()


def test_failed_deliveries_are_retried_and_each_attempt_recorded(home):
    rx = Receiver(statuses=[500, 503])
    try:
        A.subscribe({"channel": "webhook", "url": rx.url, "by": "owner"})
        ch = {"alert": "gate_failed", "subject": "x", "state": "firing", "sha": "s1"}
        got = A.notify(ch, sleep=lambda s: None)
        assert [(d["attempt"], d["status"], d["ok"]) for d in got] == [(1, 500, False), (2, 503, False), (3, 200, True)]
        assert len(A.deliveries()) == 3
    finally:
        rx.close()


def test_a_disabled_subscription_gets_nothing(home):
    rx = Receiver()
    try:
        s = A.subscribe({"channel": "webhook", "url": rx.url, "by": "owner"})
        A.set_enabled(s["id"], False, "owner")
        assert A.notify({"alert": "gate_failed", "subject": "x", "state": "firing"}) == [] and rx.got == []
    finally:
        rx.close()


def test_subscriptions_need_a_url_the_owner_gives(home):
    for bad in ({"channel": "pager", "url": "https://x"}, {"channel": "webhook", "url": "ftp://x"},
                {"channel": "email", "url": "https://x"}, {"channel": "webhook", "url": "https://x", "events": ["no"]}):
        with pytest.raises(A.Invalid):
            A.subscribe(bad)


# ---- the observers over the app's records ----------------------------------------------------------------------
def _meter(i, end, status=200, total=1.0):
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime(end)), "request_id": f"r{i}", "key_id": "k",
            "key_name": "k", "model": "thinkingmachines/Inkling-2-Mini", "stream": False, "status": status,
            "prompt_tokens": 100, "cached_tokens": 0, "output_tokens": 10, "first_byte_s": total, "total_s": total}


def _line(home, records):
    from arc.live import traffic
    line = "launch-x"
    rel = home / "runs" / line / "releases" / "rel-1"
    rel.mkdir(parents=True)
    (rel / "release.json").write_text(json.dumps({"version": "rel-1", "setting": "s1",
                                                  "model": "thinkingmachines/Inkling-2-Mini"}))
    ledger.append(line, "releases", {"kind": "launch_status", "version": "rel-1"})
    d = traffic.usage_dir(line)
    d.mkdir(parents=True)
    (d / "usage-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return line


def test_error_rate_and_latency_from_the_gateway_records(home):
    now = time.time()
    recs = [_meter(i, now - 60 - i, status=500 if 2 <= i < 7 else 200, total=3.0 if i < 2 else 0.5) for i in range(30)]
    _line(home, recs)
    rule = {"alert": "error_rate", "scope": {"model": "inkling-2-mini"}, "target": 0.05, "window_min": 60,
            "param": {"min_requests": 20}}
    o = A.observe(rule, now)
    assert o[0]["firing"] and o[0]["value"] == pytest.approx(5 / 30, abs=1e-4)
    lat = A.observe({"alert": "latency_p95", "scope": {"model": "inkling-2-mini"}, "target": 2.0, "window_min": 60,
                     "param": {"metric": "total_s"}}, now)
    assert lat[0]["firing"] and lat[0]["value"] > 2.0
    few = A.observe({**rule, "param": {"min_requests": 100}}, now)
    assert few == []  # too few requests: no verdict, the state stays


def test_traffic_shift_follows_the_lines_latest_check(home):
    line = _line(home, [])
    ledger.append(line, "live", {"kind": "traffic_shift", "summary": "shifted"})
    rule = {"alert": "traffic_shift", "scope": {}, "target": None}
    assert A.observe(rule)[0]["firing"]
    ledger.append(line, "live", {"kind": "traffic_checked", "summary": "no shift"})
    assert not A.observe(rule)[0]["firing"]


def test_a_sweep_point_losing_to_the_reference_fires(home):
    _line(home, [])
    run = home / "runs" / "fixedbench-x"
    (run / "ledger").mkdir(parents=True)
    (run / "spec.json").write_text(json.dumps({"model": "thinkingmachines/Inkling-2-Mini"}))
    for eng, conc, tput, setting in (("resin", 16, 12000.0, "s1"), ("vllm", 16, 10000.0, None),
                                     ("resin", 64, 15000.0, "s1"), ("vllm", 64, 20000.0, None)):
        ledger.append("fixedbench-x", "benchmark", {"kind": "load_done", "engine": eng, "conc": conc,
                                                   "measured": "measured", "named_setting": {"name": setting} if setting
                                                   else None, "points": [{"tput_per_gpu": tput, "valid": True}]})
    o = {x["subject"]: x for x in A.observe({"alert": "sweep_point_lost", "scope": {}, "target": None})}
    assert not o["inkling-2-mini:s1@16"]["firing"] and o["inkling-2-mini:s1@64"]["firing"]
    assert o["inkling-2-mini:s1@64"]["value"] == 0.75


def test_gates_and_leases(home):
    g = {x["subject"]: x for x in A.observe({"alert": "gate_failed", "scope": {"model": "inkling-2-mini"}})}
    assert g["inkling-2-mini:release-farloop"]["firing"]  # the real settings file: its gate failed
    now = time.time()
    wants = [{"id": "w1", "label": "lane-x", "gpus": 1, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z",
                                                                           time.localtime(now - 3 * 3600))},
             {"id": "w2", "label": "lane-y", "gpus": 1, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z",
                                                                           time.localtime(now - 600))}]
    o = {x["subject"]: x for x in A._leases({"target": 120.0}, now, wants)}
    assert o["lease:w1"]["firing"] and not o["lease:w2"]["firing"]


def test_a_run_whose_orchestrator_died_is_halted(home, monkeypatch):
    from arc import runs
    monkeypatch.setattr(runs, "RUNS", home / "runs")
    for rid, kinds in (("r-died", ["run_created", "orchestrator_start"]),
                       ("r-done", ["run_created", "orchestrator_start", "run_done"]),
                       ("r-budget", ["run_created", "orchestrator_start", "run_budget"])):
        (home / "runs" / rid).mkdir(parents=True)
        (home / "runs" / rid / "spec.json").write_text("{}")
        for k in kinds:
            ledger.append(rid, "control", {"kind": k, "created": 1.0})
    monkeypatch.setattr(runs, "orchestrator_pid", lambda rid: None)
    o = {x["subject"]: x for x in A.observe({"alert": "run_halted", "scope": {}, "target": None})}
    assert o["r-died"]["firing"] and not o["r-done"]["firing"] and o["r-budget"]["value"] == "run_budget"


def test_the_routes_need_the_operator_token_and_an_owner(home, monkeypatch):
    from fastapi import HTTPException
    from arc import app_api, review
    monkeypatch.setattr(review, "operator_secret", lambda create=False: b"tok")
    monkeypatch.setattr(review, "owners", lambda: ["owner"])
    with pytest.raises(HTTPException) as e:
        app_api.alerts_set_rule({"alert": "error_rate", "by": "owner"}, "wrong")
    assert e.value.status_code == 403
    with pytest.raises(HTTPException) as e:
        app_api.alerts_set_rule({"alert": "error_rate", "by": "stranger"}, "tok")
    assert e.value.status_code == 403
    r = app_api.alerts_set_rule({"alert": "error_rate", "target": 0.1, "by": "owner"}, "tok")
    assert r["by"] == "owner" and any(x["id"] == r["id"] for x in app_api.alerts_view()["rules"])
    with pytest.raises(HTTPException) as e:
        app_api.notifications_subscribe({"channel": "webhook", "url": "nope", "by": "owner"}, "tok")
    assert e.value.status_code == 422
    assert app_api.notifications_view()["subscriptions"] == []
