"""The endpoint's operator views (arc/endpoint_ops.py) and the text capture behind the request detail
(infra/launcher/gateway.py TextLog): the request log and its filters, the detail and who may read text, the usage
export matching the meter's own totals, and the SLOs with their budgets, burn rates and alert."""
from __future__ import annotations

import csv
import http.client
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from arc import endpoint_ops as E

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import gateway as G  # noqa: E402

NOW = 1_796_400_000.0


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime(t))


def rec(i, t, key="acme", kid="k1", status=200, **kw):
    return {"t": iso(t), "request_id": f"r{i:04d}", "key_id": kid, "key_name": key, "path": "/v1/chat/completions",
            "release": "rel-a", "replica": "r0", "status": status, "finish_reason": "stop", "prompt_tokens": 100,
            "output_tokens": 20, "cached_tokens": 10, "first_token_s": 0.05, "itl_p50_s": 0.01, "total_s": 0.3,
            "usd": None, **kw}


# ---- the request log ----------------------------------------------------------------------------------------------
def test_the_log_filters_pages_and_leaves_internal_doors_and_text_out():
    recs = [rec(i, NOW - i * 60) for i in range(30)]
    recs += [rec(100, NOW - 5, key="beta", kid="k2", status=502, prompt_tokens=None, output_tokens=None),
             rec(101, NOW - 6, key="beta", kid="k2", status=429, limited="requests_per_minute", prompt_tokens=None),
             rec(102, NOW - 7, key="canary", kid="kc"), rec(103, NOW - 8, release="rel-b", replica="r1")]
    log = E.request_log(recs, limit=10)
    assert log["count"] == 10 and log["requests"][0]["request_id"] == "r0000"  # newest first
    assert all(r["key_name"] != "canary" for r in log["requests"]) and "prompt" not in log["requests"][0]
    nxt = E.request_log(recs, limit=10, before=log["next"])
    assert not {r["request_id"] for r in nxt["requests"]} & {r["request_id"] for r in log["requests"]}
    assert [r["request_id"] for r in E.request_log(recs, key="k2")["requests"]] == ["r0100", "r0101"]
    assert [r["request_id"] for r in E.request_log(recs, status="5xx")["requests"]] == ["r0100"]
    assert [r["request_id"] for r in E.request_log(recs, limited=True)["requests"]] == ["r0101"]
    assert [r["request_id"] for r in E.request_log(recs, release="rel-b", replica="r1")["requests"]] == ["r0103"]
    since = E.request_log(recs, since=NOW - 125, until=NOW - 59)["requests"]
    assert [r["request_id"] for r in since] == ["r0001", "r0002"]


def test_a_request_s_text_is_there_only_when_its_key_opted_in_within_retention_and_only_for_the_operator():
    recs = [rec(1, NOW), rec(2, NOW)]
    texts = [{"request_id": "r0001", "prompt": "[{\"role\": \"user\"}]", "answer": "hi", "retain_until": NOW + 86400},
             {"request_id": "r0002", "prompt": "p", "answer": "a", "retain_until": NOW - 1}]
    d = E.request_detail(recs, "r0001", texts, operator=True, now=NOW)
    assert d["text"]["answer"] == "hi" and d["request"]["key_name"] == "acme"
    assert E.request_detail(recs, "r0001", texts, operator=False, now=NOW)["text"] is None
    assert "removed at the end of its retention" in E.request_detail(recs, "r0002", texts, True, now=NOW)["text_note"]
    assert "not captured" in E.request_detail(recs, "r0001", [], True, now=NOW)["text_note"]
    assert E.request_detail(recs, "nope") is None


class Engine(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        b = json.dumps({"choices": [{"message": {"content": "the answer"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                                  "prompt_tokens_details": {"cached_tokens": 4}}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture
def door(tmp_path):
    eng = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=eng.serve_forever, daemon=True).start()
    keys = {G.key_hash("sk-on"): {"id": "kon", "name": "debugging",
                                  "capture": {"enabled": True, "retain_days": 7, "until": time.time() + 3600}},
            G.key_hash("sk-off"): {"id": "koff", "name": "private", "limits": {"requests_per_minute": 2}},
            G.key_hash("sk-old"): {"id": "kold", "name": "expired",
                                   "capture": {"enabled": True, "retain_days": 7, "until": time.time() - 1}}}
    meter, text = G.Meter(str(tmp_path / "usage" / "c.jsonl")), G.TextLog(str(tmp_path / "text" / "c.jsonl"))
    price = G.cost_card(5.9, "b", 1e4, "m", price={"usd_per_1m_input": 0.5, "usd_per_1m_cached_input": 0.1,
                                                     "usd_per_1m_output": 2.0})
    g = G.Gateway(("127.0.0.1", eng.server_address[1]), G.Keys(keys.get), meter, price, {"model": "m", "version": "v1"},
                  limits=G.Limits({}), text_log=text)
    srv = g.server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], meter, tmp_path
    srv.shutdown()
    eng.shutdown()


def ask(port, key, content="the question"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "m", "messages": [{"role": "user",
                                                                                           "content": content}]}),
              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def test_the_gateway_keeps_text_only_for_a_key_whose_opt_in_is_in_force(door):
    port, meter, tmp = door
    ask(port, "sk-on", "keep this question"), ask(port, "sk-off", "never this one"), ask(port, "sk-old", "nor this")
    kept = [json.loads(x) for x in (tmp / "text" / "c.jsonl").read_text().splitlines()]
    assert len(kept) == 1 and kept[0]["key_id"] == "kon" and "keep this question" in kept[0]["prompt"]
    assert kept[0]["answer"] == "the answer" and kept[0]["retain_until"] > time.time() + 6.9 * 86400
    assert "never this one" not in (tmp / "usage" / "c.jsonl").read_text()  # the meter never holds text


def test_the_usage_export_matches_the_meter_s_own_totals(door):
    port, meter, tmp = door
    for _ in range(3):
        ask(port, "sk-on")
    for _ in range(4):  # the third and fourth are over 2 a minute: refused, metered, unmetered tokens
        ask(port, "sk-off")
    recs = [json.loads(x) for x in (tmp / "usage" / "c.jsonl").read_text().splitlines()]
    rows = E.usage_export(recs)
    for kid, tot in meter.totals.items():
        mine = [r for r in rows if r["key_id"] == kid]
        for f in ("requests", "prompt_tokens", "cached_tokens", "output_tokens", "unmetered"):
            assert sum(r[f] for r in mine) == tot[f], (kid, f)
        assert round(sum(r["usd"] for r in mine), 8) == round(tot["usd"], 8)
    off = next(r for r in rows if r["key_id"] == "koff")
    assert off["requests"] == 4 and off["limited"] == 2 and off["metered"] == 2
    parsed = list(csv.DictReader(io.StringIO(E.usage_export(recs, fmt="csv"))))
    assert [p["key_id"] for p in parsed] == [r["key_id"] for r in rows] and int(parsed[0]["requests"]) == rows[0]["requests"]


# ---- SLOs -----------------------------------------------------------------------------------------------------------
def slo_recs(errors_last_hour=0, slow_last_hour=0, n_hour=200):
    out = []
    for i in range(3000):  # 30 days, quiet: 0.2% errors
        out.append(rec(i, NOW - 86400 * 29 * (i / 3000) - 7200, status=502 if i % 500 == 0 else 200))
    for i in range(n_hour):
        out.append(rec(5000 + i, NOW - 3000 + i, status=502 if i < errors_last_hour else 200,
                       first_token_s=3.0 if i >= n_hour - slow_last_hour else 0.05))
    out += [rec(9000 + i, NOW - 100, status=429, limited="requests_per_minute") for i in range(50)]  # not the release's
    return out


TARGETS = {"availability": 0.995, "ttft_p90_s": 2.0, "itl_p90_s": 0.05}


def test_a_quiet_month_leaves_the_budgets_and_nothing_fires():
    r = E.slo(slo_recs(), TARGETS, now=NOW)
    a = r["slos"]["availability"]
    assert a["1h"]["requests"] == 200 and a["30d"]["bad"] == 6 and a["1h"]["burn_rate"] == 0.0
    assert 0 < a["budget"]["left_share"] < 1 and r["firing"] == []
    assert r["slos"]["ttft_p90_s"]["1h"]["value"] == 0.05


def test_a_bad_hour_burns_fast_and_fires_the_page_window():
    r = E.slo(slo_recs(errors_last_hour=20, slow_last_hour=60), TARGETS, now=NOW)
    a, t = r["slos"]["availability"], r["slos"]["ttft_p90_s"]
    assert a["1h"]["burn_rate"] == pytest.approx((20 / 200) / 0.005)  # 20x the allowed rate
    assert "availability:1h" in r["firing"] and "availability:6h" in r["firing"]
    assert t["1h"]["burn_rate"] == pytest.approx((60 / 180) / 0.10, rel=1e-3) and "ttft_p90_s:1h" not in r["firing"]


def test_a_pass_is_recorded_and_feeds_the_slo_burn_alert(monkeypatch, tmp_path):
    from arc import alerts, ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    res = E.slo_pass(slo_recs(errors_last_hour=20), TARGETS, now=NOW)
    assert ledger.read(E.RUN, E.STREAM)[-1]["kind"] == "slo_pass"
    fired = {(c["alert"], c["subject"], c["state"]) for c in res["alerts"]}
    assert ("slo_burn", "slo:availability", "firing") in fired
    res2 = E.slo_pass(slo_recs(), TARGETS, now=NOW)
    assert ("slo_burn", "slo:availability", "resolved") in {(c["alert"], c["subject"], c["state"]) for c in res2["alerts"]}
    assert alerts.KINDS["slo_burn"]["scope"] == "global"


# ---- capture settings and purge -------------------------------------------------------------------------------------
def test_capture_is_opted_in_per_key_with_a_retention_limit(monkeypatch, tmp_path):
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    store = {G.key_hash("sk-x"): {"id": "k9", "name": "acme"}}
    monkeypatch.setattr(launch, "keys_store", lambda: store)
    on = launch.keys_capture("acme", True, retain_days=3, for_hours=2, by="owner", why="a bad answer")
    assert on["capture"]["retain_days"] == 3 and on["capture"]["until"] > time.time() + 7000
    with pytest.raises(ValueError):
        launch.keys_capture("acme", True, retain_days=90)
    assert launch.keys_capture("acme", False)["capture"] is None
    kinds = [r for r in ledger.read(launch.LINE, "releases") if r["kind"] == "key_capture"]
    assert kinds[0]["by"] == "owner" and kinds[1]["capture"] is None


def test_text_past_its_retention_is_purged_and_the_rest_kept(monkeypatch, tmp_path):
    import modal
    from arc import ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    files = {"/text/a.jsonl": "".join(json.dumps({"request_id": f"r{i}", "retain_until": NOW + (1 if i % 2 else -1)})
                                      + "\n" for i in range(4))}

    class Up:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def put_file(self, f, path):
            files[path] = f.read().decode()

    class Vol:
        def listdir(self, d):
            return [type("E", (), {"path": p})() for p in files]

        def read_file(self, p):
            return [files[p].encode()]

        def batch_upload(self, force=False):
            return Up()
    monkeypatch.setattr(modal.Volume, "from_name", lambda name: Vol())
    assert launch.text_purge(now=NOW) == {"removed": 2, "kept": 2}
    assert [json.loads(x)["request_id"] for x in files["/text/a.jsonl"].splitlines()] == ["r1", "r3"]
    assert [r["request_id"] for r in launch.text_records(now=NOW)] == ["r1", "r3"]


def test_the_operator_routes_read_the_meter_and_guard_the_text(monkeypatch, tmp_path):
    from fastapi import HTTPException
    from arc import app_api, ledger, review
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(review, "operator_secret", lambda create=False: b"tok")
    monkeypatch.setattr(review, "owners", lambda: ["owner"])
    recs = [rec(1, NOW), rec(2, NOW - 60, key="beta", kid="k2")]
    monkeypatch.setattr(E, "records", lambda ttl_s=30.0: recs)
    texts = [{"request_id": "r0001", "prompt": "p", "answer": "a", "retain_until": time.time() + 600}]
    monkeypatch.setattr(launch, "text_records", lambda now=None: texts)
    assert [r["request_id"] for r in app_api.endpoint_requests("inkling-2-mini", key="beta")["requests"]] == ["r0002"]
    with pytest.raises(HTTPException) as e:
        app_api.endpoint_requests("deepseek-v4.1-flash")
    assert e.value.status_code == 404  # no launch endpoint for that model
    assert app_api.endpoint_request("inkling-2-mini", "r0001", "", "")["text"] is None  # no token: no text
    with pytest.raises(HTTPException) as e:
        app_api.endpoint_request("inkling-2-mini", "r0001", "wrong", "owner")
    assert e.value.status_code == 403
    assert app_api.endpoint_request("inkling-2-mini", "r0001", "tok", "owner")["text"]["answer"] == "a"
    out = app_api.endpoint_usage_export("inkling-2-mini", "csv")
    assert out.media_type == "text/csv" and out.body.decode().startswith("day,key_id")
    with pytest.raises(HTTPException) as e:
        app_api.endpoint_slo_set("inkling-2-mini", {"availability": 0.995, "by": "owner"}, "wrong")
    assert e.value.status_code == 403


def test_a_viewer_s_csv_has_no_spend_column():
    recs = [rec(1, NOW, usd=0.001)]
    assert "usd" not in E.usage_export(recs, fmt="csv", spend=False).splitlines()[0].split(",")
    assert "usd" in E.usage_export(recs, fmt="csv").splitlines()[0].split(",")
