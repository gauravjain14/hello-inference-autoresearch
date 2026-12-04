"""Live traffic from the gateway's metering (arc/live/traffic.py): hourly profiles, the shift test against the gated
benchmark, the planned re-run, and the Insights data, on synthetic metering records."""
from __future__ import annotations

import json
import random
import time

import pytest

from arc import ledger
from arc.live import profile as P
from arc.live import traffic as T

H0 = 1_796_400_000 // 3600 * 3600  # an hour boundary (2026-12)


def rec(i, start, prompt, cached, output, total=10.0, first=1.0, status=200, key="k1", stream=True):
    end = start + total
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%S+0000", time.gmtime(end)), "request_id": f"r{i}", "key_id": key,
            "key_name": key, "path": "/v1/chat/completions", "model": "m", "stream": stream, "status": status,
            "prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": output, "usd": 0.001,
            "first_byte_s": first, "total_s": total}


def traffic(n, hour, prompt_med, output_med, seed, spacing=None):
    """n requests in one hour: log-normal prompts and outputs around the medians, 4 keys, 90% of the prompt cached."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        p = max(64, int(prompt_med * 2 ** rnd.gauss(0, 0.8)))
        o = max(2, int(output_med * 2 ** rnd.gauss(0, 0.8)))
        start = H0 + hour * 3600 + 30 + (i * (spacing or 3500 / n)) + rnd.random()  # inside the hour, its edges clear
        out.append(rec(f"{seed}-{i}", start, p, int(p * 0.9), o, total=5 + o * 0.02, first=1.0, key=f"k{i % 4}"))
    return out


def test_requests_validate_and_count_rejections():
    rs = [rec(1, H0, 100, 50, 11, total=11.0), rec(1, H0, 100, 50, 11, total=11.0), rec(2, H0, 100, 150, 10),
          {**rec(3, H0, 100, 0, 10), "total_s": -1}, {**rec(4, H0, None, None, None), "status": 502},
          rec(5, H0, 100, 0, 1, stream=False)]
    reqs, bad = T.requests(rs)
    assert bad == {"duplicate request id": 1, "cached above prompt": 1, "no time": 1}
    assert len(reqs) == 3 and sum(q["ok"] for q in reqs) == 2
    q1 = next(q for q in reqs if q["id"] == "r1")
    assert q1["start"] == pytest.approx(T.parse_t(rs[0]["t"]) - 10.0) and q1["itl_s"] == pytest.approx(1.0)
    assert next(q for q in reqs if q["id"] == "r5")["first_byte_s"] is None  # a whole-body answer has no first-token time


def test_hourly_profile_numbers():
    rs = [rec(1, H0 + 60, 1000, 900, 11, total=11.0, first=1.0), rec(2, H0 + 65, 3000, 0, 21, total=21.0, first=1.0),
          {**rec(3, H0 + 67, 10, 0, 1), "status": 429}]
    h = T.hourly(T.requests(rs)[0])[0]
    assert h["requests"] == 3 and h["errors"] == 1 and h["error_rate"] == pytest.approx(0.3333, abs=1e-4)
    assert h["cache_hit_rate"] == pytest.approx(900 / 4000)
    assert h["new_prompt_tokens"]["p50"] == pytest.approx(1550.0) and h["context_tokens"]["n"] == 2
    assert h["per_token_s"]["mean"] == pytest.approx(1.0)  # (11 - 1) / 10 and (21 - 1) / 20
    fl = h["in_flight"]
    assert fl["max"] == 3 and fl["mean"] == pytest.approx((11 + 21 + 10) / 3600, abs=1e-3)


def test_in_flight_is_time_weighted():
    reqs = [{"start": 0.0, "end": 10.0}, {"start": 5.0, "end": 10.0}]
    f = T.in_flight_time(reqs, 0.0, 20.0)
    assert f == {"mean": 0.75, "p50": 0, "p90": 2, "max": 2}  # idle half the window: the time-weighted median is 0


def _ref_profile(prompt_med=60000, output_med=900):
    reqs, _ = T.requests(traffic(600, 0, prompt_med, output_med, seed=1))
    return T.live_profile(reqs)


def test_traffic_like_the_benchmark_does_not_shift():
    ref = _ref_profile()
    reqs, _ = T.requests(traffic(600, 1, 60000, 900, seed=2) + traffic(600, 2, 60000, 900, seed=3))
    v = T.check(reqs, ref)
    assert v["shift"] is None and all(h["enough"] for h in v["hours"])
    assert not any(h["drifted"] for h in v["hours"])


def test_shorter_prompts_in_two_hours_shift_and_plan_a_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ref = _ref_profile()
    reqs, _ = T.requests(traffic(600, 1, 4000, 300, seed=4) + traffic(600, 2, 4000, 300, seed=5))
    v = T.check(reqs, ref)
    assert v["shift"] and len(v["shift"]["hours"]) == 2
    names = {m["name"] for m in v["shift"]["measures"] if m["real"] and m["material"]}
    assert "prompt_tokens" in names and "output_tokens" in names
    led: dict[str, list] = {}

    def record(s, r):
        led.setdefault(s, []).append(r)
        return f"sha{len(led[s])}"
    rel = {"version": "rel-x", "setting": "s1", "launch_rule": {"ours": {"tok_s_per_gpu": 12622.5}}}
    plan = T.plan_rerun("line", rel, v, reqs, record, tmp_path / "live")
    assert plan["kind"] == "rerun_planned" and led["live"][-1] is plan
    assert plan["sweep"]["loads"] and all(c & (c - 1) == 0 for c in plan["sweep"]["loads"])  # powers of two
    assert len(led["predictions"]) == len(plan["sweep"]["loads"])  # one prediction per load, recorded before the plan
    rows = [json.loads(x) for x in open(plan["benchmark"]["trace_file"])]
    assert len(rows) == 1200 and set(rows[0]) == {"session_id", "timestamp", "input_length", "output_length"}
    assert plan["status"].startswith("planned")


def test_one_drifting_hour_is_not_a_shift():
    ref = _ref_profile()
    reqs, _ = T.requests(traffic(600, 1, 4000, 300, seed=6) + traffic(600, 2, 60000, 900, seed=7))
    assert T.check(reqs, ref)["shift"] is None


def test_a_quiet_endpoint_is_checked_and_not_called_shifted():
    ref = _ref_profile()
    reqs, _ = T.requests(traffic(5, 1, 100, 50, seed=8))
    v = T.check(reqs, ref)
    assert v["shift"] is None and not v["hours"][0]["enough"]


def test_cost_per_1m_from_the_bill():
    reqs, _ = T.requests([rec(1, H0, 600_000, 0, 400_000)])
    hour = time.strftime("%Y-%m-%dT%H", time.gmtime(H0))
    bill = [{"description": "arc-rel-abc", "interval_start": f"{hour}:00:00", "cost": "4.0"},
            {"description": "arc-rel-abc", "interval_start": "2026-12-01T00:00:00", "cost": "4.5"},
            {"description": "arc-other", "interval_start": f"{hour}:00:00", "cost": "100"}]
    c = T.bill_cost(reqs, bill=bill)
    assert c["usd_per_1m_tokens"] == 4.0 and c["hours_billed_idle"] == 1 and c["billed_usd_idle"] == 4.5


def test_insights_reads_the_kept_records_and_the_shift_status(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    line = "launch-m"
    d = T.usage_dir(line)
    d.mkdir(parents=True)
    (d / "usage-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traffic(20, 0, 2000, 100, seed=9)))
    rel = tmp_path / "runs" / line / "releases" / "rel-1"
    rel.mkdir(parents=True)
    (rel / "release.json").write_text(json.dumps({"version": "rel-1", "setting": "s1", "model": "m"}))
    ledger.append(line, "releases", {"kind": "launch_status", "version": "rel-1"})
    ledger.append(line, "live", {"kind": "traffic_checked", "summary": "no shift beyond the bound"})
    monkeypatch.setattr(T, "bill_cost", lambda reqs, **k: {"usd_per_1m_tokens": None})
    got = T.insights(line)
    assert got["release"] == "rel-1" and got["records"] == 20 and got["hours"][0]["requests"] == 20
    assert got["shift"]["status"] == "traffic_checked" and got["latency"]["first_byte_s"]["p50"] == 1.0
    assert got["errors"]["n"] == 0 and len(got["keys"]) == 4


def test_pull_keeps_each_request_once(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    rs = traffic(3, 0, 100, 10, seed=10)
    assert T.pull("l", fetch=lambda: rs)["new"] == 3
    assert T.pull("l", fetch=lambda: rs + [rec(99, H0, 10, 0, 2)])["new"] == 1
    assert len(T.load_records("l")) == 4


def test_the_reference_is_the_gated_loads_own_records(tmp_path):
    lines = []
    for i in range(40):
        lines.append({"metadata": {"benchmark_phase": "profiling", "x_correlation_id": f"c{i % 4}",
                                   "request_start_ns": i * 1_000_000_000, "request_end_ns": i * 1_000_000_000 + 5e8},
                      "metrics": {"input_sequence_length": {"value": 1000 + i}, "output_sequence_length": {"value": 50}}})
    art = tmp_path / "art"
    art.mkdir()
    (art / "profile_export.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    job = tmp_path / "a" / "b" / "c" / "d" / "result.json"
    job.parent.mkdir(parents=True)
    job.write_text(json.dumps({"points": [{"conc": 16, "artifacts": "art"}]}))
    prof, src = T.reference({"version": "rel-1", "measured_job": str(job)}, homes=[tmp_path])
    assert prof["requests"] == 40 and src.endswith("profile_export.jsonl") and prof["source"] == "benchmark"


def test_the_insights_route_serves_every_launch_line_of_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    rel = tmp_path / "runs" / "launch-x" / "releases" / "rel-1"
    rel.mkdir(parents=True)
    (rel / "release.json").write_text(json.dumps({"version": "rel-1", "model": "thinkingmachines/Inkling-2-Mini"}))
    ledger.append("launch-x", "releases", {"kind": "launch_status", "version": "rel-1"})
    monkeypatch.setattr(T, "bill_cost", lambda reqs, **k: {"usd_per_1m_tokens": None})
    from arc import app_api
    got = app_api.model_insights_route("inkling-2-mini")
    assert [x["line"] for x in got["lines"]] == ["launch-x"] and got["lines"][0]["records"] == 0
    with pytest.raises(Exception):
        app_api.model_insights_route("no-such-model")
