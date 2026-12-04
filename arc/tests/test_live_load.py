"""Live snapshots of a running load (infra/launcher/live_load.py): the lead, 2026-12-04: "a 3.5-hour fixed-benchmark load
is blind until it ends; the host-tier load is 2h25m in and we can see only aiperf's returned count". Every 180 s the
container takes the harness's progress and the engine's counters, the outbox commits it, the driver copies it beside
the job's record, and `arc.fixed_bench_run --live` and the run page show it with its time, as live, not final."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from infra.launcher import live_load as L

OURS_1 = """# HELP resin:prefix_cache_hits_total Prefix lookup hits.
# TYPE resin:prefix_cache_hits_total counter
resin:prefix_cache_hits_total{attn_dp_rank="0",rank="0"} 60
resin:prefix_cache_misses_total{attn_dp_rank="0",rank="0"} 40
resin:prompt_tokens_total{rank="0"} 1000000
resin:cached_tokens_total{cache_source="device",rank="0"} 500000
resin:cached_tokens_total{cache_source="host",rank="0"} 100000
resin:num_queue_reqs{rank="0"} 2
resin:http_num_queue_reqs 1
resin:num_running_reqs{rank="0"} 14
resin:num_requests_total{rank="0"} 300
resin:cuda_graph_passes_total{mode="decode_cuda_graph",rank="0"} 9000
resin:cuda_graph_passes_total{mode="prefill_none",rank="0"} 700
resin:forward_execution_seconds_total{category="decode",rank="0"} 900.5
resin:forward_execution_seconds_total{category="prefill",rank="0"} 300.25
resin:scheduler_idle_seconds_total{rank="0"} 1.5
resin:token_usage{rank="0"} 0.97
resin:spec_accept_length{rank="0"} 3.1
resin:spec_draft_tokens_total{rank="0"} 7000
resin:spec_accepted_tokens_total{rank="0"} 2100
resin:spec_verify_rows_total{rank="0"} 1000
resin:time_to_first_token_seconds_bucket{le="1.0",rank="0"} 5
"""
# 180 s later: 40 more lookups (30 hits), 100,000 more prompt tokens (60,000 cached, 20,000 of them from the host tier)
OURS_2 = OURS_1.replace("hits_total{attn_dp_rank=\"0\",rank=\"0\"} 60", "hits_total{attn_dp_rank=\"0\",rank=\"0\"} 90") \
    .replace("misses_total{attn_dp_rank=\"0\",rank=\"0\"} 40", "misses_total{attn_dp_rank=\"0\",rank=\"0\"} 50") \
    .replace("prompt_tokens_total{rank=\"0\"} 1000000", "prompt_tokens_total{rank=\"0\"} 1100000") \
    .replace("cache_source=\"device\",rank=\"0\"} 500000", "cache_source=\"device\",rank=\"0\"} 540000") \
    .replace("cache_source=\"host\",rank=\"0\"} 100000", "cache_source=\"host\",rank=\"0\"} 120000") \
    .replace("decode_cuda_graph\",rank=\"0\"} 9000", "decode_cuda_graph\",rank=\"0\"} 9900")
VLLM = """# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 2000000
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 1500000
vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 0
vllm:prompt_tokens_total{engine="0",model_name="m"} 2000000
vllm:prompt_tokens_cached_total{engine="0",model_name="m"} 1400000
vllm:num_requests_waiting{engine="0",model_name="m"} 3
vllm:num_requests_running{engine="0",model_name="m"} 13
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.91
vllm:num_preemptions_total{engine="0",model_name="m"} 2
vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 250
vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 5
vllm:iteration_tokens_total_count{engine="0",model_name="m"} 40000
vllm:iteration_tokens_total_sum{engine="0",model_name="m"} 9e6
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 1000
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 2500
"""


class _Metrics:
    """A stand-in engine's /metrics: serves `texts` in turn (the last one again), or 500 when `fail`."""

    def __init__(self, texts):
        self.texts, self.fail, self.served = list(texts), False, 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if outer.fail:
                    self.send_response(500)
                    self.end_headers()
                    return
                body = outer.texts[min(outer.served, len(outer.texts) - 1)].encode()
                outer.served += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/metrics"


@pytest.fixture
def metrics():
    made = []

    def make(*texts):
        m = _Metrics(texts)
        made.append(m)
        return m
    yield make
    for m in made:
        m.httpd.shutdown()
        m.httpd.server_close()  # its listening socket too


def test_ours_is_read_as_hit_rates_host_tier_queue_and_steps():
    m = L.summarize(L.parse(OURS_1), "resin")
    assert m["prefix_lookups"] == {"hits": 60.0, "misses": 40.0, "hit_rate": 0.6}
    assert m["cached_tokens"] == {"device": 500000.0, "host_tier": 100000.0} and m["cached_token_share"] == 0.6
    assert (m["requests_waiting"], m["requests_waiting_http"], m["requests_running"], m["requests_done"]) == (2, 1, 14, 300)
    assert m["forward_passes"] == {"decode_cuda_graph": 9000.0, "prefill_none": 700.0}
    assert m["gpu_execution_s"] == {"decode": 900.5, "prefill": 300.25} and m["kv_slab_use"] == 0.97
    assert m["spec"]["accept_length"] == 3.1 and m["spec"]["verify_rows"] == 1000.0


def test_vllm_is_read_with_its_own_counters():
    m = L.summarize(L.parse(VLLM), "vllm")
    assert m["prefix_cache"] == {"queried_tokens": 2e6, "hit_tokens": 1.5e6, "hit_rate": 0.75}
    assert m["external_prefix_cache"]["hit_rate"] is None  # nothing queried there: no rate, not 0
    assert m["cached_token_share"] == 0.7 and m["requests_done"] == 255 and m["engine_steps"] == 40000
    assert (m["requests_waiting"], m["requests_running"], m["kv_cache_use"], m["preemptions"]) == (3, 13, 0.91, 2)
    assert m["spec"]["acceptance_length"] == 3.5  # 1 + accepted per draft


def test_the_change_since_the_last_snapshot_counts_a_restart_as_a_reset():
    a, b = L.parse(OURS_1), L.parse(OURS_2)
    d = L.summarize(L.change(a, b), "resin", interval=True)
    assert d["prefix_lookups"] == {"hits": 30.0, "misses": 10.0, "hit_rate": 0.75}
    assert d["cached_tokens"]["host_tier"] == 20000 and d["cached_token_share"] == 0.6
    assert d["forward_passes"]["decode_cuda_graph"] == 900 and "requests_waiting" not in d  # gauges have no change
    reset = L.change(b, L.parse("resin:prefix_cache_hits_total{rank=\"0\"} 5\n"))
    assert reset["resin:prefix_cache_hits_total"] == [({"rank": "0"}, 5.0)]


def test_a_snapshot_has_the_harness_progress_the_counters_their_change_and_the_host_tier(tmp_path, metrics):
    m = metrics(OURS_1, OURS_2)
    work, d = tmp_path / "work", tmp_path / "work" / "c16"
    (work / "engine-0").mkdir(parents=True)
    (work / "engine-0" / "host_tier.rank0.json").write_text(json.dumps(
        {"t": time.time(), "bytes_held": 40 * 2**30, "max_bytes": 100 * 2**30, "entries": 812}))
    d.mkdir()
    (d / "harness.stdout").write_text("Phase warmup progress | returned=10/10\nPhase profiling progress | returned=1234/5000\n")
    from infra.launcher import loadgen
    published = []
    s = L.Sampler(str(d), engine="resin", metrics_url=m.url, conc=16, publish=published.append,
                  progress=lambda: loadgen.progress_of(str(d / "harness.stdout")), host_tier_dir=str(work))
    one, two = s.snap(), s.snap()
    assert one["harness"] == {"phase": "profiling", "returned": 1234, "total": 5000} and "since_last" not in one
    assert two["since_last"]["prefix_lookups"]["hit_rate"] == 0.75 and two["metrics"]["prefix_lookups"]["hit_rate"] == 0.6429
    assert two["host_tier"] == {"bytes_held": 40 * 2**30, "max_bytes": 100 * 2**30, "entries": 812, "ranks": 1,
                                "t": pytest.approx(time.time(), abs=60)}
    assert two["final"] is False and two["note"].startswith("live, not final") and two["seq"] == 2
    assert "resin:time_to_first_token_seconds_bucket" not in two["families"] and two["families"]["resin:num_queue_reqs"] == 2
    assert json.loads((d / "live" / "latest.json").read_text())["seq"] == 2
    assert [json.loads(x)["seq"] for x in (d / "live" / "snapshots.jsonl").read_text().splitlines()] == [1, 2]
    assert [p["seq"] for p in published] == [1, 2]
    lines = L.describe(two)
    assert lines[0] == "harness profiling: 1,234 of 5,000 requests returned"
    assert "prefix lookups hit 64.3% (last 0 min: 75.0%)" in lines[1] and "host tier: 120,000 prompt tokens" in lines[2]
    assert "holds 40.0 of 100 GiB in 812 entries" in lines[2] and lines[3].startswith("requests waiting 2, running 14")


def test_a_snapshot_never_costs_the_load(tmp_path, metrics):
    m = metrics(OURS_1)
    m.fail = True

    def boom(doc):
        raise OSError("volume full")
    s = L.Sampler(str(tmp_path / "c1"), engine="resin", metrics_url=m.url, conc=1, publish=boom,
                  progress=lambda: 1 / 0, log=lambda *_: None)
    doc = s.snap()
    assert not doc["scrape"]["ok"] and "500" in doc["scrape"]["error"] and "ZeroDivisionError" in doc["harness"]["error"]
    assert "metrics" not in doc and (tmp_path / "c1" / "live" / "latest.json").exists()
    assert L.describe(doc)[0].startswith("harness progress not read")


def test_the_sampler_takes_one_every_period_and_one_at_the_end(tmp_path, metrics):
    m = metrics(VLLM)
    s = L.Sampler(str(tmp_path / "c4"), engine="vllm", metrics_url=m.url, conc=4, every_s=0.1).start()
    time.sleep(0.45)
    s.stop()
    docs = [json.loads(x) for x in (tmp_path / "c4" / "live" / "snapshots.jsonl").read_text().splitlines()]
    assert len(docs) >= 3 and docs[-1].get("at_end") and not any(x.get("at_end") for x in docs[:-1])
    assert "prefix cache hits 75.0% of queried tokens" in L.describe(docs[-1])[1]


def test_run_point_samples_the_load_from_its_start_to_its_end(tmp_path, metrics, monkeypatch):
    from infra.launcher import loadgen
    monkeypatch.setattr(loadgen, "POLL_S", 0.05)
    monkeypatch.setattr(loadgen, "RESERVE_S", 0)
    m = metrics(OURS_1)
    srv = types.SimpleNamespace(rel=loadgen.settings({"ready_timeout_s": 2}), ready_urls=[], alive=lambda: True,
                                health_url=None, restarts=0, failures=[], ready_s=0)
    published = []
    script = "import time; print('Phase profiling progress | returned=3/9', flush=True); time.sleep(0.6)"
    pt = loadgen.run_point(srv, 2, str(tmp_path / "c2"), lambda d: [sys.executable, "-c", script],
                           lambda d, r: {"conc": 2, "valid": r["rc"] == 0}, duration_s=1,
                           container_end=time.time() + 3600,
                           live={"engine": "resin", "metrics_url": m.url, "publish": published.append, "every_s": 0.2})
    assert pt["valid"] and len(published) >= 2 and published[-1]["at_end"]
    assert published[-1]["harness"] == {"phase": "profiling", "returned": 3, "total": 9}
    assert published[-1]["metrics"]["prefix_lookups"]["hit_rate"] == 0.6


def test_the_outbox_commits_a_snapshot_at_once(tmp_path):
    from infra.launcher import outbox
    commits = []
    vol = types.SimpleNamespace(commit=lambda: commits.append(1))
    box = outbox.Outbox(vol, str(tmp_path), "agentx", "fc-1", every_s=3600)
    outbox.CURRENT = box
    try:
        outbox.live({"seq": 7, "final": False})
    finally:
        outbox.CURRENT = None
    assert json.loads((tmp_path / "calls" / "fc-1" / "live.json").read_text())["seq"] == 7 and commits == [1]


def test_the_driver_keeps_the_latest_snapshot_beside_the_jobs_record(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    from infra.launcher import detached
    record = tmp_path / "result.apps.jsonl"
    dest = detached.live_of(record)
    assert dest == tmp_path / "result.live.json"
    volume = {"calls/fc-9/live.json": None}
    reads = []

    def read(vol, path):
        reads.append(path)
        return volume.get(path)
    monkeypatch.setattr(detached, "_volume", lambda: None)
    monkeypatch.setattr(detached, "_read", read)
    monkeypatch.setattr(detached, "LIVE_PULL_S", 0)

    class Call:
        n = 0

        def get(self, timeout):
            Call.n += 1
            if Call.n == 2:
                volume["calls/fc-9/live.json"] = json.dumps({"seq": 1, "t": 5.0}).encode()
            if Call.n < 5:
                raise TimeoutError
            return {"done": True}
    assert detached.wait(Call(), "fc-9", live_to=dest) == {"done": True}
    got = json.loads(dest.read_text())
    assert got["seq"] == 1 and got["call_id"] == "fc-9" and got["pulled_t"] > 0
    assert len(reads) == 4  # once per wait that timed out; an unchanged snapshot is not written again
    assert detached.live_of(None) is None


def test_the_runner_and_the_page_show_the_latest_snapshot_of_a_running_load(tmp_path, monkeypatch):
    from arc import fixed_bench_run, stages_app
    job = tmp_path / "jobs" / "fixed-resin-release-hosttier-c16"
    job.mkdir(parents=True)
    t = time.time()
    snap = {"kind": "load_live", "final": False, "note": L.NOTE, "seq": 48, "t": t - 120, "time": "2026-12-04 01:23:45 -0800",
            "engine": "resin", "conc": 16, "load_elapsed_s": 8700, "interval_s": 180.0,
            "harness": {"phase": "profiling", "returned": 1234, "total": 5000},
            "metrics": L.summarize(L.parse(OURS_2), "resin"),
            "since_last": L.summarize(L.change(L.parse(OURS_1), L.parse(OURS_2)), "resin", interval=True)}
    (job / "result.live.json").write_text(json.dumps(snap))
    rows = [{"kind": "load_start", "engine": "resin", "conc": 16, "label": "lane-bench-fixed-x-c16", "t": "2026-12-03T22:58:00",
             "server": {"setting": "release-hosttier"}, "job_dir": str(job)},
            {"kind": "load_start", "engine": "vllm", "conc": 1, "t": "2026-12-03T20:00:00"},
            {"kind": "load_done", "engine": "vllm", "conc": 1}]
    got = fixed_bench_run.live("r", rows)
    assert [(x["engine"], x["conc"], x["setting"]) for x in got] == [("resin", 16, "release-hosttier")]
    assert got[0]["live"]["seq"] == 48
    monkeypatch.setattr(fixed_bench_run, "live", lambda rid: got + [
        {"engine": "vllm", "conc": 64, "setting": None, "since": "x", "job_dir": None, "live": None}])
    out = []
    fixed_bench_run.print_live("r", now=t, out=out.append)
    assert out[0].startswith("16 users, ours, setting release-hosttier") and "LIVE, NOT FINAL: snapshot 48 at " \
        "2026-12-04 01:23:45 -0800 (2 min ago), 145 min into the load" in out[0]
    assert out[1] == "  harness profiling: 1,234 of 5,000 requests returned"
    assert "started before live snapshots" in out[-1]
    page = stages_app._live(rows[0])
    assert page["final"] is False and page["t"] == t - 120 and page["elapsed_s"] == 8700 and page["lines"] == L.describe(snap)
    assert page["source"].endswith("result.live.json") and stages_app._live(rows[1]) is None


def test_the_worker_reports_the_host_tiers_bytes(tmp_path):
    from infra.launcher import resin_worker
    storage = types.SimpleNamespace(nbytes=3 * 2**30, max_bytes=100 * 2**30, objects={"a": 1, "b": 2})
    path = str(tmp_path / "host_tier.rank0.json")
    handle = resin_worker.report_host_tier(storage, path, every_s=0.05)
    try:
        deadline = time.time() + 5
        while not os.path.exists(path) and time.time() < deadline:
            time.sleep(0.02)
        doc = json.loads(Path(path).read_text())
        assert (doc["bytes_held"], doc["max_bytes"], doc["entries"]) == (3 * 2**30, 100 * 2**30, 2)
        assert L.host_tier(str(tmp_path))["bytes_held"] == 3 * 2**30
    finally:  # the reporter stops before the test's folder goes, as the serve path stops it when serving ends
        handle.stop(5)
    assert not handle.thread.is_alive()
    os.remove(path)
    time.sleep(0.2)
    assert not os.path.exists(path)  # nothing written after stop()
