"""The server's metrics from aiperf's CSV export (the JSON one is ~85 MB an hour and is left behind on Modal): the time
accounting said "no prefill histogram" and "the server's metrics export is not among the load's files" for every load
pulled back with only the CSV (the lead, Dec 4). Counters, gauges and histograms read as the JSON export's shape;
resin's forward_execution_seconds by phase; vLLM's request-seconds by phase, labelled a proxy."""
from __future__ import annotations

from arc import agentx_metrics, time_accounting

CSV = """# AIPerf Server Metrics Export (CSV)
# aiperf_version: 1.0.14
#
Endpoint,Type,Metric,Unit,avg,min,max,std,p1,p5,p10,p25,p50,p75,p90,p95,p99,attn_dp_rank,engine_type,model_name,rank,Description
127.0.0.1:18100,gauge,resin:num_running_reqs,requests,11.3770,0,16,2.6,2,5,9,11,12,13,14,14,16,0,resin,m/x,0,"Admitted requests, including in-flight work."

Endpoint,Type,Metric,Unit,total,rate,rate_avg,rate_min,rate_max,rate_std,attn_dp_rank,cache_source,category,engine_type,mode,model_name,rank,Description
127.0.0.1:18100,counter,resin:prompt_tokens,tokens,1000,1,1,0,1,0,0,,,resin,,m/x,0,Input tokens.
127.0.0.1:18100,counter,resin:cached_tokens,tokens,200,1,1,0,1,0,0,device,,resin,,m/x,0,Cached input tokens.
127.0.0.1:18100,counter,resin:generation_tokens,tokens,50,1,1,0,1,0,0,,,resin,,m/x,0,Output tokens.
127.0.0.1:18100,counter,resin:spec_accepted_tokens,tokens,30,1,1,0,1,0,0,,,resin,,m/x,0,Accepted.
127.0.0.1:18100,counter,resin:spec_verify_rows,,20,1,1,0,1,0,0,,,resin,,m/x,0,Rows.
127.0.0.1:18100,counter,resin:forward_execution_seconds,seconds,90,1,1,0,1,0,0,,prefill,resin,,m/x,0,GPU execution.
127.0.0.1:18100,counter,resin:forward_execution_seconds,seconds,10,1,1,0,1,0,0,,decode,resin,,m/x,0,GPU execution.
127.0.0.1:18100,counter,resin:realtime_tokens,tokens,900,1,1,0,1,0,0,,,resin,prefill_compute,m/x,0,Live tokens.
127.0.0.1:18100,counter,resin:realtime_tokens,tokens,200,1,1,0,1,0,0,,,resin,prefill_cache,m/x,0,Live tokens.

Endpoint,Type,Metric,Unit,count,count_rate,sum,sum_rate,avg,p1_estimate,p5_estimate,p10_estimate,p25_estimate,p50_estimate,p75_estimate,p90_estimate,p95_estimate,p99_estimate,attn_dp_rank,engine_type,model_name,rank,Description,buckets
127.0.0.1:18100,histogram,resin:http_queue_time_seconds,seconds,10,1,8.4,1,0.84,,,,,,,,,,,resin,m/x,,HTTP queue.,+Inf=10
127.0.0.1:18100,histogram,resin:queue_time_seconds,seconds,10,1,1380,1,138,,,,,,,,,,0,resin,m/x,0,Scheduler queue.,1.0=2;+Inf=10
127.0.0.1:18100,histogram,resin:uncached_prompt_tokens_histogram,,4,1,800,1,200,,,,,,,,,,0,resin,m/x,0,Uncached input.,+Inf=4
"""


def test_the_csv_export_reads_as_the_json_one(tmp_path):
    (tmp_path / "server_metrics_export.csv").write_text(CSV)
    metrics, f = agentx_metrics.export_metrics(tmp_path)
    assert f.endswith("server_metrics_export.csv")
    assert metrics["resin:num_running_reqs"]["type"] == "gauge" and metrics["resin:num_running_reqs"]["series"][0]["stats"]["avg"] == 11.377
    fwd = {s["labels"]["category"]: s["stats"]["total"] for s in metrics["resin:forward_execution_seconds"]["series"]}
    assert fwd == {"prefill": 90.0, "decode": 10.0}
    assert metrics["resin:queue_time_seconds"]["series"][0]["buckets"] == {"1.0": 2.0, "+Inf": 10.0}
    n = agentx_metrics.server_numbers(tmp_path)
    assert n["cache_hit_rate"] == 0.2 and n["acceptance_length"] == 2.5


def test_the_time_accounting_reads_the_csv_and_the_exact_metric_first(tmp_path):
    (tmp_path / "server_metrics_export.csv").write_text(CSV)
    srv = time_accounting.server(tmp_path)
    assert srv["read"] is True and srv["file"].endswith(".csv")
    assert srv["queue_s_mean"] == 138.0   # resin:queue_time_seconds, not resin:http_queue_time_seconds
    t = time_accounting.phase_time(tmp_path, srv)
    g = t["gpu_time_by_phase"]
    assert g["seconds"] == {"prefill": 90.0, "decode": 10.0} and g["share"] == {"prefill": 0.9, "decode": 0.1}
    assert "mixed steps" in g["caveat"]
    assert t["tokens_by_kind"]["uncached_prompt_completed"] == 800 and t["tokens_by_kind"]["prefill_cache"] == 200


def test_vllm_request_seconds_by_phase_are_a_proxy_and_say_what_is_missing(tmp_path):
    (tmp_path / "server_metrics_export.csv").write_text("""Endpoint,Type,Metric,Unit,count,count_rate,sum,sum_rate,avg,p1_estimate,p5_estimate,p10_estimate,p25_estimate,p50_estimate,p75_estimate,p90_estimate,p95_estimate,p99_estimate,engine,model_name,Description,buckets
localhost:8000,histogram,vllm:request_prefill_time_seconds,seconds,10,1,30,1,3,,,,,,,,,,0,m/x,Prefill.,+Inf=10
localhost:8000,histogram,vllm:request_decode_time_seconds,seconds,10,1,270,1,27,,,,,,,,,,0,m/x,Decode.,+Inf=10
""")
    t = time_accounting.phase_time(tmp_path, {})
    r = t["request_time_by_phase"]
    assert r["share"] == {"prefill": 0.1, "decode": 0.9} and "proxy" in r["per"] and "no GPU-execution time" in r["lacks"]
    assert "gpu_time_by_phase" not in t
