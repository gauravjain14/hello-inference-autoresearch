"""Time accounting from a load's own records (arc/time_accounting.py): two requests made up so every number can be
checked by hand."""
from __future__ import annotations

import json

from arc import time_accounting as ta


def _rec(start_s: float, ttft_ms: float, gaps: list[float], isl: int, osl: int, phase: str = "profiling") -> dict:
    lat = ttft_ms + sum(gaps)
    return {"metadata": {"benchmark_phase": phase, "request_start_ns": int(start_s * 1e9),
                         "request_ack_ns": int((start_s + 0.01) * 1e9),
                         "request_end_ns": int((start_s + lat / 1e3) * 1e9)},
            "metrics": {"time_to_first_token": {"value": ttft_ms}, "request_latency": {"value": lat},
                        "output_sequence_length": {"value": osl}, "input_sequence_length": {"value": isl},
                        "inter_chunk_latency": {"value": gaps}}}


def _art(tmp_path, recs):
    (tmp_path / "profile_export.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return tmp_path


def test_steady_stalled_and_the_batch_in_flight(tmp_path):
    # A decodes from 0.1 s: 10 chunks of 10 ms, then one of 100 ms while B reads its prompt (B starts at 0.15 s and takes
    # 0.2 s to its first token), then 10 more of 10 ms. B decodes 5 chunks of 20 ms. A warm-up record is ignored.
    a = _rec(0.0, 100, [10] * 10 + [100] + [10] * 10, isl=1000, osl=43)
    b = _rec(0.15, 200, [20] * 5, isl=50_000, osl=11)
    art = _art(tmp_path, [a, b, _rec(0.0, 1, [1], 1, 2, phase="warmup")])
    r = ta.account(art, 1)
    assert r["requests"] == 2 and r["output_tokens_after_first"] == 42 + 10
    # A's stop: 100 ms - 2 x its median (10 ms) = 80 ms, while B was reading its prompt
    assert r["stalled_behind_a_prompt_ms_per_token"] == round(80 / 52, 3) and r["stalled_otherwise_ms_per_token"] == 0
    assert r["steady_ms_per_token"] == round((300 - 80 + 100) / 52, 3)
    assert r["step_ms_at_batch"]["2"]["chunks"] >= 5 and r["tokens_per_chunk"] == round(52 / 26, 3)
    assert r["ttft_parts_ms_mean"]["http_ack"] == 10.0 and r["ttft_parts_ms_mean"]["server_queue"] == "not measured"


def test_gaps_rank_ours_against_the_reference(tmp_path):
    ours = {"steady_ms_per_token": 10.0, "stalled_behind_a_prompt_ms_per_token": 5.0, "stalled_otherwise_ms_per_token": 0.5,
            "ttft_ms_per_output_token": 1.0}
    ref = {"steady_ms_per_token": 4.0, "stalled_behind_a_prompt_ms_per_token": 1.0, "stalled_otherwise_ms_per_token": 0.0,
           "ttft_ms_per_output_token": 0.5}
    g = ta.gaps(ours, ref)
    assert [x["diff_ms"] for x in g] == [6.0, 4.0, 0.5, 0.5] and g[0]["gap"].startswith("steady")


def test_traffic_shares_sum_to_one_and_leave_idle_out(tmp_path):
    a = _rec(0.0, 1000, [100] * 20, isl=1000, osl=41)  # reads its prompt for 1 s, then decodes 2 s
    b = _rec(10.0, 1000, [100] * 10, isl=100_000, osl=21)  # 7 s later, alone again
    s = ta.traffic_shares(_art(tmp_path, [a, b]))
    assert abs(sum(s["shares"].values()) - 1) < 1e-3 and 0.5 < s["idle_share"] < 0.7
    kinds = {k.split("/")[0] for k in s["shares"]}
    assert kinds == {"prefill", "decode"} and all(len(k.split("/")) == 3 for k in s["shares"])
    assert s["basis"].startswith("client side") and all(v["samples"] for v in s["evidence"].values())


def test_a_load_with_no_idle_moment_finishes_with_one_sample_per_step(tmp_path):
    """The first sampler advanced its clock only on idle samples: with every sample busy it appended forever (5 GB on
    the workstation, 2026-12-03 18:28). Run in a child with a memory cap and a time limit, so the old loop fails here."""
    import subprocess
    import sys
    from pathlib import Path
    art = _art(tmp_path, [_rec(0.0, 500, [100] * 30, isl=2000, osl=61)])  # busy from start to end: 3.5 s
    code = (f"import resource, sys, json; sys.path.insert(0, {str(Path(ta.__file__).parents[1])!r})\n"
            "resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))\n"
            "from pathlib import Path\nfrom arc import time_accounting as ta\n"
            f"s = ta.traffic_shares(Path({str(art)!r}))\n"
            "print(json.dumps(sum(v['samples'] for v in s['evidence'].values())))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-500:]
    assert int(p.stdout.strip()) == int(3.5 / ta.SAMPLE_S)  # each step's sample once; the end instant is past it


def test_server_terms_come_only_from_capture_files_and_the_rest_say_not_measured(tmp_path):
    load = tmp_path / "load"
    art = load / "c16" / "aiperf_artifacts"
    art.mkdir(parents=True)
    rec = _rec(0.0, 500, [10] * 5, isl=1000, osl=11)
    rec["metrics"]["usage_prompt_cache_read_tokens"] = {"value": 900}
    _art(art, [rec])
    bare = ta.account(art, 1)["measured"]
    assert bare["cached_tokens_per_request"]["token_weighted"] == 0.9 and bare["cached_tokens_per_request"]["cause_allowed"]
    assert all("not_measured" in bare[k] and bare[k]["cause_allowed"] is False
               for k in ("server_queue_ms", "server_prompt_ms", "decode_step_ms_by_shape", "gpu_busy_share", "cache_hit_rate"))
    cap = load / "restart-fresh-c16" / "capture"
    cap.mkdir(parents=True)
    (cap / "requests-rank0.jsonl").write_text(
        json.dumps({"event": "admit", "request_id": 5, "queue_ms": 40.0}) + "\n"
        + json.dumps({"event": "finish", "request_id": 5, "ttft_ms": 400.0}) + "\n")
    steps = [{"t_ns": 1, "phase": "PREFILL", "ids": [5], "ctx": [0], "host_ms": 300, "gpu_ms": 290, "gap_ms": 5},
             {"t_ns": 2, "phase": "DECODE", "ids": [5], "ctx": [1000], "host_ms": 10, "gpu_ms": 9, "gap_ms": 1}]
    (cap / "steps-rank0.jsonl").write_text("\n".join(json.dumps(x) for x in steps) + "\n")
    (load / "spans.jsonl").write_text(json.dumps({"attributes": {"gen_ai.latency.time_in_model_prefill": 0.3}}) + "\n")
    m = ta.account(art, 1)["measured"]
    assert m["server_queue_ms"]["mean"] == 40.0 and m["server_ttft_after_queue_ms"]["mean"] == 360.0
    assert m["server_prompt_ms"]["mean"] == 300.0 and m["server_prompt_ms"]["per"].startswith("request")
    assert m["decode_step_ms_by_shape"]["by"]["rows<=1/ctx<=2000"] == {"steps": 1, "host_p50": 10.0, "gpu_p50": 9.0}
    assert m["gpu_busy_share"]["value"] == round(299 / 305, 4) and m["step_phases"]["steps"] == 2


def test_vllm_histograms_are_a_labelled_proxy_never_per_request(tmp_path):
    """The owner's ruling (2026-12-03): where vLLM exposes nothing per request (its Rust frontend has no spans), its own
    histograms are the proxy, said as such: an exact mean, quantiles as the coarse bucket that holds them, and per 10
    minutes from the 1-second slices."""
    art = tmp_path / "load" / "c16" / "aiperf_artifacts"
    art.mkdir(parents=True)
    _art(art, [_rec(0.0, 500, [10] * 5, isl=1000, osl=11)])
    h = {"type": "histogram", "series": [{"stats": {"count": 4, "sum": 2.0},
                                          "buckets": {"0.3": 2, "0.5": 3, "1.0": 4, "+Inf": 4},
                                          "timeslices": [{"start_ns": 0, "count": 3, "sum": 1.0},
                                                         {"start_ns": int(700e9), "count": 1, "sum": 1.0}]}]}
    (art / "server_metrics_export.json").write_text(json.dumps({"metrics": {"vllm:request_queue_time_seconds": h}}))
    q = ta.account(art, 1)["measured"]["server_queue_ms"]
    assert q["per"].startswith("proxy: vLLM server histograms") and "not per request" in q["per"]
    assert (q["mean"], q["p50_bucket_ms"], q["p90_bucket_ms"]) == (500.0, [0.0, 300.0], [500.0, 1000.0])
    assert q["per_10_min"] == [{"from_min": 0, "requests": 3, "mean": 333.33}, {"from_min": 10, "requests": 1, "mean": 1000.0}]
    assert q["cause_allowed"] is True and "per request" not in json.dumps(q).replace("not per request", "")
