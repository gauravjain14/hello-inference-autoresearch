"""Every number the fixed benchmark reports, from made-up harness files whose answers are known; and the harness's own
validity rule (InferenceX: at most 10% failed), not our old 1%."""
from __future__ import annotations

import json

import pytest

from arc import agentx_metrics as am
from infra.launcher import points


def _write(d, ok=10, failed=0, warm_failed=3, engine="vllm"):
    recs = []
    for i in range(ok):  # ITL 10..19 ms, TTFT 100..190 ms
        recs.append({"metadata": {"benchmark_phase": "profiling", "request_start_ns": i * 10**9,
                                  "request_end_ns": i * 10**9 + 5 * 10**8},
                     "metrics": {"inter_token_latency": {"value": 10.0 + i}, "time_to_first_token": {"value": 100.0 + 10 * i},
                                 "input_sequence_length": {"value": 1000}, "output_sequence_length": {"value": 100}}})
    recs += [{"metadata": {"benchmark_phase": "profiling"}, "error": {"type": "X"}} for _ in range(failed)]
    recs += [{"metadata": {"benchmark_phase": "warmup"}, "error": {"type": "W"}} for _ in range(warm_failed)]
    (d / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "profile_export_aiperf.json").write_text(json.dumps({
        "benchmark_duration": {"avg": 100.0}, "total_isl": {"avg": 10000.0}, "total_osl": {"avg": 1000.0},
        "request_count": {"avg": ok}, "error_request_count": {"avg": failed}}))
    hit, total, acc, steps = am.CACHE[engine] + am.SPEC[engine]
    series = lambda v: {"series": [{"labels": {}, "stats": {"total": v / 2}}, {"labels": {}, "stats": {"total": v / 2}}]}  # noqa: E731
    (d / "server_metrics_export.json").write_text(json.dumps({"metrics": {
        hit: series(7500.0), total: series(10000.0), acc: series(1500.0), steps: series(1000.0)}}))


@pytest.mark.parametrize("engine", ["vllm", "resin"])
def test_every_reported_number(tmp_path, engine):
    _write(tmp_path, engine=engine)
    p = points.point(tmp_path, engine=engine, conc=4, gpus=2, mode="official", duration_s=3600)
    assert p["tput_per_gpu"] == 55.0  # (10,000 + 1,000) / 100 s / 2 GPUs
    assert p["output_tput_per_gpu"] == 5.0
    assert p["p50_itl"] == pytest.approx(0.0145) and p["p90_itl"] == pytest.approx(0.0181)
    assert p["p90_intvty"] == pytest.approx(round(1 / 0.0181, 2)) and p["p50_intvty"] == pytest.approx(round(1 / 0.0145, 2))
    assert p["p50_ttft"] == 0.145 and p["p90_ttft"] == 0.181
    assert p["cache_hit_rate"] == 0.75 and p["acceptance_length"] == 2.5  # 1 + 1,500 / 1,000
    assert p["server_metrics"] == engine
    assert (p["requests_finished"], p["requests_failed"], p["harness_valid"], p["valid"]) == (10, 0, True, True)
    assert p["warmup_errors"] == 3  # kept, but never counted against the run


@pytest.mark.parametrize("ok,failed,valid", [(42, 1, True), (9, 1, True), (89, 11, False), (0, 0, False)])
def test_the_harness_s_own_validity_rule(tmp_path, ok, failed, valid):
    _write(tmp_path, ok=max(ok, 1), failed=failed)
    agg = json.loads((tmp_path / "profile_export_aiperf.json").read_text())
    agg["request_count"]["avg"] = ok
    (tmp_path / "profile_export_aiperf.json").write_text(json.dumps(agg))
    p = points.point(tmp_path, engine="vllm", conc=4, gpus=1, mode="official", duration_s=3600)
    assert p["harness_valid"] is valid and p["valid"] is valid
    assert "1%" not in str(p.get("invalid_reason"))


def test_no_server_counters_is_not_measured(tmp_path):
    _write(tmp_path)
    (tmp_path / "server_metrics_export.json").unlink()
    p = points.point(tmp_path, engine="vllm", conc=4, gpus=1, mode="official", duration_s=3600)
    assert p["cache_hit_rate"] is None and p["acceptance_length"] is None and p["server_metrics"] == "not measured"
