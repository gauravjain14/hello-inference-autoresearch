"""Insights traffic (arc/insights.py): the gateway meter's records of the last day, summed and per hour, percentiles of
time to first byte and total time over the answered requests, errors counted, an unreadable meter said."""
from __future__ import annotations

from arc import deployments, insights


def test_traffic_sums_and_percentiles(monkeypatch):
    recs = [{"t": "2026-12-04T05:10:00-0800", "key_name": "a", "status": 200, "prompt_tokens": 10, "cached_tokens": 2, "output_tokens": 100,
             "first_byte_s": 0.5, "total_s": 2.5, "usd": 0.001},
            {"t": "2026-12-04T05:20:00-0800", "key_name": "b", "status": 200, "prompt_tokens": 20, "output_tokens": 50, "first_byte_s": 1.5, "total_s": 2.0,
             "first_token_s": 1.6, "itl_p50_s": 0.01, "tpot_s": 0.008},
            {"t": "2026-12-04T05:30:00-0800", "key_name": "a", "status": 502, "first_byte_s": None, "total_s": 0.1},
            {"t": "2026-12-01T05:30:00-0800", "key_name": "old", "status": 200}]
    monkeypatch.setattr(deployments, "meter_records", lambda: recs)
    from arc import stages_app
    now = stages_app._t("2026-12-04T06:00:00-0800")
    t = insights.traffic(now)
    tot = t["total"]
    assert (tot["requests"], tot["errors"], tot["prompt_tokens"], tot["cached_tokens"], tot["output_tokens"]) == (3, 1, 30, 2, 150)
    assert tot["first_byte_p50_s"] in (0.5, 1.5) and tot["first_byte_p90_s"] == 1.5 and tot["keys"] == ["a", "b"]
    assert tot["output_tok_s_p50"] in (50.0, 100.0) and len(t["hours"]) == 1
    assert (tot["ttft_p50_s"], tot["ttft_n"], tot["itl_p50_s"], tot["tpot_p50_s"]) == (1.6, 1, 0.01, 0.008)   # only records that carry it


def test_an_unreadable_meter_is_said(monkeypatch):
    def boom():
        raise RuntimeError("no volume")
    monkeypatch.setattr(deployments, "meter_records", boom)
    assert insights.traffic()["error"] == "RuntimeError: no volume"
