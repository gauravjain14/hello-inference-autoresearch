"""Spend never prices a GPU it has no list price for at another GPU's rate (docs/hardware_bringup.md)."""
from __future__ import annotations

import json
import time

from arc import spend


def _lease(tmp_path, monkeypatch, gpus=2, hours=1.0):
    log = tmp_path / "leases.jsonl"
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() - hours * 3600))
    t1 = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
    log.write_text(json.dumps({"op": "acquire", "id": "a", "label": "run-r1-engine", "gpus": gpus, "t": t0}) + "\n"
                   + json.dumps({"op": "release", "id": "a", "t": t1}) + "\n")
    monkeypatch.setattr(spend, "LEASE_LOG", log)
    monkeypatch.setattr(spend, "billing", lambda **k: {"t": time.time(), "rows": [], "error": None})


def test_known_gpu_estimates_leased_time_at_its_list_price(tmp_path, monkeypatch):
    _lease(tmp_path, monkeypatch)
    s = spend.run_spend("r1", "B200", 100.0)
    assert abs(s["estimated_usd"] - 2 * 7.49) < 0.05 and "$7.49/h" in s["rule"]


def test_unknown_gpu_price_is_unknown_not_h200s(tmp_path, monkeypatch):
    _lease(tmp_path, monkeypatch)
    s = spend.run_spend("r1", "X9000", 100.0)
    assert s["estimated_usd"] is None and s["price_known"] is False
    assert s["total_usd"] == s["billed_usd"] == 0.0
    assert "no list price" in s["rule"] and "4.99" not in s["rule"]
