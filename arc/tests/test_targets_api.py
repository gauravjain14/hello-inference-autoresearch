"""Tests for compiled per-target directories (`targets/`) and live `GET /app/targets` endpoint."""
from __future__ import annotations

from fastapi.testclient import TestClient

from arc import app_api, targets_api


def test_targets_payload_discovers_and_validates_policies():
    payload = targets_api.targets_payload()
    assert payload["summary"]["targets_total"] >= 2
    assert payload["summary"]["policies_valid"] == payload["summary"]["targets_total"]
    ids = {t["target_id"] for t in payload["targets"]}
    assert "deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m" in ids
    assert "qwen4-35b-a3b/h200x1/fp8_tp1_32k" in ids
    ds = next(t for t in payload["targets"] if "deepseek" in t["target_id"])
    assert ds["policy_validation"]["valid"] is True
    assert ds["policy_validation"]["errors"] == []
    assert ds["launcher_config"]["setting"] == "neon-tp4-v15"
    assert ds["launcher_config"]["engine"]["chunk"] == 8192
    assert ds["launcher_config"]["scheduler"]["prefill_budget_while_decoding"] == 8192
    assert ds["launcher_config"]["host_tier_flags"].get("RESIN_M_WINDOW_PUBLISH") == "1"
    q4 = next(t for t in payload["targets"] if "qwen4" in t["target_id"])
    assert q4["policy_validation"]["present"] is True
    assert q4["policy_validation"]["valid"] is True
    assert q4["policy_validation"]["errors"] == []


def test_app_api_targets_endpoint():
    client = TestClient(app_api.app)
    res = client.get("/app/targets")
    assert res.status_code == 200
    data = res.json()
    assert data["architecture"]["base_template"] == "engine/resin/"
    assert len(data["targets"]) >= 2
    assert "deepseek" in data["live_pulse"]
    assert "qwen4" in data["live_pulse"]
