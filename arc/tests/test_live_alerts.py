"""The live loop's and the release step's alerts reach runs.alerts(), each with what ended it."""
from __future__ import annotations

import pytest

from arc import ledger, runs


@pytest.fixture
def add(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    return lambda stream, **r: ledger.append("r1", stream, r)


def test_drift_deploy_and_rollback_alerts_are_shown_with_what_ended_them(add):
    add("alerts", kind="drift", alert_id="drift-1", title="Traffic changed", summary="prompts longer")
    add("alerts", kind="deploy", alert_id="deploy-1", title="Deployed", summary="ready", level="info")
    add("alerts", kind="rollback", alert_id="rollback-1", title="Rolled back", summary="bad", level="critical")
    add("alerts", kind="rollback_serving", alert="rollback-1", version="rel-1")
    add("alerts", kind="alert_closed", alert="drift-1", type="drift", why="drift_cleared")
    got = {a["about"]: a for a in runs.alerts("r1")}
    assert set(got) == {"drift", "deploy", "rollback"} and {a["type"] for a in got.values()} == {"other"}
    assert got["drift"]["level"] == "warning" and got["drift"]["resolved"]
    assert got["drift"]["resolutions"][0]["how"] == "drift_cleared"
    assert got["rollback"]["resolved"] and got["rollback"]["level"] == "critical"
    assert not got["deploy"]["resolved"]


def test_an_end_before_its_alert_or_for_another_one_ends_nothing(add):
    add("alerts", kind="alert_closed", alert="drift-1", type="drift", why="early")
    add("alerts", kind="drift", alert_id="drift-1", title="Traffic changed", summary="x")
    add("alerts", kind="alert_closed", alert="drift-2", type="drift", why="another")
    assert [a["resolved"] for a in runs.alerts("r1")] == [False]


def test_a_live_alert_in_the_control_stream_counts_as_nothing(add):
    """Any program here can write `control`: an alert there is shown as misplaced, never as a real one."""
    add("control", kind="drift", alert_id="drift-1", title="Fake", summary="x")
    assert [a["title"] for a in runs.alerts("r1")] == ["An alert record is in the wrong place"]
