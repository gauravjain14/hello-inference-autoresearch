"""Open correctness findings fire (arc/alerts.py quality_open): a launch line's quality_alert records, per scope, fire
from the first until one says resolved (the lead, Dec 4: an open finding on the serving release read "Nothing firing")."""
from __future__ import annotations

from arc import alerts, ledger


def test_an_open_finding_fires_until_its_scope_is_resolved(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    L = "launch-x-h200x1"
    ledger.append(L, "alerts", {"t": "2026-12-04T07:53:29-0800", "kind": "quality_alert", "scope": "release:rel-a", "level": "warning",
                                "title": "Open correctness finding: decode disagrees with prefill"})
    ledger.append(L, "alerts", {"t": "2026-12-04T08:11:00-0800", "kind": "quality_alert", "scope": "release:rel-a", "level": "warning",
                                "title": "update: the decode path is the one that is off"})
    ledger.append(L, "alerts", {"t": "2026-12-04T08:00:00-0800", "kind": "quality_alert", "scope": "release:rel-b", "level": "warning", "title": "b"})
    ledger.append(L, "alerts", {"t": "2026-12-04T08:20:00-0800", "kind": "quality_resolved", "scope": "release:rel-b", "title": "fixed"})
    rule = next(r for r in alerts.rules(lambda s: []) if r["alert"] == "quality_open")
    assert rule["active"]
    obs = {o["subject"]: o for o in alerts.observe(rule)}
    a = obs["launch-x-h200x1:release:rel-a"]
    assert a["firing"] and a["value"] == 2 and a["summary"].startswith("update: the decode path is the one that is off (open since 2026-12-04T07:53:29")
    assert [e["record"] for e in a["evidence"]] == [1, 2]
    assert not obs["launch-x-h200x1:release:rel-b"]["firing"]


def test_the_alerts_view_and_deployments_carry_open_findings(tmp_path, monkeypatch):
    from arc import deployments, stages_app
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.setattr(stages_app, "_homes", None)
    deployments._usage_cache.clear()
    monkeypatch.setattr(deployments, "meter_records", lambda: [])
    L = "launch-x-h200x1"
    ledger.append(L, "releases", {"t": "2026-12-04T06:30:24-0800", "kind": "current", "version": "rel-a"})
    ledger.append(L, "alerts", {"t": "2026-12-04T07:53:29-0800", "kind": "quality_alert", "scope": "release:rel-a", "title": "first"})
    ledger.append(L, "alerts", {"t": "2026-12-04T08:11:00-0800", "kind": "quality_alert", "scope": "release:rel-a", "title": "newest"})
    v = alerts.view(read=lambda s: [])
    assert [(f["line"], f["scope"], f["since"]) for f in v["open_findings"]] == [(L, "release:rel-a", "2026-12-04T07:53:29-0800")]
    d = deployments.deployments("org/X")
    assert d["findings"][0]["version"] == "rel-a" and d["findings"][0]["title"] == "newest" and d["findings"][0]["records"] == 2
