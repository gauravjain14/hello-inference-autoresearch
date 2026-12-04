"""An engine fix of the release serving now (launch.swap fix_alert=...): another engine whose quality gate the setting
passed, the same switches and config, resolving an open quality alert on the serving release (by sha); private only;
recorded as kind fix with the launch rule's verdict and the alert resolved; never a candidate, no claim."""
from __future__ import annotations

import contextlib
import json

import pytest

OLD_ENGINE, NEW_ENGINE = "698d541a" + "0" * 32, "abcd1234" + "0" * 32
BASE = {"setting": "release-farfa-fsl-tier", "measured_config": {"env": {"RESIN_RETRACT_RESTORE": "1"}},
        "measured_job": "record 30"}
LOSING = {"launchable": False, "swappable": False, "status": "not a launch candidate", "why": "0.814x at 1 user",
          "loads": [], "missing": [32]}


def test_the_gate_must_have_passed_on_the_fix_engine():
    from infra.launcher import launch as L
    entry = {"gate": "passed", "engine_commits": {"measured": "284bcaba", "gated": "abcd1234", "note": "x"}}
    assert L.gated_on(entry, NEW_ENGINE) == "abcd1234" and L.gated_on(entry, "284bcaba" + "1" * 32) == "284bcaba"
    assert L.gated_on(entry, "ffff" * 10) is None and L.gated_on({**entry, "gate": "waiting"}, NEW_ENGINE) is None


def test_each_refusal_of_a_fix():
    from infra.launcher import launch as L
    cur = {**BASE, "version": "rel-old", "engine_commit": OLD_ENGINE}
    new = {**BASE, "engine_commit": NEW_ENGINE, "fix_gate_engine": "abcd1234"}
    ok, alerts = {"ok": True}, [{"sha": "52f2e63450da", "title": "decode disagrees with prefill"}]
    assert L.fix_refusal(new, cur, ok, "52f2e634", alerts) is None
    assert "private endpoint only" in L.fix_refusal(new, cur, {"ok": False, "why": "acme"}, "52f2e634", alerts)
    assert "not one" in L.fix_refusal(new, cur, ok, "deadbeef", alerts)
    assert "not one" in L.fix_refusal(new, cur, ok, "52f2e634", [])  # resolved already: no longer open
    assert "changes the engine" in L.fix_refusal({**new, "engine_commit": OLD_ENGINE}, cur, ok, "52f2e634", alerts)
    for k, v in (("setting", "release-farfa-fsl"), ("measured_config", {"env": {}}), ("measured_job", "record 31")):
        assert k in L.fix_refusal({**new, k: v}, cur, ok, "52f2e634", alerts)
    assert "no passed quality gate" in L.fix_refusal({**new, "fix_gate_engine": None}, cur, ok, "52f2e634", alerts)
    assert "no release serves" in L.fix_refusal(new, None, ok, "52f2e634", alerts)


@pytest.fixture
def world(monkeypatch, tmp_path):
    from arc import gpu_lease as GL, ledger
    from infra.launcher import launch as L
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    stable = L.stable_app()
    ledger.append(L.LINE, "releases", {"kind": "current", "version": "rel-old", "url": "https://s", "app": stable,
                                       "rolled_out": True})
    sha = ledger.append(L.LINE, "alerts", {"kind": "quality_alert", "scope": "release:rel-old", "level": "warning",
                                           "title": "Open correctness finding: decode disagrees with prefill"})
    cur = {**BASE, "version": "rel-old", "engine_commit": OLD_ENGINE, "serving": {"min_containers": 1}}
    f = L.rel_file("rel-old")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cur))
    new = {**BASE, "version": "rel-fix", "engine_commit": NEW_ENGINE, "measured_engine_commit": "284bcaba",
           "fix_gate_engine": "abcd1234", "launcher_commit": "l", "launchable": False, "launch_rule": LOSING,
           "serving": {"min_containers": 0}, "engine_tree": str(tmp_path), "checkpoint_revision": "r", "source": "s",
           "price": {}, "deploys_from": {"suite": {"ok": True}}}
    built = []
    monkeypatch.setattr(L, "build", lambda *a, **k: built.append(k) or dict(new))
    w = {"private": {"ok": True}, "marks": [], "sha": sha[:12], "built": built, "L": L}
    monkeypatch.setattr(L, "private_now", lambda rel, hours=1.0: w["private"])
    monkeypatch.setattr(L, "deploy", lambda v, make_current=True: {"deployed": True, "url": "https://p",
                                                                   "smoke": {"ok": True}, "engine_check": {"ok": True}})
    monkeypatch.setattr(L, "roll_out", lambda v, model=None, **k: {"ok": True, "url": "https://s", "app": stable,
                                                                   "checks": {"ok": True}})
    monkeypatch.setattr(L.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(L, "mark", lambda v, c, n, by, public_claim=None: w["marks"].append((v, c, public_claim)))
    monkeypatch.setattr(L, "endpoint_record", lambda *a, **k: "ok")

    @contextlib.contextmanager
    def lease(*a, **k):
        yield "L"
    monkeypatch.setattr(GL, "gpu_lease", lease)
    w["recs"] = lambda stream="releases": ledger.read(L.LINE, stream)
    return w


def test_a_fix_rolls_the_gated_engine_resolves_the_alert_and_records_the_failing_verdict(world):
    L = world["L"]
    out = L.swap("release-farfa-fsl-tier", "job", "tree", fix_alert=world["sha"])
    assert out["swapped"] and world["built"][0].get("fix") is True
    fix = next(r for r in world["recs"]() if r["kind"] == "fix")
    assert fix["resolves"]["sha"] == world["sha"] and fix["engine_commit"] == NEW_ENGINE
    assert fix["gate_engine"] == "abcd1234" and fix["launch_rule"]["swappable"] is False
    resolved = [r for r in world["recs"]("alerts") if r["kind"] == "quality_alert_resolved"]
    assert resolved[0]["resolves"] == world["sha"] and resolved[0]["by_release"] == "rel-fix"
    assert L.open_quality_alerts("rel-old") == []  # resolved: no longer open
    assert world["marks"] == [("rel-fix", False, None)]
    assert json.loads(L.rel_file("rel-fix").read_text())["serving"] == {"min_containers": 1}


def test_a_fix_for_no_open_alert_or_on_a_public_endpoint_is_refused_and_nothing_rolls(world):
    L = world["L"]
    with pytest.raises(SystemExit, match="not one"):
        L.swap("release-farfa-fsl-tier", "job", "tree", fix_alert="deadbeef")
    world["private"] = {"ok": False, "why": "acme used it"}
    with pytest.raises(SystemExit, match="private endpoint only"):
        L.swap("release-farfa-fsl-tier", "job", "tree", fix_alert=world["sha"])
    with pytest.raises(SystemExit, match="not both"):
        L.swap("release-farfa-fsl-tier", "job", "tree", refresh=True, fix_alert=world["sha"])
    assert not [r for r in world["recs"]() if r["kind"] == "fix"]
    assert [r["kind"] for r in world["recs"]() if r["kind"] == "swap_refused"] == ["swap_refused"] * 2
