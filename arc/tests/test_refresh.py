"""A launcher-only refresh of the release now serving (launch.swap refresh=True): the same setting, engine, config,
measured job and identity record; only while the endpoint is private; recorded as kind refresh with today's launch-rule
verdict as it is (a failing one stays failing) and the release's open quality alerts; never a candidate, no claim."""
from __future__ import annotations

import contextlib
import json

import pytest

LOSING = {"launchable": False, "swappable": False, "status": "not a launch candidate: 0.814x at 1 user",
          "why": "13,337.8 total tokens/s per GPU is 18.6% short of vLLM's 16,392.3 at 1 user (0.814x)",
          "loads": [{"users": 1, "ratio": 0.814, "ok": False, "ours": {"tok_s_per_gpu": 13337.8, "record": "r52"},
                     "vllm": {"tok_s_per_gpu": 16392.3, "record": "r92"}}], "missing": [32]}
SAME = {"setting": "release-farfa-fsl-tier", "engine_commit": "698d541a" + "0" * 32, "measured_engine_commit": "284bcaba",
        "measured_config": {"env": {"RESIN_RETRACT_RESTORE": "1"}}, "measured_job": "record 30",
        "identity": {"commit": "698d541a" + "0" * 32, "base_commit": "284bcaba"}}


def test_a_refresh_is_refused_for_any_change_but_the_launcher_and_for_a_public_endpoint():
    from infra.launcher import launch as L
    cur = {**SAME, "launcher_commit": "old"}
    ok = {"ok": True, "why": ""}
    assert L.refresh_refusal({**SAME, "launcher_commit": "new"}, cur, ok) is None
    for k, v in (("setting", "release-farfa-fsl"), ("engine_commit", "f" * 40), ("measured_config", {}),
                 ("measured_job", "record 31")):
        assert k in L.refresh_refusal({**SAME, k: v}, cur, ok)
    assert "identity" in L.refresh_refusal({**SAME, "identity": {"commit": "e" * 40}}, cur, ok)
    assert "private endpoint only" in L.refresh_refusal(SAME, cur, {"ok": False, "why": "keys other than owner"})
    assert "no release serves" in L.refresh_refusal(SAME, None, ok)


@pytest.fixture
def world(monkeypatch, tmp_path):
    from arc import gpu_lease as GL, ledger
    from infra.launcher import launch as L
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    stable = L.stable_app()
    ledger.append(L.LINE, "releases", {"kind": "current", "version": "rel-old", "url": "https://s", "app": stable,
                                       "rolled_out": True})
    ledger.append(L.LINE, "alerts", {"kind": "quality_alert", "scope": "release:rel-old", "level": "warning",
                                     "title": "Open correctness finding: decode disagrees with prefill"})
    cur = {**SAME, "version": "rel-old", "launcher_commit": "old", "serving": {"min_containers": 1, "max_containers": 1}}
    f = L.rel_file("rel-old")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cur))
    new = {**SAME, "version": "rel-new", "launcher_commit": "new", "launchable": False, "launch_rule": LOSING,
           "serving": {"min_containers": 0, "scaledown_s": 120}, "engine_tree": str(tmp_path), "checkpoint_revision": "r",
           "source": "s", "price": {}, "deploys_from": {"suite": {"ok": True}}}
    monkeypatch.setattr(L, "build", lambda *a, **k: dict(new))
    w = {"private": {"ok": True, "why": ""}, "marks": []}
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
    w["kinds"] = lambda: [r for r in ledger.read(L.LINE, "releases")]
    w["L"] = L
    return w


def test_a_refresh_rolls_the_same_release_with_the_new_launcher_and_records_the_failing_verdict(world):
    L = world["L"]
    out = L.swap("release-farfa-fsl-tier", "job", "tree", refresh=True)
    assert out["swapped"]
    recs = world["kinds"]()
    started = next(r for r in recs if r["kind"] == "refresh_started")
    done = next(r for r in recs if r["kind"] == "refresh")
    assert done["previous"] == "rel-old" and done["version"] == "rel-new" and done["launcher_commit"] == "new"
    assert done["launch_rule"]["swappable"] is False and "0.814x" in done["launch_rule"]["why"]  # attached as it is
    assert done["quality_alerts"][0]["title"].startswith("Open correctness finding")
    assert started["quality_alerts"] == done["quality_alerts"] and len(done["quality_alerts"][0]["sha"]) == 12
    assert world["marks"] == [("rel-new", False, None)]  # never a candidate, no claim
    rel = json.loads(L.rel_file("rel-new").read_text())
    assert rel["serving"] == {"min_containers": 1, "max_containers": 1} and rel["refresh_of"] == "rel-old"


def test_the_same_release_without_refresh_is_refused_by_the_rule_and_a_public_endpoint_refuses_a_refresh(world):
    L = world["L"]
    with pytest.raises(SystemExit, match="refused"):
        L.swap("release-farfa-fsl-tier", "job", "tree")
    world["private"] = {"ok": False, "why": "keys other than owner and smoke were used in the last 1 h: ['acme']"}
    with pytest.raises(SystemExit, match="private endpoint only"):
        L.swap("release-farfa-fsl-tier", "job", "tree", refresh=True)
    assert not [r for r in world["kinds"]() if r["kind"] == "refresh"]
