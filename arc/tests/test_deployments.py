"""A model's deployments (arc/deployments.py): versions from the launch line's records, which one serves, the one a
rollback returns to, keys by id and name only, the price card, and the gateway meter's usage per key and day."""
from __future__ import annotations

import json

import pytest

from arc import deployments, ledger, stages_app


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.setattr(stages_app, "_homes", None)
    deployments._usage_cache.clear()
    return tmp_path


def _rec(home, line: str, **r):
    f = home / "runs" / line / "ledger" / "releases.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a") as fh:
        fh.write(json.dumps(r) + "\n")


def test_versions_current_rollback_keys_price_and_usage(home, monkeypatch):
    from infra.launcher import launch as Lv
    monkeypatch.setattr(Lv, "verdict", lambda model, setting=None: {"launchable": False, "swappable": True})
    L = "launch-x-1204"
    _rec(home, L, t="2026-12-04T04:00:00-08:00", kind="release_built", version="rel-a", setting="release", engine_commit="aaaa1111",
         launch_rule={"launchable": True, "why": "ok"})
    _rec(home, L, t="2026-12-04T04:05:00-08:00", kind="deploy_ready", version="rel-a", url="https://a")
    _rec(home, L, t="2026-12-04T04:06:00-08:00", kind="current", version="rel-a", url="https://stable")
    _rec(home, L, t="2026-12-04T04:30:00-08:00", kind="release_built", version="rel-b", setting="fast", engine_commit="bbbb2222",
         launch_rule={"launchable": True, "why": "ok"})
    _rec(home, L, t="2026-12-04T04:40:00-08:00", kind="current", version="rel-b", url="https://stable")
    _rec(home, L, t="2026-12-04T04:41:00-08:00", kind="release_stopped", version="rel-a")
    _rec(home, L, t="2026-12-04T05:00:00-08:00", kind="release_built", version="rel-c", setting="faster", engine_commit="cccc3333",
         launch_rule={"launchable": True, "why": "ok"})
    _rec(home, L, t="2026-12-04T05:10:00-08:00", kind="swap_failed", version="rel-c", previous="rel-b")
    _rec(home, L, t="2026-12-04T05:11:00-08:00", kind="key_added", key_id="k1", name="owner")
    _rec(home, L, t="2026-12-04T05:12:00-08:00", kind="key_revoked", key_id="k1")
    _rec(home, L, t="2026-12-04T05:13:00-08:00", kind="price_set", usd_per_1m_input=0.2, usd_per_1m_cached_input=0.05, usd_per_1m_output=0.8,
         set_by="owner", why="launch")
    from infra.launcher import launch as Lm
    monkeypatch.setattr(Lm, "usage_records", lambda: [{"t": "2026-12-04T05:20:00", "key_name": "owner", "prompt_tokens": 10, "output_tokens": 5},
                                                      {"t": "2026-12-04T05:21:00", "key_name": "owner", "prompt_tokens": 1, "cached_tokens": 4}])
    d = deployments.deployments("org/X")
    assert d["current"] == "rel-b" and d["rollback_to"] == "rel-a"
    st = {v["version"]: v["state"] for v in d["versions"]}
    assert st == {"rel-a": "stopped", "rel-b": "serving", "rel-c": "swap failed"}
    assert [v["version"] for v in d["versions"]] == ["rel-c", "rel-b", "rel-a"]   # newest first
    assert d["keys"][0]["id"] == "k1" and d["keys"][0]["revoked"] and "key" not in d["keys"][0]
    assert d["price"]["usd_per_1m_output"] == 0.8 and d["price"]["set_by"] == "owner"
    assert d["usage"]["rows"] == [{"key": "owner", "day": "2026-12-04", "requests": 2, "prompt_tokens": 11, "cached_tokens": 4, "output_tokens": 5}]


def test_an_unreadable_meter_is_said_with_its_error(home, monkeypatch):
    from infra.launcher import launch as Lm

    def boom():
        raise RuntimeError("no volume")
    monkeypatch.setattr(Lm, "usage_records", boom)
    u = deployments.usage()
    assert u["rows"] == [] and u["error"] == "RuntimeError: no volume"


@pytest.fixture
def line(home, monkeypatch):
    """The launch line with its Modal-backed parts replaced: records go to the test ledger, keys to a dict."""
    from arc import review
    from infra.launcher import launch as Lm
    monkeypatch.setattr(review, "operator_secret", lambda create=False: b"tok")
    monkeypatch.setattr(review, "owners", lambda: ["owner"])
    store: dict = {}
    monkeypatch.setattr(Lm, "keys_list", lambda: list(store.values()))
    monkeypatch.setattr(Lm, "keys_add", lambda name: store.setdefault(name, {"id": f"id-{name}", "name": name, "created": "now"}))
    monkeypatch.setattr(Lm, "key_of", lambda name: f"sk-arc-{name}")
    monkeypatch.setattr(Lm, "keys_revoke", lambda kid: any(v["id"] == kid for v in store.values()))
    monkeypatch.setattr(Lm, "price_set", lambda i, c, o, by, why: {"usd_per_1m_input": i, "usd_per_1m_cached_input": c, "usd_per_1m_output": o,
                                                                   "set_by": by, "why": why})
    monkeypatch.setattr(Lm, "verdict", lambda model, setting=None: {"launchable": False, "swappable": setting == "fast",
                                                                     "why": "below vLLM" if setting != "fast" else "16 users measured"})
    monkeypatch.setattr(Lm, "usage_records", lambda: [])
    return Lm


def test_writes_need_the_token_an_owner_and_a_reason(line):
    M = line.MODEL
    for tok, body, st in (("bad", {"by": "owner", "why": "w"}, 403), ("tok", {"by": "eve", "why": "w"}, 403), ("tok", {"by": "owner"}, 422)):
        with pytest.raises(deployments.Refused) as e:
            deployments.set_price(M, {**body, "input": 1, "cached": 0.5, "output": 2}, tok)
        assert e.value.status == st
    with pytest.raises(deployments.Refused) as e:
        deployments.set_price("org/Other", {"by": "owner", "why": "w", "input": 1, "cached": 1, "output": 1}, "tok")
    assert e.value.status == 409
    assert deployments.set_price(M, {"by": "owner", "why": "launch", "input": 0.2, "cached": 0.05, "output": 0.8}, "tok")["set_by"] == "owner"


def test_a_key_is_returned_once_and_a_name_in_use_is_refused(line):
    M, ok = line.MODEL, {"by": "owner", "why": "client"}
    k = deployments.add_key(M, {**ok, "name": "acme"}, "tok")
    assert k["key"] == "sk-arc-acme" and k["id"] == "id-acme"
    with pytest.raises(deployments.Refused) as e:   # never a way to read an existing key back (the owner's included)
        deployments.add_key(M, {**ok, "name": "acme"}, "tok")
    assert e.value.status == 409
    with pytest.raises(deployments.Refused):
        deployments.add_key(M, {**ok, "name": "Bad Name"}, "tok")
    assert deployments.revoke_key(M, "id-acme", ok, "tok") == {"id": "id-acme", "revoked": True}
    with pytest.raises(deployments.Refused) as e:
        deployments.revoke_key(M, "nope", ok, "tok")
    assert e.value.status == 404


def test_a_swap_is_a_request_the_launch_rule_can_refuse_and_a_rollback_needs_an_earlier_version(line, home):
    M, ok = line.MODEL, {"by": "owner", "why": "faster"}
    with pytest.raises(deployments.Refused) as e:
        deployments.request_swap(M, {**ok, "setting": "slow"}, "tok")
    assert e.value.status == 409 and "below vLLM" in e.value.why
    r = deployments.request_swap(M, {**ok, "setting": "fast"}, "tok")
    assert r["pending"] and r["requested"] == "swap_requested"
    d = deployments.deployments(M)
    assert d["requests"][0]["setting"] == "fast" and d["requests"][0]["pending"] and d["requests"][0]["by"] == "owner"
    with pytest.raises(deployments.Refused) as e:
        deployments.request_swap(M, ok, "tok", rollback=True)
    assert e.value.status == 409


def test_an_outcome_answers_the_request_it_names(line, home):
    M, ok = line.MODEL, {"by": "owner", "why": "faster"}
    a = deployments.request_swap(M, {**ok, "setting": "fast"}, "tok")["record"]
    deployments.request_swap(M, {**ok, "setting": "fast", "why": "again"}, "tok")
    line.record("request_taken", request=a, request_kind="swap_requested", by="owner")
    line.record("swap_failed", version="rel-z", request=a, summary="the smoke test failed")
    q = deployments.deployments(M)["requests"]
    assert [(x["record"] == a, x["pending"], x["outcome"]) for x in q] == [(False, True, None), (True, True, "failed")]
    assert q[1]["taken"] and q[1]["outcome_why"] == "the smoke test failed"
    line.record("request_done", request=a, swapped=False)
    q = deployments.deployments(M)["requests"]
    assert [(x["pending"], x["outcome"]) for x in q] == [(True, None), (False, "failed")]


def test_a_request_is_served_when_its_done_record_says_swapped(line, home):
    M = line.MODEL
    a = deployments.request_swap(M, {"by": "owner", "why": "faster", "setting": "fast"}, "tok")["record"]
    line.record("request_taken", request=a, request_kind="swap_requested", by="owner")
    line.record("current", version="rel-n", url="https://stable")   # roll_out's record: no request named
    assert deployments.deployments(M)["requests"][0]["pending"]
    line.record("request_done", request=a, swapped=True)
    q = deployments.deployments(M)["requests"][0]
    assert (q["pending"], q["outcome"]) == (False, "served")


def test_each_version_carries_the_launch_rule_as_it_judges_now(line, home, monkeypatch):
    """The lead, Dec 4: the serving release was built when one load was the rule; under the sweep rule it is not a
    launch candidate until every load holds, so the page reads launch.verdict now, never the build's record."""
    monkeypatch.setattr(line, "verdict", lambda model, setting=None: {"launchable": False, "swappable": True, "status": "measured at 16 users only; sweep running",
                                              "measured": [16], "missing": [1, 2, 4, 8, 32], "required": [1, 2, 4, 8, 16, 32],
                                              "loads": [{"users": 16, "ratio": 1.19, "ok": True, "ours": {}, "vllm": {}}]})
    _rec(home, "launch-inkling-2-mini-h200x1", t="2026-12-04T04:36:00-08:00", kind="release_built", version="rel-a", setting="fast",
         launch_rule={"launchable": True, "why": "gate passed, and 12,622.5 >= vLLM's"})
    _rec(home, "launch-inkling-2-mini-h200x1", t="2026-12-04T04:44:00-08:00", kind="current", version="rel-a")
    v = deployments.deployments(line.MODEL)["versions"][0]
    assert v["launch_rule"]["launchable"] is True   # what the build recorded
    assert v["verdict"]["launchable"] is False and v["verdict"]["swappable"] is True and v["verdict"]["missing"] == [1, 2, 4, 8, 32]
    assert v["verdict"]["loads"] == [{"users": 16, "ratio": 1.19, "ok": True}]


def test_key_limits_read_and_set_through_the_launch_code(line, home, monkeypatch):
    """Per-key limits (lane-launch-endpoint 6c9e7267: launch.keys_limits): read with each key, set by the owner with a
    reason; the launch code's ValueError is a 400 and an unknown key a 404; absent from older launch code, a 501."""
    M, ok = line.MODEL, {"by": "owner", "why": "a client's cap"}
    monkeypatch.delattr(line, "keys_limits", raising=False)
    with pytest.raises(deployments.Refused) as e:
        deployments.set_limits(M, "k1", {**ok, "limits": {"requests_per_minute": 60}}, "tok")
    assert e.value.status == 501
    store = {"k1": {}}

    def keys_limits(key, limits=None, by=None, why="", clear=False):
        if key not in store:
            raise SystemExit(f"no key {key}")
        if limits is None and not clear:
            return {"id": key, "name": "acme", "limits": store[key], "counts": {"day": {"tokens": 5}}}
        if any(v is not None and v < 0 for v in (limits or {}).values()):
            raise ValueError("a limit is never negative")
        store[key] = {} if clear else {**store[key], **{k: v for k, v in (limits or {}).items() if v is not None}}
        return {"id": key, "name": "acme", "limits": store[key]}
    monkeypatch.setattr(line, "keys_limits", keys_limits, raising=False)
    deployments._limits_cache.clear()
    assert deployments.set_limits(M, "k1", {**ok, "limits": {"requests_per_minute": 60}}, "tok")["limits"] == {"requests_per_minute": 60}
    assert deployments.key_limits("k1") == {"limits": {"requests_per_minute": 60}, "counts": {"day": {"tokens": 5}}, "error": None}
    for lim, st in (({"requests_per_minute": -1}, 400), ({"nonsense": 1}, 400)):
        with pytest.raises(deployments.Refused) as e:
            deployments.set_limits(M, "k1", {**ok, "limits": lim}, "tok")
        assert e.value.status == st
    with pytest.raises(deployments.Refused) as e:
        deployments.set_limits(M, "nope", {**ok, "limits": {"requests_per_minute": 1}}, "tok")
    assert e.value.status == 404
