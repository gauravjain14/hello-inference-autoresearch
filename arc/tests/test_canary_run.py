"""launch.canary(): refused for a private endpoint or without a spare GPU; else the canary's app, its share by steps,
the comparison each poll, and a promotion (the canary app stopped first, then the stable app rolled out on the canary's
GPU) or a rollback (the share to 0, then the canary app stopped). Modal, leases and the meter are stood in for."""
from __future__ import annotations

import contextlib
import json
import random
import time

import pytest

from infra.launcher import canary as C

POLICY = {**C.POLICY, "min_requests": 50, "min_keys": 10, "min_window_s": 600}


def meter_rows(n, release, since, seed, ttft=0.03, empty=0.0, keys=30):
    rnd = random.Random(seed)
    t = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(since + 1))
    return [{"t": t, "key_name": f"c{i % keys}", "key_id": f"k{i % keys}", "release": release, "status": 200,
             "first_token_s": max(0.001, rnd.gauss(ttft, ttft * 0.1)), "itl_p50_s": max(1e-4, rnd.gauss(0.008, 0.0008)),
             "empty_answer": rnd.random() < empty, "finish_reason": "stop",
             "output_tokens": max(1, int(rnd.gauss(300, 60)))} for i in range(n)]


@pytest.fixture
def world(monkeypatch, tmp_path):
    from arc import gpu_lease as GL, ledger
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append(launch.LINE, "releases", {"kind": "current", "version": "rel-cur", "url": "https://s",
                                            "app": launch.stable_app(), "rolled_out": True})
    rel = {"version": "rel-can", "launchable": False, "engine_tree": str(tmp_path), "setting": "s",
           "launch_rule": {"swappable": True, "launchable": False, "status": "measured at 16 users only",
                           "loads": [], "why": "w"},
           "deploys_from": {"suite": {"ok": True}}, "engine_commit": "e", "launcher_commit": "l",
           "checkpoint_revision": "r", "source": "s", "price": {}}
    monkeypatch.setattr(launch, "build", lambda *a, **k: dict(rel))
    clock = {"t": time.time()}
    w = {"rel": rel, "clock": clock, "events": [], "conf": [], "public": ["acme"], "lease_ok": True, "bad": None}

    @contextlib.contextmanager
    def lease(*a, **k):
        if not w["lease_ok"]:
            raise TimeoutError("no GPU")
        w["events"].append("lease")
        yield "L-can"
        w["events"].append("lease_released")
    monkeypatch.setattr(GL, "gpu_lease", lease)
    monkeypatch.setattr(launch, "public_keys", lambda hours=24.0: w["public"])
    monkeypatch.setattr(launch, "deploy_canary", lambda v: w["events"].append(("deploy_canary", v)) or
                        {"ok": True, "url": "https://can", "app": "arc-rel-can"})
    monkeypatch.setattr(launch, "_canary_key", lambda: "sk-canary")
    monkeypatch.setattr(launch, "set_canary", lambda c, model=None: w["conf"].append(c) or
                        w["events"].append(("share", None if c is None else c["share"])))

    def usage():
        step_since = clock["t"] - 900
        rows = meter_rows(200, "rel-cur", step_since, 1)
        bad = w["bad"]
        rows += meter_rows(120, "rel-can", step_since, 2, ttft=0.03 * (1.4 if bad == "slow" else 1.0),
                           empty=0.3 if bad == "empty" else 0.0)
        rows += [{**r, "key_name": "canary"} for r in rows[:30]]  # the canary door's own records: left out
        return rows
    monkeypatch.setattr(launch, "usage_records", usage)
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: w["events"].append(("stop", argv[-1])))
    monkeypatch.setattr(launch, "roll_out", lambda v, model=None, lease_held=False: w["events"].append(
        ("roll_out", v, lease_held)) or {"ok": True, "url": "https://s", "app": launch.stable_app()})
    monkeypatch.setattr(launch, "mark", lambda *a, **k: w["events"].append("mark"))
    monkeypatch.setattr(launch, "endpoint_record", lambda *a, **k: w["events"].append("endpoint"))

    def sleep(s):
        clock["t"] += max(s, 900)  # every poll: a step's window of traffic
    w["run"] = lambda: launch.canary("s", tmp_path / "job.json", tmp_path, policy=POLICY, poll_s=60,
                                     clock=lambda: clock["t"], sleep=sleep)
    w["kinds"] = lambda: [r["kind"] for r in ledger.read(launch.LINE, "releases")]
    return w


def test_a_canary_is_refused_while_the_endpoint_is_private_and_nothing_is_deployed(world):
    world["public"] = []
    out = world["run"]()
    assert out["canary"] is False and "private" in out["why"] and world["events"] == []
    assert world["kinds"]()[-1] == "canary_refused"


def test_a_canary_is_refused_without_a_spare_gpu(world):
    world["lease_ok"] = False
    out = world["run"]()
    assert out["canary"] is False and "spare GPU" in out["why"] and world["kinds"]()[-1] == "canary_refused"


def test_a_canary_like_the_current_release_steps_up_and_is_promoted_on_the_canary_s_gpu(world):
    out = world["run"]()
    assert out["promoted"] is True
    ev = world["events"]
    shares = [e[1] for e in ev if isinstance(e, tuple) and e[0] == "share"]
    assert shares == [0.05, 0.25, 0.5, None]  # each step, then no new request to the canary
    i_stop = ev.index(("stop", "arc-rel-can"))
    i_roll = ev.index(("roll_out", "rel-can", True))  # on the lease it holds: the canary's GPU
    assert ev.index(("share", None)) < i_stop < i_roll < ev.index("lease_released")
    kinds = world["kinds"]()
    assert kinds[kinds.index("canary_started"):] .count("canary_step") >= 3 and kinds[-1] == "canary_promoted"
    assert world["conf"][0]["token"] == "sk-canary" and world["conf"][0]["url"] == "https://can"


@pytest.mark.parametrize("bad, metric", [("slow", "ttft"), ("empty", "empty_answers")])
def test_a_worse_canary_is_rolled_back_and_the_current_release_keeps_every_key(world, bad, metric):
    world["bad"] = bad
    out = world["run"]()
    assert out["promoted"] is False and metric in out["regressions"]
    ev = world["events"]
    assert not any(isinstance(e, tuple) and e[0] == "roll_out" for e in ev)
    assert ev.index(("share", None)) < ev.index(("stop", "arc-rel-can")) < ev.index("lease_released")
    from infra.launcher import launch
    assert world["kinds"]()[-1] == "canary_rolled_back" and launch.current()["version"] == "rel-cur"
