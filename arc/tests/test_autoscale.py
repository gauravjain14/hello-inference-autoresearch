"""Replica autoscaling (infra/launcher/autoscale.py) on replayed load traces, before any GPU: capacity from the sweep,
scaling up and down with hysteresis and a cooldown, refused leases, drains counted as GPUs, never past max; and the
router's pick (least in flight, conversation affinity with a bound)."""
from __future__ import annotations

import pytest

from infra.launcher import autoscale as A

SWEEP = [{"conc": 1, "p90_ttft": 0.4}, {"conc": 2, "p90_ttft": 0.5}, {"conc": 4, "p90_ttft": 0.8},
         {"conc": 8, "p90_ttft": 1.4}, {"conc": 16, "p90_ttft": 2.6}, {"conc": 32, "p90_ttft": 6.9}]


def test_capacity_is_the_largest_measured_load_under_the_target_and_never_extrapolated():
    assert A.capacity(SWEEP, 3.0)["users"] == 16 and A.capacity(SWEEP, 1.5)["users"] == 8
    assert A.capacity(SWEEP, 100.0)["users"] == 32  # the sweep's largest load, not beyond
    low = A.capacity(SWEEP, 0.1)
    assert low["users"] == 1 and low["met"] is False and "no measured load" in low["why"]


def pol(**kw):
    return A.Policy(**{"min_replicas": 1, "max_replicas": 3, "capacity": 16, "up_after_s": 120, "down_after_s": 900,
                       "cooldown_s": 600, **kw})


def ramp():  # 4 in flight, then 30 from t=600 for 40 minutes, then 5
    return [(0, 4), (600, 30), (3000, 5), (6000, 5)]


def test_a_sustained_ramp_scales_up_after_its_hold_then_again_after_the_cooldown_and_never_past_max():
    r = A.replay(ramp(), pol(), cold_start_s=240)
    ups = [t for t, a in r["actions"] if a == "up"]
    assert ups[0] == 720  # 30 > 0.85 x 16 from 600, held 120 s
    assert len(ups) == 2 and ups[1] - ups[0] >= 600  # 30 / 2 = 15 > 13.6 still: again, after the cooldown
    serving = {x["t"]: x["serving"] for x in r["timeline"]}
    assert serving[720 + 210] == 1 and serving[720 + 240] == 2  # the cold start before it serves
    assert r["max_gpus"] <= 3


def test_load_that_crosses_the_line_back_and_forth_does_not_flap():
    trace = [(t, 15 if (t // 60) % 2 else 12) for t in range(0, 3600, 60)]  # above 13.6 for 60 s at a time
    r = A.replay(trace, pol(), cold_start_s=240)
    assert r["actions"] == []
    band = [(t, 10) for t in range(0, 3600, 60)]  # between low and high with 2 replicas: nothing either way
    r2 = A.replay(band, pol(min_replicas=2), cold_start_s=240)
    assert r2["actions"] == []


def test_scale_down_waits_for_the_low_load_to_hold_and_the_drain_holds_its_gpu_until_done():
    r = A.replay(ramp(), pol(), cold_start_s=240)
    downs = [t for t, a in r["actions"] if a == "down"]
    assert downs and downs[0] >= 3000 + 900  # 5 fits in one replica fewer, held 15 minutes
    after = next(x for x in r["timeline"] if x["t"] == downs[0])
    assert after["draining"] == 1 and after["gpus"] == after["serving"] + after["draining"]
    final = r["timeline"][-1]
    assert final["serving"] >= 1 and final["serving"] <= 2


def test_a_refused_lease_is_recorded_and_retried_only_after_the_cooldown():
    r = A.replay([(0, 30), (3600, 30)], pol(max_replicas=2), cold_start_s=240, lease_ok=lambda t: t >= 1500)
    assert r["refused"][0] == 120 and all(b - a >= 600 for a, b in zip(r["refused"], r["refused"][1:]))
    assert [t for t, a in r["actions"] if a == "up"] and r["max_gpus"] <= 2


def test_min_replicas_is_kept_and_the_policy_is_checked():
    r = A.replay([(0, 0), (7200, 0)], pol(min_replicas=2), cold_start_s=240)
    assert all(x["serving"] >= 2 for x in r["timeline"]) and r["actions"] == []
    for bad in ({"low": 0.9, "high": 0.8}, {"min_replicas": 3, "max_replicas": 2}, {"capacity": 0}):
        with pytest.raises(ValueError):
            pol(**bad)


def test_the_router_keeps_a_conversation_on_its_replica_until_it_is_too_busy():
    reps = ["r0", "r1", "r2"]
    conv = A.conversation_key({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]})
    home = A.pick(reps, {}, conv)
    assert all(A.pick(reps, {r: 1 for r in reps}, conv) == home for _ in range(5))  # the same replica each turn
    busy = {r: 0 for r in reps}
    busy[home] = 9
    assert A.pick(reps, busy, conv) != home  # over the bound: the least loaded takes it
    assert A.pick(reps, {"r0": 3, "r1": 1, "r2": 2}, None) == "r1"  # no conversation: least in flight
    spread = {A.pick(reps, {}, f"user:{i}") for i in range(60)}
    assert spread == set(reps)  # conversations spread over every replica


def test_a_conversation_key_prefers_the_client_s_own_key():
    b = {"prompt_cache_key": "c1", "user": "u", "messages": [{"role": "user", "content": "x"}]}
    assert A.conversation_key(b) == "prompt_cache_key:c1"
    assert A.conversation_key({"user": "u"}) == "user:u"
    assert A.conversation_key({}, {"X-Session-Id": "s9"}) == "session:s9"
    two = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]
    assert A.conversation_key({"messages": two}) == A.conversation_key({"messages": two + [{"role": "user",
                                                                                            "content": "later"}]})
    assert A.conversation_key({}) is None
