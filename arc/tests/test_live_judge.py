"""The canary's judge (arc/live/drift.py, canary_window) on recorded live traffic, with planted faults.

The traffic is 40 minutes of one engine's real records (arc/tests/fixtures, numbers only). A split sends each session
to one side at random, as the front door does; a fault is then planted in the canary's half. The rates asserted here
were stated before any live run used this judge (docs/live_loop.md, "The canary's judge").
"""
from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from arc.live import drift

S = drift.Settings(window_s=180.0)
WINDOW = 12 * 60  # seconds of traffic per verdict: what this traffic's rate needs


@pytest.fixture(scope="module")
def traffic() -> list[dict]:
    d = json.loads(gzip.open(Path(__file__).parent / "fixtures" / "live_agent_2026_12_03.json.gz").read())
    out = []
    for i, (t, sid, first, n_in, n_out, ttft, itl, e2e, load) in enumerate(d["rows"]):
        out.append({"kind": "request", "v": 1, "settings_id": "x", "engine_commit": "c", "replica": 0,
                    "request_hash": f"s{sid}" if first else f"r{i}", "session_hash": f"s{sid}", "parent_hash": None,
                    "arrived_at": 1000.0 + t, "prompt_tokens": n_in, "output_tokens": n_out, "cached_tokens": 0,
                    "reused_prefix_tokens": 0, "prefix_blocks": [], "max_tokens": None, "finish_reason": "length",
                    "queue_s": 0.0, "ttft_s": ttft, "e2e_s": e2e, "in_flight_at_arrival": load,
                    "itl_ms": {"mean": itl, "p50": itl, "p90": itl, "max": itl} if itl else None})
    return out


def halves(recs, rng, share=0.5):
    side, a, b = {}, [], []
    for r in recs:
        (b if side.setdefault(r["session_hash"], rng.random() < share) else a).append(r)
    return a, b


def slower(ttft=1.0, itl=1.0):
    def plant(b, rng):
        return [{**r, "ttft_s": r["ttft_s"] * ttft,
                 "itl_ms": r["itl_ms"] and {k: v * itl for k, v in r["itl_ms"].items()}} for r in b]
    return plant


def failing(p):
    return lambda b, rng: [{**r, "finish_reason": "error"} if rng.random() < p else r for r in b]


def cut_short(b, rng):
    return [{**r, "output_tokens": max(1, r["output_tokens"] // 3)} for r in b]


def rates(traffic, plant=None, share=0.5, n=300) -> Counter:
    """Verdicts of `n` random splits, over the recording's windows in turn."""
    windows = [[r for r in traffic if 1000 + w * WINDOW <= r["arrived_at"] < 1000 + (w + 1) * WINDOW] for w in range(3)]
    c = Counter()
    for seed in range(n):
        rng = random.Random(seed)
        a, b = halves(windows[seed % 3], rng, share)
        v = drift.canary_window(a, plant(b, rng) if plant else b, S)
        c["worse" if v["regression"] or v["error_rate_higher"] else "no worse" if v["no_worse"] else "no verdict"] += 1
    return c


def test_the_same_engine_is_called_worse_at_most_4_times_in_300(traffic):
    c = rates(traffic)
    assert c["worse"] <= 4 and c["no worse"] >= 270, c


@pytest.mark.parametrize("what, plant", [("first token 25% slower", slower(ttft=1.25)), ("twice", slower(ttft=2.0)),
                                         ("tokens 10% slower", slower(itl=1.10)), ("tokens 25% slower", slower(itl=1.25)),
                                         ("3% errors", failing(0.03)), ("replies cut to a third", cut_short)])
def test_a_bad_release_is_never_promoted_more_than_1_time_in_100(traffic, what, plant):
    c = rates(traffic, plant)
    assert c["no worse"] <= 3 and c["worse"] >= 285, (what, c)


def test_one_percent_of_errors_is_mostly_seen(traffic):
    assert rates(traffic, failing(0.01))["worse"] >= 240


def test_a_much_faster_release_is_no_worse_however_little_load_it_then_has(traffic):
    """Seen live on 2026-12-03: a canary 9 times faster ran nearly idle, no load matched, and it was never judged."""
    def fast(b, rng):
        return [{**r, "in_flight_at_arrival": rng.randint(0, 3)} for r in slower(0.12, 0.15)(b, rng)]
    c = rates(traffic, fast)
    assert c["worse"] == 0 and c["no worse"] >= 285, c


def test_a_release_so_slow_that_it_queues_is_worse_whatever_its_load(traffic):
    def queued(b, rng):
        return [{**r, "in_flight_at_arrival": 30} for r in slower(12.0)(b, rng)]
    c = rates(traffic, queued)
    assert c["worse"] >= 285 and c["no worse"] == 0, c


def test_a_canary_that_gets_40_percent_of_the_sessions_is_not_taken_for_half(traffic):
    c = rates(traffic, share=0.4)
    assert c["no worse"] <= 15 and c["worse"] <= 4, c  # at most 1 in 20, as stated


def test_the_split_allows_for_chance_and_for_the_configured_share():
    assert drift.split(1194, 1109, 0.5)["fair"]  # 48%, as chance gives (the live case of 2026-12-03 was 93% of requests)
    assert drift.split(700, 300, 0.3)["fair"] and drift.split(700, 300, 0.5)["short"]
    assert drift.split(300, 700, 0.5)["long"]
    few = drift.split(100, 100, 0.5)
    assert not few["enough"] and not few["fair"] and few["need"] > 300
    # the two rates that were stated, from the exact distribution
    n = drift.split(1, 1, 0.5)["need"]
    cut = next(k for k in range(n) if drift.binom_cdf(k, n, 0.5) >= drift.SPLIT_ALPHA)  # the fewest that still pass
    assert drift.binom_cdf(cut - 1, n, 0.5) < drift.SPLIT_ALPHA
    assert 1 - drift.binom_cdf(cut - 1, n, 0.4) <= drift.SPLIT_MISS + 0.01


def test_a_smaller_share_is_the_lighter_load_and_promotes_nothing(traffic):
    a, b = halves(traffic, random.Random(1), 0.25)  # a quarter of the sessions needs more of them to be sure of
    v = drift.canary_window(a, b, S, share=0.25)
    assert v["trusted"] and not v["no_worse"] and not v["judged"] and "lighter load" in v["why"]
    v = drift.canary_window(a, slower(2.0)(b, None), S, share=0.25)  # slower at a lighter load is worse all the same
    assert v["regression"] and v["judged"]


def test_conversations_from_before_the_canary_are_left_out(traffic):
    """They stayed on the current engine by rule, not by chance."""
    a, b = halves(traffic[:4000], random.Random(2))
    old = [{**r, "session_hash": "before-" + r["session_hash"], "ttft_s": 60.0} for r in traffic[4000:4400]]
    assert drift.canary_window(a + old, b, S)["split"] == drift.canary_window(a, b, S)["split"]


def test_failed_replies_the_engine_never_saw_count_too(traffic):
    a, b = halves(traffic[:3000], random.Random(3))
    v = drift.canary_window(a, b, S, door={"current": (2, 1500), "canary": (60, 1500)})
    assert v["error_rate_higher"] and v["judged"] and "front door 60/1500" in v["why"]
    assert drift.canary_window(a, b, S, door={"current": (2, 1500), "canary": (3, 1500)})["no_worse"]


def test_nothing_is_judged_on_too_little_or_lost_traffic(traffic):
    a, b = halves(traffic[:400], random.Random(4))
    v = drift.canary_window(a, b, S)
    assert not v["judged"] and v["why"].startswith("collecting")
    v = drift.canary_window([], [], S)
    assert not v["judged"] and not v["no_worse"] and not v["regression"]
    a, b = halves(traffic[:4000], random.Random(5))
    v = drift.canary_window(a, b + [None] * len(b), S)
    assert not v["trusted"] and not v["no_worse"] and "losses" in v["why"]
    assert drift.canary_window(a, b, S, crashed=True)["no_worse"] is False
