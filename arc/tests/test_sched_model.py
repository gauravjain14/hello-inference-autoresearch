"""The sched lane's model: v1's step table (arc/sched_v1.py), the closed-loop simulation (arc/sched_sim.py) and the
measured-load reading (arc/sched_load.py)."""
from __future__ import annotations

import json

import pytest

from arc import sched_load, sched_sim, sched_v1
from arc.sched_sim import Kv, Policy

DEC = (7.7, 0.64, 2.5e-5)  # t0, per user, per context token
PRE = (9.6, 0.044, 1.3e-6)  # f0, per token, per token x depth


def _dec(users, ctx):
    return DEC[0] + DEC[1] * users + DEC[2] * users * ctx


def _pre(tokens, depth):
    return PRE[0] + tokens * (PRE[1] + PRE[2] * (depth + tokens / 2))


def _rec(path, sid, kind, batch, prompt, windows, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenario": {"id": sid, "kind": kind, "batch": batch, "prompt_tokens": prompt, "chunk": 8192},
                                "windows": windows, **extra}))


@pytest.fixture
def v1(tmp_path):
    for sid, users, ctx in (("D1", 1, 512), ("D2", 1, 100_000), ("D3-16", 16, 512), ("D3", 32, 512)):
        _rec(tmp_path / "A" / f"{sid}.json", sid, "decode", users, ctx, [{"step_ms": [_dec(users, ctx)] * 5}])
    _rec(tmp_path / "A" / "D4.json", "D4", "decode", 32, 100_000, [{"step_ms": [_dec(19, 100_000)] * 5}],
         batch_on_this_replica={"asked": 32, "ran": 19, "why": "the free cache (2545 parents) holds 19 of 32 requests of "
                                                                 "102048 tokens (4103 parents needed)"})
    _rec(tmp_path / "D-nsys" / "D1.json", "D1", "decode", 1, 512, [{"what": "decode"}])  # a tool's window: not timed
    _rec(tmp_path / "B" / "P1.json", "P1", "prefill", 1, 512, [{"step_ms": [_pre(512, 0)], "step_index": 0}])
    _rec(tmp_path / "B" / "P2.json", "P2", "prefill", 1, 100_000,
         [{"step_ms": [_pre(8192, 8192 * i)], "step_index": i} for i in (2, 6, 10)])
    _rec(tmp_path / "C" / "M1.json", "M1", "mixed", 4, 100_000,
         [{"step_ms": [900.0] * 12, "steps": 12, "counters": {"forward_execution_seconds:prefill": 10.9,
                                                              "forward_execution_seconds:decode": 0.0, "spec_verify_rows": 0}}])
    return sched_v1.step_table(tmp_path)


def test_the_step_table_fits_v1s_records_and_reads_the_pool_and_the_mixed_fact(v1):
    d, p = v1["decode"], v1["prefill"]
    assert (d["t0_ms"], d["t1_ms_per_user"], d["t2_ms_per_token"] * 1e5) == pytest.approx((DEC[0], DEC[1], DEC[2] * 1e5), rel=1e-6)
    assert (p["f0_ms"], p["k0_ms_per_token"], p["k1_ms_per_token_depth"] * 1e6) == pytest.approx((PRE[0], PRE[1], PRE[2] * 1e6), rel=1e-6)
    assert max(abs(r["off_pct"]) for r in d["rows"] + p["rows"]) < 0.1
    assert {r["id"] for r in d["rows"]} == {"D1", "D2", "D3-16", "D3", "D4"}  # D4 at the 19 users that ran
    assert v1["pool"]["tokens"] == round(2545 * 32 * 102048 / 4103)
    assert v1["mixed"]["replies_progress"] is False and v1["mixed"]["prefill_s"] == 10.9


def _m1(table, policy):
    wl = [[{"isl": 512, "osl": 2000, "gap_s": 0.0}] for _ in range(4)] + [[{"isl": 100_000, "osl": 2, "gap_s": 0.5}]]
    s = sched_sim.Sim(table, wl, policy, Kv(), users=5, acceptance=2.0, warmup_per_lane=0, duration_s=100)
    while s.step() and s.t < 60:
        pass
    replies = [r for r in s.done if r.isl == 512][:4]
    big = next(r for r in s.done if r.isl == 100_000)
    return replies, big


def test_prefill_first_stops_every_reply_for_the_whole_read_and_policies_only_move_it(v1):
    replies, big = _m1(v1, Policy("prefill_first"))
    read = big.first_token - big.sent
    assert read == pytest.approx(sum(_pre(min(8192, 100_000 - x), x) for x in range(0, 100_000, 8192)) / 1000, rel=0.02)
    assert all(sum(r.stall.values()) == pytest.approx(read, rel=0.02) for r in replies)  # M1: no reply token in the read
    itl = sum((r.end - r.first_token) / (r.osl - 1) for r in replies) / 4
    for pol in (Policy("turns", k=4), Policy("mixed", budget=2048)):
        rs, b = _m1(v1, pol)
        assert b.first_token - b.sent > read  # the prompt waits longer ...
        assert sum((r.end - r.first_token) / (r.osl - 1) for r in rs) / 4 == pytest.approx(itl, rel=0.1)  # ... mean ITL hardly moves


def _cyclic(lanes, turns=40, size=100_000, new=500):
    """`lanes` conversations that each grow by `new` tokens a turn, with a short gap: every lane's prefix is needed again
    soon after its last turn, the access pattern LRU serves worst once they don't all fit."""
    return [[{"isl": size + i * (new + 50), "osl": 50, "gap_s": 1.0} for i in range(turns)] for _ in range(lanes)]


def test_a_pool_that_holds_fewer_live_conversations_than_the_load_has_loses_the_prefix_cache_and_a_host_tier_keeps_it(v1):
    wl = _cyclic(8)
    run = lambda kv: sched_sim.run(v1, wl, Policy("prefill_first"), kv, users=8, acceptance=2.0, warmup_per_lane=2,
                                   duration_s=600)
    fits, short, host = run(Kv(pool_tokens=2_000_000)), run(Kv(pool_tokens=600_000)), \
        run(Kv(pool_tokens=600_000, host_tokens=2_000_000, host_gbs=50))
    assert fits["cache_hit_rate"] > 0.95 and (fits["stall_share"] or {}).get("reread", 0) < 0.05
    assert short["cache_hit_rate"] < 0.8 and short["stall_share"]["reread"] > 0.8 and short["p90_ttft_s"] > 5 * fits["p90_ttft_s"]
    assert host["cache_hit_rate"] + host["host_hit_rate"] > 0.95 and host["p90_ttft_s"] < short["p90_ttft_s"] / 3


def _export(path, rows):
    lines = []
    for conv, turn, isl, osl, start, ttft, end, phase in rows:
        lines.append(json.dumps({"metadata": {"conversation_id": conv, "turn_index": turn, "request_start_ns": int(start * 1e9),
                                              "request_end_ns": int(end * 1e9), "benchmark_phase": phase},
                                 "metrics": {"input_sequence_length": {"value": isl}, "output_sequence_length": {"value": osl},
                                             "time_to_first_token": {"value": ttft * 1000}}}))
    path.write_text("\n".join(lines) + "\n")


def test_a_measured_load_splits_reads_into_first_new_and_reread_and_charges_reply_overlap_to_them(tmp_path):
    _export(tmp_path / "profile_export.jsonl", [
        ("a", 0, 10_000, 100, 0.0, 1.0, 20.0, "profiling"),     # first turn: reads 10k in 1 s (10k tok/s)
        ("b", 0, 10_000, 100, 2.0, 1.0, 30.0, "profiling"),     # first turn
        ("a", 1, 10_600, 100, 21.0, 0.1, 25.0, "profiling"),    # 500 new tokens in 0.1 s: new
        ("b", 1, 10_600, 100, 31.0, 1.2, 40.0, "profiling"),    # 500 new tokens but 1.2 s: the cache lost b's prompt
    ])
    out = sched_load.analyse(tmp_path)
    assert out["kinds"] == {"first": 2, "new": 1, "reread": 1} and out["first_turn_read_rate_tok_s"] == 10_000
    # b's first read (2-3 s) overlaps a's reply (1-20 s); b's re-read (31-32.2 s) overlaps nothing measured as a reply
    assert out["stalls"]["overlap_s"]["first"] == pytest.approx(1.0) and out["stalls"]["overlap_s"]["reread"] == 0.0


def test_extra_reread_time_splits_into_more_tokens_and_slower_reads():
    ours = {"reread_tokens": 3_000_000, "reread_read_s": 600.0, "cache_hit_rate_server": 0.6}
    ref = {"reread_tokens": 2_000_000, "reread_read_s": 200.0, "cache_hit_rate_server": 0.7}
    c = sched_load.compare(ours, ref)["split"]
    # ref reads at 0.1 ms a token, ours at 0.2: 1M more tokens cost 100 s at ref's rate, ours 3M cost 300 s more at ours
    assert c["extra_reread_s"] == 400.0 and c["from_more_tokens_s"] == 100.0 and c["from_slower_reads_s"] == 300.0
    assert c["share_from_slower_reads"] == 0.75
