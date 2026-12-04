"""EASY backfill in the GPU lease queue (arc/gpu_lease.py backfill): a want with max_s may take free GPUs that a large
want reserves when it ends before that want's earliest start; a backfilled lease is stopped at its max_s.

The replay is the queue of 2026-12-04 07:20-07:37 (state/gpu_leases.jsonl): DeepSeek's 4-GPU launch want reserved the
3 free GPUs from 07:22 until the fixed-benchmark c8 load ended at 07:37:39, while 15-minute acceptance checks waited.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_lease_backfill.py
"""
from __future__ import annotations

import os
import threading
import time

import pytest

from arc import gpu_lease as G

ME = os.getpid()
DAY = "2026-12-04T"


def at(hms: str) -> str:
    return DAY + hms


def ts(hms: str) -> float:
    return time.mktime(time.strptime(at(hms), "%Y-%m-%dT%H:%M:%S"))


def replay(checks: list[tuple[str, str, float | None]]) -> list[dict]:
    """The log as it stood: three earlier fixed-benchmark loads of the same kind (75 min each: the measured end of the c8
    load still running), the c8 load from 06:23:04, two c32 loads and two 1-GPU jobs from 07:20, a third 1-GPU job,
    DeepSeek's 4-GPU want at 07:20:32, and the checks (id, want time, max_s) behind it. Cap 8: 3 free."""
    fb = "lane-bench-fixed-inkling-2-mini-resin-release-farfa-fsl-tier"
    lines = []
    for i, (a, b) in enumerate((("01:00:00", "02:15:00"), ("02:20:00", "03:35:00"), ("03:40:00", "04:55:00"))):
        lines += [{"op": "acquire", "id": f"old{i}", "gpus": 1, "label": f"{fb}-c{2 ** i}", "pid": 1, "t": at(a)},
                  {"op": "release", "id": f"old{i}", "t": at(b)}]
    lines += [
        {"op": "acquire", "id": "5f86a6410f65", "gpus": 1, "label": f"{fb}-c8", "pid": ME, "t": at("06:23:04")},
        {"op": "acquire", "id": "bd05058e1ee1", "gpus": 1, "label": "lane-bench-fixed-inkling-2-mini-vllm-c32-baseline",
         "pid": ME, "t": at("07:20:36")},
        {"op": "acquire", "id": "788e34648290", "gpus": 1, "label": f"{fb}-c32", "pid": ME, "t": at("07:20:36")},
        {"op": "acquire", "id": "x1", "gpus": 1, "label": "lane-bench-inkling-decode-fuse", "pid": ME, "t": at("07:21:00")},
        {"op": "acquire", "id": "x2", "gpus": 1, "label": "lane-x-other", "pid": ME, "t": at("07:21:00")},
        {"op": "want", "id": "ddc8d38c55ee", "gpus": 4, "label": "run-deepseek-v4-1-flash-h200x4-1204-060603-v0-c16",
         "pid": ME, "priority": "launch", "t": at("07:20:32")},
    ]
    for cid, when, max_s in checks:
        lines.append({"op": "want", "id": cid, "gpus": 1, "label": f"lane-bench-accept-ours-consistency-{cid}", "pid": ME,
                      "priority": "launch", "t": at(when), **({"max_s": max_s, "stoppable": True} if max_s else {})})
    return lines


def me(cid: str, max_s: float | None, stoppable: bool = True) -> dict:
    return {"id": cid, "gpus": 1, "class": "launch", "place": None, "max_s": max_s, "stoppable": stoppable}


def test_the_0720_queue_replayed_short_checks_backfill_and_deepseek_starts_no_later():
    checks = [("a", "07:22:25", 900.0), ("b", "07:22:32", 900.0), ("c", "07:22:40", None)]
    lines = replay(checks)
    now = ts("07:23:00")
    dsk = next(w for w in G.queue(lines, now) if w["id"] == "ddc8d38c55ee")
    start, how = G.earliest_start(lines, dsk, 8, now)
    assert start == pytest.approx(ts("06:23:04") + 75 * 60) and "measured" in how  # the c8 load's measured end, 07:38:04
    ok, why = G.decide(lines, me("a", 900.0), 8, now)
    assert ok and why["backfill"]["behind_label"].startswith("run-deepseek") and why["backfill"]["ends_by"] <= start
    ok_c, why_c = G.decide(lines, me("c", None), 8, now)  # no max_s: it waits, as before
    assert not ok_c and "reserves the free GPUs" in why_c["why"] + str(why_c["blocking"])
    ok_s, why_s = G.decide(lines, me("a", 900.0, stoppable=False), 8, now)  # max_s, but no way to stop it: waits
    assert not ok_s and "on_overrun" in str(why_s["blocking"])
    # a and b take two of the three free GPUs; DeepSeek's earliest start does not move
    lines += [{"op": "acquire", "id": cid, "gpus": 1, "label": f"lane-bench-accept-ours-consistency-{cid}", "pid": ME,
               "max_s": 900.0, "t": at("07:23:00"), "decision": {"backfill": {"ok": True}}} for cid in ("a", "b")]
    dsk = next(w for w in G.queue(lines, now) if w["id"] == "ddc8d38c55ee")
    assert G.earliest_start(lines, dsk, 8, now)[0] == pytest.approx(start)


def test_a_check_that_would_end_after_the_large_wants_start_waits():
    lines = replay([("d", "07:25:23", 900.0), ("e", "07:25:25", 600.0)])
    now = ts("07:25:30")
    assert not G.decide(lines, me("d", 900.0), 8, now)[0]  # 07:25:30 + 15 min = 07:40:30 > 07:38:04
    ok, why = G.decide(lines, me("e", 600.0), 8, now)  # 07:35:30 <= 07:38:04: but d is ahead and waits ...
    assert ok and why["backfill"]["max_s"] == 600.0  # ... d cannot use the GPUs, so it does not block e
    assert any("cannot backfill" in a["why"] for a in why["ahead"])  # and takes none of the free GPUs from e's count


def test_no_backfill_when_the_large_wants_start_is_not_known():
    lines = [l for l in replay([("a", "07:22:25", 900.0)]) if not str(l.get("id")).startswith("old")]  # no history
    now = ts("07:23:00")
    ok, why = G.decide(lines, me("a", 900.0), 8, now)
    assert not ok and "not known" in str(why["blocking"])


def test_a_backfilled_lease_is_stopped_at_its_max_s(tmp_path, monkeypatch):
    """Cap 2: a holder declares an hour; a 2-GPU launch want reserves the free GPU; a 1-GPU want with max_s 0.5 s
    backfills, is told to stop at 0.5 s (an `overrun` line), and the large want is not delayed past it."""
    log = tmp_path / "gpu_leases.jsonl"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log.write_text("\n".join(__import__("json").dumps(r) for r in (
        {"op": "acquire", "id": "h", "gpus": 1, "label": "lane-holder", "pid": ME, "max_s": 3600.0, "t": stamp},
        {"op": "want", "id": "big", "gpus": 2, "label": "run-big", "pid": ME, "priority": "launch", "t": stamp},
    )) + "\n")
    monkeypatch.setattr(G, "LOG", log)
    monkeypatch.setattr(G, "cap", lambda: 2)
    stopped = threading.Event()
    with G.gpu_lease(1, "lane-check", poll_s=0.1, wait_s=5, max_s=0.5, priority="launch", on_overrun=stopped.set) as lid:
        assert stopped.wait(5)
    recs = G.parse(log.read_text())
    acq = next(r for r in recs if r["op"] == "acquire" and r["id"] == lid)
    assert acq["max_s"] == 0.5 and acq["decision"]["backfill"]["behind_label"] == "run-big"
    assert any(r["op"] == "overrun" and r["id"] == lid for r in recs)


def test_max_s_comes_from_the_environment_and_an_overrun_is_recorded_but_stops_nothing(tmp_path, monkeypatch):
    """No backfill (nothing reserved): past max_s the lease only gets its `overrun` line; no stop, no interrupt."""
    log = tmp_path / "gpu_leases.jsonl"
    log.write_text("")
    monkeypatch.setattr(G, "LOG", log)
    monkeypatch.setattr(G, "cap", lambda: 1)
    monkeypatch.setenv("ARC_LEASE_MAX_S", "0.3")
    stopped = []
    with G.gpu_lease(1, "lane-x", poll_s=0.1, on_overrun=lambda: stopped.append(1)):
        time.sleep(0.8)
    recs = G.parse(log.read_text())
    w = next(r for r in recs if r["op"] == "want")
    assert w["max_s"] == 0.3 and w["stoppable"] is True
    o = next(r for r in recs if r["op"] == "overrun")
    assert o["stopping"] is False and not stopped


def test_stems_group_one_kind_of_job():
    assert G.stem("lane-bench-fixed-inkling-2-mini-resin-release-farfa-fsl-tier-c8") == \
        G.stem("lane-bench-fixed-inkling-2-mini-resin-release-farfa-fsl-tier-c32")
    assert G.stem("lane-bench-accept-ours-consistency-release-1204-072452") == "lane-bench-accept-ours-consistency-release"
